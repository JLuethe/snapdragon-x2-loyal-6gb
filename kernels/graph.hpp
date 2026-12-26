#pragma once
#include "cpu.hpp"
#include <cstdlib>
#include <atomic>
namespace loyal {
inline std::atomic<unsigned> executed{0};
inline bool enabled(const char *key) {
    const char *s = std::getenv(key);
    return s && !strcmp(s, "1");
}
inline void transform(ggml_tensor *dst, const ggml_tensor *x, const ggml_tensor *s, int ith, int nth,
                      void *) {
    if (ith == 0)
        executed.fetch_or(2, std::memory_order_relaxed);
    for (int64_t i = ith * 1024; i < ggml_nelements(x); i += nth * 1024)
        hadamard((const float *)x->data + i, (const float *)s->data + i % x->ne[0], (float *)dst->data + i);
}
inline void dense(ggml_tensor *dst, int ith, int nth, void *) {
    auto *w = dst->src[0], *x = dst->src[1];
    const bool match = w->type == GGML_TYPE_Q2_0;
    if (ith == 0)
        executed.fetch_or(match ? 4 : 1, std::memory_order_relaxed);
    const int n = w->ne[0], blocks = n / 256;
    alignas(64) uint8_t buf[68 * 292];
    auto *q = ggml_get_type_traits_cpu(GGML_TYPE_Q8_K);
    GGML_ASSERT(ggml_type_size(GGML_TYPE_Q8_K) == 292 && blocks <= 68);
    for (int64_t t = 0; t < ggml_nrows(x); ++t) {
        q->from_float((const float *)x->data + t * n, buf, n);
        const int64_t pairs = w->ne[1] / 2;
        for (int64_t r = 2 * (pairs * ith / nth); r < 2 * (pairs * (ith + 1) / nth); r += 2) {
            auto *a = (const uint8_t *)w->data + r * w->nb[1];
            auto *out = (float *)dst->data + t * w->ne[1] + r;
            if (match)
                q2_pair(a, a + w->nb[1], buf, blocks, out);
            else
                pair(a, a + w->nb[1], buf, blocks, out);
        }
    }
}
inline ggml_tensor *matmul(ggml_context *ctx, ggml_tensor *w, ggml_tensor *x, ggml_tensor *ws,
                           ggml_tensor *xs) {
    const bool match = enabled("LOYAL_Q2_MATCH") && w->type == GGML_TYPE_Q2_0 && ggml_is_matrix(x);
    const bool native = enabled("LOYAL_PAIR") && w->type == GGML_TYPE_TQ1_0 && ggml_nrows(x) == 1;
    if ((match || native) && !ws && !xs && x->type == GGML_TYPE_F32 && ggml_is_contiguous(w) &&
        ggml_is_contiguous(x) && ggml_nrows(w) == w->ne[1] && w->ne[1] % 2 == 0 && w->ne[0] == x->ne[0] &&
        w->ne[0] <= 17408 && w->ne[0] % 256 == 0) {
        ggml_tensor *args[] = {w, x};
        return ggml_custom_4d(ctx, GGML_TYPE_F32, w->ne[1], x->ne[1], 1, 1, args, 2, dense, GGML_N_TASKS_MAX,
                              nullptr);
    }
    return ggml_mul_mat_ext(ctx, w, x, ws, xs);
}
} // namespace loyal

extern "C" __attribute__((visibility("default"))) unsigned loyal_executed();
extern "C" __attribute__((visibility("default"))) unsigned loyal_executed() { return loyal::executed.load(); }

// The pinned ggml custom operation stores its callback first in op_params.
bool loyal_fused_input(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *);
bool loyal_fused_input(const ggml_tensor *src, const ggml_tensor *signs, const ggml_tensor *rot) {
    if (!src || src->op != GGML_OP_MAP_CUSTOM2 || !signs || src->src[1] != signs ||
        !rot || rot->ne[0] != 1024 || signs->ne[0] != src->ne[0])
        return false;
    ggml_custom2_op_t callback;
    memcpy(&callback, src->op_params, sizeof(callback));
    return callback == loyal::transform;
}
