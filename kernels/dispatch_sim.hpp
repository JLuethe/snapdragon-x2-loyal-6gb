// Same tensor wire descriptors and dispatch code as the skel. Only the
// work queue, thread handle and allocation of scratch memory are simulated.
#include "loyal-ops.h"
#include "reference.h"
struct htp_thread_t {};
struct TestContext {
    uint8_t *vtcm_base;
    size_t vtcm_size;
    unsigned n_hvx;
    int hvx_queue;
};
struct htp_ops_context {
    TestContext *ctx;
    htp_tensor *src[2], *dst;
    unsigned flags;
};
static bool htp_ops_context_set_n_hvx(htp_ops_context *o, unsigned n) { return n && n <= o->ctx->n_hvx; }
template <class F> static bool work_queue_run(int, F fn, void *job, unsigned n) {
    for (unsigned i = n; i > 0; i--)
        fn(nullptr, n, i - 1, job);
    return true;
}
extern "C" int loyal_pack(uint8_t *, const float *, int);
#include "../backend/dispatch.inc"
static htp_tensor tensor(void *p, unsigned type, unsigned cols, unsigned rows, unsigned stride) {
    htp_tensor t = {};
    t.data = (uintptr_t)p;
    t.size = rows * stride;
    t.type = type;
    t.ne[0] = cols;
    t.ne[1] = rows;
    t.ne[2] = t.ne[3] = 1;
    t.nb[0] = type == HTP_TYPE_F32 ? 4 : 54;
    t.nb[1] = stride;
    return t;
}
static int dispatch_tests() {
    static uint8_t w[13 * 68 * 54], scratch[68 * 292];
    static float x[17408 * 3], y[13 * 3 + 1];
    TestContext ctx = {scratch, sizeof scratch, 3, 0};
    unsigned total = 0, index = 0;
    for (int k : {256, 512, 5120, 6144, 17408}) {
        for (int i = 0; i < 13 * k / 256; i++) {
            for (int j = 0; j < 52; j++)
                w[i * 54 + j] = (i * 31 + j * 101) & 255;
            uint16_t scale = i % 2 ? 0x3400 : 0x3800;
            memcpy(w + i * 54 + 52, &scale, 2);
        }
        for (int j = 0; j < k; j++) {
            x[j] = 0;
            x[k + j] = float((j * 41 + 3) % 255 - 127);
            x[2 * k + j] = (j % 2 ? 127.f : -127.f);
        }
        for (int rows : {1, 4, 5, 13}) {
            auto a = tensor(w, HTP_TYPE_TQ1_0, k, rows, k / 256 * 54);
            auto b = tensor(x, HTP_TYPE_F32, k, 3, k * 4);
            auto c = tensor(y, HTP_TYPE_F32, rows, 3, rows * 4);
            htp_ops_context op = {&ctx, {&a, &b}, &c, 0};
            y[3 * rows] = 17;
            if (loyal_dispatch(&op) != HTP_STATUS_OK || y[3 * rows] != 17)
                return 11;
            for (int t = 0; t < 3; t++)
                for (int r = 0; r < rows; r++) {
                    float sum = reference[index][t][r];
                    if (y[t * rows + r] != sum) {
                        printf("bad k=%d r=%d t=%d %f vs %f\n", k, r, t, y[t * rows + r], sum);
                        return 12;
                    }
                    total++;
                }
            c.size--;
            if (loyal_dispatch(&op) != HTP_STATUS_INVAL_PARAMS)
                return 13;
            c.size++;
            ctx.vtcm_size = 0;
            if (loyal_dispatch(&op) != HTP_STATUS_VTCM_TOO_SMALL)
                return 14;
            ctx.vtcm_size = sizeof scratch;
            a.flags = HTP_TENSOR_TILED;
            if (loyal_dispatch(&op) != HTP_STATUS_INVAL_PARAMS)
                return 15;
        }
        printf("K=%d passed\n", k);
        ++index;
    }
    x[0] = 127.f;
    x[1] = 1.5f;
    x[2] = 2.5f;
    if (loyal_pack(scratch, x, 256) || (int8_t)scratch[5] != -2 || (int8_t)scratch[6] != -2)
        return 16;
    x[0] = __builtin_nanf("");
    if (!loyal_pack(scratch, x, 256) || !loyal_pack(scratch, x, 255))
        return 17;
    printf("FP32 transport: %u exact outputs, 20 shapes, bounds and packing checks passed\n", total);
    return 0;
}
