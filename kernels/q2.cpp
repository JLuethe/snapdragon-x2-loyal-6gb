#include "graph.hpp"
#include "gguf.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>
#include <algorithm>
#include <stdexcept>
int main(int argc, char **argv) {
    if (argc != 3)
        return 2;
    ggml_cpu_init();
    auto *src = gguf_init_from_file(argv[1], {true, nullptr});
    auto *dst = gguf_init_from_file(argv[2], {true, nullptr});
    if (!src || !dst)
        return 1;
    std::ifstream a(argv[1], std::ios::binary), b(argv[2], std::ios::binary);
    a.exceptions(std::ios::badbit | std::ios::failbit);
    b.exceptions(std::ios::badbit | std::ios::failbit);
    const auto *tq = ggml_get_type_traits_cpu(GGML_TYPE_TQ1_0);
    const auto *q2 = ggml_get_type_traits_cpu(GGML_TYPE_Q2_0);
    double peak[2] = {}, sq[2] = {};
    int mismatch[2] = {}, count = 0;
    for (int i = 0; i < gguf_get_n_tensors(src); i++) {
        if (gguf_get_tensor_type(src, i) != GGML_TYPE_TQ1_0)
            continue;
        int id = gguf_find_tensor(dst, gguf_get_tensor_name(src, i));
        if (id < 0 || gguf_get_tensor_type(dst, id) != GGML_TYPE_Q2_0)
            return 3;
        auto shape = gguf_get_tensor_ne(src, i);
        const int n = shape[0], row = (i * 7919 + 17) % shape[1];
        auto read = [&](std::ifstream &f, gguf_context *g, int index) {
            auto type = gguf_get_tensor_type(g, index);
            size_t bytes = ggml_row_size(type, n);
            std::vector<uint8_t> w(2 * bytes);
            f.seekg(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, index) + row * bytes);
            f.read((char *)w.data(), bytes);
            size_t next = (row + 1) % shape[1];
            f.seekg(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, index) + next * bytes);
            f.read((char *)w.data() + bytes, bytes);
            return w;
        };
        auto wt = read(a, src, i), wq = read(b, dst, id);
        std::vector<float> u(2 * n), v(2 * n), x(2 * n);
        ggml_get_type_traits(GGML_TYPE_TQ1_0)->to_float(wt.data(), u.data(), 2 * n);
        ggml_get_type_traits(GGML_TYPE_Q2_0)->to_float(wq.data(), v.data(), 2 * n);
        if (u != v)
            return 4;
        for (int j = 0; j < n; j++) {
            x[j] = std::sin(j * .031) + .33 * std::cos(j * .011);
            x[n + j] = ((j * 71) % 257 - 128) / 1024.f;
            if (j % 256 == 0)
                x[n + j] = j % 512 ? 3.14159f : -8.125f;
        }
        auto *ctx = ggml_init({2 << 20, nullptr, false});
        auto *weights = ggml_new_tensor_2d(ctx, GGML_TYPE_Q2_0, n, 2);
        auto *inputs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 2);
        memcpy(inputs->data, x.data(), n * 8);
        memcpy(weights->data, wq.data(), wq.size());

        setenv("LOYAL_Q2_MATCH", "1", 1);
        auto *result = loyal::matmul(ctx, weights, inputs, nullptr, nullptr);
        if (result->op != GGML_OP_CUSTOM || result->ne[1] != 2)
            return 7;
        auto *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, result);
        if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS)
            return 8;
        for (int t = 0; t < 2; t++) {
            for (int j = 0; j < 2; j++) {
                auto score = [&](const ggml_type_traits_cpu *cpu, const auto &w) {
                    std::vector<uint8_t> q(ggml_row_size(cpu->vec_dot_type, n));
                    ggml_get_type_traits_cpu(cpu->vec_dot_type)->from_float(x.data() + t * n, q.data(), n);
                    float r;
                    cpu->vec_dot(n, &r, 0, w.data() + j * w.size() / 2, 0, q.data(), 0, 1);
                    return r;
                };
                float ref = score(tq, wt), actual = score(q2, wq);
                if (!std::isfinite(ref) || !std::isfinite(actual))
                    return 5;
                if (((float *)result->data)[2 * t + j] != ref) {
                    fprintf(stderr, "Matched activation mismatch: %s, token %d, %.9g != %.9g\n",
                            gguf_get_tensor_name(src, i), t, ((float *)result->data)[2 * t + j], ref);
                    return 9;
                }
                double e = std::abs(double(ref) - actual);
                peak[t] = std::max(peak[t], e);
                sq[t] += e * e;
                mismatch[t] += (e != 0);
            }
        }
        ggml_free(ctx);
        count++;
    }
    gguf_free(src);
    gguf_free(dst);
    if (count != 400)
        return 6;
    puts("Q2_0 with Q8_K: 1600/1600 exact upstream outputs");
    for (int t = 0; t < 2; ++t)
        printf("Input %d: %d/%d different, RMS %.8g max %.8g\n", t, mismatch[t], count * 2,
               std::sqrt(sq[t] / (2 * count)), peak[t]);
}
