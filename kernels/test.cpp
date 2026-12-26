#include "graph.hpp"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    ggml_cpu_init();
    auto *g = gguf_init_from_file(argv[1], {true, nullptr});
    if (!g)
        return 2;
    std::ifstream f(argv[1], std::ios::binary);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    auto *cpu = ggml_get_type_traits_cpu(GGML_TYPE_TQ1_0);
    double maxerr = 0;
    int count = 0;
    for (int i = 0; i < gguf_get_n_tensors(g); i++) {
        if (gguf_get_tensor_type(g, i) != GGML_TYPE_TQ1_0)
            continue;
        int n = gguf_get_tensor_ne(g, i)[0];
        const size_t stride = ggml_row_size(GGML_TYPE_TQ1_0, n);
        std::vector<uint8_t> w(2 * stride), q(ggml_row_size(GGML_TYPE_Q8_K, n));
        std::vector<float> x(n);
        for (int j = 0; j < n; j++)
            x[j] = std::sin(0.013 * j + i);
        f.seekg(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i));
        f.read((char *)w.data(), w.size());
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), q.data(), n);
        if (count == 0) {
            // Two actual TQ1_0 rows, first two blocks, for the optional simulator fixture.
            std::ofstream fixture("build/sample.h");
            fixture << "static const unsigned char sample[216]={";
            for (int r = 0; r < 2; r++)
                for (int j = 0; j < 108; j++)
                    fixture << int(w[r * stride + j]) << ',';
            fixture << "};\nstatic const float expected[2]={";
            std::vector<float> values(512);
            for (int r = 0; r < 2; r++) {
                ggml_get_type_traits(GGML_TYPE_TQ1_0)->to_float(w.data() + r * stride, values.data(), 512);
                double sum = 0;
                for (int j = 0; j < 512; j++)
                    sum += values[j] * int8_t((j * 37 + 11 * (j / 256)) & 255) * ((1 + j / 256) / 16.f);
                fixture << std::hexfloat << float(sum) << "f,";
            }
            fixture << "};\n";
            if (!fixture)
                return 1;
            auto *ctx = ggml_init({4 << 20, nullptr, false});
            auto *weights = ggml_new_tensor_2d(ctx, GGML_TYPE_TQ1_0, n, 2);
            auto *input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
            auto *sign = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
            memcpy(weights->data, w.data(), w.size());
            memcpy(input->data, x.data(), 4 * n);
            for (int j = 0; j < n; j++)
                ((float *)sign->data)[j] = (j % 3) ? -1 : 1;
            auto *rot = ggml_map_custom2(ctx, input, sign, loyal::transform, GGML_N_TASKS_MAX, nullptr);
            setenv("LOYAL_PAIR", "1", 1);
            auto *result = loyal::matmul(ctx, weights, rot, nullptr, nullptr);
            if (result->op != GGML_OP_CUSTOM)
                return 1;
            auto *graph = ggml_new_graph(ctx);
            ggml_build_forward_expand(graph, result);
            if (ggml_graph_compute_with_ctx(ctx, graph, 1) != GGML_STATUS_SUCCESS)
                return 1;
            std::vector<uint8_t> qr(q.size());
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float((float *)rot->data, qr.data(), n);
            for (int j = 0; j < 2; ++j) {
                float ref;
                cpu->vec_dot(n, &ref, 0, w.data() + j * stride, 0, qr.data(), 0, 1);
                if (std::abs(ref - ((float *)result->data)[j]) > 1e-5f)
                    return 1;
            }
            ggml_free(ctx);
            puts("Fused rotation + paired projection graph passed");
        }
        float actual[2];
        loyal::pair(w.data(), w.data() + stride, q.data(), n / 256, actual);
        for (int r = 0; r < 2; ++r) {
            float ref;
            cpu->vec_dot(n, &ref, 0, w.data() + r * stride, 0, q.data(), 0, 1);
            double err = std::abs(double(ref) - actual[r]) / std::max(1.0, std::abs(double(ref)));
            if (!(err < 1e-5)) {
                fprintf(stderr, "%s %g != %g\n", gguf_get_tensor_name(g, i), actual[r], ref);
                return 1;
            }
            maxerr = std::max(maxerr, err);
            ++count;
        }
    }
    printf("NEON %d outputs, maximum scaled error %.9g\n", count, maxerr);
    // Direct Sylvester definition, independent of butterfly order.
    float x[1024], s[1024], y[1024];
    for (int i = 0; i < 1024; i++) {
        x[i] = ((i * 31) % 211 - 105) / 128.f;
        s[i] = i % 3 ? -1 : 1;
    }
    loyal::hadamard(x, s, y);
    for (int j = 0; j < 1024; j++) {
        double a = 0;
        for (int i = 0; i < 1024; i++)
            a += __builtin_parity(i & j) ? -x[i] : x[i];
        if (y[j] != s[j] * a / 32)
            return 1;
    }
    puts("1024 normalized post-signed Hadamard outputs exact");
    gguf_free(g);
    return count == 800 ? 0 : 1;
}
