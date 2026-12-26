// Run the same local fixture on an explicitly chosen ggml backend. No
// scheduler is involved, so no operation can silently fall back to CPU.
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <vector>
static void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}

int main(int argc, char **argv) try {
    if (argc != 2 && argc != 3)
        return 2;
    std::ifstream data(argv[1], std::ios::binary);
    data.exceptions(std::ios::failbit | std::ios::badbit);
    ggml_backend_t backend = nullptr;
    if (argc == 3) {
        auto reg = ggml_backend_load(argv[2]);
        check(reg && ggml_backend_reg_dev_count(reg) == 1, "expected one Hexagon device");
        backend = ggml_backend_dev_init(ggml_backend_reg_dev_get(reg, 0), nullptr);
    } else {
        backend = ggml_backend_cpu_init();
        if (backend)
            ggml_backend_cpu_set_n_threads(backend, 1);
    }
    check(backend, "backend unavailable");
    int total = 0;
    for (int width : {5120, 6144, 17408}) {
        int k, rows;
        data.read((char *)&k, 4);
        data.read((char *)&rows, 4);
        check(width == k && rows == (k == 5120 ? 272 : 64), "unexpected fixture dimensions");
        std::vector<uint8_t> weights(ggml_row_size(GGML_TYPE_TQ1_0, k) * rows);
        std::vector<float> input(2 * k), reference(2 * rows), actual(2 * rows);
        data.read((char *)weights.data(), weights.size());
        data.read((char *)input.data(), input.size() * 4);
        data.seekg(ggml_row_size(GGML_TYPE_Q8_K, k) * 2, std::ios::cur);
        data.read((char *)reference.data(), reference.size() * 4);
        auto *wc = ggml_init({65536, nullptr, true});
        auto *gc = ggml_init({2 << 20, nullptr, true});
        auto *w = ggml_new_tensor_2d(wc, GGML_TYPE_TQ1_0, k, rows);
        ggml_format_name(w, "sample_%d", k);
        auto *x = ggml_new_tensor_2d(gc, GGML_TYPE_F32, k, 2);
        auto *y = ggml_mul_mat(gc, w, x);
        check(ggml_backend_supports_op(backend, y), "unsupported projection");
        auto *graph = ggml_new_graph(gc);
        ggml_build_forward_expand(graph, y);
        auto *wb = ggml_backend_alloc_ctx_tensors(wc, backend);
        auto *gb = ggml_backend_alloc_ctx_tensors(gc, backend);
        check(wb && gb, "buffer allocation failed");
        ggml_backend_buffer_set_usage(wb, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
        ggml_backend_tensor_set(x, input.data(), 0, input.size() * 4);
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "projection failed");
        ggml_backend_tensor_get(y, actual.data(), 0, actual.size() * 4);
        float peak = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            float e = std::abs(reference[i] - actual[i]);
            if (!std::isfinite(reference[i]) || !(e <= 1e-5f * (1 + std::abs(reference[i])))) {
                fprintf(stderr, "K=%d token=%zu row=%zu actual=%g expected=%g\n", k, i / rows, i % rows,
                        actual[i], reference[i]);
                return 1;
            }
            peak = std::max(peak, e);
        }
        printf("%s width=%d rows=%d max_abs=%g\n", ggml_backend_name(backend), k, rows, peak);
        total += rows;
        ggml_backend_buffer_free(gb);
        ggml_backend_buffer_free(wb);
        ggml_free(gc);
        ggml_free(wc);
    }
    check(data.peek() == EOF, "trailing fixture data");
    ggml_backend_free(backend);
    return total == 400 ? 0 : 1;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
