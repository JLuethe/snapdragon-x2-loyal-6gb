// Sample actual rows while keeping the working set small. No model graph is loaded.
#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

using Bytes = std::vector<unsigned char>;
using Row = std::vector<float>;

static void check(bool ok, const std::string &what) {
    if (!ok) throw std::runtime_error(what);
}

// The two CPU kernels quantize activations differently. Check each against
// its own unpacked activations so input rounding isn't counted as kernel error.
static double error(ggml_type type, const Bytes &weights, const Row &w, const Row &x) {
    const auto *cpu = ggml_get_type_traits_cpu(type);
    const auto qt = cpu->vec_dot_type;
    const int n = x.size();
    Bytes q(ggml_row_size(qt, n));
    Row unpacked(n);
    ggml_get_type_traits_cpu(qt)->from_float(x.data(), q.data(), n);
    if (qt == GGML_TYPE_Q8_K) {
        dequantize_row_q8_K(reinterpret_cast<const block_q8_K *>(q.data()), unpacked.data(), n);
    } else {
        check(qt == GGML_TYPE_Q8_0, "Unexpected activation type");
        ggml_get_type_traits(qt)->to_float(q.data(), unpacked.data(), n);
    }
    float actual = 0;
    cpu->vec_dot(n, &actual, 0, weights.data(), 0, q.data(), 0, 1);
    double ref = 0, magnitude = 0;
    for (int i = 0; i < n; i++) {
        const double term = double(w[i]) * unpacked[i];
        ref += term;
        magnitude += std::abs(term);
    }
    const double e = std::abs(actual - ref) / std::max(1.0, magnitude);
    check(std::isfinite(e) && e < 1e-5, std::string(ggml_type_name(type)) + " dot mismatch");
    return e;
}

int main(int argc, char **argv) try {
    check(argc == 2, "Supply the Loyal GGUF path");
    std::ifstream file(argv[1], std::ios::binary);
    check(file.good(), "Cannot open GGUF");
    ggml_cpu_init();
    auto *g = gguf_init_from_file(argv[1], {true, nullptr});
    check(g, "Cannot read GGUF header");
    auto mode = gguf_find_key(g, "prism.hadamard.sign_mode");
    check(mode >= 0 && std::string(gguf_get_val_str(g, mode)) == "explicit-post", "Unexpected sign mode");
    int tensors = 0;
    int64_t samples = 0;
    double tq = 0, q2 = 0;
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        if (gguf_get_tensor_type(g, i) != GGML_TYPE_TQ1_0) continue;
        const auto *shape = gguf_get_tensor_ne(g, i);
        check(shape[0] > 0 && shape[0] <= 65536 && shape[0] % 256 == 0, "Invalid row width");
        const int n = shape[0];
        const size_t stride = ggml_row_size(GGML_TYPE_TQ1_0, n);
        const size_t rows = gguf_get_tensor_size(g, i) / stride;
        check(rows >= 3, "Too few rows");
        Bytes original(stride), repacked(ggml_row_size(GGML_TYPE_Q2_0, n));
        Row w(n), decoded(n), x(n);
        for (size_t r : {size_t(0), rows / 2, rows - 1}) {
            file.seekg(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i) + r * stride);
            file.read(reinterpret_cast<char *>(original.data()), stride);
            check(file.good(), std::string("Short read at ") + gguf_get_tensor_name(g, i));
            ggml_get_type_traits(GGML_TYPE_TQ1_0)->to_float(original.data(), w.data(), n);
            const auto *dest = ggml_get_type_traits(GGML_TYPE_Q2_0);
            dest->from_float_ref(w.data(), repacked.data(), n);
            dest->to_float(repacked.data(), decoded.data(), n);
            check(w == decoded, std::string("Weight mismatch at ") + gguf_get_tensor_name(g, i));
            for (int j = 0; j < n; ++j) x[j] = (int((j * 71 + r + i) % 257) - 128) / 128.f;
            tq = std::max(tq, error(GGML_TYPE_TQ1_0, original, w, x));
            q2 = std::max(q2, error(GGML_TYPE_Q2_0, repacked, w, x));
            samples += n;
        }
        ++tensors;
    }
    gguf_free(g);
    check(tensors == 400, "Expected 400 TQ1_0 tensors");
    std::printf("%d tensors, %d rows, %lld weights matched exactly\n", tensors, tensors * 3, (long long)samples);
    std::printf("Maximum normalized dot error: TQ1_0 %.8g, Q2_0 %.8g\n", tq, q2);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
