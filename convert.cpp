#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <thread>
#include <vector>
#include <unistd.h>

namespace fs = std::filesystem;
using byte = unsigned char;
static void require(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}

// Duplicate the original half scale even on all-zero slices.
static void expand(const byte *p, byte *q) {
    float src[256], dst[256];
    static auto decode = ggml_get_type_traits(GGML_TYPE_TQ1_0)->to_float;
    static auto check = ggml_get_type_traits(GGML_TYPE_Q2_0)->to_float;
    decode(p, src, 256);
    for (int i = 0; i < 4; ++i) {
        q[18 * i] = p[52];
        q[18 * i + 1] = p[53];
        for (int j = 0; j < 16; ++j) {
            int v = 0;
            for (int k = 0; k < 4; ++k) {
                float x = src[64 * i + 4 * j + k];
                v |= (1 + (x > 0) - (x < 0)) << (2 * k);
            }
            q[18 * i + 2 + j] = v;
        }
    }
    check(q, dst, 256);
    require(std::equal(src, src + 256, dst) && std::isfinite(src[0]), "weight mismatch");
}

int main(int argc, char **argv) try {
    require(argc == 4, "convert SOURCE DEST MANIFEST");
    require(fs::file_size(argv[1]) == 6163839520ULL, "unexpected source size");
    auto *src = gguf_init_from_file(argv[1], {true, nullptr});
    auto *dst = gguf_init_from_file(argv[1], {true, nullptr});
    require(src && dst, "invalid GGUF");
    auto key = gguf_find_key(src, "prism.hadamard.sign_mode");
    require(key >= 0 && std::string(gguf_get_val_str(src, key)) == "explicit-post", "wrong transform");
    int count = 0;
    uint64_t weights = 0;
    std::ofstream csv(argv[3]);
    csv.exceptions(std::ios::badbit | std::ios::failbit);
    csv << "tensor,width,rows,bytes,q2_bytes,ternary\n";
    for (int i = 0; i < gguf_get_n_tensors(src); ++i) {
        auto name = gguf_get_tensor_name(src, i);
        auto shape = gguf_get_tensor_ne(src, i);
        bool tq = gguf_get_tensor_type(src, i) == GGML_TYPE_TQ1_0;
        if (tq) {
            require(shape[0] % 256 == 0 && shape[2] == 1 && shape[3] == 1, "unsupported geometry");
            gguf_set_tensor_type(dst, name, GGML_TYPE_Q2_0);
            weights += shape[0] * shape[1];
            ++count;
        }
        csv << name << ',' << shape[0] << ',' << shape[1] << ',' << gguf_get_tensor_size(src, i) << ','
            << gguf_get_tensor_size(dst, i) << ',' << tq << '\n';
    }
    csv.close();
    require(count == 400 && weights == 24326963200ULL, "wrong tensor inventory");
    gguf_set_val_u32(dst, "general.file_type", LLAMA_FTYPE_MOSTLY_Q2_0);
    // Keep the modification notice with redistributed GGUF files.
    const size_t old_header = gguf_get_meta_size(dst);
    gguf_set_val_str(dst, "general.description",
                     "Modified by Jpluethe from LoyalAI/loyal-6gb (5a1e0aa). Repacked 400 TQ1_0 matrices "
                     "to Q2_0 with repeated scales. Experimental. Use the explicit-post Hadamard runtime.");
    gguf_set_val_str(dst, "general.license", "apache-2.0");
    std::string tmp = std::string(argv[2]) + ".part";
    require(!fs::exists(argv[2]), "destination exists");
    FILE *out = fopen(tmp.c_str(), "wbx");
    require(out, "cannot create .part file");
    require(gguf_write_to_file_ptr(dst, out, true), "header write failed");
    std::ifstream in(argv[1], std::ios::binary);
    in.exceptions(std::ios::badbit | std::ios::failbit);
    constexpr size_t blocks = 8192;
    std::vector<byte> a(blocks * 54), b(blocks * 72);
    const auto header = gguf_get_meta_size(dst);
    auto start = std::chrono::steady_clock::now();
    double rate = getenv("OUTPUT_MIB") ? std::stod(getenv("OUTPUT_MIB")) : 0;
    for (int i = 0; i < gguf_get_n_tensors(src); ++i) {
        require(size_t(ftello(out)) == header + gguf_get_tensor_offset(dst, i), "offset mismatch");
        in.seekg(gguf_get_data_offset(src) + gguf_get_tensor_offset(src, i));
        bool tq = gguf_get_tensor_type(src, i) == GGML_TYPE_TQ1_0;
        for (size_t left = gguf_get_tensor_size(src, i); left;) {
            size_t n = std::min(left, a.size());
            in.read((char *)a.data(), n);
            if (tq)
                for (size_t j = 0; j < n / 54; ++j)
                    expand(a.data() + 54 * j, b.data() + 72 * j);
            size_t bytes = tq ? n / 54 * 72 : n;
            require(fwrite(tq ? b.data() : a.data(), 1, bytes, out) == bytes, "write failed");
            left -= n;
            if (rate > 0)
                std::this_thread::sleep_until(start +
                                              std::chrono::duration<double>(ftello(out) / (rate * 1048576)));
        }
        while (ftello(out) % gguf_get_alignment(dst))
            require(fputc(0, out) != EOF, "padding failed");
        if (i % 50 == 0)
            fprintf(stderr, "%d tensors, %lld bytes\n", i + 1, (long long)ftello(out));
    }
    require(!fflush(out) && !fsync(fileno(out)) && !fclose(out), "flush failed");
    auto *readback = gguf_init_from_file(tmp.c_str(), {true, nullptr});
    require(readback && fs::file_size(tmp) == 7874329120ULL - old_header + header, "invalid output");
    for (int i = 0; i < gguf_get_n_tensors(dst); ++i)
        require(gguf_get_tensor_type(readback, i) == gguf_get_tensor_type(dst, i) &&
                    gguf_get_tensor_offset(readback, i) == gguf_get_tensor_offset(dst, i),
                "bad output table");
    printf("headers %zu %zu bytes\n", old_header, header);
    fs::create_hard_link(tmp, argv[2]);
    fs::remove(tmp);
    gguf_free(readback);
    gguf_free(dst);
    gguf_free(src);
    printf("%llu weights verified\n", (unsigned long long)weights);
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
