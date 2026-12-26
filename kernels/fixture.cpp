// Build a compact, local-only matrix for each input width. A row is kept
// intact, including every stored ternary block and its FP16 scale.
#include "ggml-cpu.h"
#include "gguf.h"
#include <cmath>
#include <fstream>
#include <map>
#include <vector>
#include <stdexcept>
#include <cstdio>

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    ggml_cpu_init();
    auto *g = gguf_init_from_file(argv[1], {true, nullptr});
    if (!g)
        return 1;
    std::ifstream model(argv[1], std::ios::binary);
    std::ofstream bin("build/rows.bin", std::ios::binary), index("build/rows.csv");
    for (std::ios *f : std::vector<std::ios *>{&model, &bin, &index})
        f->exceptions(std::ios::failbit | std::ios::badbit);
    index << "width,output,tensor,row\n";
    std::map<int, std::vector<int>> groups;
    for (int i = 0; i < gguf_get_n_tensors(g); i++) {
        if (gguf_get_tensor_type(g, i) != GGML_TYPE_TQ1_0)
            continue;
        int k = gguf_get_tensor_ne(g, i)[0];
        if (k != 5120 && k != 6144 && k != 17408)
            return 3;
        groups[k].push_back(i);
    }
    size_t total = 0;
    for (const auto &[k, ids] : groups) {
        const uint32_t rows = ids.size();
        const size_t stride = ggml_row_size(GGML_TYPE_TQ1_0, k);
        const size_t qs = ggml_row_size(GGML_TYPE_Q8_K, k);
        std::vector<uint8_t> w(stride * rows), q(qs * 2);
        std::vector<float> x(2 * k), expected(2 * rows);
        for (unsigned r = 0; r < rows; r++) {
            int i = ids[r];
            int row = (i * 7919 + 17) % gguf_get_tensor_ne(g, i)[1];
            model.seekg(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, i) + row * stride);
            model.read((char *)w.data() + r * stride, stride);
            index << k << ',' << r << ',' << gguf_get_tensor_name(g, i) << ',' << row << '\n';
        }
        for (int j = 0; j < k; j++) {
            x[j] = std::sin(j * .031) + .33 * std::cos(j * .011);
            x[k + j] = ((j * 71) % 257 - 128) / 1024.f;
            if (j % 256 == 0)
                x[k + j] = j % 512 ? 3.14159f : -8.125f;
        }
        ggml_get_type_traits_cpu(GGML_TYPE_Q8_K)->from_float(x.data(), q.data(), 2 * k);
        for (int t = 0; t < 2; t++)
            for (unsigned r = 0; r < rows; r++) {
                float &v = expected[t * rows + r];
                ggml_get_type_traits_cpu(GGML_TYPE_TQ1_0)
                    ->vec_dot(k, &v, 0, w.data() + r * stride, 0, q.data() + t * qs, 0, 1);
                if (!std::isfinite(v))
                    return 4;
            }
        bin.write((char *)&k, 4);
        bin.write((char *)&rows, 4);
        bin.write((char *)w.data(), w.size());
        bin.write((char *)x.data(), x.size() * 4);
        bin.write((char *)q.data(), q.size());
        bin.write((char *)expected.data(), expected.size() * 4);
        total += rows;
    }
    bin.close();
    index.close();
    gguf_free(g);
    return total == 400 && groups.size() == 3 ? 0 : 5;
}
