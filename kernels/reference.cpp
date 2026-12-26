// Compute expected products on the host using the pinned ggml decoder. The
// integer-valued activation patterns are exactly representable in Q8_K.
#include "ggml.h"
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
int main() {
    const auto *t = ggml_get_type_traits(GGML_TYPE_TQ1_0);
    puts("static const float reference[][3][13]={");
    for (int k : {256, 512, 5120, 6144, 17408}) {
        std::vector<uint8_t> w(13 * k / 256 * 54);
        std::vector<float> values(13 * k);
        for (int i = 0; i < 13 * k / 256; i++) {
            for (int j = 0; j < 52; j++)
                w[i * 54 + j] = (i * 31 + j * 101) & 255;
            uint16_t d = i % 2 ? 0x3400 : 0x3800;
            memcpy(w.data() + 54 * i + 52, &d, 2);
        }
        t->to_float(w.data(), values.data(), values.size());
        puts("{");
        for (int token = 0; token < 3; token++) {
            puts("{");
            for (int row = 0; row < 13; row++) {
                double sum = 0;
                for (int j = 0; j < k; j++) {
                    int x = token == 0 ? 0 : token == 1 ? (j * 41 + 3) % 255 - 127 : (j % 2 ? 127 : -127);
                    sum += values[row * k + j] * x;
                }
                printf("%af,", sum);
            }
            puts("},");
        }
        puts("},");
    }
    puts("};");
}
