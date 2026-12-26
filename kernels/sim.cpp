#include <initializer_list>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
extern "C" int loyal_hvx(float *, const uint8_t *, const uint8_t *, int, int, int);
#include "dispatch_sim.hpp"
int main() {
    uint8_t w[6 * 54], x[4 * 292] = {};
    float y[6], ref[6] = {};
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 52; j++)
            w[54 * i + j] = (i * 43 + j * 73 + 5) & 255;
        uint16_t scale = i % 2 ? 0x3800 : 0x3400;
        memcpy(w + i * 54 + 52, &scale, 2);
    }
    for (int i = 0; i < 4; ++i) {
        float s = (i + 1) / 16.f;
        memcpy(x + 292 * i, &s, 4);
        for (int j = 0; j < 256; ++j)
            x[i * 292 + 4 + j] = (j * 37 + 11 * i) & 255;
    }
    for (int t = 0; t < 2; t++)
        for (int r = 0; r < 3; r++)
            for (int k = 0; k < 2; k++) {
                int pos = 0, acc = 0;
                for (int len : {32, 16, 4}) {
                    int power = 1;
                    for (int j = 0; j < (len == 4 ? 4 : 5); j++, power *= 3)
                        for (int m = 0; m < len; m++) {
                            unsigned char q = w[(2 * r + k) * 54 + 52 -
                                                (len == 32   ? 52
                                                 : len == 16 ? 20
                                                             : 4) +
                                                m] *
                                              power;
                            acc += (3 * q / 256 - 1) * (int8_t)x[(2 * t + k) * 292 + 4 + pos++];
                        }
                }
                ref[t * 3 + r] += acc * (k ? 0.5f : 0.25f) * ((2 * t + k + 1) / 16.f);
            }
    if (loyal_hvx(y, w, x, 3, 512, 2))
        return 2;
    for (int i = 0; i < 6; i++)
        if (y[i] != ref[i]) {
            printf("mismatch %d %f %f\n", i, y[i], ref[i]);
            return 1;
        }
#if __has_include("../build/sample.h")
#include "../build/sample.h"
    if (loyal_hvx(y, sample, x, 2, 512, 1))
        return 3;
    for (int i = 0; i < 2; i++)
        if (__builtin_fabsf(y[i] - expected[i]) > 1e-5f)
            return 4;
    puts("Loyal sample: two 512-weight slices passed");
#endif
    puts("HVX 3x512, two tokens: 6/6 exact");
    return dispatch_tests();
}
