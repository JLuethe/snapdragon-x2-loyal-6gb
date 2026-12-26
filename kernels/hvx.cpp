#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <stdint.h>
#include <string.h>

// Use compile-time byte permutations to reconstruct two 128-lane trit vectors.
// Unsigned multiplication deliberately wraps before thresholding.
using U = unsigned char __attribute__((ext_vector_type(128)));
#define FOUR(i) i, i + 1, i + 2, i + 3
#define SIXTEEN(i) FOUR(i), FOUR(i + 4), FOUR(i + 8), FOUR(i + 12)
#define ROW SIXTEEN(0), SIXTEEN(16)
#define F4(i) i, i, i, i
#define F16(i) F4(i), F4(i), F4(i), F4(i)
#define F32(i) F16(i), F16(i)
static inline HVX_Vector digits(U a, U powers) {
    U t = a * powers;
    return (HVX_Vector)((t < 86) - (t > 170));
}
static inline int dot(const uint8_t *w, bool wide, HVX_Vector x0, HVX_Vector x1) {
    U p = {};
    // Only the first 52 lanes are selected. Avoid the short copy in the
    // inner loop while keeping the last two blocks within the row.
    if (wide)
        memcpy(&p, w, 128);
    else
        memcpy(&p, w, 52);
    U a = __builtin_shufflevector(p, p, ROW, ROW, ROW, ROW);
    U b = __builtin_shufflevector(p, p, ROW, SIXTEEN(32), SIXTEEN(32), SIXTEEN(32), SIXTEEN(32), SIXTEEN(32),
                                  FOUR(48), FOUR(48), FOUR(48), FOUR(48));
    U pa = {F32(1), F32(3), F32(9), F32(27)};
    U pb = {F32(81), F16(1), F16(3), F16(9), F16(27), F16(81), F4(1), F4(3), F4(9), F4(27)};
    auto sum = Q6_Vw_vadd_VwVw(Q6_Vw_vrmpy_VbVb(digits(a, pa), x0), Q6_Vw_vrmpy_VbVb(digits(b, pb), x1));
    for (int k = 64; k >= 4; k /= 2)
        sum = Q6_Vw_vadd_VwVw(sum, Q6_V_vror_VR(sum, k));
    return Q6_R_vextract_VR(sum, 0);
}

// Row-major W[rows,K] in original GGUF bytes, X[tokens,K] in Q8_K blocks.
// Y[tokens,rows] is FP32. The caller owns partitioning and transport.
extern "C" int loyal_hvx(float *y, const uint8_t *w, const uint8_t *x, int rows, int width, int tokens) {
    if (!y || !w || !x || rows <= 0 || tokens <= 0 || width <= 0 || width % 256)
        return -1;
    const int blocks = width / 256;
    for (int t = 0; t < tokens; ++t)
        for (int r = 0; r < rows; r += 4) {
            const int count = rows - r < 4 ? rows - r : 4;
            float acc[4] = {};
            for (int k = 0; k < blocks; ++k) {
                auto b = x + 292 * ((size_t)t * blocks + k);
                HVX_Vector x0, x1;
                memcpy(&x0, b + 4, 128);
                memcpy(&x1, b + 132, 128);
                float s;
                memcpy(&s, b, 4);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    if (j < count) {
                        auto a = w + 54 * (((size_t)r + j) * blocks + k);
                        _Float16 d;
                        memcpy(&d, a + 52, 2);
                        acc[j] += (float)d * s * dot(a, k + 2 < blocks, x0, x1);
                    }
            }
            for (int j = 0; j < count; ++j)
                y[(size_t)t * rows + r + j] = acc[j];
        }
    return 0;
}

// Standard ggml Q8_K layout including signed group sums. Same first-extremum
// tie rule and nearest-even rounding as quantize_row_q8_K_ref.
extern "C" int loyal_pack(uint8_t *out, const float *x, int width) {
    if (!out || !x || width <= 0 || width % 256)
        return -1;
    for (int k = 0; k < width; k += 256, out += 292) {
        float peak = 0;
        for (int j = 0; j < 256; j++) {
            float a = x[k + j];
            if (!__builtin_isfinite(a))
                return -1;
            if (__builtin_fabsf(a) > __builtin_fabsf(peak))
                peak = a;
        }
        if (peak == 0) {
            memset(out, 0, 292);
            continue;
        }
        float inv = -127.f / peak;
        if (!__builtin_isfinite(inv))
            return -1;
        float scale = 1.f / inv;
        memcpy(out, &scale, 4);
        for (int g = 0; g < 16; ++g) {
            int16_t sum = 0;
            for (int i = 0; i < 16; i++) {
                int j = g * 16 + i;
                float z = inv * x[k + j];
                int q = (int)z;
                float f = __builtin_fabsf(z - q);
                if (f > 0.5f || (f == 0.5f && (q & 1)))
                    q += z < 0 ? -1 : 1;
                out[4 + j] = (uint8_t)q;
                sum += q;
            }
            memcpy(out + 260 + 2 * g, &sum, 2);
        }
    }
    return 0;
}
