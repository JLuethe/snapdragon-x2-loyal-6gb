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
static inline int dot(const uint8_t *w, const int8_t *x) {
    U p = {};
    memcpy(&p, w, 52);
    U a = __builtin_shufflevector(p, p, ROW, ROW, ROW, ROW);
    U b = __builtin_shufflevector(p, p, ROW, SIXTEEN(32), SIXTEEN(32), SIXTEEN(32), SIXTEEN(32), SIXTEEN(32),
                                  FOUR(48), FOUR(48), FOUR(48), FOUR(48));
    U pa = {F32(1), F32(3), F32(9), F32(27)};
    U pb = {F32(81), F16(1), F16(3), F16(9), F16(27), F16(81), F4(1), F4(3), F4(9), F4(27)};
    HVX_Vector x0, x1;
    memcpy(&x0, x, 128);
    memcpy(&x1, x + 128, 128);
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
        for (int r = 0; r < rows; ++r) {
            float sum = 0;
            for (int k = 0; k < blocks; ++k) {
                auto a = w + 54 * ((size_t)r * blocks + k);
                auto b = x + 292 * ((size_t)t * blocks + k);
                _Float16 d;
                float s;
                memcpy(&d, a + 52, 2);
                memcpy(&s, b, 4);
                sum += (float)d * s * dot(a, (const int8_t *)(b + 4));
            }
            y[(size_t)t * rows + r] = sum;
        }
    return 0;
}
