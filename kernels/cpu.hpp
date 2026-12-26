#pragma once
#include <arm_neon.h>
#include <cstdint>
#include <cstring>
#include <ggml-cpu.h>

// TQ1_0 holds 32x5 + 16x5 + 4x4 trits followed by a half scale.
// Multiply modulo 256, then compare at ceil(256/3) and ceil(512/3).
namespace loyal {
inline int8x16_t trits(uint8x16_t x) {
    return vreinterpretq_s8_u8(vsubq_u8(vcltq_u8(x, vdupq_n_u8(86)), vcgtq_u8(x, vdupq_n_u8(170))));
}
inline float scale(const uint8_t *p) {
    __fp16 h;
    memcpy(&h, p + 52, 2);
    return h;
}
inline void pair(const uint8_t *a, const uint8_t *b, const uint8_t *x, int blocks, float *out) {
    float u = 0, v = 0;
    for (int i = 0; i < blocks; i++, a += 54, b += 54, x += 292) {
        int32x4_t su = vdupq_n_s32(0), sv = su;
        auto dot = [&](uint8x16_t p, uint8x16_t q, int j) {
            auto z = vld1q_s8(reinterpret_cast<const int8_t *>(x + 4 + j));
            su = vdotq_s32(su, trits(p), z);
            sv = vdotq_s32(sv, trits(q), z);
        };
        for (int g = 0; g < 3; g++) {
            auto p = vld1q_u8(a + 16 * g), q = vld1q_u8(b + 16 * g);
            for (int k = 0; k < 5; k++) {
                dot(p, q, g < 2 ? 16 * g + 32 * k : 160 + 16 * k);
                p = vmulq_u8(p, vdupq_n_u8(3));
                q = vmulq_u8(q, vdupq_n_u8(3));
            }
        }
        auto tail = [](const uint8_t *p) {
            uint32_t word;
            memcpy(&word, p + 48, 4);
            const uint32_t powers[] = {0x01010101, 0x03030303, 0x09090909, 0x1b1b1b1b};
            return vmulq_u8(vreinterpretq_u8_u32(vdupq_n_u32(word)), vreinterpretq_u8_u32(vld1q_u32(powers)));
        };
        dot(tail(a), tail(b), 240);
        float d;
        memcpy(&d, x, sizeof d);
        u += scale(a) * d * vaddvq_s32(su);
        v += scale(b) * d * vaddvq_s32(sv);
    }
    out[0] = u;
    out[1] = v;
}

// The converter replicates a single TQ1_0 half scale into four Q2_0 blocks.
// Keep the original Q8_K activation grouping and accumulate all 256 integer
// products before rescaling. The four lanes of each byte share vld4 loads.
inline int32x4_t q2_dot(int32x4_t sum, const uint8_t *w, const int8x16x4_t &x) {
    auto bits = vld1q_u8(w + 2);
    for (int j = 0; j < 4; j++) {
        auto codes = vandq_u8(bits, vdupq_n_u8(3));
        auto digits = vreinterpretq_s8_u8(vsubq_u8(codes, vdupq_n_u8(1)));
        sum = vdotq_s32(sum, digits, x.val[j]);
        bits = vshrq_n_u8(bits, 2);
    }
    return sum;
}

inline void q2_pair(const uint8_t *a, const uint8_t *b, const uint8_t *x, int blocks, float *out) {
    float u = 0, v = 0;
    for (int i = 0; i < blocks; i++, a += 72, b += 72, x += 292) {
        int32x4_t su = vdupq_n_s32(0), sv = su;
        for (int g = 0; g < 4; g++) {
            GGML_ASSERT(!memcmp(a, a + 18 * g, 2) && !memcmp(b, b + 18 * g, 2));
            auto z = vld4q_s8(reinterpret_cast<const int8_t *>(x + 4 + 64 * g));
            su = q2_dot(su, a + 18 * g, z);
            sv = q2_dot(sv, b + 18 * g, z);
        }
        float d;
        __fp16 da, db;
        memcpy(&d, x, 4);
        memcpy(&da, a, 2);
        memcpy(&db, b, 2);
        u += float(da) * d * vaddvq_s32(su);
        v += float(db) * d * vaddvq_s32(sv);
    }
    out[0] = u;
    out[1] = v;
}

// One 4 KiB tile. Combine normalization and post signs in the last butterfly.
inline void hadamard(const float *x, const float *sign, float *out) {
    float tmp[1024];
    memcpy(tmp, x, sizeof tmp);
    for (int h = 1; h < 512; h *= 2)
        for (int i = 0; i < 1024; i += 2 * h)
            for (int k = i; k < i + h; ++k) {
                float a = tmp[k], b = tmp[k + h];
                tmp[k] = a + b;
                tmp[k + h] = a - b;
            }
    for (int i = 0; i < 512; ++i) {
        out[i] = (tmp[i] + tmp[i + 512]) * (sign[i] / 32);
        out[i + 512] = (tmp[i] - tmp[i + 512]) * (sign[i + 512] / 32);
    }
}
} // namespace loyal
