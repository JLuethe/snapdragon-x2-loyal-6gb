#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <initializer_list>
extern "C" int loyal_hvx(float *, const uint8_t *, const uint8_t *, int, int, int);
#include "dispatch_sim.hpp"
asm(".pushsection .rodata\n.balign 128\n.global row_data\nrow_data:\n.incbin "
    "\"build/rows.bin\"\n.popsection\n");
extern "C" const uint8_t row_data[];
int main() {
    const uint8_t *p = row_data;
    static uint8_t scratch[68 * 292] __attribute__((aligned(128)));
    static float y[800];
    TestContext ctx = {scratch, sizeof scratch, 8, 0};
    int total = 0, errors = 0;
    for (int width : {5120, 6144, 17408}) {
        int k, rows;
        memcpy(&k, p, 4);
        memcpy(&rows, p + 4, 4);
        p += 8;
        if (k != width || rows <= 0 || rows > 400)
            return 1;
        int stride = k / 256 * 54, qs = k / 256 * 292;
        auto w = tensor((void *)p, HTP_TYPE_TQ1_0, k, rows, stride);
        p += rows * stride;
        auto x = tensor((void *)p, HTP_TYPE_F32, k, 2, k * 4);
        p += 2 * k * 4;
        auto dst = tensor(y, HTP_TYPE_F32, rows, 2, rows * 4);
        int different = 0;
        float max_scale_error = 0;
        for (int t = 0; t < 2; t++) {
            if (loyal_pack(scratch, (float *)(uintptr_t)x.data + t * k, k))
                return 2;
            for (int off = 0; off < qs; off += 292) {
                float a, b;
                memcpy(&a, p + off, 4);
                memcpy(&b, scratch + off, 4);
                float e = __builtin_fabsf((b - a) / a);
                if (!__builtin_isfinite(e) || e > 1e-6f)
                    errors++;
                if (e > max_scale_error)
                    max_scale_error = e;
                if (memcmp(p + off + 4, scratch + off + 4, 288))
                    different++;
            }
            p += qs;
        }
        htp_ops_context op = {&ctx, {&w, &x}, &dst, 0};
        if (loyal_dispatch(&op) != HTP_STATUS_OK)
            return 3;
        float maxerr = 0;
        for (int i = 0; i < 2 * rows; i++) {
            float ref;
            memcpy(&ref, p, 4);
            p += 4;
            float e = __builtin_fabsf(y[i] - ref);
            if (!(e <= 1e-5f * (1 + __builtin_fabsf(ref))))
                errors++;
            if (e > maxerr)
                maxerr = e;
        }
        errors += different;
        printf("K=%d matrices=%d mismatched Q8_K blocks=%d max_rel_scale=%g max_abs_dot=%g\n", k, rows,
               different, max_scale_error, maxerr);
        total += rows;
    }
    printf("Real-row replay: %d outputs, %d errors\n", total * 2, errors);
    return total == 400 && !errors ? 0 : 4;
}
