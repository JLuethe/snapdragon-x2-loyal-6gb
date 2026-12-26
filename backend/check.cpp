// No backend registration, RPC, device enumeration or model payload reads.
// Supply the resource queries used by the host solver directly.
#include "htp-kparams.h"
#include "gguf.h"
#include <cstdio>

static size_t budget = 64 * 1024;
size_t htp_session_vtcm_size(const ggml_hexagon_session *) { return budget; }
uint32_t htp_session_n_hvx(const ggml_hexagon_session *) { return 4; }

int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    auto *file = gguf_init_from_file(argv[1], {true, nullptr});
    if (!file)
        return 2;
    unsigned count = 0;
    for (int i = 0; i < gguf_get_n_tensors(file); i++) {
        if (gguf_get_tensor_type(file, i) != GGML_TYPE_TQ1_0)
            continue;
        const auto shape = gguf_get_tensor_ne(file, i);
        auto *g = ggml_init({65536, nullptr, true});
        auto *w = ggml_new_tensor_2d(g, GGML_TYPE_TQ1_0, shape[0], shape[1]);
        ggml_set_name(w, gguf_get_tensor_name(file, i));
        for (int n : {1, 5, 512, 513}) {
            auto *x = ggml_new_tensor_2d(g, GGML_TYPE_F32, shape[0], n);
            auto *y = ggml_mul_mat(g, w, x);
            if (htp_kparams_check(nullptr, y) != (n <= 512))
                return 3;
            if (n > 512)
                continue;
            htp_opnode node(HTP_OP_MUL_MAT, y);
            if (!htp_kparams_solve(nullptr, node))
                return 4;
            auto *kp = node.kparams<htp_mm_kernel_params>();
            if (kp->vtcm_size != shape[0] / 256 * 292 || kp->n_hvx != 4)
                return 5;
            budget = 1;
            if (htp_kparams_check(nullptr, y))
                return 6;
            budget = 65536;
        }
        ggml_free(g);
        ++count;
    }
    gguf_free(file);
    printf("Host solver: %u matrices, decode and prompt batches, size limits passed\n", count);
    return count == 400 ? 0 : 7;
}
