// Layer 0 graph for the pinned Loyal checkpoint, with optional recurrent attention.
#include "graph.hpp"
#include "gguf.h"
#include "llama-impl.h"
#include <cmath>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <vector>
#include <cstdio>
#include <algorithm>

static void check(bool ok, const std::string &why) {
    if (!ok)
        throw std::runtime_error(why);
}
using Vec = std::vector<float>;
using Result = std::map<std::string, Vec>;
struct Block {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> meta;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> memory;
    std::ifstream file;
    ggml_tensor *gate, *up, *down, *norm, *rotation, *input;
    std::map<int, ggml_tensor *> signs;
    bool attention;
    ggml_tensor *attn_norm, *qkv, *attn_gate, *conv, *alpha, *beta, *dt, *decay, *ssm_norm, *ssm_out;
    struct State {
        Vec history = Vec(3 * 10240);
        Vec matrix = Vec(128 * 128 * 48);
    };
    std::map<unsigned, State> states;
    float eps;

    int key(const char *name) {
        const int id = gguf_find_key(meta.get(), name);
        check(id >= 0, name);
        return id;
    }
    ggml_tensor *load(const char *name, int k, int rows, ggml_type type) {
        auto *g = meta.get();
        auto id = gguf_find_tensor(g, name);
        check(id >= 0 && gguf_get_tensor_type(g, id) == type, name);
        auto *t = ggml_new_tensor_2d(memory.get(), type, k, rows);
        check(gguf_get_tensor_ne(g, id)[0] == k && gguf_get_tensor_size(g, id) == ggml_nbytes(t), name);
        file.seekg(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id));
        file.read((char *)t->data, ggml_nbytes(t));
        ggml_set_name(t, name);
        return t;
    }
    Block(const char *path, ggml_type type, bool full)
        : meta(gguf_init_from_file(path, {true, nullptr}), gguf_free),
          memory(ggml_init({128u << 20, nullptr, false}), ggml_free), file(path, std::ios::binary),
          attention(full) {
        check(meta && memory, "cannot initialize block");
        file.exceptions(std::ios::failbit | std::ios::badbit);
        auto *g = meta.get();
        check(std::string(gguf_get_val_str(g, key("prism.hadamard.sign_mode"))) == "explicit-post" &&
                  gguf_get_val_u32(g, key("prism.hadamard.block_size")) == 1024,
              "unexpected transform");
        eps = gguf_get_val_f32(g, key("qwen35.attention.layer_norm_rms_epsilon"));
        int widths = key("prism.hadamard.sign_widths"), values = key("prism.hadamard.sign_values");
        auto *ws = (const int32_t *)gguf_get_arr_data(g, widths);
        auto *vs = (const int32_t *)gguf_get_arr_data(g, values);
        size_t offset = 0;
        for (size_t i = 0; i < gguf_get_arr_n(g, widths); ++i) {
            int n = ws[i];
            check(n > 0 && n <= 17408 && offset + n <= gguf_get_arr_n(g, values), "invalid signs");
            auto *s = signs[n] = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, n);
            for (int j = 0; j < n; j++)
                ((float *)s->data)[j] = vs[offset++];
        }
        rotation = ggml_new_tensor_2d(memory.get(), GGML_TYPE_F32, 1024, 1024);
        for (int i = 0; i < 1024; i++)
            for (int j = 0; j < 1024; j++)
                ((float *)rotation->data)[1024 * i + j] = __builtin_parity(i & j) ? -1.f / 32 : 1.f / 32;
        input = ggml_new_tensor_1d(memory.get(), GGML_TYPE_F32, 5120);
        if (attention) {
            check(gguf_get_val_bool(g, key("prism.hadamard.gdn_v_grouped")), "expected grouped GDN heads");
            attn_norm = load("blk.0.attn_norm.weight", 5120, 1, GGML_TYPE_F32);
            qkv = load("blk.0.attn_qkv.weight", 5120, 10240, type);
            attn_gate = load("blk.0.attn_gate.weight", 5120, 6144, type);
            ssm_out = load("blk.0.ssm_out.weight", 6144, 5120, type);
            conv = load("blk.0.ssm_conv1d.weight", 4, 10240, GGML_TYPE_F32);
            alpha = load("blk.0.ssm_alpha.weight", 5120, 48, GGML_TYPE_F16);
            beta = load("blk.0.ssm_beta.weight", 5120, 48, GGML_TYPE_F16);
            dt = load("blk.0.ssm_dt.bias", 48, 1, GGML_TYPE_F32);
            decay = load("blk.0.ssm_a", 48, 1, GGML_TYPE_F32);
            ssm_norm = load("blk.0.ssm_norm.weight", 128, 1, GGML_TYPE_F32);
        }
        norm = load("blk.0.post_attention_norm.weight", 5120, 1, GGML_TYPE_F32);
        gate = load("blk.0.ffn_gate.weight", 5120, 17408, type);
        up = load("blk.0.ffn_up.weight", 5120, 17408, type);
        down = load("blk.0.ffn_down.weight", 17408, 5120, type);
    }
    void embedding(int token) {
        auto *g = meta.get();
        auto id = gguf_find_tensor(g, "token_embd.weight");
        check(id >= 0 && gguf_get_tensor_ne(g, id)[0] == 5120 && token >= 0 &&
                  token < gguf_get_tensor_ne(g, id)[1],
              "invalid embedding");
        auto type = gguf_get_tensor_type(g, id);
        auto *traits = ggml_get_type_traits(type);
        check(traits->to_float, "unsupported embedding type");
        std::vector<uint8_t> row(ggml_row_size(type, 5120));
        file.seekg(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id) + token * row.size());
        file.read((char *)row.data(), row.size());
        traits->to_float(row.data(), (float *)input->data, 5120);
    }
    Result run(bool paired, bool matched, bool fused) {
        setenv("LOYAL_PAIR", paired ? "1" : "0", 1);
        setenv("LOYAL_Q2_MATCH", matched ? "1" : "0", 1);
        loyal::executed = 0;
        std::unique_ptr<ggml_context, decltype(&ggml_free)> graphmem(ggml_init({16u << 20, nullptr, false}),
                                                                     ggml_free);
        auto *ctx = graphmem.get();
        check(ctx, "cannot initialize graph");
        auto rotate = [&](ggml_tensor *x) {
            auto *s = signs.at(x->ne[0]);
            return fused ? ggml_map_custom2(ctx, x, s, loyal::transform, GGML_N_TASKS_MAX, nullptr)
                         : ggml_mul(ctx, llama_mul_mat_hadamard(ctx, x, rotation), s);
        };
        auto mm = [&](ggml_tensor *w, ggml_tensor *x) {
            auto *out = loyal::matmul(ctx, w, x, nullptr, nullptr);
            check((out->op == GGML_OP_CUSTOM) == (paired || matched), "unexpected projection fallback");
            return out;
        };
        const unsigned variant = paired + 2 * fused + 4 * matched;
        ggml_tensor *res = input, *history = nullptr, *delta_net = nullptr, *mixed = nullptr;
        if (attention) {
            auto &saved = states[variant];
            auto *prev = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 3, 10240, 1);
            auto *state = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 128, 128, 48, 1);
            memcpy(prev->data, saved.history.data(), ggml_nbytes(prev));
            memcpy(state->data, saved.matrix.data(), ggml_nbytes(state));
            auto *h = ggml_mul(ctx, ggml_rms_norm(ctx, input, eps), attn_norm);
            auto *hx = rotate(h);
            mixed = mm(qkv, hx);
            auto *z = ggml_reshape_2d(ctx, mm(attn_gate, hx), 128, 48);
            auto *b = ggml_reshape_2d(ctx, ggml_sigmoid(ctx, ggml_mul_mat(ctx, beta, h)), 1, 48);
            auto *a = ggml_softplus(ctx, ggml_add(ctx, ggml_mul_mat(ctx, alpha, h), dt));
            auto *g = ggml_reshape_2d(ctx, ggml_mul(ctx, a, decay), 1, 48);
            history = ggml_concat(ctx, prev, ggml_transpose(ctx, mixed), 0);
            auto *channels = ggml_silu(ctx, ggml_ssm_conv(ctx, history, conv));
            auto heads = [&](int start, int count) {
                return ggml_view_2d(ctx, channels, 128, count, 128 * sizeof(float), start * sizeof(float));
            };
            auto l2 = [&](ggml_tensor *x) {
                return ggml_scale(ctx, ggml_rms_norm(ctx, x, eps / 128.f), 1.f / sqrtf(128.f));
            };
            delta_net = ggml_gated_delta_net_ext(ctx, l2(heads(0, 16)), l2(heads(2048, 16)), heads(4096, 48),
                                                 g, b, state, nullptr, nullptr, nullptr, nullptr, false);
            auto *out = ggml_view_2d(ctx, delta_net, 128, 48, 128 * sizeof(float), 0);
            auto *gated =
                ggml_mul(ctx, ggml_mul(ctx, ggml_rms_norm(ctx, out, eps), ssm_norm), ggml_silu(ctx, z));
            // GDN tiles 16 key heads three times. The folded output expects
            // the three corresponding value heads next to each other.
            auto *tiled = ggml_reshape_4d(ctx, gated, 128, 16, 3, 1);
            auto *grouped = ggml_cont(ctx, ggml_permute(ctx, tiled, 0, 2, 1, 3));
            auto *projection = mm(ssm_out, rotate(ggml_reshape_2d(ctx, grouped, 6144, 1)));
            res = ggml_add(ctx, projection, input);
        }
        auto *z = rotate(ggml_mul(ctx, ggml_rms_norm(ctx, res, eps), norm));
        auto *a = mm(gate, z), *b = mm(up, z);
        auto *hidden = ggml_swiglu_split(ctx, a, b);
        auto *delta = mm(down, rotate(hidden));
        auto *out = ggml_add(ctx, res, delta);
        auto *graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        check(ggml_graph_compute_with_ctx(ctx, graph, 1) == GGML_STATUS_SUCCESS, "graph execution failed");
        check(loyal::executed.load() == variant, "missing callback");
        auto copy = [](ggml_tensor *t) {
            auto *v = (float *)t->data;
            return Vec(v, v + ggml_nelements(t));
        };
        Result values = {{"gate", copy(a)},
                         {"up", copy(b)},
                         {"swiglu", copy(hidden)},
                         {"down", copy(delta)},
                         {"residual", copy(out)}};
        if (attention) {
            auto &saved = states[variant];
            for (int j = 0; j < 10240; j++)
                memcpy(saved.history.data() + 3 * j, (float *)history->data + 4 * j + 1, 3 * sizeof(float));
            memcpy(saved.matrix.data(), (float *)delta_net->data + 6144, saved.matrix.size() * sizeof(float));
            values["qkv"] = copy(mixed);
            values["attention"] = copy(res);
            values["state"] = saved.matrix;
        }
        return values;
    }
};

static bool report(int token, const char *mode, const Result &ref, const Result &test) {
    bool exact = true;
    for (auto stage : {"qkv", "state", "attention", "gate", "up", "swiglu", "down", "residual"}) {
        if (!ref.count(stage))
            continue;
        const auto &a = ref.at(stage), &b = test.at(stage);
        check(a.size() == b.size(), "shape mismatch");
        double sum = 0, peak = 0, base = 0;
        size_t changed = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            double e = std::abs(double(a[i]) - b[i]);
            check(std::isfinite(e), "non-finite output");
            sum += e * e;
            peak = std::max(peak, e);
            base += double(a[i]) * a[i];
            changed += e != 0;
        }
        check(base > 0, "zero reference");
        exact &= changed == 0;
        printf("%d,%s,%s,%zu,%zu,%.9g,%.9g,%.9g\n", token, mode, stage, a.size(), changed, peak,
               sqrt(sum / a.size()), sqrt(sum / base));
    }
    return exact;
}
int main(int argc, char **argv) try {
    bool full = argc == 4 && std::string(argv[3]) == "--attention";
    if (argc != 3 && !full)
        return 2;
    ggml_cpu_init();
    const int tokens[] = {42, 31415, 123456};
    std::map<int, Result> refs;
    bool ok = true;
    puts("token,mode,stage,values,changed,max_abs,rms,relative_l2");
    {
        Block b(argv[1], GGML_TYPE_TQ1_0, full);
        for (int id : tokens) {
            b.embedding(id);
            auto &ref = refs[id];
            ref = b.run(false, false, false);
            ok &= report(id, "pair", ref, b.run(true, false, false));
            ok &= report(id, "fwht", ref, b.run(false, false, true));
            ok &= report(id, "both", ref, b.run(true, false, true));
        }
        if (full) {
            // Replay the last embedding alone to detect accidentally stateless tests.
            b.states.clear();
            auto cold = b.run(false, false, false);
            const auto &warm = refs.at(tokens[2]);
            check(cold.at("state") != warm.at("state") && cold.at("residual") != warm.at("residual"),
                  "resetting recurrent state had no effect");
        }
    }
    Block q(argv[2], GGML_TYPE_Q2_0, full);
    for (int id : tokens) {
        q.embedding(id);
        report(id, "q2", refs.at(id), q.run(false, false, false));
        ok &= report(id, "q2-match", refs.at(id), q.run(false, true, false));
    }
    return ok ? 0 : 1;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
