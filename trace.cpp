#include <dlfcn.h>
#include "ggml-backend.h"
#include <chrono>
#include <ctime>
#include <cstdlib>
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <string>
#include <vector>
#include <stdexcept>

#include "context.hpp"

// Each record contains the greedy token and the complete vocabulary logits.
// Both executions feed back their own top choice. Compare only equal prefixes.
int main(int argc, char **argv) try {
    if (argc != 6 && argc != 8)
        return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    ggml_backend_dev_t devices[2] = {};
    llama_model_tensor_buft_override overrides[2] = {};
    if (argc == 8) {
        auto reg = ggml_backend_load(argv[6]);
        if (!reg || ggml_backend_reg_dev_count(reg) != 1)
            throw std::runtime_error("expected exactly one Hexagon device");
        devices[0] = ggml_backend_reg_dev_get(reg, 0);
        overrides[0] = {argv[7], ggml_backend_dev_buffer_type(devices[0])};
        mp.devices = devices;
        mp.tensor_buft_overrides = overrides;
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
    }
    auto *m = llama_model_load_from_file(argv[1], mp);
    if (!m)
        return 1;
    auto cp = llama_context_default_params();
    const int limit = getenv("LOYAL_CONTEXT") ? std::stoi(getenv("LOYAL_CONTEXT")) : 0;
    if (limit && (limit < 2048 || limit > 32768 || (limit & (limit-1))))
        throw std::runtime_error("unsupported context");
    cp.n_ctx = limit ? limit : 512;
    if (getenv("LOYAL_KV_Q8")) {
        cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = std::stoi(argv[5]);
    auto *ctx = llama_init_from_model(m, cp);
    if (!ctx)
        return 1;
    auto *v = llama_model_get_vocab(m);
    if(limit) {
        retrieval(ctx,v,limit);
        llama_free(ctx);
        llama_model_free(m);
        llama_backend_free();
        return 0;
    }
    std::string prompt = argv[3];
    int steps = std::stoi(argv[4]);
    std::vector<llama_token> tokens(512);
    int n = llama_tokenize(v, prompt.data(), prompt.size(), tokens.data(), tokens.size(), true, false);
    if (n <= 0 || steps <= 0 || n + steps > 512)
        throw std::runtime_error("invalid prompt or generation length");
    std::ofstream out(argv[2], std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    int32_t size = llama_vocab_n_tokens(v);
    out.write((char *)&size, 4);
    auto *batch = llama_batch_ext_init(ctx);
    int position = 0;
    for (int i = 0; i < steps; i++) {
        llama_batch_ext_clear(batch);
        for (int j = 0; j < n; ++j) {
            int id = llama_batch_ext_add_token(batch, 0, tokens[j]);
            llama_pos pos = position++;
            llama_batch_ext_set_pos(batch, id, &pos);
        }
        llama_batch_ext_set_output_logits(batch, n - 1, true);
        const auto start = std::chrono::steady_clock::now();
        const auto cpu = std::clock();
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
            throw std::runtime_error("decode failed");
        auto *scores = llama_get_logits_ith(ctx, -1);
        double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        double used = double(std::clock() - cpu) / CLOCKS_PER_SEC;
        fprintf(stderr, "LOYAL_STEP %d %d %.9f %.9f\n", i, n, wall, used);
        if (!scores)
            return 1;
        for (int j = 0; j < size; j++)
            if (!std::isfinite(scores[j]))
                throw std::runtime_error("invalid logits");
        tokens[0] = std::max_element(scores, scores + size) - scores;
        char piece[512];
        int len=llama_token_to_piece(v,tokens[0],piece,sizeof(piece),0,true);
        if(len>0) fwrite(piece,1,len,stdout);
        out.write((char *)tokens.data(), 4);
        out.write((char *)scores, 4 * size);
        if (llama_vocab_is_eog(v, tokens[0]))
            break;
        n = 1;
    }
    out.close();
    unsigned required = 0;
    if (std::getenv("LOYAL_PAIR") && std::string(std::getenv("LOYAL_PAIR")) == "1")
        required |= 1;
    if (std::getenv("LOYAL_FWHT") && std::string(std::getenv("LOYAL_FWHT")) == "1")
        required |= 2;
    if (std::getenv("LOYAL_Q2_MATCH") && std::string(std::getenv("LOYAL_Q2_MATCH")) == "1")
        required |= 4;
    if (required) {
        auto executed = reinterpret_cast<unsigned (*)()>(dlsym(RTLD_DEFAULT, "loyal_executed"));
        if (!executed || (executed() & required) != required)
            throw std::runtime_error("requested CPU kernel did not execute");
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(m);
    llama_backend_free();
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
