#include "llama.h"
#include <cstdio>
#include <memory>

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    model_params.load_mode = LLAMA_LOAD_MODE_NONE;
    model_params.no_alloc = true;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], model_params), llama_model_free);
    if (!model) return 1;

    const auto *vocab = llama_model_get_vocab(model.get());
    constexpr char prompt[] = "The capital of France is";
    llama_token tokens[64];
    int n = llama_tokenize(vocab, prompt, sizeof(prompt) - 1, tokens, 64, true, false);
    if (n <= 0) return 1;

    auto params = llama_context_default_params();
    params.n_ctx = 512;
    params.n_batch = params.n_ubatch = 32;
    params.n_threads = params.n_threads_batch = 1;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), params), llama_free);
    if (!ctx) return 1;

    std::printf("CPU dry run: %d layers, %llu parameters, %d vocabulary entries, %d prompt tokens\n",
        llama_model_n_layer(model.get()), (unsigned long long)llama_model_n_params(model.get()),
        llama_vocab_n_tokens(vocab), n);
    std::puts("Context initialized in no_alloc mode. No tokens generated.");
    ctx.reset();
    model.reset();
    llama_backend_free();
}
