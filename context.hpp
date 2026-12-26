// One continuous sequence. Probe logits at exact boundaries without
// feeding the predicted word back into the next segment.
static void retrieval(llama_context *ctx, const llama_vocab *v, int limit) {
    auto encode = [&](std::string text, bool special = false) {
        std::vector<llama_token> ids(text.size() + 16);
        int n = llama_tokenize(v, text.data(), text.size(), ids.data(), ids.size(), special, false);
        if (n <= 0)
            throw std::runtime_error("tokenization failed");
        ids.resize(n);
        return ids;
    };
    auto input = encode("Remember this fact for later. The secret animal is a dolphin.\n", true);
    auto filler = encode(" A small village stood near the river. People walked through the market every "
                         "morning. The old clock tower overlooked a quiet square.\n");
    auto question = encode("\nQuestion: What is the secret animal?\nAnswer: The secret animal is a");
    auto target = encode(" dolphin");
    if (target.size() != 1)
        throw std::runtime_error("expected a single target token");
    auto *batch = llama_batch_ext_init(ctx);
    int pos = 0;
    auto start = std::chrono::steady_clock::now();
    for (int boundary = 2048; boundary <= limit; boundary *= 2) {
        while (input.size() + question.size() < size_t(boundary))
            input.insert(input.end(), filler.begin(), filler.end());
        input.resize(boundary - question.size());
        input.insert(input.end(), question.begin(), question.end());
        while (pos < boundary) {
            int n = std::min(512, boundary - pos);
            llama_batch_ext_clear(batch);
            for (int j = 0; j < n; j++) {
                int id = llama_batch_ext_add_token(batch, 0, input[pos]);
                llama_pos p = pos++;
                llama_batch_ext_set_pos(batch, id, &p);
            }
            llama_batch_ext_set_output_logits(batch, n - 1, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0)
                throw std::runtime_error("prefill failed");
            auto *scores = llama_get_logits_ith(ctx, -1);
            if (!scores)
                throw std::runtime_error("missing scores");
            int rank = 1, top = 0;
            for (int j = 0; j < llama_vocab_n_tokens(v); j++) {
                if (!std::isfinite(scores[j]))
                    throw std::runtime_error("invalid scores");
                rank += scores[j] > scores[target[0]];
                if (scores[j] > scores[top])
                    top = j;
            }
            double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
            fprintf(stderr, "LOYAL_CONTEXT %d %.6f %d %d %d %d\n", pos, elapsed, pos == boundary, rank,
                    target[0], top);
        }
    }
    llama_batch_ext_free(batch);
}
