extern int loyal_pack(uint8_t *, const float *, int);
extern int loyal_hvx(float *, const uint8_t *, const uint8_t *, int, int, int);

struct loyal_job {
    float *out;
    const uint8_t *weights;
    const uint8_t *packed;
    unsigned rows, width;
};

static void loyal_worker(const htp_thread_t *th, unsigned nth, unsigned ith, void *data) {
    (void)th;
    const struct loyal_job *job = (const struct loyal_job *)data;
    unsigned tiles = (job->rows + 3) / 4;
    unsigned start = 4 * (tiles * ith / nth);
    unsigned end = 4 * (tiles * (ith + 1) / nth);
    if (end > job->rows)
        end = job->rows;
    if (start < end)
        loyal_hvx(job->out + start, job->weights + start * (job->width / 256) * 54, job->packed, end - start,
                  job->width, 1);
}

static bool loyal_flat(const struct htp_tensor *t, unsigned type, unsigned cols, unsigned rows,
                       unsigned stride) {
    return t && t->type == type && !(t->flags & HTP_TENSOR_TILED) && t->ne[0] == cols && t->ne[1] == rows &&
           t->ne[2] == 1 && t->ne[3] == 1 && t->nb[0] == (type == HTP_TYPE_TQ1_0 ? 54 : 4) &&
           t->nb[1] == stride && t->size >= rows * stride && t->data &&
           t->data <= UINT32_MAX - (rows * stride - 1) && (type == HTP_TYPE_TQ1_0 || !(t->data & 3));
}

static int loyal_dispatch(struct htp_ops_context *octx) {
    const struct htp_tensor *w = octx->src[0], *x = octx->src[1], *y = octx->dst;
    if (!w || !x || !y)
        return HTP_STATUS_INVAL_PARAMS;
    unsigned k = w->ne[0], rows = w->ne[1], tokens = x->ne[1];
    if (!k || k % 256 || k > 17408 || !rows || rows > 17408 || !tokens || tokens > 512 ||
        !loyal_flat(w, HTP_TYPE_TQ1_0, k, rows, k / 256 * 54) ||
        !loyal_flat(x, HTP_TYPE_F32, k, tokens, k * 4) ||
        !loyal_flat(y, HTP_TYPE_F32, rows, tokens, rows * 4))
        return HTP_STATUS_INVAL_PARAMS;
    if (octx->flags & HTP_OPFLAGS_STUB)
        return HTP_STATUS_OK;
    if (octx->ctx->vtcm_size < k / 256 * 292)
        return HTP_STATUS_VTCM_TOO_SMALL;
    unsigned n = (rows + 3) / 4;
    if (n > octx->ctx->n_hvx)
        n = octx->ctx->n_hvx;
    if (!htp_ops_context_set_n_hvx(octx, n))
        return HTP_STATUS_INVAL_PARAMS;
    uint8_t *q = octx->ctx->vtcm_base;
    for (unsigned t = 0; t < tokens; t++) {
        if (loyal_pack(q, (const float *)(uintptr_t)x->data + t * k, k))
            return HTP_STATUS_INVAL_PARAMS;
        struct loyal_job job = {(float *)(uintptr_t)y->data + t * rows, (const uint8_t *)(uintptr_t)w->data,
                                q, rows, k};
        if (!work_queue_run(octx->ctx->hvx_queue, loyal_worker, &job, n))
            return HTP_STATUS_INVAL_PARAMS;
    }
    return HTP_STATUS_OK;
}
