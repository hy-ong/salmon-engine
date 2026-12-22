// qwenark engine：MTP drafter 的小 kernel（說明見 eng_mtp.h）
#include <cuda_runtime.h>
#include <math.h>
#include "eng_mtp_k.h"

__global__ void k_ctx_prep(eng_mtp_st *st, const int32_t *jn, const int32_t *vtok, const int32_t *spos, int nd) {
    const int t = threadIdx.x, j = jn[0];
    if (t <= nd) st->rowtok[t] = t < j ? vtok[t + 1] : jn[1];
    if (t == 0) {
        const int rp = *spos - j - 1 - st->base;
        st->rpos = rp;
        st->sel = j;
        st->cpos = rp + j + 1;
        st->n = 0;
    }
}

extern "C" int eng_mtp_ctx_prep(cudaStream_t s, eng_mtp_st *st, const int32_t *jn, const int32_t *vtok, const int32_t *spos, int nd) {
    k_ctx_prep<<<1, 32, 0, s>>>(st, jn, vtok, spos, nd);
    return (int)cudaGetLastError();
}

__global__ void k_pick(const eng_mtp_st *st, int sel, const float *x, const float *h, float *xo, float *ho) {
    const int r = sel ? st->sel : 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < 10240; i += gridDim.x * blockDim.x) {
        ho[i] = h[(size_t)r * 10240 + i];
        if (i < 2560) xo[i] = x[(size_t)r * 2560 + i];
    }
}

extern "C" int eng_mtp_pick(cudaStream_t s, const eng_mtp_st *st, int sel, const float *x, const float *h, float *xo, float *ho) {
    k_pick<<<10, 256, 0, s>>>(st, sel, x, h, xo, ho);
    return (int)cudaGetLastError();
}

__global__ void k_head_out(eng_mtp_st *st, const int32_t *ids, const float *vals, int k, const int32_t *vocab, int advance) {
    if (threadIdx.x) return;
    float z = 0;
    for (int i = 0; i < k; i++) z += expf(vals[i] - vals[0]);
    const int n = st->n, id = vocab ? vocab[ids[0]] : ids[0];
    if (n < ENG_MTP_KMAX) {
        st->path[n] = id;
        st->prob[n] = 1.0f / z;
        st->n = n + 1;
    }
    st->ctok = id;
    if (advance) st->cpos++;
}

extern "C" int eng_mtp_head_out(cudaStream_t s, eng_mtp_st *st, const int32_t *ids, const float *vals, int k, const int32_t *vocab, int advance) {
    k_head_out<<<1, 32, 0, s>>>(st, ids, vals, k, vocab, advance);
    return (int)cudaGetLastError();
}

__global__ void k_set(eng_mtp_st *st, int n, int ctok, int cpos, int base, int fpos) {
    if (n >= 0) st->n = n;
    if (ctok >= 0) st->ctok = ctok;
    if (cpos >= 0) st->cpos = cpos;
    if (fpos >= 0) st->fpos = fpos;
    st->base = base;
}

extern "C" int eng_mtp_set(cudaStream_t s, eng_mtp_st *st, int n, int ctok, int cpos, int base, int fpos) {
    k_set<<<1, 1, 0, s>>>(st, n, ctok, cpos, base, fpos);
    return (int)cudaGetLastError();
}

__global__ void k_chain_ctl(const eng_mtp_st *st, int kmax, float minp, cudaGraphConditionalHandle h) {
    if (threadIdx.x) return;
    const int n = st->n;
    float cp = 1;
    for (int i = 0; i < n; i++) cp *= st->prob[i];
    cudaGraphSetConditional(h, n >= 1 && n < kmax && cp >= minp ? 1u : 0u);
}
extern "C" int eng_mtp_chain_ctl(cudaStream_t s, const eng_mtp_st *st, int kmax, float minp, unsigned long long handle) {
    k_chain_ctl<<<1, 32, 0, s>>>(st, kmax, minp, (cudaGraphConditionalHandle)handle);
    return (int)cudaGetLastError();
}
