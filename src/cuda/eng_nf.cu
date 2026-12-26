// CUDA engine 的非有限值掃描（介面見 eng_nf.h）
#include <cuda_runtime.h>
#include <math.h>
#include "eng_nf.h"

// 每個執行緒讀 float4（grid-stride），block 內 OR 起來，有才寫旗標
__global__ void __launch_bounds__(1024) k_nf_scan(const float4 *__restrict__ x, size_t n4, const float *__restrict__ tail, int ntail,
                                                  int32_t *flag) {
    int b = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        const float4 v = x[i];
        b |= !isfinite(v.x) | !isfinite(v.y) | !isfinite(v.z) | !isfinite(v.w);
    }
    if (blockIdx.x == 0 && (int)threadIdx.x < ntail) b |= !isfinite(tail[threadIdx.x]);
    if (__syncthreads_or(b) && threadIdx.x == 0) *flag = 1;
}

extern "C" int eng_nf_scan(eng_stream s, const float *x, size_t n, int32_t *flag) {
    if (!n) return 0;
    const size_t n4 = n / 4;
    size_t nb = (n4 + 1023) / 1024;
    if (nb > 48 * 8) nb = 48 * 8; // GB10：48 個 SM
    if (!nb) nb = 1;
    k_nf_scan<<<(unsigned)nb, 1024, 0, (cudaStream_t)s>>>((const float4 *)x, n4, x + n4 * 4, (int)(n % 4), flag);
    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------- eng_pf_tail
// 一個 block 掃 8 × 1024 個 float4；第 0 … nq − 1 個 block 掃各序列的 plest（與位置更新），其餘依序掃各序列的 h（或 hs）
constexpr int TL_T = 1024, TL_B = 8 * TL_T, HCD = ENG_TAIL_HCD, PLEST = 9 * HCD;
struct TailArg {
    eng_tailseq q[ENG_TAIL_NQ];
    const float4 *x; // h 或 hs
    int nq, w4;      // w4：x 一列幾個 float4
    float mul;       // 掃 hs 時另看 mul·s
};
static_assert(sizeof(TailArg) <= 4096, "kernel 參數");
static_assert(PLEST % 4 == 0 && (HCD / 32) % 4 == 0, "float4");
__global__ void __launch_bounds__(TL_T) k_pf_tail(const __grid_constant__ TailArg P) {
    const int tid = threadIdx.x;
    int b = blockIdx.x, i = b, bad = 0;
    if (b < P.nq) {
        const float4 *x = (const float4 *)P.q[b].plest;
        for (int k = tid; k < PLEST / 4; k += TL_T) {
            const float4 v = x[k];
            bad |= !isfinite(v.x) | !isfinite(v.y) | !isfinite(v.z) | !isfinite(v.w);
        }
        if (tid == 0) *P.q[b].pos += P.q[b].n;
    } else {
        b -= P.nq;
        for (i = 0;; i++) {
            const int nb = (int)(((size_t)P.q[i].n * P.w4 + TL_B - 1) / TL_B);
            if (b < nb) break;
            b -= nb;
        }
        const float4 *x = P.x + (size_t)P.q[i].r0 * P.w4;
        const size_t n4 = (size_t)P.q[i].n * P.w4, e = min(n4, ((size_t)b + 1) * TL_B);
        for (size_t k = (size_t)b * TL_B + tid; k < e; k += TL_T) {
            const float4 v = x[k];
            bad |= !isfinite(P.mul * v.x) | !isfinite(P.mul * v.y) | !isfinite(P.mul * v.z) | !isfinite(P.mul * v.w);
        }
    }
    if (__syncthreads_or(bad) && tid == 0) *P.q[i].nf = 1;
}
extern "C" int eng_pf_tail(eng_stream s, int nq, const eng_tailseq *q, const float *h, const float *hs) {
    if (nq < 1 || nq > ENG_TAIL_NQ) return (int)cudaErrorInvalidValue;
    TailArg P = {};
    P.x = (const float4 *)(hs ? hs : h);
    P.nq = nq;
    P.w4 = (hs ? HCD / 32 : HCD) / 4;
    P.mul = hs ? 32767.0f : 1.0f; // |s| ≤ |32767·s|：後者有限就兩個都有限
    size_t nb = nq;
    for (int i = 0; i < nq; i++) P.q[i] = q[i], nb += ((size_t)q[i].n * P.w4 + TL_B - 1) / TL_B;
    k_pf_tail<<<(unsigned)nb, TL_T, 0, (cudaStream_t)s>>>(P);
    return (int)cudaGetLastError();
}
