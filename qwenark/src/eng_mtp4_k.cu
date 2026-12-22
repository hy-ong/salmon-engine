// qwenark engine：Qwen4 MTP drafter 的小 kernel（說明見 eng_mtp4_k.h、eng_mtp4.h）。
#include "eng_mtp4_k.h"
#include "kops/common.cuh"
#include <cuda_runtime.h>
#include <math.h>

namespace {
constexpr int D = 2048, HC = 4, HCD = HC * D, NT = 256, PER = HCD / NT;

// 一個 block 一列（NT 個執行緒，每個 PER 個值留在暫存器）：加總的順序同 kops 的 k_rmsnorm（dim ≥ 1024 時 256 個執行緒），
// 殘差的加法同 k_resid（a += out·js 編成 fma），所以與 kops_resid + kops_rmsnorm 逐位元相同
__global__ void __launch_bounds__(NT) k_hnorm(const float *h, const float *out, const float *inj, const float *w, float *y) {
    __shared__ float tmp[32], js[HC];
    const int r = blockIdx.x;
    const float *hr = h + (size_t)r * HCD, *orow = out ? out + (size_t)r * D : nullptr;
    if (orow && threadIdx.x < HC) {
        const float *ip = inj + r * HC * HC;
        float t = 0;
        for (int s = 0; s < HC; s++) t += ip[s * HC + threadIdx.x];
        js[threadIdx.x] = 2.0f / (1.0f + __expf(-t / HC));
    }
    __syncthreads();
    float v[PER], ss = 0;
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int i = threadIdx.x + k * NT;
        v[k] = hr[i];
        if (orow) v[k] += orow[i % D] * js[i / D];
        ss += v[k] * v[k];
    }
    const float rs = rsqrtf(kops::block_sum(ss, tmp) / HCD + KOPS_EPS);
#pragma unroll
    for (int k = 0; k < PER; k++) {
        const int i = threadIdx.x + k * NT;
        y[(size_t)r * HCD + i] = v[k] * rs * w[i];
    }
}
__global__ void k_bcast(const int32_t *hidx, const int32_t *eidx, const float *H2, const float *e2, float *R) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    const size_t hi = hidx ? hidx[t] : t, ei = eidx ? eidx[t] : t;
    R[(size_t)t * HCD + i] = H2[hi * HCD + i] + e2[ei * D + (i % D)];
}
__global__ void k_rows(int n, const int32_t *sd, float *buf) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, k = blockIdx.y;
    buf[(size_t)sd[n + k] * HCD + i] = buf[(size_t)sd[k] * HCD + i];
}
__global__ void k_shadd(float *out, const float *shy, const float *sgw) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    out[(size_t)t * D + i] += sgw[t] * shy[(size_t)t * D + i];
}
__global__ void k_prep(int B, const int32_t *r0, const int32_t *jn, const int32_t *p0, int32_t *ids, int32_t *src, int32_t *pos, mtp4_rep *rep) {
    const int i = threadIdx.x;
    if (i >= B) return;
    const int j = jn[2 * i], nx = jn[2 * i + 1];
    ids[i] = nx;
    src[i] = r0[i] + j;
    pos[i] = p0[i] + j;
    rep[i].j = j;
    rep[i].next = nx;
}
__global__ void k_pos(int B, const int32_t *p0, const int32_t *jn, int add, int32_t *pos) {
    const int i = threadIdx.x;
    if (i < B) pos[i] = p0[i] + (jn ? jn[2 * i] : 0) + add;
}
// 一個 block（1024 執行緒）一列：argmax（同值取編號小的）與 1 / Σ exp(l − max)
__global__ void __launch_bounds__(1024) k_head(const float *lgs, int n, int ld, mtp4_rep *rep, int k, int32_t *dtok) {
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float ss[32];
    const int b = blockIdx.x;
    const float *lg = lgs + (size_t)b * ld;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = lg[i];
        if (v > bv) { bv = v; bi = i; } // i 遞增：同值保留先看到的（較小）
    }
    for (int o = 16; o; o >>= 1) {
        const float v = __shfl_xor_sync(0xffffffffu, bv, o);
        const int x = __shfl_xor_sync(0xffffffffu, bi, o);
        if (v > bv || (v == bv && x < bi)) { bv = v; bi = x; }
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (!l) { sv[w] = bv; si[w] = bi; }
    __syncthreads();
    if (w == 0) {
        bv = sv[l]; bi = si[l];
        for (int o = 16; o; o >>= 1) {
            const float v = __shfl_xor_sync(0xffffffffu, bv, o);
            const int x = __shfl_xor_sync(0xffffffffu, bi, o);
            if (v > bv || (v == bv && x < bi)) { bv = v; bi = x; }
        }
        if (!l) { sv[0] = bv; si[0] = bi; }
    }
    __syncthreads();
    const float mx = sv[0];
    float s = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x) s += __expf(lg[i] - mx);
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (!l) ss[w] = s;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0;
        for (int q = 0; q < 32; q++) t += ss[q];
        rep[b].dr[k] = si[0];
        rep[b].pr[k] = 1.0f / t;
        dtok[b] = si[0];
    }
}
__global__ void k_cond(mtp4_rep *rep, int k, float conf, cudaGraphConditionalHandle h) {
    float c = 1;
    for (int i = 0; i < k; i++) c *= rep->pr[i];
    const bool go = c >= conf;
    cudaGraphSetConditional(h, go);
    if (!go)
        for (int i = k; i < 8; i++) rep->pr[i] = 0;
}
int ret() { return (int)cudaGetLastError(); }
} // namespace

extern "C" int mtp4_hnorm(cudaStream_t s, int n, const float *h, const float *out, const float *inj, const float *w, float *y) {
    if (n < 1 || (out && !inj)) return (int)cudaErrorInvalidValue;
    k_hnorm<<<n, NT, 0, s>>>(h, out, inj, w, y);
    return ret();
}
extern "C" int mtp4_bcast(cudaStream_t s, int n, const int32_t *hidx, const int32_t *eidx, const float *H2, const float *e2, float *R) {
    if (n < 1) return (int)cudaErrorInvalidValue;
    k_bcast<<<dim3(HCD / 256, n), 256, 0, s>>>(hidx, eidx, H2, e2, R);
    return ret();
}
extern "C" int mtp4_rows(cudaStream_t s, int n, const int32_t *sd, float *buf) {
    if (n < 1) return (int)cudaErrorInvalidValue;
    k_rows<<<dim3(HCD / 256, n), 256, 0, s>>>(n, sd, buf);
    return ret();
}
extern "C" int mtp4_shadd(cudaStream_t s, int n, float *out, const float *shy, const float *sgw) {
    k_shadd<<<dim3(D / 256, n), 256, 0, s>>>(out, shy, sgw);
    return ret();
}
extern "C" int mtp4_prep(cudaStream_t s, int B, const int32_t *r0, const int32_t *jn, const int32_t *p0, int32_t *ids, int32_t *src, int32_t *pos,
                         mtp4_rep *rep) {
    if (B < 1 || B > 128) return (int)cudaErrorInvalidValue;
    k_prep<<<1, 128, 0, s>>>(B, r0, jn, p0, ids, src, pos, rep);
    return ret();
}
extern "C" int mtp4_pos(cudaStream_t s, int B, const int32_t *p0, const int32_t *jn, int add, int32_t *pos) {
    if (B < 1 || B > 128) return (int)cudaErrorInvalidValue;
    k_pos<<<1, 128, 0, s>>>(B, p0, jn, add, pos);
    return ret();
}
extern "C" int mtp4_head(cudaStream_t s, int B, const float *lg, int n, int ld, mtp4_rep *rep, int k, int32_t *dtok) {
    k_head<<<B, 1024, 0, s>>>(lg, n, ld, rep, k, dtok);
    return ret();
}
extern "C" int mtp4_cond(cudaStream_t s, mtp4_rep *rep, int k, float conf, cudaGraphConditionalHandle h) {
    k_cond<<<1, 1, 0, s>>>(rep, k, conf, h);
    return ret();
}
