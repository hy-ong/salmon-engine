// qwenark engine：hyper-connection 的 FP8 影子權重（SALMON_HC_FP8=1，預設關閉）。
// 算式與 kops/hc.cu 的 k_hc_down / k_hc_up 相同（殘差更新、分流 RMSNorm、mix_down / inject 的部分和 → silu → mix_up → mix），
// 只有 mix_down、mix_up 改讀 FP8 E4M3（每列一個 FP32 scale = absmax / 448）：讀取量從 13.1 MB 變 6.6 MB（每次 HC）。
// inject（[4][10240]，80 KB）照樣讀 BF16。
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <utility>
#include "eng.h"
#include "kops/kops.h"

namespace {
constexpr int D = KOPS_D, HC = KOPS_HC, HCD = KOPS_HCD, LR = KOPS_LR, PDS = KOPS_HC_PDS;
constexpr int LRI = LR + HC;
constexpr int DN_T = D / 8, DN_W = DN_T / 32, UP_W = 8;

__device__ __forceinline__ void gdep_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float bf2f(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }
__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float f8(uint8_t b) {
    __nv_fp8_e4m3 v;
    v.__x = b;
    return (float)v;
}
__device__ __forceinline__ float hc_js(const float *injp, int q) {
    float t = 0;
#pragma unroll
    for (int s = 0; s < HC; s++) t += injp[s * HC + q];
    return 2.0f / (1.0f + __expf(-t / HC));
}

bool g_pdl = false;
template <typename... KArgs, typename... Args>
int launch(cudaStream_t s, dim3 g, dim3 b, void (*k)(KArgs...), Args &&...args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g;
    cfg.blockDim = b;
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    if (g_pdl) {
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at;
        cfg.numAttrs = 1;
    }
    cudaError_t e = cudaLaunchKernelEx(&cfg, k, std::forward<Args>(args)...);
    return e != cudaSuccess ? (int)e : (int)cudaGetLastError();
}

// grid (LR / R + 1, HC) × 320；最後一排算 inject（BF16）
template <int NB, int R>
__global__ void __launch_bounds__(DN_T) k_down8(const float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj,
                                                const float *__restrict__ w, const uint8_t *__restrict__ Wd, const float *__restrict__ ds,
                                                const uint16_t *__restrict__ Wi, float *__restrict__ pd, int apply) {
    constexpr int G = (NB <= 2) ? (R < 8 ? R : 8) : 4;
    __shared__ float part[DN_W][R * NB + NB];
    const int rb = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const bool is_inj = rb == LR / R;
    if (is_inj && !Wi) return;
    const int i0 = tid * 8, c0 = s * D + i0;
    const int nrow = is_inj ? HC : R;
    float wv[R][8];
    if (is_inj) {
#pragma unroll
        for (int r = 0; r < R; r++) {
            if (r < nrow) {
                const uint4 u = __ldcs((const uint4 *)(Wi + (size_t)r * HCD + c0));
                wv[r][0] = bf_lo(u.x); wv[r][1] = bf_hi(u.x); wv[r][2] = bf_lo(u.y); wv[r][3] = bf_hi(u.y);
                wv[r][4] = bf_lo(u.z); wv[r][5] = bf_hi(u.z); wv[r][6] = bf_lo(u.w); wv[r][7] = bf_hi(u.w);
            } else
                for (int k = 0; k < 8; k++) wv[r][k] = 0;
        }
    } else {
#pragma unroll
        for (int r = 0; r < R; r++) {
            const uint2 u = __ldcs((const uint2 *)(Wd + (size_t)(rb * R + r) * HCD + c0));
            const uint8_t *b = (const uint8_t *)&u;
#pragma unroll
            for (int k = 0; k < 8; k++) wv[r][k] = f8(b[k]);
        }
    }
    gdep_wait();
    float x[NB][8], ss[NB];
    const float4 w0 = *(const float4 *)(w + c0), w1 = *(const float4 *)(w + c0 + 4);
#pragma unroll
    for (int t = 0; t < NB; t++) {
        float4 a = *(const float4 *)(h + (size_t)t * HCD + c0), b = *(const float4 *)(h + (size_t)t * HCD + c0 + 4);
        if (apply) {
            const float js = hc_js(inj + t * HC * HC, s);
            const float4 oa = *(const float4 *)(out + (size_t)t * D + i0), ob = *(const float4 *)(out + (size_t)t * D + i0 + 4);
            a.x = fmaf(oa.x, js, a.x); a.y = fmaf(oa.y, js, a.y); a.z = fmaf(oa.z, js, a.z); a.w = fmaf(oa.w, js, a.w);
            b.x = fmaf(ob.x, js, b.x); b.y = fmaf(ob.y, js, b.y); b.z = fmaf(ob.z, js, b.z); b.w = fmaf(ob.w, js, b.w);
        }
        ss[t] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
        x[t][0] = a.x * w0.x; x[t][1] = a.y * w0.y; x[t][2] = a.z * w0.z; x[t][3] = a.w * w0.w;
        x[t][4] = b.x * w1.x; x[t][5] = b.y * w1.y; x[t][6] = b.z * w1.z; x[t][7] = b.w * w1.w;
    }
#pragma unroll
    for (int r0 = 0; r0 < R; r0 += G) {
        float acc[G][NB];
#pragma unroll
        for (int r = 0; r < G; r++)
#pragma unroll
            for (int t = 0; t < NB; t++) {
                float d = 0;
#pragma unroll
                for (int k = 0; k < 8; k++) d = fmaf(wv[r0 + r][k], x[t][k], d);
                acc[r][t] = d;
            }
#pragma unroll
        for (int r = 0; r < G; r++)
#pragma unroll
            for (int t = 0; t < NB; t++) {
                const float v = warp_sum(acc[r][t]);
                if (lane == 0) part[wi][(r0 + r) * NB + t] = v;
            }
    }
#pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = warp_sum(ss[t]);
        if (lane == 0) part[wi][R * NB + t] = v;
    }
    __syncthreads();
    for (int j = tid; j < nrow * NB + NB; j += DN_T) {
        const int jj = j < nrow * NB ? j : R * NB + (j - nrow * NB);
        float v = 0;
#pragma unroll
        for (int q = 0; q < DN_W; q++) v += part[q][jj];
        if (j < nrow * NB) {
            const int r = j / NB, t = j % NB;
            if (!is_inj) v *= ds[rb * R + r];
            pd[(t * HC + s) * PDS + (is_inj ? LR : rb * R) + r] = v;
        } else if (rb == 0) {
            pd[((j - nrow * NB) * HC + s) * PDS + LRI] = v;
        }
    }
}

template <int NB>
__global__ void __launch_bounds__(UP_W * 32) k_up8(float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj,
                                                   const float *__restrict__ w, const uint8_t *__restrict__ Wu, const float *__restrict__ us,
                                                   const float *__restrict__ pd, float *__restrict__ x, float *__restrict__ injo, int apply,
                                                   int want_inj) {
    __shared__ float sx[NB][LR];
    __shared__ float rs[NB][HC], js[NB][HC];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const int i = blockIdx.x * UP_W + wi;
    float v[HC][10], sc[HC];
#pragma unroll
    for (int q = 0; q < HC; q++) { // 一列 320 個 FP8 = 每個 lane 10 個（2 × 5 位元組 → 用 uint16 讀 5 次）
        const uint16_t *wr = (const uint16_t *)(Wu + (size_t)(q * D + i) * LR) + lane * 5;
#pragma unroll
        for (int k = 0; k < 5; k++) {
            const uint16_t u = __ldcs(wr + k);
            v[q][2 * k] = f8((uint8_t)(u & 255));
            v[q][2 * k + 1] = f8((uint8_t)(u >> 8));
        }
        sc[q] = us[q * D + i];
    }
    gdep_wait();
    const int lt = lane / HC, ls = lane % HC;
    const bool own = lane < NB * HC;
    const size_t hi = (size_t)(own ? lt : 0) * HCD + ls * D + i;
    const float h0 = h[hi], o0 = apply ? out[(size_t)(own ? lt : 0) * D + i] : 0.0f, w0 = w[ls * D + i];
    if (tid < NB * HC) {
        const int t2 = tid / HC, s2 = tid % HC;
        rs[t2][s2] = rsqrtf(pd[(t2 * HC + s2) * PDS + LRI] / D + 1e-6f);
        js[t2][s2] = apply ? hc_js(inj + t2 * HC * HC, s2) : 0.0f;
    }
    __syncthreads();
    for (int j = tid; j < NB * LR; j += UP_W * 32) {
        const int t2 = j / LR, r = j % LR;
        float d = 0;
#pragma unroll
        for (int q = 0; q < HC; q++) d = fmaf(rs[t2][q], pd[(t2 * HC + q) * PDS + r], d);
        sx[t2][r] = silu(d / HC);
    }
    if (blockIdx.x == 0 && want_inj && tid < NB * HC * HC) {
        const int t2 = tid / (HC * HC), s2 = tid / HC % HC, q = tid % HC;
        injo[tid] = rs[t2][s2] * pd[(t2 * HC + s2) * PDS + LR + q];
    }
    __syncthreads();
    float uv = 0;
#pragma unroll
    for (int t = 0; t < NB; t++) {
        float xv[10];
#pragma unroll
        for (int k = 0; k < 10; k++) xv[k] = sx[t][lane * 10 + k];
#pragma unroll
        for (int q = 0; q < HC; q++) {
            float d = 0;
#pragma unroll
            for (int k = 0; k < 10; k++) d = fmaf(v[q][k], xv[k], d);
            d = warp_sum(d) * sc[q];
            if (lane == t * HC + q) uv = d;
        }
    }
    float m = 0;
    if (own) {
        const float hv = apply ? fmaf(o0, js[lt][ls], h0) : h0;
        if (apply) h[hi] = hv;
        m = sigm(uv) * (hv * rs[lt][ls] * w0);
    }
    m += __shfl_xor_sync(0xffffffffu, m, 1);
    m += __shfl_xor_sync(0xffffffffu, m, 2);
    if (own && ls == 0) x[(size_t)lt * D + i] = m / HC;
}

// BF16 [rows][cols] → FP8 E4M3 + 每列 scale（absmax / 448）
__global__ void k_to_fp8(const uint16_t *src, int cols, uint8_t *dst, float *scale) {
    __shared__ float red[32];
    const int r = blockIdx.x;
    const uint16_t *row = src + (size_t)r * cols;
    float m = 0;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) m = fmaxf(m, fabsf(bf2f(row[c])));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = m;
    __syncthreads();
    if (threadIdx.x < 32) {
        m = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (threadIdx.x == 0) red[0] = m;
    }
    __syncthreads();
    const float sc = red[0] > 0 ? red[0] / 448.0f : 1.0f;
    if (threadIdx.x == 0) scale[r] = sc;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) dst[(size_t)r * cols + c] = __nv_fp8_e4m3(bf2f(row[c]) / sc).__x;
}
} // namespace

extern "C" int eng_hc_fp8_make(eng_stream s, const uint16_t *down, const uint16_t *up, uint8_t *d8, float *ds, uint8_t *u8, float *us) {
    k_to_fp8<<<LR, 256, 0, s>>>(down, HCD, d8, ds);
    k_to_fp8<<<HCD, 64, 0, s>>>(up, LR, u8, us);
    return (int)cudaGetLastError();
}

extern "C" int eng_hc_fp8(eng_stream s, int nb, const eng_hc8 *w, int apply, float *h, const float *out, const float *inj_in, float *inj_out,
                          float *x, float *pd) {
    g_pdl = eng_pdl_on();
    if (w->inject && (!inj_out || inj_out == inj_in)) return (int)cudaErrorInvalidValue;
    constexpr int R = 8;
#define F(NB)                                                                                                                       \
    case NB: {                                                                                                                      \
        int e = launch(s, dim3(LR / R + 1, HC), dim3(DN_T), k_down8<NB, R>, h, out, inj_in, w->norm, w->d8, w->ds, w->inject, pd, apply); \
        if (e) return e;                                                                                                            \
        return launch(s, dim3(D / UP_W), dim3(UP_W * 32), k_up8<NB>, h, out, inj_in, w->norm, w->u8, w->us, (const float *)pd, x, inj_out, \
                      apply, w->inject ? 1 : 0);                                                                                    \
    }
    switch (nb) {
        F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8)
    default: return (int)cudaErrorInvalidValue;
    }
#undef F
}
