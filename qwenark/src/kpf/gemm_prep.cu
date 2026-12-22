// qwenark kpf：GEMM 的前處理。activation FP32 → F16 / I8 / E4M3 / NVF4 / MXF4（kpf_gemm_act），
// GGUF 權重 → 低精度影子（kpf_gemm_shadow_make）。兩者用同一個「一列量化」函式（每列一個 block）。
#include <cuda_runtime.h>
#include "kpf_gemm.h"
#include "kq_dec.cuh"
#include "mma.cuh"
#include "gemm_dec.cuh"

namespace {
using namespace kmma;
constexpr int QT = 256; // 每列一個 block 的執行緒數

size_t al256(size_t v) { return (v + 255) & ~(size_t)255; }
__host__ __device__ size_t vbytes(int fmt, int K) { return fmt == KPF_GF_F16 ? 2 * (size_t)K : (fmt == KPF_GF_NVF4 || fmt == KPF_GF_MXF4) ? (size_t)K / 2 : (size_t)K; }
__host__ __device__ size_t sbytes(int fmt, int K) { return fmt == KPF_GF_NVF4 ? (size_t)K / 16 : fmt == KPF_GF_MXF4 ? (size_t)K / 32 : 0; }
bool has_s(int fmt) { return fmt == KPF_GF_I8 || fmt == KPF_GF_E4M3 || fmt == KPF_GF_NVF4; }
// R 列的版面：值、每列 scale、區塊 scale（各自 256 對齊）
void layout(int fmt, int R, int K, size_t *os, size_t *ob, size_t *tot) {
    *os = al256(vbytes(fmt, K) * R);
    *ob = *os + (has_s(fmt) ? al256((size_t)R * 4) : 0);
    *tot = *ob + al256(sbytes(fmt, K) * R);
}

__device__ float block_max(float m) {
    __shared__ float part[QT / 32];
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    __syncthreads(); // part 可能還在被上一次用
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = m;
    __syncthreads();
    float r = 0;
#pragma unroll
    for (int i = 0; i < QT / 32; i++) r = fmaxf(r, part[i]);
    return r;
}

// 一列 K 個值（x 在 global 或 shared）→ fmt；q：這列的值，s：這列的 scale，b：這列的區塊 scale
// nf 不是 NULL：這列有 NaN / inf 時 *nf = 1（整個 block 一起判斷）
template <int FMT> __device__ void qrow(const float *x, int K, uint8_t *q, float *s, uint8_t *b, int32_t *nf = nullptr) {
    float m = 0;
    int bad = 0;
    for (int k = threadIdx.x * 4; k < K; k += QT * 4) {
        const float4 v = *(const float4 *)(x + k);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        bad |= !isfinite(v.x) | !isfinite(v.y) | !isfinite(v.z) | !isfinite(v.w);
    }
    if (nf && __syncthreads_or(bad) && threadIdx.x == 0) *nf = 1;
    const float amax = block_max(m);
    if constexpr (FMT == KPF_GF_I8 || FMT == KPF_GF_E4M3) {
        const float sc = amax > 0 ? amax / (FMT == KPF_GF_I8 ? 127.f : 448.f) : 1.f, inv = 1.f / sc;
        for (int k = threadIdx.x * 4; k < K; k += QT * 4) {
            const float4 v = *(const float4 *)(x + k);
            uint32_t o;
            if constexpr (FMT == KPF_GF_I8) {
                auto c = [&](float f) { return (uint32_t)(uint8_t)(int8_t)(int)fminf(fmaxf(rintf(f * inv), -127.f), 127.f); };
                o = c(v.x) | c(v.y) << 8 | c(v.z) << 16 | c(v.w) << 24;
            } else o = pack_e4m3x4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
            *(uint32_t *)(q + k) = o;
        }
        if (threadIdx.x == 0) *s = sc;
    } else if constexpr (FMT == KPF_GF_NVF4) {
        const float gs = amax > 0 ? amax / (6.f * 448.f) : 1.f;
        for (int bi = threadIdx.x; bi < K / 16; bi += QT) {
            float v[16], bm = 0;
#pragma unroll
            for (int i = 0; i < 16; i += 4) {
                const float4 f = *(const float4 *)(x + bi * 16 + i);
                v[i] = f.x, v[i + 1] = f.y, v[i + 2] = f.z, v[i + 3] = f.w;
            }
#pragma unroll
            for (int i = 0; i < 16; i++) bm = fmaxf(bm, fabsf(v[i]));
            const uint32_t sc = f2e4m3(bm / 6.f / gs);
            const float sq = e4m3f(sc) * gs, inv = sq > 0 ? 1.f / sq : 0.f;
            uint32_t w0 = 0, w1 = 0;
#pragma unroll
            for (int i = 0; i < 8; i++) w0 |= f2e2m1(v[i] * inv) << (4 * i), w1 |= f2e2m1(v[i + 8] * inv) << (4 * i);
            *(uint2 *)(q + bi * 8) = make_uint2(w0, w1);
            b[bi] = (uint8_t)sc;
        }
        if (threadIdx.x == 0) *s = gs;
    } else { // MXF4
        for (int bi = threadIdx.x; bi < K / 32; bi += QT) {
            float v[32], bm = 0;
#pragma unroll
            for (int i = 0; i < 32; i += 4) {
                const float4 f = *(const float4 *)(x + bi * 32 + i);
                v[i] = f.x, v[i + 1] = f.y, v[i + 2] = f.z, v[i + 3] = f.w;
            }
#pragma unroll
            for (int i = 0; i < 32; i++) bm = fmaxf(bm, fabsf(v[i]));
            // 2^e ≥ bm / 6（不截斷）；e ∈ [−126, 127]
            int e = bm > 0 ? (int)ceilf(log2f(bm / 6.f)) : 0;
            if (bm > 0 && ldexpf(6.f, e - 1) >= bm) e--; // log2f 的誤差
            e = max(-126, min(127, e));
            const float inv = ldexpf(1.f, -e);
            uint32_t w[4] = {0, 0, 0, 0};
#pragma unroll
            for (int i = 0; i < 32; i++) w[i >> 3] |= f2e2m1(v[i] * inv) << (4 * (i & 7));
            *(uint4 *)(q + bi * 16) = make_uint4(w[0], w[1], w[2], w[3]);
            b[bi] = (uint8_t)(e + 127);
        }
    }
}

__global__ void act_f16_k(int T, int K, const float *__restrict__ x, int ldx, __half *__restrict__ q) {
    const size_t n8 = (size_t)T * (K / 8);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n8; i += (size_t)gridDim.x * blockDim.x) {
        const size_t t = i / (K / 8), k = (i - t * (K / 8)) * 8;
        const float4 a = *(const float4 *)(x + t * ldx + k), b = *(const float4 *)(x + t * ldx + k + 4);
        auto c = [](float f) { return fminf(fmaxf(f, -65504.f), 65504.f); };
        __half2 h[4] = {__floats2half2_rn(c(a.x), c(a.y)), __floats2half2_rn(c(a.z), c(a.w)), __floats2half2_rn(c(b.x), c(b.y)),
                        __floats2half2_rn(c(b.z), c(b.w))};
        *(uint4 *)(q + t * K + k) = *(uint4 *)h;
    }
}

template <int FMT> __global__ void __launch_bounds__(QT) act_q_k(int K, const float *__restrict__ x, int ldx, uint8_t *q, float *s, uint8_t *b,
                                                                 int32_t *nf) {
    const int t = blockIdx.x;
    qrow<FMT>(x + (size_t)t * ldx, K, q + (size_t)t * vbytes(FMT, K), s + t, b + (size_t)t * sbytes(FMT, K), nf);
}

// 影子：一列 GGUF 解碼進 shared（FP32），再量化
template <int FMT, int TY> __global__ void __launch_bounds__(QT) shadow_k(const uint8_t *__restrict__ w, size_t rowb, int K, uint8_t *q, float *s, uint8_t *b) {
    extern __shared__ __align__(16) float row[];
    const int n = blockIdx.x;
    const uint8_t *wr = w + (size_t)n * rowb;
    constexpr int QB = kq::TT<TY>::QB, BB = kq::TT<TY>::BB;
    for (int o = threadIdx.x; o < K / 8; o += QT) {
        const int k = o * 8;
        kq::dec8<TY>(wr + (k / QB) * BB, (k % QB) / 8, row + k);
    }
    __syncthreads();
    qrow<FMT>(row, K, q + (size_t)n * vbytes(FMT, K), s + n, b + (size_t)n * sbytes(FMT, K));
}

// FP16 影子：每 8 值一組 dech8（與現場解碼同一個轉換）
template <int TY> __global__ void shadow_f16_k(const uint8_t *__restrict__ w, size_t rowb, int N, int K, uint4 *__restrict__ q) {
    constexpr int QB = kq::TT<TY>::QB, BB = kq::TT<TY>::BB;
    const size_t no = (size_t)N * (K / 8);
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < no; i += (size_t)gridDim.x * blockDim.x) {
        const size_t n = i / (K / 8);
        const int k = (int)(i - n * (K / 8)) * 8;
        q[i] = kgemm::dech8<TY>(w + n * rowb + (k / QB) * BB, (k % QB) / 8);
    }
}
int shadow_f16(cudaStream_t st, int type, const uint8_t *w, size_t rowb, int N, int K, uint8_t *q) {
    const size_t no = (size_t)N * (K / 8);
    const int nb = (int)((no + 255) / 256 < 8192 ? (no + 255) / 256 : 8192);
#define KS_T(TY)                                                                                                                      \
    case TY: shadow_f16_k<TY><<<nb, 256, 0, st>>>(w, rowb, N, K, (uint4 *)q); return cudaGetLastError();
    switch (type) {
        KS_T(1) KS_T(30) KS_T(7) KS_T(8) KS_T(12) KS_T(13) KS_T(14) KS_T(18) KS_T(20) KS_T(21) KS_T(22) KS_T(23) KS_T(42)
    default: return KPF_ETYPE;
    }
#undef KS_T
}

template <int FMT> int shadow_t(cudaStream_t st, int type, const uint8_t *w, size_t rowb, int N, int K, uint8_t *q, float *s, uint8_t *b) {
    const size_t sm = (size_t)K * 4;
#define KS_T(TY)                                                                                                                      \
    case TY: {                                                                                                                        \
        if (sm > 48 * 1024) {                                                                                                         \
            cudaError_t e = cudaFuncSetAttribute(shadow_k<FMT, TY>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);           \
            if (e) return e;                                                                                                          \
        }                                                                                                                             \
        shadow_k<FMT, TY><<<N, QT, sm, st>>>(w, rowb, K, q, s, b);                                                                    \
        return cudaGetLastError();                                                                                                    \
    }
    switch (type) {
        KS_T(0) KS_T(1) KS_T(30) KS_T(7) KS_T(8) KS_T(12) KS_T(13) KS_T(14) KS_T(18) KS_T(20) KS_T(21) KS_T(22) KS_T(23) KS_T(42)
    default: return KPF_ETYPE;
    }
#undef KS_T
}

int type_qb(int type, int *bb) {
    switch (type) {
#define KQ_C(TY) case TY: *bb = kq::TT<TY>::BB; return kq::TT<TY>::QB;
        KQ_C(0) KQ_C(1) KQ_C(30) KQ_C(7) KQ_C(8) KQ_C(12) KQ_C(13) KQ_C(14) KQ_C(18) KQ_C(20) KQ_C(21) KQ_C(22) KQ_C(23) KQ_C(42) KQ_C(208)
#undef KQ_C
    default: return 0;
    }
}
bool k_ok(int fmt, int K) {
    if (K <= 0 || K % 32) return false;
    if (fmt == KPF_GF_NVF4 || fmt == KPF_GF_MXF4) return K % 128 == 0;
    if (fmt != KPF_GF_F16) return K % 64 == 0;
    return true;
}
} // namespace

// GGUF 一列的位元組數（不支援的型別 0）；gemm.cu 也用
extern "C" size_t kpf_gemm_rowbytes_(int type, int K) {
    int bb = 0, qb = type_qb(type, &bb);
    return qb && K % qb == 0 ? (size_t)K / qb * bb : 0;
}

extern "C" size_t kpf_gemm_act_bytes(int fmt, int T, int K) {
    if (fmt < 0 || fmt >= KPF_GF_N || T <= 0 || K <= 0) return 0;
    size_t os, ob, tot;
    layout(fmt, T, K, &os, &ob, &tot);
    return tot;
}

static int32_t *g_nf = nullptr; // kpf_gemm_set_nf
extern "C" void kpf_gemm_set_nf(int32_t *flag) { g_nf = flag; }

extern "C" int kpf_gemm_act(kpf_stream s, int fmt, int T, int K, const float *x, int ldx, void *buf, kpf_gact *out) {
    if (fmt < 0 || fmt >= KPF_GF_N || T <= 0 || T > KPF_TMAX || !k_ok(fmt, K) || ldx < K || !x || !buf || !out) return KPF_EARG;
    if (((uintptr_t)x | (uintptr_t)buf) & 15 || ldx % 4) return KPF_EALIGN;
    size_t os, ob, tot;
    layout(fmt, T, K, &os, &ob, &tot);
    uint8_t *B = (uint8_t *)buf;
    out->q = B;
    out->s = has_s(fmt) ? (const float *)(B + os) : nullptr;
    out->b = sbytes(fmt, K) ? B + ob : nullptr;
    out->fmt = fmt, out->T = T, out->K = K;
    cudaStream_t st = (cudaStream_t)s;
    switch (fmt) {
    case KPF_GF_F16: {
        const size_t n8 = (size_t)T * (K / 8);
        const int nb = (int)((n8 + 255) / 256 < 4096 ? (n8 + 255) / 256 : 4096);
        act_f16_k<<<nb, 256, 0, st>>>(T, K, x, ldx, (__half *)B);
        break;
    }
    case KPF_GF_I8: act_q_k<KPF_GF_I8><<<T, QT, 0, st>>>(K, x, ldx, B, (float *)(B + os), B + ob, g_nf); break;
    case KPF_GF_E4M3: act_q_k<KPF_GF_E4M3><<<T, QT, 0, st>>>(K, x, ldx, B, (float *)(B + os), B + ob, g_nf); break;
    case KPF_GF_NVF4: act_q_k<KPF_GF_NVF4><<<T, QT, 0, st>>>(K, x, ldx, B, (float *)(B + os), B + ob, g_nf); break;
    case KPF_GF_MXF4: act_q_k<KPF_GF_MXF4><<<T, QT, 0, st>>>(K, x, ldx, B, (float *)(B + os), B + ob, g_nf); break;
    }
    return (int)cudaGetLastError();
}

extern "C" size_t kpf_gemm_shadow_bytes(int fmt, int N, int K) {
    if (fmt == KPF_GF_F16) return N > 0 && K > 0 && K % 32 == 0 ? al256((size_t)N * K * 2) : 0;
    if (fmt < KPF_GF_F16 || fmt >= KPF_GF_N || N <= 0 || !k_ok(fmt, K)) return 0;
    size_t os, ob, tot;
    layout(fmt, N, K, &os, &ob, &tot);
    return tot;
}

extern "C" int kpf_gemm_shadow_make(kpf_stream s, int fmt, const void *w, int type, int N, int K, void *sh) {
    if (fmt == KPF_GF_F16) {
        const size_t rowb = kpf_gemm_rowbytes_(type, K);
        if (N <= 0 || K % 32 || !w || !sh) return KPF_EARG;
        if (!rowb) return KPF_ETYPE;
        if (((uintptr_t)w & 1) || ((uintptr_t)sh & 15)) return KPF_EALIGN;
        return shadow_f16((cudaStream_t)s, type, (const uint8_t *)w, rowb, N, K, (uint8_t *)sh);
    }
    if (fmt < KPF_GF_F16 || fmt >= KPF_GF_N || N <= 0 || !k_ok(fmt, K) || !w || !sh) return KPF_EARG;
    const size_t rowb = kpf_gemm_rowbytes_(type, K);
    if (!rowb) return KPF_ETYPE;
    if (((uintptr_t)w & 1) || ((uintptr_t)sh & 15)) return KPF_EALIGN;
    size_t os, ob, tot;
    layout(fmt, N, K, &os, &ob, &tot);
    uint8_t *B = (uint8_t *)sh;
    const uint8_t *W = (const uint8_t *)w;
    cudaStream_t st = (cudaStream_t)s;
    switch (fmt) {
    case KPF_GF_I8: return shadow_t<KPF_GF_I8>(st, type, W, rowb, N, K, B, (float *)(B + os), B + ob);
    case KPF_GF_E4M3: return shadow_t<KPF_GF_E4M3>(st, type, W, rowb, N, K, B, (float *)(B + os), B + ob);
    case KPF_GF_NVF4: return shadow_t<KPF_GF_NVF4>(st, type, W, rowb, N, K, B, (float *)(B + os), B + ob);
    default: return shadow_t<KPF_GF_MXF4>(st, type, W, rowb, N, K, B, (float *)(B + os), B + ob);
    }
}
