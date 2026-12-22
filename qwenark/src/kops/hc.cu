// kops：hyper-connection。kops_hc：BF16 權重（hc_norm F32、mix_down / mix_up / inject BF16），同 qwental kernels/hyper_gg.metal 的兩段版：
//   hc_down：殘差更新（h + out·js）、分流平方和、mix_down 與 inject 的「未正規化」部分和（RMSNorm 的倒數 r[s] 是每條流一個純量，
//            Σ_j W[r, j]·h'[j]·r[s]·w[j] = r[s]·Σ_j W[r, j]·h'[j]·w[j]，留給下一個 kernel 乘）
//   hc_up  ：r[s]、d = Σ_s r[s]·部分和、silu(d / HC) → mix_up → x = mean_s σ(u)·norm(h')，h' 寫回 h，inject 部分和 × r[s] → inj_out
// kops_hc_pre / kops_hc_mid / kops_hc_mix：量化權重的通用路徑（Strata 的 S8_K HC；matvec 由 kq 做）的小 kernel（見 kops.h）
#include "common.cuh"

namespace kops {

constexpr int D = KOPS_D, HC = KOPS_HC, HCD = KOPS_HCD, LR = KOPS_LR, PDS = KOPS_HC_PDS;
constexpr int LRI = LR + HC; // [0, LR) mix_down、[LR, LRI) inject、[LRI] 平方和
constexpr int DN_T = D / 8;  // hc_down 每個 block 的執行緒（每個 8 欄）= 256
constexpr int DN_W = DN_T / 32;

__device__ __forceinline__ float hc_js(const float *injp, int q) {
    float t = 0;
#pragma unroll
    for (int s = 0; s < HC; s++) t += injp[s * HC + q];
    return 2.0f / (1.0f + __expf(-t / HC));
}

// grid：(LR / R + 1, HC) × 320。最後一排 block 算 inject 的 HC 列（沒有 inject 時直接結束）
template <int NB, int R>
__global__ void __launch_bounds__(DN_T) k_hc_down(const float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj,
                                                  const float *__restrict__ w, const uint16_t *__restrict__ Wd,
                                                  const uint16_t *__restrict__ Wi, float *__restrict__ pd, int apply) {
    constexpr int G = (NB <= 2) ? (R < 8 ? R : 8) : 4; // 每組幾列（累加器 G × NB）
    static_assert(R % G == 0 && R >= HC, "R");
    __shared__ float part[DN_W][R * NB + NB];
    const int rb = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const bool is_inj = rb == LR / R;
    if (is_inj && !Wi) return;
    const int i0 = tid * 8, c0 = s * D + i0;
    const int nrow = is_inj ? HC : R;
    const uint16_t *W = is_inj ? Wi : Wd + (size_t)rb * R * HCD;
    // 權重先發出讀取（與下面 h / out 的讀取重疊）
    uint4 u[R];
#pragma unroll
    for (int r = 0; r < R; r++) u[r] = r < nrow ? ldcs4(W + (size_t)r * HCD + c0) : make_uint4(0, 0, 0, 0);
    gdep_wait(); // 權重不依賴前一個 kernel：PDL 時先讀，之後才等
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
        for (int r = 0; r < G; r++) {
            float v[8];
            bf8(u[r0 + r], v);
#pragma unroll
            for (int t = 0; t < NB; t++) {
                float d = 0;
#pragma unroll
                for (int k = 0; k < 8; k++) d = fmaf(v[k], x[t][k], d);
                acc[r][t] = d;
            }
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
            pd[(t * HC + s) * PDS + (is_inj ? LR : rb * R) + r] = v;
        } else if (rb == 0) {
            pd[((j - nrow * NB) * HC + s) * PDS + LRI] = v;
        }
    }
}

// grid：D / 8 × 256（每個 warp 一個 i：mix_up 的 HC 列 q·D + i）
constexpr int UP_W = 8;
constexpr int UP_K = LR / 32, UP_U = UP_K / 2; // 每個 lane 幾欄（BF16）、幾個 uint32
static_assert(LR % 64 == 0, "LR");
template <int NB>
__global__ void __launch_bounds__(UP_W * 32) k_hc_up(float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj,
                                                     const float *__restrict__ w, const uint16_t *__restrict__ Wu,
                                                     const float *__restrict__ pd, float *__restrict__ x, float *__restrict__ injo,
                                                     int apply, int want_inj) {
    __shared__ float sx[NB][LR];
    __shared__ float rs[NB][HC], js[NB][HC];
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const int i = blockIdx.x * UP_W + wi;
    // 1. 權重先讀：HC 列 × 每個 lane UP_K 欄（UP_U 個 uint32）
    uint32_t u[HC][UP_U];
#pragma unroll
    for (int q = 0; q < HC; q++) {
        const uint32_t *wr = (const uint32_t *)(Wu + (size_t)(q * D + i) * LR) + lane * UP_U;
#pragma unroll
        for (int k = 0; k < UP_U; k++) u[q][k] = __ldcs(wr + k);
    }
    gdep_wait(); // 權重先讀（同 k_hc_down）
    // 這個 lane 的 (t, s)（lane < NB·HC）
    const int lt = lane / HC, ls = lane % HC;
    const bool own = lane < NB * HC;
    const size_t hi = (size_t)(own ? lt : 0) * HCD + ls * D + i;
    const float h0 = h[hi], o0 = apply ? out[(size_t)(own ? lt : 0) * D + i] : 0.0f, w0 = w[ls * D + i];
    // 2. 前置：r[t][s]、js、silu(d / HC)
    if (tid < NB * HC) {
        const int t2 = tid / HC, s2 = tid % HC;
        rs[t2][s2] = rsqrtf(pd[(t2 * HC + s2) * PDS + LRI] / D + KOPS_EPS);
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
    // 3. mix_up：NB × HC 個內積
    float v[HC][UP_K];
#pragma unroll
    for (int q = 0; q < HC; q++)
#pragma unroll
        for (int k = 0; k < UP_U; k++) { v[q][2 * k] = bf_lo(u[q][k]); v[q][2 * k + 1] = bf_hi(u[q][k]); }
    float uv = 0;
#pragma unroll
    for (int t = 0; t < NB; t++) {
        float xv[UP_K];
#pragma unroll
        for (int k = 0; k < UP_K; k++) xv[k] = sx[t][lane * UP_K + k];
#pragma unroll
        for (int q = 0; q < HC; q++) {
            float d = 0;
#pragma unroll
            for (int k = 0; k < UP_K; k++) d = fmaf(v[q][k], xv[k], d);
            d = warp_sum(d);
            if (lane == t * HC + q) uv = d;
        }
    }
    // 4. lane (t, s)：殘差寫回、σ(u)·norm(h')；4 條流的 lane 相鄰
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

// ---------------------------------------------------------------- 通用路徑（Strata：down / up / inject 是 S8_K，matvec 由 kq 做）
// hc_pre：殘差更新（out 不是 NULL 時 h += out·js，寫回）+ 分流 RMSNorm → hn + FWHT-128 → rot（NULL 不算）。grid (HC, nb) × D / 4（warp w 一段 128）
__global__ void __launch_bounds__(D / 4) k_hc_pre(float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj,
                                                  const float *__restrict__ w, float *__restrict__ hn, float *__restrict__ rot) {
    gdep_wait();
    __shared__ float tmp[32];
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31;
    const size_t c = (size_t)t * HCD + s * D + tid * 4;
    float4 a = *(const float4 *)(h + c);
    if (out) {
        const float js = hc_js(inj + t * HC * HC, s);
        const float4 o = *(const float4 *)(out + (size_t)t * D + tid * 4);
        a.x = __fmaf_rn(o.x, js, a.x); a.y = __fmaf_rn(o.y, js, a.y); a.z = __fmaf_rn(o.z, js, a.z); a.w = __fmaf_rn(o.w, js, a.w);
        *(float4 *)(h + c) = a;
    }
    const float r = rsqrtf(block_sum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w, tmp) / D + KOPS_EPS);
    const float4 wv = *(const float4 *)(w + s * D + tid * 4);
    float v[4] = {__fmul_rn(__fmul_rn(a.x, r), wv.x), __fmul_rn(__fmul_rn(a.y, r), wv.y), __fmul_rn(__fmul_rn(a.z, r), wv.z),
                  __fmul_rn(__fmul_rn(a.w, r), wv.w)};
    *(float4 *)(hn + c) = make_float4(v[0], v[1], v[2], v[3]);
    if (!rot) return;
    fwht128_warp(v, lane);
    *(float4 *)(rot + c) = make_float4(v[0], v[1], v[2], v[3]);
}

// hc_mid：trot = FWHT-128(silu(t / HC))（ROT = false：不旋轉，kops_hc_act）；inj（部分和的版面）[t][0][q] = raw[q]、其餘 0。grid nb × LR / 4
template <bool ROT>
__global__ void __launch_bounds__(LR / 4) k_hc_mid(const float *__restrict__ tt, int ldt, const float *__restrict__ raw, int ldraw,
                                                   float *__restrict__ trot, float *__restrict__ inj) {
    gdep_wait();
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const float *tp = tt + (size_t)t * ldt + tid * 4;
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; k++) v[k] = silu(tp[k] / HC);
    if (ROT) fwht128_warp(v, lane);
    *(float4 *)(trot + (size_t)t * LR + tid * 4) = make_float4(v[0], v[1], v[2], v[3]);
    if (inj && tid < HC * HC) inj[t * HC * HC + tid] = tid < HC ? raw[(size_t)t * ldraw + tid] : 0.0f;
}

// hc_mix：x[t][i] = mean_s σ(u[t][s·D + i])·hn[t][s·D + i]；xr = FWHT-128(x)。grid (D / 256, nb) × 64（warp 一段 128）
__global__ void __launch_bounds__(64) k_hc_mix(const float *__restrict__ hn, const float *__restrict__ u, float *__restrict__ x,
                                               float *__restrict__ xr) {
    gdep_wait();
    const int t = blockIdx.y, lane = threadIdx.x & 31, i0 = (blockIdx.x * 2 + (threadIdx.x >> 5)) * 128 + lane * 4;
    float m[4] = {0, 0, 0, 0};
#pragma unroll
    for (int s = 0; s < HC; s++) {
        const size_t c = (size_t)t * HCD + s * D + i0;
        const float4 uu = *(const float4 *)(u + c), hh = *(const float4 *)(hn + c);
        m[0] += sigm(uu.x) * hh.x; m[1] += sigm(uu.y) * hh.y; m[2] += sigm(uu.z) * hh.z; m[3] += sigm(uu.w) * hh.w;
    }
#pragma unroll
    for (int k = 0; k < 4; k++) m[k] = m[k] / HC;
    if (x) *(float4 *)(x + (size_t)t * D + i0) = make_float4(m[0], m[1], m[2], m[3]);
    if (xr) {
        fwht128_warp(m, lane);
        *(float4 *)(xr + (size_t)t * D + i0) = make_float4(m[0], m[1], m[2], m[3]);
    }
}

} // namespace kops

using namespace kops;

extern "C" int kops_hc(kops_stream s, int nb, const kops_hc_w *w, int apply, float *h, const float *out, const float *inj_in,
                       float *inj_out, float *x, float *pd) {
    if (w->inject && (!inj_out || inj_out == inj_in)) return (int)cudaErrorInvalidValue;
    constexpr int R = 8;
#define F(NB)                                                                                                                       \
    [&]() {                                                                                                                         \
        int e = launch(s, dim3(LR / R + 1, HC), dim3(DN_T), 0, k_hc_down<NB, R>, h, out, inj_in, w->norm, w->down, w->inject, pd, \
                       apply);                                                                                                      \
        if (e) return e;                                                                                                            \
        return launch(s, dim3(D / UP_W), dim3(UP_W * 32), 0, k_hc_up<NB>, h, out, inj_in, w->norm, w->up, (const float *)pd, x,    \
                      inj_out, apply, w->inject ? 1 : 0);                                                                           \
    }()
    KOPS_NB_SWITCH(nb, F)
#undef F
}

extern "C" int kops_hc_pre(kops_stream s, int nb, float *h, const float *out, const float *inj, const float *norm, float *hn, float *rot) {
    if (nb < 1 || (out && !inj)) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(HC, nb), dim3(D / 4), 0, k_hc_pre, h, out, inj, norm, hn, rot);
}

extern "C" int kops_hc_mid(kops_stream s, int nb, const float *t, int ldt, const float *raw, int ldraw, float *trot, float *inj) {
    if (nb < 1 || ldt < LR || (inj && (!raw || ldraw < HC))) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(nb), dim3(LR / 4), 0, k_hc_mid<true>, t, ldt, raw, ldraw, trot, inj);
}

extern "C" int kops_hc_act(kops_stream s, int nb, const float *t, int ldt, const float *raw, int ldraw, float *y, float *inj) {
    if (nb < 1 || ldt < LR || (inj && (!raw || ldraw < HC))) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(nb), dim3(LR / 4), 0, k_hc_mid<false>, t, ldt, raw, ldraw, y, inj);
}

extern "C" int kops_hc_mix(kops_stream s, int nb, const float *hn, const float *u, float *x, float *xr) {
    static_assert(D % 256 == 0 && LR == 256, "D / LR");
    if (nb < 1 || (!x && !xr)) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(D / 256, nb), dim3(64), 0, k_hc_mix, hn, u, x, xr);
}
