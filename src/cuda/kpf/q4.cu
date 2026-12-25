// kpf：Qwen4 prefill 用的小 op（kpf_q4.h）。
#include "kpf_q4.h"
#include "kpf_ms.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include "../kops/router.cuh"
#include "q4mm.cuh"

namespace kq4 {
constexpr int E = 256, TOPK = 8;

// 一個 warp 一個 token（選取同 kops 的 k_router_select：kops/router.cuh 的 router_select_warp，逐位元相同；沒有去重）
__global__ void __launch_bounds__(256) k_router_sel(int T, const float *__restrict__ logits, int ldl, int32_t *__restrict__ ids_o,
                                                    float *__restrict__ wts, float *__restrict__ w10, float *__restrict__ sg) {
    const int lane = threadIdx.x & 31, t = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (t >= T) return;
    uint32_t id;
    float wv;
    kops::router_select_warp<E, TOPK>(logits + (size_t)t * ldl, lane, id, wv);
    if (lane < TOPK) {
        wts[(size_t)t * (TOPK + 1) + lane] = wv;
        w10[(size_t)t * TOPK + lane] = wv;
        ids_o[(size_t)t * TOPK + lane] = (int32_t)id;
    }
    if (lane == TOPK) {
        wts[(size_t)t * (TOPK + 1) + TOPK] = wv;
        sg[t] = wv;
    }
}

// ---------------------------------------------------------------- HC over T（算式同 kops/hc.cu 的 k_hc_pre / k_hc_mid / k_hc_mix），
// 給 GEMM 的輸入直接量化成 kpf_q4_gemm 的 activation（省一次 kpf_q4_qa；FWHT 後每個 warp 正好 128 個值 = 兩組）。
// pre 不寫 hn，只寫每份的 RMS 倒數 r：mix 融合在 up GEMM 的收尾（kpf_q4_hc_up，q4mm.cu），從 h、r、norm 重算 hn
constexpr int D = KOPS_D, HC = KOPS_HC, HCD = KOPS_HCD, LR = KOPS_LR;
__device__ __forceinline__ float hc_js(const float *injp, int q) {
    float t = 0;
#pragma unroll
    for (int s = 0; s < HC; s++) t += injp[s * HC + q];
    return 2.0f / (1.0f + __expf(-t / HC));
}
__global__ void __launch_bounds__(D / 4) k_hc_pre(float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj,
                                                  const float *__restrict__ w, float *__restrict__ rr, int8_t *__restrict__ q1,
                                                  int8_t *__restrict__ q2, float2 *__restrict__ sc) {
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
    const float r = rsqrtf(kops::block_sum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w, tmp) / D + KOPS_EPS);
    const float4 wv = *(const float4 *)(w + s * D + tid * 4);
    float v[4] = {__fmul_rn(__fmul_rn(a.x, r), wv.x), __fmul_rn(__fmul_rn(a.y, r), wv.y), __fmul_rn(__fmul_rn(a.z, r), wv.z),
                  __fmul_rn(__fmul_rn(a.w, r), wv.w)};
    if (tid == 0) rr[t * HC + s] = r;
    kops::fwht128_warp(v, lane);
    const int c0 = s * D + (tid >> 5) * 128 + (lane >> 4) * 64;
    kq8::qa4(v, lane, q1 + (size_t)t * HCD, q2 + (size_t)t * HCD, c0, sc + (size_t)t * (HCD / 64) + c0 / 64);
}
__global__ void __launch_bounds__(LR / 4) k_hc_mid(const float *__restrict__ tt, int ldt, const float *__restrict__ raw, int ldraw,
                                                   int8_t *__restrict__ q1, int8_t *__restrict__ q2, float2 *__restrict__ sc,
                                                   float *__restrict__ inj) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const float *tp = tt + (size_t)t * ldt + tid * 4;
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; k++) v[k] = kops::silu(tp[k] / HC);
    kops::fwht128_warp(v, lane);
    const int c0 = (tid >> 5) * 128 + (lane >> 4) * 64;
    kq8::qa4(v, lane, q1 + (size_t)t * LR, q2 + (size_t)t * LR, c0, sc + (size_t)t * (LR / 64) + c0 / 64);
    if (inj && tid < HC * HC) inj[t * HC * HC + tid] = tid < HC ? raw[(size_t)t * ldraw + tid] : 0.0f;
}
// mix 之後（x 由 kpf_q4_hc_up 算好）：FWHT-128 後量化（同 k_hc_pre 的寫法）
__global__ void __launch_bounds__(64) k_hc_post(const float *__restrict__ x, int8_t *__restrict__ q1, int8_t *__restrict__ q2,
                                                float2 *__restrict__ sc) {
    const int t = blockIdx.y, lane = threadIdx.x & 31, i0 = (blockIdx.x * 2 + (threadIdx.x >> 5)) * 128 + lane * 4;
    const size_t o = (size_t)t * D + i0;
    const float4 a = *(const float4 *)(x + o);
    float m[4] = {a.x, a.y, a.z, a.w};
    kops::fwht128_warp(m, lane);
    const int c0 = (blockIdx.x * 2 + (threadIdx.x >> 5)) * 128 + (lane >> 4) * 64;
    kq8::qa4(m, lane, q1 + (size_t)t * D, q2 + (size_t)t * D, c0, sc + (size_t)t * (D / 64) + c0 / 64);
}

// ---------------------------------------------------------------- PLE over T（算式同 kops/ple.cu 的 ple_body，逐位元相同）
// 1. k_ple_a：grid (HC, T) × 1024（同 kops 的 block 大小：block_sum 的加總順序一樣），每個 (t, 流) 算 cn（x）與 hv + gated，
//    hv + gated 先寫回 h、cn 寫到 cn [T][HCD]
// 2. k_ple_c：conv1d（kernel 4、dilation 3：x_t、x_{t−3}、x_{t−6}、x_{t−9}，t < 0 的從狀態讀）→ h += silu(o)；
// 3. k_ple_st：狀態 = 最後 9 個 cn（T < 9 時前面接舊狀態）
constexpr int PT = 1024, PJ = (D + PT - 1) / PT;
__global__ void __launch_bounds__(PT) k_ple_a(float *__restrict__ h, const float *__restrict__ key, const float *__restrict__ val, kops_w nk,
                                              kops_w nq, kops_w nc, float *__restrict__ cn) {
    __shared__ float tmp[32];
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    float kv[PJ], hv[PJ], vv[PJ];
    float sk = 0, sh = 0;
#pragma unroll
    for (int j = 0; j < PJ; j++) {
        const int i = tid + j * PT;
        kv[j] = hv[j] = vv[j] = 0;
        if (i < D) {
            kv[j] = key[(size_t)t * HCD + s * D + i];
            hv[j] = h[(size_t)t * HCD + s * D + i];
            vv[j] = val[(size_t)t * D + i];
            sk = __fmaf_rn(kv[j], kv[j], sk);
            sh = __fmaf_rn(hv[j], hv[j], sh);
        }
    }
    const float rk = rsqrtf(kops::block_sum(sk, tmp) / D + KOPS_EPS), rq = rsqrtf(kops::block_sum(sh, tmp) / D + KOPS_EPS);
    float dot = 0;
#pragma unroll
    for (int j = 0; j < PJ; j++) {
        const int i = tid + j * PT;
        if (i < D)
            dot = __fmaf_rn(__fmul_rn(__fmul_rn(kv[j], rk), kops::ldw(nk, s * D + i)), __fmul_rn(__fmul_rn(hv[j], rq), kops::ldw(nq, s * D + i)),
                            dot);
    }
    float g = kops::block_sum(dot, tmp) / sqrtf((float)D);
    g = __fmul_rn(sqrtf(fmaxf(fabsf(g), 1e-6f)), (g > 0 ? 1.0f : g < 0 ? -1.0f : 0.0f));
    const float sg = kops::sigm(g);
    float sgt = 0;
#pragma unroll
    for (int j = 0; j < PJ; j++) { vv[j] = __fmul_rn(vv[j], sg); sgt = __fmaf_rn(vv[j], vv[j], sgt); }
    const float rc = rsqrtf(kops::block_sum(sgt, tmp) / D + KOPS_EPS);
#pragma unroll
    for (int j = 0; j < PJ; j++) {
        const int i = tid + j * PT;
        if (i >= D) continue;
        const size_t c = (size_t)t * HCD + s * D + i;
        cn[c] = __fmul_rn(__fmul_rn(vv[j], rc), kops::ldw(nc, s * D + i));
        h[c] = __fadd_rn(hv[j], vv[j]);
    }
}
__device__ __forceinline__ void ple_conv(float *he, int t, int c, const float *__restrict__ cn, const float *__restrict__ st, const kops_w &cw) {
    auto xa = [&](int u) { return u >= 0 ? cn[(size_t)u * HCD + c] : st[(9 + u) * HCD + c]; }; // u ≥ −9
    const float o = __fmaf_rn(kops::ldw(cw, c * 4 + 3), xa(t), __fmaf_rn(kops::ldw(cw, c * 4 + 2), xa(t - 3),
                              __fmaf_rn(kops::ldw(cw, c * 4 + 1), xa(t - 6), __fmul_rn(kops::ldw(cw, c * 4), xa(t - 9)))));
    *he = __fadd_rn(*he, kops::silu(o));
}
__global__ void __launch_bounds__(256) k_ple_c(int T, float *__restrict__ h, const float *__restrict__ cn, const float *__restrict__ st, kops_w cw) {
    const size_t e = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (e >= (size_t)T * HCD) return;
    ple_conv(h + e, (int)(e / HCD), (int)(e % HCD), cn, st, cw);
}
// 多序列（kpf_ms_ple）：第 e / HCD 列屬於序列 rs[…]，時間從那個序列的第 0 列起算、t < 0 讀它自己的狀態
__global__ void __launch_bounds__(256) k_ple_c_ms(int T, const kpf_mseq *__restrict__ sq, const int32_t *__restrict__ rs, float *__restrict__ h,
                                                  const float *__restrict__ cn, kops_w cw) {
    const size_t e = (size_t)blockIdx.x * 256 + threadIdx.x;
    if (e >= (size_t)T * HCD) return;
    const int r = (int)(e / HCD);
    const kpf_mseq *s = sq + rs[r];
    ple_conv(h + e, r - s->r0, (int)(e % HCD), cn + (size_t)s->r0 * HCD, s->plest, cw);
}
__global__ void __launch_bounds__(256) k_ple_st(int T, const float *__restrict__ cn, float *__restrict__ st) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= HCD) return;
    float v[9];
#pragma unroll
    for (int q = 0; q < 9; q++) {
        const int u = T - 9 + q;
        v[q] = u >= 0 ? cn[(size_t)u * HCD + c] : st[(9 + u) * HCD + c];
    }
#pragma unroll
    for (int q = 0; q < 9; q++) st[q * HCD + c] = v[q];
}
// 多序列：grid (HCD / 256, 份數)，第 y 份 = 序列 j.seq 前 j.a1 個 token 之後的狀態寫到 j.dst（段中檢查點 a1 ≥ 9 不讀舊狀態，
// 所以跟就地更新 plest 的那份同一次 launch 做也沒有先後問題）
__global__ void __launch_bounds__(256) k_ple_st_ms(const kpf_mseq *__restrict__ sq, const kpf_msst *__restrict__ js, const float *__restrict__ cn) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= HCD) return;
    const kpf_msst j = js[blockIdx.y];
    const kpf_mseq *s = sq + j.seq;
    const float *st = s->plest, *cs = cn + (size_t)s->r0 * HCD;
    float v[9];
#pragma unroll
    for (int q = 0; q < 9; q++) {
        const int u = j.a1 - 9 + q;
        v[q] = u >= 0 ? cs[(size_t)u * HCD + c] : st[(9 + u) * HCD + c];
    }
#pragma unroll
    for (int q = 0; q < 9; q++) j.dst[q * HCD + c] = v[q];
}

// router logits，FP32（x FP32 × BF16 權重、FP32 累加）：選 expert 是離散的，FP16 activation 的誤差會換掉排名接近的 expert。
// T 大時（> 1536）：grid 的 x 是列塊（N 方向先走：同一批 128 個 token 的 ⌈N / 64⌉ 個 block 相鄰，x 從 DRAM 只讀一次），
// 128 token × 64 列一個 block，每個 thread 8 × 4 個輸出（shared 轉置成 [k][t]、[k][n] FP32）；K 每段 16，下一段先讀進暫存器
// （float4 / uint4）再寫進另一份 shared，一段一次 barrier。每個輸出 acc = fmaf(x[k], w[k], acc)，k 由 0 依序（同下面的 k_rt_lg）。
// GB10 冷 L2（N 257、K 2048）：T 4096 553 → 391–405 µs、T 8192 1132–1215 → 680 µs；T 1792 / 2048 比 k_rt_lg 快 12–20%，T ≤ 1536 慢
__global__ void __launch_bounds__(256) k_rt_big(int T, int N, int K, const float *__restrict__ x, const __nv_bfloat16 *__restrict__ W,
                                               float *__restrict__ y, int ldy) {
    constexpr int TT = 8, BT = 16 * TT, BN = 64, BK = 16, XV = BT * BK / 4 / 256; // XV：每個 thread 每段的 x float4 數
    __shared__ __align__(16) float xs[2][BK][BT + 4], ws[2][BK][BN + 4];
    const int n0 = blockIdx.x * BN, t0 = blockIdx.y * BT, tid = threadIdx.x, tr = (tid >> 4) * TT, nr = (tid & 15) * 4;
    float4 xv[XV];
    uint4 wv;
    auto ld = [&](int k0) {
#pragma unroll
        for (int v = 0; v < XV; v++) {
            const int i = tid + v * 256, t = i >> 2, c = i & 3; // 列 t 的第 c 個 float4
            xv[v] = t0 + t < T ? *(const float4 *)(x + (size_t)(t0 + t) * K + k0 + 4 * c) : make_float4(0.f, 0.f, 0.f, 0.f);
        }
        if (tid < BN * 2) { // 列 tid / 2 的第 tid & 1 個 uint4（8 個 BF16）
            const int n = tid >> 1;
            wv = n0 + n < N ? *(const uint4 *)(W + (size_t)(n0 + n) * K + k0 + 8 * (tid & 1)) : make_uint4(0, 0, 0, 0);
        }
    };
    auto st = [&](int b) {
#pragma unroll
        for (int v = 0; v < XV; v++) {
            const int i = tid + v * 256, t = i >> 2, c = i & 3;
            xs[b][4 * c][t] = xv[v].x, xs[b][4 * c + 1][t] = xv[v].y, xs[b][4 * c + 2][t] = xv[v].z, xs[b][4 * c + 3][t] = xv[v].w;
        }
        if (tid < BN * 2) {
            const int n = tid >> 1, k = 8 * (tid & 1);
            const uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (int q = 0; q < 4; q++) ws[b][k + 2 * q][n] = __uint_as_float(u[q] << 16), ws[b][k + 2 * q + 1][n] = __uint_as_float(u[q] & 0xffff0000u);
        }
    };
    float acc[TT][4] = {};
    ld(0);
    st(0);
    __syncthreads();
    const int nk = K / BK;
    for (int q = 0; q < nk; q++) {
        const int b = q & 1;
        if (q + 1 < nk) ld((q + 1) * BK);
#pragma unroll
        for (int k = 0; k < BK; k++) {
            float a[TT], c[4];
#pragma unroll
            for (int i = 0; i < TT; i += 4) {
                const float4 v = *(const float4 *)&xs[b][k][tr + i];
                a[i] = v.x, a[i + 1] = v.y, a[i + 2] = v.z, a[i + 3] = v.w;
            }
            const float4 w4 = *(const float4 *)&ws[b][k][nr];
            c[0] = w4.x, c[1] = w4.y, c[2] = w4.z, c[3] = w4.w;
#pragma unroll
            for (int i = 0; i < TT; i++)
#pragma unroll
                for (int j = 0; j < 4; j++) acc[i][j] = fmaf(a[i], c[j], acc[i][j]);
        }
        if (q + 1 < nk) st(b ^ 1); // 另一份：它上一次被讀是在上一段，那段結尾的 barrier 之前
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < TT; i++)
#pragma unroll
        for (int j = 0; j < 4; j++)
            if (t0 + tr + i < T && n0 + nr + j < N) y[(size_t)(t0 + tr + i) * ldy + n0 + nr + j] = acc[i][j];
}
// T ≤ 1536：每個輸出 acc = fmaf(x[k], w[k], acc)，k 由 0 依序到 K − 1（每個輸出的算式與順序跟 tile 怎麼切無關）。
// BT 個 token × BN 列一個 block，每個 thread TT × TN 個輸出（列 n0 + tx + (BN / TN)·j）；K 每段 BK，cp.async NS 段管線，
// shared 照 global 的排法（x [t][k] FP32、w [n][k] BF16），k 每次 4 個（x 一個 float4、w 一個 uint2，BF16 → FP32 是左移 16 位元）
__device__ __forceinline__ void rt_cp16(void *d, const void *g, bool p) {
    const unsigned sa = (unsigned)__cvta_generic_to_shared(d);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(g), "r"(p ? 16 : 0));
}
template <int BT, int BN, int TT, int TN, int BK, int NS> struct RtG {
    static constexpr int NTH = (BT / TT) * (BN / TN), XP = BK + 4, WP = BK + 8, XB = BT * XP * 4, SB = XB + BN * WP * 2, SM = SB * NS;
};
template <class G, int BT, int BN, int TT, int TN, int BK, int NS>
__global__ void __launch_bounds__(G::NTH) k_rt_lg(int T, int N, int K, const float *__restrict__ x, const __nv_bfloat16 *__restrict__ W,
                                                  float *__restrict__ y, int ldy) {
    constexpr int NTH = G::NTH, XP = G::XP, WP = G::WP, XB = G::XB, SB = G::SB, XC = BT * BK / 4, WC = BN * BK / 8;
    extern __shared__ __align__(16) unsigned char sm[];
    const int t0 = blockIdx.x * BT, n0 = blockIdx.y * BN, tid = threadIdx.x, tx = tid % (BN / TN), ty = tid / (BN / TN), nk = K / BK;
    auto issue = [&](int st, int k0) {
        float *xs = (float *)(sm + st * SB);
        uint16_t *ws = (uint16_t *)(sm + st * SB + XB);
#pragma unroll
        for (int i = tid; i < XC; i += NTH) {
            const int t = i / (BK / 4), c = (i % (BK / 4)) * 4, tg = t0 + t;
            rt_cp16(xs + t * XP + c, x + (size_t)(tg < T ? tg : T - 1) * K + k0 + c, tg < T);
        }
#pragma unroll
        for (int i = tid; i < WC; i += NTH) {
            const int n = i / (BK / 8), c = (i % (BK / 8)) * 8, ng = n0 + n;
            rt_cp16(ws + n * WP + c, (const uint16_t *)W + (size_t)(ng < N ? ng : N - 1) * K + k0 + c, ng < N);
        }
    };
    float acc[TT][TN];
#pragma unroll
    for (int i = 0; i < TT; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) acc[i][j] = 0.f;
#pragma unroll
    for (int st = 0; st < NS - 1; st++) {
        if (st < nk) issue(st, st * BK);
        asm volatile("cp.async.commit_group;\n");
    }
    for (int kb = 0; kb < nk; kb++) {
        asm volatile("cp.async.wait_group %0;\n" ::"n"(NS - 2));
        __syncthreads();
        if (kb + NS - 1 < nk) issue((kb + NS - 1) % NS, (kb + NS - 1) * BK);
        asm volatile("cp.async.commit_group;\n");
        const float *xs = (const float *)(sm + (kb % NS) * SB);
        const uint16_t *ws = (const uint16_t *)(sm + (kb % NS) * SB + XB);
#pragma unroll
        for (int kk = 0; kk < BK; kk += 4) {
            float4 a[TT];
            uint2 c[TN];
#pragma unroll
            for (int i = 0; i < TT; i++) a[i] = *(const float4 *)(xs + (ty * TT + i) * XP + kk);
#pragma unroll
            for (int j = 0; j < TN; j++) c[j] = *(const uint2 *)(ws + (tx + (BN / TN) * j) * WP + kk);
#pragma unroll
            for (int j = 0; j < TN; j++) {
                const float w0 = __uint_as_float(c[j].x << 16), w1 = __uint_as_float(c[j].x & 0xffff0000u), w2 = __uint_as_float(c[j].y << 16),
                            w3 = __uint_as_float(c[j].y & 0xffff0000u);
#pragma unroll
                for (int i = 0; i < TT; i++) {
                    acc[i][j] = fmaf(a[i].x, w0, acc[i][j]);
                    acc[i][j] = fmaf(a[i].y, w1, acc[i][j]);
                    acc[i][j] = fmaf(a[i].z, w2, acc[i][j]);
                    acc[i][j] = fmaf(a[i].w, w3, acc[i][j]);
                }
            }
        }
    }
    asm volatile("cp.async.wait_group 0;\n");
#pragma unroll
    for (int i = 0; i < TT; i++)
#pragma unroll
        for (int j = 0; j < TN; j++) {
            const int t = t0 + ty * TT + i, n = n0 + tx + (BN / TN) * j;
            if (t < T && n < N) y[(size_t)t * ldy + n] = acc[i][j];
        }
}
// DeltaNet 層的 mix 之後：k_hc_post 的量化與 in_proj_a / b（BF16 權重 × FP32 x，CUDA core）合成一個 kernel，x 只讀一次。
// a / b 每個 (token, 列) 的算式與加總順序同 kops_bf16_mv（k_bf16_mv，K = D：lane l 管每段 256 欄裡的第 8l … 8l + 7 欄，段內 8 個乘積
// 同一個式子、段間依序累加，最後 warp_sum），與 decode 的 a / b 逐位元相同；量化同 k_hc_post（逐位元相同）。
// 一個 block AB_T 個 token（x 放 shared）；a / b 的 64 列：warp w 管 8 列（w < 4：a 的第 8w …，否則 b 的第 8(w − 4) …）
constexpr int AB_T = 8;
__global__ void __launch_bounds__(256, 1) k_hc_post_ab(int T, const float *__restrict__ x, const uint16_t *__restrict__ wa,
                                                       const uint16_t *__restrict__ wb, float *__restrict__ ab, int8_t *__restrict__ q1,
                                                       int8_t *__restrict__ q2, float2 *__restrict__ sc) {
    extern __shared__ __align__(16) float xs[]; // [AB_T][D]
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, t0 = blockIdx.x * AB_T;
    const uint16_t *W = (w < 4 ? wa : wb) + (size_t)(8 * (w & 3)) * D + lane * 8;
    uint4 u[8]; // 下一段（256 欄）的權重先讀
#pragma unroll
    for (int r = 0; r < 8; r++) u[r] = __ldg((const uint4 *)(W + (size_t)r * D));
#pragma unroll // 展開：T = 8192 時整個 kernel 0.73 → 0.62 ms（實測）
    for (int i = tid; i < AB_T * D / 4; i += 256) {
        const int t = i / (D / 4), c = i % (D / 4);
        ((float4 *)xs)[i] = t0 + t < T ? *(const float4 *)(x + (size_t)(t0 + t) * D + c * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
#pragma unroll 1
    for (int j = w; j < AB_T * (D / 128); j += 8) { // FWHT-128(x) 的量化：warp w 做第 j 個 (token, 128 欄)
        const int t = j / (D / 128), k = j % (D / 128);
        if (t0 + t >= T) break;
        const float4 a4 = ((const float4 *)(xs + t * D + k * 128))[lane];
        float m[4] = {a4.x, a4.y, a4.z, a4.w};
        kops::fwht128_warp(m, lane);
        const int c0 = k * 128 + (lane >> 4) * 64;
        kq8::qa4(m, lane, q1 + (size_t)(t0 + t) * D, q2 + (size_t)(t0 + t) * D, c0, sc + (size_t)(t0 + t) * (D / 64) + c0 / 64);
    }
    float acc[8][AB_T];
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int t = 0; t < AB_T; t++) acc[r][t] = 0;
#pragma unroll 1
    for (int c = 0; c < D / 256; c++) {
        float v[8][8];
#pragma unroll
        for (int r = 0; r < 8; r++) kops::bf8(u[r], v[r]);
        if (c + 1 < D / 256)
#pragma unroll
            for (int r = 0; r < 8; r++) u[r] = __ldg((const uint4 *)(W + (size_t)r * D + (c + 1) * 256));
#pragma unroll
        for (int t = 0; t < AB_T; t++) {
            const float4 *xp = (const float4 *)(xs + t * D + c * 256 + lane * 8);
            const float4 x0 = xp[0], x1 = xp[1];
#pragma unroll
            for (int r = 0; r < 8; r++)
                acc[r][t] += v[r][0] * x0.x + v[r][1] * x0.y + v[r][2] * x0.z + v[r][3] * x0.w + v[r][4] * x1.x + v[r][5] * x1.y + v[r][6] * x1.z +
                             v[r][7] * x1.w;
        }
    }
    float *yo = ab + (w < 4 ? 0 : 32) + 8 * (w & 3);
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int t = 0; t < AB_T; t++) {
            const float y = kops::warp_sum(acc[r][t]);
            if (lane == ((r * AB_T + t) & 31) && t0 + t < T) yo[(size_t)(t0 + t) * 64 + r] = y;
        }
}
// GGUF（q / k / v、qkv / z、shared g / u、MoE 是原始基底的 Q8_0）：k_hc_post / k_hc_post_ab 的不旋轉版，x 直接量化
// q2 = NULL：不寫兩片；q1s 不是 NULL：另寫單片（kq8::qa4_one）到 q1s / scs
__global__ void __launch_bounds__(64) k_hc_post_nr(const float *__restrict__ x, int8_t *__restrict__ q1, int8_t *__restrict__ q2,
                                                   float2 *__restrict__ sc, int8_t *__restrict__ q1s, float2 *__restrict__ scs) {
    const int t = blockIdx.y, lane = threadIdx.x & 31, i0 = (blockIdx.x * 2 + (threadIdx.x >> 5)) * 128 + lane * 4;
    const float4 a = *(const float4 *)(x + (size_t)t * D + i0);
    float m[4] = {a.x, a.y, a.z, a.w};
    const int c0 = (blockIdx.x * 2 + (threadIdx.x >> 5)) * 128 + (lane >> 4) * 64;
    if (q2) kq8::qa4(m, lane, q1 + (size_t)t * D, q2 + (size_t)t * D, c0, sc + (size_t)t * (D / 64) + c0 / 64);
    if (q1s) kq8::qa4m(m, lane, q1s + (size_t)t * D, nullptr, c0, scs + (size_t)t * (D / 64) + c0 / 64);
}
__global__ void __launch_bounds__(256, 1) k_hc_post_ab_nr(int T, const float *__restrict__ x, const uint16_t *__restrict__ wa,
                                                          const uint16_t *__restrict__ wb, float *__restrict__ ab, int8_t *__restrict__ q1,
                                                          int8_t *__restrict__ q2, float2 *__restrict__ sc, int8_t *__restrict__ q1s,
                                                          float2 *__restrict__ scs) {
    extern __shared__ __align__(16) float xs[]; // [AB_T][D]
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, t0 = blockIdx.x * AB_T;
    const uint16_t *W = (w < 4 ? wa : wb) + (size_t)(8 * (w & 3)) * D + lane * 8;
    uint4 u[8];
#pragma unroll
    for (int r = 0; r < 8; r++) u[r] = __ldg((const uint4 *)(W + (size_t)r * D));
#pragma unroll
    for (int i = tid; i < AB_T * D / 4; i += 256) {
        const int t = i / (D / 4), c = i % (D / 4);
        ((float4 *)xs)[i] = t0 + t < T ? *(const float4 *)(x + (size_t)(t0 + t) * D + c * 4) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
#pragma unroll 1
    for (int j = w; (q2 || q1s) && j < AB_T * (D / 128); j += 8) { // q2、q1s 都 NULL：只算 a / b（kpf_q8_hc_ab）
        const int t = j / (D / 128), k = j % (D / 128);
        if (t0 + t >= T) break;
        const float4 a4 = ((const float4 *)(xs + t * D + k * 128))[lane];
        float m[4] = {a4.x, a4.y, a4.z, a4.w};
        const int c0 = k * 128 + (lane >> 4) * 64;
        if (q2) kq8::qa4(m, lane, q1 + (size_t)(t0 + t) * D, q2 + (size_t)(t0 + t) * D, c0, sc + (size_t)(t0 + t) * (D / 64) + c0 / 64);
        if (q1s) kq8::qa4m(m, lane, q1s + (size_t)(t0 + t) * D, nullptr, c0, scs + (size_t)(t0 + t) * (D / 64) + c0 / 64);
    }
    float acc[8][AB_T];
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int t = 0; t < AB_T; t++) acc[r][t] = 0;
#pragma unroll 1
    for (int c = 0; c < D / 256; c++) {
        float v[8][8];
#pragma unroll
        for (int r = 0; r < 8; r++) kops::bf8(u[r], v[r]);
        if (c + 1 < D / 256)
#pragma unroll
            for (int r = 0; r < 8; r++) u[r] = __ldg((const uint4 *)(W + (size_t)r * D + (c + 1) * 256));
#pragma unroll
        for (int t = 0; t < AB_T; t++) {
            const float4 *xp = (const float4 *)(xs + t * D + c * 256 + lane * 8);
            const float4 x0 = xp[0], x1 = xp[1];
#pragma unroll
            for (int r = 0; r < 8; r++)
                acc[r][t] += v[r][0] * x0.x + v[r][1] * x0.y + v[r][2] * x0.z + v[r][3] * x0.w + v[r][4] * x1.x + v[r][5] * x1.y + v[r][6] * x1.z +
                             v[r][7] * x1.w;
        }
    }
    float *yo = ab + (w < 4 ? 0 : 32) + 8 * (w & 3);
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int t = 0; t < AB_T; t++) {
            const float y = kops::warp_sum(acc[r][t]);
            if (lane == ((r * AB_T + t) & 31) && t0 + t < T) yo[(size_t)(t0 + t) * 64 + r] = y;
        }
}
} // namespace kq4

extern "C" int kpf_q4_router_sel(kpf_stream s, int T, const float *logits, int ldl, int32_t *ids, float *wts, float *w10, float *sg) {
    if (T < 1 || ldl < kq4::E + 1) return KPF_EARG;
    kq4::k_router_sel<<<(T + 7) / 8, 256, 0, (cudaStream_t)s>>>(T, logits, ldl, ids, wts, w10, sg);
    return (int)cudaGetLastError();
}

// qa：kpf_q4_qa_bytes(T, K) 的 buffer（256 位元組對齊），*a 填好
static bool qa_out(void *qa, int T, int K, int8_t *&q1, int8_t *&q2, float2 *&sc, kpf_q4a *a) {
    if (((uintptr_t)qa & 255) || !a) return false;
    kq8::qa_carve(qa, T, K, q1, q2, sc);
    *a = (kpf_q4a){q1, q2, sc, T, K};
    return true;
}
extern "C" int kpf_q4_hc_pre(kpf_stream s, int T, float *h, const float *out, const float *inj, const float *norm, float *r, void *qa, kpf_q4a *a) {
    int8_t *q1, *q2;
    float2 *sc;
    if (T < 1 || !qa_out(qa, T, KOPS_HCD, q1, q2, sc, a)) return KPF_EARG;
    kq4::k_hc_pre<<<dim3(KOPS_HC, T), KOPS_D / 4, 0, (cudaStream_t)s>>>(h, out, inj, norm, r, q1, q2, sc);
    return (int)cudaGetLastError();
}
extern "C" int kpf_q4_hc_mid(kpf_stream s, int T, const float *t, int ldt, const float *raw, int ldraw, void *qa, kpf_q4a *a, float *inj) {
    int8_t *q1, *q2;
    float2 *sc;
    if (T < 1 || !qa_out(qa, T, KOPS_LR, q1, q2, sc, a)) return KPF_EARG;
    kq4::k_hc_mid<<<T, KOPS_LR / 4, 0, (cudaStream_t)s>>>(t, ldt, raw, ldraw, q1, q2, sc, inj);
    return (int)cudaGetLastError();
}
extern "C" int kpf_q4_hc_post(kpf_stream s, int T, const float *x, const void *wa, const void *wb, float *ab, void *qa, kpf_q4a *a) {
    int8_t *q1, *q2;
    float2 *sc;
    if (T < 1 || !qa_out(qa, T, KOPS_D, q1, q2, sc, a)) return KPF_EARG;
    if (!wa) {
        kq4::k_hc_post<<<dim3(KOPS_D / 256, T), 64, 0, (cudaStream_t)s>>>(x, q1, q2, sc);
        return (int)cudaGetLastError();
    }
    if (!wb || !ab || ((uintptr_t)x & 15) || (((uintptr_t)wa | (uintptr_t)wb) & 15)) return KPF_EARG;
    constexpr int smem = kq4::AB_T * KOPS_D * 4;
    static bool init = false;
    if (!init) {
        const cudaError_t e = cudaFuncSetAttribute(kq4::k_hc_post_ab, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) return (int)e;
        init = true;
    }
    kq4::k_hc_post_ab<<<(T + kq4::AB_T - 1) / kq4::AB_T, 256, smem, (cudaStream_t)s>>>(T, x, (const uint16_t *)wa, (const uint16_t *)wb, ab,
                                                                                       q1, q2, sc);
    return (int)cudaGetLastError();
}
extern "C" int kpf_q4_ple(kpf_stream s, int T, float *h, const float *key, const float *val, kops_w nk, kops_w nq, kops_w nc, kops_w conv_w,
                          float *st, float *cn) {
    if (T < 1) return KPF_EARG;
    const cudaStream_t cs = (cudaStream_t)s;
    kq4::k_ple_a<<<dim3(KOPS_HC, T), kq4::PT, 0, cs>>>(h, key, val, nk, nq, nc, cn);
    const size_t ne = (size_t)T * KOPS_HCD;
    kq4::k_ple_c<<<(unsigned)((ne + 255) / 256), 256, 0, cs>>>(T, h, cn, st, conv_w);
    kq4::k_ple_st<<<(KOPS_HCD + 255) / 256, 256, 0, cs>>>(T, cn, st);
    return (int)cudaGetLastError();
}
// 多序列（kpf_ms.h）：k_ple_a 每列獨立，T 列一次；conv 與狀態依表查序列
extern "C" int kpf_ms_ple(kpf_stream s, const kpf_ms *m, float *h, const float *key, const float *val, kops_w nk, kops_w nq, kops_w nc, kops_w conv_w,
                          float *cn) {
    const cudaStream_t cs = (cudaStream_t)s;
    kq4::k_ple_a<<<dim3(KOPS_HC, m->T), kq4::PT, 0, cs>>>(h, key, val, nk, nq, nc, cn);
    kq4::k_ple_c_ms<<<(unsigned)(((size_t)m->T * KOPS_HCD + 255) / 256), 256, 0, cs>>>(m->T, m->sq, m->rs, h, cn, conv_w);
    kq4::k_ple_st_ms<<<dim3((KOPS_HCD + 255) / 256, m->nst), 256, 0, cs>>>(m->sq, m->st, cn);
    return (int)cudaGetLastError();
}
template <int BT, int BN, int TT, int TN, int BK, int NS>
static int rt_launch(cudaStream_t s, int T, int N, int K, const float *x, const __nv_bfloat16 *W, float *y, int ldy) {
    using G = kq4::RtG<BT, BN, TT, TN, BK, NS>;
    static bool init = false;
    if (!init) {
        const cudaError_t e = cudaFuncSetAttribute(kq4::k_rt_lg<G, BT, BN, TT, TN, BK, NS>, cudaFuncAttributeMaxDynamicSharedMemorySize, G::SM);
        if (e != cudaSuccess) return (int)e;
        init = true;
    }
    kq4::k_rt_lg<G, BT, BN, TT, TN, BK, NS><<<dim3((T + BT - 1) / BT, (N + BN - 1) / BN), G::NTH, G::SM, s>>>(T, N, K, x, W, y, ldy);
    return (int)cudaGetLastError();
}
// kernel 與 tile 依 T 選（GB10 上 N = 257、K = 2048，在 prefill forward 裡逐 T 實測取最快的）：結果與怎麼切無關，逐位元相同
extern "C" int kpf_q4_router_logits(kpf_stream s, int T, int N, int K, const float *x, const void *w_bf16, float *y, int ldy) {
    if (T < 1 || N < 1 || K < 128 || K % 128 || ldy < N || (((uintptr_t)x | (uintptr_t)w_bf16) & 15)) return KPF_EARG;
    const cudaStream_t cs = (cudaStream_t)s;
    const __nv_bfloat16 *W = (const __nv_bfloat16 *)w_bf16;
    if (T <= 64) return rt_launch<16, 32, 2, 1, 64, 3>(cs, T, N, K, x, W, y, ldy);
    if (T <= 320) return rt_launch<32, 32, 4, 2, 64, 3>(cs, T, N, K, x, W, y, ldy);
    if (T <= 1536) return rt_launch<32, 32, 4, 2, 32, 4>(cs, T, N, K, x, W, y, ldy);
    kq4::k_rt_big<<<dim3((N + 63) / 64, (T + 127) / 128), 256, 0, cs>>>(T, N, K, x, W, y, ldy);
    return (int)cudaGetLastError();
}

extern "C" int kpf_q8_hc_post(kpf_stream s, int T, const float *x, const void *wa, const void *wb, float *ab, void *qa, kpf_q4a *a) {
    return kpf_q8_hc_post2(s, T, x, wa, wb, ab, qa, a, nullptr, nullptr);
}
// qa 不是 NULL：兩片寫到 qa（*a）；qa1 不是 NULL：單片寫到 qa1（*a1，q2 = NULL）；兩個都給時一次寫兩種
extern "C" int kpf_q8_hc_post2(kpf_stream s, int T, const float *x, const void *wa, const void *wb, float *ab, void *qa, kpf_q4a *a, void *qa1, kpf_q4a *a1) {
    int8_t *q1 = nullptr, *q2 = nullptr, *q1s = nullptr, *qx;
    float2 *sc = nullptr, *scs = nullptr;
    if (T < 1 || (!qa && !qa1) || ((uintptr_t)x & 15)) return KPF_EARG;
    if (qa && !qa_out(qa, T, KOPS_D, q1, q2, sc, a)) return KPF_EARG;
    if (qa1) {
        if (!a1 || !qa_out(qa1, T, KOPS_D, q1s, qx, scs, a1)) return KPF_EARG;
        a1->q2 = nullptr;
    }
    if (!wa) {
        kq4::k_hc_post_nr<<<dim3(KOPS_D / 256, T), 64, 0, (cudaStream_t)s>>>(x, q1, q2, sc, q1s, scs);
        return (int)cudaGetLastError();
    }
    if (!wb || !ab || (((uintptr_t)wa | (uintptr_t)wb) & 15)) return KPF_EARG;
    constexpr int smem = kq4::AB_T * KOPS_D * 4;
    static bool init = false;
    if (!init) {
        const cudaError_t e = cudaFuncSetAttribute(kq4::k_hc_post_ab_nr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) return (int)e;
        init = true;
    }
    kq4::k_hc_post_ab_nr<<<(T + kq4::AB_T - 1) / kq4::AB_T, 256, smem, (cudaStream_t)s>>>(T, x, (const uint16_t *)wa, (const uint16_t *)wb, ab,
                                                                                          q1, q2, sc, q1s, scs);
    return (int)cudaGetLastError();
}

extern "C" int kpf_q8_hc_ab(kpf_stream s, int T, const float *x, const void *wa, const void *wb, float *ab) {
    if (T < 1 || !x || !wa || !wb || !ab || (((uintptr_t)x | (uintptr_t)wa | (uintptr_t)wb) & 15)) return KPF_EARG;
    constexpr int smem = kq4::AB_T * KOPS_D * 4;
    static bool init = false;
    if (!init) {
        const cudaError_t e = cudaFuncSetAttribute(kq4::k_hc_post_ab_nr, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) return (int)e;
        init = true;
    }
    kq4::k_hc_post_ab_nr<<<(T + kq4::AB_T - 1) / kq4::AB_T, 256, smem, (cudaStream_t)s>>>(T, x, (const uint16_t *)wa, (const uint16_t *)wb, ab,
                                                                                          nullptr, nullptr, nullptr, nullptr, nullptr);
    return (int)cudaGetLastError();
}
