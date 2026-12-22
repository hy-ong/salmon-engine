// qwenark kpf：Strata S_K 權重的精確 INT8 GEMM（kpf_q4.h 的 kpf_q4_qa / kpf_q4_gemm；主迴圈與做法見 q4mm.cuh）。
#include <cuda.h>
#include "kpf_q4.h"
#include "q4mm.cuh"
#include "../kops/common.cuh"
#include <type_traits>

namespace kq8 {

// ---------------------------------------------------------------- activation：每個 warp 128 個值（兩組；lane l 持有第 4l … 4l + 3 個）
// SILU = false：x 原樣；true：先算 silu(x)·u 再 FWHT-128（同 kops_silu_mul_fwht；u 的列距同 x）
template <bool SILU>
__global__ void __launch_bounds__(256) k_qa(const float *__restrict__ x, const float *__restrict__ u, int ldx, int K, long nw,
                                            int8_t *__restrict__ q1, int8_t *__restrict__ q2, float2 *__restrict__ sc) {
    const long wi = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (wi >= nw) return;
    const int lane = threadIdx.x & 31, wpr = K >> 7;
    const long t = wi / wpr;
    const int c0 = (int)(wi - t * wpr) * 128 + (lane >> 4) * 64;
    const float4 a = *(const float4 *)(x + t * ldx + c0 + (lane & 15) * 4);
    float v[4] = {a.x, a.y, a.z, a.w};
    if (SILU) {
        const float4 b = *(const float4 *)(u + t * ldx + c0 + (lane & 15) * 4);
        v[0] = __fmul_rn(kops::silu(v[0]), b.x); v[1] = __fmul_rn(kops::silu(v[1]), b.y);
        v[2] = __fmul_rn(kops::silu(v[2]), b.z); v[3] = __fmul_rn(kops::silu(v[3]), b.w);
    }
    if (SILU) kops::fwht128_warp(v, lane);
    qa4(v, lane, q1 + t * K, q2 + t * K, c0, sc + t * (K / 64) + c0 / 64);
}

// 不旋轉版（GGUF：shared expert 的 down 是原始基底的 Q8_0）：silu(g)·u（同 k_qa<true> 的式子）直接量化。
// DC：讀完就把 x、u 這兩段（各 4 條 128 B line，每 8 個 lane 一條）從 L2 丟掉、不寫回（呼叫端保證之後不再讀）
template <bool DC = false>
__global__ void __launch_bounds__(256) k_qa_silu_nr(const float *__restrict__ x, const float *__restrict__ u, int ldx, int K, long nw,
                                                    int8_t *__restrict__ q1, int8_t *__restrict__ q2, float2 *__restrict__ sc) {
    const long wi = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (wi >= nw) return;
    const int lane = threadIdx.x & 31, wpr = K >> 7;
    const long t = wi / wpr;
    const int c0 = (int)(wi - t * wpr) * 128 + (lane >> 4) * 64;
    const float4 a = *(const float4 *)(x + t * ldx + c0 + (lane & 15) * 4), b = *(const float4 *)(u + t * ldx + c0 + (lane & 15) * 4);
    float v[4] = {__fmul_rn(kops::silu(a.x), b.x), __fmul_rn(kops::silu(a.y), b.y), __fmul_rn(kops::silu(a.z), b.z), __fmul_rn(kops::silu(a.w), b.w)};
    if constexpr (DC) {
        __syncwarp(); // 整個 warp 都讀完這幾條 line 才丟
        if (!(lane & 7)) {
            kmma::discard_l2(x + t * ldx + c0 + (lane & 15) * 4);
            kmma::discard_l2(u + t * ldx + c0 + (lane & 15) * 4);
        }
    }
    qa4m(v, lane, q1 + t * K, q2 ? q2 + t * K : nullptr, c0, sc + t * (K / 64) + c0 / 64);
}

// ---------------------------------------------------------------- dense GEMM：y [T][ldy] 的前 N 行 = W · a
// CTA 依 token tile 先走（GM 個一組）：同一組的 activation 留在 L2，權重每列每組只從 DRAM 讀一次。
// tile：預設 128 × 128（16 warp）。這個 tile 的 CTA 不到 SM 數的 3/4 時（N 小、T 小，例如 HC 的 di：N 260、K 8192，T 600 只有 15 個），
// 改用第一個 CTA 數在 [SM 數的 3/4, 一波] 之間的小 tile（128 × 64、128 × 32、64 × 32）：每個 CTA 的步數不變、每步短，用到的 SM 多；
// 都不到 SM 數的 3/4 時用一波放得下、CTA 最多的那個。T 更小時（S8_K）改用 k_sk（K 分給 8 個 warp，見下）。
// 每個元素的運算（每 64 個 K 的整數和、依序 fmaf）跟 tile 大小、用哪個 kernel 無關，結果逐位元相同
constexpr int GM = 16;
// GGUF Q8_0 的分組：4 個 token tile 一組。GB10 冷 L2（exp-gemm）：一波 48 個 CTA = 4 個 token tile × 12 個列塊，activation 少、L2 留得住；
// out（K 4096）T 4096 1285 → 1151 µs、z T 4096 1293 → 1207、qkv T 4096 2475 → 2347；T ≤ 1024 持平。GM 2 對 qkv 慢 10%
constexpr int GM_Q8 = 4;
using G64 = Geo<128, 64, 256, 3>;
using G32 = Geo<128, 32, 256, 3>;
using G16 = Geo<64, 32, 128, 3>;
template <int C, int MODE, class G, bool ONE = false>
__global__ void __launch_bounds__(G::NTH, 512 / G::NTH) k_gemm(const int8_t *__restrict__ q1, const int8_t *__restrict__ q2,
                                                               const float2 *__restrict__ sc, int T, int K, const uint8_t *__restrict__ W,
                                                               size_t rb, int N, float *__restrict__ y, int ldy, const float *__restrict__ g) {
    extern __shared__ __align__(16) uint8_t sm[];
    constexpr int BM = G::BM, BN = G::BN, MW = G::MW, gm = is_q8<C> ? GM_Q8 : GM;
    const int nM = (T + BM - 1) / BM, nN = (N + BN - 1) / BN, pid = blockIdx.x;
    const int per = gm * nN, grp = pid / per, m0t = grp * gm, gs = nM - m0t < gm ? nM - m0t : gm;
    const int mt_ = m0t + (pid % per) % gs, nt_ = (pid % per) / gs;
    const int m0 = mt_ * BM, n0 = nt_ * BN;
    const Tile tl = {q1, q2, sc, nullptr, m0, T - m0 < BM ? T - m0 : BM, W, rb, n0, N - n0 < BN ? N - n0 : BN, 0, K};
    float acc[MW][4][4];
    mainloop<C, G, false, NoEpi, 0, ONE>(tl, sm, acc);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gq = lane >> 2, tq = lane & 3, wm = warp / G::WN, wn = warp % G::WN;
#pragma unroll
    for (int mt = 0; mt < MW; mt++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int i = wm * 16 * MW + mt * 16 + gq + 8 * h;
            if (i >= tl.mn) continue;
            const int t = m0 + i;
            float *yr = y + (size_t)t * ldy + n0;
            const float gv = MODE == KPF_GM_ROWS ? g[t] : 1.f;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int c = wn * 32 + nt * 8 + 2 * tq;
                if (c >= tl.nn) continue;
                float2 v = make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
                if (MODE == KPF_GM_F16) { *(__half2 *)((__half *)y + (size_t)t * ldy + n0 + c) = __floats2half2_rn(v.x, v.y); continue; }
                if (MODE == KPF_GM_ACC) {
                    const float2 o = *(const float2 *)(yr + c);
                    v.x += o.x;
                    v.y += o.y;
                } else if (MODE == KPF_GM_ROWS) {
                    v.x *= gv;
                    v.y *= gv;
                }
                *(float2 *)(yr + c) = v;
            }
        }
}

// 這個 kernel 的 dynamic smem 上限與每個 SM 同時幾個 CTA（第一次呼叫時設定、問 runtime）
template <int C, int MODE, class G, bool ONE = false> static int prep(int *occ) {
    static int o = 0;
    if (!o) {
        const cudaError_t e = cudaFuncSetAttribute(k_gemm<C, MODE, G, ONE>, cudaFuncAttributeMaxDynamicSharedMemorySize, G::template smem<C>());
        if (e != cudaSuccess) return (int)e;
        const cudaError_t f = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, k_gemm<C, MODE, G, ONE>, G::NTH, G::template smem<C>());
        if (f != cudaSuccess) return (int)f;
        if (o < 1) o = 1;
    }
    *occ = o;
    return 0;
}
template <int C, int MODE, class G, bool ONE = false> static int launch_g(cudaStream_t s, const kpf_q4a *a, const void *W, int N, float *y, int ldy, const float *g) {
    int o;
    const int r = prep<C, MODE, G, ONE>(&o);
    if (r) return r;
    const int nM = (a->T + G::BM - 1) / G::BM, nN = (N + G::BN - 1) / G::BN;
    const size_t rb = row_bytes<C>(a->K);
    k_gemm<C, MODE, G, ONE><<<nM * nN, G::NTH, G::template smem<C>(), s>>>(a->q1, a->q2, (const float2 *)a->sc, a->T, a->K, (const uint8_t *)W, rb, N, y,
                                                                     ldy, g);
    return (int)cudaGetLastError();
}
// ---------------------------------------------------------------- 小 T（S8_K）：k_sk
// 一個 CTA 16 個 token × 16 列，8 個 warp 分 K（每段 8 組 64 個 K，warp w 算第 w 組）：每個 warp 用 mma 算自己那組的整數和
// v = 254·Σ q1·w + Σ q2·w（同 mainloop），換成 (float)v 與 sv·eff 交給 warp 0，warp 0 依組的順序做 acc = fmaf((float)v, sv·eff, acc)：
// 每個元素的算式與順序同 mainloop，逐位元相同。權重、activation 直接從 global 讀進暫存器（不經 shared 重排），每段一次 barrier
constexpr int SK_W = 8, SK_NT = 2, SK_NE = SK_NT * 4;
// 8 個位元組（第 a … a + 7 個；a 至少 2 位元組對齊：S8_K 一列 262·K/256 位元組，K = 512 時列首只有 4 位元組對齊）
__device__ __forceinline__ void sk_ld8(const uint8_t *a, uint32_t &b0, uint32_t &b1) {
    if (!((uintptr_t)a & 3)) {
        b0 = __ldg((const uint32_t *)a);
        b1 = __ldg((const uint32_t *)(a + 4));
    } else {
        const uint32_t l = __ldg((const uint16_t *)a), m = __ldg((const uint32_t *)(a + 2)), h = __ldg((const uint16_t *)(a + 6));
        b0 = l | (m << 16);
        b1 = (m >> 16) | (h << 16);
    }
}
template <int MODE>
__global__ void __launch_bounds__(32 * SK_W) k_sk(const int8_t *__restrict__ q1, const int8_t *__restrict__ q2, const float2 *__restrict__ sc,
                                                  int T, int K, const uint8_t *__restrict__ W, size_t rb, int N, float *__restrict__ y, int ldy,
                                                  const float *__restrict__ gr) {
    __shared__ float2 xb[2][SK_W - 1][SK_NE][32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, gq = lane >> 2, tq = lane & 3;
    const int ntt = (T + 15) / 16, tt = blockIdx.x % ntt, tn = blockIdx.x / ntt; // 同一組權重列的 token tile 相鄰（權重留在 L2）
    const int n0 = tn * 8 * SK_NT, m0 = tt * 16, G = K / 64;
    const uint8_t *rB[SK_NT], *rE[SK_NT][2];
#pragma unroll
    for (int nt = 0; nt < SK_NT; nt++) {
        const int nb = n0 + 8 * nt + gq;
        rB[nt] = W + (size_t)(nb < N ? nb : N - 1) * rb;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int ne = n0 + 8 * nt + 2 * tq + e;
            rE[nt][e] = W + (size_t)(ne < N ? ne : N - 1) * rb;
        }
    }
    int tr[2];
#pragma unroll
    for (int h = 0; h < 2; h++) tr[h] = m0 + gq + 8 * h < T ? m0 + gq + 8 * h : -1;
    float acc[SK_NT][4];
#pragma unroll
    for (int nt = 0; nt < SK_NT; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
    for (int c0 = 0; c0 < G; c0 += SK_W) {
        const int g = c0 + w;
        float fv[SK_NT][4], pp[SK_NT][4];
        if (g < G) {
            const int gi = g & 3;
            const size_t so = (size_t)(g >> 2) * 262;
            uint32_t bf[SK_NT][2][2];
#pragma unroll
            for (int nt = 0; nt < SK_NT; nt++)
#pragma unroll
                for (int c = 0; c < 2; c++) sk_ld8(rB[nt] + so + 6 + 64 * gi + 32 * c + 8 * tq, bf[nt][c][0], bf[nt][c][1]);
            float ef[SK_NT][2];
#pragma unroll
            for (int nt = 0; nt < SK_NT; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) { // eff = D·(u / 255)（同 mainloop，S8_K 的 hs = 1）
                    const uint8_t *p = rE[nt][e] + so;
                    const float D = __half2float(__ushort_as_half(__ldg((const unsigned short *)p)));
                    ef[nt][e] = __fmul_rn(D, __fdiv_rn((float)__ldg(p + 2 + gi), 255.f)) * 1.f;
                }
            float sv[2];
            uint32_t af[2][2][4];
#pragma unroll
            for (int h = 0; h < 2; h++) sv[h] = tr[h] >= 0 ? __ldg(&sc[(size_t)tr[h] * G + g].x) : 0.f;
#pragma unroll
            for (int sl = 0; sl < 2; sl++)
#pragma unroll
                for (int c = 0; c < 2; c++)
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const int t = tr[i & 1];
                        af[sl][c][i] = t >= 0 ? __ldg((const uint32_t *)((sl ? q2 : q1) + (size_t)t * K + 64 * g + 32 * c + 16 * (i >> 1) + 4 * tq)) : 0u;
                    }
#pragma unroll
            for (int nt = 0; nt < SK_NT; nt++) {
                int i1[4] = {0, 0, 0, 0}, i2[4] = {0, 0, 0, 0};
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    mma_ss(i1, af[0][c], bf[nt][c][0], bf[nt][c][1]);
                    mma_ss(i2, af[1][c], bf[nt][c][0], bf[nt][c][1]);
                }
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    fv[nt][i] = (float)(i1[i] * 254 + i2[i]);
                    pp[nt][i] = sv[i >> 1] * ef[nt][i & 1];
                }
            }
        }
        const int cb = (c0 / SK_W) & 1;
        if (w > 0 && g < G) {
#pragma unroll
            for (int nt = 0; nt < SK_NT; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) xb[cb][w - 1][nt * 4 + i][lane] = make_float2(fv[nt][i], pp[nt][i]);
        }
        __syncthreads(); // xb 兩份輪流：寫第 c + 2 段之前一定過了第 c + 1 段的 barrier（warp 0 已讀完第 c 段）
        if (w == 0) {
#pragma unroll
            for (int nt = 0; nt < SK_NT; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) acc[nt][i] = fmaf(fv[nt][i], pp[nt][i], acc[nt][i]);
            for (int k = 1; k < SK_W && c0 + k < G; k++)
#pragma unroll
                for (int nt = 0; nt < SK_NT; nt++)
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float2 v = xb[cb][k - 1][nt * 4 + i][lane];
                        acc[nt][i] = fmaf(v.x, v.y, acc[nt][i]);
                    }
        }
    }
    if (w) return;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int t = tr[h];
        if (t < 0) continue;
        float *yr = y + (size_t)t * ldy;
        const float gv = MODE == KPF_GM_ROWS ? gr[t] : 1.f;
#pragma unroll
        for (int nt = 0; nt < SK_NT; nt++) {
            const int c = n0 + 8 * nt + 2 * tq;
            if (c >= N) continue;
            float2 v = make_float2(acc[nt][2 * h], acc[nt][2 * h + 1]);
            if (MODE == KPF_GM_ACC) {
                const float2 o = *(const float2 *)(yr + c);
                v.x += o.x;
                v.y += o.y;
            } else if (MODE == KPF_GM_ROWS) {
                v.x *= gv;
                v.y *= gv;
            }
            *(float2 *)(yr + c) = v;
        }
    }
}
template <int MODE> static int launch_sk(cudaStream_t s, const kpf_q4a *a, const void *W, int N, float *y, int ldy, const float *g) {
    const int ntt = (a->T + 15) / 16, ntn = (N + 8 * SK_NT - 1) / (8 * SK_NT);
    const size_t rb = (size_t)(a->K / 256) * Fmt<8>::SB;
    k_sk<MODE><<<ntt * ntn, 32 * SK_W, 0, s>>>(a->q1, a->q2, (const float2 *)a->sc, a->T, a->K, (const uint8_t *)W, rb, N, y, ldy, g);
    return (int)cudaGetLastError();
}
// Q8_0 的小 T 版（k_sk 的結構；數值同 mainloop 的 Q8：每個區塊 v_b = 254·Σ q1·w + Σ q2·w，
// u = fl(v_0)·d_0、u = fmaf(fl(v_1), d_1, u)，warp 0 依組的順序 acc = fmaf(u, xs, acc)，逐位元相同）。
// 一列 K/32 個 34 位元組的區塊：第 g 組（64 個值）在 68g，payload 在 68g + 34c + 2（2 位元組對齊，sk_ld8）
template <int MODE>
__global__ void __launch_bounds__(32 * SK_W) k_skq(const int8_t *__restrict__ q1, const int8_t *__restrict__ q2, const float2 *__restrict__ sc,
                                                   int T, int K, const uint8_t *__restrict__ W, size_t rb, int N, float *__restrict__ y, int ldy,
                                                   const float *__restrict__ gr) {
    __shared__ float2 xb[2][SK_W - 1][SK_NE][32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, gq = lane >> 2, tq = lane & 3;
    const int ntt = (T + 15) / 16, tt = blockIdx.x % ntt, tn = blockIdx.x / ntt;
    const int n0 = tn * 8 * SK_NT, m0 = tt * 16, G = K / 64;
    const uint8_t *rB[SK_NT], *rE[SK_NT][2];
#pragma unroll
    for (int nt = 0; nt < SK_NT; nt++) {
        const int nb = n0 + 8 * nt + gq;
        rB[nt] = W + (size_t)(nb < N ? nb : N - 1) * rb;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int ne = n0 + 8 * nt + 2 * tq + e;
            rE[nt][e] = W + (size_t)(ne < N ? ne : N - 1) * rb;
        }
    }
    int tr[2];
#pragma unroll
    for (int h = 0; h < 2; h++) tr[h] = m0 + gq + 8 * h < T ? m0 + gq + 8 * h : -1;
    float acc[SK_NT][4];
#pragma unroll
    for (int nt = 0; nt < SK_NT; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
    for (int c0 = 0; c0 < G; c0 += SK_W) {
        const int g = c0 + w;
        float fv[SK_NT][4], pp[SK_NT][4];
        if (g < G) {
            const size_t so = (size_t)g * 68;
            uint32_t bf[SK_NT][2][2];
#pragma unroll
            for (int nt = 0; nt < SK_NT; nt++)
#pragma unroll
                for (int c = 0; c < 2; c++) sk_ld8(rB[nt] + so + 34 * c + 2 + 8 * tq, bf[nt][c][0], bf[nt][c][1]);
            float dw[SK_NT][2][2];
#pragma unroll
            for (int nt = 0; nt < SK_NT; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++)
#pragma unroll
                    for (int c = 0; c < 2; c++) dw[nt][e][c] = __half2float(__ushort_as_half(__ldg((const unsigned short *)(rE[nt][e] + so + 34 * c))));
            float sv[2];
            uint32_t af[2][2][4];
#pragma unroll
            for (int h = 0; h < 2; h++) sv[h] = tr[h] >= 0 ? __ldg(&sc[(size_t)tr[h] * G + g].x) : 0.f;
#pragma unroll
            for (int sl = 0; sl < 2; sl++)
#pragma unroll
                for (int c = 0; c < 2; c++)
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const int t = tr[i & 1];
                        af[sl][c][i] = t >= 0 ? __ldg((const uint32_t *)((sl ? q2 : q1) + (size_t)t * K + 64 * g + 32 * c + 16 * (i >> 1) + 4 * tq)) : 0u;
                    }
#pragma unroll
            for (int nt = 0; nt < SK_NT; nt++) {
                float u[4];
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    int i1[4] = {0, 0, 0, 0}, i2[4] = {0, 0, 0, 0};
                    mma_ss(i1, af[0][c], bf[nt][c][0], bf[nt][c][1]);
                    mma_ss(i2, af[1][c], bf[nt][c][0], bf[nt][c][1]);
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float v = (float)(i1[i] * 254 + i2[i]);
                        u[i] = c ? fmaf(v, dw[nt][i & 1][1], u[i]) : __fmul_rn(v, dw[nt][i & 1][0]);
                    }
                }
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    fv[nt][i] = u[i];
                    pp[nt][i] = sv[i >> 1];
                }
            }
        }
        const int cb = (c0 / SK_W) & 1;
        if (w > 0 && g < G) {
#pragma unroll
            for (int nt = 0; nt < SK_NT; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) xb[cb][w - 1][nt * 4 + i][lane] = make_float2(fv[nt][i], pp[nt][i]);
        }
        __syncthreads();
        if (w == 0) {
#pragma unroll
            for (int nt = 0; nt < SK_NT; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) acc[nt][i] = fmaf(fv[nt][i], pp[nt][i], acc[nt][i]);
            for (int k = 1; k < SK_W && c0 + k < G; k++)
#pragma unroll
                for (int nt = 0; nt < SK_NT; nt++)
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float2 v = xb[cb][k - 1][nt * 4 + i][lane];
                        acc[nt][i] = fmaf(v.x, v.y, acc[nt][i]);
                    }
        }
    }
    if (w) return;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int t = tr[h];
        if (t < 0) continue;
        float *yr = y + (size_t)t * ldy;
        const float gv = MODE == KPF_GM_ROWS ? gr[t] : 1.f;
#pragma unroll
        for (int nt = 0; nt < SK_NT; nt++) {
            const int c = n0 + 8 * nt + 2 * tq;
            if (c >= N) continue;
            float2 v = make_float2(acc[nt][2 * h], acc[nt][2 * h + 1]);
            if (MODE == KPF_GM_F16) { *(__half2 *)((__half *)y + (size_t)t * ldy + c) = __floats2half2_rn(v.x, v.y); continue; }
            if (MODE == KPF_GM_ACC) {
                const float2 o = *(const float2 *)(yr + c);
                v.x += o.x;
                v.y += o.y;
            } else if (MODE == KPF_GM_ROWS) {
                v.x *= gv;
                v.y *= gv;
            }
            *(float2 *)(yr + c) = v;
        }
    }
}
template <int MODE> static int launch_skq(cudaStream_t s, const kpf_q4a *a, const void *W, int N, float *y, int ldy, const float *g) {
    const int ntt = (a->T + 15) / 16, ntn = (N + 8 * SK_NT - 1) / (8 * SK_NT);
    k_skq<MODE><<<ntt * ntn, 32 * SK_W, 0, s>>>(a->q1, a->q2, (const float2 *)a->sc, a->T, a->K, (const uint8_t *)W, row_bytes<Q8>(a->K), N, y, ldy, g);
    return (int)cudaGetLastError();
}
// 單片版（kpf_q4a 的 q2 = NULL；同 k_skq 的結構）：每個區塊 v_b = Σ q·w，f_b = fl(v_b)·d_b，warp 0 依組、區塊的順序
// acc = fmaf(f_0, s_0, acc)、acc = fmaf(f_1, s_1, acc)（s = 這組的 sc，每 32 個一個）：與 mainloop<ONE>、kpf_q8pk 的單片版逐位元相同。
// 交接 buffer 兩份交替（同 k_skq）只放 (f_0, f_1)；scale 由 warp 0 自己讀（只跟列、組有關）
template <int MODE>
__global__ void __launch_bounds__(32 * SK_W) k_skq1(const int8_t *__restrict__ q1, const float2 *__restrict__ sc, int T, int K, const uint8_t *__restrict__ W,
                                                    size_t rb, int N, float *__restrict__ y, int ldy, const float *__restrict__ gr) {
    __shared__ float2 xb[2][SK_W - 1][SK_NE][32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, gq = lane >> 2, tq = lane & 3;
    const int ntt = (T + 15) / 16, tt = blockIdx.x % ntt, tn = blockIdx.x / ntt;
    const int n0 = tn * 8 * SK_NT, m0 = tt * 16, G = K / 64;
    const uint8_t *rB[SK_NT], *rE[SK_NT][2];
#pragma unroll
    for (int nt = 0; nt < SK_NT; nt++) {
        const int nb = n0 + 8 * nt + gq;
        rB[nt] = W + (size_t)(nb < N ? nb : N - 1) * rb;
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const int ne = n0 + 8 * nt + 2 * tq + e;
            rE[nt][e] = W + (size_t)(ne < N ? ne : N - 1) * rb;
        }
    }
    int tr[2];
#pragma unroll
    for (int h = 0; h < 2; h++) tr[h] = m0 + gq + 8 * h < T ? m0 + gq + 8 * h : -1;
    float acc[SK_NT][4];
#pragma unroll
    for (int nt = 0; nt < SK_NT; nt++) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.f;
    for (int c0 = 0; c0 < G; c0 += SK_W) {
        const int g = c0 + w;
        float2 fv[SK_NT][4];
        float2 sv[2];
        if (g < G) {
            const size_t so = (size_t)g * 68;
            uint32_t bf[SK_NT][2][2];
#pragma unroll
            for (int nt = 0; nt < SK_NT; nt++)
#pragma unroll
                for (int c = 0; c < 2; c++) sk_ld8(rB[nt] + so + 34 * c + 2 + 8 * tq, bf[nt][c][0], bf[nt][c][1]);
            float dw[SK_NT][2][2];
#pragma unroll
            for (int nt = 0; nt < SK_NT; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++)
#pragma unroll
                    for (int c = 0; c < 2; c++) dw[nt][e][c] = __half2float(__ushort_as_half(__ldg((const unsigned short *)(rE[nt][e] + so + 34 * c))));
            uint32_t af[2][4];
#pragma unroll
            for (int h = 0; h < 2; h++) sv[h] = tr[h] >= 0 ? __ldg(&sc[(size_t)tr[h] * G + g]) : make_float2(0.f, 0.f);
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const int t = tr[i & 1];
                    af[c][i] = t >= 0 ? __ldg((const uint32_t *)(q1 + (size_t)t * K + 64 * g + 32 * c + 16 * (i >> 1) + 4 * tq)) : 0u;
                }
#pragma unroll
            for (int nt = 0; nt < SK_NT; nt++) {
                float f[2][4];
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    int i1[4] = {0, 0, 0, 0};
                    mma_ss(i1, af[c], bf[nt][c][0], bf[nt][c][1]);
#pragma unroll
                    for (int i = 0; i < 4; i++) f[c][i] = __fmul_rn((float)i1[i], dw[nt][i & 1][c]);
                }
#pragma unroll
                for (int i = 0; i < 4; i++) fv[nt][i] = make_float2(f[0][i], f[1][i]);
            }
        }
        const int cb = (c0 / SK_W) & 1;
        if (w > 0 && g < G) {
#pragma unroll
            for (int nt = 0; nt < SK_NT; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) xb[cb][w - 1][nt * 4 + i][lane] = fv[nt][i];
        }
        __syncthreads();
        if (w == 0) {
#pragma unroll
            for (int nt = 0; nt < SK_NT; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    acc[nt][i] = fmaf(fv[nt][i].x, sv[i >> 1].x, acc[nt][i]);
                    acc[nt][i] = fmaf(fv[nt][i].y, sv[i >> 1].y, acc[nt][i]);
                }
            for (int k = 1; k < SK_W && c0 + k < G; k++) {
                float2 sk[2];
#pragma unroll
                for (int h = 0; h < 2; h++) sk[h] = tr[h] >= 0 ? __ldg(&sc[(size_t)tr[h] * G + c0 + k]) : make_float2(0.f, 0.f);
#pragma unroll
                for (int nt = 0; nt < SK_NT; nt++)
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float2 v = xb[cb][k - 1][nt * 4 + i][lane];
                        acc[nt][i] = fmaf(v.x, sk[i >> 1].x, acc[nt][i]);
                        acc[nt][i] = fmaf(v.y, sk[i >> 1].y, acc[nt][i]);
                    }
            }
        }
    }
    if (w) return;
#pragma unroll
    for (int h = 0; h < 2; h++) {
        const int t = tr[h];
        if (t < 0) continue;
        float *yr = y + (size_t)t * ldy;
        const float gv = MODE == KPF_GM_ROWS ? gr[t] : 1.f;
#pragma unroll
        for (int nt = 0; nt < SK_NT; nt++) {
            const int c = n0 + 8 * nt + 2 * tq;
            if (c >= N) continue;
            float2 v = make_float2(acc[nt][2 * h], acc[nt][2 * h + 1]);
            if (MODE == KPF_GM_F16) { *(__half2 *)((__half *)y + (size_t)t * ldy + c) = __floats2half2_rn(v.x, v.y); continue; }
            if (MODE == KPF_GM_ACC) {
                const float2 o = *(const float2 *)(yr + c);
                v.x += o.x;
                v.y += o.y;
            } else if (MODE == KPF_GM_ROWS) {
                v.x *= gv;
                v.y *= gv;
            }
            *(float2 *)(yr + c) = v;
        }
    }
}
template <int MODE> static int launch_skq1(cudaStream_t s, const kpf_q4a *a, const void *W, int N, float *y, int ldy, const float *g) {
    const int ntt = (a->T + 15) / 16, ntn = (N + 8 * SK_NT - 1) / (8 * SK_NT);
    k_skq1<MODE><<<ntt * ntn, 32 * SK_W, 0, s>>>(a->q1, (const float2 *)a->sc, a->T, a->K, (const uint8_t *)W, row_bytes<Q8>(a->K), N, y, ldy, g);
    return (int)cudaGetLastError();
}
// 測試用：Q8_0 的 kpf_q4_gemm 強制走某條路徑（0 = 自動）
static int q8_path = 0;
// G 的 CTA 數（一波放得下：> 0；放不下：0；出錯：< 0（-cudaError））
template <int C, int MODE, class G, bool ONE = false> static int ncta(int T, int N, int nsm) {
    int o;
    const int r = prep<C, MODE, G, ONE>(&o);
    if (r) return -r;
    const int n = ((T + G::BM - 1) / G::BM) * ((N + G::BN - 1) / G::BN);
    return n <= nsm * o ? n : 0;
}
template <int C, int MODE, bool ONE = false> static int launch(cudaStream_t s, const kpf_q4a *a, const void *W, int N, float *y, int ldy, const float *g) {
    static int nsm = 0;
    if (!nsm) {
        int dev;
        cudaError_t e = cudaGetDevice(&dev);
        if (e == cudaSuccess) e = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (e != cudaSuccess) return (int)e;
    }
    // k_sk 與 tile 的交界：GB10 上逐 T 實測（N × K：260 × 8192、512 / 640 × 2048、2048 × 512 / 2048 / 4096、4096 / 8192 × 2048）
    // k_sk 較快的範圍：T ≤ 32；N ≤ 640 時到 T 48；N ≤ 320（HC 的 di）時到 T 128
    const int T = a->T;
    if constexpr (is_q8<C>) {
        switch (q8_path) { // 測試用的強制路徑（kpf_q4_gemm_path）
        case 1: return (ONE ? launch_skq1<MODE>(s, a, W, N, y, ldy, g) : launch_skq<MODE>(s, a, W, N, y, ldy, g));
        case 2: return launch_g<C, MODE, Lay<NTD>, ONE>(s, a, W, N, y, ldy, g);
        case 3: return launch_g<C, MODE, G64, ONE>(s, a, W, N, y, ldy, g);
        case 4: return launch_g<C, MODE, G32, ONE>(s, a, W, N, y, ldy, g);
        case 5: return launch_g<C, MODE, G16, ONE>(s, a, W, N, y, ldy, g);
        default: break;
        }
        if ((T <= 32 || (T <= 48 && N <= 640) || (T <= 128 && N <= 320))) return (ONE ? launch_skq1<MODE>(s, a, W, N, y, ldy, g) : launch_skq<MODE>(s, a, W, N, y, ldy, g));
        // 一波以上時 128 × 128 與 128 × 64 依波數選：時間 ∝ 波數 × 駐留數 × 每個 CTA 的工作量；128 × 64 每單位工作慢 11%
        // （GB10 實測：qkv T 8192 的 5011 µs 對 5588 µs）。冷 L2 逐 T 實測（kpf_q8_test bench-gemm）：T 48…128 的 N 8192、
        // T 209 的 N 4096、T 512 的 N 2048、T 2048 的 N 512 等落在 1.x 波的形狀改用 128 × 64，快 10–15%，其他不變
        const int n2 = ((T + BM - 1) / BM) * ((N + BN - 1) / BN);
        if (n2 >= nsm * 3 / 4) {
            int o2, o3;
            int r = prep<C, MODE, Lay<NTD>, ONE>(&o2);
            if (!r) r = prep<C, MODE, G64, ONE>(&o3);
            if (r) return r;
            const long n3 = (long)((T + G64::BM - 1) / G64::BM) * ((N + G64::BN - 1) / G64::BN);
            const long c2 = (n2 + (long)nsm * o2 - 1) / ((long)nsm * o2) * o2 * 200, c3 = (n3 + (long)nsm * o3 - 1) / ((long)nsm * o3) * o3 * 111;
            if (c3 < c2) return launch_g<C, MODE, G64, ONE>(s, a, W, N, y, ldy, g);
        }
    }
    if (C == 8 && (T <= 32 || (T <= 48 && N <= 640) || (T <= 128 && N <= 320))) return launch_sk<MODE>(s, a, W, N, y, ldy, g);
    const int lo = nsm * 3 / 4;
    if (((T + BM - 1) / BM) * ((N + BN - 1) / BN) < lo) {
        const int n64 = ncta<C, MODE, G64, ONE>(T, N, nsm), n32 = ncta<C, MODE, G32, ONE>(T, N, nsm), n16 = ncta<C, MODE, G16, ONE>(T, N, nsm);
        if (n64 < 0) return -n64;
        if (n32 < 0) return -n32;
        if (n16 < 0) return -n16;
        if (n64 >= lo) return launch_g<C, MODE, G64, ONE>(s, a, W, N, y, ldy, g);
        if (n32 >= lo) return launch_g<C, MODE, G32, ONE>(s, a, W, N, y, ldy, g);
        if (n16 >= lo) return launch_g<C, MODE, G16, ONE>(s, a, W, N, y, ldy, g);
        if (n16 > n32 && n16 > n64) return launch_g<C, MODE, G16, ONE>(s, a, W, N, y, ldy, g);
        if (n32 > n64) return launch_g<C, MODE, G32, ONE>(s, a, W, N, y, ldy, g);
        if (n64 > 0) return launch_g<C, MODE, G64, ONE>(s, a, W, N, y, ldy, g);
    }
    return launch_g<C, MODE, Lay<NTD>, ONE>(s, a, W, N, y, ldy, g);
}
template <int C, bool ONE> static int launch_m1(cudaStream_t s, const kpf_q4a *a, const void *W, int N, float *y, int ldy, int mode, const float *g) {
    switch (mode) {
    case KPF_GM_STORE: return launch<C, KPF_GM_STORE, ONE>(s, a, W, N, y, ldy, g);
    case KPF_GM_ACC: return launch<C, KPF_GM_ACC, ONE>(s, a, W, N, y, ldy, g);
    case KPF_GM_ROWS: return launch<C, KPF_GM_ROWS, ONE>(s, a, W, N, y, ldy, g);
    case KPF_GM_F16: return launch<C, KPF_GM_F16, ONE>(s, a, W, N, y, ldy, g);
    default: return KPF_EARG;
    }
}
template <int C> static int launch_m(cudaStream_t s, const kpf_q4a *a, const void *W, int N, float *y, int ldy, int mode, const float *g) {
    if constexpr (is_q8<C>) return a->q2 ? launch_m1<C, false>(s, a, W, N, y, ldy, mode, g) : launch_m1<C, true>(s, a, W, N, y, ldy, mode, g);
    if (!a->q2) return KPF_EARG; // 單片只有 Q8_0
    switch (mode) {
    case KPF_GM_STORE: return launch<C, KPF_GM_STORE>(s, a, W, N, y, ldy, g);
    case KPF_GM_ACC: return launch<C, KPF_GM_ACC>(s, a, W, N, y, ldy, g);
    case KPF_GM_ROWS: return launch<C, KPF_GM_ROWS>(s, a, W, N, y, ldy, g);
    case KPF_GM_F16:
        if constexpr (is_q8<C>) return launch<C, KPF_GM_F16>(s, a, W, N, y, ldy, g);
        return KPF_EARG;
    default: return KPF_EARG;
    }
}


// ---------------------------------------------------------------- HC 的 up 與 mix 融合
// u = W_up · a（N = HC·D）；一個 tile 的 128 列 = 4 份 × 32 維（權重列 s·D + n0 + i），收尾時 u 先放進 shared，
// x [T][D] 的 n0 … n0 + 31 = (Σ_s sigmoid(u_s)·hn_s) / HC（s 由小到大 fmaf），hn_s = h_s · r[t][s] · w_s（同 k_hc_pre 算 hn 的式子）。
// u 的每個值與 k_gemm 的逐位元相同（mainloop 一樣），所以 x 與「GEMM 寫 u、再做 mix」逐位元相同
constexpr int HC_ = KOPS_HC, HD_ = KOPS_D, UST = BN + 4;
template <int C>
__global__ void __launch_bounds__(NTD, 1) k_hcup(const int8_t *__restrict__ q1, const int8_t *__restrict__ q2, const float2 *__restrict__ sc,
                                                int T, int K, const uint8_t *__restrict__ W, size_t rb, const float *__restrict__ h,
                                                const float *__restrict__ r, const float *__restrict__ w, float *__restrict__ x) {
    static_assert(BN == 32 * HC_, "一個 tile = 4 份 × 32 維");
    extern __shared__ __align__(16) uint8_t sm[];
    const int nM = (T + BM - 1) / BM, nN = HD_ / 32, pid = blockIdx.x;
    const int per = GM * nN, grp = pid / per, m0t = grp * GM, gs = nM - m0t < GM ? nM - m0t : GM;
    const int mt_ = m0t + (pid % per) % gs, nt_ = (pid % per) / gs;
    const int m0 = mt_ * BM, n0 = nt_ * 32;
    const Tile tl = {q1, q2, sc, nullptr, m0, T - m0 < BM ? T - m0 : BM, W, rb, n0, BN, 0, K, HD_};
    constexpr int MW = Lay<NTD>::MW;
    float acc[MW][4][4];
    mainloop<C, Lay<NTD>>(tl, sm, acc);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gq = lane >> 2, tq = lane & 3, wm = warp >> 2, wn = warp & 3;
    float *us = (float *)sm; // [BM][UST]
#pragma unroll
    for (int mt = 0; mt < MW; mt++)
#pragma unroll
        for (int hh = 0; hh < 2; hh++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
                *(float2 *)(us + (wm * 16 * MW + mt * 16 + gq + 8 * hh) * UST + wn * 32 + nt * 8 + 2 * tq) =
                    make_float2(acc[mt][nt][2 * hh], acc[mt][nt][2 * hh + 1]);
    // 這個 warp 的 RPW 列（warp、warp + 16 …）的 h、r 先全部送出讀取（每個 lane 同時 4·RPW 個 DRAM 讀取在路上），再逐列算
    constexpr int RPW = BM / (NTD / 32);
    float hv[RPW][HC_], rv[RPW][HC_], wv[HC_];
#pragma unroll
    for (int i = 0; i < RPW; i++) {
        const int k = warp + i * (NTD / 32);
        const size_t t = (size_t)(m0 + (k < tl.mn ? k : 0));
#pragma unroll
        for (int s = 0; s < HC_; s++) {
            hv[i][s] = h[t * HC_ * HD_ + s * HD_ + n0 + lane];
            rv[i][s] = r[t * HC_ + s];
        }
    }
#pragma unroll
    for (int s = 0; s < HC_; s++) wv[s] = w[s * HD_ + n0 + lane];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < RPW; i++) {
        const int k = warp + i * (NTD / 32);
        if (k >= tl.mn) break;
        const size_t t = (size_t)(m0 + k);
        float m = 0.f;
#pragma unroll
        for (int s = 0; s < HC_; s++) {
            const float hn = __fmul_rn(__fmul_rn(hv[i][s], rv[i][s]), wv[s]);
            m = fmaf(kops::sigm(us[k * UST + s * 32 + lane]), hn, m);
        }
        x[t * HD_ + n0 + lane] = m / HC_;
    }
}
template <int C> static int launch_hcup(cudaStream_t s, const kpf_q4a *a, const void *W, const float *h, const float *r, const float *w, float *x) {
    constexpr int smem = smem_bytes<C>() > BM * UST * 4 ? smem_bytes<C>() : BM * UST * 4; // 收尾的 u 用主迴圈的 shared
    static bool init = false;
    if (!init) {
        const cudaError_t e = cudaFuncSetAttribute(k_hcup<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) return (int)e;
        init = true;
    }
    const int nM = (a->T + BM - 1) / BM;
    const size_t rb = (size_t)(a->K / 256) * Fmt<C>::SB;
    k_hcup<C><<<nM * (HD_ / 32), NTD, smem, s>>>(a->q1, a->q2, (const float2 *)a->sc, a->T, a->K, (const uint8_t *)W, rb, h, r, w, x);
    return (int)cudaGetLastError();
}


// ---------------------------------------------------------------- routed expert（grouped GEMM）
// 1. 分組：每個 expert 的格子（token t 的第 k 名 = 格子 t·topk + k）排在一起（k_mcount → k_mplan → k_mscatter）。
//    同一個 expert 裡的先後由 atomic 決定，但每格的結果只跟它自己的 activation 與權重有關，所以結果固定
// 2. gate_up（k_mgu）：每個 tile = 一個 expert 的 ≤ 128 格 × gate 64 列 + up 同樣 64 列，收尾配對得 H = silu(g)·u / S_xd（FP32，依排好的順序）。
//    同一個 block 接著做 H 的第 128k … 128k + 63 欄與 128k + 64 … 128k + 127 欄，再把這 128 欄做 FWHT-128、量化（H 不寫出）
// 3. down（k_mdn）：每格 [D] 寫到 y 的格子位置；4. 合併（k_mcomb）：out += Σ_k w10·y，k 由小到大（同 kq 的 k_moe_comb）
// 2、3 是 persistent kernel（grid = SM 數），工作 = tile × 權重列塊，同一個 tile 的各列塊相鄰（activation 留在 L2）
using DnG = Lay<NTD>; // k_mdn 的幾何
constexpr int MDN_L = 4; // k_mdn 一個工作連續做的列塊數（D / BN 的因數）
constexpr int MGU_NB = 256; // k_mgu 的 block 數上限（每個 block 一份前 64 欄的 H 暫存 [BM][64]；kpf_q8_moe 只用開頭一個 int 當 k_mgu_tg 的工作計數器）
struct MoeWs {
    int *cnt, *off, *fill, *ntile, *lst, *tok;
    int4 *tiles; // (expert, 起點, 格數, 0)
    float *H, *y; // H：k_mgu 每個 block 的前 64 欄暫存 [MGU_NB][BM][64]
    void *hq;
    int P, maxt; // 格子數上限、tile 數上限
};
// ws = NULL：只算大小（*bytes）
static MoeWs moe_carve(void *ws, int T, int E, int topk, int D, int I, size_t *bytes = nullptr) {
    MoeWs w;
    const int P = T * topk, maxt = (P + BM - 1) / BM + E;
    size_t o = 0;
    auto take = [&](size_t n) { void *r = ws ? (char *)ws + o : nullptr; o += al256(n); return r; };
    w.cnt = (int *)take((size_t)E * 4);
    w.off = (int *)take((size_t)(E + 1) * 4);
    w.fill = (int *)take((size_t)E * 4);
    w.ntile = (int *)take(4);
    w.lst = (int *)take((size_t)P * 4);
    w.tok = (int *)take((size_t)P * 4);
    w.tiles = (int4 *)take((size_t)maxt * 16);
    w.H = (float *)take((size_t)MGU_NB * BM * 64 * 4);
    w.y = (float *)take((size_t)P * D * 4);
    w.hq = take(qa_bytes(P, I));
    w.P = P;
    w.maxt = maxt;
    if (bytes) *bytes = o;
    return w;
}

__global__ void k_mcount(const int32_t *__restrict__ ids, int P, int E, int *__restrict__ cnt) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    const int e = ids[i];
    if (e >= 0 && e < E) atomicAdd(cnt + e, 1);
}
// 一個 block（E ≤ 1024 個 thread）：off = cnt 的前綴和、每個 expert 的 tile
// wq 不是 NULL 時歸零（k_mgu_tg 的工作計數器）
__global__ void k_mplan(int E, const int *__restrict__ cnt, int *__restrict__ off, int *__restrict__ fill, int4 *__restrict__ tiles,
                        int *__restrict__ ntile, int *__restrict__ wq = nullptr) {
    __shared__ int sc[1024], st[1024];
    const int e = threadIdx.x;
    const int c = e < E ? cnt[e] : 0, nt = (c + BM - 1) / BM;
    sc[e] = c;
    st[e] = nt;
    __syncthreads();
    for (int o = 1; o < (int)blockDim.x; o <<= 1) { // Hillis–Steele（inclusive）
        const int a = e >= o ? sc[e - o] : 0, b = e >= o ? st[e - o] : 0;
        __syncthreads();
        sc[e] += a;
        st[e] += b;
        __syncthreads();
    }
    if (e < E) {
        const int o0 = sc[e] - c, t0 = st[e] - nt;
        off[e] = o0;
        fill[e] = 0;
        for (int q = 0; q < nt; q++) tiles[t0 + q] = make_int4(e, o0 + q * BM, c - q * BM < BM ? c - q * BM : BM, 0);
        if (e == 0 && wq) wq[0] = wq[32] = 0; // [0]：k_mgu_tg 的工作計數器、[32]：k_mdn_tv 的
        if (e == E - 1) {
            off[E] = sc[e];
            *ntile = st[e];
        }
    }
}
__global__ void k_mscatter(const int32_t *__restrict__ ids, int P, int E, int topk, const int *__restrict__ off, int *__restrict__ fill,
                           int *__restrict__ lst, int *__restrict__ tok) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= P) return;
    const int e = ids[i];
    if (e < 0 || e >= E) return;
    const int p = off[e] + atomicAdd(fill + e, 1);
    lst[p] = i;
    tok[p] = i / topk;
}

__device__ __forceinline__ const uint8_t *slab_of(const kq_sxmoe &m, int e, const kq_sx_ent *&ent) {
    ent = m.dir + e;
    return (const uint8_t *)m.base + ent->body_offset;
}
template <typename F> __device__ __forceinline__ bool by_code(int code, F &&f) {
    switch (code) {
    case 4: f(std::integral_constant<int, 4>()); return true;
    case 5: f(std::integral_constant<int, 5>()); return true;
    case 6: f(std::integral_constant<int, 6>()); return true;
    case 8: f(std::integral_constant<int, 8>()); return true;
    default: return false;
    }
}

// gate_up：x = xr 的量化（[T][D]）→ H [P][I]（依排好的順序）做 FWHT-128 再量化成 h1、h2、hs（同 kpf_q4_qa）。
// 一個工作 = tile × H 的 128 欄：前 64 欄的 H 先寫到這個 block 的暫存 S（[BM][64]，留在 L2），後 64 欄留在 shared 的 U
__global__ void __launch_bounds__(NTD, 1) k_mgu(const kq_sxmoe m, const int8_t *__restrict__ q1, const int8_t *__restrict__ q2,
                                               const float2 *__restrict__ sc, const int4 *__restrict__ tiles, const int *__restrict__ ntile,
                                               const int *__restrict__ tok, float *__restrict__ Sall, int8_t *__restrict__ h1,
                                               int8_t *__restrict__ h2, float2 *__restrict__ hs) {
    extern __shared__ __align__(16) uint8_t sm[];
    const int nj = m.I / 128, nw = *ntile * nj;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gq = lane >> 2, tq = lane & 3, wm = warp >> 2, wn = warp & 3;
    constexpr int US = 72; // 配對用的 up [128][US]；收尾後原地換成後 64 欄的 H
    float *U = (float *)(sm + HDR), *S = Sall + (size_t)blockIdx.x * BM * 64;
    for (int w = blockIdx.x; w < nw; w += gridDim.x) {
        const int4 tt = tiles[w / nj];
        const int c128 = (w % nj) * 128;
        const kq_sx_ent *ent;
        const uint8_t *slab = slab_of(m, tt.x, ent);
        const __half *sx = m.sxd ? (const __half *)slab : nullptr;
        bool ok = true;
        constexpr int RW = BM / (NTD / 32), MW = Lay<NTD>::MW;
        float4 a[RW];
#pragma unroll 1
        for (int hf = 0; hf < 2 && ok; hf++) {
            const int j0 = c128 + hf * 64;
            float acc[MW][4][4];
            ok = by_code(ent->gu_code, [&](auto cc) {
                constexpr int C = decltype(cc)::value;
                const Tile tl = {q1, q2, sc, tok, tt.y, tt.z, slab + (m.sxd ? 2 * m.I : 0), (size_t)(m.D / 256) * Fmt<C>::SB, j0, BN, m.I + j0, m.D};
                mainloop<C, Lay<NTD>, true, NoEpi, 1>(tl, sm, acc);
            });
            if (ok) {
                if (wn >= 2) {
#pragma unroll
                    for (int mt = 0; mt < MW; mt++)
#pragma unroll
                        for (int h = 0; h < 2; h++)
#pragma unroll
                            for (int nt = 0; nt < 4; nt++)
                                *(float2 *)(U + (wm * 16 * MW + mt * 16 + gq + 8 * h) * US + (wn - 2) * 32 + nt * 8 + 2 * tq) =
                                    make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
                }
                __syncthreads();
                if (wn < 2) {
#pragma unroll
                    for (int mt = 0; mt < MW; mt++)
#pragma unroll
                        for (int h = 0; h < 2; h++) {
                            const int i = wm * 16 * MW + mt * 16 + gq + 8 * h;
                            if (i >= tt.z) continue;
                            float *hr = hf ? U + i * US : S + i * 64;
#pragma unroll
                            for (int nt = 0; nt < 4; nt++) {
                                const int c = wn * 32 + nt * 8 + 2 * tq;
                                const float2 u = *(const float2 *)(U + i * US + c);
                                float r[2];
#pragma unroll
                                for (int e = 0; e < 2; e++) {
                                    const float g = acc[mt][nt][2 * h + e], d = sx ? __half2float(sx[j0 + c + e]) : 1.f;
                                    r[e] = g / (1.0f + expf(-g)) * (e ? u.y : u.x) / d;
                                }
                                *(float2 *)(hr + c) = make_float2(r[0], r[1]);
                            }
                        }
                }
            }
            __syncthreads();
        }
        if (ok) { // 每個 warp 一列 128 個值（lane 0–15：S 的前 64 欄，16–31：U 的後 64 欄）。RW 列先全部算完（沒有分支，列之間能交錯），再寫出 < tt.z 的列
#pragma unroll
            for (int k = 0; k < RW; k++)
                a[k] = lane < 16 ? *(const float4 *)(S + (warp + k * (NTD / 32)) * 64 + lane * 4) : *(const float4 *)(U + (warp + k * (NTD / 32)) * US + (lane - 16) * 4);
            uint32_t p1[RW], p2[RW];
            float am[RW];
            int s[RW];
#pragma unroll
            for (int k = 0; k < RW; k++) {
                float v[4] = {a[k].x, a[k].y, a[k].z, a[k].w};
                kops::fwht128_warp(v, lane);
                qa4_calc(v, p1[k], p2[k], am[k], s[k]);
            }
            const int c0 = c128 + (lane >> 4) * 64;
#pragma unroll
            for (int k = 0; k < RW; k++) {
                const int i = warp + k * (NTD / 32);
                if (i >= tt.z) break;
                const size_t p = (size_t)(tt.y + i);
                qa4_store(lane, h1 + p * m.I, h2 + p * m.I, c0, hs + p * (m.I / 64) + c0 / 64, p1[k], p2[k], am[k], s[k]);
            }
        }
        __syncthreads();
    }
}

// down：A = H 的量化（依排好的順序），y [P][D]（格子位置）。工作 = tile × MDN_L 個相鄰的 128 欄（D）列塊，
// 在同一個主迴圈裡接著做（cp.async 與權重的 L2 預讀不在列塊之間斷掉），每塊做完由 epi 寫出
template <class G>
__global__ void __launch_bounds__(G::NTH, 1) k_mdn(const kq_sxmoe m, const int8_t *__restrict__ q1, const int8_t *__restrict__ q2,
                                                  const float2 *__restrict__ sc, const int4 *__restrict__ tiles, const int *__restrict__ ntile,
                                                  const int *__restrict__ lst, float *__restrict__ y) {
    extern __shared__ __align__(16) uint8_t sm[];
    constexpr int MW = G::MW;
    const int nn = m.D / BN, ng = nn / MDN_L, nw = *ntile * ng; // 工作 = tile × MDN_L 個相鄰的列塊
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gq = lane >> 2, tq = lane & 3, wm = warp / G::WN, wn = warp % G::WN;
    for (int w = blockIdx.x; w < nw; w += gridDim.x) {
        const int4 tt = tiles[w / ng];
        const int b0 = (w % ng) * MDN_L;
        const kq_sx_ent *ent;
        const uint8_t *slab = slab_of(m, tt.x, ent);
        auto epi = [&](int b, const float(&acc)[MW][4][4]) {
            const int n0 = (b0 + b) * BN;
#pragma unroll
            for (int mt = 0; mt < MW; mt++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int i = wm * 16 * MW + mt * 16 + gq + 8 * h;
                    if (i >= tt.z) continue;
                    float *yr = y + (size_t)lst[tt.y + i] * m.D + n0;
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {
                        const int c = wn * 32 + nt * 8 + 2 * tq;
                        *(float2 *)(yr + c) = make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
                    }
                }
        };
        float acc[MW][4][4];
        by_code(ent->dn_code, [&](auto cc) {
            constexpr int C = decltype(cc)::value;
            const Tile tl = {q1, q2, sc, nullptr, tt.y, tt.z, slab + ent->dn_offset, (size_t)(m.I / 256) * Fmt<C>::SB, b0 * BN, BN, 0, m.I};
            mainloop<C, G, true, decltype(epi), 1>(tl, sm, acc, MDN_L, epi);
        });
        __syncthreads();
    }
}

// ---------------------------------------------------------------- GGUF Q8_0 的 expert（kpf_q8_shared_gu、kpf_q8_moe）
// 同 k_mgu / k_mdn 的結構，差別：權重是 Q8_0，H = silu(g)·u 不做 FWHT、直接量化（k_mgu 的 FWHT 拿掉後，每 64 欄一組的量化由半個 warp 做，版面相同）。
// k_mgu_q8 = shared expert 的 gate_up（kpf_q8_shared_gu）：gate（shg）| up（shu）兩個張量，token 依原順序（工作 w = 第 128·(w / nj) … 列
// × 第 (w % nj) 個 128 欄），共 m.D 維輸入、m.I 維中間、sht 個 token；silu 同 k_qa_silu_nr（kops::silu、__fmul_rn）。
// 每一半（64 欄 = 一個量化組，同 kpf_q4_qa 每 64 個值一組）做完就量化寫出 h1 / h2 / hs（量化只看這 64 個值 → 與整列 128 欄一起量化逐位元相同）。
// routed expert 的 gate_up 是下面的 k_mgu_tg（slab = [gate I 列][up I 列][down D 列]、沒有 S_xd，目錄的 code 不是 Q8 的 expert 跳過）
__global__ void __launch_bounds__(NTD, 1) k_mgu_q8(const kq_sxmoe m, const int8_t *__restrict__ q1, const int8_t *__restrict__ q2,
                                                  const float2 *__restrict__ sc, int8_t *__restrict__ h1, int8_t *__restrict__ h2,
                                                  float2 *__restrict__ hs, const uint8_t *shg, const uint8_t *shu, int sht) {
    extern __shared__ __align__(16) uint8_t sm[];
    const int nj = m.I / 128, nw = (sht + BM - 1) / BM * nj;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gq = lane >> 2, tq = lane & 3, wm = warp >> 2, wn = warp & 3;
    constexpr int US = 72;
    float *U = (float *)(sm + HDR);
    for (int w = blockIdx.x; w < nw; w += gridDim.x) {
        const int c128 = (w % nj) * 128, t0 = (w / nj) * BM;
        const int4 tt = make_int4(0, t0, sht - t0 < BM ? sht - t0 : BM, 0);
        constexpr int RW = BM / (NTD / 32), MW = Lay<NTD>::MW;
#pragma unroll 1
        for (int hf = 0; hf < 2; hf++) {
            const int j0 = c128 + hf * 64;
            float acc[MW][4][4];
            Tile tl = {q1, q2, sc, nullptr, tt.y, tt.z, shg, row_bytes<Q8>(m.D), j0, BN, m.I + j0, m.D};
            tl.W2 = shu;
            mainloop<Q8, Lay<NTD>, true, NoEpi, 1>(tl, sm, acc);
            if (wn >= 2) {
#pragma unroll
                for (int mt = 0; mt < MW; mt++)
#pragma unroll
                    for (int h = 0; h < 2; h++)
#pragma unroll
                        for (int nt = 0; nt < 4; nt++)
                            *(float2 *)(U + (wm * 16 * MW + mt * 16 + gq + 8 * h) * US + (wn - 2) * 32 + nt * 8 + 2 * tq) =
                                make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
            }
            __syncthreads();
            if (wn < 2) { // H = silu(g)·u 原地寫回 U 的前 64 欄
#pragma unroll
                for (int mt = 0; mt < MW; mt++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int i = wm * 16 * MW + mt * 16 + gq + 8 * h;
                        if (i >= tt.z) continue;
#pragma unroll
                        for (int nt = 0; nt < 4; nt++) {
                            const int c = wn * 32 + nt * 8 + 2 * tq;
                            const float2 u = *(const float2 *)(U + i * US + c);
                            float r[2];
#pragma unroll
                            for (int e = 0; e < 2; e++) {
                                const float g = acc[mt][nt][2 * h + e];
                                r[e] = __fmul_rn(kops::silu(g), e ? u.y : u.x);
                            }
                            *(float2 *)(U + i * US + c) = make_float2(r[0], r[1]);
                        }
                    }
            }
            __syncthreads();
            // 量化這 64 欄：每個 warp 一次 2 列（半個 warp 一列，lane 4 個值）。之後 U 被下一次 mainloop 的 cp.async 蓋掉之前，
            // mainloop 開頭有 __syncthreads（只寫 HDR 的 toks，不碰 U）
#pragma unroll
            for (int k = 0; k < RW / 2; k++) {
                const int i = 2 * warp + (lane >> 4) + k * (NTD / 16);
                const float4 a = *(const float4 *)(U + i * US + (lane & 15) * 4);
                const float v[4] = {a.x, a.y, a.z, a.w};
                uint32_t p1, p2;
                float am;
                int s;
                qa4_calc(v, p1, p2, am, s);
                if (i < tt.z) {
                    const size_t p = (size_t)(tt.y + i);
                    qa4_store(lane, h1 + p * m.I, h2 + p * m.I, j0, hs + p * (m.I / 64) + j0 / 64, p1, p2, am, s);
                }
            }
        }
    }
}
// ---------------------------------------------------------------- routed gate_up（k_mgu_tg，kpf_q8_moe）
// 真實路由（pf10k/moert）：每層的 token 集中在少數 expert（4K：最忙的 expert 1–3.5K 個 token、約 160 個 expert 只有一個不滿的 tile），
// 以前的做法（routed 也走 k_mgu_q8 的 mainloop<Q8>）時間多半是每步的固定成本（__syncthreads、計算 warp 自己重排權重、cp.async 收集），不是 DRAM。這裡改成
// 搬運 warpgroup（4 warp）＋計算 8 warp，stage 之間用 mbarrier（full / empty）交接：
//   - 權重原樣 Q8_0（不預排，decode 讀同一份）：TMA 2D，tensor map = 整個 slab 張量看成 [列][row_bytes(D)]（GGUF 的 slab 是同一個張量、
//     每個 3,342,336 B = 1536 列 × 2176 B 連續排，model_gguf.c expert_slabs），每步 gate 64 列、up 64 列各一個框 TG_BX × 64 列，
//     框的 x = 68·j 往下對齊 16 B（TMA 最內維的起點要 16 B 對齊，不對齊是 illegal instruction）；這步的兩個區塊在框的第 o = 68j mod 16 個位元組起，
//     超過列尾的部分 TMA 補 0。框寬 112 B：列距 28 個字，讀 B 片段不撞 bank
//   - activation：搬運 thread cp.async 收集（同 mainloop 的格子與 XOR），自己 wait_group 1 之後一般 arrive（racecheck 看得懂的交接）
//   - 計算 warp（warp tile 64 token × 32 列，MW 4）直接從框讀 B 片段（lane 的 b0 = payload[8tq … 8tq + 3]、b1 = payload[8tq + 4 … 8tq + 7]）與 d；
//     第 nt 組 8 列 = 同 8 欄的 gate（nt 偶）/ up（nt 奇），silu(g)·u 在暫存器裡做；乘加的式子與次序同 mainloop<Q8> → 與以前的 mainloop<Q8> 版逐位元相同
//   - 工作 = tile × 128 欄，動態領取（計數器在 ws 的 H 開頭，k_mplan 歸零）、tile 為主的順序（同一個 tile 的 4 個 c128 相鄰：activation 馬上重用，大 expert 的
//     權重 2.2 MB 在 L2 裡跨 tile 共用）；每個 superblock 的第一步把這列下一個 superblock 預讀進 L2，最後一個 superblock 時預讀
//     下一半（或先領下一個工作、預讀它）的第一個 superblock
//   - body_offset 不是列寬整數倍的 expert（或 tensor map 編不出來，usetma = 0）：權重改由搬運 thread 自己 cp.async 同一個框，
//     跟 activation 同一組 wait_group 交接（thread 0 補一次一般 arrive 代替 expect_tx 那一次）
constexpr int TG_B = BM, TG_A = TG_B * 64, TG_SC = TG_B * 8, TG_BX = 112, TG_W = 2 * 64 * TG_BX, TG_OW = 2 * TG_A + TG_SC, TG_STG = TG_OW + TG_W;
constexpr int TG_NS = 3, TG_CW = 8, TG_NT = 32 * TG_CW + 128, TG_RP = 56;
// 暫存器：啟動時 TG_NT × TG_REG 的池（1 CTA/SM），搬運 warpgroup setmaxnreg.dec 到 TG_RP、計算 warp .inc 到 TG_CR。
// .inc 要的超過池子時 setmaxnreg 會一直等（卡死）→ 總量不可超過池；kpf_q8_moe 開頭再用實際編出的暫存器數檢查一次
constexpr int TG_REG = 168, TG_CR = ((TG_NT * TG_REG - 128 * TG_RP) / (32 * TG_CW)) / 8 * 8;
static_assert(128 * TG_RP + 32 * TG_CW * TG_CR <= TG_NT * TG_REG && TG_RP % 8 == 0 && TG_RP >= 24 && TG_CR <= 256, "setmaxnreg 的總量超過暫存器池");
// 環：權重框、activation、scale 在同一個 stage（同一組 full / empty）。搬運端填第 s 級時還沒交出第 s − 1 級（cp.async wait_group 1 之後才 arrive），
// 要等的 empty 是第 s 級 → 至少 2 級，不然會等自己還沒交出的那一級（卡死）
static_assert(TG_NS >= 2, "k_mgu_tg 的環至少 2 級");
constexpr int TG_SMEM = 128 + TG_NS * TG_STG + 2 * TG_B * 4 * 4 + 16 * TG_NS + 16 * TG_NS; // 99552 B（stage 31744 B × 3）
static_assert(TG_STG % 128 == 0 && TG_OW % 128 == 0 && (64 * TG_BX) % 128 == 0, "TMA 目的地 128 B 對齊");
__device__ __forceinline__ unsigned tg_sa(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void tg_mbinit(uint64_t *b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(tg_sa(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void tg_expect(uint64_t *b, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(tg_sa(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void tg_arrive(uint64_t *b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(tg_sa(b)) : "memory"); }
__device__ __forceinline__ void tg_wait(uint64_t *b, int ph) {
    asm volatile("{\n.reg .pred p;\nTGW_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra TGW_%=;\n}\n" ::"r"(tg_sa(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void tg_bar(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void tg_tma2(void *dst, const CUtensorMap *m, int c0, int c1, uint64_t *b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(tg_sa(dst)),
                 "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(tg_sa(b))
                 : "memory");
}
__device__ __forceinline__ uint32_t tg_ld(const uint8_t *p) { return *(const uint32_t *)p; }
// 一步：A1 / A2 activation 兩片 [128][64]（XOR 格）、SC 每列 (scale, Σ)、WB 權重的兩個框（gate 64 列、up 64 列，列距 TG_BX），o = 這步在框裡的起點
__device__ __forceinline__ void tg_step(const uint8_t *A1, const uint8_t *A2, const uint8_t *SC, const uint8_t *WB, int o, int wm, int wn, int lane,
                                        float (&acc)[4][4][4]) {
    const int gq = lane >> 2, tq = lane & 3;
    uint32_t bf[4][2][2];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
        const uint8_t *row = WB + ((nt & 1) * 64 + (2 * wn + (nt >> 1)) * 8 + gq) * TG_BX + o + 8 * tq;
        const uint32_t w0 = tg_ld(row), w1 = tg_ld(row + 4), w2 = tg_ld(row + 8); // 區塊 0 的 payload 從 o + 2 起（2 B 對齊）
        bf[nt][0][0] = __funnelshift_r(w0, w1, 16);
        bf[nt][0][1] = __funnelshift_r(w1, w2, 16);
        bf[nt][1][0] = tg_ld(row + 36); // 區塊 1 的 payload 從 o + 36 起
        bf[nt][1][1] = tg_ld(row + 40);
    }
    float dv[4][2][2]; // [nt][e][c]：第 2tq + e 列的 d（區塊 c）
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const uint8_t *row = WB + ((nt & 1) * 64 + (2 * wn + (nt >> 1)) * 8 + 2 * tq + e) * TG_BX + o;
            dv[nt][e][0] = __half2float(__ushort_as_half((unsigned short)(tg_ld(row) & 0xffffu)));
            dv[nt][e][1] = __half2float(__ushort_as_half((unsigned short)(tg_ld(row + 32) >> 16)));
        }
    // 同 mainloop<Q8>：每個區塊一個整數和 v = 254·Σ q1·w + Σ q2·w，u = fl(v_0)·d_0、u = fmaf(fl(v_1), d_1, u)、acc = fmaf(u, xs, acc)
#pragma unroll
    for (int mt = 0; mt < 4; mt++) {
        float u[4][4];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            int ia[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; nt++) ia[nt][0] = ia[nt][1] = ia[nt][2] = ia[nt][3] = 0;
#pragma unroll
            for (int sl = 0; sl < 2; sl++) {
                if (sl) {
#pragma unroll
                    for (int nt = 0; nt < 4; nt++)
#pragma unroll
                        for (int i = 0; i < 4; i++) ia[nt][i] *= 254;
                }
                const int r = wm * 64 + mt * 16 + (lane & 15), cc = 2 * c + (lane >> 4);
                uint32_t af[4];
                kmma::ldsm_x4(af[0], af[1], af[2], af[3], (sl ? A2 : A1) + r * KS + ((cc ^ ((r >> 1) & 3)) << 4));
#pragma unroll
                for (int nt = 0; nt < 4; nt++) mma_ss(ia[nt], af, bf[nt][c][0], bf[nt][c][1]);
            }
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++)
                    u[nt][i] = c ? fmaf((float)ia[nt][i], dv[nt][i & 1][1], u[nt][i]) : __fmul_rn((float)ia[nt][i], dv[nt][i & 1][0]);
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const float sv = ((const float2 *)SC)[wm * 64 + mt * 16 + gq + 8 * h].x;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) acc[mt][nt][2 * h + e] = fmaf(u[nt][2 * h + e], sv, acc[mt][nt][2 * h + e]);
        }
    }
}
struct TgArgs {
    const int8_t *q1, *q2;
    const float2 *sc;
    const int4 *tiles;
    const int *ntile, *tok;
    int *ctr; // 工作計數器（k_mplan 歸零）
    int8_t *h1, *h2;
    float2 *hs;
    int D, I;
};
// 工作 w 的 tile 與 c128（tile 為主：w / nj 是 tile、w % nj 是 c128）
__device__ __forceinline__ void tg_work(const TgArgs &a, int w, int nj, int4 &tt, int &c128) {
    tt = a.tiles[w / nj];
    c128 = (w % nj) * 128;
}
__global__ void __launch_bounds__(TG_NT, 1) k_mgu_tg(const __grid_constant__ TgArgs a, const __grid_constant__ CUtensorMap tw, const kq_sxmoe m, int usetma) {
    extern __shared__ uint8_t smraw[];
    uint8_t *sm = smraw + ((128 - (tg_sa(smraw) & 127)) & 127);
    float *amp = (float *)(sm + TG_NS * TG_STG); // [128][4]：每列每個 wn 的 amax
    int *spp = (int *)(amp + TG_B * 4);           // [128][4]：每列每個 wn 的 Σ
    int *wid = spp + TG_B * 4;                    // [TG_NS]：stage 屬於哪個工作（-1 = 結束）
    uint64_t *fB = (uint64_t *)(sm + TG_NS * TG_STG + 2 * TG_B * 4 * 4 + 16 * TG_NS), *eB = fB + TG_NS;
    __shared__ int s_w[2];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        for (int i = 0; i < TG_NS; i++) tg_mbinit(fB + i, 129), tg_mbinit(eB + i, 32 * TG_CW); // full：128 個搬運 thread＋expect_tx（或代替它的一次 arrive）；empty：每個計算 thread
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    const int nj = a.I / 128, nw = *a.ntile * nj, ns = a.D / 64;
    const size_t rb = row_bytes<Q8>(a.D);
    if (warp >= TG_CW) { // ---- 搬運 warpgroup：thread pt 管權重第 pt 列（pt < 64 gate、否則 up）與 activation 的 4 格＋第 pt 列的 scale
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(TG_RP));
#endif
        const int pt = threadIdx.x - 32 * TG_CW;
        int s = 0, pend = -1;
        bool have = false; // 下一個工作已經在上一個工作的最後一個 superblock 領好
        for (int it = 0;; it++) {
            if (!have) {
                if (pt == 0) s_w[it & 1] = atomicAdd(a.ctr, 1);
                tg_bar(1, 128);
            }
            have = false;
            const int w = s_w[it & 1];
            if (w >= nw) {
                kmma::cp_wait<0>();
                if (pend >= 0) tg_arrive(fB + pend);
                const int st = s % TG_NS;
                tg_wait(eB + st, ((s / TG_NS) & 1) ^ 1);
                if (pt == 0) { wid[st] = -1; tg_arrive(fB + st); }
                tg_arrive(fB + st);
                break;
            }
            int4 tt;
            int c128;
            tg_work(a, w, nj, tt, c128);
            const kq_sx_ent ent = m.dir[tt.x];
            if (ent.gu_code != Q8) continue; // 不是 Q8 的 expert 不寫（整個搬運 warpgroup 一致；計算 warp 不會看到這個工作）
            const uint64_t bo = ent.body_offset;
            const bool tma = usetma && bo % rb == 0;
            const int y0 = (int)(bo / rb); // 這個 expert 的 gate 第 0 列在 tensor map 的列號
            const int tk = pt < tt.z ? a.tok[tt.y + pt] : -1;
            const float2 *scp = a.sc + (tk < 0 ? 0 : (size_t)tk * (a.D / 64));
            // activation：thread 管格 c = pt & 3、列 (pt >> 2) + 32k（k < 4）→ 一個 warp 一次寫連續 512 B（同 mainloop 的分法）
            const int ac = pt & 3;
            int ao[4], ad[4];
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const int r = (pt >> 2) + 32 * k, t = r < tt.z ? a.tok[tt.y + r] : -1;
                ao[k] = t < 0 ? -1 : t * a.D + ac * 16;
                ad[k] = r * 64 + ((ac ^ ((r >> 1) & 3)) << 4);
            }
            for (int hf = 0; hf < 2; hf++) {
                const int yg = y0 + c128 + 64 * hf;
                const uint8_t *wrow = (const uint8_t *)m.base + bo + (size_t)(c128 + 64 * hf + (pt < 64 ? pt : a.I + pt - 64)) * rb; // 權重第 pt 列
                for (int j = 0; j < ns; j++, s++) {
                    const int st = s % TG_NS;
                    tg_wait(eB + st, ((s / TG_NS) & 1) ^ 1);
                    uint8_t *d = sm + st * TG_STG;
                    if ((j & 3) == 0) { // 預讀進 L2：這列下一個 superblock；最後一個 superblock 時改成下一半（或下一個工作）第一個 superblock 的這一列
                        const uint8_t *np = nullptr;
                        if (j + 4 < ns) np = wrow + (size_t)(j + 4) * 68;
                        else if (hf == 0) np = wrow + (size_t)64 * rb;
                        else {
                            if (pt == 0) s_w[(it + 1) & 1] = atomicAdd(a.ctr, 1);
                            tg_bar(1, 128);
                            have = true;
                            const int w2 = s_w[(it + 1) & 1];
                            if (w2 < nw) {
                                int4 t2;
                                int c2;
                                tg_work(a, w2, nj, t2, c2);
                                np = (const uint8_t *)m.base + m.dir[t2.x].body_offset + (size_t)(c2 + (pt < 64 ? pt : a.I + pt - 64)) * rb;
                            }
                        }
                        if (np) {
                            const uintptr_t p0 = (uintptr_t)np & ~(uintptr_t)15;
                            kmma::prefetch_l2((const void *)p0, (uint32_t)((((uintptr_t)np + 272) & ~(uintptr_t)15) - p0)); // 不超過那個 superblock
                        }
                    }
                    const int x0 = (68 * j) & ~15;
                    if (pt == 0) {
                        wid[st] = w;
                        if (tma) {
                            tg_expect(fB + st, TG_W);
                            tg_tma2(d + TG_OW, &tw, x0, yg, fB + st);
                            tg_tma2(d + TG_OW + 64 * TG_BX, &tw, x0, yg + a.I, fB + st);
                        } else
                            tg_arrive(fB + st);
                    }
                    if (!tma) { // 同一個框：第 pt 列 [x0, x0 + TG_BX)，列尾之後補 0
#pragma unroll
                        for (int q = 0; q < TG_BX / 16; q++) {
                            const int xb = x0 + 16 * q, nb = xb >= (int)rb ? 0 : (int)rb - xb >= 16 ? 16 : (int)rb - xb;
                            kmma::cp16(d + TG_OW + pt * TG_BX + 16 * q, wrow + (nb ? xb : 0), nb);
                        }
                    }
#pragma unroll
                    for (int k = 0; k < 4; k++) {
                        const bool ok = ao[k] >= 0;
                        kmma::cp16(d + ad[k], a.q1 + (ok ? ao[k] + j * 64 : 0), ok ? 16 : 0);
                        kmma::cp16(d + TG_A + ad[k], a.q2 + (ok ? ao[k] + j * 64 : 0), ok ? 16 : 0);
                    }
                    kmma::cp8(d + 2 * TG_A + pt * 8, scp + (tk < 0 ? 0 : j), tk < 0 ? 0 : 8);
                    // 自己等到上一級的 cp.async 寫完（wait_group 1）再一般 arrive（release）→ 計算 warp 的 try_wait（acquire）看得到
                    kmma::cp_commit();
                    kmma::cp_wait<1>();
                    if (pend >= 0) tg_arrive(fB + pend);
                    pend = st;
                }
            }
        }
        return;
    }
    // ---- 計算（8 warp：WM 2 × WN 4）；暫存器池 384 × 168 = 搬運 128 × TG_RP＋計算 256 × TG_CR（224）
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(TG_CR));
#endif
    const int wm = warp >> 2, wn = warp & 3, gq = lane >> 2, tq = lane & 3;
    int s = 0;
    for (;;) {
        int st = s % TG_NS;
        tg_wait(fB + st, (s / TG_NS) & 1);
        const int w = wid[st];
        if (w < 0) break;
        int4 tt;
        int c128;
        tg_work(a, w, nj, tt, c128);
        const bool act = wm * 64 < tt.z; // 整個 warp 的 64 列都是補齊的：跳過讀與 mma（acc 留 0，不寫補齊的列）
        for (int hf = 0; hf < 2; hf++) {
            const int j0 = c128 + hf * 64;
            float acc[4][4][4];
#pragma unroll
            for (int mt = 0; mt < 4; mt++)
#pragma unroll
                for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
            for (int j = 0; j < ns; j++, s++) {
                st = s % TG_NS;
                if (hf || j) tg_wait(fB + st, (s / TG_NS) & 1);
                const uint8_t *d = sm + st * TG_STG;
                if (act) tg_step(d, d + TG_A, d + 2 * TG_A, d + TG_OW, (68 * j) & 15, wm, wn, lane, acc);
                // 這個 stage 下一輪由 TMA（async proxy）寫：每個 thread 先 fence.proxy.async 再自己 arrive（每個讀過的 thread 都 arrive，
                // racecheck 才看得到讀在下一輪的寫之前；只由 lane 0 代表 arrive 時它報 WAR，同 hcup 的經驗）
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                tg_arrive(eB + st);
            }
            // 收尾：H = silu(g)·u（n8 組 2p = gate、2p + 1 = up，同一欄），每列 64 欄一組量化（同 qa4_calc：am、inv、r、d、s）
            float hv[4][2][4]; // [mt][h][2·p + e]
#pragma unroll
            for (int mt = 0; mt < 4; mt++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    float am = 0.f;
#pragma unroll
                    for (int p = 0; p < 2; p++)
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const float gg = acc[mt][2 * p][2 * h + e], uu = acc[mt][2 * p + 1][2 * h + e];
                            const float v = gg / (1.0f + expf(-gg)) * uu;
                            hv[mt][h][2 * p + e] = v;
                            am = fmaxf(am, fabsf(v));
                        }
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    if (tq == 0) amp[(wm * 64 + mt * 16 + gq + 8 * h) * 4 + wn] = am;
                }
            tg_bar(2, 32 * TG_CW);
            uint32_t pb1[4][2], pb2[4][2]; // 每列 2 組 × 2 個位元組（低 16 位元）
            float ams[4][2];
#pragma unroll
            for (int mt = 0; mt < 4; mt++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int i = wm * 64 + mt * 16 + gq + 8 * h;
                    const float4 a4 = *(const float4 *)(amp + i * 4);
                    const float am = fmaxf(fmaxf(a4.x, a4.y), fmaxf(a4.z, a4.w)); // max 與順序無關（同 qa4_calc）
                    ams[mt][h] = am;
                    const float inv = am > 0.f ? 127.f / am : 0.f;
                    int sacc = 0;
#pragma unroll
                    for (int p = 0; p < 2; p++) {
                        uint32_t b1 = 0, b2 = 0;
#pragma unroll
                        for (int e = 0; e < 2; e++) {
                            const float uq = hv[mt][h][2 * p + e] * inv, r = rintf(uq), dd = rintf((uq - r) * 254.f);
                            b1 |= ((uint32_t)(int)r & 255u) << (8 * e);
                            b2 |= ((uint32_t)(int)dd & 255u) << (8 * e);
                            sacc += 254 * (int)r + (int)dd;
                        }
                        pb1[mt][h] = p ? (pb1[mt][h] | (b1 << 16)) : b1;
                        pb2[mt][h] = p ? (pb2[mt][h] | (b2 << 16)) : b2;
                    }
                    sacc += __shfl_xor_sync(0xffffffffu, sacc, 1);
                    sacc += __shfl_xor_sync(0xffffffffu, sacc, 2);
                    if (tq == 0) spp[i * 4 + wn] = sacc;
                }
            tg_bar(2, 32 * TG_CW);
#pragma unroll
            for (int mt = 0; mt < 4; mt++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int i = wm * 64 + mt * 16 + gq + 8 * h;
                    if (i >= tt.z) continue;
                    const size_t prow = (size_t)(tt.y + i);
                    int8_t *r1 = a.h1 + prow * a.I + j0, *r2 = a.h2 + prow * a.I + j0;
#pragma unroll
                    for (int p = 0; p < 2; p++) {
                        const int g8 = 2 * wn + p; // 這列 64 欄裡的第 g8 組 8 欄（欄 8·g8 + 2tq + e），存的位置照每 32 個值的重排
                        const int base = (g8 >> 2) * 32, jj = g8 & 3, pos = base + (tq < 2 ? 4 * jj + 2 * tq : 16 + 4 * jj + 2 * tq - 4);
                        *(uint16_t *)(r1 + pos) = (uint16_t)(pb1[mt][h] >> (16 * p));
                        *(uint16_t *)(r2 + pos) = (uint16_t)(pb2[mt][h] >> (16 * p));
                    }
                    if (wn == 0 && tq == 0) {
                        const int4 s4 = *(const int4 *)(spp + i * 4);
                        a.hs[prow * (a.I / 64) + j0 / 64] = make_float2(ams[mt][h] / (127.f * 254.f), __int_as_float(s4.x + s4.y + s4.z + s4.w));
                    }
                }
        }
    }
}
// y 存區塊 int16：每列每 32 個值（一個 warp 的 32 欄，同一列在 tq 0…3 四個 lane）共用 FP32 scale。
// amax = max|acc|（四個 lane 的 8 個值，xor 1、2），inv = 32767 / amax，q = clamp(rint(acc·inv), ±32767)，ys = amax / 32767（amax = 0：q = 0、ys = 0）；
// 還原 = (float)q·ys（k_mcomb_q）。yq [P][D] int16、ys [P][D / 32]
template <class G>
__global__ void __launch_bounds__(G::NTH, 1) k_mdn_q8(const kq_sxmoe m, const int8_t *__restrict__ q1, const int8_t *__restrict__ q2,
                                                     const float2 *__restrict__ sc, const int4 *__restrict__ tiles, const int *__restrict__ ntile,
                                                     const int *__restrict__ lst, int16_t *__restrict__ yq, float *__restrict__ ys) {
    extern __shared__ __align__(16) uint8_t sm[];
    constexpr int MW = G::MW;
    const int nn = m.D / BN, ng = nn / MDN_L, nw = *ntile * ng;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gq = lane >> 2, tq = lane & 3, wm = warp / G::WN, wn = warp % G::WN;
    for (int w = blockIdx.x; w < nw; w += gridDim.x) {
        const int4 tt = tiles[w / ng];
        const int b0 = (w % ng) * MDN_L;
        const kq_sx_ent *ent;
        const uint8_t *slab = slab_of(m, tt.x, ent);
        if (ent->dn_code != Q8) continue;
        auto epi = [&](int b, const float(&acc)[MW][4][4]) {
            const int n0 = (b0 + b) * BN;
#pragma unroll
            for (int mt = 0; mt < MW; mt++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int i = wm * 16 * MW + mt * 16 + gq + 8 * h;
                    float am = 0.f;
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) am = fmaxf(am, fmaxf(fabsf(acc[mt][nt][2 * h]), fabsf(acc[mt][nt][2 * h + 1])));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    if (i >= tt.z) continue;
                    const float inv = am > 0.f ? 32767.f / am : 0.f;
                    const size_t row = (size_t)lst[tt.y + i];
                    int16_t *yr = yq + row * m.D + n0;
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {
                        const int c = wn * 32 + nt * 8 + 2 * tq;
                        const float a0 = fminf(fmaxf(rintf(acc[mt][nt][2 * h] * inv), -32767.f), 32767.f);
                        const float a1 = fminf(fmaxf(rintf(acc[mt][nt][2 * h + 1] * inv), -32767.f), 32767.f);
                        *(short2 *)(yr + c) = make_short2((short)a0, (short)a1);
                    }
                    if (tq == 0) ys[row * (m.D / 32) + (n0 + wn * 32) / 32] = am / 32767.f;
                }
        };
        float acc[MW][4][4];
        const Tile tl = {q1, q2, sc, nullptr, tt.y, tt.z, slab + ent->dn_offset, row_bytes<Q8>(m.I), b0 * BN, BN, 0, m.I};
        mainloop<Q8, G, true, decltype(epi), 1>(tl, sm, acc, MDN_L, epi);
        __syncthreads();
    }
}

// ---------------------------------------------------------------- routed down 的 TMA 版（k_mdn_tv；kpf_q8_moe 預設用它，編不出 tensor map 時走 k_mdn_q8）
// 真實路由（pf10k/mdnrt）：k_mdn_q8 在真實路由下不是 DRAM 受限（權重只讀一次、讀寫合計 ≈ 180 GB/s），時間多半是每步的固定成本與等待。
// 這裡改成搬運一個 thread（全部 TMA）＋8 個計算 warp，stage 之間用 mbarrier（full / empty）交接：
//   - 一步 = 256 列（down 的列 = 輸出 d）× 64 K（Q8_0 兩個區塊）；計算 warp cw 管這 256 列裡的 32·cw … 32·cw + 31 列、tile 的全部 128 格
//     （只算有資料的 m16），收尾同 k_mdn_q8 的區塊 int16（每列每 32 欄 = 一個 warp 的 32 列，warp 內做完）
//   - 工作 = tile × DV_L 組 256 列，tile 為主動態領取（計數器 = MoeWs.H 的第 32 個 int，k_mplan 歸零）
//   - 權重原樣 Q8_0（不預排）：TMA 2D，tensor map = 整個 slab 張量看成 [列][row_bytes(I)]、框 DV_BX × 256 列，x = 68j 往下對齊 16 B
//     （TMA 最內維起點要 16 B 對齊；o = 68j mod 16 ≤ 12 → o + 68 ≤ DV_BX）；body_offset 不是列寬整數倍、但 16 B 對齊的 expert 改用每列一個 bulk copy
//   - activation（h1、h2 在格子順序裡 tile 的列連續）：各一個 tensor map [P][I]，框 64 B × 32 列、64B swizzle（= ldmatrix 讀的 XOR 版面，
//     stage 1024 B 對齊）；hs [P][I / 64] float2 看成 [P][I / 8 B]，框 16 B × 32 列（這步的 scale 在 16 B 裡第 (j & 1) 個 float2）；只搬 ceil(z / 32) 框
//   - 權重環 DV_NSW 級、activation 環 DV_NSA 級（權重最多多搬 DV_NSW − DV_NSA 步）；計算 warp 每步把 B 片段與 d 讀進暫存器、用掉之後就交還
//     權重 stage，再算 activation；每個計算 thread 交還前 fence.proxy.async 再自己 arrive
//   - L2 預讀：每步用 tensor prefetch 預讀 DV_PD 步之後那一步的權重框（跨到下一個工作：先領下一個工作）
// 數值：每個 (格, 列) 的整數和、scale、fmaf 順序同 mainloop<Q8>，收尾同 k_mdn_q8 → 與 k_mdn_q8 逐位元相同
constexpr int DV_BX = 80, DV_W = 256 * DV_BX, DV_A1 = 128 * 64, DV_HS = 128 * 16, DV_A = 2 * DV_A1 + DV_HS; // 權重 stage 20480 B、activation 18432 B
constexpr int DV_NSW = 3, DV_NSA = 2, DV_L = 2, DV_PD = 2, DV_RP = 40;
constexpr int DV_SMEM = 1024 + DV_NSW * DV_W + DV_NSA * DV_A + 16 * (DV_NSA + 2 * (DV_NSW + DV_NSA)); // 99520 B（＋static 1 KB）
static_assert(DV_W % 1024 == 0 && DV_A % 1024 == 0, "stage 1024 B 對齊（64B swizzle）");
// 暫存器：同 k_mgu_tg（TG_NT 個 thread、啟動時每個 TG_REG），搬運 .dec 到 DV_RP、計算 .inc 到 DV_CR；總量不可超過池（不然 .inc 會一直等）
constexpr int DV_CR = ((TG_NT * TG_REG - 128 * DV_RP) / (32 * TG_CW)) / 8 * 8;
static_assert(128 * DV_RP + 32 * TG_CW * DV_CR <= TG_NT * TG_REG && DV_RP % 8 == 0 && DV_RP >= 24 && DV_CR <= 256, "setmaxnreg 的總量超過暫存器池");
// 環：權重游標最多領先 activation 游標 DV_NSW − DV_NSA 步，且換工作時 activation 直接接權重游標（aw = ww）→ 權重至少領先一步：
// DV_NSW < DV_NSA 時這兩個條件不成立、搬運端會等計算端還拿不到的 stage（卡死）；activation 至少 1 級
static_assert(DV_NSW >= DV_NSA && DV_NSA >= 1, "k_mdn_tv：權重環的級數要 ≥ activation 環");
struct DvArgs {
    const int4 *tiles;
    const int *ntile, *lst;
    int *ctr;
    int16_t *yq;
    float *ys;
    int D, I;
};
struct DvMaps {
    CUtensorMap tw, ta1, ta2, ths;
};
__device__ __forceinline__ void dv_pf(const CUtensorMap *m, int c0, int c1) {
    asm volatile("cp.async.bulk.prefetch.tensor.2d.L2.global.tile [%0, {%1, %2}];\n" ::"l"((uint64_t)m), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void dv_bulk(void *dst, const void *src, int bytes, uint64_t *b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(tg_sa(dst)), "l"(src), "r"(bytes),
                 "r"(tg_sa(b))
                 : "memory");
}
// 搬運端的一個工作
struct DvWork {
    int w, z, y, b0, y0; // 工作、tile 列數、tile 起點（h 的列）、第一組 256 列、這個 expert 的 down 第 0 列在 tensor map 的列號
    bool ok, tma;
    const uint8_t *wb;
};
__device__ __forceinline__ DvWork dv_get(const DvArgs &a, const kq_sxmoe &m, int w, int nw, int ng, int rb) {
    DvWork t;
    t.w = w;
    t.ok = false;
    if (w >= nw) return t;
    const int4 tt = a.tiles[w / ng];
    const kq_sx_ent ent = m.dir[tt.x];
    t.z = tt.z, t.y = tt.y, t.b0 = (w % ng) * DV_L;
    if (ent.dn_code != Q8) return t; // 同 k_mdn_q8：不是 Q8 的 expert 跳過
    const uint64_t bo = ent.body_offset + ent.dn_offset;
    if (bo & 15) __trap(); // GGUF 的 tensor 資料至少 32 B 對齊，不會發生
    // 64 位元除法是 extern 呼叫：以 16 位元組為單位用 32 位元算（< 64 GiB）
    const uint32_t o16 = (uint32_t)(bo >> 4), r16 = (uint32_t)rb >> 4;
    t.tma = o16 % r16 == 0;
    t.y0 = (int)(o16 / r16);
    t.wb = (const uint8_t *)m.base + bo;
    t.ok = true;
    return t;
}
__device__ __forceinline__ void dv_use(uint32_t a) { asm volatile("" ::"r"(a) : "memory"); }
// B 片段與 d（warp cw 的 32 列）；回傳讀到的值的 xor（呼叫端「用掉」它，確定讀完才交還 stage）
__device__ __forceinline__ uint32_t dv_ldb(const uint8_t *WB, int o, int cw, int lane, uint32_t (&bf)[4][2][2], float (&dv)[4][2][2]) {
    const int gq = lane >> 2, tq = lane & 3;
    uint32_t dep = 0;
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
        const uint8_t *row = WB + (cw * 32 + nt * 8 + gq) * DV_BX + o + 8 * tq;
        const uint32_t w0 = tg_ld(row), w1 = tg_ld(row + 4), w2 = tg_ld(row + 8); // 區塊 0 的 payload 從 o + 2 起
        bf[nt][0][0] = __funnelshift_r(w0, w1, 16);
        bf[nt][0][1] = __funnelshift_r(w1, w2, 16);
        bf[nt][1][0] = tg_ld(row + 36); // 區塊 1 的 payload 從 o + 36 起
        bf[nt][1][1] = tg_ld(row + 40);
        dep ^= bf[nt][0][0] ^ bf[nt][0][1] ^ bf[nt][1][0] ^ bf[nt][1][1];
    }
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const uint8_t *row = WB + (cw * 32 + nt * 8 + 2 * tq + e) * DV_BX + o;
            const uint32_t h0 = tg_ld(row), h1 = tg_ld(row + 32);
            dep ^= h0 ^ h1;
            dv[nt][e][0] = __half2float(__ushort_as_half((unsigned short)(h0 & 0xffffu)));
            dv[nt][e][1] = __half2float(__ushort_as_half((unsigned short)(h1 >> 16)));
        }
    return dep;
}
// 同 mainloop<Q8>：每個區塊一個整數和 v = 254·Σ q1·w + Σ q2·w，u = fl(v_0)·d_0、u = fmaf(fl(v_1), d_1, u)、acc = fmaf(u, xs, acc)
__device__ __forceinline__ void dv_mma(const uint8_t *A1, const uint8_t *A2, const uint8_t *SC, int nmt, int lane, const uint32_t (&bf)[4][2][2],
                                       const float (&dv)[4][2][2], float (&acc)[8][4][4]) {
    const int gq = lane >> 2;
#pragma unroll
    for (int mt = 0; mt < 8; mt++) {
        if (mt >= nmt) break;
        float u[4][4];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            int ia[4][4];
#pragma unroll
            for (int nt = 0; nt < 4; nt++) ia[nt][0] = ia[nt][1] = ia[nt][2] = ia[nt][3] = 0;
#pragma unroll
            for (int sl = 0; sl < 2; sl++) {
                if (sl) {
#pragma unroll
                    for (int nt = 0; nt < 4; nt++)
#pragma unroll
                        for (int i = 0; i < 4; i++) ia[nt][i] *= 254;
                }
                const int r = mt * 16 + (lane & 15), cc = 2 * c + (lane >> 4);
                uint32_t af[4];
                kmma::ldsm_x4(af[0], af[1], af[2], af[3], (sl ? A2 : A1) + r * KS + ((cc ^ ((r >> 1) & 3)) << 4));
#pragma unroll
                for (int nt = 0; nt < 4; nt++) mma_ss(ia[nt], af, bf[nt][c][0], bf[nt][c][1]);
            }
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++)
                    u[nt][i] = c ? fmaf((float)ia[nt][i], dv[nt][i & 1][1], u[nt][i]) : __fmul_rn((float)ia[nt][i], dv[nt][i & 1][0]);
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const float sv = ((const float *)SC)[(mt * 16 + gq + 8 * h) * 4];
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) acc[mt][nt][2 * h + e] = fmaf(u[nt][2 * h + e], sv, acc[mt][nt][2 * h + e]);
        }
    }
}
__global__ void __launch_bounds__(TG_NT, 1) k_mdn_tv(const __grid_constant__ DvArgs a, const __grid_constant__ DvMaps mp, const kq_sxmoe m) {
    extern __shared__ uint8_t smraw[];
    uint8_t *sm = smraw + ((1024 - (tg_sa(smraw) & 1023)) & 1023);
    uint8_t *sw = sm, *sa = sm + DV_NSW * DV_W;
    int *wid = (int *)(sa + DV_NSA * DV_A); // [DV_NSA]：activation stage 屬於哪個工作（-1 = 結束）
    uint64_t *fW = (uint64_t *)(sa + DV_NSA * DV_A + 16 * DV_NSA), *eW = fW + DV_NSW, *fA = eW + DV_NSW, *eA = fA + DV_NSA;
    __shared__ int s_lst[2][128]; // 這個工作的 y 列號（依工作奇偶兩份）
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        for (int i = 0; i < DV_NSW; i++) tg_mbinit(fW + i, 1), tg_mbinit(eW + i, 32 * TG_CW);
        for (int i = 0; i < DV_NSA; i++) tg_mbinit(fA + i, 1), tg_mbinit(eA + i, 32 * TG_CW);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    const int ng = a.D / (256 * DV_L), nw = *a.ntile * ng, ns = a.I / 64, rb = a.I / 32 * 34, nq = DV_L * ns;
    if (warp >= TG_CW) { // ---- 搬運：一個 thread；權重游標（ww、wq、sW）先走、activation 游標（aw、aq、sA）跟著同一串工作
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(DV_RP));
#endif
        if (threadIdx.x != 32 * TG_CW) return;
        auto fetch = [&]() {
            DvWork t;
            do t = dv_get(a, m, atomicAdd(a.ctr, 1), nw, ng, rb); while (t.w < nw && !t.ok);
            return t;
        };
        constexpr int LW = DV_NSW - DV_NSA;
        DvWork aw = fetch(), ww = aw, wn;
        bool haveN = false;
        int sW = 0, sA = 0, wq = 0, aq = 0;
        for (;;) {
            while (ww.w < nw && sW <= sA + LW) {
                if (!haveN && wq == nq - DV_PD - 1) wn = fetch(), haveN = true;
                const int q2 = wq + DV_PD; // 預讀 DV_PD 步之後那一步的權重框
                if (q2 < nq) {
                    if (ww.tma) dv_pf(&mp.tw, (68 * (q2 % ns)) & ~15, ww.y0 + (ww.b0 + q2 / ns) * 256);
                } else if (haveN && wn.w < nw && wn.tma) {
                    const int q3 = q2 - nq;
                    dv_pf(&mp.tw, (68 * (q3 % ns)) & ~15, wn.y0 + (wn.b0 + q3 / ns) * 256);
                }
                const int st = sW % DV_NSW, b = wq / ns, j = wq - b * ns;
                tg_wait(eW + st, ((sW / DV_NSW) & 1) ^ 1);
                uint8_t *d = sw + st * DV_W;
                tg_expect(fW + st, DV_W);
                const int x0 = (68 * j) & ~15, rr = (ww.b0 + b) * 256;
                if (ww.tma) tg_tma2(d, &mp.tw, x0, ww.y0 + rr, fW + st);
                else // 每列 [x0, x0 + DV_BX)（I % 256 == 0 → 最後一步 x0 + DV_BX = rb，不越界）
                    for (int r = 0; r < 256; r++) dv_bulk(d + r * DV_BX, ww.wb + (size_t)(rr + r) * rb + x0, DV_BX, fW + st);
                sW++;
                if (++wq == nq) {
                    wq = 0;
                    ww = haveN ? wn : fetch();
                    haveN = false;
                }
            }
            const int st = sA % DV_NSA;
            tg_wait(eA + st, ((sA / DV_NSA) & 1) ^ 1);
            if (aw.w >= nw) {
                wid[st] = -1;
                tg_arrive(fA + st);
                break;
            }
            uint8_t *d = sa + st * DV_A;
            wid[st] = aw.w;
            const int nb = (aw.z + 31) >> 5, j = aq % ns;
            tg_expect(fA + st, nb * (2 * 32 * 64 + 32 * 16));
            for (int bb = 0; bb < nb; bb++) {
                tg_tma2(d + bb * 2048, &mp.ta1, 64 * j, aw.y + 32 * bb, fA + st);
                tg_tma2(d + DV_A1 + bb * 2048, &mp.ta2, 64 * j, aw.y + 32 * bb, fA + st);
                tg_tma2(d + 2 * DV_A1 + bb * 512, &mp.ths, 16 * (j >> 1), aw.y + 32 * bb, fA + st);
            }
            sA++;
            if (++aq == nq) {
                aq = 0;
                aw = ww; // 權重游標至少領先一步 → 已經在下一個工作
            }
        }
        return;
    }
    // ---- 計算（8 warp）；暫存器池 384 × 168 = 搬運 128 × DV_RP＋計算 256 × DV_CR（232）
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(DV_CR));
#endif
    const int cw = warp, gq = lane >> 2, tq = lane & 3;
    int s = 0;
    for (int k = 0;; k++) {
        tg_wait(fA + s % DV_NSA, (s / DV_NSA) & 1);
        const int w = wid[s % DV_NSA];
        if (w < 0) break;
        const int4 tt = a.tiles[w / ng];
        const int b0 = (w % ng) * DV_L, nmt = (tt.z + 15) >> 4;
        int *ls = s_lst[k & 1];
        if (cw == 0)
#pragma unroll
            for (int i = lane; i < 128; i += 32) ls[i] = i < tt.z ? __ldg(a.lst + tt.y + i) : -1;
        tg_bar(2, 32 * TG_CW); // 每個 warp 都做完上一個工作的收尾才會到這裡；這次的 ls 在收尾之前一定寫好
        for (int b = 0; b < DV_L; b++) {
            float acc[8][4][4];
#pragma unroll
            for (int mt = 0; mt < 8; mt++)
#pragma unroll
                for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
            for (int j = 0; j < ns; j++, s++) {
                const int stA = s % DV_NSA, stW = s % DV_NSW;
                if (b || j) tg_wait(fA + stA, (s / DV_NSA) & 1);
                tg_wait(fW + stW, (s / DV_NSW) & 1);
                uint32_t bf[4][2][2];
                float dv[4][2][2];
                dv_use(dv_ldb(sw + stW * DV_W, (68 * j) & 15, cw, lane, bf, dv));
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                tg_arrive(eW + stW);
                const uint8_t *d = sa + stA * DV_A;
                dv_mma(d, d + DV_A1, d + 2 * DV_A1 + (j & 1) * 8, nmt, lane, bf, dv, acc);
                asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
                tg_arrive(eA + stA);
            }
            // 收尾：區塊 int16（同 k_mdn_q8：每列每 32 欄 amax、inv = 32767 / amax、q = clamp(rint(acc·inv))、ys = amax / 32767）
            const int n0 = (b0 + b) * 256 + cw * 32;
#pragma unroll
            for (int mt = 0; mt < 8; mt++) {
                if (mt >= nmt) break;
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    float am = 0.f;
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) am = fmaxf(am, fmaxf(fabsf(acc[mt][nt][2 * h]), fabsf(acc[mt][nt][2 * h + 1])));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    const int yr0 = ls[mt * 16 + gq + 8 * h];
                    if (yr0 < 0) continue;
                    const float inv = am > 0.f ? 32767.f / am : 0.f;
                    const size_t row = (size_t)yr0;
                    int16_t *yr = a.yq + row * a.D + n0;
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {
                        const float a0 = fminf(fmaxf(rintf(acc[mt][nt][2 * h] * inv), -32767.f), 32767.f);
                        const float a1 = fminf(fmaxf(rintf(acc[mt][nt][2 * h + 1] * inv), -32767.f), 32767.f);
                        *(short2 *)(yr + nt * 8 + 2 * tq) = make_short2((short)a0, (short)a1);
                    }
                    if (tq == 0) a.ys[row * (a.D / 32) + n0 / 32] = am / 32767.f;
                }
            }
        }
    }
}

// out[t][d] += Σ_k w10[t][k]·y[t·topk + k][d]（k 由小到大，fmaf，同 kq 的 k_moe_comb），每個 thread 4 個 d
__global__ void k_mcomb(int T, int E, int topk, int D, const int32_t *__restrict__ ids, const float *__restrict__ w10, const float *__restrict__ y,
                        float *__restrict__ out, int ldo) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x, nd = D / 4;
    if (i >= (long)T * nd) return;
    const int t = (int)(i / nd), d = (int)(i - (long)t * nd) * 4;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < topk; k++) {
        const int e = ids[t * topk + k];
        if (e < 0 || e >= E) continue;
        const float wv = w10[t * topk + k];
        const float4 a = *(const float4 *)(y + ((size_t)t * topk + k) * D + d);
        v[0] = fmaf(wv, a.x, v[0]);
        v[1] = fmaf(wv, a.y, v[1]);
        v[2] = fmaf(wv, a.z, v[2]);
        v[3] = fmaf(wv, a.w, v[3]);
    }
    float4 *op = (float4 *)(out + (size_t)t * ldo + d);
    const float4 o = *op;
    *op = make_float4(o.x + v[0], o.y + v[1], o.z + v[2], o.w + v[3]);
}
// 同 k_mcomb，y 是 k_mdn_q8 的區塊 int16（值 = (float)q·ys，再同樣的 fmaf）
__global__ void k_mcomb_q(int T, int E, int topk, int D, const int32_t *__restrict__ ids, const float *__restrict__ w10, const int16_t *__restrict__ yq,
                          const float *__restrict__ ys, float *__restrict__ out, int ldo) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x, nd = D / 4;
    if (i >= (long)T * nd) return;
    const int t = (int)(i / nd), d = (int)(i - (long)t * nd) * 4;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < topk; k++) {
        const int e = ids[t * topk + k];
        if (e < 0 || e >= E) continue;
        const float wv = w10[t * topk + k];
        const size_t p = (size_t)t * topk + k;
        const short4 q = *(const short4 *)(yq + p * D + d);
        const float sv = ys[p * (D / 32) + d / 32];
        v[0] = fmaf(wv, (float)q.x * sv, v[0]);
        v[1] = fmaf(wv, (float)q.y * sv, v[1]);
        v[2] = fmaf(wv, (float)q.z * sv, v[2]);
        v[3] = fmaf(wv, (float)q.w * sv, v[3]);
    }
    float4 *op = (float4 *)(out + (size_t)t * ldo + d);
    const float4 o = *op;
    *op = make_float4(o.x + v[0], o.y + v[1], o.z + v[2], o.w + v[3]);
}

} // namespace kq8

extern "C" size_t kpf_q4_qa_bytes(int T, int K) { return kq8::qa_bytes(T, K); }

extern "C" void kpf_q4_qa_view(void *buf, int T, int K, kpf_q4a *a) {
    int8_t *q1, *q2;
    float2 *sc;
    kq8::qa_carve(buf, T, K, q1, q2, sc);
    *a = (kpf_q4a){q1, q2, sc, T, K};
}
static int qa_launch(kpf_stream s, bool silu, int T, int K, const float *x, const float *u, int ldx, void *buf, kpf_q4a *a) {
    if (T < 1 || K < 128 || K % 128 || ldx < K || ldx % 4 || (((uintptr_t)x | (uintptr_t)u) & 15) || ((uintptr_t)buf & 255)) return KPF_EARG;
    kpf_q4_qa_view(buf, T, K, a);
    int8_t *q1 = (int8_t *)a->q1, *q2 = (int8_t *)a->q2;
    float2 *sc = (float2 *)a->sc;
    const long nw = (long)T * (K / 128);
    const unsigned nb = (unsigned)((nw + 7) / 8);
    const cudaStream_t st = (cudaStream_t)s;
    if (silu) kq8::k_qa<true><<<nb, 256, 0, st>>>(x, u, ldx, K, nw, q1, q2, sc);
    else kq8::k_qa<false><<<nb, 256, 0, st>>>(x, u, ldx, K, nw, q1, q2, sc);
    return (int)cudaGetLastError();
}
extern "C" int kpf_q4_qa(kpf_stream s, int T, int K, const float *x, int ldx, void *buf, kpf_q4a *a) { return qa_launch(s, false, T, K, x, nullptr, ldx, buf, a); }
extern "C" int kpf_q4_qa_silu(kpf_stream s, int T, int K, const float *g, const float *u, int ldx, void *buf, kpf_q4a *a) {
    if (!u) return KPF_EARG;
    return qa_launch(s, true, T, K, g, u, ldx, buf, a);
}

// shared expert 的 gate | up + silu·u + 量化一個 kernel（k_mgu_q8）：結果同 kpf_q4_gemm（gate、up 各 STORE）→ kpf_q8_qa_silu，逐位元相同。
// x：輸入的 kpf_q4_qa（K = D）；Wg、Wu：Q8_0 [I][D]；ws：kpf_q8_shared_ws_bytes()；buf：kpf_q4_qa_bytes(T, I)，*a = 給 down 的 activation
extern "C" size_t kpf_q8_shared_ws_bytes(void) { return (size_t)kq8::MGU_NB * kq8::BM * 64 * 4; }
extern "C" int kpf_q8_shared_gu(kpf_stream s, const kpf_q4a *x, const void *Wg, const void *Wu, int T, int D, int I, void *ws, void *buf, kpf_q4a *a) {
    if (!x || !Wg || !Wu || !ws || T < 1 || x->T < T || x->K != D || D % 256 || I % 256 || ((uintptr_t)buf & 255)) return KPF_EARG;
    using namespace kq8;
    static int nsm = 0;
    constexpr int smem = smem_bytes<Q8>();
    if (!nsm) {
        int dev;
        cudaError_t e = cudaGetDevice(&dev);
        if (e == cudaSuccess) e = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (e == cudaSuccess) e = cudaFuncSetAttribute(k_mgu_q8, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) { nsm = 0; return (int)e; }
    }
    kpf_q4_qa_view(buf, T, I, a);
    const kq_sxmoe m = {nullptr, nullptr, 1, D, I, 1, 0};
    const int nw = (T + BM - 1) / BM * (I / 128), nb = nw < nsm ? nw : nsm < MGU_NB ? nsm : MGU_NB;
    k_mgu_q8<<<nb, NTD, smem, (cudaStream_t)s>>>(m, x->q1, x->q2, (const float2 *)x->sc, (int8_t *)a->q1, (int8_t *)a->q2, (float2 *)a->sc,
                                                 (const uint8_t *)Wg, (const uint8_t *)Wu, T);
    return (int)cudaGetLastError();
}

// 單片量化（kpf_q4a 的 q2 = NULL，見 q4mm.cuh 的 qa4_one）：FP32 [T][K] → buf（kpf_q4_qa_bytes 的版面，q2 那塊不用）
__global__ void __launch_bounds__(256) k_qa1(const float *__restrict__ x, int ldx, int K, long nw, int8_t *__restrict__ q, float2 *__restrict__ sc) {
    const long wi = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (wi >= nw) return;
    const int lane = threadIdx.x & 31, wpr = K >> 7;
    const long t = wi / wpr;
    const int c0 = (int)(wi - t * wpr) * 128 + (lane >> 4) * 64;
    const float4 a = *(const float4 *)(x + t * ldx + c0 + (lane & 15) * 4);
    float v[4] = {a.x, a.y, a.z, a.w};
    kq8::qa4m(v, lane, q + t * K, nullptr, c0, sc + t * (K / 64) + c0 / 64);
}
extern "C" int kpf_q8_qa1(kpf_stream s, int T, int K, const float *x, int ldx, void *buf, kpf_q4a *a) {
    if (T < 1 || K < 128 || K % 128 || ldx < K || ldx % 4 || ((uintptr_t)x & 15) || ((uintptr_t)buf & 255)) return KPF_EARG;
    kpf_q4_qa_view(buf, T, K, a);
    a->q2 = nullptr;
    const long nw = (long)T * (K / 128);
    k_qa1<<<(unsigned)((nw + 7) / 8), 256, 0, (cudaStream_t)s>>>(x, ldx, K, nw, (int8_t *)a->q1, (float2 *)a->sc);
    return (int)cudaGetLastError();
}
extern "C" int kpf_q8_qa_silu(kpf_stream s, int T, int K, const float *g, const float *u, int ldx, void *buf, kpf_q4a *a) {
    if (!u || T < 1 || K < 128 || K % 128 || ldx < K || ldx % 4 || (((uintptr_t)g | (uintptr_t)u) & 15) || ((uintptr_t)buf & 255)) return KPF_EARG;
    kpf_q4_qa_view(buf, T, K, a);
    const long nw = (long)T * (K / 128);
    kq8::k_qa_silu_nr<<<(unsigned)((nw + 7) / 8), 256, 0, (cudaStream_t)s>>>(g, u, ldx, K, nw, (int8_t *)a->q1, (int8_t *)a->q2, (float2 *)a->sc);
    return (int)cudaGetLastError();
}
extern "C" int kpf_q8_qa_silu_dc(kpf_stream s, int T, int K, const float *g, const float *u, int ldx, void *buf, kpf_q4a *a) {
    return kpf_q8_qa_silu_dc1(s, T, K, g, u, ldx, buf, a, 0);
}
extern "C" int kpf_q8_qa_silu_dc1(kpf_stream s, int T, int K, const float *g, const float *u, int ldx, void *buf, kpf_q4a *a, int one) {
    if (!u || T < 1 || K < 128 || K % 128 || ldx < K || ldx % 32 || (((uintptr_t)g | (uintptr_t)u) & 127) || ((uintptr_t)buf & 255)) return KPF_EARG;
    kpf_q4_qa_view(buf, T, K, a);
    if (one) a->q2 = nullptr;
    const long nw = (long)T * (K / 128);
    kq8::k_qa_silu_nr<true><<<(unsigned)((nw + 7) / 8), 256, 0, (cudaStream_t)s>>>(g, u, ldx, K, nw, (int8_t *)a->q1, (int8_t *)a->q2, (float2 *)a->sc);
    return (int)cudaGetLastError();
}

extern "C" int kpf_q4_gemm(kpf_stream s, const kpf_q4a *a, const void *W, int type, int N, float *y, int ldy, int mode, const float *g) {
    if (!a || a->T < 1 || a->K % 256 || N < 1 || N % 2 || ldy < N || ldy % 2 || ((uintptr_t)y & 7) || (mode == KPF_GM_ROWS && !g))
        return KPF_EARG;
    const cudaStream_t st = (cudaStream_t)s;
    switch (type) {
    case 204: return kq8::launch_m<4>(st, a, W, N, y, ldy, mode, g);
    case 205: return kq8::launch_m<5>(st, a, W, N, y, ldy, mode, g);
    case 206: return kq8::launch_m<6>(st, a, W, N, y, ldy, mode, g);
    case 208: return kq8::launch_m<8>(st, a, W, N, y, ldy, mode, g);
    case KQ_Q8_0:
        if ((uintptr_t)W & 15) return KPF_EALIGN;
        return kq8::launch_m<kq8::Q8>(st, a, W, N, y, ldy, mode, g);
    default: return KPF_ETYPE;
    }
}
extern "C" void kpf_q4_gemm_path(int path) { kq8::q8_path = path; }

extern "C" int kpf_q4_hc_up(kpf_stream s, const kpf_q4a *a, const void *W, int type, const float *h, const float *r, const float *norm, float *x) {
    if (!a || a->T < 1 || a->K % 256) return KPF_EARG;
    const cudaStream_t st = (cudaStream_t)s;
    switch (type) {
    case 204: return kq8::launch_hcup<4>(st, a, W, h, r, norm, x);
    case 205: return kq8::launch_hcup<5>(st, a, W, h, r, norm, x);
    case 206: return kq8::launch_hcup<6>(st, a, W, h, r, norm, x);
    case 208: return kq8::launch_hcup<8>(st, a, W, h, r, norm, x);
    default: return KPF_ETYPE;
    }
}

// 量測用（q8_test exp-mgu）：part 位元 1 = gate_up、2 = down＋合併；hq = h1/h2/hs 在 ws 裡的位置
static int g_moe_part = 3;
extern "C" void kpf_q8_moe_part(int p) { g_moe_part = p; }
extern "C" void *kpf_q8_moe_hq(void *ws, int T, const kq_sxmoe *m, int **lst) {
    const kq8::MoeWs w = kq8::moe_carve(ws, T, m->E, m->topk, m->D, m->I);
    *lst = w.lst;
    return w.hq;
}
// k_mgu_tg 的 tensor map：整個 slab 張量看成 [列][row_bytes(D)]、框 TG_BX × 64 列（cuTensorMapEncodeTiled 經 cudaGetDriverEntryPointByVersion，不連 libcuda）。
// 列數 2^25（slab 張量的實際大小不在 kq_sxmoe 裡；只會讀目錄指到的列，邊界只影響越界補 0；2^31 列時 TMA 是 illegal instruction）
using TgEnc = CUresult (*)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
                           const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static bool tg_map(CUtensorMap *tm, const void *base, size_t rb) {
    static TgEnc f = nullptr;
    static bool tried = false;
    if (!tried) {
        tried = true;
        void *p = nullptr;
        cudaDriverEntryPointQueryResult q;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && q == cudaDriverEntryPointSuccess)
            f = (TgEnc)p;
    }
    if (!f || ((uintptr_t)base & 15) || rb % 16) return false;
    const cuuint64_t dim[2] = {rb, 1ull << 25}, str[1] = {rb};
    const cuuint32_t box[2] = {(cuuint32_t)kq8::TG_BX, 64}, es[2] = {1, 1};
    return f(tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, (void *)base, dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
// k_mdn_tv 的 tensor map（同 tg_map 經 cudaGetDriverEntryPointByVersion 取 cuTensorMapEncodeTiled）
static bool dv_map(CUtensorMap *tm, const void *base, uint64_t d0, uint64_t d1, uint64_t stride, uint32_t b0, uint32_t b1, CUtensorMapSwizzle sw) {
    static TgEnc f = nullptr;
    static bool tried = false;
    if (!tried) {
        tried = true;
        void *p = nullptr;
        cudaDriverEntryPointQueryResult q;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && q == cudaDriverEntryPointSuccess)
            f = (TgEnc)p;
    }
    if (!f || ((uintptr_t)base & 15) || stride % 16) return false;
    const cuuint64_t dim[2] = {d0, d1}, str[1] = {stride};
    const cuuint32_t box[2] = {b0, b1}, es[2] = {1, 1};
    return f(tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, (void *)base, dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
extern "C" int kpf_q8_moe(kpf_stream s, const kq_sxmoe *m, const kpf_q4a *x, const int32_t *ids, const float *w10, int T, void *ws, float *out,
                          int ldo) {
    if (!m || !x || T < 1 || x->T < T || x->K != m->D || m->sxd || m->E < 1 || m->E > 1024 || m->D % (kq8::BN * kq8::MDN_L) || m->I % 256 ||
        ldo < m->D || ldo % 4 || ((uintptr_t)out & 15) || ((uintptr_t)ws & 255))
        return KPF_EARG;
    using namespace kq8;
    const cudaStream_t st = (cudaStream_t)s;
    static int nsm = 0;
    static bool init = false;
    constexpr int smem = smem_bytes<Q8>();
    if (!init) {
        int dev;
        cudaError_t e = cudaGetDevice(&dev);
        if (e == cudaSuccess) e = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (e == cudaSuccess) e = cudaFuncSetAttribute(k_mgu_tg, cudaFuncAttributeMaxDynamicSharedMemorySize, TG_SMEM);
        cudaFuncAttributes fa;
        if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, k_mgu_tg);
        if (e == cudaSuccess && fa.numRegs != TG_REG) return KPF_EARG; // 編出的暫存器數不是 TG_REG：setmaxnreg 的分配會不對（見 TG_CR）
        if (e == cudaSuccess) e = cudaFuncSetAttribute(k_mdn_q8<DnG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e == cudaSuccess) e = cudaFuncSetAttribute(k_mdn_tv, cudaFuncAttributeMaxDynamicSharedMemorySize, DV_SMEM);
        if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, k_mdn_tv);
        if (e == cudaSuccess && fa.numRegs != TG_REG) return KPF_EARG; // 同上（DV_CR）
        if (e != cudaSuccess) return (int)e;
        init = true;
    }
    const MoeWs w = moe_carve(ws, T, m->E, m->topk, m->D, m->I);
    const int P = w.P;
    cudaError_t e = cudaMemsetAsync(w.cnt, 0, (size_t)m->E * 4, st);
    if (e != cudaSuccess) return (int)e;
    k_mcount<<<(P + 255) / 256, 256, 0, st>>>(ids, P, m->E, w.cnt);
    k_mplan<<<1, (m->E + 31) / 32 * 32, 0, st>>>(m->E, w.cnt, w.off, w.fill, w.tiles, w.ntile, (int *)w.H);
    k_mscatter<<<(P + 255) / 256, 256, 0, st>>>(ids, P, m->E, m->topk, w.off, w.fill, w.lst, w.tok);
    int8_t *h1, *h2;
    float2 *hs;
    qa_carve(w.hq, P, m->I, h1, h2, hs);
    // tensor map 依 slab 張量的位址編一次（GGUF：所有層同一個張量）；編不出來時 k_mgu_tg 的權重改用 cp.async（usetma = 0）
    static CUtensorMap tmap;
    static const void *tbase = nullptr;
    static bool tg_ok = false;
    if (tbase != m->base) tg_ok = tg_map(&tmap, m->base, row_bytes<Q8>(m->D)), tbase = m->base;
    if (g_moe_part & 1) {
        TgArgs a;
        a.q1 = x->q1, a.q2 = x->q2, a.sc = (const float2 *)x->sc, a.tiles = w.tiles, a.ntile = w.ntile, a.tok = w.tok, a.ctr = (int *)w.H;
        a.h1 = h1, a.h2 = h2, a.hs = hs, a.D = m->D, a.I = m->I;
        k_mgu_tg<<<nsm, TG_NT, TG_SMEM, st>>>(a, tmap, *m, tg_ok ? 1 : 0);
    }
    if (!(g_moe_part & 2)) return (int)cudaGetLastError();
    // y 的位置（FP32 [P][D] 那塊）放區塊 int16：yq [P][D]，之後 ys [P][D / 32]
    int16_t *yq = (int16_t *)w.y;
    float *ys = (float *)((char *)w.y + al256((size_t)P * m->D * 2));
    // k_mdn_tv 的 tensor map：權重（slab 張量 [列][row_bytes(I)]，2^27 列，框 DV_BX × 256 列）依 slab 位址編一次；activation 依 h1 位址與 P
    static CUtensorMap dwmap;
    static const void *dwbase = nullptr;
    static bool dw_ok = false;
    if (dwbase != m->base) dw_ok = dv_map(&dwmap, m->base, row_bytes<Q8>(m->I), 1ull << 27, row_bytes<Q8>(m->I), DV_BX, 256, CU_TENSOR_MAP_SWIZZLE_NONE), dwbase = m->base;
    static DvMaps dmp;
    static const void *dhb = nullptr;
    static int dhP = 0;
    static bool dh_ok = false;
    if (dw_ok && (dhb != h1 || dhP != P)) {
        dh_ok = dv_map(&dmp.ta1, h1, m->I, P, m->I, 64, 32, CU_TENSOR_MAP_SWIZZLE_64B) && dv_map(&dmp.ta2, h2, m->I, P, m->I, 64, 32, CU_TENSOR_MAP_SWIZZLE_64B) &&
                dv_map(&dmp.ths, hs, m->I / 8, P, m->I / 8, 16, 32, CU_TENSOR_MAP_SWIZZLE_NONE);
        dhb = h1, dhP = P;
    }
    if (dw_ok && dh_ok) { // 編不出 tensor map 時走 k_mdn_q8（k_mdn_tv 的 activation 只有 TMA 路徑）
        dmp.tw = dwmap;
        DvArgs a;
        a.tiles = w.tiles, a.ntile = w.ntile, a.lst = w.lst, a.ctr = (int *)w.H + 32, a.yq = yq, a.ys = ys, a.D = m->D, a.I = m->I;
        k_mdn_tv<<<nsm, TG_NT, DV_SMEM, st>>>(a, dmp, *m);
    } else
        k_mdn_q8<DnG><<<nsm, DnG::NTH, smem, st>>>(*m, h1, h2, hs, w.tiles, w.ntile, w.lst, yq, ys);
    const long nc = (long)T * (m->D / 4);
    k_mcomb_q<<<(unsigned)((nc + 255) / 256), 256, 0, st>>>(T, m->E, m->topk, m->D, ids, w10, yq, ys, out, ldo);
    return (int)cudaGetLastError();
}

extern "C" size_t kpf_q4_moe_ws_bytes(int T, const kq_sxmoe *m) {
    size_t n = 0;
    kq8::moe_carve(nullptr, T, m->E, m->topk, m->D, m->I, &n);
    return n;
}

extern "C" int kpf_q4_moe(kpf_stream s, const kq_sxmoe *m, const kpf_q4a *x, const int32_t *ids, const float *w10, int T, void *ws,
                          float *out, int ldo) {
    if (!m || !x || T < 1 || x->T < T || x->K != m->D || m->E < 1 || m->E > 1024 || m->D % (kq8::BN * kq8::MDN_L) || m->I % 256 || ldo < m->D || ldo % 4 ||
        ((uintptr_t)out & 15) || ((uintptr_t)ws & 255))
        return KPF_EARG;
    using namespace kq8;
    const cudaStream_t st = (cudaStream_t)s;
    static int nsm = 0;
    static bool init = false;
    constexpr int smem = smem_bytes<8>();
    static_assert(smem_bytes<8>() >= smem_bytes<4>() && smem_bytes<8>() >= smem_bytes<5>() && smem_bytes<8>() >= smem_bytes<6>(), "smem");
    if (!init) {
        int dev;
        cudaError_t e = cudaGetDevice(&dev);
        if (e == cudaSuccess) e = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (e == cudaSuccess) e = cudaFuncSetAttribute(k_mgu, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e == cudaSuccess) e = cudaFuncSetAttribute(k_mdn<DnG>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) return (int)e;
        init = true;
    }
    const MoeWs w = moe_carve(ws, T, m->E, m->topk, m->D, m->I);
    const int P = w.P;
    cudaError_t e = cudaMemsetAsync(w.cnt, 0, (size_t)m->E * 4, st);
    if (e != cudaSuccess) return (int)e;
    k_mcount<<<(P + 255) / 256, 256, 0, st>>>(ids, P, m->E, w.cnt);
    k_mplan<<<1, (m->E + 31) / 32 * 32, 0, st>>>(m->E, w.cnt, w.off, w.fill, w.tiles, w.ntile);
    k_mscatter<<<(P + 255) / 256, 256, 0, st>>>(ids, P, m->E, m->topk, w.off, w.fill, w.lst, w.tok);
    const float2 *xs = (const float2 *)x->sc;
    int8_t *h1, *h2;
    float2 *hs;
    qa_carve(w.hq, P, m->I, h1, h2, hs);
    k_mgu<<<nsm < MGU_NB ? nsm : MGU_NB, NTD, smem, st>>>(*m, x->q1, x->q2, xs, w.tiles, w.ntile, w.tok, w.H, h1, h2, hs);
    k_mdn<DnG><<<nsm, DnG::NTH, smem, st>>>(*m, h1, h2, hs, w.tiles, w.ntile, w.lst, w.y);
    const long nc = (long)T * (m->D / 4);
    k_mcomb<<<(unsigned)((nc + 255) / 256), 256, 0, st>>>(T, m->E, m->topk, m->D, ids, w10, w.y, out, ldo);
    return (int)cudaGetLastError();
}
