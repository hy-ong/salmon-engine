// qwenark kvis：GEMM（Y = A·Wᵀ + b 與各種收尾；數值定義見 kvis.h）。
//
// A 是 hi / lo 兩個 BF16 平面（[M][lda]），W 是模型的 BF16 原值 [N][K]。CTA = BM 列 × BN 個輸出，warp 排成 WM × WN；
// 一步 = 32 個 K：cp.async 多級（A hi、A lo、W 各一塊 [rows][32]，16 位元組一格、XOR 交錯），ldmatrix 讀片段，
// 每 16 個 K：每個 (m16, n8) 先 hi 後 lo 各一次 mma，進一組暫存 t；每 64 個 K（兩步）把 t 用 FADD（IEEE 就近）加進 FP32 累加器、t 歸零。
//   原因：mma 的 FP32 累加對 running sum 截斷（偏向 0，誤差隨 K 線性累積）：hi / lo 直接累加進同一組 mma 累加器時 K = 4304 的實作誤差是
//   numpy float32 的 28×，hi / lo 各一組 14×；每 32 個 K 一段 0.70×、每 64 個 K 一段 0.68×（且比 32 快 2–5%，比直接累加慢約 5%）。
//   段的切法固定（從 k = 0 起每 64 個），所以結果與 tile、列數無關。
// 邊界：M、N 不是 tile 的倍數、K 不是 32 的倍數（4304 = 134·32 + 16）都用 cp.async 的補 0（K、M、N 都要是 8 的倍數）；
// 補 0 的乘積是 +0，不改變累加結果（acc + 0 = acc）。
#include "common.cuh"
#include "kvis_int.h"

namespace kv {

template <int BM_, int BN_, int WM_, int WN_, int NST_> struct GCfg {
    static constexpr int BM = BM_, BN = BN_, WM = WM_, WN = WN_, NST = NST_, BK = 32;
    static constexpr int NTH = WM * WN * 32, MT = BM / WM / 16, NT = BN / WN / 8;
    static constexpr int AB = BM * BK * 2, BB = BN * BK * 2, STG = 2 * AB + BB, SMEM = NST * STG;
    static_assert(MT * WM * 16 == BM && NT * WN * 8 == BN && NT % 2 == 0, "warp tile");
};

__device__ __forceinline__ float gelu_t(float x) { // gelu_pytorch_tanh（torch 的 GeluKernel：kBeta = √2·(2/√π)·½、kKappa = 0.044715）
    const float inner = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
    return 0.5f * x * (1.0f + tanhf(inner));
}
__device__ __forceinline__ float gelu_e(float x) { return x * 0.5f * (1.0f + erff(x * 0.70710678118654752f)); } // nn.GELU()

// patch m（merge 區塊順序）的 (列, 行)；flags & SWAPHW 時對調（負對照）
__device__ __forceinline__ void patch_rc(int m, int gh, int gw, unsigned flags, int &r, int &c, int &H, int &W) {
    const int b = m >> 2, q = m & 3, bw = gw >> 1;
    r = (b / bw) * 2 + (q >> 1);
    c = (b % bw) * 2 + (q & 1);
    H = gh, W = gw;
    if (flags & KVIS_F_SWAPHW) { const int t = r; r = c; c = t; H = gw; W = gh; }
}
// 位置表 bilinear（align_corners = True）在 (r, c) 的值的第 n 維（HF get_vision_interpolation_indices_and_weights 的式子，FP32）
__device__ __forceinline__ float pos_interp(const uint16_t *pos, int r, int c, int H, int W, int n, unsigned flags) {
    constexpr int S = 48;
    if (flags & KVIS_F_NOPOS) return r < S && c < S ? bf2f(pos[(size_t)(r * S + c) * KVIS_D + n]) : 0.f;
    const float sh = (float)(r * (S - 1)) / (float)(H - 1 > 1 ? H - 1 : 1), sw = (float)(c * (S - 1)) / (float)(W - 1 > 1 ? W - 1 : 1);
    const float fh = floorf(sh), fw = floorf(sw);
    int th[2], tw[2];
    float wh[2], ww[2];
#pragma unroll
    for (int o = 0; o < 2; o++) {
        th[o] = min(max((int)fh + o, 0), S - 1);
        tw[o] = min(max((int)fw + o, 0), S - 1);
        wh[o] = fmaxf(1.0f - fabsf(sh - fh - (float)o), 0.f);
        ww[o] = fmaxf(1.0f - fabsf(sw - fw - (float)o), 0.f);
    }
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) s += bf2f(pos[(size_t)(th[i] * S + tw[j]) * KVIS_D + n]) * (wh[i] * ww[j]);
    return s;
}

template <class C, int EP>
__global__ void __launch_bounds__(C::NTH, 1) k_gemm(const GemmArgs p) {
    extern __shared__ __align__(128) uint8_t sm[];
    constexpr int BM = C::BM, BN = C::BN, BK = C::BK, NST = C::NST, MT = C::MT, NT = C::NT, NTH = C::NTH;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / C::WN, wn = warp % C::WN;
    const int nN = (p.N + BN - 1) / BN, m0 = (blockIdx.x / nN) * BM, n0 = (blockIdx.x % nN) * BN;
    const int nk = (p.K + BK - 1) / BK;
    auto issue = [&](int ks, uint8_t *st) {
        const int kk = ks * BK, ka = p.apatch ? ((kk >> 9) << 8) + (kk & 255) : kk;
        const bool kz = p.apatch == 2 && ((kk >> 8) & 1); // 負對照：時間幀 1 的那一半不算
        uint16_t *ah = (uint16_t *)st, *al = (uint16_t *)(st + C::AB), *bs = (uint16_t *)(st + 2 * C::AB);
#pragma unroll
        for (int c = tid; c < BM * 4; c += NTH) {
            const int r = c >> 2, ch = c & 3, row = m0 + r;
            const bool ok = row < p.M && kk + ch * 8 < p.K && !kz;
            const size_t o = ok ? (size_t)row * p.lda + ka + ch * 8 : 0;
            const int d = r * BK + (swz<4>(r, ch) << 3);
            cp16(ah + d, p.Ah + o, ok ? 16 : 0);
            cp16(al + d, p.Al + o, ok ? 16 : 0);
        }
#pragma unroll
        for (int c = tid; c < BN * 4; c += NTH) {
            const int r = c >> 2, ch = c & 3, n = n0 + r;
            const bool ok = n < p.N && kk + ch * 8 < p.K;
            cp16(bs + r * BK + (swz<4>(r, ch) << 3), p.W + (ok ? (size_t)n * p.K + kk + ch * 8 : 0), ok ? 16 : 0);
        }
    };
    float acc[MT][NT][4], tc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
        for (int j = 0; j < NT; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) acc[i][j][e] = 0.f;
#pragma unroll
    for (int q = 0; q < NST - 1; q++) {
        if (q < nk) issue(q, sm + q * C::STG);
        cp_commit();
    }
    for (int s = 0; s < nk; s++) {
        cp_wait<NST - 2>();
        __syncthreads();
        {
            const int sn = s + NST - 1;
            if (sn < nk) issue(sn, sm + (sn % NST) * C::STG);
            cp_commit();
        }
        if (s % 2 == 0) {
#pragma unroll
            for (int i = 0; i < MT; i++)
#pragma unroll
                for (int j = 0; j < NT; j++)
#pragma unroll
                    for (int e = 0; e < 4; e++) tc[i][j][e] = 0.f;
        }
        const uint8_t *st = sm + (s % NST) * C::STG;
        const uint16_t *ah = (const uint16_t *)st, *al = (const uint16_t *)(st + C::AB), *bs = (const uint16_t *)(st + 2 * C::AB);
#pragma unroll
        for (int kh = 0; kh < 2; kh++) {
            uint32_t fh[MT][4], fl[MT][4], fb[NT][2];
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                const int r = wm * MT * 16 + mt * 16 + (lane & 15), d = r * BK + (swz<4>(r, kh * 2 + (lane >> 4)) << 3);
                ldsm_x4(fh[mt][0], fh[mt][1], fh[mt][2], fh[mt][3], ah + d);
                ldsm_x4(fl[mt][0], fl[mt][1], fl[mt][2], fl[mt][3], al + d);
            }
#pragma unroll
            for (int np = 0; np < NT / 2; np++) {
                const int r = wn * NT * 8 + np * 16 + (lane & 7) + ((lane >> 4) << 3);
                ldsm_x4(fb[2 * np][0], fb[2 * np][1], fb[2 * np + 1][0], fb[2 * np + 1][1], bs + r * BK + (swz<4>(r, kh * 2 + ((lane >> 3) & 1)) << 3));
            }
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++) {
                    mma16(tc[mt][nt], fh[mt], fb[nt][0], fb[nt][1]);
                    mma16(tc[mt][nt], fl[mt], fb[nt][0], fb[nt][1]);
                }
        }
        if (s % 2 == 1 || s == nk - 1) {
#pragma unroll
            for (int i = 0; i < MT; i++)
#pragma unroll
                for (int j = 0; j < NT; j++)
#pragma unroll
                    for (int e = 0; e < 4; e++) acc[i][j][e] = __fadd_rn(acc[i][j][e], tc[i][j][e]);
        }
    }
    cp_wait<0>();
    // 收尾：(row, col) = (m0 + wm·MT·16 + mt·16 + lane/4 (+8), n0 + wn·NT·8 + nt·8 + 2·(lane%4) (+1))
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int row = m0 + wm * MT * 16 + mt * 16 + (lane >> 2) + 8 * h;
            if (row >= p.M) continue;
            int pr = 0, pc = 0, PH = 0, PW = 0;
            if constexpr (EP == EP_PATCH) patch_rc(p.m0 + row, p.gh, p.gw, p.pflags, pr, pc, PH, PW);
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int col = n0 + wn * NT * 8 + nt * 8 + 2 * (lane & 3);
                if (col >= p.N) continue;
                float v[2];
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float a = acc[mt][nt][2 * h + e];
                    v[e] = p.b ? a + bf2f(p.b[col + e]) : a;
                }
                if constexpr (EP == EP_F32) *(float2 *)(p.Y + (size_t)row * p.ldy + col) = make_float2(v[0], v[1]);
                else if constexpr (EP == EP_RES) {
                    float2 *y = (float2 *)(p.Y + (size_t)row * p.ldy + col);
                    const float2 o = *y;
                    *y = make_float2(o.x + v[0], o.y + v[1]);
                } else if constexpr (EP == EP_PATCH) {
                    *(float2 *)(p.Y + (size_t)row * p.ldy + col) =
                        make_float2(v[0] + pos_interp(p.pos, pr, pc, PH, PW, col, p.pflags), v[1] + pos_interp(p.pos, pr, pc, PH, PW, col + 1, p.pflags));
                } else {
                    const float g0 = EP == EP_GELU_T ? gelu_t(v[0]) : gelu_e(v[0]), g1 = EP == EP_GELU_T ? gelu_t(v[1]) : gelu_e(v[1]);
                    uint32_t hi, lo;
                    split2(g0, g1, hi, lo);
                    *(uint32_t *)(p.Hh + (size_t)row * p.ldh + col) = hi;
                    *(uint32_t *)(p.Hl + (size_t)row * p.ldh + col) = lo;
                }
            }
        }
}

template <class C, int EP> static int launch(cudaStream_t s, const GemmArgs &a) {
    static bool init = false;
    if (!init) {
        const cudaError_t e = cudaFuncSetAttribute(k_gemm<C, EP>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
        if (e != cudaSuccess) return (int)e;
        init = true;
    }
    const int nb = ((a.M + C::BM - 1) / C::BM) * ((a.N + C::BN - 1) / C::BN);
    k_gemm<C, EP><<<nb, C::NTH, C::SMEM, s>>>(a);
    return (int)cudaGetLastError();
}

using C1 = GCfg<128, 128, 2, 4, 4>; // 96 KB shared
using C2 = GCfg<64, 128, 2, 4, 4>;  // 64 KB
using C3 = GCfg<128, 64, 4, 2, 4>;  // 80 KB

template <int EP> static int pick(cudaStream_t s, const GemmArgs &a, int cfg) {
    static int nsm = 0;
    if (!nsm) {
        int dev;
        cudaError_t e = cudaGetDevice(&dev);
        if (e == cudaSuccess) e = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (e != cudaSuccess) return (int)e;
    }
    auto nb = [&](int bm, int bn) { return (long)((a.M + bm - 1) / bm) * ((a.N + bn - 1) / bn); };
    if (cfg == 0) cfg = nb(128, 128) >= 2L * nsm ? 1 : 2;
    if (cfg == 1) return launch<C1, EP>(s, a);
    if (cfg == 2) return launch<C2, EP>(s, a);
    return launch<C3, EP>(s, a);
}

int gemm(cudaStream_t s, int ep, const GemmArgs &a, int cfg) {
    const int Kp = a.apatch ? KVIS_PK1 : a.K;
    if (a.M < 1 || a.N < 8 || a.K < 8 || a.N % 8 || a.K % 8 || (a.apatch && a.K != 2 * KVIS_PK1) || a.lda < Kp || a.lda % 8 || !a.Ah || !a.Al || !a.W ||
        (((uintptr_t)a.Ah | (uintptr_t)a.Al | (uintptr_t)a.W) & 15) || cfg < 0 || cfg > 3)
        return KVIS_EARG;
    if ((ep == EP_F32 || ep == EP_RES || ep == EP_PATCH) && (!a.Y || a.ldy < a.N || a.ldy % 2)) return KVIS_EARG;
    if ((ep == EP_GELU_T || ep == EP_GELU_E) && (!a.Hh || !a.Hl || a.ldh < a.N || a.ldh % 2)) return KVIS_EARG;
    if (ep == EP_PATCH && (!a.pos || a.gh < 2 || a.gw < 2 || a.m0 < 0 || (long)a.m0 + a.M > (long)a.gh * a.gw)) return KVIS_EARG;
#define KV_EP(E)                                                                                                                                  \
    case E: return pick<E>(s, a, cfg);
    switch (ep) {
        KV_EP(EP_F32)
        KV_EP(EP_RES)
        KV_EP(EP_GELU_T)
        KV_EP(EP_GELU_E)
        KV_EP(EP_PATCH)
    default: return KVIS_EARG;
    }
#undef KV_EP
}

} // namespace kv
