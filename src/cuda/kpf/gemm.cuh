// qwenark kpf：GEMM kernel 本體（kpf_gemm.h）。gemm_f16.cu / gemm_lp.cu 實體化，gemm.cu 分派。
//
// CTA tile：BM（token，128 或 64）× BN = 128（輸出），8 個 warp 排成 2（M）× 4（N），warp tile (BM/2) × 32。
// 一步 = 每列 KBY 位元組的 K（64 或 128；F16：KBY/2 個值；I8 / E4M3：KBY；FP4：2·KBY），smem tile 以 16 位元組一格、
// XOR 交錯（swz），ldmatrix 無 bank 衝突。片段雙緩衝（下一個 32 位元組的 ldmatrix 先送）。
// 格子順序：每 gm 個 M tile 一組（gm 由主機依 activation 列大小選，讓一組的 A ≈ KG_GMB 位元組留在 L2），組內先走 M（同時在跑的 CTA 共用權重 tile 與 activation 列）。
//
// F16（GGUF 現場解碼）：A（FP16 activation）NS 級 cp.async；B 每步由 gemm_dec.cuh 的 dech8 解碼 BN × KBY/2 個值進 Bs[2]。
//   RAW = 1：GGUF 原始位元組每 RAWK 個值一段 cp.async 進 Raw[2]（16 位元組對齊的範圍，記住段首的位移），從 shared 解碼；
//   RAW = 0：直接從 global 解碼（經 L1），省下 Raw 的 shared。
//   第 i 輪：wait → sync → 送 A(i+NS−1)（與下一段 raw）→ mma(i) → 解碼 B(i+1)。一輪一次 __syncthreads。
// 低精度（影子權重，無解碼）：A、B（與 FP4 的區塊 scale）NS 級 cp.async。
#pragma once
#include <stdint.h>
#include <type_traits>
#include "gemm_dec.cuh"
#include "kpf_gemm.h"
#include "kq_dec.cuh"
#include "mma.cuh"

namespace kgemm {

constexpr int BN = 128, NT = 256;
constexpr int F16S = 5; // 內部格式：FP16 影子權重（B 直接從 global 的 FP16 [N][K]，走低精度的 cp.async 管線）

struct P {
    const uint8_t *A;  // activation 值 [T][lda 位元組]
    const float *sa;   // [T]
    const uint8_t *ab; // [T][ldsb] 區塊 scale
    const uint8_t *W;  // GGUF 原樣或影子值 [N][ldw 位元組]
    const float *sw;   // [N]
    const uint8_t *wb; // [N][ldsb]
    float *y;
    const float *g;
    int ldy, ldg, mode;
    int T, N, K, lda, ldw, ldsb;
    int nk;      // 步數
    int spr, cb; // F16 RAW：每段 raw 幾步、每段每列幾個位元組
    int mt, ntl; // M / N 方向的 tile 數
    int gm;      // 一組幾個 M tile（格子順序）
    float osc;   // 收尾乘上的倍數（F16 現場解碼的 S8_K：1 / KG_S8_SC；其他 1）
    int ks;      // split-K 份數（只有 B 在暫存器的 F16 路徑；1 = 不切）
    size_t sstr; // split-K：第 k 份的輸出在 y + k·sstr（元素）
};

// GGUF 型別的 raw 段：預設每段值數與每列 smem 位元組（16 對齊，含最多 14 位元組的起點位移）
// 16 位元型別（F16 / BF16，QB = 8）每段 64 個值：128 個值時 Raw[2] 要 2·128·272 位元組，BM = 128 的 SMEM 110592 超過
// GB10 每 block 的上限 101376（cudaFuncSetAttribute 回 invalid argument）
template <int TY> struct RawT {
    static constexpr int QB = kq::TT<TY>::QB, BB = kq::TT<TY>::BB;
    static constexpr int RAWK = QB >= 256 ? 256 : (TY == 8 ? 128 : (QB == 8 ? 64 : 256));
    static constexpr int CB = RAWK / QB * BB;
    static constexpr int RS = (CB + 14 + 15) / 16 * 16;
};

#ifndef KG_RAW
#define KG_RAW 1
#endif
#ifndef KG_NSF
#define KG_NSF 3
#endif
#ifndef KG_NSL
#define KG_NSL 3
#endif
// 設定：KBY（每步每列位元組）、NS（A 的級數；低精度時 A、B 同級數）、RAW（F16）、MINB（每 SM 的 CTA 數）
template <int FMT, int TY, int BM, int KBY> struct Cfg {
    static constexpr bool F16 = FMT == KPF_GF_F16;
    static constexpr int SBS = FMT == KPF_GF_NVF4 ? KBY / 8 : FMT == KPF_GF_MXF4 ? KBY / 16 : 0; // 每步每列的區塊 scale 位元組
    static constexpr int SBA = FMT == KPF_GF_NVF4 ? 8 : 4;                                       // 區塊 scale 的 cp.async 大小
    static constexpr int RAW = F16 ? (KBY == 64 ? KG_RAW : 0) : 0;
    static constexpr int NS = F16 ? KG_NSF : KG_NSL;
    static constexpr size_t SMEM = F16 ? (size_t)NS * BM * KBY + 2 * BN * KBY + (RAW ? 2 * BN * RawT<TY>::RS : 0)
                                       : (size_t)NS * (BM * KBY + BN * KBY + (BM + BN) * SBS);
    static constexpr int MINB = SMEM <= 48 * 1024 ? 2 : 1;
};

__device__ __forceinline__ float silu(float v) { return v / (1.0f + __expf(-v)); }
// 每列 KBY 位元組的 tile：16 位元組格的 XOR 交錯
template <int KBY> __device__ __forceinline__ int swz(int row, int c) {
    if constexpr (KBY == 64) return c ^ ((row >> 1) & 3);
    else return c ^ (row & 7);
}

template <int FMT, int TY, int BM, int KBY>
__global__ void __launch_bounds__(NT, (Cfg<FMT, TY, BM, KBY>::MINB)) gemm_k(const P p) {
    using namespace kmma;
    using C = Cfg<FMT, TY, BM, KBY>;
    constexpr int WM = BM / 2, MT = WM / 16, SBS = C::SBS, NS = C::NS, NC = KBY / 16, KC = KBY / 32;
    constexpr bool F16 = C::F16, INT = FMT == KPF_GF_I8, SCL = FMT == KPF_GF_I8 || FMT == KPF_GF_E4M3 || FMT == KPF_GF_NVF4;
    using Acc = typename std::conditional<INT, int, float>::type;
    extern __shared__ __align__(128) uint8_t sm[];

    // tile 位置（GM 個 M tile 一組）
    const int GMr = p.gm, pid = blockIdx.x, grp = pid / (GMr * p.ntl), fm = grp * GMr, gsz = min(p.mt - fm, GMr);
    const int mtile = fm + (pid % (GMr * p.ntl)) % gsz, ntile = (pid % (GMr * p.ntl)) / gsz;
    const int m0 = mtile * BM, n0 = ntile * BN;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp & 1, wn = warp >> 1;

    uint8_t *As = sm;
    uint8_t *Bs = As + NS * BM * KBY;
    uint8_t *Raw = Bs + (F16 ? 2 : NS) * BN * KBY; // F16 RAW
    uint8_t *Sa = Raw, *Sb = Sa + NS * BM * SBS;   // FP4

    auto load_sc = [&](uint8_t *dst, const uint8_t *src, bool ok) {
#pragma unroll
        for (int j = 0; j < SBS / C::SBA; j++) {
            if constexpr (C::SBA == 8) cp8(dst + 8 * j, src + 8 * j, ok ? 8 : 0);
            else cp4(dst + 4 * j, src + 4 * j, ok ? 4 : 0);
        }
    };
    auto loadA = [&](int st, int i) {
        uint8_t *as = As + st * BM * KBY;
#pragma unroll
        for (int idx = tid; idx < BM * NC; idx += NT) {
            const int r = idx / NC, c = idx % NC, t = m0 + r;
            const uint8_t *src = p.A + (size_t)min(t, p.T - 1) * p.lda + i * KBY + c * 16;
            cp16(as + r * KBY + swz<KBY>(r, c) * 16, src, t < p.T ? 16 : 0);
        }
        if constexpr (SBS) {
            for (int r = tid; r < BM; r += NT) {
                const int t = m0 + r;
                load_sc(Sa + st * BM * SBS + r * SBS, p.ab + (size_t)min(t, p.T - 1) * p.ldsb + i * SBS, t < p.T);
            }
        }
    };
    auto loadB = [&](int st, int i) { // 低精度：影子權重
        uint8_t *bs = Bs + st * BN * KBY;
#pragma unroll
        for (int idx = tid; idx < BN * NC; idx += NT) {
            const int r = idx / NC, c = idx % NC, n = n0 + r;
            const uint8_t *src = p.W + (size_t)min(n, p.N - 1) * p.ldw + i * KBY + c * 16;
            cp16(bs + r * KBY + swz<KBY>(r, c) * 16, src, n < p.N ? 16 : 0);
        }
        if constexpr (SBS) {
            for (int r = tid; r < BN; r += NT) {
                const int n = n0 + r;
                load_sc(Sb + st * BN * SBS + r * SBS, p.wb + (size_t)min(n, p.N - 1) * p.ldsb + i * SBS, n < p.N);
            }
        }
    };
    // F16 RAW：raw 段 c → Raw[c & 1]
    const uintptr_t wend = (uintptr_t)p.W + (size_t)p.N * p.ldw;
    auto loadRaw = [&](int c) {
        if constexpr (C::RAW) {
            constexpr int RS = RawT<TY>::RS, NPC = RS / 16;
            uint8_t *rb = Raw + (c & 1) * BN * RS;
            for (int idx = tid; idx < BN * NPC; idx += NT) {
                const int r = idx / NPC, q = idx - r * NPC, n = n0 + r;
                if (n >= p.N) continue;
                const uintptr_t base = (uintptr_t)p.W + (size_t)n * p.ldw + (size_t)c * p.cb;
                const uintptr_t a = (base & ~(uintptr_t)15) + q * 16;
                if (a >= base + p.cb) continue;
                const size_t rem = wend - a;
                cp16(rb + r * RS + q * 16, (const void *)a, rem >= 16 ? 16 : (int)rem);
            }
        }
    };
    // F16：第 i 步的 B（BN × KBY/2 值）解碼進 Bs[i & 1]
    auto decode = [&](int i) {
        if constexpr (F16) {
            constexpr int QB = RawT<TY>::QB, BB = RawT<TY>::BB, OPR = KBY / 16; // 每列每步幾個 8 值組
            uint8_t *bs = Bs + (i & 1) * BN * KBY;
#pragma unroll
            for (int rr = 0; rr < BN * OPR / NT; rr++) {
                const int idx = tid + rr * NT, r = idx / OPR, q = idx % OPR, n = n0 + r;
                uint4 o = make_uint4(0, 0, 0, 0);
                if (n < p.N) {
                    if constexpr (C::RAW) {
                        constexpr int RS = RawT<TY>::RS;
                        const int c = i / p.spr, kk = (i - c * p.spr) * (KBY / 2) + 8 * q;
                        const int delta = (int)(((uintptr_t)p.W + (size_t)n * p.ldw + (size_t)c * p.cb) & 15);
                        o = dech8<TY>(Raw + (c & 1) * BN * RS + r * RS + delta + (kk / QB) * BB, (kk % QB) / 8);
                    } else {
                        const int k = i * (KBY / 2) + 8 * q;
                        o = dech8<TY>(p.W + (size_t)n * p.ldw + (k / QB) * BB, (k % QB) / 8);
                    }
                }
                *(uint4 *)(bs + r * KBY + swz<KBY>(r, q) * 16) = o;
            }
        }
    };

    Acc acc[MT][4][4];
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int b = 0; b < 4; b++)
#pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0;

    // 每 32 位元組的 k 一組片段
    auto ldfrag = [&](const uint8_t *as, const uint8_t *bs, int kc, uint32_t (&af)[MT][4], uint32_t (&bf)[4][2]) {
#pragma unroll
        for (int mi = 0; mi < MT; mi++) {
            const int r = wm * WM + mi * 16 + (lane & 15), ch = kc * 2 + (lane >> 4);
            ldsm_x4(af[mi][0], af[mi][1], af[mi][2], af[mi][3], as + r * KBY + swz<KBY>(r, ch) * 16);
        }
#pragma unroll
        for (int q = 0; q < 2; q++) {
            const int r = wn * 32 + q * 16 + ((lane >> 4) << 3) + (lane & 7), ch = kc * 2 + ((lane >> 3) & 1);
            ldsm_x4(bf[2 * q][0], bf[2 * q][1], bf[2 * q + 1][0], bf[2 * q + 1][1], bs + r * KBY + swz<KBY>(r, ch) * 16);
        }
    };
    auto compute = [&](const uint8_t *as, const uint8_t *bs, const uint8_t *sas, const uint8_t *sbs) {
        uint32_t af[2][MT][4], bf[2][4][2];
        ldfrag(as, bs, 0, af[0], bf[0]);
#pragma unroll
        for (int kc = 0; kc < KC; kc++) {
            if (kc + 1 < KC) ldfrag(as, bs, kc + 1, af[(kc + 1) & 1], bf[(kc + 1) & 1]);
            uint32_t sav[MT], sbv[4];
            if constexpr (SBS) {
                const int g = lane >> 2;
                const int off = FMT == KPF_GF_NVF4 ? kc * 4 : (kc >> 1) * 4; // NVF4：每 kc 4 個；MXF4：每 kc 2 個（BID 選高低）
#pragma unroll
                for (int mi = 0; mi < MT; mi++) sav[mi] = *(const uint32_t *)(sas + (wm * WM + mi * 16 + g + ((lane & 1) << 3)) * SBS + off);
#pragma unroll
                for (int ni = 0; ni < 4; ni++) sbv[ni] = *(const uint32_t *)(sbs + (wn * 32 + ni * 8 + g) * SBS + off);
            }
            const int c = kc & 1;
#pragma unroll
            for (int mi = 0; mi < MT; mi++)
#pragma unroll
                for (int ni = 0; ni < 4; ni++) {
                    if constexpr (FMT == KPF_GF_F16 || FMT == F16S) mma_f16(acc[mi][ni], af[c][mi], bf[c][ni]);
                    else if constexpr (FMT == KPF_GF_I8) mma_s8(acc[mi][ni], af[c][mi], bf[c][ni]);
                    else if constexpr (FMT == KPF_GF_E4M3) mma_e4m3(acc[mi][ni], af[c][mi], bf[c][ni]);
                    else if constexpr (FMT == KPF_GF_NVF4) mma_nvf4(acc[mi][ni], af[c][mi], bf[c][ni], sav[mi], sbv[ni]);
                    else {
                        if (kc & 1) mma_mxf4<2>(acc[mi][ni], af[c][mi], bf[c][ni], sav[mi], sbv[ni]);
                        else mma_mxf4<0>(acc[mi][ni], af[c][mi], bf[c][ni], sav[mi], sbv[ni]);
                    }
                }
        }
    };

    const int nk = p.nk;
    if constexpr (F16) {
        const int nch = C::RAW ? (nk + p.spr - 1) / p.spr : 0;
        // 群組：g_s = {A(s)、需要時 raw}；raw 段 c 在第 (c−1)·spr − 1 輪送出、第 c·spr − 1 輪解碼（spr ≥ 2）
        if (C::RAW) loadRaw(0);
        loadA(0, 0);
        cp_commit();
        if (C::RAW && nch > 1) loadRaw(1);
#pragma unroll
        for (int s = 1; s < NS - 1; s++) {
            if (s < nk) loadA(s, s);
            cp_commit();
        }
        cp_wait<NS - 2>();
        __syncthreads();
        decode(0);
        for (int i = 0; i < nk; i++) {
            cp_wait<NS - 2>();
            __syncthreads();
            const int nx = i + NS - 1;
            if (nx < nk) loadA(nx % NS, nx);
            if (C::RAW && (i + 1) % p.spr == 0) {
                const int c = (i + 1) / p.spr + 1;
                if (c < nch) loadRaw(c);
            }
            cp_commit();
            compute(As + (i % NS) * BM * KBY, Bs + (i & 1) * BN * KBY, nullptr, nullptr);
            if (i + 1 < nk) decode(i + 1); // mma 先送出，解碼與 tensor core 重疊
        }
    } else {
#pragma unroll
        for (int s = 0; s < NS - 1; s++) {
            if (s < nk) loadA(s, s), loadB(s, s);
            cp_commit();
        }
        for (int i = 0; i < nk; i++) {
            cp_wait<NS - 2>();
            __syncthreads();
            const int nx = i + NS - 1;
            if (nx < nk) loadA(nx % NS, nx), loadB(nx % NS, nx);
            cp_commit();
            const int st = i % NS;
            compute(As + st * BM * KBY, Bs + st * BN * KBY, Sa + st * BM * SBS, Sb + st * BN * SBS);
        }
    }

    // 收尾：scale、寫回（ldy / ldg 偶數時兩個一起寫）
    const int g = lane >> 2, t4 = lane & 3;
    const bool v2 = !(p.ldy & 1) && !((uintptr_t)p.y & 7) && (p.mode != KPF_GM_SILU || (!(p.ldg & 1) && !((uintptr_t)p.g & 7)));
#pragma unroll
    for (int mi = 0; mi < MT; mi++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int t = m0 + wm * WM + mi * 16 + g + 8 * h;
            if (t >= p.T) continue;
            float st = 1.f;
            if constexpr (SCL) st = p.sa[t];
            float *yr = p.y + (size_t)t * p.ldy;
            const float *gr = p.g + (size_t)t * p.ldg;
#pragma unroll
            for (int ni = 0; ni < 4; ni++) {
                const int n = n0 + wn * 32 + ni * 8 + 2 * t4;
                if (n >= p.N) continue;
                float v[2] = {(float)acc[mi][ni][2 * h], (float)acc[mi][ni][2 * h + 1]};
                const bool two = n + 1 < p.N;
                if constexpr (SCL) {
                    v[0] *= st * p.sw[n];
                    if (two) v[1] *= st * p.sw[n + 1];
                }
                if (two && v2) {
                    float2 *yp = (float2 *)(yr + n);
                    if (p.mode == KPF_GM_ACC) { const float2 o = *yp; v[0] += o.x, v[1] += o.y; }
                    else if (p.mode == KPF_GM_SILU) { const float2 o = *(const float2 *)(gr + n); v[0] *= silu(o.x), v[1] *= silu(o.y); }
                    *yp = make_float2(v[0], v[1]);
                } else
                    for (int e = 0; e < (two ? 2 : 1); e++) {
                        if (p.mode == KPF_GM_ACC) v[e] += yr[n + e];
                        else if (p.mode == KPF_GM_SILU) v[e] *= silu(gr[n + e]);
                        yr[n + e] = v[e];
                    }
            }
        }
}

// 啟動：回傳 cudaError（0 = 成功）
template <int FMT, int TY, int BM, int KBY> int launch(cudaStream_t s, const P &p) {
    constexpr size_t sb = Cfg<FMT, TY, BM, KBY>::SMEM;
    static bool attr = false;
    if (!attr) {
        cudaError_t e = cudaFuncSetAttribute(gemm_k<FMT, TY, BM, KBY>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sb);
        if (e) return e;
        attr = true;
    }
    gemm_k<FMT, TY, BM, KBY><<<p.mt * p.ntl, NT, sb, s>>>(p);
    return cudaGetLastError();
}

} // namespace kgemm
