// qwenark kpf：Strata S_K 權重的精確 INT8 tensor core GEMM（prefill；kpf_q4.h 的 kpf_q4_qa / kpf_q4_gemm / kpf_q4_moe）。
//
// 做法（同 Strata engine 的 prefill：q4_moe_i8_dev.inc；Strata 是 MIT License，Copyright (c) 2026 Niko1221 and the Strata
// contributors。這裡是重寫，沒有照抄程式碼）：
//   - 權重：S_K superblock 原樣（256 值：fp16 D、u8 u[4]、payload），每 64 個值的 scale eff = D·(u / 255)。值 = (q − half)·eff：
//     S8_K 的 q 是 int8（half = 0），S4 / S5 / S6 的 q 是無號整數（half = (2^b − 1) / 2）。mma 直接吃原始整數：
//     S8_K 用 s8·s8，其他用 s8·u8，再補零點：Σ (q − half)·a = (2·Σ q·a − m·Σ a) / 2（m = 2^b − 1，Σ a 由 activation 量化時算好）
//   - activation：每列每 64 個值一個 FP32 scale（amax），量化成兩片 int8（q1·254 + q2，約 15 位元；q1、q2 的算法同 kq_gemm k_qact
//     的前兩片，kq_gemm 預設用 3 片）。
//     每 32 個值裡重新排列（存的第 4j + i 個 = 原本第 8j + i 個、第 16 + 4j + i 個 = 原本第 8j + 4 + i 個，j、i < 4）：
//     m16n8k32 的 A 片段（ldmatrix）裡 lane t 拿到的 8 個 k 正好是原本連續的第 8t … 8t + 7 個，B 片段（權重）就能直接用
//     原始位元組（第 8t … 8t + 7 個值的 8 個整數，S4 等由半位元組展開）
//   - mma.sync.m16n8k32：A = activation（16 個 token）、B = 權重（8 列）。每 64 個 K 的 int32 和（兩片：第一片 ×254 再加第二片）
//     轉 FP32 乘（eff · activation scale）累加
//   - CTA = 128 token × 128 列權重，warp 排成 WM（token）× 4（列）：MoE down 8 個 warp（2 × 4，warp tile 64 × 32），dense、HC up
//     與 MoE gate_up 16 個 warp（4 × 4，warp tile 32 × 32；每個 SMSP 4 個 warp 輪流遮延遲）。一步 = 64 個 K（一個 scale 組），
//     cp.async 三級：activation [128][64 B] × 2 片（16 位元組格 XOR 交錯，ldmatrix 無 bank 衝突）、每個 token 的 (scale, Σ a)、
//     權重每列一個 16 位元組對齊的視窗（涵蓋這步的 payload，與 superblock 開頭的 6 位元組；S5 / S6 另一個視窗放高位元），
//     每步由搬這列的 2 個 thread 就地重排成 B 片段的順序（S4 等同時展開成位元組，列只有 2 位元組對齊也可以），再用 ldmatrix 讀
//   - 每列的結果只跟它自己的 activation 與權重有關（K 的加總順序固定），跟 T、tile 怎麼切無關：分段 prefill 與一次 prefill 逐位元相同
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>
#include "mma.cuh"

namespace kq8 {

// NT：MoE down（k_mdn）的 thread 數；NTD：dense GEMM、HC up 與 MoE gate_up（k_mgu）的 thread 數
constexpr int NT = 256, NTD = 512, BM = 128, BN = 128, KS = 64, NST = 3;

// 每種 code 的 superblock 位元組、零點、視窗
template <int C> struct Fmt {
    static constexpr int SB = C == 8 ? 262 : C == 6 ? 198 : C == 5 ? 166 : 134;
    static constexpr int M = C == 8 ? 0 : (1 << C) - 1;         // 2·half
    static constexpr int G1 = C == 8 ? 64 : 32;                  // 每 64 個值的 payload 位元組（int8 或半位元組）
    static constexpr int W1 = (G1 + 6 + 14 + 15) / 16;          // 視窗 1 的 16 位元組格數（payload + superblock 開頭）
    static constexpr int G2 = C == 5 ? 8 : C == 6 ? 16 : 0;     // 每 64 個值的高位元位元組
    static constexpr int W2 = G2 ? (G2 + 14 + 15) / 16 : 0;     // 視窗 2
    static constexpr int WB = (W1 + W2) * 16;                    // 每列每步的位元組
    static constexpr int RS = WB + 16;                           // smem 每列的間距（多 16 位元組錯開 bank）
};

// GGUF Q8_0（kpf 內部的 code Q8 = 40，同 kq.h 的 KQ_SX_Q8_0）：每 32 個值一個區塊 = fp16 d + 32 × int8（34 位元組，交錯原樣），
// 一步（64 個值）= 兩個區塊 68 位元組。SB = 4 步（256 個值）272 位元組（給 L2 預讀用：每列 K/256 段，16 位元組對齊）；
// 視窗 6 格（這步的 68 位元組最多跨 5 格，第 6 格大小 0），smem 每列的間距與 S8_K 相同。
// 數值定義見 kpf_q4.h 的 kpf_q4_gemm（每個區塊一個整數和、每 64 個值併成一次累加）
constexpr int Q8 = 40; // GGUF 的 Q8_0（34 B 一個 32 值區塊：fp16 d + 32 個 int8），kq_sx_ent 的 code
template <int C> constexpr bool is_q8 = C == Q8;
template <> struct Fmt<Q8> {
    static constexpr int SB = 272, M = 0, G1 = 68, W1 = 6, G2 = 0, W2 = 0, WB = 96, RS = 112;
};
// 權重一列的位元組
template <int C> __host__ __device__ constexpr size_t row_bytes(int K) { return is_q8<C> ? (size_t)(K / 32) * 34 : (size_t)(K / 256) * Fmt<C>::SB; }

// tile 的幾何：BM_ 個 token × BN_ 列權重，NTH_ 個 thread（warp 排成 WM（token）× WN = BN_ / 32（列），warp tile = 16·MW 個 token × 32 列），
// NST_ 級 cp.async。dynamic smem：開頭 HDR = 每列的 eff（兩個 superblock 輪流）與 token 列號，之後 NST_ 個 stage
// （activation [BM][64 B] × 2 片、每個 token 的 (scale, Σ a)、權重 BN 列 × RS）
template <int BM_, int BN_, int NTH_, int NST_> struct Geo {
    static constexpr int BM = BM_, BN = BN_, NTH = NTH_, NST = NST_, WN = BN / 32, WM = NTH / 32 / WN, MW = BM / (16 * WM);
    static constexpr int A = BM * KS, SC = BM * 8, HDR = 2 * BN * 4 * 4 + BM * 4;
    template <int C> __host__ __device__ static constexpr int bytes() { return 2 * A + SC + BN * Fmt<C>::RS; }
    template <int C> __host__ __device__ static constexpr int smem() { return HDR + NST * bytes<C>(); }
    static_assert(BN % 32 == 0 && WM * WN * 32 == NTH && MW * 16 * WM == BM, "warp 排法");
};
// 預設的 128 × 128 tile（NTH 個 thread）
template <int NTH> using Lay = Geo<BM, BN, NTH, NST>;
constexpr int HDR = Lay<NTD>::HDR;
template <int C> __host__ __device__ constexpr int smem_bytes() { return Lay<NTD>::template smem<C>(); }

__device__ __forceinline__ void mma_ss(int *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_su(int *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// smem 裡從位元組位移 o（任意對齊）開始的 4 個位元組
__device__ __forceinline__ uint32_t ld4u(const uint8_t *base, int o) {
    const uint32_t *w = (const uint32_t *)(base + (o & ~3));
    return __funnelshift_r(w[0], w[1], (o & 3) * 8);
}
__device__ __forceinline__ uint32_t sp1(uint32_t x) { return (x * 0x00204081u) & 0x01010101u; }
__device__ __forceinline__ uint32_t sp2(uint32_t x) { return (x & 3u) | ((x & 0xcu) << 6) | ((x & 0x30u) << 12) | ((x & 0xc0u) << 18); }

// 權重 B 片段：這一列在這步（64 個值）裡第 o8 組 8 個值（o8 = 0…7）的原始整數（第 i 個值 = 第 i 個位元組）。
// w1：視窗 1 裡 payload 這步的起點（位元組位移，已含 superblock 開頭的 6 個位元組）；w2：視窗 2 裡高位元這步的起點
template <int C> __device__ __forceinline__ void bfrag(const uint8_t *row, int w1, int w2, int o8, uint32_t &b0, uint32_t &b1) {
    if constexpr (C == 8) {
        b0 = ld4u(row, w1 + 8 * o8);
        b1 = ld4u(row, w1 + 8 * o8 + 4);
    } else {
        const uint32_t w = ld4u(row, w1 + 4 * o8);
        const uint32_t lo = w & 0x0f0f0f0fu, hi = (w >> 4) & 0x0f0f0f0fu;
        b0 = __byte_perm(lo, hi, 0x5140);
        b1 = __byte_perm(lo, hi, 0x7362);
        if constexpr (C == 5) {
            const uint32_t hb = row[w2 + o8];
            b0 |= sp1(hb & 15u) << 4;
            b1 |= sp1(hb >> 4) << 4;
        } else if constexpr (C == 6) {
            const uint32_t h = ld4u(row, w2 + 2 * o8) & 0xffffu;
            b0 |= sp2(h & 255u) << 4;
            b1 |= sp2(h >> 8) << 4;
        }
    }
}

// activation 的 buffer（kpf_q4_qa_bytes）：q1 [T][K]、q2 [T][K]、sc [T][K / 64]，各自 256 位元組對齊
__host__ __device__ inline size_t al256(size_t n) { return (n + 255) / 256 * 256; }
__host__ __device__ inline size_t qa_bytes(int T, int K) { return 2 * al256((size_t)T * K) + al256((size_t)T * (K / 64) * 8); }
__host__ __device__ inline void qa_carve(void *buf, int T, int K, int8_t *&q1, int8_t *&q2, float2 *&sc) {
    q1 = (int8_t *)buf;
    q2 = q1 + al256((size_t)T * K);
    sc = (float2 *)(q2 + al256((size_t)T * K));
}

// 量化一組 64 個值：半個 warp（lane 0–15 或 16–31）每個 lane 4 個連續的值（這組的第 4·(lane & 15) 個起）。
// q1 = rint(v·127 / amax)、q2 = rint((v·127 / amax − q1)·254)；值 ≈ (254·q1 + q2)·amax / (127·254)。
// q1、q2：這列的開頭，c0：這組在列裡的起點；存的位置在每 32 個值裡重新排列（檔頭）；*sc = (amax / (127·254), Σ (254·q1 + q2) 的位元)
// qa4_calc 只算（p1、p2：這 4 個值的兩片，am、s 半個 warp 一樣），qa4_store 寫出；qa4 = 兩個接著做
__device__ __forceinline__ void qa4_calc(const float (&v)[4], uint32_t &p1, uint32_t &p2, float &am, int &s) {
    am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int o = 8; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float inv = am > 0.f ? 127.f / am : 0.f;
    p1 = 0;
    p2 = 0;
    s = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float u = v[i] * inv, r = rintf(u), d = rintf((u - r) * 254.f);
        p1 |= ((uint32_t)(int)r & 255u) << (8 * i);
        p2 |= ((uint32_t)(int)d & 255u) << (8 * i);
        s += 254 * (int)r + (int)d;
    }
#pragma unroll
    for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
}
__device__ __forceinline__ void qa4_store(int lane, int8_t *q1, int8_t *q2, int c0, float2 *sc, uint32_t p1, uint32_t p2, float am, int s) {
    // 原本第 4l … 4l + 3 個（l = lane & 15）：32 個裡的第 o = 4·(l & 7) 個起，o = 8j（存在 4j）或 8j + 4（存在 16 + 4j）
    const int l = lane & 15, j = (l & 7) >> 1, p = c0 + (l >> 3) * 32 + (l & 1) * 16 + 4 * j;
    *(uint32_t *)(q1 + p) = p1;
    *(uint32_t *)(q2 + p) = p2;
    if (l == 0) *sc = make_float2(am / (127.f * 254.f), __int_as_float(s));
}
__device__ __forceinline__ void qa4(const float (&v)[4], int lane, int8_t *q1, int8_t *q2, int c0, float2 *sc) {
    uint32_t p1, p2;
    float am;
    int s;
    qa4_calc(v, p1, p2, am, s);
    qa4_store(lane, q1, q2, c0, sc, p1, p2, am, s);
}
// 單片（GGUF dense，第 PF_ONE_L 層起；kpf_q4a 的 q2 = NULL）：每 32 個值一個對稱 scale。同 qa4 的 lane 分配（半個 warp 64 個值，
// lane l 持有第 4l … 4l + 3 個，前 32 個 = l < 8）：am = 這 8 個 lane 的 max|v|，q = rint(v·(127 / am))（am = 0 時 0），s = am / 127。
// q 存在 qa4_store 的 q1 位置；*sc = (前 32 個的 s, 後 32 個的 s)。值 ≈ q·s
__device__ __forceinline__ void qa4_one_calc(const float (&v)[4], uint32_t &p, float &s0, float &s1) {
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int o = 4; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    const float inv = am > 0.f ? 127.f / am : 0.f;
    p = 0;
#pragma unroll
    for (int i = 0; i < 4; i++) p |= ((uint32_t)(int)rintf(v[i] * inv) & 255u) << (8 * i);
    const float s = am / 127.f, so = __shfl_xor_sync(0xffffffffu, s, 8);
    const bool lo = !(threadIdx.x & 8); // 這個 lane 在前 32 個（l < 8）
    s0 = lo ? s : so;
    s1 = lo ? so : s;
}
__device__ __forceinline__ void qa4_one_store(int lane, int8_t *q, int c0, float2 *sc, uint32_t p, float s0, float s1) {
    const int l = lane & 15, j = (l & 7) >> 1, pos = c0 + (l >> 3) * 32 + (l & 1) * 16 + 4 * j;
    *(uint32_t *)(q + pos) = p;
    if (l == 0) *sc = make_float2(s0, s1);
}
// q2 不是 NULL：兩片（qa4）；NULL：單片寫到 q1 / sc（整個 warp 同一種）
__device__ __forceinline__ void qa4m(const float (&v)[4], int lane, int8_t *q1, int8_t *q2, int c0, float2 *sc) {
    if (q2) {
        qa4(v, lane, q1, q2, c0, sc);
        return;
    }
    uint32_t p;
    float s0, s1;
    qa4_one_calc(v, p, s0, s1);
    qa4_one_store(lane, q1, c0, sc, p, s0, s1);
}

// 一個 CTA 的參數
struct Tile {
    const int8_t *q1, *q2;   // activation 兩片 [*][K]（重新排列過）
    const float2 *sc;        // [*][K/64]：(scale, Σ a 的位元)
    const int *rows;         // token 列號（MoE：依 expert 排好的格子對應的 token；NULL = m0 + i）
    int m0, mn;              // 這個 CTA 的 token 範圍（rows 的第 m0 … m0 + mn − 1 個，mn ≤ BM）
    const uint8_t *W;        // 權重第 0 列
    size_t rowbytes;
    int n0, nn;              // 權重列 n0 … n0 + nn − 1（nn ≤ BN）
    int nrow2;               // > 0：列 n0 + i（i ≥ BN / 2）改成 nrow2 + i − BN / 2（MoE gate_up：前半 gate、後半 up）
    int K;
    int rs;                  // > 0：列 n0 + i 改成 (i / 32)·rs + n0 + i % 32（HC 的 up：一個 tile = 4 份 × 32 維）
    const uint8_t *W2 = nullptr; // 不是 NULL：列 n0 + i（i ≥ BN / 2）改讀 W2 的第 n0 + i − BN / 2 列（shared expert 的 gate | up，兩個張量不相鄰）
};

// 主迴圈（幾何 G；sm：G::smem<C>() 的 dynamic smem）：acc[mt][nt][4]（token 列 wm·16·MW + mt·16 + gq（+8）、
// 權重列 wn·32 + nt·8 + 2tq（+1）；wm = warp / WN、wn = warp % WN）
// PAD：tile 的 token 列常常大半是補齊的（MoE 每個 expert 的最後一個 tile）。整個 warp 的列都是補齊的就跳過那個 warp 的 B / A 讀取、mma 與收尾
// （acc 留 0，呼叫端不寫補齊的列）；只在 MoE 開：dense 的 tile 幾乎都是滿的，多這個判斷反而慢
struct NoEpi {};
// EPI 不是 NoEpi（SEQ）：接著做 nblk 個權重列塊（第 b 塊 = 列 n0 + b·BN …，同一組 activation），cp.async 在塊之間不斷；
// 每塊的最後一步之後呼叫 epi(b, acc)（只能用暫存器與 global，shared 裡還有下一塊的資料），再把 acc 歸零
// PF > 0：每個 superblock 的第一步，搬權重時順便把這列 PF 個 superblock 之後的那一個（SEQ 時可到下一個列塊）預讀進 L2
// （權重的 DRAM 延遲不受 cp.async 級數限制；範圍對齊到 16 位元組、不超過那個 superblock）
// ONE（只有 Q8_0）：activation 單片（tl.q2 不用；sc = 每 32 個的 scale，見 qa4_one），每個區塊 acc = fmaf(fl(Σ q·w)·d_b, s_b, acc)
template <int C, class G, bool PAD = false, class EPI = NoEpi, int PF = 0, bool ONE = false>
__device__ __forceinline__ void mainloop(const Tile &tl, uint8_t *sm, float (&acc)[G::MW][4][4], int nblk = 1, const EPI &epi = EPI()) {
    using F = Fmt<C>;
    static_assert(!ONE || is_q8<C>, "單片只有 Q8_0");
    constexpr bool SEQ = !std::is_same<EPI, NoEpi>::value;
    constexpr int SBY = G::template bytes<C>(), MW = G::MW, NTH = G::NTH, BM = G::BM, BN = G::BN, NST = G::NST;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gq = lane >> 2, tq = lane & 3, wm = warp / G::WN, wn = warp % G::WN;
    const int nsteps = tl.K / KS, kg = tl.K / 64, S = SEQ ? nsteps * nblk : nsteps;
    float(*effs)[BN][4] = (float(*)[BN][4])sm;
    int *toks = (int *)(sm + 2 * BN * 4 * 4);
    sm += G::HDR;
    for (int i = tid; i < BM; i += NTH) toks[i] = i < tl.mn ? (tl.rows ? tl.rows[tl.m0 + i] : tl.m0 + i) : -1;
    __syncthreads();

    auto wrow = [&](int r) -> const uint8_t * {
        const int rr = r < tl.nn ? r : tl.nn - 1;
        if (tl.W2 && rr >= BN / 2) return tl.W2 + (size_t)(tl.n0 + rr - BN / 2) * tl.rowbytes;
        const int n = tl.rs > 0 ? (rr >> 5) * tl.rs + tl.n0 + (rr & 31) : tl.nrow2 > 0 && rr >= BN / 2 ? tl.nrow2 + rr - BN / 2 : tl.n0 + rr;
        return tl.W + (size_t)n * tl.rowbytes;
    };
    // issue 的來源位址先算好（每個 thread 每步搬的列都一樣，只差 K 的位移）。
    // 權重：前 2·BN 個 thread（wt），每列 2 個（列 tid / 2），各搬第 hw、hw + 2 … 格（共 NWH 格）；wp 是這列（超過 nn 的列用最後一列的位址、不讀）
    constexpr int NWIN = F::W1 + F::W2, NWH = NWIN / 2;
    static_assert(NWIN % 2 == 0 && BN * 2 <= NTH, "權重的格");
    const bool wt = NTH == 2 * BN || tid < 2 * BN;
    const int rw = (tid >> 1) & (BN - 1), hw = tid & 1;
    const uint8_t *const wp = wrow(rw);
    const bool wv = rw < tl.nn;
    // activation：一片 BM 列 × 4 格（16 位元組），每個 thread 固定格 c = tid & 3、列 tid / 4 + k·NTH / 4（k < RA，兩片同列）；
    // 位移 t·K + 16c（32 位元：T·K < 2³¹），-1 = 補齊的列（不讀）
    constexpr int RA = BM * 4 / NTH;
    static_assert(RA * NTH == BM * 4, "activation 的格");
    int ao[RA];
#pragma unroll
    for (int k = 0; k < RA; k++) {
        const int t = toks[(tid >> 2) + k * (NTH / 4)];
        ao[k] = t < 0 ? -1 : t * tl.K + (tid & 3) * 16;
    }
    const int so = tid < BM && toks[tid] >= 0 ? toks[tid] * kg : -1;
    auto issue = [&](int s, uint8_t *st) {
        int j = s;
        size_t boff = 0;
        if constexpr (SEQ) {
            const int b = s / nsteps;
            j = s - b * nsteps;
            boff = (size_t)b * BN * tl.rowbytes;
        }
        // activation 兩片：格號 XOR ((列 >> 1) & 3)
#pragma unroll
        for (int k = 0; k < (ONE ? 1 : 2) * RA; k++) {
            const int kk = k % RA, sl = k / RA, r = (tid >> 2) + kk * (NTH / 4), c = tid & 3;
            const bool ok = ao[kk] >= 0;
            kmma::cp16(st + sl * G::A + r * KS + ((c ^ ((r >> 1) & 3)) << 4), (sl ? tl.q2 : tl.q1) + (ok ? ao[kk] + j * KS : 0), ok ? 16 : 0);
        }
        if (tid < BM) kmma::cp8(st + 2 * G::A + tid * 8, tl.sc + (so < 0 ? 0 : so + j), so < 0 ? 0 : 8);
        if (!wt) return;
        // 權重視窗：只讀到這步要的最後一個位元組為止（不會超過 superblock 的結尾；矩陣最後一列之後可能沒有記憶體）
        uint8_t *ws = st + 2 * G::A + G::SC;
        const uintptr_t base = (uintptr_t)wp + boff + (size_t)(j >> 2) * F::SB;
        const int g = j & 3;
        constexpr int H6 = is_q8<C> ? 0 : 6; // superblock 開頭的位元組（Q8_0 的 d 在每個區塊裡，算在 G1 內）
#pragma unroll
        for (int q = 0; q < NWH; q++) {
            const int c = hw + 2 * q;
            const bool w1 = c < F::W1;
            const uintptr_t a = w1 ? ((base + F::G1 * g) & ~(uintptr_t)15) + 16 * c : ((base + 6 + 128 + F::G2 * g) & ~(uintptr_t)15) + 16 * (c - F::W1);
            const uintptr_t end = w1 ? base + H6 + F::G1 * (g + 1) : base + 6 + 128 + F::G2 * (g + 1);
            const int n = !wv || end <= a ? 0 : end - a >= 16 ? 16 : (int)(end - a);
            kmma::cp16(ws + rw * F::RS + 16 * c, (const void *)(n ? a : base), n);
        }
        if constexpr (PF > 0) {
            const int nsb = nsteps >> 2, tg = (s >> 2) + PF; // 第 tg 個 superblock（全部列塊攤平）
            if (hw == 0 && wv && (j & 3) == 0 && tg < S >> 2) {
                const int bb = SEQ ? tg / nsb : 0; // 不是 SEQ 時 tg < nsb
                const uintptr_t p = (uintptr_t)wp + (size_t)bb * BN * tl.rowbytes + (size_t)(tg - bb * nsb) * F::SB, p0 = p & ~(uintptr_t)15;
                kmma::prefetch_l2((const void *)p0, (uint32_t)(((p + F::SB) & ~(uintptr_t)15) - p0)); // 不超過這個 superblock 的結尾
            }
        }
    };

#pragma unroll
    for (int mt = 0; mt < MW; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;

#pragma unroll
    for (int q = 0; q < NST - 1; q++) {
        if (q < S) issue(q, sm + q * SBY);
        kmma::cp_commit();
    }
    for (int s = 0; s < S; s++) {
        const int j = SEQ ? s % nsteps : s; // SEQ：第 s / nsteps 個權重列塊的第 j 步（nsteps 是 4 的倍數：g、effs 的奇偶照 s 算）
        uint8_t *st = sm + (s % NST) * SBY;
        uint8_t *ws = st + 2 * G::A + G::SC;
        const int g = s & 3;
        kmma::cp_wait<NST - 2>();
        // 權重就地重排：這列的 2 個 thread（同一個 warp，各搬了一半的視窗）各把一個 k32 段（第 32·hw 個值起）寫成 B 片段的位元組順序
        // （段內前 16 個位元組 = 各 tq 的 b0、後 16 個 = b1），放在這列的第 32·hw 個位元組起，之後的 B 片段用 ldmatrix 讀。
        // 兩個 thread 都讀完原始位元組（含 superblock 開頭的 eff）才寫
        __syncwarp();
        if constexpr (is_q8<C>) {
            // Q8_0：thread hw 管這步的第 hw 個區塊（視窗裡位移 o = 這步的起點 + 34·hw：fp16 d、32 個 int8），
            // payload 寫成 B 片段的順序（同下面 S_K 的做法），d 轉 FP32（精確）放 effs[s & 1][列][hw]
            if (wt) {
                uint8_t *row = ws + rw * F::RS;
                const int o = (int)(((uint32_t)(uintptr_t)wp + 68u * (uint32_t)j) & 15) + 34 * hw; // 每個 16 位元組視窗的起點同列首的低 4 位元
                const float d = __half2float(__ushort_as_half(*(const uint16_t *)(row + o)));
                uint32_t v[8];
#pragma unroll
                for (int t = 0; t < 4; t++) {
                    v[t] = ld4u(row, o + 2 + 8 * t);
                    v[4 + t] = ld4u(row, o + 6 + 8 * t);
                }
                __syncwarp();
                *(uint4 *)(row + 32 * hw) = make_uint4(v[0], v[1], v[2], v[3]);
                *(uint4 *)(row + 32 * hw + 16) = make_uint4(v[4], v[5], v[6], v[7]);
                effs[s & 1][rw][hw] = d;
            }
        } else if (wt) {
            uint8_t *row = ws + rw * F::RS;
            const uint32_t base = (uint32_t)(uintptr_t)wp + (uint32_t)((size_t)(j >> 2) * F::SB); // 只用到低 4 位元
            const int w1 = (int)((base + F::G1 * g) & 15) + 6; // 視窗起點 = base + G1·g，這步的 payload 在 base + 6 + G1·g
            const int w2 = F::W2 ? F::W1 * 16 + (int)((base + 6 + 128 + F::G2 * g) & 15) : 0;
            uint32_t o[8];
#pragma unroll
            for (int t = 0; t < 4; t++) bfrag<C>(row, w1, w2, 4 * hw + t, o[t], o[4 + t]);
            float ev[2];
            if (g == 0) { // superblock 開頭：這列的 eff 第 2·hw、2·hw + 1 個（effs[superblock 的奇偶]）
                const uint8_t *p = row + (int)(base & 15);
                const float D = __half2float(__ushort_as_half((uint16_t)(p[0] | (p[1] << 8))));
                const float hs = C == 8 ? 1.f : 0.5f;
#pragma unroll
                for (int q = 0; q < 2; q++) ev[q] = __fmul_rn(D, __fdiv_rn((float)p[2 + 2 * hw + q], 255.f)) * hs;
            }
            __syncwarp();
            *(uint4 *)(row + 32 * hw) = make_uint4(o[0], o[1], o[2], o[3]);
            *(uint4 *)(row + 32 * hw + 16) = make_uint4(o[4], o[5], o[6], o[7]);
            if (g == 0) *(float2 *)&effs[(s >> 2) & 1][rw][2 * hw] = make_float2(ev[0], ev[1]);
        }
        __syncthreads();
        {
            const int sn = s + NST - 1;
            if (sn < S) issue(sn, sm + (sn % NST) * SBY);
            kmma::cp_commit();
        }
        if (PAD && wm * 16 * MW >= tl.mn) continue;
        // B 片段：nt 4 個 × k32 2 個（ldmatrix.x4：矩陣 0–3 = 段 0 的 b0、b1，段 1 的 b0、b1）
        uint32_t bf[4][2][2];
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
            kmma::ldsm_x4(bf[nt][0][0], bf[nt][0][1], bf[nt][1][0], bf[nt][1][1], ws + (wn * 32 + nt * 8 + (lane & 7)) * F::RS + 16 * (lane >> 3));
        if constexpr (is_q8<C>) {
            // Q8_0：每個區塊 b（k32 段 c = 0、1）一個整數和 v_b = 254·Σ q1·w + Σ q2·w（int32 精確）。
            //   u = fl(v_0)·d_0、u = fmaf(fl(v_1), d_1, u)、acc = fmaf(u, xs, acc)（每 64 個值一次累加；每個區塊各自
            //   acc = fmaf(fl(v_b), xs·d_b, acc) 的收尾實測大 T 慢約 5%：每元素多一個 FMUL 與一次 acc 的相依）
            const float2 *scs = (const float2 *)(st + 2 * G::A);
            float dv[4][2][2]; // [nt][e][c]
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const float2 d2 = *(const float2 *)&effs[s & 1][wn * 32 + nt * 8 + 2 * tq + e][0];
                    dv[nt][e][0] = d2.x;
                    dv[nt][e][1] = d2.y;
                }
            if constexpr (ONE) {
#pragma unroll
                for (int mt = 0; mt < MW; mt++) {
                    float2 sv[2];
#pragma unroll
                    for (int h = 0; h < 2; h++) sv[h] = scs[wm * 16 * MW + mt * 16 + gq + 8 * h];
#pragma unroll
                    for (int c = 0; c < 2; c++) {
                        int ia[4][4];
#pragma unroll
                        for (int nt = 0; nt < 4; nt++) ia[nt][0] = ia[nt][1] = ia[nt][2] = ia[nt][3] = 0;
                        const int r = wm * 16 * MW + mt * 16 + (lane & 15), cc = 2 * c + (lane >> 4);
                        uint32_t af[4];
                        kmma::ldsm_x4(af[0], af[1], af[2], af[3], st + r * KS + ((cc ^ ((r >> 1) & 3)) << 4));
#pragma unroll
                        for (int nt = 0; nt < 4; nt++) mma_ss(ia[nt], af, bf[nt][c][0], bf[nt][c][1]);
#pragma unroll
                        for (int nt = 0; nt < 4; nt++)
#pragma unroll
                            for (int i = 0; i < 4; i++) {
                                const float s = c ? sv[i >> 1].y : sv[i >> 1].x;
                                acc[mt][nt][i] = fmaf(__fmul_rn((float)ia[nt][i], dv[nt][i & 1][c]), s, acc[mt][nt][i]);
                            }
                    }
                }
            } else
#pragma unroll
            for (int mt = 0; mt < MW; mt++) {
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
                        const int r = wm * 16 * MW + mt * 16 + (lane & 15), cc = 2 * c + (lane >> 4);
                        uint32_t af[4];
                        kmma::ldsm_x4(af[0], af[1], af[2], af[3], st + sl * G::A + r * KS + ((cc ^ ((r >> 1) & 3)) << 4));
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
                    const float sv = scs[wm * 16 * MW + mt * 16 + gq + 8 * h].x;
#pragma unroll
                    for (int nt = 0; nt < 4; nt++)
#pragma unroll
                        for (int e = 0; e < 2; e++) acc[mt][nt][2 * h + e] = fmaf(u[nt][2 * h + e], sv, acc[mt][nt][2 * h + e]);
                }
            }
        } else {
        int ia[MW][4][4];
#pragma unroll
        for (int mt = 0; mt < MW; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++) ia[mt][nt][0] = ia[mt][nt][1] = ia[mt][nt][2] = ia[mt][nt][3] = 0;
#pragma unroll
        for (int sl = 0; sl < 2; sl++) {
            if (sl) {
#pragma unroll
                for (int mt = 0; mt < MW; mt++)
#pragma unroll
                    for (int nt = 0; nt < 4; nt++)
#pragma unroll
                        for (int i = 0; i < 4; i++) ia[mt][nt][i] *= 254;
            }
            const uint8_t *as = st + sl * G::A;
#pragma unroll
            for (int c = 0; c < 2; c++) {
#pragma unroll
                for (int mt = 0; mt < MW; mt++) {
                    // ldmatrix.x4：矩陣 0 = 列 0–7 的 k 0–15、1 = 列 8–15 的 k 0–15、2 = 列 0–7 的 k 16–31、3 = 列 8–15 的 k 16–31
                    const int r = wm * 16 * MW + mt * 16 + (lane & 15), cc = 2 * c + (lane >> 4);
                    uint32_t af[4];
                    kmma::ldsm_x4(af[0], af[1], af[2], af[3], as + r * KS + ((cc ^ ((r >> 1) & 3)) << 4));
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {
                        if constexpr (C == 8) mma_ss(ia[mt][nt], af, bf[nt][c][0], bf[nt][c][1]);
                        else mma_su(ia[mt][nt], af, bf[nt][c][0], bf[nt][c][1]);
                    }
                }
            }
        }
        // 收尾：int → FP32 × (eff · scale)
        const float2 *scs = (const float2 *)(st + 2 * G::A);
        float efv[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int e = 0; e < 2; e++) efv[nt][e] = effs[(s >> 2) & 1][wn * 32 + nt * 8 + 2 * tq + e][g];
#pragma unroll
        for (int mt = 0; mt < MW; mt++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const float2 sv = scs[wm * 16 * MW + mt * 16 + gq + 8 * h];
                const int za = __float_as_int(sv.y);
#pragma unroll
                for (int nt = 0; nt < 4; nt++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        int v = ia[mt][nt][2 * h + e];
                        if constexpr (C != 8) v = 2 * v - Fmt<C>::M * za;
                        acc[mt][nt][2 * h + e] = fmaf((float)v, sv.x * efv[nt][e], acc[mt][nt][2 * h + e]);
                    }
            }
        } // is_q8<C>
        if constexpr (SEQ) {
            if (j == nsteps - 1) { // 這個列塊的最後一步：交給 epi（只用暫存器與 global，不碰 shared），acc 歸零接著做下一塊
                epi(s / nsteps, acc);
#pragma unroll
                for (int mt = 0; mt < MW; mt++)
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
            }
        }
    }
    kmma::cp_wait<0>();
    __syncthreads();
}

} // namespace kq8
