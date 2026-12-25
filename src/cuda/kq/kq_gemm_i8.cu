// kq：S8_K 的整數 GEMM（decode、MTP verify：kq_gemm / kq_gemm_qx；kq_matvec / kq_matvec_multi 的 NB > 8）。API 見 kq.h。
//
// 數值定義（只跟 (N, K) 有關，跟 M 與用哪個 kernel 無關）：
//   - 權重直接讀原檔的 S8_K superblock（256 值 / 262 B：fp16 D、4 個 u8 子 scale、256 個 int8），int8 本身就是精確的權重；
//     每 64 個 K 的 scale eff = D·(u / 255)
//   - activation：每列每 64 個值一個 fp32 scale xs，量化成 NS = KQ_QX_NS 片 int8（三片 (q1·254 + q2)·254 + q3，約 22 位元；
//     兩片 q1·254 + q2，約 15 位元；算法見 kq_qact.cuh）。三片每個 GEMM 相對誤差約 2e-7（接近 FP32 matvec）。單片（每個 GEMM
//     約 6e-3）在 decode 每步都走這條路時誤差經過各層與 DeltaNet 狀態累積：nb 16 並發與單獨比 KL mean 0.03、greedy 分岔；
//     兩片（約 2e-5）跟 MoE 的 fp16 誤差疊在一起時 router 近乎平手的 expert 換掉，greedy 分岔
//   - 每 64 個 K：各片的整數和 ia = s1·254 + s2（int32 精確）、ib = s3，gsum = fmaf((float)ia, 254, (float)ib)（兩片：(float)ia）；
//     K 切成 S 份（S(N, K) 見 plan：只在 N 小、一份填不滿 GPU 時切），每份從 0 起依 K 的順序 acc = fmaf(gsum, eff·xs, acc)，
//     各份依序相加（p0 + p1 + …），再乘 scale[t]（KQ_ACC 時加進 y）
// 三個 kernel，逐位元相同：
//   - k_gemm（INT8 tensor core，照 Strata engine 的 prefill tile：src/q4lite/q4_moe_i8_dev.inc、q4_engine.cu；Strata 是 MIT License，
//     Copyright (c) 2026 Niko1221 and the Strata contributors。這裡是重寫，沒有照抄程式碼）：mma.sync.m16n8k32 s8·s8 → s32，
//     A = 權重（16 列 × 32 K）、B = activation（32 K × 8 個 token）。block = 256 thread（8 warp，4 × 2：列 × token），
//     tile = 64·MT 列 × 16·NT 個 token；cp.async 兩、三個 buffer，權重每列每步搬一個 16 B 對齊、涵蓋所需位元組的視窗
//     （列只有 2 B 對齊也可以），A 的片段用 funnel shift 取；另外把後面幾步的列段 prefetch 進 L2。S > 1 時部分和寫工作區，
//     最後到的 block 依份的順序加總
//   - k_gemt：k_gemm 的 TMA 版（同 tile、同算式，搬資料改由 thread 0 發 2D TMA）：M > 32 的大形狀，見 run_gemm
//   - k_d4（M ≤ 8，CUDA core dp4a，結構照 kq.cu 的 k_mv）：見 k_d4 的說明
//   用哪個、k_gemm 的 token tile 多大，依 (形狀, M) 的實測（sel）
//
// GGUF Q8_0（區塊 32 值 / 34 B：fp16 d + 32 int8，原位元組直接進 kernel、不重新量化）：k_q8d4 / k_q8gemm / k_q8gemt（新的 template，
// 官方 S8_K 的實例一個不動）。數值定義同上，只差權重 scale 每 32 值一個：
//   - 每 32 個 K：ia = s1·254 + s2、ib = s3（int32 精確），gsum32 = fmaf((float)ia, 254, (float)ib)；
//     acc = fmaf(gsum32, d·xs64, acc)（d = fp16 → fp32，xs64 = 這 32 值所在的 64 值組的 activation scale），依 K 的順序；
//     K 的分份與加總同 S8_K（plan_t(N, K)）。mma 的一個 k32 正好是一個 Q8_0 區塊
//   - 列 = K/32 個區塊原樣（K % 256 == 0 → 每列 K/256·272 B，16 B 對齊）；每 64 值 = 2 個區塊 = 68 B：區塊 0 的 qs 差 2 B
//     （funnel shift 16 取），區塊 1 的 qs 4 B 對齊
//   - 路徑選擇：sel8（SEL8 表，實測）
#include "kq.h"
#include "kq_qact.cuh"
#include "pdl_early.cuh"
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace {

constexpr int GT = 256;   // thread 數
constexpr int SB = 262;   // S8_K superblock 位元組
constexpr int NS = KQ_QX_NS; // activation 片數（kq.h）
static_assert(NS == 2 || NS == 3, "KQ_QX_NS");

__device__ __forceinline__ void cpa16(void *sdst, const void *gsrc, int n) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gsrc), "r"(n) : "memory");
}
__device__ __forceinline__ void cpa16f(void *sdst, const void *gsrc) { // 整個 16 B（不帶 src-size）
    const unsigned s = (unsigned)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gsrc) : "memory");
}
__device__ __forceinline__ void cpa8(void *sdst, const void *gsrc, int n) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(s), "l"(gsrc), "r"(n) : "memory");
}
__device__ __forceinline__ void cpa_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpa_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
// flags / pdl 參數的內部位元（host 依 SALMON_PDL_EARLY 設，見 pdl_early.cuh）：wait 之後就放行；尾端的 pdl_trigger 照留（重複執行沒有作用）
constexpr unsigned KQ_PDL_E = 1u << 16;
__device__ __forceinline__ void pdl_wait_go(unsigned f) {
    pdl_wait();
    if (f & KQ_PDL_E) pdl_trigger();
}
unsigned pdl_e(unsigned flags, unsigned bit) { return (flags & KQ_PDL) && pdl_early(bit) ? flags | KQ_PDL_E : flags; }

__device__ __forceinline__ void mma_s8(int (&c)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// 4 個 8×16 B 矩陣（lane 8q + r 給第 q 個的第 r 列位址）：lane 拿到每個矩陣第 lane / 4 列的第 lane % 4 個字
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned)__cvta_generic_to_shared(p)));
}

// ---------------------------------------------------------------- activation 量化：每個 warp 128 個值（兩組 64）
__global__ void __launch_bounds__(256) k_qact(const float *__restrict__ x, int ldx, int K, long nw, int8_t *__restrict__ q1,
                                              int8_t *__restrict__ q2, int8_t *__restrict__ q3, float *__restrict__ xs, unsigned pdl) {
    if (pdl) pdl_wait_go(pdl);
    const long wi = (long)blockIdx.x * 8 + (threadIdx.x >> 5);
    if (wi < nw) {
        const int lane = threadIdx.x & 31, wpr = K >> 7;
        const long t = wi / wpr;
        const int k = (int)(wi - t * wpr) * 128 + lane * 4;
        const float4 a = *(const float4 *)(x + t * ldx + k);
        const float v[4] = {a.x, a.y, a.z, a.w};
        kq_qx_put4(v, lane, q1, q2, q3, xs, (size_t)t * K + k);
    }
    if (pdl) pdl_trigger();
}

// ---------------------------------------------------------------- GEMM
// int32 → float。NS = 1 時 |v| ≤ 64·127·128 < 2^22：用 1.5·2^23 的位元把它變成浮點數再減掉（整數加法 + 浮點減法，全速），
// 結果跟 I2F 逐位元相同；I2F 每 SM 每 clock 只有 16 個，128 × 128 tile 的 scale 步驟會跟 mma 一樣慢
template <int NS> __device__ __forceinline__ float i2f(int v) {
    if (NS == 1) return __int_as_float(v + 0x4B400000) - 12582912.0f;
    return (float)v;
}
// 一組 64 個 K 的和（以 activation 最細那片的單位）：NS ≤ 2 時 ia = q1 片·254 + q2 片（int32 放得下）；NS = 3 時再 ·254 + q3 片（ib），
// 超過 int32，轉 FP32 再合（誤差約 2^-24）。ib 只有一片（|ib| ≤ 64·127·128 < 2^22）：用上面的快速轉換（跟 (float)ib 逐位元相同）；
// NS ≥ 2 的 ia 可能超過 2^22，留 I2F（拆成兩段各自快速轉換再 fmaf 合併也逐位元相同，但 GB10 M = 64 反而慢 3%）
template <int NS> __device__ __forceinline__ float gsum(int ia, int ib) {
    if (NS == 3) return fmaf((float)ia, 254.f, i2f<1>(ib));
    return i2f<NS>(ia);
}

struct GArgs {
    const uint8_t *W, *Wend;
    size_t rowbytes;
    int N, K, M;
    const int8_t *q1, *q2, *q3;
    const float *xs;
    float *y;
    int ldy;
    const float *scale;
    unsigned flags;
    int S, hps; // split 數、每份幾步
    int pf;     // 每 pf 步一次把後面 pf 步的權重列段 prefetch 進 L2（0 = 不做；只有第一個 token tile 的 block 做）
    float *part;
    int *cnt;
    // 兩個矩陣（同一個 K）當成一個 N 列的矩陣算（kernel 的 P2）：列 n < N1 是第一個（W、Wend、y、ldy），其餘是第二個（列 n − N1）。
    // 一個矩陣（P2 = false）時 kernel 不讀
    const uint8_t *W2, *Wend2;
    float *y2;
    int ldy2, N1;
};
// TMA 版（k_gemt）的參數：GArgs + 權重（一或兩個矩陣）、activation 三片、xs 的 tensor map
struct TArgs {
    CUtensorMap tw, tw2, tq[3], tx;
    GArgs a;
};

// TMA（cp.async.bulk.tensor 2D）與 mbarrier
__device__ __forceinline__ unsigned sa32(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint64_t *b) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sa32(b)) : "memory"); }
__device__ __forceinline__ void mb_expect(uint64_t *b, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(sa32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(uint64_t *b, int ph) {
    asm volatile("{\n.reg .pred p;\nKGW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra KGW;\n}\n" ::"r"(sa32(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma2(void *dst, const CUtensorMap *m, int c0, int c1, uint64_t *b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(sa32(dst)),
                 "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(sa32(b))
                 : "memory");
}

// 第 row 列的權重起點、它所在矩陣的結尾；第 t 個 token 第 n 列的輸出。P2 = 兩個矩陣（kernel 的 template 參數：P2 = false 的 kernel
// 跟只支援一個矩陣時的 SASS 逐指令相同；一律每列判斷時 GB10 M = 64 的 dense 每步慢約 4%）
template <bool P2, class A> __device__ __forceinline__ const uint8_t *wrow(const A &a, int row) {
    return P2 && row >= a.N1 ? a.W2 + (size_t)(row - a.N1) * a.rowbytes : a.W + (size_t)row * a.rowbytes;
}
template <bool P2, class A> __device__ __forceinline__ const uint8_t *wend(const A &a, int row) {
    return P2 && row >= a.N1 ? a.Wend2 : a.Wend;
}
template <bool P2, class A> __device__ __forceinline__ float *yat(const A &a, int t, int n) {
    return P2 && n >= a.N1 ? a.y2 + (size_t)t * a.ldy2 + (n - a.N1) : a.y + (size_t)t * a.ldy + n;
}

// 一步 = HS 個半 superblock（HS = 1：128 個 K；2：整個 superblock 256 個 K）
//   WCH：每列每步搬幾個 16 B chunk（涵蓋 16 B 對齊往下取的起點 + 所需位元組）；WP：權重 stage 每列的位元組（word 數 ≡ 12 mod 32：
//   8 個 gq 列落在不同 bank）；XP：activation 每個 token 的位元組（K 步 + 16）
template <int MT, int NT, int NS, int HS, int NST> struct GL {
    static constexpr int BN = 64 * MT, BM = 16 * NT;
    static constexpr int WCH = HS == 2 ? 18 : 10, WP = HS == 2 ? 304 : 176, XP = 128 * HS + 16;
    static constexpr int W_B = BN * WP, X_B = BM * XP, S_B = BM * 8 * HS;
    static constexpr int STAGE = W_B + NS * X_B + S_B;
    static constexpr int SMEM = NST * STAGE;
};

template <int MT, int NT, int NS, int HS, int NST, bool P2> __global__ void __launch_bounds__(GT, 1) k_gemm(const __grid_constant__ GArgs a) {
    using L = GL<MT, NT, NS, HS, NST>;
    constexpr int BN = L::BN, BM = L::BM, WCH = L::WCH, WP = L::WP, XP = L::XP;
    // 第 j 步在一列裡的位元組位移（HS = 1 的奇數步從資料的第 128 個開始，沒有 superblock 開頭）
    auto kofs = [](int j) -> size_t { return HS == 2 ? (size_t)j * SB : (size_t)(j >> 1) * SB + ((j & 1) ? 134 : 0); };
    extern __shared__ __align__(128) uint8_t sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, tq = lane & 3;
    // u / 255（u = 0…255；GT = 256，每個執行緒一格）：superblock 開頭的 eff = D·u/255 查表，不用每次轉換 + IEEE 除法（逐位元相同）。
    // 第一次讀在 k 迴圈的 __syncthreads 之後
    __shared__ float u255[256];
    u255[tid] = (float)tid / 255.0f;
    const int wr = warp >> 1, wc = warp & 1;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN, z = blockIdx.z;
    const int nh = a.K / (128 * HS); // 總步數
    const int j0 = z * a.hps, j1 = min(nh, j0 + a.hps);
    const uintptr_t Wb = (uintptr_t)a.W;
    // 兩個矩陣（P2）時第 row 列的權重起點（同 wrow）。一個矩陣的式子照原樣寫（寫成共用的 lambda 時 GB10 的 SASS 排程不同）
    auto wb2 = [&](int row) -> uintptr_t {
        return row >= a.N1 ? (uintptr_t)a.W2 + (size_t)(row - a.N1) * a.rowbytes : Wb + (size_t)row * a.rowbytes;
    };

    auto issue_w = [&](int j, uint8_t *st) {
        const size_t koff = kofs(j);
        for (int i = tid; i < BN * WCH; i += GT) {
            const int r = i / WCH, c = i - r * WCH;
            const int row = min(n0 + r, a.N - 1);
            const uintptr_t g = P2 ? wb2(row) + koff : Wb + (size_t)row * a.rowbytes + koff;
            const uintptr_t src = (g & ~(uintptr_t)15) + 16 * c;
            const long left = (long)((uintptr_t)(P2 ? wend<P2>(a, row) : a.Wend) - src);
            const int n = left >= 16 ? 16 : left > 0 ? (int)left : 0;
            cpa16(st + r * WP + c * 16, n ? (const void *)src : (const void *)a.W, n);
        }
    };
    auto issue_x = [&](int j, uint8_t *st) {
        uint8_t *X = st + L::W_B;
#pragma unroll
        for (int sl = 0; sl < NS; sl++) {
            const int8_t *q = sl == 2 ? a.q3 : sl ? a.q2 : a.q1;
            for (int i = tid; i < BM * 8 * HS; i += GT) {
                const int t = i / (8 * HS), c = i - t * 8 * HS;
                const bool ok = m0 + t < a.M;
                cpa16(X + sl * L::X_B + t * XP + c * 16, ok ? (const void *)(q + (size_t)(m0 + t) * a.K + j * 128 * HS + c * 16) : (const void *)q,
                      ok ? 16 : 0);
            }
        }
        float *Sx = (float *)(X + NS * L::X_B);
        for (int t = tid; t < BM; t += GT) {
            const bool ok = m0 + t < a.M;
            const void *src = ok ? (const void *)(a.xs + (size_t)(m0 + t) * (a.K >> 6) + j * 2 * HS) : (const void *)a.xs;
            if (HS == 2) cpa16(Sx + t * 4, src, ok ? 16 : 0);
            else cpa8(Sx + t * 2, src, ok ? 8 : 0);
        }
    };

    // 權重列段 [ja, jb) 步 prefetch 進 L2（一列連續的一大段，DRAM 讀得比較順）
    auto prefetch = [&](int ja, int jb) {
        jb = min(jb, j1);
        if (ja >= jb) return;
        const size_t b0 = HS == 2 ? (size_t)ja * SB : (size_t)(ja >> 1) * SB, b1 = HS == 2 ? (size_t)jb * SB : (size_t)((jb + 1) >> 1) * SB;
        const int nl = (int)((b1 - b0) >> 7) + 2;
        for (int i = tid; i < BN * nl; i += GT) {
            const int r = i / nl, l = i - r * nl;
            const int row = min(n0 + r, a.N - 1);
            if constexpr (P2) {
                const uintptr_t w0 = wb2(row), g = ((w0 + b0) & ~(uintptr_t)127) + 128 * (size_t)l;
                if (g < w0 + b1 && g < (uintptr_t)wend<P2>(a, row)) asm volatile("prefetch.global.L2 [%0];" ::"l"(g));
            } else {
                const uintptr_t g = ((Wb + (size_t)row * a.rowbytes + b0) & ~(uintptr_t)127) + 128 * (size_t)l;
                if (g < Wb + (size_t)row * a.rowbytes + b1 && g < (uintptr_t)a.Wend) asm volatile("prefetch.global.L2 [%0];" ::"l"(g));
            }
        }
    };
    const int pf = blockIdx.x == 0 ? a.pf : 0;
    if (pf) prefetch(j0, j0 + 2 * pf);

    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
    float eff[MT][2][4];
    const int rb = wr * 16 * MT, tb = wc * 8 * NT;

    // NST 個 buffer：先排 NST − 1 步，之後每步排第 j + NST − 1 步（每步都 commit 一組，空的也算，wait_group 才對得上）
    const bool pdl = a.flags & KQ_PDL;
    if (j0 < j1) issue_w(j0, sm); // 權重跟前一個 kernel 無關：PDL 時在等之前就開始讀
    if (pdl) pdl_wait_go(a.flags);
    if (j0 < j1) issue_x(j0, sm);
    cpa_commit();
#pragma unroll
    for (int q = 1; q < NST - 1; q++) {
        if (j0 + q < j1) {
            issue_w(j0 + q, sm + q * L::STAGE);
            issue_x(j0 + q, sm + q * L::STAGE);
        }
        cpa_commit();
    }
    for (int j = j0; j < j1; j++) {
        uint8_t *st = sm + ((j - j0) % NST) * L::STAGE;
        if (pf && j > j0 && (j - j0) % pf == 0) prefetch(j + pf, j + 2 * pf);
        const int jn = j + NST - 1;
        if (jn < j1) {
            uint8_t *nx = sm + ((jn - j0) % NST) * L::STAGE;
            issue_w(jn, nx);
            issue_x(jn, nx);
        }
        cpa_commit();
        cpa_wait<NST - 1>();
        __syncthreads();
        const int h = HS == 2 ? 0 : j & 1;
        const size_t koff = kofs(j);
        // 這個 lane 的 2·MT 列：word 指標與位移
        const uint32_t *rw[MT][2];
        int sh[MT][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                const int r = rb + mt * 16 + gq + hf * 8;
                const int row = min(n0 + r, a.N - 1);
                const int o = (int)((P2 ? wb2(row) + koff : Wb + (size_t)row * a.rowbytes + koff) & 15);
                const uint8_t *p = st + r * WP + o;
                if (!h) { // superblock 開頭：D、u[4]
                    const float D = __half2float(*(const __half *)p);
#pragma unroll
                    for (int g = 0; g < 4; g++) eff[mt][hf][g] = __fmul_rn(D, u255[p[2 + g]]);
                    p += 6; // 資料從 o + 6 開始（o 是偶數）
                }
                const int ob = (int)(p - st - r * WP);
                rw[mt][hf] = (const uint32_t *)(st + r * WP + (ob & ~3));
                sh[mt][hf] = (ob & 3) * 8;
            }
        const uint8_t *X = st + L::W_B;
        const float *Sx = (const float *)(X + NS * L::X_B);
#pragma unroll
        for (int g2 = 0; g2 < 2 * HS; g2++) {
            uint32_t af[2][MT][4];
#pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                const int w = g2 * 16 + kk * 8 + tq; // word 位置（K = 4·w）
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    af[kk][mt][0] = __funnelshift_r(rw[mt][0][w], rw[mt][0][w + 1], sh[mt][0]);
                    af[kk][mt][1] = __funnelshift_r(rw[mt][1][w], rw[mt][1][w + 1], sh[mt][1]);
                    af[kk][mt][2] = __funnelshift_r(rw[mt][0][w + 4], rw[mt][0][w + 5], sh[mt][0]);
                    af[kk][mt][3] = __funnelshift_r(rw[mt][1][w + 4], rw[mt][1][w + 5], sh[mt][1]);
                }
            }
            // activation 的 B 片段：每個 (片, nt) 一個 ldmatrix.x4 = 兩個 kk 的 b0 / b1（token 列 tb + nt·8 + lane % 8、
            // 這 64 個 K 裡第 lane / 8 個 16 B）。全部先讀（mma 是 volatile，讀在前面才能跟前面的 mma 重疊）。
            // 與每個 kk 各讀兩個字逐位元相同（同樣的值進同樣的暫存器）；GB10 M = 64 每步 −6%（LDS 4 個 → 1 個）
            uint32_t bf[NS][NT][4];
#pragma unroll
            for (int sl = 0; sl < NS; sl++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++) ldsm4(bf[sl][nt], X + sl * L::X_B + (tb + nt * 8 + (lane & 7)) * XP + g2 * 64 + (lane >> 3) * 16);
            int ia[MT][NT][4], ib[MT][NT][4];
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int i = 0; i < 4; i++) ia[mt][nt][i] = ib[mt][nt][i] = 0;
#pragma unroll
            for (int sl = 0; sl < NS; sl++) {
                if (sl == 1) {
#pragma unroll
                    for (int mt = 0; mt < MT; mt++)
#pragma unroll
                        for (int nt = 0; nt < NT; nt++)
#pragma unroll
                            for (int i = 0; i < 4; i++) ia[mt][nt][i] *= 254;
                }
#pragma unroll
                for (int kk = 0; kk < 2; kk++)
#pragma unroll
                    for (int nt = 0; nt < NT; nt++)
#pragma unroll
                        for (int mt = 0; mt < MT; mt++)
                            mma_s8(sl == 2 ? ib[mt][nt] : ia[mt][nt], af[kk][mt][0], af[kk][mt][1], af[kk][mt][2], af[kk][mt][3], bf[sl][nt][2 * kk],
                                   bf[sl][nt][2 * kk + 1]);
            }
            const int gg = h * 2 + g2;
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int t0 = tb + nt * 8 + tq * 2;
                const float s0 = Sx[t0 * 2 * HS + g2], s1 = Sx[(t0 + 1) * 2 * HS + g2];
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    const float eA = eff[mt][0][gg], eB = eff[mt][1][gg];
                    acc[mt][nt][0] = fmaf(gsum<NS>(ia[mt][nt][0], ib[mt][nt][0]), eA * s0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(gsum<NS>(ia[mt][nt][1], ib[mt][nt][1]), eA * s1, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(gsum<NS>(ia[mt][nt][2], ib[mt][nt][2]), eB * s0, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(gsum<NS>(ia[mt][nt][3], ib[mt][nt][3]), eB * s1, acc[mt][nt][3]);
                }
            }
        }
        __syncthreads();
    }

    // ---- 輸出
    auto store = [&](int mt, int nt, int i, float v) {
        const int n = n0 + rb + mt * 16 + gq + (i >> 1) * 8, t = m0 + tb + nt * 8 + tq * 2 + (i & 1);
        if (n < a.N && t < a.M) {
            if (a.scale) v *= a.scale[t];
            float *yp = P2 ? yat<P2>(a, t, n) : a.y + (size_t)t * a.ldy + n;
            *yp = (a.flags & KQ_ACC) ? *yp + v : v;
        }
    };
    if (a.S == 1) {
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) store(mt, nt, i, acc[mt][nt][i]);
    } else {
        const int tile = blockIdx.y * gridDim.x + blockIdx.x;
        constexpr int PER = MT * NT * 4 * GT;
        float *pt = a.part + (size_t)tile * a.S * PER;
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) __stcg(pt + (size_t)z * PER + ((mt * NT + nt) * 4 + i) * GT + tid, acc[mt][nt][i]);
        __threadfence();
        __syncthreads();
        __shared__ int last;
        if (tid == 0) last = atomicAdd(a.cnt + tile, 1) == a.S - 1;
        __syncthreads();
        if (last) {
            __threadfence();
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const int idx = ((mt * NT + nt) * 4 + i) * GT + tid;
                        float v = __ldcg(pt + idx);
                        for (int s = 1; s < a.S; s++) v += __ldcg(pt + (size_t)s * PER + idx);
                        store(mt, nt, i, v);
                    }
            if (tid == 0) a.cnt[tile] = 0;
        }
    }
    if (pdl) pdl_trigger();
}

// ---------------------------------------------------------------- k_gemt：k_gemm 的 TMA 版（逐位元相同：shared 裡用到的位元組與 k_gemm 相同，
// 算式一行不改）。每步的權重（BN 列 × WP 位元組的視窗，起點 16 B 對齊往下取）、activation 三片（BM 個 token × XP）、xs（BM × 4 個 float）
// 各一個 2D TMA，thread 0 發；每個 stage 一個 mbarrier。超出矩陣 / token 數的部分 TMA 填 0（k_gemm 讀第 N − 1 列或填 0；都不寫出）
template <int MT, int NT, int NS, int HS, int NST> struct TL {
    using G = GL<MT, NT, NS, HS, NST>;
    static constexpr int BN = G::BN, BM = G::BM, WP = G::WP, XP = G::XP;
    static constexpr int W_B = G::W_B, X_B = G::X_B, S_B = BM * 16;
    static constexpr int STAGE = W_B + NS * X_B + S_B;
    static constexpr int SMEM = NST * STAGE + 128; // 起點對齊 128
    static constexpr int BYTES = W_B + NS * X_B + S_B;
    static_assert(W_B % 128 == 0 && X_B % 128 == 0 && S_B % 128 == 0, "TMA 目的地 128 B 對齊");
};
template <int MT, int NT, int NS, int HS, int NST, bool P2> __global__ void __launch_bounds__(GT, 1) k_gemt(const __grid_constant__ TArgs ta) {
    using L = TL<MT, NT, NS, HS, NST>;
    const GArgs &a = ta.a;
    constexpr int BN = L::BN, BM = L::BM, WP = L::WP, XP = L::XP;
    auto kofs = [](int j) -> size_t { return HS == 2 ? (size_t)j * SB : (size_t)(j >> 1) * SB + ((j & 1) ? 134 : 0); };
    extern __shared__ __align__(128) uint8_t smr[];
    uint8_t *sm = (uint8_t *)(((uintptr_t)smr + 127) & ~(uintptr_t)127);
    __shared__ __align__(8) uint64_t bar[NST];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2, tq = lane & 3;
    __shared__ float u255[256];
    u255[tid] = (float)tid / 255.0f;
    const int wr = warp >> 1, wc = warp & 1;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN, z = blockIdx.z;
    const int nh = a.K / (128 * HS);
    const int j0 = z * a.hps, j1 = min(nh, j0 + a.hps);
    const uintptr_t Wb = (uintptr_t)a.W;
    auto wb2 = [&](int row) -> uintptr_t {
        return row >= a.N1 ? (uintptr_t)a.W2 + (size_t)(row - a.N1) * a.rowbytes : Wb + (size_t)row * a.rowbytes;
    };
    const CUtensorMap *twm = P2 && n0 >= a.N1 ? &ta.tw2 : &ta.tw;
    const int wrow = P2 && n0 >= a.N1 ? n0 - a.N1 : n0;
    if (tid == 0) {
        for (int q = 0; q < NST; q++) mb_init(bar + q);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    // 第 j 步進 stage st：權重（PDL 時在等前一個 kernel 之前）與 activation 分開發；expect_tx 在權重之前一次給整個 stage 的位元組
    auto issue_w = [&](int j, int q) {
        mb_expect(bar + q, L::BYTES);
        tma2(sm + q * L::STAGE, twm, (int)((kofs(j) & ~(size_t)15) >> 1), wrow, bar + q);
    };
    auto issue_x = [&](int j, int q) {
        uint8_t *X = sm + q * L::STAGE + L::W_B;
#pragma unroll
        for (int sl = 0; sl < NS; sl++) tma2(X + sl * L::X_B, &ta.tq[sl], j * 64 * HS, m0, bar + q);
        tma2(X + NS * L::X_B, &ta.tx, (j >> (2 - HS)) * 4, m0, bar + q); // 起點要 16 B 對齊：HS = 1 時讀這步所在 superblock 的 4 個
    };
    auto prefetch = [&](int ja, int jb) {
        jb = min(jb, j1);
        if (ja >= jb) return;
        const size_t b0 = HS == 2 ? (size_t)ja * SB : (size_t)(ja >> 1) * SB, b1 = HS == 2 ? (size_t)jb * SB : (size_t)((jb + 1) >> 1) * SB;
        const int nl = (int)((b1 - b0) >> 7) + 2;
        for (int i = tid; i < BN * nl; i += GT) {
            const int r = i / nl, l = i - r * nl;
            const int row = min(n0 + r, a.N - 1);
            if constexpr (P2) {
                const uintptr_t w0 = wb2(row), g = ((w0 + b0) & ~(uintptr_t)127) + 128 * (size_t)l;
                if (g < w0 + b1 && g < (uintptr_t)wend<P2>(a, row)) asm volatile("prefetch.global.L2 [%0];" ::"l"(g));
            } else {
                const uintptr_t g = ((Wb + (size_t)row * a.rowbytes + b0) & ~(uintptr_t)127) + 128 * (size_t)l;
                if (g < Wb + (size_t)row * a.rowbytes + b1 && g < (uintptr_t)a.Wend) asm volatile("prefetch.global.L2 [%0];" ::"l"(g));
            }
        }
    };
    const int pf = blockIdx.x == 0 ? a.pf : 0;
    if (pf) prefetch(j0, j0 + 2 * pf);

    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
    float eff[MT][2][4];
    const int rb = wr * 16 * MT, tb = wc * 8 * NT;

    const bool pdl = a.flags & KQ_PDL;
    if (tid == 0 && j0 < j1) issue_w(j0, 0);
    if (pdl) pdl_wait_go(a.flags);
    if (tid == 0) {
        if (j0 < j1) issue_x(j0, 0);
#pragma unroll
        for (int q = 1; q < NST - 1; q++)
            if (j0 + q < j1) issue_w(j0 + q, q), issue_x(j0 + q, q);
    }
    for (int j = j0; j < j1; j++) {
        const int q = (j - j0) % NST;
        uint8_t *st = sm + q * L::STAGE;
        if (pf && j > j0 && (j - j0) % pf == 0) prefetch(j + pf, j + 2 * pf);
        const int jn = j + NST - 1;
        if (tid == 0 && jn < j1) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); // 上一輪對這個 stage 的讀取在 TMA 寫入之前
            const int qn = (jn - j0) % NST;
            issue_w(jn, qn), issue_x(jn, qn);
        }
        mb_wait(bar + q, ((j - j0) / NST) & 1);
        const int h = HS == 2 ? 0 : j & 1;
        const size_t koff = kofs(j);
        const uint32_t *rw[MT][2];
        int sh[MT][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int hf = 0; hf < 2; hf++) {
                const int r = rb + mt * 16 + gq + hf * 8;
                const int o = (int)(koff & 15); // 列起點 16 B 對齊（rowbytes 是 16 的倍數，見 host）
                const uint8_t *p = st + r * WP + o;
                if (!h) {
                    const float D = __half2float(*(const __half *)p);
#pragma unroll
                    for (int g = 0; g < 4; g++) eff[mt][hf][g] = __fmul_rn(D, u255[p[2 + g]]);
                    p += 6;
                }
                const int ob = (int)(p - st - r * WP);
                rw[mt][hf] = (const uint32_t *)(st + r * WP + (ob & ~3));
                sh[mt][hf] = (ob & 3) * 8;
            }
        const uint8_t *X = st + L::W_B;
        const float *Sx = (const float *)(X + NS * L::X_B);
#pragma unroll
        for (int g2 = 0; g2 < 2 * HS; g2++) {
            uint32_t af[2][MT][4];
#pragma unroll
            for (int kk = 0; kk < 2; kk++) {
                const int w = g2 * 16 + kk * 8 + tq;
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    af[kk][mt][0] = __funnelshift_r(rw[mt][0][w], rw[mt][0][w + 1], sh[mt][0]);
                    af[kk][mt][1] = __funnelshift_r(rw[mt][1][w], rw[mt][1][w + 1], sh[mt][1]);
                    af[kk][mt][2] = __funnelshift_r(rw[mt][0][w + 4], rw[mt][0][w + 5], sh[mt][0]);
                    af[kk][mt][3] = __funnelshift_r(rw[mt][1][w + 4], rw[mt][1][w + 5], sh[mt][1]);
                }
            }
            uint32_t bf[NS][NT][4];
#pragma unroll
            for (int sl = 0; sl < NS; sl++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++) ldsm4(bf[sl][nt], X + sl * L::X_B + (tb + nt * 8 + (lane & 7)) * XP + g2 * 64 + (lane >> 3) * 16);
            int ia[MT][NT][4], ib[MT][NT][4];
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int i = 0; i < 4; i++) ia[mt][nt][i] = ib[mt][nt][i] = 0;
#pragma unroll
            for (int sl = 0; sl < NS; sl++) {
                if (sl == 1) {
#pragma unroll
                    for (int mt = 0; mt < MT; mt++)
#pragma unroll
                        for (int nt = 0; nt < NT; nt++)
#pragma unroll
                            for (int i = 0; i < 4; i++) ia[mt][nt][i] *= 254;
                }
#pragma unroll
                for (int kk = 0; kk < 2; kk++)
#pragma unroll
                    for (int nt = 0; nt < NT; nt++)
#pragma unroll
                        for (int mt = 0; mt < MT; mt++)
                            mma_s8(sl == 2 ? ib[mt][nt] : ia[mt][nt], af[kk][mt][0], af[kk][mt][1], af[kk][mt][2], af[kk][mt][3], bf[sl][nt][2 * kk],
                                   bf[sl][nt][2 * kk + 1]);
            }
            const int gg = h * 2 + g2;
#pragma unroll
            for (int nt = 0; nt < NT; nt++) {
                const int t0 = tb + nt * 8 + tq * 2;
                const int xo = HS == 2 ? g2 : (j & 1) * 2 + g2;
                const float s0 = Sx[t0 * 4 + xo], s1 = Sx[(t0 + 1) * 4 + xo];
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    const float eA = eff[mt][0][gg], eB = eff[mt][1][gg];
                    acc[mt][nt][0] = fmaf(gsum<NS>(ia[mt][nt][0], ib[mt][nt][0]), eA * s0, acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(gsum<NS>(ia[mt][nt][1], ib[mt][nt][1]), eA * s1, acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(gsum<NS>(ia[mt][nt][2], ib[mt][nt][2]), eB * s0, acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(gsum<NS>(ia[mt][nt][3], ib[mt][nt][3]), eB * s1, acc[mt][nt][3]);
                }
            }
        }
        __syncthreads();
    }

    auto store = [&](int mt, int nt, int i, float v) {
        const int n = n0 + rb + mt * 16 + gq + (i >> 1) * 8, t = m0 + tb + nt * 8 + tq * 2 + (i & 1);
        if (n < a.N && t < a.M) {
            if (a.scale) v *= a.scale[t];
            float *yp = P2 ? yat<P2>(a, t, n) : a.y + (size_t)t * a.ldy + n;
            *yp = (a.flags & KQ_ACC) ? *yp + v : v;
        }
    };
    if (a.S == 1) {
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) store(mt, nt, i, acc[mt][nt][i]);
    } else {
        const int tile = blockIdx.y * gridDim.x + blockIdx.x;
        constexpr int PER = MT * NT * 4 * GT;
        float *pt = a.part + (size_t)tile * a.S * PER;
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) __stcg(pt + (size_t)z * PER + ((mt * NT + nt) * 4 + i) * GT + tid, acc[mt][nt][i]);
        __threadfence();
        __syncthreads();
        __shared__ int last;
        if (tid == 0) last = atomicAdd(a.cnt + tile, 1) == a.S - 1;
        __syncthreads();
        if (last) {
            __threadfence();
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const int idx = ((mt * NT + nt) * 4 + i) * GT + tid;
                        float v = __ldcg(pt + idx);
                        for (int s = 1; s < a.S; s++) v += __ldcg(pt + (size_t)s * PER + idx);
                        store(mt, nt, i, v);
                    }
            if (tid == 0) a.cnt[tile] = 0;
        }
    }
    if (pdl) pdl_trigger();
}

// ---------------------------------------------------------------- k_d4：M ≤ 8 的 CUDA core dp4a（結構照 kq.cu 的 k_mv）
// 數值定義同 k_gemm（逐位元相同）：K 依 plan 的 S 份（每份 spb 個 superblock）各自一條 fp32 鏈，各份依序相加，再乘 scale。
// 每組 64 個 K 各片的整數和是精確的，lane 之間怎麼加結果都一樣。
//   - 每個 warp 一次 R 列 × segb 個 superblock，cp.async 搬進自己的 shared（兩份輪流；shared 與 global 的 128 B 對齊一致）
//   - 一輪 8 組（2 個 superblock）：lane = (組 gi = lane / 4, 四分之一 c = lane % 4)，每個 lane 16 個值；activation 每片 16 B
//     （同一組 4 個 lane 連續 64 B，合併讀取），R 列共用
//   - 4 個 lane 的整數和：NB ≥ 4 時 reduce-scatter（lane c 拿 t ≡ c 的 token），否則 butterfly；(gsum, eff·xs) 放 shared
//   - 一段做完：鏈 lane（r·NB + t）依組的順序 fmaf；一份的最後一段：S = 1 直接輸出，否則寫部分和（shared），block 最後依份的順序相加
//   - 一個 block 8 個 warp：K 切 S 份時 wk 個 warp 分一個列組的各份（wk = ≤ min(S, 8) 的最大 2 的冪次），8 / wk 個列組
constexpr int D4_SEG = 2560; // 每個 warp 每個 buffer 的目標位元組
struct D4Args {
    const uint8_t *W, *Wend;
    size_t rowbytes;
    int N, K, M;
    const int8_t *q1, *q2, *q3;
    const float *xs;
    float *y;
    int ldy;
    const float *scale;
    unsigned flags;
    int S, spb, wk, segb, slot;
    const uint8_t *W2, *Wend2; // 兩個矩陣：同 GArgs
    float *y2;
    int ldy2, N1;
};
template <int NB, int R, bool P2> __global__ void __launch_bounds__(GT) k_d4(const __grid_constant__ D4Args a) {
    extern __shared__ __align__(128) uint8_t dsm[];
    __shared__ float u255[256];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    u255[tid] = (float)tid / 255.0f;
    const int nsb = a.K / 256, ng = a.K / 64, wk = a.wk, wr = warp / wk, wkk = warp - wr * wk;
    const int rows_blk = (8 / wk) * R, NGS = a.segb * 4, bstride = R * a.slot;
    const size_t wsz = (size_t)2 * bstride + (size_t)R * NB * NGS * 8;
    uint8_t *buf = dsm + (size_t)warp * wsz;
    float2 *cb = (float2 *)(buf + 2 * bstride);
    float *red = (float *)(dsm + 8 * wsz); // S > 1：[本 block 的 task][S][rows_blk][NB]
    const int bid = blockIdx.x, gdim = gridDim.x, ntasks = (a.N + rows_blk - 1) / rows_blk;
    const int ntb = bid < ntasks ? (ntasks - bid + gdim - 1) / gdim : 0;
    auto plen = [&](int p) { return min(a.spb, nsb - p * a.spb); };
    auto nseg = [&](int p) { return (plen(p) + a.segb - 1) / a.segb; };
    int per_task = 0;
    for (int p = wkk; p < a.S; p += wk) per_task += nseg(p);
    const int nit = ntb * per_task;
    struct It {
        int j, p, s;
    };
    auto adv = [&](It I) {
        if (++I.s == nseg(I.p)) {
            I.s = 0;
            I.p += wk;
            if (I.p >= a.S) I.p = wkk, I.j++;
        }
        return I;
    };
    auto row0 = [&](const It &I) { return (bid + I.j * gdim) * rows_blk + wr * R; };
    auto kb = [&](const It &I) { return I.p * a.spb + I.s * a.segb; };
    auto nbs = [&](const It &I) { return min(a.segb, I.p * a.spb + plen(I.p) - kb(I)); };
    auto src = [&](const It &I, int r) { return wrow<P2>(a, min(row0(I) + r, a.N - 1)) + (size_t)kb(I) * SB; };
    auto issue = [&](const It &I, int it) {
        uint8_t *dst = buf + (it & 1) * bstride;
        const int len = nbs(I) * SB;
#pragma unroll 1
        for (int r = 0; r < R; r++) {
            const uint8_t *s = src(I, r);
            const uint8_t *a0 = (const uint8_t *)((uintptr_t)s & ~(uintptr_t)15);
            const int nch = (int)((s - a0) + len + 15) >> 4;
            const ptrdiff_t rem0 = wend<P2>(a, min(row0(I) + r, a.N - 1)) - a0;
            uint8_t *d = dst + r * a.slot + ((uintptr_t)a0 & 127);
            for (int ci = lane; ci < nch; ci += 32) {
                const ptrdiff_t rem = rem0 - 16 * ci;
                if (rem >= 16) cpa16f(d + 16 * ci, a0 + 16 * ci);
                else cpa16(d + 16 * ci, a0 + 16 * ci, (int)rem);
            }
        }
        cpa_commit();
    };
    const int gi = lane >> 2, c = lane & 3;
    const bool b0 = c & 1, b1 = c & 2;
    const int cr = lane / NB, ct = lane - cr * NB; // 鏈 lane 的列與 token
    float acc = 0.f;
    const bool pdl = a.flags & KQ_PDL;
    It cur = {0, wkk, 0};
    if (nit) issue(cur, 0);
    if (pdl) pdl_wait_go(a.flags);
    __syncthreads(); // u255
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        const It nxt = adv(cur);
        if (it + 1 < nit) {
            issue(nxt, it + 1);
            cpa_wait<1>();
        } else cpa_wait<0>();
        __syncwarp();
        const uint8_t *bp = buf + (it & 1) * bstride;
        const int k0 = kb(cur), ngs = 4 * nbs(cur);
        const uint8_t *base[R];
#pragma unroll
        for (int r = 0; r < R; r++) base[r] = bp + r * a.slot + ((uintptr_t)src(cur, r) & 127);
#pragma unroll 2
        for (int q = 0; q < ngs; q += 8) {
            const int gs = q + gi;
            const bool ok = gs < ngs; // 段的最後一輪只有一個 superblock 時，後 16 個 lane 沒有組（權重當 0，不輸出）
            const int gsr = ok ? gs : 0, G = k0 * 4 + gsr;
            uint32_t w[R][4];
            float eff[R];
#pragma unroll
            for (int r = 0; r < R; r++) {
                const uint8_t *blk = base[r] + (gsr >> 2) * SB;
                const int gq = gsr & 3;
                eff[r] = __fmul_rn(__half2float(*(const __half *)blk), u255[blk[2 + gq]]);
                const uint8_t *p = blk + 6 + 64 * gq + 16 * c;
                const uint32_t *wa = (const uint32_t *)((uintptr_t)p & ~(uintptr_t)3);
                const int sh = ((uintptr_t)p & 2) ? 16 : 0;
                const uint32_t w0 = wa[0], w1 = wa[1], w2 = wa[2], w3 = wa[3], w4 = wa[4];
                w[r][0] = ok ? __funnelshift_r(w0, w1, sh) : 0u;
                w[r][1] = ok ? __funnelshift_r(w1, w2, sh) : 0u;
                w[r][2] = ok ? __funnelshift_r(w2, w3, sh) : 0u;
                w[r][3] = ok ? __funnelshift_r(w3, w4, sh) : 0u;
            }
            int v[R][NB][2];
#pragma unroll
            for (int t = 0; t < NB; t++) {
                if (t < a.M) {
                    const size_t o = (size_t)t * a.K + (size_t)G * 64 + 16 * c;
                    const uint4 x1 = __ldg((const uint4 *)(a.q1 + o)), x2 = __ldg((const uint4 *)(a.q2 + o));
                    const uint4 x3 = NS == 3 ? __ldg((const uint4 *)(a.q3 + o)) : make_uint4(0, 0, 0, 0);
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        int s1 = __dp4a((int)w[r][0], (int)x1.x, 0), s2 = __dp4a((int)w[r][0], (int)x2.x, 0);
                        s1 = __dp4a((int)w[r][1], (int)x1.y, s1), s2 = __dp4a((int)w[r][1], (int)x2.y, s2);
                        s1 = __dp4a((int)w[r][2], (int)x1.z, s1), s2 = __dp4a((int)w[r][2], (int)x2.z, s2);
                        s1 = __dp4a((int)w[r][3], (int)x1.w, s1), s2 = __dp4a((int)w[r][3], (int)x2.w, s2);
                        int s3 = 0;
                        if (NS == 3) {
                            s3 = __dp4a((int)w[r][0], (int)x3.x, 0), s3 = __dp4a((int)w[r][1], (int)x3.y, s3);
                            s3 = __dp4a((int)w[r][2], (int)x3.z, s3), s3 = __dp4a((int)w[r][3], (int)x3.w, s3);
                        }
                        v[r][t][0] = s1 * 254 + s2;
                        v[r][t][1] = s3;
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < R; r++) v[r][t][0] = v[r][t][1] = 0;
                }
            }
            auto put = [&](int r, int t, int ia, int ib) {
                if (ok && t < a.M) cb[(r * NB + t) * NGS + gs] = make_float2(gsum<NS>(ia, ib), eff[r] * __ldg(a.xs + (size_t)t * ng + G));
            };
            if constexpr (NB >= 4) {
                int u[R][NB / 2][2], z[R][NB / 4][2];
#pragma unroll
                for (int r = 0; r < R; r++)
#pragma unroll
                    for (int i = 0; i < NB / 2; i++)
#pragma unroll
                        for (int k = 0; k < 2; k++) {
                            const int x0 = v[r][2 * i][k], x1 = v[r][2 * i + 1][k];
                            u[r][i][k] = (b0 ? x1 : x0) + __shfl_xor_sync(0xffffffffu, b0 ? x0 : x1, 1); // token 2i + b0
                        }
#pragma unroll
                for (int r = 0; r < R; r++)
#pragma unroll
                    for (int i = 0; i < NB / 4; i++)
#pragma unroll
                        for (int k = 0; k < 2; k++) {
                            const int x0 = u[r][2 * i][k], x1 = u[r][2 * i + 1][k];
                            z[r][i][k] = (b1 ? x1 : x0) + __shfl_xor_sync(0xffffffffu, b1 ? x0 : x1, 2); // token 4i + c
                        }
#pragma unroll
                for (int r = 0; r < R; r++)
#pragma unroll
                    for (int i = 0; i < NB / 4; i++) put(r, 4 * i + c, z[r][i][0], z[r][i][1]);
            } else if constexpr (NB == 2) {
                int u[R][2];
#pragma unroll
                for (int r = 0; r < R; r++)
#pragma unroll
                    for (int k = 0; k < 2; k++) {
                        const int x0 = v[r][0][k], x1 = v[r][1][k];
                        u[r][k] = (b0 ? x1 : x0) + __shfl_xor_sync(0xffffffffu, b0 ? x0 : x1, 1); // token b0
                        u[r][k] += __shfl_xor_sync(0xffffffffu, u[r][k], 2);
                    }
#pragma unroll
                for (int r = 0; r < R; r++)
                    if (!b1) put(r, c, u[r][0], u[r][1]);
            } else {
#pragma unroll
                for (int r = 0; r < R; r++)
#pragma unroll
                    for (int k = 0; k < 2; k++) {
                        v[r][0][k] += __shfl_xor_sync(0xffffffffu, v[r][0][k], 1);
                        v[r][0][k] += __shfl_xor_sync(0xffffffffu, v[r][0][k], 2);
                    }
#pragma unroll
                for (int r = 0; r < R; r++)
                    if (c == 0) put(r, 0, v[r][0][0], v[r][0][1]);
            }
        }
        __syncwarp();
        if (cr < R && ct < a.M) {
            const float2 *cp = cb + (cr * NB + ct) * NGS;
#pragma unroll 4
            for (int g = 0; g < ngs; g++) {
                const float2 e = cp[g];
                acc = fmaf(e.x, e.y, acc);
            }
            if (cur.s == nseg(cur.p) - 1) { // 這一份的最後一段
                const int row = row0(cur) + cr;
                if (a.S == 1) {
                    if (row < a.N) {
                        float val = acc;
                        if (a.scale) val *= a.scale[ct];
                        float *yp = yat<P2>(a, ct, row);
                        *yp = (a.flags & KQ_ACC) ? *yp + val : val;
                    }
                } else {
                    red[(((size_t)cur.j * a.S + cur.p) * rows_blk + wr * R + cr) * NB + ct] = acc;
                }
                acc = 0.f;
            }
        }
        __syncwarp();
        cur = nxt;
    }
    if (a.S > 1) {
        __syncthreads();
        for (int i = tid; i < ntb * rows_blk * NB; i += GT) {
            const int j = i / (rows_blk * NB), rem = i - j * rows_blk * NB, rl = rem / NB, t = rem - rl * NB;
            const int row = (bid + j * gdim) * rows_blk + rl;
            if (t >= a.M || row >= a.N) continue;
            const float *rp = red + (size_t)j * a.S * rows_blk * NB + rem;
            float val = rp[0];
            for (int s = 1; s < a.S; s++) val += rp[(size_t)s * rows_blk * NB];
            if (a.scale) val *= a.scale[t];
            float *yp = yat<P2>(a, t, row);
            *yp = (a.flags & KQ_ACC) ? *yp + val : val;
        }
    }
    if (pdl) pdl_trigger();
}

// ================================================================ Q8_0（GGUF 原樣：每 32 個 K 一個 34 B 區塊 = fp16 d + 32 個 int8，值 = d·q）
// 數值定義（只跟 (N, K) 有關，跟 M、用哪個 kernel 無關；decode 與 verify 同一個定義）：
//   - activation 同 S8_K（kq_qx：每列每 64 個值一個 xs、NS 片 int8）
//   - 每個 Q8_0 區塊（32 個 K）：各片的整數和 ia = s1·254 + s2、ib = s3（int32 精確），gsum<NS>(ia, ib)（同 S8_K 的式子）；
//     K 切成 S 份（S、每份幾組 256 個值都照 S8_K 的 plan_t，只看 (N, K)），每份從 0 起依 K 的順序
//     acc = fmaf(gsum, d·xs, acc)（d = 區塊的 fp16 scale 轉 fp32；d·xs 是一次捨入的 FP32 乘法；xs 是區塊所在 64 值組的 scale），
//     各份依序相加（p0 + p1 + …），再乘 scale[t]（KQ_ACC 時加進 y）
//   - 三個 kernel 逐位元相同：k_q8d4（M ≤ 8，dp4a）、k_q8gemm（mma.sync m16n8k32：一個 k32 正好是一個區塊）、k_q8gemt（TMA 版）
// 權重排法 = GGUF 原樣（每列 K / 32 個區塊）。一列 256 個 K：272 B（16 B 的倍數，所以 K 是 256 的倍數時每列 16 B 對齊）
constexpr int SB8 = 272; // 256 個值（8 個區塊）的位元組
__device__ __forceinline__ float h16(uint32_t v) { return __half2float(__ushort_as_half((unsigned short)v)); }

struct T8Args {
    CUtensorMap tw, tw2, tq[3], tx;
    GArgs a;
};

// 一步（HS 個 128 值）的 A 片段與這列這個區塊的 d。一步在列裡從 o（0 或 8）起，區塊 b 在 o + 34b（d），資料在 o + 34b + 2：
//   b 偶數時差 2 B（funnel shift 16），奇數時 4 B 對齊。以 64 值組 g2 為單位：區塊 2·g2 的字從 17·g2 起、2·g2 + 1 的從 17·g2 + 9 起；
//   d 在第 17·g2 個字的低半、第 17·g2 + 8 個字的高半
__device__ __forceinline__ void q8frag(const uint32_t *r0, const uint32_t *r1, int g2, int kk, int tq, uint32_t (&af)[4], float &d0, float &d1) {
    if (kk == 0) {
        const int w = 17 * g2 + tq;
        af[0] = __funnelshift_r(r0[w], r0[w + 1], 16), af[1] = __funnelshift_r(r1[w], r1[w + 1], 16);
        af[2] = __funnelshift_r(r0[w + 4], r0[w + 5], 16), af[3] = __funnelshift_r(r1[w + 4], r1[w + 5], 16);
        d0 = h16(r0[17 * g2]), d1 = h16(r1[17 * g2]);
    } else {
        const int w = 17 * g2 + 9 + tq;
        af[0] = r0[w], af[1] = r1[w], af[2] = r0[w + 4], af[3] = r1[w + 4];
        d0 = h16(r0[17 * g2 + 8] >> 16), d1 = h16(r1[17 * g2 + 8] >> 16);
    }
}

// 一步的 MMA 與累加（k_q8gemm、k_q8gemt 共用）：rw = 這個 lane 的 2·MT 列在 stage 裡的起點，
// X = activation 三片，Sx[t·SXS + xo + g] = 第 g 組的 xs
template <int MT, int NT, int NS, int HS, int XP, int XB, int SXS>
__device__ __forceinline__ void q8step(const uint8_t *X, const float *Sx, int xo, const uint32_t *(&rw)[MT][2], int lane, int tb, float (&acc)[MT][NT][4]) {
    const int tq = lane & 3;
#pragma unroll
    for (int g2 = 0; g2 < 2 * HS; g2++) {
        uint32_t bf[NS][NT][4];
#pragma unroll
        for (int sl = 0; sl < NS; sl++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++) ldsm4(bf[sl][nt], X + sl * XB + (tb + nt * 8 + (lane & 7)) * XP + g2 * 64 + (lane >> 3) * 16);
        float s0[NT], s1[NT];
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int t0 = tb + nt * 8 + tq * 2;
            s0[nt] = Sx[t0 * SXS + xo + g2], s1[nt] = Sx[(t0 + 1) * SXS + xo + g2];
        }
#pragma unroll
        for (int kk = 0; kk < 2; kk++) {
            uint32_t af[MT][4];
            float dA[MT], dB[MT];
#pragma unroll
            for (int mt = 0; mt < MT; mt++) q8frag(rw[mt][0], rw[mt][1], g2, kk, tq, af[mt], dA[mt], dB[mt]);
            int ia[MT][NT][4], ib[MT][NT][4];
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int i = 0; i < 4; i++) ia[mt][nt][i] = ib[mt][nt][i] = 0;
#pragma unroll
            for (int sl = 0; sl < NS; sl++) {
                if (sl == 1) {
#pragma unroll
                    for (int mt = 0; mt < MT; mt++)
#pragma unroll
                        for (int nt = 0; nt < NT; nt++)
#pragma unroll
                            for (int i = 0; i < 4; i++) ia[mt][nt][i] *= 254;
                }
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int mt = 0; mt < MT; mt++)
                        mma_s8(sl == 2 ? ib[mt][nt] : ia[mt][nt], af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[sl][nt][2 * kk], bf[sl][nt][2 * kk + 1]);
            }
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    acc[mt][nt][0] = fmaf(gsum<NS>(ia[mt][nt][0], ib[mt][nt][0]), dA[mt] * s0[nt], acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(gsum<NS>(ia[mt][nt][1], ib[mt][nt][1]), dA[mt] * s1[nt], acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(gsum<NS>(ia[mt][nt][2], ib[mt][nt][2]), dB[mt] * s0[nt], acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(gsum<NS>(ia[mt][nt][3], ib[mt][nt][3]), dB[mt] * s1[nt], acc[mt][nt][3]);
                }
        }
    }
}

// 輸出（S = 1 直接寫；S > 1 部分和寫工作區、最後到的 block 依份的順序加總）：同 k_gemm
template <int MT, int NT, bool P2> __device__ __forceinline__ void q8out(const GArgs &a, float (&acc)[MT][NT][4], int m0, int n0, int rb, int tb, int z) {
    const int tid = threadIdx.x, lane = tid & 31, gq = lane >> 2, tq = lane & 3;
    auto store = [&](int mt, int nt, int i, float v) {
        const int n = n0 + rb + mt * 16 + gq + (i >> 1) * 8, t = m0 + tb + nt * 8 + tq * 2 + (i & 1);
        if (n < a.N && t < a.M) {
            if (a.scale) v *= a.scale[t];
            float *yp = yat<P2>(a, t, n);
            *yp = (a.flags & KQ_ACC) ? *yp + v : v;
        }
    };
    if (a.S == 1) {
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) store(mt, nt, i, acc[mt][nt][i]);
    } else {
        const int tile = blockIdx.y * gridDim.x + blockIdx.x;
        constexpr int PER = MT * NT * 4 * GT;
        float *pt = a.part + (size_t)tile * a.S * PER;
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NT; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) __stcg(pt + (size_t)z * PER + ((mt * NT + nt) * 4 + i) * GT + tid, acc[mt][nt][i]);
        __threadfence();
        __syncthreads();
        __shared__ int last;
        if (tid == 0) last = atomicAdd(a.cnt + tile, 1) == a.S - 1;
        __syncthreads();
        if (last) {
            __threadfence();
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NT; nt++)
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const int idx = ((mt * NT + nt) * 4 + i) * GT + tid;
                        float v = __ldcg(pt + idx);
                        for (int s = 1; s < a.S; s++) v += __ldcg(pt + (size_t)s * PER + idx);
                        store(mt, nt, i, v);
                    }
            if (tid == 0) a.cnt[tile] = 0;
        }
    }
}

// 權重列段 [ja, jb) 步 prefetch 進 L2（同 k_gemm）
template <bool P2, int SBY> __device__ __forceinline__ void q8pf(const GArgs &a, int n0, int BN, int ja, int jb, int j1) {
    jb = min(jb, j1);
    if (ja >= jb) return;
    const size_t b0 = (size_t)ja * SBY, b1 = (size_t)jb * SBY;
    const int nl = (int)((b1 - b0) >> 7) + 2;
    for (int i = threadIdx.x; i < BN * nl; i += GT) {
        const int r = i / nl, l = i - r * nl;
        const int row = min(n0 + r, a.N - 1);
        const uintptr_t w0 = (uintptr_t)wrow<P2>(a, row), g = ((w0 + b0) & ~(uintptr_t)127) + 128 * (size_t)l;
        if (g < w0 + b1 && g < (uintptr_t)wend<P2>(a, row)) asm volatile("prefetch.global.L2 [%0];" ::"l"(g));
    }
}

// ---- k_q8gemm：k_gemm 的 Q8_0 版（同 tile、同 cp.async 管線）。每列每步搬 8·HS + 1 個 16 B chunk：交錯時涵蓋 16 B 對齊往下取的
// 起點 + 136·HS B（HS = 2 剛好 17 個 chunk）
template <int MT, int NT, int NS, int HS, int NST, bool P2> __global__ void __launch_bounds__(GT, 1) k_q8gemm(const __grid_constant__ GArgs a) {
    using L = GL<MT, NT, NS, HS, NST>;
    constexpr int BN = L::BN, BM = L::BM, WP = L::WP, XP = L::XP, WCH = 8 * HS + 1;
    constexpr int SBY = 136 * HS; // 一步在一列裡的位元組
    extern __shared__ __align__(128) uint8_t sm[];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2;
    const int wr = warp >> 1, wc = warp & 1;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN, z = blockIdx.z;
    const int nh = a.K / (128 * HS);
    const int j0 = z * a.hps, j1 = min(nh, j0 + a.hps);

    auto issue_w = [&](int j, uint8_t *st) {
        for (int i = tid; i < BN * WCH; i += GT) {
            const int r = i / WCH, c = i - r * WCH;
            const int row = min(n0 + r, a.N - 1);
            const uintptr_t g = (uintptr_t)wrow<P2>(a, row) + (size_t)j * SBY;
            const uintptr_t src = (g & ~(uintptr_t)15) + 16 * c;
            const long left = (long)((uintptr_t)wend<P2>(a, row) - src);
            const int n = left >= 16 ? 16 : left > 0 ? (int)left : 0;
            cpa16(st + r * WP + c * 16, n ? (const void *)src : (const void *)a.W, n);
        }
    };
    auto issue_x = [&](int j, uint8_t *st) {
        uint8_t *X = st + L::W_B;
#pragma unroll
        for (int sl = 0; sl < NS; sl++) {
            const int8_t *q = sl == 2 ? a.q3 : sl ? a.q2 : a.q1;
            for (int i = tid; i < BM * 8 * HS; i += GT) {
                const int t = i / (8 * HS), c = i - t * 8 * HS;
                const bool ok = m0 + t < a.M;
                cpa16(X + sl * L::X_B + t * XP + c * 16, ok ? (const void *)(q + (size_t)(m0 + t) * a.K + j * 128 * HS + c * 16) : (const void *)q,
                      ok ? 16 : 0);
            }
        }
        float *Sx = (float *)(X + NS * L::X_B);
        for (int t = tid; t < BM; t += GT) {
            const bool ok = m0 + t < a.M;
            const void *src = ok ? (const void *)(a.xs + (size_t)(m0 + t) * (a.K >> 6) + j * 2 * HS) : (const void *)a.xs;
            if (HS == 2) cpa16(Sx + t * 4, src, ok ? 16 : 0);
            else cpa8(Sx + t * 2, src, ok ? 8 : 0);
        }
    };
    const int pf = blockIdx.x == 0 ? a.pf : 0;
    if (pf) q8pf<P2, SBY>(a, n0, BN, j0, j0 + 2 * pf, j1);

    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
    const int rb = wr * 16 * MT, tb = wc * 8 * NT;

    const bool pdl = a.flags & KQ_PDL;
    if (j0 < j1) issue_w(j0, sm);
    if (pdl) pdl_wait_go(a.flags);
    if (j0 < j1) issue_x(j0, sm);
    cpa_commit();
#pragma unroll
    for (int q = 1; q < NST - 1; q++) {
        if (j0 + q < j1) {
            issue_w(j0 + q, sm + q * L::STAGE);
            issue_x(j0 + q, sm + q * L::STAGE);
        }
        cpa_commit();
    }
    for (int j = j0; j < j1; j++) {
        uint8_t *st = sm + ((j - j0) % NST) * L::STAGE;
        if (pf && j > j0 && (j - j0) % pf == 0) q8pf<P2, SBY>(a, n0, BN, j + pf, j + 2 * pf, j1);
        const int jn = j + NST - 1;
        if (jn < j1) {
            uint8_t *nx = sm + ((jn - j0) % NST) * L::STAGE;
            issue_w(jn, nx);
            issue_x(jn, nx);
        }
        cpa_commit();
        cpa_wait<NST - 1>();
        __syncthreads();
        const int o = (int)(((size_t)j * SBY) & 15); // 列都 16 B 對齊：每列相同
        const uint32_t *rw[MT][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int hf = 0; hf < 2; hf++) rw[mt][hf] = (const uint32_t *)(st + (rb + mt * 16 + gq + hf * 8) * WP + o);
        const uint8_t *X = st + L::W_B;
        q8step<MT, NT, NS, HS, XP, L::X_B, 2 * HS>(X, (const float *)(X + NS * L::X_B), 0, rw, lane, tb, acc);
        __syncthreads();
    }
    q8out<MT, NT, P2>(a, acc, m0, n0, rb, tb, z);
    if (pdl) pdl_trigger();
}

// ---- k_q8gemt：k_q8gemm 的 TMA 版。權重每步一個 2D TMA（BN 列 × WP 位元組的視窗，起點 16 B 對齊往下取；超出列尾的部分 TMA 填 0）
template <int MT, int NT, int NS, int HS, int NST> struct TL8 {
    using G = GL<MT, NT, NS, HS, NST>;
    static constexpr int BN = G::BN, BM = G::BM, WP = G::WP, XP = G::XP;
    static constexpr int W_B = G::W_B, X_B = G::X_B, S_B = BM * 16;
    static constexpr int STAGE = W_B + NS * X_B + S_B;
    static constexpr int SMEM = NST * STAGE + 128;
    static_assert(W_B % 128 == 0 && X_B % 128 == 0 && S_B % 128 == 0, "TMA 目的地 128 B 對齊");
};
template <int MT, int NT, int NS, int HS, int NST, bool P2> __global__ void __launch_bounds__(GT, 1) k_q8gemt(const __grid_constant__ T8Args ta) {
    using L = TL8<MT, NT, NS, HS, NST>;
    const GArgs &a = ta.a;
    constexpr int BN = L::BN, BM = L::BM, WP = L::WP;
    constexpr int SBY = 136 * HS;
    extern __shared__ __align__(128) uint8_t smr[];
    uint8_t *sm = (uint8_t *)(((uintptr_t)smr + 127) & ~(uintptr_t)127);
    __shared__ __align__(8) uint64_t bar[NST];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, gq = lane >> 2;
    const int wr = warp >> 1, wc = warp & 1;
    const int m0 = blockIdx.x * BM, n0 = blockIdx.y * BN, z = blockIdx.z;
    const int nh = a.K / (128 * HS);
    const int j0 = z * a.hps, j1 = min(nh, j0 + a.hps);
    const bool second = P2 && n0 >= a.N1;
    const CUtensorMap *twm = second ? &ta.tw2 : &ta.tw;
    const int wrw = second ? n0 - a.N1 : n0;
    if (tid == 0) {
        for (int q = 0; q < NST; q++) mb_init(bar + q);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    auto issue_w = [&](int j, int q) {
        mb_expect(bar + q, L::STAGE);
        uint8_t *st = sm + q * L::STAGE;
        tma2(st, twm, (int)((((size_t)j * SBY) & ~(size_t)15) >> 1), wrw, bar + q);
    };
    auto issue_x = [&](int j, int q) {
        uint8_t *X = sm + q * L::STAGE + L::W_B;
#pragma unroll
        for (int sl = 0; sl < NS; sl++) tma2(X + sl * L::X_B, &ta.tq[sl], j * 64 * HS, m0, bar + q);
        tma2(X + NS * L::X_B, &ta.tx, (j >> (2 - HS)) * 4, m0, bar + q);
    };
    const int pf = blockIdx.x == 0 ? a.pf : 0;
    if (pf) q8pf<P2, SBY>(a, n0, BN, j0, j0 + 2 * pf, j1);

    float acc[MT][NT][4];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int nt = 0; nt < NT; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
    const int rb = wr * 16 * MT, tb = wc * 8 * NT;

    const bool pdl = a.flags & KQ_PDL;
    if (tid == 0 && j0 < j1) issue_w(j0, 0);
    if (pdl) pdl_wait_go(a.flags);
    if (tid == 0) {
        if (j0 < j1) issue_x(j0, 0);
#pragma unroll
        for (int q = 1; q < NST - 1; q++)
            if (j0 + q < j1) issue_w(j0 + q, q), issue_x(j0 + q, q);
    }
    for (int j = j0; j < j1; j++) {
        const int q = (j - j0) % NST;
        uint8_t *st = sm + q * L::STAGE;
        if (pf && j > j0 && (j - j0) % pf == 0) q8pf<P2, SBY>(a, n0, BN, j + pf, j + 2 * pf, j1);
        const int jn = j + NST - 1;
        if (tid == 0 && jn < j1) {
            asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
            const int qn = (jn - j0) % NST;
            issue_w(jn, qn), issue_x(jn, qn);
        }
        mb_wait(bar + q, ((j - j0) / NST) & 1);
        // 資料從 16 B 對齊往下取的視窗裡第 o 個位元組起
        const int o = (int)(((size_t)j * SBY) & 15);
        const uint32_t *rw[MT][2];
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int hf = 0; hf < 2; hf++) rw[mt][hf] = (const uint32_t *)(st + (rb + mt * 16 + gq + hf * 8) * WP + o);
        const uint8_t *X = st + L::W_B;
        q8step<MT, NT, NS, HS, L::XP, L::X_B, 4>(X, (const float *)(X + NS * L::X_B), HS == 2 ? 0 : (j & 1) * 2, rw, lane, tb, acc);
        __syncthreads();
    }
    q8out<MT, NT, P2>(a, acc, m0, n0, rb, tb, z);
    if (pdl) pdl_trigger();
}

// ---- k_q8d4：M ≤ 8 的 dp4a（結構同 k_d4）。一個 64 值組的 4 個 lane：c / 2 = 第幾個區塊、c % 2 = 區塊的前後 16 個值；
// 兩個 lane 的整數和相加得到一個區塊的 (ia, ib)，每個區塊一筆 (gsum, d·xs) 放 shared，鏈 lane 依區塊順序 fmaf
template <int NB, int R, bool P2> __global__ void __launch_bounds__(GT) k_q8d4(const __grid_constant__ D4Args a) {
    extern __shared__ __align__(128) uint8_t dsm[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nsb = a.K / 256, ng = a.K / 64, wk = a.wk, wr = warp / wk, wkk = warp - wr * wk;
    const int rows_blk = (8 / wk) * R, NGB = a.segb * 8, bstride = R * a.slot;
    const size_t wsz = (size_t)2 * bstride + (size_t)R * NB * NGB * 8;
    uint8_t *buf = dsm + (size_t)warp * wsz;
    float2 *cb = (float2 *)(buf + 2 * bstride);
    float *red = (float *)(dsm + 8 * wsz);
    const int bid = blockIdx.x, gdim = gridDim.x, ntasks = (a.N + rows_blk - 1) / rows_blk;
    const int ntb = bid < ntasks ? (ntasks - bid + gdim - 1) / gdim : 0;
    auto plen = [&](int p) { return min(a.spb, nsb - p * a.spb); };
    auto nseg = [&](int p) { return (plen(p) + a.segb - 1) / a.segb; };
    int per_task = 0;
    for (int p = wkk; p < a.S; p += wk) per_task += nseg(p);
    const int nit = ntb * per_task;
    struct It {
        int j, p, s;
    };
    auto adv = [&](It I) {
        if (++I.s == nseg(I.p)) {
            I.s = 0;
            I.p += wk;
            if (I.p >= a.S) I.p = wkk, I.j++;
        }
        return I;
    };
    auto row0 = [&](const It &I) { return (bid + I.j * gdim) * rows_blk + wr * R; };
    auto kb = [&](const It &I) { return I.p * a.spb + I.s * a.segb; };
    auto nbs = [&](const It &I) { return min(a.segb, I.p * a.spb + plen(I.p) - kb(I)); };
    auto src = [&](const It &I, int r) { return wrow<P2>(a, min(row0(I) + r, a.N - 1)) + (size_t)kb(I) * SB8; };
    auto issue = [&](const It &I, int it) {
        uint8_t *dst = buf + (it & 1) * bstride;
#pragma unroll 1
        for (int r = 0; r < R; r++) {
            const uint8_t *s = src(I, r); // 16 B 對齊（列 16 B 對齊、一組 256 值 272 / 256 B）
            const int nch = nbs(I) * 17;
            uint8_t *d = dst + r * a.slot + ((uintptr_t)s & 127);
            for (int ci = lane; ci < nch; ci += 32) cpa16f(d + 16 * ci, s + 16 * ci);
        }
        cpa_commit();
    };
    const int gi = lane >> 2, c = lane & 3, bi = c >> 1;
    const bool b0 = c & 1;
    const int cr = lane / NB, ct = lane - cr * NB;
    float acc = 0.f;
    const bool pdl = a.flags & KQ_PDL;
    It cur = {0, wkk, 0};
    if (nit) issue(cur, 0);
    if (pdl) pdl_wait_go(a.flags);
#pragma unroll 1
    for (int it = 0; it < nit; it++) {
        const It nxt = adv(cur);
        if (it + 1 < nit) {
            issue(nxt, it + 1);
            cpa_wait<1>();
        } else cpa_wait<0>();
        __syncwarp();
        const uint8_t *bp = buf + (it & 1) * bstride;
        const int k0 = kb(cur), ngs = 4 * nbs(cur);
        const uint8_t *base[R];
#pragma unroll
        for (int r = 0; r < R; r++) base[r] = bp + r * a.slot + ((uintptr_t)src(cur, r) & 127);
#pragma unroll 2
        for (int q = 0; q < ngs; q += 8) {
            const int gs = q + gi;
            const bool ok = gs < ngs;
            const int gsr = ok ? gs : 0, G = k0 * 4 + gsr;
            uint32_t w[R][4];
            float dq[R];
#pragma unroll
            for (int r = 0; r < R; r++) {
                const uint8_t *blk = base[r] + (gsr >> 2) * SB8 + (gsr & 3) * 68 + 34 * bi;
                dq[r] = __half2float(*(const __half *)blk);
                const uint8_t *p = blk + 2 + 16 * (c & 1);
                const uint32_t *wa = (const uint32_t *)((uintptr_t)p & ~(uintptr_t)3);
                const int sh = ((uintptr_t)p & 2) ? 16 : 0;
                const uint32_t w0 = wa[0], w1 = wa[1], w2 = wa[2], w3 = wa[3], w4 = wa[4];
                w[r][0] = ok ? __funnelshift_r(w0, w1, sh) : 0u;
                w[r][1] = ok ? __funnelshift_r(w1, w2, sh) : 0u;
                w[r][2] = ok ? __funnelshift_r(w2, w3, sh) : 0u;
                w[r][3] = ok ? __funnelshift_r(w3, w4, sh) : 0u;
            }
            int v[R][NB][2];
#pragma unroll
            for (int t = 0; t < NB; t++) {
                if (t < a.M) {
                    const size_t o = (size_t)t * a.K + (size_t)G * 64 + 16 * c;
                    const uint4 x1 = __ldg((const uint4 *)(a.q1 + o)), x2 = __ldg((const uint4 *)(a.q2 + o));
                    const uint4 x3 = NS == 3 ? __ldg((const uint4 *)(a.q3 + o)) : make_uint4(0, 0, 0, 0);
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        int s1 = __dp4a((int)w[r][0], (int)x1.x, 0), s2 = __dp4a((int)w[r][0], (int)x2.x, 0);
                        s1 = __dp4a((int)w[r][1], (int)x1.y, s1), s2 = __dp4a((int)w[r][1], (int)x2.y, s2);
                        s1 = __dp4a((int)w[r][2], (int)x1.z, s1), s2 = __dp4a((int)w[r][2], (int)x2.z, s2);
                        s1 = __dp4a((int)w[r][3], (int)x1.w, s1), s2 = __dp4a((int)w[r][3], (int)x2.w, s2);
                        int s3 = 0;
                        if (NS == 3) {
                            s3 = __dp4a((int)w[r][0], (int)x3.x, 0), s3 = __dp4a((int)w[r][1], (int)x3.y, s3);
                            s3 = __dp4a((int)w[r][2], (int)x3.z, s3), s3 = __dp4a((int)w[r][3], (int)x3.w, s3);
                        }
                        v[r][t][0] = s1 * 254 + s2;
                        v[r][t][1] = s3;
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < R; r++) v[r][t][0] = v[r][t][1] = 0;
                }
            }
            auto put = [&](int r, int t, int ia, int ib) {
                if (ok && t < a.M) cb[(r * NB + t) * NGB + 2 * gs + bi] = make_float2(gsum<NS>(ia, ib), dq[r] * __ldg(a.xs + (size_t)t * ng + G));
            };
            if constexpr (NB >= 2) {
#pragma unroll
                for (int r = 0; r < R; r++)
#pragma unroll
                    for (int i = 0; i < NB / 2; i++) {
                        int u[2];
#pragma unroll
                        for (int k = 0; k < 2; k++) {
                            const int x0 = v[r][2 * i][k], x1 = v[r][2 * i + 1][k];
                            u[k] = (b0 ? x1 : x0) + __shfl_xor_sync(0xffffffffu, b0 ? x0 : x1, 1); // token 2i + b0
                        }
                        put(r, 2 * i + b0, u[0], u[1]);
                    }
            } else {
#pragma unroll
                for (int r = 0; r < R; r++) {
#pragma unroll
                    for (int k = 0; k < 2; k++) v[r][0][k] += __shfl_xor_sync(0xffffffffu, v[r][0][k], 1);
                    if (!b0) put(r, 0, v[r][0][0], v[r][0][1]);
                }
            }
        }
        __syncwarp();
        if (cr < R && ct < a.M) {
            const float2 *cp = cb + (cr * NB + ct) * NGB;
            const int nb8 = 2 * ngs;
#pragma unroll 4
            for (int g = 0; g < nb8; g++) {
                const float2 e = cp[g];
                acc = fmaf(e.x, e.y, acc);
            }
            if (cur.s == nseg(cur.p) - 1) {
                const int row = row0(cur) + cr;
                if (a.S == 1) {
                    if (row < a.N) {
                        float val = acc;
                        if (a.scale) val *= a.scale[ct];
                        float *yp = yat<P2>(a, ct, row);
                        *yp = (a.flags & KQ_ACC) ? *yp + val : val;
                    }
                } else {
                    red[(((size_t)cur.j * a.S + cur.p) * rows_blk + wr * R + cr) * NB + ct] = acc;
                }
                acc = 0.f;
            }
        }
        __syncwarp();
        cur = nxt;
    }
    if (a.S > 1) {
        __syncthreads();
        for (int i = tid; i < ntb * rows_blk * NB; i += GT) {
            const int j = i / (rows_blk * NB), rem = i - j * rows_blk * NB, rl = rem / NB, t = rem - rl * NB;
            const int row = (bid + j * gdim) * rows_blk + rl;
            if (t >= a.M || row >= a.N) continue;
            const float *rp = red + (size_t)j * a.S * rows_blk * NB + rem;
            float val = rp[0];
            for (int s = 1; s < a.S; s++) val += rp[(size_t)s * rows_blk * NB];
            if (a.scale) val *= a.scale[t];
            float *yp = yat<P2>(a, t, row);
            *yp = (a.flags & KQ_ACC) ? *yp + val : val;
        }
    }
    if (pdl) pdl_trigger();
}
// ---------------------------------------------------------------- host
int sm_count() {
    static int n = 0;
    if (!n) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) n = 48;
    }
    return n;
}
// 量化好的 activation（kq_qx）的排列：xs、q1、q2、q3，每段起點 256 B 對齊，只跟 (K, cap) 有關
struct QL {
    size_t xs, q1, q2, q3, total;
};
QL qlay(int K, int cap) {
    auto up = [](size_t v) { return (v + 255) / 256 * 256; };
    QL l;
    l.xs = 0;
    l.q1 = up((size_t)cap * (K / 64) * 4);
    l.q2 = l.q1 + up((size_t)cap * K);
    l.q3 = l.q2 + up((size_t)cap * K);
    l.total = l.q3 + (NS == 3 ? up((size_t)cap * K) : 0);
    return l;
}
kq_qx qview(const void *buf, int K, int cap) {
    const QL l = qlay(K, cap);
    const uint8_t *b = (const uint8_t *)buf;
    kq_qx v;
    v.q[0] = (const int8_t *)(b + l.q1);
    v.q[1] = (const int8_t *)(b + l.q2);
    v.q[2] = NS == 3 ? (const int8_t *)(b + l.q3) : nullptr;
    v.xs = (const float *)(b + l.xs);
    v.K = K;
    return v;
}

struct Plan {
    int MT, NT, HS, NST, tm, tn, S, spb, hps, pf;
    bool ok;
    size_t off_q, off_part, total;
};

// 工作區：開頭固定 CNT_MAX 個 tile 計數（位置跟形狀無關，同一個 ws 換形狀用也不會讀到別的資料）→ kq_gemm 的 x 量化（cap = M；
// 只跟 M、K 有關）→ 部分和
constexpr int CNT_MAX = 16384;
// K 切幾份 S(N, K)：一份（每個 64 列的列組一個 block）填不滿半個 GPU 時切成約 SM 數 / 列組數 份，每份 spb 個 superblock。
// 只看 (N, K)，跟 M、tile 無關，所以每列的加總順序固定。GB10：N < 1536 的才切（k / v、idx：S = 4；shared gate + up 一次 launch [1024, 2048]：S = 3）。
// NT（M ≤ 192 時 token tile = 16·NT；0 = 下面「更多列」的 tile）見 sel
Plan plan_t(int N, int K, int M, int NT) {
    Plan p = {};
    // decode（M ≤ 192，讀權重為主）：64 列 × 16·NT 個 token（NT = 4、5 時一步半個 superblock：64 × 64 一步一個放不下；
    // NT 5 = 80 個 token，兩個 buffer 92.9 KB，讓 M 65–72 只要一個 token tile）；
    // 更多列（或 NT = 0）：128 × 32（兩片時 128 × 64）、一步半個
    if (M <= 192 && NT) p.MT = 1, p.NT = NT, p.HS = NT >= 4 ? 1 : 2;
    else p.MT = 2, p.NT = NS == 3 ? 2 : 4, p.HS = 1;
    p.NST = p.MT == 1 && p.HS == 2 && p.NT == 1 ? 3 : 2; // 16 個 token：三個 buffer（GB10 [8192, 2048] M = 16：94 → 86 µs）
    const int BN = 64 * p.MT, BM = 16 * p.NT;
    p.tm = (M + BM - 1) / BM;
    p.tn = (N + BN - 1) / BN;
    const int nsb = K / 256, t1 = (N + 63) / 64;
    int S = 1;
    if (t1 * 2 < sm_count()) S = std::min((sm_count() + t1 - 1) / t1, nsb);
    p.spb = (nsb + S - 1) / S;
    p.S = (nsb + p.spb - 1) / p.spb;
    p.hps = p.spb * (p.HS == 2 ? 1 : 2); // k_gemm 每份的步數（一步 HS 個半 superblock）
    p.ok = p.S == 1 || (size_t)p.tm * p.tn <= CNT_MAX;
    p.off_q = (size_t)CNT_MAX * 4;
    p.off_part = p.off_q + qlay(K, M).total;
    p.total = p.off_part + (p.S > 1 ? (size_t)p.tm * p.tn * p.S * p.MT * p.NT * 4 * GT * 4 : 0);
    // 權重列段 prefetch（見 k_gemm 的 prefetch）：一步只讀每列 288 / 160 B，DRAM 讀不順；一次 prefetch 2 步。
    // GB10：lm_head M = 16 164 → 206 GB/s、M = 128 3.48 → 2.90 ms、M = 512 56 → 68 TFLOPS。decode 有三個 token tile（M 129…192）時反而慢，不做
    p.pf = p.HS == 2 && p.tm > 2 ? 0 : 2;
    return p;
}
// 依 (形狀, M) 選 kernel 與 k_gemm 的 NT（只差速度，輸出逐位元相同）。GB10 實測：每個形狀、M = 1…8、9、12、16、20、24、32、40、48、56、
// 64、72，權重多份輪流讀（DRAM）、CUDA Graph 連續 launch、不含量化，兩輪交錯取平均（數字見 commit 訊息）。
//   dp：M ≤ dp 時用 k_d4（dp4a；M 再大時每列的 CUDA core 工作超過讀權重的時間，k_gemm 較快）
//   nt：M 在 9–16、17–32、33–48、49–64、65–72 時 k_gemm 的 NT（M ≤ 8 一律 1；M > 72 用 4；w = 128 列 × 32 個 token 的 tile；
//       5 = 64 列 × 80 個 token，M 65–72 一個 token tile、權重只讀一次）。
//       tile 數 × 列組數 × S 個 block 對 SM 數的波數讓最快的 NT 隨形狀不同（例：M = 64 時 z [4096, 2048] 是 2，qkv [8192, 2048] 是 4，
//       k / v [512, 2048] 是 1）。M 65–72 另外逐一量過（65、66 … 72，NT 1 / 2 / 4、w，兩輪）：token tile 最多 64 個，所以 M > 64
//       至少兩個 tile；lm_head 用 w（比 2 快 3–7%），其他形狀都是 2 最快（qkv 的 w 與 2 逐 M 互有勝負，8 個 M 合計只差 0.1%）。
//       加 NT 5 後重量（M = 65、66、68、70、72，k_gemm / k_gemt 都量，四輪，µs）：lm_head 3386–3497（w + TMA）→ 2743–2797（5 + TMA，
//       −20%；5 不用 TMA 2927–2974）、qkv 112–119 → 107–109（−5…−9%）、PLE 143–150 → 141–143、shared gate + up 24.9 → 24.4–24.6
//       改 5；out、z、k / v、idx、shared down 用 5 比 2 慢 4–32%，不變
//   B 片段改用 ldmatrix 之後重量（M = 2…72，兩輪）：qkv 在 M = 2…4 時 k_gemm 比 k_d4 快 1–2%（dp 4 → 1），z 在 M 17–32 時 w 比 1
//   快 3–4%；其他的最快的差不到 2%，不變
struct Sel {
    int N, K, dp;
    char nt[6];
};
constexpr Sel SEL[] = {
    {8192, 2048, 1, "12145"},   // qkv、q
    {4096, 2048, 5, "1w122"},   // z
    {2048, 4096, 3, "12142"},   // out、o
    {512, 2048, 4, "12112"},    // k、v
    {1024, 2048, 2, "12125"},   // shared gate + up（kq_gemm_qx_multi 一次 launch）
    {10240, 2048, 3, "12125"},  // PLE key + value（同上）
    {640, 2048, 4, "12122"},    // idx
    {2048, 512, 2, "12142"},    // shared down
    {248320, 2048, 0, "22445"}, // lm_head
};
// 其他形狀：上面各形狀依每步次數加權的總和最快的（M 56 / 64 時 NT 2 與 4 只差 1%）；N 大（lm_head 類）時 dp4a 慢
const Sel &sel(int N, int K) {
    static const Sel def = {0, 0, 4, "12122"}, big = {0, 0, 0, "12122"};
    for (const Sel &s : SEL)
        if (s.N == N && s.K == K) return s;
    return N >= 65536 ? big : def;
}
int nt_for(int N, int K, int M) {
    if (M <= 8) return 1;
    if (M > 72) return 4;
    const char c = sel(N, K).nt[M <= 16 ? 0 : M <= 32 ? 1 : M <= 48 ? 2 : M <= 64 ? 3 : 4];
    return c == 'w' ? 0 : c - '0';
}
Plan plan(int N, int K, int M) { return plan_t(N, K, M, nt_for(N, K, M)); }

int launch_ex(const void *kern, void **args, dim3 grid, size_t smem, cudaStream_t s, bool pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(GT);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    if (pdl) {
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at;
        cfg.numAttrs = 1;
    }
    if (cudaLaunchKernelExC(&cfg, kern, args) != cudaSuccess) {
        (void)cudaGetLastError();
        return KQ_ECUDA;
    }
    return KQ_OK;
}

template <int MT, int NT, int HS, int NST, bool P2> int go_gemm(cudaStream_t s, const Plan &p, GArgs &a) {
    using L = GL<MT, NT, NS, HS, NST>;
    auto kern = k_gemm<MT, NT, NS, HS, NST, P2>;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        attr = true;
    }
    void *args[] = {&a};
    return launch_ex((const void *)kern, args, dim3(p.tm, p.tn, p.S), L::SMEM, s, a.flags & KQ_PDL);
}

// ---- k_gemt 的 tensor map（cuTensorMapEncodeTiled 經 cudaGetDriverEntryPointByVersion 取得，不直接連 libcuda）
using EncFn = CUresult (*)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
                           const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncFn enc_fn() {
    static EncFn f = nullptr;
    static bool tried = false;
    if (!tried) {
        tried = true;
        void *p = nullptr;
        cudaDriverEntryPointQueryResult q;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess &&
            q == cudaDriverEntryPointSuccess)
            f = (EncFn)p;
    }
    return f;
}
// 2D：dim0（連續）d0 個元素、dim1 d1 列、列距 stride 位元組；box b0 × b1；elem 2（uint16）或 4（float）
bool tmap(CUtensorMap *m, const void *base, int elem, uint64_t d0, uint64_t d1, uint64_t stride, uint32_t b0, uint32_t b1) {
    const EncFn f = enc_fn();
    if (!f) return false;
    const cuuint64_t dim[2] = {d0, d1}, str[1] = {stride};
    const cuuint32_t box[2] = {b0, b1}, es[2] = {1, 1};
    return f(m, elem == 2 ? CU_TENSOR_MAP_DATA_TYPE_UINT16 : CU_TENSOR_MAP_DATA_TYPE_FLOAT32, 2, (void *)base, dim, str, box, es,
             CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) ==
           CUDA_SUCCESS;
}
template <int MT, int NT, int HS, int NST, bool P2> int go_gemt(cudaStream_t s, const Plan &p, const GArgs &a, bool &done) {
    using L = TL<MT, NT, NS, HS, NST>;
    done = false;
    TArgs ta;
    memset(&ta, 0, sizeof ta);
    ta.a = a;
    const int K = a.K;
    if (a.rowbytes % 16 || (P2 && a.N1 % L::BN)) return KQ_OK; // 不支援：走 k_gemm
    const int N1 = P2 ? a.N1 : a.N;
    if (!tmap(&ta.tw, a.W, 2, a.rowbytes / 2, N1, a.rowbytes, L::WP / 2, L::BN)) return KQ_OK;
    if (P2 && !tmap(&ta.tw2, a.W2, 2, a.rowbytes / 2, a.N - a.N1, a.rowbytes, L::WP / 2, L::BN)) return KQ_OK;
    const int8_t *qs[3] = {a.q1, a.q2, a.q3};
    for (int sl = 0; sl < NS; sl++)
        if (!tmap(&ta.tq[sl], qs[sl], 2, K / 2, a.M, K, L::XP / 2, L::BM)) return KQ_OK;
    if (!tmap(&ta.tx, a.xs, 4, K / 64, a.M, K / 64 * 4, 4, L::BM)) return KQ_OK;
    auto kern = k_gemt<MT, NT, NS, HS, NST, P2>;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        attr = true;
    }
    done = true;
    void *args[] = {&ta};
    return launch_ex((const void *)kern, args, dim3(p.tm, p.tn, p.S), L::SMEM, s, a.flags & KQ_PDL);
}

// tile 設定（MT、NT、HS、NST）：plan 會選到的
#define KQ_GEMM_CFGS(X) X(1, 1, 2, 3) X(1, 2, 2, 2) X(1, 4, 1, 2) X(1, 5, 1, 2) X(2, (NS == 3 ? 2 : 4), 1, 2)
int run_gemm(cudaStream_t s, const Plan &p, GArgs &a) {
    // k_gemt 只用在實測兩輪都快的範圍：M > 32、N ≥ 1024，N ≥ 65536（lm_head）只在 MT 2 或 NT 5。GB10（µs / 次，graph 重播、PDL，
    // 權重輪流 24 份，k_gemm → k_gemt 兩輪平均）：M 64 qkv 102.9 → 99.8、z 60.1 → 54.2、out 63.6 → 58.0、shgu 23.7 → 21.2、PLE 137.9 → 121.0；
    // M 72 lm_head（MT 2）3665 → 3455、（NT 5）2974 → 2794。M ≤ 32、N 512 / 640（k/v、idx）、lm_head MT 1 NT ≤ 4 時 k_gemt 慢 1–8%，用 k_gemm
    if (a.M > 32 && a.N >= 1024 && (a.N < 65536 || p.MT == 2 || p.NT == 5)) {
        bool done = false;
        int rc = KQ_OK;
#define X(a_, b_, c_, d_)                                                                                                              \
    if (p.MT == a_ && p.NT == b_ && p.HS == c_ && p.NST == d_)                                                                    \
        rc = a.N1 < a.N ? go_gemt<a_, b_, c_, d_, true>(s, p, a, done) : go_gemt<a_, b_, c_, d_, false>(s, p, a, done);
        KQ_GEMM_CFGS(X)
#undef X
        if (done || rc) return rc;
    }
#define X(a_, b_, c_, d_)                                                                                                              \
    if (p.MT == a_ && p.NT == b_ && p.HS == c_ && p.NST == d_)                                                                    \
        return a.N1 < a.N ? go_gemm<a_, b_, c_, d_, true>(s, p, a) : go_gemm<a_, b_, c_, d_, false>(s, p, a);
    KQ_GEMM_CFGS(X)
#undef X
    return KQ_ESHAPE;
}

int run_qact(cudaStream_t s, const float *x, int ldx, int K, int M, uint8_t *buf, int cap, bool pdl) {
    const QL l = qlay(K, cap);
    long nw = (long)M * (K / 128);
    int8_t *q1 = (int8_t *)(buf + l.q1), *q2 = (int8_t *)(buf + l.q2), *q3 = NS == 3 ? (int8_t *)(buf + l.q3) : nullptr;
    float *xs = (float *)(buf + l.xs);
    unsigned upd = pdl ? pdl_e(KQ_PDL, PDLE_QACT) : 0u;
    void *args[] = {(void *)&x, &ldx, &K, &nw, &q1, &q2, &q3, &xs, &upd};
    return launch_ex((const void *)k_qact, args, dim3((unsigned)((nw + 7) / 8)), 0, s, pdl);
}

bool al16(const void *p) { return ((uintptr_t)p & 15) == 0; }

int check(int type, int N, int K, int M, int ldy, const void *W) {
    if (type != KQ_S8_K && type != KQ_Q8_0) return KQ_ETYPE;
    if (N <= 0 || M <= 0 || K <= 0 || K % 256 || ldy < N) return KQ_ESHAPE;
    if (!al16(W)) return KQ_EALIGN;
    return KQ_OK;
}

// 一個或兩個矩陣（同一個 K）：第二個接在第一個的列後面
struct Mat {
    const void *W;
    int N;
    float *y;
    int ldy;
};
template <class A> void set_mats(A &a, const Mat *m, int n, int K, int M, const kq_qx &qx, const float *scale, unsigned flags) {
    a.rowbytes = (size_t)(K / 256) * SB;
    a.W = (const uint8_t *)m[0].W, a.Wend = a.W + a.rowbytes * m[0].N, a.y = m[0].y, a.ldy = m[0].ldy;
    const Mat &b = m[n - 1];
    a.W2 = (const uint8_t *)b.W, a.Wend2 = a.W2 + a.rowbytes * b.N, a.y2 = b.y, a.ldy2 = b.ldy;
    a.N1 = m[0].N, a.N = n == 2 ? m[0].N + b.N : m[0].N;
    a.K = K, a.M = M;
    a.q1 = qx.q[0], a.q2 = qx.q[1], a.q3 = qx.q[2];
    a.xs = qx.xs;
    a.scale = scale, a.flags = pdl_e(flags, PDLE_DENSE);
}

// k_gemm：量化好的 x 乘矩陣
int gemm_q(cudaStream_t s, const Plan &p, const kq_qx &qx, uint8_t *ws, const Mat *m, int n, int K, int M, const float *scale,
           unsigned flags) {
    GArgs a = {};
    set_mats(a, m, n, K, M, qx, scale, flags);
    a.S = p.S, a.hps = p.hps;
    a.pf = p.pf;
    a.part = (float *)(ws + p.off_part);
    a.cnt = (int *)ws;
    return run_gemm(s, p, a);
}

// k_d4：量化好的 x 乘矩陣（M ≤ 8）
// k_d4 / k_q8d4 的 shared memory carveout 開到最大（同 kq.cu 的 launch：不設時 driver 可能只給一個 block 的量，occupancy 減半），
// 在查 occupancy（決定 grid）之前設。預設關，SALMON_D4_CARVEOUT=1 開；結果與 grid 無關（每列的加總只由 N、K 決定），兩者逐位元相同
bool d4_carve() {
    static const bool v = getenv("SALMON_D4_CARVEOUT") && atoi(getenv("SALMON_D4_CARVEOUT"));
    return v;
}
constexpr size_t D4_RED = 8 * 1024; // S > 1 時部分和的 shared 上限
template <int NB, int R, bool P2> int go_d4(cudaStream_t s, D4Args &a, int tasks, size_t fixed, size_t red_task) {
    auto kern = k_d4<NB, R, P2>;
    static bool attr = false;
    static size_t okey[8];
    static int oval[8], on = 0;
    if (!attr) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        if (d4_carve()) cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        attr = true;
    }
    const size_t s0 = fixed + (red_task ? D4_RED : 0);
    int occ = 0;
    for (int i = 0; i < on && !occ; i++)
        if (okey[i] == s0) occ = oval[i];
    if (!occ) {
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, GT, s0) != cudaSuccess || occ < 1) occ = 1;
        okey[on & 7] = s0, oval[on & 7] = occ;
        if (on < 8) on++;
    }
    int grid = std::min(tasks, occ * sm_count());
    if (red_task) {
        const int per = (int)std::max<size_t>(1, D4_RED / red_task); // 每個 block 最多幾個 task（部分和放得下 D4_RED）
        grid = std::max(grid, (tasks + per - 1) / per);
    }
    const int ntb = (tasks + grid - 1) / grid;
    grid = (tasks + ntb - 1) / ntb;
    void *args[] = {&a};
    return launch_ex((const void *)kern, args, dim3(grid), fixed + red_task * ntb, s, a.flags & KQ_PDL);
}
template <int NB, bool P2> int d4_r(cudaStream_t s, D4Args &a, int R, int tasks, size_t fixed, size_t red_task) {
    if (R == 1) return go_d4<NB, 1, P2>(s, a, tasks, fixed, red_task);
    if constexpr (NB >= 2) {
        if (R == 2) return go_d4<NB, 2, P2>(s, a, tasks, fixed, red_task);
    }
    if constexpr (NB >= 4) {
        if (R == 4) return go_d4<NB, 4, P2>(s, a, tasks, fixed, red_task);
    }
    return KQ_ESHAPE;
}
template <int NB> int d4_nb(cudaStream_t s, D4Args &a, int R, int tasks, size_t fixed, size_t red_task) {
    return a.N1 < a.N ? d4_r<NB, true>(s, a, R, tasks, fixed, red_task) : d4_r<NB, false>(s, a, R, tasks, fixed, red_task);
}
int run_dp(cudaStream_t s, const Plan &p, const kq_qx &qx, const Mat *m, int n, int K, int M, const float *scale, unsigned flags) {
    D4Args a = {};
    set_mats(a, m, n, K, M, qx, scale, flags);
    const int N = a.N, nsb = K / 256;
    a.S = p.S, a.spb = p.spb;
    const int nbk = M <= 1 ? 1 : M <= 2 ? 2 : M <= 4 ? 4 : 8; // template 的 NB（多的 token 不算、不寫）
    int wk = 1;
    while (wk * 2 <= std::min(a.S, 8)) wk *= 2;
    a.wk = wk;
    // 每個 warp 幾列（同 k_mv）：NB ≥ 4 時 4 列，否則 NB 列；列組不夠填滿 SM 時減半
    int R = nbk >= 4 ? 4 : nbk;
    while (R > 1 && (N + (8 / wk) * R - 1) / ((8 / wk) * R) < sm_count()) R /= 2;
    // 一段幾個 superblock：每個 warp 每個 buffer 約 D4_SEG 位元組（偶數個，一輪 2 個），不超過一份
    const int nr = std::max(1, (D4_SEG / R - 142) / 524);
    a.segb = std::min(2 * nr, std::min(a.spb, nsb));
    a.slot = (a.segb * SB + 127 + 15 + 127) / 128 * 128;
    const int rows_blk = (8 / wk) * R, tasks = (N + rows_blk - 1) / rows_blk;
    const size_t fixed = (size_t)8 * (2 * R * a.slot + (size_t)R * nbk * a.segb * 4 * 8);
    const size_t red_task = a.S > 1 ? (size_t)a.S * rows_blk * nbk * 4 : 0;
    switch (nbk) {
    case 1: return d4_nb<1>(s, a, R, tasks, fixed, red_task);
    case 2: return d4_nb<2>(s, a, R, tasks, fixed, red_task);
    case 4: return d4_nb<4>(s, a, R, tasks, fixed, red_task);
    default: return d4_nb<8>(s, a, R, tasks, fixed, red_task);
    }
}

bool use_dp(int N, int K, int M) { return M <= sel(N, K).dp; }

int run_mm(cudaStream_t s, const Plan &p, const kq_qx &qx, uint8_t *ws, const Mat *m, int n, int N, int K, int M, const float *scale,
           unsigned flags) {
    if (use_dp(N, K, M)) return run_dp(s, p, qx, m, n, K, M, scale, flags);
    return gemm_q(s, p, qx, ws, m, n, K, M, scale, flags);
}
int run_mm(cudaStream_t s, const Plan &p, const kq_qx &qx, uint8_t *ws, const void *W, int N, int K, int M, float *y, int ldy,
           const float *scale, unsigned flags) {
    const Mat m = {W, N, y, ldy};
    return run_mm(s, p, qx, ws, &m, 1, N, K, M, scale, flags);
}

// ---------------------------------------------------------------- Q8_0 的 host
// 選 kernel 與 L2 prefetch（只差速度，輸出逐位元相同）。dp：M ≤ dp 用 k_q8d4；nt：M 9–16 / 17–32 / 33–48 / 49–64 / 65–72 的 NT
// （M ≤ 8 一律 1）；tm、pf：M ≤ 8（不走 k_q8d4 時）/ 9–16 / 17–32 / 33–48 / 49–64 / 65–72 是否用 k_q8gemt（'1'）、權重列段 prefetch 幾步
// （k_q8gemm / k_q8gemt 的 pf；0 = 不 prefetch）；seg1：M = 1 時 k_q8d4 每個 warp 每個 buffer 的目標位元組（0 = D4_SEG）。
// 數字來源：kq_bench --gemm-q8 --sweep、prefetch 與段長的交錯量測（INTERFACES.md）
struct Sel8 {
    int N, K, dp;
    char nt[6], tm[7], pf[7];
    int seg1;
};
constexpr Sel8 SEL8[] = {
    {12288, 2048, 2, "114w5", "111101", "222222", 0},  // qkv_gate（qkv + z 一個矩陣）
    {8192, 2048, 2, "12145", "111111", "222222", 0},   // q
    {2048, 4096, 2, "12112", "101111", "220000", 1280}, // ssm_out、attn o、MTP eh_proj
    {512, 2048, 3, "12112", "000011", "222000", 0},    // k、v
    {1024, 2048, 2, "12122", "001111", "220000", 0},   // shared gate + up（kq_gemm_qx_multi）
    {10240, 2048, 2, "11125", "111111", "222002", 0},  // PLE key + value（同上）
    {2048, 512, 2, "1214w", "000000", "220000", 0},    // shared down
    {248320, 2048, 0, "12445", "000111", "433443", 0}, // lm_head
};
const Sel8 &sel8(int N, int K) {
    static const Sel8 def = {0, 0, 2, "12122", "000111", "222222", 0}, big = {0, 0, 0, "12445", "000111", "433443", 0};
    for (const Sel8 &s : SEL8)
        if (s.N == N && s.K == K) return s;
    return N >= 65536 ? big : def;
}
// 測試、量測用：強制走某條路（kq_gemm_force）。0 = 自動；1 = k_q8d4；10 + nt = k_q8gemm；20 + nt = k_q8gemt（nt 0 = 128 列 × 32 個 token 的 tile）
int g_q8path = 0;

template <int MT, int NT, int HS, int NST, bool P2> int go_q8gemm(cudaStream_t s, const Plan &p, GArgs &a) {
    using L = GL<MT, NT, NS, HS, NST>;
    auto kern = k_q8gemm<MT, NT, NS, HS, NST, P2>;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        attr = true;
    }
    void *args[] = {&a};
    return launch_ex((const void *)kern, args, dim3(p.tm, p.tn, p.S), L::SMEM, s, a.flags & KQ_PDL);
}
template <int MT, int NT, int HS, int NST, bool P2> int go_q8gemt(cudaStream_t s, const Plan &p, const GArgs &a, bool &done) {
    using L = TL8<MT, NT, NS, HS, NST>;
    done = false;
    T8Args ta;
    memset(&ta, 0, sizeof ta);
    ta.a = a;
    const int K = a.K;
    if (a.rowbytes % 16 || (P2 && a.N1 % L::BN)) return KQ_OK; // 不支援：走 k_q8gemm
    const int N1 = P2 ? a.N1 : a.N;
    if (!tmap(&ta.tw, a.W, 2, a.rowbytes / 2, N1, a.rowbytes, L::WP / 2, L::BN)) return KQ_OK;
    if (P2 && !tmap(&ta.tw2, a.W2, 2, a.rowbytes / 2, a.N - a.N1, a.rowbytes, L::WP / 2, L::BN)) return KQ_OK;
    const int8_t *qs[3] = {a.q1, a.q2, a.q3};
    for (int sl = 0; sl < NS; sl++)
        if (!tmap(&ta.tq[sl], qs[sl], 2, K / 2, a.M, K, L::XP / 2, L::BM)) return KQ_OK;
    if (!tmap(&ta.tx, a.xs, 4, K / 64, a.M, K / 64 * 4, 4, L::BM)) return KQ_OK;
    auto kern = k_q8gemt<MT, NT, NS, HS, NST, P2>;
    static bool attr = false;
    if (!attr) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, L::SMEM);
        cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        attr = true;
    }
    done = true;
    void *args[] = {&ta};
    return launch_ex((const void *)kern, args, dim3(p.tm, p.tn, p.S), L::SMEM, s, a.flags & KQ_PDL);
}
int run_q8gemm(cudaStream_t s, const Plan &p, GArgs &a, bool tma) {
    const bool p2 = a.N1 < a.N;
    if (tma) {
        bool done = false;
        int rc = KQ_OK;
#define X(a_, b_, c_, d_)                                                                                                              \
    if (p.MT == a_ && p.NT == b_ && p.HS == c_ && p.NST == d_)                                                                    \
        rc = p2 ? go_q8gemt<a_, b_, c_, d_, true>(s, p, a, done) : go_q8gemt<a_, b_, c_, d_, false>(s, p, a, done);
        KQ_GEMM_CFGS(X)
#undef X
        if (done || rc) return rc;
    }
#define X(a_, b_, c_, d_)                                                                                                              \
    if (p.MT == a_ && p.NT == b_ && p.HS == c_ && p.NST == d_)                                                                    \
        return p2 ? go_q8gemm<a_, b_, c_, d_, true>(s, p, a) : go_q8gemm<a_, b_, c_, d_, false>(s, p, a);
    KQ_GEMM_CFGS(X)
#undef X
    return KQ_ESHAPE;
}

template <int NB, int R, bool P2> int go_q8d4(cudaStream_t s, D4Args &a, int tasks, size_t fixed, size_t red_task) {
    auto kern = k_q8d4<NB, R, P2>;
    static bool attr = false;
    static size_t okey[8];
    static int oval[8], on = 0;
    if (!attr) {
        cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024);
        if (d4_carve()) cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        attr = true;
    }
    const size_t s0 = fixed + (red_task ? D4_RED : 0);
    int occ = 0;
    for (int i = 0; i < on && !occ; i++)
        if (okey[i] == s0) occ = oval[i];
    if (!occ) {
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kern, GT, s0) != cudaSuccess || occ < 1) occ = 1;
        okey[on & 7] = s0, oval[on & 7] = occ;
        if (on < 8) on++;
    }
    int grid = std::min(tasks, occ * sm_count());
    if (red_task) {
        const int per = (int)std::max<size_t>(1, D4_RED / red_task);
        grid = std::max(grid, (tasks + per - 1) / per);
    }
    const int ntb = (tasks + grid - 1) / grid;
    grid = (tasks + ntb - 1) / ntb;
    void *args[] = {&a};
    return launch_ex((const void *)kern, args, dim3(grid), fixed + red_task * ntb, s, a.flags & KQ_PDL);
}
template <int NB> int q8d4_nb(cudaStream_t s, D4Args &a, int R, int tasks, size_t fixed, size_t red_task) {
    const bool p2 = a.N1 < a.N;
    if (R == 1) return p2 ? go_q8d4<NB, 1, true>(s, a, tasks, fixed, red_task) : go_q8d4<NB, 1, false>(s, a, tasks, fixed, red_task);
    if constexpr (NB >= 2) {
        if (R == 2) return p2 ? go_q8d4<NB, 2, true>(s, a, tasks, fixed, red_task) : go_q8d4<NB, 2, false>(s, a, tasks, fixed, red_task);
    }
    if constexpr (NB >= 4) {
        if (R == 4) return p2 ? go_q8d4<NB, 4, true>(s, a, tasks, fixed, red_task) : go_q8d4<NB, 4, false>(s, a, tasks, fixed, red_task);
    }
    return KQ_ESHAPE;
}
// k_q8d4 的設定：同 run_dp（每個 warp 幾列、K 怎麼分給 warp），一段的位元組換成 Q8_0 的
int run_q8dp(cudaStream_t s, const Plan &p, D4Args &a, int M) {
    const int N = a.N, nsb = a.K / 256;
    a.S = p.S, a.spb = p.spb;
    const int nbk = M <= 1 ? 1 : M <= 2 ? 2 : M <= 4 ? 4 : 8;
    int wk = 1;
    while (wk * 2 <= std::min(a.S, 8)) wk *= 2;
    a.wk = wk;
    int R = nbk >= 4 ? 4 : nbk;
    while (R > 1 && (N + (8 / wk) * R - 1) / ((8 / wk) * R) < sm_count()) R /= 2;
    const int s1 = sel8(N, a.K).seg1, seg = M == 1 && s1 ? s1 : D4_SEG;
    const int nr = std::max(1, (seg / R - 128) / (2 * SB8));
    a.segb = std::min(2 * nr, std::min(a.spb, nsb));
    a.slot = (a.segb * SB8 + 128 + 127) / 128 * 128; // 資料從 slot + (src & 127)（≤ 112）起，最後一個 lane 多讀 4 B
    const int rows_blk = (8 / wk) * R, tasks = (N + rows_blk - 1) / rows_blk;
    const size_t fixed = (size_t)8 * (2 * R * a.slot + (size_t)R * nbk * a.segb * 8 * 8);
    const size_t red_task = a.S > 1 ? (size_t)a.S * rows_blk * nbk * 4 : 0;
    switch (nbk) {
    case 1: return q8d4_nb<1>(s, a, R, tasks, fixed, red_task);
    case 2: return q8d4_nb<2>(s, a, R, tasks, fixed, red_task);
    case 4: return q8d4_nb<4>(s, a, R, tasks, fixed, red_task);
    default: return q8d4_nb<8>(s, a, R, tasks, fixed, red_task);
    }
}

template <class A> void set_mats8(A &a, const Mat *m, int n, int K, int M, const kq_qx &qx, const float *scale, unsigned flags) {
    set_mats(a, m, n, K, M, qx, scale, flags);
    a.rowbytes = (size_t)(K / 256) * SB8;
    a.Wend = a.W + a.rowbytes * m[0].N;
    a.Wend2 = a.W2 + a.rowbytes * m[n - 1].N;
}
int q8_nt(int N, int K, int M) {
    if (M <= 8) return 1;
    if (M > 72) return 4;
    const char c = sel8(N, K).nt[M <= 16 ? 0 : M <= 32 ? 1 : M <= 48 ? 2 : M <= 64 ? 3 : 4];
    return c == 'w' ? 0 : c - '0';
}
Plan plan8(int N, int K, int M) {
    const int f = g_q8path;
    return plan_t(N, K, M, f >= 10 ? f % 10 : q8_nt(N, K, M));
}
int run_q8(cudaStream_t s, const Plan &p, const kq_qx &qx, uint8_t *ws, const Mat *m, int n, int N, int K, int M, const float *scale,
           unsigned flags) {
    const int f = g_q8path;
    const Sel8 &sl = sel8(N, K);
    if (f ? f == 1 : M <= sl.dp) {
        if (M > 8) return KQ_ESHAPE;
        D4Args a = {};
        set_mats8(a, m, n, K, M, qx, scale, flags);
        return run_q8dp(s, p, a, M);
    }
    GArgs a = {};
    set_mats8(a, m, n, K, M, qx, scale, flags);
    const int bin = M <= 8 ? 0 : M <= 16 ? 1 : M <= 32 ? 2 : M <= 48 ? 3 : M <= 64 ? 4 : 5;
    a.S = p.S, a.hps = p.hps, a.pf = sl.pf[bin] - '0';
    a.part = (float *)(ws + p.off_part);
    a.cnt = (int *)ws;
    return run_q8gemm(s, p, a, f ? f >= 20 : sl.tm[bin] == '1');
}

// kq_matvec 的 NB > 8 用的內建工作區（static device 記憶體：不用配置，可以在 CUDA Graph capture 裡用）。
// 同時只能有一個 stream 在用（兩個 stream 同時跑 NB > 8 的 matvec 會互相覆蓋）。一次最多 MV_M 列，更多分批
constexpr int MV_M = 256, MV_K = 8192;
constexpr size_t MV_WS = (size_t)24 << 20;
__device__ __align__(256) uint8_t g_mvws[MV_WS];
uint8_t *mv_ws() {
    static uint8_t *p = nullptr;
    if (!p) cudaGetSymbolAddress((void **)&p, g_mvws);
    return p;
}

} // namespace

extern "C" {

size_t kq_qx_bytes(int K, int cap) {
    if (K <= 0 || K % 64 || cap <= 0) return 0;
    return qlay(K, cap).total;
}

kq_qx kq_qx_view(const void *buf, int K, int cap) { return qview(buf, K, cap); }

int kq_qact(kq_stream s, const float *x, int ldx, int K, int M, void *buf, int cap, unsigned flags) {
    if (!ldx) ldx = K;
    if (K <= 0 || K % 128 || M <= 0 || M > cap || ldx < K || ldx % 4) return KQ_ESHAPE;
    if (!al16(x) || ((uintptr_t)buf & 255)) return KQ_EALIGN;
    return run_qact((cudaStream_t)s, x, ldx, K, M, (uint8_t *)buf, cap, flags & KQ_PDL);
}

size_t kq_gemm_ws_bytes(int type, int N, int K, int M) {
    if ((type != KQ_S8_K && type != KQ_Q8_0) || N <= 0 || M <= 0 || K <= 0 || K % 256) return 0;
    const Plan p = type == KQ_Q8_0 ? plan8(N, K, M) : plan(N, K, M);
    return p.ok ? p.total : 0;
}

// 測試、量測用（不在 kq.h）：Q8_0 強制走某條路（見 g_q8path）；K 每份幾組 256 個值（CPU 參考用）
void kq_gemm_force(int path) { g_q8path = path; }
int kq_gemm_spb(int N, int K) { return plan_t(N, K, 1, 1).spb; }

int kq_gemm_qx_multi(kq_stream s, const kq_mv_part *parts, int n, int K, const kq_qx *qx, const float *scale, int M, void *ws,
                     size_t ws_bytes, unsigned flags) {
    if (n < 1 || n > 2) return KQ_ESHAPE;
    Mat m[2];
    int N = 0;
    for (int i = 0; i < n; i++) {
        m[i] = {parts[i].W, parts[i].N, parts[i].y, parts[i].ldy ? parts[i].ldy : parts[i].N};
        const int rc = check(parts[i].type, m[i].N, K, M, m[i].ldy, m[i].W);
        if (rc) return rc;
        if (parts[i].type != parts[0].type) return KQ_ETYPE;
        N += m[i].N;
    }
    if (!qx || qx->K != K) return KQ_ESHAPE;
    if (!al16(qx->q[0]) || !al16(qx->q[1]) || (NS == 3 && !al16(qx->q[2])) || !al16(qx->xs)) return KQ_EALIGN;
    const bool q8 = parts[0].type == KQ_Q8_0;
    const Plan p = q8 ? plan8(N, K, M) : plan(N, K, M);
    if (!p.ok || !ws || ws_bytes < p.total || ((uintptr_t)ws & 255)) return KQ_ESHAPE;
    if (q8) return run_q8((cudaStream_t)s, p, *qx, (uint8_t *)ws, m, n, N, K, M, scale, flags);
    return run_mm((cudaStream_t)s, p, *qx, (uint8_t *)ws, m, n, N, K, M, scale, flags);
}

int kq_gemm_qx(kq_stream s, const void *W, int type, int N, int K, const kq_qx *qx, float *y, int ldy, const float *scale, int M,
               void *ws, size_t ws_bytes, unsigned flags) {
    const kq_mv_part pt = {W, type, N, y, ldy};
    return kq_gemm_qx_multi(s, &pt, 1, K, qx, scale, M, ws, ws_bytes, flags);
}

int kq_gemm(kq_stream s, const void *W, int type, int N, int K, const float *x, int ldx, float *y, int ldy, const float *scale, int M,
            void *ws, size_t ws_bytes, unsigned flags) {
    if (!ldx) ldx = K;
    if (!ldy) ldy = N;
    const int rc = check(type, N, K, M, ldy, W);
    if (rc) return rc;
    if (ldx < K || ldx % 4) return KQ_ESHAPE;
    if (!al16(x)) return KQ_EALIGN;
    const bool q8 = type == KQ_Q8_0;
    const Plan p = q8 ? plan8(N, K, M) : plan(N, K, M);
    if (!p.ok || !ws || ws_bytes < p.total || ((uintptr_t)ws & 255)) return KQ_ESHAPE;
    uint8_t *q = (uint8_t *)ws + p.off_q;
    const int r = run_qact((cudaStream_t)s, x, ldx, K, M, q, M, flags & KQ_PDL);
    if (r) return r;
    if (q8) {
        const Mat m = {W, N, y, ldy};
        return run_q8((cudaStream_t)s, p, qview(q, K, M), (uint8_t *)ws, &m, 1, N, K, M, scale, flags);
    }
    return run_mm((cudaStream_t)s, p, qview(q, K, M), (uint8_t *)ws, W, N, K, M, y, ldy, scale, flags);
}

// kq.cu 的 kq_matvec_ex / kq_matvec_multi 在 NB > KQ_NB_MAX 時呼叫
int kq_gemm_mv(kq_stream s, const kq_mv_part *parts, int n, int K, const float *x, int ldx, const float *scale, int NB, unsigned flags) {
    if (!ldx) ldx = K;
    bool tc = K % 256 == 0 && K <= MV_K && ldx >= K && ldx % 4 == 0 && al16(x);
    for (int i = 0; i < n; i++) tc = tc && parts[i].type == KQ_S8_K && al16(parts[i].W) && parts[i].N > 0;
    if (!tc) { // 其他型別：每 8 列一組走原本的 matvec
        for (int t0 = 0; t0 < NB; t0 += KQ_NB_MAX) {
            const int nb = std::min((int)KQ_NB_MAX, NB - t0);
            for (int i = 0; i < n; i++) {
                const kq_mv_part &q = parts[i];
                const int ldy = q.ldy ? q.ldy : q.N;
                const int rc = kq_matvec_ex(s, q.W, q.type, q.N, K, x + (size_t)t0 * ldx, ldx, q.y + (size_t)t0 * ldy, ldy,
                                            scale ? scale + t0 : nullptr, nb, flags);
                if (rc) return rc;
            }
        }
        return KQ_OK;
    }
    for (int i = 0; i < n; i++) {
        const int ldy = parts[i].ldy ? parts[i].ldy : parts[i].N;
        if (ldy < parts[i].N) return KQ_ESHAPE;
    }
    uint8_t *ws = mv_ws();
    if (!ws) return KQ_ECUDA;
    for (int t0 = 0; t0 < NB; t0 += MV_M) {
        const int M = std::min(MV_M, NB - t0);
        // x 量化一次，各矩陣共用（工作區裡量化結果的位置只跟 M、K 有關）
        uint8_t *q = ws + (size_t)CNT_MAX * 4;
        int rc = run_qact((cudaStream_t)s, x + (size_t)t0 * ldx, ldx, K, M, q, M, flags & KQ_PDL);
        if (rc) return rc;
        const kq_qx qx = qview(q, K, M);
        for (int i = 0; i < n; i++) {
            const kq_mv_part &pt = parts[i];
            const int ldy = pt.ldy ? pt.ldy : pt.N;
            const Plan p = plan(pt.N, K, M);
            if (!p.ok || p.total > MV_WS) return KQ_ESHAPE;
            rc = run_mm((cudaStream_t)s, p, qx, ws, pt.W, pt.N, K, M, pt.y + (size_t)t0 * ldy, ldy, scale ? scale + t0 : nullptr, flags);
            if (rc) return rc;
        }
    }
    return KQ_OK;
}

} // extern "C"
