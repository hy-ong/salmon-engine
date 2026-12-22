// qwenark kpf：BF16 權重的 GEMM 與 GGUF 的 hyper-connection（prefill；kpf_q4.h 的 kpf_bf_*）。
//
// 權重是 GGUF 的 BF16 原樣（[N][K]，不轉換、不旋轉）。activation 是 FP32（在 global），GEMM 讀進來時才（必要時先套用逐元素的變換）
// 拆成兩個 BF16：hi = bf16_rn(a)、lo = bf16_rn(a − hi)（|a − hi − lo| ≤ 2⁻¹⁸·|a|），各做一次 mma.m16n8k16（BF16 × BF16、FP32 累加）。
// 每個輸出元素的累加順序固定：K 每 16 個一組依序，每組先 hi 後 lo（acc = mma(hi)、acc = mma(lo)），只跟該列 activation 與該列權重有關，
// 跟 T、tile、kernel 無關（tensor core 每個輸出位置的運算相同）。split-K 的份數只由 K 決定（K = 8192：4 份，每份 = 一條流的 2048），
// 各份的部分和由下一步依份的順序相加。
//
// 做法：CTA = BM 個 token × BN 列權重，warp 排成 WM × WN（warp tile = 16·MW 個 token × 32 列）。一步 = 32 個 K：
//   cp.async 三級：activation FP32 [BM][32]（列距 40 個 float：每個 lane 讀 8 位元組時半個 warp 沒有 bank 衝突）、權重 [BN][64 B]
//   （16 位元組格 XOR 交錯，ldmatrix 讀 B 片段）。A 片段由每個 warp 直接從 FP32 讀（float2）、變換、拆 hi / lo、打包，
//   不經 shared 的 BF16 複本（一步只要一次 barrier）。
// 變換：TR_ID：a = x；TR_HN（HC 的 down）：a = (h·r[t][s])·norm[k]（同 kpf_q4_hc_pre 的 hn，s = 這份 split 的流）。
// TR_HQ（h-i16 的 down）：同 TR_HN，h = (float)q·s（區塊 int16），另一個主迴圈 mainloop_hq（見下）。h-i16 的 up 是 k_up3（A 由 mid_hq 先拆好；常駐 CTA ＋ TMA）。
#include "kpf_q4.h"
#include "mma.cuh"
#include "../kops/common.cuh"
#include "q4mm.cuh"
#include <cuda_bf16.h>
#include <cuda.h>
#include <string.h>

namespace kbf {

constexpr int HC = KOPS_HC, HD = KOPS_D, HCD = KOPS_HCD, LR = KOPS_LR;
enum { TR_ID = 0, TR_HN = 1, TR_HQ = 2 }; // TR_HQ：同 TR_HN，A 是區塊 int16 的 h（hq + hs，值 = (float)q·s）
enum { EP_STORE = 0, EP_MIX = 1 };
enum { MX_QX = 2 }; // EP_MIX：x 在收尾直接量化（tile = 4 份 × 64 維）

// BK：一步的 K（32 或 64）。A 列距 AST = BK + 8 個 float（每個 lane 讀 8 位元組時半個 warp 沒有 bank 衝突）；B 一列 2·BK 位元組，
// 16 位元組格與列號 XOR 交錯（ldmatrix 的 8 列落在不同 bank）
template <int BM_, int BN_, int NTH_, int NST_, int BK_> struct Geo {
    static constexpr int BM = BM_, BN = BN_, NTH = NTH_, NST = NST_, BK = BK_, WN = BN / 32, WM = NTH / 32 / WN, MW = BM / (16 * WM);
    static constexpr int AST = BK + 8, AB = BM * AST * 4, BB = BN * BK * 2, STG = AB + BB, SMEM = NST * STG;
    static_assert(WM * WN * 32 == NTH && MW * 16 * WM == BM && (BK == 32 || BK == 64), "warp 排法");
    static __device__ __forceinline__ int sw(int r, int ch) { return BK == 32 ? ch ^ ((r >> 1) & 3) : ch ^ (r & 7); }
};

// TR_HQ 的每一級 = int16 的 A [BM][BK]（緊密）＋ B ＋ hs [BM][BK / 32] ＋ norm [BK]；另有換算後的 hi / lo [BM][BK] 兩份（雙緩衝）
template <class G> __host__ __device__ constexpr int hq_stg() { return G::BM * G::BK * 2 + G::BB + (G::BM * (G::BK / 32) + G::BK) * 4; }
template <class G> __host__ __device__ constexpr int hq_cv() { return 2 * G::BM * G::BK * 2; }

struct Args {
    const float *A; // FP32 [T][lda]
    int lda;
    const float *r, *nw; // TR_HN：r [T][HC]、norm [HCD]
    const uint16_t *W;   // BF16 [N][K]
    int N, K, T;
    float *y; // EP_STORE：y [T][ldy]（S > 1：第 s 份寫到 y + s·ps）
    int ldy;
    size_t ps;
    int S;
    const float *h; // EP_MIX：h [T][HC][HD]、x [T][HD]
    float *x;
    int8_t *q1, *q2; // MX_QX：x 的量化（kpf_q4a 的版面，指到這段第 0 列）；q2 = NULL 時不寫兩片
    float2 *sc;
    int8_t *q1s; // MX_QX：不是 NULL 時另寫單片（q4mm.cuh 的 qa4_one）到 q1s / scs
    float2 *scs;
    const short *hq; // 區塊 int16 的 h（TR_HQ 的 A、EP_MIX 的 h，不是 NULL 時取代 h）：hq [T][HCD]、hs [T][HCD / 32]（值 = (float)q·s）
    const float *hs;
};

__device__ __forceinline__ void split2(float a, float b, uint32_t &hi, uint32_t &lo) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    const uint32_t hu = *(const uint32_t *)&h;
    const __nv_bfloat162 l = __floats2bfloat162_rn(a - __uint_as_float(hu << 16), b - __uint_as_float(hu & 0xffff0000u));
    hi = hu;
    lo = *(const uint32_t *)&l;
}
__device__ __forceinline__ void mma_bf(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// 一個 CTA：token m0 … m0 + BM − 1、權重列塊 n0（RS > 0：tile 第 i 列 = 權重列 (i / GW)·RS + n0 + i % GW，HC 的 up）、
// K 從 k0 起 nk 步（每步 BK）；sidx = split 的份（TR_HN：流）。acc[mt][nt][4]（token 列 wm·16·MW + mt·16 + gq（+8）、權重列 wn·32 + nt·8 + 2tq（+1））
template <class G, int TR, int RS, int GW = 32>
__device__ __forceinline__ void mainloop(const Args &p, int m0, int n0, int k0, int nk, int sidx, uint8_t *sm, float (&acc)[G::MW][4][4]) {
    constexpr int MW = G::MW, NTH = G::NTH, BM = G::BM, BN = G::BN, NST = G::NST, BK = G::BK, AST = G::AST, KG = BK / 16;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gq = lane >> 2, tq = lane & 3, wm = warp / G::WN, wn = warp % G::WN;
    const int nn = RS > 0 ? BN : (p.N - n0 < BN ? p.N - n0 : BN);
    auto wrow = [&](int i) { return RS > 0 ? (i / GW) * RS + n0 + (i % GW) : n0 + (i < nn ? i : nn - 1); };
    auto issue = [&](int q, uint8_t *st) {
        const int kk = k0 + q * BK;
#pragma unroll
        for (int c = tid; c < BM * (BK / 4); c += NTH) {
            const int r = c / (BK / 4), ch = c % (BK / 4), t = m0 + r;
            const bool ok = t < p.T;
            kmma::cp16(st + r * AST * 4 + ch * 16, p.A + (size_t)(ok ? t : 0) * p.lda + kk + 4 * ch, ok ? 16 : 0);
        }
        uint8_t *bs = st + G::AB;
#pragma unroll
        for (int c = tid; c < BN * (BK / 8); c += NTH) {
            const int r = c / (BK / 8), ch = c % (BK / 8);
            kmma::cp16(bs + r * (2 * BK) + (G::sw(r, ch) << 4), p.W + (size_t)wrow(r) * p.K + kk + 8 * ch, RS > 0 || r < nn ? 16 : 0);
        }
    };
    float rv[MW][2];
    if constexpr (TR == TR_HN) {
#pragma unroll
        for (int mt = 0; mt < MW; mt++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int t = m0 + wm * 16 * MW + mt * 16 + gq + 8 * h;
                rv[mt][h] = t < p.T ? p.r[(size_t)t * HC + sidx] : 0.f;
            }
    }
    float accl[MW][4][4]; // lo 的乘積另外累加（量級小 2⁸，併進 acc 會被 mma 的對齊截掉），最後 acc = acc + accl
#pragma unroll
    for (int mt = 0; mt < MW; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[mt][nt][i] = accl[mt][nt][i] = 0.f;
#pragma unroll
    for (int q = 0; q < NST - 1; q++) {
        if (q < nk) issue(q, sm + q * G::STG);
        kmma::cp_commit();
    }
    for (int s = 0; s < nk; s++) {
        uint8_t *st = sm + (s % NST) * G::STG;
        kmma::cp_wait<NST - 2>();
        __syncthreads();
        {
            const int sn = s + NST - 1;
            if (sn < nk) issue(sn, sm + (sn % NST) * G::STG);
            kmma::cp_commit();
        }
        const float *as = (const float *)st;
        const uint8_t *bs = st + G::AB;
        uint32_t bf[4][KG][2];
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int pp = 0; pp < KG / 2; pp++) {
                const int r = wn * 32 + nt * 8 + (lane & 7);
                kmma::ldsm_x4(bf[nt][2 * pp][0], bf[nt][2 * pp][1], bf[nt][2 * pp + 1][0], bf[nt][2 * pp + 1][1],
                              bs + r * (2 * BK) + (G::sw(r, 4 * pp + (lane >> 3)) << 4));
            }
        float wv[KG][4];
        if constexpr (TR == TR_HN) {
            const int kb = k0 + s * BK + 2 * tq;
#pragma unroll
            for (int kk = 0; kk < KG; kk++) {
                const float2 w0 = __ldg((const float2 *)(p.nw + kb + 16 * kk)), w1 = __ldg((const float2 *)(p.nw + kb + 16 * kk + 8));
                wv[kk][0] = w0.x; wv[kk][1] = w0.y; wv[kk][2] = w1.x; wv[kk][3] = w1.y;
            }
        }
#pragma unroll
        for (int mt = 0; mt < MW; mt++) {
            const int ra = wm * 16 * MW + mt * 16 + gq;
#pragma unroll
            for (int kk = 0; kk < KG; kk++) {
                const int k = kk * 16 + 2 * tq;
                float2 v[4];
                v[0] = *(const float2 *)(as + ra * AST + k), v[1] = *(const float2 *)(as + (ra + 8) * AST + k);
                v[2] = *(const float2 *)(as + ra * AST + k + 8), v[3] = *(const float2 *)(as + (ra + 8) * AST + k + 8);
                if constexpr (TR == TR_HN) {
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float r = rv[mt][i & 1];
                        v[i].x = __fmul_rn(__fmul_rn(v[i].x, r), wv[kk][(i >> 1) * 2]);
                        v[i].y = __fmul_rn(__fmul_rn(v[i].y, r), wv[kk][(i >> 1) * 2 + 1]);
                    }
                }
                uint32_t ah[4], al[4];
#pragma unroll
                for (int i = 0; i < 4; i++) split2(v[i].x, v[i].y, ah[i], al[i]);
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    mma_bf(acc[mt][nt], ah, bf[nt][kk][0], bf[nt][kk][1]);
                    mma_bf(accl[mt][nt], al, bf[nt][kk][0], bf[nt][kk][1]);
                }
            }
        }
    }
#pragma unroll
    for (int mt = 0; mt < MW; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[mt][nt][i] = __fadd_rn(acc[mt][nt][i], accl[mt][nt][i]);
    kmma::cp_wait<0>();
    __syncthreads();
}

// h-i16 的 down（TR_HQ）：逐位元同「A = (float)q·s → TR_HN」。A 由整個 CTA 每個元素只換算一次（每個 thread 8 個：(q·s·r)·norm，再 split2），
// 寫進 shared 的 hi / lo（雙緩衝，16 位元組格 XOR 交錯），片段用 ldmatrix 讀；第 s 步做 mma 時同時換算第 s + 1 步（四級 cp.async，
// hs、norm 也跟著每一級搬，主迴圈不碰 global）。每個輸出的累加順序與 TR_HN 相同（K 每 16 個依序、hi 進 acc、lo 進 accl、最後相加）。
// GB10（exp-hc2，T 4096、768 一段）：down 702 → 580 µs；T 384 80 → 57.5
template <class G>
__device__ __forceinline__ void mainloop_hq(const Args &p, int m0, int n0, int k0, int nk, int sidx, uint8_t *sm, float (&acc)[G::MW][4][4]) {
    constexpr int MW = G::MW, NTH = G::NTH, BM = G::BM, BN = G::BN, NST = G::NST, BK = G::BK, KG = BK / 16, SG = hq_stg<G>(), AQ = BM * BK * 2;
    static_assert(BK == 32 && BM * BK / 8 == NTH && NST == 4, "HQ：每個 thread 換算 8 個");
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / G::WN, wn = warp % G::WN;
    const int nn = p.N - n0 < BN ? p.N - n0 : BN;
    uint8_t *cvb = sm + NST * SG;
    auto issue = [&](int q, uint8_t *st) {
        const int kk = k0 + q * BK;
#pragma unroll
        for (int c = tid; c < BM * (BK / 8); c += NTH) {
            const int r = c / (BK / 8), ch = c % (BK / 8), t = m0 + r;
            const bool ok = t < p.T;
            kmma::cp16(st + r * (2 * BK) + ch * 16, p.hq + (size_t)(ok ? t : 0) * p.lda + kk + 8 * ch, ok ? 16 : 0);
        }
        uint8_t *bs = st + AQ;
#pragma unroll
        for (int c = tid; c < BN * (BK / 8); c += NTH) {
            const int r = c / (BK / 8), ch = c % (BK / 8);
            kmma::cp16(bs + r * (2 * BK) + (G::sw(r, ch) << 4), p.W + (size_t)(n0 + (r < nn ? r : nn - 1)) * p.K + kk + 8 * ch, r < nn ? 16 : 0);
        }
        float *xs = (float *)(st + AQ + G::BB);
        for (int c = tid; c < BM; c += NTH) {
            const int t = m0 + c;
            const bool ok = t < p.T;
            kmma::cp4(xs + c, p.hs + (size_t)(ok ? t : 0) * (p.lda / 32) + kk / 32, ok ? 4 : 0);
        }
        if (tid < BK / 4) kmma::cp16(xs + BM + 4 * tid, p.nw + kk + 4 * tid);
    };
    // 換算：thread 管列 cr = tid / 4、k = 8·(tid % 4) … + 7
    const int cr = tid >> 2, cc = tid & 3;
    const float rr = m0 + cr < p.T ? p.r[(size_t)(m0 + cr) * HC + sidx] : 0.f;
    auto conv = [&](const uint8_t *st, uint8_t *cv) {
        const short4 *aq = (const short4 *)(st + cr * (2 * BK) + cc * 16);
        const short4 q0 = aq[0], q1 = aq[1];
        const float *xs = (const float *)(st + AQ + G::BB);
        const float sv = xs[cr];
        const float4 w0 = *(const float4 *)(xs + BM + 8 * cc), w1 = *(const float4 *)(xs + BM + 8 * cc + 4);
        const float qa[8] = {(float)q0.x, (float)q0.y, (float)q0.z, (float)q0.w, (float)q1.x, (float)q1.y, (float)q1.z, (float)q1.w};
        const float wa[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; i++) v[i] = __fmul_rn(__fmul_rn(qa[i] * sv, rr), wa[i]);
        uint4 hi, lo;
        split2(v[0], v[1], hi.x, lo.x);
        split2(v[2], v[3], hi.y, lo.y);
        split2(v[4], v[5], hi.z, lo.z);
        split2(v[6], v[7], hi.w, lo.w);
        const int off = cr * (2 * BK) + (G::sw(cr, cc) << 4);
        *(uint4 *)(cv + off) = hi;
        *(uint4 *)(cv + BM * 2 * BK + off) = lo;
    };
    float accl[MW][4][4];
#pragma unroll
    for (int mt = 0; mt < MW; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[mt][nt][i] = accl[mt][nt][i] = 0.f;
#pragma unroll
    for (int q = 0; q < NST - 1; q++) {
        if (q < nk) issue(q, sm + q * SG);
        kmma::cp_commit();
    }
    kmma::cp_wait<NST - 2>();
    __syncthreads();
    conv(sm, cvb);
    for (int s = 0; s < nk; s++) {
        kmma::cp_wait<NST - 3>(); // 第 s + 1 步的 A 已到
        __syncthreads();
        {
            const int sn = s + NST - 1;
            if (sn < nk) issue(sn, sm + (sn % NST) * SG);
            kmma::cp_commit();
        }
        if (s + 1 < nk) conv(sm + ((s + 1) % NST) * SG, cvb + ((s + 1) & 1) * hq_cv<G>());
        const uint8_t *cv = cvb + (s & 1) * hq_cv<G>(), *bs = sm + (s % NST) * SG + AQ;
        uint32_t bf[4][KG][2];
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int pp = 0; pp < KG / 2; pp++) {
                const int r = wn * 32 + nt * 8 + (lane & 7);
                kmma::ldsm_x4(bf[nt][2 * pp][0], bf[nt][2 * pp][1], bf[nt][2 * pp + 1][0], bf[nt][2 * pp + 1][1],
                              bs + r * (2 * BK) + (G::sw(r, 4 * pp + (lane >> 3)) << 4));
            }
#pragma unroll
        for (int mt = 0; mt < MW; mt++)
#pragma unroll
            for (int kk = 0; kk < KG; kk++) {
                uint32_t ah[4], al[4];
                const int r = wm * 16 * MW + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, ch = 2 * kk + (lane >> 4);
                kmma::ldsm_x4(ah[0], ah[1], ah[2], ah[3], cv + r * (2 * BK) + (G::sw(r, ch) << 4));
                kmma::ldsm_x4(al[0], al[1], al[2], al[3], cv + BM * 2 * BK + r * (2 * BK) + (G::sw(r, ch) << 4));
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    mma_bf(acc[mt][nt], ah, bf[nt][kk][0], bf[nt][kk][1]);
                    mma_bf(accl[mt][nt], al, bf[nt][kk][0], bf[nt][kk][1]);
                }
            }
    }
#pragma unroll
    for (int mt = 0; mt < MW; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++)
#pragma unroll
            for (int i = 0; i < 4; i++) acc[mt][nt][i] = __fadd_rn(acc[mt][nt][i], accl[mt][nt][i]);
    kmma::cp_wait<0>();
    __syncthreads();
}

// grid：nM × nN × S，同一個 token tile、同一份的各列塊相鄰（activation 留在 L2）
template <class G, int TR, int EP, int MX = 0>
__global__ void __launch_bounds__(G::NTH, 1) k_bf(const Args p) {
    extern __shared__ __align__(16) uint8_t sm[];
    constexpr int BM = G::BM, BN = G::BN, MW = G::MW, GW = BN / HC; // GW：EP_MIX 一份的列數（32 或 64）
    const int nN = EP == EP_MIX ? HD / GW : (p.N + BN - 1) / BN, pid = blockIdx.x;
    const int nt_ = pid % nN, sidx = (pid / nN) % p.S, mt_ = pid / nN / p.S;
    const int m0 = mt_ * BM, n0 = EP == EP_MIX ? nt_ * GW : nt_ * BN, kc = p.K / p.S;
    float acc[MW][4][4];
    if constexpr (TR == TR_HQ) mainloop_hq<G>(p, m0, n0, sidx * kc, kc / G::BK, sidx, sm, acc);
    else mainloop<G, TR, EP == EP_MIX ? HD : 0, EP == EP_MIX ? GW : 32>(p, m0, n0, sidx * kc, kc / G::BK, sidx, sm, acc);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gq = lane >> 2, tq = lane & 3, wm = warp / G::WN, wn = warp % G::WN;
    if constexpr (EP == EP_STORE) {
        float *y = p.y + (size_t)sidx * p.ps;
#pragma unroll
        for (int mt = 0; mt < MW; mt++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int t = m0 + wm * 16 * MW + mt * 16 + gq + 8 * h;
                if (t >= p.T) continue;
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    const int c = n0 + wn * 32 + nt * 8 + 2 * tq;
                    if (c < p.N) *(float2 *)(y + (size_t)t * p.ldy + c) = make_float2(acc[mt][nt][2 * h], acc[mt][nt][2 * h + 1]);
                }
            }
    } else {
        // HC 的 mix（同 q4mm.cu 的 k_hcup）：tile 的 BN 列 = 4 份 × GW 維，u 先放 shared，x[t][n0 + j] = (Σ_s σ(u_s)·hn_s) / HC
        static_assert(EP != EP_MIX || (BN == GW * HC && (GW == 32 || GW == 64) && BM % (G::NTH / 32) == 0), "mix 的 tile");
        static_assert(!(MX & MX_QX) || GW == 64, "MX_QX：一份 64 維（量化的一組）");
        constexpr int UST = BN + 4, NW = G::NTH / 32, RPW = BM / NW;
        float *us = (float *)sm;
#pragma unroll
        for (int mt = 0; mt < MW; mt++)
#pragma unroll
            for (int hh = 0; hh < 2; hh++)
#pragma unroll
                for (int nt = 0; nt < 4; nt++)
                    *(float2 *)(us + (wm * 16 * MW + mt * 16 + gq + 8 * hh) * UST + wn * 32 + nt * 8 + 2 * tq) =
                        make_float2(acc[mt][nt][2 * hh], acc[mt][nt][2 * hh + 1]);
        if constexpr (!(MX & MX_QX)) {
            float hv[RPW][HC], rr[RPW][HC], wv[HC];
#pragma unroll
            for (int i = 0; i < RPW; i++) {
                const int k = warp + i * (G::NTH / 32);
                const size_t t = (size_t)(m0 + k < p.T ? m0 + k : 0);
#pragma unroll
                for (int s = 0; s < HC; s++) {
                    hv[i][s] = p.hq ? (float)p.hq[t * HCD + s * HD + n0 + lane] * p.hs[t * (HCD / 32) + (s * HD + n0 + lane) / 32]
                                    : p.h[t * HCD + s * HD + n0 + lane];
                    rr[i][s] = p.r[t * HC + s];
                }
            }
#pragma unroll
            for (int s = 0; s < HC; s++) wv[s] = p.nw[s * HD + n0 + lane];
            __syncthreads();
#pragma unroll
            for (int i = 0; i < RPW; i++) {
                const int k = warp + i * (G::NTH / 32);
                if (m0 + k >= p.T) break;
                float m = 0.f;
#pragma unroll
                for (int s = 0; s < HC; s++) {
                    const float hn = __fmul_rn(__fmul_rn(hv[i][s], rr[i][s]), wv[s]);
                    m = fmaf(kops::sigm(us[k * UST + s * 32 + lane]), hn, m);
                }
                p.x[(size_t)(m0 + k) * HD + n0 + lane] = m / HC;
            }
        } else {
            // 半個 warp 一個 token：lane l = lane & 15 管這 64 維的第 4l … 4l + 3 個（同 q4.cu 的 k_hc_post_nr 的 lane 分配；每個 x 的式子同上），
            // x 寫出後直接 qa4（同 k_hc_post_nr，逐位元相同）
            __syncthreads();
            const int l = lane & 15, hf = lane >> 4;
#pragma unroll 1
            for (int i = 0; i < RPW; i += 2) {
                const int k = warp + (i + hf) * NW, t = m0 + k;
                const bool ok = t < p.T;
                const size_t tt = (size_t)(ok ? t : 0);
                float m[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int s = 0; s < HC; s++) {
                    float4 a4;
                    if (p.hq) { // 4 個連續的值在同一組 32 個裡
                        const short4 q4 = *(const short4 *)(p.hq + tt * HCD + s * HD + n0 + 4 * l);
                        const float sv = p.hs[tt * (HCD / 32) + (s * HD + n0 + 4 * l) / 32];
                        a4 = make_float4((float)q4.x * sv, (float)q4.y * sv, (float)q4.z * sv, (float)q4.w * sv);
                    } else a4 = *(const float4 *)(p.h + tt * HCD + s * HD + n0 + 4 * l);
                    const float4 w4 = *(const float4 *)(p.nw + s * HD + n0 + 4 * l);
                    const float r = p.r[tt * HC + s];
                    const float4 u4 = *(const float4 *)(us + k * UST + s * GW + 4 * l);
                    m[0] = fmaf(kops::sigm(u4.x), __fmul_rn(__fmul_rn(a4.x, r), w4.x), m[0]);
                    m[1] = fmaf(kops::sigm(u4.y), __fmul_rn(__fmul_rn(a4.y, r), w4.y), m[1]);
                    m[2] = fmaf(kops::sigm(u4.z), __fmul_rn(__fmul_rn(a4.z, r), w4.z), m[2]);
                    m[3] = fmaf(kops::sigm(u4.w), __fmul_rn(__fmul_rn(a4.w, r), w4.w), m[3]);
                }
                float v[4] = {m[0] / HC, m[1] / HC, m[2] / HC, m[3] / HC};
                if (!ok) v[0] = v[1] = v[2] = v[3] = 0.f;
                uint32_t p1, p2;
                float am;
                int sq;
                kq8::qa4_calc(v, p1, p2, am, sq); // 半個 warp 的 shuffle：整個 warp 都要走到（ok 只管寫出）
                uint32_t po = 0;
                float s0 = 0.f, s1 = 0.f;
                if (p.q1s) kq8::qa4_one_calc(v, po, s0, s1);
                if (ok) {
                    *(float4 *)(p.x + tt * HD + n0 + 4 * l) = make_float4(v[0], v[1], v[2], v[3]);
                    if (p.q2) kq8::qa4_store(lane, p.q1 + tt * HD, p.q2 + tt * HD, n0, p.sc + tt * (HD / 64) + n0 / 64, p1, p2, am, sq);
                    if (p.q1s) kq8::qa4_one_store(lane, p.q1s + tt * HD, n0, p.scs + tt * (HD / 64) + n0 / 64, po, s0, s1);
                }
            }
        }
    }
}

template <class G, int TR, int EP, int MX = 0> static int launch(cudaStream_t s, const Args &p) {
    constexpr int gs = TR == TR_HQ ? G::NST * hq_stg<G>() + 2 * hq_cv<G>() : G::SMEM;
    constexpr int smem = EP == EP_MIX && G::BM * (G::BN + 4) * 4 > gs ? G::BM * (G::BN + 4) * 4 : gs;
    static bool init = false;
    if (!init) {
        const cudaError_t e = cudaFuncSetAttribute(k_bf<G, TR, EP, MX>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) return (int)e;
        init = true;
    }
    const int nM = (p.T + G::BM - 1) / G::BM, nN = EP == EP_MIX ? HD / (G::BN / HC) : (p.N + G::BN - 1) / G::BN;
    k_bf<G, TR, EP, MX><<<nM * nN * p.S, G::NTH, smem, s>>>(p);
    return (int)cudaGetLastError();
}

#ifndef BKX
#define BKX 64
#endif
// 小 tile 一步的工作少，延遲靠多級 cp.async 蓋（GB10 實測：T 64 的 HC down 3 級 61 µs）
using GB = Geo<128, 128, 512, 3, 32>;  // 大 T（BK 64 的三級要 160 KB shared，超過上限）
using GS = Geo<64, 64, 128, 3, BKX>;   // CTA 不夠時
using GT = Geo<32, 32, 64, 4, BKX>;    // 再不夠時（小 T 的 HC down：N 256、4 份）
using GH = Geo<64, 128, 256, 3, 32>;   // HC down、T ≤ 384（一段 384 時 6 × 2 × 4 = 48 個 CTA，剛好一波）
static int bf_path = 0;        // 測試用的強制路徑（kpf_bf_path）
using GU = Geo<64, 256, 512, 3, 32>; // up 收尾量化（MX_QX）：一份 64 維
using GBQ = Geo<128, 128, 512, 4, 32>; // h-i16 的 down（TR_HQ，四級）；T ≤ 384 用 GHQ
using GHQ = Geo<64, 128, 256, 4, 32>;

template <int TR> static int gemm(cudaStream_t s, const Args &p) {
    static int nsm = 0;
    if (!nsm) {
        int dev;
        cudaError_t e = cudaGetDevice(&dev);
        if (e == cudaSuccess) e = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (e != cudaSuccess) return (int)e;
    }
    // HC down（N 256、4 份）：GB10 冷 L2 逐 T 實測（exp-hc：pre → down → mid → up ＋ post）T ≤ 384 是 64 × 128 最快
    // （T 128 156 → 122 µs、T 256 205 → 172、T 384 262 → 232、T 64 −2%；T 512 時 128 × 128 快：339 對 355）
    if constexpr (TR == TR_HQ) return p.T <= 384 ? launch<GHQ, TR, EP_STORE>(s, p) : launch<GBQ, TR, EP_STORE>(s, p);
    else {
    if (TR == TR_HN && bf_path == 0) return p.T <= 384 ? launch<GH, TR, EP_STORE>(s, p) : launch<GB, TR, EP_STORE>(s, p);
    auto nb = [&](int bm, int bn) { return (long)((p.T + bm - 1) / bm) * ((p.N + bn - 1) / bn) * p.S; };
    if (bf_path == 2 || (bf_path == 0 && nb(GB::BM, GB::BN) >= nsm * 3 / 4)) return launch<GB, TR, EP_STORE>(s, p);
    if (bf_path == 1 || (bf_path == 0 && nb(GS::BM, GS::BN) >= nsm * 3 / 4)) return launch<GS, TR, EP_STORE>(s, p);
    return launch<GT, TR, EP_STORE>(s, p);
    }
}

// ---------------------------------------------------------------- HC 的 up v3（h-i16）：常駐 CTA ＋ TMA 環 ＋ 搬運 / 計算分工
// A = mid2 拆好的 hi / lo（[T][LR] 兩塊）。tile = 64 token × 64 維 × 4 份（256 列權重）：tile 第 i 列 = 權重列 ((i >> 3) & 3)·HD + n0 + (i >> 5)·8 + (i & 7)，
// warp wn 的 32 列 = 4 份 × 同樣 8 維 → 每個 thread 的 acc[mt][s][·] 就是同一個 (token, 維) 的 4 份 u，x = (Σ_s σ(u_s)·hn_s) / HC 不經 shared。
// 384 thread：warp 0–7 計算（warp tile 64 token × 32 列，acc 128 個暫存器，setmaxnreg 232）；warp 8 lane 0 發環的 TMA（A hi / lo 一個 3D box、
// 權重一個 4D box：box 內列號 j + 8·s + 32·g ⇔ 權重列 s·HD + n0 + 8·g + j；64B swizzle = Geo::sw）；warp 9 lane 0 發收尾的 hq / hs / r / norm（38 KB）。
// grid = SM 數，CTA 依序做 tile blockIdx.x、+gridDim.x、…（同一時間 48 個 CTA 落在相鄰 1.5 個 token 區塊：權重 4 MB 與該區塊的 A 留在 L2）；
// 環兩級（48 KB）在 tile 之間不排空，收尾資料在上一個 tile 收尾讀完之後就搬下一個 tile 的。交接全用 mbarrier：環 full / empty、收尾 xF / xE。
// 讀 shared（generic proxy）之後、讓 TMA（async proxy）覆寫之前：先等讀到的值用到（use），再 fence.proxy.async，最後才 arrive
// （GB10 實測：少了 fence，三級環的結果會隨機錯；兩級時偶發）。
// 收尾：σ(u) 先對 64 個 u 一次算完（sigm_n：沒有分支，逐位元同 kops::sigm）；式子與順序同 k_bf 的 EP_MIX → 逐位元相同。
// QX：x 的量化同 kq8::qa4_calc / qa4_store（amax 與 Σ(254·r + d) 跨 8 個計算 warp 經 shared 與 named barrier；max 與整數和不受順序影響）。
// GB10（exp-hc2 冷 L2，T 4096、768 一段）：up 849 → 650 µs、up（不量化）726 → 570 µs（見 pf10k/hcup/PROGRESS.md）。
namespace u3 {
__device__ __forceinline__ unsigned sa32(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mb_init(uint64_t *b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(sa32(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_expect(uint64_t *b, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(sa32(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint64_t *b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(sa32(b)) : "memory"); }
__device__ __forceinline__ void mb_wait(uint64_t *b, int ph) {
    asm volatile("{\n.reg .pred p;\nWT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WT_%=;\n}\n" ::"r"(sa32(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void tma2(void *dst, const CUtensorMap *m, int c0, int c1, uint64_t *b) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n" ::"r"(sa32(dst)),
                 "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(sa32(b))
                 : "memory");
}
__device__ __forceinline__ void tma3(void *dst, const CUtensorMap *m, int c0, int c1, int c2, uint64_t *b) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n" ::"r"(sa32(dst)),
                 "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(c2), "r"(sa32(b))
                 : "memory");
}
__device__ __forceinline__ void tma4(void *dst, const CUtensorMap *m, int c0, int c1, int c2, int c3, uint64_t *b) {
    asm volatile("cp.async.bulk.tensor.4d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4, %5}], [%6];\n" ::"r"(sa32(dst)),
                 "l"((uint64_t)m), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(sa32(b))
                 : "memory");
}
// 讀完才放：dep 由這個 lane 讀進來的值折成（要等讀完才算得出來）
__device__ __forceinline__ void use(uint32_t dep) { asm volatile("" ::"r"(dep) : "memory"); }
__device__ __forceinline__ void pfence() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void nbar() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); } // 8 個計算 warp
// 1 / x 的快路徑（MUFU.RCP + Newton + 商修正，同 nvcc 除法的快路徑）：x ∈ [1, 2^126) 時與 IEEE 的 1.0f / x 逐位元相同
// （GB10 上逐一比過該範圍全部 1056964608 個 float：0 個不同）；其餘（≥ 2^126、inf、NaN）由 sigm_n 改用 1.0f / x
__device__ __forceinline__ float rcp_fast(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = __fmaf_rn(r, __fmaf_rn(-x, r, 1.0f), r);
    return __fmaf_rn(r, __fmaf_rn(-x, r, 1.0f), r);
}
// v[i] ← kops::sigm(v[i]) = 1.0f / (1.0f + __expf(−v[i]))，逐位元相同；沒有分支（極少數要慢路徑時整個 warp 改用 IEEE 除法）
template <int N> __device__ __forceinline__ void sigm_n(float *v) {
    bool slow = false;
#pragma unroll
    for (int i = 0; i < N; i++) {
        const float x = 1.0f + __expf(-v[i]);
        slow |= !(x < 0x1p126f);
        v[i] = x;
    }
    if (__any_sync(0xffffffffu, slow)) {
#pragma unroll
        for (int i = 0; i < N; i++) v[i] = 1.0f / v[i];
        return;
    }
#pragma unroll
    for (int i = 0; i < N; i++) v[i] = rcp_fast(v[i]);
}
} // namespace u3

struct U3Args {
    CUtensorMap tA, tW, tHQ, tHS, tR, tNW;
    float *x;
    int8_t *q1, *q2; // q2 = NULL：不寫兩片
    float2 *sc;
    int8_t *q1s; // 不是 NULL：另寫單片（qa4_one 的式子）
    float2 *scs;
    int T;
};
constexpr int U3_BM = 64, U3_GD = 64, U3_BK = 32, U3_NS = 2, U3_CW = 8;
constexpr int U3_AQ = 2 * U3_BM * U3_BK * 2, U3_SG = U3_AQ + HC * U3_GD * U3_BK * 2;                          // 一級 = A 8 KB + 權重 16 KB
constexpr int U3_EHQ = U3_BM * HC * U3_GD * 2, U3_EHS = U3_BM * HC * 4 * 4, U3_ER = U3_BM * HC * 4, U3_ENW = HC * U3_GD * 4; // 收尾資料
constexpr int U3_EX = U3_EHQ + U3_EHS + U3_ER + U3_ENW;
constexpr int U3_OHQ = U3_NS * U3_SG, U3_OHS = U3_OHQ + U3_EHQ, U3_OR = U3_OHS + U3_EHS, U3_ONW = U3_OR + U3_ER, U3_ORD = U3_ONW + U3_ENW;
constexpr int U3_OBAR = U3_ORD + 2 * U3_BM * U3_CW * 4, U3_SMEM = U3_OBAR + 8 * (2 * U3_NS + 2);

template <bool QX>
__global__ void __launch_bounds__(32 * U3_CW + 128, 1) k_up3(const __grid_constant__ U3Args a) {
    using namespace u3;
    constexpr int BM = U3_BM, GD = U3_GD, BK = U3_BK, NS = U3_NS, CW = U3_CW, MW = 4, KG = BK / 16, nk = LR / BK, nN = HD / GD;
    using GG = Geo<BM, HC * GD, 512, 2, BK>; // 只用 sw()
    extern __shared__ __align__(1024) uint8_t smu3[];
    uint8_t *sm = smu3;
    uint64_t *fB = (uint64_t *)(sm + U3_OBAR), *eB = fB + NS, *xF = eB + NS, *xE = xF + 1;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        if (sa32(sm) & 1023) __trap(); // 64B swizzle 的 stage 要對齊
        for (int i = 0; i < NS; i++) mb_init(fB + i, 1), mb_init(eB + i, CW);
        mb_init(xF, 1), mb_init(xE, CW);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    const int ntile = (a.T + BM - 1) / BM * nN;
    if (warp >= CW) { // ---- 搬運
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(40));
#endif
        if (lane) return;
        if (warp == CW) { // 環：A hi / lo ＋ 權重
            int s = 0;
            for (int w = blockIdx.x; w < ntile; w += gridDim.x) {
                const int m0 = (w / nN) * BM, n0 = (w % nN) * GD;
                for (int q = 0; q < nk; q++, s++) {
                    const int st = s % NS;
                    mb_wait(eB + st, ((s / NS) & 1) ^ 1);
                    uint8_t *d = sm + st * U3_SG;
                    mb_expect(fB + st, U3_SG);
                    tma3(d, &a.tA, q * BK, m0, 0, fB + st);
                    tma4(d + U3_AQ, &a.tW, q * BK, 0, 0, n0 / 8, fB + st);
                }
            }
        } else if (warp == CW + 1) { // 收尾資料
            int e = 0;
            for (int w = blockIdx.x; w < ntile; w += gridDim.x, e++) {
                const int m0 = (w / nN) * BM, n0 = (w % nN) * GD;
                mb_wait(xE, (e & 1) ^ 1);
                mb_expect(xF, U3_EX);
                tma3(sm + U3_OHQ, &a.tHQ, n0, 0, m0, xF);
                tma3(sm + U3_OHS, &a.tHS, (n0 / 32) & ~3, 0, m0, xF); // TMA 最內維的起點要 16 B 對齊
                tma2(sm + U3_OR, &a.tR, 0, m0, xF);
                tma2(sm + U3_ONW, &a.tNW, n0, 0, xF);
            }
        }
        return;
    }
    // ---- 計算
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(232));
#endif
    const int wn = warp, gq = lane >> 2, tq = lane & 3, dl0 = wn * 8 + 2 * tq;
    int s = 0, e = 0;
    for (int w = blockIdx.x; w < ntile; w += gridDim.x, e++) {
        const int m0 = (w / nN) * BM, n0 = (w % nN) * GD;
        float acc[MW][4][4], accl[MW][4][4];
#pragma unroll
        for (int mt = 0; mt < MW; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) acc[mt][nt][i] = accl[mt][nt][i] = 0.f;
        for (int q = 0; q < nk; q++, s++) {
            const int st = s % NS;
            mb_wait(fB + st, (s / NS) & 1);
            const uint8_t *d = sm + st * U3_SG, *bs = d + U3_AQ;
            uint32_t bf[4][KG][2], dep = 0;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int r = wn * 32 + nt * 8 + (lane & 7);
                kmma::ldsm_x4(bf[nt][0][0], bf[nt][0][1], bf[nt][1][0], bf[nt][1][1], bs + r * (2 * BK) + (GG::sw(r, lane >> 3) << 4));
                dep ^= bf[nt][0][0];
            }
#pragma unroll
            for (int mt = 0; mt < MW; mt++)
#pragma unroll
                for (int kk = 0; kk < KG; kk++) {
                    uint32_t ah[4], al[4];
                    const int r = mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, ch = 2 * kk + (lane >> 4);
                    kmma::ldsm_x4(ah[0], ah[1], ah[2], ah[3], d + r * (2 * BK) + (GG::sw(r, ch) << 4));
                    kmma::ldsm_x4(al[0], al[1], al[2], al[3], d + BM * 2 * BK + r * (2 * BK) + (GG::sw(r, ch) << 4));
                    dep ^= ah[0] ^ al[0];
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {
                        mma_bf(acc[mt][nt], ah, bf[nt][kk][0], bf[nt][kk][1]);
                        mma_bf(accl[mt][nt], al, bf[nt][kk][0], bf[nt][kk][1]);
                    }
                }
            use(dep);
            pfence();
            __syncwarp();
            if (lane == 0) mb_arrive(eB + st);
        }
        // ---- 收尾：u = acc + accl、σ(u) 一次算完放回 acc
#pragma unroll
        for (int mt = 0; mt < MW; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) acc[mt][nt][i] = __fadd_rn(acc[mt][nt][i], accl[mt][nt][i]);
        sigm_n<MW * 16>(&acc[0][0][0]);
        mb_wait(xF, e & 1);
        const short *hqs = (const short *)(sm + U3_OHQ);
        const float *hss = (const float *)(sm + U3_OHS), *rs = (const float *)(sm + U3_OR), *nws = (const float *)(sm + U3_ONW);
        float vv[MW][2][2];
#pragma unroll
        for (int mt = 0; mt < MW; mt++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int k = mt * 16 + gq + 8 * h;
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    const int dl = dl0 + i;
                    float m = 0.f;
#pragma unroll
                    for (int s4 = 0; s4 < HC; s4++) {
                        const float hv = (float)hqs[(k * HC + s4) * GD + dl] * hss[(k * HC + s4) * 4 + ((n0 / 32) & 3) + dl / 32];
                        const float hn = __fmul_rn(__fmul_rn(hv, rs[k * HC + s4]), nws[s4 * GD + dl]);
                        m = fmaf(acc[mt][s4][2 * h + i], hn, m);
                    }
                    vv[mt][h][i] = m / HC;
                }
            }
        {
            uint32_t dep = 0; // vv 算完 = 收尾資料讀完
#pragma unroll
            for (int mt = 0; mt < MW; mt++)
#pragma unroll
                for (int h = 0; h < 2; h++) dep ^= __float_as_uint(vv[mt][h][0]) ^ __float_as_uint(vv[mt][h][1]);
            use(dep);
        }
        pfence();
        __syncwarp();
        if (lane == 0) mb_arrive(xE);
#pragma unroll
        for (int mt = 0; mt < MW; mt++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int t = m0 + mt * 16 + gq + 8 * h;
                if (t < a.T) *(float2 *)(a.x + (size_t)t * HD + n0 + dl0) = make_float2(vv[mt][h][0], vv[mt][h][1]);
            }
        if constexpr (QX) {
            float *ram = (float *)(sm + U3_ORD);
            int *rsum = (int *)(sm + U3_ORD) + BM * CW;
#pragma unroll
            for (int mt = 0; mt < MW; mt++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k = mt * 16 + gq + 8 * h;
                    float am = fmaxf(fabsf(vv[mt][h][0]), fabsf(vv[mt][h][1]));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    if (tq == 0) ram[k * CW + wn] = am;
                }
            nbar();
            float amv[MW][2];
#pragma unroll
            for (int mt = 0; mt < MW; mt++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int k = mt * 16 + gq + 8 * h, t = m0 + k;
                    float am = ram[k * CW];
#pragma unroll
                    for (int w2 = 1; w2 < CW; w2++) am = fmaxf(am, ram[k * CW + w2]);
                    amv[mt][h] = am;
                    const float inv = am > 0.f ? 127.f / am : 0.f;
                    uint32_t b1 = 0, b2 = 0;
                    int si = 0;
#pragma unroll
                    for (int i = 0; i < 2; i++) {
                        const float u = vv[mt][h][i] * inv, r = rintf(u), dd = rintf((u - r) * 254.f);
                        b1 |= ((uint32_t)(int)r & 255u) << (8 * i);
                        b2 |= ((uint32_t)(int)dd & 255u) << (8 * i);
                        si += 254 * (int)r + (int)dd;
                    }
                    si += __shfl_xor_sync(0xffffffffu, si, 1);
                    si += __shfl_xor_sync(0xffffffffu, si, 2);
                    if (tq == 0) rsum[k * CW + wn] = si;
                    if (t < a.T && a.q2) {
                        const int o = dl0 & 31, pos = (dl0 >> 5) * 32 + ((o >> 2) & 1) * 16 + (o >> 3) * 4 + (o & 3);
                        *(uint16_t *)(a.q1 + (size_t)t * HD + n0 + pos) = (uint16_t)b1;
                        *(uint16_t *)(a.q2 + (size_t)t * HD + n0 + pos) = (uint16_t)b2;
                    }
                }
            if (a.q1s) { // 單片（qa4_one 的式子）：每 32 維 = 4 個計算 warp（warp wn 管第 8wn … 8wn + 7 維）的 amax（ram 在兩次 nbar 之間有效）
                static_assert(CW == 8, "單片：前 4 個 warp = 前 32 維");
#pragma unroll
                for (int mt = 0; mt < MW; mt++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int k = mt * 16 + gq + 8 * h, t = m0 + k;
                        float a0 = ram[k * CW], a1 = ram[k * CW + 4];
#pragma unroll
                        for (int w2 = 1; w2 < 4; w2++) a0 = fmaxf(a0, ram[k * CW + w2]), a1 = fmaxf(a1, ram[k * CW + 4 + w2]);
                        const float am = wn < 4 ? a0 : a1, inv = am > 0.f ? 127.f / am : 0.f;
                        uint32_t b = 0;
#pragma unroll
                        for (int i = 0; i < 2; i++) b |= ((uint32_t)(int)rintf(vv[mt][h][i] * inv) & 255u) << (8 * i);
                        if (t < a.T) {
                            const int o = dl0 & 31, pos = (dl0 >> 5) * 32 + ((o >> 2) & 1) * 16 + (o >> 3) * 4 + (o & 3);
                            *(uint16_t *)(a.q1s + (size_t)t * HD + n0 + pos) = (uint16_t)b;
                            if (wn == 0 && tq == 0) a.scs[(size_t)t * (HD / 64) + n0 / 64] = make_float2(a0 / 127.f, a1 / 127.f);
                        }
                    }
            }
            nbar();
            if (wn == 0 && tq == 0) {
#pragma unroll
                for (int mt = 0; mt < MW; mt++)
#pragma unroll
                    for (int h = 0; h < 2; h++) {
                        const int k = mt * 16 + gq + 8 * h, t = m0 + k;
                        int ss = 0;
#pragma unroll
                        for (int w2 = 0; w2 < CW; w2++) ss += rsum[k * CW + w2];
                        if (t < a.T && a.q2) a.sc[(size_t)t * (HD / 64) + n0 / 64] = make_float2(amv[mt][h] / (127.f * 254.f), __int_as_float(ss));
                    }
            }
        }
    }
}

// tensor map：cuTensorMapEncodeTiled 經 cudaGetDriverEntryPointByVersion 取得（不連 libcuda）；dims / box 由內到外，str = 第 1.. 維的列距（位元組）
using U3Enc = CUresult (*)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
                           const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static U3Enc u3_enc() {
    static U3Enc f = nullptr;
    static bool tried = false;
    if (!tried) {
        tried = true;
        void *p = nullptr;
        cudaDriverEntryPointQueryResult q;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && q == cudaDriverEntryPointSuccess)
            f = (U3Enc)p;
    }
    return f;
}
static bool u3_map(CUtensorMap *m, bool f32, int rank, const void *base, const cuuint64_t *dim, const cuuint64_t *str, const cuuint32_t *box,
                   CUtensorMapSwizzle sw) {
    const U3Enc f = u3_enc();
    if (!f) return false;
    const cuuint32_t es[4] = {1, 1, 1, 1};
    return f(m, f32 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_UINT16, rank, (void *)base, dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
             sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
// ---------------------------------------------------------------- HC 的 down v3（h-i16，T > 384，取代 GBQ 的 k_bf<TR_HQ>）：常駐 CTA ＋ TMA ＋ 換算 warp ＋ 計算 warp
// GB10（exp-hc2 冷 L2，T 4096、768 一段）：down 577–584 → 521–527 µs（−10%）。T ≤ 384 仍用 GHQ（64 × 128，48 個 CTA）。
// tile 同 GBQ（128 token × 128 列、第 sidx 份的 K = 2048），式子同 mainloop_hq：a = ((float)q·s·r[t][sidx])·norm[k]，拆 hi / lo，各一次 mma、兩組累加，最後相加。
// 384 thread：warp 0–7 計算（warp tile 64 token × 32 列）；warp 8 lane 0 發 TMA（原始級 = hq int16 [128][32]、權重 [128][32]（64B swizzle）、hs、norm）；
// warp 9–11 換算（原始級 → hi / lo 級）。原始級 rawF / rawE（換算 3 個 warp ＋ 計算 8 個 warp 讀完才放）、hi / lo 級 cvF / cvE。
constexpr int D3_BM = 128, D3_BN = 128, D3_BK = 32, D3_NR = 3, D3_NC = 2, D3_CW = 8;
constexpr int D3_RA = D3_BM * D3_BK * 2, D3_RW = D3_BN * D3_BK * 2, D3_RS = D3_BM * 4 * 4, D3_RN = D3_BK * 4;
constexpr int D3_RSG = (D3_RA + D3_RW + D3_RS + D3_RN + 1023) / 1024 * 1024, D3_CSG = 2 * D3_BM * D3_BK * 2;
constexpr int D3_OCV = D3_NR * D3_RSG, D3_OBAR = D3_OCV + D3_NC * D3_CSG, D3_SMEM = D3_OBAR + 8 * (2 * D3_NR + 2 * D3_NC);
struct D3Args {
    CUtensorMap tA, tW, tS, tN;
    const float *r;
    float *y;
    size_t ps;
    int T;
};
__global__ void __launch_bounds__(32 * D3_CW + 128, 1) k_dn3(const __grid_constant__ D3Args a) {
    using namespace u3;
    constexpr int BM = D3_BM, BK = D3_BK, NR = D3_NR, NC = D3_NC, CW = D3_CW, MW = 4, KG = BK / 16, nk = HD / BK, nN = LR / D3_BN;
    using GG = Geo<BM, D3_BN, 512, 2, BK>; // 只用 sw()
    extern __shared__ __align__(1024) uint8_t smd3[];
    uint8_t *sm = smd3;
    uint64_t *rF = (uint64_t *)(sm + D3_OBAR), *rE = rF + NR, *cF = rE + NR, *cE = cF + NC;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        if (sa32(sm) & 1023) __trap();
        for (int i = 0; i < NR; i++) mb_init(rF + i, 1), mb_init(rE + i, 3 + CW);
        for (int i = 0; i < NC; i++) mb_init(cF + i, 3 * 32), mb_init(cE + i, CW * 32); // hi / lo 級：每個 thread 自己 arrive（寫 / 讀都是 generic）
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    const int ntile = (a.T + BM - 1) / BM * nN * HC;
    // tile w：n 塊 w % nN、份 (w / nN) % HC、token 塊 w / nN / HC（同 k_bf 的 pid 排法）
    if (warp >= CW) {
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(40));
#endif
        if (warp == CW) { // TMA
            if (lane) return;
            int g = 0;
            for (int w = blockIdx.x; w < ntile; w += gridDim.x) {
                const int n0 = (w % nN) * D3_BN, sidx = (w / nN) % HC, m0 = w / nN / HC * BM;
                for (int q = 0; q < nk; q++, g++) {
                    const int st = g % NR, kk = sidx * HD + q * BK;
                    mb_wait(rE + st, ((g / NR) & 1) ^ 1);
                    uint8_t *d = sm + st * D3_RSG;
                    mb_expect(rF + st, D3_RA + D3_RW + D3_RS + D3_RN);
                    tma2(d, &a.tA, kk, m0, rF + st);
                    tma2(d + D3_RA, &a.tW, kk, n0, rF + st);
                    tma2(d + D3_RA + D3_RW, &a.tS, (kk / 32) & ~3, m0, rF + st);
                    tma2(d + D3_RA + D3_RW + D3_RS, &a.tN, kk, 0, rF + st);
                }
            }
            return;
        }
        // 換算：96 個 thread，一組 = 一列的 8 個 K（512 組）
        const int ct = threadIdx.x - 32 * (CW + 1);
        int g = 0;
        for (int w = blockIdx.x; w < ntile; w += gridDim.x) {
            const int sidx = (w / nN) % HC, m0 = w / nN / HC * BM;
            for (int q = 0; q < nk; q++, g++) {
                const int st = g % NR, cs = g % NC, kk = sidx * HD + q * BK;
                mb_wait(rF + st, (g / NR) & 1);
                mb_wait(cE + cs, ((g / NC) & 1) ^ 1);
                const uint8_t *d = sm + st * D3_RSG;
                const float *xs = (const float *)(d + D3_RA + D3_RW), *wsn = (const float *)(d + D3_RA + D3_RW + D3_RS);
                uint8_t *cv = sm + D3_OCV + cs * D3_CSG;
                uint32_t dep = 0;
                for (int c = ct; c < BM * 4; c += 96) {
                    const int cr = c >> 2, cc = c & 3, t = m0 + cr;
                    const float rr = t < a.T ? __ldg(a.r + (size_t)t * HC + sidx) : 0.f;
                    const short4 *aq = (const short4 *)(d + cr * (2 * BK) + cc * 16);
                    const short4 q0 = aq[0], q1 = aq[1];
                    const float sv = xs[cr * 4 + ((kk / 32) & 3)];
                    const float4 w0 = *(const float4 *)(wsn + 8 * cc), w1 = *(const float4 *)(wsn + 8 * cc + 4);
                    const float qa[8] = {(float)q0.x, (float)q0.y, (float)q0.z, (float)q0.w, (float)q1.x, (float)q1.y, (float)q1.z, (float)q1.w};
                    const float wa[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                    float v[8];
#pragma unroll
                    for (int i = 0; i < 8; i++) v[i] = __fmul_rn(__fmul_rn(qa[i] * sv, rr), wa[i]);
                    uint4 hi, lo;
                    split2(v[0], v[1], hi.x, lo.x);
                    split2(v[2], v[3], hi.y, lo.y);
                    split2(v[4], v[5], hi.z, lo.z);
                    split2(v[6], v[7], hi.w, lo.w);
                    const int off = cr * (2 * BK) + (GG::sw(cr, cc) << 4);
                    *(uint4 *)(cv + off) = hi;
                    *(uint4 *)(cv + BM * 2 * BK + off) = lo;
                    dep ^= hi.x;
                }
                use(dep);
                pfence();
                mb_arrive(cF + cs);
                __syncwarp();
                if (lane == 0) mb_arrive(rE + st);
            }
        }
        return;
    }
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(232));
#endif
    const int wm = warp >> 2, wn = warp & 3, gq = lane >> 2, tq = lane & 3;
    int g = 0;
    for (int w = blockIdx.x; w < ntile; w += gridDim.x) {
        const int n0 = (w % nN) * D3_BN, sidx = (w / nN) % HC, m0 = w / nN / HC * BM;
        float acc[MW][4][4], accl[MW][4][4];
#pragma unroll
        for (int mt = 0; mt < MW; mt++)
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) acc[mt][nt][i] = accl[mt][nt][i] = 0.f;
        for (int q = 0; q < nk; q++, g++) {
            const int st = g % NR, cs = g % NC;
            mb_wait(rF + st, (g / NR) & 1);
            mb_wait(cF + cs, (g / NC) & 1);
            const uint8_t *bs = sm + st * D3_RSG + D3_RA, *cv = sm + D3_OCV + cs * D3_CSG;
            uint32_t bf[4][KG][2], dep = 0;
#pragma unroll
            for (int nt = 0; nt < 4; nt++) {
                const int r = wn * 32 + nt * 8 + (lane & 7);
                kmma::ldsm_x4(bf[nt][0][0], bf[nt][0][1], bf[nt][1][0], bf[nt][1][1], bs + r * (2 * BK) + (GG::sw(r, lane >> 3) << 4));
                dep ^= bf[nt][0][0];
            }
#pragma unroll
            for (int mt = 0; mt < MW; mt++)
#pragma unroll
                for (int kq = 0; kq < KG; kq++) {
                    uint32_t ah[4], al[4];
                    const int r = wm * 64 + mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, ch = 2 * kq + (lane >> 4);
                    kmma::ldsm_x4(ah[0], ah[1], ah[2], ah[3], cv + r * (2 * BK) + (GG::sw(r, ch) << 4));
                    kmma::ldsm_x4(al[0], al[1], al[2], al[3], cv + BM * 2 * BK + r * (2 * BK) + (GG::sw(r, ch) << 4));
                    dep ^= ah[0] ^ al[0];
#pragma unroll
                    for (int nt = 0; nt < 4; nt++) {
                        mma_bf(acc[mt][nt], ah, bf[nt][kq][0], bf[nt][kq][1]);
                        mma_bf(accl[mt][nt], al, bf[nt][kq][0], bf[nt][kq][1]);
                    }
                }
            use(dep);
            pfence();
            mb_arrive(cE + cs);
            __syncwarp();
            if (lane == 0) mb_arrive(rE + st);
        }
        float *y = a.y + (size_t)sidx * a.ps;
#pragma unroll
        for (int mt = 0; mt < MW; mt++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const int t = m0 + wm * 64 + mt * 16 + gq + 8 * h;
                if (t >= a.T) continue;
#pragma unroll
                for (int nt = 0; nt < 4; nt++) {
                    const int c = n0 + wn * 32 + nt * 8 + 2 * tq;
                    *(float2 *)(y + (size_t)t * LR + c) = make_float2(__fadd_rn(acc[mt][nt][2 * h], accl[mt][nt][2 * h]), __fadd_rn(acc[mt][nt][2 * h + 1], accl[mt][nt][2 * h + 1]));
                }
            }
    }
}
static int launch_dn3(cudaStream_t s, const Args &p) {
    static_assert(D3_SMEM <= 101376, "smem");
    static int nsm = 0;
    if (!nsm) {
        int dev;
        cudaError_t e = cudaGetDevice(&dev);
        if (e == cudaSuccess) e = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (e == cudaSuccess) e = cudaFuncSetAttribute(k_dn3, cudaFuncAttributeMaxDynamicSharedMemorySize, D3_SMEM);
        if (e != cudaSuccess) return (int)e;
    }
    D3Args a;
    memset(&a, 0, sizeof a);
    const cuuint64_t T = p.T;
    const cuuint64_t dA[2] = {HCD, T}, sA[1] = {HCD * 2}, dW[2] = {HCD, LR}, sW[1] = {HCD * 2}, dS[2] = {HCD / 32, T}, sS[1] = {HCD / 32 * 4}, dN[2] = {HCD, 1},
                     sN[1] = {HCD * 4};
    const cuuint32_t bA[2] = {D3_BK, D3_BM}, bW[2] = {D3_BK, D3_BN}, bS[2] = {4, D3_BM}, bN[2] = {D3_BK, 1};
    if (!u3_map(&a.tA, false, 2, p.hq, dA, sA, bA, CU_TENSOR_MAP_SWIZZLE_NONE) || !u3_map(&a.tW, false, 2, p.W, dW, sW, bW, CU_TENSOR_MAP_SWIZZLE_64B) ||
        !u3_map(&a.tS, true, 2, p.hs, dS, sS, bS, CU_TENSOR_MAP_SWIZZLE_NONE) || !u3_map(&a.tN, true, 2, p.nw, dN, sN, bN, CU_TENSOR_MAP_SWIZZLE_NONE))
        return KPF_EARG;
    a.r = p.r, a.y = p.y, a.ps = p.ps, a.T = p.T;
    const int nt = (p.T + D3_BM - 1) / D3_BM * (LR / D3_BN) * HC;
    k_dn3<<<nt < nsm ? nt : nsm, 32 * D3_CW + 128, D3_SMEM, s>>>(a);
    return (int)cudaGetLastError();
}
template <bool QX> static int launch_up3(cudaStream_t s, const Args &p) {
    static_assert(U3_SMEM <= 101376, "smem");
    static int nsm = 0;
    if (!nsm) {
        int dev;
        cudaError_t e = cudaGetDevice(&dev);
        if (e == cudaSuccess) e = cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (e == cudaSuccess) e = cudaFuncSetAttribute(k_up3<QX>, cudaFuncAttributeMaxDynamicSharedMemorySize, U3_SMEM);
        if (e != cudaSuccess) return (int)e;
    }
    U3Args a;
    memset(&a, 0, sizeof a);
    const cuuint64_t T = p.T;
    const cuuint64_t dA[3] = {LR, T, 2}, sA[2] = {LR * 2, T * LR * 2};                                          // A：hi / lo 兩塊
    const cuuint64_t dW[4] = {LR, 8, HC, HD / 8}, sW[3] = {LR * 2, (cuuint64_t)HD * LR * 2, 8 * LR * 2};         // 權重：(K, j, s, g)
    const cuuint64_t dQ[3] = {HD, HC, T}, sQ[2] = {HD * 2, HCD * 2}, dS[3] = {HD / 32, HC, T}, sS[2] = {HD / 32 * 4, HCD / 32 * 4};
    const cuuint64_t dR[2] = {HC, T}, sR[1] = {HC * 4}, dN[2] = {HD, HC}, sN[1] = {HD * 4};
    const cuuint32_t bA[3] = {U3_BK, U3_BM, 2}, bW[4] = {U3_BK, 8, HC, U3_GD / 8}, bQ[3] = {U3_GD, HC, U3_BM}, bS[3] = {4, HC, U3_BM}, bR[2] = {HC, U3_BM},
                     bN[2] = {U3_GD, HC};
    if (!u3_map(&a.tA, false, 3, p.A, dA, sA, bA, CU_TENSOR_MAP_SWIZZLE_64B) || !u3_map(&a.tW, false, 4, p.W, dW, sW, bW, CU_TENSOR_MAP_SWIZZLE_64B) ||
        !u3_map(&a.tHQ, false, 3, p.hq, dQ, sQ, bQ, CU_TENSOR_MAP_SWIZZLE_NONE) || !u3_map(&a.tHS, true, 3, p.hs, dS, sS, bS, CU_TENSOR_MAP_SWIZZLE_NONE) ||
        !u3_map(&a.tR, true, 2, p.r, dR, sR, bR, CU_TENSOR_MAP_SWIZZLE_NONE) || !u3_map(&a.tNW, true, 2, p.nw, dN, sN, bN, CU_TENSOR_MAP_SWIZZLE_NONE))
        return KPF_EARG;
    a.x = p.x, a.q1 = p.q1, a.q2 = p.q2, a.sc = p.sc, a.q1s = p.q1s, a.scs = p.scs, a.T = p.T;
    const int nt = (p.T + U3_BM - 1) / U3_BM * (HD / U3_GD);
    k_up3<QX><<<nt < nsm ? nt : nsm, 32 * U3_CW + 128, U3_SMEM, s>>>(a);
    return (int)cudaGetLastError();
}

// ---------------------------------------------------------------- HC 的 pre、mid
// pre：grid (HC, T) × D / 4（同 q4.cu 的 k_hc_pre）：殘差更新（out 不是 NULL 時 h += out·js，寫回）、r = 1 / RMS、
// hn = (h·r)·norm，inject 的部分和 inj_out[t][s·HC + q] = Σ_{這條流的 k} hn[k]·W_inj[q][s·D + k]（每個 thread 4 個 k 依序 fmaf，
// 再 block 內固定順序加總；下一步的 hc_js 依 s 的順序相加 = 完整的 inject）
__device__ __forceinline__ float hc_js(const float *injp, int q) {
    float t = 0;
#pragma unroll
    for (int s = 0; s < HC; s++) t += injp[s * HC + q];
    return 2.0f / (1.0f + __expf(-t / HC));
}
// Q：h 是區塊 int16（hq [T][HCD]、hs [T][HCD / 32]；一組 32 個 = 8 個 thread）：讀 = (float)q·s；有殘差時寫回前重新量化
// （amax、inv = 32767 / amax、q = clamp(rint(a·inv))、s = amax / 32767，a 換成 q·s 再算 r 與 inject；與 kpf_bf_h2q 同一個式子）
template <bool Q>
__global__ void __launch_bounds__(HD / 4) k_hc_pre(float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj,
                                                   const float *__restrict__ w, const uint16_t *__restrict__ wi, float *__restrict__ rr,
                                                   float *__restrict__ io, short *__restrict__ hq, float *__restrict__ hs) {
    __shared__ float tmp[32], t4[HC][HD / 128];
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wp = tid >> 5;
    const size_t c = (size_t)t * HCD + s * HD + tid * 4;
    float4 a;
    if constexpr (Q) {
        const short4 q = *(const short4 *)(hq + c);
        const float sv = hs[c / 32];
        a = make_float4((float)q.x * sv, (float)q.y * sv, (float)q.z * sv, (float)q.w * sv);
    } else a = *(const float4 *)(h + c);
    if (out) {
        const float js = hc_js(inj + t * HC * HC, s);
        const float4 o = *(const float4 *)(out + (size_t)t * HD + tid * 4);
        a.x = __fmaf_rn(o.x, js, a.x); a.y = __fmaf_rn(o.y, js, a.y); a.z = __fmaf_rn(o.z, js, a.z); a.w = __fmaf_rn(o.w, js, a.w);
        if constexpr (Q) {
            float am = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
            // 非有限值：這組 q = 0、s = NaN（還原是 NaN，eng_nf_scan 照樣抓得到）
            const bool fin = isfinite(a.x) && isfinite(a.y) && isfinite(a.z) && isfinite(a.w);
            const bool bad = (__ballot_sync(0xffffffffu, !fin) >> (lane & ~7)) & 0xffu;
            const float inv = am > 0.f && !bad ? 32767.f / am : 0.f, sv = bad ? __int_as_float(0x7fc00000) : am / 32767.f;
            const float q0 = fminf(fmaxf(rintf(a.x * inv), -32767.f), 32767.f), q1 = fminf(fmaxf(rintf(a.y * inv), -32767.f), 32767.f);
            const float q2 = fminf(fmaxf(rintf(a.z * inv), -32767.f), 32767.f), q3 = fminf(fmaxf(rintf(a.w * inv), -32767.f), 32767.f);
            *(short4 *)(hq + c) = make_short4((short)q0, (short)q1, (short)q2, (short)q3);
            if ((tid & 7) == 0) hs[c / 32] = sv;
            a = make_float4(q0 * sv, q1 * sv, q2 * sv, q3 * sv);
        } else *(float4 *)(h + c) = a;
    }
    const float r = rsqrtf(kops::block_sum(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w, tmp) / HD + KOPS_EPS);
    if (tid == 0) rr[t * HC + s] = r;
    if (!wi) return;
    const float4 wv = *(const float4 *)(w + s * HD + tid * 4);
    const float v[4] = {__fmul_rn(__fmul_rn(a.x, r), wv.x), __fmul_rn(__fmul_rn(a.y, r), wv.y), __fmul_rn(__fmul_rn(a.z, r), wv.z),
                        __fmul_rn(__fmul_rn(a.w, r), wv.w)};
    float pq[HC];
#pragma unroll
    for (int q = 0; q < HC; q++) {
        const uint2 u = __ldg((const uint2 *)(wi + (size_t)q * HCD + s * HD + tid * 4));
        float d = __fmul_rn(v[0], kops::bf_lo(u.x));
        d = __fmaf_rn(v[1], kops::bf_hi(u.x), d);
        d = __fmaf_rn(v[2], kops::bf_lo(u.y), d);
        pq[q] = kops::warp_sum(__fmaf_rn(v[3], kops::bf_hi(u.y), d));
    }
    if (lane == 0)
#pragma unroll
        for (int q = 0; q < HC; q++) t4[q][wp] = pq[q];
    __syncthreads();
    if (tid < HC) {
        float sum = 0.f;
#pragma unroll
        for (int k = 0; k < HD / 128; k++) sum += t4[tid][k];
        io[t * HC * HC + s * HC + tid] = sum;
    }
}
// mid：v[t][j] = silu(((p0 + p1) + p2) + p3) / HC)（p_s = down 第 s 份的部分和）
__global__ void k_hc_mid(int T, const float *__restrict__ tp, size_t ps, float *__restrict__ v) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)T * LR) return;
    float t = tp[i];
#pragma unroll
    for (int s = 1; s < HC; s++) t += tp[i + s * ps];
    v[i] = kops::silu(t / HC);
}

// mid2：同 k_hc_mid，v 直接拆成 hi = bf16_rn(v)、lo = bf16_rn(v − hi)（= split2，給 k_up3）：vh [T][LR]、vl [T][LR]
__global__ void k_hc_mid2(int T, const float *__restrict__ tp, size_t ps, uint16_t *__restrict__ vh) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (2 * i >= (long)T * LR) return;
    float2 t = *(const float2 *)(tp + 2 * i);
#pragma unroll
    for (int s = 1; s < HC; s++) {
        const float2 u = *(const float2 *)(tp + 2 * i + s * ps);
        t.x += u.x, t.y += u.y;
    }
    uint32_t hi, lo;
    split2(kops::silu(t.x / HC), kops::silu(t.y / HC), hi, lo);
    *(uint32_t *)(vh + 2 * i) = hi;
    *(uint32_t *)(vh + (size_t)T * LR + 2 * i) = lo;
}

// 區塊 int16 的 h 與 FP32 互轉（8 個 thread 一組 32 個）：q = clamp(rint(h·(32767 / amax)))、s = amax / 32767（amax = 0：q = s = 0；
// 非有限值：q = 0、s = NaN）；還原 (float)q·s
__global__ void k_h2q(long n32, const float *__restrict__ h, short *__restrict__ hq, float *__restrict__ hs) {
    const long g = (long)blockIdx.x * (blockDim.x / 8) + (threadIdx.x >> 3);
    if (g >= n32) return; // 8 個 thread 一組（同一個 warp 裡對齊），整組一起 return
    const float4 a = *(const float4 *)(h + g * 32 + (threadIdx.x & 7) * 4);
    float am = fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w)));
    const unsigned m = __match_any_sync(__activemask(), g);
    am = fmaxf(am, __shfl_xor_sync(m, am, 1));
    am = fmaxf(am, __shfl_xor_sync(m, am, 2));
    am = fmaxf(am, __shfl_xor_sync(m, am, 4));
    const bool fin = isfinite(a.x) && isfinite(a.y) && isfinite(a.z) && isfinite(a.w);
    const bool bad = (__ballot_sync(m, !fin) >> (threadIdx.x & 24)) & 0xffu;
    const float inv = am > 0.f && !bad ? 32767.f / am : 0.f;
    *(short4 *)(hq + g * 32 + (threadIdx.x & 7) * 4) =
        make_short4((short)fminf(fmaxf(rintf(a.x * inv), -32767.f), 32767.f), (short)fminf(fmaxf(rintf(a.y * inv), -32767.f), 32767.f),
                    (short)fminf(fmaxf(rintf(a.z * inv), -32767.f), 32767.f), (short)fminf(fmaxf(rintf(a.w * inv), -32767.f), 32767.f));
    if ((threadIdx.x & 7) == 0) hs[g] = bad ? __int_as_float(0x7fc00000) : am / 32767.f;
}
__global__ void k_q2h(long n32, const short *__restrict__ hq, const float *__restrict__ hs, float *__restrict__ h) {
    const long g = (long)blockIdx.x * (blockDim.x / 8) + (threadIdx.x >> 3);
    if (g >= n32) return;
    const short4 q = *(const short4 *)(hq + g * 32 + (threadIdx.x & 7) * 4);
    const float sv = hs[g];
    *(float4 *)(h + g * 32 + (threadIdx.x & 7) * 4) = make_float4((float)q.x * sv, (float)q.y * sv, (float)q.z * sv, (float)q.w * sv);
}

} // namespace kbf

using namespace kbf;

extern "C" void kpf_bf_path(int path) { kbf::bf_path = path; }

extern "C" int kpf_bf_gemm(kpf_stream s, int T, int K, const float *x, int ldx, const void *W, int N, float *y, int ldy) {
    if (T < 1 || K < 64 || K % 64 || ldx < K || ldx % 4 || N < 2 || N % 2 || ldy < N || ldy % 2 || (((uintptr_t)x | (uintptr_t)W) & 15) ||
        ((uintptr_t)y & 7))
        return KPF_EARG;
    Args p = {};
    p.A = x, p.lda = ldx, p.W = (const uint16_t *)W, p.N = N, p.K = K, p.T = T, p.y = y, p.ldy = ldy, p.S = 1;
    return gemm<TR_ID>((cudaStream_t)s, p);
}

extern "C" size_t kpf_bf_hc_ws_bytes(int T) { return (size_t)HC * T * LR * 4 + (size_t)T * LR * 4; }

extern "C" int kpf_bf_hc_pre(kpf_stream s, int T, float *h, const float *out, const float *inj, const float *norm, const void *w_inject, float *r,
                             float *inj_out) {
    if (T < 1 || !h || !norm || !r || (out && !inj) || (w_inject && (!inj_out || inj_out == inj)) || (((uintptr_t)h | (uintptr_t)w_inject) & 15))
        return KPF_EARG;
    k_hc_pre<false><<<dim3(HC, T), HD / 4, 0, (cudaStream_t)s>>>(h, out, inj, norm, (const uint16_t *)w_inject, r, inj_out, nullptr, nullptr);
    return (int)cudaGetLastError();
}

extern "C" int kpf_bf_hc_down(kpf_stream s, int T, const float *h, const float *r, const float *norm, const void *w_down, void *ws) {
    if (T < 1 || !h || !r || !norm || !ws || (((uintptr_t)h | (uintptr_t)w_down | (uintptr_t)ws) & 15)) return KPF_EARG;
    Args p = {};
    p.A = h, p.lda = HCD, p.r = r, p.nw = norm, p.W = (const uint16_t *)w_down, p.N = LR, p.K = HCD, p.T = T;
    p.y = (float *)ws, p.ldy = LR, p.ps = (size_t)T * LR, p.S = HC;
    return gemm<TR_HN>((cudaStream_t)s, p);
}

extern "C" int kpf_bf_hc_mid(kpf_stream s, int T, void *ws) {
    if (T < 1 || !ws || ((uintptr_t)ws & 15)) return KPF_EARG;
    const size_t ps = (size_t)T * LR;
    const long n = (long)T * LR;
    k_hc_mid<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)s>>>(T, (const float *)ws, ps, (float *)ws + HC * ps);
    return (int)cudaGetLastError();
}

extern "C" int kpf_bf_hc_mid_hq(kpf_stream s, int T, void *ws) {
    if (T < 1 || !ws || ((uintptr_t)ws & 15)) return KPF_EARG;
    const size_t ps = (size_t)T * LR;
    const long n = (long)T * LR;
    k_hc_mid2<<<(unsigned)((n / 2 + 255) / 256), 256, 0, (cudaStream_t)s>>>(T, (const float *)ws, ps, (uint16_t *)((float *)ws + HC * ps));
    return (int)cudaGetLastError();
}

extern "C" int kpf_bf_hc_up(kpf_stream s, int T, const void *ws, const void *w_up, const float *h, const float *r, const float *norm, float *x) {
    if (T < 1 || !ws || !h || !r || !norm || !x || (((uintptr_t)ws | (uintptr_t)w_up | (uintptr_t)x) & 15)) return KPF_EARG;
    Args p = {};
    p.A = (const float *)ws + (size_t)HC * T * LR, p.lda = LR, p.W = (const uint16_t *)w_up, p.N = HCD, p.K = LR, p.T = T, p.S = 1;
    p.h = h, p.r = r, p.nw = norm, p.x = x;
    return launch<GB, TR_ID, EP_MIX>((cudaStream_t)s, p);
}

extern "C" int kpf_bf_hc_up_q(kpf_stream s, int T, const void *ws, const void *w_up, const float *h, const float *r, const float *norm, float *x,
                              int8_t *q1, int8_t *q2, void *sc) {
    if (!q2) return KPF_EARG;
    return kpf_bf_hc_up_q2(s, T, ws, w_up, h, r, norm, x, q1, q2, sc, nullptr, nullptr);
}
// q2 = NULL：不寫兩片；q1s 不是 NULL：另寫單片到 q1s / scs（q4mm.cuh 的 qa4_one）
extern "C" int kpf_bf_hc_up_q2(kpf_stream s, int T, const void *ws, const void *w_up, const float *h, const float *r, const float *norm, float *x,
                               int8_t *q1, int8_t *q2, void *sc, int8_t *q1s, void *scs) {
    if (T < 1 || !ws || !h || !r || !norm || !x || (!q2 && !q1s) || (q2 && (!q1 || !sc)) || (q1s && !scs) ||
        (((uintptr_t)ws | (uintptr_t)w_up | (uintptr_t)x | (uintptr_t)h) & 15) || (((uintptr_t)q1 | (uintptr_t)q2 | (uintptr_t)sc | (uintptr_t)q1s | (uintptr_t)scs) & 7))
        return KPF_EARG;
    Args p = {};
    p.A = (const float *)ws + (size_t)HC * T * LR, p.lda = LR, p.W = (const uint16_t *)w_up, p.N = HCD, p.K = LR, p.T = T, p.S = 1;
    p.h = h, p.r = r, p.nw = norm, p.x = x, p.q1 = q1, p.q2 = q2, p.sc = (float2 *)sc, p.q1s = q1s, p.scs = (float2 *)scs;
    return launch<GU, TR_ID, EP_MIX, MX_QX>((cudaStream_t)s, p);
}

// ---------------------------------------------------------------- 區塊 int16 的 h（h-i16）
extern "C" int kpf_bf_h2q(kpf_stream s, long n, const float *h, short *hq, float *hs) {
    if (n < 32 || n % 32 || ((uintptr_t)h & 15) || ((uintptr_t)hq & 7)) return KPF_EARG;
    k_h2q<<<(unsigned)((n / 32 + 31) / 32), 256, 0, (cudaStream_t)s>>>(n / 32, h, hq, hs);
    return (int)cudaGetLastError();
}
extern "C" int kpf_bf_q2h(kpf_stream s, long n, const short *hq, const float *hs, float *h) {
    if (n < 32 || n % 32 || ((uintptr_t)h & 15) || ((uintptr_t)hq & 7)) return KPF_EARG;
    k_q2h<<<(unsigned)((n / 32 + 31) / 32), 256, 0, (cudaStream_t)s>>>(n / 32, hq, hs, h);
    return (int)cudaGetLastError();
}
extern "C" int kpf_bf_hc_pre_hq(kpf_stream s, int T, short *hq, float *hs, const float *out, const float *inj, const float *norm, const void *w_inject,
                                float *r, float *inj_out) {
    if (T < 1 || !hq || !hs || !norm || !r || (out && !inj) || (w_inject && (!inj_out || inj_out == inj)) || (((uintptr_t)hq | (uintptr_t)w_inject) & 15))
        return KPF_EARG;
    k_hc_pre<true><<<dim3(HC, T), HD / 4, 0, (cudaStream_t)s>>>(nullptr, out, inj, norm, (const uint16_t *)w_inject, r, inj_out, hq, hs);
    return (int)cudaGetLastError();
}
extern "C" int kpf_bf_hc_down_hq(kpf_stream s, int T, const short *hq, const float *hs, const float *r, const float *norm, const void *w_down, void *ws) {
    if (T < 1 || !hq || !hs || !r || !norm || !ws || (((uintptr_t)hq | (uintptr_t)w_down | (uintptr_t)ws) & 15)) return KPF_EARG;
    Args p = {};
    if (((uintptr_t)norm | (uintptr_t)r) & 15) return KPF_EARG; // norm、r 用 16 位元組的 cp.async
    p.hq = hq, p.hs = hs, p.lda = HCD, p.r = r, p.nw = norm, p.W = (const uint16_t *)w_down, p.N = LR, p.K = HCD, p.T = T;
    p.y = (float *)ws, p.ldy = LR, p.ps = (size_t)T * LR, p.S = HC;
    return T > 384 ? launch_dn3((cudaStream_t)s, p) : gemm<TR_HQ>((cudaStream_t)s, p);
}
extern "C" int kpf_bf_hc_up_hq(kpf_stream s, int T, const void *ws, const void *w_up, const short *hq, const float *hs, const float *r, const float *norm,
                               float *x) {
    if (T < 1 || !ws || !hq || !hs || !r || !norm || !x || (((uintptr_t)ws | (uintptr_t)w_up | (uintptr_t)x) & 15)) return KPF_EARG;
    Args p = {};
    p.A = (const float *)ws + (size_t)HC * T * LR, p.lda = LR, p.W = (const uint16_t *)w_up, p.N = HCD, p.K = LR, p.T = T, p.S = 1;
    if (((uintptr_t)norm | (uintptr_t)r) & 15) return KPF_EARG;
    p.hq = hq, p.hs = hs, p.r = r, p.nw = norm, p.x = x;
    return launch_up3<false>((cudaStream_t)s, p);
}
extern "C" int kpf_bf_hc_up_hq_q(kpf_stream s, int T, const void *ws, const void *w_up, const short *hq, const float *hs, const float *r,
                                 const float *norm, float *x, int8_t *q1, int8_t *q2, void *sc) {
    if (!q2) return KPF_EARG;
    return kpf_bf_hc_up_hq_q2(s, T, ws, w_up, hq, hs, r, norm, x, q1, q2, sc, nullptr, nullptr);
}
extern "C" int kpf_bf_hc_up_hq_q2(kpf_stream s, int T, const void *ws, const void *w_up, const short *hq, const float *hs, const float *r,
                                  const float *norm, float *x, int8_t *q1, int8_t *q2, void *sc, int8_t *q1s, void *scs) {
    if (T < 1 || !ws || !hq || !hs || !r || !norm || !x || (!q2 && !q1s) || (q2 && (!q1 || !sc)) || (q1s && !scs) ||
        (((uintptr_t)ws | (uintptr_t)w_up | (uintptr_t)x | (uintptr_t)hq) & 15) || (((uintptr_t)q1 | (uintptr_t)q2 | (uintptr_t)sc | (uintptr_t)q1s | (uintptr_t)scs) & 7))
        return KPF_EARG;
    Args p = {};
    p.A = (const float *)ws + (size_t)HC * T * LR, p.lda = LR, p.W = (const uint16_t *)w_up, p.N = HCD, p.K = LR, p.T = T, p.S = 1;
    if (((uintptr_t)norm | (uintptr_t)r) & 15) return KPF_EARG;
    p.hq = hq, p.hs = hs, p.r = r, p.nw = norm, p.x = x, p.q1 = q1, p.q2 = q2, p.sc = (float2 *)sc, p.q1s = q1s, p.scs = (float2 *)scs;
    return launch_up3<true>((cudaStream_t)s, p);
}
