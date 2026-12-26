// kpf：GGUF Q8_0 dense GEMM 的「預先排好的權重複本」版（dense 原型；數值同 kpf_q4_gemm 的 Q8_0，逐位元）。
//
// 權重複本（pk）：每 128 列 × 每步（64 個 K）一塊 WT = 8704 位元組，依 (列塊, 步) 連續存：
//   - payload 128 列 × 64 位元組：每列 4 個 16 位元組格，邏輯格 q（c = q >> 1 是 k32 段、h = q & 1）的第 4t + i 個位元組
//     = 原本這步第 32c + 8t + 4h + i 個 int8（t、i < 4）＝ ldmatrix 讀出來直接是 B 片段（q4mm.cuh 主迴圈重排後的順序）；
//     存在實體格 q ^ ((r >> 1) & 3)（r = 列塊內的列）：ldmatrix 的 8 列不撞 bank，同 activation 的 XOR
//   - d：128 列 × 2 個 fp16（這步的區塊 0、1），接在 payload 後面
//   N 補到 128 的倍數（補的列全 0）。大小 = ceil(N/128)·128 × K/64 × 68 = 與 Q8_0 原檔相同（N 是 128 的倍數時）
// 主迴圈不再重排權重；數值（每個區塊的整數和、fl、d、xs、fmaf 的順序）與 q4mm.cuh mainloop<Q8> 完全相同。
//   v1：同現行結構（512 thread、cp.async 三級、每步 __syncthreads），只拿掉重排
//   v2：搬運 warp（TMA：activation 兩片 + scale 用 2D tensor map、權重用 1D bulk）＋ 16 個計算 warp，mbarrier full/empty 交接，
//       不做全體同步；CTA 常駐（grid = SM 數），連續 tile 之間環不排空
#include "kpf_q4.h"
#include "q4mm.cuh"
#include <cuda.h>
#include <stdlib.h>
#include <type_traits>
#include <string.h>

namespace kq8p {
using namespace kq8;

constexpr int PB = 128, WPL = PB * 64, WDB = PB * 4, WT = WPL + WDB; // 8704
constexpr int GMP = 4;                                               // token tile 分組（同 GM_Q8）

__device__ __forceinline__ unsigned sa32(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }

// ---------------------------------------------------------------- 打包
__global__ void k_pack(const uint8_t *__restrict__ W, size_t rb, int N, int ns, uint8_t *__restrict__ pk) {
    const int rt = blockIdx.x / ns, j = blockIdx.x % ns, r = threadIdx.x, n = rt * PB + r;
    uint8_t *t = pk + ((size_t)rt * ns + j) * WT;
    uint8_t b[68];
    if (n < N) {
        const uint8_t *s = W + (size_t)n * rb + (size_t)j * 68;
        for (int i = 0; i < 68; i++) b[i] = s[i];
    } else
        for (int i = 0; i < 68; i++) b[i] = 0;
    for (int q = 0; q < 4; q++) {
        const int c = q >> 1, h = q & 1;
        uint8_t o[16];
        for (int tt = 0; tt < 4; tt++)
            for (int i = 0; i < 4; i++) o[4 * tt + i] = b[2 + 34 * c + 8 * tt + 4 * h + i];
        uint8_t *d = t + r * 64 + ((q ^ ((r >> 1) & 3)) << 4);
        for (int i = 0; i < 16; i++) d[i] = o[i];
    }
    uint8_t *dd = t + WPL + r * 4;
    dd[0] = b[0], dd[1] = b[1], dd[2] = b[34], dd[3] = b[35];
}

// ---------------------------------------------------------------- 一步的計算（warp tile 32 token × 32 列，MW = 2）
// A1、A2：activation 兩片 [128][64]（XOR 格）；SC：第 i 列的 scale 在 SC + i·scst + sco；WP / WD：這步權重的 payload / d
struct NoRel {
    __device__ void operator()() const {}
};
// rel：這步最後一次讀 shared（最後一個 m16 的第二片 A）的 mma 發出之後呼叫（提早釋放 stage；sv 先全部讀好）
template <int MW, int NW = 4, class REL = NoRel>
__device__ __forceinline__ void step(const uint8_t *A1, const uint8_t *A2, const uint8_t *SC, int scst, int sco, const uint8_t *WP, const uint8_t *WD, int wm,
                                     int wn, int lane, float (&acc)[MW][NW][4], const REL &rel = REL()) {
    constexpr bool ER = !std::is_same<REL, NoRel>::value;
    const int gq = lane >> 2, tq = lane & 3;
    uint32_t bf[NW][2][2];
#pragma unroll
    for (int nt = 0; nt < NW; nt++) {
        const int r = wn * 8 * NW + nt * 8 + (lane & 7);
        kmma::ldsm_x4(bf[nt][0][0], bf[nt][0][1], bf[nt][1][0], bf[nt][1][1], WP + r * 64 + (((lane >> 3) ^ ((r >> 1) & 3)) << 4));
    }
    float dv[NW][2][2]; // [nt][e][c]
#pragma unroll
    for (int nt = 0; nt < NW; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const float2 f = __half22float2(*(const __half2 *)(WD + (wn * 8 * NW + nt * 8 + 2 * tq + e) * 4));
            dv[nt][e][0] = f.x;
            dv[nt][e][1] = f.y;
        }
    float svs[MW][2];
    if constexpr (ER) {
#pragma unroll
        for (int mt = 0; mt < MW; mt++)
#pragma unroll
            for (int h = 0; h < 2; h++) svs[mt][h] = *(const float *)(SC + (wm * 16 * MW + mt * 16 + gq + 8 * h) * scst + sco);
    }
#pragma unroll
    for (int mt = 0; mt < MW; mt++) {
        float u[NW][4];
#pragma unroll
        for (int c = 0; c < 2; c++) {
            int ia[NW][4];
#pragma unroll
            for (int nt = 0; nt < NW; nt++) ia[nt][0] = ia[nt][1] = ia[nt][2] = ia[nt][3] = 0;
#pragma unroll
            for (int sl = 0; sl < 2; sl++) {
                if (sl) {
#pragma unroll
                    for (int nt = 0; nt < NW; nt++)
#pragma unroll
                        for (int i = 0; i < 4; i++) ia[nt][i] *= 254;
                }
                const int r = wm * 16 * MW + mt * 16 + (lane & 15), cc = 2 * c + (lane >> 4);
                uint32_t af[4];
                kmma::ldsm_x4(af[0], af[1], af[2], af[3], (sl ? A2 : A1) + r * KS + ((cc ^ ((r >> 1) & 3)) << 4));
#pragma unroll
                for (int nt = 0; nt < NW; nt++) mma_ss(ia[nt], af, bf[nt][c][0], bf[nt][c][1]);
                if constexpr (ER)
                    if (mt == MW - 1 && c == 1 && sl == 1) rel();
            }
#pragma unroll
            for (int nt = 0; nt < NW; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++)
                    u[nt][i] = c ? fmaf((float)ia[nt][i], dv[nt][i & 1][1], u[nt][i]) : __fmul_rn((float)ia[nt][i], dv[nt][i & 1][0]);
        }
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const float sv = ER ? svs[mt][h] : *(const float *)(SC + (wm * 16 * MW + mt * 16 + gq + 8 * h) * scst + sco);
#pragma unroll
            for (int nt = 0; nt < NW; nt++)
#pragma unroll
                for (int e = 0; e < 2; e++) acc[mt][nt][2 * h + e] = fmaf(u[nt][2 * h + e], sv, acc[mt][nt][2 * h + e]);
        }
    }
}

// 同 step，但 G 個 m16 一組：先發這組全部 (m16, k32 段, n8) 的第一片 mma，再一起 ×254，再發第二片，最後收尾。
// 每個元素的整數和、fl、d、xs、fmaf 的順序與 step 相同（逐位元），只是讓獨立的 mma 鏈多一些、相依等待少一些
template <int MW, int NW, int G>
__device__ __forceinline__ void stepg(const uint8_t *A1, const uint8_t *A2, const uint8_t *SC, int scst, int sco, const uint8_t *WP, const uint8_t *WD, int wm,
                                      int wn, int lane, float (&acc)[MW][NW][4]) {
    const int gq = lane >> 2, tq = lane & 3;
    uint32_t bf[NW][2][2];
#pragma unroll
    for (int nt = 0; nt < NW; nt++) {
        const int r = wn * 8 * NW + nt * 8 + (lane & 7);
        kmma::ldsm_x4(bf[nt][0][0], bf[nt][0][1], bf[nt][1][0], bf[nt][1][1], WP + r * 64 + (((lane >> 3) ^ ((r >> 1) & 3)) << 4));
    }
    float dv[NW][2][2];
#pragma unroll
    for (int nt = 0; nt < NW; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const float2 f = __half22float2(*(const __half2 *)(WD + (wn * 8 * NW + nt * 8 + 2 * tq + e) * 4));
            dv[nt][e][0] = f.x;
            dv[nt][e][1] = f.y;
        }
#pragma unroll
    for (int mg = 0; mg < MW; mg += G) {
        int ia[G][2][NW][4];
#pragma unroll
        for (int m = 0; m < G; m++)
#pragma unroll
            for (int c = 0; c < 2; c++)
#pragma unroll
                for (int nt = 0; nt < NW; nt++) ia[m][c][nt][0] = ia[m][c][nt][1] = ia[m][c][nt][2] = ia[m][c][nt][3] = 0;
#pragma unroll
        for (int sl = 0; sl < 2; sl++) {
            if (sl) {
#pragma unroll
                for (int m = 0; m < G; m++)
#pragma unroll
                    for (int c = 0; c < 2; c++)
#pragma unroll
                        for (int nt = 0; nt < NW; nt++)
#pragma unroll
                            for (int i = 0; i < 4; i++) ia[m][c][nt][i] *= 254;
            }
#pragma unroll
            for (int m = 0; m < G; m++)
#pragma unroll
                for (int c = 0; c < 2; c++) {
                    const int r = wm * 16 * MW + (mg + m) * 16 + (lane & 15), cc = 2 * c + (lane >> 4);
                    uint32_t af[4];
                    kmma::ldsm_x4(af[0], af[1], af[2], af[3], (sl ? A2 : A1) + r * KS + ((cc ^ ((r >> 1) & 3)) << 4));
#pragma unroll
                    for (int nt = 0; nt < NW; nt++) mma_ss(ia[m][c][nt], af, bf[nt][c][0], bf[nt][c][1]);
                }
        }
#pragma unroll
        for (int m = 0; m < G; m++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const float sv = *(const float *)(SC + (wm * 16 * MW + (mg + m) * 16 + gq + 8 * h) * scst + sco);
#pragma unroll
                for (int nt = 0; nt < NW; nt++)
#pragma unroll
                    for (int e = 0; e < 2; e++) {
                        const int i = 2 * h + e;
                        float u = __fmul_rn((float)ia[m][0][nt][i], dv[nt][e][0]);
                        u = fmaf((float)ia[m][1][nt][i], dv[nt][e][1], u);
                        acc[mg + m][nt][i] = fmaf(u, sv, acc[mg + m][nt][i]);
                    }
            }
    }
}

// tile 編號 → (m0, n0)：同 k_gemm 的分組（GMP 個 token tile 一組，組內 token 先走）
__device__ __forceinline__ void tmap(int w, int nM, int nN, int &m0, int &n0, int gm = GMP) {
    const int per = gm * nN, grp = w / per, m0t = grp * gm, gs = nM - m0t < gm ? nM - m0t : gm;
    m0 = (m0t + (w % per) % gs) * PB;
    n0 = ((w % per) / gs) * PB;
}

template <int MODE, int MW, int NW = 4>
__device__ __forceinline__ void epi(const float (&acc)[MW][NW][4], int m0, int n0, int T, float *__restrict__ y, int ldy, const float *__restrict__ g, int wm, int wn,
                                    int lane) {
    const int gq = lane >> 2, tq = lane & 3;
#pragma unroll
    for (int mt = 0; mt < MW; mt++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int t = m0 + wm * 16 * MW + mt * 16 + gq + 8 * h;
            if (t >= T) continue;
            float *yr = y + (size_t)t * ldy + n0;
            const float gv = MODE == KPF_GM_ROWS ? g[t] : 1.f;
#pragma unroll
            for (int nt = 0; nt < NW; nt++) {
                const int c = wn * 8 * NW + nt * 8 + 2 * tq;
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

// ---------------------------------------------------------------- v1：cp.async 三級、每步 __syncthreads（只拿掉重排）
constexpr int V1_NT = 512, V1_NS = 3, V1_A = PB * 64, V1_SC = PB * 8, V1_STG = 2 * V1_A + V1_SC + WT; // 26112
constexpr int V1_SMEM = 128 + V1_NS * V1_STG;
template <int MODE>
__global__ void __launch_bounds__(V1_NT, 1) k_v1(const int8_t *__restrict__ q1, const int8_t *__restrict__ q2, const float2 *__restrict__ sc, int T, int K,
                                                const uint8_t *__restrict__ pk, int N, float *__restrict__ y, int ldy, const float *__restrict__ g) {
    extern __shared__ uint8_t smraw[];
    uint8_t *sm = smraw + ((128 - (sa32(smraw) & 127)) & 127);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3;
    const int nM = (T + PB - 1) / PB, nN = N / PB, ns = K / 64, kg = K / 64;
    int m0, n0;
    tmap(blockIdx.x, nM, nN, m0, n0);
    const uint8_t *wsrc = pk + (size_t)(n0 / PB) * ns * WT;
    const int ra = tid >> 2, ca = tid & 3;
    const bool av = m0 + ra < T;
    const size_t ao = av ? (size_t)(m0 + ra) * K + ca * 16 : 0;
    const int ad = ra * 64 + ((ca ^ ((ra >> 1) & 3)) << 4);
    const bool sv = tid < PB && m0 + tid < T;
    const float2 *scp = sc + (sv ? (size_t)(m0 + tid) * kg : 0);
    auto issue = [&](int j, uint8_t *st) {
        kmma::cp16(st + ad, q1 + ao + (av ? j * 64 : 0), av ? 16 : 0);
        kmma::cp16(st + V1_A + ad, q2 + ao + (av ? j * 64 : 0), av ? 16 : 0);
        if (tid < PB) kmma::cp8(st + 2 * V1_A + tid * 8, scp + (sv ? j : 0), sv ? 8 : 0);
        const uint8_t *ws = wsrc + (size_t)j * WT;
        uint8_t *wd = st + 2 * V1_A + V1_SC;
        kmma::cp16(wd + tid * 16, ws + tid * 16);
        if (tid < WT / 16 - V1_NT) kmma::cp16(wd + (V1_NT + tid) * 16, ws + (V1_NT + tid) * 16);
    };
    float acc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; mt++)
#pragma unroll
        for (int nt = 0; nt < 4; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
#pragma unroll
    for (int q = 0; q < V1_NS - 1; q++) {
        if (q < ns) issue(q, sm + q * V1_STG);
        kmma::cp_commit();
    }
    for (int j = 0; j < ns; j++) {
        uint8_t *st = sm + (j % V1_NS) * V1_STG;
        kmma::cp_wait<V1_NS - 2>();
        __syncthreads();
        {
            const int jn = j + V1_NS - 1;
            if (jn < ns) issue(jn, sm + (jn % V1_NS) * V1_STG);
            kmma::cp_commit();
        }
        step<2>(st, st + V1_A, st + 2 * V1_A, 8, 0, st + 2 * V1_A + V1_SC, st + 2 * V1_A + V1_SC + WPL, wm, wn, lane, acc);
    }
    kmma::cp_wait<0>();
    epi<MODE, 2>(acc, m0, n0, T, y, ldy, g, wm, wn, lane);
}

// ---------------------------------------------------------------- v2：TMA ＋ mbarrier、搬運 warp ＋ 16 個計算 warp、常駐 CTA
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
__device__ __forceinline__ void bulk1(void *dst, const void *src, int bytes, uint64_t *b) {
    asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(sa32(dst)), "l"(src), "r"(bytes), "r"(sa32(b))
                 : "memory");
}

struct PkArgs {
    CUtensorMap ta1, ta2, tsc;
    const uint8_t *pk;
    float *y;
    const float *g;
    int T, K, N, ldy, gm;
};
// PR（一對）：兩個同形狀的權重（N、K 相同）吃同一份 activation、一次 launch（k_v2 / k_o1 的 PR；kpf_q8pk_gemm2）。N tile 的編號接在一起：
// 前 N / 128 個是 pk → y，後 N / 128 個是 pk2 → y2。每個 tile 的計算不變，只是常駐 CTA 分到的 tile 變成兩倍（尾波較滿）
template <class A> struct Pair : A {
    const uint8_t *pk2;
    float *y2;
};
template <class A, bool PR> using ArgOf = std::conditional_t<PR, Pair<A>, A>;
// tile 起點 n0 → 這個 tile 的權重；PR 時 n0 改成在自己那個權重裡的位置
template <bool PR, class A> __device__ __forceinline__ const uint8_t *tile_w(const A &a, int ns, int &n0, float *&y) {
    const uint8_t *pk = a.pk;
    y = a.y;
    if constexpr (PR)
        if (n0 >= a.N) n0 -= a.N, pk = a.pk2, y = a.y2;
    return pk + (size_t)(n0 / PB) * ns * WT;
}
// CW 個計算 warp（warp tile 16·MW token × 8·NW 列；WN = 128 / (8·NW) 個 warp 排列方向、WM = CW / WN 個 token 方向）
// ＋ 1 個搬運 warpgroup（4 warp，只有第一個 warp 的 lane 0 發 TMA）。setmaxnreg：搬運降到 V2_RP、計算升到 rc<CW>()。
// （17 個 warp 時 ptxas 依 640 thread 配暫存器：上限 96、會 spill → 用整個 warpgroup 搬運＋setmaxnreg）
constexpr int V2_RP = 24, V2_A = PB * 64, V2_SC = PB * 16;
constexpr int V2_OW = 2 * V2_A + V2_SC, V2_TX = V2_OW + WT, V2_STG = (V2_TX + 1023) / 1024 * 1024; // 27648
template <int NS> constexpr int v2_smem() { return 1024 + NS * V2_STG + 16 * NS; }
// setmaxnreg 只能在 CTA 拿到的暫存器池（thread 數 × launch 時的每 thread 數）裡重分：640 thread 時池 = 640 × 96，計算 warp 最多 112
template <int CW> __host__ __device__ constexpr int v2_pool() { return (32 * CW + 128) * ((65536 / (32 * CW + 128)) / 8 * 8); }
template <int CW> __host__ __device__ constexpr int v2_rc() { return ((v2_pool<CW>() - 128 * V2_RP) / (32 * CW)) / 8 * 8 > 240 ? 240 : ((v2_pool<CW>() - 128 * V2_RP) / (32 * CW)) / 8 * 8; }

// 計算 warp 用完一個 stage：這個 stage 是 ldmatrix / ld.shared（generic proxy）讀的，下一輪由 TMA / bulk copy（async proxy）寫，
// 跨 proxy 的 WAR 只靠 mbarrier 不夠 → 每個 lane 先 fence.proxy.async（同 kq_gemm_i8.cu、kq_sxmoe.cuh 的作法），整個 warp 都到了再 arrive
__device__ __forceinline__ void v2_release(uint64_t *b, int lane) {
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) mb_arrive(b);
}
template <int MODE, int NS, int CW, int MW, int NW, int G = 0, int PF = 0, bool ER = false, bool PR = false>
__global__ void __launch_bounds__(32 * CW + 128, 1) k_v2(const __grid_constant__ ArgOf<PkArgs, PR> a) {
    constexpr int WN = 128 / (8 * NW), WM = CW / WN;
    static_assert(WM * WN == CW && WM * 16 * MW == PB, "warp 排法");
    static_assert(!PR || PF == 0, "一對的版本沒有權重預讀");
    extern __shared__ uint8_t smraw[];
    uint8_t *sm = smraw + ((1024 - (sa32(smraw) & 1023)) & 1023);
    uint64_t *fB = (uint64_t *)(sm + NS * V2_STG), *eB = fB + NS;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        for (int i = 0; i < NS; i++) mb_init(fB + i, 1), mb_init(eB + i, CW);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    const int nM = (a.T + PB - 1) / PB, nN = a.N / PB * (PR ? 2 : 1), ns = a.K / 64, ntile = nM * nN;
    if (warp >= CW) { // ---- 搬運
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(V2_RP));
#endif
        if (warp != CW || lane) return;
        int s = 0;
        // PF > 0：權重再往後 PF 步的那一塊（8704 B 連續）先預讀進 L2（pw / pj = 預讀走到的 tile 與步）
        int pw = blockIdx.x, pj = 0;
        const uint8_t *pws = nullptr;
        auto padv = [&]() {
            if (pw >= ntile) return;
            if (pj == 0) {
                int pm, pn;
                tmap(pw, nM, nN, pm, pn, a.gm);
                pws = a.pk + (size_t)(pn / PB) * ns * WT;
            }
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(pws + (size_t)pj * WT), "r"(WT) : "memory");
            if (++pj == ns) pj = 0, pw += gridDim.x;
        };
        if constexpr (PF > 0)
            for (int k = 0; k < PF; k++) padv();
        for (int w = blockIdx.x; w < ntile; w += gridDim.x) {
            int m0, n0;
            tmap(w, nM, nN, m0, n0, a.gm);
            float *y;
            const uint8_t *ws = tile_w<PR>(a, ns, n0, y);
            for (int j = 0; j < ns; j++, s++) {
                const int st = s % NS;
                if constexpr (PF > 0) padv();
                mb_wait(eB + st, ((s / NS) & 1) ^ 1);
                uint8_t *d = sm + st * V2_STG;
                mb_expect(fB + st, V2_TX);
                tma2(d, &a.ta1, 64 * j, m0, fB + st);
                tma2(d + V2_A, &a.ta2, 64 * j, m0, fB + st);
                tma2(d + 2 * V2_A, &a.tsc, 16 * (j >> 1), m0, fB + st);
                bulk1(d + V2_OW, ws + (size_t)j * WT, WT, fB + st);
            }
        }
        return;
    }
    // ---- 計算
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(v2_rc<CW>()));
#endif
    const int wm = warp / WN, wn = warp % WN;
    float acc[MW][NW][4];
    int s = 0;
    for (int w = blockIdx.x; w < ntile; w += gridDim.x) {
        int m0, n0;
        tmap(w, nM, nN, m0, n0, a.gm);
#pragma unroll
        for (int mt = 0; mt < MW; mt++)
#pragma unroll
            for (int nt = 0; nt < NW; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
        for (int j = 0; j < ns; j++, s++) {
            const int st = s % NS;
            mb_wait(fB + st, (s / NS) & 1);
            const uint8_t *d = sm + st * V2_STG;
            if constexpr (ER) {
                // 最後一次讀 shared 之後就釋放這個 stage（整個 warp 都發完才 arrive）
                step<MW, NW>(d, d + V2_A, d + 2 * V2_A, 16, (j & 1) * 8, d + V2_OW, d + V2_OW + WPL, wm, wn, lane, acc, [&]() {
                    v2_release(eB + st, lane);
                });
            } else {
                if constexpr (G == 0) step<MW, NW>(d, d + V2_A, d + 2 * V2_A, 16, (j & 1) * 8, d + V2_OW, d + V2_OW + WPL, wm, wn, lane, acc);
                else stepg<MW, NW, G>(d, d + V2_A, d + 2 * V2_A, 16, (j & 1) * 8, d + V2_OW, d + V2_OW + WPL, wm, wn, lane, acc);
                v2_release(eB + st, lane);
            }
        }
        float *y;
        tile_w<PR>(a, ns, n0, y);
        epi<MODE, MW, NW>(acc, m0, n0, a.T, y, a.ldy, a.g, wm, wn, lane);
    }
}

// ---------------------------------------------------------------- 單片 activation（kpf_q4a 的 q2 = NULL；kpf_q4.h、q4mm.cuh 的 qa4_one）
// 結構同 k_v2（搬運 warpgroup ＋ 8 個計算 warp、TMA＋mbarrier、常駐 CTA），stage = A 一片 8 KB + scale 2 KB + 權重 8.5 KB（19 KB，NS 級）。
// 每個 (m16, k32, n8) 一次 mma；每個 Q8_0 區塊 b 依 K 的順序 acc = fmaf(fl(Σ q·w)·d_b, s_b, acc)（s = 這列這 32 個的 scale）：
// 與 q4mm 的 mainloop<ONE>、k_skq1 逐位元相同。scale 的 tensor 寬 K/8 位元組（每步每列 float2 = 2 個區塊），一次 TMA 16 位元組 = 兩步
template <int MW, int NW>
__device__ __forceinline__ void step1(const uint8_t *A, const uint8_t *SC, int sco, const uint8_t *WP, const uint8_t *WD, int wm, int wn, int lane,
                                      float (&acc)[MW][NW][4]) {
    const int gq = lane >> 2, tq = lane & 3;
    uint32_t bf[NW][2][2];
#pragma unroll
    for (int nt = 0; nt < NW; nt++) {
        const int r = wn * 8 * NW + nt * 8 + (lane & 7);
        kmma::ldsm_x4(bf[nt][0][0], bf[nt][0][1], bf[nt][1][0], bf[nt][1][1], WP + r * 64 + (((lane >> 3) ^ ((r >> 1) & 3)) << 4));
    }
    float dv[NW][2][2];
#pragma unroll
    for (int nt = 0; nt < NW; nt++)
#pragma unroll
        for (int e = 0; e < 2; e++) {
            const float2 f = __half22float2(*(const __half2 *)(WD + (wn * 8 * NW + nt * 8 + 2 * tq + e) * 4));
            dv[nt][e][0] = f.x;
            dv[nt][e][1] = f.y;
        }
#pragma unroll
    for (int mt = 0; mt < MW; mt++) {
        float2 sv[2];
#pragma unroll
        for (int h = 0; h < 2; h++) sv[h] = *(const float2 *)(SC + (wm * 16 * MW + mt * 16 + gq + 8 * h) * 16 + sco);
#pragma unroll
        for (int c = 0; c < 2; c++) {
            int ia[NW][4];
#pragma unroll
            for (int nt = 0; nt < NW; nt++) ia[nt][0] = ia[nt][1] = ia[nt][2] = ia[nt][3] = 0;
            const int r = wm * 16 * MW + mt * 16 + (lane & 15), cc = 2 * c + (lane >> 4);
            uint32_t af[4];
            kmma::ldsm_x4(af[0], af[1], af[2], af[3], A + r * KS + ((cc ^ ((r >> 1) & 3)) << 4));
#pragma unroll
            for (int nt = 0; nt < NW; nt++) mma_ss(ia[nt], af, bf[nt][c][0], bf[nt][c][1]);
#pragma unroll
            for (int nt = 0; nt < NW; nt++)
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float s = c ? sv[i >> 1].y : sv[i >> 1].x;
                    acc[mt][nt][i] = fmaf(__fmul_rn((float)ia[nt][i], dv[nt][i & 1][c]), s, acc[mt][nt][i]);
                }
        }
    }
}
constexpr int O1_TX = V2_A + V2_SC + WT, O1_STG = (O1_TX + 1023) / 1024 * 1024; // 19456
template <int NS> constexpr int o1_smem() { return 1024 + NS * O1_STG + 16 * NS; }
struct PkArgs1 {
    CUtensorMap ta, tsc;
    const uint8_t *pk;
    float *y;
    const float *g;
    int T, K, N, ldy, gm;
};
// setmaxnreg：搬運降到 V2_RP、計算升到 v2_rc<CW>()；總量要在 launch 時的暫存器池內（v2_pool 假設每 thread 配到 (65536 / thread 數) 取 8 的倍數，
// 啟動時用 cudaFuncGetAttributes 核對 numRegs，不符就不 launch：setmaxnreg.inc 拿不到暫存器會永遠等）
template <int MODE, int NS, int CW, int MW, int NW, int PF, bool PR = false>
__global__ void __launch_bounds__(32 * CW + 128, 1) k_o1(const __grid_constant__ ArgOf<PkArgs1, PR> a) {
    constexpr int WN = 128 / (8 * NW), WM = CW / WN;
    static_assert(WM * WN == CW && WM * 16 * MW == PB, "warp 排法");
    static_assert(!PR || PF == 0, "一對的版本沒有權重預讀");
    static_assert(32 * CW * v2_rc<CW>() + 128 * V2_RP <= v2_pool<CW>(), "setmaxnreg 總量超過暫存器池");
    static_assert(NS >= 2, "環至少兩級（搬運端要能領先一步）");
    extern __shared__ uint8_t smraw[];
    uint8_t *sm = smraw + ((1024 - (sa32(smraw) & 1023)) & 1023);
    uint64_t *fB = (uint64_t *)(sm + NS * O1_STG), *eB = fB + NS;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        for (int i = 0; i < NS; i++) mb_init(fB + i, 1), mb_init(eB + i, CW);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();
    const int nM = (a.T + PB - 1) / PB, nN = a.N / PB * (PR ? 2 : 1), ns = a.K / 64, ntile = nM * nN;
    if (warp >= CW) { // ---- 搬運
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
        asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(V2_RP));
#endif
        if (warp != CW || lane) return;
        int s = 0;
        int pw = blockIdx.x, pj = 0;
        const uint8_t *pws = nullptr;
        auto padv = [&]() {
            if (pw >= ntile) return;
            if (pj == 0) {
                int pm, pn;
                tmap(pw, nM, nN, pm, pn, a.gm);
                pws = a.pk + (size_t)(pn / PB) * ns * WT;
            }
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(pws + (size_t)pj * WT), "r"(WT) : "memory");
            if (++pj == ns) pj = 0, pw += gridDim.x;
        };
        if constexpr (PF > 0)
            for (int k = 0; k < PF; k++) padv();
        for (int w = blockIdx.x; w < ntile; w += gridDim.x) {
            int m0, n0;
            tmap(w, nM, nN, m0, n0, a.gm);
            float *y;
            const uint8_t *ws = tile_w<PR>(a, ns, n0, y);
            for (int j = 0; j < ns; j++, s++) {
                const int st = s % NS;
                if constexpr (PF > 0) padv();
                mb_wait(eB + st, ((s / NS) & 1) ^ 1);
                uint8_t *d = sm + st * O1_STG;
                mb_expect(fB + st, O1_TX);
                tma2(d, &a.ta, 64 * j, m0, fB + st);
                tma2(d + V2_A, &a.tsc, 16 * (j >> 1), m0, fB + st);
                bulk1(d + V2_A + V2_SC, ws + (size_t)j * WT, WT, fB + st);
            }
        }
        return;
    }
    // ---- 計算
#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(v2_rc<CW>()));
#endif
    const int wm = warp / WN, wn = warp % WN;
    float acc[MW][NW][4];
    int s = 0;
    for (int w = blockIdx.x; w < ntile; w += gridDim.x) {
        int m0, n0;
        tmap(w, nM, nN, m0, n0, a.gm);
#pragma unroll
        for (int mt = 0; mt < MW; mt++)
#pragma unroll
            for (int nt = 0; nt < NW; nt++) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
        for (int j = 0; j < ns; j++, s++) {
            const int st = s % NS;
            mb_wait(fB + st, (s / NS) & 1);
            const uint8_t *d = sm + st * O1_STG;
            step1<MW, NW>(d, d + V2_A, (j & 1) * 8, d + V2_A + V2_SC, d + V2_A + V2_SC + WPL, wm, wn, lane, acc);
            v2_release(eB + st, lane); // ldmatrix 讀完的 stage 還給 TMA：先 fence.proxy.async.shared::cta
        }
        float *y;
        tile_w<PR>(a, ns, n0, y);
        epi<MODE, MW, NW>(acc, m0, n0, a.T, y, a.ldy, a.g, wm, wn, lane);
    }
}

// ---- tensor map（cuTensorMapEncodeTiled 經 cudaGetDriverEntryPointByVersion 取得，不連 libcuda）
using EncFn = CUresult (*)(CUtensorMap *, CUtensorMapDataType, cuuint32_t, void *, const cuuint64_t *, const cuuint64_t *, const cuuint32_t *,
                           const cuuint32_t *, CUtensorMapInterleave, CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static EncFn enc_fn() {
    static EncFn f = nullptr;
    static bool tried = false;
    if (!tried) {
        tried = true;
        void *p = nullptr;
        cudaDriverEntryPointQueryResult q;
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q) == cudaSuccess && q == cudaDriverEntryPointSuccess)
            f = (EncFn)p;
    }
    return f;
}
static bool tmap8(CUtensorMap *m, const void *base, uint64_t d0, uint64_t d1, uint64_t stride, uint32_t b0, uint32_t b1, CUtensorMapSwizzle sw) {
    const EncFn f = enc_fn();
    if (!f) return false;
    const cuuint64_t dim[2] = {d0, d1}, str[1] = {stride};
    const cuuint32_t box[2] = {b0, b1}, es[2] = {1, 1};
    return f(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, (void *)base, dim, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, sw, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
             CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

static int nsm() {
    static int n = 0;
    if (!n) {
        int dev;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) n = 48;
    }
    return n;
}

template <int MODE> static int go_v1(cudaStream_t st, const kpf_q4a *a, const void *pk, int N, float *y, int ldy, const float *g) {
    static bool init = false;
    if (!init) {
        const cudaError_t e = cudaFuncSetAttribute(k_v1<MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, V1_SMEM);
        if (e != cudaSuccess) return (int)e;
        init = true;
    }
    const int nt = (a->T + PB - 1) / PB * (N / PB);
    k_v1<MODE><<<nt, V1_NT, V1_SMEM, st>>>(a->q1, a->q2, (const float2 *)a->sc, a->T, a->K, (const uint8_t *)pk, N, y, ldy, g);
    return (int)cudaGetLastError();
}
template <int MODE, int NS, int CW, int MW, int NW, int G = 0, int PF = 0, bool ER = false, bool PR = false>
static int go_v2(cudaStream_t st, const kpf_q4a *a, const void *pk, int N, float *y, int ldy, const float *g, const void *pk2 = nullptr, float *y2 = nullptr) {
    constexpr int smem = v2_smem<NS>();
    static_assert(smem <= 101376, "smem");
    static bool init = false;
    if (!init) {
        const cudaError_t e = cudaFuncSetAttribute(k_v2<MODE, NS, CW, MW, NW, G, PF, ER, PR>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) return (int)e;
        init = true;
    }
    ArgOf<PkArgs, PR> p;
    memset(&p, 0, sizeof p);
    const int T = a->T, K = a->K;
    if (!tmap8(&p.ta1, a->q1, K, T, K, 64, PB, CU_TENSOR_MAP_SWIZZLE_64B) || !tmap8(&p.ta2, a->q2, K, T, K, 64, PB, CU_TENSOR_MAP_SWIZZLE_64B) ||
        !tmap8(&p.tsc, a->sc, K / 8, T, K / 8, 16, PB, CU_TENSOR_MAP_SWIZZLE_NONE))
        return KPF_EARG;
    p.pk = (const uint8_t *)pk, p.y = y, p.g = g, p.T = T, p.K = K, p.N = N, p.ldy = ldy;
    static int gme = -1;
    if (gme < 0) gme = getenv("KPF_PK_GM") ? atoi(getenv("KPF_PK_GM")) : 0; // 實驗用
    p.gm = gme > 0 ? gme : GMP;
    if constexpr (PR) p.pk2 = (const uint8_t *)pk2, p.y2 = y2;
    const int nt = (T + PB - 1) / PB * (N / PB) * (PR ? 2 : 1), grid = nt < nsm() ? nt : nsm();
    k_v2<MODE, NS, CW, MW, NW, G, PF, ER, PR><<<grid, 32 * CW + 128, smem, st>>>(p);
    return (int)cudaGetLastError();
}
template <int MODE, int NS, int CW, int MW, int NW, int PF, bool PR = false>
static int go_o1(cudaStream_t st, const kpf_q4a *a, const void *pk, int N, float *y, int ldy, const float *g, const void *pk2 = nullptr, float *y2 = nullptr) {
    constexpr int smem = o1_smem<NS>();
    static_assert(smem <= 101376, "smem");
    static bool init = false;
    static int ec = 0; // 第一次的檢查結果（cudaError 或 KPF_EARG）
    if (!init) {
        init = true;
        cudaError_t e = cudaFuncSetAttribute(k_o1<MODE, NS, CW, MW, NW, PF, PR>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        cudaFuncAttributes fa;
        if (e == cudaSuccess) e = cudaFuncGetAttributes(&fa, k_o1<MODE, NS, CW, MW, NW, PF, PR>);
        ec = e != cudaSuccess ? (int)e : fa.numRegs * (32 * CW + 128) == v2_pool<CW>() ? 0 : KPF_EARG; // setmaxnreg 的池（見 k_o1）
    }
    if (ec) return ec;
    ArgOf<PkArgs1, PR> p;
    memset(&p, 0, sizeof p);
    const int T = a->T, K = a->K;
    if (!tmap8(&p.ta, a->q1, K, T, K, 64, PB, CU_TENSOR_MAP_SWIZZLE_64B) || !tmap8(&p.tsc, a->sc, K / 8, T, K / 8, 16, PB, CU_TENSOR_MAP_SWIZZLE_NONE))
        return KPF_EARG;
    p.pk = (const uint8_t *)pk, p.y = y, p.g = g, p.T = T, p.K = K, p.N = N, p.ldy = ldy, p.gm = GMP;
    if constexpr (PR) p.pk2 = (const uint8_t *)pk2, p.y2 = y2;
    const int nt = (T + PB - 1) / PB * (N / PB) * (PR ? 2 : 1), grid = nt < nsm() ? nt : nsm();
    k_o1<MODE, NS, CW, MW, NW, PF, PR><<<grid, 32 * CW + 128, smem, st>>>(p);
    return (int)cudaGetLastError();
}
template <int MODE> static int go(cudaStream_t st, const kpf_q4a *a, const void *pk, int N, float *y, int ldy, const float *g, int v) {
    if (!a->q2) { // 單片：0 = 自動（權重 ≥ 8192 × 2048 且 T ≥ 1024 用 14，其他 13；dsens exp-dg：qkv T 4096 / 8192 的 L2 預讀版快 1–7%、z / out 不用）
        if (v == 0) v = (long)N * a->K >= 8192L * 2048 && a->T >= 1024 ? 14 : 13;
        switch (v) {
        case 13: return go_o1<MODE, 5, 8, 4, 4, 0>(st, a, pk, N, y, ldy, g); // 5 級
        case 14: return go_o1<MODE, 4, 8, 4, 4, 4>(st, a, pk, N, y, ldy, g); // 4 級 ＋ 權重往後 4 步 L2 預讀
        default: return KPF_EARG;
        }
    }
    if (v >= 13) return KPF_EARG;
    // 0 = 自動：權重 ≥ 8192 × 2048（qkv、q、ple_key：L2 放不下一層的權重）且 T ≥ 1024 時加權重 L2 預讀（v8），其他 v3。
    // exp-dg（t5–t7）：qkv T 1024–4096 v8 比 v3 快 2–5%；z / out / 小 T 的 v8 持平或慢 1–2%
    if (v == 0) v = (long)N * a->K >= 8192L * 2048 && a->T >= 1024 ? 8 : 3;
    switch (v) {
    case 1: return go_v1<MODE>(st, a, pk, N, y, ldy, g);
    case 2: return go_v2<MODE, 3, 16, 2, 4>(st, a, pk, N, y, ldy, g); // 16 warp × 32×32
    case 3: return go_v2<MODE, 3, 8, 4, 4>(st, a, pk, N, y, ldy, g);  // 8 warp × 64×32
    case 4: return go_v2<MODE, 3, 8, 2, 8>(st, a, pk, N, y, ldy, g);  // 8 warp × 32×64
    case 5: return go_v2<MODE, 3, 8, 4, 4, 2>(st, a, pk, N, y, ldy, g); // v3 ＋ 2 個 m16 一組
    case 6: return go_v2<MODE, 3, 8, 4, 4, 4>(st, a, pk, N, y, ldy, g); // v3 ＋ 4 個 m16 一組
    case 7: return go_v2<MODE, 3, 16, 2, 4, 2>(st, a, pk, N, y, ldy, g); // v2 ＋ 2 個 m16 一組
    case 8: return go_v2<MODE, 3, 8, 4, 4, 0, 4>(st, a, pk, N, y, ldy, g); // v3 ＋ 權重往後 4 步 L2 預讀
    case 9: return go_v2<MODE, 3, 8, 4, 4, 0, 8>(st, a, pk, N, y, ldy, g); // v3 ＋ 8 步
    case 10: return go_v2<MODE, 3, 8, 4, 4, 0, 16>(st, a, pk, N, y, ldy, g); // v3 ＋ 16 步
    case 11: return go_v2<MODE, 3, 8, 4, 4, 0, 0, true>(st, a, pk, N, y, ldy, g); // v3 ＋ 提早釋放 stage
    case 12: return go_v2<MODE, 3, 8, 4, 4, 0, 4, true>(st, a, pk, N, y, ldy, g); // v8 ＋ 提早釋放 stage
    default: return KPF_EARG;
    }
}

} // namespace kq8p

extern "C" size_t kpf_q8pk_bytes(int N, int K) { return (size_t)((N + kq8p::PB - 1) / kq8p::PB) * (K / 64) * kq8p::WT; }
// 用複本比較快的範圍：T ≥ 32 且 128 × 128 的 tile 數 ≥ SM 數的一半（exp-dg t7：N 512 的 T 512（16 個 tile）慢 25%、T 1024（32 個）快 28%；
// N 2048 的 T 128（16 個）持平或慢、T 209（32 個）快 20–28%；qkv T 33（64 個）快 2–3%）。
// T < 32：tile 數夠但每個 tile 幾乎是空的，常駐 CTA＋TMA 的固定開銷比較大。q8_test exp-seg（integ3，6 輪中位數 µs，現行 → 複本）：
// DeltaNet 層 qkv + z + out T 1 217 → 268、4 218 → 288、16 229 → 283、24 242 → 274、32 282 → 244、64 281 → 219；
// attention 層 q + k + v + o T 1 183 → 219、16 198 → 227、24 214 → 226、32 248 → 216、64 243 → 208
extern "C" int kpf_q8pk_ok(int T, int N, int K) {
    if (T < 32 || N % kq8p::PB || K % 128 || K < 128) return 0;
    return (long)((T + kq8p::PB - 1) / kq8p::PB) * (N / kq8p::PB) * 2 >= kq8p::nsm();
}
extern "C" int kpf_q8pk_pack(kpf_stream s, const void *W, int N, int K, void *pk) {
    if (!W || !pk || N < 1 || K < 128 || K % 128 || ((uintptr_t)pk & 15)) return KPF_EARG;
    const int nrt = (N + kq8p::PB - 1) / kq8p::PB, ns = K / 64;
    kq8p::k_pack<<<nrt * ns, kq8p::PB, 0, (cudaStream_t)s>>>((const uint8_t *)W, (size_t)K / 32 * 34, N, ns, (uint8_t *)pk);
    return (int)cudaGetLastError();
}
extern "C" int kpf_q8pk_gemm(kpf_stream s, const kpf_q4a *a, const void *pk, int N, float *y, int ldy, int mode, const float *g, int variant) {
    if (!a || a->T < 1 || a->K < 128 || a->K % 128 || N < kq8p::PB || N % kq8p::PB || ldy < N || ldy % 2 || ((uintptr_t)y & 7) ||
        (mode == KPF_GM_ROWS && !g) || ((uintptr_t)pk & 15) || (((uintptr_t)a->q1 | (uintptr_t)a->q2 | (uintptr_t)a->sc) & 15))
        return KPF_EARG;
    const cudaStream_t st = (cudaStream_t)s;
    switch (mode) {
    case KPF_GM_STORE: return kq8p::go<KPF_GM_STORE>(st, a, pk, N, y, ldy, g, variant);
    case KPF_GM_ACC: return kq8p::go<KPF_GM_ACC>(st, a, pk, N, y, ldy, g, variant);
    case KPF_GM_ROWS: return kq8p::go<KPF_GM_ROWS>(st, a, pk, N, y, ldy, g, variant);
    case KPF_GM_F16: return kq8p::go<KPF_GM_F16>(st, a, pk, N, y, ldy, g, variant);
    default: return KPF_EARG;
    }
}
// 兩個同形狀的權重一次 launch（STORE；結果與各自 kpf_q8pk_gemm 逐位元相同）。自動路徑同 variant 0 的無預讀版（v3 / 13）：
// 用在 N·K < 8192 × 2048 的一對（attention 的 k + v、shared expert 的 gate + up）
extern "C" int kpf_q8pk_gemm2(kpf_stream s, const kpf_q4a *a, const void *pk1, const void *pk2, int N, float *y1, float *y2, int ldy) {
    if (!a || a->T < 1 || a->K < 128 || a->K % 128 || N < kq8p::PB || N % kq8p::PB || ldy < N || ldy % 2 || (((uintptr_t)y1 | (uintptr_t)y2) & 7) ||
        !pk1 || !pk2 || (((uintptr_t)pk1 | (uintptr_t)pk2) & 15) || (((uintptr_t)a->q1 | (uintptr_t)a->q2 | (uintptr_t)a->sc) & 15))
        return KPF_EARG;
    const cudaStream_t st = (cudaStream_t)s;
    if (!a->q2) return kq8p::go_o1<KPF_GM_STORE, 5, 8, 4, 4, 0, true>(st, a, pk1, N, y1, ldy, nullptr, pk2, y2);
    return kq8p::go_v2<KPF_GM_STORE, 3, 8, 4, 4, 0, 0, false, true>(st, a, pk1, N, y1, ldy, nullptr, pk2, y2);
}
