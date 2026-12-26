// kq：dequant、decode matvec 與 MoE expert matvec（API 見 kq.h）。
//
// 共同做法（依 docs/SPARK.md：16 B 的 coalesced 載入才到得了 262 GB/s；GGUF 的區塊大小 18 / 34 / 82 / 98 / 110 / 210 B 都不對齊）：
//   - 每個 warp 把它要的權重位元組用 cp.async（16 B、.cg，不進 L1）搬進自己那塊 shared memory，兩個 buffer 交替（下一段在算這一段時讀進來）
//   - 解碼在 shared memory 上做（kq_dec.cuh 的 dec8），8 個值一組；每列由 lpr 個 lane（8 / 16 / 32）分擔，lane 依序拿第 li、li + lpr…組
//   - 一個 warp 一次算 P = (32 / lpr)·R 列；R 列共用同一組 x（從 L1 讀），x 的讀取量變成 1 / R
//   - NB 個向量一起算：每列只讀一次，NB 個內積同時累加
//   - 一列的內積：lane 內依 K 的順序累加，再用固定的 shuffle 樹加總，K 切成 wk 份時依份的順序加總。
//     這些只由 (type, N, K) 決定，所以 NB 不同時同一個向量的結果逐位元相同
#include "kq.h"
#include "kq_mv.cuh"
#include "kq_qact.cuh"
#include "pdl_early.cuh"
#include "../kops/common.cuh" // kops::fwht128_warp
#include <cuda_runtime.h>
#include <stdlib.h>
#include <utility>
#include <vector>

using namespace kq;

namespace {

constexpr int NTH = 256; // 每個 block 的 thread 數（8 個 warp）
constexpr int SEG_BUF = 2560; // 每個 warp 每個 buffer 的目標位元組
constexpr int SMEM_MAX = 48 * 1024;

__device__ __forceinline__ void cp16(void *sdst, const void *gsrc, int n) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gsrc), "r"(n) : "memory");
}
__device__ __forceinline__ void cp16f(void *sdst, const void *gsrc) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(sdst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gsrc) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
// flags / pdl 參數的內部位元（host 依 SALMON_PDL_EARLY 設，見 pdl_early.cuh）：wait 之後就放行；尾端的 pdl_trigger 照留（重複執行沒有作用）
constexpr unsigned KQ_PDL_E = 1u << 16;
__device__ __forceinline__ void pdl_wait_go(unsigned f) {
    pdl_wait();
    if (f & KQ_PDL_E) pdl_trigger();
}
unsigned pdl_e(unsigned flags, unsigned bit) { return (flags & KQ_PDL) && pdl_early(bit) ? flags | KQ_PDL_E : flags; }

__device__ __forceinline__ float4 ldx4(const float *p) { return __ldg((const float4 *)p); }

// ---------------------------------------------------------------- warp 的管線
// Lay 提供：
//   n_items()；item(it) → It（每項算一次：kb、nb = 區塊起點與區塊數，last = 這項結束一組列，其餘是 layout 自己的欄位）；
//   src(It, pr)：第 pr 個列槽的第一個位元組；end(pr)：該列所在 tensor 的結尾（讀不能超過）；
//   x(It, n)：第 n 個向量（未啟用回傳 nullptr，整個 warp 一致）；emit(It, g, li, acc)
template <int T, int NB, int R, class Lay>
__device__ __forceinline__ void pipe(Lay &L, int lpr, int cps, uint8_t *buf, bool pdl) {
    constexpr int QB = TT<T>::QB, BB = TT<T>::BB, OPB = TT<T>::OPB;
    const int lane = threadIdx.x & 31, P = (32 / lpr) * R, g = lane / lpr, li = lane - g * lpr;
    const int slot = cps * 16, bstride = P * slot;
    const int nit = L.n_items();
    float acc[R][NB];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int n = 0; n < NB; n++) acc[r][n] = 0.f;

    using It = typename Lay::It;
    auto issue = [&](const It &I, int it) {
        uint8_t *dst = buf + (it & 1) * bstride;
        const int len = I.nb * BB;
#pragma unroll 1
        for (int pr = 0; pr < P; pr++) {
            const uint8_t *src = L.src(I, pr);
            const uint8_t *a0 = (const uint8_t *)((uintptr_t)src & ~(uintptr_t)15);
            const int nch = (int)((src - a0) + len + 15) >> 4;
            const ptrdiff_t rem0 = L.end(pr) - a0;
            uint8_t *d = dst + pr * slot + ((uintptr_t)a0 & 127); // shared 與 global 的 128 B 對齊一致（不一致時 cp.async 慢 15%）
            for (int ci = lane; ci < nch; ci += 32) {
                const ptrdiff_t rem = rem0 - 16 * ci;
                if (rem >= 16) cp16f(d + 16 * ci, a0 + 16 * ci);
                else cp16(d + 16 * ci, a0 + 16 * ci, (int)rem);
            }
        }
        cp_commit();
    };

    It cur{};
    if (nit > 0) {
        cur = L.item(0);
        issue(cur, 0);
    }
    if (pdl) pdl_wait();
    for (int it = 0; it < nit; it++) {
        It nxt{};
        if (it + 1 < nit) {
            nxt = L.item(it + 1);
            issue(nxt, it + 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncwarp();
        const uint8_t *bp = buf + (it & 1) * bstride;
        const uint8_t *base[R];
#pragma unroll
        for (int r = 0; r < R; r++) base[r] = bp + (g * R + r) * slot + ((uintptr_t)L.src(cur, g * R + r) & 127);
        const float *xb[NB];
#pragma unroll
        for (int n = 0; n < NB; n++) xb[n] = L.x(cur, n);
        const int kb = cur.kb, noct = cur.nb * OPB;
        for (int o = li; o < noct; o += lpr) {
            const int blk = o / OPB, oo = o - blk * OPB;
            int c0, c1;
            MV<T>::cols(oo, c0, c1);
            const int cb = (kb + blk) * QB;
            float q[R][8], s[R][2];
#pragma unroll
            for (int r = 0; r < R; r++) MV<T>::dec(base[r] + blk * BB, oo, q[r], s[r]);
#pragma unroll
            for (int n = 0; n < NB; n++) {
                if (xb[n]) {
                    const float4 a = ldx4(xb[n] + cb + c0), b = ldx4(xb[n] + cb + c1);
#pragma unroll
                    for (int r = 0; r < R; r++) {
                        if constexpr (MV<T>::FOLD) {
                            float t0 = q[r][0] * a.x, t1 = q[r][4] * b.x;
                            t0 = fmaf(q[r][1], a.y, t0);
                            t1 = fmaf(q[r][5], b.y, t1);
                            t0 = fmaf(q[r][2], a.z, t0);
                            t1 = fmaf(q[r][6], b.z, t1);
                            t0 = fmaf(q[r][3], a.w, t0);
                            t1 = fmaf(q[r][7], b.w, t1);
                            acc[r][n] = fmaf(s[r][1], t1, fmaf(s[r][0], t0, acc[r][n]));
                        } else {
                            float t = acc[r][n];
                            t = fmaf(q[r][0], a.x, t);
                            t = fmaf(q[r][1], a.y, t);
                            t = fmaf(q[r][2], a.z, t);
                            t = fmaf(q[r][3], a.w, t);
                            t = fmaf(q[r][4], b.x, t);
                            t = fmaf(q[r][5], b.y, t);
                            t = fmaf(q[r][6], b.z, t);
                            t = fmaf(q[r][7], b.w, t);
                            acc[r][n] = t;
                        }
                    }
                }
            }
        }
        __syncwarp();
        if (cur.last) {
#pragma unroll
            for (int n = 0; n < NB; n++) {
                if (!xb[n]) continue; // 沒有用到的向量（MoE 裡沒選這個 expert 的 token）不用加總
                for (int off = lpr >> 1; off > 0; off >>= 1)
#pragma unroll
                    for (int r = 0; r < R; r++) acc[r][n] += __shfl_xor_sync(0xffffffffu, acc[r][n], off);
            }
            L.emit(cur, g, li, acc);
#pragma unroll
            for (int r = 0; r < R; r++)
#pragma unroll
                for (int n = 0; n < NB; n++) acc[r][n] = 0.f;
        }
        cur = nxt;
    }
}

// ---------------------------------------------------------------- dense matvec
struct MvArgs {
    const uint8_t *W;
    int N, K;
    const float *x;
    int ldx;
    float *y;
    int ldy;
    const float *scale;
    int cnt; // 實際的向量數（≤ NB）
    unsigned flags;
    int lpr, wk, kpart, segb, cps;
};

// 一個 task = rows_blk 列（8 / wk 個 warp 列 × P 列）；block 依序做 bid、+ gdim…的 task（bid / gdim：這個矩陣的 block 編號與數目），
// 每個 warp 的項目是「這些 task × 它那份 K 的各段」，整串接著做，所以讀權重的管線不會在 task 之間斷掉
template <int T, int NB, int R> struct LayMv {
    const MvArgs &a;
    const uint8_t *wend;
    size_t rowbytes;
    int kb_lo, kb_hi, nseg;
    float *red; // wk > 1：[本 block 的 task][wk][rows_blk][NB]
    int wkk, rloc, rows_blk, ntb, bid, gdim;
    struct It {
        int kb, nb, row0, j;
        bool last;
    };
    __device__ int n_items() const { return ntb * nseg; }
    __device__ It item(int it) const {
        It I;
        I.j = it / nseg;
        const int sg = it - I.j * nseg;
        I.kb = kb_lo + sg * a.segb;
        I.nb = min(a.segb, kb_hi - I.kb);
        I.row0 = (bid + I.j * gdim) * rows_blk + rloc;
        I.last = sg == nseg - 1;
        return I;
    }
    __device__ const uint8_t *src(const It &I, int pr) const {
        return a.W + (size_t)min(I.row0 + pr, a.N - 1) * rowbytes + (size_t)I.kb * TT<T>::BB;
    }
    __device__ const uint8_t *end(int) const { return wend; }
    __device__ const float *x(const It &, int n) const { return n < a.cnt ? a.x + (size_t)n * a.ldx : nullptr; }
    __device__ void emit(const It &I, int g, int li, float (&acc)[R][NB]) const {
        if (li) return;
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int row = I.row0 + g * R + r;
#pragma unroll
            for (int n = 0; n < NB; n++) {
                if (n >= a.cnt) continue;
                if (red) {
                    red[(((size_t)I.j * a.wk + wkk) * rows_blk + rloc + g * R + r) * NB + n] = acc[r][n];
                } else if (row < a.N) {
                    float v = acc[r][n];
                    if (a.scale) v *= a.scale[n];
                    float *yp = a.y + (size_t)n * a.ldy + row;
                    *yp = (a.flags & KQ_ACC) ? *yp + v : v;
                }
            }
        }
    }
};

template <int T, int NB, int R> __device__ __forceinline__ void mv_body(const MvArgs &a, int bid, int gdim, uint8_t *sm) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int G = 32 / a.lpr, P = G * R, WR = (NTH / 32) / a.wk;
    const int wr = warp / a.wk, wkk = warp - wr * a.wk;
    const int rows_blk = WR * P;
    const int nblk = a.K / TT<T>::QB;
    const int kb_lo = min(nblk, wkk * a.kpart), kb_hi = min(nblk, kb_lo + a.kpart);
    const int ntasks = (a.N + rows_blk - 1) / rows_blk;
    const int ntb = (bid < ntasks) ? (ntasks - bid + gdim - 1) / gdim : 0;
    const int slot = a.cps * 16;
    uint8_t *buf = sm + warp * 2 * P * slot;
    float *red = a.wk > 1 ? (float *)(sm + (NTH / 32) * 2 * P * slot) : nullptr;
    LayMv<T, NB, R> L{a, a.W + (size_t)a.N * nblk * TT<T>::BB, (size_t)nblk * TT<T>::BB, kb_lo, kb_hi,
                      (kb_hi - kb_lo + a.segb - 1) / a.segb, red, wkk, wr * P, rows_blk, ntb, bid, gdim};
    const bool pdl = a.flags & KQ_PDL;
    if (L.nseg == 0) { // 這份 K 是空的（wk 份裡最後幾份）：部分和是 0
        if (pdl) pdl_wait();
        L.nseg = 1;
        if (red && lane == 0)
            for (int j = 0; j < ntb; j++)
                for (int i = 0; i < P * NB; i++) red[(((size_t)j * a.wk + wkk) * rows_blk + wr * P) * NB + i] = 0.f;
    } else {
        pipe<T, NB, R>(L, a.lpr, a.cps, buf, pdl);
    }
    if (red) {
        __syncthreads();
        for (int i = threadIdx.x; i < ntb * rows_blk * NB; i += NTH) {
            const int j = i / (rows_blk * NB), rem = i - j * rows_blk * NB, rl = rem / NB, n = rem - rl * NB;
            const int row = (bid + j * gdim) * rows_blk + rl;
            if (n >= a.cnt || row >= a.N) continue;
            const float *rp = red + (size_t)j * a.wk * rows_blk * NB + rem;
            float v = rp[0];
            for (int k = 1; k < a.wk; k++) v += rp[(size_t)k * rows_blk * NB];
            if (a.scale) v *= a.scale[n];
            float *yp = a.y + (size_t)n * a.ldy + row;
            *yp = (a.flags & KQ_ACC) ? *yp + v : v;
        }
    }
    if (pdl) pdl_trigger();
}

template <int T, int NB, int R> __global__ void __launch_bounds__(NTH) k_mv(const __grid_constant__ MvArgs a) {
    extern __shared__ __align__(128) uint8_t sm[];
    mv_body<T, NB, R>(a, blockIdx.x, gridDim.x, sm);
}

// 多個矩陣、同一個 x（NB = 1）：block 依 boff 分給各個矩陣，每個矩陣用自己的設定（跟單獨 kq_matvec 逐位元相同），一次 launch
struct MultiArgs {
    MvArgs p[KQ_MULTI_MAX];
    int type[KQ_MULTI_MAX], boff[KQ_MULTI_MAX + 1];
    int n;
};
__global__ void __launch_bounds__(NTH) k_mv_multi(const __grid_constant__ MultiArgs m) {
    extern __shared__ __align__(128) uint8_t sm[];
    int i = 0;
    while (i + 1 < m.n && (int)blockIdx.x >= m.boff[i + 1]) i++;
    const int bid = blockIdx.x - m.boff[i], gdim = m.boff[i + 1] - m.boff[i];
    switch (m.type[i]) {
#define KQ_MB(T_)                                                                                                                      \
    case T_: mv_body<T_, 1, 1>(m.p[i], bid, gdim, sm); break;
        KQ_MB(0) KQ_MB(1) KQ_MB(7) KQ_MB(8) KQ_MB(12) KQ_MB(13) KQ_MB(14) KQ_MB(18) KQ_MB(20) KQ_MB(21) KQ_MB(22) KQ_MB(23) KQ_MB(30) KQ_MB(42)
        KQ_MB(203) KQ_MB(204) KQ_MB(205) KQ_MB(206) KQ_MB(207) KQ_MB(208)
#undef KQ_MB
    default: break;
    }
}

// ---------------------------------------------------------------- MoE

struct MoeArgs {
    const uint8_t *Wg, *Wu, *Wd;
    int E, D, I, topk;
    const float *x; // gate_up：[nbatch][ldx]；down：H [nbatch][topk][I]
    int ldx;
    const int32_t *ids;
    const float *wts;
    float *out; // gate_up：H；down：[nbatch][ldo]
    int ldo;
    int nbatch;
    unsigned flags;
    int lpr, segb, cps, nseg, ppw, nw;
    float *ws; // down：[nbatch][topk][D] 部分結果
};

// 第 u 個不同的 expert → e，與它在每個 token 的格子 ks[n]（沒有 = −1；同一個 token 有重複時取最後一格）。
// 不同的 expert 依第一次出現的位置排（哪個 block 算哪個 expert 不影響結果）。每個 warp 自己算（ids 只有 NB·topk ≤ 128 個），
// 不用 shared memory 與 __syncthreads，warp 讀完 ids 就能開始搬權重。u ≥ 不同 expert 數時回傳 false（整個 warp 一致）
template <int NB> __device__ __forceinline__ bool moe_pick(const MoeArgs &a, int u, int &e, int (&ks)[NB]) {
    constexpr int C = (NB * KQ_TOPK_MAX + 31) / 32;
    const int lane = threadIdx.x & 31, n = a.nbatch * a.topk;
    const unsigned lt = (1u << lane) - 1;
    int v[C];
    bool fst[C];
#pragma unroll
    for (int c = 0; c < C; c++) {
        const int i = lane + 32 * c, x = i < n ? a.ids[i] : -1;
        v[c] = (x >= 0 && x < a.E) ? x : -1;
        const unsigned mt = __match_any_sync(0xffffffffu, v[c]); // 全部 lane 都要參加
        fst[c] = v[c] >= 0 && !(mt & lt);                         // 同一組 32 個裡第一次出現
    }
    // 前面幾組 32 個裡出現過的不算（NB·topk > 32 才有）
#pragma unroll
    for (int c2 = 0; c2 < C - 1; c2++)
        for (int l = 0; l < 32 && 32 * c2 + l < n; l++) {
            const int vj = __shfl_sync(0xffffffffu, v[c2], l);
#pragma unroll
            for (int c = c2 + 1; c < C; c++)
                if (vj == v[c]) fst[c] = false;
        }
    e = -1;
    int base = 0;
#pragma unroll
    for (int c = 0; c < C; c++) {
        const unsigned m = __ballot_sync(0xffffffffu, fst[c]);
        const int k = u - base;
        if (k >= 0 && k < __popc(m)) e = __shfl_sync(0xffffffffu, v[c], __fns(m, 0, k + 1));
        base += __popc(m);
    }
    if (e < 0) return false;
    // 每個 token 的格子：token t 的 id 在 t·topk…t·topk + topk − 1，取符合的最後一個
#pragma unroll
    for (int t = 0; t < NB; t++) ks[t] = -1;
#pragma unroll
    for (int c = 0; c < C; c++) {
        const int i = lane + 32 * c;
#pragma unroll
        for (int t = 0; t < NB; t++) {
            const unsigned m = __ballot_sync(0xffffffffu, v[c] == e && i < n && i / a.topk == t);
            if (m) ks[t] = 32 * c + (31 - __clz(m)) - t * a.topk;
        }
    }
    return true;
}

// gate_up：列槽 pr = 2·g + r，r = 0 gate、1 up；一組 lane 算同一個 j 的 gate 與 up
template <int T, int NB> struct LayGU {
    const MoeArgs &a;
    const int (&ks)[NB];
    size_t rowbytes;
    int e, jw; // 這個 warp 的第一個 j
    struct It {
        int kb, nb, j0; // j0：這一輪第 0 組 lane 的 j
        bool last;
    };
    __device__ int n_items() const { return a.ppw * a.nseg; }
    __device__ It item(int it) const {
        It I;
        const int p = it / a.nseg, sg = it - p * a.nseg;
        I.kb = sg * a.segb;
        I.nb = min(a.segb, a.D / TT<T>::QB - I.kb);
        I.j0 = jw + p * (32 / a.lpr);
        I.last = sg == a.nseg - 1;
        return I;
    }
    __device__ const uint8_t *src(const It &I, int pr) const {
        const int j = min(I.j0 + (pr >> 1), a.I - 1);
        return ((pr & 1) ? a.Wu : a.Wg) + ((size_t)e * a.I + j) * rowbytes + (size_t)I.kb * TT<T>::BB;
    }
    __device__ const uint8_t *end(int pr) const { return ((pr & 1) ? a.Wu : a.Wg) + (size_t)a.E * a.I * rowbytes; }
    __device__ const float *x(const It &, int n) const { return (n < a.nbatch && ks[n] >= 0) ? a.x + (size_t)n * a.ldx : nullptr; }
    __device__ void emit(const It &I, int g, int li, float (&acc)[2][NB]) const {
        const int j = I.j0 + g;
        if (li || j >= a.I) return;
#pragma unroll
        for (int n = 0; n < NB; n++) {
            if (n >= a.nbatch || ks[n] < 0) continue;
            const float gt = acc[0][n], up = acc[1][n];
            a.out[((size_t)n * a.topk + ks[n]) * a.I + j] = gt / (1.0f + expf(-gt)) * up;
        }
    }
};

template <int T, int NB> __global__ void __launch_bounds__(NTH) k_moe_gu(const __grid_constant__ MoeArgs a) {
    extern __shared__ __align__(128) uint8_t sm[];
    if (a.flags & KQ_PDL) pdl_wait();
    int e, ks[NB];
    if (!moe_pick<NB>(a, blockIdx.y, e, ks)) return;
    const int warp = threadIdx.x >> 5, G = 32 / a.lpr, P = 2 * G, slot = a.cps * 16;
    const int jw = blockIdx.x * (a.nw * a.ppw * G) + warp * a.ppw * G;
    LayGU<T, NB> L{a, ks, (size_t)(a.D / TT<T>::QB) * TT<T>::BB, e, jw};
    pipe<T, NB, 2>(L, a.lpr, a.cps, sm + warp * 2 * P * slot, false);
    if (a.flags & KQ_PDL) pdl_trigger();
}

// down（分兩步，兩個都 graph 安全）：
//   1. k_moe_dnp：grid (列塊, batch 裡的不同 expert)。每個 block 算一個 expert 的一段列，對用到它的每個 token 寫部分結果
//      ws[n][k][row] = Wd[e]·H[n][k]（不乘權重）
//   2. k_moe_comb：out[n][row] (+)= Σ_k wts[n][k]·ws[n][k][row]，k 由小到大。token 自己的順序，跟 NB 無關
template <int T, int NB, int R> struct LayDP {
    const MoeArgs &a;
    const int (&ks)[NB];
    size_t rowbytes;
    int e, rw; // 這個 warp 的第一列
    struct It {
        int kb, nb, row0;
        bool last;
    };
    __device__ int n_items() const { return a.ppw * a.nseg; }
    __device__ It item(int it) const {
        It I;
        const int p = it / a.nseg, sg = it - p * a.nseg;
        I.kb = sg * a.segb;
        I.nb = min(a.segb, a.I / TT<T>::QB - I.kb);
        I.row0 = rw + p * ((32 / a.lpr) * R);
        I.last = sg == a.nseg - 1;
        return I;
    }
    __device__ const uint8_t *src(const It &I, int pr) const {
        return a.Wd + ((size_t)e * a.D + min(I.row0 + pr, a.D - 1)) * rowbytes + (size_t)I.kb * TT<T>::BB;
    }
    __device__ const uint8_t *end(int) const { return a.Wd + (size_t)a.E * a.D * rowbytes; }
    __device__ const float *x(const It &, int n) const {
        return (n < a.nbatch && ks[n] >= 0) ? a.x + ((size_t)n * a.topk + ks[n]) * a.I : nullptr;
    }
    __device__ void emit(const It &I, int g, int li, float (&acc)[R][NB]) const {
        if (li) return;
#pragma unroll
        for (int r = 0; r < R; r++) {
            const int row = I.row0 + g * R + r;
            if (row >= a.D) continue;
#pragma unroll
            for (int n = 0; n < NB; n++)
                if (n < a.nbatch && ks[n] >= 0) a.ws[((size_t)n * a.topk + ks[n]) * a.D + row] = acc[r][n];
        }
    }
};

template <int T, int NB, int R> __global__ void __launch_bounds__(NTH) k_moe_dnp(const __grid_constant__ MoeArgs a) {
    extern __shared__ __align__(128) uint8_t sm[];
    if (a.flags & KQ_PDL) pdl_wait();
    int e, ks[NB];
    if (!moe_pick<NB>(a, blockIdx.y, e, ks)) return;
    const int warp = threadIdx.x >> 5, P = (32 / a.lpr) * R, slot = a.cps * 16;
    const int rw = blockIdx.x * (a.nw * a.ppw * P) + warp * a.ppw * P;
    LayDP<T, NB, R> L{a, ks, (size_t)(a.I / TT<T>::QB) * TT<T>::BB, e, rw};
    pipe<T, NB, R>(L, a.lpr, a.cps, sm + warp * 2 * P * slot, false);
    if (a.flags & KQ_PDL) pdl_trigger();
}

__global__ void k_moe_comb(const __grid_constant__ MoeArgs a) {
    if (a.flags & KQ_PDL) pdl_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= a.nbatch * a.D) return;
    const int n = i / a.D, row = i - n * a.D;
    float v = 0.f;
    for (int k = 0; k < a.topk; k++) {
        const int e = a.ids[n * a.topk + k];
        if (e < 0 || e >= a.E) continue;
        v = fmaf(a.wts[n * a.topk + k], a.ws[((size_t)n * a.topk + k) * a.D + row], v);
    }
    float *op = a.out + (size_t)n * a.ldo + row;
    *op = (a.flags & KQ_ACC) ? *op + v : v;
    if (a.flags & KQ_PDL) pdl_trigger();
}

// ---------------------------------------------------------------- dequant / get_rows：一個 thread 一組 8 個值
template <int T> __global__ void k_dq(const uint8_t *W, size_t rowbytes, int K, long total, const int32_t *ids, float *out, int ldo) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    constexpr int OPB = TT<T>::OPB;
    const int opr = K / 8;
    const long row = i / opr;
    const int oc = (int)(i - row * opr), blk = oc / OPB, oo = oc - blk * OPB;
    const long sr = ids ? (long)ids[row] : row;
    float w[8];
    if (sr < 0) {
#pragma unroll
        for (int j = 0; j < 8; j++) w[j] = 0.f;
    } else {
        dec8<T>(W + sr * rowbytes + (size_t)blk * TT<T>::BB, oo, w);
    }
    float4 *o = (float4 *)(out + row * ldo + oc * 8);
    o[0] = make_float4(w[0], w[1], w[2], w[3]);
    o[1] = make_float4(w[4], w[5], w[6], w[7]);
}

// ---------------------------------------------------------------- host

// shared memory 的 carveout 開到最大（否則 driver 可能只給一個 block 的 shared memory，occupancy 減半）。
// 預設（SALMON_KQ_CARVEOUT 沒設或 0）只有每種參數型別第一個送的 kernel 設得到：launch 的 static 是依參數型別的樣板實例，不是依 kernel。
// 同型別的 k_mv 各實例、k_moe_*、k_sx_comb / k_sxq_comb 因此大多沒設。1：每個 kernel 都設，而且在算 occupancy（resident_blocks）之前
// （k_mv 的 grid 由 occupancy 決定，速度可能不同；每列的結果與 grid 無關）
bool carve_all() {
    static const bool on = getenv("SALMON_KQ_CARVEOUT") && atoi(getenv("SALMON_KQ_CARVEOUT"));
    return on;
}
template <class K> void carve(K kern) {
    static std::vector<K> done; // 同型別的 kernel 共用一份：記下設過哪幾個
    for (K k : done) if (k == kern) return;
    cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    done.push_back(kern);
}
template <class... EA, class... AA>
int launch(void (*kern)(EA...), dim3 grid, dim3 block, size_t smem, kq_stream s, bool pdl, AA &&...args) {
    static bool first = true;
    if (carve_all() || first) carve(kern);
    first = false;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = (cudaStream_t)s;
    cudaLaunchAttribute at[1];
    if (pdl) {
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at;
        cfg.numAttrs = 1;
    }
    const cudaError_t e = cudaLaunchKernelEx(&cfg, kern, std::forward<AA>(args)...);
    if (e != cudaSuccess) {
        (void)cudaGetLastError();
        return KQ_ECUDA;
    }
    return KQ_OK;
}

struct TInfo {
    int qb, bb, opb;
};
TInfo tinfo(int type) {
    switch (type) {
#define KQ_TI(T_)                                                                                                                      \
    case T_: return {TT<T_>::QB, TT<T_>::BB, TT<T_>::OPB};
        KQ_TI(0) KQ_TI(1) KQ_TI(7) KQ_TI(8) KQ_TI(12) KQ_TI(13) KQ_TI(14) KQ_TI(18) KQ_TI(20) KQ_TI(21) KQ_TI(22) KQ_TI(23) KQ_TI(30) KQ_TI(42)
        KQ_TI(203) KQ_TI(204) KQ_TI(205) KQ_TI(206) KQ_TI(207) KQ_TI(208)
#undef KQ_TI
    default: return {0, 0, 0};
    }
}

bool al16(const void *p) { return ((uintptr_t)p & 15) == 0; }
int gcd(int a, int b) { return b ? gcd(b, a % b) : a; }

// 每列幾個 lane
int pick_lpr(int K) {
    const int O = K / 8;
    return O >= 4 * 32 ? 32 : O >= 4 * 16 ? 16 : 8;
}
// 區塊數的單位：每段的值組數是 lpr 的倍數，lane 走過的組才跟分段無關
int seg_unit(int lpr, int opb) { return lpr / gcd(lpr, opb); }
// 每段區塊數：P 個列槽合計不超過 SEG_BUF；至少一個單位；不超過 cap
void seg_plan(const TInfo &ti, int lpr, int P, int cap_blocks, int &segb, int &cps) {
    const int u = seg_unit(lpr, ti.opb);
    int sb = ((SEG_BUF / P - 142) / ti.bb) / u * u; // 列槽 = round_up(資料 + 127 + 15, 128)
    if (sb < u) sb = u;
    const int capu = (cap_blocks + u - 1) / u * u;
    if (sb > capu) sb = capu;
    segb = sb;
    cps = (sb * ti.bb + 127 + 15 + 127) / 128 * 8; // 列槽是 128 B 的倍數：資料放在 (src & 127) 的位置
}

struct MvPlan {
    int lpr, wk, kpart, R, segb, cps, rows_blk, tasks, max_ntb;
    size_t smem_buf, smem_red;
};

// NB 的樣板值：1、2、4、8
int nb_bucket(int NB) { return NB <= 1 ? 1 : NB <= 2 ? 2 : NB <= 4 ? 4 : 8; }

int sm_count() {
    static int n = 0;
    if (!n) {
        int dev = 0;
        cudaGetDevice(&dev);
        if (cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || n <= 0) n = 48;
    }
    return n;
}

constexpr int RED_MAX = 8 * 1024; // wk > 1 時部分和的 shared memory 上限

MvPlan mv_plan(const TInfo &ti, int N, int K, int NB) {
    MvPlan p = {};
    p.lpr = pick_lpr(K);
    const int G = 32 / p.lpr, nblk = K / ti.qb, u = seg_unit(p.lpr, ti.opb);
    // wk：只看 (type, N, K)。R = 1 時 warp 的工作量（列組數 × wk）至少 2 × 常駐 warp 數（每 SM 16 個），而且每份至少一個單位
    p.wk = 1;
    while (p.wk < 8 && (long)((N + G - 1) / G) * p.wk < 2L * 16 * sm_count() && nblk / (2 * p.wk) >= u) p.wk *= 2;
    p.kpart = ((nblk + p.wk - 1) / p.wk + u - 1) / u * u;
    // R：NB 大時多列共用 x；task 太少（< 2 × SM）時退回 R = 1
    const int nbk = nb_bucket(NB);
    p.R = nbk >= 4 ? 4 : nbk;
    while (p.R > 1 && (N + (8 / p.wk) * G * p.R - 1) / ((8 / p.wk) * G * p.R) < sm_count()) p.R /= 2;
    for (;;) {
        const int P = G * p.R;
        seg_plan(ti, p.lpr, P, p.kpart, p.segb, p.cps);
        p.rows_blk = (8 / p.wk) * P;
        p.tasks = (N + p.rows_blk - 1) / p.rows_blk;
        p.smem_buf = (size_t)8 * 2 * P * p.cps * 16;
        if (p.smem_buf <= SMEM_MAX - RED_MAX || p.R == 1) break;
        p.R /= 2; // 一個單位的區塊放不下 R 列：減半
    }
    // wk > 1：每個 task 的部分和 wk × rows_blk × NB 個 float
    const size_t per_task = p.wk > 1 ? (size_t)p.wk * p.rows_blk * nbk * 4 : 0;
    p.max_ntb = per_task ? (int)std::max<size_t>(1, std::min<size_t>(RED_MAX, SMEM_MAX - p.smem_buf) / per_task) : 1 << 30;
    p.smem_red = per_task;
    return p;
}

// 常駐 block 數（每個 kernel、每個 smem 大小查一次）
// 常駐 block 數；cache 由呼叫端（每個樣板實例各一份）提供
template <class Kern> int resident_blocks(Kern k, size_t smem, size_t &last, int &occ) {
    if (last != smem) {
        int n = 0;
        if (carve_all()) carve(k);
        if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, k, NTH, smem) != cudaSuccess || n < 1) n = 1;
        occ = n;
        last = smem;
    }
    return occ * sm_count();
}

template <int T, int NB, int R> int mv_go(kq_stream s, const MvPlan &p, const MvArgs &a) {
    auto kern = k_mv<T, NB, R>;
    // grid：常駐 block 數，但每個 block 的 task 數不超過 max_ntb（部分和放得下）
    static size_t last = (size_t)-1;
    static int occ = 0;
    int grid = std::min(p.tasks, resident_blocks(kern, p.smem_buf + (p.smem_red ? RED_MAX : 0), last, occ));
    grid = std::max(grid, (p.tasks + p.max_ntb - 1) / p.max_ntb);
    // 每個 block 的 task 數一樣多（最後一個可能少）：不會有一半 block 先做完、剩下的拖尾
    const int ntb = (p.tasks + grid - 1) / grid;
    grid = (p.tasks + ntb - 1) / ntb;
    const size_t smem = p.smem_buf + p.smem_red * ntb;
    return launch(kern, dim3(grid), dim3(NTH), smem, s, a.flags & KQ_PDL, a);
}

template <int T, int NB> int mv_nb(kq_stream s, const MvPlan &p, const MvArgs &a) {
    // R ∈ {1, 2, 4}（不超過 NB）
    if (p.R == 1) return mv_go<T, NB, 1>(s, p, a);
    if constexpr (NB >= 2) {
        if (p.R == 2) return mv_go<T, NB, 2>(s, p, a);
    }
    if constexpr (NB >= 4) {
        if (p.R == 4) return mv_go<T, NB, 4>(s, p, a);
    }
    return KQ_ESHAPE;
}

template <int T> int mv_t(kq_stream s, const MvPlan &p, const MvArgs &a, int nbk) {
    switch (nbk) {
    case 1: return mv_nb<T, 1>(s, p, a);
    case 2: return mv_nb<T, 2>(s, p, a);
    case 4: return mv_nb<T, 4>(s, p, a);
    default: return mv_nb<T, 8>(s, p, a);
    }
}

template <int T> int dq_t(kq_stream s, const void *W, int rows, int K, const int32_t *ids, float *out, int ldo) {
    const long total = (long)rows * (K / 8);
    if (total == 0) return KQ_OK;
    const size_t rowbytes = (size_t)(K / TT<T>::QB) * TT<T>::BB;
    return launch(k_dq<T>, dim3((unsigned)((total + 255) / 256)), dim3(256), 0, s, false, (const uint8_t *)W, rowbytes, K, total, ids,
                  out, ldo);
}

struct MoePlan {
    int lpr, segb, cps, nseg, ppw, nw, R, P;
    dim3 grid;
    size_t smem;
};

template <int T, int NB> int gu_nb(kq_stream s, const MoePlan &p, const MoeArgs &a) {
    return launch(k_moe_gu<T, NB>, p.grid, dim3(32 * p.nw), p.smem, s, a.flags & KQ_PDL, a);
}
template <int T> int gu_t(kq_stream s, const MoePlan &p, const MoeArgs &a, int nbk) {
    switch (nbk) {
    case 1: return gu_nb<T, 1>(s, p, a);
    case 2: return gu_nb<T, 2>(s, p, a);
    case 4: return gu_nb<T, 4>(s, p, a);
    default: return gu_nb<T, 8>(s, p, a);
    }
}
template <int T, int NB> int dn_nb(kq_stream s, const MoePlan &p, const MoeArgs &a) {
    int rc;
    if (p.R == 2) rc = launch(k_moe_dnp<T, NB, 2>, p.grid, dim3(32 * p.nw), p.smem, s, a.flags & KQ_PDL, a);
    else rc = launch(k_moe_dnp<T, NB, 1>, p.grid, dim3(32 * p.nw), p.smem, s, a.flags & KQ_PDL, a);
    if (rc) return rc;
    return launch(k_moe_comb, dim3((a.nbatch * a.D + 255) / 256), dim3(256), 0, s, a.flags & KQ_PDL, a);
}
template <int T> int dn_t(kq_stream s, const MoePlan &p, const MoeArgs &a, int nbk) {
    switch (nbk) {
    case 1: return dn_nb<T, 1>(s, p, a);
    case 2: return dn_nb<T, 2>(s, p, a);
    case 4: return dn_nb<T, 4>(s, p, a);
    default: return dn_nb<T, 8>(s, p, a);
    }
}

bool moe_ok(const kq_moe *m, int NB) {
    return m && m->E > 0 && m->D > 0 && m->I > 0 && m->topk > 0 && m->topk <= KQ_TOPK_MAX && NB >= 1 && NB <= KQ_NB_MAX;
}

#define KQ_SWITCH(type, CALL)                                                                                                          \
    switch (type) {                                                                                                                    \
    case 0: { constexpr int T = 0; CALL; }                                                                                             \
    case 1: { constexpr int T = 1; CALL; }                                                                                             \
    case 7: { constexpr int T = 7; CALL; }                                                                                             \
    case 8: { constexpr int T = 8; CALL; }                                                                                             \
    case 12: { constexpr int T = 12; CALL; }                                                                                           \
    case 13: { constexpr int T = 13; CALL; }                                                                                           \
    case 14: { constexpr int T = 14; CALL; }                                                                                           \
    case 18: { constexpr int T = 18; CALL; }                                                                                           \
    case 20: { constexpr int T = 20; CALL; }                                                                                           \
    case 21: { constexpr int T = 21; CALL; }                                                                                           \
    case 22: { constexpr int T = 22; CALL; }                                                                                           \
    case 23: { constexpr int T = 23; CALL; }                                                                                           \
    case 30: { constexpr int T = 30; CALL; }                                                                                           \
    case 42: { constexpr int T = 42; CALL; }                                                                                           \
    case 203: { constexpr int T = 203; CALL; }                                                                                         \
    case 204: { constexpr int T = 204; CALL; }                                                                                         \
    case 205: { constexpr int T = 205; CALL; }                                                                                         \
    case 206: { constexpr int T = 206; CALL; }                                                                                         \
    case 207: { constexpr int T = 207; CALL; }                                                                                         \
    case 208: { constexpr int T = 208; CALL; }                                                                                         \
    default: return KQ_ETYPE;                                                                                                          \
    }

#include "kq_sxmoe.cuh" // Strata 的 routed expert（kq_sxmoe）

} // namespace

// ================================================================ C API
extern "C" {

const char *kq_strerror(int rc) {
    switch (rc) {
    case KQ_OK: return "ok";
    case KQ_ETYPE: return "unsupported type";
    case KQ_ESHAPE: return "bad shape";
    case KQ_EALIGN: return "pointer not 16-byte aligned";
    case KQ_ECUDA: return "CUDA launch failed";
    default: return "unknown error";
    }
}

bool kq_type_ok(int type) { return tinfo(type).qb > 0; }

const char *kq_type_name(int type) {
    switch (type) {
    case 0: return "F32";
    case 1: return "F16";
    case 7: return "Q5_1";
    case 8: return "Q8_0";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 18: return "IQ3_XXS";
    case 20: return "IQ4_NL";
    case 21: return "IQ3_S";
    case 22: return "IQ2_S";
    case 23: return "IQ4_XS";
    case 30: return "BF16";
    case 42: return "Q2_0";
    case 203: return "S3_K";
    case 204: return "S4_K";
    case 205: return "S5_K";
    case 206: return "S6_K";
    case 207: return "S2_E8P";
    case 208: return "S8_K";
    default: return "?";
    }
}

int kq_block_values(int type) {
    const TInfo t = tinfo(type);
    if (!t.qb) return 0;
    return t.qb == 8 && (type == 0 || type == 1 || type == 30) ? 1 : t.qb;
}
int kq_block_bytes(int type) {
    const TInfo t = tinfo(type);
    if (!t.qb) return 0;
    return (type == 0 || type == 1 || type == 30) ? t.bb / 8 : t.bb;
}
size_t kq_row_bytes(int type, int K) {
    const TInfo t = tinfo(type);
    if (!t.qb || K <= 0 || K % t.qb) return 0;
    return (size_t)(K / t.qb) * t.bb;
}

int kq_set_e8p_table(const uint8_t *host_tab) {
    if (!host_tab) return KQ_ESHAPE;
    if (cudaMemcpyToSymbol(e8p_tab, host_tab, sizeof(e8p_tab)) != cudaSuccess) {
        (void)cudaGetLastError();
        return KQ_ECUDA;
    }
    return KQ_OK;
}

int kq_dequant(kq_stream s, const void *W, int type, int rows, int K, float *out) {
    if (!kq_type_ok(type)) return KQ_ETYPE;
    if (rows < 0 || !kq_row_bytes(type, K)) return KQ_ESHAPE;
    if (!al16(W) || !al16(out)) return KQ_EALIGN;
    KQ_SWITCH(type, return dq_t<T>(s, W, rows, K, nullptr, out, K))
}

int kq_get_rows(kq_stream s, const void *W, int type, int K, const int32_t *ids, int n, float *out, int ldo) {
    if (!kq_type_ok(type)) return KQ_ETYPE;
    if (n < 0 || !kq_row_bytes(type, K) || ldo < K || ldo % 4) return KQ_ESHAPE;
    if (!al16(W) || !al16(out)) return KQ_EALIGN;
    KQ_SWITCH(type, return dq_t<T>(s, W, n, K, ids, out, ldo))
}

int kq_matvec_info(int type, int N, int K, int NB, kq_mv_info *out) {
    const TInfo ti = tinfo(type);
    if (!ti.qb) return KQ_ETYPE;
    if (N <= 0 || NB < 1 || NB > KQ_NB_MAX || !kq_row_bytes(type, K)) return KQ_ESHAPE;
    const MvPlan p = mv_plan(ti, N, K, NB);
    if (out) *out = {p.lpr, p.wk, NTH / 32, p.rows_blk, p.tasks, (int)(p.smem_buf + p.smem_red)};
    return KQ_OK;
}

// NB > KQ_NB_MAX：kq_gemm_i8.cu（S8_K 走 INT8 tensor core GEMM，其他型別每 8 列一組走這裡的 matvec）
extern "C" int kq_gemm_mv(kq_stream s, const kq_mv_part *parts, int n, int K, const float *x, int ldx, const float *scale, int NB,
                          unsigned flags);

int kq_matvec_ex(kq_stream s, const void *W, int type, int N, int K, const float *x, int ldx, float *y, int ldy, const float *scale,
                 int NB, unsigned flags) {
    if (NB > KQ_NB_MAX) {
        const kq_mv_part q = {W, type, N, y, ldy};
        return kq_gemm_mv(s, &q, 1, K, x, ldx, scale, NB, flags);
    }
    const TInfo ti = tinfo(type);
    if (!ti.qb) return KQ_ETYPE;
    if (!ldx) ldx = K;
    if (!ldy) ldy = N;
    if (N <= 0 || NB < 1 || NB > KQ_NB_MAX || !kq_row_bytes(type, K) || K % 8 || ldx < K || ldy < N || ldx % 4) return KQ_ESHAPE;
    if (!al16(W) || !al16(x)) return KQ_EALIGN;
    const MvPlan p = mv_plan(ti, N, K, NB);
    if (p.smem_buf + p.smem_red > SMEM_MAX) return KQ_ESHAPE;
    const MvArgs a = {(const uint8_t *)W, N, K, x, ldx, y, ldy, scale, NB, flags, p.lpr, p.wk, p.kpart, p.segb, p.cps};
    const int nbk = nb_bucket(NB);
    KQ_SWITCH(type, return mv_t<T>(s, p, a, nbk))
}

int kq_matvec(kq_stream s, const void *W, int type, int N, int K, const float *x, float *y, int NB, unsigned flags) {
    return kq_matvec_ex(s, W, type, N, K, x, 0, y, 0, nullptr, NB, flags);
}

int kq_matvec_multi(kq_stream s, const kq_mv_part *parts, int n, int K, const float *x, int ldx, int NB, unsigned flags) {
    if (parts && n >= 1 && n <= KQ_MULTI_MAX && NB > KQ_NB_MAX) return kq_gemm_mv(s, parts, n, K, x, ldx, nullptr, NB, flags);
    if (!parts || n < 1 || n > KQ_MULTI_MAX || NB < 1 || NB > KQ_NB_MAX) return KQ_ESHAPE;
    if (NB > 1 || n == 1) {
        for (int i = 0; i < n; i++) {
            const kq_mv_part &q = parts[i];
            const int rc = kq_matvec_ex(s, q.W, q.type, q.N, K, x, ldx, q.y, q.ldy, nullptr, NB, flags);
            if (rc) return rc;
        }
        return KQ_OK;
    }
    if (!ldx) ldx = K;
    MultiArgs m = {};
    m.n = n;
    MvPlan pl[KQ_MULTI_MAX];
    double bytes[KQ_MULTI_MAX], total = 0;
    size_t smax = 0;
    for (int i = 0; i < n; i++) {
        const kq_mv_part &q = parts[i];
        const TInfo ti = tinfo(q.type);
        if (!ti.qb) return KQ_ETYPE;
        const int ldy = q.ldy ? q.ldy : q.N;
        if (q.N <= 0 || !kq_row_bytes(q.type, K) || K % 8 || ldx < K || ldy < q.N || ldx % 4) return KQ_ESHAPE;
        if (!al16(q.W) || !al16(x)) return KQ_EALIGN;
        pl[i] = mv_plan(ti, q.N, K, 1);
        if (pl[i].smem_buf + pl[i].smem_red > SMEM_MAX) return KQ_ESHAPE;
        m.p[i] = {(const uint8_t *)q.W, q.N, K, x, ldx, q.y, ldy, nullptr, 1, flags, pl[i].lpr, pl[i].wk, pl[i].kpart, pl[i].segb, pl[i].cps};
        m.type[i] = q.type;
        bytes[i] = (double)kq_row_bytes(q.type, K) * q.N;
        total += bytes[i];
        smax = std::max(smax, pl[i].smem_buf + (pl[i].smem_red ? RED_MAX : 0));
    }
    // 常駐 block 依位元組比例分給各個矩陣；每個矩陣照 mv_go 的規則（task 平均分、部分和放得下）
    static size_t last = (size_t)-1;
    static int occ = 0;
    const int res = resident_blocks(k_mv_multi, smax, last, occ);
    size_t smem = 0;
    int off = 0;
    for (int i = 0; i < n; i++) {
        const MvPlan &p = pl[i];
        int g = std::min(p.tasks, std::max(1, (int)(res * bytes[i] / total)));
        g = std::max(g, (p.tasks + p.max_ntb - 1) / p.max_ntb);
        const int ntb = (p.tasks + g - 1) / g;
        g = (p.tasks + ntb - 1) / ntb;
        smem = std::max(smem, p.smem_buf + p.smem_red * ntb);
        m.boff[i] = off;
        off += g;
    }
    m.boff[n] = off;
    return launch(k_mv_multi, dim3(off), dim3(NTH), smem, s, flags & KQ_PDL, m);
}

int kq_moe_gate_up(kq_stream s, const kq_moe *m, const float *x, int ldx, const int32_t *ids, float *H, int NB, unsigned flags) {
    if (!moe_ok(m, NB)) return KQ_ESHAPE;
    const TInfo ti = tinfo(m->type_gu);
    if (!ti.qb) return KQ_ETYPE;
    if (!ldx) ldx = m->D;
    if (!kq_row_bytes(m->type_gu, m->D) || ldx < m->D || ldx % 4) return KQ_ESHAPE;
    if (!al16(m->Wg) || !al16(m->Wu) || !al16(x)) return KQ_EALIGN;
    MoePlan p = {};
    p.lpr = pick_lpr(m->D);
    const int G = 32 / p.lpr, nblk = m->D / ti.qb;
    p.P = 2 * G;
    seg_plan(ti, p.lpr, p.P, nblk, p.segb, p.cps);
    p.nseg = (nblk + p.segb - 1) / p.segb;
    p.nw = 8;
    p.ppw = NB >= 4 ? 4 : 1;
    const int pairs = p.nw * p.ppw * G;
    p.grid = dim3((m->I + pairs - 1) / pairs, NB * m->topk);
    p.smem = (size_t)p.nw * 2 * p.P * p.cps * 16;
    if (p.smem > SMEM_MAX) return KQ_ESHAPE;
    const MoeArgs a = {(const uint8_t *)m->Wg, (const uint8_t *)m->Wu, nullptr, m->E, m->D, m->I, m->topk, x, ldx, ids, nullptr, H, 0,
                       NB, flags, p.lpr, p.segb, p.cps, p.nseg, p.ppw, p.nw, nullptr};
    const int nbk = nb_bucket(NB);
    KQ_SWITCH(m->type_gu, return gu_t<T>(s, p, a, nbk))
}

int kq_moe_down(kq_stream s, const kq_moe *m, const float *H, const int32_t *ids, const float *wts, float *ws, float *out, int ldo,
                int NB, unsigned flags) {
    if (!moe_ok(m, NB)) return KQ_ESHAPE;
    const TInfo ti = tinfo(m->type_d);
    if (!ti.qb) return KQ_ETYPE;
    if (!ldo) ldo = m->D;
    if (!kq_row_bytes(m->type_d, m->I) || m->I % 8 || ldo < m->D) return KQ_ESHAPE;
    if (!al16(m->Wd) || !al16(H)) return KQ_EALIGN;
    MoePlan p = {};
    p.lpr = pick_lpr(m->I);
    const int G = 32 / p.lpr, nblk = m->I / ti.qb;
    p.R = NB >= 4 ? 2 : 1;
    p.P = G * p.R;
    seg_plan(ti, p.lpr, p.P, nblk, p.segb, p.cps);
    p.nseg = (nblk + p.segb - 1) / p.segb;
    p.nw = 8;
    p.ppw = NB >= 4 ? 4 : 1;
    const int rows = p.nw * p.ppw * p.P;
    p.grid = dim3((m->D + rows - 1) / rows, NB * m->topk);
    p.smem = (size_t)p.nw * 2 * p.P * p.cps * 16;
    if (p.smem > SMEM_MAX) return KQ_ESHAPE;
    const MoeArgs a = {nullptr, nullptr, (const uint8_t *)m->Wd, m->E, m->D, m->I, m->topk, H, 0, ids, wts, out, ldo,
                       NB, flags, p.lpr, p.segb, p.cps, p.nseg, p.ppw, p.nw, ws};
    const int nbk = nb_bucket(NB);
    KQ_SWITCH(m->type_d, return dn_t<T>(s, p, a, nbk))
}


int kq_sxmoe_gate_up(kq_stream s, const kq_sxmoe *m, const kq_qx *qx, const int32_t *ids, float *A, int NB, unsigned flags) {
    if (!sxmoe_ok(m, NB) || !qx || qx->K != m->D) return KQ_ESHAPE;
    if (!al16(A) || !al16(qx->q[0]) || !al16(qx->q[1]) || !al16(qx->q[2]) || !al16(qx->xs)) return KQ_EALIGN;
    SxArgs a = sx_args(m, ids, NB, flags);
    for (int i = 0; i < 3; i++) a.q[i] = qx->q[i];
    a.xs = qx->xs;
    a.out = A;
    return sx_run<true>(s, a);
}

int kq_sxmoe_fwht_down(kq_stream s, const kq_sxmoe *m, const float *A, const int32_t *ids, const float *wts, float *ws, float *out, int ldo,
                       int NB, unsigned flags) {
    if (!sxmoe_ok(m, NB)) return KQ_ESHAPE;
    if (!ldo) ldo = m->D;
    if (ldo < m->D) return KQ_ESHAPE;
    if (!al16(A)) return KQ_EALIGN;
    const bool pdl = flags & KQ_PDL;
    const int nw = NB * m->topk * (SX_I / 128);
    if (const int rc = launch(k_sx_fq, dim3((nw + 7) / 8), dim3(256), 0, s, pdl, A, NB * m->topk, pdl_e(flags & KQ_PDL, PDLE_QACT))) return rc;
    SxArgs a = sx_args(m, ids, NB, flags);
    a.wts = wts, a.out = out, a.ldo = ldo, a.ws = ws;
    if (const int rc = sx_run<false>(s, a)) return rc;
    return launch(k_sx_comb, dim3((NB * SX_D + 255) / 256), dim3(256), 0, s, pdl, a);
}

int kq_sxmoe_q8_gate_up(kq_stream s, const kq_sxmoe *m, const kq_qx *qx, const int32_t *ids, float *A, int NB, unsigned flags) {
    if (!sxmoe_ok(m, NB) || m->sxd || !qx || qx->K != m->D) return KQ_ESHAPE;
    if (!al16(A) || !al16(qx->q[0]) || !al16(qx->q[1]) || (SX_NSL == 3 && !al16(qx->q[2])) || !al16(qx->xs)) return KQ_EALIGN;
    SxArgs a = sx_args(m, ids, NB, flags);
    for (int i = 0; i < 3; i++) a.q[i] = qx->q[i];
    a.xs = qx->xs;
    a.out = A;
    return sxq_run<true>(s, a);
}

int kq_sxmoe_q8_down(kq_stream s, const kq_sxmoe *m, const float *A, const int32_t *ids, const float *wts, float *ws, float *out, int ldo, int NB,
                     unsigned flags) {
    if (!sxmoe_ok(m, NB) || m->sxd) return KQ_ESHAPE;
    if (!ldo) ldo = m->D;
    if (ldo < m->D) return KQ_ESHAPE;
    if (!al16(A)) return KQ_EALIGN;
    const bool pdl = flags & KQ_PDL;
    const int nw = NB * m->topk * (SX_I / 128);
    if (const int rc = launch(k_sxq_q, dim3((nw + 7) / 8), dim3(256), 0, s, pdl, A, NB * m->topk, pdl_e(flags & KQ_PDL, PDLE_QACT))) return rc;
    SxArgs a = sx_args(m, ids, NB, flags);
    a.wts = wts, a.out = out, a.ldo = ldo, a.ws = ws;
    if (sxq_merge()) return sxq_dc_run(s, a);
    if (const int rc = sxq_run<false>(s, a)) return rc;
    return launch(k_sxq_comb, dim3((NB * SX_D + 255) / 256), dim3(256), 0, s, pdl, a);
}

} // extern "C"
