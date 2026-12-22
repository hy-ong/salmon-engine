// kops：取樣的分佈與抽樣（同 engine_cpu.c 的 rng_next、make_dist 的後半、dist_draw）。kops_sample（lm.cu）與 kops_spec_accept（spec.cu）共用。
// float 的 exp 與除法、double 的加總，結果同 CPU 的順序。exp 用 CUDA 的 expf，與 glibc 的最後一位可能不同（同一組 logits 與 rng 偶爾抽出不同的 token）。
// GB10 的 FP64 很慢（一個相依的運算約 0.2 µs），常見情況改用整數算出同樣的結果：
//  - 依序的 double 加總 → 整數的前綴和（seq_sum）；
//  - (float)((double)a / S) → float-float 近似，離 float 的中點太近時才用 FP64（div_fd）；
//  - rng_unif · tot、依序減到 ≤ 0 → 整數的乘法與前綴和。
// 做不到（NaN / inf、加總的二進位指數不確定、極小的值）時改回原本的寫法（執行緒 0 依序做），結果一樣。
#pragma once
#include "common.cuh"

namespace kops {

constexpr int DMAX = 256, SP_T = 256; // 前幾名的上限；make_dist 的 block 大小（一個執行緒一名）

__device__ __forceinline__ uint64_t rng_next(uint64_t &x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
__device__ __forceinline__ double rng_unif(uint64_t &x) { return (double)(rng_next(x) >> 11) * (1.0 / 9007199254740992.0); }

// 前 k 名的設定換算（同 make_dist：top_k ≤ 0 或 ≥ 256 → 256）
__host__ __device__ __forceinline__ int dist_k(int top_k) { return top_k > 0 && top_k < DMAX ? top_k : DMAX; }

// make_dist / dist_draw 的 shared memory
struct dist_smem {
    unsigned long long s[2][8], s2[2][8]; // 歸約：各 warp 的部分結果（兩組輪流）
    int mn[2][8], mx[2][8];
    unsigned fl[2][8];
    unsigned long long F[DMAX]; // 前綴和
    unsigned long long q0;
    double d[2];
    int i[4];
    float qv[DMAX]; // softmax 的機率（top-p 之前）
};
struct dred {
    unsigned long long s, s2;
    int mn, mx;
    unsigned fl;
};
constexpr int DBIG = 0x7fffffff, DNEG = (int)0x80000000;

// v ≥ 0 有限：v = m·2^(e − 23)
__device__ __forceinline__ void fdec(float v, uint32_t &m, int &e) {
    const uint32_t b = __float_as_uint(v), ex = (b >> 23) & 0xffu;
    m = b & 0x7fffffu;
    if (ex) { m |= 0x800000u; e = (int)ex - 127; } else e = -126;
}
__device__ __forceinline__ double pow2d(int e) { return __longlong_as_double((long long)(e + 1023) << 52); }
// N·2^e → double（就近取偶）；超出正規範圍回傳 false
__device__ __forceinline__ bool mk_double(unsigned long long N, int e, double &d) {
    if (N == 0) {
        d = 0.0;
        return true;
    }
    int msb = 63 - __clzll((long long)N);
    unsigned long long m;
    if (msb <= 52) m = N << (52 - msb);
    else {
        const int sh = msb - 52;
        m = N >> sh;
        const unsigned long long rem = N & ((1ull << sh) - 1), half = 1ull << (sh - 1);
        if (rem > half || (rem == half && (m & 1ull))) m++;
        if (m >> 53) { m >>= 1; msb++; }
    }
    const int be = e + msb + 1023;
    if (be <= 0 || be >= 2047) return false;
    d = __longlong_as_double(((long long)be << 52) | (long long)(m & 0xfffffffffffffull));
    return true;
}
// v（≥ 0 有限 float）÷ 2^(eu − 52)：不是整數回傳 false；≥ 2^54 的夾在 2^54
__device__ __forceinline__ bool to_units(float v, int eu, unsigned long long &Q) {
    uint32_t m;
    int e;
    fdec(v, m, e);
    Q = 0;
    if (!m) return true;
    const int sh = e + 29 - eu;
    if (sh >= 0) {
        Q = sh >= 40 ? (1ull << 54) : min((unsigned long long)m << sh, 1ull << 54);
        return true;
    }
    const int d = -sh;
    if (d >= 24 || (m & ((1u << d) - 1u))) return false;
    Q = m >> d;
    return true;
}
// (float)((double)a / S)（兩次捨入同原本），a ≥ 0。float-float 近似 a / S（誤差 < 2^-18 ulp），離 float 的中點超過 2^-15 ulp 時
// 就近取整與原本相同；太近、S 或 a 不是正規的有限值、結果不是正規數時用 FP64 算
__device__ __forceinline__ float div_fd(float a, double S) {
    const uint32_t ab = __float_as_uint(a);
    if (ab == 0) return 0.0f;
    const unsigned long long sb = (unsigned long long)__double_as_longlong(S);
    const int se = (int)(sb >> 52);
    int ae = (int)(ab >> 23);
    uint32_t ma = ab & 0x7fffffu;
    bool slow = se < 1 || se > 2046 || ae > 254;
    if (ae == 0) { // 非正規的 a：正規化
        const int lz = __clz((int)ma) - 8;
        ma <<= lz;
        ae = 1 - lz;
    } else ma |= 0x800000u;
    // ρ = ma / (T·2^-29) ∈ (0.5, 2)，T = S 的 53 位尾數；a / S = ρ·2^(ae − se + 896)
    const unsigned long long T = (sb & 0xfffffffffffffull) | (1ull << 52);
    const float Th = __uint2float_rn((uint32_t)(T >> 29));
    const float Tl = __fmul_rn(__uint2float_rn((uint32_t)(T & 0x1fffffffu)), 0x1p-29f);
    const float Mh = __uint2float_rn(ma);
    float rc; // 1 / Th（誤差 ≤ 1 ulp）
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rc) : "f"(Th));
    const float q1 = __fmul_rn(Mh, rc);
    const float rem = __fmaf_rn(-q1, Th, Mh);
    const float q2 = __fmul_rn(__fmaf_rn(-q1, Tl, rem), rc);
    const float r0 = __fadd_rn(q1, q2);
    const float e = __fadd_rn(__fsub_rn(q1, r0), q2);
    const uint32_t rb = __float_as_uint(r0);
    const float hu = __uint_as_float(((rb >> 23) - 24u) << 23); // ulp(r0) / 2
    // 離最近的中點多遠：r0 是 2 的冪時下面的間隔只有一半
    const float d = (rb & 0x7fffffu) ? fabsf(fabsf(e) - hu) : (e >= 0.0f ? hu - e : __fmaf_rn(0.5f, hu, e));
    const int ex = (int)(rb >> 23) + ae - se + 896;
    if (!slow && d > hu * 0x1p-14f && ex >= 1 && ex <= 254) return __uint_as_float((rb & 0x7fffffu) | ((uint32_t)ex << 23));
    return (float)((double)a / S);
}

// 歸約（W = 32：只有 warp 0 參與，沒有 block barrier；W = SP_T：整個 block，一個 barrier）。FM：用到哪些欄位。之前寫的 smem 之後看得到。
// ph：兩組輪流（連續兩次之間一定有 barrier）；呼叫前後的 smem 讀寫由呼叫的人用 dsync 隔開
template <int FM>
__device__ __forceinline__ dred dwarp(dred r) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        if (FM & 1) r.s += __shfl_xor_sync(0xffffffffu, r.s, o);
        if (FM & 2) r.s2 += __shfl_xor_sync(0xffffffffu, r.s2, o);
        if (FM & 4) r.mn = min(r.mn, __shfl_xor_sync(0xffffffffu, r.mn, o));
        if (FM & 8) r.mx = max(r.mx, __shfl_xor_sync(0xffffffffu, r.mx, o));
        if (FM & 16) r.fl |= __shfl_xor_sync(0xffffffffu, r.fl, o);
    }
    return r;
}
template <int W> __device__ __forceinline__ void dsync() {
    if (W == 32) __syncwarp();
    else __syncthreads();
}
template <int W, int FM>
__device__ __forceinline__ dred dall(int &ph, dred r, dist_smem &Y) {
    r = dwarp<FM>(r);
    if (W == 32) {
        __syncwarp();
        return r;
    }
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) {
        if (FM & 1) Y.s[ph][w] = r.s;
        if (FM & 2) Y.s2[ph][w] = r.s2;
        if (FM & 4) Y.mn[ph][w] = r.mn;
        if (FM & 8) Y.mx[ph][w] = r.mx;
        if (FM & 16) Y.fl[ph][w] = r.fl;
    }
    __syncthreads();
    dred t = {0, 0, DBIG, DNEG, 0};
#pragma unroll
    for (int q = 0; q < W / 32; q++) {
        if (FM & 1) t.s += Y.s[ph][q];
        if (FM & 2) t.s2 += Y.s2[ph][q];
        if (FM & 4) t.mn = min(t.mn, Y.mn[ph][q]);
        if (FM & 8) t.mx = max(t.mx, Y.mx[ph][q]);
        if (FM & 16) t.fl |= Y.fl[ph][q];
    }
    ph ^= 1;
    return t;
}
// c 的前綴和（含自己；t.s = 總和），r 的其他欄位同 dall
template <int W, int FM>
__device__ __forceinline__ unsigned long long dscan(int &ph, unsigned long long c, dred r, dred &t, dist_smem &Y) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    unsigned long long x = c;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const unsigned long long y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    r = dwarp<FM & ~1>(r);
    if (W == 32) {
        __syncwarp();
        t = r;
        t.s = __shfl_sync(0xffffffffu, x, 31);
        return x;
    }
    if (lane == 31) Y.s[ph][w] = x;
    if (lane == 0) {
        if (FM & 2) Y.s2[ph][w] = r.s2;
        if (FM & 4) Y.mn[ph][w] = r.mn;
        if (FM & 8) Y.mx[ph][w] = r.mx;
        if (FM & 16) Y.fl[ph][w] = r.fl;
    }
    __syncthreads();
    t = dred{0, 0, DBIG, DNEG, 0};
    unsigned long long off = 0;
#pragma unroll
    for (int q = 0; q < W / 32; q++) {
        const unsigned long long v = Y.s[ph][q];
        if (q < w) off += v;
        t.s += v;
        if (FM & 2) t.s2 += Y.s2[ph][q];
        if (FM & 4) t.mn = min(t.mn, Y.mn[ph][q]);
        if (FM & 8) t.mx = max(t.mx, Y.mx[ph][q]);
        if (FM & 16) t.fl |= Y.fl[ph][q];
    }
    ph ^= 1;
    return x + off;
}

// 依序的 double 加總（for i < n：s += v_i，v_i 是 float、0 ≤ v_i ≤ 1）用整數算：結果 = tt·2^(E − 52)，tt < 2^53；做不到回傳 false。
// 執行緒 i 拿第 i 個（act = 有沒有這一個）。u = 2^(E − 52)，E = 總和的二進位指數：
//  - v 是 u 的倍數（頭）：加進去一定精確；
//  - 不是（尾）：只要加的當時部分和已經在 [2^E, 2^(E+1))，結果 = 部分和 + round(v / u)·u；剛好一半時取偶數（看部分和的奇偶）。
// 檢查：第一個尾之前的部分和 ≥ 2^E、總和 < 2^(E+1)、E 由截斷的整數和算出且不在兩個 binade 的邊界上
template <int W>
__device__ bool seq_sum(float v, bool act, unsigned long long &tto, int &Eo, dist_smem &Y, int &ph) {
    const int i = threadIdx.x, lane = i & 31, w = i >> 5;
    const bool bad = act && __float_as_uint(v) > 0x3f800000u; // 負、NaN、inf、> 1
    uint32_t m = 0;
    int e = -126;
    if (act && !bad) fdec(v, m, e);
    const int sa = e + 29;
    const unsigned long long tr = m == 0 ? 0ull : sa >= 0 ? (unsigned long long)m << sa : (-sa >= 24 ? 0ull : (unsigned long long)(m >> -sa));
    const dred r1 = dall<W, 1 | 16>(ph, dred{tr, 0, DBIG, DNEG, (bad ? 1u : 0u) | (m ? 2u : 0u)}, Y);
    if (r1.fl & 1u) return false;
    const unsigned long long xs = r1.s;
    if (xs == 0) {
        if (r1.fl & 2u) return false;
        tto = 0;
        Eo = 0;
        return true;
    }
    const int lx = 63 - __clzll((long long)xs);
    if (63 - __clzll((long long)(xs + W)) != lx) return false;
    const int E = lx - 52;
    unsigned long long c = 0;
    bool tail = false, tie = false;
    if (m) {
        const int sh = e + 29 - E;
        if (sh >= 0) c = (unsigned long long)m << sh;
        else {
            const int d = -sh;
            if (d >= 25) tail = true;
            else {
                const uint32_t low = m & ((1u << d) - 1u), half = 1u << (d - 1);
                c = m >> d;
                if (low) {
                    tail = true;
                    if (low > half) c++;
                    else if (low == half) tie = true;
                }
            }
        }
    }
    dred t;
    const bool head = m && !tail;
    const unsigned long long F = dscan<W, 2 | 4 | 8 | 16>(ph, c, dred{0, head ? c : 0ull, tail ? i : DBIG, head ? i : DNEG, tie ? 1u : 0u}, t, Y);
    unsigned long long tt = t.s;
    const int t0 = t.mn;
    bool ok = true;
    if (t0 != DBIG) {
        if (t.mx < t0) ok = t.s2 >= (1ull << 52); // 頭都在第一個尾之前：那時的部分和 = 頭的總和
        else if (W == 32) ok = __shfl_sync(0xffffffffu, F - c, t0) >= (1ull << 52);
        else {
            if (i == t0) Y.q0 = F - c;
            __syncthreads();
            ok = Y.q0 >= (1ull << 52);
        }
    }
    if (t.fl & 1u) { // 剛好一半的：看當時部分和的奇偶（前一個一半的之後一定是偶數）
        const unsigned tm = __ballot_sync(0xffffffffu, tie), pm = __ballot_sync(0xffffffffu, (F & 1ull) != 0);
        unsigned xj = 0;
        if (W == 32) {
            if (tie) {
                const unsigned below = tm & ((1u << lane) - 1u);
                const unsigned pp = below ? (pm >> (31 - __clz((int)below))) & 1u : 0u;
                xj = ((unsigned)F & 1u) ^ pp;
            }
        } else {
            if (lane == 0) Y.mx[ph][w] = tm ? (int)(2u | ((pm >> (31 - __clz((int)tm))) & 1u)) : 0;
            __syncthreads();
            if (tie) {
                const unsigned below = tm & ((1u << lane) - 1u);
                unsigned pp = 0;
                if (below) pp = (pm >> (31 - __clz((int)below))) & 1u;
                else
                    for (int q = w - 1; q >= 0; q--)
                        if (Y.mx[ph][q]) { pp = (unsigned)Y.mx[ph][q] & 1u; break; }
                xj = ((unsigned)F & 1u) ^ pp;
            }
            ph ^= 1;
        }
        tt += dall<W, 1>(ph, dred{xj, 0, DBIG, DNEG, 0}, Y).s;
    }
    tto = tt;
    Eo = E;
    return ok && tt < (1ull << 53);
}

// 一列的分佈（同 CPU 的 make_dist）：前 n 個（vals 已依值由大到小）→ p[]，回傳保留幾個（keep）；pv = 自己的 p（i < keep，否則 0）。
// W = 32：n ≤ 32，warp 0 呼叫；W = SP_T：整個 block 呼叫（一個執行緒一名）
template <int W>
__device__ int make_dist(const float *vals, int n, float T, float top_p, float *p, float &pv, dist_smem &Y) {
    const int i = threadIdx.x;
    int ph = 0;
    const float mx = vals[0];
    const float a = i < n ? expf((vals[i] - mx) / T) : 0.0f;
    if (i < n) p[i] = a;
    unsigned long long tt;
    int E;
    double S;
    if (!(seq_sum<W>(a, i < n, tt, E, Y, ph) && mk_double(tt, E - 52, S))) {
        dsync<W>();
        if (i == 0) {
            double s = 0;
            for (int k = 0; k < n; k++) s += p[k];
            Y.d[0] = s;
        }
        dsync<W>();
        S = Y.d[0];
    }
    const float q = i < n ? div_fd(a, S) : 0.0f;
    if (i < n) Y.qv[i] = q;
    int keep = n;
    double s2 = 0;
    if (top_p > 0 && top_p < 1) { // 累加到 ≥ top_p 為止（整數：q 是 2^(et − 52) 的倍數時）
        bool done = false;
        uint32_t mt;
        int et;
        fdec(top_p, mt, et);
        if (et >= -60) {
            const bool bq = i < n && !(q >= 0.0f && q <= 1.0f);
            unsigned long long Q = 0;
            const bool nm = i < n && !bq && !to_units(q, et, Q);
            if (nm) Q = 0;
            dred t;
            const unsigned long long F = dscan<W, 4 | 16>(ph, Q, dred{0, 0, nm ? i : DBIG, DNEG, bq ? 1u : 0u}, t, Y);
            if (!(t.fl & 1u)) {
                const int m0 = t.mn; // 第一個不是倍數的
                const unsigned long long TPu = (unsigned long long)mt << 29;
                Y.F[i] = F;
                const int K = dall<W, 4>(ph, dred{0, 0, (i < n && F >= TPu && F - Q < TPu) ? i : DBIG, DNEG, 0}, Y).mn;
                if (K < n && K < m0) {
                    keep = K + 1;
                    const unsigned long long Fp = K ? Y.F[K - 1] : 0ull;
                    const float qK = Y.qv[K];
                    unsigned long long QK;
                    to_units(qK, et, QK);
                    if (QK < (1ull << 54)) done = mk_double(Fp + QK, et - 52, s2);
                    if (!done) {
                        s2 = (double)Fp * pow2d(et - 52) + (double)qK;
                        done = true;
                    }
                } else if (m0 < n) {
                    const double c = (m0 ? (double)Y.F[m0 - 1] : 0.0) * pow2d(et - 52) + (double)Y.qv[m0];
                    if (c >= top_p) { keep = m0 + 1; s2 = c; done = true; }
                } else {
                    keep = n;
                    done = mk_double(t.s, et - 52, s2);
                }
            }
        }
        if (!done) {
            dsync<W>();
            if (i == 0) {
                double c = 0;
                int kp = n;
                for (int k = 0; k < n; k++) {
                    c += Y.qv[k];
                    if (c >= top_p) { kp = k + 1; break; }
                }
                double t2 = 0;
                for (int k = 0; k < kp; k++) t2 += Y.qv[k];
                Y.d[1] = t2;
                Y.i[2] = kp;
            }
            dsync<W>();
            s2 = Y.d[1];
            keep = Y.i[2];
        }
    } else {
        unsigned long long t2;
        int E2;
        if (!(seq_sum<W>(q, i < n, t2, E2, Y, ph) && mk_double(t2, E2 - 52, s2))) {
            dsync<W>();
            if (i == 0) {
                double s = 0;
                for (int k = 0; k < n; k++) s += Y.qv[k];
                Y.d[1] = s;
            }
            dsync<W>();
            s2 = Y.d[1];
        }
    }
    pv = i < keep ? div_fd(q, s2) : 0.0f;
    if (i < n) p[i] = i < keep ? pv : q;
    dsync<W>();
    return keep;
}
// 抽一個（同 CPU 的 dist_draw）；exclude ≥ 0 時排除該 token（推測取樣拒絕後的重抽）。呼叫的執行緒同 make_dist，pv = make_dist 給的。
// 每個執行緒的 rng 一樣前進（沒抽就不動）
template <int W>
__device__ int32_t dist_draw(const int32_t *id, const float *p, float pv, int n, uint64_t &rng, int32_t exclude, dist_smem &Y) {
    const int i = threadIdx.x;
    int ph = 0;
    const bool act = i < n && id[i] != exclude;
    const float r = act ? pv : 0.0f;
    unsigned long long tt;
    int E;
    int res = -1; // ≥ 0：位置；−3：id[0]；−1：執行緒 0 依序做
    bool haveu = false;
    double ud = 0;
    if (seq_sum<W>(r, act, tt, E, Y, ph)) {
        if (tt == 0) return id[0]; // tot ≤ 0
        const unsigned long long R = rng_next(rng) >> 11;
        if (R == 0) res = dall<W, 4>(ph, dred{0, 0, act ? i : DBIG, DNEG, 0}, Y).mn; // u = 0：第一個沒排除的
        else {
            // u = rng_unif · tot = RN(R·tt)·2^(E − 105)（R·tt < 2^106）= U·2^(eu − 52)
            const unsigned long long lo = R * tt, hi = __umul64hi(R, tt);
            const int msb = hi ? 127 - __clzll((long long)hi) : 63 - __clzll((long long)lo);
            unsigned long long U;
            int eu = msb + E - 105;
            if (msb <= 52) U = lo << (52 - msb);
            else {
                const int s = msb - 52;
                U = (lo >> s) | (hi << (64 - s));
                const unsigned long long rem = lo & ((1ull << s) - 1), half = 1ull << (s - 1);
                if (rem > half || (rem == half && (U & 1ull))) U++;
                if (U >> 53) { U >>= 1; eu++; }
            }
            // 依序 u −= p：p 都是 2^(eu − 52) 的倍數時 u 一直精確，第一個前綴和 ≥ U 的就是
            unsigned long long Rq = 0;
            const bool nm = act && !to_units(r, eu, Rq);
            if (nm) Rq = 0;
            dred t;
            const unsigned long long F = dscan<W, 4 | 8>(ph, Rq, dred{0, 0, nm ? i : DBIG, act ? i : DNEG, 0}, t, Y);
            const int m0 = t.mn, la = t.mx;
            Y.F[i] = F;
            const int is = dall<W, 4>(ph, dred{0, 0, (i < n && F >= U && F - Rq < U) ? i : DBIG, DNEG, 0}, Y).mn;
            if (is < n && is < m0) res = is;
            else if (m0 < n) { // 第 m0 個不是倍數：之前的精確，m0 這一步用 FP64
                haveu = mk_double(U, eu - 52, ud);
                if (haveu) res = (ud - (m0 ? (double)Y.F[m0 - 1] : 0.0) * pow2d(eu - 52)) - (double)p[m0] <= 0 ? m0 : -1;
            } else res = la >= 0 ? la : -3; // 沒減到 ≤ 0：最後一個沒排除的
        }
    }
    if (res == -1) {
        dsync<W>();
        if (i == 0) {
            int32_t o = -1;
            double u = ud;
            if (!haveu) {
                double tot = 0;
                for (int k = 0; k < n; k++)
                    if (id[k] != exclude) tot += p[k];
                if (tot <= 0) o = 0;
                else u = rng_unif(rng) * tot;
            }
            if (o < 0) {
                for (int k = 0; k < n; k++) {
                    if (id[k] == exclude) continue;
                    u -= p[k];
                    if (u <= 0) { o = k; break; }
                }
            }
            if (o < 0) {
                for (int k = n - 1; k >= 0; k--)
                    if (id[k] != exclude) { o = k; break; }
                if (o < 0) o = 0;
            }
            Y.i[3] = o;
            Y.q0 = rng;
        }
        dsync<W>();
        res = Y.i[3];
        rng = Y.q0;
    }
    return id[res < 0 ? 0 : res];
}

} // namespace kops
