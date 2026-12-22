// qwenark kdraft：DFlash2 drafter 的 CUDA kernel 與主程式（API 見 kdraft.h）。
// 數學對照 qwental 1.8.0 kernels/dflash.metal、df_q4.metal、src/engine.c（df_ctx、df_draft、df_accept），
// 那邊又對照 Strata 的 dflash2 實作與 tools/dflash2/dflash2_ref.py（MIT）。加總順序不保證逐位元相同。
//
// 矩陣（Q4_0、draft head 的 Q6_K）在載入時重排成 tensor core 用的 tile（kd_load.cu），數值與位元組數不變：
//   Q4_0：16 列 × 64 值一個 tile，每個 lane 一個 uint4 nibble（列 g、g + 8 × 兩個區塊各 4 位元組）+ 一個 uint2 的 4 個 FP16 d。
//         mma.m16n8k16 的 A = (q − 8)（FP16 精確）、B = x（FP16，8 個 token），每個區塊的部分和再乘 d（FP32）。
//   Q6_K：16 列 × 256 值一個 tile：nibble 面、高 2 位元面、int8 scale、FP16 d；A = (q − 32)，每 16 個值的部分和乘 d·sc。
#include "kdraft.h"
#include "kd_impl.cuh"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace kd {

// ================================================================ 小工具
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ void mma16816(float c[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t hsub2u(uint32_t a, uint32_t b) {
    __half2 x = *reinterpret_cast<__half2 *>(&a), y = *reinterpret_cast<__half2 *>(&b);
    __half2 r = __hsub2(x, y);
    return *reinterpret_cast<uint32_t *>(&r);
}
// Q4_0 的 4 位元組（值 4t…4t+3 在低 4 位、16 + 4t… 在高 4 位）→ FP16 對 (q − 8)：sh = 0 {4t, 4t+2}、8 {4t+1, 4t+3}、4、12 是高 4 位
__device__ __forceinline__ uint32_t q4pair(uint32_t w, int sh) { return hsub2u(((w >> sh) & 0x000F000Fu) | 0x64006400u, 0x64086408u); }

// ================================================================ Q4_0 matvec（tensor core）
// 一個 CTA = 一個 16 列的 tile、W 個 warp 分 K（區塊對 bp = warp, warp + W, …），最後在 shared memory 依 warp 順序加總。
// GLU：同一個 tile 號的 gate（m[0]）與 up（m[1]）一起算，寫 silu(g)·u（FP16）。
struct q4mat {
    const uint4 *w;
    const uint2 *d;
    void *y;
    int N, ldy;
};
struct q4args {
    q4mat m[4];
    int nm, toff[5], K, ldx, nb;
    const __half *x;
};

__device__ __forceinline__ void q4blk(uint32_t wg, uint32_t wg8, uint2 xl, uint2 xh, float dg, float dg8, float acc[4]) {
    const uint32_t b0 = __byte_perm(xl.x, xl.y, 0x5410), b1 = __byte_perm(xl.x, xl.y, 0x7632);
    const uint32_t b2 = __byte_perm(xh.x, xh.y, 0x5410), b3 = __byte_perm(xh.x, xh.y, 0x7632);
    float c[4] = {0, 0, 0, 0};
    mma16816(c, q4pair(wg, 0), q4pair(wg8, 0), q4pair(wg, 8), q4pair(wg8, 8), b0, b1);
    mma16816(c, q4pair(wg, 4), q4pair(wg8, 4), q4pair(wg, 12), q4pair(wg8, 12), b2, b3);
    acc[0] = fmaf(dg, c[0], acc[0]);
    acc[1] = fmaf(dg, c[1], acc[1]);
    acc[2] = fmaf(dg8, c[2], acc[2]);
    acc[3] = fmaf(dg8, c[3], acc[3]);
}

#ifndef KU
#define KU 4
#endif
__device__ __forceinline__ void q4tile2(uint4 wv, uint2 dv, const uint2 (&xv)[4], float acc[4]) {
    const __half2 d01 = *reinterpret_cast<const __half2 *>(&dv.x), d23 = *reinterpret_cast<const __half2 *>(&dv.y);
    q4blk(wv.x, wv.y, xv[0], xv[1], __low2float(d01), __high2float(d01), acc);
    q4blk(wv.z, wv.w, xv[2], xv[3], __low2float(d23), __high2float(d23), acc);
}

template <int W, bool FOUT, bool GLU>
__global__ void __launch_bounds__(W * 32) k_q4mv(q4args a) {
    __shared__ float red[W][GLU ? 2 : 1][32][4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x;
    int j = 0;
    while (j + 1 < a.nm && tile >= a.toff[j + 1]) j++;
    const int lt = tile - a.toff[j], KP = a.K / 64;
    const uint4 *w0 = a.m[j].w + (size_t)lt * KP * 32;
    const uint2 *d0 = a.m[j].d + (size_t)lt * KP * 8;
    const uint4 *w1 = GLU ? a.m[1].w + (size_t)lt * KP * 32 : nullptr;
    const uint2 *d1 = GLU ? a.m[1].d + (size_t)lt * KP * 8 : nullptr;
    float acc0[4] = {0, 0, 0, 0}, acc1[4] = {0, 0, 0, 0};
    const bool tok = g < a.nb;
    const uint2 *xr = reinterpret_cast<const uint2 *>(a.x + (size_t)(tok ? g : 0) * a.ldx);
    // 每次先送出 U 個區塊對的讀取（權重 uint4 + d uint2 + x），再算（KU：1、2、4，預設 4；Spark 上一塊 2615 → 2551 µs）
    for (int bp = warp; bp < KP; bp += W * KU) {
        uint4 wv[KU], wv1[KU];
        uint2 dv[KU], dv1[KU], xv[KU][4];
#pragma unroll
        for (int u = 0; u < KU; u++) {
            const int b = bp + u * W;
            if (b >= KP) continue;
            wv[u] = __ldg(w0 + (size_t)b * 32 + lane);
            dv[u] = __ldg(d0 + (size_t)b * 8 + g);
            if (GLU) { wv1[u] = __ldg(w1 + (size_t)b * 32 + lane); dv1[u] = __ldg(d1 + (size_t)b * 8 + g); }
            const uint2 *xp = xr + b * 16;
#pragma unroll
            for (int q = 0; q < 4; q++) xv[u][q] = tok ? __ldg(xp + 4 * q + t) : make_uint2(0, 0);
        }
#pragma unroll
        for (int u = 0; u < KU; u++) {
            if (bp + u * W >= KP) continue;
            q4tile2(wv[u], dv[u], xv[u], acc0);
            if (GLU) q4tile2(wv1[u], dv1[u], xv[u], acc1);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        red[warp][0][lane][i] = acc0[i];
        if (GLU) red[warp][GLU ? 1 : 0][lane][i] = acc1[i];
    }
    __syncthreads();
    if (warp != 0) return;
    float r0[4] = {0, 0, 0, 0}, r1[4] = {0, 0, 0, 0};
    for (int k = 0; k < W; k++)
#pragma unroll
        for (int i = 0; i < 4; i++) {
            r0[i] += red[k][0][lane][i];
            if (GLU) r1[i] += red[k][GLU ? 1 : 0][lane][i];
        }
    const q4mat &M = a.m[j];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int tk = 2 * t + (i & 1), row = lt * 16 + g + (i >> 1) * 8;
        if (tk >= a.nb) continue;
        float v = r0[i];
        if (GLU) v = v / (1.0f + expf(-v)) * r1[i];
        if (FOUT && !GLU) reinterpret_cast<float *>(M.y)[(size_t)tk * M.ldy + row] = v;
        else reinterpret_cast<__half *>(M.y)[(size_t)tk * M.ldy + row] = __float2half_rn(v);
    }
}

// ================================================================ Q6_K matvec（draft head）
// 一個 CTA = 一個 16 列的 tile、W 個 warp 分超區塊（256 值）。x 列距 ldx，nb ≤ 8 個 token，y [nb][ldy] FP32。
struct q6args {
    const uint8_t *w; // tile 版面（kd_load.cu）
    int KS;           // 每列的超區塊數
    const __half *x;
    int ldx, nb;
    float *y;
    int ldy;
};
template <int W>
__global__ void __launch_bounds__(W * 32) k_q6mv(q6args a) {
    __shared__ float red[W][32][4];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int tile = blockIdx.x;
    const bool tok = g < a.nb;
    const uint2 *xr = reinterpret_cast<const uint2 *>(a.x + (size_t)(tok ? g : 0) * a.ldx);
    float acc[4] = {0, 0, 0, 0};
    for (int sb = warp; sb < a.KS; sb += W) {
        const uint8_t *T = a.w + ((size_t)tile * a.KS + sb) * 3360;
        const uint4 *nib = reinterpret_cast<const uint4 *>(T), *hi = reinterpret_cast<const uint4 *>(T + 2048);
        const uint8_t *sc = T + 3072;
        const __half *dd = reinterpret_cast<const __half *>(T + 3328);
        uint4 nv[4], hv[2];
#pragma unroll
        for (int i = 0; i < 4; i++) nv[i] = __ldg(nib + i * 32 + lane);
        hv[0] = __ldg(hi + lane);
        hv[1] = __ldg(hi + 32 + lane);
        const uint4 sg4 = __ldg(reinterpret_cast<const uint4 *>(sc + 16 * g)), sg84 = __ldg(reinterpret_cast<const uint4 *>(sc + 16 * (g + 8)));
        const float dg = __half2float(dd[g]), dg8 = __half2float(dd[g + 8]);
        const int8_t *scg = reinterpret_cast<const int8_t *>(&sg4), *scg8 = reinterpret_cast<const int8_t *>(&sg84);
        const uint2 *xp = xr + sb * 64;
#pragma unroll
        for (int s = 0; s < 16; s++) {
            const uint32_t w = (&nv[s >> 2].x)[s & 3];
            const uint32_t hw = ((&hv[s >> 3].x)[(s & 7) >> 1] >> (16 * (s & 1))) & 0xffffu;
            const uint32_t hg = hw & 0xffu, hg8 = hw >> 8;
            const uint32_t rg = __byte_perm(w, 0, 0x4140), rg8 = __byte_perm(w, 0, 0x4342);
            const uint32_t K = 0x64006400u, S = 0x64206420u; // 1024 + q − (1024 + 32)
            const uint32_t a0 = hsub2u((rg & 0x000F000Fu) | (hg & 0x30u) | ((hg << 14) & 0x300000u) | K, S);
            const uint32_t a1 = hsub2u((rg8 & 0x000F000Fu) | (hg8 & 0x30u) | ((hg8 << 14) & 0x300000u) | K, S);
            const uint32_t a2 = hsub2u(((rg >> 4) & 0x000F000Fu) | ((hg << 4) & 0x30u) | ((hg << 18) & 0x300000u) | K, S);
            const uint32_t a3 = hsub2u(((rg8 >> 4) & 0x000F000Fu) | ((hg8 << 4) & 0x30u) | ((hg8 << 18) & 0x300000u) | K, S);
            const uint2 xv = tok ? __ldg(xp + s * 4 + t) : make_uint2(0, 0);
            float c[4] = {0, 0, 0, 0};
            mma16816(c, a0, a1, a2, a3, xv.x, xv.y);
            const float s0 = dg * (float)scg[s], s1 = dg8 * (float)scg8[s];
            acc[0] = fmaf(s0, c[0], acc[0]);
            acc[1] = fmaf(s0, c[1], acc[1]);
            acc[2] = fmaf(s1, c[2], acc[2]);
            acc[3] = fmaf(s1, c[3], acc[3]);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; i++) red[warp][lane][i] = acc[i];
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        float v = 0;
        for (int k = 0; k < W; k++) v += red[k][lane][i];
        const int tk = 2 * t + (i & 1), row = tile * 16 + g + (i >> 1) * 8;
        if (tk < a.nb) a.y[(size_t)tk * a.ldy + row] = v;
    }
}

// ================================================================ 小 kernel（對照 kernels/dflash.metal）
// tap：4 條殘差流的平均 → FP16
__global__ void k_tap(const float *h, int ldh, __half *out, int tap, int row0) {
    const int i = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
    if (i >= H) return;
    const float *hr = h + (size_t)r * ldh;
    float s = 0;
    for (int c = 0; c < HC; c++) s += hr[c * H + i];
    out[(size_t)(row0 + r) * TAPW + tap * H + i] = __float2half_rn(s / HC);
}

// RMSNorm：一列一個 CTA（256）
__global__ void k_rms(const float *x, const float *w, float *y, __half *yh, float eps) {
    __shared__ float part[8];
    const int r = blockIdx.x, tid = threadIdx.x;
    const float *xr = x + (size_t)r * H;
    float ss = 0;
    for (int i = tid; i < H; i += 256) ss = fmaf(xr[i], xr[i], ss);
    ss = warp_sum(ss);
    if ((tid & 31) == 0) part[tid >> 5] = ss;
    __syncthreads();
    float t = 0;
    for (int k = 0; k < 8; k++) t += part[k];
    const float rs = rsqrtf(t / H + eps);
    for (int i = tid; i < H; i += 256) {
        const float v = xr[i] * rs * w[i];
        y[(size_t)r * H + i] = v;
        yh[(size_t)r * H + i] = __float2half_rn(v);
    }
}

// 分組動態 2-tap 卷積（block 內沿列方向）：out[b][c] = Σ_{o<2, b≥o} (base[part·2 + o][c] + dyn[b][part·2G + o·G + c/GS])·x[b−o][c]
__global__ void k_conv(const float *x, const float *dyn, const float *base, int part, float *out, __half *outh) {
    const int c = blockIdx.x * 256 + threadIdx.x, b = blockIdx.y;
    if (c >= H) return;
    float acc = 0;
    for (int o = 0; o < 2; o++) {
        if (b < o) continue;
        const float k = base[(part * 2 + o) * H + c] + dyn[(size_t)b * 4 * G + part * 2 * G + o * G + c / GS];
        acc = fmaf(k, x[(size_t)(b - o) * H + c], acc);
    }
    out[(size_t)b * H + c] = acc;
    outh[(size_t)b * H + c] = __float2half_rn(acc);
}

// 卷積（part 1）+ 殘差（resid += …）接著 RMSNorm(w) → y、yh。一列一個 CTA（256）
__global__ void k_conv_rms(const float *x, const float *dyn, const float *base, float *resid, const float *w, float *y, __half *yh, float eps) {
    __shared__ float pr[8];
    constexpr int PT = (H + 255) / 256;
    const int b = blockIdx.x, tid = threadIdx.x;
    float o[PT], ss = 0;
#pragma unroll
    for (int t = 0; t < PT; t++) {
        const int c = tid + 256 * t;
        float acc = 0;
        for (int q = 0; q < 2; q++) {
            if (b < q) continue;
            const float k = base[(2 + q) * H + c] + dyn[(size_t)b * 4 * G + 2 * G + q * G + c / GS];
            acc = fmaf(k, x[(size_t)(b - q) * H + c], acc);
        }
        acc += resid[(size_t)b * H + c];
        resid[(size_t)b * H + c] = acc;
        o[t] = acc;
        ss = fmaf(acc, acc, ss);
    }
    ss = warp_sum(ss);
    if ((tid & 31) == 0) pr[tid >> 5] = ss;
    __syncthreads();
    float tt = 0;
    for (int k = 0; k < 8; k++) tt += pr[k];
    const float rs = rsqrtf(tt / H + eps);
#pragma unroll
    for (int t = 0; t < PT; t++) {
        const int c = tid + 256 * t;
        const float v = o[t] * rs * w[c];
        y[(size_t)b * H + c] = v;
        yh[(size_t)b * H + c] = __float2half_rn(v);
    }
}

// q、k、v 每個 head：RMSNorm（gamma [HD]）+ RoPE（位置 pos + 列號；rotate_half）→ FP16。head [0, nq) = q、[nq, nq + NKV) = k、
// 之後 NKV 個 = v（只轉 FP16）。ring：k、v 寫環狀 KV（槽 = 位置 % RING），否則 [rows][NKV][HD]。grid (nq + 2·NKV, rows) × HD
struct nr3args {
    const __half *q, *k, *v;
    const float *qg, *kg;
    __half *qd, *kd, *vd;
    const int32_t *dpos;
    int pos0, nq, ring;
    float eps, theta;
};
__global__ void k_nr3(nr3args a) {
    __shared__ float part[4], xs[HD];
    const int r = blockIdx.y, d = threadIdx.x;
    int hh = blockIdx.x, heads, ring, norm;
    const __half *src;
    const float *gamma;
    __half *dst;
    if (hh < a.nq) { src = a.q; gamma = a.qg; dst = a.qd; heads = a.nq; ring = 0; norm = 1; }
    else if (hh < a.nq + NKV) { hh -= a.nq; src = a.k; gamma = a.kg; dst = a.kd; heads = NKV; ring = a.ring; norm = 1; }
    else { hh -= a.nq + NKV; src = a.v; gamma = a.kg; dst = a.vd; heads = NKV; ring = a.ring; norm = 0; }
    const int pos = (a.dpos ? *a.dpos : 0) + a.pos0 + r;
    const float x = __half2float(src[((size_t)r * heads + hh) * HD + d]);
    float v = x;
    if (norm) {
        const float ss = warp_sum(x * x);
        if ((d & 31) == 0) part[d >> 5] = ss;
        __syncthreads();
        const float t = part[0] + part[1] + part[2] + part[3];
        v = x * rsqrtf(t / HD + a.eps) * gamma[d];
        xs[d] = v;
        __syncthreads();
        const int hd2 = HD / 2, j = d % hd2;
        const float inv = powf(a.theta, -(float)(2 * j) / (float)HD);
        const float f = (float)pos * inv;
        float sn, cs;
        sincosf(f, &sn, &cs);
        const float rot = d < hd2 ? -xs[d + hd2] : xs[d - hd2];
        v = v * cs + rot * sn;
    }
    const size_t row = ring ? (size_t)(pos % RING) : (size_t)r;
    dst[(row * heads + hh) * HD + d] = __float2half_rn(v);
}

// attention（分段）：每個 (32 個 key 的一段, kv head) 一個 CTA（256）：同一個 kv head 的 4 個 q head × 8 列 = 32 個 query。
// key i：[0, nctx) 是環狀 KV 的位置 lo0 + i，[nctx, nctx + 8) 是 block 自己（全部可見）。列 b 只看位置 ≥ lo_b 的上下文。
// part：[NKV][nch][32][APS]（m、l、o[HD]）。grid (nch, NKV)，超出的段直接結束
__device__ __forceinline__ int attn_lo(const kdraft_state *st, int b) {
    const int s = st->s, lw = s + b + 1 - WIN;
    return st->lo > lw ? st->lo : (lw > 0 ? lw : 0);
}
__global__ void __launch_bounds__(256) k_attn_split(const __half *q, const __half *Kr, const __half *Vr, const __half *Kb, const __half *Vb,
                                                    float *part, const kdraft_state *st, int nch) {
    constexpr int KP = HD + 8; // K 的列距（half）：差 16 位元組，8 列落在不同 bank
    __shared__ __align__(16) __half qs[32][HD], ks[ACH][KP], vs[ACH][HD];
    __shared__ float ps[32][ACH + 1];
    const int c = blockIdx.x, kv = blockIdx.y, t = threadIdx.x, s = st->s, lo0 = attn_lo(st, 0);
    const int nctx = s > lo0 ? s - lo0 : 0, ntot = nctx + BS, i0 = c * ACH;
    if (i0 >= ntot) return;
    const float scale = rsqrtf((float)HD);
    for (int e = t; e < 32 * HD / 2; e += 256) {
        const int qi = e / (HD / 2), d2 = e % (HD / 2), b = qi / AG, hl = qi % AG;
        const __half2 v = reinterpret_cast<const __half2 *>(q + ((size_t)b * NH + kv * AG + hl) * HD)[d2];
        const float2 f = __half22float2(v);
        reinterpret_cast<__half2 *>(qs[qi])[d2] = __floats2half2_rn(f.x * scale, f.y * scale);
    }
    for (int e = t; e < ACH * HD / 8; e += 256) {
        const int jj = e / (HD / 8), d8 = e % (HD / 8), i = i0 + jj;
        uint4 kk = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
        if (i < nctx) {
            const size_t o = (((size_t)(lo0 + i) % RING) * NKV + kv) * HD;
            kk = reinterpret_cast<const uint4 *>(Kr + o)[d8];
            vv = reinterpret_cast<const uint4 *>(Vr + o)[d8];
        } else if (i < ntot) {
            const size_t o = ((size_t)(i - nctx) * NKV + kv) * HD;
            kk = reinterpret_cast<const uint4 *>(Kb + o)[d8];
            vv = reinterpret_cast<const uint4 *>(Vb + o)[d8];
        }
        reinterpret_cast<uint4 *>(ks[jj])[d8] = kk;
        reinterpret_cast<uint4 *>(vs[jj])[d8] = vv;
    }
    __syncthreads();
    // 分數：執行緒 t → query t / 8、key (t % 8) + 8u（u < 4）
    const int qi = t / 8, b = qi / AG, kq = t % 8, lob = attn_lo(st, b);
    float sc[4] = {0, 0, 0, 0};
#pragma unroll 4
    for (int d8 = 0; d8 < HD / 8; d8++) {
        const uint4 qv = reinterpret_cast<const uint4 *>(qs[qi])[d8];
        const __half2 *q2 = reinterpret_cast<const __half2 *>(&qv);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const uint4 kk = reinterpret_cast<const uint4 *>(ks[kq + 8 * u])[d8];
            const __half2 *k2 = reinterpret_cast<const __half2 *>(&kk);
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float2 a = __half22float2(q2[e]), bb = __half22float2(k2[e]);
                sc[u] = fmaf(a.x, bb.x, fmaf(a.y, bb.y, sc[u]));
            }
        }
    }
#pragma unroll
    for (int u = 0; u < 4; u++) {
        const int i = i0 + kq + 8 * u;
        const bool vis = i < ntot && (i >= nctx || lo0 + i >= lob);
        sc[u] = vis ? sc[u] : -INFINITY;
    }
    float m = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
    for (int off = 1; off < 8; off <<= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
    float l = 0;
#pragma unroll
    for (int u = 0; u < 4; u++) {
        const float p = m == -INFINITY ? 0.0f : expf(sc[u] - m);
        ps[qi][kq + 8 * u] = p;
        l += p;
    }
    for (int off = 1; off < 8; off <<= 1) l += __shfl_xor_sync(0xffffffffu, l, off);
    __syncthreads();
    // P·V：執行緒 t → query t / 8、維度 (t % 8)·16…+15
    const int d0 = (t % 8) * 16;
    float o[16];
#pragma unroll
    for (int u = 0; u < 16; u++) o[u] = 0;
    const int nj = min(ACH, ntot - i0);
    for (int jj = 0; jj < nj; jj++) {
        const float p = ps[qi][jj];
        const uint4 v0 = reinterpret_cast<const uint4 *>(vs[jj] + d0)[0], v1 = reinterpret_cast<const uint4 *>(vs[jj] + d0)[1];
        const __half2 *h0 = reinterpret_cast<const __half2 *>(&v0), *h1 = reinterpret_cast<const __half2 *>(&v1);
#pragma unroll
        for (int u = 0; u < 4; u++) {
            const float2 f0 = __half22float2(h0[u]), f1 = __half22float2(h1[u]);
            o[2 * u] = fmaf(p, f0.x, o[2 * u]);
            o[2 * u + 1] = fmaf(p, f0.y, o[2 * u + 1]);
            o[8 + 2 * u] = fmaf(p, f1.x, o[8 + 2 * u]);
            o[8 + 2 * u + 1] = fmaf(p, f1.y, o[8 + 2 * u + 1]);
        }
    }
    float *pp = part + (((size_t)kv * nch + c) * 32 + qi) * APS;
    if (t % 8 == 0) { pp[0] = m; pp[1] = l; }
#pragma unroll
    for (int u = 0; u < 4; u++) reinterpret_cast<float4 *>(pp + 4 + d0)[u] = make_float4(o[4 * u], o[4 * u + 1], o[4 * u + 2], o[4 * u + 3]);
}

// 合併各段：每個 (列 b, q head) 一個 CTA（HD 個執行緒）
__global__ void k_attn_merge(const float *part, __half *o, const kdraft_state *st, int nch) {
    __shared__ float w[HD], wl[HD], wm[4];
    const int b = blockIdx.x, h = blockIdx.y, d = threadIdx.x, kv = h / AG, qi = b * AG + h % AG, s = st->s, lo0 = attn_lo(st, 0);
    const int ntot = (s > lo0 ? s - lo0 : 0) + BS, nc = (ntot + ACH - 1) / ACH;
    const float *p0 = part + ((size_t)kv * nch * 32 + qi) * APS;
    float M = -INFINITY;
    for (int c = d; c < nc; c += HD) {
        const float *pp = p0 + (size_t)c * 32 * APS;
        if (pp[1] > 0) M = fmaxf(M, pp[0]);
    }
    for (int off = 16; off > 0; off >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, off));
    if ((d & 31) == 0) wm[d >> 5] = M;
    __syncthreads();
    M = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
    if (d < nc) {
        const float *pp = p0 + (size_t)d * 32 * APS;
        const float wt = pp[1] > 0 ? expf(pp[0] - M) : 0.0f;
        w[d] = wt;
        wl[d] = wt * pp[1];
    }
    __syncthreads();
    float L = 0, r = 0;
    for (int c = 0; c < nc; c++) {
        if (w[c] == 0) continue;
        L += wl[c];
        r = fmaf(p0[(size_t)c * 32 * APS + 4 + d], w[c], r);
    }
    o[((size_t)b * NH + h) * HD + d] = __float2half_rn(r / L);
}

// ---------------------------------------------------------------- top-K（值大的先；同值取較小的 index）
__device__ __forceinline__ void tk_better(float &bv, int &bi, float ov, int oi) {
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
}
__device__ __forceinline__ void warp_best(float &bv, int &bi) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) tk_better(bv, bi, __shfl_xor_sync(0xffffffffu, bv, off), __shfl_xor_sync(0xffffffffu, bi, off));
}
// 第一階段：每個 warp 一段（nc 段），每段前 K 名 → cv / ci [rows][nc·K]。grid (rows, nc / 8) × 256
__global__ void k_topk1(const float *lg, int ldl, int nv, float *cv, int *ci, int nc) {
    const int r = blockIdx.x, c = blockIdx.y * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (c >= nc) return;
    const int per = (nv + nc - 1) / nc, i0 = c * per, i1 = min(i0 + per, nv);
    const float *x = lg + (size_t)r * ldl;
    float v[TK1_PL];
    int cnt = 0;
#pragma unroll
    for (int j = 0; j < TK1_PL; j++) {
        const int i = i0 + lane + 32 * j;
        v[j] = i < i1 ? x[i] : -INFINITY;
        cnt += i < i1;
    }
    for (int k = 0; k < TOPK; k++) {
        float best = -INFINITY;
        int bidx = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < TK1_PL; j++)
            if (j < cnt) tk_better(best, bidx, v[j], i0 + lane + 32 * j);
        warp_best(best, bidx);
        if (lane == 0) { cv[((size_t)r * nc + c) * TOPK + k] = best; ci[((size_t)r * nc + c) * TOPK + k] = bidx; }
#pragma unroll
        for (int j = 0; j < TK1_PL; j++)
            if (i0 + lane + 32 * j == bidx) v[j] = -INFINITY;
    }
}
// 第二階段：n = nc·K 個候選 → 前 K 名。grid rows × 1024
__global__ void __launch_bounds__(1024) k_topk2(const float *cv, const int *ci, int n, float *tv, int *ti) {
    __shared__ float sv[32 * TOPK];
    __shared__ int si[32 * TOPK];
    const int r = blockIdx.x, sg = threadIdx.x >> 5, lane = threadIdx.x & 31, per = (n + 31) / 32;
    float v[TK2_PL];
    int idx[TK2_PL];
#pragma unroll
    for (int j = 0; j < TK2_PL; j++) {
        const int o = lane + 32 * j, q = sg * per + o;
        const bool ok = o < per && q < n;
        v[j] = ok ? cv[(size_t)r * n + q] : -INFINITY;
        idx[j] = ok ? ci[(size_t)r * n + q] : 0x7fffffff;
    }
    for (int k = 0; k < TOPK; k++) {
        float best = -INFINITY;
        int bidx = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < TK2_PL; j++) tk_better(best, bidx, v[j], idx[j]);
        warp_best(best, bidx);
        if (lane == 0) { sv[sg * TOPK + k] = best; si[sg * TOPK + k] = bidx; }
#pragma unroll
        for (int j = 0; j < TK2_PL; j++)
            if (idx[j] == bidx) v[j] = -INFINITY;
    }
    __syncthreads();
    if (sg != 0) return;
    float v2[TOPK];
    int i2[TOPK];
#pragma unroll
    for (int j = 0; j < TOPK; j++) { v2[j] = sv[lane + 32 * j]; i2[j] = si[lane + 32 * j]; }
    for (int k = 0; k < TOPK; k++) {
        float best = -INFINITY;
        int bidx = 0x7fffffff;
#pragma unroll
        for (int j = 0; j < TOPK; j++) tk_better(best, bidx, v2[j], i2[j]);
        warp_best(best, bidx);
        if (lane == 0) { tv[r * TOPK + k] = best; ti[r * TOPK + k] = bidx; }
#pragma unroll
        for (int j = 0; j < TOPK; j++)
            if (i2[j] == bidx) v2[j] = -INFINITY;
    }
}

// ---------------------------------------------------------------- 候選挑選
// selector 的 codebook 一個值：Q4_0（selq4：每 32 個值 18 位元組）或 BF16
template <bool CBQ4>
__device__ __forceinline__ float cbv(const uint8_t *cb, size_t row, int r) {
    if (CBQ4) {
        const uint8_t *b = cb + row * (RANK / 32 * 18) + (r / 32) * 18;
        const float d = __half2float(__ushort_as_half((unsigned short)(b[0] | (b[1] << 8))));
        const int j = r % 32, q = j < 16 ? (b[2 + j] & 15) : (b[2 + j - 16] >> 4);
        return d * ((float)q - 8.0f);
    }
    return __bfloat162float(__ushort_as_bfloat16(reinterpret_cast<const uint16_t *>(cb)[row * RANK + r]));
}
// 由左到右：sc_j = unary[i][j] + Σ_r B[cand_j][r]·A[pred][r]·hp[i][r]；取最大的（同分取名次前的），記 softmax 機率。
// 一個 CTA，K 個 warp（每個候選一個）
template <bool CBQ4>
__global__ void __launch_bounds__(TOPK * 32) k_select(const float *unary, const int *cand, const int32_t *vocab, const float *hp, const uint8_t *A,
                                                     const uint8_t *Bc, kdraft_state *st, float conf) {
    __shared__ int tok[ND * TOPK];
    __shared__ float scs[TOPK];
    const int tid = threadIdx.x, sg = tid >> 5, lane = tid & 31;
    for (int q = tid; q < ND * TOPK; q += TOPK * 32) tok[q] = vocab[cand[q]];
    int pred = st->ids[0];
    __syncthreads();
    int nconf = 0;
    bool run = true;
    for (int i = 0; i < ND; i++) {
        const size_t tj = (size_t)tok[i * TOPK + sg];
        float d = 0;
        for (int r = lane; r < RANK; r += 32) d += cbv<CBQ4>(Bc, tj, r) * cbv<CBQ4>(A, (size_t)pred, r) * hp[i * RANK + r];
        const float sv = unary[i * TOPK + sg] + warp_sum(d);
        if (lane == 0) scs[sg] = sv;
        __syncthreads();
        int bj = 0;
        for (int j = 1; j < TOPK; j++)
            if (scs[j] > scs[bj]) bj = j;
        pred = tok[i * TOPK + bj];
        if (tid == 0) {
            float z = 0;
            for (int j = 0; j < TOPK; j++) z += expf(scs[j] - scs[bj]);
            const float p = 1.0f / z;
            st->path[i] = pred;
            st->prob[i] = p;
            st->vtok[i + 1] = pred;
            run = run && p >= conf;
            nconf += run;
        }
        __syncthreads();
    }
    if (tid == 0) { st->nconf = nconf; st->vtok[0] = st->ids[0]; }
}

// 設定下一輪（CPU 決定的 anchor）
__global__ void k_set(kdraft_state *st, int pos, int anchor, int valid_lo, int mask) {
    if (valid_lo >= 0) st->valid_lo = valid_lo;
    st->s = pos;
    int lo = pos - WIN + 1 > st->valid_lo ? pos - WIN + 1 : st->valid_lo;
    st->lo = lo > 0 ? lo : 0;
    st->ids[0] = anchor;
    for (int i = 1; i < BS; i++) st->ids[i] = mask;
}
__device__ __forceinline__ void advance(kdraft_state *st, int j, int nx) {
    const int s = st->s + j + 1;
    const int lo = s - WIN + 1 > st->valid_lo ? s - WIN + 1 : st->valid_lo;
    st->s = s;
    st->lo = lo > 0 ? lo : 0;
    st->nacc = j;
    st->next = nx;
    st->ids[0] = nx;
}
// 接受判定（greedy）：j = 從頭連續猜中幾個（path[i] == res[i]），下一輪 anchor = res[j]、位置 s + j + 1
__global__ void k_accept(kdraft_state *st, int nd, const int32_t *res) {
    int j = 0;
    while (j < nd && res[j] == st->path[j]) j++;
    advance(st, j, res[j]);
}
__global__ void k_commit(kdraft_state *st, const int32_t *jn) { advance(st, jn[0], jn[1]); }

} // namespace kd

using namespace kd;

// ================================================================ 主程式
static int q4mv(kdraft *kd, cudaStream_t s, int n, const kd_q4 *const *L, void *const *y, const int *ldy, const __half *x, int ldx, int nb,
                bool fout, bool glu) {
    q4args a = {};
    a.nm = n;
    a.K = L[0]->K;
    a.ldx = ldx;
    a.nb = nb;
    a.x = x;
    int tot = 0;
    for (int i = 0; i < n; i++) {
        a.m[i] = {L[i]->w, L[i]->d, y[i], L[i]->N, ldy[i]};
        a.toff[i] = tot;
        if (!glu || i == 0) tot += L[i]->N / 16;
    }
    a.toff[n] = tot;
    // 每個 CTA 的 warp 數（分 K）：K < 6144 用 8、≥ 6144 用 16（Spark 上量過：4/8 → 2649 µs、8/16 → 2584 µs、16/16 → 2555 µs 一塊）。
    // KD_W_SMALL / KD_W_BIG 可以改（量測用）
    static int wsm = 0, wbg = 0;
    if (!wsm) {
        wsm = getenv("KD_W_SMALL") ? atoi(getenv("KD_W_SMALL")) : 8;
        wbg = getenv("KD_W_BIG") ? atoi(getenv("KD_W_BIG")) : 16;
    }
    const int W = a.K >= 6144 ? wbg : wsm;
    void (*k)(q4args) = nullptr;
#define KD_PICK(w) \
    if (W == w) k = glu ? k_q4mv<w, false, true> : fout ? k_q4mv<w, true, false> : k_q4mv<w, false, false>;
    KD_PICK(2) KD_PICK(4) KD_PICK(8) KD_PICK(16)
#undef KD_PICK
    if (!k) return (int)cudaErrorInvalidValue;
    k<<<tot, W * 32, 0, s>>>(a);
    return (int)cudaGetLastError();
}
static int q4mv1(kdraft *kd, cudaStream_t s, const kd_q4 *L, void *y, int ldy, const __half *x, int ldx, int nb, bool fout) {
    return q4mv(kd, s, 1, &L, &y, &ldy, x, ldx, nb, fout, false);
}

#define CK(x) do { const int e_ = (x); if (e_) return e_; } while (0)

static int nr3(kdraft *kd, cudaStream_t s, const kd_layer *Ly, int nq, __half *qd, __half *kd_, __half *vd, int ring, const int32_t *dpos,
               int pos0, int rows) {
    nr3args a = {kd->b.q, kd->b.k, kd->b.v, Ly->q_norm, Ly->k_norm, qd, kd_, vd, dpos, pos0, nq, ring, kd->eps, kd->theta};
    k_nr3<<<dim3(nq + 2 * NKV, rows), HD, 0, s>>>(a);
    return (int)cudaGetLastError();
}

extern "C" int kdraft_tap(kdraft *kd, kdraft_stream s, int nb, const float *h, int ldh, int tap, int row0) {
    if (nb <= 0 || tap < 0 || tap >= NTAPS || row0 < 0 || row0 + nb > kd->tap_rows) return (int)cudaErrorInvalidValue;
    k_tap<<<dim3((H + 255) / 256, nb), 256, 0, (cudaStream_t)s>>>(h, ldh, kd->b.tap, tap, row0);
    return (int)cudaGetLastError();
}

extern "C" int kdraft_ctx(kdraft *kd, kdraft_stream s_, int row0, int n, const int32_t *dpos, int pos0) {
    cudaStream_t s = (cudaStream_t)s_;
    if (row0 < 0 || n < 0 || row0 + n > kd->tap_rows) return (int)cudaErrorInvalidValue;
    kd_bufs &B = kd->b;
    kdraft_slot *sl = kd->cur;
    for (int c = 0; c < n; c += BS) {
        const int r = n - c < BS ? n - c : BS;
        CK(q4mv1(kd, s, &kd->fc, B.ch, H, B.tap + (size_t)(row0 + c) * TAPW, TAPW, r, true));
        k_rms<<<r, 256, 0, s>>>(B.ch, kd->hidden_norm, B.xn, B.xh, kd->eps);
        for (int l = 0; l < L_; l++) {
            const kd_layer *Ly = &kd->layer[l];
            const kd_q4 *M2[2] = {&Ly->k, &Ly->v};
            void *Y2[2] = {B.k, B.v};
            const int ld2[2] = {KVD, KVD};
            CK(q4mv(kd, s, 2, M2, Y2, ld2, B.xh, H, r, false, false));
            CK(nr3(kd, s, Ly, 0, nullptr, sl->K + (size_t)l * RING * KVD, sl->V + (size_t)l * RING * KVD, 1, dpos, dpos ? c : pos0 + c, r));
        }
    }
    return (int)cudaGetLastError();
}

extern "C" int kdraft_draft(kdraft *kd, kdraft_stream s_) {
    cudaStream_t s = (cudaStream_t)s_;
    kd_bufs &B = kd->b;
    kdraft_slot *sl = kd->cur;
    kdraft_state *st = sl->st;
    CK(kops_embed((kops_stream)s, BS, kd->embed_fmt, kd->embed, st->ids, 1, B.x, H));
    const int nch = (WIN + BS + ACH - 1) / ACH;
    for (int l = 0; l < L_; l++) {
        const kd_layer *Ly = &kd->layer[l];
        if (l == 0) k_rms<<<BS, 256, 0, s>>>(B.x, Ly->in_norm, B.xn, B.xh, kd->eps);
        CK(q4mv1(kd, s, &Ly->akp, B.dyn, 4 * G, B.xh, H, BS, true));
        k_conv<<<dim3(H / 256, BS), 256, 0, s>>>(B.xn, B.dyn, Ly->abase, 0, B.c, B.xh);
        {
            const kd_q4 *M3[3] = {&Ly->q, &Ly->k, &Ly->v};
            void *Y3[3] = {B.q, B.k, B.v};
            const int ld3[3] = {QD, KVD, KVD};
            CK(q4mv(kd, s, 3, M3, Y3, ld3, B.xh, H, BS, false, false));
        }
        CK(nr3(kd, s, Ly, NH, B.qr, B.kb, B.vb, 0, &st->s, 0, BS));
        k_attn_split<<<dim3(nch, NKV), 256, 0, s>>>(B.qr, sl->K + (size_t)l * RING * KVD, sl->V + (size_t)l * RING * KVD, B.kb, B.vb, B.part, st, nch);
        k_attn_merge<<<dim3(BS, NH), HD, 0, s>>>(B.part, B.o, st, nch);
        CK(q4mv1(kd, s, &Ly->o, B.of, H, B.o, QD, BS, true));
        k_conv_rms<<<BS, 256, 0, s>>>(B.of, B.dyn, Ly->abase, B.x, Ly->post_norm, B.xn, B.xh, kd->eps);
        CK(q4mv1(kd, s, &Ly->mkp, B.dyn, 4 * G, B.xh, H, BS, true));
        k_conv<<<dim3(H / 256, BS), 256, 0, s>>>(B.xn, B.dyn, Ly->mbase, 0, B.c, B.xh);
        {
            const kd_q4 *GU[2] = {&Ly->gate, &Ly->up};
            void *Y2[2] = {B.gu, B.gu};
            const int ld2[2] = {INTER, INTER};
            CK(q4mv(kd, s, 2, GU, Y2, ld2, B.xh, H, BS, false, true));
        }
        CK(q4mv1(kd, s, &Ly->down, B.m, H, B.gu, INTER, BS, true));
        k_conv_rms<<<BS, 256, 0, s>>>(B.m, B.dyn, Ly->mbase, B.x, l + 1 < L_ ? kd->layer[l + 1].in_norm : kd->norm, B.xn, B.xh, kd->eps);
    }
    // draft head（列 1…7）、selector 的 hidden projection
    {
        q6args a = {kd->head, H / 256, B.xh + H, H, ND, B.logits, kd->npad};
        static int w6 = 0;
        if (!w6) w6 = getenv("KD_W6") ? atoi(getenv("KD_W6")) : 10; // 每個 tile 的 warp 數（10 = 一個超區塊一個 warp；2 → 10：2551 → 2529 µs）
        const int ntiles = kd->npad / 16;
        if (w6 == 1) k_q6mv<1><<<ntiles, 32, 0, s>>>(a);
        else if (w6 == 5) k_q6mv<5><<<ntiles, 160, 0, s>>>(a);
        else if (w6 == 10) k_q6mv<10><<<ntiles, 320, 0, s>>>(a);
        else k_q6mv<2><<<ntiles, 64, 0, s>>>(a);
        CK((int)cudaGetLastError());
    }
    CK(q4mv1(kd, s, &kd->hp, B.hp, RANK, B.xh + H, H, ND, true));
    k_topk1<<<dim3(ND, TKC / 8), 256, 0, s>>>(B.logits, kd->npad, kd->nv, B.cv, B.ci, TKC);
    k_topk2<<<ND, 1024, 0, s>>>(B.cv, B.ci, TKC * TOPK, B.tv, B.ti);
    if (kd->cb_q4) k_select<true><<<1, TOPK * 32, 0, s>>>(B.tv, B.ti, kd->vocab, B.hp, kd->pred_cb, kd->succ_cb, st, kd->conf);
    else k_select<false><<<1, TOPK * 32, 0, s>>>(B.tv, B.ti, kd->vocab, B.hp, kd->pred_cb, kd->succ_cb, st, kd->conf);
    return (int)cudaGetLastError();
}

extern "C" int kdraft_set(kdraft *kd, kdraft_stream s, int pos, int32_t anchor, int valid_lo) {
    k_set<<<1, 1, 0, (cudaStream_t)s>>>(kd->cur->st, pos, anchor, valid_lo, kd->mask);
    return (int)cudaGetLastError();
}

extern "C" int kdraft_accept(kdraft *kd, kdraft_stream s, int nd, const int32_t *res) {
    if (nd < 0 || nd > ND) return (int)cudaErrorInvalidValue;
    k_accept<<<1, 1, 0, (cudaStream_t)s>>>(kd->cur->st, nd, res);
    return (int)cudaGetLastError();
}

extern "C" int kdraft_commit(kdraft *kd, kdraft_stream s, const int32_t *jn) {
    k_commit<<<1, 1, 0, (cudaStream_t)s>>>(kd->cur->st, jn);
    return (int)cudaGetLastError();
}

extern "C" int kdraft_tap_index(int layer) {
    static const int tl[NTAPS] = {5, 15, 25, 35, 45};
    for (int i = 0; i < NTAPS; i++)
        if (tl[i] == layer) return i;
    return -1;
}
extern "C" uint16_t *kdraft_tap_buf(kdraft *kd) { return reinterpret_cast<uint16_t *>(kd->b.tap); }
extern "C" const char *kdraft_err_str(int err) { return cudaGetErrorString((cudaError_t)err); }
extern "C" kdraft_state *kdraft_dstate(kdraft *kd) { return kd->cur->st; }
extern "C" void kdraft_use(kdraft *kd, kdraft_slot *sl) { kd->cur = sl; }
extern "C" kdraft_slot *kdraft_default_slot(kdraft *kd) { return kd->slot0; }
extern "C" size_t kdraft_weight_bytes(const kdraft *kd) { return kd->wbytes; }
extern "C" void kdraft_get_debug(kdraft *kd, kdraft_debug *d) {
    d->logits = kd->b.logits;
    d->ldl = kd->npad;
    d->topv = kd->b.tv;
    d->topi = kd->b.ti;
    d->hp = kd->b.hp;
    d->x = kd->b.x;
    d->xh = reinterpret_cast<const uint16_t *>(kd->b.xh);
    d->nv = kd->nv;
    d->vocab = kd->vocab;
}
