// kops：QSA attention 的核心（tensor core，mma.sync m16n8k16，FP16 K / V、FP32 累加）+ 合併。
//   1. k_attn_plan ：這一批 nb 個 token 要讀的區塊清單（聯集）：
//                    有 dense 的 token（位置 + 1 ≤ 2048 或 dense_only）→ 0 … ⌈(p0 + nb) / 4⌉ − 1 全部；
//                    全部稀疏 → 各 token 選的 512 個區塊 ∪ 尾端（第 ⌊(p0 + 1) / 4⌋ 塊起）。每個區塊另記哪些 token 選了它（位元）。
//   2. k_attn_tc   ：grid (NCH 段, KVH)；一段 = 聯集清單的連續一段，每次 16 個 key（4 個區塊）從分頁的 KV 用 cp.async 載進 shared memory
//                    （兩份輪流），一次讀取給這批所有 token 的所有 q head 用。列 = (token, q head)：GQA·nb 列補到 16 的倍數（MT 個 m-tile），
//                    每個 m-tile 4 個 warp（各管 64 維輸出）；S = Q·Kᵀ、遮罩（因果 + 稀疏選取）、online softmax、P·V（P 拆 hi + lo 兩份 FP16）。
//                    Q 是 FP16（同 v1.8.0 的 q 也是 half），已乘 1/16。
//   3. k_attn_merge：合併各段的 (acc, max, sum) + output gate
// 遮罩（第 z 個 token、key 位置 k、所在區塊 b = k / 4）：k ≤ p0 + z，而且（dense_z、或 k ≥ ⌊(p0 + z + 1) / 4⌋·4、或 b 在 sel_z 裡）。
#include "select.cuh"
#include "kv.cuh"
#include <stdio.h>
#include <stdlib.h>

namespace kops {

constexpr int QH = KOPS_QH, KVH = KOPS_KVH, HD = KOPS_HDIM, CR = KOPS_CR, SEL = KOPS_SEL;
constexpr int GQA = QH / KVH, NCH = KOPS_ATT_NCH, PST = KOPS_ATT_PST;

__device__ __forceinline__ bool tok_sparse(int pos, int dense_only) { return !dense_only && pos + 1 > KOPS_DENSE_MAX; }

// ---------------------------------------------------------------- 1. 清單。ws：[0] = U、[4 …) ulist、[4 + maxU …) umask
constexpr int PL_T = 1024;
__device__ __forceinline__ void attn_plan_body(const int32_t *pos_p, int nb, const uint32_t *sel0, int dense_only, uint32_t *ws, int maxU) {
    gdep_wait();
    extern __shared__ uint32_t bm[]; // 區塊的點陣圖
    __shared__ uint32_t wsum[33];
    const int tid = threadIdx.x, p0 = *pos_p, Lmax = p0 + nb, nblk = (Lmax + CR - 1) / CR;
    uint32_t *ulist = ws + 4, *umask = ws + 4 + maxU;
    bool anyd = false;
    for (int z = 0; z < nb; z++) anyd |= !tok_sparse(p0 + z, dense_only);
    uint32_t U;
    if (anyd) {
        U = nblk;
        for (int i = tid; i < nblk; i += PL_T) ulist[i] = i;
    } else {
        const int nw = (nblk + 31) / 32;
        for (int i = tid; i < nw; i += PL_T) bm[i] = 0;
        __syncthreads();
        for (int b = (p0 + 1) / CR + tid; b < nblk; b += PL_T) atomicOr(&bm[b >> 5], 1u << (b & 31)); // 尾端
        for (int i = tid; i < nb * SEL; i += PL_T) {
            const uint32_t b = sel0[i];
            atomicOr(&bm[b >> 5], 1u << (b & 31));
        }
        __syncthreads();
        uint32_t carry = 0;
        for (int base = 0; base < nw; base += PL_T) {
            const int w = base + tid;
            const uint32_t bits = w < nw ? bm[w] : 0u;
            uint32_t tot;
            uint32_t o = carry + block_exscan<PL_T>(__popc(bits), wsum, tot);
            for (uint32_t x = bits; x; x &= x - 1) ulist[o++] = (uint32_t)(w * 32 + __ffs(x) - 1);
            carry += tot;
        }
        U = carry;
    }
    __syncthreads();
    // 每個區塊：哪些稀疏的 token 選了它（sel 依位置排序：二分搜尋）
    for (uint32_t i = tid; i < U; i += PL_T) {
        const uint32_t b = ulist[i];
        uint32_t m = 0;
        for (int z = 0; z < nb; z++) {
            if (!tok_sparse(p0 + z, dense_only)) continue;
            const uint32_t *sz = sel0 + (size_t)z * SEL;
            int lo = 0, hi = SEL;
            while (lo < hi) {
                const int mid = (lo + hi) >> 1;
                if (sz[mid] < b) lo = mid + 1; else hi = mid;
            }
            if (lo < SEL && sz[lo] == b) m |= 1u << z;
        }
        umask[i] = m;
    }
    if (tid == 0) ws[0] = U;
}
__global__ void __launch_bounds__(PL_T) k_attn_plan(const int32_t *pos_p, int nb, const uint32_t *sel0, int dense_only, uint32_t *ws,
                                                    int maxU) {
    attn_plan_body(pos_p, nb, sel0, dense_only, ws, maxU);
}
// 多序列（每個序列 1 個 token）：一個 block 一個序列，ws 各自一份（間距 wsst 個 uint32）
__global__ void __launch_bounds__(PL_T) k_attn_plan_ms(const kops_seq *sq, int ai, const uint32_t *sel, int dense_only, uint32_t *ws, size_t wsst) {
    gdep_wait();
    const kops_seq *s = sq + blockIdx.x;
    attn_plan_body(s->pos, 1, sel + (size_t)s->row * SEL, dense_only, ws + blockIdx.x * wsst, s->kv[ai].cap / CR + 8);
}

// ---------------------------------------------------------------- PTX 小工具
__device__ __forceinline__ uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void *src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void mma16816(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *(const uint32_t *)&h;
}
// shared memory 的一列 256 個 half（32 段 16 位元組）；段號與列號低 3 位元 XOR（ldmatrix 的 8 列落在不同 bank）
__device__ __forceinline__ int swz(int row, int c) { return row * HD + ((c ^ (row & 7)) << 3); }

// ---------------------------------------------------------------- 2. tensor core 核心
constexpr int TK = 16; // 一次幾個 key
__host__ __device__ constexpr int tc_smem(int MT) { return MT * 16 * HD * 2 + 2 * 2 * TK * HD * 2 + 2 * TK * 8; }

template <int MT>
__device__ __forceinline__ void attn_tc_body(const int32_t *pos_p, int nb, const float *q, const kops_kv &kv, const uint32_t *ws, int maxU,
                                             int dense_only, float *part0, int nch) {
    constexpr int NT = MT * 128;
    extern __shared__ __align__(16) uint8_t smem[];
    __half *qs = (__half *)smem;                      // [MT·16][HD]
    __half *kvs = qs + MT * 16 * HD;                  // [2 份][K / V][TK][HD]
    int *mpos = (int *)(kvs + 2 * 2 * TK * HD);       // [2][TK]
    uint32_t *mmsk = (uint32_t *)(mpos + 2 * TK);     // [2][TK]
    gdep_wait();
    const int ch = blockIdx.x, kvh = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int p0 = *pos_p, Lmax = p0 + nb;
    const uint32_t *ulist = ws + 4, *umask = ws + 4 + maxU;
    const int U = (int)ws[0], per = (U + nch - 1) / nch, r0 = min(U, ch * per), r1 = min(U, r0 + per);
    const int ntile = (r1 - r0 + 3) / 4;
    auto load_tile = [&](int j, int st) {
        for (int i = tid; i < 2 * TK * 32; i += NT) {
            const int isv = i >> 9, key = (i >> 5) & (TK - 1), c = i & 31;
            const int e = r0 + 4 * j + (key >> 2);
            int pos = e < r1 ? (int)ulist[e] * CR + (key & 3) : 0;
            const bool v = e < r1 && pos < Lmax;
            if (!v) pos = 0;
            const uint16_t *src = (isv ? kv_v16(kv, pos, kvh) : kv_k16(kv, pos, kvh)) + c * 8; // 無效時不讀（src-size 0）
            cp_async16(smem_u32(kvs + (st * 2 + isv) * TK * HD + swz(key, c)), src, v);
        }
        if (tid < TK) {
            const int e = r0 + 4 * j + (tid >> 2);
            const int pos = e < r1 ? (int)ulist[e] * CR + (tid & 3) : -1;
            mpos[st * TK + tid] = pos < Lmax ? pos : -1;
            mmsk[st * TK + tid] = e < r1 ? umask[e] : 0u;
        }
        cp_commit();
    };
    if (ntile > 0) load_tile(0, 0);
    // Q → FP16（× 1/16）；空段（ntile = 0）不用 Q
    for (int i = tid; ntile > 0 && i < MT * 16 * 32; i += NT) {
        const int r = i >> 5, c = i & 31;
        uint4 o = make_uint4(0, 0, 0, 0);
        if (r < GQA * nb) {
            const int z = r / GQA, h = r % GQA;
            const float4 *src = (const float4 *)(q + ((size_t)z * QH + kvh * GQA + h) * HD + c * 8);
            const float4 a = src[0], b = src[1];
            o.x = pack_h2(a.x * 0.0625f, a.y * 0.0625f); o.y = pack_h2(a.z * 0.0625f, a.w * 0.0625f);
            o.z = pack_h2(b.x * 0.0625f, b.y * 0.0625f); o.w = pack_h2(b.z * 0.0625f, b.w * 0.0625f);
        }
        *(uint4 *)(qs + swz(r, c)) = o;
    }
    const int mt = w >> 2, dq = w & 3, g = lane >> 2, t4 = lane & 3, mi = lane & 7, mat = lane >> 3;
    // 這個執行緒的兩列（g、g + 8）
    int zr[2], lim[2], nv4[2];
    bool dn[2];
    for (int hh = 0; hh < 2; hh++) {
        const int r = mt * 16 + g + hh * 8;
        zr[hh] = r < GQA * nb ? r / GQA : -1;
        const int z = zr[hh] < 0 ? 0 : zr[hh];
        lim[hh] = p0 + z;
        nv4[hh] = (p0 + z + 1) / CR * CR;
        dn[hh] = !tok_sparse(p0 + z, dense_only);
    }
    float acc[8][4];
#pragma unroll
    for (int n = 0; n < 8; n++) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0;
    float m[2] = {-INFINITY, -INFINITY}, ls[2] = {0, 0};
    for (int j = 0; j < ntile; j++) {
        if (j + 1 < ntile) { load_tile(j + 1, (j + 1) & 1); cp_wait<1>(); }
        else cp_wait<0>();
        __syncthreads();
        const int st = j & 1;
        const __half *Ks = kvs + (st * 2) * TK * HD, *Vs = kvs + (st * 2 + 1) * TK * HD;
        float S[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};
#pragma unroll
        for (int ks = 0; ks < HD / 16; ks++) {
            uint32_t a[4], b[4];
            ldsm4(smem_u32(qs + swz(mt * 16 + (mat & 1) * 8 + mi, 2 * ks + (mat >> 1))), a[0], a[1], a[2], a[3]);
            ldsm4(smem_u32(Ks + swz((mat >> 1) * 8 + mi, 2 * ks + (mat & 1))), b[0], b[1], b[2], b[3]);
            mma16816(S[0], a, b[0], b[1]);
            mma16816(S[1], a, b[2], b[3]);
        }
        // 遮罩 + online softmax（每列由 4 個 lane 共用：shfl_xor 1、2）
        float P[2][4], al[2];
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            float mx = -INFINITY;
#pragma unroll
            for (int n = 0; n < 2; n++)
#pragma unroll
                for (int e2 = 0; e2 < 2; e2++) {
                    const int kk = n * 8 + 2 * t4 + e2, pos = mpos[st * TK + kk];
                    const bool v = zr[hh] >= 0 && pos >= 0 && pos <= lim[hh] &&
                                   (dn[hh] || pos >= nv4[hh] || ((mmsk[st * TK + kk] >> zr[hh]) & 1));
                    const float s = v ? S[n][hh * 2 + e2] : -INFINITY;
                    P[n][hh * 2 + e2] = s;
                    mx = fmaxf(mx, s);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float mn = fmaxf(m[hh], mx);
            al[hh] = mn == -INFINITY ? 1.0f : __expf(m[hh] - mn);
            float sum = 0;
#pragma unroll
            for (int n = 0; n < 2; n++)
#pragma unroll
                for (int e2 = 0; e2 < 2; e2++) {
                    float &p = P[n][hh * 2 + e2];
                    p = mn == -INFINITY ? 0.0f : __expf(p - mn);
                    sum += p;
                }
            ls[hh] = ls[hh] * al[hh] + sum;
            m[hh] = mn;
        }
#pragma unroll
        for (int n = 0; n < 8; n++) { acc[n][0] *= al[0]; acc[n][1] *= al[0]; acc[n][2] *= al[1]; acc[n][3] *= al[1]; }
        // P → A 片段（hi + lo）
        uint32_t ah[4], alo[4];
        {
            const float *p0v = P[0], *p1v = P[1];
            const float x[8] = {p0v[0], p0v[1], p0v[2], p0v[3], p1v[0], p1v[1], p1v[2], p1v[3]};
            float r[8];
#pragma unroll
            for (int k = 0; k < 8; k++) r[k] = x[k] - __half2float(__float2half_rn(x[k]));
            ah[0] = pack_h2(x[0], x[1]); ah[1] = pack_h2(x[2], x[3]); ah[2] = pack_h2(x[4], x[5]); ah[3] = pack_h2(x[6], x[7]);
            alo[0] = pack_h2(r[0], r[1]); alo[1] = pack_h2(r[2], r[3]); alo[2] = pack_h2(r[4], r[5]); alo[3] = pack_h2(r[6], r[7]);
        }
#pragma unroll
        for (int nn = 0; nn < 4; nn++) {
            uint32_t b[4];
            ldsm4t(smem_u32(Vs + swz((mat & 1) * 8 + mi, dq * 8 + 2 * nn + (mat >> 1))), b[0], b[1], b[2], b[3]);
            mma16816(acc[2 * nn], ah, b[0], b[1]);
            mma16816(acc[2 * nn], alo, b[0], b[1]);
            mma16816(acc[2 * nn + 1], ah, b[2], b[3]);
            mma16816(acc[2 * nn + 1], alo, b[2], b[3]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        ls[hh] += __shfl_xor_sync(0xffffffffu, ls[hh], 1);
        ls[hh] += __shfl_xor_sync(0xffffffffu, ls[hh], 2);
        if (zr[hh] < 0) continue;
        const int r = mt * 16 + g + hh * 8, qh = kvh * GQA + r % GQA;
        float *o = part0 + (((size_t)zr[hh] * NCH + ch) * QH + qh) * PST;
        // 空段（沒有區塊：acc 全是 +0、l = 0）不寫 acc，l 寫 −1 當標記，merge 當成 acc = +0、l = 0（算式不變）。
        // context 短時大部分段是空的，多序列時省下 part 的寫入與讀回（每列每層 NCH × 16 × PST 個 float）
#pragma unroll
        for (int n = 0; n < 8 && ntile > 0; n++) *(float2 *)(o + dq * 64 + n * 8 + 2 * t4) = make_float2(acc[n][hh * 2], acc[n][hh * 2 + 1]);
        if (dq == 0 && t4 == 0) {
            o[HD] = m[hh];
            o[HD + 1] = ntile > 0 ? ls[hh] : -1.0f;
        }
    }
}
template <int MT>
__global__ void __launch_bounds__(MT * 128) k_attn_tc(const int32_t *pos_p, int nb, const float *q, kops_kv kv, const uint32_t *ws, int maxU,
                                                       int dense_only, float *part0, int nch) {
    attn_tc_body<MT>(pos_p, nb, q, kv, ws, maxU, dense_only, part0, nch);
}
// 多序列：grid (nch, KVH, 序列)，part 寫到 sq[z].row 那一列的位置
__global__ void __launch_bounds__(128) k_attn_tc_ms(const kops_seq *sq, int ai, const float *q, const uint32_t *ws, size_t wsst, int dense_only,
                                                     float *part, int nch) {
    gdep_wait();
    const kops_seq *s = sq + blockIdx.z;
    const size_t r = (size_t)s->row;
    const kops_kv &kv = s->kv[ai];
    attn_tc_body<1>(s->pos, 1, q + r * QH * HD, kv, ws + blockIdx.z * wsst, kv.cap / CR + 8, dense_only, part + r * NCH * QH * PST, nch);
}

// ---------------------------------------------------------------- 3. 合併 + gate：grid (QH, nb) × 256（一個執行緒一維）
// nch：實際用了幾段（≤ NCH；part 的間距仍是 NCH）。rot：輸出每 128 維做 FWHT-128（o_proj 是 S8_K）；yq：y 的量化。
// NRQ（GGUF：o_proj 是原始基底的 Q8_0）：不旋轉（呼叫端傳 rot = 0），y 原值量化進 yq。NRQ = false 的實例（官方路徑）不受影響
template <bool NRQ = false>
__device__ __forceinline__ void attn_merge_body(const float *part0, const float *qg, float *y, int nch, int rot, int z, const kops_qx &yq) {
    gdep_wait();
    static_assert(HD % 128 == 0, "HD");
    __shared__ float wc[NCH], tmp[32];
    __shared__ bool emp[NCH];
    __shared__ __align__(16) float yo[HD];
    const int qh = blockIdx.x, d = threadIdx.x;
    const float *part = part0 + (size_t)z * NCH * QH * PST + (size_t)qh * PST;
    const float g = qg[(size_t)z * 2 * QH * HD + qh * 2 * HD + HD + d];
    float pm = -INFINITY, pl = 0;
    if (d < nch) {
        pm = part[(size_t)d * QH * PST + HD];
        pl = part[(size_t)d * QH * PST + HD + 1];
    }
    if (d < NCH) emp[d] = pl < 0; // 空段（attn_tc_body 沒寫 acc）：acc 當 +0、l 當 0
    if (pl < 0) pl = 0;
    float M = pl > 0 ? pm : -INFINITY;
    M = warp_max(M);
    if (NCH > 32) {
        __syncthreads();
        if ((d & 31) == 0) tmp[d >> 5] = M;
        __syncthreads();
        M = -INFINITY;
        for (int i = 0; i < NCH / 32; i++) M = fmaxf(M, tmp[i]);
        __syncthreads();
    }
    const float w = pl > 0 ? __expf(pm - M) : 0.0f;
    if (d < NCH) wc[d] = w;
    const float Ls = block_sum(d < nch ? pl * w : 0.0f, tmp);
    float o = 0;
#pragma unroll 8
    for (int c = 0; c < nch; c++) o = fmaf(emp[c] ? 0.0f : part[(size_t)c * QH * PST + d], wc[c], o);
    const float r = o / Ls * sigm(g);
    if constexpr (NRQ) {
        y[((size_t)z * QH + qh) * HD + d] = r;
        if (!yq.xs) return;
        yo[d] = r;
        __syncthreads();
        if (d < HD / 4) { // warp w 量化第 w 段 128（前、後 16 個 lane 各一組 64）
            const int lane = d & 31, i0 = (d >> 5) * 128 + lane * 4;
            const float v[4] = {yo[i0], yo[i0 + 1], yo[i0 + 2], yo[i0 + 3]};
            qx_put4(yq, v, lane, ((size_t)z * QH + qh) * HD + i0);
        }
        return;
    }
    if (!rot) { y[((size_t)z * QH + qh) * HD + d] = r; return; }
    yo[d] = r;
    __syncthreads();
    if (d < HD / 4) { // warp w 做第 w 段 128
        const int lane = d & 31, i0 = (d >> 5) * 128 + lane * 4;
        float v[4] = {yo[i0], yo[i0 + 1], yo[i0 + 2], yo[i0 + 3]};
        fwht128_warp(v, lane);
        const size_t o = ((size_t)z * QH + qh) * HD + i0;
        *(float4 *)(y + o) = make_float4(v[0], v[1], v[2], v[3]);
        if (yq.xs) qx_put4(yq, v, lane, o);
    }
}
__global__ void __launch_bounds__(HD) k_attn_merge(const float *part0, const float *qg, float *y, int nch, int rot, kops_qx yq) {
    attn_merge_body(part0, qg, y, nch, rot, blockIdx.y, yq);
}
__global__ void __launch_bounds__(HD) k_attn_merge_ms(const kops_seq *sq, const float *part, const float *qg, float *y, int nch, int rot,
                                                      kops_qx yq) {
    gdep_wait();
    const size_t r = (size_t)sq[blockIdx.y].row;
    attn_merge_body(part + r * NCH * QH * PST, qg + r * 2 * QH * HD, y + r * QH * HD, nch, rot, 0, qx_row(yq, r, QH * HD));
}
// NRQ 版（新符號；官方的 k_attn_merge / _ms 不變）
__global__ void __launch_bounds__(HD) k_attn_merge_q(const float *part0, const float *qg, float *y, int nch, kops_qx yq) {
    attn_merge_body<true>(part0, qg, y, nch, 0, blockIdx.y, yq);
}
__global__ void __launch_bounds__(HD) k_attn_merge_ms_q(const kops_seq *sq, const float *part, const float *qg, float *y, int nch, kops_qx yq) {
    gdep_wait();
    const size_t r = (size_t)sq[blockIdx.y].row;
    attn_merge_body<true>(part + r * NCH * QH * PST, qg + r * 2 * QH * HD, y + r * QH * HD, nch, 0, 0, qx_row(yq, r, QH * HD));
}

// shared memory 的 carveout 開到最大（KOPS_ATT_CARVEOUT=1；預設不設。同 kq.cu 的 launch：不設時 driver 可能只給一個 block 的量，實際同時
// 駐留的 block 比段數少）。只是給 driver 的提示，不改 kernel 的算式；段數 nch 會改加總順序，所以一律用設定之前算好的值（tc_nch 先算 nch 才
// 呼叫這裡），開不開 nch 都一樣。開著時印出設定前後 occupancy API 的值
static bool tc_carve_on() {
    static int v = -1;
    if (v < 0) {
        const char *ev = getenv("KOPS_ATT_CARVEOUT");
        v = ev && atoi(ev);
    }
    return v;
}
static cudaError_t tc_carve(const void *k, const char *name, int MT, int nch) {
    if (!tc_carve_on()) return cudaSuccess;
    int o0 = 0, o1 = 0;
    cudaError_t e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o0, k, MT * 128, tc_smem(MT));
    if (e == cudaSuccess) e = cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (e == cudaSuccess) e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o1, k, MT * 128, tc_smem(MT));
    if (e == cudaSuccess) fprintf(stderr, "[kops] %s MT=%d：carveout 最大，occupancy %d → %d，段數 %d（不變）\n", name, MT, o0, o1, nch);
    return e;
}
// 段數：同時能駐留的 block 數（一波做完；多出來的段要第二波，短 context 時整體變慢）
template <int MT> static int tc_nch(int *nch_out) {
    static int nch = 0;
    if (!nch) {
        cudaError_t e = cudaFuncSetAttribute(k_attn_tc<MT>, cudaFuncAttributeMaxDynamicSharedMemorySize, tc_smem(MT));
        if (e != cudaSuccess) return (int)e;
        int occ = 0, dev = 0, sms = 0;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        e = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_attn_tc<MT>, MT * 128, tc_smem(MT));
        if (e != cudaSuccess) return (int)e;
        const char *ev = getenv("KOPS_ATT_NCH_EFF"); // 量測用
        nch = ev ? atoi(ev) : occ * sms / KVH;
        if (nch < 1) nch = 1;
        if (nch > NCH) nch = NCH;
        e = tc_carve((const void *)k_attn_tc<MT>, "k_attn_tc", MT, nch); // 一定在 nch 算好之後
        if (e != cudaSuccess) { nch = 0; return (int)e; }
    }
    *nch_out = nch;
    return 0;
}
template <int MT> static int launch_tc(kops_stream s, int nb, const int32_t *pos, const float *q, const kops_kv *kv, const uint32_t *ws,
                                       int maxU, int dense_only, float *part, int *nch_out) {
    int nch = 0;
    int e = tc_nch<MT>(&nch);
    if (e) return e;
    *nch_out = nch;
    return launch(s, dim3(nch, KVH), dim3(MT * 128), tc_smem(MT), k_attn_tc<MT>, pos, nb, q, *kv, ws, maxU, dense_only, part, nch);
}

} // namespace kops

using namespace kops;

extern "C" size_t kops_attn_ws_bytes(int cap) { return (size_t)(4 + 2 * (cap / CR + 8)) * 4; }

extern "C" int kops_attn(kops_stream s, int nb, const int32_t *pos, const float *q, const kops_kv *kv, const uint32_t *sel, int dense_only,
                         const float *qg, float *part, void *wsv, float *y, int rot, const kops_qx *yq) {
    if (nb < 1 || nb > KOPS_NBMAX) return (int)cudaErrorInvalidValue;
    uint32_t *ws = (uint32_t *)wsv;
    const int maxU = kv->cap / CR + 8;
    const int bmw = (kv->cap / CR + 8 + 31) / 32;
    int e = launch(s, dim3(1), dim3(PL_T), (size_t)bmw * 4, k_attn_plan, pos, nb, sel, dense_only, ws, maxU);
    if (e) return e;
    const int MT = (GQA * nb + 15) / 16;
    int nch = NCH;
    switch (MT) {
    case 1: e = launch_tc<1>(s, nb, pos, q, kv, ws, maxU, dense_only, part, &nch); break;
    case 2: e = launch_tc<2>(s, nb, pos, q, kv, ws, maxU, dense_only, part, &nch); break;
    case 3: e = launch_tc<3>(s, nb, pos, q, kv, ws, maxU, dense_only, part, &nch); break;
    case 4: e = launch_tc<4>(s, nb, pos, q, kv, ws, maxU, dense_only, part, &nch); break;
    case 5: e = launch_tc<5>(s, nb, pos, q, kv, ws, maxU, dense_only, part, &nch); break;
    default: e = launch_tc<6>(s, nb, pos, q, kv, ws, maxU, dense_only, part, &nch); break;
    }
    if (e) return e;
    if (yq && !rot) return launch(s, dim3(QH, nb), dim3(HD), 0, k_attn_merge_q, (const float *)part, qg, y, nch, qx_arg(yq));
    return launch(s, dim3(QH, nb), dim3(HD), 0, k_attn_merge, (const float *)part, qg, y, nch, rot, qx_arg(yq));
}

// 多序列：段數與單一序列（MT = 1）相同，各序列的結果與單獨呼叫 kops_attn(nb = 1) 逐位元相同
extern "C" size_t kops_attn_ms_ws_stride(int cap_max) { return (kops_attn_ws_bytes(cap_max) + 255) / 256 * 256; }
extern "C" int kops_attn_ms(kops_stream s, int ns, const kops_seq *sq, int ai, int cap_max, const float *q, const uint32_t *sel, int dense_only,
                            const float *qg, float *part, void *wsv, float *y, int rot, const kops_qx *yq) {
    if (ns < 1 || ns > 65535 || ai < 0 || ai >= KOPS_NATT) return (int)cudaErrorInvalidValue;
    int nch = 0, e = tc_nch<1>(&nch);
    if (e) return e;
    static bool init = false;
    if (!init) {
        cudaError_t ce = cudaFuncSetAttribute(k_attn_tc_ms, cudaFuncAttributeMaxDynamicSharedMemorySize, tc_smem(1));
        if (ce == cudaSuccess) ce = tc_carve((const void *)k_attn_tc_ms, "k_attn_tc_ms", 1, nch);
        if (ce != cudaSuccess) return (int)ce;
        init = true;
    }
    uint32_t *ws = (uint32_t *)wsv;
    const size_t wsst = kops_attn_ms_ws_stride(cap_max) / 4;
    const int bmw = (cap_max / CR + 8 + 31) / 32;
    e = launch(s, dim3(ns), dim3(PL_T), (size_t)bmw * 4, k_attn_plan_ms, sq, ai, sel, dense_only, ws, wsst);
    if (e) return e;
    e = launch(s, dim3(nch, KVH, ns), dim3(128), tc_smem(1), k_attn_tc_ms, sq, ai, q, (const uint32_t *)ws, wsst, dense_only, part, nch);
    if (e) return e;
    if (yq && !rot) return launch(s, dim3(QH, ns), dim3(HD), 0, k_attn_merge_ms_q, sq, (const float *)part, qg, y, nch, qx_arg(yq));
    return launch(s, dim3(QH, ns), dim3(HD), 0, k_attn_merge_ms, sq, (const float *)part, qg, y, nch, rot, qx_arg(yq));
}
