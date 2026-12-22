// kops：lm_head 之後的 argmax、top-k 與取樣（248320 個 logit）。一列 G 個 block 各算一段，最後完成的 block（計數器）合併。
#include "select.cuh"
#include "dist.cuh"

namespace kops {

constexpr int G = 96, NT = 256, KMAX = DMAX;
static_assert(NT == SP_T, "kops_sample 的合併 block 直接做 make_dist");
struct lm_ws { // 暫存的排列
    uint32_t cnt_am[KOPS_NBMAX];
};
__host__ __device__ constexpr size_t ws_am_off() { return 128; }
__host__ __device__ constexpr size_t ws_tk_off() { return ws_am_off() + (size_t)KOPS_NBMAX * G * 8; }

__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

__device__ __forceinline__ void warp_best(float &v, int &i) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float v2 = __shfl_xor_sync(0xffffffffu, v, o);
        const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
        if (better(v2, i2, v, i)) { v = v2; i = i2; }
    }
}
__device__ void block_best(float &v, int &i) {
    __shared__ float sv[32];
    __shared__ int si[32];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    warp_best(v, i);
    __syncthreads();
    if (lane == 0) { sv[w] = v; si[w] = i; }
    __syncthreads();
    v = lane < nw ? sv[lane] : -INFINITY;
    i = lane < nw ? si[lane] : 0x7fffffff;
    warp_best(v, i);
}

// 最後完成的 block 嗎（threadfence + 計數器；最後一個把計數器歸零）
__device__ __forceinline__ bool last_block(uint32_t *cnt) {
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) last = atomicAdd(cnt, 1u) == gridDim.x - 1;
    __syncthreads();
    if (last) __threadfence();
    return last;
}

// 非有限值（NaN / inf：指數欄位全 1）
__device__ __forceinline__ bool nonfinite(float v) { return (__float_as_uint(v) & 0x7f800000u) == 0x7f800000u; }
// 這列有非有限值：block 內 OR 起來（也是 barrier），有的話記在 *nf（last_block 的 threadfence 之前）
__device__ __forceinline__ void nf_note(bool b, uint32_t *nf) {
    if (__syncthreads_or(b) && threadIdx.x == 0) atomicOr(nf, 1u);
}

// 一列的 argmax（同值取編號小的；結果與怎麼分段無關）：這個 block 算第 blockIdx.x 段，part = 這列的 G 個部分結果、cnt = 這列的計數器。
// FUSED（kops_sample）：float4 讀（n 是 4 的倍數、lg 16 位元組對齊），順便檢查非有限值（nf_note）。
// 回傳 true = 這個 block 最後完成、合併好了（執行緒 0 的 bi 是結果，計數器已歸零）
template <bool FUSED>
__device__ bool argmax_row(const float *lg, int n, float2 *part, uint32_t *cnt, int &bi, uint32_t *nf) {
    const int g = blockIdx.x;
    float bv = -INFINITY;
    bi = 0x7fffffff;
    if constexpr (FUSED) {
        const int n4 = n >> 2, per = (n4 + G - 1) / G, i0 = g * per, i1 = min(n4, i0 + per);
        const float4 *l4 = (const float4 *)lg;
        bool b = false;
        for (int i = i0 + threadIdx.x; i < i1; i += NT) {
            const float4 v = l4[i];
            b |= nonfinite(v.x) | nonfinite(v.y) | nonfinite(v.z) | nonfinite(v.w);
            if (better(v.x, 4 * i, bv, bi)) { bv = v.x; bi = 4 * i; }
            if (better(v.y, 4 * i + 1, bv, bi)) { bv = v.y; bi = 4 * i + 1; }
            if (better(v.z, 4 * i + 2, bv, bi)) { bv = v.z; bi = 4 * i + 2; }
            if (better(v.w, 4 * i + 3, bv, bi)) { bv = v.w; bi = 4 * i + 3; }
        }
        nf_note(b, nf);
    } else {
        const int per = (n + G - 1) / G, i0 = g * per, i1 = min(n, i0 + per);
        for (int i = i0 + threadIdx.x; i < i1; i += NT) {
            const float v = lg[i];
            if (better(v, i, bv, bi)) { bv = v; bi = i; }
        }
    }
    block_best(bv, bi);
    if (threadIdx.x == 0) part[g] = make_float2(bv, __int_as_float(bi));
    if (!last_block(cnt)) return false;
    bv = -INFINITY;
    bi = 0x7fffffff;
    for (int j = threadIdx.x; j < G; j += NT) {
        const float2 p = __ldcg(part + j);
        if (better(p.x, __float_as_int(p.y), bv, bi)) { bv = p.x; bi = __float_as_int(p.y); }
    }
    block_best(bv, bi);
    if (threadIdx.x == 0) *cnt = 0;
    return true;
}

// ---------------------------------------------------------------- 前 k 名（kops_topk 與 kops_sample 共用）
// 沒有 grid 內的等待（各列、各 block 做完就走，nb 大時不會卡住 SM）：
//  1. 每個 block 讀一段（RJ 組 × NT 個 × 4），本地直方圖（key 的高 11 位）→ 本地第 k 名所在的格 b1；
//     ≥ b1 的格加到這列的全域直方圖，≥ b1 的候選依格由高往低寫進 cand（超過 KMAX 個時本地再細分到 32 位，同值依編號取前面的）。
//  2. 最後完成的 block：全域直方圖 → 第 k 名所在的格 B（每個 block 的 b1 ≤ B，≥ B 的格都完整）→ 每個 block 的候選取 ≥ B 的前綴
//     （≤ CAPS 個；超過時 B 格的候選再依 key 的第 10–20 位分格，取 ≥ 第 k 名所在細格的；還是超過才對全部候選的 (key, 編號)
//     做 radix select）→ 排名（值由大到小、同值編號小的在前）。
// 結果與 kops 之前的寫法（每個 block 本地前 k 名 → 合併）逐位元相同（前 k 名的集合與順序是唯一的）。k > n 時第 n 名之後補
// (0x7fffffff, fkey_inv(0))；之前的寫法只寫第 n 名，之後的位置是 shared memory 留下的舊值。
constexpr int RJ = 3, HB = 2048, CAPS = 1024, LNBK = 9, NBK = 1 << LNBK, BW = G / (NT / 32), NMAX = G * ((KOPS_VOCAB + G - 1) / G);
static_assert(G * RJ * NT * 4 >= NMAX + 4 * G, "一個 block 讀得完一段");
struct row_ws { // 每列一塊。第一次用之前要歸零（之後合併的 block 自己歸零）
    uint32_t arrive, nf, pad[2]; // 完成的 block 數、非有限值旗標
    uint32_t hist[HB];           // 全域直方圖
    uint32_t cnt[G];             // 各 block 的候選數
    float2 part[G];              // argmax 的部分結果（kops_sample 的 greedy 列）
    uint64_t cand[G * KMAX];     // 各 block 的候選：(~key << 32) | 編號（小 = 前面）
};
constexpr size_t TK_ROW = (sizeof(row_ws) + 255) / 256 * 256;
struct tk_smem {
    union {
        uint32_t hist[HB]; // 本地直方圖
        struct {
            uint64_t sv[CAPS], so[CAPS]; // 合併：≥ B 的候選、排序；so 在第 1 步放各格的起點（hist 之外）
            uint32_t bh[NBK], bs[NBK + 1];
        } m;
        dist_smem y;
    } u;
    uint32_t wsum[33], sh[8], cnt[G];
    int32_t ti[KMAX];
    float tv[KMAX], p[KMAX];
};

// block 的 exclusive prefix sum，一個 barrier（用 wb[0 … NT/32)；前一次用 wb 之後、這次用完之後都要有 barrier）
__device__ __forceinline__ uint32_t exscan1(uint32_t v, uint32_t &tot, uint32_t *wb) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    uint32_t x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) wb[w] = x;
    __syncthreads();
    uint32_t off = 0, t = 0;
#pragma unroll
    for (int q = 0; q < NT / 32; q++) {
        const uint32_t u = wb[q];
        off += q < w ? u : 0u;
        t += u;
    }
    tot = t;
    return off + x - v;
}
// 由高往低掃 smem 直方圖 h[nbin]：累計到 need 的格 → sh[1] 格、sh[2] 之上的個數、sh[3] 格內個數（找不到 sh[1] = 0xffffffff）。
// off 不是 NULL：off[b] = 格 b 之上的個數
__device__ void scan_hi(const uint32_t *h, int nbin, int need, tk_smem &S, uint32_t *off) {
    constexpr int BPT = HB / NT;
    const int tid = threadIdx.x;
    if (tid == 0) S.sh[1] = 0xffffffffu;
    uint32_t c[BPT], sum = 0;
#pragma unroll
    for (int j = 0; j < BPT; j++) {
        const int b = nbin - 1 - BPT * tid - j;
        c[j] = b >= 0 ? h[b] : 0u;
        sum += c[j];
    }
    uint32_t tot;
    uint32_t above = exscan1(sum, tot, S.wsum);
#pragma unroll
    for (int j = 0; j < BPT; j++) {
        const int b = nbin - 1 - BPT * tid - j;
        if (b >= 0 && (int)above < need && (int)(above + c[j]) >= need) { S.sh[1] = (uint32_t)b; S.sh[2] = above; S.sh[3] = c[j]; }
        if (off && b >= 0) off[b] = above;
        above += c[j];
    }
    __syncthreads();
}
// 由低往高（候選的複合鍵：小 = 前面）
__device__ void scan_lo(const uint32_t *h, int nbin, int need, tk_smem &S) {
    constexpr int BPT = HB / NT;
    const int tid = threadIdx.x;
    if (tid == 0) S.sh[1] = 0xffffffffu;
    uint32_t c[BPT], sum = 0;
#pragma unroll
    for (int j = 0; j < BPT; j++) {
        const int b = BPT * tid + j;
        c[j] = b < nbin ? h[b] : 0u;
        sum += c[j];
    }
    uint32_t tot;
    uint32_t below = exscan1(sum, tot, S.wsum);
#pragma unroll
    for (int j = 0; j < BPT; j++) {
        const int b = BPT * tid + j;
        if (b < nbin && (int)below < need && (int)(below + c[j]) >= need) { S.sh[1] = (uint32_t)b; S.sh[2] = below; S.sh[3] = c[j]; }
        below += c[j];
    }
    __syncthreads();
}
// 名次 r 的候選 x → ti[r]、tv[r]
__device__ __forceinline__ void put_rank(int r, uint64_t x, tk_smem &S) {
    S.ti[r] = (int32_t)(uint32_t)x;
    S.tv[r] = fkey_inv(~(uint32_t)(x >> 32));
}
// bitonic（P 是 2 的冪，由小到大）
__device__ void bitonic(uint64_t *a, int P) {
    for (int kk = 2; kk <= P; kk <<= 1)
        for (int j = kk >> 1; j > 0; j >>= 1) {
            for (int i = threadIdx.x; i < P; i += NT) {
                const int l = i ^ j;
                if (l > i) {
                    const uint64_t x = a[i], y = a[l];
                    if ((x > y) == ((i & kk) == 0)) { a[i] = y; a[l] = x; }
                }
            }
            __syncthreads();
        }
}
// sv[0, C) 的複合鍵 → 前 k 名放進 ti / tv（C < k，也就是 k > n 時補 (0x7fffffff, fkey_inv(0))）
__device__ void rank_out(int C, int k, tk_smem &S) {
    const int tid = threadIdx.x;
    uint64_t *sv = S.u.m.sv, *so = S.u.m.so;
    if (C <= 128) { // 少：每個候選直接數比自己前面的
        if (tid < C) {
            const uint64_t x = sv[tid];
            int r = 0;
            for (int j = 0; j < C; j++) r += sv[j] < x;
            if (r < k) put_rank(r, x, S);
        }
    } else { // 依 key 分 NBK 桶（桶號小 = key 大），桶內直接數
        uint32_t *bh = S.u.m.bh, *bs = S.u.m.bs;
        uint32_t kmx = 0, kmn = 0xffffffffu;
        for (int c = tid; c < C; c += NT) {
            const uint32_t kk = ~(uint32_t)(sv[c] >> 32);
            kmx = max(kmx, kk);
            kmn = min(kmn, kk);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            kmx = max(kmx, __shfl_xor_sync(0xffffffffu, kmx, o));
            kmn = min(kmn, __shfl_xor_sync(0xffffffffu, kmn, o));
        }
        if (tid == 0) { S.sh[4] = 0; S.sh[5] = 0xffffffffu; S.sh[7] = 0; }
        for (int b = tid; b < NBK; b += NT) bh[b] = 0;
        __syncthreads();
        if ((tid & 31) == 0) { atomicMax(&S.sh[4], kmx); atomicMin(&S.sh[5], kmn); }
        __syncthreads();
        kmx = S.sh[4];
        kmn = S.sh[5];
        const uint32_t rg = kmx - kmn;
        const int sh = rg < NBK ? 0 : (32 - __clz((int)rg)) - LNBK;
        for (int c = tid; c < C; c += NT) atomicAdd(&bh[(kmx - ~(uint32_t)(sv[c] >> 32)) >> sh], 1u);
        __syncthreads();
        {
            constexpr int BPT = NBK / NT;
            uint32_t cc[BPT], sum = 0, mxc = 0;
#pragma unroll
            for (int j = 0; j < BPT; j++) { cc[j] = bh[BPT * tid + j]; sum += cc[j]; mxc = max(mxc, cc[j]); }
            uint32_t tot;
            uint32_t st = exscan1(sum, tot, S.wsum);
#pragma unroll
            for (int j = 0; j < BPT; j++) { bs[BPT * tid + j] = st; st += cc[j]; bh[BPT * tid + j] = 0; }
            if (tid == 0) bs[NBK] = tot;
            if (mxc) atomicMax(&S.sh[7], mxc);
        }
        __syncthreads();
        if (S.sh[7] <= 64) {
            for (int c = tid; c < C; c += NT) {
                const uint64_t x = sv[c];
                const uint32_t b = (kmx - ~(uint32_t)(x >> 32)) >> sh;
                so[bs[b] + atomicAdd(&bh[b], 1u)] = x;
            }
            __syncthreads();
            for (int c = tid; c < C; c += NT) {
                const uint64_t x = so[c];
                const uint32_t b = (kmx - ~(uint32_t)(x >> 32)) >> sh;
                int r = (int)bs[b];
                for (uint32_t j = bs[b]; j < bs[b + 1]; j++) r += so[j] < x;
                if (r < k) put_rank(r, x, S);
            }
        } else { // 同一桶太多（大量同值）：bitonic
            int P = 32;
            while (P < C) P <<= 1;
            for (int c = C + tid; c < P; c += NT) sv[c] = ~0ull;
            __syncthreads();
            bitonic(sv, P);
            for (int c = tid; c < k && c < C; c += NT) put_rank(c, sv[c], S);
        }
    }
    for (int c = C + tid; c < k; c += NT) { S.ti[c] = 0x7fffffff; S.tv[c] = fkey_inv(0u); }
    __syncthreads();
}

// 合併的 block：每個候選 x 呼叫 f(x, ok)（ok = 是候選；整個 warp 一起呼叫，可以用 ballot）。
// warp w 管 block w、w + 8、…；每個 block 的前 32 個已經在 xg，之後的一次讀 4 組
template <class F>
__device__ __forceinline__ void each_cand(const uint64_t (&xg)[BW], const row_ws *R, const tk_smem &S, F f) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
    for (int m = 0; m < BW; m++) f(xg[m], lane < (int)S.cnt[w + (NT / 32) * m]);
#pragma unroll 1
    for (int m = 0; m < BW; m++) {
        const int b = w + (NT / 32) * m, cb = (int)S.cnt[b];
        const uint64_t *cd = R->cand + (size_t)b * KMAX;
#pragma unroll 1
        for (int j0 = 32; j0 < cb; j0 += 128) {
            uint64_t x[4];
#pragma unroll
            for (int u = 0; u < 4; u++) x[u] = j0 + 32 * u + lane < cb ? __ldcg(cd + j0 + 32 * u + lane) : 0ull;
#pragma unroll
            for (int u = 0; u < 4; u++) f(x[u], j0 + 32 * u + lane < cb);
        }
    }
}
// 合併的 block：ok 且 sel 的候選依序放進 sv（warp 一次一個 smem atomic）
__device__ __forceinline__ void put_sv(uint64_t x, bool sel, tk_smem &S) {
    const unsigned mk = __ballot_sync(0xffffffffu, sel);
    if (!mk) return;
    const int lane = threadIdx.x & 31;
    uint32_t base = 0;
    if (lane == 0) base = atomicAdd(&S.sh[0], (uint32_t)__popc(mk));
    base = __shfl_sync(0xffffffffu, base, 0);
    if (sel) S.u.m.sv[base + __popc(mk & ((1u << lane) - 1u))] = x;
}

// 一列的前 k 名：這個 block 讀第 blockIdx.x 段（VEC：float4，n、ld 是 4 的倍數且 16 位元組對齊；否則逐個讀）。
// 回傳 true = 最後完成的 block，S.ti / S.tv 是前 k 名（其他 block 回傳 false）。NF：順便檢查非有限值，*nfo = 這列有沒有（合併的 block）
template <bool VEC, bool NF>
__device__ bool topk_row(const float *lg, int n, int k, row_ws *R, tk_smem &S, bool *nfo) {
    const int s = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    const int n4 = (n + 3) >> 2, per4 = (n4 + G - 1) / G, b4 = s * per4, e4 = min(n4, b4 + per4);
    float4 v[RJ];
#pragma unroll
    for (int j = 0; j < RJ; j++) {
        const int i4 = b4 + tid + j * NT;
        v[j] = make_float4(0, 0, 0, 0);
        if (i4 < e4) {
            if (VEC) v[j] = ((const float4 *)lg)[i4];
            else {
                const float *q = lg + 4 * i4;
                v[j].x = q[0];
                if (4 * i4 + 1 < n) v[j].y = q[1];
                if (4 * i4 + 2 < n) v[j].z = q[2];
                if (4 * i4 + 3 < n) v[j].w = q[3];
            }
        }
    }
    for (int i = tid; i < HB; i += NT) S.u.hist[i] = 0; // 讀的同時歸零
    uint32_t key[RJ * 4], vm = 0;
    bool nfb = false;
#pragma unroll
    for (int j = 0; j < RJ; j++) {
        const int i4 = b4 + tid + j * NT;
        if (i4 < e4) {
            const uint32_t m = VEC ? 0xfu : 0xfu >> max(0, 4 * i4 + 4 - n);
            vm |= m << (4 * j);
            if (NF) nfb |= nonfinite(v[j].x) | nonfinite(v[j].y) | nonfinite(v[j].z) | nonfinite(v[j].w);
        }
        key[4 * j] = fkey(v[j].x);
        key[4 * j + 1] = fkey(v[j].y);
        key[4 * j + 2] = fkey(v[j].z);
        key[4 * j + 3] = fkey(v[j].w);
    }
    if (NF) nf_note(nfb, &R->nf); // 也是歸零的 barrier
    else __syncthreads();
    const int kk = min(k, e4 > b4 ? min(4 * (e4 - b4), n - 4 * b4) : 0); // 這段的個數
    // 本地直方圖（key 的高 11 位）
#pragma unroll
    for (int q = 0; q < RJ * 4; q++)
        if ((vm >> q) & 1) atomicAdd(&S.u.hist[key[q] >> 21], 1u);
    __syncthreads();
    uint32_t *boff = (uint32_t *)S.u.m.so; // 各格的起點（由高往低）
    uint32_t thr = 0xffffffffu;           // 輸出 key ≥ thr（kk = 0 時不輸出）
    int tneed = -1;                       // ≥ 0：key == thr 的只取依編號前 tneed 個
    uint32_t emitted = 0;
    if (kk > 0) {
        scan_hi(S.u.hist, HB, kk, S, boff);
        const uint32_t b1 = S.sh[1], ab1 = S.sh[2], c1 = S.sh[3];
        for (int b = (int)b1 + tid; b < HB; b += NT) { // ≥ b1 的格加到全域
            const uint32_t h = S.u.hist[b];
            if (h) atomicAdd(&R->hist[b], h);
        }
        thr = b1 << 21;
        emitted = ab1 + c1;
        if (emitted > KMAX) { // 本地再細分（第 2 輪 11 位、第 3 輪 10 位）
            emitted = kk;
            uint32_t prefix = b1 << 21, pmask = 0xffe00000u;
            int need = kk - (int)ab1;
            for (int p = 1; p < 3; p++) {
                const int shf = p == 1 ? 10 : 0, nbin = p == 1 ? 2048 : 1024;
                __syncthreads();
                for (int i = tid; i < HB; i += NT) S.u.hist[i] = 0;
                __syncthreads();
#pragma unroll
                for (int q = 0; q < RJ * 4; q++)
                    if (((vm >> q) & 1) && (key[q] & pmask) == prefix) atomicAdd(&S.u.hist[(key[q] >> shf) & (uint32_t)(nbin - 1)], 1u);
                __syncthreads();
                scan_hi(S.u.hist, nbin, need, S, nullptr);
                const uint32_t B = S.sh[1], ab = S.sh[2], cb = S.sh[3];
                prefix |= B << shf;
                pmask |= (uint32_t)(nbin - 1) << shf;
                thr = prefix;
                if ((kk - need) + ab + cb <= KMAX) { emitted = (kk - need) + ab + cb; break; }
                need -= (int)ab;
                if (p == 2) tneed = need; // 同值太多：key == thr 的依編號取 need 個
            }
        }
    }
    // 輸出：位置 = 該格的起點 + 格內的順序（格內不排序；合併時依完整的鍵排名）
    {
        uint32_t rk[RJ];
        if (tneed >= 0) { // 依編號的順序（j、執行緒、分量）數 key == thr 的
            uint32_t run = 0;
#pragma unroll
            for (int j = 0; j < RJ; j++) {
                uint32_t e = 0;
#pragma unroll
                for (int c = 0; c < 4; c++) e += ((vm >> (4 * j + c)) & 1) && key[4 * j + c] == thr;
                uint32_t tt;
                rk[j] = run + block_exscan<NT>(e, S.wsum, tt);
                run += tt;
            }
        }
        uint64_t *cd = R->cand + (size_t)s * KMAX;
#pragma unroll
        for (int j = 0; j < RJ; j++) {
            uint32_t r0 = tneed >= 0 ? rk[j] : 0u;
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const int q = 4 * j + c;
                if (!((vm >> q) & 1)) continue;
                bool pick;
                if (tneed < 0) pick = key[q] >= thr;
                else {
                    pick = key[q] > thr;
                    if (key[q] == thr) { pick = r0 < (uint32_t)tneed; r0++; }
                }
                if (pick) cd[atomicAdd(&boff[key[q] >> 21], 1u)] = ((uint64_t)(~key[q]) << 32) | (uint32_t)(4 * (b4 + tid + j * NT) + c);
            }
        }
        if (tid == 0) R->cnt[s] = emitted;
    }
    if (!last_block(&R->arrive)) return false;
    // ---------------- 最後完成的 block
    uint64_t xg[BW];
#pragma unroll
    for (int m = 0; m < BW; m++) xg[m] = __ldcg(R->cand + (size_t)((tid >> 5) + (NT / 32) * m) * KMAX + lane); // 先讀（之後用 cnt 遮掉）
    uint32_t nfv = 0;
    if (NF && tid == 0) nfv = __ldcg(&R->nf);
    { // 全域直方圖 → 第 k 名所在的格；歸零
        constexpr int BPT = HB / NT;
        uint32_t c[BPT], sum = 0;
#pragma unroll
        for (int j = 0; j < BPT; j++) {
            c[j] = __ldcg(&R->hist[HB - 1 - BPT * tid - j]);
            sum += c[j];
        }
        if (tid < G) S.cnt[tid] = __ldcg(&R->cnt[tid]);
        if (tid == 0) S.sh[1] = 0xffffffffu;
        uint32_t tot;
        uint32_t above = exscan1(sum, tot, S.wsum);
#pragma unroll
        for (int j = 0; j < BPT; j++) {
            const int b = HB - 1 - BPT * tid - j;
            if ((int)above < k && (int)(above + c[j]) >= k) { S.sh[1] = (uint32_t)b; S.sh[2] = above; S.sh[3] = c[j]; }
            above += c[j];
            if (c[j]) R->hist[b] = 0;
        }
        if (tid == 0) S.sh[0] = 0;
        __syncthreads();
    }
    const uint32_t Bs = S.sh[1];
    int C;
    if (Bs != 0xffffffffu && S.sh[2] + S.sh[3] <= (uint32_t)CAPS) {
        // 各 block 的候選依格由高往低：warp w 管 block w、w + 8、…，取 ≥ t1 的前綴
        const uint32_t t1 = Bs << 21;
        const int w = tid >> 5;
        unsigned msk[BW];
        int tot = 0;
#pragma unroll
        for (int m = 0; m < BW; m++) {
            const bool ok = lane < (int)S.cnt[w + (NT / 32) * m] && ~(uint32_t)(xg[m] >> 32) >= t1;
            msk[m] = __ballot_sync(0xffffffffu, ok);
            tot += __popc(msk[m]);
        }
        uint32_t base = 0;
        if (lane == 0 && tot) base = atomicAdd(&S.sh[0], (uint32_t)tot);
        base = __shfl_sync(0xffffffffu, base, 0);
#pragma unroll
        for (int m = 0; m < BW; m++) {
            if ((msk[m] >> lane) & 1u) S.u.m.sv[base + lane] = xg[m];
            base += __popc(msk[m]);
        }
#pragma unroll
        for (int m = 0; m < BW; m++) { // 一個 block 超過 32 個
            const int b = w + (NT / 32) * m, cb = (int)S.cnt[b];
            if (msk[m] != 0xffffffffu || cb <= 32) continue;
            for (int j0 = 32; j0 < cb; j0 += 32) {
                const uint64_t xv = j0 + lane < cb ? __ldcg(R->cand + (size_t)b * KMAX + j0 + lane) : ~0ull;
                const bool ok = j0 + lane < cb && ~(uint32_t)(xv >> 32) >= t1;
                const unsigned mk = __ballot_sync(0xffffffffu, ok);
                const int np = __popc(mk);
                uint32_t bs = 0;
                if (lane == 0 && np) bs = atomicAdd(&S.sh[0], (uint32_t)np);
                bs = __shfl_sync(0xffffffffu, bs, 0);
                if (ok) S.u.m.sv[bs + lane] = xv;
                if (np < 32) break;
            }
        }
        __syncthreads();
        C = (int)S.sh[0];
    } else {
        C = -1;
        if (Bs != 0xffffffffu) {
            // B 格太多（很平的分布）：B 格的候選再依 key 的第 10–20 位分格，找第 k 名所在的細格 B2，取 ≥ (B, B2) 的候選
            // （B 之上的格全部是候選：每個 block 的 b1 ≤ B）
            const uint32_t above = S.sh[2];
            for (int i = tid; i < HB; i += NT) S.u.hist[i] = 0;
            __syncthreads();
            each_cand(xg, R, S, [&](uint64_t x, bool ok) {
                const uint32_t kx = ~(uint32_t)(x >> 32);
                if (ok && (kx >> 21) == Bs) atomicAdd(&S.u.hist[(kx >> 10) & (HB - 1)], 1u);
            });
            __syncthreads();
            scan_hi(S.u.hist, HB, k - (int)above, S, nullptr);
            if (above + S.sh[2] + S.sh[3] <= (uint32_t)CAPS) {
                const uint32_t t2 = (Bs << 21) | (S.sh[1] << 10);
                if (tid == 0) S.sh[0] = 0;
                __syncthreads();
                each_cand(xg, R, S, [&](uint64_t x, bool ok) { put_sv(x, ok && ~(uint32_t)(x >> 32) >= t2, S); });
                __syncthreads();
                C = (int)S.sh[0];
            }
        }
        if (C < 0) {
            // 細格還是太多（大量同值）或不到 k 個：全部候選的複合鍵做 radix select，找第 k 小（每個複合鍵都不同）
            uint32_t ctot = 0;
            for (int b = 0; b < G; b++) ctot += S.cnt[b];
            int need = min(k, (int)ctot);
            uint64_t prefix = 0, pmask = 0;
            const int shs[6] = {53, 42, 31, 20, 9, 0}, nbs[6] = {2048, 2048, 2048, 2048, 2048, 512};
            for (int p = 0; p < 6 && need > 0; p++) {
                const int shf = shs[p], nbin = nbs[p];
                __syncthreads();
                for (int i = tid; i < HB; i += NT) S.u.hist[i] = 0;
                __syncthreads();
                each_cand(xg, R, S, [&](uint64_t x, bool ok) {
                    if (ok && (x & pmask) == prefix) atomicAdd(&S.u.hist[(uint32_t)(x >> shf) & (uint32_t)(nbin - 1)], 1u);
                });
                __syncthreads();
                scan_lo(S.u.hist, nbin, need, S);
                prefix |= (uint64_t)S.sh[1] << shf;
                pmask |= (uint64_t)(nbin - 1) << shf;
                need -= (int)S.sh[2];
            }
            __syncthreads();
            if (tid == 0) S.sh[0] = 0;
            __syncthreads();
            each_cand(xg, R, S, [&](uint64_t x, bool ok) { put_sv(x, ok && x <= prefix && ctot > 0, S); });
            __syncthreads();
            C = (int)S.sh[0];
        }
    }
    rank_out(C, k, S);
    if (tid == 0) R->arrive = 0;
    if (NF) *nfo = nfv != 0;
    return true;
}

__global__ void __launch_bounds__(NT) k_argmax(const float *logits, int n, int ld, int32_t *out, uint8_t *ws) {
    gdep_wait();
    const int z = blockIdx.y;
    lm_ws *W = (lm_ws *)ws;
    int bi;
    if (argmax_row<false>(logits + (size_t)z * ld, n, (float2 *)(ws + ws_am_off()) + (size_t)z * G, &W->cnt_am[z], bi, nullptr) && threadIdx.x == 0) out[z] = bi;
}

template <bool VEC>
__global__ void __launch_bounds__(NT, 4) k_topk(const float *logits, int n, int ld, int k, int32_t *ids, float *vals, uint8_t *ws) {
    gdep_wait();
    __shared__ __align__(16) tk_smem S;
    const int z = blockIdx.y;
    if (!topk_row<VEC, false>(logits + (size_t)z * ld, n, k, (row_ws *)(ws + ws_tk_off() + (size_t)z * TK_ROW), S, nullptr)) return;
    for (int r = threadIdx.x; r < k; r += NT) {
        ids[(size_t)z * k + r] = S.ti[r];
        vals[(size_t)z * k + r] = S.tv[r];
    }
}

// 取樣：第 z 列照 sp[z]。temperature ≤ 0 → argmax_row；否則 topk_row 的結果在 shared，合併的 block 接著做 make_dist、dist_draw
// （前 k 名 ≤ 32 時只用 warp 0）。讀 logits 時順便檢查非有限值，合併的 block 寫 bad[z]（旗標歸零）
__global__ void __launch_bounds__(NT, 4) k_sample(const float *logits, int n, int ld, kops_samp *sp, int32_t *out, int32_t *bad, uint8_t *ws) {
    gdep_wait();
    __shared__ __align__(16) tk_smem S;
    const int z = blockIdx.y;
    const float *lg = logits + (size_t)z * ld;
    row_ws *R = (row_ws *)(ws + (size_t)z * TK_ROW);
    const kops_gen g = sp[z].g;
    if (g.temperature <= 0) {
        int bi;
        if (argmax_row<true>(lg, n, R->part, &R->arrive, bi, &R->nf) && threadIdx.x == 0) {
            out[z] = bi;
            bad[z] = __ldcg(&R->nf) != 0;
            R->nf = 0;
        }
        return;
    }
    const int k = dist_k(g.top_k);
    bool nf;
    if (!topk_row<true, true>(lg, n, k, R, S, &nf)) return;
    uint64_t r = sp[z].rng;
    int32_t tok = 0;
    float pv;
    if (k <= 32) {
        if (threadIdx.x < 32) {
            const int keep = make_dist<32>(S.tv, k, g.temperature, g.top_p, S.p, pv, S.u.y);
            tok = dist_draw<32>(S.ti, S.p, pv, keep, r, -1, S.u.y);
        }
    } else {
        const int keep = make_dist<NT>(S.tv, k, g.temperature, g.top_p, S.p, pv, S.u.y);
        tok = dist_draw<NT>(S.ti, S.p, pv, keep, r, -1, S.u.y);
    }
    if (threadIdx.x == 0) {
        out[z] = tok;
        sp[z].rng = r;
        bad[z] = nf;
        R->nf = 0;
    }
}

} // namespace kops

using namespace kops;

extern "C" size_t kops_lm_ws_bytes(int nb) {
    (void)nb;
    return ws_tk_off() + (size_t)KOPS_NBMAX * TK_ROW;
}

extern "C" int kops_argmax(kops_stream s, int nb, const float *logits, int n, int ld, int32_t *out, void *ws) {
    if (nb < 1 || nb > KOPS_NBMAX) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(G, nb), dim3(NT), 0, k_argmax, logits, n, ld, out, (uint8_t *)ws);
}

extern "C" int kops_topk(kops_stream s, int nb, const float *logits, int n, int ld, int k, int32_t *ids, float *vals, void *ws) {
    if (nb < 1 || nb > KOPS_NBMAX || k < 1 || k > KMAX || n > NMAX) return (int)cudaErrorInvalidValue;
    const bool vec = !((n | ld) & 3) && !((uintptr_t)logits & 15);
    return launch(s, dim3(G, nb), dim3(NT), 0, vec ? k_topk<true> : k_topk<false>, logits, n, ld, k, ids, vals, (uint8_t *)ws);
}

extern "C" size_t kops_sample_ws_bytes(int nb) { return (size_t)nb * TK_ROW; }

extern "C" int kops_sample(kops_stream s, int nb, const float *logits, int n, int ld, kops_samp *sp, int32_t *out, int32_t *bad, void *ws) {
    if (nb < 1 || nb > 65535 || n < 4 || ((n | ld) & 3) || ((uintptr_t)logits & 15) || n > NMAX) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(G, nb), dim3(NT), 0, k_sample, logits, n, ld, sp, out, bad, (uint8_t *)ws);
}
