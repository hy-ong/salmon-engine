// kops：QSA attention 的 decode（同 v1.8.0 kernels/qsa_dec.metal：qsa_prep、qsa_score3、qsa_topk3、qsa_attn4、qsa_merge4）
//   1. k_attn_prep ：q / k RMSNorm + RoPE、k / v 寫進 cache、indexer q、raw k 與區塊 key
//   2. k_qsa_score ：indexer 分數（只算稀疏的 token：位置 + 1 > 2048）
//   3. k_qsa_topk  ：radix select 前 512 個區塊（11 + 11 + 10 位元三輪直方圖），依位置排序輸出
//   attention 核心（tensor core）與合併在 attn_tc.cu
#include "select.cuh"
#include "kv.cuh"

namespace kops {

constexpr int QH = KOPS_QH, KVH = KOPS_KVH, HD = KOPS_HDIM, IH = KOPS_IH, ID = KOPS_ID, CR = KOPS_CR, SEL = KOPS_SEL;
constexpr int RD = KOPS_ROPE;

// v（shared，前 64 維）做 RoPE；呼叫前後都要 __syncthreads
__device__ __forceinline__ void rope_sh(float *v, int pos) {
    const int d = threadIdx.x;
    if (d < RD / 2) {
        float c, s;
        rope_cs(d, pos, c, s);
        const float a = v[d], b = v[d + RD / 2];
        v[d] = a * c - b * s;
        v[d + RD / 2] = b * c + a * s;
    }
}

// vision（kops.h 的 kops_vimg）：列 r 的 rope 位置 (t, h, w)。vt = NULL：(r, r, r)。
// 表依 r0 遞增：先看最後一張圖（decode 的列都在它之後），否則二分找 r0 ≤ r 的最後一張。
// ND（負對照 KOPS_VNEG_DELTA）：圖片從 r0 起、文字用列號（不扣 Δ）；SW（負對照 KOPS_VNEG_SWAPHW）：圖片的 h、w 對調
template <bool ND = false, bool SW = false> __device__ __forceinline__ int3 vpos(const kops_vimg *vt, int r) {
    if (!vt) return make_int3(r, r, r);
    const int m = vt[0].r0;
    int i = 0;
    if (m && vt[m].r0 <= r) i = m;
    else
        for (int lo = 1, hi = m - 1; lo <= hi;) {
            const int md = (lo + hi) >> 1;
            if (vt[md].r0 <= r) { i = md; lo = md + 1; }
            else hi = md - 1;
        }
    if (!i) return make_int3(r, r, r);
    int4 g = *(const int4 *)(vt + i); // r0, n, gw, s
    if constexpr (ND) g.w = g.x;
    const int k = r - g.x;
    if (k < g.y) {
        const int y = k / g.z;
        if constexpr (SW) return make_int3(g.w, g.w + k - y * g.z, g.w + y);
        return make_int3(g.w, g.w + y, g.w + k - y * g.z);
    }
    if constexpr (ND) return make_int3(r, r, r);
    const int gh = g.y / g.z, p = g.w + (gh > g.z ? gh : g.z) + (k - g.y);
    return make_int3(p, p, p);
}
// 3D 版的 rope_sh：第 d 對用 (t, h, w) 的哪一個（HF recomposition_frequencies：mrope_section [11, 11, 10]、interleaved）
__device__ __forceinline__ void rope_sh3(float *v, int3 p) {
    const int d = threadIdx.x;
    if (d < RD / 2) {
        float c, s;
        rope_cs(d, d % 3 == 1 ? p.y : d % 3 == 2 && d < 30 ? p.z : p.x, c, s);
        const float a = v[d], b = v[d + RD / 2];
        v[d] = a * c - b * s;
        v[d + RD / 2] = b * c + a * s;
    }
}
// 列 r 的 RoPE：官方（V = 0）照舊用列號；V = 1：照 vt（kops_attn_prep_v）。BK：區塊 key。
// V = 2、3、4 是負對照（kops_set_vis_neg）：2 = 區塊 key 用列號旋轉、3 = 不扣 Δ、4 = 圖片的 h、w 對調
template <int V, bool BK> __device__ __forceinline__ void rope_at(float *v, int r, const kops_vimg *vt) {
    if constexpr (V == 0 || (V == 2 && BK)) rope_sh(v, r);
    else rope_sh3(v, vpos<V == 3, V == 4>(vt, r));
}

// grid：(QH + KVH + IH + 1, nb) × 256；q = NULL（只寫 KV）：(KVH + 1, nb)，block x 對到 k / v 的 head 與 raw k（跳過 q、indexer q 的 head）
// rope 的 cos / sin 表（kops_rope_tab：第 t 列 = 位置 p0 + t 的 rope_cs(d, ·)，d = 0 … 31）。值與 rope_sh 現算的相同（同一個函式）
__device__ __forceinline__ void rope_tb(float *v, const float2 *row) {
    const int d = threadIdx.x;
    if (d < RD / 2) {
        const float2 cs = row[d];
        const float c = cs.x, s = cs.y;
        const float a = v[d], b = v[d + RD / 2];
        v[d] = a * c - b * s;
        v[d + RD / 2] = b * c + a * s;
    }
}
// TB：rope 讀表 rt（只配 V = 0）。1：prefill（kops_rope_tab，配 NQ；kops_attn_prep_nq）；2：decode（kops_rope_dec，第 t 列兩份 32 對：位置、區塊起點）
template <int V = 0, bool NQ = false, int TB = 0>
// NQ（protoC B，prefill）：不做 q head（grid (KVH + IH + 1, nb)：k / v、indexer q、raw k），q 由 k_attn 自己做
__device__ __forceinline__ void attn_prep_body(const int32_t *pos_p, const float *qg, const float *kin, const float *vin, const float *iqk,
                                               kops_w qn, kops_w kn, kops_w iqn, kops_w ikn, const kops_kv &kv, float *q, float *iq, int t,
                                               const kops_vimg *vt = nullptr, const float2 *rt = nullptr, bool ed = false) {
    static_assert(!TB || !V, "表只有一維的 rope");
    constexpr int RS = TB == 2 ? RD : RD / 2; // 表的列距
    gdep_wait_go(ed);
    __shared__ float tmp[32], v[HD];
    const int hh = NQ ? (blockIdx.x < KVH ? QH + (int)blockIdx.x : QH + KVH + (int)blockIdx.x - KVH)
                   : q ? (int)blockIdx.x : blockIdx.x < KVH ? QH + (int)blockIdx.x : QH + KVH + IH, tid = threadIdx.x;
    const int p0 = *pos_p, pos = p0 + t;
    if (hh < QH + KVH) {
        const bool isq = hh < QH;
        const int kh = hh - QH;
        const float x = isq ? qg[(size_t)t * 2 * QH * HD + hh * 2 * HD + tid] : kin[(size_t)t * KVH * HD + kh * HD + tid];
        const float r = rsqrtf(block_sum(x * x, tmp) / HD + KOPS_EPS);
        v[tid] = x * r * ldw(isq ? qn : kn, tid);
        __syncthreads();
        if constexpr (TB) rope_tb(v, rt + (size_t)t * RS);
        else rope_at<V, false>(v, pos, vt);
        __syncthreads();
        if (isq) q[((size_t)t * QH + hh) * HD + tid] = v[tid];
        else {
            kv_k16(kv, pos, kh)[tid] = f2h(v[tid]);
            kv_v16(kv, pos, kh)[tid] = f2h(vin[(size_t)t * KVH * HD + kh * HD + tid]);
        }
        return;
    }
    const float *ik = iqk + (size_t)t * (IH + 1) * ID;
    if (hh < QH + KVH + IH) { // indexer q head
        const int h = hh - QH - KVH;
        const float x = tid < ID ? ik[h * ID + tid] : 0.0f;
        const float r = rsqrtf(block_sum(x * x, tmp) / ID + KOPS_EPS);
        if (tid < ID) v[tid] = x * r * ldw(iqn, tid);
        __syncthreads();
        if constexpr (TB) rope_tb(v, rt + (size_t)t * RS);
        else rope_at<V, false>(v, pos, vt);
        __syncthreads();
        if (tid < ID) iq[(size_t)t * IH * ID + h * ID + tid] = v[tid];
        return;
    }
    // raw k（BF16 捨入）；湊滿 CR 個 token 時算區塊 key（同一批的 raw k 直接從 iqk 算）
    if (tid < ID) kv_rawk(kv, pos)[tid] = __bfloat16_as_ushort(__float2bfloat16_rn(ik[IH * ID + tid]));
    if ((pos + 1) % CR) return;
    const int nb = pos / CR;
    float m = 0;
    if (tid < ID)
        for (int j = 0; j < CR; j++) {
            const int pj = nb * CR + j;
            m += pj >= p0 ? round_bf16(iqk[(size_t)(pj - p0) * (IH + 1) * ID + IH * ID + tid]) : bf2f(kv_rawk(kv, pj)[tid]);
        }
    m = round_bf16(m / CR);
    const float r = rsqrtf(block_sum(tid < ID ? m * m : 0.0f, tmp) / ID + KOPS_EPS);
    if (tid < ID) v[tid] = m * r * ldw(ikn, tid);
    __syncthreads();
    if (TB == 2) rope_tb(v, rt + (size_t)t * RS + RD / 2);
    else if (TB && nb * CR >= p0) rope_tb(v, rt + (size_t)(nb * CR - p0) * (RD / 2));
    else rope_at<V, true>(v, nb * CR, vt);
    __syncthreads();
    if (tid < ID) kv_kblk(kv, nb)[tid] = f2h(v[tid]);
}
template <int TB>
__global__ void __launch_bounds__(256) k_attn_prep(const int32_t *pos_p, const float *qg, const float *kin, const float *vin,
                                                   const float *iqk, kops_w qn, kops_w kn, kops_w iqn, kops_w ikn, kops_kv kv,
                                                   float *q, float *iq, const float2 *rt, bool ed) {
    attn_prep_body<0, false, TB>(pos_p, qg, kin, vin, iqk, qn, kn, iqn, ikn, kv, q, iq, blockIdx.y, nullptr, rt, ed);
}
__global__ void __launch_bounds__(256) k_attn_prep_nq(const int32_t *pos_p, const float *kin, const float *vin, const float *iqk, kops_w kn,
                                                       kops_w iqn, kops_w ikn, kops_kv kv, float *iq, const float2 *rt) {
    attn_prep_body<0, true, 1>(pos_p, nullptr, kin, vin, iqk, kops_w{}, kn, iqn, ikn, kv, nullptr, iq, blockIdx.y, nullptr, rt);
}
__global__ void __launch_bounds__(256) k_rope_tab(const int32_t *pos_p, int n, float2 *rt) {
    gdep_wait();
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n * (RD / 2)) return;
    float c, s;
    rope_cs(i % (RD / 2), *pos_p + i / (RD / 2), c, s);
    rt[i] = make_float2(c, s);
}
// decode 的表的一列（64 對）：前 32 對 = 位置 pos，後 32 對 = pos 所在區塊的起點（區塊 key 用）；同一個 rope_cs
__device__ __forceinline__ void rope_dec_row(int pos, float2 *row) {
    const int i = threadIdx.x;
    float c, s;
    rope_cs(i % (RD / 2), i < RD / 2 ? pos : pos / CR * CR, c, s);
    row[i] = make_float2(c, s);
}
__global__ void __launch_bounds__(RD) k_rope_dec(const int32_t *pos_p, float2 *rt, bool ed) { // grid nb
    gdep_wait_go(ed);
    rope_dec_row(*pos_p + (int)blockIdx.x, rt + (size_t)blockIdx.x * RD);
}
// grid (序列, nmax)：序列 x 的第 y 個 token 寫第 sq[x].row + y 列；vms = false：每個序列 1 個 token（不看 sq[x].n）
__global__ void __launch_bounds__(RD) k_rope_dec_ms(const kops_seq *sq, bool vms, float2 *rt, bool ed) {
    gdep_wait_go(ed);
    const kops_seq *s = sq + blockIdx.x;
    const int t = blockIdx.y;
    if (vms && t >= s->n) return;
    rope_dec_row(*s->pos + t, rt + ((size_t)s->row + t) * RD);
}
// 多序列（每個序列 1 個 token）：grid (QH + KVH + IH + 1, 序列)，KV = sq[y].kv[ai]
template <int TB>
__global__ void __launch_bounds__(256) k_attn_prep_ms(const kops_seq *sq, int ai, const float *qg, const float *kin, const float *vin,
                                                      const float *iqk, kops_w qn, kops_w kn, kops_w iqn, kops_w ikn, float *q, float *iq,
                                                        const float2 *rt, bool ed) {
    gdep_wait();
    const kops_seq *s = sq + blockIdx.y;
    const size_t r = (size_t)s->row;
    attn_prep_body<0, false, TB>(s->pos, q ? qg + r * 2 * QH * HD : nullptr, kin + r * KVH * HD, vin + r * KVH * HD, iqk + r * (IH + 1) * ID, qn, kn, iqn, ikn,
                   s->kv[ai], q ? q + r * QH * HD : nullptr, q ? iq + r * IH * ID : nullptr, 0, nullptr, TB ? rt + r * RD : nullptr, ed);
}
// 驗證的多序列（序列 y 有 sq[y].n 個 token，位置 *sq[y].pos 起）：grid (QH + KVH + IH + 1, 序列, nmax)，z ≥ n 的 block 直接結束
template <int TB>
__global__ void __launch_bounds__(256) k_attn_prep_vms(const kops_seq *sq, int ai, const float *qg, const float *kin, const float *vin,
                                                       const float *iqk, kops_w qn, kops_w kn, kops_w iqn, kops_w ikn, float *q, float *iq,
                                                        const float2 *rt, bool ed) {
    gdep_wait();
    const kops_seq *s = sq + blockIdx.y;
    if ((int)blockIdx.z >= s->n) return;
    const size_t r = (size_t)s->row;
    attn_prep_body<0, false, TB>(s->pos, qg + r * 2 * QH * HD, kin + r * KVH * HD, vin + r * KVH * HD, iqk + r * (IH + 1) * ID, qn, kn, iqn, ikn, s->kv[ai],
                   q + r * QH * HD, iq + r * IH * ID, blockIdx.z, nullptr, TB ? rt + r * RD : nullptr, ed);
}

// vision 版（rope 位置照 vt；kops_attn_prep_v / _ms_v / _vms_v）：同上三個 kernel，另一份實例（官方的不變）
template <int V>
__global__ void __launch_bounds__(256) k_attn_prep_v(const int32_t *pos_p, const kops_vimg *vt, const float *qg, const float *kin, const float *vin,
                                                     const float *iqk, kops_w qn, kops_w kn, kops_w iqn, kops_w ikn, kops_kv kv, float *q, float *iq,
                                                     bool ed) {
    attn_prep_body<V>(pos_p, qg, kin, vin, iqk, qn, kn, iqn, ikn, kv, q, iq, blockIdx.y, vt, nullptr, ed);
}
// 測試：列 0 … n − 1 的 rope 位置 (t, h, w) → out [n][3]
__global__ void k_vpos(const kops_vimg *vt, int n, int32_t *out) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n) return;
    const int3 p = vpos(vt, r);
    out[3 * r] = p.x, out[3 * r + 1] = p.y, out[3 * r + 2] = p.z;
}
__global__ void __launch_bounds__(256) k_attn_prep_ms_v(const kops_seq *sq, int ai, const float *qg, const float *kin, const float *vin,
                                                        const float *iqk, kops_w qn, kops_w kn, kops_w iqn, kops_w ikn, float *q, float *iq,
                                                         bool ed) {
    gdep_wait();
    const kops_seq *s = sq + blockIdx.y;
    const size_t r = (size_t)s->row;
    attn_prep_body<1>(s->pos, q ? qg + r * 2 * QH * HD : nullptr, kin + r * KVH * HD, vin + r * KVH * HD, iqk + r * (IH + 1) * ID, qn, kn, iqn, ikn,
                         s->kv[ai], q ? q + r * QH * HD : nullptr, q ? iq + r * IH * ID : nullptr, 0, s->vt, nullptr, ed);
}
__global__ void __launch_bounds__(256) k_attn_prep_vms_v(const kops_seq *sq, int ai, const float *qg, const float *kin, const float *vin,
                                                         const float *iqk, kops_w qn, kops_w kn, kops_w iqn, kops_w ikn, float *q, float *iq,
                                                         bool ed) {
    gdep_wait();
    const kops_seq *s = sq + blockIdx.y;
    if ((int)blockIdx.z >= s->n) return;
    const size_t r = (size_t)s->row;
    attn_prep_body<1>(s->pos, qg + r * 2 * QH * HD, kin + r * KVH * HD, vin + r * KVH * HD, iqk + r * (IH + 1) * ID, qn, kn, iqn, ikn, s->kv[ai],
                         q + r * QH * HD, iq + r * IH * ID, blockIdx.z, s->vt, nullptr, ed);
}

__device__ __forceinline__ bool is_sparse(int pos) { return pos + 1 > KOPS_DENSE_MAX; }

// ---------------------------------------------------------------- 2. 分數：8 個 lane 一個區塊（每個 lane 16 維），grid-stride
constexpr int SC_BLOCKS = 192;
template <int NB>
__device__ __forceinline__ void qsa_score_body(const int32_t *pos_p, const float *iq, const kops_kv &kv, float *score, int smax, bool ed) {
    gdep_wait_go(ed);
    const int p0 = *pos_p;
    const int g8 = threadIdx.x & 7, grp = (blockIdx.x * blockDim.x + threadIdx.x) >> 3, ngrp = (gridDim.x * blockDim.x) >> 3;
    const float sc = rsqrtf((float)ID);
#pragma unroll 1
    for (int t = 0; t < NB; t++) {
        const int pos = p0 + t;
        if (!is_sparse(pos)) continue;
        const int nv = (pos + 1) / CR;
        float qv[IH][16];
#pragma unroll
        for (int h = 0; h < IH; h++)
#pragma unroll
            for (int j = 0; j < 16; j += 4) {
                const float4 a = *(const float4 *)(iq + (size_t)t * IH * ID + h * ID + g8 * 16 + j);
                qv[h][j] = a.x; qv[h][j + 1] = a.y; qv[h][j + 2] = a.z; qv[h][j + 3] = a.w;
            }
        for (int n0 = 0; n0 < nv; n0 += ngrp) { // 整個 warp 一起走（shuffle 要全部 lane）
            const int n = n0 + grp;
            float k[16];
            if (n < nv) {
                const uint4 *kp = (const uint4 *)(kv_kblk(kv, n) + g8 * 16);
                const uint4 a = kp[0], b = kp[1];
                const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                for (int j = 0; j < 8; j++) {
                    const float2 f = __half22float2(*(const __half2 *)&w[j]);
                    k[2 * j] = f.x; k[2 * j + 1] = f.y;
                }
            } else
#pragma unroll
                for (int j = 0; j < 16; j++) k[j] = 0;
            float s = 0;
#pragma unroll
            for (int h = 0; h < IH; h++) {
                float d = 0;
#pragma unroll
                for (int j = 0; j < 16; j++) d = fmaf(qv[h][j], k[j], d);
                d += __shfl_xor_sync(0xffffffffu, d, 1);
                d += __shfl_xor_sync(0xffffffffu, d, 2);
                d += __shfl_xor_sync(0xffffffffu, d, 4);
                s += fmaxf(d, 0.0f);
            }
            if (g8 == 0 && n < nv) score[(size_t)t * smax + n] = s * sc;
        }
    }
}
template <int NB>
__global__ void __launch_bounds__(256) k_qsa_score(const int32_t *pos_p, const float *iq, kops_kv kv, float *score, int smax,
                                                   bool ed) {
    qsa_score_body<NB>(pos_p, iq, kv, score, smax, ed);
}
// 多序列：grid (nblk, 序列)；每個分數由固定的 8 個 lane 算，與 grid 大小無關（與單一序列逐位元相同）
__global__ void __launch_bounds__(256) k_qsa_score_ms(const kops_seq *sq, int ai, const float *iq, float *score, int smax,
                                                      bool ed) {
    gdep_wait();
    const kops_seq *s = sq + blockIdx.y;
    const size_t r = (size_t)s->row;
    if (!is_sparse(*s->pos)) return;
    qsa_score_body<1>(s->pos, iq + r * IH * ID, s->kv[ai], score + r * smax, smax, ed);
}

// ---------------------------------------------------------------- 3. 前 512 個：一個 token 一個 block（1024 執行緒）
constexpr int TK_T = 1024;
__device__ __forceinline__ uint32_t skey(float f) { // 分數 ≥ 0：位元當 uint 比大小（−0 當 0）
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? 0u : u;
}
__device__ __forceinline__ void qsa_topk_body(const int32_t *pos_p, const float *score, int smax, uint32_t *sel0, int z, bool ed) {
    gdep_wait_go(ed);
    __shared__ sel_smem S;
    const int pos = *pos_p + z, tid = threadIdx.x;
    if (!is_sparse(pos)) return;
    const int nv = (pos + 1) / CR;
    const float *sc = score + (size_t)z * smax;
    uint32_t *sel = sel0 + (size_t)z * SEL;
    if (nv <= SEL) {
        for (int i = tid; i < nv; i += TK_T) sel[i] = i;
        return;
    }
    auto key = [sc](int i) { return skey(sc[i]); };
    int need;
    const uint32_t thr = radix_kth<TK_T>(key, nv, SEL, S, need);
    radix_emit<TK_T>(key, nv, thr, need, S, [sel](uint32_t o, int i) { sel[o] = (uint32_t)i; });
}
__global__ void __launch_bounds__(TK_T) k_qsa_topk(const int32_t *pos_p, const float *score, int smax, uint32_t *sel0, bool ed) {
    qsa_topk_body(pos_p, score, smax, sel0, blockIdx.x, ed);
}
__global__ void __launch_bounds__(TK_T) k_qsa_topk_ms(const kops_seq *sq, const float *score, int smax, uint32_t *sel, bool ed) {
    gdep_wait();
    const kops_seq *s = sq + blockIdx.x;
    const size_t r = (size_t)s->row;
    qsa_topk_body(s->pos, score + r * smax, smax, sel + r * SEL, 0, ed);
}

} // namespace kops

using namespace kops;

extern "C" int kops_attn_prep_rt(kops_stream s, int nb, const int32_t *pos, const float *qg, const float *k, const float *v, const float *iqk,
                                 kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, const kops_kv *kv, float *q, float *iq,
                                 const float *rt) {
    if (nb < 1 || nb > 65535 || (q && (!qg || !iq))) return (int)cudaErrorInvalidValue; // grid.y 的上限；kernel 不依賴 nb（shared 是固定大小、沒有工作區）
    return launch(s, dim3(q ? QH + KVH + IH + 1 : KVH + 1, nb), dim3(256), 0, rt ? k_attn_prep<2> : k_attn_prep<0>, pos, qg, k, v, iqk, q_norm, k_norm,
                  iq_norm, ik_norm, *kv, q, iq, (const float2 *)rt, early(PDLE_ATTN));
}
extern "C" int kops_attn_prep(kops_stream s, int nb, const int32_t *pos, const float *qg, const float *k, const float *v, const float *iqk,
                              kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, const kops_kv *kv, float *q, float *iq) {
    return kops_attn_prep_rt(s, nb, pos, qg, k, v, iqk, q_norm, k_norm, iq_norm, ik_norm, kv, q, iq, nullptr);
}

extern "C" int kops_qsa_select(kops_stream s, int nb, const int32_t *pos, const float *iq, const kops_kv *kv, float *score, int smax,
                               uint32_t *sel) {
    if (smax < kv->cap / CR) return (int)cudaErrorInvalidValue;
#define F(NB)                                                                                                         \
    [&]() {                                                                                                           \
        int e = launch(s, dim3(SC_BLOCKS), dim3(256), 0, k_qsa_score<NB>, pos, iq, *kv, score, smax, early(PDLE_QSA)); \
        if (e) return e;                                                                                              \
        return launch(s, dim3(NB), dim3(TK_T), 0, k_qsa_topk, pos, (const float *)score, smax, sel, early(PDLE_QSA)); \
    }()
    KOPS_NB_SWITCH(nb, F)
#undef F
}

extern "C" int kops_attn_prep_ms_rt(kops_stream s, int ns, const kops_seq *sq, int ai, const float *qg, const float *k, const float *v,
                                    const float *iqk, kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, float *q, float *iq,
                                    const float *rt) {
    if (ns < 1 || ns > 65535 || ai < 0 || ai >= KOPS_NATT || (q && (!qg || !iq))) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(q ? QH + KVH + IH + 1 : KVH + 1, ns), dim3(256), 0, rt ? k_attn_prep_ms<2> : k_attn_prep_ms<0>, sq, ai, qg, k, v, iqk,
                  q_norm, k_norm, iq_norm, ik_norm, q, iq, (const float2 *)rt, early(PDLE_ATTN));
}
extern "C" int kops_attn_prep_ms(kops_stream s, int ns, const kops_seq *sq, int ai, const float *qg, const float *k, const float *v,
                                 const float *iqk, kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, float *q, float *iq) {
    return kops_attn_prep_ms_rt(s, ns, sq, ai, qg, k, v, iqk, q_norm, k_norm, iq_norm, ik_norm, q, iq, nullptr);
}

extern "C" int kops_qsa_select_ms(kops_stream s, int ns, const kops_seq *sq, int ai, int cap_max, const float *iq, float *score, int smax,
                                  uint32_t *sel) {
    if (ns < 1 || ns > 65535 || smax < cap_max / CR || ai < 0 || ai >= KOPS_NATT) return (int)cudaErrorInvalidValue;
    const int nblk = SC_BLOCKS / ns > 8 ? SC_BLOCKS / ns : 8;
    int e = launch(s, dim3(nblk, ns), dim3(256), 0, k_qsa_score_ms, sq, ai, iq, score, smax, early(PDLE_QSA));
    if (e) return e;
    return launch(s, dim3(ns), dim3(TK_T), 0, k_qsa_topk_ms, sq, (const float *)score, smax, sel, early(PDLE_QSA));
}

extern "C" int kops_attn_prep_vms_rt(kops_stream s, int ns, int nmax, const kops_seq *sq, int ai, const float *qg, const float *k, const float *v,
                                     const float *iqk, kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, float *q, float *iq,
                                     const float *rt) {
    if (ns < 1 || ns > 65535 || nmax < 1 || nmax > KOPS_NBMAX || ai < 0 || ai >= KOPS_NATT || !q || !qg || !iq) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(QH + KVH + IH + 1, ns, nmax), dim3(256), 0, rt ? k_attn_prep_vms<2> : k_attn_prep_vms<0>, sq, ai, qg, k, v, iqk,
                  q_norm, k_norm, iq_norm, ik_norm, q, iq, (const float2 *)rt, early(PDLE_ATTN));
}
extern "C" int kops_attn_prep_vms(kops_stream s, int ns, int nmax, const kops_seq *sq, int ai, const float *qg, const float *k, const float *v,
                                  const float *iqk, kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, float *q, float *iq) {
    return kops_attn_prep_vms_rt(s, ns, nmax, sq, ai, qg, k, v, iqk, q_norm, k_norm, iq_norm, ik_norm, q, iq, nullptr);
}
// decode：rope 表（見 kops.h）
extern "C" int kops_rope_dec(kops_stream s, int nb, const int32_t *pos, float *rt) {
    if (nb < 1 || !rt) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(nb), dim3(RD), 0, k_rope_dec, pos, (float2 *)rt, early(PDLE_ATTN));
}
extern "C" int kops_rope_dec_ms(kops_stream s, int ns, int nmax, const kops_seq *sq, float *rt) {
    if (ns < 1 || ns > 65535 || nmax < 0 || nmax > KOPS_NBMAX || !rt) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(ns, nmax ? nmax : 1), dim3(RD), 0, k_rope_dec_ms, sq, nmax > 0, (float2 *)rt, early(PDLE_ATTN));
}

static int vis_neg; // kops_set_vis_neg（測試）
extern "C" int kops_attn_prep_v(kops_stream s, int nb, const int32_t *pos, const kops_vimg *vt, const float *qg, const float *k, const float *v,
                                const float *iqk, kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, const kops_kv *kv, float *q, float *iq) {
    if (nb < 1 || nb > 65535 || (q && (!qg || !iq))) return (int)cudaErrorInvalidValue;
    const dim3 g(q ? QH + KVH + IH + 1 : KVH + 1, nb);
    const bool ed = early(PDLE_ATTN);
    switch (vis_neg) {
    case KOPS_VNEG_ROPE1D: return launch(s, g, dim3(256), 0, k_attn_prep<0>, pos, qg, k, v, iqk, q_norm, k_norm, iq_norm, ik_norm, *kv, q, iq,
                                         (const float2 *)nullptr, early(PDLE_ATTN));
    case KOPS_VNEG_BLK: return launch(s, g, dim3(256), 0, k_attn_prep_v<2>, pos, vt, qg, k, v, iqk, q_norm, k_norm, iq_norm, ik_norm, *kv, q, iq, ed);
    case KOPS_VNEG_DELTA: return launch(s, g, dim3(256), 0, k_attn_prep_v<3>, pos, vt, qg, k, v, iqk, q_norm, k_norm, iq_norm, ik_norm, *kv, q, iq, ed);
    case KOPS_VNEG_SWAPHW: return launch(s, g, dim3(256), 0, k_attn_prep_v<4>, pos, vt, qg, k, v, iqk, q_norm, k_norm, iq_norm, ik_norm, *kv, q, iq, ed);
    default: return launch(s, g, dim3(256), 0, k_attn_prep_v<1>, pos, vt, qg, k, v, iqk, q_norm, k_norm, iq_norm, ik_norm, *kv, q, iq, ed);
    }
}
extern "C" void kops_set_vis_neg(int mode) { vis_neg = mode; }
extern "C" int kops_vpos(kops_stream s, const kops_vimg *vt, int n, int32_t *out) {
    if (n < 1) return (int)cudaErrorInvalidValue;
    k_vpos<<<(n + 255) / 256, 256, 0, (cudaStream_t)s>>>(vt, n, out);
    return (int)cudaGetLastError();
}

extern "C" int kops_attn_prep_ms_v(kops_stream s, int ns, const kops_seq *sq, int ai, const float *qg, const float *k, const float *v,
                                   const float *iqk, kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, float *q, float *iq) {
    if (ns < 1 || ns > 65535 || ai < 0 || ai >= KOPS_NATT || (q && (!qg || !iq))) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(q ? QH + KVH + IH + 1 : KVH + 1, ns), dim3(256), 0, k_attn_prep_ms_v, sq, ai, qg, k, v, iqk, q_norm, k_norm, iq_norm,
                  ik_norm, q, iq, early(PDLE_ATTN));
}

extern "C" int kops_attn_prep_vms_v(kops_stream s, int ns, int nmax, const kops_seq *sq, int ai, const float *qg, const float *k, const float *v,
                                    const float *iqk, kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, float *q, float *iq) {
    if (ns < 1 || ns > 65535 || nmax < 1 || nmax > KOPS_NBMAX || ai < 0 || ai >= KOPS_NATT || !q || !qg || !iq) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(QH + KVH + IH + 1, ns, nmax), dim3(256), 0, k_attn_prep_vms_v, sq, ai, qg, k, v, iqk, q_norm, k_norm, iq_norm, ik_norm, q,
                  iq, early(PDLE_ATTN));
}


// prefill：rope 的 cos / sin 表 rt [n][32]（第 t 列 = 位置 *pos + t），各層共用；kops_attn_prep_nq / kpf_q8_qsa_fq 讀它（值與現算的相同）
extern "C" int kops_rope_tab(kops_stream s, int n, const int32_t *pos, float *rt) {
    if (n < 1 || !rt) return (int)cudaErrorInvalidValue;
    return launch(s, dim3((n * (RD / 2) + 255) / 256), dim3(256), 0, k_rope_tab, pos, n, (float2 *)rt);
}
// protoC B：同 kops_attn_prep，但不做 q（k_attn 的 FQ 版自己做），其餘（k / v、raw k、區塊 key、iq）逐位元相同。
// rope 讀 kops_rope_tab 的表 rt（同一個 *pos 起算；區塊 key 的位置在 *pos 之前時照舊現算；值與現算的相同）
extern "C" int kops_attn_prep_nq(kops_stream s, int nb, const int32_t *pos, const float *k, const float *v, const float *iqk, kops_w k_norm,
                                  kops_w iq_norm, kops_w ik_norm, const kops_kv *kv, float *iq, const float *rt) {
    if (nb < 1 || nb > 65535 || !iq || !rt) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(KVH + IH + 1, nb), dim3(256), 0, k_attn_prep_nq, pos, k, v, iqk, k_norm, iq_norm, ik_norm, *kv, iq, (const float2 *)rt);
}
