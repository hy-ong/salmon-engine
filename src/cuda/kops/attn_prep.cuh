// kops：attention 的 prep 本體（q / k RMSNorm + RoPE、k / v 寫進 cache、indexer q、raw k 與區塊 key）與 rope。
// attn.cu（decode、單一序列的 prefill）與 kpf/pfms.cu（多序列 prefill）共用
#pragma once
#include "common.cuh"
#include "kv.cuh"

namespace kops {

constexpr int QH = KOPS_QH, KVH = KOPS_KVH, HD = KOPS_HDIM, IH = KOPS_IH, ID = KOPS_ID, CR = KOPS_CR;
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

} // namespace kops
