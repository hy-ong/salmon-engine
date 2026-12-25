// kpf：多序列 prefill 一次 launch 做所有序列（kpf_ms.h）：表、PLE 查表、rope 表、attention 的 prep。PLE 投影在 q4.cu、QSA 在 qsa4.cu。
// 查表與 prep 的本體同 kops/ple.cu 的 ple_gather_body<true>、kops/attn.cu 的 attn_prep_body<0, true, true>（那兩個只在各自的 .cu 裡）：
// 算式、加總順序照抄，只把「位置、列、KV」改成從表查。改那邊的算式時這裡要一起改（tests/kpf/q8_test.cu 的 ms 組逐位元比對）
#include "kpf_ms.h"
#include "../kops/common.cuh"
#include "../kops/kv.cuh"
#include <string.h>

namespace kms {
using namespace kops;
constexpr int KVH = KOPS_KVH, HD = KOPS_HDIM, RD = KOPS_ROPE, IH = KOPS_IH, ID = KOPS_ID, CR = KOPS_CR;

// grid：T × 16 個 warp（同 k_ple_gather_raw）
__global__ void __launch_bounds__(KOPS_PLE_HEADS * 32) k_gather(kops_ple_tab t, size_t rowb, const kpf_mseq *sq, const int32_t *rs, float *dst) {
    const int r0 = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const kpf_mseq *s = sq + rs[r0];
    const int p = s->p0 + (r0 - s->r0) + 2;
    const int32_t *hist = s->hist;
    const int64_t eos = t.eos, t0 = hist[p], t1 = hist[p - 1], t2 = hist[p - 2];
    const int64_t s1 = t1 != eos ? t1 : eos, s2 = (t1 != eos && t2 != eos) ? t2 : eos;
    uint64_t mixed = (uint64_t)t0 * (uint64_t)t.mult[0] ^ (uint64_t)s1 * (uint64_t)t.mult[1];
    if (h >= 8) mixed ^= (uint64_t)s2 * (uint64_t)t.mult[2];
    uint64_t row = mixed % (uint64_t)t.size[h] + (uint64_t)t.off[h];
    if (row >= t.nrows) row = 0;
    const uint8_t *r = t.tab + row * rowb;
    float v[4];
    if (t.fmt == KOPS_BF16) {
        const uint2 b = *(const uint2 *)(r + lane * 8);
        v[0] = bf_lo(b.x); v[1] = bf_hi(b.x); v[2] = bf_lo(b.y); v[3] = bf_hi(b.y);
    } else {
        const uint8_t *b = r + (lane >> 3) * 34;
        const float d = __half2float(__ushort_as_half((uint16_t)(b[0] | (b[1] << 8))));
#pragma unroll
        for (int j = 0; j < 4; j++) v[j] = __fmul_rn(d, (float)(int8_t)b[2 + (lane & 7) * 4 + j]);
    }
    *(float4 *)(dst + (size_t)r0 * KOPS_D + h * KOPS_PLE_DIM + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

__global__ void __launch_bounds__(256) k_rope(int T, const kpf_mseq *sq, const int32_t *rs, float2 *rt) {
    const int i = blockIdx.x * 256 + threadIdx.x, r = i / (RD / 2);
    if (r >= T) return;
    const kpf_mseq *s = sq + rs[r];
    float c, sn;
    rope_cs(i % (RD / 2), s->p0 + (r - s->r0), c, sn);
    rt[i] = make_float2(c, sn);
}

__device__ __forceinline__ void rope_apply(float *v, float c, float s) { // 第 d = threadIdx.x 對
    const int d = threadIdx.x;
    const float a = v[d], b = v[d + RD / 2];
    v[d] = a * c - b * s;
    v[d + RD / 2] = b * c + a * s;
}
__device__ __forceinline__ void rope_tb(float *v, const float2 *row) {
    if (threadIdx.x < RD / 2) {
        const float2 cs = row[threadIdx.x];
        rope_apply(v, cs.x, cs.y);
    }
}
// grid (KVH + IH + 1, T) × 256：k / v 的 head、indexer q 的 head、raw k ＋區塊 key
__global__ void __launch_bounds__(256) k_prep(const kpf_mseq *sq, const int32_t *rs, int ai, const float *kin, const float *vin, const float *iqk,
                                              kops_w kn, kops_w iqn, kops_w ikn, float *iq, const float2 *rt) {
    __shared__ float tmp[32], v[HD];
    const int hh = blockIdx.x, r0 = blockIdx.y, tid = threadIdx.x;
    const kpf_mseq *s = sq + rs[r0];
    const int p0 = s->p0, pos = p0 + (r0 - s->r0);
    kops_kv kv = s->kv;
    kv.lofs += ai * KOPS_KV_LBYTES;
    if (hh < KVH) {
        const size_t o = (size_t)r0 * KVH * HD + hh * HD + tid;
        const float x = kin[o];
        const float r = rsqrtf(block_sum(x * x, tmp) / HD + KOPS_EPS);
        v[tid] = x * r * ldw(kn, tid);
        __syncthreads();
        rope_tb(v, rt + (size_t)r0 * (RD / 2));
        __syncthreads();
        kv_k16(kv, pos, hh)[tid] = f2h(v[tid]);
        kv_v16(kv, pos, hh)[tid] = f2h(vin[o]);
        return;
    }
    const float *ik = iqk + (size_t)r0 * (IH + 1) * ID;
    if (hh < KVH + IH) {
        const int h = hh - KVH;
        const float x = tid < ID ? ik[h * ID + tid] : 0.0f;
        const float r = rsqrtf(block_sum(x * x, tmp) / ID + KOPS_EPS);
        if (tid < ID) v[tid] = x * r * ldw(iqn, tid);
        __syncthreads();
        rope_tb(v, rt + (size_t)r0 * (RD / 2));
        __syncthreads();
        if (tid < ID) iq[(size_t)r0 * IH * ID + h * ID + tid] = v[tid];
        return;
    }
    // raw k（BF16 捨入）；湊滿 CR 個 token 時算區塊 key（同一段的 raw k 直接從 iqk 算，之前的從 cache 讀）
    if (tid < ID) kv_rawk(kv, pos)[tid] = __bfloat16_as_ushort(__float2bfloat16_rn(ik[IH * ID + tid]));
    if ((pos + 1) % CR) return;
    const int nb = pos / CR;
    float m = 0;
    if (tid < ID)
        for (int j = 0; j < CR; j++) {
            const int pj = nb * CR + j;
            m += pj >= p0 ? round_bf16(iqk[(size_t)(s->r0 + pj - p0) * (IH + 1) * ID + IH * ID + tid]) : bf2f(kv_rawk(kv, pj)[tid]);
        }
    m = round_bf16(m / CR);
    const float r = rsqrtf(block_sum(tid < ID ? m * m : 0.0f, tmp) / ID + KOPS_EPS);
    if (tid < ID) v[tid] = m * r * ldw(ikn, tid);
    __syncthreads();
    if (nb * CR >= p0) rope_tb(v, rt + (size_t)(s->r0 + nb * CR - p0) * (RD / 2));
    else if (tid < RD / 2) {
        float c, sn;
        rope_cs(tid, nb * CR, c, sn);
        rope_apply(v, c, sn);
    }
    __syncthreads();
    if (tid < ID) kv_kblk(kv, nb)[tid] = f2h(v[tid]);
}

static size_t al16(size_t n) { return (n + 15) & ~(size_t)15; }
static size_t cap_g(int tmax) { return (size_t)tmax / 8 + KPF_MS_NQ; }
static size_t cap_t(int tmax) { return (size_t)tmax / 64 + KPF_MS_NQ; }
constexpr size_t CAP_ST = (size_t)KPF_MS_NQ * (KPF_MS_MID + 1);
} // namespace kms

using namespace kms;

extern "C" size_t kpf_ms_bytes(int tmax) {
    return al16(KPF_MS_NQ * sizeof(kpf_mseq)) + al16((size_t)tmax * 4) + al16(cap_g(tmax) * sizeof(kpf_msgrp)) + al16(cap_t(tmax) * sizeof(kpf_mstile)) +
           al16(CAP_ST * sizeof(kpf_msst));
}
extern "C" int kpf_ms_build(kpf_stream s, int nq, const kpf_mseq *q, int tmax, void *host, void *dev, kpf_ms *m) {
    if (nq < 1 || nq > KPF_MS_NQ || !q || !host || !dev || !m || (((uintptr_t)host | (uintptr_t)dev) & 15)) return KPF_EARG;
    memset(m, 0, sizeof *m);
    size_t off = 0;
    auto place = [&](size_t bytes) { const size_t o = off; off += al16(bytes); return o; };
    const size_t osq = place(KPF_MS_NQ * sizeof(kpf_mseq)), ors = place((size_t)tmax * 4), og = place(cap_g(tmax) * sizeof(kpf_msgrp)),
                 ot = place(cap_t(tmax) * sizeof(kpf_mstile)), ost = place(CAP_ST * sizeof(kpf_msst));
    char *H = (char *)host, *D = (char *)dev;
    int32_t *rs = (int32_t *)(H + ors);
    kpf_msgrp *g = (kpf_msgrp *)(H + og);
    kpf_mstile *t = (kpf_mstile *)(H + ot);
    kpf_msst *st = (kpf_msst *)(H + ost);
    int T = 0;
    for (int i = 0; i < nq; i++) {
        if (q[i].n < 1 || q[i].r0 != T || q[i].p0 < 0 || T + q[i].n > tmax || q[i].p0 + q[i].n > q[i].kv.cap || q[i].nmid < 0 || q[i].nmid > KPF_MS_MID)
            return KPF_EARG;
        for (int k = 0; k < q[i].nmid; k++) {
            if (q[i].mid[k] < 9 || q[i].mid[k] >= q[i].n || !q[i].mst[k]) return KPF_EARG;
            st[m->nst++] = kpf_msst{i, q[i].mid[k], q[i].mst[k]};
        }
        st[m->nst++] = kpf_msst{i, q[i].n, q[i].plest};
        for (int r = 0; r < q[i].n; r++) rs[T + r] = i;
        T += q[i].n;
        const int nb = (q[i].p0 + q[i].n + KOPS_CR - 1) / KOPS_CR;
        if (nb > m->nblk) m->nblk = nb;
        // 分數：只有稀疏的 token（位置 + 1 > KOPS_DENSE_MAX）
        for (int ta = q[i].p0 + 1 > KOPS_DENSE_MAX ? 0 : KOPS_DENSE_MAX - q[i].p0; ta < q[i].n; ta += 64) {
            const int nr = q[i].n - ta < 64 ? q[i].n - ta : 64, nv = (q[i].p0 + ta + nr) / KOPS_CR;
            t[m->nt] = kpf_mstile{i, ta, nr, (nv + 63) / 64, m->nt ? t[m->nt - 1].cum + t[m->nt - 1].nb : 0};
            m->nt++;
            if (nv > m->nvmax) m->nvmax = nv;
        }
    }
    // attention 的組：依結束位置由大到小的序列、序列內由後往前（block 依大到小派；同一個序列的組相鄰，選到的 KV 重疊）
    int ord[KPF_MS_NQ];
    for (int i = 0; i < nq; i++) {
        int j = i;
        for (; j > 0 && q[ord[j - 1]].p0 + q[ord[j - 1]].n < q[i].p0 + q[i].n; j--) ord[j] = ord[j - 1];
        ord[j] = i;
    }
    for (int k = 0; k < nq; k++)
        for (int t0 = (q[ord[k]].n - 1) / 8 * 8; t0 >= 0; t0 -= 8) g[m->ng++] = kpf_msgrp{ord[k], t0};
    memcpy(H + osq, q, (size_t)nq * sizeof *q);
    m->nq = nq, m->T = T;
    m->sq = (const kpf_mseq *)(D + osq), m->rs = (const int32_t *)(D + ors), m->g = (const kpf_msgrp *)(D + og), m->t = (const kpf_mstile *)(D + ot);
    m->ht = t, m->st = (const kpf_msst *)(D + ost);
    return (int)cudaMemcpyAsync(D, H, off, cudaMemcpyHostToDevice, (cudaStream_t)s);
}

extern "C" int kpf_ms_gather(kpf_stream s, const kpf_ms *m, const kops_ple_tab *t, float *dst) {
    const size_t rowb = kops_ple_rowb(t->fmt, t->dim);
    if (!rowb || t->dim != KOPS_PLE_DIM) return KPF_EARG;
    if (t->fmt == KOPS_BF16 && ((uintptr_t)t->tab & 15)) return KPF_EALIGN;
    k_gather<<<m->T, KOPS_PLE_HEADS * 32, 0, (cudaStream_t)s>>>(*t, rowb, m->sq, m->rs, dst);
    return (int)cudaGetLastError();
}
extern "C" int kpf_ms_rope(kpf_stream s, const kpf_ms *m, float *rt) {
    k_rope<<<(m->T * (RD / 2) + 255) / 256, 256, 0, (cudaStream_t)s>>>(m->T, m->sq, m->rs, (float2 *)rt);
    return (int)cudaGetLastError();
}
extern "C" int kpf_ms_prep(kpf_stream s, const kpf_ms *m, int ai, const float *k, const float *v, const float *iqk, kops_w k_norm, kops_w iq_norm,
                           kops_w ik_norm, float *iq, const float *rt) {
    if (ai < 0 || ai >= KOPS_NATT || !iq || !rt) return KPF_EARG;
    k_prep<<<dim3(KVH + IH + 1, m->T), 256, 0, (cudaStream_t)s>>>(m->sq, m->rs, ai, k, v, iqk, k_norm, iq_norm, ik_norm, iq, (const float2 *)rt);
    return (int)cudaGetLastError();
}
