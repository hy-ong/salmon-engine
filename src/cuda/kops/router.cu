// kops：MoE router（F32 或 BF16 權重；同 v1.8.0 kernels/moe_gg.metal 的 moe_router_bf + gg_select）
#include "router.cuh"

namespace kops {
constexpr int E = KOPS_E, TOPK = KOPS_TOPK, GU = KOPS_NBMAX * KOPS_TOPK;

// block b 的 warp w 選第 8b + w 個 token 的前 TOPK（router_select_warp，同值取編號小的）、softmax、shared gate；之後去重
// （ms 不是 NULL 時只有一個 block、nb ≤ KOPS_NBMAX）。w10 / sg 不是 NULL 時另寫 wts 的前 TOPK 個與 shared gate（給 routed / shared expert）
__global__ void __launch_bounds__(256) k_router_select(int nb, const float *logits, int32_t *ids_o, float *wts, float *w10, float *sg,
                                                       kops_moe_sel *ms, bool ed) {
    gdep_wait_go(ed);
    __shared__ uint32_t ids[GU], first[E], lead[GU], mask[GU];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5, t = blockIdx.x * 8 + w;
    if (t < nb) {
        uint32_t id;
        float wv;
        router_select_warp<E, TOPK>(logits + (size_t)t * (E + 1), lane, id, wv);
        if (lane < TOPK) {
            ids[w * TOPK + lane] = id;
            wts[t * (TOPK + 1) + lane] = wv;
            if (w10) w10[t * TOPK + lane] = wv;
            ids_o[t * TOPK + lane] = (int32_t)id;
        }
        if (lane == TOPK) {
            wts[t * (TOPK + 1) + TOPK] = wv;
            if (sg) sg[t] = wv;
        }
    }
    if (!ms) return;
    // 去重（依第一次出現的順序：token 0 的第 0…TOPK − 1 名、token 1 新出現的…）
    const int UM = nb * TOPK;
    for (int i = tid; i < E; i += blockDim.x) first[i] = 0xffffffffu;
    if (tid < GU) mask[tid] = 0;
    __syncthreads();
    if (tid < UM) atomicMin(&first[ids[tid]], (uint32_t)tid);
    __syncthreads();
    uint32_t f = 0;
    if (tid < UM) {
        f = first[ids[tid]];
        lead[tid] = f == (uint32_t)tid;
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t c = 0;
        for (int i = 0; i < UM; i++)
            if (lead[i]) lead[i] = ++c; // u + 1
        ms->U = c;
    }
    __syncthreads();
    if (tid < UM) {
        const uint32_t u = lead[f] - 1, t = tid / TOPK;
        atomicOr(&mask[u], 1u << t);
        ms->slot[u][t] = (uint8_t)(tid % TOPK);
        if (f == (uint32_t)tid) ms->ue[u] = ids[tid];
    }
    __syncthreads();
    if (tid < GU) ms->mask[tid] = mask[tid];
}
__global__ void k_moe_combine(int nb, const float *Pe, const float *Psh, const float *wts, float *out, bool ed) {
    gdep_wait_go(ed);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb * KOPS_D) return;
    const int t = i / KOPS_D, j = i % KOPS_D;
    const float *w = wts + t * (TOPK + 1);
    float o = 0;
#pragma unroll
    for (int k = 0; k < TOPK; k++) o = fmaf(w[k], Pe[((size_t)t * TOPK + k) * KOPS_D + j], o);
    out[i] = fmaf(w[TOPK], Psh[(size_t)t * KOPS_D + j], o);
}
} // namespace kops

using namespace kops;

extern "C" int kops_moe_combine(kops_stream s, int nb, const float *Pe, const float *Psh, const float *wts, float *out) {
    return launch(s, dim3((nb * KOPS_D + 255) / 256), dim3(256), 0, k_moe_combine, nb, Pe, Psh, wts, out, early(PDLE_SMALL));
}

extern "C" int kops_router(kops_stream s, int nb, kops_w Wr, kops_w Wsg, const float *x, float *logits, int32_t *ids, float *wts,
                           float *w10, float *sg, kops_moe_sel *sel) {
    if (nb < 1 || (sel && nb > KOPS_NBMAX) || Wr.dt != Wsg.dt || (Wr.dt != KOPS_F32 && Wr.dt != KOPS_BF16)) return (int)cudaErrorInvalidValue;
    const kops_mv m[2] = {{(const uint16_t *)Wr.p, E, logits, E + 1}, {(const uint16_t *)Wsg.p, 1, logits + E, E + 1}};
    int e = mv_launch(s, nb, 2, m, KOPS_D, x, KOPS_D, Wr.dt == KOPS_F32);
    if (e) return e;
    return launch(s, dim3((nb + 7) / 8), dim3(256), 0, k_router_select, nb, (const float *)logits, ids, wts, w10, sg, sel, early(PDLE_ROUTER));
}
