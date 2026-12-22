// kops：MoE router 的選取（一個 warp 一個 token），decode（router.cu 的 k_router_select）與 prefill（kpf/q4.cu 的 k_router_sel）共用，
// 兩邊逐位元相同。
#pragma once
#include "common.cuh"

namespace kops {

// 浮點 → 可依無號整數比大小的鍵（NaN 當 −∞、−0 當 +0：與 float 比較的大小與相等一致）
__device__ __forceinline__ uint32_t okey(float f) {
    f = f == f ? f : -INFINITY;
    const uint32_t u = __float_as_uint(f == 0.0f ? 0.0f : f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float okey_f(uint32_t k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }

// lg [E + 1]（前 E 個是 expert、第 E 個是 shared_expert_gate）的前 TOPK 名（同值取編號小的）：lane k < TOPK 的 id = 第 k 名的編號、
// w = softmax(前 TOPK 名 logit) 的第 k 個（依名次順序加總）；lane TOPK 的 w = sigmoid(shared gate)。整個 warp 都要呼叫。
// lane 持有編號 j·32 + lane（j < E / 32，合併讀取）；每輪用 redux 取最大的鍵、再取同鍵中最小的編號，只有被選走的那個 lane 重算自己的最大值
template <int E, int TOPK> __device__ __forceinline__ void router_select_warp(const float *lg, int lane, uint32_t &id, float &w) {
    constexpr int PER = E / 32;
    const float gl = lane == TOPK ? lg[E] : 0.0f;
    uint32_t v[PER];
#pragma unroll
    for (int j = 0; j < PER; j++) v[j] = okey(lg[j * 32 + lane]);
    uint32_t b = v[0];
    int bj = 0;
#pragma unroll
    for (int j = 1; j < PER; j++)
        if (v[j] > b) { b = v[j]; bj = j; }
    float pk = 0;
    id = 0;
    const uint32_t ninf = okey(-INFINITY);
    for (int k = 0; k < TOPK; k++) {
        const uint32_t m = __reduce_max_sync(0xffffffffu, b);
        const uint32_t i = __reduce_min_sync(0xffffffffu, b == m ? (uint32_t)(bj * 32 + lane) : 0xffffffffu);
        if (lane == k) { pk = okey_f(m); id = i; }
        if (lane == (int)(i & 31)) { // 選走的設成 −∞，重算這個 lane 的最大值
            const int jj = (int)(i >> 5);
#pragma unroll
            for (int q = 0; q < PER; q++)
                if (q == jj) v[q] = ninf;
            b = v[0];
            bj = 0;
#pragma unroll
            for (int j = 1; j < PER; j++)
                if (v[j] > b) { b = v[j]; bj = j; }
        }
    }
    const float mx = __shfl_sync(0xffffffffu, pk, 0), ex = __expf(pk - mx);
    float sm = 0;
    for (int k = 0; k < TOPK; k++) sm += __shfl_sync(0xffffffffu, ex, k); // 依名次順序加總
    w = lane < TOPK ? ex / sm : lane == TOPK ? sigm(gl) : 0.0f;
}

} // namespace kops
