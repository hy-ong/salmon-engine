// kops：block 內的 radix select（前 k 大；QSA 的區塊選取與 lm_head 的 top-k 共用）
// key(i) 回傳可直接比大小的 uint32（分數 ≥ 0 時就是 float 的位元；一般 float 用 fkey）。
// 三輪直方圖（11 + 11 + 10 位元）找到第 k 大的值 thr；輸出 = 所有 > thr 的，加上依位置前 need 個等於 thr 的，依位置排序。
#pragma once
#include "common.cuh"

namespace kops {

// 一般 float → 可比大小的 uint（負數反轉）
__device__ __forceinline__ uint32_t fkey(float f) {
    const uint32_t u = __float_as_uint(f);
    if (f != f) return 0u; // NaN 排最後
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float fkey_inv(uint32_t k) { return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k); }

// block 的 exclusive prefix sum（NT 執行緒，NT ≤ 1024）；tot 回傳總和。wsum 至少 33 個
template <int NT>
__device__ __forceinline__ uint32_t block_exscan(uint32_t v, uint32_t *wsum, uint32_t &tot) {
    constexpr int NW = NT / 32;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    uint32_t x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    __syncthreads();
    if (lane == 31) wsum[w] = x;
    __syncthreads();
    if (w == 0) {
        const uint32_t a = lane < NW ? wsum[lane] : 0u;
        uint32_t b = a;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const uint32_t y = __shfl_up_sync(0xffffffffu, b, o);
            if (lane >= o) b += y;
        }
        if (lane < NW) wsum[lane] = b - a;
        if (lane == 31) wsum[32] = b;
    }
    __syncthreads();
    tot = wsum[32];
    const uint32_t r = wsum[w] + x - v;
    __syncthreads();
    return r;
}

struct sel_smem {
    uint32_t hist[2048], wsum[33], sh[2];
};

// 第 k 大（1 ≤ k ≤ n）的 key；need = 要取幾個等於 thr 的
template <int NT, class KF>
__device__ uint32_t radix_kth(KF key, int n, int k, sel_smem &S, int &need_out) {
    constexpr int BPT = 2048 / NT; // 第一、二輪每個執行緒管幾格
    const int tid = threadIdx.x;
    uint32_t prefix = 0, pmask = 0;
    int need = k;
#pragma unroll 1
    for (int p = 0; p < 3; p++) {
        const int shf = p == 0 ? 21 : p == 1 ? 10 : 0, nbin = p == 2 ? 1024 : 2048;
        for (int i = tid; i < 2048; i += NT) S.hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += NT) {
            const uint32_t u = key(i);
            if ((u & pmask) == prefix) atomicAdd(&S.hist[(u >> shf) & (nbin - 1)], 1u);
        }
        __syncthreads();
        // 由高往低：執行緒 tid 管第 nbin−1−BPT·tid 起往下 BPT 格
        uint32_t c[BPT], sum = 0;
#pragma unroll
        for (int j = 0; j < BPT; j++) {
            const int b = nbin - 1 - BPT * tid - j;
            c[j] = b >= 0 ? S.hist[b] : 0u;
            sum += c[j];
        }
        uint32_t tot;
        uint32_t above = block_exscan<NT>(sum, S.wsum, tot);
#pragma unroll
        for (int j = 0; j < BPT; j++) {
            const int b = nbin - 1 - BPT * tid - j;
            if (b >= 0 && (int)above < need && (int)(above + c[j]) >= need) { S.sh[0] = (uint32_t)b; S.sh[1] = above; }
            above += c[j];
        }
        __syncthreads();
        prefix |= S.sh[0] << shf;
        pmask |= (uint32_t)(nbin - 1) << shf;
        need -= (int)S.sh[1];
        __syncthreads();
    }
    need_out = need;
    return prefix;
}

// 依位置輸出選中的：out(第幾個, 位置 i)。每個執行緒負責連續的一段位置
template <int NT, class KF, class OF>
__device__ void radix_emit(KF key, int n, uint32_t thr, int need, sel_smem &S, OF out) {
    const int tid = threadIdx.x, per = (n + NT - 1) / NT, i0 = tid * per, i1 = min(n, i0 + per);
    uint32_t ngt = 0, neq = 0;
    for (int i = i0; i < i1; i++) {
        const uint32_t u = key(i);
        ngt += u > thr;
        neq += u == thr;
    }
    uint32_t tot;
    const uint32_t eb = block_exscan<NT>(neq, S.wsum, tot);
    const uint32_t take = eb >= (uint32_t)need ? 0u : min(neq, (uint32_t)need - eb);
    uint32_t o = block_exscan<NT>(ngt + take, S.wsum, tot);
    uint32_t ne = 0;
    for (int i = i0; i < i1; i++) {
        const uint32_t u = key(i);
        bool pick = u > thr;
        if (u == thr) pick = ne++ < take;
        if (pick) out(o++, i);
    }
}

} // namespace kops
