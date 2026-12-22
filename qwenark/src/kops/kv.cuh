// kops：分頁 KV cache 的位址（排列見 kops.h 的 kops_kv）。attention 的 decode（attn.cu、attn_tc.cu）與 prefill 共用
#pragma once
#include "common.cuh"

namespace kops {

constexpr int KV_P = KOPS_KV_PAGE, KV_HD = KOPS_HDIM, KV_NH = KOPS_KVH;

// 位置 pos 所在那一頁、這一層的開頭
__device__ __forceinline__ uint8_t *kv_lpage(const kops_kv &kv, int pos) { return (uint8_t *)(uintptr_t)kv.pt[pos / KV_P] + kv.lofs; }
// 位置 pos、head h 的 K / V（FP16 [HD]）
__device__ __forceinline__ uint16_t *kv_k16(const kops_kv &kv, int pos, int h) { return (uint16_t *)(kv_lpage(kv, pos) + KOPS_KV_K16) + ((pos % KV_P) * KV_NH + h) * KV_HD; }
__device__ __forceinline__ uint16_t *kv_v16(const kops_kv &kv, int pos, int h) { return (uint16_t *)(kv_lpage(kv, pos) + KOPS_KV_V16) + ((pos % KV_P) * KV_NH + h) * KV_HD; }
// indexer 的 raw k（BF16 [ID]）、區塊 n（位置 4n … 4n + 3）的區塊 key（FP16 [ID]）
__device__ __forceinline__ uint16_t *kv_rawk(const kops_kv &kv, int pos) { return (uint16_t *)(kv_lpage(kv, pos) + KOPS_KV_RK) + (pos % KV_P) * KOPS_ID; }
__device__ __forceinline__ uint16_t *kv_kblk(const kops_kv &kv, int n) {
    return (uint16_t *)(kv_lpage(kv, n * KOPS_CR) + KOPS_KV_KB) + (n % (KV_P / KOPS_CR)) * KOPS_ID;
}

} // namespace kops
