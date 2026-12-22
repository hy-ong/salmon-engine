// qwenark kvis：vision encoder kernel 的共用小工具（cp.async、ldmatrix、BF16 mma、hi / lo 拆分）。自足，只依賴 CUDA 標頭。
//
// 數值定義的基礎：FP32 的值 a 拆成兩個 BF16：hi = bf16_rn(a)、lo = bf16_rn(a − hi)。|a − hi| ≤ 2⁻⁹|a|、|a − hi − lo| ≤ 2⁻¹⁸|a|
// （a − hi 在 FP32 是精確的：hi 是 a 的前 8 位有效位元）。BF16 權重 w 本身精確，所以 a·w ≈ hi·w + lo·w，相對誤差 ≤ 2⁻¹⁸。
// 兩個 activation 相乘（attention 的 q·k、p·v）：a·b ≈ ah·bh + ah·bl + al·bh（漏掉 al·bl 與兩邊的殘差，相對 ≤ ~2⁻¹⁶·3）。
#pragma once
#include <cuda_bf16.h>
#include <stdint.h>

namespace kv {

__device__ __forceinline__ uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }

// 16 位元組 cp.async；src_bytes = 0 時整格補 0（src 仍須是合法位址）
__device__ __forceinline__ void cp16(void *dst, const void *src, int src_bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t &r0, uint32_t &r1, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2_t(uint32_t &r0, uint32_t &r1, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}

// D = A·B + D：m16n8k16（A 4 個 b32、B 2 個）與 m16n8k8（A 2 個、B 1 個），BF16 × BF16、FP32 累加
__device__ __forceinline__ void mma16(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8(float *c, uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(b0));
}

// 兩個 FP32 → hi / lo 各一個 bf16x2（低 16 位元 = 第一個）。hi 用 RN；a − hi 在 FP32 精確（位元運算取 hi 的值，不經轉換指令）
__device__ __forceinline__ void split2(float a, float b, uint32_t &hi, uint32_t &lo) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    const uint32_t hu = *(const uint32_t *)&h;
    const __nv_bfloat162 l = __floats2bfloat162_rn(a - __uint_as_float(hu << 16), b - __uint_as_float(hu & 0xffff0000u));
    hi = hu;
    lo = *(const uint32_t *)&l;
}
// 一個 FP32 → hi / lo 的 bf16 位元
__device__ __forceinline__ void split1(float a, uint16_t &hi, uint16_t &lo) {
    const uint16_t h = __bfloat16_as_ushort(__float2bfloat16_rn(a));
    hi = h;
    lo = __bfloat16_as_ushort(__float2bfloat16_rn(a - __uint_as_float((uint32_t)h << 16)));
}
__device__ __forceinline__ float bf2f(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

// 每列 64 位元組（4 格 × 16 位元組）的 tile：格索引與列號 XOR 交錯，ldmatrix 的 8 列落在不同 bank
template <int CH> __device__ __forceinline__ int swz(int row, int ch) { static_assert(CH == 4, "4 格"); return ch ^ ((row >> 1) & 3); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

} // namespace kv
