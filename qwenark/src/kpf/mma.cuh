// qwenark kpf：tensor core 的共用小工具（cp.async、ldmatrix、mma.sync、FP8 / FP4 的量化與打包）。自足，只依賴 CUDA 標頭。
// 片段排列（PTX ISA 9.7.16.5）：以「位元組」看，f16 m16n8k16、s8 / e4m3 m16n8k32、e2m1 m16n8k64 的 A / B 片段完全相同
//   （A：4 個 b32，列 g / g+8、每列 32 位元組中第 4t..4t+3 與 16+4t..；B：2 個 b32，行 g），所以同一套 ldmatrix 位址通用。
// 區塊縮放（9.7.16.3）：scale_A 由每個 quad 的 lane 0（列 g）與 lane 1（列 g+8）提供（thread-id-a = 0），
//   scale_B 由每個 quad 的 lane 0 提供（行 g，thread-id-b = 0）；4X 時 32 位元的 4 個位元組依序是 k 的 4 段（低位元組 = 低 k），
//   2X 時 byte-id 0 取低兩個位元組、2 取高兩個。
#pragma once
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

namespace kmma {

__device__ __forceinline__ uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }

// ---------------------------------------------------------------- cp.async
// 16 位元組；src_bytes < 16 時其餘補 0（0 = 整塊補 0，src 仍須是合法位址）
__device__ __forceinline__ void cp16(void *dst, const void *src, int src_bytes = 16) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp8(void *dst, const void *src, int src_bytes = 8) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp4(void *dst, const void *src, int src_bytes = 4) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(smem_u32(dst)), "l"(src), "r"(src_bytes));
}
// 把 global 的 [p, p + bytes) 預先讀進 L2（p、bytes 是 16 的倍數）；不影響結果，只是讓之後的讀取命中 L2
__device__ __forceinline__ void prefetch_l2(const void *p, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory");
}
// L2 的一條 128 位元組 line 丟掉、不寫回 DRAM（之後內容未定義）；p 要 128 位元組對齊，只能用在之後不會再讀的資料
__device__ __forceinline__ void discard_l2(const void *p) { asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(p) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// ---------------------------------------------------------------- ldmatrix
__device__ __forceinline__ void ldsm_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(smem_u32(p)));
}
__device__ __forceinline__ void ldsm_x2(uint32_t &r0, uint32_t &r1, const void *p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(smem_u32(p)));
}

// ---------------------------------------------------------------- mma.sync（row.col，D = A·B + D）
__device__ __forceinline__ void mma_f16(float *c, const uint32_t *a, const uint32_t *b) { // m16n8k16
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_s8(int *c, const uint32_t *a, const uint32_t *b) { // m16n8k32
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma_e4m3(float *c, const uint32_t *a, const uint32_t *b) { // m16n8k32
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
// NVFP4：e2m1 × e2m1，ue4m3 每 16 個 k 一個 scale（4X）。sa / sb：本 lane 的 4 個 scale（見檔頭）
__device__ __forceinline__ void mma_nvf4(float *c, const uint32_t *a, const uint32_t *b, uint32_t sa, uint32_t sb) { // m16n8k64
#if defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    const uint16_t z = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "h"(z), "h"(z), "r"(sb), "h"(z), "h"(z));
#else
    __trap();
#endif
}
// MXFP4：e2m1 × e2m1，ue8m0 每 32 個 k 一個 scale（2X）。BID = 0：用 sa / sb 的低兩個位元組，2：高兩個
template <int BID> __device__ __forceinline__ void mma_mxf4(float *c, const uint32_t *a, const uint32_t *b, uint32_t sa, uint32_t sb) {
#if defined(__CUDA_ARCH_FEAT_SM121_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
    const uint16_t bid = BID, z = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "h"(bid), "h"(z), "r"(sb), "h"(bid), "h"(z));
#else
    __trap();
#endif
}

// ---------------------------------------------------------------- 量化
// FP32 → e4m3（飽和、就近捨入）的位元組；e4m3 位元組 → FP32
__device__ __forceinline__ uint32_t f2e4m3(float x) { return (uint32_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }
__device__ __forceinline__ float e4m3f(uint32_t b) {
    __half_raw h = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(__half(h));
}
// 4 個 FP32 → 4 個 e4m3（低位元組 = 第 0 個）
__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
    const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
    return (lo & 0xffff) | (hi << 16);
}
// FP32 → e2m1 的 4 位元碼（就近；|x| > 6 飽和成 6）。值：0, .5, 1, 1.5, 2, 3, 4, 6
__device__ __forceinline__ uint32_t f2e2m1(float x) {
    const float a = fabsf(x);
    uint32_t m = a < 0.25f ? 0 : a < 0.75f ? 1 : a < 1.25f ? 2 : a < 1.75f ? 3 : a < 2.5f ? 4 : a < 3.5f ? 5 : a < 5.0f ? 6 : 7;
    return m | (x < 0 && m ? 8u : 0u);
}
__device__ __forceinline__ float e2m1f(uint32_t c) {
    const float v[8] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float r = v[c & 7];
    return c & 8 ? -r : r;
}
// ue8m0：2^(e − 127)
__device__ __forceinline__ float ue8m0f(uint32_t e) { return __uint_as_float(e << 23); } // e = 0 時是 0（不用）

// 16 位元組一格、每列 4 格（64 位元組）的 tile：格索引的 XOR 交錯，讓 ldmatrix 的 8 列落在不同 bank
__device__ __forceinline__ int swz(int row, int chunk) { return chunk ^ ((row >> 1) & 3); }

} // namespace kmma
