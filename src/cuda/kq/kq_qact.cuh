// qwenark kq：activation 量化成 KQ_QX_NS 片 int8（kq_gemm_qx、kq_sxmoe_gate_up 讀的格式，kq.h 的 kq_qx）的 device 端寫法。
// kq 的 kq_qact 與 kops 的 producer（HC、DeltaNet、attention、shared expert 的輸出）都用這個函式寫，同樣的輸入逐位元相同。
//   每列每 64 個值一組：am = max |x|，inv = am > 0 ? 127 / am : 0，u = x·inv；q1 = rint(u)、e = (u − q1)·254、q2 = rint(e)、
//   （片數 3 時）q3 = rint((e − q2)·254)，每一步都是明確捨入的運算（不會被併成 FMA）；
//   xs = am / (127·254^(片數 − 1))，x ≈ (q1·254 + q2)·xs（兩片）或 ((q1·254 + q2)·254 + q3)·xs（三片）
//   排列：每片是 [列][K] 的 int8（列距 K），xs 是 [列][K / 64] 的 float
#pragma once
#include <stdint.h>
#include "kq.h"

// 一個 warp 的前、後 16 個 lane 各 4 個連續值，各是一組 64 個值。o 是這個 lane 第一個值的位置（列·K + k，4 的倍數）。
// 用到 warp shuffle：整個 warp 都要呼叫。片數 2 時 q3 不寫（可以是 NULL）
__device__ __forceinline__ void kq_qx_put4(const float v[4], int lane, int8_t *q1, int8_t *q2, int8_t *q3, float *xs, size_t o) {
    float am = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
#pragma unroll
    for (int m = 8; m; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, m));
    const float inv = am > 0.f ? 127.f / am : 0.f;
    constexpr float MG = 12582912.0f; // 1.5·2^23：|u| < 2^22 時 u + MG 捨入到整數（同 rintf），位元的低 8 位 = 整數的 int8
    uint32_t b1[4], b2[4], b3[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const float u = __fmul_rn(v[k], inv), m1 = __fadd_rn(u, MG), r1 = __fsub_rn(m1, MG);
        const float e = __fmul_rn(__fsub_rn(u, r1), 254.f), m2 = __fadd_rn(e, MG), r2 = __fsub_rn(m2, MG);
        const float m3 = __fadd_rn(__fmul_rn(__fsub_rn(e, r2), 254.f), MG);
        b1[k] = __float_as_uint(m1), b2[k] = __float_as_uint(m2), b3[k] = __float_as_uint(m3);
    }
    auto pack = [](const uint32_t *b) { return __byte_perm(__byte_perm(b[0], b[1], 0x0040), __byte_perm(b[2], b[3], 0x0040), 0x5410); };
    *(uint32_t *)(q1 + o) = pack(b1);
    *(uint32_t *)(q2 + o) = pack(b2);
    if (KQ_QX_NS == 3) *(uint32_t *)(q3 + o) = pack(b3);
    if ((lane & 15) == 0) xs[o >> 6] = KQ_QX_NS == 3 ? am / (127.f * 254.f * 254.f) : am / (127.f * 254.f);
}
