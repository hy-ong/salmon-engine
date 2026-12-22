// qwenark kq：device 端的 GGUF 區塊解碼。dec8<T>(b, o, w)：區塊 b 的第 o 組 8 個連續值 → w[8]（FP32）。
// 運算順序與 CPU（ggml_dq.c / kq_cpu.c）相同，乘加用 __fmul_rn / __fadd_rn / __fsub_rn 擋住 FMA 合併，所以逐位元相同。
// b 可以在 global 或 shared memory，只要 2 位元組對齊（GGUF 的區塊大小都是偶數）。
#pragma once
#include <cuda_fp16.h>
#include <stdint.h>

#define KQ_TAB static __device__ const
#include "kq_tables.h"

namespace kq {

// type → (每塊值數 QB, 每塊位元組 BB)。F32 / F16 / BF16 以 8 個值為一塊
template <int T> struct TT;
#define KQ_TT(T_, QB_, BB_)                                                                                                            \
    template <> struct TT<T_> {                                                                                                        \
        static constexpr int QB = QB_, BB = BB_, OPB = QB_ / 8;                                                                        \
    };
KQ_TT(0, 8, 32)
KQ_TT(1, 8, 16)
KQ_TT(30, 8, 16)
KQ_TT(7, 32, 24)
KQ_TT(8, 32, 34)
KQ_TT(12, 256, 144)
KQ_TT(13, 256, 176)
KQ_TT(14, 256, 210)
KQ_TT(18, 256, 98)
KQ_TT(20, 32, 18)
KQ_TT(21, 256, 110)
KQ_TT(22, 256, 82)
KQ_TT(23, 256, 136)
KQ_TT(42, 64, 18)
KQ_TT(203, 256, 102) // Strata S3_K … S8_K（kq 型別 200 + code）
KQ_TT(204, 256, 134)
KQ_TT(205, 256, 166)
KQ_TT(206, 256, 198)
KQ_TT(207, 256, 70)
KQ_TT(208, 256, 262)
#undef KQ_TT

__device__ __forceinline__ uint32_t u16(const uint8_t *p) { return *(const uint16_t *)p; }
__device__ __forceinline__ float h2f(const uint8_t *p) { return __half2float(__ushort_as_half(*(const uint16_t *)p)); }
// 8 個位元組（p 2 位元組對齊）→ 兩個 32 位元字
__device__ __forceinline__ uint2 ld8(const uint8_t *p) {
    return make_uint2(u16(p) | (u16(p + 2) << 16), u16(p + 4) | (u16(p + 6) << 16));
}
__device__ __forceinline__ uint32_t byte_of(uint2 v, int i) { return ((i < 4 ? v.x : v.y) >> (8 * (i & 3))) & 255u; }
__device__ __forceinline__ float mul(float a, float b) { return __fmul_rn(a, b); }

template <int T> __device__ __forceinline__ void dec8(const uint8_t *__restrict__ b, int o, float *__restrict__ w);

template <> __device__ __forceinline__ void dec8<0>(const uint8_t *__restrict__ b, int, float *__restrict__ w) { // F32
#pragma unroll
    for (int i = 0; i < 8; i++) w[i] = __uint_as_float(u16(b + 4 * i) | (u16(b + 4 * i + 2) << 16));
}
template <> __device__ __forceinline__ void dec8<1>(const uint8_t *__restrict__ b, int, float *__restrict__ w) { // F16
#pragma unroll
    for (int i = 0; i < 8; i++) w[i] = h2f(b + 2 * i);
}
template <> __device__ __forceinline__ void dec8<30>(const uint8_t *__restrict__ b, int, float *__restrict__ w) { // BF16
#pragma unroll
    for (int i = 0; i < 8; i++) w[i] = __uint_as_float(u16(b + 2 * i) << 16);
}

template <> __device__ __forceinline__ void dec8<8>(const uint8_t *__restrict__ b, int o, float *__restrict__ w) { // Q8_0
    const float d = h2f(b);
    const uint2 q = ld8(b + 2 + 8 * o);
#pragma unroll
    for (int i = 0; i < 8; i++) w[i] = mul((float)(int8_t)byte_of(q, i), d);
}

template <> __device__ __forceinline__ void dec8<7>(const uint8_t *__restrict__ b, int o, float *__restrict__ w) { // Q5_1
    const float d = h2f(b), m = h2f(b + 2);
    const uint32_t qh = u16(b + 4) | (u16(b + 6) << 16);
    const int j0 = 8 * (o & 1), hi = o >> 1;
    const uint2 q = ld8(b + 8 + j0);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const uint32_t qq = hi ? (byte_of(q, i) >> 4) | (((qh >> (j0 + i + 16)) & 1) << 4) : (byte_of(q, i) & 15) | (((qh >> (j0 + i)) & 1) << 4);
        w[i] = __fadd_rn(mul((float)(int)qq, d), m);
    }
}

// Q4_K / Q5_K 的 6-bit scale 與 min（get_scale_min_k4）
__device__ __forceinline__ void scale_min_k4(int j, const uint8_t *q, uint32_t &d, uint32_t &m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

template <> __device__ __forceinline__ void dec8<12>(const uint8_t *__restrict__ b, int o, float *__restrict__ w) { // Q4_K
    const float d = h2f(b), mn = h2f(b + 2);
    const int j = o >> 2;
    uint32_t s, m;
    scale_min_k4(j, b + 4, s, m);
    const float d1 = mul(d, (float)s), m1 = mul(mn, (float)m);
    const uint2 q = ld8(b + 16 + 32 * (j >> 1) + 8 * (o & 3));
    const int sh = 4 * (j & 1);
#pragma unroll
    for (int i = 0; i < 8; i++) w[i] = __fsub_rn(mul(d1, (float)((byte_of(q, i) >> sh) & 15)), m1);
}

template <> __device__ __forceinline__ void dec8<13>(const uint8_t *__restrict__ b, int o, float *__restrict__ w) { // Q5_K
    const float d = h2f(b), mn = h2f(b + 2);
    const int j = o >> 2;
    uint32_t s, m;
    scale_min_k4(j, b + 4, s, m);
    const float d1 = mul(d, (float)s), m1 = mul(mn, (float)m);
    const uint2 ql = ld8(b + 48 + 32 * (j >> 1) + 8 * (o & 3)), qh = ld8(b + 16 + 8 * (o & 3));
    const int sh = 4 * (j & 1);
#pragma unroll
    for (int i = 0; i < 8; i++) w[i] = __fsub_rn(mul(d1, (float)(((byte_of(ql, i) >> sh) & 15) + (((byte_of(qh, i) >> j) & 1) << 4))), m1);
}

template <> __device__ __forceinline__ void dec8<14>(const uint8_t *__restrict__ b, int o, float *__restrict__ w) { // Q6_K
    const float d = h2f(b + 208);
    const int p = 8 * o, n = p >> 7, r = (p >> 5) & 3, l0 = p & 31;
    const uint2 ql = ld8(b + 64 * n + 32 * (r & 1) + l0), qh = ld8(b + 128 + 32 * n + l0);
    const float ds = mul(d, (float)(int8_t)b[192 + 8 * n + (l0 >> 4) + 2 * r]);
    const int lsh = 4 * (r >> 1), hsh = 2 * r;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int q = (int)(((byte_of(ql, i) >> lsh) & 15) | (((byte_of(qh, i) >> hsh) & 3) << 4)) - 32;
        w[i] = mul(ds, (float)q);
    }
}

template <> __device__ __forceinline__ void dec8<20>(const uint8_t *__restrict__ b, int o, float *__restrict__ w) { // IQ4_NL
    const float d = h2f(b);
    const uint2 q = ld8(b + 2 + 8 * (o & 1));
    const int sh = 4 * (o >> 1);
#pragma unroll
    for (int i = 0; i < 8; i++) w[i] = mul(d, (float)kvalues_iq4nl[(byte_of(q, i) >> sh) & 15]);
}

template <> __device__ __forceinline__ void dec8<23>(const uint8_t *__restrict__ b, int o, float *__restrict__ w) { // IQ4_XS
    const float d = h2f(b);
    const uint32_t sh = u16(b + 2);
    const int ib = o >> 2;
    const int ls = ((b[4 + ib / 2] >> 4 * (ib % 2)) & 0xF) | (((sh >> 2 * ib) & 3) << 4);
    const float dl = mul(d, (float)(ls - 32));
    const uint2 q = ld8(b + 8 + 16 * ib + 8 * (o & 1));
    const int s4 = 4 * ((o >> 1) & 1);
#pragma unroll
    for (int i = 0; i < 8; i++) w[i] = mul(dl, (float)kvalues_iq4nl[(byte_of(q, i) >> s4) & 15]);
}

template <> __device__ __forceinline__ void dec8<22>(const uint8_t *__restrict__ b, int o, float *__restrict__ w) { // IQ2_S
    const float d = h2f(b);
    const int ib = o >> 2, l = o & 3;
    const uint32_t sc = b[74 + ib], qh = b[66 + ib];
    const float dl = mul(mul(d, 0.5f + (float)(l < 2 ? sc & 0xf : sc >> 4)), 0.25f);
    const uint64_t g = __ldg(&iq2s_grid[b[2 + 4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300)]);
    const uint32_t s = b[34 + 4 * ib + l];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const float v = mul(dl, (float)(uint32_t)((g >> (8 * j)) & 255));
        w[j] = (s >> j) & 1 ? -v : v;
    }
}

template <> __device__ __forceinline__ void dec8<18>(const uint8_t *__restrict__ b, int o, float *__restrict__ w) { // IQ3_XXS
    const float d = h2f(b);
    const int ib = o >> 2, l = o & 3;
    const uint32_t aux = u16(b + 66 + 4 * ib) | (u16(b + 68 + 4 * ib) << 16);
    const float db = mul(mul(d, 0.5f + (float)(aux >> 28)), 0.5f);
    const uint32_t s7 = (aux >> (7 * l)) & 127, s = s7 | ((__popc(s7) & 1) << 7); // ksigns_iq2xs：7 位元 + 偶同位
    const uint32_t g1 = __ldg(&iq3xxs_grid[b[2 + 8 * ib + 2 * l]]), g2 = __ldg(&iq3xxs_grid[b[3 + 8 * ib + 2 * l]]);
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float v1 = mul(db, (float)((g1 >> (8 * j)) & 255)), v2 = mul(db, (float)((g2 >> (8 * j)) & 255));
        w[j] = (s >> j) & 1 ? -v1 : v1;
        w[j + 4] = (s >> (j + 4)) & 1 ? -v2 : v2;
    }
}

template <> __device__ __forceinline__ void dec8<21>(const uint8_t *__restrict__ b, int o, float *__restrict__ w) { // IQ3_S
    const float d = h2f(b);
    const int ib = o >> 2, l = o & 3;
    const uint32_t qh = b[66 + ib];
    const float db = mul(d, (float)(1 + 2 * ((b[106 + ib / 2] >> (4 * (ib % 2))) & 15)));
    const uint32_t g1 = __ldg(&iq3s_grid[b[2 + 8 * ib + 2 * l] | ((qh << (8 - 2 * l)) & 256)]);
    const uint32_t g2 = __ldg(&iq3s_grid[b[3 + 8 * ib + 2 * l] | ((qh << (7 - 2 * l)) & 256)]);
    const uint32_t s = b[74 + 4 * ib + l];
#pragma unroll
    for (int j = 0; j < 4; j++) {
        const float v1 = mul(db, (float)((g1 >> (8 * j)) & 255)), v2 = mul(db, (float)((g2 >> (8 * j)) & 255));
        w[j] = (s >> j) & 1 ? -v1 : v1;
        w[j + 4] = (s >> (j + 4)) & 1 ? -v2 : v2;
    }
}

template <> __device__ __forceinline__ void dec8<42>(const uint8_t *__restrict__ b, int o, float *__restrict__ w) { // Q2_0
    const float d = h2f(b);
    const uint32_t q = u16(b + 2 + 2 * o);
#pragma unroll
    for (int i = 0; i < 8; i++) w[i] = mul(d, (float)((int)((q >> (2 * i)) & 3) - 1));
}

// ---- Strata S_K（kq 型別 200 + code；格式以 Strata engine q4_codec.hpp / q4_moe_cpu.cpp 的 sb_decode_raw 為準）
// 一塊 256 值：fp16 D、u8 u[4]、payload pl = b + 6。值組 o（值 8o…8o + 7）的 8 個原始整數放進兩個字（第 i 個值 = 第 i 個位元組），
// S8_K 是 int8 的位元，S2_E8P 是 codebook 的 |q|（正負號另外看 pl[2o + 1]），其他是無號整數（值 = q − half）
static __device__ uint2 e8p_tab[256]; // S2_E8P 的 codebook（kq_set_e8p_table）：第 idx 項的 8 個 u8

template <int C> struct SK {
    static constexpr float half = C == 3 ? 3.5f : C == 4 ? 7.5f : C == 5 ? 15.5f : C == 6 ? 31.5f : 0.f;
};
// 4 個位元 → 4 個位元組的第 0 位元
__device__ __forceinline__ uint32_t sp1(uint32_t x) { return (x * 0x00204081u) & 0x01010101u; }
// 4 個 2 位元欄位 → 4 個位元組的第 0–1 位元
__device__ __forceinline__ uint32_t sp2(uint32_t x) { return (x & 3u) | ((x & 0xcu) << 6) | ((x & 0x30u) << 12) | ((x & 0xc0u) << 18); }

template <int C> __device__ __forceinline__ void sraw(const uint8_t *__restrict__ b, int o, uint32_t &wa, uint32_t &wb) {
    const uint8_t *pl = b + 6;
    if constexpr (C == 8) {
        const uint2 v = ld8(pl + 8 * o);
        wa = v.x, wb = v.y;
    } else if constexpr (C == 7) {
        const uint2 t = e8p_tab[pl[2 * o]];
        wa = t.x, wb = t.y;
    } else if constexpr (C == 3) {
        const uint32_t h = u16(pl + 2 * o), hb = pl[64 + o];
        wa = sp2(h & 255u) | (sp1(hb & 15u) << 2);
        wb = sp2(h >> 8) | (sp1(hb >> 4) << 2);
    } else { // 4、5、6：偶數值是低半位元組、奇數值是高半位元組
        const uint32_t w = u16(pl + 4 * o) | (u16(pl + 4 * o + 2) << 16);
        const uint32_t lo = w & 0x0f0f0f0fu, hi = (w >> 4) & 0x0f0f0f0fu;
        wa = __byte_perm(lo, hi, 0x5140);
        wb = __byte_perm(lo, hi, 0x7362);
        if constexpr (C == 5) {
            const uint32_t hb = pl[128 + o];
            wa |= sp1(hb & 15u) << 4;
            wb |= sp1(hb >> 4) << 4;
        } else if constexpr (C == 6) {
            const uint32_t h = u16(pl + 128 + 2 * o);
            wa |= sp2(h & 255u) << 4;
            wb |= sp2(h >> 8) << 4;
        }
    }
}
// u / 255.0f（IEEE 除法）的三個運算版本：對 u = 0…255 全部逐位元相同（窮舉檢查過）
__device__ __forceinline__ float div255(float u) {
    constexpr float r = 1.0f / 255.0f;
    const float q = __fmul_rn(u, r);
    return __fmaf_rn(__fmaf_rn(-q, 255.f, u), r, q);
}
// 第 o 組所在 64 值的 eff = D·(u / 255)
__device__ __forceinline__ float s_eff(const uint8_t *b, int o) { return __fmul_rn(h2f(b), div255((float)b[2 + (o >> 3)])); }

template <int C> __device__ __forceinline__ void dec8s(const uint8_t *__restrict__ b, int o, float *__restrict__ w) {
    uint32_t wa, wb;
    sraw<C>(b, o, wa, wb);
    const float eff = s_eff(b, o);
    const uint32_t sg = C == 7 ? b[7 + 2 * o] : 0u;
    const uint2 v = make_uint2(wa, wb);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const uint32_t r = byte_of(v, i);
        const int q = C == 8 ? (int)(int8_t)r : (C == 7 && ((sg >> i) & 1)) ? -(int)r : (int)r;
        w[i] = mul(__fsub_rn((float)q, SK<C>::half), eff);
    }
}
#define KQ_DS(C_)                                                                                                                      \
    template <> __device__ __forceinline__ void dec8<200 + C_>(const uint8_t *__restrict__ b, int o, float *__restrict__ w) {          \
        dec8s<C_>(b, o, w);                                                                                                            \
    }
KQ_DS(3) KQ_DS(4) KQ_DS(5) KQ_DS(6) KQ_DS(7) KQ_DS(8)
#undef KQ_DS

} // namespace kq
