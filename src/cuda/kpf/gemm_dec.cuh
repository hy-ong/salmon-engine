// qwenark kpf：GEMM 用的快速 GGUF 解碼：區塊 b 的第 o 組 8 個值 → 8 個 FP16（uint4，低位 = 第 0 個）。
// 整數量化值用「0x64XX 魔數」直接變成 FP16（1024 + q，不經 I2F），再 hsub2 / hmul2（或 hfma2）乘上子區塊 scale：
//   每對值 1 次 prmt + 1 次 hsub2 + 1 次 hmul2。子區塊 scale 以 FP32 算好後轉成 FP16（相對誤差 ≤ 2⁻¹¹，與 FP16 tile 的捨入同級；
//   測試用 float64 的精確權重比對，見 tests/kpf/gemm_check.py）。其他型別退回 kq::dec8 + 轉 FP16。
// b 只需 2 位元組對齊（與 kq_dec.cuh 相同）。
#pragma once
#include <cuda_fp16.h>
#include "kq_dec.cuh"

namespace kgemm {

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *(uint32_t *)&h; }
__device__ __forceinline__ __half2 u2h(uint32_t u) { return *(__half2 *)&u; }
// 4 個位元組（0…255）→ 兩個 half2：1024 + 位元組值
__device__ __forceinline__ void b4h(uint32_t q, uint32_t &lo, uint32_t &hi) {
    lo = __byte_perm(q, 0x64u, 0x4140);
    hi = __byte_perm(q, 0x64u, 0x4342);
}
// 4 位元組 → (1024 + q − off)·s（off、s 是 half2）
__device__ __forceinline__ void b4cvt(uint32_t q, __half2 off, __half2 s, uint32_t &o0, uint32_t &o1) {
    uint32_t a, b;
    b4h(q, a, b);
    o0 = h2u(__hmul2(__hsub2(u2h(a), off), s));
    o1 = h2u(__hmul2(__hsub2(u2h(b), off), s));
}
// 4 位元組 → (1024 + q)·s − m'（m' = 1024·s + m；fma 一次捨入：(1024+q)·s 的捨入誤差 ~ 2⁻¹¹·1024·s，太大，不用）
__device__ __forceinline__ void b4cvt_m(uint32_t q, __half2 s, __half2 m, uint32_t &o0, uint32_t &o1) {
    uint32_t a, b;
    b4h(q, a, b);
    const __half2 k = __float2half2_rn(1024.f);
    o0 = h2u(__hfma2(__hsub2(u2h(a), k), s, m));
    o1 = h2u(__hfma2(__hsub2(u2h(b), k), s, m));
}
// 16 個 4 位元值的查表（IQ4_NL / IQ4_XS 的 kvalues，int8）：4 個 nibble（各在一個位元組的低 4 位元）→ 4 個 int8 + 128
__device__ __forceinline__ uint32_t lut16(uint32_t nib, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    // 位元組 i 的 nibble v：v < 8 從 (t0,t1) 取 v，否則從 (t2,t3) 取 v−8
    const uint32_t sel = (nib & 0x07070707u);
    const uint32_t s4 = (sel & 0xff) | ((sel >> 4) & 0xf0) | ((sel >> 8) & 0xf00) | ((sel >> 12) & 0xf000);
    const uint32_t lo = __byte_perm(t0, t1, s4), hi = __byte_perm(t2, t3, s4);
    const uint32_t m = (nib & 0x08080808u) >> 3;                  // 每個位元組 0 / 1
    const uint32_t mask = m * 0xffu;                                // 0 / 0xff
    return (lo & ~mask) | (hi & mask);
}

template <int TY> __device__ __forceinline__ uint4 dech8(const uint8_t *__restrict__ b, int o) {
    float w[8];
    kq::dec8<TY>(b, o, w);
    return make_uint4(h2u(__floats2half2_rn(w[0], w[1])), h2u(__floats2half2_rn(w[2], w[3])), h2u(__floats2half2_rn(w[4], w[5])),
                      h2u(__floats2half2_rn(w[6], w[7])));
}

template <> __device__ __forceinline__ uint4 dech8<30>(const uint8_t *__restrict__ b, int) { // BF16
    uint4 r;
    uint32_t *o = &r.x;
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const uint32_t v = kq::u16(b + 4 * i) | (kq::u16(b + 4 * i + 2) << 16);
        o[i] = h2u(__floats2half2_rn(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u)));
    }
    return r;
}

template <> __device__ __forceinline__ uint4 dech8<1>(const uint8_t *__restrict__ b, int) { // F16
    const uint2 a = kq::ld8(b), c = kq::ld8(b + 8);
    return make_uint4(a.x, a.y, c.x, c.y);
}

template <> __device__ __forceinline__ uint4 dech8<8>(const uint8_t *__restrict__ b, int o) { // Q8_0
    const __half2 d = __half2half2(__ushort_as_half((unsigned short)kq::u16(b)));
    const uint2 q = kq::ld8(b + 2 + 8 * o);
    const __half2 off = __float2half2_rn(1152.f); // 1024 + 128
    uint4 r;
    b4cvt(q.x ^ 0x80808080u, off, d, r.x, r.y);
    b4cvt(q.y ^ 0x80808080u, off, d, r.z, r.w);
    return r;
}

// Strata S8_K（kq 型別 208）：值 = q·eff（q int8、eff = D·u/255 每 64 個一個）。eff 可能小到接近 FP16 的次正規數，
// 解碼時乘上 KG_S8_SC（2 的冪，不影響相對精度），GEMM 的收尾再乘回 1 / KG_S8_SC（P::osc）
#ifndef KG_S8_SC
#define KG_S8_SC 64.f
#endif
template <> __device__ __forceinline__ uint4 dech8<208>(const uint8_t *__restrict__ b, int o) {
    const __half2 d = __float2half2_rn(kq::s_eff(b, o) * KG_S8_SC);
    const uint2 q = kq::ld8(b + 6 + 8 * o);
    const __half2 off = __float2half2_rn(1152.f); // 1024 + 128
    uint4 r;
    b4cvt(q.x ^ 0x80808080u, off, d, r.x, r.y);
    b4cvt(q.y ^ 0x80808080u, off, d, r.z, r.w);
    return r;
}

template <> __device__ __forceinline__ uint4 dech8<14>(const uint8_t *__restrict__ b, int o) { // Q6_K
    const float d = kq::h2f(b + 208);
    const int p = 8 * o, n = p >> 7, rr = (p >> 5) & 3, l0 = p & 31;
    const uint2 ql = kq::ld8(b + 64 * n + 32 * (rr & 1) + l0), qh = kq::ld8(b + 128 + 32 * n + l0);
    const __half2 ds = __float2half2_rn(d * (float)(int8_t)b[192 + 8 * n + (l0 >> 4) + 2 * rr]);
    const int lsh = 4 * (rr >> 1), hsh = 2 * rr;
    const uint32_t q0 = ((ql.x >> lsh) & 0x0f0f0f0fu) | (((qh.x >> hsh) & 0x03030303u) << 4);
    const uint32_t q1 = ((ql.y >> lsh) & 0x0f0f0f0fu) | (((qh.y >> hsh) & 0x03030303u) << 4);
    const __half2 off = __float2half2_rn(1056.f); // 1024 + 32
    uint4 r;
    b4cvt(q0, off, ds, r.x, r.y);
    b4cvt(q1, off, ds, r.z, r.w);
    return r;
}

template <> __device__ __forceinline__ uint4 dech8<12>(const uint8_t *__restrict__ b, int o) { // Q4_K：d1·q − m1
    const float d = kq::h2f(b), mn = kq::h2f(b + 2);
    const int j = o >> 2;
    uint32_t sc, m;
    kq::scale_min_k4(j, b + 4, sc, m);
    const __half2 s = __float2half2_rn(d * (float)sc), mm = __float2half2_rn(-mn * (float)m);
    const uint2 q = kq::ld8(b + 16 + 32 * (j >> 1) + 8 * (o & 3));
    const int sh = 4 * (j & 1);
    uint4 r;
    b4cvt_m((q.x >> sh) & 0x0f0f0f0fu, s, mm, r.x, r.y);
    b4cvt_m((q.y >> sh) & 0x0f0f0f0fu, s, mm, r.z, r.w);
    return r;
}

template <> __device__ __forceinline__ uint4 dech8<13>(const uint8_t *__restrict__ b, int o) { // Q5_K
    const float d = kq::h2f(b), mn = kq::h2f(b + 2);
    const int j = o >> 2;
    uint32_t sc, m;
    kq::scale_min_k4(j, b + 4, sc, m);
    const __half2 s = __float2half2_rn(d * (float)sc), mm = __float2half2_rn(-mn * (float)m);
    const uint2 ql = kq::ld8(b + 48 + 32 * (j >> 1) + 8 * (o & 3)), qh = kq::ld8(b + 16 + 8 * (o & 3));
    const int sh = 4 * (j & 1);
    const uint32_t q0 = ((ql.x >> sh) & 0x0f0f0f0fu) | (((qh.x >> j) & 0x01010101u) << 4);
    const uint32_t q1 = ((ql.y >> sh) & 0x0f0f0f0fu) | (((qh.y >> j) & 0x01010101u) << 4);
    uint4 r;
    b4cvt_m(q0, s, mm, r.x, r.y);
    b4cvt_m(q1, s, mm, r.z, r.w);
    return r;
}

// kvalues_iq4nl 的 16 個 int8 + 128（打包成 4 個字）
__device__ __forceinline__ void iq4_tab(uint32_t &t0, uint32_t &t1, uint32_t &t2, uint32_t &t3) {
    // kvalues_iq4nl = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113}，+128 →
    // {1,24,45,63,79,93,106,118,129,141,153,166,181,197,217,241}
    t0 = 0x3f2d1801u, t1 = 0x766a5d4fu, t2 = 0xa6998d81u, t3 = 0xf1d9c5b5u;
}

template <> __device__ __forceinline__ uint4 dech8<23>(const uint8_t *__restrict__ b, int o) { // IQ4_XS
    const float d = kq::h2f(b);
    const uint32_t shb = kq::u16(b + 2);
    const int ib = o >> 2;
    const int ls = ((b[4 + ib / 2] >> 4 * (ib % 2)) & 0xF) | (((shb >> 2 * ib) & 3) << 4);
    const __half2 dl = __float2half2_rn(d * (float)(ls - 32));
    const uint2 q = kq::ld8(b + 8 + 16 * ib + 8 * (o & 1));
    const int s4 = 4 * ((o >> 1) & 1);
    uint32_t t0, t1, t2, t3;
    iq4_tab(t0, t1, t2, t3);
    const __half2 off = __float2half2_rn(1152.f);
    uint4 r;
    b4cvt(lut16((q.x >> s4) & 0x0f0f0f0fu, t0, t1, t2, t3), off, dl, r.x, r.y);
    b4cvt(lut16((q.y >> s4) & 0x0f0f0f0fu, t0, t1, t2, t3), off, dl, r.z, r.w);
    return r;
}

template <> __device__ __forceinline__ uint4 dech8<20>(const uint8_t *__restrict__ b, int o) { // IQ4_NL
    const __half2 d = __half2half2(__ushort_as_half((unsigned short)kq::u16(b)));
    const uint2 q = kq::ld8(b + 2 + 8 * (o & 1));
    const int sh = 4 * (o >> 1);
    uint32_t t0, t1, t2, t3;
    iq4_tab(t0, t1, t2, t3);
    const __half2 off = __float2half2_rn(1152.f);
    uint4 r;
    b4cvt(lut16((q.x >> sh) & 0x0f0f0f0fu, t0, t1, t2, t3), off, d, r.x, r.y);
    b4cvt(lut16((q.y >> sh) & 0x0f0f0f0fu, t0, t1, t2, t3), off, d, r.z, r.w);
    return r;
}

} // namespace kgemm
