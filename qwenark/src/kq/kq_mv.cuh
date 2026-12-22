// qwenark kq：matvec 專用的快速解碼（kq_dec.cuh 的 dec8 是逐位元對 CPU 的版本，給 dequant 用）。
// 每個 lane 每次拿 8 個值，分成兩組 4 個（quad）：第 h 組在區塊裡的欄是 c[h]…c[h] + 3。
//   FOLD 格式（只有 scale，沒有 min）：q[8] 是整數值（float），s[2] 是兩組各自的 scale；內積 = Σ_h s[h]·Σ q·x
//   DIRECT 格式：q[8] 就是權重（Q4_K / Q5_K 用 fmaf(d, q, −m)，跟 dequant 的 mul 再 sub 差在捨入）
// 位元組 → float 用 0x4B000000 | b 的技巧（2^23 + b，再減掉 2^23 + 偏移，結果是精確的整數）
#pragma once
#include "kq_dec.cuh"

namespace kq {

__device__ __forceinline__ uint32_t ld32(const uint8_t *p) { return u16(p) | (u16(p + 2) << 16); } // p 2 位元組對齊
__device__ __forceinline__ float fb(uint32_t w, int i) { return __int_as_float(__byte_perm(w, 0x4B000000u, 0x7540 | i)); }
constexpr float M23 = 8388608.0f;

// 16 項的 int8 表（4 個 32 位元字），q4 的 8 個 4-bit 索引 → (偶數位置的 4 個值, 奇數位置的 4 個值)（llama.cpp get_int_from_table_16）
__device__ __forceinline__ uint2 tab16(uint32_t q4, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3) {
    const uint32_t sel = 0x32103210 | ((q4 & 0x88888888) >> 1);
    const uint32_t lo0 = __byte_perm(t0, t1, q4), hi0 = __byte_perm(t2, t3, q4);
    const uint32_t lo1 = __byte_perm(t0, t1, q4 >> 16), hi1 = __byte_perm(t2, t3, q4 >> 16);
    const uint32_t a = __byte_perm(lo0, hi0, sel), b = __byte_perm(lo1, hi1, sel >> 16);
    return make_uint2(__byte_perm(a, b, 0x6420), __byte_perm(a, b, 0x7531));
}
// kvalues_iq4nl 每個值 + 128（變成無號），四個字
#define KQ_IQ4NL_U0 0x3f2d1801u // −127+128=1, −104+128=24, −83+128=45, −65+128=63 → 小端
#define KQ_IQ4NL_U1 0x766a5d4fu // −49+128=79, −35+128=93, −22+128=106, −10+128=118
#define KQ_IQ4NL_U2 0xa6998d81u // 1+128=129, 13+128=141, 25+128=153, 38+128=166
#define KQ_IQ4NL_U3 0xf1d9c5b5u // 53+128=181, 69+128=197, 89+128=217, 113+128=241

template <int T> struct MV;

// ---- F32 / F16 / BF16：DIRECT，8 個連續值（列是 16 B 對齊，可以用向量載入）
template <> struct MV<0> {
    static constexpr bool FOLD = false;
    __device__ static void cols(int, int &c0, int &c1) { c0 = 0, c1 = 4; }
    __device__ static void dec(const uint8_t *b, int, float *q, float *) {
        const float4 a = *(const float4 *)b, c = *(const float4 *)(b + 16);
        q[0] = a.x, q[1] = a.y, q[2] = a.z, q[3] = a.w, q[4] = c.x, q[5] = c.y, q[6] = c.z, q[7] = c.w;
    }
};
template <> struct MV<1> {
    static constexpr bool FOLD = false;
    __device__ static void cols(int, int &c0, int &c1) { c0 = 0, c1 = 4; }
    __device__ static void dec(const uint8_t *b, int, float *q, float *) {
        const uint4 v = *(const uint4 *)b;
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __half22float2(*(const __half2 *)&w[i]);
            q[2 * i] = f.x, q[2 * i + 1] = f.y;
        }
    }
};
template <> struct MV<30> {
    static constexpr bool FOLD = false;
    __device__ static void cols(int, int &c0, int &c1) { c0 = 0, c1 = 4; }
    __device__ static void dec(const uint8_t *b, int, float *q, float *) {
        const uint4 v = *(const uint4 *)b;
        const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; i++) q[2 * i] = __uint_as_float(w[i] << 16), q[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
};

// ---- Q5_1：DIRECT（少用：照 dec8）
template <> struct MV<7> {
    static constexpr bool FOLD = false;
    __device__ static void cols(int o, int &c0, int &c1) { c0 = 8 * o, c1 = 8 * o + 4; }
    __device__ static void dec(const uint8_t *b, int o, float *q, float *) { dec8<7>(b, o, q); }
};

// ---- Q8_0：FOLD，8 個連續值
template <> struct MV<8> {
    static constexpr bool FOLD = true;
    __device__ static void cols(int o, int &c0, int &c1) { c0 = 8 * o, c1 = 8 * o + 4; }
    __device__ static void dec(const uint8_t *b, int o, float *q, float *s) {
        const float d = h2f(b);
        const uint32_t w0 = ld32(b + 2 + 8 * o) ^ 0x80808080u, w1 = ld32(b + 6 + 8 * o) ^ 0x80808080u;
#pragma unroll
        for (int i = 0; i < 4; i++) q[i] = fb(w0, i) - (M23 + 128.f), q[4 + i] = fb(w1, i) - (M23 + 128.f);
        s[0] = s[1] = d;
    }
};

// ---- Q4_K / Q5_K：DIRECT。qs 的第 p 組 32 位元組：低 4 位元是第 2p 段（欄 64p + l），高 4 位元是第 2p + 1 段（欄 64p + 32 + l）。
// 值組 o：p = o / 8、k = o % 8，取 qs[32p + 4k…+3]：A = 低 4 位元（欄 64p + 4k），B = 高 4 位元（欄 64p + 32 + 4k）
template <int T> struct MVK45 {
    static constexpr bool FOLD = false;
    __device__ static void cols(int o, int &c0, int &c1) { c0 = 64 * (o >> 3) + 4 * (o & 7), c1 = c0 + 32; }
    __device__ static void dec(const uint8_t *b, int o, float *q, float *) {
        const float d = h2f(b), mn = h2f(b + 2);
        const int p = o >> 3, k = o & 7;
        uint32_t sa, ma, sb, mb;
        scale_min_k4(2 * p, b + 4, sa, ma);
        scale_min_k4(2 * p + 1, b + 4, sb, mb);
        const float da = d * (float)sa, na = -(mn * (float)ma), db = d * (float)sb, nb = -(mn * (float)mb);
        uint32_t qa, qb;
        if (T == 12) {
            const uint32_t w = ld32(b + 16 + 32 * p + 4 * k);
            qa = w & 0x0f0f0f0fu, qb = (w >> 4) & 0x0f0f0f0fu;
        } else {
            const uint32_t w = ld32(b + 48 + 32 * p + 4 * k), h = ld32(b + 16 + 4 * k);
            qa = (w & 0x0f0f0f0fu) | (((h >> (2 * p)) & 0x01010101u) << 4);
            qb = ((w >> 4) & 0x0f0f0f0fu) | (((h >> (2 * p + 1)) & 0x01010101u) << 4);
        }
#pragma unroll
        for (int i = 0; i < 4; i++) q[i] = fmaf(da, fb(qa, i) - M23, na), q[4 + i] = fmaf(db, fb(qb, i) - M23, nb);
    }
};
template <> struct MV<12> : MVK45<12> {};
template <> struct MV<13> : MVK45<13> {};

// ---- Q6_K：FOLD。值組 o：n = o / 16（前後 128）、r1 = (o / 8) % 2、k = o % 8、l0 = 4k；
// ql[64n + 32r1 + l0…+3] 的低 4 位元 + qh 的 2r1 位元 → A（欄 128n + 32r1 + l0），高 4 位元 + qh 的 2r1 + 4 位元 → B（欄 A + 64）
template <> struct MV<14> {
    static constexpr bool FOLD = true;
    __device__ static void cols(int o, int &c0, int &c1) { c0 = 128 * (o >> 4) + 32 * ((o >> 3) & 1) + 4 * (o & 7), c1 = c0 + 64; }
    __device__ static void dec(const uint8_t *b, int o, float *q, float *s) {
        const float d = h2f(b + 208);
        const int n = o >> 4, r1 = (o >> 3) & 1, l0 = 4 * (o & 7);
        const uint32_t ql = ld32(b + 64 * n + 32 * r1 + l0), qh = ld32(b + 128 + 32 * n + l0);
        const uint32_t qa = (ql & 0x0f0f0f0fu) | (((qh >> (2 * r1)) & 0x03030303u) << 4);
        const uint32_t qb = ((ql >> 4) & 0x0f0f0f0fu) | (((qh >> (2 * r1 + 4)) & 0x03030303u) << 4);
        const int8_t *sc = (const int8_t *)(b + 192 + 8 * n + (l0 >> 4) + 2 * r1);
        s[0] = d * (float)sc[0], s[1] = d * (float)sc[4];
#pragma unroll
        for (int i = 0; i < 4; i++) q[i] = fb(qa, i) - (M23 + 32.f), q[4 + i] = fb(qb, i) - (M23 + 32.f);
    }
};

// ---- IQ4_NL / IQ4_XS：FOLD。4 個位元組的低 4 位元 → A（欄 c），高 4 位元 → B（欄 c + 16）
__device__ __forceinline__ void iq4_vals(uint32_t w, float *q) {
    const uint2 v = tab16(w, KQ_IQ4NL_U0, KQ_IQ4NL_U1, KQ_IQ4NL_U2, KQ_IQ4NL_U3);
#pragma unroll
    for (int i = 0; i < 4; i++) q[i] = fb(v.x, i) - (M23 + 128.f), q[4 + i] = fb(v.y, i) - (M23 + 128.f);
}
template <> struct MV<20> {
    static constexpr bool FOLD = true;
    __device__ static void cols(int o, int &c0, int &c1) { c0 = 4 * o, c1 = 4 * o + 16; }
    __device__ static void dec(const uint8_t *b, int o, float *q, float *s) {
        s[0] = s[1] = h2f(b);
        iq4_vals(ld32(b + 2 + 4 * o), q);
    }
};
template <> struct MV<23> {
    static constexpr bool FOLD = true;
    __device__ static void cols(int o, int &c0, int &c1) { c0 = 32 * (o >> 2) + 4 * (o & 3), c1 = c0 + 16; }
    __device__ static void dec(const uint8_t *b, int o, float *q, float *s) {
        const float d = h2f(b);
        const uint32_t sh = u16(b + 2);
        const int ib = o >> 2;
        const int ls = ((b[4 + ib / 2] >> 4 * (ib % 2)) & 0xF) | (((sh >> 2 * ib) & 3) << 4);
        s[0] = s[1] = d * (float)(ls - 32);
        iq4_vals(ld32(b + 8 + 16 * ib + 4 * (o & 3)), q);
    }
};

// 正負號：s 的第 j 位元是 1 → 第 j 個值取負（浮點數的符號位元直接 xor）
__device__ __forceinline__ float sgn(float v, uint32_t s, int j) { return __uint_as_float(__float_as_uint(v) ^ ((s << (31 - j)) & 0x80000000u)); }

// ---- IQ2_S：FOLD。值組 o = 一個 grid 項（8 個連續值，欄 8o…）
template <> struct MV<22> {
    static constexpr bool FOLD = true;
    __device__ static void cols(int o, int &c0, int &c1) { c0 = 8 * o, c1 = 8 * o + 4; }
    __device__ static void dec(const uint8_t *b, int o, float *q, float *s) {
        const float d = h2f(b);
        const int ib = o >> 2, l = o & 3;
        const uint32_t sc = b[74 + ib], qh = b[66 + ib];
        s[0] = s[1] = d * (0.5f + (float)(l < 2 ? sc & 0xf : sc >> 4)) * 0.25f;
        const uint64_t g = __ldg(&iq2s_grid[b[2 + 4 * ib + l] | ((qh << (8 - 2 * l)) & 0x300)]);
        const uint32_t g0 = (uint32_t)g, g1 = (uint32_t)(g >> 32), sg = b[34 + 4 * ib + l];
#pragma unroll
        for (int i = 0; i < 4; i++) q[i] = sgn(fb(g0, i) - M23, sg, i), q[4 + i] = sgn(fb(g1, i) - M23, sg, 4 + i);
    }
};

// ---- IQ3_XXS / IQ3_S：FOLD。值組 o = 兩個 grid 項（各 4 個值，欄 8o…）
template <> struct MV<18> {
    static constexpr bool FOLD = true;
    __device__ static void cols(int o, int &c0, int &c1) { c0 = 8 * o, c1 = 8 * o + 4; }
    __device__ static void dec(const uint8_t *b, int o, float *q, float *s) {
        const float d = h2f(b);
        const int ib = o >> 2, l = o & 3;
        const uint32_t aux = ld32(b + 66 + 4 * ib);
        s[0] = s[1] = d * (0.5f + (float)(aux >> 28)) * 0.5f;
        const uint32_t s7 = (aux >> (7 * l)) & 127, sg = s7 | ((__popc(s7) & 1) << 7);
        const uint32_t g1 = __ldg(&iq3xxs_grid[b[2 + 8 * ib + 2 * l]]), g2 = __ldg(&iq3xxs_grid[b[3 + 8 * ib + 2 * l]]);
#pragma unroll
        for (int i = 0; i < 4; i++) q[i] = sgn(fb(g1, i) - M23, sg, i), q[4 + i] = sgn(fb(g2, i) - M23, sg, 4 + i);
    }
};
template <> struct MV<21> {
    static constexpr bool FOLD = true;
    __device__ static void cols(int o, int &c0, int &c1) { c0 = 8 * o, c1 = 8 * o + 4; }
    __device__ static void dec(const uint8_t *b, int o, float *q, float *s) {
        const float d = h2f(b);
        const int ib = o >> 2, l = o & 3;
        const uint32_t qh = b[66 + ib];
        s[0] = s[1] = d * (float)(1 + 2 * ((b[106 + ib / 2] >> (4 * (ib % 2))) & 15));
        const uint32_t g1 = __ldg(&iq3s_grid[b[2 + 8 * ib + 2 * l] | ((qh << (8 - 2 * l)) & 256)]);
        const uint32_t g2 = __ldg(&iq3s_grid[b[3 + 8 * ib + 2 * l] | ((qh << (7 - 2 * l)) & 256)]);
        const uint32_t sg = b[74 + 4 * ib + l];
#pragma unroll
        for (int i = 0; i < 4; i++) q[i] = sgn(fb(g1, i) - M23, sg, i), q[4 + i] = sgn(fb(g2, i) - M23, sg, 4 + i);
    }
};

// ---- Q2_0：FOLD，8 個連續值（2 位元組）
template <> struct MV<42> {
    static constexpr bool FOLD = true;
    __device__ static void cols(int o, int &c0, int &c1) { c0 = 8 * o, c1 = 8 * o + 4; }
    __device__ static void dec(const uint8_t *b, int o, float *q, float *s) {
        s[0] = s[1] = h2f(b);
        const uint32_t x = u16(b + 2 + 2 * o);
#pragma unroll
        for (int i = 0; i < 8; i++) q[i] = __uint_as_float(((x >> (2 * i)) & 3) | 0x4B000000u) - (M23 + 1.f);
    }
};

// ---- Strata S_K：FOLD，8 個連續值（欄 8o…），兩組都是同一個 eff。
// 無號的 code：位元組先 ×2 再放進 2^22 的尾數（2^22 的 ulp 是 0.5），減掉 2^22 + half 就是 q − half（精確）
template <int C> struct MVS {
    static constexpr bool FOLD = true;
    __device__ static void cols(int o, int &c0, int &c1) { c0 = 8 * o, c1 = 8 * o + 4; }
    __device__ static void dec(const uint8_t *b, int o, float *q, float *s) {
        uint32_t wa, wb;
        sraw<C>(b, o, wa, wb);
        s[0] = s[1] = s_eff(b, o);
        if constexpr (C == 8) {
            wa ^= 0x80808080u, wb ^= 0x80808080u;
#pragma unroll
            for (int i = 0; i < 4; i++) q[i] = fb(wa, i) - (M23 + 128.f), q[4 + i] = fb(wb, i) - (M23 + 128.f);
        } else if constexpr (C == 7) {
            const uint32_t sg = b[7 + 2 * o];
#pragma unroll
            for (int i = 0; i < 4; i++) q[i] = sgn(fb(wa, i) - M23, sg, i), q[4 + i] = sgn(fb(wb, i) - M23, sg, 4 + i);
        } else {
            wa <<= 1, wb <<= 1;
            constexpr float off = 4194304.f + SK<C>::half;
#pragma unroll
            for (int i = 0; i < 4; i++) {
                q[i] = __int_as_float(__byte_perm(wa, 0x4A800000u, 0x7640 | i)) - off;
                q[4 + i] = __int_as_float(__byte_perm(wb, 0x4A800000u, 0x7640 | i)) - off;
            }
        }
    }
};
template <> struct MV<203> : MVS<3> {};
template <> struct MV<204> : MVS<4> {};
template <> struct MV<205> : MVS<5> {};
template <> struct MV<206> : MVS<6> {};
template <> struct MV<207> : MVS<7> {};
template <> struct MV<208> : MVS<8> {};

} // namespace kq
