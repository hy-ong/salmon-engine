// qwenark kvis：逐列的小 kernel：LayerNorm → hi / lo、FP32 → hi / lo、RoPE + q / k / v 的 hi / lo 重排（數值定義見 kvis.h）
#include "common.cuh"
#include "kvis_int.h"
#include <math.h>

namespace kv {

// ---- LayerNorm：一個 warp 一列（1152 = 32 lane × 9 個 float4），兩段：平均 → 平方差的平均；y = (x − μ)·rstd·w + b
__global__ void __launch_bounds__(256) k_ln(const float *__restrict__ x, int M, const uint16_t *__restrict__ w, const uint16_t *__restrict__ b,
                                            uint16_t *__restrict__ oh, uint16_t *__restrict__ ol) {
    constexpr int D = KVIS_D, V = D / 4 / 32; // 9
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= M) return;
    const float4 *xr = (const float4 *)(x + (size_t)row * D);
    float4 v[V];
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < V; j++) {
        v[j] = xr[lane + 32 * j];
        s += (v[j].x + v[j].y) + (v[j].z + v[j].w);
    }
    const float mu = warp_sum(s) / D;
    float q = 0.f;
#pragma unroll
    for (int j = 0; j < V; j++) {
        const float a = v[j].x - mu, bb = v[j].y - mu, c = v[j].z - mu, d = v[j].w - mu;
        q += (a * a + bb * bb) + (c * c + d * d);
    }
    const float rstd = 1.0f / sqrtf(warp_sum(q) / D + 1e-6f);
#pragma unroll
    for (int j = 0; j < V; j++) {
        const int k = 4 * (lane + 32 * j);
        const uint2 wu = *(const uint2 *)(w + k), bu = *(const uint2 *)(b + k);
        const float y0 = (v[j].x - mu) * rstd * bf2f(wu.x & 0xffff) + bf2f(bu.x & 0xffff);
        const float y1 = (v[j].y - mu) * rstd * bf2f(wu.x >> 16) + bf2f(bu.x >> 16);
        const float y2 = (v[j].z - mu) * rstd * bf2f(wu.y & 0xffff) + bf2f(bu.y & 0xffff);
        const float y3 = (v[j].w - mu) * rstd * bf2f(wu.y >> 16) + bf2f(bu.y >> 16);
        uint32_t h0, l0, h1, l1;
        split2(y0, y1, h0, l0);
        split2(y2, y3, h1, l1);
        *(uint2 *)(oh + (size_t)row * D + k) = make_uint2(h0, h1);
        *(uint2 *)(ol + (size_t)row * D + k) = make_uint2(l0, l1);
    }
}

int layernorm_split(cudaStream_t s, const float *x, int M, const uint16_t *w, const uint16_t *b, uint16_t *oh, uint16_t *ol) {
    if (M < 1 || !x || !w || !b || !oh || !ol || (((uintptr_t)x | (uintptr_t)oh | (uintptr_t)ol) & 15) || (((uintptr_t)w | (uintptr_t)b) & 7)) return KVIS_EARG;
    k_ln<<<(M + 7) / 8, 256, 0, s>>>(x, M, w, b, oh, ol);
    return (int)cudaGetLastError();
}

// ---- FP32 → hi / lo（8 個一組）
__global__ void k_split(const float *__restrict__ x, long n8, uint16_t *__restrict__ oh, uint16_t *__restrict__ ol) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const float4 a = ((const float4 *)x)[2 * i], b = ((const float4 *)x)[2 * i + 1];
    uint4 h, l;
    split2(a.x, a.y, h.x, l.x);
    split2(a.z, a.w, h.y, l.y);
    split2(b.x, b.y, h.z, l.z);
    split2(b.z, b.w, h.w, l.w);
    ((uint4 *)oh)[i] = h;
    ((uint4 *)ol)[i] = l;
}

int split_f32(cudaStream_t s, const float *x, long n, uint16_t *oh, uint16_t *ol) {
    if (n < 8 || n % 8 || !x || !oh || !ol || (((uintptr_t)x | (uintptr_t)oh | (uintptr_t)ol) & 15)) return KVIS_EARG;
    const long n8 = n / 8;
    k_split<<<(unsigned)((n8 + 255) / 256), 256, 0, s>>>(x, n8, oh, ol);
    return (int)cudaGetLastError();
}

// ---- uint8 RGB（HWC [gh·16][gw·16][3]）→ patch 的 hi / lo [Np][768]（merge 區塊順序、每列 (c, kh, kw)）。
// 值 = (u8 − 127.5f) / 127.5f（FP32 除法，= HF 的 rescale + normalize 與 VA 的 vis_pixel_values_f32，逐位元相同），再拆 hi / lo。
// thread = (patch m, c, kh)：16 個像素
__global__ void __launch_bounds__(256) k_rgb(const uint8_t *__restrict__ rgb, int gh, int gw, uint16_t *__restrict__ oh, uint16_t *__restrict__ ol) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x, Np = gh * gw;
    if (t >= Np * 48) return;
    const int kh = t & 15, c = (t >> 4) % 3, m = t / 48;
    const int b = m >> 2, q = m & 3, bw = gw >> 1, r = (b / bw) * 2 + (q >> 1), col = (b % bw) * 2 + (q & 1);
    const uint8_t *src = rgb + ((size_t)(r * 16 + kh) * (gw * 16) + col * 16) * 3 + c;
    uint32_t h[8], l[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const float a = __fdiv_rn((float)src[6 * i] - 127.5f, 127.5f), bb = __fdiv_rn((float)src[6 * i + 3] - 127.5f, 127.5f);
        split2(a, bb, h[i], l[i]);
    }
    const size_t o = (size_t)m * KVIS_PK1 + c * 256 + kh * 16;
    *(uint4 *)(oh + o) = make_uint4(h[0], h[1], h[2], h[3]), *(uint4 *)(oh + o + 8) = make_uint4(h[4], h[5], h[6], h[7]);
    *(uint4 *)(ol + o) = make_uint4(l[0], l[1], l[2], l[3]), *(uint4 *)(ol + o + 8) = make_uint4(l[4], l[5], l[6], l[7]);
}

int rgb_split(cudaStream_t s, const uint8_t *rgb, int gh, int gw, uint16_t *oh, uint16_t *ol) {
    if (!rgb || !oh || !ol || gh < 2 || gw < 2 || gh % 2 || gw % 2 || (((uintptr_t)oh | (uintptr_t)ol) & 15)) return KVIS_EARG;
    const int n = gh * gw * 48;
    k_rgb<<<(n + 255) / 256, 256, 0, s>>>(rgb, gh, gw, oh, ol);
    return (int)cudaGetLastError();
}

// ---- RoPE + 重排：thread = (patch m, d < 36)：cos / sin 算一次，處理 16 個 head 的 q、k 的 d 與 d + 36（旋轉的一對）以及 v 的 d、d + 36
// 角度 θ = pos·inv_freq[i]（FP32 乘法）：d < 18 用列 r、i = d；18 ≤ d < 36 用行 c、i = d − 18（HF：cat([h·f, w·f]) 再重複一次）
struct InvF { float f[18]; };

__global__ void __launch_bounds__(288) k_rope(const float *__restrict__ qkv, int Np, int gh, int gw, int m0, int mn, InvF inv, uint16_t *__restrict__ oh,
                                              uint16_t *__restrict__ ol, unsigned flags) {
    constexpr int HD = KVIS_HD, H = KVIS_HEADS, D = KVIS_D, HALF = HD / 2;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= mn * HALF) return;
    const int d = t % HALF, m = m0 + t / HALF;
    const int b = m >> 2, q4 = m & 3, bw = gw >> 1;
    int r = (b / bw) * 2 + (q4 >> 1), c = (b % bw) * 2 + (q4 & 1);
    if (flags & KVIS_F_SWAPHW) { const int x = r; r = c; c = x; }
    const float th = __fmul_rn((float)(d < 18 ? r : c), inv.f[d < 18 ? d : d - 18]);
    float sn, cs;
    sincosf(th, &sn, &cs);
    if (flags & KVIS_F_NOROPE) sn = 0.f, cs = 1.f;
    const size_t plane = (size_t)H * Np * HD;
#pragma unroll 4
    for (int h = 0; h < H; h++) {
        const float *src = qkv + (size_t)m * 3 * D + h * HD;
        const size_t o = ((size_t)h * Np + m) * HD;
#pragma unroll
        for (int part = 0; part < 3; part++) {
            const float x1 = src[part * D + d], x2 = src[part * D + d + HALF];
            float y1 = x1, y2 = x2;
            if (part < 2) { // q·cos + rotate_half(q)·sin：rotate_half = cat(−x2, x1)
                y1 = __fadd_rn(__fmul_rn(x1, cs), __fmul_rn(-x2, sn));
                y2 = __fadd_rn(__fmul_rn(x2, cs), __fmul_rn(x1, sn));
            }
            uint16_t a, bb;
            split1(y1, a, bb);
            oh[part * plane + o + d] = a, ol[part * plane + o + d] = bb;
            split1(y2, a, bb);
            oh[part * plane + o + d + HALF] = a, ol[part * plane + o + d + HALF] = bb;
        }
    }
}

int rope_split(cudaStream_t s, const float *qkv, int gh, int gw, uint16_t *qh, uint16_t *ql, unsigned flags) {
    return rope_split_rows(s, qkv, gh, gw, 0, gh * gw, qh, ql, flags);
}
int rope_split_rows(cudaStream_t s, const float *qkv, int gh, int gw, int m0, int mn, uint16_t *qh, uint16_t *ql, unsigned flags) {
    if (!qkv || !qh || !ql || gh < 2 || gw < 2 || gh % 2 || gw % 2 || m0 < 0 || mn < 1 || (long)m0 + mn > (long)gh * gw) return KVIS_EARG;
    static InvF inv;
    static bool init = false;
    if (!init) { // inv_freq = 1 / 10000^(2i / 36)：指數在 FP32（同 HF 的 arange(0, 36, 2, float) / 36），冪與倒數在 double 算完再捨入成 FP32
        for (int i = 0; i < 18; i++) inv.f[i] = (float)(1.0 / pow(10000.0, (double)((float)(2 * i) / 36.0f)));
        init = true;
    }
    const int Np = gh * gw;
    const int n = mn * (KVIS_HD / 2);
    k_rope<<<(n + 287) / 288, 288, 0, s>>>(qkv, Np, gh, gw, m0, mn, inv, qh, ql, flags);
    return (int)cudaGetLastError();
}

} // namespace kv
