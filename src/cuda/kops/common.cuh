// kops 的共用工具：啟動（可選 PDL）、warp / block 加總、BF16 / FP16、kops_w 的讀取
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <utility>
#include "kops.h"
#include "kq/kq_qact.cuh"
#include "kq/pdl_early.cuh"

#define KOPS_EPS 1e-6f

namespace kops {

extern bool g_pdl;

// 每個 kernel 開頭呼叫：PDL 啟動時等前一個 kernel（沒有 PDL 時是空指令）
__device__ __forceinline__ void gdep_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
// 等完前一個 kernel 之後就放行後繼（ed = early(…)；false 時同 gdep_wait，放行是 block 結束）
__device__ __forceinline__ void gdep_wait_go(bool ed) {
    gdep_wait();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (ed) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
static inline bool early(unsigned bit) { return g_pdl && pdl_early(bit); } // host：這類 kernel 要不要提早放行（pdl_early.cuh）

template <typename... KArgs, typename... Args>
static inline int launch(kops_stream s, dim3 g, dim3 b, size_t smem, void (*k)(KArgs...), Args &&...args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g;
    cfg.blockDim = b;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cudaLaunchAttribute at[1];
    if (g_pdl) {
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at;
        cfg.numAttrs = 1;
    }
    cudaError_t e = cudaLaunchKernelEx(&cfg, k, std::forward<Args>(args)...);
    if (e != cudaSuccess) return (int)e;
    return (int)cudaGetLastError();
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// block 內加總（所有執行緒都要呼叫；tmp 至少 32 個 float）。結果每個執行緒都拿到
__device__ __forceinline__ float block_sum(float v, float *tmp) {
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) tmp[w] = v;
    __syncthreads();
    float r = lane < nw ? tmp[lane] : 0.0f;
    return warp_sum(r);
}

__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float bf2f(uint16_t u) { return __uint_as_float((uint32_t)u << 16); }
__device__ __forceinline__ float h2f(uint16_t u) { return __half2float(__ushort_as_half(u)); }
__device__ __forceinline__ uint16_t f2h(float f) { return __half_as_ushort(__float2half_rn(f)); }
__device__ __forceinline__ float round_bf16(float f) { return __bfloat162float(__float2bfloat16_rn(f)); }

// kops_w 的第 i 個值
__device__ __forceinline__ float ldw(const kops_w &w, int i) {
    if (w.dt == KOPS_F32) return ((const float *)w.p)[i];
    if (w.dt == KOPS_BF16) return bf2f(((const uint16_t *)w.p)[i]);
    return h2f(((const uint16_t *)w.p)[i]);
}

__device__ __forceinline__ float silu(float x) { return x / (1.0f + __expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

// BF16（f32w：F32）matvec 的啟動（basic.cu；kops_bf16_mv 與 router 用）
int mv_launch(kops_stream s, int nb, int nmat, const kops_mv *mats, int K, const float *x, int ldx, bool f32w);

// 8 個 BF16（16 位元組）→ float
__device__ __forceinline__ void bf8(const uint4 u, float *v) {
    v[0] = bf_lo(u.x); v[1] = bf_hi(u.x); v[2] = bf_lo(u.y); v[3] = bf_hi(u.y);
    v[4] = bf_lo(u.z); v[5] = bf_hi(u.z); v[6] = bf_lo(u.w); v[7] = bf_hi(u.w);
}
// 串流讀（evict-first），權重用
__device__ __forceinline__ uint4 ldcs4(const void *p) { return __ldcs((const uint4 *)p); }

// ---------------------------------------------------------------- FWHT-128
// 正規化 Sylvester Walsh–Hadamard（×1/√128，自反）：warp 的 lane l 持有 128 個元素裡的 4l … 4l + 3。
// 蝶形順序與正規化的位置照 Strata engine 的 warp_fwht128（engine/src/q4lite/q4_sealkv_bw.cu）與 CPU 版 fwht128
// （q4_moe_cpu.cpp）：跨度 h = 1、2（暫存器內）、4 … 64（shuffle），每對 (a, b) → (a + b, a − b)，最後才 × 1/√128。
// 加減用 __fadd_rn / __fsub_rn：融合進前一個運算的 kernel 裡也不會被編譯器併成 FMA（與獨立的 kops_fwht128 逐位元相同）。
//
// 以下函式改寫自 Strata（https://github.com/Niko1221/Strata），依 MIT License：
//   MIT License
//   Copyright (c) 2026 Niko1221 and the Strata contributors
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
//   files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
//   modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software
//   is furnished to do so, subject to the following conditions:
//   The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
//   OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
//   LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
//   CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
constexpr float FWHT_NORM = 0.08838834764831845f; // 1 / √128
__device__ __forceinline__ void fwht128_warp(float v[4], int lane) {
    { const float a = v[0], b = v[1]; v[0] = __fadd_rn(a, b); v[1] = __fsub_rn(a, b); }
    { const float a = v[2], b = v[3]; v[2] = __fadd_rn(a, b); v[3] = __fsub_rn(a, b); }
    { const float a = v[0], b = v[2]; v[0] = __fadd_rn(a, b); v[2] = __fsub_rn(a, b); }
    { const float a = v[1], b = v[3]; v[1] = __fadd_rn(a, b); v[3] = __fsub_rn(a, b); }
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o = __shfl_xor_sync(0xffffffffu, v[k], mask);
            v[k] = hi ? __fsub_rn(o, v[k]) : __fadd_rn(v[k], o);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = __fmul_rn(v[k], FWHT_NORM);
}

// 量化好的輸出（kops_qx）：kq 的三片 int8（kq_qact.cuh 的 kq_qx_put4；整個 warp 都要呼叫，前、後 16 個 lane 各一組 64）。
// o = 這個 lane 第一個值的位置（列·K + k）
__device__ __forceinline__ void qx_put4(const kops_qx &q, const float v[4], int lane, size_t o) {
    kq_qx_put4(v, lane, q.q[0], q.q[1], q.q[2], q.xs, o);
}
// 第 r 列起的 kops_qx（一列 K 個值）
__device__ __forceinline__ kops_qx qx_row(const kops_qx &q, size_t r, int K) {
    kops_qx o = q;
    if (q.xs) {
        for (int i = 0; i < 3; i++) o.q[i] += r * K;
        o.xs += r * (K / 64);
    }
    return o;
}
static inline kops_qx qx_arg(const kops_qx *p) { return p ? *p : kops_qx{}; } // host：NULL → 全 NULL（不寫）

// RoPE（rotate_half、前 64 維、theta 1e7）：第 d 對（d < 32）的 (cos, sin)，位置 pos。
// v1.8.0：f = pow(theta, −2d/64)·pos；這裡用 FP64 算角度再轉 float（位置大時 float 的 f·pos 誤差大）
__device__ __forceinline__ void rope_cs(int d, int pos, float &c, float &s) {
    const double inv = exp2(-(double)(2 * d) / 64.0 * 23.253496664211536); // log2(1e7)
    const double f = inv * (double)pos;
    double sd, cd;
    sincos(f, &sd, &cd);
    c = (float)cd;
    s = (float)sd;
}

} // namespace kops

#define KOPS_NB_SWITCH(nb, F)                                                                                                     \
    switch (nb) {                                                                                                                 \
    case 1: return F(1); case 2: return F(2); case 3: return F(3); case 4: return F(4);                                           \
    case 5: return F(5); case 6: return F(6); case 7: return F(7); case 8: return F(8);                                           \
    default: return (int)cudaErrorInvalidValue;                                                                                    \
    }
