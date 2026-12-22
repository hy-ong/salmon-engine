// kpf：chunked Gated DeltaNet prefill（見 kpf_gdn.h）。算式同 src/cuda/kops/gdn.cu（conv1d + SiLU、la / β、q / k 無權重 RMSNorm、
// delta rule 遞迴、gated RMSNorm），遞迴改成 chunk 64 的 WY 形式（qwental kernels/gdn.metal 的 gdn_prep / gdn_scan）。
//
// 一個序列的一個 value head 一個 block（8 warp；grid = 32 × 序列數），warp w 負責 dv 的第 16w … 16w + 15 列。狀態以轉置 Sᵀ [dv][dk] 存在 mma 的累加器裡
// （每個執行緒 64 個 float），所以 Sᵀ 可以直接當下一個 mma 的 A 運算元（累加器 → FP16 A fragment 不必搬動），
// 三個與狀態有關的乘積都是「dv 列 × token / dk 欄」：
//   Rᵀ = (Vᵀ − Sᵀ Kᵀ diag(γ)) diag(β)、Oᵀ = Sᵀ Qᵀ diag(γ)、Δᵀ = Rᵀ Xᵀ、Oᵀ += Δᵀ Aᵀ、Sᵀ ← γ_C Sᵀ + (Δᵀ diag(γ_C/γ)) K
// warp 之間只共用 shared memory 裡的 Q、K、V、X、A（每個 chunk 重算），不必互相加總（gated RMSNorm 的平方和除外）。
// 記憶體：DRAM 閒著的計算期間先把下一個 chunk 的 raw q / k / v、a / b 與這個 chunk 的 z 預取到 L2（cp.async.bulk.prefetch），
// raw q 在上一個 chunk 的尾巴就讀進暫存器。
// 精度：會影響狀態的乘積（KKᵀ → L → X、Sᵀ Kᵀ、Rᵀ Xᵀ、狀態更新 Δ̃ᵀ K）都拆成 FP16 hi + lo（x = hi + lo，lo = f16(x − hi)），
// 做 lo·hi、hi·lo、hi·hi 三次 mma（同 Strata q4_gdn_tc.cuh，約 3xTF32 的精度）：V − S·K 有相消，只用 FP16 時 prefill 跟逐 token 的
// decode 差太多。Sᵀ、R、Δ 先乘上每個 warp 的 2 的冪次（max|x| 落在 [2^14, 2^15)，lo 不會變成次正規數），乘完再除回來。
// 只影響輸出的乘積（Sᵀ Qᵀ 兩次、QKᵀ → A、Δᵀ Aᵀ 一次）：輸出之後本來就轉 FP16 給 out_proj。累加、V、衰減、β、三角求逆、狀態都是 FP32。
// V（FP32）不放 shared memory：先寫進 gy 這個 chunk 的列（之後才被輸出蓋掉），空出來的位置放 K、X 的 lo。
#include "kpf_gdn.h"
#include "../kops/common.cuh"
#include "q4mm.cuh"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdio.h>

namespace kgdn {

constexpr int KH = 16, VH = 32, DK = 128, DV = 128, C = 8192, NZ = 4096, CH = 64, NT = 256; // Qwen4（同 kops.h 的 KOPS_LIN_*）
constexpr int GV = VH / KH; // value head hv 用 key head hv / GV（HF 順序，同 kops/gdn.cu）
constexpr float EPS = 1e-6f;

// shared memory（位元組）：Q、K（hi）FP16 [64][128]；L → X（FP32 [64][LS]，列距 68 讓分塊求逆的 float4 讀取不撞 bank）；
// K 的 lo FP16 [64][128]、X 的 lo FP16 [64][64]；X、A FP16 [64][64]（X 的位置在求逆時先放 FP32 的暫存 T）；G、β、γ、e^{G_C − G} [64]。
// gated RMSNorm 的部分和借用 Q 的位置。
constexpr int LS = 68;
constexpr int OQ = 0, OK = 16384, OL = 32768, OKL = OL + CH * LS * 4, OXL = OKL + 16384, OX = OKL + 32768, OA = OX + 8192, OG = OA + 8192,
              OB = OG + 256, OGM = OB + 256, OF = OGM + 256, SMEM = OF + 256;
static_assert(SMEM <= 101376, "smem");
// NG（qo 不是 NULL 的序列，kpf_gdn 選用）：gy 完全不讀不寫。V 留在暫存器（conv 的版面），chunk 內之後經 sL 分兩半轉成累加器的版面；
// 輸出 y 放 sY [64][YS] FP32（借 K、L 的位置）直接量化。值與舊寫法逐位元相同（只是不經過 global）。
constexpr int FL_NG = 64, YS = 132;
static_assert(OK + CH * YS * 4 <= OKL, "sY");
static_assert(CH * LS * 4 >= CH * 64 * 4, "sV");

__device__ __forceinline__ void gdep_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}
__device__ __forceinline__ float ldw(const kops_w &w, int i) {
    if (w.dt == KOPS_F32) return ((const float *)w.p)[i];
    const uint16_t u = ((const uint16_t *)w.p)[i];
    if (w.dt == KOPS_BF16) return __uint_as_float((uint32_t)u << 16);
    return __half2float(__ushort_as_half(u));
}
// 快速除法（kops 是 IEEE 除法；差 ≤ 2 ulp）
__device__ __forceinline__ float sigm(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }
__device__ __forceinline__ float silu(float x) { return __fdividef(x, 1.0f + __expf(-x)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ uint32_t pk(float lo, float hi) {
    __half2 h = __floats2half2_rn(lo, hi);
    return *(uint32_t *)&h;
}
// 交錯（XOR）排列：一列 16 個（[64][128]）或 8 個（[64][64]）16 位元組的段，段號 ^ (列 & 7)，ldmatrix 不會撞 bank
__device__ __forceinline__ uint32_t sw128(int row, int seg) { return row * 256 + ((seg ^ (row & 7)) << 4); }
__device__ __forceinline__ uint32_t sw64(int row, int seg) { return row * 128 + ((seg ^ (row & 7)) << 4); }

__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a));
}
// asm volatile 的讀取：編譯器不會把它往後挪到用的地方（預取到暫存器要真的提早送出）
__device__ __forceinline__ float4 ldv4(const void *p) {
    float4 v;
    asm volatile("ld.global.nc.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}
__device__ __forceinline__ uint2 ldv2(const void *p) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ float ldf(const void *p) {
    float v;
    asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ uint32_t ldh(const void *p) {
    unsigned short v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
// L2 預取（不佔暫存器）：位址 16 位元組對齊、長度 16 的倍數
__device__ __forceinline__ void pf_l2(const void *p, uint32_t bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mma(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// 兩個相鄰 n-tile 的累加器（m16 × n16）→ k16 的 A fragment
__device__ __forceinline__ void acc2a(const float *c0, const float *c1, uint32_t *a) {
    a[0] = pk(c0[0], c0[1]); a[1] = pk(c0[2], c0[3]); a[2] = pk(c1[0], c1[1]); a[3] = pk(c1[2], c1[3]);
}
// x0、x1 → FP16 hi（x0 在低半）與 lo = f16(x − hi)（x − hi 在 FP32 是精確的）
__device__ __forceinline__ void split2(float x0, float x1, uint32_t &hi, uint32_t &lo) {
    const __half2 h = __floats2half2_rn(x0, x1);
    const float2 f = __half22float2(h);
    const __half2 l = __floats2half2_rn(x0 - f.x, x1 - f.y);
    hi = *(const uint32_t *)&h;
    lo = *(const uint32_t *)&l;
}
// 同 acc2a，先乘 sc 再拆 hi / lo
__device__ __forceinline__ void acc2a_s(const float *c0, const float *c1, float sc, uint32_t *ah, uint32_t *al) {
    split2(c0[0] * sc, c0[1] * sc, ah[0], al[0]); split2(c0[2] * sc, c0[3] * sc, ah[1], al[1]);
    split2(c1[0] * sc, c1[1] * sc, ah[2], al[2]); split2(c1[2] * sc, c1[3] * sc, ah[3], al[3]);
}
// warp 的 2 的冪次 scale：m = 這個執行緒的 max|x| → 2^e，warp 的 max·2^e ∈ [2^14, 2^15)（hi ≤ 65504、lo 是正規數）
__device__ __forceinline__ float wscale(float m) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (!(m > 0.0f) || m > 3.0e38f) return 1.0f;
    int e;
    frexpf(m, &e); // m = f·2^e，f ∈ [0.5, 1)
    return ldexpf(1.0f, 15 - e);
}
// 三次 mma：(ah + al)·(bh + bl) 去掉 lo·lo，小的項先加
__device__ __forceinline__ void mma3(float *c, const uint32_t *ah, const uint32_t *al, uint32_t bh0, uint32_t bh1, uint32_t bl0, uint32_t bl1) {
    mma(c, al, bh0, bh1);
    mma(c, ah, bl0, bl1);
    mma(c, ah, bh0, bh1);
}

// ---------------------------------------------------------------- conv-in 的小工具。lane：通道 4·lane … 4·lane + 3；warp w：chunk 內
// token 8w … 8w + 7，要讀 raw 的第 8w − 3 … 8w + 7 列（第 −3 … −1 列來自 conv_st，≥ T 的是 0）。ARR：0 q、1 k、2 v
template <int ARR> __device__ __forceinline__ int conv_ch(int hk, int hv, int lane) {
    return (ARR == 0 ? hk * DK : ARR == 1 ? KH * DK + hk * DK : 2 * KH * DK + hv * DV) + 4 * lane;
}
// 讀進來的 raw 先原樣放在暫存器（FP32：float4、FP16：uint2），用到時才轉，讀取不必等
template <bool IN16> struct Raw { float4 v; };
template <> struct Raw<true> { uint2 v; };
__device__ __forceinline__ float4 f4(const Raw<false> &r) { return r.v; }
__device__ __forceinline__ float4 f4(const Raw<true> &r) {
    const float2 a = __half22float2(*(const __half2 *)&r.v.x), b = __half22float2(*(const __half2 *)&r.v.y);
    return make_float4(a.x, a.y, b.x, b.y);
}
template <bool IN16>
__device__ __forceinline__ void ld_raw(Raw<IN16> *x, const void *__restrict__ qkv, const float *__restrict__ cst, int T, int t0, int w,
                                       int ch) {
#pragma unroll
    for (int m = 0; m < 11; m++) {
        const int r = t0 + 8 * w - 3 + m;
        // 不分支：r < 0 時指向 conv_st（FP32），r ≥ T 時不讀（0）
        const bool old = r < 0, ok = r < T;
        const float *po = cst + (size_t)(old ? 3 + r : 0) * C + ch;
        if (IN16) {
            uint2 u = make_uint2(0, 0);
            const uint2 *pn = (const uint2 *)((const __half *)qkv + (size_t)(old ? 0 : r) * C + ch);
            if (old) {
                const float4 f = *(const float4 *)po;
                u = make_uint2(pk(f.x, f.y), pk(f.z, f.w)); // 舊的 conv 狀態是 FP32（來自 FP16 的輸入時可以精確表示）
            } else if (ok) u = ldv2(pn);
            ((uint2 *)x)[m] = u;
        } else {
            const float4 *pp = old ? (const float4 *)po : (const float4 *)((const float *)qkv + (size_t)(old ? 0 : r) * C + ch);
            float4 f = make_float4(0, 0, 0, 0);
            if (ok) f = ldv4(pp);
            ((float4 *)x)[m] = f;
        }
    }
}
// conv1d + SiLU（同 kops：out_t = Σ_j w_j·x_{t−3+j}），q / k 再做 L2 正規化（q 另乘 1/√128）→ FP16；v → FP32
template <int ARR, bool IN16, bool NG = false>
__device__ __forceinline__ void conv_st(const Raw<IN16> *x, const kops_w &cw, int ch, int T, int t0, int w, int lane, unsigned char *sm,
                                        float *vg, float (*vr)[4] = nullptr) {
    float wt[4][4];
#pragma unroll
    for (int cc = 0; cc < 4; cc++)
#pragma unroll
        for (int j = 0; j < 4; j++) wt[cc][j] = ldw(cw, (ch + cc) * 4 + j);
#pragma unroll
    for (int u = 0; u < 8; u++) {
        const int tt = 8 * w + u;
        const bool ok = t0 + tt < T;
        float y[4];
#pragma unroll
        for (int cc = 0; cc < 4; cc++) {
            float s = 0;
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float4 v = f4(x[u + j]);
                s = fmaf(wt[cc][j], cc == 0 ? v.x : cc == 1 ? v.y : cc == 2 ? v.z : v.w, s);
            }
            y[cc] = ok ? silu(s) : 0.0f;
        }
        if (ARR < 2) {
            // Strata（同 kops/gdn.cu）：L2 正規化 x·rsqrt(Σx² + 1e-6)，q 另乘 1/√128
            const float r = rsqrtf(warp_sum(y[0] * y[0] + y[1] * y[1] + y[2] * y[2] + y[3] * y[3]) + EPS);
            const float sc = ARR == 0 ? r * rsqrtf((float)DK) : r;
            const uint32_t o = sw128(tt, lane >> 1) + (lane & 1) * 8;
            if (ARR == 0) {
                *(uint2 *)(sm + OQ + o) = make_uint2(pk(y[0] * sc, y[1] * sc), pk(y[2] * sc, y[3] * sc));
            } else {
                uint32_t h0, l0, h1, l1;
                split2(y[0] * sc, y[1] * sc, h0, l0);
                split2(y[2] * sc, y[3] * sc, h1, l1);
                *(uint2 *)(sm + OK + o) = make_uint2(h0, h1);
                *(uint2 *)(sm + OKL + o) = make_uint2(l0, l1);
            }
        } else if (NG) {
#pragma unroll
            for (int cc = 0; cc < 4; cc++) vr[u][cc] = y[cc]; // t ≥ T 時是 0（同舊寫法讀 gy 時的 0）
        } else if (ok) {
            *(float4 *)(vg + (size_t)(t0 + tt) * NZ + 4 * lane) = make_float4(y[0], y[1], y[2], y[3]);
        }
    }
}

#ifdef KGDN_PROF // 量測用：block 0 的執行緒 0 記錄每個階段的 clock
#define PT(k) do { if (tid == 0 && blockIdx.x == 0) { const long long n_ = clock64(); pt[k] += n_ - plast; plast = n_; } } while (0)
#else
#define PT(k) do {} while (0)
#endif
// 一次 launch 的序列（最多 GB 個：kernel 參數 ≤ 4 KB）。blockIdx.y = 序列
constexpr int GB = 16;
struct Seqs {
    kpf_gdn_seq q[GB];
};

// ---------------------------------------------------------------- 主 kernel：grid VH（value head）× 序列數，256 執行緒
template <int MODE, int FL> // FL：KPF_GDN_IN16
__global__ void __launch_bounds__(NT, 1) k_gdn_pf(const __grid_constant__ Seqs P, int ldab, kops_w cw, const float *__restrict__ An,
                                                  kops_w dtb, kops_w nw) {
    constexpr bool H16 = false, IN16 = FL & KPF_GDN_IN16, NG = FL & FL_NG; // gy 一定是 FP32（這個 chunk 的 V 暫放在 gy）
    const kpf_gdn_seq &Q = P.q[blockIdx.y];
    const int T = Q.T;
    const void *__restrict__ qkv = Q.qkv, *__restrict__ z = Q.z;
    const float *__restrict__ a = Q.a, *__restrict__ b = Q.b, *__restrict__ cst = Q.conv_st;
    float *__restrict__ S = Q.S;
    void *__restrict__ gy = Q.gy;
    const kpf_gdn_snap &sn = Q.sn;
    const kpf_gdn_qout &qo = Q.qo;
    gdep_wait();
    extern __shared__ __align__(128) unsigned char sm[];
    const int hv = blockIdx.x, hk = hv / GV, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, q = lane & 3;
    const uint32_t sb = (uint32_t)__cvta_generic_to_shared(sm);
    float *sL = (float *)(sm + OL), *sG = (float *)(sm + OG), *sBe = (float *)(sm + OB),
          *sGm = (float *)(sm + OGM), *sF = (float *)(sm + OF);
    float *part = (float *)(sm + OQ), *srs = part + 8 * CH;
    const int d0 = w * 16;
    float *Sh = S + (size_t)hv * DK * DV;
    float *vg = (float *)gy + (size_t)hv * DV; // 這個 head 的 V（FP32），放在 gy 這個 chunk 的列
    // Sᵀ 的 fragment：st[nt][e] = S[dk = 8nt + 2q + (e & 1)][dv = d0 + g + 8·(e ≥ 2)]
    float st[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; nt++)
#pragma unroll
        for (int e = 0; e < 4; e++) st[nt][e] = Sh[(size_t)(8 * nt + 2 * q + (e & 1)) * DV + d0 + g + (e >> 1) * 8];
    const float nw0 = ldw(nw, d0 + g), nw1 = ldw(nw, d0 + g + 8);
    const float Ah = An[hv], dth = ldw(dtb, hv);
    const int nch = (T + CH - 1) / CH;
    const int chq = conv_ch<0>(hk, hv, lane), chk = conv_ch<1>(hk, hv, lane), chv = conv_ch<2>(hk, hv, lane);
    Raw<IN16> xa[11], xb[11];
    if (MODE & 1) ld_raw<IN16>(xa, qkv, cst, T, 0, w, chq);

#ifdef KGDN_PROF
    long long pt[16] = {}, plast = clock64();
#endif
#pragma unroll 1
    for (int c = 0; c < nch; c++) {
        const int t0 = c * CH;
        float vr[8][4]; // NG：這個 warp 的 8 個 token × 這個 lane 的 4 個 v 通道
        __syncthreads(); // 上一個 chunk 讀完 shared memory
        PT(0);
        // ---------------------------------------------------------------- 1. conv1d + SiLU、q / k 正規化、la / β / G
        if (MODE & 1) {
            // 三個陣列的 raw 讀取錯開：q 在上一個 chunk 的尾巴就先讀了，處理 q 的時候 k 在路上，處理 k 的時候 v 在路上
            ld_raw<IN16>(xb, qkv, cst, T, t0, w, chk);
            conv_st<0, IN16>(xa, cw, chq, T, t0, w, lane, sm, vg);
            PT(6);
            ld_raw<IN16>(xa, qkv, cst, T, t0, w, chv);
            conv_st<1, IN16>(xb, cw, chk, T, t0, w, lane, sm, vg);
            PT(7);
            conv_st<2, IN16, NG>(xa, cw, chv, T, t0, w, lane, sm, vg, vr);
            PT(8);
            if (w == 0) {
                float la[2], be[2];
#pragma unroll
                for (int e = 0; e < 2; e++) {
                    const int t = t0 + 2 * lane + e;
                    la[e] = 0; be[e] = 0;
                    if (t < T) {
                        const float xa = a[(size_t)t * ldab + hv] + dth;
                        la[e] = Ah * (xa > 20.0f ? xa : log1pf(expf(xa)));
                        be[e] = sigm(b[(size_t)t * ldab + hv]);
                    }
                }
                float s = la[0] + la[1];
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const float v = __shfl_up_sync(0xffffffffu, s, o);
                    if (lane >= o) s += v;
                }
                const float G0 = s - la[1];
                sG[2 * lane] = G0; sG[2 * lane + 1] = s;
                sGm[2 * lane] = __expf(G0); sGm[2 * lane + 1] = __expf(s);
                sBe[2 * lane] = be[0]; sBe[2 * lane + 1] = be[1];
                const float GCw = __shfl_sync(0xffffffffu, s, 31);
                sF[2 * lane] = __expf(GCw - G0); sF[2 * lane + 1] = __expf(GCw - s);
            }
        }
        PT(9);
        __syncthreads();
        PT(1);
        // DRAM 在 chunk 內 / chunk 間的計算期間沒事做：先把下一個 chunk 的 raw q / k / v（67 列 × 3）與這個 chunk 的 z 預取到 L2，
        // 之後 conv-in 與 out 讀的時候大多命中 L2
        {
            constexpr uint32_t EB = IN16 ? 2 : 4;
            if (tid < 201 && c + 1 < nch) {
                const int arr = tid / 67, r = t0 + CH - 3 + tid % 67;
                const int cb = arr == 0 ? conv_ch<0>(hk, hv, 0) : arr == 1 ? conv_ch<1>(hk, hv, 0) : conv_ch<2>(hk, hv, 0);
                if (r < T) pf_l2((const char *)qkv + ((size_t)r * C + cb) * EB, DK * EB);
            }
            if (tid == 255 && c + 1 < nch) { // 下一個 chunk 的 a、b 列（連續的 64·ldab 個 float）
                const int r0 = t0 + CH, n = min(CH, T - r0);
                pf_l2(a + (size_t)r0 * ldab, (uint32_t)(n * ldab * 4) & ~15u);
                pf_l2(b + (size_t)r0 * ldab, (uint32_t)(n * ldab * 4) & ~15u);
            }
            if (tid >= 192 && (MODE & 8)) {
                const int r = t0 + (tid - 192);
                if (r < T) pf_l2((const char *)z + ((size_t)r * NZ + hv * DV) * EB, DV * EB);
            }
        }
        const float GC = sG[CH - 1], gC = sGm[CH - 1];

        // ---------------------------------------------------------------- 2. chunk 內：KKᵀ、QKᵀ → L（FP32）、A（FP16）；X = (I + L)⁻¹；K̃
        if (MODE & 2) {
            const int mt = w & 3, nh = w >> 2, imax = 16 * mt + 15;
            float kk[4][4], qk[4][4];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int e = 0; e < 4; e++) kk[i][e] = qk[i][e] = 0;
#pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                uint32_t aK[4], aKl[4], aQ[4];
                const int ar = 16 * mt + (lane & 7) + ((lane >> 3) & 1) * 8, as = 2 * ks + (lane >> 4);
                ldsm4(sb + OK + sw128(ar, as), aK[0], aK[1], aK[2], aK[3]);
                ldsm4(sb + OKL + sw128(ar, as), aKl[0], aKl[1], aKl[2], aKl[3]);
                ldsm4(sb + OQ + sw128(ar, as), aQ[0], aQ[1], aQ[2], aQ[3]);
#pragma unroll
                for (int p = 0; p < 2; p++) {
                    const int nt0 = 4 * nh + 2 * p;
                    if (8 * nt0 > imax) continue;
                    uint32_t b0, b1, b2, b3, c0, c1, c2, c3;
                    const uint32_t ob = sw128(8 * nt0 + (lane & 7) + ((lane >> 4) << 3), 2 * ks + ((lane >> 3) & 1));
                    ldsm4(sb + OK + ob, b0, b1, b2, b3);
                    ldsm4(sb + OKL + ob, c0, c1, c2, c3);
                    mma3(kk[2 * p], aK, aKl, b0, b1, c0, c1); mma3(kk[2 * p + 1], aK, aKl, b2, b3, c2, c3);
                    mma(qk[2 * p], aQ, b0, b1); mma(qk[2 * p + 1], aQ, b2, b3);
                }
            }
#pragma unroll
            for (int p2 = 0; p2 < 4; p2++) {
                const int nt = 4 * nh + p2;
                if (8 * nt > imax) continue;
#pragma unroll
                for (int hh = 0; hh < 2; hh++) {
                    const int i = 16 * mt + g + 8 * hh, j = 8 * nt + 2 * q;
                    const float Gi = sG[i], bi = sBe[i];
                    const float e0 = j <= i ? __expf(Gi - sG[j]) : 0.0f, e1 = j + 1 <= i ? __expf(Gi - sG[j + 1]) : 0.0f;
                    float2 lv;
                    lv.x = j < i ? bi * kk[p2][2 * hh] * e0 : 0.0f;
                    lv.y = j + 1 < i ? bi * kk[p2][2 * hh + 1] * e1 : 0.0f;
                    *(float2 *)(sL + i * LS + j) = lv;
                    *(uint32_t *)(sm + OA + sw64(i, j >> 3) + (j & 7) * 2) = pk(qk[p2][2 * hh] * e0, qk[p2][2 * hh + 1] * e1);
                }
            }
            __syncthreads();
            PT(10);
            // 三角求逆（FP32）：對角 16×16 塊每個執行緒解一欄（前代），再逐塊列 X_ij = −X_ii Σ_{k=j}^{i−1} L_ik X_kj
            {
                const int bb = tid >> 4, cc = tid & 15;
                float *Lb = sL + (16 * bb) * LS + 16 * bb;
                if (tid < 64) {
                    float x[16];
#pragma unroll
                    for (int i = 0; i < 16; i++) {
                        float s0 = i == cc ? 1.0f : 0.0f, s1 = 0.0f;
#pragma unroll
                        for (int j4 = 0; j4 < 16; j4 += 4) {
                            if (j4 >= i) break;
                            const float4 l = *(const float4 *)(Lb + i * LS + j4);
                            s0 = fmaf(-l.x, x[j4], s0);
                            if (j4 + 1 < i) s1 = fmaf(-l.y, x[j4 + 1], s1);
                            if (j4 + 2 < i) s0 = fmaf(-l.z, x[j4 + 2], s0);
                            if (j4 + 3 < i) s1 = fmaf(-l.w, x[j4 + 3], s1);
                        }
                        x[i] = s0 + s1;
                    }
                    __syncwarp(); // 同一個 warp 的兩個塊都讀完才寫（tid < 64 = warp 0、1，各自兩個塊）
#pragma unroll
                    for (int i = 0; i < 16; i++) Lb[i * LS + cc] = x[i];
                }
                __syncthreads();
                PT(11);
                // 執行緒 (bj, r, cg)：第 bi 塊列、第 bj 塊欄的第 r 列、第 4cg … 4cg + 3 欄（warp = 8 列 × 4 組；float4 讀取）
                float *Tm = (float *)(sm + OX);
                const int tb = tid >> 6, r = (tid >> 2) & 15, cg = tid & 3;
#pragma unroll
                for (int bi = 1; bi < 4; bi++) {
                    if (tb < bi) {
                        float4 acc = make_float4(0, 0, 0, 0);
                        for (int bk = tb; bk < bi; bk++) {
                            const float *Li = sL + (16 * bi + r) * LS + 16 * bk, *Xk = sL + (16 * bk) * LS + 16 * tb + 4 * cg;
#pragma unroll
                            for (int m4 = 0; m4 < 16; m4 += 4) {
                                const float4 l = *(const float4 *)(Li + m4);
                                const float lv[4] = {l.x, l.y, l.z, l.w};
#pragma unroll
                                for (int u = 0; u < 4; u++) {
                                    const float4 xv = *(const float4 *)(Xk + (m4 + u) * LS);
                                    acc.x = fmaf(lv[u], xv.x, acc.x); acc.y = fmaf(lv[u], xv.y, acc.y);
                                    acc.z = fmaf(lv[u], xv.z, acc.z); acc.w = fmaf(lv[u], xv.w, acc.w);
                                }
                            }
                        }
                        *(float4 *)(Tm + tb * 256 + r * 16 + 4 * cg) = acc;
                    }
                    __syncthreads();
                    if (tb < bi) {
                        const float *Xi = sL + (16 * bi + r) * LS + 16 * bi, *Tb = Tm + tb * 256 + 4 * cg;
                        float4 acc = make_float4(0, 0, 0, 0);
#pragma unroll
                        for (int m4 = 0; m4 < 16; m4 += 4) {
                            const float4 l = *(const float4 *)(Xi + m4);
                            const float lv[4] = {l.x, l.y, l.z, l.w};
#pragma unroll
                            for (int u = 0; u < 4; u++) {
                                const float4 tv = *(const float4 *)(Tb + (m4 + u) * 16);
                                acc.x = fmaf(lv[u], tv.x, acc.x); acc.y = fmaf(lv[u], tv.y, acc.y);
                                acc.z = fmaf(lv[u], tv.z, acc.z); acc.w = fmaf(lv[u], tv.w, acc.w);
                            }
                        }
                        *(float4 *)(sL + (16 * bi + r) * LS + 16 * tb + 4 * cg) = make_float4(-acc.x, -acc.y, -acc.z, -acc.w);
                    }
                    __syncthreads();
                }
                PT(12);
            }
            // X → FP16；只有下三角的塊（含對角塊）會被讀
#pragma unroll 2
            for (int idx = tid; idx < CH * CH / 2; idx += NT) {
                const int i = idx >> 5, j = (idx & 31) * 2;
                if ((j >> 4) > (i >> 4)) continue;
                const float2 v = *(const float2 *)(sL + i * LS + j);
                uint32_t h, l;
                split2(v.x, v.y, h, l);
                *(uint32_t *)(sm + OX + sw64(i, j >> 3) + (j & 7) * 2) = h;
                *(uint32_t *)(sm + OXL + sw64(i, j >> 3) + (j & 7) * 2) = l;
            }
            __syncthreads();
            PT(13);
        }

        PT(2);
        // NG：V 經 sL（chunk 內之後沒人用）分兩半轉成累加器版面：先 v 通道 0–63（lane 0–15 寫、warp 0–3 讀），再 64–127
        float vv[8][4];
        if constexpr (NG) {
            float *sV = sL;
#pragma unroll
            for (int ph = 0; ph < 2; ph++) {
                if ((lane >> 4) == ph)
#pragma unroll
                    for (int u = 0; u < 8; u++)
                        *(float4 *)(sV + (8 * w + u) * LS + 4 * lane - 64 * ph) = make_float4(vr[u][0], vr[u][1], vr[u][2], vr[u][3]);
                __syncthreads();
                if ((w >> 2) == ph)
#pragma unroll
                    for (int nt = 0; nt < 8; nt++)
#pragma unroll
                        for (int e = 0; e < 4; e++) vv[nt][e] = sV[(8 * nt + 2 * q + (e & 1)) * LS + d0 - 64 * ph + g + (e >> 1) * 8];
                if (ph == 0) __syncthreads(); // 第二半要蓋掉 sV（第二半讀完到下一次寫 sL／sY 之間還有同步）
            }
        }
        // ---------------------------------------------------------------- 3. 與狀態有關的部分
        float accR[8][4], accO[8][4];
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
            for (int e = 0; e < 4; e++) accR[i][e] = accO[i][e] = 0;
        if (MODE & 4) { // Sᵀ Kᵀ（三次）、Sᵀ Qᵀ（兩次：Q 沒有 lo）；Sᵀ 先乘 sA
            float m = 0;
#pragma unroll
            for (int nt = 0; nt < 16; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) m = fmaxf(m, fabsf(st[nt][e]));
            const float sA = wscale(m), iA = 1.0f / sA;
#pragma unroll
            for (int ks = 0; ks < 8; ks++) {
                uint32_t aS[4], aSl[4];
                acc2a_s(st[2 * ks], st[2 * ks + 1], sA, aS, aSl);
#pragma unroll
                for (int p = 0; p < 4; p++) {
                    const uint32_t off = sw128(16 * p + (lane & 7) + ((lane >> 4) << 3), 2 * ks + ((lane >> 3) & 1));
                    uint32_t b0, b1, b2, b3, c0, c1, c2, c3;
                    ldsm4(sb + OK + off, b0, b1, b2, b3);
                    ldsm4(sb + OKL + off, c0, c1, c2, c3);
                    mma3(accR[2 * p], aS, aSl, b0, b1, c0, c1); mma3(accR[2 * p + 1], aS, aSl, b2, b3, c2, c3);
                    ldsm4(sb + OQ + off, b0, b1, b2, b3);
                    mma(accO[2 * p], aSl, b0, b1); mma(accO[2 * p], aS, b0, b1);
                    mma(accO[2 * p + 1], aSl, b2, b3); mma(accO[2 * p + 1], aS, b2, b3);
                }
            }
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int e = 0; e < 4; e++) accR[i][e] *= iA, accO[i][e] *= iA;
        }
        // Rᵀ[d][j] = β_j (V[j][d] − γ_j (Sᵀ Kᵀ)[d][j])、Oᵀ *= γ
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int j = 8 * nt + 2 * q + (e & 1), d = d0 + g + (e >> 1) * 8;
                const float gm = sGm[j], v_ = NG ? vv[nt][e] : t0 + j < T ? vg[(size_t)(t0 + j) * NZ + d] : 0.0f;
                accR[nt][e] = sBe[j] * (v_ - gm * accR[nt][e]);
                accO[nt][e] *= gm;
            }
        float accD[8][4];
#pragma unroll
        for (int i = 0; i < 8; i++)
#pragma unroll
            for (int e = 0; e < 4; e++) accD[i][e] = 0;
        uint32_t dA[4][4];
        if (MODE & 2) { // Δᵀ = Rᵀ Xᵀ（三次，Rᵀ 先乘 sR）、Oᵀ += Δᵀ Aᵀ（一次，Δᵀ 先乘 sD）（X、A 下三角：只算 j 塊 ≤ i 塊）
            float sR, iR, sD, iD;
            {
                float m = 0;
#pragma unroll
                for (int i = 0; i < 8; i++)
#pragma unroll
                    for (int e = 0; e < 4; e++) m = fmaxf(m, fabsf(accR[i][e]));
                sR = wscale(m), iR = 1.0f / sR;
            }
            {
                uint32_t rA[4][4], rAl[4][4];
#pragma unroll
                for (int kj = 0; kj < 4; kj++) acc2a_s(accR[2 * kj], accR[2 * kj + 1], sR, rA[kj], rAl[kj]);
#pragma unroll
                for (int p = 0; p < 4; p++)
#pragma unroll
                    for (int kj = 0; kj <= p; kj++) {
                        const uint32_t ox = sw64(16 * p + (lane & 7) + ((lane >> 4) << 3), 2 * kj + ((lane >> 3) & 1));
                        uint32_t b0, b1, b2, b3, c0, c1, c2, c3;
                        ldsm4(sb + OX + ox, b0, b1, b2, b3);
                        ldsm4(sb + OXL + ox, c0, c1, c2, c3);
                        mma3(accD[2 * p], rA[kj], rAl[kj], b0, b1, c0, c1); mma3(accD[2 * p + 1], rA[kj], rAl[kj], b2, b3, c2, c3);
                    }
            }
            {
                float m = 0;
#pragma unroll
                for (int i = 0; i < 8; i++)
#pragma unroll
                    for (int e = 0; e < 4; e++) { accD[i][e] *= iR; m = fmaxf(m, fabsf(accD[i][e])); }
                sD = wscale(m), iD = 1.0f / sD;
            }
#pragma unroll
            for (int kj = 0; kj < 4; kj++) {
                const float *c0 = accD[2 * kj], *c1 = accD[2 * kj + 1];
                dA[kj][0] = pk(c0[0] * sD, c0[1] * sD); dA[kj][1] = pk(c0[2] * sD, c0[3] * sD);
                dA[kj][2] = pk(c1[0] * sD, c1[1] * sD); dA[kj][3] = pk(c1[2] * sD, c1[3] * sD);
            }
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int e = 0; e < 4; e++) accO[i][e] *= sD;
#pragma unroll
            for (int p = 0; p < 4; p++)
#pragma unroll
                for (int kj = 0; kj <= p; kj++) {
                    uint32_t b0, b1, b2, b3;
                    ldsm4(sb + OA + sw64(16 * p + (lane & 7) + ((lane >> 4) << 3), 2 * kj + ((lane >> 3) & 1)), b0, b1, b2, b3);
                    mma(accO[2 * p], dA[kj], b0, b1); mma(accO[2 * p + 1], dA[kj], b2, b3);
                }
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int e = 0; e < 4; e++) accO[i][e] *= iD;
        } else {
#pragma unroll
            for (int i = 0; i < 8; i++)
#pragma unroll
                for (int e = 0; e < 4; e++) accD[i][e] = accR[i][e];
        }
        PT(3);
        // z 先送出去（等它的時間跟狀態更新的 mma 重疊）
        float zz[8][4];
        // NG（G2）：z 改成量化階段的版面（warp w 的 8 個 token、lane 的 4 維）整列讀（float4 / 4 個 half），y 先存 (o·r)·w，量化前再乘 sigmoid(z)（同一個運算順序）
        if constexpr (NG) {
#pragma unroll
            for (int i = 0; i < 8; i++) {
                const int t = t0 + w * 8 + i;
                const size_t o = (size_t)t * NZ + hv * DV + lane * 4;
                float4 f = make_float4(0.f, 0.f, 0.f, 0.f);
                if (t < T) {
                    if (IN16) {
                        const uint2 u = ldv2((const __half *)z + o);
                        const float2 a = __half22float2(*(const __half2 *)&u.x), b = __half22float2(*(const __half2 *)&u.y);
                        f = make_float4(a.x, a.y, b.x, b.y);
                    } else f = ldv4((const float *)z + o);
                }
                zz[i][0] = f.x; zz[i][1] = f.y; zz[i][2] = f.z; zz[i][3] = f.w;
            }
        } else
#pragma unroll
        for (int nt = 0; nt < 8; nt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int t = t0 + 8 * nt + 2 * q + (e & 1);
                const size_t o = (size_t)t * NZ + hv * DV + d0 + g + (e >> 1) * 8;
                zz[nt][e] = !(MODE & 8) || t >= T ? 0.0f
                            : IN16                ? __half2float(__ushort_as_half((unsigned short)ldh((const __half *)z + o)))
                                                  : ldf((const float *)z + o);
            }
        if (MODE & 4) { // Sᵀ ← γ_C Sᵀ + Δᵀ K̃
#pragma unroll
            for (int nt = 0; nt < 16; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) st[nt][e] *= gC;
            // Δᵀ diag(e^{G_C − G_j}) 再乘 K（不必另存 K̃ = diag(e^{G_C − G}) K）；三次，Δ̃ᵀ 先乘 sE（Sᵀ 一起乘，加完再除回來）
            float ff[4][2][2];
            float m = 0;
#pragma unroll
            for (int kj = 0; kj < 4; kj++)
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    ff[kj][h][0] = sF[16 * kj + 8 * h + 2 * q];
                    ff[kj][h][1] = sF[16 * kj + 8 * h + 2 * q + 1];
#pragma unroll
                    for (int u = 0; u < 2; u++)
                        m = fmaxf(m, fmaxf(fabsf(accD[2 * kj + h][u] * ff[kj][h][u]), fabsf(accD[2 * kj + h][2 + u] * ff[kj][h][u])));
                }
            const float sE = wscale(m), iE = 1.0f / sE;
#pragma unroll
            for (int nt = 0; nt < 16; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) st[nt][e] *= sE;
#pragma unroll
            for (int kj = 0; kj < 4; kj++) {
                const float *c0 = accD[2 * kj], *c1 = accD[2 * kj + 1];
                uint32_t eA[4], eAl[4];
                split2(c0[0] * ff[kj][0][0] * sE, c0[1] * ff[kj][0][1] * sE, eA[0], eAl[0]);
                split2(c0[2] * ff[kj][0][0] * sE, c0[3] * ff[kj][0][1] * sE, eA[1], eAl[1]);
                split2(c1[0] * ff[kj][1][0] * sE, c1[1] * ff[kj][1][1] * sE, eA[2], eAl[2]);
                split2(c1[2] * ff[kj][1][0] * sE, c1[3] * ff[kj][1][1] * sE, eA[3], eAl[3]);
#pragma unroll
                for (int p = 0; p < 8; p++) {
                    const uint32_t ok = sw128(16 * kj + (lane & 7) + ((lane >> 3) & 1) * 8, 2 * p + (lane >> 4));
                    uint32_t b0, b1, b2, b3, d0_, d1_, d2_, d3_;
                    ldsm4t(sb + OK + ok, b0, b1, b2, b3);
                    ldsm4t(sb + OKL + ok, d0_, d1_, d2_, d3_);
                    mma3(st[2 * p], eA, eAl, b0, b1, d0_, d1_); mma3(st[2 * p + 1], eA, eAl, b2, b3, d2_, d3_);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 16; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) st[nt][e] *= iE;
        }
        PT(4);
        // 段中檢查點：這個 chunk 之後的狀態（同 kernel 結尾的寫法）
        for (int k = 0; k < sn.n; k++)
            if (sn.q[k] == t0 + CH) {
                float *Dh = sn.S[k] + (size_t)hv * DK * DV;
#pragma unroll
                for (int nt = 0; nt < 16; nt++)
#pragma unroll
                    for (int e = 0; e < 4; e++) Dh[(size_t)(8 * nt + 2 * q + (e & 1)) * DV + d0 + g + (e >> 1) * 8] = st[nt][e];
            }
        // 下一個 chunk 的 raw q 先送出去（跟 out 重疊）
        if ((MODE & 1) && c + 1 < nch) ld_raw<IN16>(xa, qkv, cst, T, t0 + CH, w, chq);

        // ---------------------------------------------------------------- 4. gated RMSNorm：gy = o·rsqrt(mean(o²) + ε)·norm_w·sigmoid(z)
        if (MODE & 8) {
            __syncthreads(); // 別的 warp 可能還在讀 Q（部分和借用 Q 的位置）
#pragma unroll
            for (int nt = 0; nt < 8; nt++) {
                float s0 = accO[nt][0] * accO[nt][0] + accO[nt][2] * accO[nt][2];
                float s1 = accO[nt][1] * accO[nt][1] + accO[nt][3] * accO[nt][3];
#pragma unroll
                for (int o = 4; o < 32; o <<= 1) {
                    s0 += __shfl_xor_sync(0xffffffffu, s0, o);
                    s1 += __shfl_xor_sync(0xffffffffu, s1, o);
                }
                if (g == 0) { part[w * CH + 8 * nt + 2 * q] = s0; part[w * CH + 8 * nt + 2 * q + 1] = s1; }
            }
            __syncthreads();
            if (tid < CH) {
                float s = 0;
#pragma unroll
                for (int k = 0; k < 8; k++) s += part[k * CH + tid];
                srs[tid] = rsqrtf(s / DV + EPS);
            }
            __syncthreads();
            float *sY = (float *)(sm + OK); // NG：y 放 sY（K、L 的位置：狀態更新之後到下一個 chunk 的 conv 之前沒人用）
#pragma unroll
            for (int nt = 0; nt < 8; nt++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    const int i = 8 * nt + 2 * q + (e & 1), t = t0 + i;
                    if (t >= T) continue;
                    const float y = NG ? accO[nt][e] * srs[i] * ((e >> 1) ? nw1 : nw0) : accO[nt][e] * srs[i] * ((e >> 1) ? nw1 : nw0) * sigm(zz[nt][e]);
                    const int dd = d0 + g + (e >> 1) * 8;
                    const size_t o = (size_t)t * NZ + hv * DV + dd;
                    if (NG) sY[i * YS + dd] = y;
                    else if (H16) ((__half *)gy)[o] = __float2half_rn(y);
                    else ((float *)gy)[o] = y;
                }
            if (qo.q1) { // FWHT-128(gy) → 量化（同 q4mm.cu 的 k_qa 的寫法：lane 持有這個 head 128 維的第 4·lane …）。
                // warp w 管第 8w … 8w + 7 個 token，8 個一起做（一次一個時 k_gdn_pf 在 16K 多 8 ms，實測）
                __syncthreads(); // 這個 chunk、這個 head 的 gy 都寫好了
                constexpr int QB = CH / 8;
                const int c0 = hv * DV + (lane >> 4) * 64;
                float v[QB][4];
#pragma unroll
                for (int i = 0; i < QB; i++) {
                    const int t = t0 + w * QB + i;
                    const float4 a4 = t >= T ? make_float4(0.f, 0.f, 0.f, 0.f)
                                      : NG ? *(const float4 *)(sY + (w * QB + i) * YS + lane * 4)
                                           : *(const float4 *)((const float *)gy + (size_t)t * NZ + hv * DV + lane * 4);
                    v[i][0] = a4.x; v[i][1] = a4.y; v[i][2] = a4.z; v[i][3] = a4.w;
                    if (NG) {
#pragma unroll
                        for (int c4 = 0; c4 < 4; c4++) v[i][c4] = v[i][c4] * sigm(zz[i][c4]);
                    }
                }
                if constexpr (!(FL & KPF_GDN_QNR))
#pragma unroll
                    for (int i = 0; i < QB; i++) kops::fwht128_warp(v[i], lane);
#pragma unroll
                for (int i = 0; i < QB; i++) {
                    const int t = t0 + w * QB + i;
                    if (t < T)
                        kq8::qa4m(v[i], lane, qo.q1 + (size_t)t * NZ, qo.q2 ? qo.q2 + (size_t)t * NZ : nullptr, c0, (float2 *)qo.sc + (size_t)t * (NZ / 64) + c0 / 64); // q2 = NULL：單片
                }
            }
        }
        PT(5);
    }
#ifdef KGDN_PROF
    if (tid == 0 && blockIdx.x == 0)
        printf("prof MODE %d FL %d：每個 chunk 的 clock：top-sync %lld、in %lld、intra-prep %lld、SK/SQ+XR+AΔ %lld、S 更新 %lld、out %lld；in 內：q %lld k %lld v %lld gates %lld sync %lld\n",
               MODE, FL, pt[0] / nch, (pt[1] + pt[6] + pt[7] + pt[8] + pt[9]) / nch, (pt[2] + pt[10] + pt[11] + pt[12] + pt[13]) / nch, pt[3] / nch, pt[4] / nch, pt[5] / nch,
               pt[6] / nch, pt[7] / nch, pt[8] / nch, pt[9] / nch, pt[1] / nch);
    if (tid == 0 && blockIdx.x == 0)
        printf("prof intra：mma+L/A %lld、對角求逆 %lld、塊列 %lld、X→FP16 %lld、K̃ %lld\n", pt[10] / nch, pt[11] / nch, pt[12] / nch,
               pt[13] / nch, pt[2] / nch);
#endif
#pragma unroll
    for (int nt = 0; nt < 16; nt++)
#pragma unroll
        for (int e = 0; e < 4; e++) Sh[(size_t)(8 * nt + 2 * q + (e & 1)) * DV + d0 + g + (e >> 1) * 8] = st[nt][e];
}

// ---------------------------------------------------------------- conv 狀態：串接 [conv_st（3 列）, qkv（T 列）] 的最後 3 列（就地，由小到大寫）
template <bool IN16> __global__ void k_gdn_convst(const __grid_constant__ Seqs P) {
    const kpf_gdn_seq &Q = P.q[blockIdx.y];
    const int T = Q.T;
    const void *__restrict__ qkv = Q.qkv;
    float *__restrict__ st = Q.conv_st;
    const kpf_gdn_snap &sn = Q.sn;
    gdep_wait();
    const int gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi >= C) return;
    for (int k = 0; k < sn.n; k++) // 段中檢查點：前 q 個 token 的最後 3 列（q ≥ 64，都在這段裡）
#pragma unroll
        for (int r = 0; r < 3; r++) {
            const size_t o = (size_t)(sn.q[k] - 3 + r) * C + gi;
            sn.conv[k][(size_t)r * C + gi] = IN16 ? __half2float(((const __half *)qkv)[o]) : ((const float *)qkv)[o];
        }
#pragma unroll
    for (int r = 0; r < 3; r++) {
        const int src = T - 3 + r; // qkv 的列；< 0 時是舊狀態的第 T + r 列（T + r > r，還沒被蓋掉）
        const size_t o = (size_t)src * C + gi;
        st[(size_t)r * C + gi] = src < 0 ? st[(size_t)(T + r) * C + gi]
                                 : IN16  ? __half2float(((const __half *)qkv)[o])
                                         : ((const float *)qkv)[o];
    }
}

template <int MODE, int FL>
static int run(kpf_stream s, int n, const Seqs &P, int ldab, kops_w cw, const float *An, kops_w dtb, kops_w nw) {
    static bool init = false;
    if (!init) {
        cudaError_t e = cudaFuncSetAttribute(k_gdn_pf<MODE, FL>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        if (e != cudaSuccess) return (int)e;
        init = true;
    }
    k_gdn_pf<MODE, FL><<<dim3(VH, n), NT, SMEM, (cudaStream_t)s>>>(P, ldab, cw, An, dtb, nw);
    return (int)cudaGetLastError();
}

static int chk(const kpf_gdn_seq &q, int ldab, const float *An, int flags) {
    if (q.T < 1 || q.T > KPF_TMAX || ldab < VH || !q.qkv || !q.a || !q.b || !q.z || !An || !q.conv_st || !q.S || !q.gy ||
        (flags & ~(KPF_GDN_IN16 | KPF_GDN_QNR)))
        return KPF_EARG;
    if (((uintptr_t)q.qkv | (uintptr_t)q.z | (uintptr_t)q.conv_st | (uintptr_t)q.gy | (uintptr_t)q.S) & 15) return KPF_EALIGN;
    if (q.qo.q1 && (!q.qo.sc || // q2 = NULL：單片
 (((uintptr_t)q.qo.q1 | (uintptr_t)q.qo.q2 | (uintptr_t)q.qo.sc) & 7))) return KPF_EARG;
    if (q.sn.n < 0 || q.sn.n > KPF_GDN_SNAP_MAX) return KPF_EARG;
    for (int k = 0; k < q.sn.n; k++)
        if (q.sn.q[k] < CH || q.sn.q[k] >= q.T || q.sn.q[k] % CH || !q.sn.S[k] || !q.sn.conv[k] || q.sn.S[k] == q.S || q.sn.conv[k] == q.conv_st)
            return KPF_EARG;
    return 0;
}

} // namespace kgdn

using namespace kgdn;

extern "C" size_t kpf_gdn_ws_bytes(int T) {
    (void)T;
    return 0;
}

#define RUN(M, F) run<M, F>(s, n, P, ldab, conv_w, A_neg, dt_bias, norm_w)
// 序列依 T 由大到小排（block 依序派到 SM：長的先開始，尾巴較短；每個序列的結果跟順序無關），每 GB 個一次 launch
extern "C" int kpf_gdn(kpf_stream s, int nq, const kpf_gdn_seq *q, int ldab, kops_w conv_w, const float *A_neg, kops_w dt_bias, kops_w norm_w,
                       int flags) {
    if (nq < 1 || !q) return KPF_EARG;
    int ord[KPF_GDN_SEQ_MAX];
    if (nq > KPF_GDN_SEQ_MAX) return KPF_EARG;
    for (int i = 0; i < nq; i++) {
        const int r = chk(q[i], ldab, A_neg, flags);
        if (r) return r;
        int j = i;
        for (; j > 0 && q[ord[j - 1]].T < q[i].T; j--) ord[j] = ord[j - 1];
        ord[j] = i;
    }
    for (int i0 = 0; i0 < nq; i0 += GB) {
        const int n = nq - i0 < GB ? nq - i0 : GB;
        Seqs P;
        for (int i = 0; i < n; i++) P.q[i] = q[ord[i0 + i]];
        bool ng = true; // 這批序列都有 qo：gy 不讀不寫（NG）
        for (int i = 0; i < n; i++) ng &= P.q[i].qo.q1 != nullptr;
        const int r = ng && flags == (KPF_GDN_IN16 | KPF_GDN_QNR) ? RUN(15, KPF_GDN_IN16 | KPF_GDN_QNR | FL_NG)
                      : ng && flags == KPF_GDN_QNR                  ? RUN(15, KPF_GDN_QNR | FL_NG)
                      : ng && flags == KPF_GDN_IN16                 ? RUN(15, KPF_GDN_IN16 | FL_NG)
                      : ng && !flags                                ? RUN(15, FL_NG)
                      : flags == (KPF_GDN_IN16 | KPF_GDN_QNR) ? RUN(15, KPF_GDN_IN16 | KPF_GDN_QNR)
                      : flags == KPF_GDN_QNR                  ? RUN(15, KPF_GDN_QNR)
                      : flags                                 ? RUN(15, KPF_GDN_IN16)
                                                              : RUN(15, 0);
        if (r) return r;
        if (flags & KPF_GDN_IN16) k_gdn_convst<true><<<dim3((C + 255) / 256, n), 256, 0, (cudaStream_t)s>>>(P);
        else k_gdn_convst<false><<<dim3((C + 255) / 256, n), 256, 0, (cudaStream_t)s>>>(P);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) return (int)e;
    }
    return 0;
}

extern "C" int kpf_gdn_part(kpf_stream s, int T, const void *qkv, const float *a, const float *b, int ldab, const void *z,
                            kops_w conv_w, const float *A_neg, kops_w dt_bias, kops_w norm_w, const float *conv_st, float *S, void *gy,
                            int flags, int mask) {
    Seqs P;
    P.q[0] = kpf_gdn_seq{T, qkv, a, b, z, (float *)conv_st, S, gy, {}, {}};
    const int n = 1;
    int r = chk(P.q[0], ldab, A_neg, flags);
    if (r) return r;
    if (flags & KPF_GDN_QNR) return KPF_EARG;
    if (mask == 15) return flags ? RUN(15, KPF_GDN_IN16) : RUN(15, 0);
    if (flags) return KPF_EARG;
    switch (mask) {
    case 1: return RUN(1, 0);
    case 3: return RUN(3, 0);
    case 7: return RUN(7, 0);
    default: return KPF_EARG;
    }
}
#undef RUN
