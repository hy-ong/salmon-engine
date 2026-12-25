// kops：通用小運算（BF16 matvec、RMSNorm、SiLU·mul、FWHT-128、embed、殘差更新）
#include "common.cuh"

namespace kops {
bool g_pdl = false;

__constant__ int8_t c_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// ---------------------------------------------------------------- BF16 matvec
// 一個 warp 一列；lane 每段 256 欄負責 8 欄（BF16 16 位元組；F32W：F32 權重 32 位元組，給 router）。
// KS = K / 256 在編譯期已知時一次發出整列的讀取
struct mv_args {
    kops_mv m[4];
    int nb0[5]; // 第 j 個矩陣從第 nb0[j] 個 block 起
    int nmat, K, ldx;
    bool ed; // PDL 提早放行
};
constexpr int MV_W = 8; // 每個 block 幾個 warp（= 幾列）

// 權重第 c 段（256 欄）裡這個 lane 的 8 個值
template <bool F32W> struct mv_ld;
template <> struct mv_ld<false> {
    uint4 u;
    __device__ __forceinline__ void load(const void *W, int c) { u = ldcs4((const uint16_t *)W + c * 256); }
    __device__ __forceinline__ void get(float *v) const { bf8(u, v); }
};
template <> struct mv_ld<true> {
    uint4 u0, u1;
    __device__ __forceinline__ void load(const void *W, int c) {
        const float *p = (const float *)W + c * 256;
        u0 = ldcs4(p);
        u1 = ldcs4(p + 4);
    }
    __device__ __forceinline__ void get(float *v) const {
        v[0] = __uint_as_float(u0.x); v[1] = __uint_as_float(u0.y); v[2] = __uint_as_float(u0.z); v[3] = __uint_as_float(u0.w);
        v[4] = __uint_as_float(u1.x); v[5] = __uint_as_float(u1.y); v[6] = __uint_as_float(u1.z); v[7] = __uint_as_float(u1.w);
    }
};

template <int NB, int KS, bool F32W>
__global__ void __launch_bounds__(MV_W * 32) k_bf16_mv(const mv_args a, const float *__restrict__ x) {
    const int blk = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int j = 0;
    while (j + 1 < a.nmat && blk >= a.nb0[j + 1]) j++;
    const kops_mv &m = a.m[j];
    const int row = (blk - a.nb0[j]) * MV_W + w;
    if (row >= m.N) { gdep_wait(); return; }
    const int K = a.K, ks = KS > 0 ? KS : K / 256;
    const void *W = F32W ? (const void *)((const float *)(const void *)m.W + (size_t)row * K + lane * 8)
                         : (const void *)(m.W + (size_t)row * K + lane * 8);
    float acc[NB];
#pragma unroll
    for (int t = 0; t < NB; t++) acc[t] = 0;
    if (KS > 0) {
        mv_ld<F32W> u[KS > 0 ? KS : 1];
#pragma unroll
        for (int c = 0; c < KS; c++) u[c].load(W, c);
        gdep_wait_go(a.ed); // 權重先讀（PDL 時與前一個 kernel 的尾巴重疊）
#pragma unroll
        for (int c = 0; c < KS; c++) {
            float v[8];
            u[c].get(v);
#pragma unroll
            for (int t = 0; t < NB; t++) {
                const float4 *xp = (const float4 *)(x + (size_t)t * a.ldx + c * 256 + lane * 8);
                const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                acc[t] += v[0] * x0.x + v[1] * x0.y + v[2] * x0.z + v[3] * x0.w + v[4] * x1.x + v[5] * x1.y + v[6] * x1.z + v[7] * x1.w;
            }
        }
    } else {
        gdep_wait_go(a.ed);
        for (int c = 0; c < ks; c++) {
            float v[8];
            mv_ld<F32W> u;
            u.load(W, c);
            u.get(v);
#pragma unroll
            for (int t = 0; t < NB; t++) {
                const float4 *xp = (const float4 *)(x + (size_t)t * a.ldx + c * 256 + lane * 8);
                const float4 x0 = __ldg(xp), x1 = __ldg(xp + 1);
                acc[t] += v[0] * x0.x + v[1] * x0.y + v[2] * x0.z + v[3] * x0.w + v[4] * x1.x + v[5] * x1.y + v[6] * x1.z + v[7] * x1.w;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < NB; t++) {
        const float r = warp_sum(acc[t]);
        if (lane == 0) m.y[(size_t)t * m.ldy + row] = r;
    }
}

// 多個 token（nb > MV_XR_MIN）：一個 warp R 列 × GT 個 token，grid.y = token 組（一次 launch 涵蓋所有 token）。
// 每段先讀 GT 個 token 的 x 留在暫存器給 R 列共用（x 從 L1 讀的量是一列一個 warp 時的 1 / R），權重逐段讀、下一段先發。
// 每個 (列, token) 的 lane 分工、每段的式子、段的順序、warp_sum 都同 k_bf16_mv：結果逐位元相同（與 nb、分組無關）。
// 只有 BF16、K = KOPS_D。R = 2、GT = 4 在 T = 5…68 實測最快（T ≤ 4 時 k_bf16_mv 較快；T = 72 時 R = 4 快約 6%，沒有另外分）
constexpr int MV_XR = 2, MV_XG = 4, MV_XR_MIN = 4; // nb > MV_XR_MIN 才用
template <int NB>
__device__ __forceinline__ void mv_xr_body(const kops_mv &m, int row0, int lane, const float *__restrict__ x, int ldx, int t0, bool ed) {
    constexpr int R = MV_XR, KS = KOPS_D / 256;
    const uint16_t *W[R];
#pragma unroll
    for (int r = 0; r < R; r++) W[r] = m.W + (size_t)min(row0 + r, m.N - 1) * KOPS_D + lane * 8;
    uint4 u[R];
#pragma unroll
    for (int r = 0; r < R; r++) u[r] = __ldg((const uint4 *)W[r]);
    gdep_wait_go(ed); // 第 0 段的權重先讀（PDL 時與前一個 kernel 的尾巴重疊）
    float acc[R][NB];
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int t = 0; t < NB; t++) acc[r][t] = 0;
#pragma unroll
    for (int c = 0; c < KS; c++) {
        float4 xa[NB], xb[NB];
#pragma unroll
        for (int t = 0; t < NB; t++) {
            const float4 *xp = (const float4 *)(x + (size_t)(t0 + t) * ldx + c * 256 + lane * 8);
            xa[t] = __ldg(xp);
            xb[t] = __ldg(xp + 1);
        }
        uint4 un[R];
        if (c + 1 < KS) {
#pragma unroll
            for (int r = 0; r < R; r++) un[r] = __ldg((const uint4 *)(W[r] + (c + 1) * 256));
        }
#pragma unroll
        for (int r = 0; r < R; r++) {
            float v[8];
            bf8(u[r], v);
#pragma unroll
            for (int t = 0; t < NB; t++)
                acc[r][t] += v[0] * xa[t].x + v[1] * xa[t].y + v[2] * xa[t].z + v[3] * xa[t].w + v[4] * xb[t].x + v[5] * xb[t].y +
                             v[6] * xb[t].z + v[7] * xb[t].w;
        }
        if (c + 1 < KS) {
#pragma unroll
            for (int r = 0; r < R; r++) u[r] = un[r];
        }
    }
#pragma unroll
    for (int r = 0; r < R; r++)
#pragma unroll
        for (int t = 0; t < NB; t++) {
            const float sum = warp_sum(acc[r][t]);
            if (lane == 0 && row0 + r < m.N) m.y[(size_t)(t0 + t) * m.ldy + row0 + r] = sum;
        }
}
__global__ void __launch_bounds__(MV_W * 32) k_bf16_mv_xr(const mv_args a, const float *__restrict__ x, int nb) {
    const int blk = blockIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    int j = 0;
    while (j + 1 < a.nmat && blk >= a.nb0[j + 1]) j++;
    const kops_mv &m = a.m[j];
    const int row0 = ((blk - a.nb0[j]) * MV_W + w) * MV_XR;
    if (row0 >= m.N) { gdep_wait(); return; }
    const int t0 = blockIdx.y * MV_XG, nt = min(MV_XG, nb - t0);
    static_assert(MV_XG == 4, "下面的 switch");
    switch (nt) {
    case 4: mv_xr_body<4>(m, row0, lane, x, a.ldx, t0, a.ed); break;
    case 3: mv_xr_body<3>(m, row0, lane, x, a.ldx, t0, a.ed); break;
    case 2: mv_xr_body<2>(m, row0, lane, x, a.ldx, t0, a.ed); break;
    default: mv_xr_body<1>(m, row0, lane, x, a.ldx, t0, a.ed); break;
    }
}

// ---------------------------------------------------------------- RMSNorm（一列一個 block）
__global__ void __launch_bounds__(256) k_rmsnorm(int dim, const float *x, float *y, kops_w w, int wrows, bool ed) {
    gdep_wait_go(ed);
    __shared__ float tmp[32];
    const int r = blockIdx.x;
    const float *xr = x + (size_t)r * dim;
    float ss = 0;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) { const float v = xr[i]; ss += v * v; }
    const float rs = rsqrtf(block_sum(ss, tmp) / dim + KOPS_EPS);
    const int wo = (r % wrows) * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) y[(size_t)r * dim + i] = xr[i] * rs * ldw(w, wo + i);
}

__global__ void k_silu_mul(int n, const float *g, const float *u, float *y, bool ed) {
    gdep_wait_go(ed);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = silu(g[i]) * u[i];
}

// ---------------------------------------------------------------- FWHT-128：一個 warp 一塊 128 個值（lane 4 個連續的值）
// SILU：先算 silu(g)·u（g 是 x，u 另給）再旋轉。yq.xs 不是 NULL 時另寫量化（一列 n 個值：第 blk 塊的位置就是 blk·128）
template <bool SILU>
__global__ void __launch_bounds__(128) k_fwht(int n128, const float *x, const float *u, float *y, kops_qx yq, bool ed) {
    gdep_wait_go(ed);
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk >= n128) return;
    const size_t o = (size_t)blk * 128 + lane * 4;
    const float4 a = *(const float4 *)(x + o);
    float v[4] = {a.x, a.y, a.z, a.w};
    if (SILU) {
        const float4 b = *(const float4 *)(u + o);
        v[0] = __fmul_rn(silu(v[0]), b.x); v[1] = __fmul_rn(silu(v[1]), b.y);
        v[2] = __fmul_rn(silu(v[2]), b.z); v[3] = __fmul_rn(silu(v[3]), b.w);
    }
    fwht128_warp(v, lane);
    *(float4 *)(y + o) = make_float4(v[0], v[1], v[2], v[3]);
    if (yq.xs) qx_put4(yq, v, lane, o);
}

// 不旋轉的 silu(g)·u + 量化（GGUF：shared down 是原始基底的 Q8_0）：一個 warp 一段 128（lane 4 個連續的值），乘法同 k_fwht<true>
__global__ void __launch_bounds__(128) k_silu_q(int n128, const float *g, const float *u, float *y, kops_qx yq, bool ed) {
    gdep_wait_go(ed);
    const int blk = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (blk >= n128) return;
    const size_t o = (size_t)blk * 128 + lane * 4;
    const float4 a = *(const float4 *)(g + o), b = *(const float4 *)(u + o);
    const float v[4] = {__fmul_rn(silu(a.x), b.x), __fmul_rn(silu(a.y), b.y), __fmul_rn(silu(a.z), b.z), __fmul_rn(silu(a.w), b.w)};
    *(float4 *)(y + o) = make_float4(v[0], v[1], v[2], v[3]);
    if (yq.xs) qx_put4(yq, v, lane, o);
}

// ---------------------------------------------------------------- embed（S8_K）：解量化 + FWHT-128 + ncopy 份。一個 token 一個 block、
// 一個 warp 一段 128（superblock w / 2 的第 w % 2 半），lane 4 個值（同一個 64 值的子 scale）
__global__ void __launch_bounds__(KOPS_D / 4) k_embed_s8k(const uint8_t *W, const int32_t *tok, int ncopy, float *h, int ldh, bool ed) {
    gdep_wait_go(ed);
    const int t = blockIdx.x, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int off = (w & 1) * 128 + lane * 4; // superblock 內的位置
    const uint8_t *b = W + ((size_t)tok[t] * (KOPS_D / 256) + (w >> 1)) * 262;
    const float d = h2f((uint16_t)(b[0] | (b[1] << 8)));
    const float eff = __fmul_rn(d, __fdiv_rn((float)b[2 + off / 64], 255.0f));
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; j++) v[j] = __fmul_rn((float)(int8_t)b[6 + off + j], eff);
    fwht128_warp(v, lane);
    const float4 o = make_float4(v[0], v[1], v[2], v[3]);
    for (int c = 0; c < ncopy; c++) *(float4 *)(h + (size_t)t * ldh + c * KOPS_D + w * 128 + lane * 4) = o;
}

// ---------------------------------------------------------------- embed：一個 token 一個 block，每個執行緒 32 個值
__device__ __forceinline__ void dq32(int fmt, const uint8_t *row, int seg, float *v) {
    if (fmt == KOPS_IQ4_XS) { // 256 值 / 136 位元組：d（f16）、scales_h（u16）、scales_l[4]、qs[128]
        const uint8_t *b = row + (seg / 8) * 136;
        const int ib = seg % 8;
        const float d = h2f(*(const uint16_t *)b);
        const uint16_t sh = *(const uint16_t *)(b + 2);
        const int ls = ((b[4 + ib / 2] >> (4 * (ib % 2))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
        const float dl = d * (float)(ls - 32);
        const uint8_t *qs = b + 8 + 16 * ib;
        for (int j = 0; j < 16; j++) {
            v[j] = dl * (float)c_iq4nl[qs[j] & 0xf];
            v[j + 16] = dl * (float)c_iq4nl[qs[j] >> 4];
        }
    } else if (fmt == KOPS_Q8_0) { // 32 值 / 34 位元組
        const uint8_t *b = row + seg * 34;
        const float d = h2f(*(const uint16_t *)b);
        for (int j = 0; j < 32; j++) v[j] = d * (float)(int8_t)b[2 + j];
    } else if (fmt == KOPS_BF16) {
        for (int j = 0; j < 32; j++) v[j] = bf2f(((const uint16_t *)row)[seg * 32 + j]);
    } else {
        for (int j = 0; j < 32; j++) v[j] = ((const float *)row)[seg * 32 + j];
    }
}
static size_t row_bytes(int fmt) {
    switch (fmt) {
    case KOPS_IQ4_XS: return KOPS_D / 256 * 136;
    case KOPS_Q8_0: return KOPS_D / 32 * 34;
    case KOPS_BF16: return KOPS_D * 2;
    default: return KOPS_D * 4;
    }
}
__global__ void k_embed(int fmt, const uint8_t *W, size_t rb, const int32_t *tok, int ncopy, float *h, int ldh, bool ed) {
    gdep_wait_go(ed);
    const int t = blockIdx.x, seg = threadIdx.x;
    if (seg >= KOPS_D / 32) return;
    float v[32];
    dq32(fmt, W + (size_t)tok[t] * rb, seg, v);
    for (int c = 0; c < ncopy; c++) {
        float4 *o = (float4 *)(h + (size_t)t * ldh + c * KOPS_D + seg * 32);
        for (int j = 0; j < 8; j++) o[j] = make_float4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3]);
    }
}

// ---------------------------------------------------------------- 殘差更新
__device__ __forceinline__ float inj_of(const float *injp, int q) {
    float t = 0;
    for (int s = 0; s < KOPS_HC; s++) t += injp[s * KOPS_HC + q];
    return 2.0f / (1.0f + __expf(-t / KOPS_HC));
}
__global__ void k_resid(int nb, float *h, const float *out, const float *inj, bool ed) {
    gdep_wait_go(ed);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nb * KOPS_HCD) return;
    const int t = i / KOPS_HCD, j = i % KOPS_HCD, s = j / KOPS_D;
    h[i] += out[(size_t)t * KOPS_D + j % KOPS_D] * inj_of(inj + t * KOPS_HC * KOPS_HC, s);
}

} // namespace kops

using namespace kops;

extern "C" const char *kops_err_str(int err) { return cudaGetErrorString((cudaError_t)err); }
extern "C" void kops_set_pdl(bool on) { g_pdl = on; }

namespace kops {
// kops_bf16_mv 與 router 的 F32 版共用（f32w：mats[j].W 其實是 const float *）
// nb > KOPS_NBMAX：BF16、K = KOPS_D 走 k_bf16_mv_xr（一次 launch），其餘每 KOPS_NBMAX 個一組（每列的算式與分組無關）
int mv_launch(kops_stream s, int nb, int nmat, const kops_mv *mats, int K, const float *x, int ldx, bool f32w) {
    if (nb < 1 || nmat < 1 || nmat > 4 || K % 256) return (int)cudaErrorInvalidValue;
    const bool xr = nb > MV_XR_MIN && !f32w && K == KOPS_D;
    if (nb > KOPS_NBMAX && !xr) {
        for (int t0 = 0; t0 < nb; t0 += KOPS_NBMAX) {
            kops_mv m2[4];
            for (int j = 0; j < nmat; j++) { m2[j] = mats[j]; m2[j].y = mats[j].y + (size_t)t0 * mats[j].ldy; }
            const int e = mv_launch(s, nb - t0 < KOPS_NBMAX ? nb - t0 : KOPS_NBMAX, nmat, m2, K, x + (size_t)t0 * ldx, ldx, f32w);
            if (e) return e;
        }
        return 0;
    }
    const int rpb = xr ? MV_W * MV_XR : MV_W; // 每個 block 幾列
    mv_args a = {};
    int nblk = 0;
    for (int j = 0; j < nmat; j++) {
        a.m[j] = mats[j];
        a.nb0[j] = nblk;
        nblk += (mats[j].N + rpb - 1) / rpb;
    }
    a.nb0[nmat] = nblk;
    a.nmat = nmat;
    a.K = K;
    a.ldx = ldx;
    a.ed = early(PDLE_BF16);
    if (xr) return launch(s, dim3(nblk, (nb + MV_XG - 1) / MV_XG), dim3(MV_W * 32), 0, k_bf16_mv_xr, a, x, nb);
    constexpr int KD = KOPS_D / 256;
#define F(NB)                                                                                                      \
    (f32w ? (K == KOPS_D ? launch(s, dim3(nblk), dim3(MV_W * 32), 0, k_bf16_mv<NB, KD, true>, a, x)                \
                         : launch(s, dim3(nblk), dim3(MV_W * 32), 0, k_bf16_mv<NB, 0, true>, a, x))                \
          : (K == KOPS_D ? launch(s, dim3(nblk), dim3(MV_W * 32), 0, k_bf16_mv<NB, KD, false>, a, x)               \
                         : launch(s, dim3(nblk), dim3(MV_W * 32), 0, k_bf16_mv<NB, 0, false>, a, x)))
    KOPS_NB_SWITCH(nb, F)
#undef F
}
} // namespace kops

extern "C" int kops_bf16_mv(kops_stream s, int nb, int nmat, const kops_mv *mats, int K, const float *x, int ldx) {
    return mv_launch(s, nb, nmat, mats, K, x, ldx, false);
}

extern "C" int kops_rmsnorm(kops_stream s, int nrows, int dim, const float *x, float *y, kops_w w, int wrows) {
    return launch(s, dim3(nrows), dim3(dim >= 1024 ? 256 : dim >= 256 ? 128 : 64), 0, k_rmsnorm, dim, x, y, w, wrows, early(PDLE_SMALL));
}

extern "C" int kops_silu_mul(kops_stream s, int n, const float *g, const float *u, float *y) {
    return launch(s, dim3((n + 255) / 256), dim3(256), 0, k_silu_mul, n, g, u, y, early(PDLE_SMALL));
}

extern "C" int kops_fwht128(kops_stream s, int rows, int n, const float *x, float *y) {
    if (rows < 1 || n < 128 || n % 128) return (int)cudaErrorInvalidValue;
    const int n128 = rows * (n / 128);
    return launch(s, dim3((n128 + 3) / 4), dim3(128), 0, k_fwht<false>, n128, x, (const float *)nullptr, y, kops_qx{}, early(PDLE_SMALL));
}

extern "C" int kops_silu_mul_fwht(kops_stream s, int rows, int n, const float *g, const float *u, float *y, const kops_qx *yq) {
    if (rows < 1 || n < 128 || n % 128) return (int)cudaErrorInvalidValue;
    const int n128 = rows * (n / 128);
    return launch(s, dim3((n128 + 3) / 4), dim3(128), 0, k_fwht<true>, n128, g, u, y, qx_arg(yq), early(PDLE_SMALL));
}

extern "C" int kops_silu_mul_qx(kops_stream s, int rows, int n, const float *g, const float *u, float *y, const kops_qx *yq) {
    if (rows < 1 || n < 128 || n % 128) return (int)cudaErrorInvalidValue;
    const int n128 = rows * (n / 128);
    return launch(s, dim3((n128 + 3) / 4), dim3(128), 0, k_silu_q, n128, g, u, y, qx_arg(yq), early(PDLE_SMALL));
}

extern "C" int kops_embed(kops_stream s, int nb, int fmt, const void *W, const int32_t *tok, int ncopy, float *h, int ldh) {
    if (fmt == KOPS_S8_K) return launch(s, dim3(nb), dim3(KOPS_D / 4), 0, k_embed_s8k, (const uint8_t *)W, tok, ncopy, h, ldh, early(PDLE_SMALL));
    if (fmt != KOPS_IQ4_XS && fmt != KOPS_Q8_0 && fmt != KOPS_BF16 && fmt != KOPS_F32) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(nb), dim3(96), 0, k_embed, fmt, (const uint8_t *)W, row_bytes(fmt), tok, ncopy, h, ldh, early(PDLE_SMALL));
}

extern "C" int kops_resid(kops_stream s, int nb, float *h, const float *out, const float *inj) {
    return launch(s, dim3((nb * KOPS_HCD + 255) / 256), dim3(256), 0, k_resid, nb, h, out, inj, early(PDLE_SMALL));
}
