// kops：BF16 權重的融合 hyper-connection（kops_hcb，見 kops.h；GGUF 的 hc_*_down_inject / hc_*_up 是 BF16、原始基底，沒有 FWHT）。
// 結構照 hc_fused.cu（kops_hcf，S8_K；作法參考 Strata engine 的 k_hc_nd / k_hc_up_mix_r，Strata 是 MIT License，著作權聲明見
// common.cuh 的 FWHT-128 段）：nb ≤ NBS 是 2 個 kernel（A + B），其餘 4 個（P → D → M → U）；權重直接從 global 讀進暫存器
// （BF16 一列 16 位元組對齊，不必像 S8_K 先排進 shared），在 griddepcontrol.wait 之前發出。
//
// 數值定義（每個 token 的運算與 nb、kernel 族、同批其他 token 無關；所有乘加都寫成明確捨入的 __fmaf_rn / __fmul_rn / __fadd_rn，
// 不會因為編譯器合併成 FMA 而在兩個 kernel 族之間不同）：
//   h' = fma(out, js, h)（js[q] = 2σ(Σ_s inj[s][q] / HC)）；每條流 ss = 依欄的順序 fma(a, a, ss)（執行緒 4 欄 × 2 段）→ warp_sum →
//   8 個 warp 依序相加（0 起）；rstd = rsqrtf(ss / D + eps)；hn = (h'·rstd)·norm（兩次捨入的乘法）
//   「子段」：一段 256 欄裡第 sub 個子段（sub < 4）是欄 32k + 8·sub + e（k < 8、e < 8），依 (k, e) 的順序 fmaf(w, hn, p)，64 個值
//   down / inject 的第 r 列、流 s、第 wi 段（256 欄）：seg = (p0 + p1) + (p2 + p3)；流的部分和 = Σ_wi seg（0 起依序）；
//   t_r = Σ_s 部分和（流 0 起依序）；d_r = silu(t_r / HC)；inj_out[q] = Σ_s 部分和[LR + q]（同樣順序）
//   up 的第 s·D + i 列（256 欄 = 一段）：u = (p0 + p1) + (p2 + p3)；m_s = σ(u)·hn[s][i]；x[i] = ((m0 + m1) + (m2 + m3)) / HC
//   xq：x 每 64 個值量化（kq_qx_put4，同 kq_qact 的格式）
// 子段取交錯的欄（不是連續 64 欄）：一個 warp 是 8 列 × 4 個子段，每個讀取指令每列讀連續 64 位元組（權重從 global 直接合併讀取），
// 讀 shared 的 hn / d 時一個 warp 只有 4 個位址、落在不同 bank。
#include "common.cuh"

namespace kops {
namespace {

constexpr int D = KOPS_D, HC = KOPS_HC, HCD = KOPS_HCD, LR = KOPS_LR;
constexpr int NR = LR + HC; // down + inject 的列數 260
constexpr int NT = 256, NW = NT / 32;
constexpr int NG = LR / 8 + 1; // A 的列組數 33（組 32 是 inject）
constexpr int BI = 16;         // B / U 每個 block 幾個 i
constexpr int NBF = KOPS_HCB_NBMAX;
// nb ≤ NBS 走 A + B，其餘 P → D → M → U（GB10 實測選的，見 kops_hcb）
constexpr int NBS = 2;

__device__ float g_part[HC * NBS * NR];      // A → B：[流][token][列]
__device__ float g_rstd[NBF * HC];           // [token][流]
constexpr int GMAX = (NBF + 7) / 8;          // token 組數的上限（P → D → M → U 每組至少 8 個 token）
__device__ unsigned g_cnt[D / 128 * GMAX];   // xq：(同一段 128, token 組) 的 block 計數
__device__ float g_hn[NBF * HC * D];         // P → D：[token][流][D]
__device__ float g_r[HC * 8 * NBF * NR];     // D → M：[流][段][token][列]
__device__ float g_d[NBF * LR];              // M → U：[token][LR]

__device__ __forceinline__ void pdl_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ float hcb_js(const float *injp, int q) {
    float t = 0;
#pragma unroll
    for (int s = 0; s < HC; s++) t = __fadd_rn(t, injp[s * HC + q]);
    return 2.0f / (1.0f + __expf(-t / HC));
}

// 一列一段 256 欄裡第 sub 個子段的 64 個 BF16：c[k] = 欄 32k + 8·sub … + 7
struct W64 {
    uint4 c[8];
};
__device__ __forceinline__ void ldw64(const uint16_t *seg, int sub, W64 &w) {
#pragma unroll
    for (int k = 0; k < 8; k++) w.c[k] = __ldcs((const uint4 *)(seg + 32 * k + 8 * sub));
}
// 權重的字每個 token 組重新「改寫」：編譯器不能把 BF16 解碼提到 token 的迴圈外（那樣要多 64 個暫存器）
__device__ __forceinline__ W64 fresh(const W64 &w) {
    W64 r = w;
#pragma unroll
    for (int k = 0; k < 8; k++) asm volatile("" : "+r"(r.c[k].x), "+r"(r.c[k].y), "+r"(r.c[k].z), "+r"(r.c[k].w));
    return r;
}
// TC 個 token 的子段內積：acc[t] = Σ (k, e) w·x[t][32k + 8·sub + e]（x 是這段 256 欄的起點，列距 ldx）
template <int TC>
__device__ __forceinline__ void dot64(const W64 &w, const float *x, int ldx, int sub, float acc[TC]) {
#pragma unroll
    for (int t = 0; t < TC; t++) acc[t] = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        float v[8];
        bf8(w.c[k], v);
#pragma unroll
        for (int t = 0; t < TC; t++) {
            const float4 a = *(const float4 *)(x + t * ldx + 32 * k + 8 * sub), b = *(const float4 *)(x + t * ldx + 32 * k + 8 * sub + 4);
            acc[t] = __fmaf_rn(v[0], a.x, acc[t]); acc[t] = __fmaf_rn(v[1], a.y, acc[t]);
            acc[t] = __fmaf_rn(v[2], a.z, acc[t]); acc[t] = __fmaf_rn(v[3], a.w, acc[t]);
            acc[t] = __fmaf_rn(v[4], b.x, acc[t]); acc[t] = __fmaf_rn(v[5], b.y, acc[t]);
            acc[t] = __fmaf_rn(v[6], b.z, acc[t]); acc[t] = __fmaf_rn(v[7], b.w, acc[t]);
        }
    }
}
// 4 個子段的合併 (p0 + p1) + (p2 + p3)：子段在 lane 的位元 m0（xor m0 是 sub ^ 1）、m1（sub ^ 2）
template <int M0, int M1>
__device__ __forceinline__ float seg4(float v) {
    v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, M0));
    return __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, M1));
}
// 第 t 個 token、流 s 的殘差與平方和：warp wi 管欄 256wi …，lane 每半段 4 個（A 與 P 同一個分工，平方和逐位元相同）
__device__ __forceinline__ float resid_ss(const float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj, int t, int s,
                                          float hv[2][4]) {
    const int lane = threadIdx.x & 31, wi = threadIdx.x >> 5;
    const float js = out ? hcb_js(inj + t * HC * HC, s) : 0.0f;
    float ss = 0.0f;
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int c = wi * 256 + hh * 128 + lane * 4;
        float4 a = *(const float4 *)(h + (size_t)t * HCD + s * D + c);
        if (out) {
            const float4 o = *(const float4 *)(out + (size_t)t * D + c);
            a.x = __fmaf_rn(o.x, js, a.x); a.y = __fmaf_rn(o.y, js, a.y); a.z = __fmaf_rn(o.z, js, a.z); a.w = __fmaf_rn(o.w, js, a.w);
        }
        hv[hh][0] = a.x; hv[hh][1] = a.y; hv[hh][2] = a.z; hv[hh][3] = a.w;
        ss = __fmaf_rn(a.x, a.x, ss); ss = __fmaf_rn(a.y, a.y, ss); ss = __fmaf_rn(a.z, a.z, ss); ss = __fmaf_rn(a.w, a.w, ss);
    }
    return warp_sum(ss);
}
__device__ __forceinline__ float rstd_of(const float *ssr) { // ssr[NW]：8 個 warp 依序相加
    float tot = 0.0f;
#pragma unroll
    for (int k = 0; k < NW; k++) tot = __fadd_rn(tot, ssr[k]);
    return rsqrtf(tot / D + KOPS_EPS);
}
// xq：同一段 128 的 128 / BI 個 block（同一個 token 組 g）最後到的那個量化 x 的第 t0 … t1 − 1 列（block b 管 i = b·BI …）
__device__ __forceinline__ void xq_last(int b, int g, int t0, int t1, const float *x, const kops_qx &xq, int *last) {
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    __threadfence();
    __syncthreads();
    const int grp = b / (128 / BI), ci = grp * GMAX + g;
    if (tid == 0) *last = atomicAdd(&g_cnt[ci], 1u) == 128 / BI - 1;
    __syncthreads();
    if (!*last) return;
    __threadfence();
    for (int t = t0 + wi; t < t1; t += NW) {
        const size_t o = (size_t)t * D + grp * 128 + lane * 4;
        const float4 a = __ldcg((const float4 *)(x + o));
        const float v[4] = {a.x, a.y, a.z, a.w};
        qx_put4(xq, v, lane, o);
    }
    if (tid == 0) g_cnt[ci] = 0;
}

// ---------------------------------------------------------------- A：殘差 + RMSNorm + down / inject（split-K：一個 block 一條流）
// grid (NG, HC) × 256：組 g < 32 是 down 列 8g … 8g + 7，組 32 是 inject 的 4 列。warp wi = 這條流的第 wi 段，lane = sub·8 + row
template <int NB>
__global__ void __launch_bounds__(NT) k_hcb_nd(const float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj,
                                               const float *__restrict__ norm, const uint16_t *__restrict__ Wd, const uint16_t *__restrict__ Wi) {
    __shared__ __align__(16) float hn[NB][D];
    __shared__ float red[NW][8][NB];
    __shared__ float ssr[NB][NW];
    const int g = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, sub = lane >> 3, row = lane & 7;
    const bool is_inj = g == NG - 1;
    if (is_inj && !Wi) return;
    const bool live = !is_inj || row < HC;
    W64 w;
    if (live) ldw64((is_inj ? Wi + (size_t)row * HCD : Wd + (size_t)(g * 8 + row) * HCD) + s * D + wi * 256, sub, w);
    pdl_launch();
    gdep_wait();
    float hv[NB][2][4];
#pragma unroll
    for (int t = 0; t < NB; t++) {
        const float ss = resid_ss(h, out, inj, t, s, hv[t]);
        if (lane == 0) ssr[t][wi] = ss;
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < NB; t++) {
        const float r = rstd_of(ssr[t]);
        if (g == 0 && tid == 0) g_rstd[t * HC + s] = r;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int c = wi * 256 + hh * 128 + lane * 4;
            const float4 nv = *(const float4 *)(norm + s * D + c);
            *(float4 *)&hn[t][c] = make_float4(__fmul_rn(__fmul_rn(hv[t][hh][0], r), nv.x), __fmul_rn(__fmul_rn(hv[t][hh][1], r), nv.y),
                                               __fmul_rn(__fmul_rn(hv[t][hh][2], r), nv.z), __fmul_rn(__fmul_rn(hv[t][hh][3], r), nv.w));
        }
    }
    __syncwarp(); // 這個 warp 的內積只讀自己那段（自己寫的）hn
    float acc[NB];
    if (live) dot64<NB>(w, &hn[0][wi * 256], D, sub, acc);
    else
#pragma unroll
        for (int t = 0; t < NB; t++) acc[t] = 0.0f;
#pragma unroll
    for (int t = 0; t < NB; t++) {
        const float v = seg4<8, 16>(acc[t]);
        if (sub == 0) red[wi][row][t] = v;
    }
    __syncthreads();
    if (tid < 8 * NB) {
        const int rr = tid & 7, t = tid >> 3;
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < NW; k++) v = __fadd_rn(v, red[k][rr][t]);
        if (!is_inj || rr < HC) g_part[((size_t)s * NBS + t) * NR + (is_inj ? LR + rr : g * 8 + rr)] = v;
    }
}

// ---------------------------------------------------------------- B：d = silu(t / HC) + up + σ + mix（+ 殘差寫回、inj_out、xq）
// grid D / BI × 256：warp wi 管流 s = wi / 2 的 8 個 i（ii = (wi % 2)·8 + row），lane = sub·8 + row
template <int NB>
__global__ void __launch_bounds__(NT) k_hcb_up(float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj,
                                               const float *__restrict__ norm, const uint16_t *__restrict__ Wu, float *__restrict__ inj_out,
                                               float *__restrict__ x, kops_qx xq, bool ed) {
    __shared__ __align__(16) float ds[NB][LR];
    __shared__ float hns[NB][HC][BI], ms[NB][HC][BI];
    __shared__ int last;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, sub = lane >> 3;
    const int s = wi >> 1, ii = (wi & 1) * 8 + (lane & 7), i = b * BI + ii;
    W64 w;
    ldw64(Wu + (size_t)(s * D + i) * LR, sub, w);
    gdep_wait_go(ed); // 預設不提早放行（同 hc_fused.cu 的 k_hcf_up）
#pragma unroll
    for (int t = 0; t < NB; t++) { // 一個執行緒一列 r = tid
        float a = g_part[(size_t)t * NR + tid];
#pragma unroll
        for (int q = 1; q < HC; q++) a = __fadd_rn(a, g_part[((size_t)q * NBS + t) * NR + tid]);
        ds[t][tid] = silu(a / HC);
    }
    if (b == 0 && inj_out && tid < NB * HC * HC) {
        const int t = tid / (HC * HC), q = tid % (HC * HC);
        float a = 0.0f;
        if (q < HC) {
            a = g_part[(size_t)t * NR + LR + q];
#pragma unroll
            for (int k = 1; k < HC; k++) a = __fadd_rn(a, g_part[((size_t)k * NBS + t) * NR + LR + q]);
        }
        inj_out[tid] = a;
    }
    if (sub == 0) {
#pragma unroll
        for (int t = 0; t < NB; t++) {
            const size_t c = (size_t)t * HCD + s * D + i;
            float hv = h[c];
            if (out) {
                hv = __fmaf_rn(out[(size_t)t * D + i], hcb_js(inj + t * HC * HC, s), hv);
                h[c] = hv;
            }
            hns[t][s][ii] = __fmul_rn(__fmul_rn(hv, g_rstd[t * HC + s]), norm[s * D + i]);
        }
    }
    __syncthreads();
    float acc[NB];
    dot64<NB>(w, &ds[0][0], LR, sub, acc);
#pragma unroll
    for (int t = 0; t < NB; t++) {
        const float u = seg4<8, 16>(acc[t]);
        if (sub == 0) ms[t][s][ii] = __fmul_rn(sigm(u), hns[t][s][ii]);
    }
    __syncthreads();
    if (tid < NB * BI) {
        const int t = tid / BI, e = tid % BI;
        x[(size_t)t * D + b * BI + e] = __fadd_rn(__fadd_rn(ms[t][0][e], ms[t][1][e]), __fadd_rn(ms[t][2][e], ms[t][3][e])) / HC;
    }
    if (xq.xs) xq_last(b, 0, 0, NB, x, xq, &last);
}

// ---------------------------------------------------------------- nb > NBS：P → D → M → U（每個 (token, 流) 的 RMSNorm 只算一次）
//   P（k_hcb_pre） grid (HC, nb) × 256：殘差 h' 寫回 h、rstd、hn → g_hn（算式同 A）
//   D（k_hcb_dn）  grid (ND (+ 8·HC), token 組) × 256：block (流 s, 段 wi, 列組 rq) 管 down 的列 64rq … 64rq + 63 × 這段 256 欄
//                 （warp 8 列 × 4 個子段），token 組 g 的第 g·tg … 個 token、每次 TC 個；seg 直接寫進 g_r[s][wi][token][列]。
//                 之後 8·HC 個 block 是 inject 的 4 列。token 分組讓 block 數夠多（一個 block 只能 2 個駐留在一個 SM；不分組時
//                 128 / 160 個 block 要 2 波，第二波只有一部分 SM 有事做），權重的重讀走 L2
//   M（k_hcb_mid） grid nb × LR：部分和 Σ_wi（0 起依序）、Σ_s（依序）→ d = silu(t / HC) → g_d、inj_out
//   U（k_hcb_upb） grid (D / BI, token 組) × 256：up 的 64 列（BI 個 i × 4 條流），每次 TC 個 token；x、xq（同 B）
// PDL：P 一開始就放行 D，D 讀完權重放行 M，M 一開始放行 U；U 不提早放行（同 B）
constexpr int ND = 4 * 8 * HC; // D 的 down block 數 128
__global__ void __launch_bounds__(NT) k_hcb_pre(float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj,
                                                const float *__restrict__ norm) {
    __shared__ float ssr[NW];
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    pdl_launch();
    gdep_wait();
    float hv[2][4];
    const float ss = resid_ss(h, out, inj, t, s, hv);
    if (lane == 0) ssr[wi] = ss;
    __syncthreads();
    const float r = rstd_of(ssr);
    if (tid == 0) g_rstd[t * HC + s] = r;
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int c = wi * 256 + hh * 128 + lane * 4;
        if (out) *(float4 *)(h + (size_t)t * HCD + s * D + c) = make_float4(hv[hh][0], hv[hh][1], hv[hh][2], hv[hh][3]);
        const float4 nv = *(const float4 *)(norm + s * D + c);
        *(float4 *)(g_hn + ((size_t)t * HC + s) * D + c) =
            make_float4(__fmul_rn(__fmul_rn(hv[hh][0], r), nv.x), __fmul_rn(__fmul_rn(hv[hh][1], r), nv.y), __fmul_rn(__fmul_rn(hv[hh][2], r), nv.z),
                        __fmul_rn(__fmul_rn(hv[hh][3], r), nv.w));
    }
}
template <int TC>
__global__ void __launch_bounds__(NT, 2) k_hcb_dn(int nb, int tg, const uint16_t *__restrict__ Wd, const uint16_t *__restrict__ Wi) {
    constexpr int PF = TC * 64 / NT; // 每個執行緒預讀幾個 float4（下一組 TC 個 token 的 hn）
    __shared__ __align__(16) float hs[TC][256];
    const int tid = threadIdx.x, lane = tid & 31, w8 = tid >> 5;
    const int tb = blockIdx.y * tg, te = min(nb, tb + tg); // 這個 block 的 token [tb, te)
    if (blockIdx.x >= ND) { // inject：執行緒 = (tt, 列 r, 子段 sub)，token tt、tt + 16 …（直接讀 g_hn）
        const int bi = blockIdx.x - ND, wi = bi & 7, s = bi >> 3;
        const int sub = tid & 3, r = (tid >> 2) & 3, tt = tid >> 4;
        W64 w;
        ldw64(Wi + (size_t)r * HCD + s * D + wi * 256, sub, w);
        pdl_launch();
        gdep_wait();
        for (int t0 = tb; t0 < te; t0 += NT / 16) {
            const int t = t0 + tt, tc = t < te ? t : te - 1;
            float acc[1];
            dot64<1>(w, g_hn + ((size_t)tc * HC + s) * D + wi * 256, 0, sub, acc);
            const float v = seg4<1, 2>(acc[0]);
            if (sub == 0 && t < te) g_r[(((size_t)s * 8 + wi) * NBF + t) * NR + LR + r] = v;
        }
        return;
    }
    const int wi = blockIdx.x & 7, rq = (blockIdx.x >> 3) & 3, s = blockIdx.x >> 5;
    const int sub = lane >> 3, row = w8 * 8 + (lane & 7);
    W64 w;
    ldw64(Wd + (size_t)(rq * 64 + row) * HCD + s * D + wi * 256, sub, w);
    pdl_launch();
    gdep_wait();
    float4 pf[PF];
    auto fetch = [&](int t0) {
#pragma unroll
        for (int k = 0; k < PF; k++) {
            const int j = tid + k * NT, t = j >> 6, tc = t0 + t < te ? t0 + t : te - 1;
            pf[k] = __ldcg((const float4 *)(g_hn + ((size_t)tc * HC + s) * D + wi * 256 + (j & 63) * 4));
        }
    };
    fetch(tb);
#pragma unroll 1
    for (int t0 = tb; t0 < te; t0 += TC) {
#pragma unroll
        for (int k = 0; k < PF; k++) {
            const int j = tid + k * NT;
            *(float4 *)&hs[j >> 6][(j & 63) * 4] = pf[k];
        }
        __syncthreads();
        if (t0 + TC < te) fetch(t0 + TC);
        float acc[TC];
        dot64<TC>(fresh(w), &hs[0][0], 256, sub, acc);
#pragma unroll
        for (int t = 0; t < TC; t++) {
            const float v = seg4<8, 16>(acc[t]);
            if (sub == 0 && t0 + t < te) g_r[(((size_t)s * 8 + wi) * NBF + t0 + t) * NR + rq * 64 + row] = v;
        }
        __syncthreads();
    }
}
__global__ void __launch_bounds__(LR) k_hcb_mid(float *__restrict__ inj_out) {
    const int t = blockIdx.x, tid = threadIdx.x;
    pdl_launch();
    gdep_wait();
    auto part = [&](int q, int r) { // 流 q 的部分和（同 A：0 起依序加 8 段）
        float v = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; k++) v = __fadd_rn(v, g_r[(((size_t)q * 8 + k) * NBF + t) * NR + r]);
        return v;
    };
    float a = part(0, tid);
#pragma unroll
    for (int q = 1; q < HC; q++) a = __fadd_rn(a, part(q, tid));
    g_d[(size_t)t * LR + tid] = silu(a / HC);
    if (inj_out && tid < HC * HC) {
        float v = 0.0f;
        if (tid < HC) {
            v = part(0, LR + tid);
#pragma unroll
            for (int k = 1; k < HC; k++) v = __fadd_rn(v, part(k, LR + tid));
        }
        inj_out[t * HC * HC + tid] = v;
    }
}
template <int TC>
__global__ void __launch_bounds__(NT, 2) k_hcb_upb(int nb, int tg, const float *__restrict__ h, const float *__restrict__ norm,
                                                   const uint16_t *__restrict__ Wu, float *__restrict__ x, kops_qx xq, bool ed) {
    constexpr int PF = TC * 64 / NT;
    constexpr int TS = (TC + 3) / 4; // 每個子段 lane 收尾幾個 token（token t 由 sub = t % 4 的 lane 做 σ 與 hn）
    __shared__ __align__(16) float ds[TC][LR];
    __shared__ float ms[TC][HC][BI];
    __shared__ int last;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, sub = lane >> 3;
    const int s = wi >> 1, ii = (wi & 1) * 8 + (lane & 7), i = b * BI + ii;
    const int tb = blockIdx.y * tg, te = min(nb, tb + tg);
    W64 w;
    ldw64(Wu + (size_t)(s * D + i) * LR, sub, w);
    gdep_wait_go(ed);
    const float nrm = norm[s * D + i];
    float4 pf[PF];
    float hp[TS], rp[TS]; // 這個 lane 收尾的 token（t = 4j + sub）的 h' 與 rstd
    auto fetch = [&](int t0) {
#pragma unroll
        for (int k = 0; k < PF; k++) {
            const int j = tid + k * NT, t = j >> 6, tc = t0 + t < te ? t0 + t : te - 1;
            pf[k] = __ldcg((const float4 *)(g_d + (size_t)tc * LR + (j & 63) * 4));
        }
#pragma unroll
        for (int j = 0; j < TS; j++) {
            const int t = 4 * j + sub, tc = t0 + t < te ? t0 + t : te - 1;
            if (t < TC) { hp[j] = __ldcg(h + (size_t)tc * HCD + s * D + i); rp[j] = __ldcg(g_rstd + tc * HC + s); }
        }
    };
    fetch(tb);
#pragma unroll 1
    for (int t0 = tb; t0 < te; t0 += TC) {
#pragma unroll
        for (int k = 0; k < PF; k++) {
            const int j = tid + k * NT;
            *(float4 *)&ds[j >> 6][(j & 63) * 4] = pf[k];
        }
        float hn[TS]; // 同 B：h'·rstd·norm
#pragma unroll
        for (int j = 0; j < TS; j++) hn[j] = __fmul_rn(__fmul_rn(hp[j], rp[j]), nrm);
        __syncthreads();
        if (t0 + TC < te) fetch(t0 + TC);
        float acc[TC];
        dot64<TC>(fresh(w), &ds[0][0], LR, sub, acc);
#pragma unroll
        for (int t = 0; t < TC; t++) {
            const float u = seg4<8, 16>(acc[t]);
            if ((t & 3) == sub) ms[t][s][ii] = __fmul_rn(sigm(u), hn[t >> 2]);
        }
        __syncthreads();
        if (tid < TC * BI) {
            const int t = tid / BI, e = tid % BI;
            if (t0 + t < te)
                x[(size_t)(t0 + t) * D + b * BI + e] = __fadd_rn(__fadd_rn(ms[t][0][e], ms[t][1][e]), __fadd_rn(ms[t][2][e], ms[t][3][e])) / HC;
        }
        __syncthreads();
    }
    if (xq.xs) xq_last(b, blockIdx.y, tb, te, x, xq, &last);
}

} // namespace
} // namespace kops

using namespace kops;

// P → D → M → U 每個 block 的 token 數。GB10 量測（nb 9 … 72，tg 8 / 16 / 24 / 32 / 72）：32 在 nb ≥ 32 最快、nb < 32 與其他相差在雜訊內
constexpr int TG = 32;
static int hcb_tg(int nb) { return nb < TG ? nb : TG; }

extern "C" int kops_hcb(kops_stream s, int nb, float *h, const float *out, const float *inj, const float *norm, const uint16_t *down,
                        const uint16_t *inject, const uint16_t *up, float *inj_out, float *x, const kops_qx *xq) {
    if (nb < 1 || nb > KOPS_HCB_NBMAX) return (int)cudaErrorInvalidValue;
    if ((out && !inj) || !x || (inject && (!inj_out || inj_out == inj))) return (int)cudaErrorInvalidValue;
    if (((uintptr_t)down | (uintptr_t)inject | (uintptr_t)up) & 15) return (int)cudaErrorInvalidValue; // 權重用 uint4 讀
    float *io = inject ? inj_out : nullptr;
    if (nb <= NBS) {
        auto ab = [&](auto kn, auto ku) {
            int e = launch(s, dim3(NG, HC), dim3(NT), 0, kn, (const float *)h, out, inj, norm, down, inject);
            if (e) return e;
            return launch(s, dim3(D / BI), dim3(NT), 0, ku, h, out, inj, norm, up, io, x, qx_arg(xq), early(PDLE_HC));
        };
        static_assert(NBS == 2, "NBS");
        return nb == 1 ? ab(k_hcb_nd<1>, k_hcb_up<1>) : ab(k_hcb_nd<2>, k_hcb_up<2>);
    }
    const int tg = hcb_tg(nb), ng = (nb + tg - 1) / tg;
    auto pdmu = [&](auto kd, auto ku) {
        int e = launch(s, dim3(HC, nb), dim3(NT), 0, k_hcb_pre, h, out, inj, norm);
        if (e) return e;
        e = launch(s, dim3(ND + (inject ? 8 * HC : 0), ng), dim3(NT), 0, kd, nb, tg, down, inject);
        if (e) return e;
        e = launch(s, dim3(nb), dim3(LR), 0, k_hcb_mid, io);
        if (e) return e;
        return launch(s, dim3(D / BI, ng), dim3(NT), 0, ku, nb, tg, (const float *)h, norm, up, x, qx_arg(xq), early(PDLE_HC));
    };
    return nb <= 4 ? pdmu(k_hcb_dn<4>, k_hcb_upb<4>) : pdmu(k_hcb_dn<8>, k_hcb_upb<8>);
}
