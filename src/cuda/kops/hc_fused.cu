// kops：hyper-connection 的融合版（Strata S8_K 權重；kops_hcf，見 kops.h）。把通用路徑的 5 個 launch
// （kops_hc_pre → kq down / inject → kops_hc_mid → kq up → kops_hc_mix）併起來。nb ≤ NBS 是 2 個 kernel（A + B），作法參考 Strata engine 的
// k_hc_nd / k_hc_up_mix_r（engine/src/q4lite/q4_hc.cu；Strata 是 MIT License，著作權聲明見 common.cuh 的 FWHT-128 段）：
//   A（k_hcf_nd）  grid (33 組列, HC 條流) × 256：組 g < 32 是 down 列 8g … 8g + 7，組 32 是 inject 的 4 列；K 依流切成 4 段
//                 （split-K，每段 2048 = 一條流）。每個 block 自己算那條流的 RMSNorm、hn·FWHT-128（放 shared），
//                 一個執行緒管一列的 64 個值（一個子 scale），部分和寫進暫存 g_part[流][token][列]
//   B（k_hcf_up）  grid D / 16 × 256：t = 4 段部分和依固定順序相加、trot = FWHT-128(silu(t / HC))（每個 block 自己算），
//                 up 的 64 列（16 個 i × 4 條流，一個執行緒 64 個值）、x = mean_s σ(u)·hn、殘差 h' 寫回 h；
//                 同一段 128 的 8 個 block 最後到的做 xr = FWHT-128(x)（與它的量化 xq）；block 0 寫 inj_out
// 權重在等前一個 kernel（griddepcontrol.wait）之前就讀進 shared / 暫存器（只讀權重，前一個 kernel 的輸出一律在 wait 之後才讀）；
// A 一開始就放行 B（launch_dependents），B 的權重與 A 同時讀；B 預設不提早放行（見 k_hcf_up）。
// 殘差 h += out·js 在 A 只用來算 RMSNorm（不寫），B 才寫回（A 的各 block 都要讀到舊的 h）。
// nb > NBS 是 4 個 kernel（P → D → M → U，見下面那段），每個 token 的運算與加總順序跟 A + B 相同。
// 所以每個 token 的結果跟 nb 無關（batch == alone 逐位元相同，nb = 1 … KOPS_HCF_NBMAX）；跟舊路徑差在 GEMV 與平方和的加總順序（FP32 誤差）。
#include "common.cuh"

namespace kops {
namespace {

constexpr int D = KOPS_D, HC = KOPS_HC, HCD = KOPS_HCD, LR = KOPS_LR;
constexpr int SB = 262;          // S8_K 區塊位元組（256 值）
constexpr int NT = 256, NW = NT / 32;
constexpr int NR = LR + HC;      // down + inject 的列數 260
constexpr int NG = LR / 8 + 1;   // A 的列組數 33
constexpr int BI = 16;           // B 每個 block 幾個 i
constexpr int GP = 68;           // shared 裡每 64 個值的間距（錯開 bank）
constexpr int NBF = KOPS_HCF_NBMAX; // g_rstd 等暫存的列數上限
// nb ≤ NBS 走 A + B，其餘走 P → D → M → U。GB10 實測 A + B 對 P → D → M → U（µs / 次，權重與 activation 輪流 24 份、graph 重播；
// 交替 2 輪，寫兩輪的值；P → D → M → U 用 kops_hcf 選的 TC）：nb 1：23.7 / 23.7 對 31.2 / 31.1；nb 2：24.7 / 24.7 對 31.2 / 31.3；
// nb 3：33.8 / 33.7 對 31.3 / 31.4；nb 4：36.4 / 36.6 對 31.3 / 31.6；nb 5：39.7 / 39.8 對 33.6 / 33.8；nb 8：50.6 / 50.9 對 34.7 / 34.7
constexpr int NBS = 2;

__device__ float g_part[HC * NBS * NR];
__device__ float g_rstd[NBF * HC];
__device__ unsigned g_cnt[D / 128];

__device__ __forceinline__ void pdl_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
__device__ __forceinline__ float hcf_js(const float *injp, int q) {
    float t = 0;
#pragma unroll
    for (int s = 0; s < HC; s++) t += injp[s * HC + q];
    return 2.0f / (1.0f + __expf(-t / HC));
}
// 權重先整段（16 位元組對齊、連續）讀進 shared：第 r 段（r < nseg）是 base + r·stride 起的 N16 個 uint4。
// 位址直接算，不用指標陣列：執行期索引的陣列會放進 stack，每個執行緒每次 launch 都寫 local memory
// （A + B 約 3 MB），這些 dirty line 留在 L2，之後被 GEMV 的權重擠出、寫回 DRAM，拖慢後面的 GEMV
constexpr int STG = 1048; // 兩個 kernel 都是 1048 個 uint4（A：8 × 2096 B；B：4 × 4192 B）
template <int NSEG, int N16>
__device__ __forceinline__ void stage(uint4 *dst, const uint8_t *base, size_t stride, int nseg) {
#pragma unroll
    for (int j = threadIdx.x; j < NSEG * N16; j += NT) {
        const int r = j / N16, k = j - r * N16;
        if (r < nseg) dst[j] = __ldcs((const uint4 *)(base + r * stride) + k);
    }
}
// S8_K 區塊 blk（shared）的第 sub 個子 scale 的 64 個 int8（2 位元組對齊）→ 16 個字；eff = D·(u / 255)
struct Q64 { uint32_t q[16]; float e; };
__device__ __forceinline__ void ld64(const uint8_t *blk, int sub, Q64 &r) {
    const uint8_t *p = blk + 6 + 64 * sub;
    const uint32_t *a = (const uint32_t *)((uintptr_t)p & ~(uintptr_t)3);
    const int sh = ((uintptr_t)p & 2) ? 16 : 0;
    uint32_t w[17];
#pragma unroll
    for (int k = 0; k < 16; k++) w[k] = a[k];
    w[16] = sh ? a[16] : 0u;
#pragma unroll
    for (int k = 0; k < 16; k++) r.q[k] = __funnelshift_r(w[k], w[k + 1], sh);
    const float d = __half2float(__ushort_as_half(*(const uint16_t *)blk));
    r.e = __fmul_rn(d, __fdiv_rn((float)blk[2 + sub], 255.0f));
}
__device__ __forceinline__ float fbs(uint32_t w, int i) { // 有號位元組 → float（精確）
    return __int_as_float(__byte_perm(w ^ 0x80808080u, 0x4B000000u, 0x7540 | i)) - (8388608.0f + 128.0f);
}
// TC 個 token 的內積：acc[t] = Σ_j q[j]·x[t][j]（x 是 shared 裡 64 個連續 float）
template <int TC>
__device__ __forceinline__ void dot64(const Q64 &w, const float *x, int ldx, float acc[TC]) {
#pragma unroll
    for (int t = 0; t < TC; t++) acc[t] = 0;
#pragma unroll
    for (int k = 0; k < 16; k++) {
        float q[4];
#pragma unroll
        for (int i = 0; i < 4; i++) q[i] = fbs(w.q[k], i);
#pragma unroll
        for (int t = 0; t < TC; t++) {
            const float4 v = *(const float4 *)(x + t * ldx + 4 * k);
            acc[t] = fmaf(q[0], v.x, acc[t]); acc[t] = fmaf(q[1], v.y, acc[t]);
            acc[t] = fmaf(q[2], v.z, acc[t]); acc[t] = fmaf(q[3], v.w, acc[t]);
        }
    }
}

// ---------------------------------------------------------------- A：RMSNorm + FWHT + down / inject（split-K：每條流一段）
// 執行緒：warp w = 這段的第 w 個區塊（欄 256w …），lane = sub·8 + row（sub = 子 scale，row = 組內第幾列）
constexpr int TCA = 2; // 一次放進 shared 的 token 數
constexpr int RSA = TCA * (D / 64) * GP * 4 > STG * 16 ? TCA * (D / 64) * GP * 4 : STG * 16;
// 第 t0 … t0 + TC − 1 個 token：平方和、hn·FWHT（rot）、內積，部分和寫進 g_part。每個 token 的算式與 TC、t0 無關
template <int TC>
__device__ __forceinline__ void nd_tok(int t0, const float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj,
                                       const float *__restrict__ norm, const Q64 &w, bool live, bool is_inj, int g, int s, float (*rot)[D / 64 * GP],
                                       float (*red)[8][TCA], float (*ssr)[TCA]) {
    const int tid = threadIdx.x, lane = tid & 31, wi = tid >> 5, sub = lane >> 3, row = lane & 7;
    const int gq = wi * 4 + sub; // 這個執行緒的 64 個值是這段的第 gq 組
    // 平方和與 hn·FWHT：warp w 管欄 256w …，lane 每半段 4 個
    float hv[TC][2][4], js[TC];
#pragma unroll
    for (int t = 0; t < TC; t++) {
        js[t] = out ? hcf_js(inj + (t0 + t) * HC * HC, s) : 0.0f;
        float ss = 0;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int c = wi * 256 + hh * 128 + lane * 4;
            float4 a = *(const float4 *)(h + (size_t)(t0 + t) * HCD + s * D + c);
            if (out) {
                const float4 o = *(const float4 *)(out + (size_t)(t0 + t) * D + c);
                a.x = __fmaf_rn(o.x, js[t], a.x); a.y = __fmaf_rn(o.y, js[t], a.y); a.z = __fmaf_rn(o.z, js[t], a.z); a.w = __fmaf_rn(o.w, js[t], a.w);
            }
            hv[t][hh][0] = a.x; hv[t][hh][1] = a.y; hv[t][hh][2] = a.z; hv[t][hh][3] = a.w;
            ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
        ss = warp_sum(ss);
        if (lane == 0) ssr[wi][t] = ss;
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < TC; t++) {
        float tot = 0;
#pragma unroll
        for (int k = 0; k < NW; k++) tot += ssr[k][t];
        const float r = rsqrtf(tot / D + KOPS_EPS);
        if (g == 0 && tid == 0) g_rstd[(t0 + t) * HC + s] = r;
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            const int c = wi * 256 + hh * 128 + lane * 4;
            const float4 nv = *(const float4 *)(norm + s * D + c);
            float v[4] = {__fmul_rn(__fmul_rn(hv[t][hh][0], r), nv.x), __fmul_rn(__fmul_rn(hv[t][hh][1], r), nv.y),
                          __fmul_rn(__fmul_rn(hv[t][hh][2], r), nv.z), __fmul_rn(__fmul_rn(hv[t][hh][3], r), nv.w)};
            fwht128_warp(v, lane);
            *(float4 *)&rot[t][(c >> 6) * GP + (c & 63)] = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
    __syncthreads();
    float acc[TC];
    if (live) dot64<TC>(w, &rot[0][gq * GP], D / 64 * GP, acc);
    else
#pragma unroll
        for (int t = 0; t < TC; t++) acc[t] = 0;
#pragma unroll
    for (int t = 0; t < TC; t++) {
        float v = live ? w.e * acc[t] : 0.0f;
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        if (sub == 0) red[wi][row][t] = v;
    }
    __syncthreads();
    if (tid < 8 * TC) {
        const int rr = tid & 7, t = tid >> 3;
        float v = 0;
#pragma unroll
        for (int k = 0; k < NW; k++) v += red[k][rr][t];
        const int gr = is_inj ? LR + rr : g * 8 + rr;
        if (!is_inj || rr < HC) g_part[((size_t)s * NBS + t0 + t) * NR + gr] = v;
    }
}
template <int NB>
__global__ void __launch_bounds__(NT) k_hcf_nd(const float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj,
                                               const float *__restrict__ norm, const uint8_t *__restrict__ Wd, const uint8_t *__restrict__ Wi) {
    __shared__ __align__(16) uint8_t smem[RSA]; // 先放權重，之後放 rot
    float(*rot)[D / 64 * GP] = (float(*)[D / 64 * GP])smem;
    __shared__ float red[NW][8][TCA];
    __shared__ float ssr[NW][TCA];
    const int g = blockIdx.x, s = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const int sub = lane >> 3, row = lane & 7;
    const bool is_inj = g == NG - 1;
    if (is_inj && !Wi) return;
    const bool live = !is_inj || row < HC;
    Q64 w;
    // 第 r 段：down 的列 8g + r（inject 組：inject 的列 r < HC），流 s 的 8 個區塊
    stage<8, 8 * SB / 16>((uint4 *)smem, is_inj ? Wi + (size_t)s * 8 * SB : Wd + ((size_t)g * 8 * (HCD / 256) + s * 8) * SB,
                          (size_t)(HCD / 256) * SB, is_inj ? HC : 8);
    pdl_launch();
    __syncthreads();
    if (live) ld64(smem + row * 8 * SB + wi * SB, sub, w);
    gdep_wait();
    constexpr int TC = NB % TCA == 0 ? TCA : 1; // 整除 NB（不碰第 NB 列以後）
#pragma unroll 1
    for (int t0 = 0; t0 < NB; t0 += TC) nd_tok<TC>(t0, h, out, inj, norm, w, live, is_inj, g, s, rot, red, ssr);
}

// ---------------------------------------------------------------- B：silu + FWHT + up + σ + mix（+ 殘差寫回、xr、inj_out）
// 執行緒：warp w 管 i = i0 + 2w、i0 + 2w + 1；lane = (ii·4 + s)·4 + sub（列 = s·D + i，sub = 子 scale）
// 第 t0 … t0 + CN − 1 個 token：殘差寫回與 hn、trot、inj_out、up 的內積與 mix → x。每個 token 的算式與 CN、t0 無關
template <int CN>
__device__ __forceinline__ void up_tok(int t0, float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj,
                                       const float *__restrict__ norm, const Q64 &w, float *__restrict__ inj_out, float *__restrict__ x,
                                       float (*trot)[LR / 64 * GP], float (*hns)[HC * BI]) {
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const int sub = lane & 3, s = (lane >> 2) & 3, ii = lane >> 4, i = b * BI + wi * 2 + ii;
    // 殘差、hn（sub == 0 的 lane：(t, s, i) 一個；放 shared 而不是暫存器：CN 大時暫存器不夠，
    // 跨過除法 slow path 的呼叫會溢出到 stack，每次 launch 都寫 local memory）
    float *hn = &hns[0][s * BI + wi * 2 + ii];
    if (sub == 0) {
#pragma unroll
        for (int t = 0; t < CN; t++) {
            const size_t c = (size_t)(t0 + t) * HCD + s * D + i;
            float hv = h[c];
            if (out) {
                hv = __fmaf_rn(out[(size_t)(t0 + t) * D + i], hcf_js(inj + (t0 + t) * HC * HC, s), hv);
                h[c] = hv;
            }
            hn[t * HC * BI] = __fmul_rn(__fmul_rn(hv, g_rstd[(t0 + t) * HC + s]), norm[s * D + i]);
        }
    }
    // t = 4 段部分和（流 0…3 依序）→ silu(t / HC) → FWHT-128
    if (wi < 2) {
#pragma unroll
        for (int t = 0; t < CN; t++) {
            float v[4];
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const int r = tid * 4 + e;
                float a = g_part[(size_t)(t0 + t) * NR + r];
#pragma unroll
                for (int q = 1; q < HC; q++) a += g_part[((size_t)q * NBS + t0 + t) * NR + r];
                v[e] = silu(a / HC);
            }
            fwht128_warp(v, lane);
            const int c = tid * 4;
            *(float4 *)&trot[t][(c >> 6) * GP + (c & 63)] = make_float4(v[0], v[1], v[2], v[3]);
        }
    }
    if (b == 0 && inj_out && tid < CN * HC * HC) {
        const int t = tid / (HC * HC), q = tid % (HC * HC);
        float a = 0;
        if (q < HC) {
            a = g_part[(size_t)(t0 + t) * NR + LR + q];
#pragma unroll
            for (int k = 1; k < HC; k++) a += g_part[((size_t)k * NBS + t0 + t) * NR + LR + q];
        }
        inj_out[t0 * HC * HC + tid] = a;
    }
    __syncthreads();
    float acc[CN];
    dot64<CN>(w, &trot[0][sub * GP], LR / 64 * GP, acc);
#pragma unroll
    for (int t = 0; t < CN; t++) {
        float v = w.e * acc[t];
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        float m = sub == 0 ? sigm(v) * hn[t * HC * BI] : 0.0f;
        m += __shfl_xor_sync(0xffffffffu, m, 4);
        m += __shfl_xor_sync(0xffffffffu, m, 8);
        if ((lane & 15) == 0) x[(size_t)(t0 + t) * D + i] = m / HC;
    }
}
template <int NB>
__global__ void __launch_bounds__(NT) k_hcf_up(float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj,
                                               const float *__restrict__ norm, const uint8_t *__restrict__ Wu, float *__restrict__ inj_out,
                                               float *__restrict__ x, float *__restrict__ xr, kops_qx xq, bool ed) {
    __shared__ __align__(16) uint4 wst[STG];
    __shared__ __align__(16) float trot[NB][LR / 64 * GP];
    __shared__ float hns[NB][HC * BI]; // 只有寫的那個執行緒自己讀（不用同步）
    __shared__ int last;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    const int sub = lane & 3, s = (lane >> 2) & 3, ii = lane >> 4;
    Q64 w;
    stage<HC, BI * SB / 16>(wst, Wu + (size_t)b * BI * SB, (size_t)D * SB, HC); // 第 q 段：流 q 的列 b·BI …（各 BI 列）
    __syncthreads();
    ld64((const uint8_t *)wst + (s * BI + wi * 2 + ii) * SB, sub, w);
    // ed（SALMON_PDL_EARLY 的 PDLE_HC，預設關）：wait 之後就放行，後面的 dense kernel 在 B 還在算時先讀權重。x / xr 由最後到的 block
    // 寫完，但後繼 kernel（kq 的 dense、router、kops）在自己的 wait 之前都只讀權重，wait 等 B 整個結束。預設等每個 block 結束才放行
    gdep_wait_go(ed);
    up_tok<NB>(0, h, out, inj, norm, w, inj_out, x, trot, hns);
    if (!xr) return;
    // 同一段 128 的 8 個 block 最後到的做 xr = FWHT-128(x)
    __threadfence();
    __syncthreads();
    const int grp = b / (128 / BI);
    if (tid == 0) last = atomicAdd(&g_cnt[grp], 1u) == 128 / BI - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int t = wi; t < NB; t += NW) {
        const float4 a = __ldcg((const float4 *)(x + (size_t)t * D + grp * 128 + lane * 4));
        float v[4] = {a.x, a.y, a.z, a.w};
        fwht128_warp(v, lane);
        const size_t o = (size_t)t * D + grp * 128 + lane * 4;
        *(float4 *)(xr + o) = make_float4(v[0], v[1], v[2], v[3]);
        if (xq.xs) qx_put4(xq, v, lane, o);
    }
    if (tid == 0) g_cnt[grp] = 0;
}

// ---------------------------------------------------------------- nb > NBS：P → D → M → U
// A + B 的每個 block 對每個 token 重算那條流的 RMSNorm、FWHT（A 的 33 個 block 各算一次），nb 大時慢（以前 nb > 8 也走 A + B：
// GB10 nb 64 每次 403 µs）。這裡每個 (token, 流) 只算一次 rot，D 的每個 block 只讀自己那段 256 欄：
//   P（k_hcf_pre） grid (HC, nb) × 256：殘差 h' 寫回 h、rstd、rot = FWHT-128(hn) → g_rot（算式同 nd_tok）
//   D（k_hcf_dn）  grid ND + 8·HC 個 block × 256：block (流 s, 段 wi, 列組 rq) 管 down 的列 64rq … 64rq + 63
//                 × 欄 s·D + 256wi …；之後 8·HC 個 block 是 inject 的 4 列 × (s, wi)。一個執行緒管一列的一個子 scale
//                 （64 個值，權重放暫存器，dot64 同 A），每次 TC 個 token；r = (v0 + v1) + (v2 + v3) 寫進 g_r[s][wi][token][列]
//   M（k_hcf_mid） grid nb × 64：流 s 的部分和 = Σ_wi r（0 起依序，同 A 的 8 個 warp）、t = Σ_s（依序），
//                 trot = FWHT-128(silu(t / HC)) → g_trot、inj_out（同 up_tok）
//   U（k_hcf_upb） grid D / BI × 256：up 的 64 列（BI 個 i × 4 條流），每次 TC 個 token；x = ((m0 + m1) + (m2 + m3)) / HC，
//                 m = σ(v)·hn、v = (v0 + v1) + (v2 + v3)；同一段 128 的最後一個 block 做 xr、xq（同 k_hcf_up）
// 每一列的 64 個 fmaf、乘子 scale、子 scale 兩兩相加、8 段與 4 條流依序相加都跟 A + B 相同，只換了哪個執行緒算哪個
// (列, 子 scale, token)，所以每個 token 的結果與 nb = 1 逐位元相同。乘法要寫 __fmul_rn：A + B 的乘積先經過 shuffle 才相加，
// 同一個執行緒裡的 a·b + c 會被 nvcc 合成 fma（結果不同）。
// D、U 的 warp 是同一個子 scale 的 32 列（讀 shared 的 x 時整個 warp 同一個位址）。權重的 64 個值每 TC 個 token 重新解碼一次
// （fresh 的 asm 讓編譯器不能把解碼提到迴圈外；不加的版本 GB10 nb 16 / 32 / 64 每次 47.0 / 72.5 / 124.7 µs，加了 45.9 / 67.1 / 119.8）。
// PDL：P 一開始就放行 D，D 讀完權重放行 M，M 一開始放行 U；U 預設不提早放行（同 B）。
// GB10（µs / 次，權重與 activation 輪流 24 份、graph 重播，交替 2 輪的平均）nb 16 / 32 / 64：45.8 / 66.7 / 118.9（舊的 kq_gemm_qx 路徑 61.2 / 85.4 / 136.6，
// A + B 111.3 / 210.0 / 402.7）；nb 64 的分解（nsys，不開 PDL）：P 21.2、D 48.2、M 4.0、U 46.8
__device__ float g_rot[NBF * HC * D];
__device__ float g_r[HC * 8 * NBF * NR];
__device__ float g_trot[NBF * LR];
constexpr int ND = 8 * (LR / 64) * HC; // D 的 down block 數
__global__ void __launch_bounds__(NT) k_hcf_pre(float *__restrict__ h, const float *__restrict__ out, const float *__restrict__ inj,
                                                const float *__restrict__ norm) {
    __shared__ float ssr[NW];
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    pdl_launch();
    gdep_wait();
    const float js = out ? hcf_js(inj + t * HC * HC, s) : 0.0f;
    float hv[2][4], ss = 0;
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int c = wi * 256 + hh * 128 + lane * 4;
        float4 a = *(const float4 *)(h + (size_t)t * HCD + s * D + c);
        if (out) {
            const float4 o = *(const float4 *)(out + (size_t)t * D + c);
            a.x = __fmaf_rn(o.x, js, a.x); a.y = __fmaf_rn(o.y, js, a.y); a.z = __fmaf_rn(o.z, js, a.z); a.w = __fmaf_rn(o.w, js, a.w);
        }
        hv[hh][0] = a.x; hv[hh][1] = a.y; hv[hh][2] = a.z; hv[hh][3] = a.w;
        ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
    ss = warp_sum(ss);
    if (lane == 0) ssr[wi] = ss;
    __syncthreads();
    float tot = 0;
#pragma unroll
    for (int k = 0; k < NW; k++) tot += ssr[k];
    const float r = rsqrtf(tot / D + KOPS_EPS);
    if (tid == 0) g_rstd[t * HC + s] = r;
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int c = wi * 256 + hh * 128 + lane * 4;
        const size_t o = (size_t)t * HCD + s * D + c;
        if (out) *(float4 *)(h + o) = make_float4(hv[hh][0], hv[hh][1], hv[hh][2], hv[hh][3]);
        const float4 nv = *(const float4 *)(norm + s * D + c);
        float v[4] = {__fmul_rn(__fmul_rn(hv[hh][0], r), nv.x), __fmul_rn(__fmul_rn(hv[hh][1], r), nv.y),
                      __fmul_rn(__fmul_rn(hv[hh][2], r), nv.z), __fmul_rn(__fmul_rn(hv[hh][3], r), nv.w)};
        fwht128_warp(v, lane);
        *(float4 *)(g_rot + ((size_t)t * HC + s) * D + c) = make_float4(v[0], v[1], v[2], v[3]);
    }
}
// 權重的 16 個字每段重新「改寫」：編譯器不能把 fbs 解碼提到 token 的迴圈外
__device__ __forceinline__ Q64 fresh(const Q64 &w) {
    Q64 r = w;
#pragma unroll
    for (int k = 0; k < 16; k++) asm volatile("" : "+r"(r.q[k]));
    return r;
}
template <int TC>
__global__ void __launch_bounds__(NT, 2) k_hcf_dn(int nb, const uint8_t *__restrict__ Wd, const uint8_t *__restrict__ Wi) {
    constexpr int WSB = 264; // shared 裡每列權重區塊（262 位元組）的間距，4 位元組對齊
    constexpr int RB = TC * 256 * 4, SM = (2 * RB > 64 * WSB ? 2 * RB : 64 * WSB), PF = TC * 64 / NT;
    __shared__ __align__(16) uint8_t sm[SM]; // 先放權重，之後放 rot 與 red
    float(*rot)[256] = (float(*)[256])sm;
    float(*red)[TC][64] = (float(*)[TC][64])(sm + RB);
    const int tid = threadIdx.x, lane = tid & 31, w8 = tid >> 5;
    if (blockIdx.x >= ND) { // inject：執行緒 = (tt, 列 r, 子 scale sub)，token tt、tt + 16 …（直接讀 g_rot）
        const int bi = blockIdx.x - ND, wi = bi & 7, s = bi >> 3;
        const int sub = tid & 3, r = (tid >> 2) & 3, tt = tid >> 4;
        Q64 w;
        ld64(Wi + ((size_t)r * (HCD / 256) + s * 8 + wi) * SB, sub, w);
        pdl_launch();
        gdep_wait();
        for (int t0 = 0; t0 < nb; t0 += NT / 16) {
            const int t = t0 + tt, tc = t < nb ? t : nb - 1;
            float acc[1];
            dot64<1>(w, g_rot + ((size_t)tc * HC + s) * D + wi * 256 + sub * 64, 0, acc);
            float v = w.e * acc[0];
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            if (sub == 0 && t < nb) g_r[(((size_t)s * 8 + wi) * NBF + t) * NR + LR + r] = v;
        }
        return;
    }
    const int wi = blockIdx.x & 7, rq = (blockIdx.x >> 3) & 3, s = blockIdx.x >> 5;
    const int sub = w8 & 3, r64 = (w8 >> 2) * 32 + lane; // warp：子 scale w8 & 3、列 r64（同一個 warp 讀同一段 x）
    for (int j = tid; j < 64 * (SB / 2); j += NT) {      // 每列一個 S8_K 區塊（只 2 位元組對齊）
        const int r = j / (SB / 2), k = j - r * (SB / 2);
        ((uint16_t *)(sm + r * WSB))[k] = __ldcs((const uint16_t *)(Wd + ((size_t)(rq * 64 + r) * (HCD / 256) + s * 8 + wi) * SB) + k);
    }
    pdl_launch();
    __syncthreads();
    Q64 w;
    ld64(sm + r64 * WSB, sub, w);
    __syncthreads();
    gdep_wait();
    float4 pf[PF]; // 下一段 TC 個 token 的 rot（先讀進暫存器，算這段時等）
    auto fetch = [&](int t0) {
#pragma unroll
        for (int k = 0; k < PF; k++) {
            const int j = tid + k * NT, t = j >> 6, tc = t0 + t < nb ? t0 + t : nb - 1;
            pf[k] = __ldcg((const float4 *)(g_rot + ((size_t)tc * HC + s) * D + wi * 256 + (j & 63) * 4));
        }
    };
    fetch(0);
#pragma unroll 1
    for (int t0 = 0; t0 < nb; t0 += TC) {
#pragma unroll
        for (int k = 0; k < PF; k++) {
            const int j = tid + k * NT;
            *(float4 *)&rot[j >> 6][(j & 63) * 4] = pf[k];
        }
        __syncthreads();
        if (t0 + TC < nb) fetch(t0 + TC);
        float acc[TC];
        dot64<TC>(fresh(w), &rot[0][sub * 64], 256, acc);
#pragma unroll
        for (int t = 0; t < TC; t++) red[sub][t][r64] = __fmul_rn(w.e, acc[t]);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 64 * TC / NT; k++) {
            const int j = tid + k * NT, rr = j & 63, t = j >> 6;
            if (t0 + t < nb)
                g_r[(((size_t)s * 8 + wi) * NBF + t0 + t) * NR + rq * 64 + rr] = (red[0][t][rr] + red[1][t][rr]) + (red[2][t][rr] + red[3][t][rr]);
        }
        __syncthreads();
    }
}
__global__ void __launch_bounds__(64) k_hcf_mid(float *__restrict__ inj_out) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31;
    pdl_launch();
    gdep_wait();
    auto part = [&](int q, int r) { // 流 q 的部分和（同 A：0 起依序加 8 段）
        float v = 0;
#pragma unroll
        for (int k = 0; k < 8; k++) v += g_r[(((size_t)q * 8 + k) * NBF + t) * NR + r];
        return v;
    };
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; e++) {
        const int r = tid * 4 + e;
        float a = part(0, r);
#pragma unroll
        for (int q = 1; q < HC; q++) a += part(q, r);
        v[e] = silu(a / HC);
    }
    fwht128_warp(v, lane);
    *(float4 *)(g_trot + (size_t)t * LR + tid * 4) = make_float4(v[0], v[1], v[2], v[3]);
    if (inj_out && tid < HC * HC) {
        float a = 0;
        if (tid < HC) {
            a = part(0, LR + tid);
#pragma unroll
            for (int k = 1; k < HC; k++) a += part(k, LR + tid);
        }
        inj_out[t * HC * HC + tid] = a;
    }
}
template <int TC>
__global__ void __launch_bounds__(NT, 2) k_hcf_upb(int nb, const float *__restrict__ h, const float *__restrict__ norm, const uint8_t *__restrict__ Wu,
                                                   float *__restrict__ x, float *__restrict__ xr, kops_qx xq, bool ed) {
    constexpr int RB = TC * 256 * 4, SM = (2 * RB > STG * 16 ? 2 * RB : STG * 16), PF = TC * 64 / NT;
    __shared__ __align__(16) uint8_t sm[SM]; // 先放權重，之後放 trot 與 red
    float(*trot)[256] = (float(*)[256])sm;
    float(*red)[TC][64] = (float(*)[TC][64])(sm + RB);
    __shared__ int last;
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, w8 = tid >> 5;
    const int sub = w8 & 3, r64 = (w8 >> 2) * 32 + lane; // 列 r64 = s·BI + ii
    stage<HC, BI * SB / 16>((uint4 *)sm, Wu + (size_t)b * BI * SB, (size_t)D * SB, HC);
    __syncthreads();
    Q64 w;
    ld64(sm + r64 * SB, sub, w);
    __syncthreads();
    gdep_wait_go(ed);
    // 收尾的執行緒 (ii, t)：tid < BI·TC，i = b·BI + ii，第 t0 + t 個 token
    const int eii = tid % BI, et = tid / BI, ei = b * BI + eii;
    float nrm[HC], hp[HC], rp[HC];
#pragma unroll
    for (int q = 0; q < HC; q++) nrm[q] = norm[q * D + ei];
    float4 pf[PF];
    auto fetch = [&](int t0) {
#pragma unroll
        for (int k = 0; k < PF; k++) {
            const int j = tid + k * NT, t = j >> 6, tc = t0 + t < nb ? t0 + t : nb - 1;
            pf[k] = __ldcg((const float4 *)(g_trot + (size_t)tc * LR + (j & 63) * 4));
        }
        if (et < TC) {
            const int tc = t0 + et < nb ? t0 + et : nb - 1;
#pragma unroll
            for (int q = 0; q < HC; q++) { hp[q] = __ldcg(h + (size_t)tc * HCD + q * D + ei); rp[q] = __ldcg(g_rstd + tc * HC + q); }
        }
    };
    fetch(0);
#pragma unroll 1
    for (int t0 = 0; t0 < nb; t0 += TC) {
#pragma unroll
        for (int k = 0; k < PF; k++) {
            const int j = tid + k * NT;
            *(float4 *)&trot[j >> 6][(j & 63) * 4] = pf[k];
        }
        float hn[HC]; // 同 up_tok：h'·rstd·norm
#pragma unroll
        for (int q = 0; q < HC; q++) hn[q] = __fmul_rn(__fmul_rn(hp[q], rp[q]), nrm[q]);
        __syncthreads();
        if (t0 + TC < nb) fetch(t0 + TC);
        float acc[TC];
        dot64<TC>(fresh(w), &trot[0][sub * 64], 256, acc);
#pragma unroll
        for (int t = 0; t < TC; t++) red[sub][t][r64] = __fmul_rn(w.e, acc[t]);
        __syncthreads();
        if (et < TC && t0 + et < nb) {
            float m[HC];
#pragma unroll
            for (int q = 0; q < HC; q++) {
                const int rr = q * BI + eii;
                m[q] = __fmul_rn(sigm((red[0][et][rr] + red[1][et][rr]) + (red[2][et][rr] + red[3][et][rr])), hn[q]);
            }
            x[(size_t)(t0 + et) * D + ei] = ((m[0] + m[1]) + (m[2] + m[3])) / HC;
        }
        __syncthreads();
    }
    if (!xr) return;
    __threadfence();
    __syncthreads();
    const int grp = b / (128 / BI);
    if (tid == 0) last = atomicAdd(&g_cnt[grp], 1u) == 128 / BI - 1;
    __syncthreads();
    if (!last) return;
    __threadfence();
    for (int t = w8; t < nb; t += NW) {
        const float4 a = __ldcg((const float4 *)(x + (size_t)t * D + grp * 128 + lane * 4));
        float v[4] = {a.x, a.y, a.z, a.w};
        fwht128_warp(v, lane);
        const size_t o = (size_t)t * D + grp * 128 + lane * 4;
        *(float4 *)(xr + o) = make_float4(v[0], v[1], v[2], v[3]);
        if (xq.xs) qx_put4(xq, v, lane, o);
    }
    if (tid == 0) g_cnt[grp] = 0;
}

} // namespace
} // namespace kops

using namespace kops;

extern "C" int kops_hcf(kops_stream s, int nb, float *h, const float *out, const float *inj, const float *norm, const void *down,
                        const void *inject, const void *up, float *inj_out, float *x, float *xr, const kops_qx *xq) {
    if (nb < 1 || nb > KOPS_HCF_NBMAX) return (int)cudaErrorInvalidValue;
    if ((out && !inj) || !x || (inject && (!inj_out || inj_out == inj)) || (xq && !xr)) return (int)cudaErrorInvalidValue;
    if (((uintptr_t)down | (uintptr_t)inject | (uintptr_t)up) & 15) return (int)cudaErrorInvalidValue; // 權重整段用 uint4 讀
    if (nb <= NBS) {
        auto ab = [&](auto kn, auto ku) {
            int e = launch(s, dim3(NG, HC), dim3(NT), 0, kn, (const float *)h, out, inj, norm, (const uint8_t *)down, (const uint8_t *)inject);
            if (e) return e;
            return launch(s, dim3(D / BI), dim3(NT), 0, ku, h, out, inj, norm, (const uint8_t *)up, inject ? inj_out : nullptr, x, xr, qx_arg(xq), early(PDLE_HC));
        };
        static_assert(NBS == 2, "NBS");
        return nb == 1 ? ab(k_hcf_nd<1>, k_hcf_up<1>) : ab(k_hcf_nd<2>, k_hcf_up<2>);
    }
    // TC（D、U 一次幾個 token）：nb ≤ 4 用 4，其餘 8。GB10 µs / 次（量法同 NBS 的註解，兩輪），TC 4 對 8：nb 3：31.3 / 31.4 對 33.4 / 33.4；
    // nb 4：31.3 / 31.6 對 33.5 / 33.5；nb 5：35.0 / 35.3 對 33.6 / 33.8；nb 16：49.5 / 49.2 對 46.6 / 46.2
    auto pdmu = [&](auto kd, auto ku) {
        int e = launch(s, dim3(HC, nb), dim3(NT), 0, k_hcf_pre, h, out, inj, norm);
        if (e) return e;
        e = launch(s, dim3(ND + (inject ? 8 * HC : 0)), dim3(NT), 0, kd, nb, (const uint8_t *)down, (const uint8_t *)inject);
        if (e) return e;
        e = launch(s, dim3(nb), dim3(64), 0, k_hcf_mid, inject ? inj_out : nullptr);
        if (e) return e;
        return launch(s, dim3(D / BI), dim3(NT), 0, ku, nb, (const float *)h, norm, (const uint8_t *)up, x, xr, qx_arg(xq), early(PDLE_HC));
    };
    return nb <= 4 ? pdmu(k_hcf_dn<4>, k_hcf_upb<4>) : pdmu(k_hcf_dn<8>, k_hcf_upb<8>);
}
