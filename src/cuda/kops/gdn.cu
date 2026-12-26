// kops：Gated DeltaNet 的 decode（同 v1.8.0 kernels/gdn_decode.metal 的 gdn_fstep 與 dn_proj.metal 的收尾：
// conv + SiLU、衰減 / β、q / k 正規化、遞迴、gated RMSNorm）。head 順序是 HF 的（Strata 檔）：value head h → key head h / (VH / KH) = h >> 1。
#include "common.cuh"
#include <stdio.h>
#include <stdlib.h>

namespace kops {

constexpr int KH = KOPS_LIN_KH, VH = KOPS_LIN_VH, DK = KOPS_LIN_DK, DV = KOPS_LIN_DV, C = KOPS_LIN_QKV;
constexpr int GV = VH / KH; // 一個 key head 配幾個 value head（相鄰的 GV 個）
static_assert(VH % KH == 0 && DV == 128, "GDN 形狀");

// PDL 的重疊（樣板參數 EP；host 的 gdn_ep()，環境變數 SALMON_GDN_PDL）：
//   0 = 每個 kernel 一進來就 wait、不提早放行
//   1 = k_gdn_in* 在自己的 wait 之後就放行 k_gdn_step*；k_gdn_step* 在 wait 之前先讀狀態並重放待重放的步數
//   2 = 1，再加上 k_gdn_step* 在自己的 wait 之後就放行下一個 kernel（預設；GB10 單路快 1%）
// 1 的前提：k_gdn_step* 的前一個 kernel 不寫這一層的狀態 S、pend、sp、sq。k_gdn_in* 只寫 conv、cv、gab，所以只有緊接在同一條 stream 的
// k_gdn_in* 後面時才成立（引擎都是；測試有連續送 k_gdn_step* 的）：gdn_ep_step 檢查，不是就用 0 並印一行。
// 更早的 kernel 在 k_gdn_in* 的 wait 時都已完成（先 wait 才放行），所以 wait 之前讀到的是上一個 forward 寫完的值。寫入一律在 wait 之後。
// 2 的前提：下一個 kernel 在自己的 wait 之前不讀 gy / yq（out_proj 的 kq_gemm_qx 只先讀權重；下一個 slot 的 k_gdn_in 先 wait）
__device__ __forceinline__ void gdep_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}
static int gdn_ep() {
    static int v = -1;
    if (v < 0) {
        const char *ev = getenv("SALMON_GDN_PDL");
        v = ev ? atoi(ev) : 2;
        v = v < 0 ? 0 : v > 2 ? 2 : v;
    }
    return g_pdl ? v : 0;
}
static kops_stream g_in; // 上一個 gdn 的 kernel 是送到這條 stream 的 k_gdn_in*（NULL = 不是）
static int gdn_ep_step(kops_stream s) { // k_gdn_step* 用幾
    const bool in = g_in && g_in == s;
    g_in = nullptr;
    if (!gdn_ep() || in) return gdn_ep();
    static bool said = false;
    if (!said) fprintf(stderr, "[kops] SALMON_GDN_PDL=%d：k_gdn_step 前面不是 k_gdn_in，照 0 送（等前一個 kernel 做完才讀狀態）\n", gdn_ep());
    said = true;
    return 0;
}

// ---------------------------------------------------------------- conv1d + SiLU、la / β。一個執行緒一個通道（最後 VH 個執行緒做 a / b）
// 推測解碼（sp 不是 NULL）：先把待重放的 J 個輸入（pend 的第 par 組）接到 conv 狀態後面；defer = 1（驗證）時這次的 nb 個輸入
// 寫到第 par ^ 1 組、狀態只在重放過時寫回，否則照常寫回。逐 token 的算式與 nb 無關（明確的 fmaf），重放 = 逐 token 跑。
// （本體是 __device__ 函式：單一序列的 k_gdn_in 與多序列的 k_gdn_in_ms / k_gdn_in_vms 共用，算式逐位元相同；n = 這次的 token 數 ≤ NB，
// 單一序列 n = NB、驗證的多序列 n = 各序列自己的，每個 token 的算式與 n、NB 無關）
template <int NB, bool EP = false>
__device__ __forceinline__ void gdn_in_body(const float *__restrict__ qkv, const float *__restrict__ a, const float *__restrict__ b,
                                            int ldab, kops_w cw, float *__restrict__ st, const float *__restrict__ An, kops_w dtb,
                                            float *__restrict__ cv, float *__restrict__ gab, const kops_spec *sp, float *pend, int defer, int n) {
    gdep_wait();
    if constexpr (EP) gdep_trigger();
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g < C) {
        const int J = sp ? sp->J : 0, par = sp ? sp->par : 0;
        float s0 = st[g], s1 = st[C + g], s2 = st[2 * C + g];
        for (int i = 0; i < J; i++) { s0 = s1; s1 = s2; s2 = pend[((size_t)par * KOPS_NBMAX + i) * C + g]; }
        if (defer && J > 0) { st[g] = s0; st[C + g] = s1; st[2 * C + g] = s2; }
        float seq[3 + NB];
        seq[0] = s0; seq[1] = s1; seq[2] = s2;
#pragma unroll
        for (int t = 0; t < NB; t++) if (t < n) seq[3 + t] = qkv[(size_t)t * C + g];
        const float w0 = ldw(cw, g * 4), w1 = ldw(cw, g * 4 + 1), w2 = ldw(cw, g * 4 + 2), w3 = ldw(cw, g * 4 + 3);
#pragma unroll
        for (int t = 0; t < NB; t++)
            if (t < n) cv[(size_t)t * C + g] = silu(__fmaf_rn(w3, seq[t + 3], __fmaf_rn(w2, seq[t + 2], __fmaf_rn(w1, seq[t + 1], __fmul_rn(w0, seq[t])))));
        if (defer) {
#pragma unroll
            for (int t = 0; t < NB; t++) if (t < n) pend[((size_t)(par ^ 1) * KOPS_NBMAX + t) * C + g] = seq[3 + t];
        } else {
            st[g] = seq[n]; st[C + g] = seq[n + 1]; st[2 * C + g] = seq[n + 2];
        }
    } else if (g < C + VH) {
        const int j = g - C;
        const float An_j = An[j], dt = ldw(dtb, j);
#pragma unroll
        for (int t = 0; t < NB; t++) {
            if (t >= n) break;
            const float xa = __fadd_rn(a[(size_t)t * ldab + j], dt);
            const float spl = xa > 20.0f ? xa : log1pf(expf(xa));
            gab[t * 2 * VH + j] = __fmul_rn(An_j, spl);
            gab[t * 2 * VH + VH + j] = sigm(b[(size_t)t * ldab + j]);
        }
    }
}
template <int NB, bool EP>
__global__ void __launch_bounds__(256) k_gdn_in(const float *__restrict__ qkv, const float *__restrict__ a, const float *__restrict__ b,
                                                int ldab, kops_w cw, float *__restrict__ st, const float *__restrict__ An, kops_w dtb,
                                                float *__restrict__ cv, float *__restrict__ gab, const kops_spec *sp, float *pend, int defer) {
    gdn_in_body<NB, EP>(qkv, a, b, ldab, cw, st, An, dtb, cv, gab, sp, pend, defer, NB);
}
// 多序列（每個序列 1 個 token）：grid.y = 序列，sq[y].row = 那個 token 的列，conv 狀態 = sq[y].conv 的第 li 層
template <bool EP>
__global__ void __launch_bounds__(256) k_gdn_in_ms(const kops_seq *sq, int li, const float *__restrict__ qkv, const float *__restrict__ a,
                                                   const float *__restrict__ b, int ldab, kops_w cw, const float *__restrict__ An, kops_w dtb,
                                                   float *__restrict__ cv, float *__restrict__ gab) {
    gdep_wait();
    const kops_seq *q = sq + blockIdx.y;
    const size_t r = (size_t)q->row;
    gdn_in_body<1, EP>(qkv + r * C, a + r * ldab, b + r * ldab, ldab, cw, q->conv + (size_t)li * 3 * C, An, dtb, cv + r * C, gab + r * 2 * VH, nullptr,
                   nullptr, 0, 1);
}
// 驗證的多序列（序列 y 有 sq[y].n ≤ NB 個 token，延後寫回）：grid.y = 序列，sq[y].row 起 n 列，待重放緩衝區 = sq[y].conv_pend 的第 li 層
template <int NB, bool EP>
__global__ void __launch_bounds__(256) k_gdn_in_vms(const kops_seq *sq, int li, const float *__restrict__ qkv, const float *__restrict__ a,
                                                    const float *__restrict__ b, int ldab, kops_w cw, const float *__restrict__ An, kops_w dtb,
                                                    float *__restrict__ cv, float *__restrict__ gab) {
    gdep_wait();
    const kops_seq *q = sq + blockIdx.y;
    const size_t r = (size_t)q->row;
    gdn_in_body<NB, EP>(qkv + r * C, a + r * ldab, b + r * ldab, ldab, cw, q->conv + (size_t)li * 3 * C, An, dtb, cv + r * C, gab + r * 2 * VH, q->sp,
                    q->conv_pend + (size_t)li * 2 * KOPS_CONV_PEND, 1, q->n);
}

// ---------------------------------------------------------------- 遞迴 + gated RMSNorm：一個 value head 一個 block（1024 執行緒）
// 執行緒 (warp wi, lane)：狀態的列 4·wi … 4·wi + 3（dk）、欄 4·lane … 4·lane + 3（dv），一列一次 float4（每個 warp 讀連續 512 位元組）。
// 欄的加總（Σ_k）：先在執行緒內加 4 列，再經 shared memory 加 32 個 warp。
// 狀態一步只讀、寫各一次（下一步才再用，那時早已不在 L2）：讀寫用 streaming（ld / st.global.cs，evict-first），不把 L2 裡別的資料擠掉。
constexpr int GS_T = 1024, GS_W = 32;
// 推測解碼：pend 每組 [δ NBMAX·VH·DV][正規化的 k NBMAX·KH·DK][衰減 e^la NBMAX·VH]（KOPS_GDN_PEND 個 float），兩組輪流。
// 先重放第 par 組的 J 步（s = g·s；s = fma(k, δ, s)：與遞迴那一步同樣的運算）；defer 時這次的 δ / k / g 寫到第 par ^ 1 組，
// 狀態只在重放過時寫回。
constexpr size_t PD_D = 0, PD_K = (size_t)KOPS_NBMAX * VH * DV, PD_G = PD_K + (size_t)KOPS_NBMAX * KH * DK;
// yq：gy 的量化（kops_qx；yq.xs = NULL 時不寫），第 0 列 = 這次的第 0 個 token。
// NRQ（GGUF：out_proj 是原始基底的 Q8_0）：不旋轉（呼叫端傳 rot = 0），gy 原值直接量化進 yq。NRQ = false 的實例（官方路徑）不受影響
// LZ（累積幾步才寫回；NB = 1、不推測的 decode）：sp 是這個 slot 的累積計數（J = 還沒寫回的步數，par 一律 0）。先重放那 J 步，算這一步，然後
// J + 1 < k 時把這一步的 δ / k / g 接在第 J 格（這一步只讀第 0 … J − 1 格）、狀態不寫；否則寫回狀態。J 由所有層做完之後的
// k_gdn_lz_adv* 前進，所以同一步的每一層看到同一個 J。重放與遞迴是同一組 __fmul_rn / __fmaf_rn、同樣的 FP32 運算元 → 逐位元相同
template <int NB, bool NRQ = false, int EP = 0, bool LZ = false>
__device__ __forceinline__ void gdn_step_body(const float *__restrict__ cv, const float *__restrict__ gab, float *__restrict__ S,
                                              const float *__restrict__ z, kops_w nw, float *__restrict__ gy, const kops_spec *sp,
                                              float *pend, int defer, int rot, const kops_qx &yq, int n, int k = 1) {
    if constexpr (EP == 0) gdep_wait();
    __shared__ float qs[NB][DK], ks[NB][DK];
    __shared__ __align__(16) float red[GS_W][DV];
    __shared__ float col[DV];
    __shared__ float os[NB][DV];
    const int hv = blockIdx.x, hk = hv / GV, tid = threadIdx.x, lane = tid & 31, wi = tid >> 5;
    float *Sh = S + (size_t)hv * DK * DV;
    float4 s[4];
#pragma unroll
    for (int i = 0; i < 4; i++) s[i] = __ldcs((const float4 *)(Sh + (size_t)(wi * 4 + i) * DV + lane * 4));
    const int J = sp ? sp->J : 0, par = sp ? sp->par : 0;
    const float *pr = pend + (size_t)par * KOPS_GDN_PEND;
    float *pw = pend + (size_t)(par ^ 1) * KOPS_GDN_PEND;
    for (int j = 0; j < J; j++) {
        const float gd = pr[PD_G + j * VH + hv];
        const float4 d = *(const float4 *)(pr + PD_D + ((size_t)j * VH + hv) * DV + lane * 4);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float kk = pr[PD_K + ((size_t)j * KH + hk) * DK + wi * 4 + i];
            s[i].x = __fmul_rn(s[i].x, gd); s[i].y = __fmul_rn(s[i].y, gd); s[i].z = __fmul_rn(s[i].z, gd); s[i].w = __fmul_rn(s[i].w, gd);
            s[i].x = __fmaf_rn(kk, d.x, s[i].x); s[i].y = __fmaf_rn(kk, d.y, s[i].y); s[i].z = __fmaf_rn(kk, d.z, s[i].z); s[i].w = __fmaf_rn(kk, d.w, s[i].w);
        }
    }
    if constexpr (EP > 0) gdep_wait();
    if constexpr (EP > 1) gdep_trigger();
    const bool keep = LZ && J + 1 < k; // LZ：這一步不寫回，記進 pa（第 par 組的第 J 格）
    float *pa = pend + (size_t)par * KOPS_GDN_PEND;
    if (defer && J > 0) { // 驗證：狀態只寫回重放後的那份（這次的遞迴結果不寫；一個 head 只有這個 block 讀寫）
#pragma unroll
        for (int i = 0; i < 4; i++) __stcs((float4 *)(Sh + (size_t)(wi * 4 + i) * DV + lane * 4), s[i]);
    }
    // q / k 的 L2 正規化（warp 2t：q、2t + 1：k）
    if (wi < 2 * n) {
        const int t = wi / 2, isk = wi & 1;
        const float4 v = *(const float4 *)(cv + (size_t)t * C + isk * KH * DK + hk * DK + lane * 4);
        // Strata（q4_gdn.cu 的 conv_l2_kernel）：L2 正規化 x·rsqrt(Σx² + 1e-6)，q 另乘 1/√128（eps 加在平方和上，不是平均）
        const float r = rsqrtf(warp_sum(__fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.y, v.y, __fmul_rn(v.x, v.x))))) + KOPS_EPS);
        const float sc = isk ? r : r * rsqrtf((float)DK);
        float *dst = isk ? ks[t] : qs[t];
        const float4 o = make_float4(__fmul_rn(v.x, sc), __fmul_rn(v.y, sc), __fmul_rn(v.z, sc), __fmul_rn(v.w, sc));
        dst[lane * 4] = o.x; dst[lane * 4 + 1] = o.y; dst[lane * 4 + 2] = o.z; dst[lane * 4 + 3] = o.w;
        if (defer && isk && hv == hk * GV) *(float4 *)(pw + PD_K + ((size_t)t * KH + hk) * DK + lane * 4) = o;
        if constexpr (LZ)
            if (keep && isk && hv == hk * GV) *(float4 *)(pa + PD_K + ((size_t)J * KH + hk) * DK + lane * 4) = o;
    }
    __syncthreads();
#pragma unroll 1
    for (int t = 0; t < n; t++) {
        const float gdec = __expf(gab[t * 2 * VH + hv]), be = gab[t * 2 * VH + VH + hv];
        if (defer && tid == 0) pw[PD_G + t * VH + hv] = gdec;
        if constexpr (LZ)
            if (keep && tid == 0) pa[PD_G + J * VH + hv] = gdec;
        float kk[4], qq[4];
#pragma unroll
        for (int i = 0; i < 4; i++) { kk[i] = ks[t][wi * 4 + i]; qq[i] = qs[t][wi * 4 + i]; }
        // mem = Σ_k (g·S)[k][c]·k[k]
        float4 m = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            s[i].x = __fmul_rn(s[i].x, gdec); s[i].y = __fmul_rn(s[i].y, gdec); s[i].z = __fmul_rn(s[i].z, gdec); s[i].w = __fmul_rn(s[i].w, gdec);
            m.x = __fmaf_rn(s[i].x, kk[i], m.x); m.y = __fmaf_rn(s[i].y, kk[i], m.y); m.z = __fmaf_rn(s[i].z, kk[i], m.z); m.w = __fmaf_rn(s[i].w, kk[i], m.w);
        }
        *(float4 *)&red[wi][lane * 4] = m;
        __syncthreads();
        if (tid < DV) {
            float a = 0;
#pragma unroll 8
            for (int q = 0; q < GS_W; q++) a += red[q][tid];
            const float dl = __fmul_rn(be, __fsub_rn(cv[(size_t)t * C + 2 * KH * DK + hv * DV + tid], a)); // δ
            col[tid] = dl;
            if (defer) pw[PD_D + ((size_t)t * VH + hv) * DV + tid] = dl;
            if constexpr (LZ)
                if (keep) pa[PD_D + ((size_t)J * VH + hv) * DV + tid] = dl;
        }
        __syncthreads();
        const float4 d = *(const float4 *)&col[lane * 4];
        float4 o = make_float4(0, 0, 0, 0);
#pragma unroll
        for (int i = 0; i < 4; i++) {
            s[i].x = __fmaf_rn(kk[i], d.x, s[i].x); s[i].y = __fmaf_rn(kk[i], d.y, s[i].y); s[i].z = __fmaf_rn(kk[i], d.z, s[i].z); s[i].w = __fmaf_rn(kk[i], d.w, s[i].w);
            o.x = __fmaf_rn(s[i].x, qq[i], o.x); o.y = __fmaf_rn(s[i].y, qq[i], o.y); o.z = __fmaf_rn(s[i].z, qq[i], o.z); o.w = __fmaf_rn(s[i].w, qq[i], o.w);
        }
        *(float4 *)&red[wi][lane * 4] = o;
        __syncthreads();
        if (tid < DV) {
            float a = 0;
#pragma unroll 8
            for (int q = 0; q < GS_W; q++) a += red[q][tid];
            os[t][tid] = a;
        }
        // 下一輪寫 red 之前要等這輪讀完：下一輪第一個 __syncthreads 之前只寫 red（寫 red 在讀 col 之後），所以這裡要同步
        __syncthreads();
    }
    if (!defer && !keep) {
#pragma unroll
        for (int i = 0; i < 4; i++) __stcs((float4 *)(Sh + (size_t)(wi * 4 + i) * DV + lane * 4), s[i]);
    }
    // gated RMSNorm：warp t 做第 t 個 token
    if (wi < n) {
        const int t = wi;
        const float4 v = *(const float4 *)&os[t][lane * 4];
        const float r = rsqrtf(warp_sum(__fmaf_rn(v.w, v.w, __fmaf_rn(v.z, v.z, __fmaf_rn(v.y, v.y, __fmul_rn(v.x, v.x))))) / DV + KOPS_EPS);
        const size_t b0 = (size_t)t * VH * DV + hv * DV + lane * 4;
        const float4 zz = *(const float4 *)(z + b0);
        float4 y;
        y.x = v.x * r * ldw(nw, lane * 4) * sigm(zz.x);
        y.y = v.y * r * ldw(nw, lane * 4 + 1) * sigm(zz.y);
        y.z = v.z * r * ldw(nw, lane * 4 + 2) * sigm(zz.z);
        y.w = v.w * r * ldw(nw, lane * 4 + 3) * sigm(zz.w);
        if (rot) { // out_proj（S8_K）的輸入：一個 head 剛好一段 128
            float f[4] = {y.x, y.y, y.z, y.w};
            fwht128_warp(f, lane);
            y = make_float4(f[0], f[1], f[2], f[3]);
            if (yq.xs) qx_put4(yq, f, lane, b0);
        }
        if constexpr (NRQ) {
            if (yq.xs) {
                const float f[4] = {y.x, y.y, y.z, y.w};
                qx_put4(yq, f, lane, b0);
            }
        }
        *(float4 *)(gy + b0) = y;
    }
}
template <int NB, int EP>
__global__ void __launch_bounds__(GS_T) k_gdn_step(const float *__restrict__ cv, const float *__restrict__ gab, float *__restrict__ S,
                                                   const float *__restrict__ z, kops_w nw, float *__restrict__ gy, const kops_spec *sp,
                                                   float *pend, int defer, int rot, kops_qx yq) {
    gdn_step_body<NB, false, EP>(cv, gab, S, z, nw, gy, sp, pend, defer, rot, yq, NB);
}
// 多序列：grid (VH, 序列)，狀態 = sq[y].S 的第 li 層
template <int EP>
__global__ void __launch_bounds__(GS_T) k_gdn_step_ms(const kops_seq *sq, int li, const float *__restrict__ cv, const float *__restrict__ gab,
                                                      const float *__restrict__ z, kops_w nw, float *__restrict__ gy, int rot, kops_qx yq) {
    if constexpr (EP == 0) gdep_wait();
    const kops_seq *q = sq + blockIdx.y;
    const size_t r = (size_t)q->row;
    gdn_step_body<1, false, EP>(cv + r * C, gab + r * 2 * VH, q->S + (size_t)li * VH * DK * DV, z + r * VH * DV, nw, gy + r * VH * DV, nullptr, nullptr, 0, rot,
                     qx_row(yq, r, VH * DV), 1);
}
// 驗證的多序列：grid (VH, 序列)，sq[y].row 起 sq[y].n ≤ NB 列，待重放緩衝區 = sq[y].gdn_pend 的第 li 層
template <int NB, int EP>
__global__ void __launch_bounds__(GS_T) k_gdn_step_vms(const kops_seq *sq, int li, const float *__restrict__ cv, const float *__restrict__ gab,
                                                       const float *__restrict__ z, kops_w nw, float *__restrict__ gy, int rot, kops_qx yq) {
    if constexpr (EP == 0) gdep_wait();
    const kops_seq *q = sq + blockIdx.y;
    const size_t r = (size_t)q->row;
    gdn_step_body<NB, false, EP>(cv + r * C, gab + r * 2 * VH, q->S + (size_t)li * VH * DK * DV, z + r * VH * DV, nw, gy + r * VH * DV, q->sp,
                      q->gdn_pend + (size_t)li * 2 * KOPS_GDN_PEND, 1, rot, qx_row(yq, r, VH * DV), q->n);
}

// NRQ 版（新符號；官方的 k_gdn_step / _ms / _vms 不變）：rot = 0、gy 原值量化進 yq
template <int NB, int EP>
__global__ void __launch_bounds__(GS_T) k_gdn_step_q(const float *__restrict__ cv, const float *__restrict__ gab, float *__restrict__ S,
                                                     const float *__restrict__ z, kops_w nw, float *__restrict__ gy, const kops_spec *sp,
                                                     float *pend, int defer, kops_qx yq) {
    gdn_step_body<NB, true, EP>(cv, gab, S, z, nw, gy, sp, pend, defer, 0, yq, NB);
}
template <int EP>
__global__ void __launch_bounds__(GS_T) k_gdn_step_ms_q(const kops_seq *sq, int li, const float *__restrict__ cv, const float *__restrict__ gab,
                                                        const float *__restrict__ z, kops_w nw, float *__restrict__ gy, kops_qx yq) {
    if constexpr (EP == 0) gdep_wait();
    const kops_seq *q = sq + blockIdx.y;
    const size_t r = (size_t)q->row;
    gdn_step_body<1, true, EP>(cv + r * C, gab + r * 2 * VH, q->S + (size_t)li * VH * DK * DV, z + r * VH * DV, nw, gy + r * VH * DV, nullptr, nullptr, 0,
                           0, qx_row(yq, r, VH * DV), 1);
}
template <int NB, int EP>
__global__ void __launch_bounds__(GS_T) k_gdn_step_vms_q(const kops_seq *sq, int li, const float *__restrict__ cv, const float *__restrict__ gab,
                                                         const float *__restrict__ z, kops_w nw, float *__restrict__ gy, kops_qx yq) {
    if constexpr (EP == 0) gdep_wait();
    const kops_seq *q = sq + blockIdx.y;
    const size_t r = (size_t)q->row;
    gdn_step_body<NB, true, EP>(cv + r * C, gab + r * 2 * VH, q->S + (size_t)li * VH * DK * DV, z + r * VH * DV, nw, gy + r * VH * DV, q->sp,
                            q->gdn_pend + (size_t)li * 2 * KOPS_GDN_PEND, 1, 0, qx_row(yq, r, VH * DV), q->n);
}

// ---------------------------------------------------------------- 累積幾步才寫回（LZ；見 gdn_step_body）：NB = 1，單一序列與多序列。
// 多序列的 sq[y].sp = 那個 slot 的累積計數、sq[y].gdn_pend = 它的待重放緩衝區（都用第 0 組）
template <bool NRQ, int EP>
__global__ void __launch_bounds__(GS_T) k_gdn_step_lz(const float *__restrict__ cv, const float *__restrict__ gab, float *__restrict__ S,
                                                      const float *__restrict__ z, kops_w nw, float *__restrict__ gy, const kops_spec *lz,
                                                      float *pend, int k, int rot, kops_qx yq) {
    gdn_step_body<1, NRQ, EP, true>(cv, gab, S, z, nw, gy, lz, pend, 0, NRQ ? 0 : rot, yq, 1, k);
}
template <bool NRQ, int EP>
__global__ void __launch_bounds__(GS_T) k_gdn_step_lz_ms(const kops_seq *sq, int li, const float *__restrict__ cv, const float *__restrict__ gab,
                                                         const float *__restrict__ z, kops_w nw, float *__restrict__ gy, int k, int rot, kops_qx yq) {
    if constexpr (EP == 0) gdep_wait();
    const kops_seq *q = sq + blockIdx.y;
    const size_t r = (size_t)q->row;
    gdn_step_body<1, NRQ, EP, true>(cv + r * C, gab + r * 2 * VH, q->S + (size_t)li * VH * DK * DV, z + r * VH * DV, nw, gy + r * VH * DV, q->sp,
                                    q->gdn_pend + (size_t)li * 2 * KOPS_GDN_PEND, 0, NRQ ? 0 : rot, qx_row(yq, r, VH * DV), 1, k);
}
// 所有層做完之後：J + 1 < k 時 J += 1，否則（這一步寫回了）J = 0
__device__ __forceinline__ void lz_adv(kops_spec *lz, int k) { lz->J = lz->J + 1 < k ? lz->J + 1 : 0; }
__global__ void k_gdn_lz_adv(kops_spec *lz, int k) {
    gdep_wait();
    if (threadIdx.x == 0) lz_adv(lz, k);
}
__global__ void k_gdn_lz_adv_ms(int ns, const kops_seq *sq, int k) {
    gdep_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ns) lz_adv(const_cast<kops_spec *>(sq[i].sp), k);
}

} // namespace kops

using namespace kops;

// k_gdn_step* 的 EP 是樣板參數：依 gdn_ep_step(s) 選一份（一次呼叫只能用一次）
#define GDN_EP_SWITCH(F)                                                                                                          \
    switch (gdn_ep_step(s)) {                                                                                                     \
    case 0: F(0) case 1: F(1) default: F(2)                                                                                       \
    }

extern "C" int kops_gdn_in(kops_stream s, int nb, const float *qkv, const float *a, const float *b, int ldab, kops_w conv_w, float *conv_st,
                           const float *A_neg, kops_w dt_bias, float *cv, float *gab, const kops_spec *sp, float *pend, int defer) {
    if ((sp || defer) && !pend) return (int)cudaErrorInvalidValue;
    g_in = s;
#define G(NB, EP) launch(s, dim3((C + VH + 255) / 256), dim3(256), 0, k_gdn_in<NB, EP>, qkv, a, b, ldab, conv_w, conv_st, A_neg, dt_bias, cv, gab, sp, pend, defer)
#define F(NB) (gdn_ep() ? G(NB, true) : G(NB, false))
    KOPS_NB_SWITCH(nb, F)
#undef F
#undef G
}

extern "C" int kops_gdn_step(kops_stream s, int nb, const float *cv, const float *gab, float *S, const float *z, kops_w norm_w, float *gy,
                             const kops_spec *sp, float *pend, int defer, int rot, const kops_qx *yq) {
    if ((sp || defer) && !pend) return (int)cudaErrorInvalidValue;
    if (yq && !rot) {
#define F(NB) launch(s, dim3(VH), dim3(GS_T), 0, k_gdn_step_q<NB, EP_>, cv, gab, S, z, norm_w, gy, sp, pend, defer, qx_arg(yq))
#define G(EP) { constexpr int EP_ = EP; KOPS_NB_SWITCH(nb, F) }
        GDN_EP_SWITCH(G)
#undef F
    }
#define F(NB) launch(s, dim3(VH), dim3(GS_T), 0, k_gdn_step<NB, EP_>, cv, gab, S, z, norm_w, gy, sp, pend, defer, rot, qx_arg(yq))
    GDN_EP_SWITCH(G)
#undef F
#undef G
}

extern "C" int kops_gdn_in_ms(kops_stream s, int ns, const kops_seq *sq, int li, const float *qkv, const float *a, const float *b, int ldab,
                              kops_w conv_w, const float *A_neg, kops_w dt_bias, float *cv, float *gab) {
    if (ns < 1 || ns > 65535) return (int)cudaErrorInvalidValue;
    g_in = s;
    return launch(s, dim3((C + VH + 255) / 256, ns), dim3(256), 0, gdn_ep() ? k_gdn_in_ms<true> : k_gdn_in_ms<false>, sq, li, qkv, a, b, ldab, conv_w, A_neg,
                  dt_bias, cv, gab);
}

extern "C" int kops_gdn_step_ms(kops_stream s, int ns, const kops_seq *sq, int li, const float *cv, const float *gab, const float *z, kops_w norm_w,
                                float *gy, int rot, const kops_qx *yq) {
    if (ns < 1 || ns > 65535) return (int)cudaErrorInvalidValue;
#define G(EP)                                                                                                                                    \
    {                                                                                                                                            \
        if (yq && !rot) return launch(s, dim3(VH, ns), dim3(GS_T), 0, k_gdn_step_ms_q<EP>, sq, li, cv, gab, z, norm_w, gy, qx_arg(yq));          \
        return launch(s, dim3(VH, ns), dim3(GS_T), 0, k_gdn_step_ms<EP>, sq, li, cv, gab, z, norm_w, gy, rot, qx_arg(yq));                       \
    }
    GDN_EP_SWITCH(G)
#undef G
}

extern "C" int kops_gdn_in_vms(kops_stream s, int ns, int nmax, const kops_seq *sq, int li, const float *qkv, const float *a, const float *b, int ldab,
                               kops_w conv_w, const float *A_neg, kops_w dt_bias, float *cv, float *gab) {
    if (ns < 1 || ns > 65535) return (int)cudaErrorInvalidValue;
    g_in = s;
#define G(NB, EP) launch(s, dim3((C + VH + 255) / 256, ns), dim3(256), 0, k_gdn_in_vms<NB, EP>, sq, li, qkv, a, b, ldab, conv_w, A_neg, dt_bias, cv, gab)
#define F(NB) (gdn_ep() ? G(NB, true) : G(NB, false))
    KOPS_NB_SWITCH(nmax, F)
#undef F
#undef G
}

extern "C" int kops_gdn_step_vms(kops_stream s, int ns, int nmax, const kops_seq *sq, int li, const float *cv, const float *gab, const float *z,
                                 kops_w norm_w, float *gy, int rot, const kops_qx *yq) {
    if (ns < 1 || ns > 65535) return (int)cudaErrorInvalidValue;
#define G(EP) { constexpr int EP_ = EP; KOPS_NB_SWITCH(nmax, F) }
    if (yq && !rot) {
#define F(NB) launch(s, dim3(VH, ns), dim3(GS_T), 0, k_gdn_step_vms_q<NB, EP_>, sq, li, cv, gab, z, norm_w, gy, qx_arg(yq))
        GDN_EP_SWITCH(G)
#undef F
    }
#define F(NB) launch(s, dim3(VH, ns), dim3(GS_T), 0, k_gdn_step_vms<NB, EP_>, sq, li, cv, gab, z, norm_w, gy, rot, qx_arg(yq))
    GDN_EP_SWITCH(G)
#undef F
#undef G
}

extern "C" int kops_gdn_step_lz(kops_stream s, const float *cv, const float *gab, float *S, const float *z, kops_w norm_w, float *gy,
                                const kops_spec *lz, float *pend, int k, int rot, const kops_qx *yq) {
    if (!lz || !pend || k < 1 || k > KOPS_NBMAX) return (int)cudaErrorInvalidValue;
    const bool nrq = yq && !rot;
#define G(EP)                                                                                                                                    \
    return launch(s, dim3(VH), dim3(GS_T), 0, nrq ? k_gdn_step_lz<true, EP> : k_gdn_step_lz<false, EP>, cv, gab, S, z, norm_w, gy, lz, pend, k, rot, \
                  qx_arg(yq));
    GDN_EP_SWITCH(G)
#undef G
}
extern "C" int kops_gdn_step_lz_ms(kops_stream s, int ns, const kops_seq *sq, int li, const float *cv, const float *gab, const float *z, kops_w norm_w,
                                   float *gy, int k, int rot, const kops_qx *yq) {
    if (ns < 1 || ns > 65535 || k < 1 || k > KOPS_NBMAX) return (int)cudaErrorInvalidValue;
    const bool nrq = yq && !rot;
#define G(EP)                                                                                                                                    \
    return launch(s, dim3(VH, ns), dim3(GS_T), 0, nrq ? k_gdn_step_lz_ms<true, EP> : k_gdn_step_lz_ms<false, EP>, sq, li, cv, gab, z, norm_w, gy, k, rot, \
                  qx_arg(yq));
    GDN_EP_SWITCH(G)
#undef G
}
extern "C" int kops_gdn_lz_adv(kops_stream s, kops_spec *lz, int k) { return launch(s, dim3(1), dim3(1), 0, k_gdn_lz_adv, lz, k); }
extern "C" int kops_gdn_lz_adv_ms(kops_stream s, int ns, const kops_seq *sq, int k) {
    if (ns < 1) return (int)cudaErrorInvalidValue;
    return launch(s, dim3((ns + 63) / 64), dim3(64), 0, k_gdn_lz_adv_ms, ns, sq, k);
}
