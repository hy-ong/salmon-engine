// CUDA engine 的小 kernel（介面見 eng.h）
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdint.h>
#include <utility>
#include "eng.h"
#include "kops/kops.h"

static bool g_pdl = false;
extern "C" void eng_set_pdl(bool on) { g_pdl = on; }
extern "C" bool eng_pdl_on(void) { return g_pdl; }

__device__ __forceinline__ void gdep_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

template <typename... KArgs, typename... Args>
static int launch(eng_stream s, dim3 g, dim3 b, void (*k)(KArgs...), Args &&...args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g;
    cfg.blockDim = b;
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

// ---------------------------------------------------------------- token 歷史、位置
__global__ void k_hist_put(int nb, const int32_t *tok, int32_t *hist, const int32_t *pos) {
    gdep_wait();
    const int t = threadIdx.x;
    if (t < nb) hist[*pos + 2 + t] = tok[t];
}
extern "C" int eng_hist_put(eng_stream s, int nb, const int32_t *tok, int32_t *hist, const int32_t *pos) {
    return launch(s, dim3(1), dim3(32), k_hist_put, nb, tok, hist, pos);
}
__global__ void k_pos_add(int32_t *pos, int n) {
    gdep_wait();
    if (threadIdx.x == 0) *pos += n;
}
extern "C" int eng_pos_add(eng_stream s, int32_t *pos, int n) { return launch(s, dim3(1), dim3(32), k_pos_add, pos, n); }
__global__ void k_pos_seq(int32_t *out, const int32_t *pos, int n) {
    gdep_wait();
    if ((int)threadIdx.x < n) out[threadIdx.x] = *pos + (int)threadIdx.x;
}
extern "C" int eng_pos_seq(eng_stream s, int32_t *out, const int32_t *pos, int n) { return launch(s, dim3(1), dim3(32), k_pos_seq, out, pos, n); }
// 多序列（kops_seq 表）：序列 i 的 hist[*pos + 2] = tok[row]；*pos += 1
__global__ void k_hist_put_ms(int ns, const kops_seq *sq, const int32_t *tok) {
    gdep_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ns) sq[i].hist[*sq[i].pos + 2] = tok[sq[i].row];
}
extern "C" int eng_hist_put_ms(eng_stream s, int ns, const struct kops_seq *sq, const int32_t *tok) {
    return launch(s, dim3((ns + 63) / 64), dim3(64), k_hist_put_ms, ns, sq, tok);
}
__global__ void k_pos_add_ms(int ns, const kops_seq *sq) {
    gdep_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ns) *sq[i].pos += 1;
}
extern "C" int eng_pos_add_ms(eng_stream s, int ns, const struct kops_seq *sq) { return launch(s, dim3((ns + 63) / 64), dim3(64), k_pos_add_ms, ns, sq); }
// 驗證的多序列：序列 i 的第 t 列（t < n）的位置 vpos[row + t] = *pos + t（逐列 attention 的位置；同 eng_pos_seq）
__global__ void k_vpos_ms(int ns, const kops_seq *sq, int32_t *vpos) {
    gdep_wait();
    const kops_seq *q = sq + blockIdx.x;
    if ((int)threadIdx.x < q->n) vpos[q->row + (int)threadIdx.x] = *q->pos + (int)threadIdx.x;
}
extern "C" int eng_vpos_ms(eng_stream s, int ns, const struct kops_seq *sq, int32_t *vpos) { return launch(s, dim3(ns), dim3(32), k_vpos_ms, ns, sq, vpos); }

// ---------------------------------------------------------------- 推測解碼的重放（版面與算式同 kops gdn.cu / ple.cu）
namespace rp {
constexpr int NB = 8, NL = 30, C = 8192, VH = 32, KH = 16, DK = 128, DV = 128, HCD = 8192;
constexpr size_t GDN_PEND = (size_t)NB * (VH * DV + KH * DK + VH), CONV_PEND = (size_t)NB * C;
constexpr size_t PD_D = 0, PD_K = (size_t)NB * VH * DV, PD_G = PD_K + (size_t)NB * KH * DK;
}
static_assert(rp::NB == KOPS_NBMAX && rp::GDN_PEND == KOPS_GDN_PEND && rp::CONV_PEND == KOPS_CONV_PEND && (size_t)rp::NB * rp::HCD == KOPS_PLE_PEND, "kops.h 的待重放版面");
// DeltaNet 遞迴：每步 s = g·s、s = fma(k, δ, s)（kops k_gdn_step 的重放；HF 的 head 順序：value head hv → key head hv >> 1）。grid (32 head, 30 層)
__global__ void __launch_bounds__(256) k_replay_S(const int32_t *sp, float *S, const float *pend) {
    using namespace rp;
    gdep_wait();
    const int J = sp[0], par = sp[1];
    if (J <= 0) return;
    const int hv = blockIdx.x, li = blockIdx.y, hk = hv / (VH / KH);
    float *Sh = S + ((size_t)li * VH + hv) * DK * DV;
    const float *pr = pend + ((size_t)li * 2 + par) * GDN_PEND;
    for (int e = threadIdx.x; e < DK * DV; e += blockDim.x) {
        const int k = e / DV, c = e % DV;
        float v = Sh[e];
        for (int j = 0; j < J; j++) {
            v = __fmul_rn(v, pr[PD_G + j * VH + hv]);
            v = __fmaf_rn(pr[PD_K + ((size_t)j * KH + hk) * DK + k], pr[PD_D + ((size_t)j * VH + hv) * DV + c], v);
        }
        Sh[e] = v;
    }
}
// conv1d 的狀態（kernel 4：3 個舊的輸入）：依序推進 J 個輸入。grid (C / 256, 30 層)
__global__ void __launch_bounds__(256) k_replay_conv(const int32_t *sp, float *conv, const float *pend) {
    using namespace rp;
    gdep_wait();
    const int J = sp[0], par = sp[1];
    const int g = blockIdx.x * blockDim.x + threadIdx.x, li = blockIdx.y;
    if (J <= 0 || g >= C) return;
    float *st = conv + (size_t)li * 3 * C;
    const float *p = pend + ((size_t)li * 2 + par) * CONV_PEND;
    float s0 = st[g], s1 = st[C + g], s2 = st[2 * C + g];
    for (int i = 0; i < J; i++) { s0 = s1; s1 = s2; s2 = p[(size_t)i * C + g]; }
    st[g] = s0; st[C + g] = s1; st[2 * C + g] = s2;
}
// PLE 的 conv 狀態（9 個舊的 cn）
__global__ void __launch_bounds__(256) k_replay_ple(const int32_t *sp, float *st, const float *pend) {
    using namespace rp;
    gdep_wait();
    const int J = sp[0], par = sp[1];
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (J <= 0 || c >= HCD) return;
    float cs[9];
    for (int q = 0; q < 9; q++) cs[q] = st[q * HCD + c];
    for (int r = 0; r < J; r++) {
        for (int q = 0; q < 8; q++) cs[q] = cs[q + 1];
        cs[8] = pend[((size_t)par * NB + r) * HCD + c];
    }
    for (int q = 0; q < 9; q++) st[q * HCD + c] = cs[q];
}
extern "C" int eng_spec_replay_S(eng_stream s, const int32_t *sp, float *S, const float *gdn_pend) {
    return launch(s, dim3(rp::VH, rp::NL), dim3(256), k_replay_S, sp, S, gdn_pend);
}
extern "C" int eng_spec_replay(eng_stream s, const int32_t *sp, float *S, float *conv, float *plest, const float *gdn_pend, const float *conv_pend,
                               const float *ple_pend) {
    using namespace rp;
    int e = eng_spec_replay_S(s, sp, S, gdn_pend);
    if (!e) e = launch(s, dim3(C / 256, NL), dim3(256), k_replay_conv, sp, conv, conv_pend);
    if (!e) e = launch(s, dim3(HCD / 256), dim3(256), k_replay_ple, sp, plest, ple_pend);
    return e;
}

// grid (NF_G, 列)：一個 block 只掃一列的一段（一個 block 掃整列 248320 個 logits 要 ~90 µs）；bad 先清 0，有非有限值的 block 再 atomicOr
constexpr int NF_G = 64;
__global__ void __launch_bounds__(256) k_nonfinite(const float *logits, int n, int ld, int32_t *bad) {
    gdep_wait();
    const float *lg = logits + (size_t)blockIdx.y * ld;
    int b = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) b |= !isfinite(lg[i]);
    b = __syncthreads_or(b);
    if (threadIdx.x == 0 && b) atomicOr(&bad[blockIdx.y], 1);
}
extern "C" int eng_nonfinite(eng_stream s, int nb, const float *logits, int n, int ld, int32_t *bad) {
    if (cudaMemsetAsync(bad, 0, (size_t)nb * 4, (cudaStream_t)s) != cudaSuccess) return (int)cudaGetLastError();
    return launch(s, dim3(NF_G, nb), dim3(256), k_nonfinite, logits, n, ld, bad);
}

// ---------------------------------------------------------------- decode 迴圈控制
__global__ void k_loop_ctl(const int32_t *tok, eng_ring *R, const int32_t *bad, cudaGraphConditionalHandle h) {
    gdep_wait();
    if (threadIdx.x) return;
    const int32_t t = *tok;
    const int n = R->n;
    bool stop = false;
    if (bad && *bad) stop = true;
    else {
        R->ring[n] = t;
        __threadfence_system();
        R->n = n + 1;
        for (int i = 0; i < R->nstop; i++) stop |= R->stop[i] == t;
        if (n + 1 >= R->max) stop = true;
    }
    if (R->cancel) stop = true;
    if (stop) {
        __threadfence_system();
        R->done = 1;
    }
    cudaGraphSetConditional(h, stop ? 0u : 1u);
}
extern "C" int eng_loop_ctl(eng_stream s, const int32_t *tok, eng_ring *ring, const int32_t *bad, unsigned long long handle) {
    return launch(s, dim3(1), dim3(32), k_loop_ctl, tok, ring, bad, (cudaGraphConditionalHandle)handle);
}
