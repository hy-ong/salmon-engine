// kops：PLE 的 GPU 部分（同 v1.8.0 kernels/gg_ple.metal 的 gp_hcnorm_w32 / gp_ple_gate 與 engine.metal 的 k_ple_conv，合成一個 kernel）
// 與等 CPU 查表完成的 kops_ple_wait。
#include "common.cuh"

namespace kops {
constexpr int D = KOPS_D, HC = KOPS_HC, HCD = KOPS_HCD;
constexpr int PT = 1024, PJ = (D + PT - 1) / PT; // 每個執行緒最多 PJ 個元素

// grid：HC（一條流一個 block）× 1024。token 依序處理（conv 狀態跨 token；每個元素的 9 步狀態放暫存器）。
// 推測解碼：先把 pend 第 par 組的 J 個 cn 接到狀態後面；defer 時這次的 cn 寫到第 par ^ 1 組、狀態只在重放過時寫回。
// 逐 token 的算式寫死捨入（__fmaf_rn / __fmul_rn），與 nb 無關：驗證後接受 k 個 = 逐 token 跑 k 個。n = 這次的 token 數（模板的 NB 不用）
template <int NB>
__device__ __forceinline__ void ple_body(float *h, const float *key, const float *val, kops_w nk, kops_w nq, kops_w nc, kops_w cw, float *st,
                                         const kops_spec *sp, float *pend, int defer, int n, bool ed) {
    gdep_wait_go(ed);
    __shared__ float tmp[32];
    const int s = blockIdx.x, tid = threadIdx.x;
    const int J = sp ? sp->J : 0, par = sp ? sp->par : 0;
    float cs[PJ][9];
#pragma unroll
    for (int j = 0; j < PJ; j++) {
        const int i = tid + j * PT, c = s * D + (i < D ? i : 0);
#pragma unroll
        for (int q = 0; q < 9; q++) cs[j][q] = st[q * HCD + c];
        for (int r = 0; r < J; r++) {
#pragma unroll
            for (int q = 0; q < 8; q++) cs[j][q] = cs[j][q + 1];
            cs[j][8] = pend[((size_t)par * KOPS_NBMAX + r) * HCD + c];
        }
        if (defer && J > 0 && i < D)
#pragma unroll
            for (int q = 0; q < 9; q++) st[q * HCD + c] = cs[j][q];
    }
#pragma unroll 1
    for (int t = 0; t < n; t++) {
        float kv[PJ], hv[PJ], vv[PJ];
        float sk = 0, sh = 0;
#pragma unroll
        for (int j = 0; j < PJ; j++) {
            const int i = tid + j * PT;
            kv[j] = hv[j] = vv[j] = 0;
            if (i < D) {
                kv[j] = key[(size_t)t * HCD + s * D + i];
                hv[j] = h[(size_t)t * HCD + s * D + i];
                vv[j] = val[(size_t)t * D + i];
                sk = __fmaf_rn(kv[j], kv[j], sk);
                sh = __fmaf_rn(hv[j], hv[j], sh);
            }
        }
        const float rk = rsqrtf(block_sum(sk, tmp) / D + KOPS_EPS), rq = rsqrtf(block_sum(sh, tmp) / D + KOPS_EPS);
        float dot = 0;
#pragma unroll
        for (int j = 0; j < PJ; j++) {
            const int i = tid + j * PT;
            if (i < D)
                dot = __fmaf_rn(__fmul_rn(__fmul_rn(kv[j], rk), ldw(nk, s * D + i)), __fmul_rn(__fmul_rn(hv[j], rq), ldw(nq, s * D + i)), dot);
        }
        float g = block_sum(dot, tmp) / sqrtf((float)D);
        g = __fmul_rn(sqrtf(fmaxf(fabsf(g), 1e-6f)), (g > 0 ? 1.0f : g < 0 ? -1.0f : 0.0f));
        const float sg = sigm(g);
        float sgt = 0;
#pragma unroll
        for (int j = 0; j < PJ; j++) { vv[j] = __fmul_rn(vv[j], sg); sgt = __fmaf_rn(vv[j], vv[j], sgt); } // gated
        const float rc = rsqrtf(block_sum(sgt, tmp) / D + KOPS_EPS);
#pragma unroll
        for (int j = 0; j < PJ; j++) {
            const int i = tid + j * PT;
            if (i >= D) continue;
            const int c = s * D + i;
            const float x = __fmul_rn(__fmul_rn(vv[j], rc), ldw(nc, c));
            // full = [狀態 0..8, x]，取 full[0]、full[3]、full[6]、full[9]
            const float o = __fmaf_rn(ldw(cw, c * 4 + 3), x, __fmaf_rn(ldw(cw, c * 4 + 2), cs[j][6],
                                      __fmaf_rn(ldw(cw, c * 4 + 1), cs[j][3], __fmul_rn(ldw(cw, c * 4), cs[j][0]))));
            h[(size_t)t * HCD + c] = __fadd_rn(__fadd_rn(hv[j], vv[j]), silu(o));
#pragma unroll
            for (int q = 0; q < 8; q++) cs[j][q] = cs[j][q + 1];
            cs[j][8] = x;
            if (defer) pend[((size_t)(par ^ 1) * KOPS_NBMAX + t) * HCD + c] = x;
        }
    }
    if (!defer)
#pragma unroll
        for (int j = 0; j < PJ; j++) {
            const int i = tid + j * PT;
            if (i >= D) continue;
#pragma unroll
            for (int q = 0; q < 9; q++) st[q * HCD + s * D + i] = cs[j][q];
        }
}
template <int NB>
__global__ void __launch_bounds__(PT) k_ple(float *h, const float *key, const float *val, kops_w nk, kops_w nq, kops_w nc, kops_w cw,
                                            float *st, const kops_spec *sp, float *pend, int defer, bool ed) {
    ple_body<NB>(h, key, val, nk, nq, nc, cw, st, sp, pend, defer, NB, ed);
}
// 多序列（每個序列 1 個 token）：grid (HC, 序列)，狀態 = sq[y].plest
__global__ void __launch_bounds__(PT) k_ple_ms(const kops_seq *sq, float *h, const float *key, const float *val, kops_w nk, kops_w nq, kops_w nc,
                                               kops_w cw, bool ed) {
    gdep_wait();
    const kops_seq *q = sq + blockIdx.y;
    const size_t r = (size_t)q->row;
    ple_body<1>(h + r * HCD, key + r * HCD, val + r * D, nk, nq, nc, cw, q->plest, nullptr, nullptr, 0, 1, ed);
}
// 驗證的多序列（序列 y 有 sq[y].n 個 token，延後寫回）：grid (HC, 序列)，待重放緩衝區 = sq[y].ple_pend
__global__ void __launch_bounds__(PT) k_ple_vms(const kops_seq *sq, float *h, const float *key, const float *val, kops_w nk, kops_w nq, kops_w nc,
                                                kops_w cw, bool ed) {
    gdep_wait();
    const kops_seq *q = sq + blockIdx.y;
    const size_t r = (size_t)q->row;
    ple_body<KOPS_NBMAX>(h + r * HCD, key + r * HCD, val + r * D, nk, nq, nc, cw, q->plest, q->sp, q->ple_pend, 1, q->n, ed);
}

__device__ __forceinline__ uint32_t ld_acquire_sys(const volatile uint32_t *p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint64_t gtimer() {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
__global__ void k_ple_wait(const volatile uint32_t *flag, uint32_t *seq, uint32_t timeout_us) {
    gdep_wait();
    const uint32_t want = (*seq & 0x7fffffffu) + 1;
    const uint64_t t0 = gtimer();
    for (;;) {
        if ((int32_t)(ld_acquire_sys(flag) - want) >= 0) { *seq = want; break; }
        if (gtimer() - t0 > (uint64_t)timeout_us * 1000) { *seq = want | 0x80000000u; break; }
        __nanosleep(100);
    }
    __threadfence_system();
}
} // namespace kops

using namespace kops;

extern "C" int kops_ple(kops_stream s, int nb, float *h, const float *key, const float *val, kops_w nk, kops_w nq, kops_w nc, kops_w conv_w,
                        float *st, const kops_spec *sp, float *pend, int defer) {
    if ((sp || defer) && !pend) return (int)cudaErrorInvalidValue;
#define F(NB) launch(s, dim3(HC), dim3(PT), 0, k_ple<NB>, h, key, val, nk, nq, nc, conv_w, st, sp, pend, defer, early(PDLE_PLE))
    KOPS_NB_SWITCH(nb, F)
#undef F
}

extern "C" int kops_ple_wait(kops_stream s, const volatile uint32_t *flag, uint32_t *seq, uint32_t timeout_us) {
    return launch(s, dim3(1), dim3(1), 0, k_ple_wait, flag, seq, timeout_us);
}

// ---------------------------------------------------------------- GPU 查表（同 ple_cpu.c 的 ng_row / do_unit + FWHT-128，逐位元相同）
namespace kops {
// grid：nb × 16 個 warp（warp h = 第 h 個 head 的 128 維，lane 4 個值）。
// RAW（GGUF：key / value 是原始基底的 Q8_0）：不做 FWHT，e 原值寫進 dst，eq 不是 NULL 時同時量化（第 z 列，K = D）。RAW = false 的實例（官方路徑）不受影響
template <bool RAW = false>
__device__ __forceinline__ void ple_gather_body(const kops_ple_tab &t, size_t rowb, const int32_t *hist, const int32_t *pos_p, float *dst, int z,
                                                bool ed, const kops_qx &eq = kops_qx{}) {
    gdep_wait_go(ed);
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31, p = *pos_p + z + 2;
    const int64_t eos = t.eos, t0 = hist[p], t1 = hist[p - 1], t2 = hist[p - 2];
    const int64_t s1 = t1 != eos ? t1 : eos, s2 = (t1 != eos && t2 != eos) ? t2 : eos;
    uint64_t mixed = (uint64_t)t0 * (uint64_t)t.mult[0] ^ (uint64_t)s1 * (uint64_t)t.mult[1];
    if (h >= 8) mixed ^= (uint64_t)s2 * (uint64_t)t.mult[2];
    uint64_t row = mixed % (uint64_t)t.size[h] + (uint64_t)t.off[h];
    if (row >= t.nrows) row = 0;
    const uint8_t *r = t.tab + row * rowb;
    float v[4];
    if (t.fmt == KOPS_BF16) { // 8 位元組（表的起點 16 位元組對齊，列 256 位元組）
        const uint2 b = *(const uint2 *)(r + lane * 8);
        v[0] = bf_lo(b.x); v[1] = bf_hi(b.x); v[2] = bf_lo(b.y); v[3] = bf_hi(b.y);
    } else { // Q8_0：一塊 34 位元組（d f16、32 個 int8）；列 136 位元組不一定對齊，逐位元組讀
        const uint8_t *b = r + (lane >> 3) * 34;
        const float d = __half2float(__ushort_as_half((uint16_t)(b[0] | (b[1] << 8))));
#pragma unroll
        for (int j = 0; j < 4; j++) v[j] = __fmul_rn(d, (float)(int8_t)b[2 + (lane & 7) * 4 + j]);
    }
    if constexpr (RAW) {
        const size_t o = (size_t)z * KOPS_D + h * KOPS_PLE_DIM + lane * 4;
        *(float4 *)(dst + o) = make_float4(v[0], v[1], v[2], v[3]);
        if (eq.xs) qx_put4(eq, v, lane, o);
        return;
    }
    fwht128_warp(v, lane);
    *(float4 *)(dst + (size_t)z * KOPS_D + h * KOPS_PLE_DIM + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}
__global__ void __launch_bounds__(KOPS_PLE_HEADS * 32) k_ple_gather(kops_ple_tab t, size_t rowb, const int32_t *hist, const int32_t *pos_p,
                                                                    float *dst, bool ed) {
    ple_gather_body(t, rowb, hist, pos_p, dst, blockIdx.x, ed);
}
// 多序列：一個 block 一個序列（位置 *sq[x].pos、歷史 sq[x].hist）→ dst 第 sq[x].row 列
__global__ void __launch_bounds__(KOPS_PLE_HEADS * 32) k_ple_gather_ms(kops_ple_tab t, size_t rowb, const kops_seq *sq, float *dst, bool ed) {
    gdep_wait();
    const kops_seq *q = sq + blockIdx.x;
    ple_gather_body(t, rowb, q->hist, q->pos, dst + (size_t)q->row * KOPS_D, 0, ed);
}
// RAW 版（新符號；官方的 k_ple_gather / _ms 不變）
__global__ void __launch_bounds__(KOPS_PLE_HEADS * 32) k_ple_gather_raw(kops_ple_tab t, size_t rowb, const int32_t *hist, const int32_t *pos_p,
                                                                        float *dst, kops_qx eq, bool ed) {
    ple_gather_body<true>(t, rowb, hist, pos_p, dst, blockIdx.x, ed, eq);
}
__global__ void __launch_bounds__(KOPS_PLE_HEADS * 32) k_ple_gather_raw_ms(kops_ple_tab t, size_t rowb, const kops_seq *sq, float *dst, kops_qx eq,
                                                                           bool ed) {
    gdep_wait();
    const kops_seq *q = sq + blockIdx.x;
    ple_gather_body<true>(t, rowb, q->hist, q->pos, dst + (size_t)q->row * KOPS_D, 0, ed, qx_row(eq, q->row, KOPS_D));
}
__global__ void k_spec_clear(kops_spec *sp) {
    gdep_wait();
    sp->J = 0;
}
__global__ void k_spec_clear_ms(int ns, const kops_seq *sq) {
    gdep_wait();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ns) ((kops_spec *)sq[i].sp)->J = 0;
}
} // namespace kops

extern "C" int kops_ple_gather_gpu(kops_stream s, int nb, const kops_ple_tab *t, const int32_t *hist, const int32_t *pos, float *dst) {
    const size_t rowb = kops_ple_rowb(t->fmt, t->dim);
    if (nb < 1 || nb > KOPS_NBMAX || !rowb || t->dim != KOPS_PLE_DIM) return (int)cudaErrorInvalidValue;
    if (t->fmt == KOPS_BF16 && ((uintptr_t)t->tab & 15)) return (int)cudaErrorMisalignedAddress;
    return launch(s, dim3(nb), dim3(KOPS_PLE_HEADS * 32), 0, k_ple_gather, *t, rowb, hist, pos, dst, early(PDLE_PLE));
}
extern "C" int kops_spec_clear(kops_stream s, kops_spec *sp) { return launch(s, dim3(1), dim3(1), 0, k_spec_clear, sp); }

extern "C" int kops_ple_ms(kops_stream s, int ns, const kops_seq *sq, float *h, const float *key, const float *val, kops_w nk, kops_w nq, kops_w nc,
                           kops_w conv_w) {
    if (ns < 1 || ns > 65535) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(HC, ns), dim3(PT), 0, k_ple_ms, sq, h, key, val, nk, nq, nc, conv_w, early(PDLE_PLE));
}

extern "C" int kops_ple_gather_ms(kops_stream s, int ns, const kops_ple_tab *t, const kops_seq *sq, float *dst) {
    const size_t rowb = kops_ple_rowb(t->fmt, t->dim);
    if (ns < 1 || !rowb || t->dim != KOPS_PLE_DIM) return (int)cudaErrorInvalidValue;
    if (t->fmt == KOPS_BF16 && ((uintptr_t)t->tab & 15)) return (int)cudaErrorMisalignedAddress;
    return launch(s, dim3(ns), dim3(KOPS_PLE_HEADS * 32), 0, k_ple_gather_ms, *t, rowb, sq, dst, early(PDLE_PLE));
}

extern "C" int kops_ple_vms(kops_stream s, int ns, const kops_seq *sq, float *h, const float *key, const float *val, kops_w nk, kops_w nq,
                            kops_w nc, kops_w conv_w) {
    if (ns < 1 || ns > 65535) return (int)cudaErrorInvalidValue;
    return launch(s, dim3(HC, ns), dim3(PT), 0, k_ple_vms, sq, h, key, val, nk, nq, nc, conv_w, early(PDLE_PLE));
}

extern "C" int kops_spec_clear_ms(kops_stream s, int ns, const kops_seq *sq) {
    if (ns < 1) return (int)cudaErrorInvalidValue;
    return launch(s, dim3((ns + 63) / 64), dim3(64), 0, k_spec_clear_ms, ns, sq);
}

extern "C" int kops_ple_gather_raw(kops_stream s, int nb, const kops_ple_tab *t, const int32_t *hist, const int32_t *pos, float *dst,
                                   const kops_qx *eq) {
    const size_t rowb = kops_ple_rowb(t->fmt, t->dim);
    if (nb < 1 || nb > KOPS_NBMAX || !rowb || t->dim != KOPS_PLE_DIM) return (int)cudaErrorInvalidValue;
    if (t->fmt == KOPS_BF16 && ((uintptr_t)t->tab & 15)) return (int)cudaErrorMisalignedAddress;
    return launch(s, dim3(nb), dim3(KOPS_PLE_HEADS * 32), 0, k_ple_gather_raw, *t, rowb, hist, pos, dst, qx_arg(eq), early(PDLE_PLE));
}
// prefill 用：同 kops_ple_gather_gpu / _raw（同一個 kernel，逐位元相同），但 nb 不受 KOPS_NBMAX 限制：一段 n 個 token 一次 launch
// （以前每 8 個一次，4K prefill 要 512 次）。decode 的入口不變
extern "C" int kops_ple_gather_gpu_pf(kops_stream s, int nb, const kops_ple_tab *t, const int32_t *hist, const int32_t *pos, float *dst) {
    const size_t rowb = kops_ple_rowb(t->fmt, t->dim);
    if (nb < 1 || !rowb || t->dim != KOPS_PLE_DIM) return (int)cudaErrorInvalidValue;
    if (t->fmt == KOPS_BF16 && ((uintptr_t)t->tab & 15)) return (int)cudaErrorMisalignedAddress;
    return launch(s, dim3(nb), dim3(KOPS_PLE_HEADS * 32), 0, k_ple_gather, *t, rowb, hist, pos, dst, early(PDLE_PLE));
}
extern "C" int kops_ple_gather_raw_pf(kops_stream s, int nb, const kops_ple_tab *t, const int32_t *hist, const int32_t *pos, float *dst,
                                      const kops_qx *eq) {
    const size_t rowb = kops_ple_rowb(t->fmt, t->dim);
    if (nb < 1 || !rowb || t->dim != KOPS_PLE_DIM) return (int)cudaErrorInvalidValue;
    if (t->fmt == KOPS_BF16 && ((uintptr_t)t->tab & 15)) return (int)cudaErrorMisalignedAddress;
    return launch(s, dim3(nb), dim3(KOPS_PLE_HEADS * 32), 0, k_ple_gather_raw, *t, rowb, hist, pos, dst, qx_arg(eq), early(PDLE_PLE));
}
extern "C" int kops_ple_gather_raw_ms(kops_stream s, int ns, const kops_ple_tab *t, const kops_seq *sq, float *dst, const kops_qx *eq) {
    const size_t rowb = kops_ple_rowb(t->fmt, t->dim);
    if (ns < 1 || !rowb || t->dim != KOPS_PLE_DIM) return (int)cudaErrorInvalidValue;
    if (t->fmt == KOPS_BF16 && ((uintptr_t)t->tab & 15)) return (int)cudaErrorMisalignedAddress;
    return launch(s, dim3(ns), dim3(KOPS_PLE_HEADS * 32), 0, k_ple_gather_raw_ms, *t, rowb, sq, dst, qx_arg(eq), early(PDLE_PLE));
}
