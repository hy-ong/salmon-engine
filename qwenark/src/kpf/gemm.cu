// qwenark kpf：GEMM 的 C API（kpf_gemm.h）：檢查參數、選 tile、分派到 gemm_f16.cu / gemm_lp.cu。
#include <cuda_runtime.h>
#include "gemm.cuh"

namespace kgemm {
int run_f16(int type, int bm, cudaStream_t s, const P &p);
int run_lp(int fmt, int bm, int kby, cudaStream_t s, const P &p);
int raw_k(int type, int *qb);
int f16_kstep();
int f16_rbk();
int f16_raw();
int f16_ns();
int lp_kby();
} // namespace kgemm
extern "C" size_t kpf_gemm_rowbytes_(int type, int K);

namespace {
float *g_sws = nullptr; // split-K 的部分和暫存（kpf_gemm_set_splitws）
size_t g_swn = 0;
__global__ void ksum_k(int T, int N, int ks, size_t sstr, const float *__restrict__ part, float *__restrict__ y, int ldy) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * N) return;
    const int t = (int)(i / N), n = (int)(i % N);
    float v = part[i];
    for (int k = 1; k < ks; k++) v += part[k * sstr + i];
    y[(size_t)t * ldy + n] = v;
}
size_t al256(size_t v) { return (v + 255) & ~(size_t)255; }
// BM：tile 數夠多（≥ 2 輪 48 SM）就用 128，否則 64
int pick_bm(int T, int N) {
    const int nt = (N + kgemm::BN - 1) / kgemm::BN;
    if (T <= 64) return 64;
    return (long)((T + 127) / 128) * nt >= 96 ? 128 : 64;
}
} // namespace

extern "C" int kpf_gemm(kpf_stream s, const kpf_gact *a, const kpf_gw *w, float *y, int ldy, int mode, const float *g, int ldg) {
    using namespace kgemm;
    if (!a || !w || !y || a->fmt != w->fmt || a->K != w->K || w->N <= 0 || a->T <= 0 || ldy < w->N) return KPF_EARG;
    if (mode < KPF_GM_STORE || mode > KPF_GM_ROWS || (mode == KPF_GM_SILU && (!g || ldg < w->N)) || (mode == KPF_GM_ROWS && !g)) return KPF_EARG;
    if (mode == KPF_GM_ROWS && (a->fmt != KPF_GF_F16 || w->sh)) return KPF_EARG;
    const int fmt = a->fmt, K = a->K, N = w->N;
    P p = {};
    p.osc = 1.f;
    p.ks = 1;
    p.A = (const uint8_t *)a->q, p.sa = a->s, p.ab = a->b;
    p.y = y, p.g = g, p.ldy = ldy, p.ldg = ldg, p.mode = mode;
    p.T = a->T, p.N = N, p.K = K;
    const int bm = pick_bm(p.T, N);
    p.mt = (p.T + bm - 1) / bm, p.ntl = (N + BN - 1) / BN;
    { // 一組 M tile 的 activation ≈ KG_GMB 位元組（L2 24 MiB 的一部分），至少 8 個 tile
#ifndef KG_GMB
#define KG_GMB (8 << 20)
#endif
        const size_t rowb = fmt == KPF_GF_F16 ? 2 * (size_t)K : (fmt == KPF_GF_NVF4 || fmt == KPF_GF_MXF4) ? K / 2 : K;
        const long gm = (long)(KG_GMB / (rowb * bm));
        p.gm = (int)(gm < 8 ? 8 : gm > p.mt ? (p.mt > 8 ? p.mt : 8) : gm);
    }
    if (fmt == KPF_GF_F16 && !w->sh) {
        const int ks = f16_kstep();
        if (!w->w || K % ks) return KPF_EARG;
        if ((uintptr_t)w->w & 15) return KPF_EALIGN;
        int qb = 0, rawk = raw_k(w->type, &qb);
        const size_t rowb = kpf_gemm_rowbytes_(w->type, K);
        if (!rawk || !rowb) return KPF_ETYPE;
        p.W = (const uint8_t *)w->w, p.ldw = (int)rowb, p.lda = 2 * K;
        p.nk = K / ks;
        if (w->type == 208) p.osc = 1.f / KG_S8_SC;
        if (f16_raw()) { // raw 段要整除 K，且每段步數 ≥ NS − 1（見 gemm.cuh 的群組說明）
            while (K % rawk && rawk / 2 >= qb && rawk / 2 >= ks * (f16_ns() - 1)) rawk /= 2;
            if (K % rawk || rawk / ks < f16_ns() - 1) return KPF_EARG;
            p.spr = rawk / ks, p.cb = (int)(rowb / (K / rawk));
        }
        p.ks = 1;
        // split-K：N 窄（≤ 5 個 N tile）、K 長的（HC down：N 260、K 8192）切成 kc 段各寫部分和，再加總（順序固定）。
        // kc 只看 N、K（以 2048 列的 tile 數估），不看 T：每列的結果跟 T 無關（分段 prefill 與一次 prefill 逐位元相同）
        const int tref = p.ntl * (2048 / 128), nsb = K / 256;
        if (f16_rbk() && g_sws && (mode == KPF_GM_STORE || mode == KPF_GM_ROWS) && tref < 96 && nsb >= 8) {
            int kc = 1;
            for (int c = 2; c <= 8; c++)
                if (nsb % c == 0) { kc = c; if (tref * c >= 192) break; }
            if ((size_t)kc * p.T * N > g_swn) return KPF_EARG; // 部分和的暫存不夠（kpf_gemm_set_splitws）
            if (kc > 1) {
                float *yo = y;
                const int ldo = ldy;
                p.ks = kc, p.nk /= kc, p.sstr = (size_t)p.T * N, p.y = g_sws, p.ldy = N;
                const int e = run_f16(w->type, bm, (cudaStream_t)s, p);
                if (e) return e;
                const size_t n = (size_t)p.T * N;
                ksum_k<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)s>>>(p.T, N, kc, p.sstr, g_sws, yo, ldo);
                return (int)cudaGetLastError();
            }
        }
        return run_f16(w->type, bm, (cudaStream_t)s, p);
    }
    if (!w->sh || fmt < 0 || fmt >= KPF_GF_N) return KPF_EARG;
    if ((uintptr_t)w->sh & 15) return KPF_EALIGN;
    const bool fp4 = fmt == KPF_GF_NVF4 || fmt == KPF_GF_MXF4, f16 = fmt == KPF_GF_F16;
    if (K % (fp4 ? 128 : f16 ? 32 : 64)) return KPF_EARG;
    const size_t vb = fp4 ? K / 2 : f16 ? 2 * (size_t)K : K;
    const uint8_t *S = (const uint8_t *)w->sh;
    const size_t os = al256(vb * N);
    const size_t ob = os + (fmt == KPF_GF_MXF4 || f16 ? 0 : al256((size_t)N * 4));
    p.W = S, p.sw = (const float *)(S + os), p.wb = S + ob;
    p.lda = p.ldw = (int)vb;
    p.ldsb = fmt == KPF_GF_NVF4 ? K / 16 : fmt == KPF_GF_MXF4 ? K / 32 : 0;
    const int kby = vb % lp_kby() == 0 ? lp_kby() : 64;
    p.nk = (int)(vb / kby);
    return run_lp(f16 ? F16S : fmt, bm, kby, (cudaStream_t)s, p);
}

extern "C" void kpf_gemm_set_splitws(float *ws, size_t n) { g_sws = ws, g_swn = n; }

extern "C" int kpf_gemm_multi(kpf_stream s, const kpf_gact *a, int n, const kpf_gw *w, float *const *ys, const int *ldys, int mode) {
    if (n <= 0 || !w || !ys || !ldys || mode == KPF_GM_SILU) return KPF_EARG;
    for (int i = 0; i < n; i++) {
        const int e = kpf_gemm(s, a, &w[i], ys[i], ldys[i], mode, nullptr, 0);
        if (e) return e;
    }
    return 0;
}

extern "C" size_t kpf_gemm_gateup_ws_bytes(int T, int N) { return (size_t)T * N * sizeof(float); }

extern "C" int kpf_gemm_gateup(kpf_stream s, const kpf_gact *a, const kpf_gw *gate, const kpf_gw *up, float *H, int ldh, float *ws) {
    if (!gate || !up || gate->N != up->N || !ws) return KPF_EARG;
    int e = kpf_gemm(s, a, gate, ws, gate->N, KPF_GM_STORE, nullptr, 0);
    if (e) return e;
    return kpf_gemm(s, a, up, H, ldh, KPF_GM_SILU, ws, gate->N);
}
