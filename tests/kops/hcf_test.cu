// kops_hcf（融合的 hyper-connection）對照通用路徑（kops_hc_pre → kq down / inject → kops_hc_mid → kq up → kops_hc_mix）。
// 隨機 S8_K 權重；nb = 1 … KOPS_HCF_NBMAX 每個都測（nb ≤ 2 是 A + B，其餘是 P → D → M → U，見 hc_fused.cu）、有 / 沒有殘差、
// 有 / 沒有 inject（mixer）。檢查：
//   1. x、xr、h、inj_out 與舊路徑的最大相對誤差（FP32 誤差，門檻 1e-4）
//   2. batch == alone：nb 個 token 一起算的第 t 列與只算第 t 個 token 逐位元相同；同樣輸入跑兩次逐位元相同
//   3. 時間：nb = 1 / 8 / 16 / 32 / 64，權重輪流用多份（超過 L2），舊路徑與融合版各自 graph 重播的 µs / 次（舊路徑的 kq 每 8 列一組）
// 建置（不在 Makefile 裡；要 kq）：
//   nvcc -O3 -std=c++17 -arch=sm_121a -Isrc/cuda/kops -Isrc/cuda/kq tests/kops/hcf_test.cu build/libkops.a build/obj/kq.o build/obj/kq_gemm_i8.o -o build/hcf_test
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "kops.h"
#include "kq.h"

#define CK(x)                                                                                                         \
    do {                                                                                                              \
        cudaError_t e_ = (x);                                                                                         \
        if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } \
    } while (0)
#define KK(x)                                                                         \
    do {                                                                              \
        int e_ = (x);                                                                 \
        if (e_) { fprintf(stderr, "%s:%d 錯誤 %d\n", __FILE__, __LINE__, e_); exit(1); } \
    } while (0)

enum { D = KOPS_D, HC = KOPS_HC, HCD = KOPS_HCD, LR = KOPS_LR, TR = LR + HC };
static uint32_t rs = 12345;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float frnd() { return (rnd() & 0xffffff) / 16777216.0f * 2 - 1; }

// S8_K 矩陣 [N][K]：每區塊 fp16 D、4 個 u8、256 個 int8
static std::vector<uint8_t> s8k(int N, int K, float dsc) {
    std::vector<uint8_t> w((size_t)N * (K / 256) * 262);
    for (size_t b = 0; b < w.size() / 262; b++) {
        uint8_t *p = &w[b * 262];
        const __half d = __float2half(dsc * (0.5f + (rnd() & 255) / 256.0f));
        memcpy(p, &d, 2);
        for (int i = 0; i < 4; i++) p[2 + i] = 1 + rnd() % 255;
        for (int i = 0; i < 256; i++) p[6 + i] = (uint8_t)(rnd() & 255);
    }
    return w;
}
template <class T> static T *up(const std::vector<T> &v) {
    T *p;
    CK(cudaMalloc(&p, v.size() * sizeof(T)));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
static std::vector<float> down(const float *p, size_t n) {
    std::vector<float> v(n);
    CK(cudaMemcpy(v.data(), p, n * 4, cudaMemcpyDeviceToHost));
    return v;
}
static float *zeros(size_t n) {
    float *p;
    CK(cudaMalloc(&p, n * 4));
    CK(cudaMemset(p, 0, n * 4));
    return p;
}
static double rel(const std::vector<float> &a, const std::vector<float> &b) {
    double m = 0, s = 0;
    for (size_t i = 0; i < a.size(); i++) { m = fmax(m, fabs((double)a[i] - b[i])); s = fmax(s, fabs((double)b[i])); }
    return m / (s > 0 ? s : 1);
}

struct W { uint8_t *dn, *inj, *up; float *norm; };
struct Buf { float *h, *out, *inj, *io, *hn, *rot, *tr, *trot, *u, *x, *xr, *t; };
static cudaStream_t S;

static void old_path(int nb, const W &w, Buf &b, bool resid, bool inject) {
    KK(kops_hc_pre(S, nb, b.h, resid ? b.out : NULL, b.inj, w.norm, b.hn, b.rot));
    for (int t0 = 0; t0 < nb; t0 += KQ_NB_MAX) { // kq 的精確路徑每 8 列一組（同引擎）
        const int n = nb - t0 < KQ_NB_MAX ? nb - t0 : KQ_NB_MAX;
        kq_mv_part pp[2] = {{w.dn, KQ_S8_K, LR, b.tr + t0 * TR, TR}, {w.inj, KQ_S8_K, HC, b.tr + t0 * TR + LR, TR}};
        KK(kq_matvec_multi(S, pp, inject ? 2 : 1, HCD, b.rot + (size_t)t0 * HCD, HCD, n, 0));
    }
    KK(kops_hc_mid(S, nb, b.tr, TR, inject ? b.tr + LR : NULL, TR, b.trot, inject ? b.io : NULL));
    for (int t0 = 0; t0 < nb; t0 += KQ_NB_MAX) {
        const int n = nb - t0 < KQ_NB_MAX ? nb - t0 : KQ_NB_MAX;
        KK(kq_matvec(S, w.up, KQ_S8_K, HCD, LR, b.trot + t0 * LR, b.u + (size_t)t0 * HCD, n, 0));
    }
    KK(kops_hc_mix(S, nb, b.hn, b.u, b.x, b.xr));
}
static void new_path(int nb, const W &w, Buf &b, bool resid, bool inject) {
    KK(kops_hcf(S, nb, b.h, resid ? b.out : NULL, b.inj, w.norm, w.dn, inject ? w.inj : NULL, w.up, inject ? b.io : NULL, b.x, b.xr, NULL));
}
static Buf mkbuf() {
    const int N = KOPS_HCF_NBMAX;
    Buf b;
    b.h = zeros((size_t)N * HCD); b.out = zeros((size_t)N * D); b.inj = zeros(N * 16); b.io = zeros(N * 16);
    b.hn = zeros((size_t)N * HCD); b.rot = zeros((size_t)N * HCD); b.tr = zeros(N * TR); b.trot = zeros(N * LR);
    b.u = zeros((size_t)N * HCD); b.x = zeros((size_t)N * D); b.xr = zeros((size_t)N * D); b.t = zeros(N * LR);
    return b;
}
struct Res { std::vector<float> h, x, xr, io; };
static Res run(bool fused, int nb, const W &w, Buf &b, bool resid, bool inject, const std::vector<float> &h0, const std::vector<float> &o0,
               const std::vector<float> &i0, int tok0) {
    CK(cudaMemcpy(b.h, h0.data() + (size_t)tok0 * HCD, (size_t)nb * HCD * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.out, o0.data() + (size_t)tok0 * D, (size_t)nb * D * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(b.inj, i0.data() + tok0 * 16, nb * 16 * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(b.io, 0xff, KOPS_HCF_NBMAX * 16 * 4));
    if (fused) new_path(nb, w, b, resid, inject);
    else old_path(nb, w, b, resid, inject);
    CK(cudaStreamSynchronize(S));
    return {down(b.h, (size_t)nb * HCD), down(b.x, (size_t)nb * D), down(b.xr, (size_t)nb * D), down(b.io, nb * 16)};
}
static bool same_row(const std::vector<float> &a, int ra, const std::vector<float> &b, int rb, size_t n) {
    return !memcmp(a.data() + ra * n, b.data() + rb * n, n * 4);
}

int main() {
    CK(cudaStreamCreate(&S));
    kops_set_pdl(true);
    W w;
    w.dn = up(s8k(LR, HCD, 2e-4f)); w.inj = up(s8k(HC, HCD, 2e-4f)); w.up = up(s8k(HCD, LR, 4e-3f));
    std::vector<float> nv(HCD);
    for (auto &v : nv) v = 1 + 0.2f * frnd();
    w.norm = up(nv);
    const int N = KOPS_HCF_NBMAX;
    std::vector<float> h0((size_t)N * HCD), o0((size_t)N * D), i0(N * 16);
    for (auto &v : h0) v = frnd() * 3;
    for (auto &v : o0) v = frnd();
    for (auto &v : i0) v = frnd() * 2;
    Buf b = mkbuf();
    bool ok = true;
    double worst = 0;
    for (int mode = 0; mode < 3; mode++) { // 0：殘差 + inject、1：沒殘差 + inject、2：殘差、沒 inject（mixer）
        const bool resid = mode != 1, inject = mode != 2;
        std::vector<Res> alone;
        for (int t = 0; t < N; t++) alone.push_back(run(true, 1, w, b, resid, inject, h0, o0, i0, t));
        for (int nb = 1; nb <= N; nb++) {
            const Res o = run(false, nb, w, b, resid, inject, h0, o0, i0, 0), f = run(true, nb, w, b, resid, inject, h0, o0, i0, 0),
                      f2 = run(true, nb, w, b, resid, inject, h0, o0, i0, 0);
            const double ex = rel(f.x, o.x), exr = rel(f.xr, o.xr), eh = rel(f.h, o.h), ei = inject ? rel(f.io, o.io) : 0;
            const double e = fmax(fmax(ex, exr), fmax(eh, ei));
            worst = fmax(worst, e);
            bool bit = !memcmp(f.x.data(), f2.x.data(), f.x.size() * 4) && !memcmp(f.xr.data(), f2.xr.data(), f.xr.size() * 4) &&
                       (!inject || !memcmp(f.io.data(), f2.io.data(), f.io.size() * 4));
            for (int t = 0; t < nb; t++)
                bit = bit && same_row(f.x, t, alone[t].x, 0, D) && same_row(f.xr, t, alone[t].xr, 0, D) && same_row(f.h, t, alone[t].h, 0, HCD) &&
                      (!inject || same_row(f.io, t, alone[t].io, 0, 16));
            const bool pass = e < 1e-4 && bit;
            ok = ok && pass;
            printf("mode %d nb %d：x %.2e xr %.2e h %.2e inj %.2e，batch==alone / 重跑逐位元 %s → %s\n", mode, nb, ex, exr, eh, ei, bit ? "是" : "否",
                   pass ? "OK" : "失敗");
        }
    }
    // 時間：權重 24 份（~104 MB），graph 裡連續 96 次
    const int NC = 24, REP = 96;
    std::vector<W> ws(NC);
    for (int c = 0; c < NC; c++) { ws[c] = w; ws[c].dn = up(s8k(LR, HCD, 2e-4f)); ws[c].inj = up(s8k(HC, HCD, 2e-4f)); ws[c].up = up(s8k(HCD, LR, 4e-3f)); }
    for (int nb : {1, 8, 16, 32, 64}) {
        for (int fused = 0; fused < 2; fused++) {
            cudaGraph_t g;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(S, cudaStreamCaptureModeGlobal));
            for (int r = 0; r < REP; r++) {
                if (fused) new_path(nb, ws[r % NC], b, true, true);
                else old_path(nb, ws[r % NC], b, true, true);
                std::swap(b.inj, b.io);
            }
            CK(cudaStreamEndCapture(S, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            CK(cudaGraphLaunch(ge, S));
            CK(cudaStreamSynchronize(S));
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            float best = 1e30f;
            for (int k = 0; k < 5; k++) {
                cudaEventRecord(e0, S);
                CK(cudaGraphLaunch(ge, S));
                cudaEventRecord(e1, S);
                CK(cudaEventSynchronize(e1));
                float ms;
                cudaEventElapsedTime(&ms, e0, e1);
                best = fminf(best, ms);
            }
            const double us = best * 1e3 / REP, mb = ((size_t)(LR + HC) * 32 + HCD) * 262 / 1e6;
            printf("時間 nb %d %s：%.1f µs / 次（權重 %.2f MB → %.0f GB/s）\n", nb, fused ? "融合" : "舊路徑", us, mb, mb / us * 1e3);
            CK(cudaGraphExecDestroy(ge));
            CK(cudaGraphDestroy(g));
        }
    }
    printf("%s（最大相對誤差 %.2e）\n", ok ? "全部通過" : "有失敗", worst);
    return ok ? 0 : 1;
}
