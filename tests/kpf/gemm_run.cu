// kpf GEMM 的測試執行器：從目錄讀輸入（gemm_check.py 寫的 .bin），跑 kernel，把輸出寫回目錄。
// 用法：
//   （fmt：0…4 = kpf_gfmt，5 = F16 + FP16 影子）
//   gemm_run gemm   <目錄> fmt type N K T mode ldy   W.raw、x.f32 [T][K]（mode 1：y0.f32 [T][ldy]；2：g.f32 [T][N]）→ y.f32 [T][ldy]
//   gemm_run gateup <目錄> fmt tg tu N K T           Wg.raw、Wu.raw、x.f32 → H.f32 [T][N]
// 影子（fmt ≠ 0）在 GPU 上由 kpf_gemm_shadow_make 轉出；act 轉換與 GEMM 先 capture 成 CUDA Graph 再重播。
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>
#include "kpf.h"

static std::string D;
static void die(const char *m) { fprintf(stderr, "gemm_run：%s\n", m); exit(1); }
#define CK(x)                                                                                                                         \
    do {                                                                                                                              \
        cudaError_t e_ = (x);                                                                                                         \
        if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); }               \
    } while (0)
#define KK(x)                                                                                                                         \
    do {                                                                                                                              \
        int e_ = (x);                                                                                                                 \
        if (e_) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, kpf_err_str(e_)); exit(1); }                                      \
    } while (0)

static std::vector<char> rdf(const char *name) {
    std::string p = D + "/" + name;
    FILE *f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "缺 %s\n", p.c_str()); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> v(n);
    if (n && fread(v.data(), 1, n, f) != (size_t)n) die("讀檔失敗");
    fclose(f);
    return v;
}
template <typename T = void> static T *up(const char *name, size_t *nb = nullptr) {
    auto v = rdf(name);
    void *d;
    CK(cudaMalloc(&d, v.size() + 256));
    CK(cudaMemset(d, 0, v.size() + 256));
    CK(cudaMemcpy(d, v.data(), v.size(), cudaMemcpyHostToDevice));
    if (nb) *nb = v.size();
    return (T *)d;
}
template <typename T = void> static T *dz(size_t n) {
    void *d;
    CK(cudaMalloc(&d, n + 256));
    CK(cudaMemset(d, 0, n + 256));
    return (T *)d;
}
static void dn(const char *name, const void *d, size_t n) {
    std::vector<char> v(n);
    CK(cudaMemcpy(v.data(), d, n, cudaMemcpyDeviceToHost));
    FILE *f = fopen((D + "/" + name).c_str(), "wb");
    if (!f || fwrite(v.data(), 1, n, f) != n) die("寫檔失敗");
    fclose(f);
}
static cudaStream_t S;
template <class F> static void graph_run(F fn) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(S, cudaStreamCaptureModeGlobal));
    fn();
    CK(cudaStreamEndCapture(S, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, S));
    CK(cudaStreamSynchronize(S));
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
}
// 權重描述（fmt ≠ 0 時先做影子）
// fsel：0…4 = kpf_gfmt；5 = F16 + FP16 影子。fsel ≠ 0 時先做影子
static kpf_gw mkw(const char *file, int fsel, int type, int N, int K) {
    const int fmt = fsel == 5 ? KPF_GF_F16 : fsel;
    kpf_gw w = {};
    w.w = up(file), w.type = type, w.N = N, w.K = K, w.fmt = fmt;
    if (fsel) {
        const size_t nb = kpf_gemm_shadow_bytes(fmt, N, K);
        if (!nb) die("shadow_bytes = 0");
        void *sh = dz(nb);
        KK(kpf_gemm_shadow_make(S, fmt, w.w, type, N, K, sh));
        CK(cudaStreamSynchronize(S));
        w.sh = sh;
    }
    return w;
}
static int afmt(int fsel) { return fsel == 5 ? KPF_GF_F16 : fsel; }

int main(int argc, char **argv) {
    if (argc < 3) die("用法見檔頭");
    std::string op = argv[1];
    D = argv[2];
    CK(cudaStreamCreate(&S));
    auto I = [&](int i) { return atoi(argv[i]); };
    if (op == "gemm") {
        if (argc < 10) die("gemm 參數");
        const int fmt = I(3), type = I(4), N = I(5), K = I(6), T = I(7), mode = I(8), ldy = I(9);
        kpf_gw w = mkw("W.raw", fmt, type, N, K);
        float *x = up<float>("x.f32");
        void *ab = dz(kpf_gemm_act_bytes(afmt(fmt), T, K));
        float *y = mode == KPF_GM_ACC ? up<float>("y0.f32") : dz<float>((size_t)T * ldy * 4);
        float *g = mode == KPF_GM_SILU ? up<float>("g.f32") : nullptr;
        if (mode != KPF_GM_ACC) CK(cudaMemset(y, 0, (size_t)T * ldy * 4));
        kpf_gact a;
        graph_run([&] {
            KK(kpf_gemm_act(S, afmt(fmt), T, K, x, K, ab, &a));
            KK(kpf_gemm(S, &a, &w, y, ldy, mode, g, N));
        });
        dn("y.f32", y, (size_t)T * ldy * 4);
    } else if (op == "gateup") {
        if (argc < 9) die("gateup 參數");
        const int fmt = I(3), tg = I(4), tu = I(5), N = I(6), K = I(7), T = I(8);
        kpf_gw wg = mkw("Wg.raw", fmt, tg, N, K), wu = mkw("Wu.raw", fmt, tu, N, K);
        float *x = up<float>("x.f32");
        void *ab = dz(kpf_gemm_act_bytes(afmt(fmt), T, K));
        float *H = dz<float>((size_t)T * N * 4), *ws = dz<float>(kpf_gemm_gateup_ws_bytes(T, N));
        kpf_gact a;
        graph_run([&] {
            KK(kpf_gemm_act(S, afmt(fmt), T, K, x, K, ab, &a));
            KK(kpf_gemm_gateup(S, &a, &wg, &wu, H, N, ws));
        });
        dn("H.f32", H, (size_t)T * N * 4);
    } else die("未知的 op");
    CK(cudaDeviceSynchronize());
    return 0;
}
