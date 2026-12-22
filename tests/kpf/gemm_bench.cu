// kpf GEMM 的效能量測。spec 檔每行「名稱 type N K 原始權重檔」（gemm_check.py benchprep 產生）。
// 用法：gemm_bench <spec> [fmt 清單，例如 0,1,2,3,4] [T 清單，例如 512,4096,32768] [名稱過濾子字串]
// 每個 (矩陣, fmt, T)：activation 轉換與 GEMM 各自 2 次暖身、7 次取中位數（cudaEvent），印 µs、TFLOPS（2·T·N·K）、µs/token。
// Y 超過 8 GB 的組合（lm_head × 32768）跳過。
#include <algorithm>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>
#include "kpf.h"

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

// 重尾的假 activation（每通道尺度 × 近似 t 分布），雜湊產生
__global__ void fill_x(float *x, size_t n, int K) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t h = (uint32_t)i * 2654435761u ^ (uint32_t)(i >> 32) * 40503u;
        h ^= h >> 15, h *= 2246822519u, h ^= h >> 13;
        const float u = ((h & 0xffffff) + 0.5f) / 16777216.f;
        const int k = (int)(i % K);
        const float c = (k % 97 == 0) ? 20.f : 1.f + 0.5f * __sinf((float)k);
        x[i] = c * (u - 0.5f) / (0.2f + fabsf(u - 0.5f));
    }
}

static float med(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}
template <class F> static float timeit(cudaStream_t s, F fn) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 2; i++) fn();
    std::vector<float> t;
    for (int i = 0; i < 7; i++) {
        CK(cudaEventRecord(a, s));
        fn();
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        t.push_back(ms * 1000.f);
    }
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return med(t);
}
static std::vector<int> ints(const char *s) {
    std::vector<int> v;
    for (const char *p = s; *p;) {
        v.push_back(atoi(p));
        while (*p && *p != ',') p++;
        if (*p) p++;
    }
    return v;
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "用法見檔頭\n"); return 1; }
    std::vector<int> fmts = ints(argc > 2 ? argv[2] : "0,1,2,3,4"), Ts = ints(argc > 3 ? argv[3] : "512,4096,32768");
    const char *filt = argc > 4 ? argv[4] : "";
    const char *fname[] = {"f16", "i8", "e4m3", "nvf4", "mxf4", "f16s"}; // 5 = FP16 影子（先解碼成 FP16 [N][K]）
    FILE *f = fopen(argv[1], "r");
    if (!f) { fprintf(stderr, "缺 %s\n", argv[1]); return 1; }
    cudaStream_t S;
    CK(cudaStreamCreate(&S));
    const int Tmax = *std::max_element(Ts.begin(), Ts.end());
    float *x;
    CK(cudaMalloc(&x, (size_t)Tmax * 12288 * 4));
    printf("%-22s %4s %6s %7s %-5s %6s | %10s %8s | %10s %8s %9s\n", "matrix", "type", "K", "N", "fmt", "T", "act µs", "act GB/s", "gemm µs",
           "TFLOPS", "µs/token");
    char name[256], path[1024];
    int type, N, K;
    while (fscanf(f, "%255s %d %d %d %1023s", name, &type, &N, &K, path) == 5) {
        if (*filt && !strstr(name, filt)) continue;
        FILE *wf = fopen(path, "rb");
        if (!wf) { fprintf(stderr, "缺 %s\n", path); return 1; }
        fseek(wf, 0, SEEK_END);
        const long nb = ftell(wf);
        fseek(wf, 0, SEEK_SET);
        std::vector<char> h(nb);
        if (fread(h.data(), 1, nb, wf) != (size_t)nb) return 1;
        fclose(wf);
        void *W;
        CK(cudaMalloc(&W, nb + 256));
        CK(cudaMemcpy(W, h.data(), nb, cudaMemcpyHostToDevice));
        for (int fsel : fmts) {
            const int fmt = fsel == 5 ? KPF_GF_F16 : fsel;
            kpf_gw w = {W, type, N, K, fmt, nullptr};
            void *sh = nullptr;
            float shus = 0;
            if (fsel) {
                const size_t sb = kpf_gemm_shadow_bytes(fmt, N, K);
                if (!sb) continue;
                CK(cudaMalloc(&sh, sb));
                shus = timeit(S, [&] { KK(kpf_gemm_shadow_make(S, fmt, W, type, N, K, sh)); });
                w.sh = sh;
                printf("%-22s %4d %6d %7d %-5s shadow %.1f MB, make %.0f µs\n", name, type, K, N, fname[fsel], sb / 1e6, shus);
            }
            for (int T : Ts) {
                if ((size_t)T * N * 4 > (size_t)8 << 30) continue;
                fill_x<<<1024, 256, 0, S>>>(x, (size_t)T * K, K);
                void *ab;
                float *y;
                CK(cudaMalloc(&ab, kpf_gemm_act_bytes(fmt, T, K)));
                CK(cudaMalloc(&y, (size_t)T * N * 4));
                kpf_gact a;
                const float ta = timeit(S, [&] { KK(kpf_gemm_act(S, fmt, T, K, x, K, ab, &a)); });
                const float tg = timeit(S, [&] { KK(kpf_gemm(S, &a, &w, y, N, KPF_GM_STORE, nullptr, 0)); });
                const double fl = 2.0 * T * N * K;
                const double abytes = (double)T * K * 4 + kpf_gemm_act_bytes(fmt, T, K);
                printf("%-22s %4d %6d %7d %-5s %6d | %10.1f %8.1f | %10.1f %8.1f %9.3f\n", name, type, K, N, fname[fsel], T, ta, abytes / ta / 1e3, tg,
                       fl / tg / 1e6, tg / T);
                fflush(stdout);
                CK(cudaFree(ab));
                CK(cudaFree(y));
            }
            if (sh) CK(cudaFree(sh));
        }
        CK(cudaFree(W));
    }
    return 0;
}
