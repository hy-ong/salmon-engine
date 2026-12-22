// 非有限值防護的 GPU 單元測試（不用模型；移植 qwental 1.8.0 的 tools/nfcheck.c，kernel 換成 qwenark 的）：
//   1. kpf_gemm_act F16（prefill 的 FP16 activation）：範圍內的有限值與 (_Float16) 逐位元相同；超出範圍的夾到 ±65504（不是 inf）；
//      印出 NaN 進去出來是什麼（同 qwental 的 hsat）
//   2. eng_nf_scan（src/cuda/eng_nf.cu）：乾淨的列不設旗標；任一位置有 inf / −inf / NaN 的列設旗標
//   3. kpf_gemm_act I8（SALMON_INT8 的 dense 輸入量化）：乾淨的輸入不設旗標；有 NaN / inf 的列設旗標（kpf_gemm_set_nf）。
//      印出 NaN 列量化後的 scale 與值（是有限的：這就是 SALMON_INT8 時 NaN 在掃描看得到之前就消失的地方）
// 用法：build/nfcheck（全部通過回傳 0）。只用幾 MB 的 GPU 記憶體
#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "eng_nf.h"
#include "kpf/kpf.h"

#define CK(x) do { if ((x) != 0) { fprintf(stderr, "%s:%d %s 失敗\n", __FILE__, __LINE__, #x); return 1; } } while (0)

int main(void) {
    int fail = 0;
    cudaStream_t s;
    CK(cudaStreamCreate(&s));

    // ---- 1. F16 activation
    {
        const float xs[] = {0.0f, -0.0f, 1.5f, -2.25f, 3.14159f, 6e-8f, 1e-10f, 1000.123f, 65504.0f, -65504.0f, 65519.99f, -65519.99f,
                            65520.0f, -65520.0f, 70000.0f, -70000.0f, 1e30f, -1e30f, INFINITY, -INFINITY, NAN};
        enum { NX = sizeof xs / sizeof *xs, K = 32 };
        float hx[K] = {0};
        memcpy(hx, xs, sizeof xs);
        float *x;
        void *buf;
        uint16_t hy[K];
        kpf_gact a;
        CK(cudaMalloc((void **)&x, sizeof hx));
        CK(cudaMalloc(&buf, kpf_gemm_act_bytes(KPF_GF_F16, 1, K)));
        CK(cudaMemcpy(x, hx, sizeof hx, cudaMemcpyHostToDevice));
        CK(kpf_gemm_act(s, KPF_GF_F16, 1, K, x, K, buf, &a));
        CK(cudaMemcpyAsync(hy, a.q, sizeof hy, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        for (int i = 0; i < NX; i++) {
            const _Float16 h = (_Float16)xs[i];
            uint16_t hh;
            memcpy(&hh, &h, 2);
            const float m = fabsf(xs[i]);
            bool ok;
            const char *want;
            if (isnan(xs[i])) { ok = true; want = "（NaN：只記錄）"; }
            else if (m < 65520.0f) { ok = hy[i] == hh; want = "= (_Float16)x"; }
            else { ok = hy[i] == (xs[i] > 0 ? 0x7bff : 0xfbff); want = "= ±65504"; }
            printf("  F16 act(%-12g) = 0x%04x  (_Float16) = 0x%04x  %s %s\n", xs[i], hy[i], hh, want, ok ? "OK" : "❌");
            fail += !ok;
        }
        cudaFree(x);
        cudaFree(buf);
    }

    // ---- 2. eng_nf_scan：5 列 × 248320，每列一個旗標
    {
        enum { V = 248320, R = 5 };
        float *L = malloc((size_t)R * V * 4), *lg;
        int32_t *fl, hf[R];
        for (size_t i = 0; i < (size_t)R * V; i++) L[i] = (float)((int)(i % 2001) - 1000) * 0.037f;
        L[(size_t)1 * V + V - 1] = INFINITY; // 最後一個
        L[(size_t)2 * V + 0] = -INFINITY;    // 第一個
        L[(size_t)3 * V + 123457] = NAN;     // 中間
        L[(size_t)4 * V + 7] = 3.4e38f;      // 很大但有限：不算
        CK(cudaMalloc((void **)&lg, (size_t)R * V * 4));
        CK(cudaMalloc((void **)&fl, sizeof hf));
        CK(cudaMemcpy(lg, L, (size_t)R * V * 4, cudaMemcpyHostToDevice));
        CK(cudaMemsetAsync(fl, 0, sizeof hf, s));
        for (int r = 0; r < R; r++) CK(eng_nf_scan(s, lg + (size_t)r * V, V, fl + r));
        CK(cudaMemcpyAsync(hf, fl, sizeof hf, cudaMemcpyDeviceToHost, s));
        CK(cudaStreamSynchronize(s));
        const int32_t want[R] = {0, 1, 1, 1, 0};
        for (int r = 0; r < R; r++) {
            printf("  eng_nf_scan 第 %d 列：旗標 %d（應為 %d）%s\n", r, hf[r], want[r], hf[r] == want[r] ? "OK" : "❌");
            fail += hf[r] != want[r];
        }
        cudaFree(lg);
        cudaFree(fl);
        free(L);
    }

    // ---- 3. I8 activation：K = 2560，4 列（0 乾淨、1 有 NaN、2 有 +inf、3 有 −inf），先只量化第 0 列，再量化全部
    {
        enum { K = 2560, RQ = 4 };
        float *X = malloc((size_t)RQ * K * 4), *x;
        void *buf;
        int32_t *fl;
        for (int i = 0; i < RQ * K; i++) X[i] = (float)((i * 37) % 201 - 100) * 0.05f;
        X[1 * K + 0] = NAN; // SALMON_FAULT_NAN 的位置：一列的第一個值
        X[2 * K + K - 1] = INFINITY;
        X[3 * K + 1000] = -INFINITY;
        CK(cudaMalloc((void **)&x, (size_t)RQ * K * 4));
        CK(cudaMalloc(&buf, kpf_gemm_act_bytes(KPF_GF_I8, RQ, K)));
        CK(cudaMalloc((void **)&fl, 4));
        CK(cudaMemcpy(x, X, (size_t)RQ * K * 4, cudaMemcpyHostToDevice));
        kpf_gemm_set_nf(fl);
        kpf_gact a;
        for (int pass = 0; pass < 2; pass++) {
            const int rows = pass ? RQ : 1;
            int32_t f;
            CK(cudaMemsetAsync(fl, 0, 4, s));
            CK(kpf_gemm_act(s, KPF_GF_I8, rows, K, x, K, buf, &a));
            CK(cudaMemcpyAsync(&f, fl, 4, cudaMemcpyDeviceToHost, s));
            CK(cudaStreamSynchronize(s));
            const int w = pass ? 1 : 0;
            printf("  I8 act %s：旗標 %d（應為 %d）%s\n", pass ? "含 NaN / ±inf 的列" : "只有乾淨的列", f, w, f == w ? "OK" : "❌");
            fail += f != w;
        }
        kpf_gemm_set_nf(NULL);
        float S[RQ];
        int8_t *U = malloc((size_t)RQ * K);
        CK(cudaMemcpy(S, a.s, sizeof S, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(U, a.q, (size_t)RQ * K, cudaMemcpyDeviceToHost));
        for (int r = 0; r < RQ; r++)
            printf("  I8 act 第 %d 列：scale %g（%s）、q[0] = %d、q[%d] = %d、q[%d] = %d\n", r, S[r], isfinite(S[r]) ? "有限" : "非有限",
                   U[(size_t)r * K], 1000, U[(size_t)r * K + 1000], K - 1, U[(size_t)r * K + K - 1]);
        cudaFree(x);
        cudaFree(buf);
        cudaFree(fl);
        free(X);
        free(U);
    }
    printf(fail ? "❌ %d 項失敗\n" : "全部通過\n", fail);
    cudaStreamDestroy(s);
    return fail ? 1 : 0;
}
