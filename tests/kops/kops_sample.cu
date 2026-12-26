// kops_sample 的單元測試（make kops 會編成 build/kops_sample；要 GPU，跑之前拿 gpu.lock）：
// SM_BMAX 列 logits（亂數 + 同值的最大值，測同值取編號小的），每列不同的取樣設定（greedy / 各種 T、top_k、top_p），一次 kops_sample 全部列，
// 與逐列的既有 kernel 比：greedy = kops_argmax、取樣 = kops_spec_accept（nd = 0：kops_topk → make_dist → dist_draw）的 token 與 rng，
// 也與 kops_sample 一次只算一列比（結果與 nb 無關）。有幾列放 NaN / inf：bad 要是 1（其餘列是 0；這幾列的 token 不比）。
// 連跑 R 輪（rng 前進、計數器與旗標自己歸零）。全部逐位元相同才 exit 0
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vector>
#include "kops.h"

#define CK(x)                                                                                                         \
    do {                                                                                                              \
        cudaError_t e_ = (x);                                                                                         \
        if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); } \
    } while (0)
#define KK(x)                                                                                              \
    do {                                                                                                   \
        int e_ = (x);                                                                                      \
        if (e_) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, kops_err_str(e_)); exit(2); } \
    } while (0)

static uint64_t hs = 0x9e3779b97f4a7c15ull;
static uint32_t rnd() {
    hs ^= hs << 13; hs ^= hs >> 7; hs ^= hs << 17;
    return (uint32_t)(hs >> 11);
}
static float frand() { return (rnd() & 0xffffff) / 16777216.0f; }

int main() {
    enum { NB = SM_BMAX, R = 4 };
    const int V = KOPS_VOCAB;
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    // logits：常態近似（4 個均勻相加）× 3，少數列放幾個大值；第 3k 列把最大值複製到更大的編號（同值）
    std::vector<float> lg((size_t)NB * V);
    for (int r = 0; r < NB; r++) {
        float *l = &lg[(size_t)r * V];
        for (int v = 0; v < V; v++) l[v] = (frand() + frand() + frand() + frand() - 2.0f) * 3.0f;
        if (r % 4 == 1) for (int k = 0; k < 30; k++) l[rnd() % V] = 12.0f + 4.0f * frand();
        if (r % 3 == 0) {
            int am = 0;
            for (int v = 1; v < V; v++) if (l[v] > l[am]) am = v;
            l[(am + 1 + rnd() % (V - am - 1 > 0 ? V - am - 1 : 1)) % V] = l[am];
            l[am / 2] = l[am]; // 也放一個更小的編號（argmax 要選它）
        }
        if (r % 9 == 4) l[rnd() % V] = NAN;
        if (r % 9 == 7) l[rnd() % V] = (r & 1) ? INFINITY : -INFINITY;
    }
    // 設定：greedy 與幾種取樣（top_k ≤ 0 / > 256 → 256）
    const kops_gen gs[] = {{0, 1, 0}, {0.7f, 0.95f, 20}, {1.0f, 1.0f, 0}, {0.3f, 0.5f, 256}, {1.5f, 0.9f, 1}, {0.7f, 0.9f, 300}, {2.0f, 0.99f, 64}, {-1, 1, 20}};
    const int NG = sizeof gs / sizeof gs[0];
    std::vector<kops_samp> sp(NB);
    for (int r = 0; r < NB; r++) sp[r] = kops_samp{gs[(r * 5) % NG], 0x1234567ull * (r + 1) + rnd()};
    float *dl;
    kops_samp *dsp, *dsp1;
    int32_t *dout, *dout1, *dam, *dso, *dbad, *dbad1;
    uint64_t *drng;
    kops_spec *dspec;
    void *ws, *lws, *sws;
    CK(cudaMalloc(&dl, lg.size() * 4));
    CK(cudaMemcpy(dl, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dsp, NB * sizeof(kops_samp)));
    CK(cudaMalloc(&dsp1, sizeof(kops_samp)));
    CK(cudaMalloc(&dout, NB * 4));
    CK(cudaMalloc(&dout1, 4));
    CK(cudaMalloc(&dbad, NB * 4));
    CK(cudaMalloc(&dbad1, 4));
    CK(cudaMalloc(&dam, 64));
    CK(cudaMalloc(&dso, 64));
    CK(cudaMalloc(&drng, 8));
    CK(cudaMalloc(&dspec, sizeof(kops_spec)));
    CK(cudaMalloc(&ws, kops_sample_ws_bytes(NB)));
    CK(cudaMalloc(&lws, kops_lm_ws_bytes(1)));
    CK(cudaMalloc(&sws, kops_spec_ws_bytes()));
    CK(cudaMemset(ws, 0, kops_sample_ws_bytes(NB)));
    CK(cudaMemset(lws, 0, kops_lm_ws_bytes(1)));
    CK(cudaMemset(sws, 0, kops_spec_ws_bytes()));
    CK(cudaMemset(dspec, 0, sizeof(kops_spec)));
    CK(cudaMemcpy(dsp, sp.data(), NB * sizeof(kops_samp), cudaMemcpyHostToDevice));
    int bad = 0, ng = 0, nsamp = 0;
    std::vector<int32_t> out(NB), bo(NB);
    std::vector<kops_samp> spo(NB);
    for (int round = 0; round < R; round++) {
        KK(kops_sample(s, NB, dl, V, V, dsp, dout, dbad, ws));
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(out.data(), dout, NB * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(bo.data(), dbad, NB * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(spo.data(), dsp, NB * sizeof(kops_samp), cudaMemcpyDeviceToHost));
        for (int r = 0; r < NB; r++) {
            const float *row = dl + (size_t)r * V;
            const kops_gen g = sp[r].g;
            int32_t ref;
            uint64_t rr = sp[r].rng;
            if (g.temperature <= 0) {
                KK(kops_argmax(s, 1, row, V, V, dam, lws));
                CK(cudaMemcpy(&ref, dam, 4, cudaMemcpyDeviceToHost));
                ng++;
            } else {
                CK(cudaMemcpy(drng, &rr, 8, cudaMemcpyHostToDevice));
                KK(kops_spec_accept(s, 0, row, V, V, dam, g, drng, dspec, dso, NULL, NULL, sws));
                int32_t so[2];
                CK(cudaMemcpy(so, dso, 8, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(&rr, drng, 8, cudaMemcpyDeviceToHost));
                ref = so[1];
                nsamp++;
            }
            // 一次只算這一列（nb = 1）
            CK(cudaMemcpy(dsp1, &sp[r], sizeof(kops_samp), cudaMemcpyHostToDevice));
            KK(kops_sample(s, 1, row, V, V, dsp1, dout1, dbad1, ws));
            int32_t o1, b1;
            kops_samp s1;
            CK(cudaMemcpy(&o1, dout1, 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&b1, dbad1, 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(&s1, dsp1, sizeof s1, cudaMemcpyDeviceToHost));
            const int nf = r % 9 == 4 || r % 9 == 7;
            if (bo[r] != nf || b1 != nf) {
                if (bad < 20) fprintf(stderr, "第 %d 輪第 %d 列：非有限值旗標 %d / %d（nb = 1），應為 %d\n", round, r, bo[r], b1, nf);
                bad++;
            } else if (!nf && (out[r] != ref || spo[r].rng != rr || o1 != ref || s1.rng != rr)) {
                if (bad < 20)
                    fprintf(stderr, "第 %d 輪第 %d 列（T %.2f、top_p %.2f、top_k %d）：kops_sample %d / %d（nb = 1），參考 %d；rng %s\n", round, r, g.temperature,
                            g.top_p, g.top_k, out[r], o1, ref, spo[r].rng == rr && s1.rng == rr ? "相同" : "不同");
                bad++;
            }
            sp[r].rng = rr;
        }
    }
    printf("kops_sample：%d 輪 × %d 列（greedy %d 次、取樣 %d 次，其中 %d 列有 NaN / inf），不同 %d 個\n", R, NB, ng, nsamp, 16, bad);
    return bad ? 1 : 0;
}
