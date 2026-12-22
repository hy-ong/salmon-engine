// qwenark engine：Qwen4 MTP drafter 的小 kernel（src/cuda/eng_mtp4_k.cu；說明見 eng_mtp4.h）。只送 kernel，可以放進 CUDA Graph；回傳 0 = 成功（cudaError_t）。
#pragma once
#include <cuda_runtime_api.h>
#include <stdint.h>

enum { MTP4_KMAX = 6, MTP4_VOCAB = 65536 };

// 一輪的結果（裝置上寫、讀回 pinned；一個 slot 一筆）：接受幾個猜測 j、下一個 token、下一輪的猜測 dr 與各自的 top-1 機率（draft head 的 softmax）
typedef struct {
    int32_t j, next, dr[8];
    float pr[8];
} mtp4_rep;

// 一輪裡一個 slot 的驗證列：E->h 的 [r0, r0 + n)
typedef struct {
    int32_t r0, n;
} mtp4_row;

#ifdef __cplusplus
extern "C" {
#endif
// y[t] = RMSNorm(h[t] + out[t]·js(inj[t]))·w（4 條流一起正規化，[HCD]）；h 不寫回。out = NULL：不加（與 kops_rmsnorm 逐位元相同）；
// 不是 NULL 時是 kpf 延後的殘差（out [t][D]、inj [t][HC][HC]；加法同 kops_resid，逐位元相同）
int mtp4_hnorm(cudaStream_t s, int n, const float *h, const float *out, const float *inj, const float *w, float *y);
// R[t][c][d] = H2[hi][c][d] + e2[ei][d]（hi = hidx[t]、ei = eidx[t]；索引表是 NULL 時用 t）
int mtp4_bcast(cudaStream_t s, int n, const int32_t *hidx, const int32_t *eidx, const float *H2, const float *e2, float *R);
// buf 的列（[HCD] 個 float）：buf[sd[n + k]] = buf[sd[k]]，k < n（來源與目的不重疊）
int mtp4_rows(cudaStream_t s, int n, const int32_t *sd, float *buf);
// out[t][i] += sgw[t]·shy[t][i]
int mtp4_shadd(cudaStream_t s, int n, float *out, const float *shy, const float *sgw);
// slot i（i < B；j / next = jn[2i] / jn[2i + 1]）：ids[i] = next、src[i] = r0[i] + j、pos[i] = p0[i] + j；rep[i].j / next = j / next
int mtp4_prep(cudaStream_t s, int B, const int32_t *r0, const int32_t *jn, const int32_t *p0, int32_t *ids, int32_t *src, int32_t *pos,
              mtp4_rep *rep);
// pos[i] = p0[i] + (jn ? jn[2i] : 0) + add
int mtp4_pos(cudaStream_t s, int B, const int32_t *p0, const int32_t *jn, int add, int32_t *pos);
// 第 i 列（i < B，n 個 logits、列距 ld）：rep[i].dr[k] = argmax（同值取編號小的）、rep[i].pr[k] = softmax 的最大值；dtok[i] = argmax
int mtp4_head(cudaStream_t s, int B, const float *lg, int n, int ld, mtp4_rep *rep, int k, int32_t *dtok);
// 單一對話（rep[0]）：前 k 個猜測的機率累乘（pr[0] · … · pr[k − 1]，依序乘）≥ conf 時條件設 1；否則設 0、pr[k …] 清 0
int mtp4_cond(cudaStream_t s, mtp4_rep *rep, int k, float conf, cudaGraphConditionalHandle h);
#ifdef __cplusplus
}
#endif
