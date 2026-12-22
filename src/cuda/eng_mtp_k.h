// qwenark engine：MTP drafter 裝置上的狀態與小 kernel（src/cuda/eng_mtp_k.cu；用法見 eng_mtp.h / eng_mtp.c）
#pragma once
#include <stdint.h>

// 約定同 eng.h：只送 kernel，可以 capture；回傳 cudaError_t
#ifdef __cplusplus
extern "C" {
#endif
enum { ENG_MTP_KMAX = 8 };
typedef struct {
    int32_t n;     // 這一輪已猜幾個（path / prob 的前 n 個）
    int32_t ctok;  // 下一步（連續猜）的輸入 token = 最後一個猜測
    int32_t cpos;  // 下一步的位置（相對 base）
    int32_t rpos;  // 驗證之後那 nb 列的第 0 列位置（相對 base）
    int32_t sel;   // 驗證之後取哪一列（= 接受數 j）
    int32_t base;  // KV 的位置 0 = 絕對位置 base
    int32_t fpos;  // prefill 填 KV 時第 0 列的位置（相對 base）
    int32_t pad;
    int32_t path[ENG_MTP_KMAX];
    float prob[ENG_MTP_KMAX]; // 猜測在 lm_head 前 16 名裡的 softmax 機率
    int32_t rowtok[ENG_MTP_KMAX]; // 驗證之後各列的下一個 token
} eng_mtp_st;
// 驗證 + 接受判定之後：j = jn[0]、下一個 = jn[1]、*spos 已加 j + 1。rowtok[t] = t < j ? vtok[t + 1] : jn[1]（t ≤ nd）、
// rpos = *spos − j − 1 − base、sel = j、cpos = rpos + j + 1、n = 0
int eng_mtp_ctx_prep(struct CUstream_st *s, eng_mtp_st *st, const int32_t *jn, const int32_t *vtok, const int32_t *spos, int nd);
// xo = x[r]、ho = h[r]（r = sel ? st->sel : 0）
int eng_mtp_pick(struct CUstream_st *s, const eng_mtp_st *st, int sel, const float *x, const float *h, float *xo, float *ho);
// 前 k 名（ids 是 vocab 的 index；vocab = NULL 時就是 token id）→ path[n] = 第一名、prob[n] = softmax(前 k 名)[0]、n++、ctok = 第一名；
// advance：cpos++（連續猜的一步之後）
int eng_mtp_head_out(struct CUstream_st *s, eng_mtp_st *st, const int32_t *ids, const float *vals, int k, const int32_t *vocab, int advance);
// 設定（< 0 的欄位不變；base 一律寫）
int eng_mtp_set(struct CUstream_st *s, eng_mtp_st *st, int n, int ctok, int cpos, int base, int fpos);
// 連續猜的 while 條件：n < kmax 且 prob[0] × … × prob[n − 1] ≥ minp 才再猜一個（handle：cudaGraphConditionalHandle）
int eng_mtp_chain_ctl(struct CUstream_st *s, const eng_mtp_st *st, int kmax, float minp, unsigned long long handle);
#ifdef __cplusplus
}
#endif
