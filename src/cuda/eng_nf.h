// CUDA engine 的非有限值（NaN / inf）掃描（src/cuda/eng_nf.cu；同 v1.8.0 的 nf_scan_state / k_nfscan）。
// 約定同 eng.h：只送 kernel、不同步、不配置。旗標只在找到時寫（*flag = 1），沒找到不寫，所以清旗標由呼叫端做
// （cudaMemsetAsync），幾次掃描可以共用一個旗標。
#pragma once
#include <stddef.h>
#include <stdint.h>
#include "eng.h"

#ifdef __cplusplus
extern "C" {
#endif

// x[0 … n) 有任何 NaN / ±inf：*flag = 1。x 16 位元組對齊
int eng_nf_scan(eng_stream s, const float *x, size_t n, int32_t *flag);

// prefill 結尾（SALMON_PF_NF）：nq 個序列一次 launch。每個序列：PLE 的 conv 狀態 plest [9][E_HCD] 與殘差流 h 的第 r0 … r0 + n − 1 列有非有限值時
// *nf = 1；*pos += n。hs 不是 NULL：h 是由區塊 int16（kpf_bf_h2q，scale hs [T][E_HCD / 32]）轉回來的，改掃 hs（h = q·s、|q| ≤ 32767，
// 每個區塊有 |q| = 32767 的值或整塊是 0：s 與 32767·s 都有限 ⟺ 那 32 個值都有限），不必重讀 h
enum { ENG_TAIL_NQ = 72, ENG_TAIL_HCD = 8192 }; // 一次最多幾個序列（kernel 參數 4 KB 的限制；更多時呼叫端分幾次）、一列的寬度（= E_HCD；eng_pf.c 檢查）
typedef struct {
    const float *plest;
    int32_t *pos, *nf;
    int32_t r0, n;
} eng_tailseq;
int eng_pf_tail(eng_stream s, int nq, const eng_tailseq *q, const float *h, const float *hs);

#ifdef __cplusplus
}
#endif
