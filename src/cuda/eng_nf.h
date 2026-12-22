// qwenark engine 的非有限值（NaN / inf）掃描（src/cuda/eng_nf.cu；同 qwental 1.8.0 的 nf_scan_state / k_nfscan）。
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

#ifdef __cplusplus
}
#endif
