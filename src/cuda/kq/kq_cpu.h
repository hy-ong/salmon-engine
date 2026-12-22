// qwenark kq：CPU 參考解碼。ggml_dq.c 有的格式（F32、F16、BF16、Q8_0、Q4_K、Q5_K、Q6_K、IQ4_NL、IQ4_XS）直接呼叫它；
// 它沒有的（Q5_1、IQ2_S、IQ3_XXS、IQ3_S、Q2_0）照 llama.cpp ggml-quants.c 的 dequantize_row_*（MIT）同樣的運算順序寫在這裡。
// 編譯時不可以把乘加合併（-ffp-contract=off），才會跟 GPU 的 kq_dequant 逐位元相同。
#pragma once
#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Strata S_K（kq 型別 203…208）照 Strata engine q4_moe_cpu.cpp 的 sb_decode_raw / decode_row（MIT）。
// S2_E8P 的 codebook（256×8 個 u8，.strata 的 sq.e8p_tables）：用到之前設定；沒設時值全是 0
void kq_cpu_set_e8p_table(const uint8_t *tab);

// 一列 K 個值；type 不支援或 K 不是區塊大小的倍數時回傳 false
bool kq_cpu_dq_row(int type, const void *src, float *dst, int K);
// 只用 kq_cpu.c 自己的實作（不經過 ggml_dq.c）；ggml_dq.c 有的格式回傳 false
bool kq_cpu_dq_row_own(int type, const void *src, float *dst, int K);

// Q8_0 的整數參考（kq_gemm 的 Q8_0、kq_sxmoe_q8 的一列一格；GPU 逐位元相同）：wrow = 一列 K / 32 個 34 B 區塊，K 是 256 的倍數；
// spb = 每份幾組 256 個值（kq_gemm 的 K 分份；MoE 是一份 = K / 256）；q1 / q2 / q3 / xs = 這個 token 的 activation（q3 = NULL：兩片）
float kq_cpu_q8_0_dot(const void *wrow, int K, int spb, const int8_t *q1, const int8_t *q2, const int8_t *q3, const float *xs);
// activation 量化（kq_qact.cuh 的 kq_qx_put4 的 CPU 版）：一列 K 個值（64 的倍數），ns = 2 或 3 片
void kq_cpu_qx_row(const float *x, int K, int ns, int8_t *q1, int8_t *q2, int8_t *q3, float *xs);

#ifdef __cplusplus
}
#endif
