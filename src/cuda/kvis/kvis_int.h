// kvis：encoder 內部各 kernel 的啟動函式（encode.cu 與 tests/kvis 用；不是對外 API）。
#pragma once
#include "kvis.h"
#include <cuda_runtime.h>

namespace kv {

// ---- GEMM：Y = A·Wᵀ + b 的各種收尾（數值定義見 kvis.h）
enum { EP_F32 = 0, EP_RES = 1, EP_GELU_T = 2, EP_GELU_E = 3, EP_PATCH = 4 };
struct GemmArgs {
    const uint16_t *Ah, *Al; // A 的 hi / lo 平面 [M][lda]（BF16）
    int lda;
    const uint16_t *W, *b;   // W [N][K]（列距 K）、b [N]（BF16；可 NULL = 0）
    int M, N, K;
    int apatch;              // 1：A 是 patch 的一個時間幀（[M][768]），邏輯 K = 1536 的第 k 個對到 A 的 (k / 512)·256 + k % 256（兩幀同值）；
                             // 2：同 1 但時間幀 1 的那一半補 0（負對照）
    float *Y; int ldy;       // EP_F32：Y = acc + b；EP_RES / EP_PATCH：Y = Y + (acc + b) / (acc + b) + pos
    uint16_t *Hh, *Hl; int ldh; // EP_GELU_*：H = gelu(acc + b) 的 hi / lo
    const uint16_t *pos; int gh, gw; unsigned pflags; // EP_PATCH：位置表與網格（pflags：KVIS_F_NOPOS / SWAPHW）
    int m0;                  // EP_PATCH：A / Y 的第 0 列是 patch m0（分段送出：kvis_job；其他收尾由呼叫端位移指標）
};
// cfg：0 = 依形狀自動；1 = 128×128、2 = 64×128、3 = 128×64（測試 / 量測用；數值與 cfg 無關）
int gemm(cudaStream_t s, int ep, const GemmArgs &a, int cfg = 0);

// ---- 逐列的小 kernel
// LayerNorm（1152，eps 1e-6）：x FP32 [M][1152] → hi / lo [M][1152]
int layernorm_split(cudaStream_t s, const float *x, int M, const uint16_t *w, const uint16_t *b, uint16_t *oh, uint16_t *ol);
// FP32 [M][n] → hi / lo（n 是 8 的倍數；patch 的輸入）
int split_f32(cudaStream_t s, const float *x, long n, uint16_t *oh, uint16_t *ol);
// uint8 RGB HWC [gh·16][gw·16][3] → patch 的 hi / lo [gh·gw][768]（值 = (u8 − 127.5f) / 127.5f）
int rgb_split(cudaStream_t s, const uint8_t *rgb, int gh, int gw, uint16_t *oh, uint16_t *ol);
// qkv FP32 [Np][3456]（已加 bias）→ RoPE（q、k）→ q / k / v 的 hi / lo，排成 [3][16][Np][72]（平面 hi 與 lo 各一份）。flags：KVIS_F_NOROPE / SWAPHW
int rope_split(cudaStream_t s, const float *qkv, int gh, int gw, uint16_t *qh, uint16_t *ql, unsigned flags);
// 同上，只做 patch [m0, m0 + mn)（分段；qkv、qh、ql 仍是整張圖的起點）
int rope_split_rows(cudaStream_t s, const float *qkv, int gh, int gw, int m0, int mn, uint16_t *qh, uint16_t *ql, unsigned flags);
// 非因果 attention：q / k / v 的 hi / lo [16][Np][72] → O 的 hi / lo [Np][1152]（head h 在欄 h·72 …）
int attention(cudaStream_t s, const uint16_t *qkvh, const uint16_t *qkvl, int Np, uint16_t *oh, uint16_t *ol);
// 同上，只算 query 塊 [qt0, qt0 + nqt)（一塊 = attn_qt() 個 query，key 仍是全部；每個 query 的結果與一次算完逐位元相同）
int attn_qt(); // 128（KVIS_ATTN_NW=12 時 192）
int attention_rows(cudaStream_t s, const uint16_t *qkvh, const uint16_t *qkvl, int Np, int qt0, int nqt, uint16_t *oh, uint16_t *ol);
int attention_wave_qt(); // 剛好填滿整數個 wave 的最少 query 塊數（分段送出的單位）

} // namespace kv
