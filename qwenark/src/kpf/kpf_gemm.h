// kpf_gemm.h：dense projection 的量化 GEMM。Y[T][N]（FP32，列距 ldy）= X[T][K] · Wᵀ，W 是 GGUF 的 [N][K]（每列 K 個值）。
//
// 運算格式（kpf_gfmt）：activation 緩衝區與權重描述各自標明，兩者必須相同。
//   KPF_GF_F16   FP16 activation × GGUF 區塊在 kernel 內解碼成 FP16 的權重 tile（m16n8k16，FP32 累加）。預設、基準；
//                權重就是 GGUF 原樣，不用影子。支援 kq_dec.cuh 的所有型別（F32 除外），K % 32 == 0。
//   KPF_GF_I8    INT8 activation（每 token 對稱，scale = max|x| / 127）× INT8 影子權重（每列對稱）；m16n8k32 s8，INT32 累加。
//   KPF_GF_E4M3  FP8 e4m3 activation（每 token，scale = max|x| / 448）× e4m3 影子權重（每列）；m16n8k32 e4m3，FP32 累加。
//   KPF_GF_NVF4  NVFP4：e2m1，每 16 個值一個 ue4m3 scale，外加每 token / 每列的 FP32 全域 scale（max|x| / (6·448)）；
//                kind::mxf4nvf4 scale_vec::4X m16n8k64。K % 128 == 0。
//   KPF_GF_MXF4  MXFP4：e2m1，每 32 個值一個 ue8m0 scale（2^⌈log2(max/6)⌉，不截斷）；scale_vec::2X m16n8k64。K % 128 == 0。
//   低精度格式（I8 / E4M3 / NVF4 / MXF4）的權重是「影子」：kpf_gemm_shadow_make 在 GPU 上從 GGUF 張量轉出來（K % 64 == 0）。
//
// 呼叫順序（engine）：
//   1. kpf_gemm_act(fmt, T, K, x) 把 FP32 的 X 轉成該格式（一次；共用同一個 X 的 GEMM，例如 qkv 與 z，共用這份）。
//      緩衝區大小 kpf_gemm_act_bytes(fmt, T, K)。
//   2. kpf_gemm(act, w, y, ldy, mode, g, ldg) 一個矩陣；kpf_gemm_multi 多個矩陣共用 act（逐一送 kernel）。
//      mode：KPF_GM_STORE y = acc；KPF_GM_ACC y += acc；KPF_GM_SILU y = silu(g)·acc（g 是 [T][N]、列距 ldg 的 FP32）。
//   3. shared expert：kpf_gemm_gateup(act, gate, up, H, ldh, ws) = gate → ws（[T][N] FP32，kpf_gemm_gateup_ws_bytes），
//      再 up 的 GEMM 以 KPF_GM_SILU 寫 H = silu(gate)·up。
// 影子權重：kpf_gemm_shadow_bytes(fmt, N, K) 位元組，kpf_gemm_shadow_make(fmt, w, type, N, K, sh)（一次，載入時）。
// 所有指標 16 位元組對齊（GGUF 權重的起點也要）。函式只送 kernel，可以放進 CUDA Graph。
#pragma once
#include "kpf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    KPF_GF_F16 = 0,
    KPF_GF_I8 = 1,
    KPF_GF_E4M3 = 2,
    KPF_GF_NVF4 = 3,
    KPF_GF_MXF4 = 4,
    KPF_GF_N
} kpf_gfmt;

enum { KPF_GM_STORE = 0, KPF_GM_ACC = 1, KPF_GM_SILU = 2, KPF_GM_ROWS = 3, KPF_GM_F16 = 4 };
// KPF_GM_F16（只有 kpf_q4_gemm 的 Q8_0）：y 當 __half [T][ldy]，存 f16_rn(acc)（GGUF attention 的 qg：kpf_q8_qsa_fq）
// KPF_GM_ROWS：y = acc·g[t]（g 是 [T] 的 FP32，每列一個倍數；只有 F16 現場解碼的路徑）

// 轉好格式的 activation（kpf_gemm_act 填；內容都在呼叫端給的 buf 裡）
typedef struct {
    const void *q;    // [T][K] 值：F16 2 位元組、I8 / E4M3 1 位元組、FP4 半個位元組（偶數 k 在低 4 位元）
    const float *s;   // [T] 每 token 的 FP32 scale（F16 / MXF4：NULL）
    const uint8_t *b; // [T][K/16]（NVF4，ue4m3）或 [T][K/32]（MXF4，ue8m0）的區塊 scale；其他 NULL
    int fmt, T, K;
} kpf_gact;

// 權重描述
typedef struct {
    const void *w; // GGUF 原樣 [N] 列（ggml 型別 type）；KPF_GF_F16 用
    int type;      // ggml 型別編號
    int N, K;
    int fmt;        // kpf_gfmt；F16 以外要給 sh
    const void *sh; // 影子（kpf_gemm_shadow_make 的輸出）
} kpf_gw;

size_t kpf_gemm_act_bytes(int fmt, int T, int K);
// x：FP32 [T][K]，列距 ldx（元素）
int kpf_gemm_act(kpf_stream s, int fmt, int T, int K, const float *x, int ldx, void *buf, kpf_gact *out);
// 非有限值旗標（同 qwental 的 i8_quant）：之後的 kpf_gemm_act（F16 以外的格式）在輸入有 NaN / inf 時寫 *flag = 1
// （裝置指標；只在找到時寫，不清；NULL = 不檢查）。量化會把 NaN 變成有限值，這裡是之後唯一看得到它的地方
void kpf_gemm_set_nf(int32_t *flag);

size_t kpf_gemm_shadow_bytes(int fmt, int N, int K);
// GGUF 張量（type、[N][K]）→ fmt 的影子（版面：值 [N][K…]，接著 FP32 [N] 每列 scale，再接區塊 scale [N][K/16 或 K/32]）
int kpf_gemm_shadow_make(kpf_stream s, int fmt, const void *w, int type, int N, int K, void *sh);

int kpf_gemm(kpf_stream s, const kpf_gact *a, const kpf_gw *w, float *y, int ldy, int mode, const float *g, int ldg);
// n 個矩陣共用 a（ys[i] 列距 ldys[i]）；mode 同 kpf_gemm（KPF_GM_SILU 不支援）
int kpf_gemm_multi(kpf_stream s, const kpf_gact *a, int n, const kpf_gw *w, float *const *ys, const int *ldys, int mode);
// split-K 的部分和暫存（n 個 float；NULL = 不切）：之後 F16 現場解碼的 GEMM 在 N 窄（≤ 5 個 N tile，N ≤ 640）、K ≥ 2048 時切成
// kc ≤ 8 段（STORE / ROWS 模式；kc 只由 N、K 決定，每列結果跟 T 無關），部分和寫進這裡再加總；要 kc·T·N 個 float，
// 不夠時 kpf_gemm 回 KPF_EARG（給 8·T_max·640 就都夠）。同一份暫存只能給一個 stream 用
void kpf_gemm_set_splitws(float *ws, size_t n);
size_t kpf_gemm_gateup_ws_bytes(int T, int N);
int kpf_gemm_gateup(kpf_stream s, const kpf_gact *a, const kpf_gw *gate, const kpf_gw *up, float *H, int ldh, float *ws);

#ifdef __cplusplus
}
#endif
