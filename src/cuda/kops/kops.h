// kops：decode 用的非 matvec kernel（hyper-connection、DeltaNet、attention / QSA、router、lm_head 後處理、PLE）。
// 量化 matvec / MoE 在 src/cuda/kq/（m1/kq 分支），這裡只有 BF16 / F32 的小矩陣（mixer 的 hyper-connection、router（F32）、indexer、PLE 投影、ssm_beta_alpha）。
//
// 共通約定
//   - 所有指標都是裝置記憶體（cudaMalloc；kops_ple_wait 的 flag 是 pinned host）。函式只送 kernel，不同步、不配置：可以放進 CUDA Graph。
//   - 會變的值（位置、token）一律從裝置記憶體讀（pos、tok 指標），所以一個 graph 可以每步重播、不必改參數。
//   - activation 一律 FP32、列優先（row-major），第 t 個 token 是第 t 列；nb 是這次的 token 數（1…KOPS_NBMAX）。
//     KV cache 分頁（見 kops_kv），K / V 與區塊 key 是 FP16（uint16_t 位元）。
//   - 權重：Strata 官方檔（Qwen4-35B-A3B Ultra .strata）。大矩陣（S8_K 等）的 matvec 在 kq；這裡只吃 BF16 / F32 的小矩陣與向量，
//     小的向量（norm、conv、dt_bias）用 kops_w 標明型別。norm 一律傳「乘上去的值」：Strata 存零中心 w 的 norm（hc_norm、
//     q_norm / k_norm、indexer 的 ln、PLE 的三個 norm）由載入端先算成 F32 的 1 + w（FP32 算一次，與 Strata 的 h·r·(1 + w) 逐位元相同）；
//     linear_attn.norm 用原值。
//   - FWHT-128 旋轉：Strata 的 S_K 矩陣存的是 W·H（H = 沿 K 軸每 128 一塊的正規化 Walsh–Hadamard），所以 S_K matvec 的輸入
//     要先做 FWHT-128（kops_fwht128，或下面各 kernel 融合的版本：kops_hc_pre 的 rot、kops_hc_mid 的 trot、kops_hc_mix 的 xr、
//     kops_gdn_step / kops_attn 的 rot、kops_silu_mul_fwht、kops_embed（S8_K）、PLE 查表）。BF16 矩陣（router、shared_expert_gate、
//     in_proj_a / b）吃未旋轉的 x。
//   - 回傳 0 = 成功，否則是 cudaError_t 的數值（kops_err_str 轉成文字）。
//   - 運算式依 v1.7 的 Metal kernel（kernels/hyper_gg.metal、gdn_decode.metal、qsa_dec.metal、moe_gg.metal、gg_ple.metal、
//     engine.metal）；加總順序不保證逐位元相同。
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CUstream_st *kops_stream; // = cudaStream_t
// DeltaNet 遞迴狀態 S 的元素型別：儲存格式只在這裡決定（FP32）。依它的位元組數排版的有 eng_core.h 的 E_S_BYTES / E_STATE_BYTES、
// 快照與段中檢查點；kops/gdn.cu、kpf/gdn.cu、eng_k.cu（k_replay_S）的 kernel 與 SSD 快取的有限值檢查照 FP32 讀寫，換格式要一起改
typedef float kops_gdn_st;
// 量化好的輸出（kq 的三片 int8 格式：kq/kq.h 的 kq_qx，算法在 kq/kq_qact.cuh）：第 t 列寫 q[s][t·K + k]、xs[t·K / 64 + g]
// （K = 那個輸出一列的寬度），S8_K 投影（kq_gemm_qx）直接讀，不用另外量化。下面 kops_hcf、kops_hcb、kops_gdn_step、kops_attn、
// kops_silu_mul_fwht、kops_silu_mul_qx、kops_ple_gather_raw（與 _ms / _vms 版）的 xq / yq / eq 是 NULL 時不寫；指標要 16 位元組對齊。
// 旋轉與否只看產生的一方：rot = 1 / FWHT 版寫 FWHT-128 後的值的量化（官方 S8_K 權重存 W·H），rot = 0 / 不旋轉的版本寫原值的量化
// （GGUF 的 Q8_0 權重是原始基底）；格式相同
typedef struct {
    int8_t *q[3];
    float *xs;
} kops_qx;

// 一次 forward 最多幾列（decode、並發 MTP 的驗證）：編譯時決定（make BMAX=…，預設 128；kq.h、kops.h 同一個巨集），kernel 的靜態暫存與引擎的工作區依它配置
#ifndef SM_BMAX
#define SM_BMAX 128
#endif
#ifndef KOPS_ATT_NCH_
#define KOPS_ATT_NCH_ 64
#endif
enum {
    KOPS_NBMAX = 8,
    KOPS_D = 2048, KOPS_HC = 4, KOPS_HCD = KOPS_HC * KOPS_D, KOPS_LR = 256,
    KOPS_VOCAB = 248320,
    // DeltaNet
    KOPS_LIN_KH = 16, KOPS_LIN_VH = 32, KOPS_LIN_DK = 128, KOPS_LIN_DV = 128,
    KOPS_LIN_QKV = 2 * KOPS_LIN_KH * KOPS_LIN_DK + KOPS_LIN_VH * KOPS_LIN_DV, KOPS_LIN_Z = KOPS_LIN_VH * KOPS_LIN_DV, // 8192、4096
    // QSA
    KOPS_QH = 16, KOPS_KVH = 2, KOPS_HDIM = 256, KOPS_ROPE = 64,
    KOPS_IH = 4, KOPS_ID = 128, KOPS_CR = 4, KOPS_SEL = 512, KOPS_DENSE_MAX = 2048,
    KOPS_ATT_NCH = KOPS_ATT_NCH_, KOPS_ATT_PST = 260, // attention 核心的段數、part 每份的間距（float）
    // MoE
    KOPS_E = 256, KOPS_TOPK = 8,
    // PLE：16 個 head × 128 維 = D；表的一列是一個 head 的 128 維（BF16 256 位元組或 Q8_0 136 位元組，見 kops_ple_rowb）
    KOPS_PLE_HEADS = 16, KOPS_PLE_DIM = 128,
};

// 型別（ggml 編號）
enum { KOPS_F32 = 0, KOPS_F16 = 1, KOPS_BF16 = 30, KOPS_Q8_0 = 8, KOPS_IQ4_NL = 20, KOPS_IQ4_XS = 23 };
enum { KOPS_S8_K = 208 }; // Strata S8_K（不是 ggml 編號；同 kq 的 KQ_S8_K）：256 值 262 位元組（fp16 D、4 個 u8 子 scale、256 個 int8）

typedef struct {
    const void *p;
    int dt; // KOPS_F32 / KOPS_F16 / KOPS_BF16
} kops_w;

const char *kops_err_str(int err);
// PDL（programmatic dependent launch）：之後送的 kernel 都帶 programmaticStreamSerialization（每個 kernel 開頭 griddepcontrol.wait）
void kops_set_pdl(bool on);

// ---------------------------------------------------------------- 通用
// y[t][n] = Σ_k W[n][k]·x[t][k]（W BF16 [N][K]，K % 256 == 0）。一次最多 4 個矩陣（共用 x，各自的 y），一個 kernel。
// nb 不受 KOPS_NBMAX 限制（K = KOPS_D 時所有 token 一次 launch；結果與 nb、分組無關，逐位元相同）
typedef struct {
    const uint16_t *W;
    int N;
    float *y;
    int ldy; // y 的列距（元素）
} kops_mv;
int kops_bf16_mv(kops_stream s, int nb, int nmat, const kops_mv *mats, int K, const float *x, int ldx);

// RMSNorm：y[r][i] = x[r][i] · rsqrt(mean(x[r]²) + 1e-6) · w[(r % wrows)·dim + i]（列距 = dim；y 可以等於 x）
int kops_rmsnorm(kops_stream s, int nrows, int dim, const float *x, float *y, kops_w w, int wrows);
// y = silu(g) · u（n 個元素）
int kops_silu_mul(kops_stream s, int n, const float *g, const float *u, float *y);
// FWHT-128：x、y [rows][n]（n 是 128 的倍數），每 128 個一塊做正規化 Sylvester Walsh–Hadamard（×1/√128；自反）。y 可以等於 x。
// 蝶形順序與正規化位置同 Strata（common.cuh 的 fwht128_warp），逐位元相同
int kops_fwht128(kops_stream s, int rows, int n, const float *x, float *y);
// y = FWHT-128(silu(g) · u)：g、u、y [rows][n]（n 是 128 的倍數；y 可以等於 g 或 u）。shared expert：swiglu → shared down（S8_K）
// yq：y 的量化（K = n）
int kops_silu_mul_fwht(kops_stream s, int rows, int n, const float *g, const float *u, float *y, const kops_qx *yq);
// 同上但不旋轉（GGUF：shared down 是原始基底的 Q8_0）：y = silu(g) · u（乘法同 kops_silu_mul_fwht 旋轉前的值），yq：y 的量化（K = n）
int kops_silu_mul_qx(kops_stream s, int rows, int n, const float *g, const float *u, float *y, const kops_qx *yq);

// ---------------------------------------------------------------- embed
// h[t][c·D + i] = dequant(W[tok[t]])[i]，c < ncopy，列距 ldh。fmt：KOPS_IQ4_XS、KOPS_Q8_0、KOPS_BF16、KOPS_F32，
// 或 KOPS_S8_K（Strata 的 embed_tokens：列存在旋轉域，這裡解量化後再做 FWHT-128，h 是真值；一列 D / 256 × 262 位元組）。
// Strata decode 的起頭：kops_embed(KOPS_S8_K, ncopy = HC, h, ldh = HCD) 一次做完查表、FWHT、複製 4 條流
int kops_embed(kops_stream s, int nb, int fmt, const void *W, const int32_t *tok, int ncopy, float *h, int ldh);

// ---------------------------------------------------------------- hyper-connection（GatedResidual；GGUF profile）
// h [nb][HC][D]（殘差流）、out [nb][D]（上一個子層的輸出）、inj [nb][HC][HC]（inject 的部分和：injp[t][s][q]，
// 用的時候 js[q] = 2·sigmoid(Σ_s injp[s][q] / HC)）。
// apply = 1：先 h' = h + out·js（寫回 h）；0：h' = h（out / inj_in 不讀）。
// 然後 y = 分流 RMSNorm(h')·norm，d = down·y，x[i] = mean_s sigmoid(up·silu(d / HC))[s·D + i] · y[s·D + i]；
// inject 不是 NULL 時另寫 inj_out（新的部分和；不能等於 inj_in）。最後的 hyper_connection_mixer：inject = NULL。
// pd：暫存 [nb][HC][KOPS_HC_PDS]。兩個 kernel。權重只吃 BF16、沒有 FWHT：Strata 檔不適用（Strata 的 HC 走下面的通用路徑）。
enum { KOPS_HC_PDS = (KOPS_LR + KOPS_HC + 1 + 7) / 8 * 8 }; // [0, LR) down、[LR, LR + HC) inject、[LR + HC] 平方和；補到 8 的倍數（264）
typedef struct {
    const float *norm;      // [HCD] F32
    const uint16_t *down;   // [LR][HCD] BF16
    const uint16_t *up;     // [HCD][LR] BF16
    const uint16_t *inject; // [HC][HCD] BF16；mixer 是 NULL
} kops_hc_w;
int kops_hc(kops_stream s, int nb, const kops_hc_w *w, int apply, float *h, const float *out, const float *inj_in, float *inj_out,
            float *x, float *pd);
// 只做殘差更新：h[t][s][i] += out[t][i]·js[t][s]（PLE 之前要用到更新後的 h）
int kops_resid(kops_stream s, int nb, float *h, const float *out, const float *inj);

// 通用路徑（同 Strata engine 的 hc_norm → fwht128 → down → hc_down_act → fwht128 → up → hc_mix、inject → hc_inject；
// 引擎裡只有 MTP 層的 BF16 HC 走這條（matvec 由 kops_bf16_mv / kpf 做，見 eng_mtp4.c）；decode、驗證的主幹 S8_K HC 走下面的 kops_hcf，
// prefill 走 kpf 的版本（kpf_q4.h））：
//   1. kops_hc_pre(h, out, inj_prev, norm → hn, rot)   out 不是 NULL：先 h += out·js（js[q] = 2σ(Σ_s inj_prev[s][q] / HC)，寫回 h）；
//                                                       out = NULL：不動 h（第一層、PLE 之後、殘差已經套用過）。
//      hn [nb][HCD] = 分流 RMSNorm(h)·norm（norm F32 [HCD] = 1 + hc_norm）；rot [nb][HCD] = FWHT-128(hn)（rot = NULL 不算：BF16 的 down 吃 hn）
//   2. kq matvec：t = input_mix_weight_down · rot      t [nb][ldt]（N = LR = 256，K = HCD）
//      kq matvec：raw = block_inject_weight · rot      raw [nb][ldraw]（N = HC = 4，K = HCD；mixer 沒有 inject）
//      （兩個輸出可以寫進同一個 buffer 的相鄰位置：raw = t + LR、ldt = ldraw = LR + HC）
//   3. kops_hc_mid(t, raw → trot, inj)                 trot [nb][LR] = FWHT-128(silu(t / HC))；inj [nb][HC][HC]：inj[t][0][q] = raw[t][q]、
//                                                       其餘寫 0（kops_resid / kops_hc_pre 的部分和版面：js[q] = 2σ(raw[q] / HC)，同 Strata 的 hc_inject）
//   4. kq matvec：u = input_mix_weight_up · trot       u [nb][HCD]（N = HCD，K = LR）
//   5. kops_hc_mix(hn, u → x, xr)                      x [nb][D] = mean_s σ(u[s·D + i])·hn[s·D + i]；xr [nb][D] = FWHT-128(x)
//      （x：BF16 的 router / shared_expert_gate / in_proj_a / b 用；xr：S8_K 投影與 expert 用；不要的傳 NULL）
// inj = NULL / raw = NULL：沒有 inject（mixer）。步驟 1 已經讀完 inj_prev，所以 inj 可以等於 inj_prev。
// 三個 kernel 的 nb 不受 KOPS_NBMAX 限制（一列一個 token）。buffer：hn、rot、u [nb][HCD]，t [nb][≥ LR]，trot [nb][LR]，x、xr [nb][D]
int kops_hc_pre(kops_stream s, int nb, float *h, const float *out, const float *inj, const float *norm, float *hn, float *rot);
int kops_hc_mid(kops_stream s, int nb, const float *t, int ldt, const float *raw, int ldraw, float *trot, float *inj);
// 同 kops_hc_mid，但不旋轉：y [nb][LR] = silu(t / HC)（BF16 的 up 用，例如 MTP；免得 FWHT 之後再 FWHT 一次還原）
int kops_hc_act(kops_stream s, int nb, const float *t, int ldt, const float *raw, int ldraw, float *y, float *inj);
int kops_hc_mix(kops_stream s, int nb, const float *hn, const float *u, float *x, float *xr);
// 上面 5 步的融合版（hc_fused.cu；down / inject / up 都要是 S8_K（KOPS_S8_K）、16 位元組對齊，nb ≤ KOPS_HCF_NBMAX，
// 否則回傳 cudaErrorInvalidValue）。h、out、inj（上一個的部分和）、norm 同 kops_hc_pre；inject = NULL：mixer
// （inj_out 不寫）；inj_out 不能等於 inj。x [nb][D] 必填，xr 可以 NULL；xq：xr 的量化（K = D；要有 xr）。
// nb ≤ 2 是 2 個 kernel，其餘 4 個（每個 (token, 流) 的 rot 只算一次，權重只讀一次）；兩種的每個 token 運算與加總順序相同。
// 數值與通用路徑差在 GEMV / 平方和的加總順序；每個 token 的結果與 nb 無關（任何 nb 都與 nb = 1 逐位元相同）。
// 用模組內的靜態暫存與計數器：同時只能在一條 stream 上跑。
enum { KOPS_HCF_NBMAX = SM_BMAX };
int kops_hcf(kops_stream s, int nb, float *h, const float *out, const float *inj, const float *norm, const void *down, const void *inject,
             const void *up, float *inj_out, float *x, float *xr, const kops_qx *xq);
// BF16 權重的融合版（hc_bf16.cu；GGUF 的 hc_*_down_inject [LR + HC][HCD]、hc_*_up [HCD][LR]、output_hc_down [LR][HCD]，原始基底、沒有 FWHT）。
// 參數同 kops_hcf，但沒有 xr：x [nb][D] 必填，xq：x（未旋轉）的量化（K = D，給 Q8_0 投影與 expert）。down / inject / up 是 BF16、16 位元組對齊；
// GGUF 的 down_inject 直接傳 down = 起點、inject = 起點 + LR·HCD（零複製）；mixer：inject = NULL（inj_out 不寫）。nb ≤ KOPS_HCB_NBMAX，
// nb ≤ 2 是 2 個 kernel，其餘 4 個；每個 token 的運算與加總順序固定（見 hc_bf16.cu 開頭的數值定義），任何 nb 都與 nb = 1 逐位元相同。
// FP32 CUDA core、BF16 權重原值（不轉換成其他格式）。用模組內的靜態暫存與計數器：同時只能在一條 stream 上跑
enum { KOPS_HCB_NBMAX = SM_BMAX };
int kops_hcb(kops_stream s, int nb, float *h, const float *out, const float *inj, const float *norm, const uint16_t *down,
             const uint16_t *inject, const uint16_t *up, float *inj_out, float *x, const kops_qx *xq);

// ---------------------------------------------------------------- 推測解碼的延後寫回
// 驗證（nb 個 token）時遞迴狀態（DeltaNet 的 S 與 conv、PLE 的 conv）不寫回，而是把重放需要的量寫進待重放緩衝區（兩組輪流）；
// 接受了 J 個 token 之後，下一次呼叫（decode 或下一輪驗證）的開頭先重放那 J 步再繼續。重放與遞迴是同一組運算（捨入寫死），
// 所以「驗證 nb 個、接受 J 個」之後的狀態與逐 token 跑 J 個逐位元相同。
// kops_spec 在裝置記憶體：J = 待重放的步數（0 = 沒有）、par = 待重放的是第幾組；由 kops_spec_accept 設定、kops_spec_clear 歸零。
// 各 kernel 的參數 sp（NULL = 不用推測解碼）、pend（該層的待重放緩衝區，大小見下）、defer（1 = 驗證：不寫回，0 = 照常寫回）。
typedef struct {
    int32_t J, par, pad[2];
} kops_spec;
enum {
    KOPS_GDN_PEND = KOPS_NBMAX * (KOPS_LIN_VH * KOPS_LIN_DV + KOPS_LIN_KH * KOPS_LIN_DK + KOPS_LIN_VH), // kops_gdn_step 每組的 float 數（δ、k、衰減）；pend 要 2 組
    KOPS_CONV_PEND = KOPS_NBMAX * KOPS_LIN_QKV, // kops_gdn_in 每組（conv 輸入）；2 組
    KOPS_PLE_PEND = KOPS_NBMAX * KOPS_HCD,      // kops_ple 每組（cn）；2 組
};
// sp->J = 0（decode 的 graph 結尾：重放過的就不再重放）
int kops_spec_clear(kops_stream s, kops_spec *sp);

// ---------------------------------------------------------------- Gated DeltaNet（30 層；HF 的 head 順序（Strata 檔）：value head h → key head h >> 1）
// in_proj_qkv 的列 [q 2048 | k 2048 | v 4096]（q / k 各 16 個 head、v 32 個 head，依序），z 另一個 tensor [4096]；conv1d、a、b、
// A_log（A_neg = −exp(A_log)）、dt_bias、out_proj 都是 HF 順序
// 1. conv1d（kernel 4，狀態 conv_st [3][QKV]，舊的在前）+ SiLU，衰減與 β：
//    qkv [nb][8192]（q 2048、k 2048、v 4096）→ cv [nb][8192]；a、b [nb][32]（列距 ldab）→
//    gab [nb][64]：[0, 32) log 衰減 la = A_neg·softplus(a + dt_bias)、[32, 64) β = sigmoid(b)
//    nb > 1 時依序處理（conv 狀態最後是第 nb 個 token 之後的）
int kops_gdn_in(kops_stream s, int nb, const float *qkv, const float *a, const float *b, int ldab, kops_w conv_w, float *conv_st,
                const float *A_neg, kops_w dt_bias, float *cv, float *gab, const kops_spec *sp, float *pend, int defer);
// 2. q / k 的 L2 正規化（同 Strata：x·rsqrt(Σx² + 1e-6)，q 另乘 1/√128）、遞迴（S = e^la·S；δ = β(v − Sᵀk)；S += k δᵀ；o = Sᵀq）、
//    gated RMSNorm：gy = rmsnorm(o)·norm_w·sigmoid(z)。S [32][128 (dk)][128 (dv)] FP32（就地更新），z / gy [nb][4096]。
//    rot = 1：gy 寫成 FWHT-128(gy)（out_proj 是 S8_K；一個 head 剛好一塊 128）；yq：gy 的量化（K = 4096）。
//    rot = 0 且 yq 不是 NULL：gy 原值與它的量化（GGUF 的 out_proj 是原始基底的 Q8_0；另一組 kernel，官方 rot = 1 的 kernel 不變）。
//    一個 head 一個 block（32 × 1024 執行緒）
int kops_gdn_step(kops_stream s, int nb, const float *cv, const float *gab, kops_gdn_st *S, const float *z, kops_w norm_w, float *gy,
                  const kops_spec *sp, float *pend, int defer, int rot, const kops_qx *yq);
// 累積 k 步才寫回一次 S（不推測的 decode、nb = 1；k = 1 … KOPS_NBMAX）：gy、yq 與 kops_gdn_step(nb = 1) 逐位元相同，S 停在 lz->J 步之前，
// 那 J 步的量在 pend 的第 0 組（版面同推測解碼的待重放緩衝區）。lz：這個 slot 的計數（裝置，par = 0；第一次用之前 J = 0）。
// 所有層做完之後送一次 kops_gdn_lz_adv。要讀 S（快照、prefill、驗證 …）之前先重放寫回再把 J 清 0（引擎：eng_spec_commit）
int kops_gdn_step_lz(kops_stream s, const float *cv, const float *gab, kops_gdn_st *S, const float *z, kops_w norm_w, float *gy,
                     const kops_spec *lz, float *pend, int k, int rot, const kops_qx *yq);
int kops_gdn_lz_adv(kops_stream s, kops_spec *lz, int k);

// ---------------------------------------------------------------- QSA attention（10 層）
// 位置：*pos = 第 0 個 token 的位置（裝置記憶體），第 t 個 token 在 *pos + t。
// KV cache 分頁（每頁 KOPS_KV_PAGE = 64 個 token）：一頁的記憶體依序放每個 attention 層的一份（KOPS_KV_LBYTES 位元組），
// 第 a 層在頁首 + a·KOPS_KV_LBYTES。一層一頁的排列（位元組位移；讀寫的 device helper 在 kv.cuh）：
//   K16 [64][KVH][HD] FP16、V16 同；RK [64][ID] BF16（indexer 的 raw k，本來就捨入到 BF16）；KB [64 / CR][ID] FP16（區塊 key）。
// 頁表 pt：第 i 頁（位置 64i … 64i + 63）的裝置位址；沒用到的項目不讀。一個 slot 一份頁表，各層共用（lofs 不同）。
enum {
    KOPS_KV_PAGE = 64,
    KOPS_KV_K16 = 0,
    KOPS_KV_V16 = KOPS_KV_K16 + KOPS_KV_PAGE * KOPS_KVH * KOPS_HDIM * 2,        // 65536
    KOPS_KV_RK = KOPS_KV_V16 + KOPS_KV_PAGE * KOPS_KVH * KOPS_HDIM * 2,         // 131072
    KOPS_KV_KB = KOPS_KV_RK + KOPS_KV_PAGE * KOPS_ID * 2,                       // 147456
    KOPS_KV_LBYTES = KOPS_KV_KB + KOPS_KV_PAGE / KOPS_CR * KOPS_ID * 2,         // 151552
};
typedef struct {
    const uint64_t *pt; // 頁表（裝置）[cap / 64]
    int32_t lofs;       // 這一層在頁裡的位移（第 a 層 = a·KOPS_KV_LBYTES）
    int32_t cap;        // 頁表涵蓋的 token 數（KV 容量的上限；ws / score 的大小依它）
} kops_kv;
// 準備：q / k RMSNorm（q_norm、k_norm）+ RoPE（前 64 維、theta 1e7），k / v 寫進 cache；indexer q（q_norm）+ RoPE → iq；
// raw k 寫進 cache，湊滿 4 個 token 時算區塊 key（平均 → BF16 → RMSNorm(ik_norm) → RoPE(區塊起點)）。
// qg [nb][8192]（每個 head [q 256 | gate 256]）、k、v [nb][512]、iqk [nb][640]（indexer q 4×128，最後 128 是 raw k）
// → q [nb][16][256]、iq [nb][4][128]（FP32）。一個 token 一個 block、彼此不相依：nb ≤ 65535（不受 KOPS_NBMAX 限制，prefill 可一次送一整段）。
// q = NULL：只寫 KV（k / v、raw k、區塊 key；與一般模式寫的逐位元相同），qg、iq 不讀不寫（可以 NULL；MTP 只寫 KV 的列）。kops_attn_prep_ms 同
int kops_attn_prep(kops_stream s, int nb, const int32_t *pos, const float *qg, const float *k, const float *v, const float *iqk,
                   kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, const kops_kv *kv, float *q, float *iq);
// prefill（protoC B）：同 kops_attn_prep 但不做 q（k / v、raw k、區塊 key、iq 逐位元相同）；q 由 kpf_q8_qsa_fq 自己做。
// rope 讀 rt（kops_rope_tab 的表，同一個 *pos 起算；區塊 key 的位置在 *pos 之前時照舊現算），與現算的逐位元相同
int kops_attn_prep_nq(kops_stream s, int nb, const int32_t *pos, const float *k, const float *v, const float *iqk, kops_w k_norm,
                      kops_w iq_norm, kops_w ik_norm, const kops_kv *kv, float *iq, const float *rt);
// prefill：rope 的 cos / sin 表 rt [n][32][2] FP32（第 t 列 = 位置 *pos + t；值同 rope_cs），各層共用
int kops_rope_tab(kops_stream s, int n, const int32_t *pos, float *rt);
// decode：rope 的 cos / sin 表 rt [列][2][32][2] FP32，每步算一次、各 attention 層共用（值同 rope_cs）。每列（一個 token）前 32 對是它的位置，
// 後 32 對是它所在區塊的起點（位置 / 4·4，區塊 key 用）。第 t 列 = 位置 *pos + t
int kops_rope_dec(kops_stream s, int nb, const int32_t *pos, float *rt);
// 同 kops_attn_prep，rope 讀 kops_rope_dec 的表 rt（同一個 pos、nb），與現算的逐位元相同；rt = NULL：現算（= kops_attn_prep）
int kops_attn_prep_rt(kops_stream s, int nb, const int32_t *pos, const float *qg, const float *k, const float *v, const float *iqk,
                      kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, const kops_kv *kv, float *q, float *iq, const float *rt);
// vision（有圖的 slot）：rope 位置與 KV 列號拆開（Qwen4 的 3D M-RoPE，HF get_rope_index / recomposition_frequencies）。
// 表 vt（裝置）：vt[0].r0 = 圖片數 m，vt[1 … m] = 各圖，依 r0 遞增、不重疊：列 [r0, r0 + n) 是圖片，每列 gw 格，rope 起點 s。
// 列 r 的 (t, h, w)：在第 i 張圖裡（k = r − r0）是 (s, s + k / gw, s + k % gw)；第 i 張圖之後的文字是 t = h = w = s + max(n / gw, gw) + (r − r0 − n)；
// 第一張圖之前是 r。每對頻率 d（0 … 31）：d % 3 == 1 用 h、d % 3 == 2 且 d < 30 用 w、其餘用 t（mrope_section [11, 11, 10]）。
// vt = NULL：rope 位置 = 列號，與 kops_attn_prep 逐位元相同（同一份本體；官方 kernel 不變）
typedef struct {
    int32_t r0, n, gw, s;
} kops_vimg;
// 同 kops_attn_prep，rope 位置照 vt（區塊 key 旋轉到區塊第一個成員的 (t, h, w)，同 HF 的 cos_groups[:, :, 0]）
int kops_attn_prep_v(kops_stream s, int nb, const int32_t *pos, const kops_vimg *vt, const float *qg, const float *k, const float *v,
                     const float *iqk, kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, const kops_kv *kv, float *q, float *iq);
// 測試：列 0 … n − 1 的 rope 位置 (t, h, w) → out [n][3]（裝置）
int kops_vpos(kops_stream s, const kops_vimg *vt, int n, int32_t *out);
// 測試（負對照）：之後的 kops_attn_prep_v 故意做錯（只影響 kops_attn_prep_v；graph 在 capture 時定下）
enum { KOPS_VNEG_NONE, KOPS_VNEG_ROPE1D /* 圖片也用 1D rope（列號） */, KOPS_VNEG_BLK /* 區塊 key 用列號旋轉 */, KOPS_VNEG_DELTA /* 不扣 Δ */,
       KOPS_VNEG_SWAPHW /* 圖片的 h、w 對調 */ };
void kops_set_vis_neg(int mode);
// QSA 選取（位置 + 1 > 2048 的 token 才做；否則 kernel 直接結束）：score[t][n] = Σ_h max(iq_h·kblk_n, 0) / √128，
// n < (pos + 1) / 4；選分數最高的 512 個區塊（radix select；同分依位置），依位置排序寫進 sel [nb][512]。
// score [nb][smax]（smax ≥ cap / 4）
int kops_qsa_select(kops_stream s, int nb, const int32_t *pos, const float *iq, const kops_kv *kv, float *score, int smax, uint32_t *sel);
// attention 核心（tensor core）+ 合併 + output gate：y [nb][16·256] = attn(q, K, V) · sigmoid(gate)。
// 稀疏的 token（位置 + 1 > 2048）看 sel 的 512 個區塊 + 自己那段未滿 4 個的 token；dense_only = 1 時一律看全部（M1 的退路）。
// nb 個 token 共用一次 K / V 讀取（讀的是各 token 要看的區塊的聯集，每列再依因果與自己的選取遮罩）。
// part：暫存 [nb][KOPS_ATT_NCH][16][KOPS_ATT_PST]；ws：暫存 kops_attn_ws_bytes(kv->cap) 位元組。
// rot = 1：y 寫成 FWHT-128(y)（o_proj 是 S8_K）；yq：y 的量化（K = 4096）。rot = 0 且 yq 不是 NULL：y 原值與它的量化
// （GGUF 的 o_proj 是原始基底的 Q8_0；合併用另一個 kernel，官方的不變）。kops_attn_ms 同
size_t kops_attn_ws_bytes(int cap);
int kops_attn(kops_stream s, int nb, const int32_t *pos, const float *q, const kops_kv *kv, const uint32_t *sel, int dense_only,
              const float *qg, float *part, void *ws, float *y, int rot, const kops_qx *yq);

// ---------------------------------------------------------------- MoE router（權重 F32 或 BF16：Wr [E][D]、Wsg [D]，型別由 kops_w.dt）
// Strata：mlp.gate BF16 [256][2048]、shared_expert_gate BF16 [1][2048]，x 是未旋轉的（kops_hc_mix 的 x，不是 xr）
// logits [nb][E + 1]（第 E 個是 shared_expert_gate）→ 每個 token 前 TOPK 名（同值取編號小的）：ids [nb][TOPK]（依名次）、
// wts [nb][TOPK + 1]（softmax(前 TOPK 名 logit)，第 TOPK 個是 sigmoid(shared gate)）；w10 [nb][TOPK]、sg [nb] 不是 NULL 時另寫同樣的值（拆開的）。
// sel 不是 NULL 時另寫去重後的表（驗證時每個不重複的 expert 只讀一次），這時 nb ≤ KOPS_NBMAX；sel 是 NULL 時 nb 不受限制（一次 launch）
typedef struct {
    uint32_t U;                                // 不重複的 expert 數
    uint32_t ue[KOPS_NBMAX * KOPS_TOPK];       // 第 u 個不重複 expert 的編號（依第一次出現的順序）
    uint32_t mask[KOPS_NBMAX * KOPS_TOPK];     // 哪些 token 選了它（bit t）
    uint8_t slot[KOPS_NBMAX * KOPS_TOPK][KOPS_NBMAX]; // token t 的第幾名
} kops_moe_sel;
int kops_router(kops_stream s, int nb, kops_w Wr, kops_w Wsg, const float *x, float *logits, int32_t *ids, float *wts, float *w10,
                float *sg, kops_moe_sel *sel);

// MoE 的加權合併（給 m1/kq 的 expert kernel 用；同 v1.8.0 moe_cmb_gg，依名次順序加總再加 shared）：
// out[t][i] = Σ_k wts[t][k]·Pe[t][k][i] + wts[t][TOPK]·Psh[t][i]。Pe [nb][TOPK][D]（第 k 名 expert 的 down 輸出）、Psh [nb][D]
int kops_moe_combine(kops_stream s, int nb, const float *Pe, const float *Psh, const float *wts, float *out);

// ---------------------------------------------------------------- lm_head 後處理
// ws：暫存（kops_lm_ws_bytes），裡面的計數器第一次用之前要歸零（之後每次自己歸零）
size_t kops_lm_ws_bytes(int nb);
// out[t] = argmax_i logits[t][i]（同值取編號小的），n 個、列距 ld
int kops_argmax(kops_stream s, int nb, const float *logits, int n, int ld, int32_t *out, void *ws);
// 前 k 名（k ≤ 256），依值由大到小（同值取編號小的）：ids / vals [nb][k]；k > n 時第 n 名起是 0x7fffffff / NaN
int kops_topk(kops_stream s, int nb, const float *logits, int n, int ld, int k, int32_t *ids, float *vals, void *ws);

// ---------------------------------------------------------------- 推測解碼的接受判定（裝置上，同 v1.8.0 sm_engine_spec_accept）
// logits [nd + 1][n]（列距 ld；第 t 列 = 餵了第 t 個 token 之後）、draft [nd]（猜測，裝置記憶體），nd + 1 ≤ KOPS_NBMAX。
// temperature ≤ 0：greedy（argmax 逐一比對）；否則前 top_k（≤ 0 或 > 256 → 256）→ softmax(logit / T) → top-p → 依機率接受、
// 拒絕時從 (p − one-hot)+ 重抽，rng（splitmix64，裝置上的 uint64）前進。
// 結果：out[0] = 接受幾個猜測 j、out[1] = 下一個 token；sp->J = j + 1（待重放：驗證的前 j + 1 個 token）、sp->par ^= 1。
// pos 不是 NULL：*pos += j + 1（下一輪第 0 個 token 的位置）；hist 也不是 NULL：hist[*pos + 2] = 下一個 token。
// ws：kops_spec_ws_bytes()（第一次用之前要歸零）
typedef struct {
    float temperature, top_p;
    int top_k;
} kops_gen;
size_t kops_spec_ws_bytes(void);
int kops_spec_accept(kops_stream s, int nd, const float *logits, int n, int ld, const int32_t *draft, kops_gen g, uint64_t *rng,
                     kops_spec *sp, int32_t *out, int32_t *pos, int32_t *hist, void *ws);

// ---------------------------------------------------------------- 取樣（單路 decode 迴圈與並發 decode 共用）
// out[t] = 第 t 列 logits（n 個、列距 ld）依 sp[t] 抽出的 token：g.temperature ≤ 0 → argmax（同 kops_argmax）；否則前 top_k 個
// （同 kops_topk）→ softmax(logit / T) → top-p → 抽一個，sp[t].rng 前進（同 kops_spec_accept 的 nd = 0、engine_cpu.c 的 sm_engine_sample；
// exp 用 CUDA 的 expf，與 glibc 的最後一位可能不同）。bad[t] = 第 t 列有 NaN / inf（讀 logits 時順便檢查，同 eng_nonfinite）。
// 每列的設定在執行時從 sp 讀（graph 不必重新 capture）；nb 不受 KOPS_NBMAX 限制。n、ld 是 4 的倍數，logits 16 位元組對齊。
// ws：kops_sample_ws_bytes(最大的 nb)（第一次用之前要歸零，之後每次自己歸零；每列一塊，nb 不同的呼叫可以共用）
typedef struct {
    kops_gen g;
    uint64_t rng; // splitmix64 狀態（取樣的列每抽一次前進一次）
} kops_samp;
size_t kops_sample_ws_bytes(int nb);
int kops_sample(kops_stream s, int nb, const float *logits, int n, int ld, kops_samp *sp, int32_t *out, int32_t *bad, void *ws);

// ---------------------------------------------------------------- PLE（只有 layers.1）
// 查表（kops_ple_gather_gpu 或 CPU 的 kops_ple_gather）的 e 已經做過 FWHT-128（每個 head 128 維一塊），直接進 kq 的
// key_proj（S8_K [8192][2048]）→ key、value_proj（S8_K [2048][2048]）→ val。
// GPU 部分：
//   kn = 分流 RMSNorm(key)·nk、qn = 分流 RMSNorm(h)·nq、g[s] = Σ kn·qn / √D → sqrt(|g|)·sign(g)、gated[s] = sigmoid(g[s])·value、
//   cn = 分流 RMSNorm(gated)·nc、h += gated + silu(conv1d(cn；kernel 4、dilation 3，狀態 st [9][HCD]))
//   key [nb][HCD]、val [nb][D]；h 要先套用殘差（kops_resid）
int kops_ple(kops_stream s, int nb, float *h, const float *key, const float *val, kops_w nk, kops_w nq, kops_w nc, kops_w conv_w,
             float *st, const kops_spec *sp, float *pend, int defer);
// GPU 等 CPU 查表完成：*flag（pinned host）≥ *seq + 1 時把 *seq 加一後結束（seq 在裝置記憶體，初值 0，與 kops_ple_cpu 的序號同步）。
// 超過 timeout_us 仍沒等到就把 *seq 的最高位元設起來後結束（不讓 GPU 卡死；呼叫端檢查）
int kops_ple_wait(kops_stream s, const volatile uint32_t *flag, uint32_t *seq, uint32_t timeout_us);

// n-gram 表（Strata 的 PLE-Q8_0.gguf：per_layer_token_embd [128][160003086] Q8_0，資料從檔案位移 4096 起；一列 = 一個 head 的 128 維）
// 與雜湊參數（GGUF metadata：mult = qwen4exp.ple.layer_multipliers、size = head_vocab_sizes、off = head_offsets；eos = config 的
// eos_token_id 248044）。雜湊同 Strata 的 PleHash::rows：head 0–7 bigram、8–15 trigram，
// mixed = t0·m0 ^ s1·m1（^ s2·m2）（uint64），列 = mixed % size[h] + off[h]（無號）；中間有 EOS 就切斷（那個位置當成 EOS）。
// e 的第 h 個 head = FWHT-128(表的第 row(h) 列)；16 個 head 接成 D 維（dim 必須是 128）。
typedef struct {
    const uint8_t *tab;  // [nrows][kops_ple_rowb(fmt, dim)]
    uint64_t nrows;
    int64_t mult[3], off[16], size[16];
    int32_t eos;
    int32_t fmt; // KOPS_BF16 或 KOPS_Q8_0
    int32_t dim; // 每列的值數（Qwen4：128）
} kops_ple_tab;
// 一列的位元組數（BF16：2·dim；Q8_0：dim / 32 × 34）；不支援的格式回傳 0
static inline size_t kops_ple_rowb(int fmt, int dim) {
    return fmt == KOPS_BF16 ? (size_t)dim * 2 : fmt == KOPS_Q8_0 && dim % 32 == 0 ? (size_t)dim / 32 * 34 : 0;
}
// GPU 查表（表放在 GPU 讀得到的記憶體：cudaMalloc（GB10 上最快：大頁），cudaMallocHost 的 pinned buffer（小頁，大表隨機讀很慢），或 mmap（ATS，較慢））：位置 *pos + t（t < nb）的 e → dst [nb][D]。
// hist 是裝置上的 token 歷史，位置 p 的 token 在 hist[p + 2]（前面兩個 EOS，同 kops_ple_rows 的 tk）。與 kops_ple_gather 逐位元相同
int kops_ple_gather_gpu(kops_stream s, int nb, const kops_ple_tab *t, const int32_t *hist, const int32_t *pos, float *dst);
// 不旋轉的查表（GGUF：key / value 是原始基底的 Q8_0）：e 的第 h 個 head = 表的第 row(h) 列的原值（BF16 → float；Q8_0：fp16 d·int8，
// 一次捨入的乘法）。eq 不是 NULL 時另寫 e 的量化（K = D，第 t 列；給 kq_gemm_qx，不必再 kq_qact）。與 kops_ple_cpu_new_raw 的 CPU 查表逐位元相同。
// GGUF 的表（per_layer_token_embd，每列 136 位元組）不必 4 KiB 對齊：Q8_0 逐位元組讀（BF16 的表要 16 位元組對齊）
int kops_ple_gather_raw(kops_stream s, int nb, const kops_ple_tab *t, const int32_t *hist, const int32_t *pos, float *dst, const kops_qx *eq);
// prefill 用：同上兩個（同一個 kernel，逐位元相同），nb 不受 KOPS_NBMAX 限制（一段 n 個 token 一次 launch；pos 指向這段第一個位置）
int kops_ple_gather_gpu_pf(kops_stream s, int nb, const kops_ple_tab *t, const int32_t *hist, const int32_t *pos, float *dst);
int kops_ple_gather_raw_pf(kops_stream s, int nb, const kops_ple_tab *t, const int32_t *hist, const int32_t *pos, float *dst, const kops_qx *eq);

// CPU 部分：n-gram 雜湊 + 查表 + FWHT-128（表是 GGUF per_layer_token_embd 的 mmap 或讀進記憶體的 buffer，16 個 head × 128 維）
typedef struct kops_ple_cpu kops_ple_cpu;

// nthreads：查表的執行緒數（含呼叫端；≤ 1 = 只用呼叫端，submit 會直接做完才回傳）。flag：完成序號寫到這裡（pinned；可以是 NULL）
// 建議用法（量過）：送出這一步的 graph 之後，在送 graph 的執行緒直接 kops_ple_gather（表在 page cache 時約 3–5 µs）；
// 背景執行緒閒置太久再叫醒要 100–300 µs（CPU 省電狀態），只有表不在 page cache（缺頁）時多執行緒才划算
// 表的格式或 dim 不支援（kops_ple_rowb 是 0 或 dim ≠ 128）回傳 NULL
kops_ple_cpu *kops_ple_cpu_new(const kops_ple_tab *t, int nthreads, volatile uint32_t *flag);
// 同上但查表不做 FWHT-128（GGUF；與 kops_ple_gather_raw 逐位元相同）
kops_ple_cpu *kops_ple_cpu_new_raw(const kops_ple_tab *t, int nthreads, volatile uint32_t *flag);
void kops_ple_cpu_free(kops_ple_cpu *c);
// 第 p 個位置（tk[p]；tk 前面要有 2 個 EOS 起頭）的 16 個列號
void kops_ple_rows(const kops_ple_tab *t, const int32_t *tk, int p, uint64_t rows[16]);
// 同步：位置 p0 … p0 + n − 1 的 e → dst [n][D]（FP32：ggml 的 BF16 / Q8_0 dequantize 再 FWHT-128）
void kops_ple_gather(kops_ple_cpu *c, const int32_t *tk, int p0, int n, float *dst);
// 非同步：同上，在背景執行緒做，完成時序號加一並寫進 flag（release）。回傳這次的序號。下一次 submit 之前要先 kops_ple_cpu_join
uint32_t kops_ple_submit(kops_ple_cpu *c, const int32_t *tk, int p0, int n, float *dst);
void kops_ple_cpu_join(kops_ple_cpu *c);

// ---------------------------------------------------------------- 多序列 decode（W45：並發時一個 kernel 處理所有序列）
// 每個序列 1 個 token；序列的狀態指標放在裝置上的表 sq[ns]（kernel 依 grid 的序列維讀），所以同一個 graph 可以換不同的 slot 組合。
// 每個序列的結果與對它單獨呼叫 nb = 1 的版本逐位元相同（同一份 kernel 本體）。activation 的第 sq[i].row 列是序列 i 的 token。
// yq 指向第 0 列（序列 i 寫第 sq[i].row 列）。
enum { KOPS_NATT = 10 };
typedef struct kops_seq {
    kops_gdn_st *S; // DeltaNet 遞迴狀態 [30][32][128][128]（第 li 層在 S + li·32·128·128）
    float *conv;    // conv 狀態 [30][3][8192]
    float *plest;   // PLE conv 狀態 [9][8192]
    int32_t *pos;   // 位置（裝置）
    int32_t *hist;  // token 歷史（裝置，hist[pos + 2] = 這一步的 token）
    int32_t row, n; // n：驗證的多序列（*_vms）這個序列的 token 數（第 row … row + n − 1 列）
    const kops_vimg *vt; // vision：rope 位置表（kops_attn_prep_v；NULL = rope 位置是列號）。只有 *_v 的 kernel 讀（官方 kernel 不讀，表的大小與排列不變）
    kops_kv kv[KOPS_NATT];
    const kops_spec *sp;                       // 驗證的多序列：推測解碼的狀態（kops_spec_accept 設定）；kops_gdn_step_lz_ms：累積計數
    float *gdn_pend, *conv_pend, *ple_pend;    // 驗證的多序列：待重放緩衝區 gdn [30][2][KOPS_GDN_PEND]、conv [30][2][KOPS_CONV_PEND]、ple [2][KOPS_PLE_PEND]
} kops_seq;
int kops_ple_gather_ms(kops_stream s, int ns, const kops_ple_tab *t, const kops_seq *sq, float *dst);
// 不旋轉的多序列查表（同 kops_ple_gather_raw；dst 與 eq 寫第 sq[i].row 列，eq 指向第 0 列）
int kops_ple_gather_raw_ms(kops_stream s, int ns, const kops_ple_tab *t, const kops_seq *sq, float *dst, const kops_qx *eq);
int kops_ple_ms(kops_stream s, int ns, const kops_seq *sq, float *h, const float *key, const float *val, kops_w nk, kops_w nq, kops_w nc,
                kops_w conv_w);
int kops_gdn_in_ms(kops_stream s, int ns, const kops_seq *sq, int li, const float *qkv, const float *a, const float *b, int ldab,
                   kops_w conv_w, const float *A_neg, kops_w dt_bias, float *cv, float *gab);
int kops_gdn_step_ms(kops_stream s, int ns, const kops_seq *sq, int li, const float *cv, const float *gab, const float *z, kops_w norm_w,
                     float *gy, int rot, const kops_qx *yq);
// kops_gdn_step_lz / kops_gdn_lz_adv 的多序列：計數是 sq[i].sp、待重放緩衝區是 sq[i].gdn_pend
int kops_gdn_step_lz_ms(kops_stream s, int ns, const kops_seq *sq, int li, const float *cv, const float *gab, const float *z, kops_w norm_w,
                        float *gy, int k, int rot, const kops_qx *yq);
int kops_gdn_lz_adv_ms(kops_stream s, int ns, const kops_seq *sq, int k);
int kops_attn_prep_ms(kops_stream s, int ns, const kops_seq *sq, int ai, const float *qg, const float *k, const float *v, const float *iqk,
                      kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, float *q, float *iq);
// kops_rope_dec 的多序列版：nmax = 0 時每個序列 1 個 token（第 sq[i].row 列），nmax > 0（驗證的 *_vms）時序列 i 有 sq[i].n 個（第 sq[i].row 列起）
int kops_rope_dec_ms(kops_stream s, int ns, int nmax, const kops_seq *sq, float *rt);
// 同 kops_attn_prep_ms，rope 讀 kops_rope_dec_ms（nmax = 0）的表；rt = NULL：現算
int kops_attn_prep_ms_rt(kops_stream s, int ns, const kops_seq *sq, int ai, const float *qg, const float *k, const float *v, const float *iqk,
                         kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, float *q, float *iq, const float *rt);
// 同 kops_attn_prep_ms，rope 位置照各序列的 sq[i].vt（kops_attn_prep_v；vt = NULL 的序列與 kops_attn_prep_ms 逐位元相同）
int kops_attn_prep_ms_v(kops_stream s, int ns, const kops_seq *sq, int ai, const float *qg, const float *k, const float *v, const float *iqk,
                        kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, float *q, float *iq);
// cap_max：各序列 KV 容量的上限（score 的 smax ≥ cap_max / 4；ws 每個序列 kops_attn_ms_ws_stride(cap_max) 位元組）
int kops_qsa_select_ms(kops_stream s, int ns, const kops_seq *sq, int ai, int cap_max, const float *iq, float *score, int smax, uint32_t *sel);
size_t kops_attn_ms_ws_stride(int cap_max);
int kops_attn_ms(kops_stream s, int ns, const kops_seq *sq, int ai, int cap_max, const float *q, const uint32_t *sel, int dense_only,
                 const float *qg, float *part, void *ws, float *y, int rot, const kops_qx *yq);

// 驗證的多序列（並發 MTP 的驗證：一個 kernel 處理所有 slot）：序列 i 有 sq[i].n 個 token（1 … nmax，第 sq[i].row 列起，位置 *sq[i].pos 起），
// 遞迴狀態照推測解碼延後寫回（sq[i].sp 與各自的待重放緩衝區，defer = 1）。每個序列的結果與對它單獨呼叫 kops_gdn_in / kops_gdn_step /
// kops_ple / kops_attn_prep（nb = n、sp、pend、defer = 1）逐位元相同（同一份本體，每個 token 的算式與 n 無關）。
// 逐列的 QSA 選取與 attention 用 *_ms（每列一個序列，pos 指向那列的位置）
int kops_gdn_in_vms(kops_stream s, int ns, int nmax, const kops_seq *sq, int li, const float *qkv, const float *a, const float *b, int ldab,
                    kops_w conv_w, const float *A_neg, kops_w dt_bias, float *cv, float *gab);
int kops_gdn_step_vms(kops_stream s, int ns, int nmax, const kops_seq *sq, int li, const float *cv, const float *gab, const float *z, kops_w norm_w,
                      float *gy, int rot, const kops_qx *yq);
int kops_ple_vms(kops_stream s, int ns, const kops_seq *sq, float *h, const float *key, const float *val, kops_w nk, kops_w nq, kops_w nc,
                 kops_w conv_w);
int kops_attn_prep_vms(kops_stream s, int ns, int nmax, const kops_seq *sq, int ai, const float *qg, const float *k, const float *v,
                       const float *iqk, kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, float *q, float *iq);
// 同上，rope 讀 kops_rope_dec_ms（同一個 nmax）的表；rt = NULL：現算
int kops_attn_prep_vms_rt(kops_stream s, int ns, int nmax, const kops_seq *sq, int ai, const float *qg, const float *k, const float *v,
                          const float *iqk, kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, float *q, float *iq, const float *rt);
int kops_attn_prep_vms_v(kops_stream s, int ns, int nmax, const kops_seq *sq, int ai, const float *qg, const float *k, const float *v,
                         const float *iqk, kops_w q_norm, kops_w k_norm, kops_w iq_norm, kops_w ik_norm, float *q, float *iq);
// sq[i].sp->J = 0（同 kops_spec_clear，所有序列一次）
int kops_spec_clear_ms(kops_stream s, int ns, const kops_seq *sq);

#ifdef __cplusplus
}
#endif
