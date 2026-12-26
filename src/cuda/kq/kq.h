// kq：GGUF 量化權重的 decode kernel（dequant、matvec、MoE expert matvec）。實作在 kq.cu，CPU 參考解碼在 kq_cpu.c。
//
// 慣例
//   - W 是 GGUF 原樣的區塊（列主序：N 列，每列 K 個值 = K / 區塊值數 個區塊）；MoE 的 expert 依序排（[E][列][每列位元組]）
//   - W、x、y、H 都要 16 位元組對齊（cudaMalloc 的位址與 GGUF 的 32 位元組對齊 tensor 都符合）；K 要是區塊值數的倍數，也要是 8 的倍數
//   - x、y、H 是 FP32，NB 個向量依序排（第 n 個在 x + n·ldx）；NB = 1…KQ_NB_MAX
//   - 所有 launch 函式只檢查參數再排進 stream：不同步、不配置記憶體，可以在 CUDA Graph capture 裡呼叫。
//     參數錯誤回傳負值（kq_strerror），CUDA 的 launch 錯誤回傳 KQ_ECUDA
//   - 同一列的內積順序只跟 (type, N, K) 有關、跟 NB 無關：同一個 token 單獨算或放在 NB 個裡一起算，結果逐位元相同
//     （MoE down 依 expert id 由小到大累加，所以 MoE 也一樣）
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct CUstream_st;
typedef struct CUstream_st *kq_stream; // 就是 cudaStream_t（NULL = legacy default stream）

// ggml type 編號（GGUF 檔裡的值）
enum {
    KQ_F32 = 0,
    KQ_F16 = 1,
    KQ_Q5_1 = 7,
    KQ_Q8_0 = 8,
    KQ_Q4_K = 12,
    KQ_Q5_K = 13,
    KQ_Q6_K = 14,
    KQ_IQ3_XXS = 18,
    KQ_IQ4_NL = 20,
    KQ_IQ3_S = 21,
    KQ_IQ2_S = 22,
    KQ_IQ4_XS = 23,
    KQ_BF16 = 30,
    KQ_Q2_0 = 42, // ISTA-DASLab 的 2-bit：64 值 / 18 B（f16 d、qs[16]），值 = d·(q − 1)，q ∈ {0,1,2,3}
};

// Strata（.strata 檔）的 superblock 型別：kq 型別 = KQ_STRATA + Strata code（code 見 Strata engine 的 q4_codec.hpp）。
// 256 值一塊，開頭 6 B：fp16 D、4 個 u8 子 scale u[g]（各管 64 值）；值 = (q − half)·eff[i / 64]，eff = D·(u / 255.0f)（FP32）
enum {
    KQ_STRATA = 200,
    KQ_S3_K = 203,   // 102 B：2 位元（pl[0…63]）+ 第 3 位元（pl[64…95]），half 3.5
    KQ_S4_K = 204,   // 134 B：4 位元（偶數值低半位元組、奇數值高半位元組），half 7.5
    KQ_S5_K = 205,   // 166 B：同 S4_K + 第 5 位元（pl[128…159]），half 15.5
    KQ_S6_K = 206,   // 198 B：同 S4_K + 第 5–6 位元（pl[128…191]），half 31.5
    KQ_S2_E8P = 207, // 70 B：32 個 u16（低位元組 codebook 索引、高位元組正負號），|q| 查 E8P codebook（kq_set_e8p_table）
    KQ_S8_K = 208,   // 262 B：int8 q
};

// 一次 forward 最多幾列（decode、並發 MTP 的驗證）：編譯時決定（make BMAX=…，預設 128；kq.h、kops.h 同一個巨集），kernel 的靜態暫存與引擎的工作區依它配置
#ifndef SM_BMAX
#define SM_BMAX 128
#endif
enum {
    KQ_NB_MAX = 8,
    KQ_TOPK_MAX = 16,
    KQ_SXMOE_NB_MAX = SM_BMAX, // kq_sxmoe_gate_up / kq_sxmoe_fwht_down 的 NB 上限（decode、MTP verify；prefill 用 kpf_q4_moe）
};

// flags
enum {
    KQ_ACC = 1u, // y += 結果（預設 y = 結果）
    KQ_PDL = 2u, // 以 programmatic stream serialization（PDL）launch：權重的第一段在等前一個 kernel 之前就開始讀
};

// 回傳值
enum {
    KQ_OK = 0,
    KQ_ETYPE = -1,  // 不支援的 type
    KQ_ESHAPE = -2, // N / K / NB / E / topk 不合法（K 不是區塊大小的倍數等）
    KQ_EALIGN = -3, // 指標沒有 16 位元組對齊
    KQ_ECUDA = -4,  // cudaLaunchKernelEx 失敗（cudaGetLastError 的錯誤）
};
const char *kq_strerror(int rc);

bool kq_type_ok(int type);
const char *kq_type_name(int type);
int kq_block_values(int type); // 每個區塊的值數（F32 / F16 / BF16 是 1）；不支援回傳 0
int kq_block_bytes(int type);  // 每個區塊的位元組
size_t kq_row_bytes(int type, int K); // 一列 K 個值的位元組；K 不合法回傳 0

// S2_E8P 的 codebook（.strata 的 sq.e8p_tables，256×8 個 u8，host 記憶體）：上傳到目前的 device。
// 用到 KQ_S2_E8P 之前呼叫一次（同步；不可以在 CUDA Graph capture 裡）。沒設時 S2_E8P 的值全是 0
int kq_set_e8p_table(const uint8_t *host_tab);

// ---- dequant：rows 列 → out[rows][K]（FP32）。與 CPU 的 ggml_dq.c / kq_cpu.c 逐位元相同
int kq_dequant(kq_stream s, const void *W, int type, int rows, int K, float *out);
// 依 ids 取列（embedding）：out[i][0…K) = W 的第 ids[i] 列，i < n；ids[i] < 0 時寫 0。ldo ≥ K、4 的倍數
int kq_get_rows(kq_stream s, const void *W, int type, int K, const int32_t *ids, int n, float *out, int ldo);

// ---- matvec：y[n][0…N) = W[N×K] · x[n][0…K)，n < NB
int kq_matvec(kq_stream s, const void *W, int type, int N, int K, const float *x, float *y, int NB, unsigned flags);
// 完整版：ldx / ldy 是向量之間的間距（0 = K / N）；scale（可為 NULL）是 NB 個 device float，結果先乘 scale[n] 再寫（或加）進 y
//   例：shared expert 的 down 用 KQ_ACC、scale = sigmoid(shared gate)，直接加進 MoE 的輸出
int kq_matvec_ex(kq_stream s, const void *W, int type, int N, int K, const float *x, int ldx, float *y, int ldy, const float *scale,
                 int NB, unsigned flags);

// NB > KQ_NB_MAX（大 batch decode、MTP verify）：kq_matvec / kq_matvec_ex / kq_matvec_multi 也收，S8_K 走 kq_gemm 的算法
//   （kq_gemm_i8.cu；x 每 64 個值量化成 KQ_QX_NS 片 int8，結果不跟 NB ≤ 8 逐位元相同，每列的結果跟 NB 無關），其他型別每 8 列一組走原本的 matvec。
//   S8_K 的這條路用 kq 內建的工作區（static device 記憶體，可以在 CUDA Graph capture 裡用）：同一時間只能有一個 stream 在跑 NB > 8 的 S8_K matvec

// ---- 多個矩陣共用同一個 x（同一個 K）：NB = 1 時一次 launch（小矩陣的 launch 與起步成本合在一起），NB > 1 時依序 kq_matvec_ex
//   每個矩陣的結果跟單獨用 kq_matvec_ex（scale = NULL）時逐位元相同。例：shared expert 的 gate、up
typedef struct {
    const void *W;
    int type, N;
    float *y;
    int ldy; // 0 = N
} kq_mv_part;
enum { KQ_MULTI_MAX = 4 };
int kq_matvec_multi(kq_stream s, const kq_mv_part *parts, int n, int K, const float *x, int ldx, int NB, unsigned flags);

// ---- S8_K / Q8_0 的整數 GEMM（decode、MTP verify；列數任意）：y[t][0…N) = W[N×K] · x[t][0…K)，t < M
//   W：S8_K 或 Q8_0（GGUF 原樣的 34 B 區塊；K 是 256 的倍數，W 16 位元組對齊），x、y 同 kq_matvec_ex（ldx / ldy 0 = K / N；
//   scale 是 M 個 device float 或 NULL；KQ_ACC、KQ_PDL 同 matvec）
//   x 每列每 64 個值一個 scale 量化成 KQ_QX_NS 片 int8（見 kq_qact），權重的 int8 直接相乘（整數精確）。
//   每個輸出的算法只跟 (N, K) 有關：K 切成固定的幾份（由 N、K 決定），每份依 K 的順序累加每個權重 scale 區塊（S8_K 64 個值、
//   Q8_0 32 個值）的 (整數和 · 權重 scale · activation scale)，各份依序相加，再乘 scale。所以每列的結果跟 M、跟同一批還有哪些列無關（逐位元相同）；
//   依 (M, 形狀) 選 kernel（M 小的 dp4a 或 INT8 tensor core），兩者結果逐位元相同。結果跟 FP32 的 kq_matvec 不逐位元相同
//   ws：呼叫端配置的 device 工作區，至少 kq_gemm_ws_bytes(type, N, K, M) 位元組、256 位元組對齊，**第一次用之前要清 0**（cudaMemset；
//   之後 kernel 自己維持，同一個 ws 可以給不同形狀用）。同一個 ws 不能給兩個 stream 同時用。不配置記憶體、不同步，可以在 CUDA Graph capture 裡呼叫
size_t kq_gemm_ws_bytes(int type, int N, int K, int M); // kq_gemm、kq_gemm_qx 都夠用；不支援的 type / 形狀回傳 0
int kq_gemm(kq_stream s, const void *W, int type, int N, int K, const float *x, int ldx, float *y, int ldy, const float *scale, int M,
            void *ws, size_t ws_bytes, unsigned flags);

// ---- 量化好的 activation（KQ_QX_NS 片 int8 + 每 64 個值一個 scale；算法見 kq_qact.cuh）。一塊 buffer 容量 cap 列，依序放
//   xs [cap][K / 64] float、q1、q2（、q3）[cap][K] int8（列距固定 K、K / 64），每段起點 256 位元組對齊；各段的位置只跟 (K, cap) 有關。
//   產生的一方（kq_qact 或 kops 的 producer，device 端用 kq_qact.cuh 的 kq_qx_put4）寫第 t 列，讀的一方用 kq_qx_view 取指標
// 片數：decode / verify 的 dense（kq_gemm）、routed MoE 的 gate_up 與 kops 的 producer 共用這一個常數（3：約 22 位元；2：約 15 位元）。
//   編譯時 -DKQ_QX_NS_=2 可以換（量測用）
#ifndef KQ_QX_NS_
#define KQ_QX_NS_ 3
#endif
enum { KQ_QX_NS = KQ_QX_NS_ };
typedef struct {
    const int8_t *q[3]; // 第 t 列第 k 個值：q[s][t·K + k]（s < KQ_QX_NS；KQ_QX_NS = 2 時 q[2] = NULL）
    const float *xs;    // 第 t 列第 g 組：xs[t·K / 64 + g]
    int K;
} kq_qx;
size_t kq_qx_bytes(int K, int cap); // K 是 64 的倍數（kq_qact 要 128 的倍數）
kq_qx kq_qx_view(const void *buf, int K, int cap); // 第 0 列起；第 r 列起的 view：q[s] += r·K、xs += r·K / 64
// x[M][K]（列距 ldx，4 的倍數；K 是 128 的倍數）量化進 buf 的第 0…M−1 列（M ≤ cap）。flags 只看 KQ_PDL
int kq_qact(kq_stream s, const float *x, int ldx, int K, int M, void *buf, int cap, unsigned flags);
// 同 kq_gemm，x 是已經量化好的 qx（qx->K = K，第 0…M−1 列）
int kq_gemm_qx(kq_stream s, const void *W, int type, int N, int K, const kq_qx *qx, float *y, int ldy, const float *scale, int M,
               void *ws, size_t ws_bytes, unsigned flags);
// 同 kq_gemm_qx，n（1 或 2）個矩陣（同一個 K、同一個型別）共用 qx、一次 launch：當成一個 ΣN 列的矩陣算（S、kernel 依 (ΣN, K) 選），每列的結果只跟
//   (ΣN, K) 有關（跟各自單獨 kq_gemm_qx 不一定逐位元相同）。ws 至少 kq_gemm_ws_bytes(type, ΣN, K, M)。例：shared expert 的 gate、up
int kq_gemm_qx_multi(kq_stream s, const kq_mv_part *parts, int n, int K, const kq_qx *qx, const float *scale, int M, void *ws,
                     size_t ws_bytes, unsigned flags);

// ---- MoE（routed experts；shared expert 用 kq_matvec / kq_matvec_ex）
typedef struct {
    const void *Wg, *Wu; // gate、up：[E][I][D]，type_gu
    const void *Wd;      // down：[E][D][I]，type_d
    int type_gu, type_d;
    int E, D, I, topk; // Qwen3.8-Flash-Next：512、2560、640、10
} kq_moe;

// gate_up：H[n][k][0…I) = silu(Wg[e]·x[n]) · (Wu[e]·x[n])，e = ids[n·topk + k]
//   ids 是 device 上的 int32 [NB][topk]；ids < 0 或 ≥ E 的格子跳過（H 不寫）。batch 裡重複的 expert 只讀一次權重
int kq_moe_gate_up(kq_stream s, const kq_moe *m, const float *x, int ldx, const int32_t *ids, float *H, int NB, unsigned flags);
// down：out[n][0…D) = Σ_k wts[n·topk + k] · (Wd[e]·H[n][k])，k 由小到大；KQ_ACC 時加進 out
//   wts 是 device 上的 float [NB][topk]；跳過的格子（ids 無效）不算。重複的 expert 只讀一次權重
//   ws 是呼叫端預先配置的 device 工作區，NB·topk·D 個 float（放每格的部分結果）；兩個 kernel（部分結果、合併）
//   同一個 token 的 topk 個 id 要互不相同
int kq_moe_down(kq_stream s, const kq_moe *m, const float *H, const int32_t *ids, const float *wts, float *ws, float *out, int ldo,
                int NB, unsigned flags);

// ---- Strata 的 routed expert（目錄定址）。slab = [fp16 S_xd[I]]（沒有時當全 1）→ W_gu [2I 列 × D]（gate 0…I−1、up I…2I−1）
//      → 自 dn_offset 起 W_dn [D 列 × I]；gate/up 與 down 各自的 code 寫在目錄裡，同一層不同 expert 可以不一樣（kernel 依 code 分派）。
//      支援的 code：3、4、5、6、7（S2_E8P）、8；其他 code 的 expert 跳過（輸出不寫）
// 目錄的一筆就是 .strata 檔 S3 段的 32 B 原樣（第 layer·256 + expert_id 筆）
typedef struct {
    uint16_t expert_id;
    uint8_t gu_code, dn_code; // Strata code（kq 型別 = KQ_STRATA + code）
    uint16_t cluster_id, flags;
    uint64_t body_offset; // slab 位址 = base + body_offset（base = NULL 時 body_offset 就是 device 位址）；slab 要 16 B 對齊
    uint32_t body_bytes, dn_offset; // dn_offset：W_dn 相對 slab 開頭的位移
    uint32_t aux[2];
} kq_sx_ent;

typedef struct {
    const void *base;     // device：S4 段的開頭（或 NULL，見上）
    const kq_sx_ent *dir; // device：這一層的 E 筆目錄
    int E, D, I, topk;    // 只支援 Qwen4-35B-A3B 的 D = 2048、I = 512、topk ≤ 8（E ≤ 1024，Qwen4 256）
    int sxd;              // 1：slab 開頭有 fp16 S_xd[I]（Ultra），W_gu 在 2I 位元組處；0：沒有（MTP），W_gu 在 slab 開頭
} kq_sxmoe;

// NB = 1…KQ_SXMOE_NB_MAX。整數算法（kq_sxmoe.cuh）：activation 每 64 個值量化成三片 int8（kq_qx），權重的整數直接相乘（每 64 個值的
//   整數和精確），每格的結果只跟權重與這格的輸入有關：跟 NB、跟同一批還有哪些格子無關（逐位元相同）。依 NB 選 kernel 形狀，結果不變。
//   batch 裡重複的 expert 只讀一次權重。用 kq 內部的 static 工作區（down 的量化）：同時只能在一條 stream 上呼叫
// gate_up：A[n][k][j] = silu(g)·u / S_xd[j]（尚未 FWHT），g = W_gu 第 j 列 · x[n]、u = 第 I + j 列 · x[n]，e = ids[n·topk + k]、j < I。
//   qx：x（已經 FWHT-128 的輸入）的量化，第 0…NB−1 列（kq_qact 或 producer 寫的；qx->K = D）。ids 規則同 kq_moe_gate_up（無效的格子不寫）
int kq_sxmoe_gate_up(kq_stream s, const kq_sxmoe *m, const kq_qx *qx, const int32_t *ids, float *A, int NB, unsigned flags);
// down：out[n][0…D) = Σ_k wts[n·topk + k] · (W_dn[e]·FWHT-128(A[n][k]))，k 由小到大。A 是 gate_up 的輸出（還沒 FWHT：這裡先做 FWHT-128
//   再量化）。ws、KQ_ACC、PDL 同 kq_moe_down（ws：NB·topk·D 個 float）
int kq_sxmoe_fwht_down(kq_stream s, const kq_sxmoe *m, const float *A, const int32_t *ids, const float *wts, float *ws, float *out, int ldo,
                       int NB, unsigned flags);

// ---- GGUF Q8_0 的 routed expert（同 kq_sxmoe 的目錄定址，不旋轉、沒有 S_xd）。m->sxd 必須是 0；目錄的 gu_code、dn_code 都是 KQ_SX_Q8_0
//      （其他 code 的 expert 跳過、輸出不寫）。slab = W_gu [2I 列 × D]（gate 0…I−1、up I…2I−1，每列 D / 32 個 34 B 區塊）→ 自 dn_offset 起
//      W_dn [D 列 × I]；slab 與 dn_offset 16 B 對齊（GGUF 檔的排法：gate_e、up_e、down_e 三段原樣接起來，dn_offset = 2·I·D / 32·34）
//   數值定義（kq_sxmoe.cuh）：activation 三片 int8（kq_qx），每個 Q8_0 區塊（32 個值）各片的整數和精確，每列 acc = 0，依區塊順序
//   acc = fmaf(G, d·xs, acc)，G = (S1·254 + S2)·254 + S3（float）。每格的結果跟 NB、同一批其他格無關（逐位元相同）
enum { KQ_SX_Q8_0 = 40 };
// gate_up：A[n][k][j] = silu(g)·u，g = W_gu 第 j 列 · x[n]、u = 第 I + j 列 · x[n]。qx：x（不旋轉）的量化，第 0…NB−1 列。其餘同 kq_sxmoe_gate_up
int kq_sxmoe_q8_gate_up(kq_stream s, const kq_sxmoe *m, const kq_qx *qx, const int32_t *ids, float *A, int NB, unsigned flags);
// down：out[n][0…D) = Σ_k wts[n·topk + k] · (W_dn[e]·A[n][k])，k 由小到大；A 直接量化（不做 FWHT）。ws、KQ_ACC、PDL 同 kq_sxmoe_fwht_down
int kq_sxmoe_q8_down(kq_stream s, const kq_sxmoe *m, const float *A, const int32_t *ids, const float *wts, float *ws, float *out, int ldo, int NB,
                     unsigned flags);

// ---- 測試、benchmark 用：matvec 的設定（每列幾個 lane、K 切幾份、每段幾個區塊），由 (type, N, K) 決定
typedef struct {
    int lpr, wk, warps, rows_per_block, tasks, smem;
} kq_mv_info;
int kq_matvec_info(int type, int N, int K, int NB, kq_mv_info *out);

#ifdef __cplusplus
}
#endif
