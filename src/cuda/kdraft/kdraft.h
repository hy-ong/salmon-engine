// qwenark kdraft：DFlash2 drafter（incoai/Qwen3.8-Flash-Next-DFlash2）的 CUDA 版，給 engine 的推測解碼用。
// 數學對照 qwental 1.8.0 的 kernels/dflash.metal、df_q4.metal 與 src/engine.c 的 df_ctx / df_draft / df_accept（同 Strata dflash2_ref.py）。
//
// 流程（一個 slot = 一個對話）
//   tap    主模型第 5、15、25、35、45 層的完整輸出（= 那層 MoE 殘差更新之後的 HC 殘差 h，4 條流的平均）→ tap 列 [5][2560] FP16
//   ctx    tap 列 → fc → hidden_norm → 5 層各自的 k（k_norm + RoPE）、v → 環狀 KV（槽 = 位置 % KDRAFT_RING）
//   draft  anchor（位置 s 的 token，主模型還沒跑過它）+ 7 個 mask 一起過 5 層（動態卷積、windowed attention：環狀 KV 中
//          [max(lo, s + b − 2047), s) 的位置 + block 自己 8 列）→ final norm → draft vocab 的 lm_head（主模型 Q6_K 的列）→
//          每列前 16 名 → candidate selector 由左到右走出 7 個 token（path）與各自的 softmax 機率（prob）
//   accept 驗證（nb = nd + 1 個 token：anchor + path 前 nd 個，位置 s … s + nd）的 argmax res[0..nd] →
//          j = 從頭連續猜中幾個（path[i] == res[i]），下一輪 anchor = res[j]、位置 s' = s + j + 1
//
// 接受 / 回退的約定（engine 的驗證 nb ≤ 8、每個 token 有自己的狀態快照）
//   - drafter 沒有遞迴狀態：唯一的狀態是環狀 KV（依位置定址）和裝置上的 kdraft_state。回退 = 把 s 移到 s'，不必還原任何東西。
//   - 驗證之後對 nb 列 tap 全部跑 kdraft_ctx（位置 s … s + nd，不用等 CPU 知道 j）：沒被接受的位置 ≥ s'，下一輪 draft 不會讀到，
//     之後真的走到那些位置時會重寫。環狀 KV 比視窗（2048）多 16 個槽，所以往前多寫 ≤ 16 個位置不會蓋到視窗內的資料。
//   - 一輪的順序（都在同一個 stream，可以整段 capture 成 CUDA Graph；會變的值都從裝置記憶體讀）：
//       主模型驗證（輸入 state.vtok[0..nd]，寫 tap 列 0 … nd）→ kdraft_ctx(0, nd + 1, 位置 = &state.s) →
//       kdraft_accept(nd, argmax)（greedy）或 kops_spec_accept(…, draft = state.path, out = jn) + kdraft_commit(jn) → kdraft_draft()
//     accept / commit 寫好 state（s'、lo、ids[0] = 下一個 token），draft 直接接著跑；CPU 只要讀回 state 的 nacc / next / path / prob（pinned）。
//   - 非 greedy 取樣、或 CPU 另外決定下一個 token 時：用 kdraft_set 直接設 (s, anchor)。
//   - prefill：只需要 prompt 最後 2047 個位置（加上最後一個 token 自己不用）。prefill 的每段 tap 寫到 tap 列，
//     kdraft_ctx(row0, n, NULL, pos0) 依序寫進環狀 KV；然後 kdraft_set(s = prompt 長度 − 1… 見下) 開始猜。
//     位置的定義：anchor 的位置 s 之前（< s）的位置都要有 ctx。prompt 長 n、第一個生成的 token g0 在位置 n：
//     prompt 的 tap 全部 ctx 過（0 … n − 1）之後 kdraft_set(s = n, anchor = g0)。
//
// 共通約定（同 kops）：指標都是裝置記憶體；函式只送 kernel、不同步、不配置（kdraft_new / kdraft_slot_new 除外）；回傳 0 = 成功，否則 cudaError_t。
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CUstream_st *kdraft_stream; // = cudaStream_t

enum {
    KDRAFT_H = 2560, KDRAFT_HC = 4, KDRAFT_NTAPS = 5, KDRAFT_TAPW = KDRAFT_NTAPS * KDRAFT_H,
    KDRAFT_BLOCK = 8, KDRAFT_ND = KDRAFT_BLOCK - 1, // 一輪猜 7 個
    KDRAFT_TOPK = 16, KDRAFT_RING = 2064, KDRAFT_WIN = 2048,
};

// 裝置上的狀態（每個 slot 一份；engine 的 kernel 可以直接讀寫）。int32 / float，順序固定。
typedef struct {
    int32_t s;                 // 這一輪 anchor 的位置
    int32_t lo;                // attention 看的最小位置 = max(s − win + 1, valid_lo, 0)（accept / set 會更新）
    int32_t valid_lo;          // 環狀 KV 有效的最小位置（換對話、前綴不連續時設）
    int32_t nacc;              // 上一次 accept 的 j
    int32_t next;              // 上一次 accept 的 res[j]（= ids[0]）
    int32_t nconf;             // path 從頭連續 prob ≥ conf 的個數（draft 寫；engine 可以拿來決定驗證幾個）
    int32_t ids[KDRAFT_BLOCK]; // [anchor, mask × 7]
    int32_t path[KDRAFT_ND];   // 猜的 7 個 token id
    float prob[KDRAFT_ND];     // 各自在 16 個候選中的 softmax 機率
    int32_t vtok[KDRAFT_BLOCK]; // 驗證的輸入 [anchor, path[0..6]]（draft 寫；engine 的驗證 graph 直接讀前 nd + 1 個）
} kdraft_state;

typedef struct kdraft kdraft;
typedef struct kdraft_slot kdraft_slot;

typedef struct {
    const char *pack;       // DF2P 打包檔（tools/kdraft/dflash2_fetch.sh 產生；selq4 或一般版都可以）
    const char *vocab;      // draft_vocab.bin（int32 token id）
    const void *lm_head;    // 主模型 lm_head（GGUF output.weight，host 記憶體，例如 mmap）：[vocab][K/256·210] Q6_K
    int lm_type;            // ggml type（目前只支援 14 = Q6_K）
    int lm_rows;            // 主模型 vocab（248320）
    const void *embed;      // 主模型 token_embd（裝置記憶體，kops_embed 的格式）
    int embed_fmt;          // KOPS_IQ4_XS / KOPS_Q8_0 / KOPS_BF16 / KOPS_F32（kops.h 的編號）
    int tap_rows;           // tap 列的容量（≥ 8；prefill 一段的 token 數）
    float conf;             // nconf 的門檻（≤ 0 → 0.8，同 Strata --draft-conf）
} kdraft_cfg;

// 載入：讀打包檔、把 Q4_0 矩陣重排成 tensor core 用的 tile（數值、位元組數不變），取出 draft vocab 的 lm_head 列（Q6_K，同樣重排），
// 配置工作 buffer 與第一個 slot（之後可以 kdraft_slot_new 再加）。會同步。
kdraft *kdraft_new(const kdraft_cfg *cfg, char *err, size_t errlen);
void kdraft_free(kdraft *kd);
size_t kdraft_weight_bytes(const kdraft *kd); // 權重佔的裝置記憶體
const char *kdraft_err_str(int err);

// slot：環狀 KV（5 層 × 2064 × 8 × 128 × FP16 × 2 ≈ 42 MB）+ kdraft_state。kdraft_use 之後的呼叫都用它
kdraft_slot *kdraft_slot_new(kdraft *kd);
void kdraft_slot_free(kdraft_slot *sl);
void kdraft_use(kdraft *kd, kdraft_slot *sl);
kdraft_slot *kdraft_default_slot(kdraft *kd);
kdraft_state *kdraft_dstate(kdraft *kd); // 目前 slot 的裝置狀態

// tap 列：[tap_rows][5][2560] FP16。h [nb][HC][D] FP32（kops 的殘差流版面，列距 ldh 個 float，通常 HC·D）。
// tap = 第 tap 份（0…4，對應主模型第 5、15、25、35、45 層）；寫到 tap 列 row0 …
int kdraft_tap(kdraft *kd, kdraft_stream s, int nb, const float *h, int ldh, int tap, int row0);
// 主模型的 tap 層 → 第幾份（不是 tap 層回傳 −1）
int kdraft_tap_index(int layer);
// 直接拿 tap 列的位址（測試、或 engine 自己寫）
uint16_t *kdraft_tap_buf(kdraft *kd);

// ctx：tap 列 row0 … row0 + n − 1 → 環狀 KV 的位置 pos … pos + n − 1。pos = dpos ? *dpos : pos0（dpos 是裝置記憶體）。
// n 不限（內部每 8 列一段）
int kdraft_ctx(kdraft *kd, kdraft_stream s, int row0, int n, const int32_t *dpos, int pos0);

// 設定下一輪：s、anchor（by value，用小 kernel 寫，可以 capture）；valid_lo < 0 表示不變
int kdraft_set(kdraft *kd, kdraft_stream s, int pos, int32_t anchor, int valid_lo);
// 猜一塊：讀 state 的 s、lo、ids；寫 path、prob、nconf
int kdraft_draft(kdraft *kd, kdraft_stream s);
// 接受判定（greedy）：res [nd + 1] 是驗證的 argmax（裝置記憶體，int32），nd ≤ 7 是這輪送去驗證的猜測數
int kdraft_accept(kdraft *kd, kdraft_stream s, int nd, const int32_t *res);
// 接受判定由別人做（例如 kops_spec_accept，draft = state.path、可以取樣）：jn[0] = 接受幾個 j、jn[1] = 下一個 token（裝置記憶體）。
// 效果同 kdraft_accept：s += j + 1、anchor = jn[1]
int kdraft_commit(kdraft *kd, kdraft_stream s, const int32_t *jn);

// 測試 / 除錯：最近一次 draft 的中間結果（裝置記憶體）
typedef struct {
    const float *logits; int ldl; // [7][ldl]（前 nv 個有效）
    const float *topv; const int32_t *topi; // [7][16]：值、draft vocab 的 index
    const float *hp;     // [7][256]
    const float *x;      // 最後一層之後的殘差 [8][H]
    const uint16_t *xh;  // final norm 之後（FP16）[8][H]
    int nv;
    const int32_t *vocab; // [nv]
} kdraft_debug;
void kdraft_get_debug(kdraft *kd, kdraft_debug *d);

#ifdef __cplusplus
}
#endif
