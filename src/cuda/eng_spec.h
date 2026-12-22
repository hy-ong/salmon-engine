// qwenark engine：DFlash2 推測解碼（單一對話：generate_ex / par_solo）。對照 qwental 1.8.0 sm_engine_generate_ex 的 DFlash2 路徑。
// drafter 是 src/cuda/kdraft（kdraft.h）；驗證是 eng_verify 的 forward（eng_core.c）；視窗策略 spec_policy.c、後綴猜測 spec_suffix.c。
//
// 用法（engine_cuda.c 的 gen_run）：
//   D = eng_df_get(…)                        第一次要猜時載入 drafter（沒有打包檔 → NULL，照一般 decode）
//   eng_df_begin(D, E, S, start, np, common) 這次生成：E->tap 接到 drafter，算環狀 KV 的有效範圍
//   prefill 的每個 forward 之後 eng_df_fed   tap 過的列（位置 ≥ max(np − 2048, start)）寫進環狀 KV
//   eng_spec_gen(…)                          第一個 token 送出之後的生成迴圈
//   eng_df_end(D, E)                         E->tap = NULL（一定要呼叫，包括失敗時）
#pragma once
#include "eng_core.h"

typedef struct eng_df eng_df;

// 載入 drafter。SALMON_DRAFT=mtp：MTP（eng_mtp.h；找不到就不推測）；沒設或 dflash2：DFlash2（GB10 上 MTP 每步要循序跑，量起來較慢）。
// DFlash2：SALMON_DF_PACK，否則 $SALMON_GGUF/../dflash2/ 的 selq4 打包檔（沒有就一般版）與 draft_vocab.bin（同 qwental）。
// SALMON_NO_DFLASH（= 不推測）或找不到：回傳 NULL 且 err 為空字串；載入失敗：NULL、err 是原因
eng_df *eng_df_open(eng *E, char *err, size_t errlen);
void eng_df_close(eng_df *D);
size_t eng_df_bytes(const eng_df *D); // 佔的裝置記憶體

// common：restore 之前 slot 的 token 與 prompt 的共同前綴（環狀 KV 在 start 之前的部分還能不能用；MTP 改比 prompt）
void eng_df_begin(eng_df *D, eng *E, eng_slot *S, const int32_t *prompt, int start, int np, int common);
const char *eng_df_name(const eng_df *D); // "MTP" / "DFlash2"
// slot 從位置 pos0 起剛 forward 完 T 個 token。pf = kpf prefill（tap 列 0 = 位置 max(pos0, tap_from)），否則 tap 列 t = 位置 pos0 + t
bool eng_df_fed(eng_df *D, eng *E, int pos0, int T, bool pf);
void eng_df_tap(eng_df *D, eng *E); // 只接上 E->tap（驗證的量測 / 暖機用：與推測解碼時同一份 graph）
void eng_df_end(eng_df *D, eng *E);

// 生成迴圈：first 是已送出的第一個 token（位置 np，還沒餵）；*got 是目前送出的 token 數（含 first），*rng 是 CPU 取樣的亂數狀態。
// 回傳 SM_FIN_*；SM_FIN_ERROR 且 S->bad：logits 有非有限值（呼叫端丟掉 slot 的狀態）。
// 結束時狀態已寫回（沒有待重放的步數）：S->pos = 送出的 token 中模型處理過的（停止 token 不餵；最後送出的那個不餵，同 decode）
int eng_spec_gen(eng_df *D, eng *E, eng_slot *S, int np, const int32_t *prompt, int32_t first, const sm_gen *g, sm_tok_cb cb, void *ctx,
                 sm_gen_stats *st, int *got, unsigned long long *rng);

// MTP：slot sid 的狀態從別處換進來了（engine_cuda.c 的 restore：xs_copy、SSD），留著的最後一列作廢（eng_mtp4_reset；D = NULL 時什麼都不做）
void eng_df_reset(eng_df *D, int sid);
// MTP：slot sid 的 MTP KV（每個 slot 一份，主 KV 的約 1/10）佔的裝置記憶體 / 跟著 slot 一起放掉；ntok 個 token 的對話要多少（D = NULL 時 0 / 什麼都不做）
size_t eng_df_slot_bytes(const eng_df *D, int sid);
void eng_df_slot_free(eng_df *D, int sid);
size_t eng_df_kv_bytes(const eng_df *D, int ntok);
// 並發推測解碼的一輪：B 個 slot（sv），slot i 的上一個 token last[i]（已送出、還沒餵）。一次 forward 驗證全部、裝置上接受判定（kg[i]；取樣時 rng[i] 前進），
// MTP 一起猜下一輪。out[i][0 … nout[i]) = 這輪 slot i 產生的 token（接受的猜測 + 下一個，nout ≥ 1；logits 有非有限值時 0 且 S->bad）。
// 結束時 slot i 待重放 nout[i] 步（S->spJ；下一次 forward 開頭重放，或 eng_spec_commit）。回傳 0 = 成功；1 = 這輪不推測划算（什麼都沒動）：
// 呼叫端改成一起 decode 一步，再 eng_spec_par_plain
int eng_spec_par(eng_df *D, eng *E, eng_slot *const *sv, const int32_t *last, int B, const kops_gen *kg, uint64_t *rng, int32_t (*out)[8],
                 int *nout, double *gpu_ms);
// eng_spec_par 回傳 1 之後一起 decode 了一步（slot i 產生 nout[i] 個：1，logits 有非有限值時 0；logits 在 E->logits 的第 i 列）：猜測作廢、記成本
void eng_spec_par_plain(eng_df *D, eng_slot *const *sv, int B, const int *nout);
// 上一輪 slot S 只送出了前 keep 個 token（之後停下）：狀態退回到第 keep 個之前（同 decode：送出的最後一個不餵）
bool eng_spec_par_keep(eng_df *D, eng *E, eng_slot *S, int keep);
// 上一輪第 i 個 slot 的 out[i][t] 是 E->logits 的第幾列（驗證那列；t ≥ nout[i] 或 i ≥ B：−1）
int eng_spec_par_row(const eng_df *D, int i, int t);

// DFlash2 離線測試（run 的 SALMON_DF_TEST）：feats [n][5 × 2560]（SALMON_TAPS 的特徵），位置 npr 起每個位置猜一塊、對 toks 算平均猜中數
int eng_df_test(eng_df *D, eng *E, const float *feats, const int32_t *toks, int n, int npr);
