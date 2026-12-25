// CUDA engine：Qwen4 的 MTP drafter（Strata 官方 Qwen4-35B-A3B-MTP.strata：一層 QSA decoder + 輸入投影 + 自己的 mixer，矩陣全 BF16、無旋轉）。
// 算式同 Strata q4-lite 的 Q4Mtp::Impl::body（q4_mtp.cu），用這裡的 kops / kq kernel：
//   e = fc_embedding·rmsnorm(embed(x_{p+1}))；r[s] = fc_hidden·rmsnorm_flat(h_p)[s] + e（h_p = 主模型在位置 p 的最後殘差流 [HC][D]，mixer 之前）
//   → attn HC → QSA（MTP 自己的 KV，位置 p）→ mlp HC → MoE（router、shared、routed S2_E8P / S3_K）→ 殘差 → mixer HC → lm_head 前 65,536 列 → 猜 x_{p+2}
//   連續猜：h 換成上一步 MTP 自己的殘差流，位置 + 1，token = 上一步的猜測。
// MTP 的 KV 每個 slot 一份（用到才配置，跟著位置長大）。位置 p 的 KV 要 h_p 與 x_{p+1}，所以永遠晚一格寫，寫入點只有一個：
//   主模型每次 forward 之後的 hook（eng_mtp4_feed：eng_core.c 的 eng_fwd_async、eng_pf.c 的 kpf 都呼叫）。slot 的一段（位置 p0 … p0 + n − 1，
//   token x_{p0} … x_{p0+n−1}）寫位置 p0 − 1 … p0 + n − 2：p0 − 1 用上一段留下的最後一列（fc_hidden 已經算好，位置 last_pos = p0 − 1 時才有效）
//   配這段的第一個 token，其餘配段內的下一個 token；這段最後一列的 fc_hidden 留給下一段。驗證的列照樣寫（被拒絕的之後會被蓋過）。
//   slot 的狀態從別處換進來（engine_cuda.c 的 restore：xs_copy、SSD）時呼叫 eng_mtp4_reset：留著的那一列作廢（那一格之後不補，只影響猜中率）。
// 推測解碼的一輪（eng_spec.c；B 個 slot 一起）：主模型驗證各 slot 的 [last, d1 … dn]（hook 寫 KV）→ 接受判定（結果寫 eng_mtp4_jn）
// → eng_mtp4_round：每個 slot 取驗證的第 j 列（hook 算好的 fc_hidden）配下一個 token，寫位置 p0 + j 的 KV、猜 d1，再連續猜到 dK（全部在裝置上）。
#pragma once
#include "eng_core.h"
#include "eng_mtp4_k.h"

typedef struct eng_mtp4 eng_mtp4;

// 模型沒有 MTP（m->has_mtp = false）：NULL 且 err 為空字串
eng_mtp4 *eng_mtp4_open(eng *E, int K, char *err, size_t errlen);
void eng_mtp4_close(eng_mtp4 *M);
size_t eng_mtp4_bytes(const eng_mtp4 *M);
// 主模型 forward 之後的 hook（eng_mtp_fn，ctx = eng_mtp4 *）：各段寫進那個 slot 的 MTP KV（規則見檔頭）。只送 kernel，不等 GPU（KV 要長大時除外）
bool eng_mtp4_feed(void *M, eng *E, const eng_mseq *q, int nq, const float *h, const float *out, const float *inj);
// slot sid 的狀態從別處換進來了：留著的最後一列作廢
void eng_mtp4_reset(eng_mtp4 *M, int sid);
// slot sid 的 MTP KV：佔的裝置記憶體 / 放掉（slot 釋放時；之後用到再從 0 配置）。eng_mtp4_kv_bytes：ntok 個 token 的對話的 MTP KV 最多多大
size_t eng_mtp4_slot_bytes(const eng_mtp4 *M, int sid);
void eng_mtp4_slot_free(eng_mtp4 *M, int sid);
size_t eng_mtp4_kv_bytes(const eng_mtp4 *M, int ntok);
// 單一對話的第一輪：位置 np − 1 的列（hook 留著的；token = first）猜 + 連續猜（結果在 rep[0]）。送出就回傳。
// 沒有留著位置 np − 1 的列時回傳 false 且 *ok = true（呼叫端改從沒有猜測的一輪開始）
bool eng_mtp4_start(eng_mtp4 *M, eng *E, eng_slot *S, int32_t first, int np, bool *ok);
// 接受判定的結果 [E_BMAX][2]（裝置；slot i 的 kops_spec_accept 寫 jn + 2i）
int32_t *eng_mtp4_jn(eng_mtp4 *M);
// 驗證（一次 eng_fwd_async，各 slot 的列 rows[i] 在 E->h；hook 寫過 KV）與接受判定之後：每個 slot 從第 j 列猜下一輪（結果 rep[i]）。
// sv[i]->pos 是這輪第 0 列的位置（驗證不動 host 的 pos）。送出就回傳。B = 1 時用 CUDA Graph（依 slot）；B ≥ 2 直接送 kernel，SALMON_GRAPH_MTP=1 時每個 B 一個 graph
bool eng_mtp4_round(eng_mtp4 *M, eng *E, int B, eng_slot *const *sv, const mtp4_row *rows);
// 把 rep[0 … B) 讀回 pinned（送出就回傳；eng_sync 之後 eng_mtp4_rep 可讀）
bool eng_mtp4_report(eng_mtp4 *M, eng *E, int B);
const mtp4_rep *eng_mtp4_rep(const eng_mtp4 *M);
void eng_mtp4_prof(const eng_mtp4 *M); // B ≥ 2 的 graph 的累計印到 stderr（SALMON_PAR_PROF）
int eng_mtp4_k(const eng_mtp4 *M); // 每輪連續猜幾個（SALMON_MTP_K，1…MTP4_KMAX）
// 單一對話依機率截短的門檻（eng_spec.c 的 SALMON_MTP_CONF；> 0 時一輪的 graph 只猜會被驗證的：前 k 個的機率累乘 ≥ conf 才猜第 k + 1 個）
void eng_mtp4_conf(eng_mtp4 *M, float conf);
int eng_mtp4_vocab(const eng_mtp4 *M); // draft head 的列數：id 不小於它的 token 猜不到
