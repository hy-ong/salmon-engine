// qwenark: imported from qwental v1.8.0 (src/engine.c 的 sm_engine_generate_ex 後綴猜測段落，tag v1.8.0 = 7ca8eec). Changes for qwenark are marked "qwenark:".
// 後綴猜測（prompt lookup，同 Strata 的 suffix drafter）：最近 ≥ 3 個 token 在前文出現過時，提出前文接在後面的一串。
// 改程式碼、照抄前文時這比 DFlash2 準得多。只用 CPU、很便宜（SALMON_SUFFIX=0 關）。
// 一輪的用法（DFlash2 開著時）：
//   sm_suf_find(&cfg, seq, ns, &s);                  // seq[0..ns)：prompt + 已決定的 token（最後一個是這輪的 anchor）
//   if (!df_have && !s.copy) 補猜（DFlash2 這輪的猜測，見 df_skip）;
//   nd = df_have ? DFlash2 的視窗（spec_policy）: 0; dr[0..nd) = path[0..nd);
//   src = sm_suf_use(&cfg, &s, dr, &nd) ? 1 : 0;     // 用後綴時 dr / nd 換成後綴的
//   df_skip = sm_suf_df_skip(&cfg, &s, src == 1, gacc); // 這輪不猜下一塊；下一輪 df_have = !df_skip
// qwenark: 從 generate_ex 的迴圈抽成獨立函式；SALMON_DF_ORACLE（除錯用、關掉後綴）與 MTP 的 n-gram 分支沒有搬。
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include "spec_policy.h"

typedef struct {
    bool on;      // SALMON_SUFFIX（預設 1）
    int m;        // SALMON_SUF_M（預設 8）：匹配這麼長就停止往前找，也是「後綴比 DFlash2 多就用」的門檻
    int lng;      // SALMON_SUF_LONG（預設 20）：照抄的匹配長度門檻
    bool skip_on; // !SALMON_DF_NOSKIP：照抄中省掉猜下一塊
} sm_suf_cfg;
void sm_suf_cfg_env(sm_suf_cfg *c);

typedef struct {
    int best_i, best_m;           // 匹配結尾在前文的位置（−1 = 沒有）與長度（最多量到 32）
    int ks;                       // 後綴給得出幾個猜測（≤ SM_SPEC_VBMAX − 1）
    bool copy;                    // 照抄：ks 滿一整輪且 best_m ≥ lng
    int32_t sf[SM_SPEC_VBMAX - 1]; // 猜測 sf[0..ks)
} sm_suf;

// 找後綴（最近的匹配優先）。ns < 4 或關掉時 ks = 0、copy = false
void sm_suf_find(const sm_suf_cfg *c, const int32_t *seq, int ns, sm_suf *s);
// 決定用後綴還是 DFlash2：dr[0..*nd) 是 DFlash2 這輪的猜測（*nd 可為 0 = 這輪沒有 DFlash2 猜測）。
// 用後綴時把 dr[0..ks) 換成後綴、*nd = ks，回傳 true（src = 1）
bool sm_suf_use(const sm_suf_cfg *c, const sm_suf *s, int32_t *dr, int *nd);
// 這輪的驗證之後不猜下一塊（照抄中，下一輪多半還是照抄）。used：sm_suf_use 的結果；
// gacc：接受判定在 GPU 上做、猜下一塊接在驗證後面（greedy + DFlash2）
bool sm_suf_df_skip(const sm_suf_cfg *c, const sm_suf *s, bool used, bool gacc);
