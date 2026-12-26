// CUDA engine 內部：圖片 → embedding（engine.h 的 sm_vis_* / sm_engine_vis_*；INTERFACES 第 4 節）。
//
// 執行模型：
//   - CPU（sm_vis_probe / sm_vis_prep）：vis_pre.c（解碼、EXIF、smart_resize、resize、SHA-256），任何執行緒。
//   - GPU：一條自己的 stream（non-blocking），encoder 用 kvis_job 分段送出：sm_engine_vis_poll 每次最多讓 2 段在 GPU 上排著，
//     一段估計 SALMON_VIS_SLICE_MS（預設見 eng_vis.c）。圖依 submit 的順序一張接一張送（共用一份 ws）。
//     所以 decode 在 GPU 上碰到的 encoder 工作最多兩段，引擎自己的 cudaFree（會等整個裝置）也只等這麼多。
//     例外是 prefill：一段是一次 forward，host 送出後等它做完（6144 個 token 約 1.6 秒），中間沒有人 poll，只排兩段的話 encoder 很快就停住。
//     所以 engine 送 prefill 之前用 eng_vis_ahead 先排大約等於那段 prefill 時間的段數（每段大小不變）：兩邊一起跑，
//     那段 prefill 最多慢 encoder 排進去的時間（≤ 約 2 倍）；prefill 先做完時，剩下的段會跟接著的 decode 一起跑。
//     實測（GB10，Ultra，4096 token 的圖，8 ms）：編碼期間 decode 每步約 +17 ms（B=1 61→30 tok/s、B=8 297→180、B=32 542→413），
//     encoder 約拿到一半的 GPU（B=1 時 3.5 s，單獨 1.75 s）；不分段時 decode 一次卡 0.64–1.8 s（16384 token：3.2–17 s）。
//     attention 的段以「剛好填滿整數個 wave」的 query 塊數為單位（attention_wave_qt），分段與一次送完逐位元相同、時間差 < 1%。
//   - 輸入：resize 後的 uint8 RGB 留在主機記憶體（malloc），kernel 直接讀（GB10：pageableMemoryAccess = 1；不另外複製）。
//   - 權重：第一張圖才載入（sm_vis_load，0.89 GB），之後常駐；不算進 slot 的記憶體（serve 的 mem_guard 看系統可用記憶體）。
//   - embedding 快取：依完整 sha 共用（同一張圖不重算）；沒有人用的依 LRU 留著，合計超過 SALMON_VIS_CACHE_MB（預設 1024）就淘汰。
//     快取、ws 都算進 sm_engine_par_mem（slot 的記憶體），sm_engine_par_trim 超過預算時先丟沒人用的快取與閒置的 ws。
#pragma once
#include "eng_core.h"

typedef struct eng_vis eng_vis;
eng_vis *eng_vis_new(eng *E); // E->m->vis 不是 NULL 時；只建 stream，不載權重
void eng_vis_free(eng_vis *V);
int eng_vis_submit(eng_vis *V, sm_vis_img *p);
int eng_vis_poll(eng_vis *V, int h);
void eng_vis_ahead(eng_vis *V, double ms); // 接下來 host 約有 ms 不會 poll：先排好估計這麼久的段（含還排著的）。V = NULL 或沒有圖在等時不做事
int eng_vis_wait(eng_vis *V, int h); // poll 到不是 0 為止（等 GPU，不空轉）
bool eng_vis_get(eng_vis *V, int h, int r0, sm_img *out);
void eng_vis_release(eng_vis *V, int h);
size_t eng_vis_bytes(const eng_vis *V); // 快取的 embedding + ws（不含常駐的權重：權重已從 slot 預算扣掉）
size_t eng_vis_trim(eng_vis *V);        // 丟掉沒人用的快取、閒置時的 ws；回傳放掉的位元組
// 測試 / 量測用：handle 的時間（ms）：t[0] = submit → 開始編碼（排隊）、t[1] = GPU 時間（第一段到最後一段的 event）、
// t[2] = 開始編碼 → poll 看到好了（牆鐘）。回傳 false = handle 無效
bool eng_vis_stats(eng_vis *V, int h, double t[3]);
void eng_vis_counts(const eng_vis *V, long long *encoded, long long *hits);
void eng_vis_set_slice(eng_vis *V, double ms); // 測試用：改分段大小（≤ 0 = 不分段，一次送完）
void eng_vis_img_ms(const sm_vis_img *p, double ms[4]); // 測試用：前處理各段的 ms（解碼、EXIF 方向、resize、SHA-256）
eng_vis *sm_engine_vis_ctx(sm_engine *e);              // engine_cuda.c：sm_engine 底下的 eng_vis（測試用；沒有 vision 權重時 NULL，第一次呼叫時建立）
