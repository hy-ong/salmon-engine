// SSD 快取檔（.qwc）的搬運：檔案 ↔ 裝置記憶體，O_DIRECT、DIO_NT 個執行緒、一塊 DIO_CHUNK，邊搬邊檢查有限值。
// 檔案的內容與要不要讀寫由 engine_cuda.c 決定，這裡只看排列（qwc_map）。
//   讀（qwc_read）：呼叫端等到全部讀進裝置才回來
//   寫（qwc_wr）：佇列 + 背景執行緒，放進去就回來。來源（KV 的頁、狀態）在 qwc_wr_reap 拿回來之前不能改、不能放
#pragma once
#include <cuda_runtime_api.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "dio.h"
#include "gpu.h"
#include "ssd_index.h"

// 檔案 = 檔頭（host 記憶體：qwc_hdr、token、hist、圖片表）、遞迴狀態（FP32，裝置上一整塊）、KV 的前 np 頁（各頁的裝置位址）。
// 每段的長度都是 4 的倍數
typedef struct {
    const char *host;
    size_t hb;
    char *st;
    size_t stb;
    const uint64_t *pg;
    int np;
    size_t pb;
} qwc_map;
static inline size_t qwc_size(const qwc_map *m) { return m->hb + m->stb + (size_t)m->np * m->pb; }

// 讀的 pinned 暫存（DIO_NT × DIO_NBUF × DIO_CHUNK = 96 MiB）與各執行緒的 stream：第一次讀時配置，之後留著
typedef struct qwc_rd qwc_rd;
// 狀態與 KV 讀進裝置（檔頭呼叫端自己讀過了）；NULL = 好了，否則是失敗的原因（裝置上的內容不能用）。
// 走自己的 stream：呼叫前要先等完會讀寫這些位址的 kernel；回來時複製都做完了
const char *qwc_read(qwc_rd **r, dio_fd *f, const qwc_map *m);
void qwc_rd_free(qwc_rd *r);

// 一個要寫的檔。上半由呼叫端填（malloc 的；host、pg 也是），放進佇列後只能經 qwc_wr_* 看
typedef struct qwc_job {
    qwc_map m;
    char *host;
    uint64_t *pg;
    int32_t *pgi;       // 頁號（eng_kv_hold；呼叫端收回時用）
    sm_dbuf st;         // 狀態的 buffer（收回時放掉；dev = NULL：借用快照的，呼叫端會等到寫完）
    cudaEvent_t ready;  // 來源的內容都算好了（寫之前等它）
    char path[1400], tmp[1500];
    uint64_t h;
    int len, slot;
    bool ev;            // slot 釋放時寫的（失敗 = 那份狀態沒留下來）
    double t0;
    // 結果（fin 看）：why = NULL 是寫好了
    const char *why;
    int er;             // errno（0 = 不是檔案的錯）
    bool nf;            // 有非有限值
    // 內部
    struct qwc_job *next;
    dio_fd f;
    size_t off;         // 下一塊
    int phase, nin;     // JOB_*、正在做的塊數
} qwc_job;
typedef struct qwc_wr qwc_wr;
// fin：檔案寫好（已改名）或失敗（暫存檔已刪）之後，在背景執行緒裡呼叫一次；回來之後這個檔才算寫完
qwc_wr *qwc_wr_open(void (*fin)(void *ctx, qwc_job *j), void *ctx);
void qwc_wr_close(qwc_wr *w);                       // 要先等完、收完
void qwc_wr_push(qwc_wr *w, qwc_job *j);
void qwc_wr_wait(qwc_wr *w, int left);              // 等到還沒寫完的 ≤ left 個（哪個執行緒都可以呼叫）
void qwc_wr_wait_for(qwc_wr *w, uint64_t h, int len); // 等這個檔寫完（不在佇列就立刻回來）
qwc_job *qwc_wr_reap(qwc_wr *w);                    // 拿走一個寫完的（呼叫端放掉來源與 qwc_job）；NULL = 沒有
int qwc_wr_count(qwc_wr *w);                        // 還沒寫完的
bool qwc_wr_has(qwc_wr *w, uint64_t h, int len, bool ev); // 還沒寫完的裡有這個檔嗎；ev：有的話改記成 slot 釋放時寫的
int qwc_wr_list(qwc_wr *w, sm_pfx *c, int cap);     // 還沒寫完的（雜湊、長度）
