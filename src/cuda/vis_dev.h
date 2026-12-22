// qwenark: vision encoder 的權重從磁碟載進 GPU（版面與擺放計畫見 src/core/vis_load.h）
#pragma once
#include "gpu.h"
#include "vis_load.h"

// 載入統計
typedef struct {
    double secs, alloc_secs; // 牆鐘合計、其中 cudaMalloc
    double read_secs, conv_secs; // 各執行緒合計：讀檔、（有限值檢查 + 窄化 / 交錯）
    size_t disk_bytes;       // 從磁碟讀的位元組（含 O_DIRECT 對齊多讀的部分）
    int threads, nspans;
    bool direct;
} qv_load_stat;

// 把映像讀進 GPU：一塊 sm_dbuf（大小 v->bytes）。O_DIRECT 讀（SALMON_LOAD_THREADS 個執行緒，預設 4；每段至多 SALMON_LOAD_CHUNK_MB，預設 8）進 pinned buffer，
// 每個值檢查有限（BF16 / F32），F32 檢查低 16 位元是 0 後窄化，再 H2D。任何一個值不合格就失敗（不配置剩下的、釋放已配置的）
bool sm_vis_load(sm_gpu *g, const sm_vis *v, sm_dbuf *out, qv_load_stat *st, char *err, size_t errlen);
