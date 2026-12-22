// qwenark: 權重載入（磁碟 → GPU）。依 docs/SPARK.md：
//   O_DIRECT 讀（預設 4 個執行緒、8 MiB 一塊）進 pinned staging buffer → cudaMemcpyAsync 進 cudaMalloc，讀與複製重疊。
//   冷的 mmap 只有 ~1.3 GB/s，GPU 直接讀 mmap 只有 163 GB/s（warm）/ 0.42 GB/s（cold），所以權重一律複製到 cudaMalloc。
// 單位是 st_model 的檔案（GGUF profile 時是各分片去掉 PLE 表之後的區域）：每個檔案一塊 cudaMalloc，
// tensor 的裝置位址 = 那塊的起點 + st_tensor.offset。PLE 的 n-gram 表（~28.8 GB）不在 st_model 裡，留在 CPU（mmap）。
// src_path = NULL 的檔案（GGUF 轉換出來的小 tensor，在一般記憶體裡）直接從記憶體複製。
#pragma once
#include "gpu.h"
#include "model.h"
#include <stdbool.h>
#include <stddef.h>

typedef struct {
    const st_file *f;
    sm_dbuf d; // f->map[0 .. f->size) 的裝置複本
} sm_wregion;

typedef struct {
    sm_gpu *g;
    sm_wregion *r;
    int n;
    size_t dev_bytes;       // GPU 上的權重合計
    size_t disk_bytes;      // 從磁碟讀的位元組（O_DIRECT，含對齊多讀的部分）
    size_t mem_bytes;       // 從記憶體複製的位元組（轉換出來的小 tensor）
    double secs;            // 載入的牆鐘時間（配置 + 讀 + 複製 + 同步）
    double alloc_secs;      // 其中 cudaMalloc 的時間
    double read_secs;       // 讀檔的時間合計（各執行緒加總）
    double wait_secs;       // 等 buffer 的上一次複製做完的時間合計（各執行緒加總）
    int threads, chunk_mb;
    bool direct;            // 真的用了 O_DIRECT（檔案系統不支援時退回一般 pread）
    // qwenark: GGUF（sm_wload_plan）才有的
    size_t plan_bytes;      // 計畫要讀的位元組（COPY + C2D，不含對齊與空隙）
    size_t cmp_bytes;       // 只比對不載入的位元組（MTP 與主檔重複的 tensor）
    int nspans;             // 讀檔的段數
    double fin_secs;        // 有限值檢查的 CPU 時間（各執行緒合計）
    double copy_secs;       // 發出 H2D 複製的時間（各執行緒合計；C2D 的 cudaMemcpy2DAsync 在這裡）
    double cmp_secs;        // 比對 CMP 段的牆鐘時間
} sm_wload;

// 把 m->st 的所有檔案載進 GPU。SALMON_LOAD_THREADS（預設 4）、SALMON_LOAD_CHUNK_MB（預設 8）、SALMON_LOAD_NO_DIRECT=1（不用 O_DIRECT）。
// 先檢查合計會不會超過 GPU 預算與 MemAvailable（gpu.h），不夠就不配置、直接失敗
bool sm_wload_model(sm_gpu *g, const sm_model *m, sm_wload *out, char *err, size_t errlen);
void sm_wload_free(sm_wload *w);
// tensor 的裝置位址（不在任何區域裡回傳 NULL）
void *sm_wload_dev(const sm_wload *w, const st_tensor *t);
// 抽查：每個區域隨機取 nsample 段（各 len 位元組），比對裝置上的內容與檔案（一般 pread）/ 記憶體。回傳不符的段數（< 0 = 讀取失敗）
int sm_wload_verify(const sm_wload *w, int nsample, size_t len, unsigned seed);

// qwenark: GGUF 模式（m->plan）：照擺放計畫載入。裝置映像一塊 cudaMalloc；計畫的段依檔案位置排序、合併成至多 SALMON_LOAD_CHUNK_MB 的讀取段，
// O_DIRECT 讀（開頭不對齊時讀對齊的超集）進 pinned buffer，再依各段的目的位置 H2D（C2D 段用 cudaMemcpy2DAsync）；同時檢查 Q8_0 的 d、
// BF16、F32 都是有限值。CMP 段在全部載入之後比對（讀 MTP 檔、裝置上主檔的那段拷回來 memcmp），不同就失敗。記憶體區域直接複製。
// 官方 Ultra 用 sm_wload_model（這個函式不碰）；sm_wload_open 依 m->src 選一個
bool sm_wload_plan(sm_gpu *g, const sm_model *m, sm_wload *out, char *err, size_t errlen);
bool sm_wload_open(sm_gpu *g, const sm_model *m, sm_wload *out, char *err, size_t errlen);
// qwenark: GGUF 的抽查：計畫的每一段取開頭、結尾、一個隨機位置（各至多 len 位元組；C2D 取第一、最後、一個隨機列），裝置內容 == 計畫在檔案的
// 對應位置；記憶體區域全量比對。回傳不符的段數（< 0 = 讀取失敗）；*checked 寫入比對過的段數
int sm_wload_plan_verify(const sm_wload *w, const sm_model *m, size_t len, unsigned seed, long *checked);
