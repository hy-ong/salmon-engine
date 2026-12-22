// Metal GPU 介面：所有 Metal 呼叫都藏在 gpu_metal.m 裡，其他部分只用這個 C API。
#pragma once
#include "gpu_api.h"
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

typedef struct sm_kernel sm_kernel;
typedef struct sm_batch sm_batch;

typedef struct {
    void *handle; // id<MTLBuffer>（bridged）
    void *ptr;    // CPU 可直接讀寫的位址（統一記憶體）
    size_t size;
} sm_buf;

// 裝置
sm_gpu *sm_gpu_open(void);
void sm_gpu_close(sm_gpu *g);
const char *sm_gpu_name(const sm_gpu *g);
size_t sm_gpu_max_working_set(const sm_gpu *g);

// 在執行期編譯 MSL。成功回傳 true；失敗時把錯誤訊息寫進 err。
// 可以多次呼叫，每次編譯的 library 都會加入搜尋範圍。
bool sm_gpu_compile(sm_gpu *g, const char *src, size_t len, char *err, size_t errlen);

// 依名稱取得 kernel（第一次會建立 pipeline）。找不到回傳 NULL。
sm_kernel *sm_kernel_get(sm_gpu *g, const char *name);
unsigned sm_kernel_max_threads(const sm_kernel *k);
unsigned sm_kernel_simd_width(const sm_kernel *k);

// 緩衝區（shared storage，CPU 和 GPU 共用）
bool sm_buf_new(sm_gpu *g, size_t size, sm_buf *out);
void sm_buf_free(sm_buf *b);
// 把已經 mmap 的記憶體（page 對齊）直接包成 Metal buffer，不複製。len 會補到 page 的倍數。
bool sm_buf_wrap(sm_gpu *g, void *ptr, size_t len, sm_buf *out);

// 一批 GPU 工作 = 一個 command buffer + 一個 compute encoder。
// concurrent=false：每個 dispatch 依序執行（serial dispatch type）。
// concurrent=true ：dispatch 之間可以重疊，需要時自己呼叫 sm_batch_barrier。
sm_batch *sm_batch_begin(sm_gpu *g, bool concurrent);
void sm_batch_kernel(sm_batch *b, sm_kernel *k);
void sm_batch_buf(sm_batch *b, unsigned index, const sm_buf *buf, size_t offset);
void sm_batch_bytes(sm_batch *b, unsigned index, const void *data, size_t len);
void sm_batch_threadgroup_mem(sm_batch *b, unsigned index, size_t len);
// 以 threadgroup 為單位送出
void sm_batch_dispatch(sm_batch *b, unsigned gx, unsigned gy, unsigned gz,
                       unsigned tx, unsigned ty, unsigned tz);
void sm_batch_barrier(sm_batch *b);
// 把目前為止編好的部分先送出（GPU 先開始跑），之後的 dispatch 編進新的 command buffer（以 event 接在後面，順序不變）。
// 一個 batch 最多分 8 次；profiling 時不分。sm_batch_end 回傳的 GPU 時間是各段加總
void sm_batch_flush(sm_batch *b);
// 送出並等待完成，回傳 GPU 實際執行時間（秒）；失敗回傳負值。
double sm_batch_end(sm_batch *b);
// 分開的版本：submit 只送出（不等）；wait 等完成、回傳 GPU 時間並釋放 batch
void sm_batch_submit(sm_batch *b);
double sm_batch_wait(sm_batch *b);
// 已 submit 的 batch 是否已在 GPU 上跑完（不等待；之後仍要 sm_batch_wait 釋放）
bool sm_batch_poll(sm_batch *b);
// 編好但不送出：丟掉（沒有 flush 過的 batch 才可以）
void sm_batch_cancel(sm_batch *b);
// 之後 sm_batch_begin 用哪條串流：0（預設）或 1（另一個 command queue 與 event 鏈）。兩條串流的工作互不等待、GPU 可同時執行，
// 所以同時在跑的兩邊不能寫同一個 buffer（也不能一邊寫、一邊讀）；同一條串流裡照送出順序執行
void sm_gpu_set_stream(sm_gpu *g, int s);

// Profiling（sm_profile_*，gpu_api.h）：之後開始的 batch 每個 dispatch 用獨立 encoder，前後各取一次 GPU 時間戳。
// sm_batch_end 後可用 sm_profile_count / sm_profile_get 取出每個 dispatch 的 kernel 名稱與 GPU 時間（µs）。

// 一次送出 n 個空的 command buffer 並等待，回傳每個的平均牆鐘時間（秒）。
double sm_gpu_empty_commit_latency(sm_gpu *g, sm_kernel *k, int n);

// GPU keep-alive（sm_gpu_keepalive_start，gpu_api.h；serve 用）：閒置時每 SALMON_GPU_KEEPALIVE_MS（預設 250，0 = 關）送一個 useResource 列出所有 buffer 的小 kernel，
// 免得 macOS 約 1 秒沒有工作就放掉 GPU 配置、下一個請求多等約 0.5 秒；距上次工作超過 SALMON_GPU_KEEPALIVE_WINDOW_S（預設 120）
// 或系統記憶體吃緊（VM pressure、可用記憶體 < SALMON_MEM_LEVEL_MIN %）時不送。開了回傳 1

// 電源與散熱狀態（寫進每份量測報告；電池供電時 GPU 可能降速）
// 例如「電源：電池（58%）、低耗電模式：關、散熱：正常」
void sm_power_desc(char *out, size_t len);
bool sm_on_battery(void);

// 單調時鐘（秒；plat.c）
double sm_now(void);
