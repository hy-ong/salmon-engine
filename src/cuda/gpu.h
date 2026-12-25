// CUDA GPU 介面：所有 CUDA 呼叫都藏在 gpu_cuda.cu 裡，其他部分只用這個 C API。
// （Metal 版在 src/metal/gpu.h；serve.c / run.c 用到的 sm_pool_*、sm_gpu_keepalive_start、sm_profile_* 在兩邊共用的 src/core/gpu_api.h）
//
// 依 docs/SPARK.md 的量測：
//   - 權重、KV、activation 一律放 cudaMalloc（262 GB/s）；hostreg / malloc / managed / mmap 只有 163 GB/s
//   - CPU 要碰的 buffer 用 cudaMallocHost（pinned，也是全速）
//   - GB10 的 GPU 與 CPU 共用 121 GB：OOM 可能讓整台當掉，所以這裡記帳，超過 SALMON_GPU_MAX_GB（預設 100）或
//     /proc/meminfo 的 MemAvailable − SALMON_GPU_HEADROOM_GB（預設 SM_GPU_HEADROOM_GB）就拒絕配置
//   - 一步 decode 一個 CUDA Graph（+ PDL）；kernel 依名稱從編進執行檔的表裡找（不用 NVRTC）
#pragma once
#include "gpu_api.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// 配置之後系統至少要留的可用記憶體（GB；SALMON_GPU_HEADROOM_GB 可改）：要高過 earlyoom 送 SIGTERM 的 8%（10.45 GB），
// 配置失敗只影響那個請求，被 earlyoom 殺掉是整個服務。各道門檻的算式在 engine_cuda.c 的 sm_engine_mem
#define SM_GPU_HEADROOM_GB 11.5

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sm_stream sm_stream;
typedef struct sm_event sm_event;
typedef struct sm_graph sm_graph;

// 最近一次失敗的原因（每個執行緒各一份）
const char *sm_gpu_error(void);

// ---- 裝置（開、關、名稱在 gpu_api.h）
int sm_gpu_sm_count(const sm_gpu *g);
void sm_gpu_mem_info(size_t *free_b, size_t *total_b); // cudaMemGetInfo
size_t sm_gpu_allocated(const sm_gpu *g);              // 這個程序經由 sm_dbuf_new 配置的合計（bytes）
size_t sm_gpu_budget(const sm_gpu *g);                 // 配置上限（SALMON_GPU_MAX_GB）
bool sm_gpu_sync(sm_gpu *g);

// ---- 裝置記憶體（cudaMalloc）
typedef struct {
    void *dev;
    size_t size;
} sm_dbuf;
bool sm_dbuf_new(sm_gpu *g, size_t size, sm_dbuf *out); // 超過預算或 MemAvailable 不夠時失敗
void sm_dbuf_free(sm_gpu *g, sm_dbuf *b);
// sm_dbuf_new 配不到時先呼叫 f：放掉了什麼就回傳 true（再試一次），沒有可放的回傳 false。f 裡不能再配置
void sm_gpu_set_reclaim(sm_gpu *g, bool (*f)(void *ctx), void *ctx);

// ---- pinned host 記憶體（cudaMallocHost；page 對齊，可以直接當 O_DIRECT 的 buffer）
void *sm_host_alloc(sm_gpu *g, size_t size);
void sm_host_free(sm_gpu *g, void *p);

// ---- stream（non-blocking）
sm_stream *sm_stream_new(sm_gpu *g);
void sm_stream_free(sm_stream *s);
bool sm_stream_sync(sm_stream *s);
// 底層的 cudaStream_t（給 kq / kops / kdraft 這些直接收 cudaStream_t 的 kernel 庫；s 為 NULL 時回傳 NULL = legacy stream）
struct CUstream_st;
struct CUstream_st *sm_stream_native(sm_stream *s);
bool sm_memcpy_h2d(sm_stream *s, void *dst, const void *src, size_t n); // 非同步（src 要是 pinned 才真的非同步）
bool sm_memcpy_d2h(sm_stream *s, void *dst, const void *src, size_t n);
bool sm_memcpy_d2d(sm_stream *s, void *dst, const void *src, size_t n);
bool sm_memset_d(sm_stream *s, void *dst, int v, size_t n);

// ---- event（timing = true 時可量時間）
sm_event *sm_event_new(bool timing);
void sm_event_free(sm_event *e);
bool sm_event_record(sm_event *e, sm_stream *s);
bool sm_event_sync(sm_event *e);
bool sm_event_done(sm_event *e); // 不等
bool sm_stream_wait(sm_stream *s, sm_event *e); // s 之後的工作等 e
double sm_event_ms(sm_event *a, sm_event *b);   // a → b 的 GPU 時間（ms；失敗 < 0）

// ---- CUDA Graph：在 s 上 capture，結束時 instantiate（或用 cudaGraphExecUpdate 更新既有的 exec）
bool sm_graph_begin(sm_stream *s);
// *g 是 NULL：建一個新的；不是 NULL：先試 cudaGraphExecUpdate，拓樸不同才重新 instantiate。成功回傳 true
bool sm_graph_end(sm_stream *s, sm_graph **g);
bool sm_graph_launch(sm_graph *g, sm_stream *s);
void sm_graph_free(sm_graph *g);
int sm_graph_nodes(const sm_graph *g);

// ---- kernel（sm_kernel_get 在 gpu_api.h）
const char *sm_kernel_name(const sm_kernel *k);
// args：每個參數的位址（同 cudaLaunchKernel）。pdl = true：加 programmatic stream serialization（PDL）
bool sm_kernel_launch(sm_stream *s, const sm_kernel *k, const unsigned grid[3], const unsigned block[3], size_t smem, void **args, bool pdl);

#ifdef __cplusplus
}
#endif
