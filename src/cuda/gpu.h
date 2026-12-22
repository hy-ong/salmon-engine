// qwenark GPU 介面：所有 CUDA 呼叫都藏在 gpu_cuda.cu 裡，其他部分只用這個 C API。
// （qwental 的 gpu.h 是 Metal 版；這裡保留 serve.c / run.c / tokcheck.c 用到的名字：qw_now、qw_pool_*、qw_gpu_keepalive_start、qw_profile_*）
//
// 依 docs/SPARK.md 的量測：
//   - 權重、KV、activation 一律放 cudaMalloc（262 GB/s）；hostreg / malloc / managed / mmap 只有 163 GB/s
//   - CPU 要碰的 buffer 用 cudaMallocHost（pinned，也是全速）
//   - GB10 的 GPU 與 CPU 共用 121 GB：OOM 可能讓整台當掉，所以這裡記帳，超過 QW_GPU_MAX_GB（預設 100）或
//     /proc/meminfo 的 MemAvailable − QW_GPU_HEADROOM_GB（預設 8）就拒絕配置
//   - 一步 decode 一個 CUDA Graph（+ PDL）；kernel 依名稱從編進執行檔的表裡找（不用 NVRTC）
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

double qw_now(void); // 單調時鐘（秒；plat.c）

typedef struct qw_gpu qw_gpu;
typedef struct qw_stream qw_stream;
typedef struct qw_event qw_event;
typedef struct qw_graph qw_graph;
typedef struct qw_kernel qw_kernel;

// 最近一次失敗的原因（每個執行緒各一份）
const char *qw_gpu_error(void);

// ---- 裝置
qw_gpu *qw_gpu_open(void); // 失敗回傳 NULL（qw_gpu_error 說原因）
void qw_gpu_close(qw_gpu *g);
const char *qw_gpu_name(const qw_gpu *g);
int qw_gpu_sm_count(const qw_gpu *g);
void qw_gpu_mem_info(size_t *free_b, size_t *total_b); // cudaMemGetInfo
size_t qw_gpu_allocated(const qw_gpu *g);              // 這個程序經由 qw_dbuf_new 配置的合計（bytes）
size_t qw_gpu_budget(const qw_gpu *g);                 // 配置上限（QW_GPU_MAX_GB）
bool qw_gpu_sync(qw_gpu *g);

// ---- 裝置記憶體（cudaMalloc）
typedef struct {
    void *dev;
    size_t size;
} qw_dbuf;
bool qw_dbuf_new(qw_gpu *g, size_t size, qw_dbuf *out); // 超過預算或 MemAvailable 不夠時失敗
void qw_dbuf_free(qw_gpu *g, qw_dbuf *b);

// ---- pinned host 記憶體（cudaMallocHost；page 對齊，可以直接當 O_DIRECT 的 buffer）
void *qw_host_alloc(qw_gpu *g, size_t size);
void qw_host_free(qw_gpu *g, void *p);

// ---- stream（non-blocking）
qw_stream *qw_stream_new(qw_gpu *g);
void qw_stream_free(qw_stream *s);
bool qw_stream_sync(qw_stream *s);
// 底層的 cudaStream_t（給 kq / kops / kdraft 這些直接收 cudaStream_t 的 kernel 庫；s 為 NULL 時回傳 NULL = legacy stream）
struct CUstream_st;
struct CUstream_st *qw_stream_native(qw_stream *s);
bool qw_memcpy_h2d(qw_stream *s, void *dst, const void *src, size_t n); // 非同步（src 要是 pinned 才真的非同步）
bool qw_memcpy_d2h(qw_stream *s, void *dst, const void *src, size_t n);
bool qw_memcpy_d2d(qw_stream *s, void *dst, const void *src, size_t n);
bool qw_memset_d(qw_stream *s, void *dst, int v, size_t n);

// ---- event（timing = true 時可量時間）
qw_event *qw_event_new(bool timing);
void qw_event_free(qw_event *e);
bool qw_event_record(qw_event *e, qw_stream *s);
bool qw_event_sync(qw_event *e);
bool qw_event_done(qw_event *e); // 不等
bool qw_stream_wait(qw_stream *s, qw_event *e); // s 之後的工作等 e
double qw_event_ms(qw_event *a, qw_event *b);   // a → b 的 GPU 時間（ms；失敗 < 0）

// ---- CUDA Graph：在 s 上 capture，結束時 instantiate（或用 cudaGraphExecUpdate 更新既有的 exec）
bool qw_graph_begin(qw_stream *s);
// *g 是 NULL：建一個新的；不是 NULL：先試 cudaGraphExecUpdate，拓樸不同才重新 instantiate。成功回傳 true
bool qw_graph_end(qw_stream *s, qw_graph **g);
bool qw_graph_launch(qw_graph *g, qw_stream *s);
void qw_graph_free(qw_graph *g);
int qw_graph_nodes(const qw_graph *g);

// ---- kernel：依名稱找編進執行檔的 kernel（gpu_cuda.cu 的表）
qw_kernel *qw_kernel_get(qw_gpu *g, const char *name); // 找不到回傳 NULL
const char *qw_kernel_name(const qw_kernel *k);
// args：每個參數的位址（同 cudaLaunchKernel）。pdl = true：加 programmatic stream serialization（PDL）
bool qw_kernel_launch(qw_stream *s, const qw_kernel *k, const unsigned grid[3], const unsigned block[3], size_t smem, void **args, bool pdl);

// ---- 與 qwental 相容的名字（serve.c / run.c 用）
static inline void *qw_pool_push(void) { return NULL; } // autorelease pool：Linux 沒有，no-op
static inline void qw_pool_pop(void *pool) { (void)pool; }
static inline int qw_gpu_keepalive_start(qw_gpu *g) { (void)g; return 0; } // CUDA 不會在閒置時放掉 GPU：不需要 keep-alive
// profiling（M0 沒有：count 一律 0）
void qw_profile_enable(qw_gpu *g, bool on);
int qw_profile_count(const qw_gpu *g);
const char *qw_profile_get(const qw_gpu *g, int i, double *us);

#ifdef __cplusplus
}
#endif
