// 後端無關層（serve.c、run.c）用到的 GPU 介面。每個後端的 gpu.h 引入這個檔，再加上自己的 buffer / kernel 介面；
// src/core 只能引入這個檔，不引入後端的 gpu.h。實作：src/cuda/gpu_cuda.cu、src/metal/gpu_metal.m（連結時選）
#pragma once
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct sm_gpu sm_gpu;
typedef struct sm_kernel sm_kernel;

double sm_now(void); // 單調時鐘（秒；plat.c）

sm_gpu *sm_gpu_open(void); // 失敗回傳 NULL（CUDA：sm_gpu_error 說原因）
void sm_gpu_close(sm_gpu *g);
const char *sm_gpu_name(const sm_gpu *g);
sm_kernel *sm_kernel_get(sm_gpu *g, const char *name); // 依名稱取得 kernel，找不到回傳 NULL（Metal：第一次會建立 pipeline；CUDA：編進執行檔的表）

// autorelease pool（Metal）：長壽執行緒（serve.c 的 par_loop）每輪 push / pop 一次，否則 command buffer、encoder 永遠不會釋放，
// 綁過它們的 MTLBuffer 被 sm_buf_free 之後記憶體也還不回系統（1.7.0 實測 footprint 每分鐘 +10–15 GB 直到被 SIGKILL）。CUDA：不做事
void *sm_pool_push(void);
void sm_pool_pop(void *pool);

// 閒置時讓 GPU 配置留著（Metal，見 src/metal/gpu.h）；開了回傳 1。CUDA 不會在閒置時放掉 GPU：回傳 0
int sm_gpu_keepalive_start(sm_gpu *g);

// Profiling：每個 dispatch 的 kernel 名稱與 GPU 時間（µs）。CUDA 沒有：count 一律 0
void sm_profile_enable(sm_gpu *g, bool on);
int sm_profile_count(const sm_gpu *g);
const char *sm_profile_get(const sm_gpu *g, int i, double *us);

#ifdef __cplusplus
}
#endif
