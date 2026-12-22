// 後端無關層（serve.c、run.c）用到的 GPU 介面。每個後端的 gpu.h 引入這個檔，再加上自己的 buffer / kernel 介面；
// src/core 只能引入這個檔，不引入後端的 gpu.h。實作：src/cuda/gpu_cuda.cu、src/metal/gpu_metal.m（連結時選）
#pragma once
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct qw_gpu qw_gpu;

// autorelease pool（Metal）：長壽執行緒（serve.c 的 par_loop）每輪 push / pop 一次，否則 command buffer、encoder 永遠不會釋放，
// 綁過它們的 MTLBuffer 被 qw_buf_free 之後記憶體也還不回系統（1.7.0 實測 footprint 每分鐘 +10–15 GB 直到被 SIGKILL）。CUDA：不做事
void *qw_pool_push(void);
void qw_pool_pop(void *pool);

// 閒置時讓 GPU 配置留著（Metal，見 src/metal/gpu.h）；開了回傳 1。CUDA 不會在閒置時放掉 GPU：回傳 0
int qw_gpu_keepalive_start(qw_gpu *g);

// Profiling：每個 dispatch 的 kernel 名稱與 GPU 時間（µs）。CUDA 沒有：count 一律 0
void qw_profile_enable(qw_gpu *g, bool on);
int qw_profile_count(const qw_gpu *g);
const char *qw_profile_get(const qw_gpu *g, int i, double *us);

#ifdef __cplusplus
}
#endif
