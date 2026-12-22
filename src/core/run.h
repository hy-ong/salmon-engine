// build/run 與後端各自的 vision 引擎測試共用
#pragma once
#include "engine.h"

// 一列 logits 的雜湊（逐位元比對用）
static inline uint64_t par_hash(const float *l) { uint64_t h = 1469598103934665603ull; const uint32_t *u = (const uint32_t *)l; for (int i = 0; i < 248320; i++) h = (h ^ u[i]) * 1099511628211ull; return h; }

// SALMON_VIS 模式：vision（圖片輸入）的引擎測試。直接用後端的裝置記憶體與 kernel，所以由後端實作（CUDA：src/cuda/run_vis.c）；
// 只連進 build/run。N = 每個案例生成幾個 token；回傳程式的結束碼
int run_vis_main(sm_engine *e, int N);
