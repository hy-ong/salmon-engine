// 兩個後端的引擎層（src/cuda、src/metal）與 serve.c 共用的小工具。全部 static inline：不多一層函式呼叫。
#pragma once
#include "engine.h"
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>

// 兩段 token 的共同前綴長度
static inline int lcp(const int32_t *a, int na, const int32_t *b, int nb) {
    const int n = na < nb ? na : nb;
    int i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
}
// token 序列的 FNV-1a 64（一次一個 token；SSD 快取的檔名）
static inline uint64_t tok_hash(const int32_t *t, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) h = (h ^ (uint32_t)t[i]) * 1099511628211ull;
    return h;
}
static inline bool is_stop(const sm_gen *g, int32_t t) {
    for (int i = 0; i < g->nstop; i++) if (g->stop[i] == t) return true;
    return false;
}
// 結果與「從 0 掃起、比目前最大的大才換」逐位元相同：同值取編號小的；NaN 不會被選（lg[0] 是 NaN 時是 0）。
// 一個一個比的版本每個元素都等上一次比較的結果（248320 個約 0.7 ms）；這裡先 16 路分開求最大值，
// 再以 16 個一塊找第一個等於最大值的位置，兩趟都能向量化
_Static_assert(SM_VOCAB % 16 == 0, "argmax_cpu 以 16 個一塊掃");
static inline int32_t argmax_cpu(const float *lg) {
    if (!(lg[0] == lg[0])) return 0;
    float m[16];
    for (int q = 0; q < 16; q++) m[q] = lg[0];
    for (int v = 0; v < SM_VOCAB; v += 16)
        for (int q = 0; q < 16; q++) m[q] = lg[v + q] > m[q] ? lg[v + q] : m[q];
    float mx = m[0];
    for (int q = 1; q < 16; q++) mx = m[q] > mx ? m[q] : mx;
    int v = 0;
    for (; v < SM_VOCAB; v += 16) {
        int hit = 0;
        for (int q = 0; q < 16; q++) hit |= lg[v + q] == mx;
        if (hit) break;
    }
    while (lg[v] != mx) v++;
    return v;
}

// 環境變數（沒設或空字串：d）
static inline double env_f(const char *k, double d) { const char *v = getenv(k); return v && *v ? atof(v) : d; }
// slot 數：SALMON_SLOTS（預設 3），1 … SM_PAR_MAX
static inline int env_slots(void) {
    const char *v = getenv("SALMON_SLOTS");
    const int n = v ? atoi(v) : 3;
    return n < 1 ? 1 : n > SM_PAR_MAX ? SM_PAR_MAX : n;
}
// SSD 快取的目錄（NULL / "" = 不用）：記到 dst，沒有就建
static inline void cache_dir_set(char *dst, size_t cap, const char *dir) {
    snprintf(dst, cap, "%s", dir ? dir : "");
    if (dst[0]) mkdir(dst, 0755);
}
