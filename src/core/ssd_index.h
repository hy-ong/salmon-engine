// SSD 前綴快取的索引與指紋（兩個後端共用，純 CPU）：檔名 <token 雜湊>_<指紋>_<長度>.<副檔名>、找最長的檔、超過上限時的淘汰、有限值檢查。
// 檔案內容的格式與讀寫在各後端（src/cuda/engine_cuda.c 的 .qwc、src/metal/eng_cache.c 的 .smc）。
// 雜湊與檔名改了，已經寫在 SSD 的檔就讀不到（tests/ssd_index_unit.c 比對固定值）
#pragma once
#include "eng_const.h"
#include "eng_util.h"
#include "engine.h"
#include "gguf.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

static inline uint64_t tok_hash1(uint64_t h, int32_t t) { return (h ^ (uint32_t)t) * 1099511628211ull; } // 接一個 token
static inline uint64_t tok_hash(const int32_t *t, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) h = tok_hash1(h, t[i]);
    return h;
}
static inline double dc_lim(double def_gb) { return env_f("SALMON_CACHE_GB", def_gb) * 1e9; } // SSD 快取目錄的上限（位元組）；預設值各後端自己給
static inline double evict_min(void) { return env_f("SALMON_EVICT_PERSIST_MIN", 4096); } // slot 釋放時至少這麼長的狀態才寫 SSD

// 累計（SM_DC_*）：serve 的 /status 從別的執行緒讀，所以用 __atomic
static inline void sm_dc_add(long long *dcs, int k, long long v) { __atomic_fetch_add(&dcs[k], v, __ATOMIC_RELAXED); }
static inline void sm_dc_read(const long long *dcs, long long out[SM_DC_NSTAT]) { // dcs 是 NULL：全部 0
    for (int k = 0; k < SM_DC_NSTAT; k++) out[k] = dcs ? __atomic_load_n(&dcs[k], __ATOMIC_RELAXED) : 0;
}

// 有限值檢查：每個值的指數不是全 1。finite16 的 m：FP16 0x7c00、BF16 0x7f80。n 是位元組
static inline bool finite16(const void *p, size_t n, uint32_t m) {
    const uint16_t *w = p;
    uint32_t bad = 0;
    for (size_t i = 0; i < n / 2; i++) bad |= (w[i] & m) == m;
    return !bad;
}
static inline bool finite32(const void *p, size_t n) {
    const uint32_t *w = p;
    uint32_t bad = 0;
    for (size_t i = 0; i < n / 4; i++) bad |= (w[i] & 0x7f800000u) == 0x7f800000u;
    return !bad;
}

// 下面的 ext 是含點的副檔名（".qwc"、".smc"）
void sm_dc_path(const char *dir, uint64_t h, uint32_t fp, int len, const char *ext, char *p, size_t n);
// 前綴雜湊的比對：c[0 … n)（長度 len 的前綴、雜湊 h；id 給呼叫端用）裡，t 的前 len 個 token 雜湊相同的最長的（同長取 id 小的），沒有就是 NULL。
// 依長度排序後掃一次 t，不逐筆從頭算雜湊。c 會被重排；len 都要 ≤ t 的長度
typedef struct { uint64_t h; int len, id; } sm_pfx;
const sm_pfx *sm_pfx_longest(const int32_t *t, sm_pfx *c, int n);
// 最長的檔（指紋與雜湊相同、min_len < len ≤ np − 1、SM_CK 的倍數）：回傳長度，路徑寫到 bp（可為 NULL）；0 = 沒有，−1 = 開不了目錄
int sm_dc_find(const char *dir, const char *ext, uint32_t fp, const int32_t *prompt, int np, int min_len, char *bp, size_t nbp);
// 目錄裡的檔合計超過 lim 時刪掉最舊的一個（atime：依最後讀取時間，否則依修改時間）。
// true = 刪了，路徑寫到 op、大小寫到 *osz，呼叫端再叫一次；false = 沒超過，或刪不掉
bool sm_dc_trim1(const char *dir, const char *ext, bool atime, double lim, char *op, size_t nop, double *osz);

// GGUF 模型的身分「gguf=<主檔大小>-<檔頭雜湊>」寫到 out：檔頭 = metadata 與 tensor 表 [0, data0) 的 FNV-1a 64。
// 回傳 0 = 好了、1 = 開不了檔、2 = 讀檔頭失敗
int sm_dc_gguf_id(const sm_gguf *g, char *out, size_t n);
// 指紋：s 是各後端自己的字串（後端與 prefill 的算法、模型身分）的雜湊。字串改了，舊的檔就不讀
uint32_t sm_dc_fp(const char *s);
