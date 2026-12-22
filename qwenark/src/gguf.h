// qwenark: imported from qwental v1.8.0 (src/gguf.h, tag v1.8.0 = 7ca8eec). Changes for qwenark are marked "qwenark:".
// qwenark: GGUF 讀取。模型權重改讀 Strata 官方的 .strata（strata.h、model.c），舊的 GGUF profile（qw_gguf_attach）已移除；
// 這裡只剩：Strata 的 PLE n-gram 表（獨立的 strata-ple GGUF）、ggml 區塊大小與名稱、metadata 印出。
#pragma once
#include "model.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>

// ggml type → 每塊值數、每塊位元組；不認得回傳 false
bool qw_ggml_block(int type, int *qb, int *bb);
const char *qw_ggml_name(int type);

// qwenark: 開 Strata 的 PLE 表 GGUF（唯一 tensor per_layer_token_embd.weight [dim, rows]，metadata 的 *.ple.layer_multipliers /
// head_offsets / head_vocab_sizes）：填好 o 的位置、格式與雜湊常數，並 mmap（MADV_RANDOM）表的範圍給 CPU 抽查。不讀表的內容
bool qw_gguf_ple_open(const char *path, qw_ple_tab *o, char *err, size_t errlen);
void qw_gguf_ple_close(qw_ple_tab *o);

// qwenark: 印出一個 GGUF 檔的 metadata（字串與陣列截短）與 tensor 依格式的統計；tensors = true 時逐個列出
bool qw_gguf_dump(const char *path, FILE *out, bool tensors, char *err, size_t errlen);

// ---------------------------------------------------------------- qwenark: 通用 GGUF 讀取（v2 / v3，小端序）
// 讀完整個檔頭：所有 metadata（陣列全部讀進來，字串陣列也是）與 tensor 表；tensor 內容不讀。開檔時檢查：
//   magic、版本、key 與 tensor 名稱不重複、general.alignment 是 2 的冪（預設 32）、tensor 的維度 1–4 且 > 0、ggml type 認得、
//   ne[0] 是區塊值數的倍數、相對 offset 對齊 alignment、每個 tensor 在檔案範圍內、tensor 之間不重疊。
// GGUF 的值型別碼（metadata）
enum { QW_GV_U8, QW_GV_I8, QW_GV_U16, QW_GV_I16, QW_GV_U32, QW_GV_I32, QW_GV_F32, QW_GV_BOOL, QW_GV_STR, QW_GV_ARR, QW_GV_U64, QW_GV_I64, QW_GV_F64 };

typedef struct {
    char *key;
    uint32_t type;  // QW_GV_*
    uint32_t atype; // 陣列的元素型別（type = QW_GV_ARR）
    uint64_t n;     // 陣列長度
    int64_t i;      // 整數 / bool 純量（無號的 u64 超過 INT64_MAX 時看 u）
    uint64_t u;
    double f;       // F32 / F64 純量
    char *s;        // 字串純量
    void *arr;      // 數值陣列：元素原樣（小端序）；字串陣列：char *[n]
} qw_gkv;

typedef struct {
    char *name;
    uint32_t nd, type;  // 維度數、ggml type
    uint64_t ne[4];     // ggml 的 ne（ne[0] 是最內層 = 一列的值數）
    uint64_t off;       // 絕對檔案位置
    uint64_t bytes;
} qw_gtensor;

typedef struct qw_gguf {
    char *path;
    uint64_t fsize, data0; // data0：資料區的絕對起點
    uint32_t version, align;
    qw_gkv *kv;
    int nkv;
    qw_gtensor *t;         // 檔案中的順序
    int nt;
} qw_gguf;

qw_gguf *qw_gguf_open(const char *path, char *err, size_t errlen);
void qw_gguf_close(qw_gguf *g);
const qw_gkv *qw_gguf_get(const qw_gguf *g, const char *key);
const qw_gtensor *qw_gguf_find(const qw_gguf *g, const char *name);
// 純量：整數（含 bool）/ 浮點 / 字串；key 不存在或型別不符回傳 false / NULL
bool qw_gguf_int(const qw_gguf *g, const char *key, int64_t *v);
bool qw_gguf_flt(const qw_gguf *g, const char *key, double *v);
const char *qw_gguf_str(const qw_gguf *g, const char *key);
// 整數（含 bool）陣列讀進 dst（最多 cap 個）；回傳元素數，不存在或不是整數陣列回傳 −1，超過 cap 回傳 −2
int qw_gguf_ints(const qw_gguf *g, const char *key, int64_t *dst, int cap);
