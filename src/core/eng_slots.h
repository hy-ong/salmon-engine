// slot（一個對話的狀態）與快照的 host 端 metadata：兩個後端的 slot、sm_engine 都把這裡的欄位嵌在自己的結構裡（不是指標，讀欄位沒有多一層）。
// buffer、KV、裝置端的位址留在後端自己的結構；kernel 不讀這裡的任何東西
#pragma once
#include "engine.h"
#include <stdbool.h>
#include <stdint.h>

enum {
    SM_META_SNAPS = 8, // 一個 slot 最多幾份快照
    SM_META_CK = 64,   // 跨請求的快照只在這個的倍數
};

typedef struct sm_snap_meta {
    int pos;                // 狀態對應的位置（處理完 pos 個 token）
    int tag;                // 存的時候 slot 的請求 id（−1 = 無）
    bool exact;             // 狀態全由 prefill 從 0 算出（可以跨請求用）
    bool pin;               // persist / snapat 的位置（淘汰時最後才丟）
    unsigned long long age;
} sm_snap_meta;

// 欄位用巨集寫一份：同一組欄位既是 sm_slot_meta（共用函式收它的指標），又能直接用 S->pos 讀寫（SM_SLOT_META）
#define SM_SLOT_META_FIELDS                                                                             \
    int id;                                                                                             \
    bool live;               /* 狀態已配置 */                                                           \
    bool bad;                /* NaN / inf：狀態作廢 */                                                  \
    int pos;                 /* 已處理的 token 數（= KV 長度） */                                       \
    int kvlen;               /* 前綴快取用：token 歷史的前 kvlen 個已確定（prompt + 確定餵進去的生成） */ \
    int exact;               /* 狀態到這個位置為止全由 prefill 從 0 算出（−1 = 不是） */                \
    int tag;                 /* 請求 id（−1 = 無） */                                                   \
    int nsnap;                                                                                          \
    unsigned long long used; /* 最近一次開始 prompt 的順序 */                                           \
    double last;             /* 最近一次用到（秒） */                                                   \
    sm_snap_meta snaps[SM_META_SNAPS]; /* 第 i 份的 buffer 在後端結構的同一格 */
typedef struct sm_slot_meta { SM_SLOT_META_FIELDS } sm_slot_meta;
#define SM_SLOT_META union { sm_slot_meta meta; struct { SM_SLOT_META_FIELDS }; }

// 丟掉第 i 份的 metadata，後面的往前移（buffer 由後端照同樣的順序搬）
void sm_snap_rm(sm_slot_meta *S, int i);
