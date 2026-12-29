// 思考的迴圈（純 CPU，兩個後端共用）：生成時偵測、提早收尾；歷史裡的只留迴圈之前的部分。
// 規則：最近 SM_LOOP_W 個思考 token 中，≥ pct% 的位置，結尾在那裡的 SM_LOOP_G 個 token 在這段思考裡先前已出現 ≥ 3 次。
// 長清單、重複貼幾次的程式碼、表格不會到這個比例；一直有新內容的長思考也不會
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    SM_LOOP_G = 12,
    SM_LOOP_W = 1024,
    SM_LOOP_LIVE = 80, // 生成時
    SM_LOOP_HIST = 78, // 歷史：停在觸發點的文字重新編碼後 token 會差一點，要比生成時低一些才認得出（線上最低 79.98%）；再低會剪到自然結束的思考（線上最高 77.7%）
};

typedef struct {
    int n;                    // 收了幾個 token
    int sum;                  // hit 裡有幾個 1
    int32_t last[SM_LOOP_G];  // 最近的 token（環狀）
    uint8_t hit[SM_LOOP_W];   // 最近 SM_LOOP_W 個位置是不是重複（環狀）
    uint64_t *key;            // n-gram 的雜湊 → 出現次數（到 255 為止），開放定址，cap 是 2 的次方
    uint8_t *cnt;
    int cap, used;
    bool off;                 // 記憶體不夠：不再偵測
} sm_loop;                    // 全 0 就能用；用完 sm_loop_free

bool sm_loop_push(sm_loop *l, int32_t t, int pct); // 加一個思考 token；true = 到這裡是迴圈
void sm_loop_free(sm_loop *l);

// 歷史的一段思考 s[0, len)，token 是 ids[n]，end[i] = 第 i 個 token 結束的位元組位置（升冪，end[n − 1] = len）。
// 回傳留下前面幾個位元組：len = 不是迴圈，一個字都不動。只由這段內容決定（每一輪都一樣，前綴快取才接得上）。
// 切點 = 觸發之前最早開始重複的地方，對齊到前一個換行；第一行就開始重複時留第一行（不留空的思考：模型會照抄而不再思考）
size_t sm_loop_keep(const char *s, size_t len, const int32_t *ids, const int *end, int n);
