// 思考的迴圈：偵測與切點（think_loop.h）
#include "think_loop.h"
#include <stdlib.h>
#include <string.h>

enum { REP = 3, CUT_REP = 2, CUT_W = 256, NL_BACK = 80, LINE_MAX_TOK = 64 };

static uint64_t mix(uint64_t h, int32_t t) {
    h = (h ^ ((uint32_t)t + 1u)) * 1099511628211ull;
    return h ^ h >> 29;
}
static const uint64_t H0 = 1469598103934665603ull;

static int slot_of(const uint64_t *key, int cap, uint64_t h) {
    int a = (int)(h & (uint64_t)(cap - 1));
    while (key[a] && key[a] != h) a = (a + 1) & (cap - 1);
    return a;
}
static bool grow(sm_loop *l) {
    const int cap = l->cap ? l->cap * 2 : 4096;
    uint64_t *key = calloc((size_t)cap, sizeof *key);
    uint8_t *cnt = calloc((size_t)cap, 1);
    if (!key || !cnt) { free(key); free(cnt); return false; }
    for (int i = 0; i < l->cap; i++)
        if (l->key[i]) {
            const int a = slot_of(key, cap, l->key[i]);
            key[a] = l->key[i];
            cnt[a] = l->cnt[i];
        }
    free(l->key);
    free(l->cnt);
    l->key = key;
    l->cnt = cnt;
    l->cap = cap;
    return true;
}

bool sm_loop_push(sm_loop *l, int32_t t, int pct) {
    if (l->off) return false;
    if (l->used * 2 >= l->cap && !grow(l)) { sm_loop_free(l); l->off = true; return false; }
    const int i = l->n++;
    l->last[i % SM_LOOP_G] = t;
    bool rep = false;
    if (i >= SM_LOOP_G - 1) {
        uint64_t h = H0;
        for (int k = 1; k <= SM_LOOP_G; k++) h = mix(h, l->last[(i + k) % SM_LOOP_G]); // 最舊的在前
        if (!h) h = 1;
        const int a = slot_of(l->key, l->cap, h);
        if (!l->key[a]) { l->key[a] = h; l->used++; }
        rep = l->cnt[a] >= REP;
        if (l->cnt[a] < 255) l->cnt[a]++;
    }
    uint8_t *w = &l->hit[i % SM_LOOP_W];
    l->sum += rep - *w; // 還沒滿一圈時 *w 是 0
    *w = rep;
    return l->n >= SM_LOOP_W && l->sum * 100 >= pct * SM_LOOP_W;
}
void sm_loop_free(sm_loop *l) {
    free(l->key);
    free(l->cnt);
    *l = (sm_loop){0};
}

// 觸發點 f 之前最早的位置 p：從 p 開始的 n-gram 在 [0, f) 裡出現 ≥ CUT_REP 次，而且之後 CUT_W 個 token 裡這種位置 ≥ 一半。−1 = 不是迴圈
static int cut_at(const int32_t *ids, int n) {
    sm_loop l = {0};
    int f = 0, p = -1;
    for (int i = 0; i < n && !f; i++) if (sm_loop_push(&l, ids[i], SM_LOOP_HIST)) f = i + 1;
    int *sum = f ? malloc(sizeof(int) * (size_t)(f + 1)) : NULL; // sum[i] = [0, i) 裡有幾個重複的位置
    if (sum) {
        sum[0] = 0;
        for (int i = 0; i < f; i++) {
            bool m = false;
            if (i + SM_LOOP_G <= f) { // l 剛好收了 [0, f) 的每個 n-gram
                uint64_t h = H0;
                for (int k = 0; k < SM_LOOP_G; k++) h = mix(h, ids[i + k]);
                m = l.cnt[slot_of(l.key, l.cap, h ? h : 1)] >= CUT_REP;
            }
            sum[i + 1] = sum[i] + m;
        }
        for (int i = 0; i < f && p < 0; i++) {
            const int w = f - i < CUT_W ? f - i : CUT_W;
            if (sum[i + 1] > sum[i] && (sum[i + w] - sum[i]) * 2 >= w) p = i;
        }
        free(sum);
    }
    sm_loop_free(&l);
    return p;
}

static bool space(char c) { return c == ' ' || c == '\n' || c == '\r' || c == '\t'; }
static size_t char_start(const char *s, size_t a) { // 不切在 UTF-8 字元中間
    while (a > 0 && ((unsigned char)s[a] & 0xC0) == 0x80) a--;
    return a;
}

size_t sm_loop_keep(const char *s, size_t len, const int32_t *ids, const int *end, int n) {
    const int p = n >= SM_LOOP_W ? cut_at(ids, n) : -1;
    if (p < 0) return len;
    size_t a = p ? (size_t)end[p - 1] : 0;
    const size_t lo = p > NL_BACK ? (size_t)end[p - NL_BACK - 1] : 0;
    size_t k = (size_t)end[p]; // 第 p 個 token 可能是迴圈前那一行的結尾（".\n\n"，迴圈裡也有）：從它後面往回找換行
    while (k > lo && s[k - 1] != '\n') k--;
    if (k > lo) a = k;
    else a = lo ? char_start(s, a) : 0; // 附近沒有換行：就切在 p；p 在第一行裡：下面留完整的第一行，不留半句
    while (a > 0 && space(s[a - 1])) a--;
    if (a) return a;
    // 第一行就在迴圈裡：留第一行（太長時留前 LINE_MAX_TOK 個 token）
    size_t b = 0;
    while (b < len && space(s[b])) b++;
    int i = 0;
    while (i < n && (size_t)end[i] <= b) i++;
    const size_t hi = i + LINE_MAX_TOK < n ? (size_t)end[i + LINE_MAX_TOK - 1] : len;
    for (a = b; a < hi && s[a] != '\n'; a++) {}
    a = a < len ? char_start(s, a) : a;
    while (a > b && space(s[a - 1])) a--;
    return a;
}
