// qwenark: spec_suffix.c（qwental v1.8.0 generate_ex 的後綴猜測與取捨）的單元測試；純 CPU。
// 編譯：cc -std=c23 -O2 -Wall -Wextra -D_GNU_SOURCE -Isrc tests/spec_suffix_unit.c src/core/spec_suffix.c -o build/spec_suffix_unit && build/spec_suffix_unit
#include "spec_suffix.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

static const sm_suf_cfg C = {.on = true, .m = 8, .lng = 20, .skip_on = true};

static void test_env(void) {
    const char *vars[] = {"SALMON_SUFFIX", "SALMON_SUF_M", "SALMON_SUF_LONG", "SALMON_DF_NOSKIP"};
    for (int i = 0; i < 4; i++) unsetenv(vars[i]);
    sm_suf_cfg c;
    sm_suf_cfg_env(&c);
    CHECK(c.on && c.m == 8 && c.lng == 20 && c.skip_on);
    setenv("SALMON_SUFFIX", "0", 1);
    setenv("SALMON_DF_NOSKIP", "1", 1);
    sm_suf_cfg_env(&c);
    CHECK(!c.on && !c.skip_on);
    for (int i = 0; i < 4; i++) unsetenv(vars[i]);
}

// 照抄：前文 100…129，接著 1 2，再從頭抄 100…119（匹配 20 個）
static void test_copy(void) {
    int32_t seq[64];
    int ns = 0;
    for (int i = 0; i < 30; i++) seq[ns++] = 100 + i;
    seq[ns++] = 1;
    seq[ns++] = 2;
    for (int i = 0; i < 20; i++) seq[ns++] = 100 + i;
    sm_suf s;
    sm_suf_find(&C, seq, ns, &s);
    CHECK(s.best_i == 19 && s.best_m == 20 && s.ks == 7 && s.copy);
    for (int i = 0; i < 7; i++) CHECK(s.sf[i] == 120 + i);

    int32_t dr[SM_SPEC_VBMAX];
    for (int i = 0; i < 7; i++) dr[i] = 120 + i; // DFlash2 給滿且一致：用後綴，照抄中不猜下一塊
    int nd = 7;
    CHECK(sm_suf_use(&C, &s, dr, &nd) && nd == 7);
    CHECK(sm_suf_df_skip(&C, &s, true, true) && !sm_suf_df_skip(&C, &s, true, false));
    dr[3] = 999; // DFlash2 給滿但不同（要改的地方）：用 DFlash2
    nd = 7;
    CHECK(!sm_suf_use(&C, &s, dr, &nd) && nd == 7 && dr[3] == 999);
    CHECK(!sm_suf_df_skip(&C, &s, false, true));
    nd = 3; // DFlash2 沒給滿：照抄
    dr[0] = 5;
    CHECK(sm_suf_use(&C, &s, dr, &nd) && nd == 7 && dr[0] == 120);
    nd = 0; // 上一輪省掉了猜測（這輪沒有 DFlash2 的路徑）
    CHECK(sm_suf_use(&C, &s, dr, &nd) && nd == 7);
    sm_suf_cfg c2 = C;
    c2.lng = 21; // 匹配不夠長就不是照抄
    sm_suf_find(&c2, seq, ns, &s);
    CHECK(s.ks == 7 && !s.copy);
}

// 短匹配（3 個）：後綴比 DFlash2 多時，DFlash2 沒把握（< 2 個）或第一個 token 一致才用
static void test_short(void) {
    const int32_t seq[] = {10, 11, 12, 13, 14, 15, 50, 51, 10, 11, 12};
    sm_suf s;
    sm_suf_find(&C, seq, 11, &s);
    CHECK(s.best_i == 2 && s.best_m == 3 && s.ks == 7 && !s.copy);
    int32_t dr[SM_SPEC_VBMAX] = {99};
    int nd = 1;
    CHECK(sm_suf_use(&C, &s, dr, &nd) && nd == 7 && dr[0] == 13 && dr[6] == 11);
    int32_t d2[SM_SPEC_VBMAX] = {13, 0, 0};
    nd = 3;
    CHECK(sm_suf_use(&C, &s, d2, &nd) && nd == 7);
    int32_t d3[SM_SPEC_VBMAX] = {77, 0, 0};
    nd = 3;
    CHECK(!sm_suf_use(&C, &s, d3, &nd) && nd == 3 && d3[0] == 77);
    sm_suf_cfg c2 = C;
    c2.m = 3; // 匹配 ≥ SALMON_SUF_M：後綴比 DFlash2 多就用
    nd = 3;
    CHECK(sm_suf_use(&c2, &s, d3, &nd) && nd == 7);
    int32_t d4[SM_SPEC_VBMAX] = {13, 14, 15, 50, 51, 10, 11};
    nd = 7; // 後綴沒有比較多
    CHECK(!sm_suf_use(&C, &s, d4, &nd) && nd == 7);
}

// 匹配在序列尾端：後綴只給得出 ks < 7 個；不到 2 個不用
static void test_tail(void) {
    const int32_t a[] = {7, 8, 9, 40, 7, 8, 9};
    sm_suf s;
    sm_suf_find(&C, a, 7, &s);
    CHECK(s.best_i == 2 && s.ks == 4 && s.sf[0] == 40 && s.sf[3] == 9);
    const int32_t b[] = {5, 5, 5, 5};
    sm_suf_find(&C, b, 4, &s);
    CHECK(s.best_i == 2 && s.ks == 1);
    int32_t dr[SM_SPEC_VBMAX] = {5};
    int nd = 1;
    CHECK(!sm_suf_use(&C, &s, dr, &nd) && nd == 1);
}

// 最近的匹配優先：X = 20…29 出現三次，第一次後面接 60、第二次接 70
static void test_recent(void) {
    int32_t seq[40];
    int ns = 0;
    for (int r = 0; r < 3; r++) {
        for (int i = 0; i < 10; i++) seq[ns++] = 20 + i;
        if (r < 2) seq[ns++] = r ? 70 : 60;
    }
    sm_suf s;
    sm_suf_find(&C, seq, ns, &s);
    CHECK(s.best_i == 20 && s.best_m == 10 && s.sf[0] == 70);
}

// 沒有匹配、ns < 4、SALMON_SUFFIX=0：沒有後綴
static void test_none(void) {
    const int32_t a[] = {1, 2, 3, 4, 5, 6, 7, 8};
    sm_suf s;
    sm_suf_find(&C, a, 8, &s);
    CHECK(s.best_i == -1 && s.ks == 0 && !s.copy);
    const int32_t b[] = {5, 5, 5};
    sm_suf_find(&C, b, 3, &s);
    CHECK(s.ks == 0);
    const int32_t c[] = {7, 8, 9, 40, 7, 8, 9};
    sm_suf_cfg off = C;
    off.on = false;
    sm_suf_find(&off, c, 7, &s);
    CHECK(s.ks == 0 && !s.copy);
}

int main(void) {
    test_env();
    test_copy();
    test_short();
    test_tail();
    test_recent();
    test_none();
    if (fails) { fprintf(stderr, "spec_suffix_unit：%d 項失敗\n", fails); return 1; }
    printf("spec_suffix_unit OK\n");
    return 0;
}
