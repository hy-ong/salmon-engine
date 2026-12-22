// qwenark: spec_policy.c（qwental v1.8.0 的 DFlash2 視窗策略）的單元測試；純 CPU。
// 期望值由 qwental 原碼（main:src/engine.c 的 sw_*）跑同樣的輸入得到。
// 編譯：cc -std=c23 -O2 -Wall -Wextra -D_GNU_SOURCE -Isrc tests/spec_policy_unit.c src/core/spec_policy.c -o build/spec_policy_unit && build/spec_policy_unit
#include "spec_policy.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int fails;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

static const float hi[7] = {0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
static const float mix[7] = {0.99f, 0.5f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
static const float lo0[7] = {0.5f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f, 0.8f};

static void test_env(void) {
    const char *vars[] = {"SALMON_SPEC_POLICY", "SALMON_SW_LMAX", "SALMON_DF_CONF", "SALMON_SPEC_K"};
    for (int i = 0; i < 4; i++) unsetenv(vars[i]);
    sm_spec_cfg c;
    sm_spec_cfg_env(&c);
    CHECK(c.policy == SM_SPEC_AUTO && c.lmax == 2.2 && c.dconf == 0.8f && c.kmax == 6 && !c.k_set);
    setenv("SALMON_SPEC_POLICY", "cost", 1);
    setenv("SALMON_SPEC_K", "12", 1);
    sm_spec_cfg_env(&c);
    CHECK(c.policy == SM_SPEC_COST && c.kmax == 8 && c.k_set);
    setenv("SALMON_SPEC_POLICY", "conf", 1);
    setenv("SALMON_SPEC_K", "1", 1);
    sm_spec_cfg_env(&c);
    CHECK(c.policy == SM_SPEC_CONF && c.kmax == 2);
    setenv("SALMON_SPEC_POLICY", "", 1);
    sm_spec_cfg_env(&c);
    CHECK(c.policy == SM_SPEC_AUTO);
    for (int i = 0; i < 4; i++) unsetenv(vars[i]);
}

static void test_on(void) {
    sm_spec_cfg c = {.policy = SM_SPEC_AUTO};
    CHECK(sm_sw_cost_on(&c, true, true) && !sm_sw_cost_on(&c, false, true) && !sm_sw_cost_on(&c, true, false));
    c.policy = SM_SPEC_COST;
    CHECK(sm_sw_cost_on(&c, false, false));
    c.policy = SM_SPEC_CONF;
    CHECK(!sm_sw_cost_on(&c, true, true));
}

static void test_conf(void) {
    sm_spec_cfg c = {.dconf = 0.8f, .kmax = 6};
    CHECK(sm_spec_df_max(&c, 8) == 7 && sm_spec_df_max(&c, 5) == 4);
    const float p[7] = {0.1f, 0.9f, 0.8f, 0.5f, 0.99f, 0.99f, 0.99f}; // prob[0] 不看；0.8 剛好收
    CHECK(sm_spec_conf_nd(&c, p, 8) == 3);
    CHECK(sm_spec_conf_nd(&c, hi, 8) == 7 && sm_spec_conf_nd(&c, hi, 5) == 4);
    c.k_set = true; // SALMON_SPEC_K=6：DFlash2 一輪最多 5 個
    CHECK(sm_spec_conf_nd(&c, hi, 8) == 5);
    CHECK(sm_sw_bin(0.29f) == 0 && sm_sw_bin(0.3f) == 1 && sm_sw_bin(0.8f) == 5 && sm_sw_bin(0.99f) == 8);
}

static void test_pick(void) {
    sm_sw_state s;
    sm_sw_init(&s, &sm_sw_cost_metal, 2.2);
    CHECK(sm_sw_pick(&s, lo0, 7, 7) == 7); // λ 先驗 3.0 > 2.2：照 conf
    for (int r = 0; r < 7; r++) sm_sw_note_round(&s, 1, 0, false, false); // λ 降到 2.16
    CHECK(sm_sw_pick(&s, hi, 7, 7) == 7);
    CHECK(sm_sw_pick(&s, mix, 7, 1) == 3); // 比 conf 長
    CHECK(sm_sw_pick(&s, lo0, 7, 7) == 1); // 比 conf 短
    CHECK(sm_sw_pick(&s, lo0, 4, 4) == 1);

    // 上一輪滿而且全中、conf 這輪也給滿：照用滿的
    sm_sw_init(&s, &sm_sw_cost_metal, 9);
    for (int r = 0; r < 7; r++) sm_sw_note_round(&s, 1, 0, false, false);
    sm_sw_note_round(&s, 7, 7, false, false);
    CHECK(s.full_prev);
    CHECK(sm_sw_pick(&s, lo0, 7, 7) == 7 && sm_sw_pick(&s, lo0, 7, 6) == 1);
    const double cu = s.cu;
    sm_sw_note_round(&s, 3, 1, true, true); // 驗證 4 個、省掉猜下一塊、開頭補猜
    CHECK(s.tk == 47 && fabs(s.cu - (cu + 1.274 + 0.016 - 0.080 + 0.126)) < 1e-12 && !s.full_prev);

    // 注入的成本表：每個寬度一樣貴 → 一律驗證最多
    const sm_sw_cost flat = {.c = {0, 0, 1, 1, 1, 1, 1, 1, 1}};
    sm_sw_init(&s, &flat, 9);
    CHECK(sm_sw_pick(&s, lo0, 7, 1) == 7);
}

static void test_note_df(void) {
    sm_sw_state s;
    sm_sw_init(&s, &sm_sw_cost_metal, 2.2);
    sm_sw_note_df(&s, mix, 3, 1); // 第 0 個中（格 8）、第 1 個沒中（格 2）、之後不算
    CHECK(s.n[8] == 9 && fabsf(s.a[8] - 8.84f) < 1e-5f && s.n[2] == 9 && fabsf(s.a[2] - 2.56f) < 1e-5f && s.n[0] == 8);
}

int main(void) {
    test_env();
    test_on();
    test_conf();
    test_pick();
    test_note_df();
    if (fails) { fprintf(stderr, "spec_policy_unit：%d 項失敗\n", fails); return 1; }
    printf("spec_policy_unit OK\n");
    return 0;
}
