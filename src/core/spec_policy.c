// qwenark: imported from qwental v1.8.0 (src/engine.c 的 spec_kmax、sw_policy、sw_cost_on、sw_*，tag v1.8.0 = 7ca8eec). Changes for qwenark are marked "qwenark:".
// DFlash2 視窗策略；規則見 spec_policy.h
#include "spec_policy.h"
#include <stdlib.h>
#include <string.h>

// qwental 的 sw_c、SW_OVH、SW_SKIP、SW_LAZY（相對成本單位，w = 2 一輪 ≈ 15.9 ms）
const sm_sw_cost sm_sw_cost_metal = {
    .c = {0, 0, 1.000, 1.142, 1.274, 1.489, 1.659, 1.804, 2.013}, // w = 2…8
    .ovh = 0.016,
    .skip = 0.080,
    .lazy = 0.126,
};

// qwenark: GB10（DGX Spark）實測，SC117 IQ3_S、context 約 300。一輪 = 驗證 w 個（含 tap；run 的 SALMON_VB_BENCH，sm_engine_vb_bench）
// + drafter 的上下文、接受判定、猜下一塊（refcmp spec 的 SALMON_SPEC_DUMP 整輪 GPU ms 減驗證，約 5.25 + 0.4·(w − 2) ms）。
// skip / lazy：猜一塊 2.63 ms（kd_test --bench）、補猜另加一次送出與同步；ovh：輪與輪之間的 CPU 間隔（生成牆鐘 − 各輪 GPU，約 0.3 ms）。
// 預設（驗證的 dense kq 與 attention 都是 w 列一起算）：驗證 2…8 個 31.8、38.7、40.3、46.0、50.7、55.6、60.7 ms（decode 27.5 ms；
// context 292，SALMON_VB_BENCH=20 三次取中位數），w = 2 一輪 ≈ 37.0 ms
const sm_sw_cost sm_sw_cost_gb10 = {
    .c = {0, 0, 1.000, 1.196, 1.251, 1.416, 1.553, 1.698, 1.845},
    .ovh = 0.008,
    .skip = 0.071,
    .lazy = 0.076,
};

static const float sw_edge[8] = {0.3f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 0.95f, 0.99f};
static const float sw_q0[9] = {0.18f, 0.29f, 0.32f, 0.58f, 0.58f, 0.65f, 0.73f, 0.885f, 0.98f};
enum { SW_K = 8 };
static const double SW_LMAX = 2.2; // λ 高於這個時照 conf（SALMON_SW_LMAX）
static const double SW_L0 = 3.0, SW_W = 10;

void sm_spec_cfg_env(sm_spec_cfg *c) {
    const char *s = getenv("SALMON_SPEC_POLICY");
    c->policy = !s || !*s || !strcmp(s, "auto") ? SM_SPEC_AUTO : !strcmp(s, "cost") ? SM_SPEC_COST : SM_SPEC_CONF;
    c->lmax = getenv("SALMON_SW_LMAX") ? atof(getenv("SALMON_SW_LMAX")) : SW_LMAX;
    c->dconf = getenv("SALMON_DF_CONF") ? (float)atof(getenv("SALMON_DF_CONF")) : 0.8f;
    // 每輪最多驗證幾個 token（含確定的那個）
    const char *v = getenv("SALMON_SPEC_K");
    const int k = v ? atoi(v) : 6;
    c->kmax = k < 2 ? 2 : k > SM_SPEC_VBMAX ? SM_SPEC_VBMAX : k;
    c->k_set = v != NULL;
}

bool sm_sw_cost_on(const sm_spec_cfg *c, bool greedy, bool exact) {
    if (c->policy != SM_SPEC_AUTO) return c->policy == SM_SPEC_COST;
    return greedy && exact;
}

int sm_spec_df_max(const sm_spec_cfg *c, int block) {
    const int dk = c->k_set ? c->kmax : SM_SPEC_VBMAX; // 有信心截斷，預設一輪最多驗證 8 個
    return dk - 1 < block - 1 ? dk - 1 : block - 1;
}

int sm_spec_conf_nd(const sm_spec_cfg *c, const float *prob, int block) {
    const int mx = sm_spec_df_max(c, block);
    int nd = 0;
    while (nd < mx && (nd == 0 || prob[nd] >= c->dconf)) nd++;
    return nd;
}

void sm_sw_init(sm_sw_state *s, const sm_sw_cost *cost, double lmax) {
    for (int k = 0; k < 9; k++) { s->n[k] = SW_K; s->a[k] = sw_q0[k] * SW_K; }
    s->tk = SW_L0 * SW_W;
    s->cu = SW_W;
    s->full_prev = false;
    s->cost = cost;
    s->lmax = lmax;
}

int sm_sw_bin(float p) {
    int k = 0;
    while (k < 8 && p >= sw_edge[k]) k++;
    return k;
}

int sm_sw_pick(const sm_sw_state *s, const float *prob, int maxnd, int conf_nd) {
    if (conf_nd == maxnd && s->full_prev) return maxnd;
    const double L = s->tk / s->cu;
    if (L > s->lmax) return conf_nd;
    double ex = 1, pc = 1, best = -1e30;
    int bn = 1;
    for (int nd = 1; nd <= maxnd; nd++) {
        const int b = sm_sw_bin(prob[nd - 1]);
        pc *= s->a[b] / s->n[b];
        ex += pc;
        const double v = ex - L * (s->cost->c[nd + 1] + s->cost->ovh);
        if (v > best) { best = v; bn = nd; }
    }
    return bn;
}

void sm_sw_note_df(sm_sw_state *s, const float *prob, int nd, int j) {
    for (int i = 0; i < nd; i++) {
        const int b = sm_sw_bin(prob[i]);
        s->n[b] += 1;
        if (j > i) s->a[b] += 1;
        else break;
    }
}

void sm_sw_note_round(sm_sw_state *s, int nd, int j, bool skip, bool lazy) {
    s->tk += j + 1;
    s->cu += s->cost->c[nd + 1] + s->cost->ovh - (skip ? s->cost->skip : 0) + (lazy ? s->cost->lazy : 0);
    s->full_prev = j == nd && nd == SM_SPEC_VBMAX - 1;
}
