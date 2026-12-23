// sched_calc.c（兩個後端共用的排程計算）的單元測試；純 CPU。
// 對照組是搬進 core 之前兩個後端各自的實作（57d3af3 的 engine_cuda.c、eng_cache.c、eng_metal_par.c），輸入相同時結果要完全一樣。
#include "sched_calc.h"
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

static int fails;
#define CHECK(c) do { if (!(c)) { if (fails++ < 20) fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); } } while (0)

static unsigned long long rs = 88172645463325252ull;
static int rnd(int lo, int hi) { // [lo, hi]
    rs ^= rs << 13;
    rs ^= rs >> 7;
    rs ^= rs << 17;
    return lo + (int)(rs % (unsigned long long)(hi - lo + 1));
}

// ---------------------------------------------------------------- 檢查點規劃
enum { CK = 64 };
typedef struct { int persist[8], npersist, snapat[4], npin_at; } plan_in;
typedef struct { int out[24], m, persist_a[8], pin[16], npin; } plan_out;

static void plan_cuda(const plan_in *e, int s0, int start, int np, plan_out *r) { // engine_cuda.c 的 pf_plan
    int c[24], n = 0, *out = r->out;
    const int back[3] = {2048, 512, 128}, need[3] = {4096, 4096, 512};
    int prev = -1000000;
    for (int i = 0; i < 3; i++) {
        const int p = np - back[i];
        if (np - start > need[i] && p > start + 64 && p - prev > 32) { c[n++] = p; prev = p; }
    }
    if (np / CK * CK > start && np % CK) c[n++] = np / CK * CK;
    for (int i = 0; i < e->npersist && n < 20; i++) c[n++] = e->persist[i];
    for (int i = 0; i < e->npin_at && n < 24; i++) c[n++] = e->snapat[i];
    int m = 0;
    for (int i = 0; i < n; i++) {
        const int a = s0 + (c[i] - s0) / CK * CK;
        if (a <= start || a >= np) continue;
        bool dup = false;
        for (int k = 0; k < m; k++) dup |= out[k] == a;
        if (!dup) out[m++] = a;
    }
    for (int i = 1; i < m; i++) for (int k = i; k > 0 && out[k] < out[k - 1]; k--) { int t = out[k]; out[k] = out[k - 1]; out[k - 1] = t; }
    int npersist = 0;
    r->npin = 0;
    for (int i = 0; i < e->npersist && r->npin < 16; i++) r->pin[r->npin++] = r->persist_a[npersist++] = s0 + (e->persist[i] - s0) / CK * CK;
    for (int i = 0; i < e->npin_at && r->npin < 16; i++) r->pin[r->npin++] = s0 + (e->snapat[i] - s0) / CK * CK;
    CHECK(npersist == e->npersist); // CUDA 的包裝直接用 e->npersist
    r->m = m;
}
static void plan_metal(const plan_in *e, int start, int np, plan_out *r) { // eng_cache.c 的 sm_mc_plan
    int c[24], n = 0, m = 0, prev = -1000000, *out = r->out;
    const int back[3] = {2048, 512, 128}, need[3] = {4096, 4096, 512};
    for (int i = 0; i < 3; i++) {
        const int p = np - back[i];
        if (np - start > need[i] && p > start + 64 && p - prev > 32) { c[n++] = p; prev = p; }
    }
    if (np / CK * CK > start && np % CK) c[n++] = np / CK * CK;
    for (int i = 0; i < e->npersist && n < 20; i++) c[n++] = e->persist[i];
    for (int i = 0; i < e->npin_at && n < 24; i++) c[n++] = e->snapat[i];
    for (int i = 0; i < n; i++) {
        const int a = start + (c[i] - start) / CK * CK;
        if (a <= start || a >= np) continue;
        int k = m;
        bool dup = false;
        for (int j = 0; j < m; j++) dup |= out[j] == a;
        if (dup) continue;
        for (; k > 0 && out[k - 1] > a; k--) out[k] = out[k - 1];
        out[k] = a;
        m++;
    }
    r->npin = 0;
    for (int i = 0; i < e->npersist && r->npin < 16; i++) r->pin[r->npin++] = r->persist_a[i] = start + (e->persist[i] - start) / CK * CK;
    for (int i = 0; i < e->npin_at && r->npin < 16; i++) r->pin[r->npin++] = start + (e->snapat[i] - start) / CK * CK;
    r->m = m;
}
static void test_plan(void) {
    int most = 0;
    for (int t = 0; t < 200000; t++) {
        const int np = rnd(1, t & 1 ? 700 : 40000), s0 = t & 2 ? 0 : rnd(0, np - 1);
        const int start = t & 4 ? s0 : s0 + rnd(0, (np - 1 - s0) / CK) * CK; // 分段算的下一段：s0 起 64 的倍數
        plan_in in = {.npersist = rnd(0, 8), .npin_at = rnd(0, 4)};
        for (int i = 0; i < in.npersist; i++) in.persist[i] = rnd(1, np + 200);
        for (int i = 0; i < in.npin_at; i++) in.snapat[i] = i && rnd(0, 3) == 0 ? in.snapat[i - 1] : rnd(1, np + 200);
        plan_out a, b, c; // 沒寫到的格子也要一樣：先填同樣的值
        memset(&a, 0x5a, sizeof a);
        memset(&b, 0x5a, sizeof b);
        memset(&c, 0x5a, sizeof c);
        a.m = sm_pf_plan(s0, start, np, CK, in.persist, in.npersist, in.snapat, in.npin_at, a.out, a.persist_a, a.pin, &a.npin);
        plan_cuda(&in, s0, start, np, &b);
        CHECK(!memcmp(&a, &b, sizeof a));
        if (a.m > most) most = a.m;
        if (s0 != start) continue; // Metal 一律從 start 對齊
        plan_metal(&in, start, np, &c);
        CHECK(!memcmp(&a, &c, sizeof a));
    }
    CHECK(most == 16); // 4 + persist 8 + snapat 4 都用到過
}

int main(void) {
    test_plan();
    if (fails) { fprintf(stderr, "sched_calc_unit：%d 項失敗\n", fails); return 1; }
    printf("sched_calc_unit OK\n");
    return 0;
}
