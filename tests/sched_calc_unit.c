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

// ---------------------------------------------------------------- 連續批次的排段
// engine_cuda.c 的 sm_engine_par_pfstep（E_PF_MID = 4、E_PF_MIDS = 12；nm = 前面的序列用掉幾個）
static int seg_cuda(int s0, int d, int np, int budget, int T, const int *ck, int nck, int nm, int *mid, int *nmid) {
    int end = d + (budget - T < np - d ? budget - T : np - d);
    if (end < np) end = s0 + (end - s0) / CK * CK;
    *nmid = 0;
    for (int k = 0; k < nck; k++) {
        const int c = ck[k];
        if (c <= d || c >= end) continue;
        if ((c - d) % CK || *nmid == 4 || nm + *nmid == 12) { end = c; break; }
        mid[(*nmid)++] = c - d;
    }
    return end;
}
// eng_metal_par.c 的 sm_engine_par_pfstep（SM_M_MIDS = 4；nbuf = 第幾次配置會失敗）
static int seg_metal(int s0, int d, int np, int budget, int T, const int *ck, int nck, int nbuf, int *mid, int *nmid) {
    int end = np < d + budget - T ? np : d + budget - T;
    if (end < np) end = s0 + (end - s0) / CK * CK;
    *nmid = 0;
    if (end <= d) return end;
    for (int k = 0; k < nck; k++) {
        if (ck[k] <= d || ck[k] >= end) continue;
        if (*nmid == 4 || *nmid == nbuf) { end = ck[k]; break; }
        mid[(*nmid)++] = ck[k] - d;
    }
    return end;
}
static void test_seg(void) {
    int cut = 0, full = 0;
    for (int t = 0; t < 50000; t++) { // 一個 prompt 從還原點一段一段算到完（段界照真的排段前進）
        const int np = rnd(1, t & 1 ? 1500 : 20000), s0 = rnd(0, np - 1);
        plan_in in = {.npersist = rnd(0, 8), .npin_at = rnd(0, 4)};
        for (int i = 0; i < in.npersist; i++) in.persist[i] = rnd(1, np + 200);
        for (int i = 0; i < in.npin_at; i++) in.snapat[i] = rnd(1, np + 200);
        plan_out p;
        p.m = sm_pf_plan(s0, s0, np, CK, in.persist, in.npersist, in.snapat, in.npin_at, p.out, p.persist_a, p.pin, &p.npin);
        for (int d = s0; d < np;) {
            const int budget = rnd(1, t & 2 ? 1024 : 8192), T = rnd(0, 3) ? 0 : rnd(0, budget - 1), nm = rnd(0, 12), nbuf = rnd(0, 6);
            int a[4] = {0}, b[4] = {0}, na, nb;
            int ea = sm_pf_seg(s0, d, np, budget - T, CK, p.out, p.m, 12 - nm < 4 ? 12 - nm : 4, a, &na);
            int eb = seg_cuda(s0, d, np, budget, T, p.out, p.m, nm, b, &nb);
            CHECK(ea == eb && na == nb && !memcmp(a, b, sizeof(int) * (size_t)na));
            cut += na < 4 && nm + na == 12;
            ea = sm_pf_seg(s0, d, np, budget - T, CK, p.out, p.m, 4, a, &na);
            if (ea > d && nbuf < na) { ea = d + a[nbuf]; na = nbuf; } // Metal 的包裝：配置不到就停在那裡
            eb = seg_metal(s0, d, np, budget, T, p.out, p.m, nbuf, b, &nb);
            CHECK(ea == eb && (ea <= d || (na == nb && !memcmp(a, b, sizeof(int) * (size_t)na))));
            full += na == 4;
            if (ea > d) d = ea;
        }
    }
    CHECK(cut > 0 && full > 0); // 合計上限、每段上限都碰到過
}

// ---------------------------------------------------------------- 一起 decode 的成本表
enum { CMAX = 72 };
static void note_old(double *cost, int *cost_n, double wall) { // 兩個後端相同
    if (cost_n[0]++ == 1) cost[0] = wall;
    else if (cost_n[0] > 1) cost[0] = 0.9 * cost[0] + 0.1 * wall;
}
static bool fill_cuda(const double *cost, const int *cost_n, int G, double *c) { // engine_cuda.c 的 sm_engine_par_cost（分組之前）
    bool any = false;
    for (int b = 1; b <= G; b++) { c[b] = cost_n[b] > 1 ? cost[b] : 0; any |= c[b] > 0; }
    if (!any) return false;
    for (int b = 1; b <= G; b++)
        if (c[b] <= 0) {
            int lo = 0, hi = 0;
            for (int k = b - 1; k >= 1 && !lo; k--) if (c[k] > 0) lo = k;
            for (int k = b + 1; k <= G && !hi; k++) if (c[k] > 0) hi = k;
            c[b] = lo && hi ? c[lo] + (c[hi] - c[lo]) * (b - lo) / (hi - lo) : lo ? c[lo] * b / lo : c[hi] * b / hi;
        }
    return true;
}
static double at_metal(const double *cost, const int *cost_n, int max, int B) { // eng_metal_par.c 的 sm_engine_par_cost
    int lo = B, hi = B;
    while (lo > 0 && cost_n[lo] < 2) lo--;
    while (hi <= max && cost_n[hi] < 2) hi++;
    if (lo == B) return cost[B];
    if (lo && hi <= max) return cost[lo] + (cost[hi] - cost[lo]) * (B - lo) / (hi - lo);
    return lo ? cost[lo] * B / lo : hi <= max ? cost[hi] * B / hi : 0;
}
static bool same(double a, double b) { return !memcmp(&a, &b, sizeof a); } // 逐位元
static void test_cost(void) {
    for (int t = 0; t < 20000; t++) {
        const int max = rnd(1, CMAX), runs = rnd(0, t & 1 ? 6 : 300);
        double a[CMAX + 1] = {0}, b[CMAX + 1] = {0};
        int an[CMAX + 1] = {0}, bn[CMAX + 1] = {0};
        for (int i = 0; i < runs; i++) {
            const int k = rnd(1, max);
            const double wall = rnd(1, 1 << 30) / 7e6;
            sm_cost_note(&a[k], &an[k], wall);
            note_old(&b[k], &bn[k], wall);
        }
        CHECK(!memcmp(a, b, sizeof a) && !memcmp(an, bn, sizeof an));
        for (int k = 1; k <= max; k++) CHECK(same(sm_cost_at(a, an, max, k), at_metal(b, bn, max, k)));
        double c[CMAX + 1], o[CMAX + 1]; // CUDA 的用法：依序補，補過的格當下一格的鄰點
        int cn[CMAX + 1];
        bool any = false;
        for (int k = 1; k <= max; k++) { c[k] = a[k]; cn[k] = an[k]; any |= cn[k] > 1; }
        CHECK(any == fill_cuda(b, bn, max, o));
        if (!any) continue;
        for (int k = 1; k <= max; k++) { c[k] = sm_cost_at(c, cn, max, k); cn[k] = 2; }
        for (int k = 1; k <= max; k++) CHECK(same(c[k], o[k]));
    }
}

int main(void) {
    test_plan();
    test_seg();
    test_cost();
    if (fails) { fprintf(stderr, "sched_calc_unit：%d 項失敗\n", fails); return 1; }
    printf("sched_calc_unit OK\n");
    return 0;
}
