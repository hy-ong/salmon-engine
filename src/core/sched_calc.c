// 兩個後端共用的排程計算（sched_calc.h）
#include "sched_calc.h"
#include <stdbool.h>

int sm_pf_plan(int s0, int start, int np, int cc, const int *persist, int npersist, const int *snapat, int nsnapat, int *out, int *persist_a, int *pin,
               int *npin) {
    int c[SM_PF_CKS], n = 0;
    const int back[3] = {2048, 512, 128}, need[3] = {4096, 4096, 512};
    int prev = -1000000;
    for (int i = 0; i < 3; i++) {
        const int p = np - back[i];
        if (np - start > need[i] && p > start + 64 && p - prev > 32) { c[n++] = p; prev = p; }
    }
    if (np / cc * cc > start && np % cc) c[n++] = np / cc * cc;
    for (int i = 0; i < npersist && n < 20; i++) c[n++] = persist[i];
    for (int i = 0; i < nsnapat && n < SM_PF_CKS; i++) c[n++] = snapat[i];
    int m = 0;
    for (int i = 0; i < n; i++) {
        const int a = s0 + (c[i] - s0) / cc * cc;
        if (a <= start || a >= np) continue;
        bool dup = false;
        for (int k = 0; k < m; k++) dup |= out[k] == a;
        if (!dup) out[m++] = a;
    }
    for (int i = 1; i < m; i++) for (int k = i; k > 0 && out[k] < out[k - 1]; k--) { int t = out[k]; out[k] = out[k - 1]; out[k - 1] = t; }
    int p = 0;
    for (int i = 0; i < npersist && p < SM_PF_PINS; i++) pin[p++] = persist_a[i] = s0 + (persist[i] - s0) / cc * cc;
    for (int i = 0; i < nsnapat && p < SM_PF_PINS; i++) pin[p++] = s0 + (snapat[i] - s0) / cc * cc;
    *npin = p;
    return m;
}
int sm_pf_seg(int s0, int done, int np, int room, int cc, const int *ck, int nck, int maxmid, int *mid, int *nmid) {
    int end = done + (room < np - done ? room : np - done), m = 0;
    if (end < np) end = s0 + (end - s0) / cc * cc;
    for (int k = 0; k < nck; k++) {
        const int c = ck[k];
        if (c <= done || c >= end) continue;
        if ((c - done) % cc || m == maxmid) { end = c; break; }
        mid[m++] = c - done;
    }
    *nmid = m;
    return end;
}

void sm_cost_note(double *cost, int *n, double wall) {
    if ((*n)++ == 1) *cost = wall;
    else if (*n > 1) *cost = 0.9 * *cost + 0.1 * wall;
}
double sm_cost_at(const double *cost, const int *n, int max, int b) {
    int lo = b, hi = b;
    while (lo > 0 && n[lo] < 2) lo--;
    while (hi <= max && n[hi] < 2) hi++;
    if (lo == b) return cost[b];
    if (lo && hi <= max) return cost[lo] + (cost[hi] - cost[lo]) * (b - lo) / (hi - lo);
    return lo ? cost[lo] * b / lo : hi <= max ? cost[hi] * b / hi : 0;
}
