// from v1.8.0 (src/engine.c 的 vr_on、vr_note、vr_mark、vr_capture、sm_engine_par_verify 的比對部分，
// tag v1.8.0 = 7ca8eec).
// 重用狀態的自我檢查；說明見 eng_vr.h。
// 從頭重算（選 slot、prefill）在後端的 sm_engine_par_verify，這裡只有佇列、紀錄與比對。
#include "eng_vr.h"
#include "engine.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { VR_QMAX = 32 };
static eng_vr_ev vr_q[VR_QMAX];
static int vr_nq, vr_cnt, vr_stat[4]; // vr_stat：OK、TIE（argmax 不同但分佈幾乎一樣）、MISMATCH、跳過
typedef struct { char how[512]; int reused; } vr_slot;
static vr_slot *vr_sl; // [vr_nsl] 各 slot 的紀錄（用到的 slot 才長）
static int vr_nsl;
static bool vr_run;

int eng_vr_on(void) {
    static int v = -1;
    if (v < 0) v = getenv("SALMON_VERIFY_REUSE") ? atoi(getenv("SALMON_VERIFY_REUSE")) : 0;
    return v > 0 ? v : 0;
}
void eng_vr_running(bool on) { vr_run = on; }
static vr_slot *vr_of(int sid) { // NULL = 沒開、重算期間、sid 無效
    if (!eng_vr_on() || vr_run || sid < 0) return NULL;
    if (sid >= vr_nsl) {
        vr_slot *p = realloc(vr_sl, sizeof *p * (size_t)(sid + 1));
        if (!p) return NULL;
        memset(p + vr_nsl, 0, sizeof *p * (size_t)(sid + 1 - vr_nsl));
        vr_sl = p;
        vr_nsl = sid + 1;
    }
    return &vr_sl[sid];
}
void eng_vr_mark(int sid) {
    vr_slot *s = vr_of(sid);
    if (s) s->reused = 1;
}
void eng_vr_note(int sid, const char *fmt, ...) {
    vr_slot *s = vr_of(sid);
    if (!s) return;
    char *h = s->how;
    const size_t l = strlen(h);
    if (l + 1 >= sizeof s->how) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(h + l, sizeof s->how - l, fmt, ap);
    va_end(ap);
}
void eng_vr_capture(int sid, int tag, const int32_t *ids, int n, const float *lg) {
    vr_slot *s = vr_of(sid);
    if (!s) return;
    static int vmax = -1, all = -1;
    if (vmax < 0) { vmax = getenv("SALMON_VERIFY_MAXTOK") ? atoi(getenv("SALMON_VERIFY_MAXTOK")) : 65536; all = getenv("SALMON_VERIFY_ALL") != NULL; }
    fprintf(stderr, "[reuse] #%d slot %d prompt %d%s：%s\n", tag, sid, n, s->reused ? "" : "（沒有重用）", s->how[0] ? s->how : "-");
    const bool use = (s->reused || all) && n <= vmax && vr_cnt++ % eng_vr_on() == 0;
    if (use && vr_nq < VR_QMAX) {
        eng_vr_ev *v = &vr_q[vr_nq];
        v->ids = malloc(sizeof(int32_t) * (size_t)n);
        v->lg = malloc(sizeof(float) * SM_VOCAB);
        if (v->ids && v->lg) {
            memcpy(v->ids, ids, sizeof(int32_t) * (size_t)n);
            memcpy(v->lg, lg, sizeof(float) * SM_VOCAB);
            v->tag = tag;
            v->sid = sid;
            v->n = n;
            snprintf(v->how, sizeof v->how, "%s", s->how[0] ? s->how : "(none) ");
            vr_nq++;
        } else { free(v->ids); free(v->lg); v->ids = NULL; v->lg = NULL; }
    } else if (use) vr_stat[3]++;
    s->how[0] = 0; // 下一個 prompt（例如同一個請求收尾後重新加入）重新記
    s->reused = 0;
}
int eng_vr_pending(void) { return vr_nq; }
void eng_vr_stats(int out[5]) {
    for (int i = 0; i < 4; i++) out[i] = vr_stat[i];
    out[4] = vr_nq;
}
bool eng_vr_take(eng_vr_ev *v) {
    if (!vr_nq) return false;
    *v = vr_q[0];
    memmove(&vr_q[0], &vr_q[1], sizeof vr_q[0] * (size_t)(vr_nq - 1));
    vr_nq--;
    return true;
}
void eng_vr_check(eng_vr_ev *v, const float *lg, double secs) {
    double kl = 0, mx = 0, num = 0, den = 0, pr_ref = 0, pr_new = 0;
    int ar = 0, an = 0;
    if (lg) {
        for (int i = 1; i < SM_VOCAB; i++) { if (v->lg[i] > v->lg[ar]) ar = i; if (lg[i] > lg[an]) an = i; }
        double zr = 0, zn = 0;
        for (int i = 0; i < SM_VOCAB; i++) { zr += exp((double)v->lg[i] - v->lg[ar]); zn += exp((double)lg[i] - lg[an]); }
        for (int i = 0; i < SM_VOCAB; i++) {
            const double d = (double)v->lg[i] - lg[i];
            if (fabs(d) > mx) mx = fabs(d);
            num += d * d;
            den += (double)v->lg[i] * v->lg[i];
            const double lr = (double)v->lg[i] - v->lg[ar] - log(zr), ln = (double)lg[i] - lg[an] - log(zn);
            kl += exp(lr) * (lr - ln);
        }
        pr_ref = exp((double)lg[ar] - lg[an]) / zn; // 原本選的 token 在重算的分佈裡的機率
        pr_new = 1 / zn;                            // 重算的第一名的機率
    }
    static double tol = -1;
    if (tol < 0) tol = getenv("SALMON_VERIFY_KL") ? atof(getenv("SALMON_VERIFY_KL")) : 1.0;
    const int cls = !lg ? 3 : kl > tol ? 2 : ar != an ? 1 : 0;
    vr_stat[cls]++;
    static const char *const nm[] = {"OK", "TIE", "MISMATCH", "FAIL"};
    fprintf(stderr, "[verify] %s #%d slot %d：prompt %d，重算 %.1f s；argmax %d/%d（重算的機率 %.3f/%.3f）、KL %.2e、max|Δ| %.3f、rel %.2e；reuse path = %s\n",
            nm[cls], v->tag, v->sid, v->n, secs, ar, an, pr_ref, pr_new, kl, mx, den > 0 ? sqrt(num / den) : 0.0, v->how);
    free(v->ids);
    free(v->lg);
    v->ids = NULL;
    v->lg = NULL;
}
