// slot 與快照的策略（兩個後端共用）：只看 host 端的 metadata，不碰 buffer
#include "eng_slots.h"
#include <stdlib.h>
#include <string.h>

// ================================================================ 快照
bool sm_snap_cross(const sm_snap_meta *n) { return n->pos > 0 && n->exact && n->pos % SM_CK == 0; }
bool sm_snap_cont(const sm_snap_meta *n, int np, int tag) { return tag >= 0 && n->tag == tag && n->pos == np - 1; }
static bool snap_ok(const sm_snap_meta *n, int np, int tag) { return n->pos > 0 && n->pos <= np - 1 && (sm_snap_cross(n) || sm_snap_cont(n, np, tag)); }

int sm_snap_cap(bool par, int nlive) {
    if (!par) return SM_SNAP_MAX;
    const char *v = getenv("SALMON_PAR_SNAPS");
    const int c = v ? atoi(v) : 24 / (nlive > 0 ? nlive : 1), lo = v ? 1 : 4;
    return c < lo ? lo : c > SM_SNAP_MAX ? SM_SNAP_MAX : c;
}
int sm_snap_place(const sm_slot_meta *S, int pos, bool exact, bool par, int cap) {
    const sm_snap_meta *s = S->snaps;
    const bool cross = exact && pos % SM_CK == 0;
    if (pos <= 0 || S->bad || (!par && !cross)) return -1; // 非並發：只存跨請求能用的
    int at = -1;
    for (int i = 0; i < S->nsnap; i++)
        if (s[i].pos == pos) {
            if (sm_snap_cross(&s[i]) && !cross) return -1;
            at = i;
        }
    if (at < 0 && !cross)
        for (int i = 0; i < S->nsnap; i++) if (!sm_snap_cross(&s[i])) at = i;
    if (at >= 0) return at;
    if (S->nsnap < cap) return S->nsnap;
    // 滿了：最舊的非 cross；否則不是最長的 cross 裡最短的（同長取最舊），依序：一般的、主線接續點之前的 pin（多半已在 SSD）、接續點、其他的 pin
    const int b = sm_snap_base(S);
    int lon = 0, ar = 4;
    for (int i = 1; i < S->nsnap; i++) if (s[i].pos > s[lon].pos) lon = i;
    for (int i = 0; i < S->nsnap; i++)
        if (!sm_snap_cross(&s[i]) && (at < 0 || s[i].age < s[at].age)) at = i;
    if (at >= 0) return at;
    for (int i = 0; i < S->nsnap; i++) {
        if (i == lon) continue;
        const int r = i == b ? 2 : !s[i].pin ? 0 : b >= 0 && s[i].pos < s[b].pos ? 1 : 3;
        if (r < ar || (r == ar && (s[i].pos < s[at].pos || (s[i].pos == s[at].pos && s[i].age < s[at].age)))) { at = i; ar = r; }
    }
    return at < 0 ? 0 : at;
}

void sm_snap_set(sm_host *h, sm_slot_meta *S, int i, int pos, bool exact, bool par, const int *pin, int npin) {
    bool p = false;
    for (int k = 0; k < npin; k++) p |= pin[k] == pos;
    S->snaps[i] = (sm_snap_meta){.pos = pos, .tag = par ? S->tag : -1, .exact = exact, .pin = p, .age = ++h->clk};
}
void sm_snap_rm(sm_slot_meta *S, int i) {
    memmove(&S->snaps[i], &S->snaps[i + 1], sizeof S->snaps[0] * (size_t)(S->nsnap - i - 1));
    S->snaps[--S->nsnap] = (sm_snap_meta){0};
}
int sm_snap_after(const sm_slot_meta *S, int common) {
    for (int i = S->nsnap - 1; i >= 0; i--) if (S->snaps[i].pos > common) return i;
    return -1;
}
int sm_snap_best(const sm_slot_meta *S, int common, int np, int tag) {
    int b = -1;
    for (int i = 0; i < S->nsnap; i++)
        if (S->snaps[i].pos <= common && snap_ok(&S->snaps[i], np, tag) && (b < 0 || S->snaps[i].pos > S->snaps[b].pos)) b = i;
    return b;
}
int sm_snap_keep(const sm_slot_meta *S, int lim) {
    int k = -1;
    for (int i = 0; i < S->nsnap; i++)
        if (sm_snap_cross(&S->snaps[i]) && S->snaps[i].pos <= lim && (k < 0 || S->snaps[i].pos > S->snaps[k].pos)) k = i;
    return k;
}
int sm_snap_keep_pos(const sm_slot_meta *S, int lim) {
    const int k = sm_snap_keep(S, lim);
    return k < 0 ? 0 : S->snaps[k].pos;
}
int sm_snap_base(const sm_slot_meta *S) {
    int k = S->base > 0 ? sm_snap_keep(S, S->base) : -1;
    if (k >= 0 && S->snaps[k].pos != S->base) k = -1;
    if (S->np0 - S->base > SM_BASE_FAR) { // 起點太遠：prompt 結尾前 2048 的檢查點（sm_pf_plan）
        const int q = sm_snap_keep(S, S->np0 - 2048);
        if (q >= 0 && S->snaps[q].pos > S->np0 - 4096) k = q;
    }
    return k >= 0 && S->snaps[k].pos < sm_snap_keep_pos(S, S->kvlen) ? k : -1;
}
bool sm_snap_near(const sm_slot_meta *S, int b) { return b >= 0 && sm_snap_keep_pos(S, S->kvlen) - S->snaps[b].pos <= SM_SNAP_NEAR; }
void sm_slot_base(sm_slot_meta *S, int common, int start, int np, bool ext) {
    const int k = !ext && S->base > 0 && S->base <= start ? sm_snap_keep(S, S->base) : -1;
    const bool have = k >= 0 && S->snaps[k].pos == S->base; // 接續點還在，而且在這個 prompt 的前綴裡
    if (S->tag > 0 && S->tag == S->btag) { // 同一個請求接續，不是新的一輪：np0 還是這個請求原本的 prompt
        if (!have && sm_snap_base(S) < 0) S->base = start;
        return;
    }
    if (!have || (common >= S->np0 / SM_CK * SM_CK && np / SM_CK * SM_CK > start)) S->base = start;
    S->np0 = np;
    S->btag = S->tag;
}
int sm_snap_shrink(const sm_slot_meta *S, int keepn) {
    const sm_snap_meta *s = S->snaps;
    for (int i = S->nsnap - 1; i >= 0; i--) if (!sm_snap_cross(&s[i]) || s[i].pos > S->kvlen) return i;
    keepn = keepn < 1 ? 1 : keepn > SM_SNAP_MAX ? SM_SNAP_MAX : keepn;
    if (S->nsnap <= keepn) return -1;
    const int b = sm_snap_base(S);
    int lp = -1, lon = 0, sh = -1; // 主線的接續點（沒有時：最長的 pin）、最長的、要丟的
    for (int i = 0; i < S->nsnap; i++) {
        if (s[i].pin && (lp < 0 || s[i].pos > s[lp].pos)) lp = i;
        if (s[i].pos > s[lon].pos) lon = i;
    }
    if (b >= 0) lp = b;
    for (int i = 0; i < S->nsnap; i++) {
        if (i == lp && i != lon && keepn > 1) continue;
        if (sh < 0 || s[i].pos < s[sh].pos) sh = i;
    }
    return sh;
}

// ================================================================ slot
int sm_slots_live(const sm_host *h) {
    int n = 0;
    for (int i = 0; i < h->nslots; i++) n += h->sv[i]->live;
    return n;
}
int sm_xs_find(const sm_host *h, const sm_slot_meta *S, const int *c, int np, int have, int *bs, int *bk) {
    int bl = 0;
    for (int i = 0; i < h->nslots; i++) {
        const sm_slot_meta *o = h->sv[i];
        if (o == S || !o->live || o->bad) continue;
        for (int k = 0; k < o->nsnap; k++) {
            const int p = o->snaps[k].pos;
            if (sm_snap_cross(&o->snaps[k]) && p > have && p <= c[i] && p <= np - 1 && p <= o->pos && p > bl) { bl = p; *bs = i; *bk = k; }
        }
    }
    return bl - have >= 256 ? bl : 0;
}
int sm_xs_cover(const sm_host *h, const sm_slot_meta *S, const int *c, int pos, int from) {
    for (int i = from; i < h->nslots; i++) {
        const sm_slot_meta *o = h->sv[i];
        if (o != S && o->live && !o->bad && c[i] >= pos && sm_snap_keep_pos(o, o->kvlen) >= pos) return i;
    }
    return -1;
}
int sm_slot_pick(const sm_host *h, const int *c, int np) {
    int best = -1, bl = -1, o = 0;
    for (int i = 0; i < h->nslots; i++)
        if (h->sv[i]->live && c[i] > bl) { bl = c[i]; best = i; }
    if (best >= 0 && (bl >= 1024 || bl >= np / 2)) return best;
    for (int i = 0; i < h->nslots; i++) if (!h->sv[i]->live) return i;
    for (int i = 1; i < h->nslots; i++) if (h->sv[i]->used < h->sv[o]->used) o = i;
    return o;
}
static bool in_use(const bool *busy, int i) { return busy && busy[i]; }
// 新 prompt 接用 slot i 會丟掉最長的那幾份，但保得住原本對話的接續點：回傳它的位置，0 = 保不住
static int side_base(const sm_host *h, int i, const int *c, int np, sm_ssd_fn ssd, void *ctx) {
    const sm_slot_meta *S = h->sv[i];
    const int b = sm_snap_base(S), k = c[i] < np - 1 ? c[i] : np - 1;
    if (b < 0 || S->snaps[b].pin || !sm_snap_near(S, b)) return 0;
    const int p = S->snaps[b].pos;
    int bs, bk;
    if (p > k || c[i] >= S->np0 / SM_CK * SM_CK || np - p > SM_BASE_FAR) return 0;
    const int have = sm_snap_keep_pos(S, k);
    return sm_xs_find(h, S, c, np, have, &bs, &bk) || (ssd && ssd(ctx, have)) ? 0 : p;
}
int sm_par_pick(sm_host *h, const int *c, int np, const bool *busy, double now, double age, bool recip, sm_ssd_fn ssd, void *ctx) {
    int best = -1, bc = -1, bloss = 0, bp = 0, fr = -1; // fr：第一個沒配置過的
    for (int i = 0; i < h->nslots && fr < 0; i++) if (!in_use(busy, i) && !h->sv[i]->live) fr = i;
    for (int i = 0; i < h->nslots; i++) {
        sm_slot_meta *S = h->sv[i];
        if (in_use(busy, i)) { S->last = now; continue; }
        if (!S->live) continue;
        const int k = c[i], keep = sm_snap_keep_pos(S, S->kvlen), loss = keep > k ? keep - sm_snap_keep_pos(S, k < np - 1 ? k : np - 1) : 0;
        if (!(k >= 1024 || k >= np / 2) || !(k > bc || (k == bc && loss < bloss))) continue;
        const int p = fr >= 0 && loss > 0 ? side_base(h, i, c, np, ssd, ctx) : 0;
        if (fr >= 0 ? loss > 0 && !p : loss > (16384 > k ? 16384 : k)) continue;
        best = i; bc = k; bloss = loss; bp = p;
    }
    if (best >= 0) {
        if (bp) h->sv[best]->base = bp; // 結尾前的檢查點當接續點時（起點太遠）：np0 換成新 prompt 的之後 sm_snap_base 不一定再選到它
        return best;
    }
    if (fr >= 0) return fr;
    double bs = 1e300;
    for (int i = 0; i < h->nslots; i++) {
        const sm_slot_meta *S = h->sv[i];
        if (in_use(busy, i)) continue;
        const int keep = sm_snap_keep_pos(S, S->kvlen);
        const double loss = keep > c[i] ? keep : 0, t = 1.0 + (now - S->last) / age, sc = recip ? loss * (1.0 / t) : loss / t;
        if (sc < bs || (sc == bs && best >= 0 && S->used < h->sv[best]->used)) { bs = sc; best = i; }
    }
    return best;
}
int sm_slot_victim(const sm_host *h, const bool *busy, int keep, double now, double age) {
    int v = -1;
    double vs = 1e300;
    for (int i = 0; i < h->nslots; i++) {
        const sm_slot_meta *S = h->sv[i];
        if (in_use(busy, i) || !S->live || i == keep) continue;
        const double sc = sm_snap_keep_pos(S, S->kvlen) / (1.0 + (now - S->last) / age);
        if (sc < vs) { vs = sc; v = i; }
    }
    return v;
}
