// 並發層（engine.h 的 par_*）：選 slot、分段與連續批次的 prefill、一起 decode、單獨跑、記憶體。語意同 src/cuda/engine_cuda.c；
// 快照、SSD、還原、prefill 的切段在 eng_cache.c（sm_mc_*），MTP / vision 的 par_* 在 eng_metal_ext.c。與 CUDA 後端不同的地方：
//   - 一起 decode 是一次多段 forward（sm_meng_fwd），連續批次的 prefill 是逐個 prompt 各一次 forward
//   - logits 在統一記憶體，第一個 token 與 decode 都在 CPU 取樣（sm_engine_sample）
//   - 沒有 drafter 與 vision：g->spec 走一般 decode，有虛擬 id（負的 token）的 prompt 失敗
#include "eng_metal.h"
#include "../cuda/eng_vr.c" // SALMON_VERIFY_REUSE 的佇列與比對：純 CPU，兩個後端同一份

enum { P_MARGIN = 24 }; // KV 在 prompt 之後的餘量（token）
_Static_assert((int)SM_PAR_MAX <= (int)SM_M_DECMAX, "一起 decode 是一次 forward");
_Static_assert((int)SM_PAR_MAX <= 64, "busy、nf_bad 是 64 位元的遮罩");

typedef struct { // 一個 prompt 的規劃（連續批次：幾個 prompt 交錯算，sm_mc_prefill 看的 persist / pin 要是自己的）
    int ck[24], nck;
    int persist_a[8], npersist, pin[16], npin;
} par_plan;
struct sm_mpar {
    int pf0[SM_PAR_MAX]; // 各 slot 這次 prompt 的起點
    par_plan plan[SM_PAR_MAX];
    double cost[SM_PAR_MAX + 1]; // B 個對話一步的牆鐘 ms（EMA）
    int cost_n[SM_PAR_MAX + 1];
};
void sm_mpar_free(struct sm_mpar *p) { free(p); }

static double env_f(const char *k, double d) { const char *v = getenv(k); return v && *v ? atof(v) : d; }
static int imin(int a, int b) { return a < b ? a : b; }
static int imax(int a, int b) { return a > b ? a : b; }
static void perr(const char *what) { // 每種失敗第一次寫一行（不洗版）
    static const char *seen[16];
    static int n;
    for (int i = 0; i < n; i++) if (seen[i] == what) return;
    if (n < 16) seen[n++] = what;
    fprintf(stderr, "[engine] %s：%s\n", what, sm_merr());
}
static sm_mslot *par_slot(sm_engine *e, int sid) {
    if (!e || sid < 0 || sid >= e->nslots) return NULL;
    if (!e->par && !(e->par = calloc(1, sizeof *e->par))) return NULL;
    e->par_on = true;
    return e->slots[sid];
}
static int common(const sm_mslot *S, const int32_t *prompt, int np) { return S->live ? sm_mc_lcp(sm_mslot_toks(S), S->kvlen, prompt, np) : 0; }
static int cross_max(const sm_mslot *S, int lim) { // 最長的跨請求快照（≤ lim；0 = 沒有）
    int k = 0;
    for (int i = 0; i < S->nsnap; i++) if (sm_mc_cross(&S->snap[i]) && S->snap[i].pos <= lim) k = imax(k, S->snap[i].pos);
    return k;
}
static int keep_of(const sm_mslot *S) { return cross_max(S, S->kvlen); }

// ---------------------------------------------------------------- 選 slot 與設定
int sm_engine_par_slots(sm_engine *e) { return e ? e->nslots : 0; }
int sm_engine_par_pick(sm_engine *e, const int32_t *prompt, int np, unsigned long long busy) {
    if (!par_slot(e, 0)) return -1;
    const double now = sm_now(), age = env_f("SALMON_SLOT_AGE", 900);
    int best = -1, bc = -1, bloss = 0;
    for (int i = 0; i < e->nslots; i++) { // 共同前綴夠長、不會為它丟掉太多別的狀態
        sm_mslot *S = e->slots[i];
        if (busy >> i & 1) { S->last = now; continue; }
        if (!S->live) continue;
        const int c = common(S, prompt, np), keep = keep_of(S);
        const int loss = keep > c ? keep - cross_max(S, imin(c, np - 1)) : 0;
        if ((c >= 1024 || c >= np / 2) && loss <= imax(16384, c) && (c > bc || (c == bc && loss < bloss))) { best = i; bc = c; bloss = loss; }
    }
    if (best >= 0) return best;
    for (int i = 0; i < e->nslots; i++) if (!(busy >> i & 1) && !e->slots[i]->live) return i;
    double bs = 1e300;
    for (int i = 0; i < e->nslots; i++) { // 會丟掉的狀態 × 近期度最小的；同分取最久沒用的
        const sm_mslot *S = e->slots[i];
        if (busy >> i & 1) continue;
        const int keep = keep_of(S);
        const double sc = (keep > common(S, prompt, np) ? keep : 0) / (1.0 + (now - S->last) / age);
        if (sc < bs || (sc == bs && best >= 0 && S->used < e->slots[best]->used)) { bs = sc; best = i; }
    }
    return best;
}
void sm_engine_par_tag(sm_engine *e, int sid, int id) { sm_mslot *S = par_slot(e, sid); if (S) S->tag = id; }
void sm_engine_par_persist(sm_engine *e, const int *pos, int n) {
    e->npersist = e->npin_at = 0;
    for (int i = 0; i < n && i < 8; i++) e->persist[e->npersist++] = pos[i];
}
void sm_engine_par_snapat(sm_engine *e, const int *pos, int n) {
    e->npin_at = 0;
    for (int i = 0; i < n && i < SM_PAR_SNAPAT_MAX; i++) e->snapat[e->npin_at++] = pos[i];
}
int sm_engine_par_copied(sm_engine *e) { return e ? e->xs_n : 0; }
int sm_engine_par_have(sm_engine *e, int sid, const int32_t *prompt, int np) {
    return e && sid >= 0 && sid < e->nslots && np > 1 ? sm_mc_have(e, sid, prompt, np) : 0;
}
void sm_engine_par_keepdf(sm_engine *e, bool on) { (void)e; (void)on; } // DFlash2 的上下文：沒有 drafter

// ---------------------------------------------------------------- 一個 prompt
static void drop(sm_mslot *S) { // forward 失敗（不是 NaN）：遞迴狀態可能只更新了一半，整個 slot 從頭來
    sm_mc_drop_after(S, 0);
    sm_mslot_reset(S);
    S->kvlen = 0;
}
// 各 slot 餵 1 個 token，logits 在第 i 列。false = 失敗（這些 slot 都已作廢）；有 NaN 的 slot 已作廢、nf_bad 有記，其他的照常
static bool decode(sm_engine *e, sm_mslot *const *sv, const int32_t *t, int B) {
    sm_mseq q[SM_PAR_MAX];
    int kvlen[SM_PAR_MAX];
    bool ok = true;
    for (int i = 0; i < B; i++) {
        q[i] = (sm_mseq){.s = sv[i], .tok = t + i, .n = 1};
        kvlen[i] = sv[i]->kvlen;
        ok = ok && t[i] >= 0 && t[i] < SM_VOCAB && sm_mslot_reserve(e->E, sv[i], sv[i]->pos + 1);
    }
    if (!ok || !sm_meng_fwd(e->E, q, B, SM_MF_LAST)) {
        perr("decode 失敗");
        for (int i = 0; i < B; i++) drop(sv[i]);
        return false;
    }
    for (int i = 0; i < B; i++) {
        sv[i]->last = sm_now();
        if (sv[i]->bad) sm_mc_poison(e, sv[i]);
        else sv[i]->kvlen = kvlen[i]; // 生成的 token 到 par_finish 才算進前綴
    }
    return true;
}
static bool is_bad(const sm_engine *e, const sm_mslot *S) { return e->nf_bad >> S->id & 1; }
// 開始一個 prompt：檢查、還原前綴。回傳起點，−1 = 失敗
static int begin(sm_engine *e, sm_mslot *S, const int32_t *prompt, int np, int tag, bool *cont) {
    for (int i = 0; i < np; i++)
        if (prompt[i] < 0 || prompt[i] >= SM_VOCAB) {
            sm_mfail("位置 %d 的 token %d：圖片的虛擬 id 或超出範圍（Metal 沒有 vision）", i, prompt[i]);
            perr("prompt 不能算");
            return -1;
        }
    const int start = sm_mc_restore(e, S, prompt, np, tag, cont);
    if (start < 0) { perr("還原前綴失敗"); return -1; }
    if (!sm_mslot_reserve(e->E, S, imin(np + P_MARGIN, e->max_ctx))) { perr("配置 KV 失敗"); return -1; }
    if (start) eng_vr_mark(S->id);
    eng_vr_note(S->id, "restore %d→%d%s, xs_copy %d; ", start, np, *cont ? " cont" : "", e->xs_n);
    return start;
}
static void enter(sm_engine *e, sm_mslot *S) {
    e->nf_bad &= ~(1ull << S->id);
    S->used = ++e->clk;
    S->last = sm_now();
}
static void prompt_done(sm_engine *e, sm_mslot *S, const int32_t *prompt, int np) { // 最後位置的 logits 在第 0 列
    S->kvlen = np;
    sm_mc_snap(e, S);
    eng_vr_capture(S->id, S->tag, prompt, np, sm_meng_logits(e->E, 0));
}
static bool cont_feed(sm_engine *e, sm_mslot *S, const int32_t *prompt, int np) { // 同一個請求的續接：剩下的（通常 1 個）走 decode
    while (S->pos < np) if (!decode(e, &S, prompt + S->pos, 1) || is_bad(e, S)) return false;
    prompt_done(e, S, prompt, np);
    return true;
}
static bool prefill(sm_engine *e, sm_mslot *S, const int32_t *prompt, int end, const int *ck, int nck, bool lg, double *ms) {
    if (!sm_mc_prefill(e, S, prompt, end, ck, nck, lg, ms)) {
        if (!is_bad(e, S)) { perr("prefill 失敗"); drop(S); }
        return false;
    }
    S->kvlen = end;
    S->last = sm_now();
    return true;
}

// ---------------------------------------------------------------- 分段 prefill
// 從 *done（0 = 先還原）算到這一段的結尾；最後位置的 logits 在第 0 列（all_lg：每段都要，否則只有 prompt 算完時）
static bool prefill_to(sm_engine *e, int sid, const int32_t *prompt, int np, int chunk, int *done, int *cached, bool all_lg) {
    sm_mslot *S = par_slot(e, sid);
    if (!S || np <= 0 || np + 2 >= e->max_ctx) return false;
    enter(e, S);
    int start = *done;
    if (!(start > 0 && start < np && S->live && S->pos == start && S->kvlen == start &&
          !memcmp(sm_mslot_toks(S), prompt, sizeof(int32_t) * (size_t)start))) {
        bool cont;
        start = begin(e, S, prompt, np, S->tag, &cont);
        if (start < 0) return false;
        if (cached) *cached = start;
        e->par->pf0[sid] = start;
        if (cont) {
            if (!cont_feed(e, S, prompt, np)) return false;
            *done = np;
            return true;
        }
    }
    const int s0 = e->par->pf0[sid];
    int end = np;
    if (chunk > 0 && np - start > chunk + SM_M_CK) end = start + imax(chunk / SM_M_CK * SM_M_CK, SM_M_CK); // 段界在 64 的倍數，狀態才能當跨請求的快照
    end = sm_engine_par_clip(s0, start, end, e->snapat, e->npin_at, SM_M_CK);
    int ck[24];
    const int nck = sm_mc_plan(e, start, np, ck);
    if (!prefill(e, S, prompt, end, ck, nck, all_lg || end == np, NULL)) return false;
    if (end == np) prompt_done(e, S, prompt, np);
    *done = end;
    return true;
}
const float *sm_engine_par_prefill_to(sm_engine *e, int sid, const int32_t *prompt, int np, int chunk, int *done, int *cached) {
    int d = done ? *done : 0;
    if (!prefill_to(e, sid, prompt, np, chunk, &d, cached, true)) return NULL;
    if (done) *done = d;
    return sm_meng_logits(e->E, 0);
}
const float *sm_engine_par_prefill(sm_engine *e, int sid, const int32_t *prompt, int np, int *cached) {
    return sm_engine_par_prefill_to(e, sid, prompt, np, 0, NULL, cached);
}
bool sm_engine_par_prefill_tok(sm_engine *e, int sid, const int32_t *prompt, int np, int chunk, int *done, int *cached, const sm_gen *g,
                               unsigned long long *rng, int32_t *tok) {
    int d = done ? *done : 0;
    if (!prefill_to(e, sid, prompt, np, chunk, &d, cached, false)) return false;
    if (done) *done = d;
    if (d == np) *tok = sm_engine_sample(sm_meng_logits(e->E, 0), g, rng);
    return true;
}

// ---------------------------------------------------------------- 連續批次
int sm_engine_par_pf_begin(sm_engine *e, int sid, const int32_t *prompt, int np, int *done, int *cached, const sm_gen *g, unsigned long long *rng,
                           int32_t *tok) {
    sm_mslot *S = par_slot(e, sid);
    if (!S || np <= 0 || np + 2 >= e->max_ctx) return -1;
    enter(e, S);
    bool cont;
    const int start = begin(e, S, prompt, np, S->tag, &cont);
    if (start < 0) return -1;
    if (cached) *cached = start;
    e->par->pf0[sid] = start;
    if (cont) {
        if (!cont_feed(e, S, prompt, np)) return -1;
        *done = np;
        *tok = sm_engine_sample(sm_meng_logits(e->E, 0), g, rng);
        return 1;
    }
    par_plan *p = &e->par->plan[sid];
    p->nck = sm_mc_plan(e, start, np, p->ck);
    memcpy(p->persist_a, e->persist_a, sizeof p->persist_a);
    memcpy(p->pin, e->pin, sizeof p->pin);
    p->npersist = e->npersist;
    p->npin = e->npin;
    *done = start;
    return 0;
}
// 依序各排一段，合計 ≤ budget；不是 prompt 結尾的段停在 64 的倍數（從這個 prompt 的起點算）
int sm_engine_par_pfstep(sm_engine *e, sm_pfseg *pf, int P, int budget, double *gpu_ms) {
    if (P < 1 || P > SM_PAR_MAX) return -1;
    unsigned long long seen = 0;
    for (int i = 0; i < P; i++) {
        const sm_mslot *S = par_slot(e, pf[i].sid);
        const int d = pf[i].done;
        if (!S || !S->live || d < 0 || d >= pf[i].np || S->pos != d || S->kvlen != d || (seen >> pf[i].sid & 1)) return -1;
        seen |= 1ull << pf[i].sid;
    }
    budget = imin(budget, e->E->tmax);
    int T = 0;
    double ms = 0;
    for (int i = 0; i < P && T < budget; i++) {
        sm_pfseg *g = &pf[i];
        sm_mslot *S = e->slots[g->sid];
        const par_plan *p = &e->par->plan[g->sid];
        const int d = g->done, s0 = e->par->pf0[g->sid];
        int end = imin(g->np, d + budget - T);
        if (end < g->np) end = s0 + (end - s0) / SM_M_CK * SM_M_CK;
        if (end <= d) continue;
        memcpy(e->persist_a, p->persist_a, sizeof e->persist_a);
        memcpy(e->pin, p->pin, sizeof e->pin);
        e->npersist = p->npersist;
        e->npin = p->npin;
        double m = 0;
        const bool ok = prefill(e, S, g->prompt, end, p->ck, p->nck, end == g->np, &m);
        ms += m;
        T += end - d;
        g->done = ok ? end : -1;
        if (!ok && !is_bad(e, S)) return -1; // NaN 只丟那個對話
        if (ok && end == g->np) {
            prompt_done(e, S, g->prompt, g->np);
            g->tok = sm_engine_sample(sm_meng_logits(e->E, 0), g->g, g->rng);
        }
    }
    if (gpu_ms) *gpu_ms = ms;
    return T;
}
int sm_engine_par_pf_max(sm_engine *e) { return e->E->tmax; }

// ---------------------------------------------------------------- 一起 decode
static bool step(sm_engine *e, const int *sids, const int32_t *toks, int B, double *gpu_ms) {
    if (B < 1 || B > SM_PAR_MAX) return false;
    sm_mslot *sv[SM_PAR_MAX];
    unsigned long long seen = 0;
    for (int i = 0; i < B; i++) {
        sv[i] = par_slot(e, sids[i]);
        if (!sv[i] || !sv[i]->live || sv[i]->pos + 2 >= e->max_ctx || (seen >> sids[i] & 1)) return false;
        seen |= 1ull << sids[i];
    }
    const double t0 = sm_now();
    if (!decode(e, sv, toks, B)) return false;
    const double wall = (sm_now() - t0) * 1e3;
    struct sm_mpar *P = e->par;
    if (P->cost_n[B]++ == 1) P->cost[B] = wall; // 第一次不算（可能含 pipeline 建立）
    else if (P->cost_n[B] > 1) P->cost[B] = 0.9 * P->cost[B] + 0.1 * wall;
    if (gpu_ms) *gpu_ms = e->E->last_ms;
    return true;
}
const float *sm_engine_par_step(sm_engine *e, const int *sids, const int32_t *toks, int B, double *gpu_ms) {
    if (!step(e, sids, toks, B, gpu_ms)) return NULL;
    for (int i = 0; i < B; i++) if (e->nf_bad >> sids[i] & 1) memset(sm_meng_logits(e->E, i), 0, sizeof(float) * SM_VOCAB);
    return sm_meng_logits(e->E, 0);
}
int sm_engine_par_decode(sm_engine *e, const int *sids, const int32_t *toks, int B, const sm_gen *const *g, unsigned long long *const *rng, int32_t *out,
                         double *gpu_ms) {
    if (!step(e, sids, toks, B, gpu_ms)) return -1;
    for (int i = 0; i < B; i++) out[i] = e->nf_bad >> sids[i] & 1 ? 0 : sm_engine_sample(sm_meng_logits(e->E, i), g[i], rng[i]);
    return 0;
}
double sm_engine_par_cost(sm_engine *e, int B) { // 沒量過的對話數：線性內插 / 照比例外插
    if (!e || !e->par || B < 1 || B > SM_PAR_MAX) return 0;
    const struct sm_mpar *P = e->par;
    int lo = B, hi = B;
    while (lo > 0 && P->cost_n[lo] < 2) lo--;
    while (hi <= SM_PAR_MAX && P->cost_n[hi] < 2) hi++;
    if (lo == B) return P->cost[B];
    if (lo && hi <= SM_PAR_MAX) return P->cost[lo] + (P->cost[hi] - P->cost[lo]) * (B - lo) / (hi - lo);
    return lo ? P->cost[lo] * B / lo : hi <= SM_PAR_MAX ? P->cost[hi] * B / hi : 0;
}

// ---------------------------------------------------------------- 單獨跑（沒有 drafter：g->spec 也走一般 decode）
static bool is_stop(const sm_gen *g, int32_t t) {
    for (int i = 0; i < g->nstop; i++) if (g->stop[i] == t) return true;
    return false;
}
int sm_engine_par_solo(sm_engine *e, int sid, const int32_t *prompt, int np, const sm_gen *g, sm_tok_cb cb, void *ctx, sm_gen_stats *st) {
    sm_gen_stats dummy;
    if (!st) st = &dummy;
    *st = (sm_gen_stats){.prompt = np};
    sm_mslot *S = par_slot(e, sid);
    if (!S) return SM_FIN_ERROR;
    const double t0 = sm_now();
    enter(e, S);
    if (np <= 0 || np + 2 >= e->max_ctx) return SM_FIN_CTX;
    if (g->max_tokens <= 0) return SM_FIN_LENGTH;
    unsigned long long rng = g->seed ? g->seed : 0x1234567ull;
    e->npersist = 0;
    for (int i = 0; i < g->npersist && i < 8; i++) e->persist[e->npersist++] = g->persist[i];
    bool cont;
    const int start = begin(e, S, prompt, np, S->tag, &cont);
    if (start < 0) return SM_FIN_ERROR;
    st->cached = start;
    if (cont) {
        if (!cont_feed(e, S, prompt, np)) return SM_FIN_ERROR;
    } else {
        int ck[24];
        const int nck = sm_mc_plan(e, start, np, ck), seg = imax(e->E->tmax / SM_M_CK * SM_M_CK, SM_M_CK);
        while (S->pos < np) { // pf_yield：每次 forward 之間問一次
            const int end = g->pf_yield ? imin(S->pos + seg, np) : np;
            if (!prefill(e, S, prompt, end, ck, nck, end == np, NULL)) return SM_FIN_ERROR;
            if (end < np && g->pf_yield(ctx)) {
                sm_mc_snap(e, S);
                st->pf_done = end;
                st->prefill_ms = (sm_now() - t0) * 1e3;
                return SM_FIN_YIELD;
            }
        }
        prompt_done(e, S, prompt, np);
    }
    st->prefill_ms = (sm_now() - t0) * 1e3;
    const double t1 = sm_now();
    int fin;
    for (;;) { // 停止 token 不送出、不餵；最後一個送出的 token 也還沒餵
        const int32_t t = sm_engine_sample(sm_meng_logits(e->E, 0), g, &rng);
        if (is_stop(g, t)) { fin = SM_FIN_STOP; break; }
        st->gen++;
        if (cb && !cb(ctx, t)) { fin = SM_FIN_CALLBACK; break; }
        if (st->gen >= g->max_tokens) { fin = SM_FIN_LENGTH; break; }
        if (g->yield && *g->yield) { fin = SM_FIN_YIELD; break; }
        if (S->pos + 3 >= e->max_ctx) { fin = SM_FIN_CTX; break; }
        if (!decode(e, &S, &t, 1) || is_bad(e, S)) { fin = SM_FIN_ERROR; break; }
    }
    if (fin != SM_FIN_ERROR && S->pos > np) { // 生成確定餵進去的 token 也算前綴
        S->kvlen = S->pos;
        sm_mc_snap(e, S);
    }
    st->gen_ms = (sm_now() - t1) * 1e3;
    return fin;
}

// ---------------------------------------------------------------- 結束、快照、NaN
void sm_engine_par_finish(sm_engine *e, int sid, const int32_t *gen, int ngen) {
    sm_mslot *S = par_slot(e, sid);
    if (!S || !S->live || is_bad(e, S)) return;
    S->last = sm_now();
    const int np = S->kvlen, fed = S->pos - np;
    if (fed > 0 && fed <= ngen && !memcmp(sm_mslot_toks(S) + np, gen, sizeof(int32_t) * (size_t)fed)) {
        S->kvlen += fed;
        sm_mc_snap(e, S);
    }
}
bool sm_engine_par_snap(sm_engine *e, int sid) {
    sm_mslot *S = par_slot(e, sid);
    if (!S || !S->live || is_bad(e, S) || S->kvlen <= 0 || S->pos != S->kvlen) return false;
    if (keep_of(S) != S->kvlen) sm_mc_snap(e, S);
    return keep_of(S) == S->kvlen;
}
bool sm_engine_par_bad(sm_engine *e, int sid) {
    if (!e) return false;
    if (sid < 0) sid = e->cur;
    return sid < 64 && (e->nf_bad >> sid & 1);
}

// ---------------------------------------------------------------- 記憶體
size_t sm_engine_par_mem(sm_engine *e) {
    size_t b = 0;
    for (int i = 0; e && i < e->nslots; i++) if (e->slots[i]->live) b += sm_mslot_used(e->slots[i]);
    return b;
}
size_t sm_engine_par_need(sm_engine *e, int ntok, int nlive) {
    if (!e) return 0;
    const char *v = getenv("SALMON_PAR_SNAPS"); // 快照的份數上限同 eng_cache.c
    const int ns = !e->par_on ? SM_M_SNAPS : v ? imax(1, imin(atoi(v), SM_M_SNAPS)) : imax(4, imin(24 / imax(nlive, 1), SM_M_SNAPS));
    return sm_mslot_bytes(e->E, imin(ntok + P_MARGIN, e->max_ctx)) + (size_t)ns * SM_M_STBYTES;
}
static void snap_free(sm_mslot *S, int i) { // 丟掉第 i 份並放掉記憶體（後面的格子整個往前移）
    sm_buf_free(&S->snap[i].st);
    memmove(&S->snap[i], &S->snap[i + 1], sizeof S->snap[0] * (size_t)(SM_M_SNAPS - 1 - i));
    S->snap[SM_M_SNAPS - 1] = (sm_msnap){0};
    S->nsnap--;
}
static size_t shrink1(sm_engine *e, sm_mslot *S) { // 快照只留最長的幾份跨請求的（+ 最長的 pin），KV 縮到用到的長度
    if (!S->live) return 0;
    const size_t b0 = sm_mslot_used(S);
    const int keepn = imax(1, imin((int)env_f("SALMON_IDLE_SNAPS", 2), SM_M_SNAPS));
    for (int i = S->nsnap - 1; i >= 0; i--) if (!sm_mc_cross(&S->snap[i]) || S->snap[i].pos > S->kvlen) snap_free(S, i);
    while (S->nsnap > keepn) {
        int lp = -1, lon = 0, sh = -1; // 最長的 pin、最長的、要丟的
        for (int i = 0; i < S->nsnap; i++) {
            if (S->snap[i].pin && (lp < 0 || S->snap[i].pos > S->snap[lp].pos)) lp = i;
            if (S->snap[i].pos > S->snap[lon].pos) lon = i;
        }
        for (int i = 0; i < S->nsnap; i++) {
            if (i == lp && i != lon && keepn > 1) continue;
            if (sh < 0 || S->snap[i].pos < S->snap[sh].pos) sh = i;
        }
        snap_free(S, sh);
    }
    for (int i = S->nsnap; i < SM_M_SNAPS; i++) // 備用的 buffer
        if (S->snap[i].st.handle) { sm_buf_free(&S->snap[i].st); S->snap[i] = (sm_msnap){0}; }
    sm_mslot_shrink(e->E, S, imin(imax(S->kvlen, S->pos) + P_MARGIN, e->max_ctx)); // 失敗：留著原本的
    const size_t b1 = sm_mslot_used(S);
    return b0 > b1 ? b0 - b1 : 0;
}
size_t sm_engine_par_shrink(sm_engine *e, unsigned long long busy) {
    size_t f = 0;
    for (int i = 0; e && i < e->nslots; i++) if (!(busy >> i & 1)) f += shrink1(e, e->slots[i]);
    return f;
}
int sm_engine_par_trim(sm_engine *e, unsigned long long busy, size_t budget, bool one) {
    if (!e) return 0;
    const double now = sm_now(), idle = env_f("SALMON_SHRINK_IDLE", 60), age = env_f("SALMON_SLOT_AGE", 900);
    if (one || sm_engine_par_mem(e) > budget) {
        const size_t f = sm_engine_par_shrink(e, busy);
        if (one && f >= 256u << 20) return 0;
    } else
        for (int i = 0; i < e->nslots; i++) if (!(busy >> i & 1) && now - e->slots[i]->last > idle) shrink1(e, e->slots[i]);
    int freed = 0;
    while (one ? freed < 1 : sm_engine_par_mem(e) > budget) { // 重算成本 × 近期度最小的先放
        sm_mslot *v = NULL;
        double vs = 1e300;
        for (int i = 0; i < e->nslots; i++) {
            sm_mslot *S = e->slots[i];
            if ((busy >> i & 1) || !S->live || (!e->par_on && i == e->cur)) continue;
            const double sc = keep_of(S) / (1.0 + (now - S->last) / age);
            if (sc < vs) { vs = sc; v = S; }
        }
        if (!v) break;
        sm_mc_evict(e, v); // 最長的可接續狀態寫到 SSD
        sm_mslot_release(v);
        v->kvlen = 0;
        eng_vr_note(v->id, "slot evicted; ");
        freed++;
    }
    return freed;
}

// ---------------------------------------------------------------- 重用狀態的自我檢查（SALMON_VERIFY_REUSE）
int sm_engine_par_verify_pending(sm_engine *e) { (void)e; return eng_vr_pending(); }
void sm_engine_par_verify_stats(sm_engine *e, int out[5]) { (void)e; eng_vr_stats(out); }
int sm_engine_par_verify(sm_engine *e) { // 在另外的 slot 從 0 重算一筆（不接任何快取），比最後位置的 logits
    eng_vr_ev v;
    if (!e || !eng_vr_take(&v)) return -1;
    const double t0 = sm_now();
    sm_mslot *S = sm_mslot_new(e->E, v.n);
    float *lg = malloc(sizeof(float) * SM_VOCAB);
    const bool ok = S && lg && !sm_meng_forward(e->E, S, v.ids, v.n, lg) && !S->bad;
    eng_vr_check(&v, ok ? lg : NULL, sm_now() - t0);
    free(lg);
    if (S) sm_mslot_free(S);
    return eng_vr_pending();
}
