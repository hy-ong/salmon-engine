// engine.h 的 Metal 實作：開關、狀態查詢與單一對話（step / prefill / generate / generate_ex）。
// 其他函式：純 CPU 的在 src/core（engine_cpu.c、vis_img.c）、GPU 介面在 gpu_metal.m、並發（par_*）與 MTP / vision / 除錯在 src/metal 的其他檔。
#include "eng_metal.h"
#include "eng_vr.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

const char *sm_engine_backend_name(void) { return "metal"; }

sm_engine *sm_engine_open(const char *model_dir, int max_ctx, char *err, size_t errlen) {
    sm_engine *e = calloc(1, sizeof *e);
    if (!e || !(e->E = calloc(1, sizeof *e->E))) { free(e); snprintf(err, errlen, "記憶體不夠"); return NULL; }
    if (!sm_meng_open(e->E, model_dir, max_ctx, err, errlen)) { free(e->E); free(e); return NULL; }
    e->max_ctx = max_ctx;
    const char *v = getenv("SALMON_SLOTS");
    int n = v ? atoi(v) : 3;
    n = n < 1 ? 1 : n > SM_PAR_MAX ? SM_PAR_MAX : n;
    for (; e->nslots < n; e->nslots++) { // 記憶體用到才配
        sm_mslot *S = e->slots[e->nslots] = calloc(1, sizeof *S);
        if (!S) break;
        S->id = e->nslots;
        e->sv[e->nslots] = &S->meta;
        S->tag = -1;
    }
    bool ok = sm_mc_open(e, err, errlen);
    if (ok && (e->nslots < n || !sm_mslot_reserve(e->E, e->slots[0], 1))) {
        snprintf(err, errlen, "配置 slot 失敗：%s", sm_merr());
        ok = false;
    }
    if (!ok) { sm_engine_close(e); return NULL; }
    return e;
}
void sm_engine_close(sm_engine *e) {
    if (!e) return;
    if (e->par) sm_mpar_free(e->par);
    for (int i = 0; i < e->nslots; i++) sm_mslot_free(e->slots[i]);
    sm_meng_close(e->E);
    free(e->E);
    free(e);
}
const sm_model *sm_engine_model(const sm_engine *e) { return e->E->m; }
const char *sm_engine_backend_error(const sm_engine *e) { return e ? NULL : "Metal engine: not opened"; }
int sm_engine_pos(const sm_engine *e) { return e ? e->slots[e->cur]->pos : 0; }
sm_gpu *sm_engine_gpu(sm_engine *e) { return e ? e->E->g : NULL; }
double sm_engine_last_gpu_ms(const sm_engine *e) { return e ? e->E->last_ms : 0; }
void sm_engine_dc_stats(sm_engine *e, long long out[SM_DC_NSTAT]) {
    for (int k = 0; k < SM_DC_NSTAT; k++) out[k] = e ? __atomic_load_n(&e->dcs[k], __ATOMIC_RELAXED) : 0;
}
void sm_engine_set_cache_dir(sm_engine *e, const char *dir) {
    if (!e) return;
    snprintf(e->cache_dir, sizeof e->cache_dir, "%s", dir ? dir : "");
    if (e->cache_dir[0]) mkdir(e->cache_dir, 0755);
}
static void note(const char *what) { fprintf(stderr, "[engine] %s：%s\n", what, sm_merr()); }

// ================================================================ step / prefill / generate（run 用：接著目前的位置）
void sm_engine_reset(sm_engine *e) {
    if (!e) return;
    sm_mslot *S = e->slots[e->cur];
    sm_mc_drop_after(S, 0);
    sm_mslot_reset(S);
    S->kvlen = 0;
}
// 逐 token / 接著算會改寫目前位置之後的 token 與 KV：比那裡長的快照不能再用
static sm_mslot *cur_at(sm_engine *e) {
    sm_mslot *S = e->slots[e->cur];
    if (!sm_mslot_alloc(e->E, S)) return NULL;
    sm_mc_drop_after(S, S->pos);
    S->kvlen = S->pos;
    return S;
}
const float *sm_engine_step(sm_engine *e, int32_t token, float *dump_layers) {
    if (dump_layers) { sm_mfail("Metal 後端沒有逐層 dump"); note("step"); return NULL; }
    sm_mslot *S = cur_at(e);
    const sm_mseq q = {.s = S, .tok = &token, .n = 1};
    if (!S || !sm_meng_fwd(e->E, &q, 1, SM_MF_LAST)) { note("step"); return NULL; }
    if (S->bad) { sm_mc_poison(e, S); return NULL; }
    S->kvlen = S->pos;
    return sm_meng_logits(e->E, 0);
}
const float *sm_engine_prefill(sm_engine *e, const int32_t *ids, int n, float *dump, double *gpu_ms) {
    (void)dump; // 同 CUDA：prefill 不寫
    if (gpu_ms) *gpu_ms = 0;
    sm_mslot *S = cur_at(e);
    if (!S || n < 1) { note("prefill"); return NULL; }
    double t = 0;
    for (int i = 0; i < n;) {
        const int m = n - i < e->E->tmax ? n - i : e->E->tmax;
        const sm_mseq q = {.s = S, .tok = ids + i, .n = m};
        if (!sm_meng_fwd(e->E, &q, 1, SM_MF_PF | (i + m == n ? SM_MF_LAST : 0))) { note("prefill"); return NULL; }
        if (S->bad) { sm_mc_poison(e, S); return NULL; }
        t += e->E->last_ms;
        i += m;
    }
    S->kvlen = S->pos;
    e->E->last_ms = t;
    if (gpu_ms) *gpu_ms = t;
    return sm_meng_logits(e->E, 0);
}

enum { KV_AHEAD = 4096 }; // 生成時一次多配幾個 token 的 KV（不照 max_tokens 一次配滿：GPU 會把整塊 buffer 留在記憶體）
// decode 迴圈：t 是已取樣、還沒餵的 token（已算進 *got）。每步：編好下一步 → 等這一步 → 取樣 → 送出下一步 → 才呼叫 cb，
// 所以 GPU 只在取樣時空著。停止 token 不餵；cb 說停或達上限時最後那個 token 可能已餵（同 CUDA 的裝置端迴圈）
static int decode_loop(sm_engine *e, sm_mslot *S, int32_t t, const sm_gen *g, sm_tok_cb cb, void *ctx, int32_t *out, int *got, unsigned long long *rng, double *gpu_ms) {
    sm_meng *E = e->E;
    if (S->pos + 2 >= E->max_ctx) return SM_FIN_CTX;
    sm_batch *b = sm_meng_dec_enc(E, S, S->pos);
    if (!b) return SM_FIN_ERROR;
    sm_meng_dec_run(E, S, b, t);
    for (;;) {
        const bool more = S->pos + 3 < E->max_ctx && *got + 1 < g->max_tokens; // 這一步的 token 之後還要不要再餵
        const bool grow = more && S->pos + 1 >= S->cap; // 下一步放不下：KV 要換 buffer，等這一步跑完才能做
        sm_batch *nx = more && !grow ? sm_meng_dec_enc(E, S, S->pos + 1) : NULL;
        if (!sm_meng_dec_wait(E, S, b)) { sm_batch_cancel(nx); return SM_FIN_ERROR; }
        if (gpu_ms) *gpu_ms += E->last_ms;
        if (more && !grow && !nx) return SM_FIN_ERROR;
        t = sm_engine_sample(sm_meng_logits(E, 0), g, rng);
        for (int i = 0; i < g->nstop; i++)
            if (g->stop[i] == t) { sm_batch_cancel(nx); return SM_FIN_STOP; }
        if (grow && (!sm_mslot_reserve(E, S, S->pos + KV_AHEAD < E->max_ctx ? S->pos + KV_AHEAD : E->max_ctx) || !(nx = sm_meng_dec_enc(E, S, S->pos)))) return SM_FIN_ERROR;
        const bool yl = g->yield && *g->yield; // 已經要讓出：不餵 t，快照停在 prompt + 已生成的前一個位置，下一段才能從那裡接（sn_cont）
        if (yl) { sm_batch_cancel(nx); nx = NULL; }
        if (nx) sm_meng_dec_run(E, S, nx, t);
        if (out) out[*got] = t;
        ++*got;
        // cb 裡才要求讓出（serve 的 solo_cb）：t 已經餵了，這時停下快照會多一個位置、接不上；再走一輪，由上面的 yl 停
        int fin = cb && !cb(ctx, t) ? SM_FIN_CALLBACK : *got >= g->max_tokens ? SM_FIN_LENGTH : yl ? SM_FIN_YIELD : -100;
        if (fin == -100 && !nx) fin = SM_FIN_CTX;
        if (fin != -100) {
            if (nx && !sm_meng_dec_wait(E, S, nx)) return SM_FIN_ERROR;
            return fin;
        }
        b = nx;
    }
}
int sm_engine_generate(sm_engine *e, int n, int32_t *out, double *gpu_ms) {
    if (gpu_ms) *gpu_ms = 0;
    sm_mslot *S = e->slots[e->cur];
    if (!S->live || S->pos < 1) return 0;
    if (S->pos + n + 1 > e->max_ctx) n = e->max_ctx - S->pos - 1;
    if (n <= 0) return 0;
    const sm_gen g = {.top_k = 1, .top_p = 1, .max_tokens = n};
    unsigned long long rng = 0;
    out[0] = sm_engine_sample(sm_meng_logits(e->E, 0), &g, &rng); // 最後一次 step / prefill 的 logits
    int got = 1;
    if (n > 1) {
        double ms = 0;
        cur_at(e);
        if (!sm_mslot_reserve(e->E, S, S->pos + n) || decode_loop(e, S, out[0], &g, NULL, NULL, out, &got, &rng, &ms) == SM_FIN_ERROR) {
            note("generate");
            if (S->bad) sm_mc_poison(e, S);
            return got;
        }
        S->kvlen = S->pos;
        e->E->last_ms = ms;
        if (gpu_ms) *gpu_ms = ms;
    }
    return got;
}

// ================================================================ generate_ex
// PF：長 prompt 每幾個 token 問一次讓不讓（pf_yield）；剩 PF_TAIL 以內的尾巴併進前一段（同 CUDA）
enum { PF = 6144, PF_TAIL = PF / 8 };
int sm_mgen_run(sm_engine *e, sm_mslot *S, const int32_t *prompt, int np, const sm_gen *g, sm_tok_cb cb, void *ctx, sm_gen_stats *st) {
    sm_meng *E = e->E;
    sm_gen_stats dummy;
    if (!st) st = &dummy;
    memset(st, 0, sizeof *st);
    st->prompt = np;
    const double t0 = sm_now();
    if (S->id >= 0 && S->id < 64) e->nf_bad &= ~(1ull << S->id);
    if (np <= 0 || np + 2 >= E->max_ctx) return SM_FIN_CTX;
    if (g->max_tokens <= 0) return SM_FIN_LENGTH;
    unsigned long long rng = g->seed ? g->seed : 0x1234567ull;
    e->npersist = 0;
    for (int i = 0; i < g->npersist && e->npersist < 8; i++) e->persist[e->npersist++] = g->persist[i];
    bool cont;
    const int start = sm_mc_restore(e, S, prompt, np, e->par_on ? S->tag : -1, &cont);
    if (start < 0) { note("restore"); return SM_FIN_ERROR; }
    st->cached = start;
    S->used = ++e->clk;
    S->last = sm_now();
    if (start) eng_vr_mark(S->id);
    eng_vr_note(S->id, "restore %d→%d%s, xs_copy %d; ", start, np, cont ? " cont" : "", e->xs_n);
    const int want = np + (g->max_tokens < KV_AHEAD ? g->max_tokens : KV_AHEAD) + 24;
    if (!sm_mslot_reserve(E, S, want < E->max_ctx ? want : E->max_ctx)) { note("kv"); return SM_FIN_ERROR; }
    int ck[24];
    const int nck = sm_mc_plan(e, start, np, ck);
    if (cont) { // 同一個請求的續接：剩下的 1 個 token 走 decode
        while (S->pos < np) {
            const sm_mseq q = {.s = S, .tok = prompt + S->pos, .n = 1};
            const bool ok = sm_meng_fwd(E, &q, 1, SM_MF_LAST);
            if (S->bad) sm_mc_poison(e, S);
            if (!ok || !S->live || S->pos == 0) { note("prefill"); return SM_FIN_ERROR; }
        }
    } else {
        for (int i = start; i < np;) {
            const int r = np - i, end = g->pf_yield && r > PF && r - PF > PF_TAIL ? i + PF : np;
            if (!sm_mc_prefill(e, S, prompt, end, ck, nck, end == np, NULL)) { note("prefill"); return SM_FIN_ERROR; }
            i = end;
            if (i < np && g->pf_yield(ctx)) {
                sm_mc_snap(e, S);
                st->pf_done = i;
                st->prefill_ms = (sm_now() - t0) * 1e3;
                return SM_FIN_YIELD;
            }
        }
    }
    S->kvlen = np;
    if (e->par_on) eng_vr_capture(S->id, S->tag, prompt, np, sm_meng_logits(E, 0));
    int32_t t = sm_engine_sample(sm_meng_logits(E, 0), g, &rng);
    st->prefill_ms = (sm_now() - t0) * 1e3;
    const double t1 = sm_now();
    int got = 0, fin = -100;
    sm_mc_snap(e, S);
    for (int i = 0; i < g->nstop; i++) if (g->stop[i] == t) fin = SM_FIN_STOP;
    if (fin == -100) {
        got = 1;
        if (cb && !cb(ctx, t)) fin = SM_FIN_CALLBACK;
        else if (got >= g->max_tokens) fin = SM_FIN_LENGTH;
        else if (g->yield && *g->yield) fin = SM_FIN_YIELD;
        else fin = decode_loop(e, S, t, g, cb, ctx, NULL, &got, &rng, NULL);
    }
    if (fin == SM_FIN_ERROR) {
        note("decode");
        if (S->bad) sm_mc_poison(e, S);
    } else if (S->pos > np) { // 生成確定餵進去的 token 也算前綴
        S->kvlen = S->pos;
        sm_mc_snap(e, S);
    }
    st->gen = got;
    st->gen_ms = (sm_now() - t1) * 1e3;
    return fin;
}
// 非並發：共同前綴最長的 slot；太短就用沒配置過的 / 最久沒用的（同 CUDA 的 slot_pick1）
static int slot_pick(const sm_engine *e, const int32_t *prompt, int np) {
    int best = -1, bl = -1, o = 0;
    for (int i = 0; i < e->nslots; i++) {
        const sm_mslot *S = e->slots[i];
        if (!S->live) continue;
        const int c = sm_mc_lcp(sm_mslot_toks(S), S->kvlen, prompt, np);
        if (c > bl) { bl = c; best = i; }
    }
    if (best >= 0 && (bl >= 1024 || bl >= np / 2)) return best;
    for (int i = 0; i < e->nslots; i++) if (!e->slots[i]->live) return i;
    for (int i = 1; i < e->nslots; i++) if (e->slots[i]->used < e->slots[o]->used) o = i;
    return o;
}
int sm_engine_generate_ex(sm_engine *e, const int32_t *prompt, int np, const sm_gen *g, sm_tok_cb cb, void *ctx, sm_gen_stats *st) {
    if (!e->par_on) e->cur = slot_pick(e, prompt, np);
    return sm_mgen_run(e, e->slots[e->cur], prompt, np, g, cb, ctx, st);
}
