// 圖片 → embedding（執行模型見 eng_vis.h；API 見 engine.h / INTERFACES 第 4 節）
#include "eng_vis.h"
#include "kvis/kvis.h"
#include "vis_dev.h"
#include "vis_img.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// ---------------------------------------------------------------- GPU 端
enum { V_QUEUED = 0, V_RUN = 1, V_DONE = 2 }; // 失敗：state < 0（SM_VIS_E_*）
enum { V_INFLIGHT = 2, V_NEV = V_INFLIGHT + 1 }; // poll 時 GPU 上最多排著幾批（一批一段）；eng_vis_ahead 可以再多一批（很多段）

typedef struct {
    bool used;
    unsigned gen;
    int state;
    uint8_t sha[32];
    int gh, gw;              // merge 之後
    sm_dbuf emb;             // FP32 [gh·gw][2048]
    int refs;
    unsigned long long last, seq;
    sm_vis_img *p;           // 編完之前留著（kernel 直接讀 p->im.rgb）
    kvis_job job;
    bool sent;               // job 全部送出了
    cudaEvent_t e0, e1;      // GPU 時間（第一段之前、最後一段之後）
    double t_sub, t_start, t_done;
} vent;

struct eng_vis {
    eng *E;
    cudaStream_t s;
    bool loaded, load_failed;
    sm_dbuf wbuf;
    kvis_w w;
    sm_dbuf ws;
    vent *ent;
    int nent;
    size_t emb_bytes, cache_cap, ws_keep;
    int run;                 // 正在送的項（-1 = 沒有；全部送出後換下一張，做完沒看各自的 e1）
    unsigned long long clock, seq;
    long long n_enc, n_hit;  // 實際編碼 / 共用（快取命中或排隊中）的張數
    double slice_ms;
    cudaEvent_t ev[V_NEV];   // 排著的各批的結束點（環狀，ev_h 起 nev 個）
    int evn[V_NEV];          // 各批有幾段
    int ev_h, nev;
};

static double envd(const char *k, double d) {
    const char *v = getenv(k);
    return v && *v ? atof(v) : d;
}

static int vfail(const char *what, cudaError_t e) {
    fprintf(stderr, "[vision] %s：%s\n", what, cudaGetErrorString(e));
    return SM_VIS_E_GPU;
}

eng_vis *eng_vis_new(eng *E) {
    if (!E->m->vis) return NULL;
    eng_vis *V = calloc(1, sizeof *V);
    if (!V) return NULL;
    V->E = E;
    V->run = -1;
    V->slice_ms = envd("SALMON_VIS_SLICE_MS", 8);
    V->cache_cap = (size_t)(envd("SALMON_VIS_CACHE_MB", 1024) * 1048576.0);
    V->ws_keep = (size_t)(envd("SALMON_VIS_WS_KEEP_MB", 256) * 1048576.0);
    // 優先序：最低（= 引擎 stream 的預設）；排程靠分段，不靠優先序（實測：引擎 stream 改最高優先序時，分段的結果不變、
    // 不分段時 decode 一步仍要 73–144 ms：decode 是一長串相依的小 kernel，每個都要等 encoder 的 block 讓出 SM）
    int lo = 0, hi = 0;
    cudaDeviceGetStreamPriorityRange(&lo, &hi);
    if (cudaStreamCreateWithPriority(&V->s, cudaStreamNonBlocking, lo) != cudaSuccess) { free(V); return NULL; }
    for (int i = 0; i < V_NEV; i++)
        if (cudaEventCreateWithFlags(&V->ev[i], cudaEventDisableTiming) != cudaSuccess) { eng_vis_free(V); return NULL; }
    return V;
}

static void ent_drop(eng_vis *V, vent *t) {
    if (t->emb.dev) { V->emb_bytes -= t->emb.size; sm_dbuf_free(V->E->g, &t->emb); }
    sm_vis_img_free(t->p);
    if (t->e0) cudaEventDestroy(t->e0);
    if (t->e1) cudaEventDestroy(t->e1);
    const unsigned g = t->gen;
    memset(t, 0, sizeof *t);
    t->gen = g + 1;
}

void eng_vis_free(eng_vis *V) {
    if (!V) return;
    if (V->s) cudaStreamSynchronize(V->s);
    for (int i = 0; i < V->nent; i++) if (V->ent[i].used) ent_drop(V, &V->ent[i]);
    free(V->ent);
    sm_dbuf_free(V->E->g, &V->ws);
    sm_dbuf_free(V->E->g, &V->wbuf);
    for (int i = 0; i < V_NEV; i++) if (V->ev[i]) cudaEventDestroy(V->ev[i]);
    if (V->s) cudaStreamDestroy(V->s);
    free(V);
}

// 第一張圖：權重讀進 GPU（0.89 GB），slot 的預算扣掉它
static bool load_w(eng_vis *V) {
    if (V->loaded) return true;
    if (V->load_failed) return false;
    eng *E = V->E;
    const sm_vis *v = E->m->vis;
    char err[512];
    qv_load_stat st;
    if (!sm_vis_load(E->g, v, &V->wbuf, &st, err, sizeof err)) {
        fprintf(stderr, "[vision] %s\n", err);
        V->load_failed = true;
        return false;
    }
    const uint8_t *b = V->wbuf.dev;
#define P(t) ((const uint16_t *)(b + (t).off))
    kvis_w *w = &V->w;
    w->patch_w = P(v->patch_w), w->patch_b = P(v->patch_b), w->pos = P(v->pos);
    for (int l = 0; l < KVIS_DEPTH; l++) {
        const qv_block *s = &v->blk[l];
        kvis_blk *d = &w->blk[l];
        d->n1w = P(s->n1w), d->n1b = P(s->n1b), d->qkv_w = P(s->qkv_w), d->qkv_b = P(s->qkv_b), d->proj_w = P(s->proj_w), d->proj_b = P(s->proj_b);
        d->n2w = P(s->n2w), d->n2b = P(s->n2b), d->fc1_w = P(s->fc1_w), d->fc1_b = P(s->fc1_b), d->fc2_w = P(s->fc2_w), d->fc2_b = P(s->fc2_b);
    }
    w->mnw = P(v->mnw), w->mnb = P(v->mnb), w->mfc1_w = P(v->mfc1_w), w->mfc1_b = P(v->mfc1_b), w->mfc2_w = P(v->mfc2_w), w->mfc2_b = P(v->mfc2_b);
#undef P
    const size_t wb = V->wbuf.size;
    fprintf(stderr, "[vision] 權重載入：%.2f GB，%.2f 秒（%s）\n", wb / 1e9, st.secs, v->src == QV_SRC_STRATA ? "Vision.strata" : "mmproj");
    V->loaded = true;
    return true;
}

static vent *ent_of(eng_vis *V, int h) {
    const int i = h & 0xffff;
    if (h < 0 || i >= V->nent) return NULL;
    vent *t = &V->ent[i];
    return t->used && (t->gen & 0x7fff) == (unsigned)(h >> 16) ? t : NULL;
}
static int h_of(const eng_vis *V, const vent *t) { return (int)((t->gen & 0x7fff) << 16 | (unsigned)(t - V->ent)); }

// 沒人用、做完（或失敗）的項依 LRU 淘汰，直到快取 ≤ cap
static void evict(eng_vis *V, size_t cap) {
    for (;;) {
        vent *o = NULL;
        size_t used = V->emb_bytes;
        for (int i = 0; i < V->nent; i++) {
            vent *t = &V->ent[i];
            if (t->used && !t->refs && t->state != V_QUEUED && t->state != V_RUN && (t->state < 0 || used > cap) && (!o || t->last < o->last)) o = t;
        }
        if (!o) return;
        ent_drop(V, o);
    }
}

int eng_vis_submit(eng_vis *V, sm_vis_img *p) {
    if (!p) return SM_VIS_E_ARG;
    if (!V) { sm_vis_img_free(p); return SM_VIS_E_NOVIS; }
    const int gh = p->im.gh / VIS_MERGE, gw = p->im.gw / VIS_MERGE;
    V->clock++;
    for (int i = 0; i < V->nent; i++) { // 同一張圖：共用（快取命中，或正在算 / 排隊中）
        vent *t = &V->ent[i];
        if (t->used && t->state >= 0 && t->gh == gh && t->gw == gw && !memcmp(t->sha, p->sha, 32)) {
            t->refs++;
            t->last = V->clock;
            V->n_hit++;
            sm_vis_img_free(p);
            return h_of(V, t);
        }
    }
    if (!load_w(V)) { sm_vis_img_free(p); return SM_VIS_E_GPU; }
    int k = -1;
    for (int i = 0; i < V->nent && k < 0; i++) if (!V->ent[i].used) k = i;
    if (k < 0) {
        if (V->nent >= 0xffff) { sm_vis_img_free(p); return SM_VIS_E_NOMEM; }
        vent *ne = realloc(V->ent, sizeof(vent) * (size_t)(V->nent + 1));
        if (!ne) { sm_vis_img_free(p); return SM_VIS_E_NOMEM; }
        V->ent = ne;
        k = V->nent++;
        memset(&V->ent[k], 0, sizeof(vent));
    }
    vent *t = &V->ent[k];
    t->used = true;
    t->state = V_QUEUED;
    memcpy(t->sha, p->sha, 32);
    t->gh = gh, t->gw = gw;
    t->refs = 1;
    t->last = V->clock;
    t->seq = ++V->seq;
    t->p = p;
    t->t_sub = sm_now();
    return h_of(V, t);
}

static void ws_drop(eng_vis *V) { sm_dbuf_free(V->E->g, &V->ws); }

// 還有圖在 GPU 上（送到一半，或全部送出、還沒做完）
static bool busy(const eng_vis *V) {
    for (int i = 0; i < V->nent; i++) if (V->ent[i].used && V->ent[i].state == V_RUN) return true;
    return false;
}

// 開始編下一張（排隊最久的）：ws、輸出、event、kvis_job。前一張可以還在 GPU 上做（同一條 stream，依序用同一份 ws）；
// 但要放記憶體時（ws 不夠大、快取要淘汰）先不開始，等前面的做完：cudaFree 會等整個裝置，host 會卡在這裡
static void start_next(eng_vis *V) {
    vent *t = NULL;
    for (int i = 0; i < V->nent; i++) {
        vent *c = &V->ent[i];
        if (c->used && c->state == V_QUEUED && (!t || c->seq < t->seq)) t = c;
    }
    const bool bz = busy(V);
    if (!t) {
        if (!bz && V->ws.size > V->ws_keep) ws_drop(V); // 大圖的 ws（16384 token 時 2.42 GB）不留著
        return;
    }
    const int pgh = t->p->im.gh, pgw = t->p->im.gw; // patch 格數
    const size_t need = kvis_ws_bytes(pgh, pgw);
    const size_t eb = (size_t)t->gh * t->gw * KVIS_OUT * sizeof(float);
    if (bz && (V->ws.size < need || V->emb_bytes + eb > V->cache_cap)) return;
    int rc = 0;
    if (!need) rc = SM_VIS_E_ARG;
    if (!rc && V->ws.size < need) {
        ws_drop(V);
        if (!sm_dbuf_new(V->E->g, need, &V->ws)) { fprintf(stderr, "[vision] ws %.2f GB：%s\n", need / 1e9, sm_gpu_error()); rc = SM_VIS_E_GPU; }
    }
    evict(V, V->cache_cap > eb ? V->cache_cap - eb : 0);
    if (!rc && !sm_dbuf_new(V->E->g, eb, &t->emb)) { fprintf(stderr, "[vision] embedding %.1f MB：%s\n", eb / 1e6, sm_gpu_error()); rc = SM_VIS_E_GPU; }
    if (!rc) V->emb_bytes += eb;
    if (!rc && (cudaEventCreate(&t->e0) != cudaSuccess || cudaEventCreate(&t->e1) != cudaSuccess)) rc = SM_VIS_E_GPU;
    if (!rc && kvis_job_init(&t->job, &V->w, t->p->im.rgb, pgh, pgw, t->emb.dev, V->ws.dev)) rc = SM_VIS_E_ARG;
    if (!rc && cudaEventRecord(t->e0, V->s) != cudaSuccess) rc = SM_VIS_E_GPU;
    if (rc) {
        t->state = rc;
        sm_vis_img_free(t->p);
        t->p = NULL;
        return;
    }
    t->state = V_RUN;
    t->t_start = sm_now();
    V->n_enc++;
    V->run = (int)(t - V->ent);
}

// 收掉 GPU 做完的批次與圖。wait：先等最早的那一批（不空轉）
static void reap(eng_vis *V, bool wait) {
    while (V->nev) {
        const cudaError_t e = wait ? cudaEventSynchronize(V->ev[V->ev_h]) : cudaEventQuery(V->ev[V->ev_h]);
        if (e == cudaErrorNotReady) break;
        wait = false;
        V->ev_h = (V->ev_h + 1) % V_NEV;
        V->nev--;
        if (e != cudaSuccess && V->run >= 0) {
            V->ent[V->run].state = vfail("encoder", e);
            V->run = -1;
        }
    }
    bool done = false;
    for (int i = 0; i < V->nent; i++) { // 全部送出的圖：最後一段之後的 e1
        vent *t = &V->ent[i];
        if (!t->used || t->state != V_RUN || !t->sent) continue;
        const cudaError_t e = cudaEventQuery(t->e1);
        if (e == cudaErrorNotReady) continue;
        t->state = e == cudaSuccess ? V_DONE : vfail("encoder", e);
        t->t_done = sm_now();
        sm_vis_img_free(t->p); // kernel 讀完了
        t->p = NULL;
        done = true;
    }
    if (done) evict(V, V->cache_cap);
}

// 送出接下來的最多 n 段（一張送完接著下一張），共用一個結束點。每段的大小都是 slice_ms：一次多排幾段只是排得久，單一 kernel 不會變長。
// 回傳送了幾段（0 = 沒有圖要編，或下一張要等前面的做完）
static int submit(eng_vis *V, int n) {
    int k = 0;
    while (k < n) {
        if (V->run < 0) start_next(V);
        if (V->run < 0) break;
        vent *t = &V->ent[V->run];
        int more = 0;
        const int rc = kvis_job_run(V->s, &t->job, V->slice_ms, &more);
        if (rc) { // 失敗：換下一張（之前送出的段在同一條 stream 上，先做完）
            t->state = rc < 0 ? SM_VIS_E_ARG : vfail("kvis_job_run", (cudaError_t)rc);
            if (rc < 0) fprintf(stderr, "[vision] kvis_job_run：參數錯\n");
            V->run = -1;
            continue;
        }
        k++;
        if (more) continue;
        const cudaError_t e = cudaEventRecord(t->e1, V->s);
        if (e == cudaSuccess) t->sent = true;
        else t->state = vfail("cudaEventRecord", e);
        V->run = -1;
    }
    if (!k) return 0;
    const int q = (V->ev_h + V->nev) % V_NEV;
    const cudaError_t e = cudaEventRecord(V->ev[q], V->s);
    if (e == cudaSuccess) { V->evn[q] = k; V->nev++; }
    else if (V->run >= 0) { V->ent[V->run].state = vfail("cudaEventRecord", e); V->run = -1; }
    return k;
}

// 推進：收掉做完的 → 補送新的段（GPU 上最多 V_INFLIGHT 批）
static void pump(eng_vis *V, bool wait) {
    reap(V, wait);
    while (V->nev < V_INFLIGHT && submit(V, 1)) {}
}

void eng_vis_ahead(eng_vis *V, double ms) {
    if (!V) return;
    reap(V, false);
    if (V->nev == V_NEV) return;
    int n = V->slice_ms > 0 ? (int)(ms / V->slice_ms) : 1; // ≤ 0（測試）：一段就是整張
    for (int i = 0; i < V->nev; i++) n -= V->evn[(V->ev_h + i) % V_NEV]; // 還排著的也算
    submit(V, n);
}

int eng_vis_poll(eng_vis *V, int h) {
    if (!V) return SM_VIS_E_NOVIS;
    vent *t = ent_of(V, h);
    if (!t) return SM_VIS_E_ARG;
    pump(V, false);
    return t->state == V_DONE ? 1 : t->state < 0 ? t->state : 0;
}

int eng_vis_wait(eng_vis *V, int h) {
    if (!V) return SM_VIS_E_NOVIS;
    for (;;) {
        vent *t = ent_of(V, h);
        if (!t) return SM_VIS_E_ARG;
        if (t->state == V_DONE) return 1;
        if (t->state < 0) return t->state;
        pump(V, true);
    }
}

bool eng_vis_get(eng_vis *V, int h, int r0, sm_img *out) {
    vent *t = V ? ent_of(V, h) : NULL;
    if (!t || t->state != V_DONE || !out) return false;
    *out = (sm_img){r0, t->gh, t->gw, {0}, t->emb.dev, 0};
    memcpy(out->sha, t->sha, 32);
    t->last = ++V->clock;
    return true;
}

void eng_vis_release(eng_vis *V, int h) {
    vent *t = V ? ent_of(V, h) : NULL;
    if (!t || t->refs <= 0) return;
    t->refs--;
    if (!t->refs) evict(V, V->cache_cap); // 失敗的項沒人用了就清掉；成功的照 LRU 留著
}

size_t eng_vis_bytes(const eng_vis *V) { return V ? V->emb_bytes + V->ws.size : 0; }

size_t eng_vis_trim(eng_vis *V) {
    if (!V) return 0;
    const size_t b0 = eng_vis_bytes(V);
    evict(V, 0);
    if (!busy(V)) {
        bool queued = false;
        for (int i = 0; i < V->nent; i++) queued |= V->ent[i].used && V->ent[i].state == V_QUEUED;
        if (!queued) ws_drop(V);
    }
    return b0 - eng_vis_bytes(V);
}

bool eng_vis_stats(eng_vis *V, int h, double t[3]) {
    vent *e = V ? ent_of(V, h) : NULL;
    if (!e) return false;
    t[0] = e->t_start > 0 ? (e->t_start - e->t_sub) * 1e3 : 0;
    float ms = 0;
    t[1] = e->state == V_DONE && e->e0 && cudaEventElapsedTime(&ms, e->e0, e->e1) == cudaSuccess ? ms : 0;
    t[2] = e->t_done > 0 ? (e->t_done - e->t_start) * 1e3 : 0;
    return true;
}

void eng_vis_set_slice(eng_vis *V, double ms) { if (V) V->slice_ms = ms; }
void eng_vis_counts(const eng_vis *V, long long *encoded, long long *hits) {
    if (encoded) *encoded = V ? V->n_enc : 0;
    if (hits) *hits = V ? V->n_hit : 0;
}
void eng_vis_img_ms(const sm_vis_img *p, double ms[4]) {
    ms[0] = p->im.ms_decode, ms[1] = p->im.ms_orient, ms[2] = p->im.ms_resize, ms[3] = p->ms_sha;
}
