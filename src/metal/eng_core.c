// Metal 的 Qwen4 引擎：權重、slot、forward（介面見 eng_metal.h）。
// 層的順序、延後的殘差、PLE 的位置照 CUDA 的 encode（src/cuda/eng_core.c）GGUF 分支；kernel 的 buffer 編號與 grid 照 kernels/q4_*.metal。
#include "eng_metal.h"
#include "gguf.h"
#include "plat.h"
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static const char SRC[] = {
#embed "kernels/q4_base.metal"
    ,
#embed "kernels/q4_dense.metal"
    ,
#embed "kernels/q4_hc.metal"
    ,
#embed "kernels/q4_gdn.metal"
    ,
#embed "kernels/q4_ple.metal"
    ,
#embed "kernels/q4_moe.metal"
    ,
#embed "kernels/q4_attn.metal"
    ,
#embed "kernels/q4_mm.metal"
    ,
#embed "kernels/q4_eng.metal"
};

enum { D = SM_HIDDEN, HCD = SM_HCD, V = SM_VOCAB, TK = SM_TOPK, ATT_CH = 128, EOS = 248044 }; // ATT_CH：attention 核心一次幾列（part、score 的大小）
static char g_err[1024];
const char *sm_merr(void) { return g_err; }
bool sm_mfail(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof g_err, fmt, ap);
    va_end(ap);
    return false;
}
static size_t up(size_t n, size_t a) { return (n + a - 1) / a * a; }

// ================================================================ 權重
// 檔案 mmap 後直接包成 Metal buffer（不複製）。擺放計畫（m->plan）裡在檔案中連續的矩陣直接指到檔案；
// 載入時重排過的（V head 的順序、indexer 的 q | k 相鄰、eh_proj 切半）照計畫讀進一塊一般 buffer
enum { WMAX = 256, OWN_MAX = 512 };
typedef struct { int file; uint64_t off, n; sm_buf b; } wseg;
struct sm_mweights {
    int fd[2];
    uint8_t *map[2];
    size_t len[2];
    wseg seg[WMAX];
    int nseg;
    struct { uint64_t dev; size_t n; sm_buf b; } own[OWN_MAX]; // 依裝置映像的位置
    int nown;
    int hint; // dev_ref 上次找到的計畫段（expert 依序查，不必每次從頭找）
    sm_buf mem; // m->mem（前處理過的小 tensor）
};

static bool seg_find(const struct sm_mweights *w, int file, uint64_t off, uint64_t n, sm_mref *o) {
    for (int i = 0; i < w->nseg; i++) {
        const wseg *s = &w->seg[i];
        if (s->file == file && off >= s->off && off + n <= s->off + s->n) { *o = (sm_mref){&s->b, off - s->off}; return true; }
    }
    return false;
}
static bool seg_add(sm_meng *E, int file, uint64_t off, uint64_t end) {
    struct sm_mweights *w = E->w;
    const size_t pg = (size_t)getpagesize();
    if (w->nseg >= WMAX) return sm_mfail("權重分段太多");
    wseg *s = &w->seg[w->nseg];
    s->file = file;
    s->off = off / pg * pg;
    s->n = (end < w->len[file] ? up(end, pg) : end) - s->off;
    if (s->off + s->n > w->len[file]) s->n = w->len[file] - s->off;
    if (!sm_buf_wrap(E->g, w->map[file] + s->off, s->n, &s->b)) return sm_mfail("權重包成 Metal buffer 失敗（%.2f GB）", (double)s->n / 1e9);
    w->nseg++;
    E->weight_bytes += s->n;
    return true;
}
// 裝置映像的 [dev, dev + n) → buffer
static bool dev_ref(sm_meng *E, uint64_t dev, size_t n, sm_mref *o) {
    struct sm_mweights *w = E->w;
    const sm_gplan *pl = E->m->plan;
    for (int j = 0; j < pl->np; j++) {
        const int i = (w->hint + j) % pl->np;
        const sm_gpiece *p = &pl->p[i];
        if (p->kind == SM_PL_COPY && dev >= p->dev && dev + n <= p->dev + p->n && !((p->off + dev - p->dev) & 1) &&
            seg_find(w, p->file, p->off + (dev - p->dev), n, o)) { w->hint = i; return true; }
    }
    for (int i = 0; i < w->nown; i++)
        if (dev >= w->own[i].dev && dev + n <= w->own[i].dev + w->own[i].n) { *o = (sm_mref){&w->own[i].b, dev - w->own[i].dev}; return true; }
    if (w->nown >= OWN_MAX) return sm_mfail("重排的權重太多");
    sm_buf b;
    if (!sm_buf_new(E->g, up(n, 16), &b)) return sm_mfail("配置權重失敗（%zu 位元組）", n);
    if (!sm_gplan_read(pl, w->fd, dev, b.ptr, n)) { sm_buf_free(&b); return sm_mfail("照計畫讀權重失敗（裝置映像 %llu 起 %zu 位元組）", (unsigned long long)dev, n); }
    w->own[w->nown].dev = dev;
    w->own[w->nown].n = n;
    w->own[w->nown].b = b;
    *o = (sm_mref){&w->own[w->nown++].b, 0};
    E->weight_bytes += n;
    return true;
}
static bool t_ref(sm_meng *E, const st_tensor *t, uint64_t off, size_t n, sm_mref *o) {
    if (!t) return sm_mfail("缺少 tensor");
    if (off + n > t->nbytes) return sm_mfail("%s：讀取範圍超出 tensor", t->name);
    const st_file *mem = E->m->mem, *reg = E->m->plan->region;
    if (t >= mem->tensors && t < mem->tensors + mem->ntensors) {
        *o = (sm_mref){&E->w->mem, t->offset + off};
        return t->offset + off + n <= E->w->mem.size || sm_mfail("%s：超出前處理記憶體", t->name);
    }
    if (t >= reg->tensors && t < reg->tensors + reg->ntensors) return dev_ref(E, t->offset + off, n, o);
    return sm_mfail("%s：不在已知的區域", t->name);
}
bool sm_mbind_mat(sm_meng *E, const sm_mat *m, sm_mmat *o) {
    if (!m->t || (m->fmt != SQ_Q8_0 && m->fmt != SQ_BF16)) return sm_mfail("矩陣 %s 的格式 %d 不支援", m->t ? m->t->name : "?", m->fmt);
    const size_t rb = m->fmt == SQ_BF16 ? (size_t)m->in * 2 : (size_t)m->in / 32 * 34;
    *o = (sm_mmat){.N = m->out, .K = m->in, .bf = m->fmt == SQ_BF16};
    return t_ref(E, m->t, m->off, rb * (size_t)m->out, &o->w);
}
bool sm_mbind_vec(sm_meng *E, sm_t t, sm_mref *o) { return t_ref(E, t, 0, t ? t->nbytes : 0, o); }

static bool vec(sm_meng *E, sm_t t, size_t n, sm_mref *o) {
    if (!t || t->nbytes != n * 4) return sm_mfail("tensor %s 的大小不是 %zu 個 FP32", t ? t->name : "?", n);
    return sm_mbind_vec(E, t, o);
}
static bool mat(sm_meng *E, const sm_mat *m, int N, int K, int bf, sm_mmat *o) {
    if (!sm_mbind_mat(E, m, o)) return false;
    return (o->N == N && o->K == K && o->bf == bf) || sm_mfail("%s：[%d][%d] bf=%d，要 [%d][%d] bf=%d", m->t->name, o->N, o->K, o->bf, N, K, bf);
}
static bool hcw(sm_meng *E, const sm_hyper *H, sm_mhc *o) {
    o->inject = H->inject.t != NULL;
    if (!vec(E, H->norm, HCD, &o->norm) || !mat(E, &H->up, HCD, SM_HC_LOWRANK, 1, &o->up)) return false;
    // down 與 inject 要相鄰（q4_hc_down 當成一個 [260][8192]）
    sm_mat di = H->down;
    if (o->inject) {
        if (H->inject.t != H->down.t || H->inject.off != H->down.off + (uint64_t)SM_HC_LOWRANK * HCD * 2) return sm_mfail("%s：inject 沒有接在 down 後面", H->down.t->name);
        di.out += SM_HC;
    }
    return mat(E, &di, SM_HC_LOWRANK + (o->inject ? SM_HC : 0), HCD, 1, &o->di);
}
static bool layer(sm_meng *E, const sm_layer *L, sm_mlayer *o) {
    o->att = L->full_attn;
    if (!hcw(E, &L->attn_hc, &o->ahc) || !hcw(E, &L->mlp_hc, &o->mhc)) return false;
    if (o->att) {
        const sm_attn *A = &L->att;
        sm_mat ix = A->idx_q;
        ix.out = 640;
        if (A->idx_k.t != A->idx_q.t || A->idx_k.off != A->idx_q.off + (uint64_t)512 * D * 2) return sm_mfail("indexer 的 q、k 不相鄰");
        if (!mat(E, &A->q, 8192, D, 0, &o->q) || !mat(E, &A->k, 512, D, 0, &o->k) || !mat(E, &A->v, 512, D, 0, &o->v) || !mat(E, &A->o, D, 4096, 0, &o->o) ||
            !mat(E, &ix, 640, D, 1, &o->idx) || !vec(E, A->q_norm, 256, &o->qn) || !vec(E, A->k_norm, 256, &o->kn) || !vec(E, A->idx_q_norm, 128, &o->iqn) ||
            !vec(E, A->idx_k_norm, 128, &o->ikn)) return false;
    } else {
        const sm_deltanet *N = &L->lin;
        if (!mat(E, &N->qkv, 8192, D, 0, &o->qkv) || !mat(E, &N->z, 4096, D, 0, &o->z) || !mat(E, &N->a, 32, D, 1, &o->a) || !mat(E, &N->b, 32, D, 1, &o->b) ||
            !mat(E, &N->out, D, 4096, 0, &o->out) || !vec(E, N->conv1d, 8192 * 4, &o->conv) || !vec(E, N->A_neg, 32, &o->aneg) ||
            !vec(E, N->dt_bias, 32, &o->dtb) || !vec(E, N->norm, 128, &o->nrm)) return false;
    }
    const sm_moe *M = &L->moe;
    if (!mat(E, &M->router, SM_EXPERTS, D, 1, &o->router) || !mat(E, &M->sh_gate_w, 1, D, 1, &o->sgw) || !mat(E, &M->sh_gate, 512, D, 0, &o->sg) ||
        !mat(E, &M->sh_up, 512, D, 0, &o->su) || !mat(E, &M->sh_down, D, 512, 0, &o->sd)) return false;
    // routed expert：計畫把三個 tensor 交錯成 slab，檔案裡各自連續 → 直接用檔案，每個 expert 一個 tensor 的間距
    const uint64_t one = 512 * 2176, gu = 1024 * 2176; // gate / up 各 512 列 × 2176；down 2048 列 × 544（同大小）
    sm_mref *r[3] = {&o->eg, &o->eu, &o->ed};
    for (int e = 0; e < SM_EXPERTS; e++) {
        const sm_expert *x = &M->ex[e];
        if (x->gu != SQ_Q8_0 || x->dn != SQ_Q8_0 || x->dn_off != gu) return sm_mfail("expert %d 的格式不支援", e);
        for (int k = 0; k < 3; k++) {
            sm_mref q;
            if (!t_ref(E, M->slab, x->off + (uint64_t)k * one, one, &q)) return false;
            if (!e) *r[k] = q;
            else if (q.b != r[k]->b || q.off != r[k]->off + (uint64_t)e * one) return sm_mfail("expert 的權重在檔案裡不連續（%d）", e);
        }
    }
    o->estride = one;
    return true;
}

// 冷啟動：多執行緒把要用的範圍讀進 page cache（GPU 逐頁 fault 很慢）
typedef struct { int fd; uint64_t off, end; _Atomic uint64_t *next; _Atomic int *bad; } warm_arg;
static void *warm_run(void *p) {
    warm_arg *a = p;
    const size_t C = 16u << 20;
    char *b = malloc(C);
    if (!b) { *a->bad = 1; return NULL; }
    for (;;) {
        const uint64_t o = atomic_fetch_add(a->next, C);
        if (o >= a->end) break;
        const size_t n = a->end - o < C ? (size_t)(a->end - o) : C;
        for (size_t g = 0; g < n;) {
            const ssize_t r = pread(a->fd, b + g, n - g, (off_t)(o + g));
            if (r <= 0) { *a->bad = 1; free(b); return NULL; }
            g += (size_t)r;
        }
    }
    free(b);
    return NULL;
}
static bool warm(int fd, uint64_t off, uint64_t end) {
    _Atomic uint64_t next = off;
    _Atomic int bad = 0;
    warm_arg a = {fd, off, end, &next, &bad};
    pthread_t th[8];
    int n = 0;
    while (n < 8 && !pthread_create(&th[n], NULL, warm_run, &a)) n++;
    if (!n) warm_run(&a);
    for (int i = 0; i < n; i++) pthread_join(th[i], NULL);
    return !bad;
}
static int by_off(const void *a, const void *b) {
    const sm_gtensor *x = *(const sm_gtensor *const *)a, *y = *(const sm_gtensor *const *)b;
    return x->off < y->off ? -1 : x->off > y->off;
}
static bool weights(sm_meng *E) {
    sm_model *m = E->m;
    struct sm_mweights *w = E->w = calloc(1, sizeof *w);
    if (!w) return sm_mfail("記憶體不夠");
    w->fd[0] = w->fd[1] = -1;
    const double t0 = sm_now();
    const sm_gguf *gg[2] = {m->gg, m->has_mtp ? m->gg_mtp : NULL};
    for (int f = 0; f < 2; f++) {
        if (!gg[f]) continue;
        struct stat sb;
        if ((w->fd[f] = open(gg[f]->path, O_RDONLY | O_CLOEXEC)) < 0 || fstat(w->fd[f], &sb)) return sm_mfail("開不了 %s", gg[f]->path);
        w->len[f] = (size_t)sb.st_size;
        void *p = mmap(NULL, w->len[f], PROT_READ, MAP_SHARED, w->fd[f], 0);
        if (p == MAP_FAILED) return sm_mfail("mmap 失敗：%s", gg[f]->path);
        w->map[f] = p;
        const sm_gtensor **t = malloc(sizeof *t * (size_t)gg[f]->nt);
        if (!t) return sm_mfail("記憶體不夠");
        int n = 0;
        for (int i = 0; i < gg[f]->nt; i++) {
            const char *nm = gg[f]->t[i].name;
            if (f == 1 && (!strcmp(nm, "token_embd.weight") || !strcmp(nm, "output.weight"))) continue; // 與主檔重複
            t[n++] = &gg[f]->t[i];
        }
        qsort(t, (size_t)n, sizeof *t, by_off);
        // 相鄰的 tensor 併成一塊（≤ 16 GB），一個 tensor 不跨塊
        bool ok = true;
        for (int i = 0; i < n && ok;) {
            const uint64_t a = t[i]->off;
            uint64_t e = a + t[i]->bytes;
            const bool ple = !strcmp(t[i]->name, "per_layer_token_embd.weight");
            int j = i + 1;
            for (; !ple && j < n && t[j]->off - e < (1u << 20) && t[j]->off + t[j]->bytes - a <= (16ull << 30) && strcmp(t[j]->name, "per_layer_token_embd.weight"); j++)
                e = t[j]->off + t[j]->bytes;
            ok = (warm(w->fd[f], a, e) || sm_mfail("讀 %s 失敗", gg[f]->path)) && seg_add(E, f, a, e);
            i = j;
        }
        free(t);
        if (!ok) return false;
    }
    const st_file *mem = m->mem;
    if (!sm_buf_new(E->g, up(mem->size, 16), &w->mem)) return sm_mfail("配置前處理的權重失敗");
    memcpy(w->mem.ptr, mem->map, mem->size);

    for (int l = 0; l < SM_LAYERS; l++) {
        if (m->layers[l].full_attn != (l % 4 == 3)) return sm_mfail("第 %d 層的種類不對", l);
        if (!layer(E, &m->layers[l], &E->L[l])) return false;
    }
    if (!hcw(E, &m->mixer, &E->mixer) || E->mixer.inject) return sm_mfail("mixer 的權重不對：%s", g_err);
    sm_mmat em;
    if (!mat(E, &m->embed, V, D, 0, &em) || !mat(E, &m->lm_head, V, D, 0, &E->lm)) return false;
    E->embed = em.w;
    const sm_ple *P = &m->layers[SM_PLE_LAYER].ple;
    if (!mat(E, &P->key, HCD, D, 0, &E->ple_key) || !mat(E, &P->value, D, D, 0, &E->ple_val) || !vec(E, P->norm_key, HCD, &E->ple_nk) ||
        !vec(E, P->norm_query, HCD, &E->ple_nq) || !vec(E, P->norm_conv, HCD, &E->ple_nc) || !vec(E, P->conv1d, HCD * 4, &E->ple_cw)) return false;
    const sm_ple_tab *pt = &m->ple_tab;
    if (pt->row_bytes != 136 || pt->rows * 136 > pt->len || !seg_find(w, 0, pt->off, pt->len, &E->ple_tab)) return sm_mfail("PLE 表的格式不對");
    if (m->has_mtp) {
        if (!layer(E, &m->mtp, &E->mtp) || !hcw(E, &m->mtp_mixer, &E->mtp_mixer) || !mat(E, &m->mtp_fc_emb, D, D, 0, &E->mtp_fc_emb) ||
            !mat(E, &m->mtp_fc_hidden, D, D, 0, &E->mtp_fc_hidden) || !vec(E, m->mtp_norm_emb, D, &E->mtp_ne) || !vec(E, m->mtp_norm_hidden, HCD, &E->mtp_nh)) return false;
    }
    fprintf(stderr, "[engine] 權重 %.2f GB（%d 塊直接對應檔案、%d 塊重排），%.1f 秒\n", (double)E->weight_bytes / 1e9, w->nseg, w->nown, sm_now() - t0);
    return true;
}
static void weights_free(struct sm_mweights *w) {
    if (!w) return;
    for (int i = 0; i < w->nseg; i++) sm_buf_free(&w->seg[i].b);
    for (int i = 0; i < w->nown; i++) sm_buf_free(&w->own[i].b);
    sm_buf_free(&w->mem);
    for (int f = 0; f < 2; f++) {
        if (w->map[f]) munmap(w->map[f], w->len[f]);
        if (w->fd[f] >= 0) close(w->fd[f]);
    }
    free(w);
}

// ================================================================ 開 / 關
static const struct { const char *n; unsigned th; } KN[MK_N] = {
    [MK_Q8] = {"q4_q8_mv", 256}, [MK_Q8S] = {"q4_q8_mv512", 256}, [MK_BF] = {"q4_bf_mv", 256}, [MK_SILUMUL] = {"q4_silu_mul", 32},
    [MK_EMBED] = {"q4_embed", 64}, [MK_RESID] = {"q4_resid", 128}, [MK_NF] = {"q4_nonfinite", 32}, [MK_HCD] = {"q4_hc_down", 256},
    [MK_HCU] = {"q4_hc_up", 256}, [MK_HCPRE] = {"q4_hc_pre", 256}, [MK_HCMID] = {"q4_hc_mid", 4}, [MK_HCMIX] = {"q4_hc_mix", 32},
    [MK_GCONV] = {"q4_gdn_conv", 128}, [MK_GGATE] = {"q4_gdn_gate", 32}, [MK_GSTEP] = {"q4_gdn_step", 256}, [MK_GOUT] = {"q4_gdn_out", 256},
    [MK_PGATHER] = {"q4_ple_gather", 64}, [MK_PGATE] = {"q4_ple_gate", 256}, [MK_PCONV] = {"q4_ple_conv", 128}, [MK_RSEL] = {"q4_router_sel", 32},
    [MK_MGU] = {"q4_moe_gu", 256}, [MK_MDN] = {"q4_moe_dn", 256}, [MK_MCMB] = {"q4_moe_cmb", 32}, [MK_MSORT] = {"q4_moe_sort", 256},
    [MK_MGATHER] = {"q4_moe_gather", 32}, [MK_MSCAT] = {"q4_moe_scatter", 32}, [MK_APREP] = {"q4_attn_prep", 256}, [MK_SCORE] = {"q4_qsa_score", 256},
    [MK_TOPK] = {"q4_qsa_topk", 512}, [MK_ATTN] = {"q4_attn", 256}, [MK_AMERGE] = {"q4_attn_merge", 256}, [MK_MIN] = {"q4_mm_in", 256},
    [MK_MINS] = {"q4_mm_in_silu", 256}, [MK_MMQ8] = {"q4_mm_q8", 128}, [MK_MMBF] = {"q4_mm_bf", 128}, [MK_MMGU] = {"q4_moe_mm_gu", 128},
    [MK_MMDN] = {"q4_moe_mm_dn", 128}, [MK_COPY] = {"q4_copy", 256},
};
static bool kernels(sm_meng *E) {
    char *err = calloc(1, 16384);
    if (!err) return sm_mfail("記憶體不夠");
    const bool ok = sm_gpu_compile(E->g, SRC, sizeof SRC, err, 16384);
    if (!ok) sm_mfail("kernel 編譯失敗：%.900s", err);
    free(err);
    if (!ok) return false;
    for (int i = 0; i < MK_N; i++) {
        sm_kernel *k = E->k[i] = sm_kernel_get(E->g, KN[i].n);
        if (!k) return sm_mfail("沒有 kernel %s", KN[i].n);
        if (sm_kernel_simd_width(k) != 32) return sm_mfail("kernel %s 的 SIMD 寬度是 %u（要 32）", KN[i].n, sm_kernel_simd_width(k));
        if (sm_kernel_max_threads(k) < KN[i].th) return sm_mfail("kernel %s 最多 %u 個執行緒（要 %u）", KN[i].n, sm_kernel_max_threads(k), KN[i].th);
    }
    return true;
}
static int kv_max(const sm_meng *E) { return (int)up((size_t)E->max_ctx, SM_M_KVALIGN); }
// 工作區的大小；alloc = false 只算合計
static bool work(sm_meng *E, bool alloc) {
    const size_t T = (size_t)E->tmax, Tp = up(T, 64) + 64, P = T * TK, Pp = up(P, 64) + 64, L = SM_M_DECMAX, S = (size_t)(kv_max(E) / 4);
    const struct { sm_buf *b; size_t n; } W[] = {
        {&E->tok, T * 4}, {&E->h, T * HCD * 4}, {&E->out, T * D * 4}, {&E->raw[0], T * 16}, {&E->raw[1], T * 16}, {&E->x, T * D * 4}, {&E->xl, L * D * 4},
        {&E->part, L * 1040 * 4}, {&E->rstd, L * 16}, {&E->hn, Tp * HCD * 2}, {&E->hd, Tp * 256 * 2}, {&E->tr, T * 260 * 4}, {&E->hu, T * HCD * 4},
        {&E->X, Tp * 4096 * 2}, {&E->sx, T * 4}, {&E->X2, Tp * 512 * 2}, {&E->sx2, T * 4},
        {&E->qkv, T * 8192 * 4}, {&E->z, T * 4096 * 4}, {&E->ab, T * 64 * 4}, {&E->cv, T * 8192 * 4}, {&E->gab, T * 64 * 4}, {&E->gy, T * 4096 * 4},
        {&E->kk, T * 512 * 4}, {&E->vv, T * 512 * 4}, {&E->iqk, T * 640 * 4}, {&E->aq, T * 4096 * 4}, {&E->iq, T * 512 * 4},
        {&E->score, ATT_CH * S * 4}, {&E->sel, ATT_CH * 512 * 4}, {&E->apart, (size_t)ATT_CH * 256 * 260 * 4},
        {&E->rlg, T * 257 * 4}, {&E->ids, P * 4}, {&E->w8, P * 4}, {&E->sgate, T * 4}, {&E->shg, T * 512 * 4}, {&E->shu, T * 512 * 4}, {&E->shh, T * 512 * 4},
        {&E->A, P * 512 * 4}, {&E->P, P * D * 4}, {&E->ord, P * 4}, {&E->rank, P * 4}, {&E->tiles, (P / 64 + 256) * 16}, {&E->Xg, Pp * D * 2},
        {&E->sxg, P * 4}, {&E->Ah, Pp * 512 * 2}, {&E->sa, P * 4},
        {&E->pe, T * D * 4}, {&E->pk, T * HCD * 4}, {&E->pv, T * D * 4}, {&E->pcn, T * HCD * 4},
        {&E->logits, L * V * 4}, {&E->bad, (T + L) * 4}, {&E->nul, 256},
    };
    E->work_bytes = 0;
    for (size_t i = 0; i < sizeof W / sizeof *W; i++) {
        E->work_bytes += W[i].n;
        if (alloc && !sm_buf_new(E->g, up(W[i].n, 16), W[i].b)) return sm_mfail("配置工作區失敗（%.2f GB）", (double)W[i].n / 1e9);
    }
    return true;
}
bool sm_meng_open(sm_meng *E, const char *dir, int max_ctx, char *err, size_t errlen) {
    memset(E, 0, sizeof *E);
    g_err[0] = 0;
    const char *v = getenv("SALMON_PF_TMAX");
    E->tmax = v ? atoi(v) / 64 * 64 : 1024;
    if (E->tmax < 128) E->tmax = 128;
    if (E->tmax > 2048) E->tmax = 2048;
    if (max_ctx < 64 || max_ctx > 1 << 20) { snprintf(err, errlen, "max_ctx %d 不合理", max_ctx); return false; }
    E->max_ctx = max_ctx;
    if (!(E->m = sm_model_open(dir, err, errlen))) return false;
    bool ok = E->m->src == SM_SRC_GGUF || sm_mfail("Metal 後端只支援 GGUF Q8_0 的模型（這個目錄是 Ultra .strata）");
    ok = ok && ((E->g = sm_gpu_open()) || sm_mfail("沒有 Metal 裝置"));
    if (ok) { // 先算合計，超過 GPU 能用的就不配置
        work(E, false);
        const double tot = (double)E->m->plan->dev_bytes + (double)E->m->ple_tab.len + (double)E->work_bytes + (double)sm_mslot_bytes(E, SM_M_KVALIGN);
        const double lim = (double)sm_gpu_max_working_set(E->g);
        if (tot > lim) ok = sm_mfail("需要約 %.1f GB，超過 GPU 可用的 %.1f GB", tot / 1e9, lim / 1e9);
    }
    ok = ok && kernels(E) && weights(E) && work(E, true);
    if (!ok) {
        snprintf(err, errlen, "%s", g_err);
        sm_meng_close(E);
    }
    return ok;
}
void sm_meng_close(sm_meng *E) {
    sm_buf *const b[] = {&E->tok, &E->h, &E->out, &E->raw[0], &E->raw[1], &E->x, &E->part, &E->rstd, &E->hn, &E->hd, &E->tr, &E->hu, &E->X, &E->sx, &E->X2, &E->sx2,
                         &E->qkv, &E->z, &E->ab, &E->cv, &E->gab, &E->gy, &E->kk, &E->vv, &E->iqk, &E->aq, &E->iq, &E->score, &E->sel, &E->apart, &E->rlg,
                         &E->ids, &E->w8, &E->sgate, &E->shg, &E->shu, &E->shh, &E->A, &E->P, &E->ord, &E->rank, &E->tiles, &E->Xg, &E->sxg, &E->Ah, &E->sa,
                         &E->pe, &E->pk, &E->pv, &E->pcn, &E->logits, &E->bad, &E->xl, &E->nul};
    for (size_t i = 0; i < sizeof b / sizeof *b; i++) sm_buf_free(b[i]);
    weights_free(E->w);
    if (E->g) sm_gpu_close(E->g);
    if (E->m) sm_model_close(E->m);
    memset(E, 0, sizeof *E);
}

// ================================================================ slot
static size_t kv_bytes(int cap) { return (size_t)cap * SM_M_KVTOK; }
size_t sm_mslot_bytes(const sm_meng *E, int ctx) {
    return SM_M_STBYTES + ((size_t)E->max_ctx + 2) * 4 + SM_M_NATT * kv_bytes((int)up((size_t)(ctx > 0 ? ctx : 0), SM_M_KVALIGN));
}
size_t sm_mslot_used(const sm_mslot *S) {
    size_t n = S->st.size + S->hist.size;
    for (int l = 0; l < SM_M_NATT; l++) n += S->kv[l].size;
    for (int i = 0; i < S->nsnap; i++) n += S->snap[i].st.size;
    return n;
}
bool sm_mslot_alloc(sm_meng *E, sm_mslot *S) {
    if (S->live) return true;
    if (!sm_buf_new(E->g, SM_M_STBYTES, &S->st) || !sm_buf_new(E->g, up(((size_t)E->max_ctx + 2) * 4, 16), &S->hist)) {
        sm_mslot_release(S);
        return sm_mfail("配置 slot 失敗");
    }
    S->live = true;
    S->kvlen = 0;
    sm_mslot_reset(S);
    return true;
}
void sm_mslot_release(sm_mslot *S) {
    sm_buf_free(&S->st);
    sm_buf_free(&S->hist);
    for (int l = 0; l < SM_M_NATT; l++) sm_buf_free(&S->kv[l]);
    for (int i = 0; i < S->nsnap; i++) sm_buf_free(&S->snap[i].st);
    S->live = S->bad = false;
    S->nsnap = S->cap = S->pos = S->kvlen = S->exact = 0;
}
sm_mslot *sm_mslot_new(sm_meng *E, int ctx) {
    sm_mslot *S = calloc(1, sizeof *S);
    if (!S) { sm_mfail("記憶體不夠"); return NULL; }
    S->tag = -1;
    if (!sm_mslot_alloc(E, S) || (ctx > 0 && !sm_mslot_reserve(E, S, ctx))) { sm_mslot_free(S); return NULL; }
    return S;
}
void sm_mslot_free(sm_mslot *S) {
    if (!S) return;
    sm_mslot_release(S);
    free(S);
}
void sm_mslot_reset(sm_mslot *S) {
    if (!S->live) return;
    memset(S->st.ptr, 0, SM_M_STBYTES);
    int32_t *h = S->hist.ptr;
    h[0] = h[1] = EOS;
    S->pos = S->exact = 0;
    S->bad = false;
}
// KV 換成容量 cap，複製前 keep 個 token（rawk、kblk 的段要重新擺）
static void kv_move(char *d, int dc, const char *s, int sc, int keep) {
    memcpy(d + sm_mkv_K(dc), s + sm_mkv_K(sc), (size_t)keep * 1024);
    memcpy(d + sm_mkv_V(dc), s + sm_mkv_V(sc), (size_t)keep * 1024);
    memcpy(d + sm_mkv_rawk(dc), s + sm_mkv_rawk(sc), (size_t)keep * 256);
    memcpy(d + sm_mkv_kblk(dc), s + sm_mkv_kblk(sc), (size_t)(keep / 4) * 256); // 滿的區塊才有 key
}
static bool kv_resize(sm_meng *E, sm_mslot *S, int cap, int keep) {
    sm_buf nb[SM_M_NATT] = {0};
    for (int l = 0; l < SM_M_NATT; l++)
        if (!sm_buf_new(E->g, kv_bytes(cap), &nb[l])) {
            while (l-- > 0) sm_buf_free(&nb[l]);
            return sm_mfail("配置 KV 失敗（%d 個 token）", cap);
        }
    for (int l = 0; l < SM_M_NATT; l++) {
        if (keep) kv_move(nb[l].ptr, cap, S->kv[l].ptr, S->cap, keep);
        sm_buf_free(&S->kv[l]);
        S->kv[l] = nb[l];
    }
    S->cap = cap;
    return true;
}
static int kv_keep(const sm_mslot *S) { const int k = S->pos > S->kvlen ? S->pos : S->kvlen; return k < S->cap ? k : S->cap; }
bool sm_mslot_reserve(sm_meng *E, sm_mslot *S, int need) {
    if (need > E->max_ctx) return sm_mfail("KV 要 %d 個 token，超過 max_ctx %d", need, E->max_ctx);
    if (!S->live && !sm_mslot_alloc(E, S)) return false;
    if (need <= S->cap) return true;
    return kv_resize(E, S, (int)up((size_t)need, SM_M_KVALIGN), kv_keep(S));
}
bool sm_mslot_shrink(sm_meng *E, sm_mslot *S, int need) {
    if (!S->live) return true;
    const int keep = kv_keep(S), cap = (int)up((size_t)(need > keep ? need : keep), SM_M_KVALIGN);
    return cap >= S->cap || kv_resize(E, S, cap, keep);
}
bool sm_mslot_copy_at(sm_meng *E, sm_mslot *d, const sm_mslot *s, const sm_buf *st, int upto) {
    if (d == s || upto < 0 || upto > s->cap || st->size < SM_M_STBYTES) return sm_mfail("slot 複製的範圍不對");
    if (!sm_mslot_alloc(E, d)) return false;
    d->pos = d->kvlen = 0; // 舊的 KV 不用留
    if (upto && !sm_mslot_reserve(E, d, upto)) return false;
    for (int l = 0; l < SM_M_NATT && upto; l++) kv_move(d->kv[l].ptr, d->cap, s->kv[l].ptr, s->cap, upto);
    memcpy(d->hist.ptr, s->hist.ptr, ((size_t)upto + 2) * 4);
    memcpy(d->st.ptr, st->ptr, SM_M_STBYTES);
    d->pos = d->kvlen = upto;
    d->bad = false;
    d->exact = -1;
    return true;
}
bool sm_mslot_copy(sm_meng *E, sm_mslot *d, const sm_mslot *s) {
    if (!s->live || !sm_mslot_copy_at(E, d, s, &s->st, s->pos)) return false;
    d->exact = s->exact;
    d->bad = s->bad;
    return true;
}

// ================================================================ 編碼
typedef struct { uint32_t N, K, ldx, ldy, flags; } mv_args;
typedef struct { uint32_t T, N, K, ldy, flags, pad; uint64_t stride; } mm_args;
typedef struct { uint32_t pos, sstride; } at_args;
typedef struct { uint64_t mult[3], off[16], size[16], nrows; int32_t eos; uint32_t pos; } ple_args;
_Static_assert(sizeof(mv_args) == 20 && sizeof(mm_args) == 32 && sizeof(ple_args) == 296, "與 MSL 的 struct 相同");

#define KRN(i) sm_batch_kernel(b, E->k[i])
#define BUF(i, B, o) sm_batch_buf(b, i, B, o)
#define REF(i, r) sm_batch_buf(b, i, (r).b, (r).off)
#define BYT(i, v) sm_batch_bytes(b, i, &(v), sizeof(v))
#define GO(x, y, z, t) sm_batch_dispatch(b, (unsigned)(x), (unsigned)(y), (unsigned)(z), t, 1, 1)
#define BAR() sm_batch_barrier(b)

static void mv_dec(sm_meng *E, sm_batch *b, const sm_mmat *W, const sm_buf *x, size_t xo, const sm_buf *y, size_t yo, int ldy, unsigned flags, const sm_buf *scale, int T) {
    const mv_args a = {(uint32_t)W->N, (uint32_t)W->K, (uint32_t)W->K, (uint32_t)ldy, flags};
    const int per = !W->bf && W->K == 512 ? 64 : 32;
    KRN(W->bf ? MK_BF : per == 64 ? MK_Q8S : MK_Q8);
    REF(0, W->w); BUF(1, x, xo); BUF(2, y, yo); BYT(3, a); BUF(4, scale ? scale : &E->nul, 0);
    GO((W->N + per - 1) / per, T, 1, 256);
}
static void mm_(sm_meng *E, sm_batch *b, const sm_mmat *W, const sm_buf *X, const sm_buf *sx, const sm_buf *y, size_t yo, int ldy, unsigned flags, const sm_buf *scale, int T) {
    const mm_args a = {(uint32_t)T, (uint32_t)W->N, (uint32_t)W->K, (uint32_t)ldy, flags | (sx ? 4u : 0u), 0, 0};
    KRN(W->bf ? MK_MMBF : MK_MMQ8);
    BUF(0, X, 0); REF(1, W->w); BUF(2, y, yo); BYT(3, a); BUF(4, sx ? sx : &E->nul, 0); BUF(5, scale ? scale : &E->nul, 0);
    GO((W->N + 63) / 64, (T + 63) / 64, 1, 128);
}
static void mm_in(sm_meng *E, sm_batch *b, int kn, const sm_buf *x, const sm_buf *u, const sm_buf *X, const sm_buf *sx, uint32_t K, int T) {
    KRN(kn);
    BUF(0, x, 0); BUF(1, u, 0); BUF(2, X, 0); BUF(3, sx, 0); BYT(4, K);
    GO(T, 1, 1, 256);
}
void sm_me_mv(sm_menc *c, const sm_mmat *W, const sm_buf *x, size_t xo, const sm_buf *y, size_t yo, int ldy, unsigned flags, const sm_buf *scale) {
    if (c->pf) mm_(c->E, c->b, W, &c->E->X, &c->E->sx, y, yo, ldy, flags, scale, c->T);
    else mv_dec(c->E, c->b, W, x, xo, y, yo, ldy, flags, scale, c->T);
}
void sm_me_in(sm_menc *c, const sm_buf *x, int K) {
    if (c->pf) mm_in(c->E, c->b, MK_MIN, x, x, &c->E->X, &c->E->sx, (uint32_t)K, c->T);
}
// decode 的 HC：T 列從第 r 列起，x 寫到 xo；part / rstd 從第 k 列起
static void hc_down(sm_meng *E, sm_batch *b, const sm_mhc *H, const uint32_t a[2], int ji, int r, int k, int T) {
    KRN(MK_HCD);
    BUF(0, &E->h, (size_t)r * HCD * 4); BUF(1, &E->out, (size_t)r * D * 4); BUF(2, &E->raw[ji], (size_t)r * 16); REF(3, H->norm); REF(4, H->di.w);
    BUF(5, &E->part, (size_t)k * 4160); BUF(6, &E->rstd, (size_t)k * 16); sm_batch_bytes(b, 7, a, 8);
    GO(H->inject ? 33 : 32, 4, T, 256);
}
static void hc_up(sm_meng *E, sm_batch *b, const sm_mhc *H, const uint32_t a[2], int ji, int r, int k, int T, const sm_buf *x, size_t xo) {
    KRN(MK_HCU);
    BUF(0, &E->h, (size_t)r * HCD * 4); BUF(1, &E->out, (size_t)r * D * 4); BUF(2, &E->raw[ji], (size_t)r * 16); REF(3, H->norm); REF(4, H->up.w);
    BUF(5, &E->part, (size_t)k * 4160); BUF(6, &E->rstd, (size_t)k * 16); sm_batch_bytes(b, 7, a, 8);
    BUF(8, &E->raw[ji ^ 1], (size_t)r * 16); BUF(9, x, xo);
    GO(128, T, 1, 256);
}
void sm_me_hc(sm_menc *c, const sm_mhc *H) {
    sm_meng *E = c->E;
    sm_batch *b = c->b;
    const int T = c->T;
    const uint32_t a[2] = {c->pending, H->inject};
    if (!c->pf) {
        hc_down(E, b, H, a, c->ji, 0, 0, T);
        BAR();
        hc_up(E, b, H, a, c->ji, 0, 0, T, &E->x, 0);
    } else {
        const uint32_t ldt = 260;
        KRN(MK_HCPRE);
        BUF(0, &E->h, 0); BUF(1, &E->out, 0); BUF(2, &E->raw[c->ji], 0); REF(3, H->norm); BUF(4, &E->hn, 0); sm_batch_bytes(b, 5, a, 8);
        GO(4, T, 1, 256);
        BAR();
        mm_(E, b, &H->di, &E->hn, NULL, &E->tr, 0, 260, 0, NULL, T);
        BAR();
        KRN(MK_HCMID);
        BUF(0, &E->tr, 0); BUF(1, &E->hd, 0); BUF(2, &E->raw[c->ji ^ 1], 0); BYT(3, ldt);
        GO(H->inject ? 65 : 64, T, 1, 4);
        BAR();
        mm_(E, b, &H->up, &E->hd, NULL, &E->hu, 0, HCD, 0, NULL, T);
        BAR();
        KRN(MK_HCMIX);
        BUF(0, &E->hn, 0); BUF(1, &E->hu, 0); BUF(2, &E->x, 0);
        GO(16, T, 1, 32);
    }
    BAR();
    if (H->inject) c->ji ^= 1;
    c->pending = false;
}
void sm_me_attn(sm_menc *c, const sm_mlayer *L, int nq, const sm_buf *const *kv, const int *cap, const int *pos, const int *n) {
    sm_meng *E = c->E;
    sm_batch *b = c->b;
    sm_me_in(c, &E->x, D);
    if (c->pf) BAR();
    sm_me_mv(c, &L->q, &E->x, 0, &E->qkv, 0, 8192, 0, NULL);
    sm_me_mv(c, &L->k, &E->x, 0, &E->kk, 0, 512, 0, NULL);
    sm_me_mv(c, &L->v, &E->x, 0, &E->vv, 0, 512, 0, NULL);
    sm_me_mv(c, &L->idx, &E->x, 0, &E->iqk, 0, 640, 0, NULL);
    BAR();
    for (int i = 0, r = 0; i < nq; r += n[i++]) { // q / k 的 norm、RoPE、寫 KV：每段一次做完（後面分塊的列只看得到自己以前的位置）
        const at_args a = {(uint32_t)pos[i], 0};
        const size_t R = (size_t)r;
        KRN(MK_APREP);
        BUF(0, &E->qkv, R * 32768); BUF(1, &E->kk, R * 2048); BUF(2, &E->vv, R * 2048); BUF(3, &E->iqk, R * 2560);
        REF(4, L->qn); REF(5, L->kn); REF(6, L->iqn); REF(7, L->ikn);
        BUF(8, kv[i], sm_mkv_K(cap[i])); BUF(9, kv[i], sm_mkv_V(cap[i])); BUF(10, kv[i], sm_mkv_rawk(cap[i])); BUF(11, kv[i], sm_mkv_kblk(cap[i]));
        BUF(12, &E->aq, R * 16384); BUF(13, &E->iq, R * 2048); BYT(14, a);
        GO(23, n[i], 1, 256);
    }
    BAR();
    // 核心：一次最多 ATT_CH 列（可以跨段），part / sel 以塊內的列、score 以 smax 為列距
    typedef struct { int i, r, k, n, pos; } job;
    const uint32_t smax = (uint32_t)(kv_max(E) / 4);
    int i = 0, off = 0, r = 0;
    while (i < nq) {
        job J[ATT_CH];
        int nj = 0, k = 0;
        bool sp = false;
        while (i < nq && k < ATT_CH) {
            const int m = n[i] - off < ATT_CH - k ? n[i] - off : ATT_CH - k;
            J[nj++] = (job){i, r, k, m, pos[i] + off};
            sp |= pos[i] + off + m > 2048;
            k += m; r += m; off += m;
            if (off == n[i]) { i++; off = 0; }
        }
        for (int s = sp ? 0 : 2; s < 4; s++) {
            for (int j = 0; j < nj; j++) {
                const job *q = &J[j];
                const at_args a = {(uint32_t)q->pos, smax};
                const int last = q->pos + q->n;
                const size_t R = (size_t)q->r, Z = (size_t)q->k;
                if (s < 2 && last <= 2048) continue;
                if (s == 0) {
                    KRN(MK_SCORE);
                    BUF(0, &E->iq, R * 2048); BUF(1, kv[q->i], sm_mkv_kblk(cap[q->i])); BUF(2, &E->score, Z * smax * 4); BYT(3, a);
                    GO((last / 4 + 7) / 8, q->n, 1, 256);
                } else if (s == 1) {
                    KRN(MK_TOPK);
                    BUF(0, &E->score, Z * smax * 4); BUF(1, &E->sel, Z * 2048); BYT(2, a);
                    GO(q->n, 1, 1, 512);
                } else if (s == 2) {
                    KRN(MK_ATTN);
                    BUF(0, &E->aq, R * 16384); BUF(1, kv[q->i], sm_mkv_K(cap[q->i])); BUF(2, kv[q->i], sm_mkv_V(cap[q->i])); BUF(3, &E->sel, Z * 2048);
                    BUF(4, &E->apart, Z * 266240); BYT(5, a);
                    GO(16, 2, q->n, 256);
                } else {
                    KRN(MK_AMERGE);
                    BUF(0, &E->apart, Z * 266240); BUF(1, &E->qkv, R * 32768); BUF(2, &E->gy, R * 16384);
                    GO(2, q->n, 1, 256);
                }
            }
            BAR();
        }
    }
    sm_me_in(c, &E->gy, 4096);
    if (c->pf) BAR();
    sm_me_mv(c, &L->o, &E->gy, 0, &E->out, 0, D, 0, NULL);
    BAR();
    c->pending = true;
}
void sm_me_moe(sm_menc *c, const sm_mlayer *L) {
    sm_meng *E = c->E;
    sm_batch *b = c->b;
    const int T = c->T;
    const uint32_t P = (uint32_t)T * TK;
    const uint64_t st = L->estride;
    sm_me_in(c, &E->x, D);
    if (c->pf) BAR();
    sm_me_mv(c, &L->router, &E->x, 0, &E->rlg, 0, 257, 0, NULL);
    sm_me_mv(c, &L->sgw, &E->x, 0, &E->rlg, 1024, 257, 0, NULL);
    sm_me_mv(c, &L->sg, &E->x, 0, &E->shg, 0, 512, 0, NULL);
    sm_me_mv(c, &L->su, &E->x, 0, &E->shu, 0, 512, 0, NULL);
    BAR();
    KRN(MK_RSEL);
    BUF(0, &E->rlg, 0); BUF(1, &E->ids, 0); BUF(2, &E->w8, 0); BUF(3, &E->sgate, 0);
    GO(T, 1, 1, 32);
    if (!c->pf) {
        KRN(MK_SILUMUL);
        BUF(0, &E->shg, 0); BUF(1, &E->shu, 0); BUF(2, &E->shh, 0);
        GO(T * 4, 1, 1, 32);
        BAR();
        mv_dec(E, b, &L->sd, &E->shh, 0, &E->out, 0, D, 2, &E->sgate, T);
        KRN(MK_MGU);
        REF(0, L->eg); REF(1, L->eu); BUF(2, &E->x, 0); BUF(3, &E->ids, 0); BUF(4, &E->A, 0); BYT(5, st);
        GO(32, P, 1, 256);
        BAR();
        KRN(MK_MDN);
        REF(0, L->ed); BUF(1, &E->A, 0); BUF(2, &E->ids, 0); BUF(3, &E->P, 0); BYT(4, st);
        GO(32, P, 1, 256);
        BAR();
        KRN(MK_MCMB);
        BUF(0, &E->P, 0); BUF(1, &E->w8, 0); BUF(2, &E->out, 0);
        GO(16, T, 1, 32);
    } else {
        const uint32_t nt = P / 64 + 256;
        const mm_args m1 = {P, 512, D, 512, 0, 0, st}, m2 = {P, D, 512, D, 0, 0, st};
        mm_in(E, b, MK_MINS, &E->shg, &E->shu, &E->X2, &E->sx2, 512, T);
        BAR();
        mm_(E, b, &L->sd, &E->X2, &E->sx2, &E->out, 0, D, 2, &E->sgate, T);
        KRN(MK_MSORT);
        BUF(0, &E->ids, 0); BUF(1, &E->ord, 0); BUF(2, &E->rank, 0); BUF(3, &E->tiles, 0); BYT(4, P);
        GO(1, 1, 1, 256);
        BAR();
        KRN(MK_MGATHER);
        BUF(0, &E->X, 0); BUF(1, &E->sx, 0); BUF(2, &E->ord, 0); BUF(3, &E->Xg, 0); BUF(4, &E->sxg, 0);
        GO(16, P, 1, 32);
        BAR();
        KRN(MK_MMGU);
        BUF(0, &E->Xg, 0); REF(1, L->eg); REF(2, L->eu); BUF(3, &E->A, 0); BYT(4, m1); BUF(5, &E->sxg, 0); BUF(6, &E->tiles, 0);
        GO(8, nt, 1, 128);
        BAR();
        mm_in(E, b, MK_MIN, &E->A, &E->A, &E->Ah, &E->sa, 512, (int)P);
        BAR();
        KRN(MK_MMDN);
        BUF(0, &E->Ah, 0); REF(1, L->ed); BUF(3, &E->P, 0); BYT(4, m2); BUF(5, &E->sa, 0); BUF(6, &E->tiles, 0);
        GO(32, nt, 1, 128);
        BAR();
        KRN(MK_MSCAT);
        BUF(0, &E->P, 0); BUF(1, &E->w8, 0); BUF(2, &E->out, 0); BUF(3, &E->rank, 0);
        GO(16, T, 1, 32);
    }
    BAR();
    c->pending = true;
}
static void copy_(sm_meng *E, sm_batch *b, const sm_buf *s, size_t so, const sm_buf *d, size_t dof, size_t n) {
    KRN(MK_COPY);
    BUF(0, s, so); BUF(1, d, dof);
    GO(n / 16 / 256, 1, 1, 256);
}
_Static_assert(SM_M_SBYTES % 4096 == 0 && SM_M_CONVB % 4096 == 0 && SM_M_PLEB % 4096 == 0, "copy_ 以 4096 位元組為單位");
// 段 q 依檢查點切開的第 k 小段 [*a, *e)；沒有了回傳 false
static bool sub(const sm_mseq *q, int k, int *a, int *e) {
    if (k > q->nmid) return false;
    *a = k ? q->mid[k - 1] : 0;
    *e = k < q->nmid ? q->mid[k] : q->n;
    return true;
}
static void deltanet(sm_menc *c, const sm_mlayer *L, int li, const sm_mseq *q, int nq) {
    sm_meng *E = c->E;
    sm_batch *b = c->b;
    const int T = c->T;
    const size_t so = (size_t)li * SM_M_SBYTES, co = (size_t)SM_M_NLIN * SM_M_SBYTES + (size_t)li * SM_M_CONVB;
    sm_me_in(c, &E->x, D);
    if (c->pf) BAR();
    sm_me_mv(c, &L->qkv, &E->x, 0, &E->qkv, 0, 8192, 0, NULL);
    sm_me_mv(c, &L->z, &E->x, 0, &E->z, 0, 4096, 0, NULL);
    sm_me_mv(c, &L->a, &E->x, 0, &E->ab, 0, 64, 0, NULL);
    sm_me_mv(c, &L->b, &E->x, 0, &E->ab, 128, 64, 0, NULL);
    BAR();
    KRN(MK_GGATE);
    BUF(0, &E->ab, 0); REF(1, L->aneg); REF(2, L->dtb); BUF(3, &E->gab, 0);
    GO(1, T, 1, 32);
    int nsub = 1;
    for (int i = 0; i < nq; i++) if (q[i].nmid + 1 > nsub) nsub = q[i].nmid + 1;
    // conv 與 step 各自照順序做小段；檢查點的狀態在小段之間複製出去。step 要等 conv（cv）與 gate
    for (int ph = 0; ph < 2; ph++) {
        for (int k = 0; k < nsub; k++) {
            for (int i = 0, r = 0; i < nq; r += q[i++].n) {
                int a, e;
                if (!sub(&q[i], k, &a, &e)) continue;
                const uint32_t n = (uint32_t)(e - a);
                const size_t R = (size_t)(r + a);
                if (!ph) {
                    KRN(MK_GCONV);
                    BUF(0, &E->qkv, R * 32768); REF(1, L->conv); BUF(2, &q[i].s->st, co); BUF(3, &E->cv, R * 32768); BYT(4, n);
                    GO(64, 1, 1, 128);
                } else {
                    KRN(MK_GSTEP);
                    BUF(0, &E->cv, R * 32768); BUF(1, &E->gab, R * 256); BUF(2, &q[i].s->st, so); BUF(3, &E->gy, R * 16384); BYT(4, n);
                    GO(32, 4, 1, 256);
                }
            }
            BAR();
            bool any = false;
            for (int i = 0; i < nq; i++)
                if (k < q[i].nmid) { any = true; copy_(E, b, &q[i].s->st, ph ? so : co, q[i].midst[k], ph ? so : co, ph ? SM_M_SBYTES : SM_M_CONVB); }
            if (any) BAR();
        }
    }
    KRN(MK_GOUT);
    BUF(0, &E->gy, 0); BUF(1, &E->z, 0); REF(2, L->nrm); BUF(3, &E->gy, 0);
    GO(4, T, 1, 256);
    BAR();
    sm_me_in(c, &E->gy, 4096);
    if (c->pf) BAR();
    sm_me_mv(c, &L->out, &E->gy, 0, &E->out, 0, D, 0, NULL);
    BAR();
    c->pending = true;
}
static void ple(sm_menc *c, const sm_mseq *q, int nq) {
    sm_meng *E = c->E;
    sm_batch *b = c->b;
    if (c->pending) {
        KRN(MK_RESID);
        BUF(0, &E->h, 0); BUF(1, &E->out, 0); BUF(2, &E->raw[c->ji], 0);
        GO(4, 4, c->T, 128);
        BAR();
        c->pending = false;
    }
    KRN(MK_PGATE);
    BUF(0, &E->h, 0); BUF(1, &E->pk, 0); BUF(2, &E->pv, 0); REF(3, E->ple_nk); REF(4, E->ple_nq); REF(5, E->ple_nc); BUF(6, &E->pcn, 0);
    GO(4, c->T, 1, 256);
    BAR();
    const size_t po = SM_M_STBYTES - SM_M_PLEB;
    for (int i = 0, r = 0; i < nq; r += q[i++].n) {
        int a, e;
        for (int k = 0; sub(&q[i], k, &a, &e); k++) {
            const uint32_t n = (uint32_t)(e - a);
            const size_t R = (size_t)(r + a);
            KRN(MK_PCONV);
            BUF(0, &E->h, R * 32768); BUF(1, &E->pcn, R * 32768); REF(2, E->ple_cw); BUF(3, &q[i].s->st, po); BYT(4, n);
            GO(64, 1, 1, 128);
            if (k < q[i].nmid) { BAR(); copy_(E, b, &q[i].s->st, po, q[i].midst[k], po, SM_M_PLEB); BAR(); }
        }
    }
    BAR();
}

// 編碼一次 forward（形狀已檢查、KV 已配好）。cap / pos / n：各段的 KV 容量、起點、列數；lrow：SM_MF_LAST 時各段最後一列。
// ahead：先編好、之後才送出（token 還不知道），所以中途不能 flush
static void encode(sm_meng *E, sm_batch *b, const sm_mseq *q, int nq, unsigned fl, int T, int nl, const sm_buf *kv[SM_M_NATT][nq], const int *cap, const int *pos,
                   const int *n, const int *lrow, bool ahead) {
    const bool pf = fl & SM_MF_PF;
    sm_menc c = {E, b, pf, T, false, 0};
    const sm_ple_tab *pt = &E->m->ple_tab;
    ple_args pa = {.nrows = pt->rows, .eos = E->m->eos_id};
    for (int k = 0; k < 3; k++) pa.mult[k] = (uint64_t)pt->mult[k];
    for (int k = 0; k < 16; k++) { pa.off[k] = (uint64_t)pt->head_off[k]; pa.size[k] = (uint64_t)pt->head_vocab[k]; }
    KRN(MK_EMBED);
    REF(0, E->embed); BUF(1, &E->tok, 0); BUF(2, &E->h, 0);
    GO(1, T, 1, 64);
    for (int i = 0, r = 0; i < nq; r += n[i++]) {
        pa.pos = (uint32_t)pos[i];
        KRN(MK_PGATHER);
        REF(0, E->ple_tab); BUF(1, &q[i].s->hist, 0); BUF(2, &E->pe, (size_t)r * D * 4); sm_batch_bytes(b, 3, &pa, sizeof pa);
        GO(1, n[i], 1, 64);
    }
    BAR();
    sm_me_in(&c, &E->pe, D);
    if (pf) BAR();
    sm_me_mv(&c, &E->ple_key, &E->pe, 0, &E->pk, 0, HCD, 0, NULL);
    sm_me_mv(&c, &E->ple_val, &E->pe, 0, &E->pv, 0, D, 0, NULL);
    BAR(); // pf：第 0 層的 HC 之後會覆寫 X
    for (int l = 0, li = 0, ai = 0; l < SM_LAYERS; l++) {
        const sm_mlayer *L = &E->L[l];
        if (l == SM_PLE_LAYER) ple(&c, q, nq);
        sm_me_hc(&c, &L->ahc);
        if (L->att) { sm_me_attn(&c, L, nq, kv[ai], cap, pos, n); ai++; }
        else { deltanet(&c, L, li, q, nq); li++; }
        sm_me_hc(&c, &L->mhc);
        sm_me_moe(&c, L);
        // 分段送出：GPU 早點開始，一個 command buffer 也不會跑太久。decode 分 3 段、prefill 每 5 層一段（flush 最多 8 次）
        if (!ahead && (pf ? l % 5 == 4 && l < 39 : l == 2 || l == 19)) sm_batch_flush(b);
    }
    if (pf) { // 最後一個子層的輸出逐列檢查（沒有要 logits 的段也看得到 NaN）
        const uint32_t ld4 = D / 4;
        KRN(MK_NF);
        BUF(0, &E->out, 0); BUF(1, &E->bad, SM_M_DECMAX * 4); BYT(2, ld4);
        GO(16, T, 1, 32);
    }
    if (fl & SM_MF_HID) {
        KRN(MK_RESID);
        BUF(0, &E->h, 0); BUF(1, &E->out, 0); BUF(2, &E->raw[c.ji], 0);
        GO(4, 4, T, 128);
        BAR();
        c.pending = false;
    }
    if (nl) { // mixer 與 lm_head：prefill 也走 decode 的 kernel（同 CUDA 的 eng_mixer_lm）
        const uint32_t a[2] = {c.pending, 0}, ld4 = V / 4;
        const bool all = fl & SM_MF_ALL;
        const int m = all ? 1 : nl, w = all ? nl : 1;
        for (int k = 0; k < m; k++) hc_down(E, b, &E->mixer, a, c.ji, all ? 0 : lrow[k], k, w);
        BAR();
        for (int k = 0; k < m; k++) hc_up(E, b, &E->mixer, a, c.ji, all ? 0 : lrow[k], k, w, &E->xl, (size_t)k * D * 4);
        BAR();
        mv_dec(E, b, &E->lm, &E->xl, 0, &E->logits, 0, V, 0, NULL, nl);
        BAR();
        KRN(MK_NF);
        BUF(0, &E->logits, 0); BUF(1, &E->bad, 0); BYT(2, ld4);
        GO(V / 128, nl, 1, 32);
    }
}

bool sm_meng_fwd(sm_meng *E, const sm_mseq *q, int nq, unsigned fl) {
    // 全部的形狀先檢查完才編碼：GPU 上寫出界會弄壞別的配置，甚至讓整台機器停住
    int T = 0;
    const bool pf = fl & SM_MF_PF;
    if (nq < 1 || nq > E->tmax) return sm_mfail("forward：%d 段", nq);
    for (int i = 0; i < nq; i++) {
        const sm_mseq *s = &q[i];
        if (!s->s || !s->s->live || s->n < 1 || s->n > E->tmax || s->s->pos < 0 || s->s->pos + s->n > E->max_ctx) return sm_mfail("forward：第 %d 段的 slot 或長度不對", i);
        if (s->s->bad) return sm_mfail("forward：slot %d 的狀態已作廢", s->s->id);
        for (int j = 0; j < i; j++) if (q[j].s == s->s) return sm_mfail("forward：slot %d 重複", s->s->id);
        for (int j = 0; j < s->n; j++)
            if (s->tok[j] < 0 || s->tok[j] >= V) return sm_mfail("位置 %d：token %d 不是文字 token（Metal 後端不支援圖片）", s->s->pos + j, s->tok[j]);
        if (s->nmid < 0 || s->nmid > SM_M_MIDS) return sm_mfail("forward：檢查點太多");
        for (int k = 0; k < s->nmid; k++)
            if (s->mid[k] <= (k ? s->mid[k - 1] : 0) || s->mid[k] >= s->n || s->midst[k]->size < SM_M_STBYTES) return sm_mfail("forward：檢查點不對");
        T += s->n;
        if (T > E->tmax) return sm_mfail("forward：超過 %d 列", E->tmax);
    }
    if (!pf && T > SM_M_DECMAX) return sm_mfail("forward：decode 一次最多 %d 列（%d）", SM_M_DECMAX, T);
    const int nl = fl & SM_MF_ALL ? T : fl & SM_MF_LAST ? nq : 0;
    if (nl > SM_M_DECMAX) return sm_mfail("forward：logits 最多 %d 列（%d）", SM_M_DECMAX, nl);
    const sm_buf *kv[SM_M_NATT][nq];
    int cap[nq], pos[nq], n[nq], lrow[SM_M_DECMAX];
    for (int i = 0, r = 0; i < nq; r += q[i++].n) {
        sm_mslot *S = q[i].s;
        if (!sm_mslot_reserve(E, S, S->pos + q[i].n)) return false;
        for (int l = 0; l < SM_M_NATT; l++) kv[l][i] = &S->kv[l];
        cap[i] = S->cap; pos[i] = S->pos; n[i] = q[i].n;
        memcpy((int32_t *)E->tok.ptr + r, q[i].tok, (size_t)q[i].n * 4);
        memcpy(sm_mslot_toks(S) + S->pos, q[i].tok, (size_t)q[i].n * 4);
        if (!(fl & SM_MF_ALL) && nl) lrow[i] = r + q[i].n - 1;
    }
    memset(E->bad.ptr, 0, E->bad.size);

    sm_batch *b = sm_batch_begin(E->g, true);
    encode(E, b, q, nq, fl, T, nl, kv, cap, pos, n, lrow, false);
    const double t = sm_batch_end(b);
    if (t < 0) {
        for (int i = 0; i < nq; i++) q[i].s->bad = true; // 遞迴狀態寫到一半
        return sm_mfail("GPU 執行失敗");
    }
    E->last_ms = t * 1e3;
    const uint32_t *bl = E->bad.ptr, *bo = bl + SM_M_DECMAX;
    for (int i = 0, r = 0; i < nq; r += n[i++]) {
        sm_mslot *S = q[i].s;
        for (int j = 0; j < n[i]; j++) S->bad |= (pf && bo[r + j]) || ((fl & SM_MF_ALL) && bl[r + j]);
        if (!(fl & SM_MF_ALL) && nl) S->bad |= bl[i] != 0;
        if (fl & SM_MF_HOLD) continue;
        const bool ex = pf && S->exact == S->pos;
        S->pos += n[i];
        S->exact = ex ? S->pos : -1;
    }
    return true;
}
int sm_meng_forward(sm_meng *E, sm_mslot *S, const int *tok, int n, float *logits_last) {
    if (n < 1) { sm_mfail("forward：n = %d", n); return -1; }
    const unsigned pf = n > 1 ? SM_MF_PF : 0;
    double ms = 0;
    for (int i = 0; i < n;) {
        const int m = n - i < E->tmax ? n - i : E->tmax;
        const bool last = i + m == n;
        const sm_mseq q = {.s = S, .tok = tok + i, .n = m};
        if (!sm_meng_fwd(E, &q, 1, pf | (last && logits_last ? SM_MF_LAST : 0))) return -1;
        ms += E->last_ms;
        if (S->bad) { sm_mfail("logits 或殘差有 NaN / inf"); return -1; }
        i += m;
    }
    E->last_ms = ms;
    if (logits_last) memcpy(logits_last, sm_meng_logits(E, 0), V * 4);
    return 0;
}

// ---- 單一 slot 的 decode，下一步先編好：GPU 跑第 t 步時編第 t + 1 步，第 t 步的 token 一取樣完就送出
sm_batch *sm_meng_dec_enc(sm_meng *E, sm_mslot *S, int pos) {
    if (!S->live || S->bad || pos < 0 || pos >= E->max_ctx || pos >= S->cap) { sm_mfail("decode：位置 %d 超出 KV 容量 %d", pos, S->cap); return NULL; }
    const sm_mseq q = {.s = S, .n = 1};
    const sm_buf *kv[SM_M_NATT][1];
    for (int l = 0; l < SM_M_NATT; l++) kv[l][0] = &S->kv[l];
    const int one = 1, zero = 0;
    sm_batch *b = sm_batch_begin(E->g, true);
    encode(E, b, &q, 1, SM_MF_LAST, 1, 1, kv, &S->cap, &pos, &one, &zero, true);
    return b;
}
void sm_meng_dec_run(sm_meng *E, sm_mslot *S, sm_batch *b, int32_t tok) {
    if (tok < 0 || tok >= V) tok = 0; // 取樣的結果一定在範圍內；夾住只是不讓查表讀出界
    *(int32_t *)E->tok.ptr = tok;
    sm_mslot_toks(S)[S->pos] = tok;
    *(uint32_t *)E->bad.ptr = 0;
    sm_batch_submit(b);
}
bool sm_meng_dec_wait(sm_meng *E, sm_mslot *S, sm_batch *b) {
    const double t = sm_batch_wait(b);
    if (t < 0) { S->bad = true; return sm_mfail("GPU 執行失敗"); }
    E->last_ms = t * 1e3;
    S->pos++;
    S->exact = -1;
    if (*(const uint32_t *)E->bad.ptr) { S->bad = true; return sm_mfail("logits 有 NaN / inf"); }
    return true;
}
