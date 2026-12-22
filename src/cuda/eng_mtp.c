// qwenark engine：MTP drafter（說明見 eng_mtp.h）。一輪的流程同 eng_spec.c 的 DFlash2（驗證、裝置上的接受判定、後綴猜測、成本策略），
// 猜測改由 MTP 層：驗證之後 nb 列一起跑（寫 KV、取第 j 列猜第一個），之後在裝置上的迴圈連續猜（SALMON_MTP_K 個為止，信心連乘 < SALMON_MTP_MINP 就停）。
#include "eng_mtp.h"
#include "eng_mtp_k.h"
#include "ggml_dq.h"
#include "plat.h"
#include "spec_policy.h"
#include "spec_suffix.h"
#include <fcntl.h>
#include <glob.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define fail eng_fail
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return fail("%s:%d %s：%s", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); } while (0)
#define KO(x) do { int e_ = (x); if (e_) return fail("%s:%d %s：%s", __FILE__, __LINE__, #x, kops_err_str(e_)); } while (0)
#define KQ(x) do { int e_ = (x); if (e_) return fail("%s:%d %s：%s", __FILE__, __LINE__, #x, e_ == KQ_ECUDA ? cudaGetErrorString(cudaGetLastError()) : kq_strerror(e_)); } while (0)
#define EK(x) do { int e_ = (x); if (e_) return fail("%s:%d %s：%s", __FILE__, __LINE__, #x, cudaGetErrorString((cudaError_t)e_)); } while (0)

enum { TOPK = 16, NGR = 32, NBUF = 48 };

typedef struct {
    int kind, nb, sid; // kind：0 = 驗證之後的 nb 列、1 = lm_head、2 = 連續猜一步
    unsigned gen, sgen; // KV、slot（kind 0 讀 slot 的 pos_d）重新配置過幾次
    cudaGraphExec_t ex;
} mgraph;

struct eng_mtp {
    char path[1024];
    sm_dbuf buf[NBUF]; // 權重（各自配置）
    int nbuf;
    size_t wbytes;
    // 權重
    eng_wq eh_e, eh_h, q, k, v, o, sg, su, sd, lmw;
    const uint16_t *idx, *wr, *wsg;
    kops_w qn, kn, iqn, ikn, enorm, hnorm;
    kops_hc_w ahc, mhc, head;
    kq_moe moe;
    const int32_t *vocab_d; // draft vocab（NULL = 整個 vocab）
    int nv;
    // 工作區
    sm_dbuf wsb;
    float *emb, *en, *hn, *fe, *mh, *x, *xo, *ho, *pend, *lg, *tkv, *zinj, *tapb;
    int32_t *tki;
    void *tkws;
    eng_mtp_st *st, *hst; // 裝置、pinned 的複本
    cudaEvent_t ev[2];
    // KV（位置相對 base）
    sm_dbuf kvb;
    kops_kv kv;
    unsigned gen;
    mgraph gr[NGR];
    int ngr;
    // 跨生成的狀態
    eng_slot *S;                           // prompt 的 KV 寫給哪個 slot（eng_mtp_begin）
    int slot, done, base, from, pend_pos; // done：位置 < done 的 KV 有效；pend_pos：等下一個 token 的那一列（pend；−1 = 沒有）
    int32_t *mtok;                         // KV 用過的 token（位置 q 的 KV 需要 token 0 … q + 1 不變）
    int mtok_n, mtok_cap;
    // 設定
    int win, taprows, kmax;
    float minp;
};

// ---------------------------------------------------------------- GGUF
typedef struct {
    char *name;
    uint32_t nd, type;
    uint64_t dims[4], off;
} mt_t;
typedef struct {
    int fd;
    uint64_t data0;
    mt_t *t;
    int nt;
} mt_file;

static bool rdn(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n; }
static char *rstr(FILE *f) {
    uint64_t n;
    if (!rdn(f, &n, 8) || n > (1u << 24)) return NULL;
    char *s = malloc(n + 1);
    if (!rdn(f, s, n)) { free(s); return NULL; }
    s[n] = 0;
    return s;
}
static bool skipv(FILE *f, uint32_t t, uint32_t *align, const char *key) {
    static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t == 8) { char *s = rstr(f); free(s); return s != NULL; }
    if (t == 9) {
        uint32_t at;
        uint64_t n;
        if (!rdn(f, &at, 4) || !rdn(f, &n, 8)) return false;
        if (at == 8) {
            for (uint64_t i = 0; i < n; i++) if (!skipv(f, 8, NULL, NULL)) return false;
            return true;
        }
        if (at > 12 || at == 9) return false;
        return fseeko(f, (off_t)(n * (uint64_t)sz[at]), SEEK_CUR) == 0;
    }
    if (t > 12) return false;
    uint64_t v = 0;
    if (!rdn(f, &v, (size_t)sz[t])) return false;
    if (align && key && !strcmp(key, "general.alignment")) *align = (uint32_t)v;
    return true;
}
static void mt_close(mt_file *g) {
    for (int i = 0; i < g->nt; i++) free(g->t[i].name);
    free(g->t);
    if (g->fd >= 0) close(g->fd);
    memset(g, 0, sizeof *g);
    g->fd = -1;
}
static bool mt_open(const char *path, mt_file *g) {
    memset(g, 0, sizeof *g);
    g->fd = -1;
    FILE *f = fopen(path, "rb");
    if (!f) return fail("開不了 %s", path);
    char magic[4];
    uint32_t ver, align = 32;
    uint64_t nt, nkv;
    bool ok = rdn(f, magic, 4) && !memcmp(magic, "GGUF", 4) && rdn(f, &ver, 4) && ver >= 2 && rdn(f, &nt, 8) && rdn(f, &nkv, 8) && nt < 100000;
    for (uint64_t i = 0; ok && i < nkv; i++) {
        uint32_t t;
        char *k = rstr(f);
        ok = k && rdn(f, &t, 4) && skipv(f, t, &align, k);
        free(k);
    }
    if (ok) {
        g->t = calloc(nt, sizeof *g->t);
        g->nt = (int)nt;
    }
    for (uint64_t i = 0; ok && i < nt; i++) {
        mt_t *t = &g->t[i];
        t->name = rstr(f);
        ok = t->name && rdn(f, &t->nd, 4) && t->nd >= 1 && t->nd <= 4;
        for (uint32_t d = 0; ok && d < t->nd; d++) ok = rdn(f, &t->dims[d], 8);
        ok = ok && rdn(f, &t->type, 4) && rdn(f, &t->off, 8);
    }
    if (ok) g->data0 = ((uint64_t)ftello(f) + align - 1) / align * align;
    fclose(f);
    if (ok) g->fd = open(path, O_RDONLY | O_CLOEXEC);
    if (!ok || g->fd < 0) { mt_close(g); return fail("%s 不是可讀的 GGUF", path); }
    return true;
}
static const mt_t *mt_find(const mt_file *g, int layer, const char *suf) {
    char n[160];
    snprintf(n, sizeof n, "blk.%d.%s", layer, suf);
    for (int i = 0; i < g->nt; i++) if (!strcmp(g->t[i].name, n)) return &g->t[i];
    return NULL;
}
static uint64_t mt_rows(const mt_t *t) {
    uint64_t r = 1;
    for (uint32_t d = 1; d < t->nd; d++) r *= t->dims[d];
    return r;
}
static uint64_t mt_bytes(const mt_t *t) {
    const size_t rb = kq_row_bytes((int)t->type, (int)t->dims[0]);
    return rb ? mt_rows(t) * rb : 0;
}

// ---------------------------------------------------------------- 載入
typedef struct {
    eng_mtp *M;
    eng *E;
    mt_file g;
    int L;
    void *stage; // pinned
    size_t stage_n;
} ld;

static void *dalloc(ld *c, size_t n) {
    eng_mtp *M = c->M;
    if (M->nbuf >= NBUF) { fail("MTP：權重 buffer 太多"); return NULL; }
    sm_dbuf *b = &M->buf[M->nbuf];
    if (!sm_dbuf_new(c->E->g, n, b)) { fail("MTP：配置 %.1f MB：%s", n / 1e6, sm_gpu_error()); return NULL; }
    M->nbuf++;
    M->wbytes += n;
    return b->dev;
}
// 檔案 [off, off + n) → 裝置 dst（pinned 暫存分段）
static bool rd_dev(ld *c, uint64_t off, uint64_t n, void *dst) {
    for (uint64_t d = 0; d < n;) {
        const size_t m = n - d < c->stage_n ? (size_t)(n - d) : c->stage_n;
        size_t got = 0;
        while (got < m) {
            const ssize_t r = pread(c->g.fd, (char *)c->stage + got, m - got, (off_t)(c->g.data0 + off + d + got));
            if (r <= 0) return fail("MTP：讀 GGUF 失敗");
            got += (size_t)r;
        }
        CU(cudaMemcpy((char *)dst + d, c->stage, m, cudaMemcpyHostToDevice));
        d += m;
    }
    return true;
}
static const mt_t *need(ld *c, const char *suf) {
    const mt_t *t = mt_find(&c->g, c->L, suf);
    if (!t) fail("MTP：沒有 blk.%d.%s", c->L, suf);
    return t;
}
// kq 的矩陣（原樣）：[N][K]
static bool mat(ld *c, const char *suf, int N, int K, eng_wq *o) {
    const mt_t *t = need(c, suf);
    if (!t) return false;
    if (t->nd != 2 || t->dims[0] != (uint64_t)K || t->dims[1] != (uint64_t)N || !kq_type_ok((int)t->type))
        return fail("MTP：%s 的形狀或格式不合（[%d][%d]，type %u）", suf, N, K, t->type);
    void *d = dalloc(c, mt_bytes(t));
    if (!d || !rd_dev(c, t->off, mt_bytes(t), d)) return false;
    *o = (eng_wq){d, (int)t->type, N, K};
    return true;
}
// 讀成 FP32（任何 ggml_dq 支援的格式）
static float *rd_f32(ld *c, const mt_t *t, uint64_t n) {
    const uint64_t nb = mt_bytes(t);
    if (!nb || !sm_ggml_dq_ok((int)t->type) || mt_rows(t) * t->dims[0] != n) { fail("MTP：%s 的格式 / 大小不合", t->name); return NULL; }
    uint8_t *raw = malloc(nb);
    float *f = malloc(n * 4);
    bool ok = true;
    for (uint64_t got = 0; ok && got < nb;) {
        const ssize_t r = pread(c->g.fd, raw + got, nb - got, (off_t)(c->g.data0 + t->off + got));
        ok = r > 0;
        if (ok) got += (uint64_t)r;
    }
    const size_t rb = kq_row_bytes((int)t->type, (int)t->dims[0]);
    for (uint64_t r = 0; ok && r < mt_rows(t); r++) ok = sm_ggml_dq_row((int)t->type, raw + r * rb, f + r * t->dims[0], (int)t->dims[0]);
    free(raw);
    if (!ok) { free(f); fail("MTP：讀 %s 失敗", t->name); return NULL; }
    return f;
}
static uint16_t f2bf(float x) { // 就近偶數捨入
    uint32_t u;
    memcpy(&u, &x, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
// BF16 [n]（hyper-connection 的 mix、router：kernel 只吃 BF16；Q8_0 之類的轉過來）
static const uint16_t *bf16(ld *c, const char *suf, uint64_t n, uint16_t *dst_host_or_null) {
    const mt_t *t = need(c, suf);
    if (!t) return NULL;
    float *f = rd_f32(c, t, n);
    if (!f) return NULL;
    uint16_t *h = dst_host_or_null ? dst_host_or_null : malloc(n * 2);
    for (uint64_t i = 0; i < n; i++) h[i] = f2bf(f[i]);
    free(f);
    if (dst_host_or_null) return h;
    void *d = dalloc(c, n * 2);
    const bool ok = d && cudaMemcpy(d, h, n * 2, cudaMemcpyHostToDevice) == cudaSuccess;
    free(h);
    return ok ? d : NULL;
}
// norm 之類的小向量：FP32
static bool vec(ld *c, const char *suf, uint64_t n, kops_w *o) {
    const mt_t *t = need(c, suf);
    if (!t) return false;
    float *f = rd_f32(c, t, n);
    if (!f) return false;
    void *d = dalloc(c, n * 4);
    const bool ok = d && cudaMemcpy(d, f, n * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    free(f);
    if (!ok) return false;
    *o = (kops_w){d, KOPS_F32};
    return true;
}
static bool hyper(ld *c, const char *pfx, bool inject, kops_hc_w *o) {
    char n[96];
    kops_w nw;
    snprintf(n, sizeof n, "%s_norm.weight", pfx);
    if (!vec(c, n, E_HCD, &nw)) return false;
    o->norm = nw.p;
    snprintf(n, sizeof n, "%s_down.weight", pfx);
    o->down = bf16(c, n, (uint64_t)KOPS_LR * E_HCD, NULL);
    snprintf(n, sizeof n, "%s_up.weight", pfx);
    o->up = bf16(c, n, (uint64_t)E_HCD * KOPS_LR, NULL);
    o->inject = NULL;
    if (inject) {
        snprintf(n, sizeof n, "%s_inject.weight", pfx);
        o->inject = bf16(c, n, (uint64_t)SM_HC * E_HCD, NULL);
    }
    return o->down && o->up && (!inject || o->inject);
}
static bool experts(ld *c, const char *suf, int N, int K, const void **p, int *type) {
    const mt_t *t = need(c, suf);
    if (!t) return false;
    if (t->nd != 3 || t->dims[0] != (uint64_t)K || t->dims[1] != (uint64_t)N || t->dims[2] != SM_EXPERTS || !kq_type_ok((int)t->type))
        return fail("MTP：%s 的形狀或格式不合", suf);
    void *d = dalloc(c, mt_bytes(t));
    if (!d || !rd_dev(c, t->off, mt_bytes(t), d)) return false;
    *p = d;
    *type = (int)t->type;
    return true;
}
// eh_proj [D][2D]：前半乘 enorm(embed)、後半乘 hnorm(h)（與原 checkpoint 的 fc_embedding / fc_hidden 比對過）→ 拆成兩個 [D][D]
static bool eh_split(ld *c, eng_mtp *M) {
    const mt_t *t = need(c, "nextn.eh_proj.weight");
    if (!t) return false;
    const int ty = (int)t->type;
    const size_t rb = kq_row_bytes(ty, 2 * E_D), hb = kq_row_bytes(ty, E_D);
    if (t->nd != 2 || t->dims[0] != 2 * E_D || t->dims[1] != E_D || !kq_type_ok(ty) || !hb || rb != 2 * hb) return fail("MTP：eh_proj 的形狀或格式不合");
    uint8_t *raw = malloc(rb * E_D), *a = malloc(hb * E_D), *b = malloc(hb * E_D);
    bool ok = true;
    for (uint64_t got = 0; ok && got < rb * E_D;) {
        const ssize_t r = pread(c->g.fd, raw + got, rb * E_D - got, (off_t)(c->g.data0 + t->off + got));
        ok = r > 0;
        if (ok) got += (uint64_t)r;
    }
    for (int r = 0; ok && r < E_D; r++) {
        memcpy(a + (size_t)r * hb, raw + (size_t)r * rb, hb);
        memcpy(b + (size_t)r * hb, raw + (size_t)r * rb + hb, hb);
    }
    void *da = ok ? dalloc(c, hb * E_D) : NULL, *db = da ? dalloc(c, hb * E_D) : NULL;
    ok = ok && db && cudaMemcpy(da, a, hb * E_D, cudaMemcpyHostToDevice) == cudaSuccess && cudaMemcpy(db, b, hb * E_D, cudaMemcpyHostToDevice) == cudaSuccess;
    free(raw); free(a); free(b);
    if (!ok) return fail("MTP：載入 eh_proj 失敗");
    M->eh_e = (eng_wq){da, ty, E_D, E_D};
    M->eh_h = (eng_wq){db, ty, E_D, E_D};
    return true;
}

static bool load_layer(ld *c) {
    eng_mtp *M = c->M;
    int L = -1;
    for (int i = 0; i < c->g.nt && L < 0; i++) {
        int l, n = 0;
        if (sscanf(c->g.t[i].name, "blk.%d.nextn.eh_proj.weight%n", &l, &n) == 1 && n && !c->g.t[i].name[n]) L = l;
    }
    if (L < 0) return fail("MTP：%s 沒有 nextn 層（blk.N.nextn.eh_proj）", M->path);
    c->L = L;
    if (!eh_split(c, M) || !vec(c, "nextn.enorm.weight", E_D, &M->enorm) || !vec(c, "nextn.hnorm.weight", E_HCD, &M->hnorm) ||
        !hyper(c, "nextn.hc_head", false, &M->head) || !hyper(c, "hc_attn", true, &M->ahc) || !hyper(c, "hc_ffn", true, &M->mhc))
        return false;
    // attention（QSA）
    if (!mat(c, "attn_q.weight", 2 * SM_ATT_QH * SM_ATT_HD, E_D, &M->q) || !mat(c, "attn_k.weight", SM_ATT_KVH * SM_ATT_HD, E_D, &M->k) ||
        !mat(c, "attn_v.weight", SM_ATT_KVH * SM_ATT_HD, E_D, &M->v) || !mat(c, "attn_output.weight", E_D, SM_ATT_QH * SM_ATT_HD, &M->o) ||
        !vec(c, "attn_q_norm.weight", SM_ATT_HD, &M->qn) || !vec(c, "attn_k_norm.weight", SM_ATT_HD, &M->kn) ||
        !vec(c, "indexer.q_norm.weight", SM_IDX_D, &M->iqn) || !vec(c, "indexer.k_norm.weight", SM_IDX_D, &M->ikn))
        return false;
    { // indexer：q [512][D] 與 k [128][D] 接成 [640][D] BF16（同主模型的 index_qk_proj）
        const uint64_t nq = (uint64_t)SM_IDX_H * SM_IDX_D * E_D, nk = (uint64_t)SM_IDX_D * E_D;
        uint16_t *h = malloc((nq + nk) * 2);
        const bool ok = bf16(c, "indexer.q_proj.weight", nq, h) && bf16(c, "indexer.k_proj.weight", nk, h + nq);
        void *d = ok ? dalloc(c, (nq + nk) * 2) : NULL;
        const bool ok2 = d && cudaMemcpy(d, h, (nq + nk) * 2, cudaMemcpyHostToDevice) == cudaSuccess;
        free(h);
        if (!ok2) return ok ? fail("MTP：indexer 載入失敗") : false;
        M->idx = d;
    }
    // MoE：router、shared expert、routed experts
    M->wr = bf16(c, "ffn_gate_inp.weight", (uint64_t)SM_EXPERTS * E_D, NULL);
    M->wsg = M->wr ? bf16(c, "ffn_gate_inp_shexp.weight", E_D, NULL) : NULL;
    if (!M->wsg || !mat(c, "ffn_gate_shexp.weight", SM_SHARED_INTER, E_D, &M->sg) || !mat(c, "ffn_up_shexp.weight", SM_SHARED_INTER, E_D, &M->su) ||
        !mat(c, "ffn_down_shexp.weight", E_D, SM_SHARED_INTER, &M->sd))
        return false;
    int tg, tu, td;
    if (!experts(c, "ffn_gate_exps.weight", SM_MOE_INTER, E_D, &M->moe.Wg, &tg) || !experts(c, "ffn_up_exps.weight", SM_MOE_INTER, E_D, &M->moe.Wu, &tu) ||
        !experts(c, "ffn_down_exps.weight", E_D, SM_MOE_INTER, &M->moe.Wd, &td))
        return false;
    if (tg != tu) return fail("MTP：expert 的 gate 與 up 格式不同");
    M->moe.type_gu = tg;
    M->moe.type_d = td;
    M->moe.E = SM_EXPERTS;
    M->moe.D = E_D;
    M->moe.I = SM_MOE_INTER;
    M->moe.topk = SM_TOPK;
    return true;
}

// FP32 [K] → IQ4_NL（每 32 個一塊：FP16 scale + 16 個 nibble 查 kvalues；同 ggml 的簡單版，不做 scale 的搜尋）
static void q_iq4nl(const float *x, uint8_t *o, int K) {
    static const int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int b = 0; b < K / 32; b++, x += 32, o += 18) {
        float amax = 0, mx = 0;
        for (int i = 0; i < 32; i++) if (fabsf(x[i]) > amax) { amax = fabsf(x[i]); mx = x[i]; }
        const float d = mx / -127.0f, id = d ? 1.0f / d : 0.0f;
        const _Float16 dh = (_Float16)d;
        memcpy(o, &dh, 2);
        uint8_t q[32];
        for (int i = 0; i < 32; i++) {
            const float v = x[i] * id;
            int best = 0;
            for (int k = 1; k < 16; k++) if (fabsf(v - kv[k]) < fabsf(v - kv[best])) best = k;
            q[i] = (uint8_t)best;
        }
        for (int j = 0; j < 16; j++) o[2 + j] = (uint8_t)(q[j] | q[j + 16] << 4);
    }
}

static int cmp_i32(const void *a, const void *b) { return *(const int32_t *)a < *(const int32_t *)b ? -1 : *(const int32_t *)a > *(const int32_t *)b; }

// lm_head：主模型的，只取 draft vocab 的列（同 DFlash2 的 draft_vocab.bin；SALMON_MTP_VOCAB=0 用整個 vocab）
static bool load_head(ld *c, eng *E) {
    eng_mtp *M = c->M;
    M->lmw = E->lm;
    M->nv = E_V;
    M->vocab_d = NULL;
    const char *ve = getenv("SALMON_MTP_VOCAB");
    if (ve && !strcmp(ve, "0")) return true;
    char vp[4200];
    if (ve) snprintf(vp, sizeof vp, "%s", ve);
    else snprintf(vp, sizeof vp, "%s/../dflash2/draft_vocab.bin", getenv("SALMON_GGUF") ? getenv("SALMON_GGUF") : ".");
    FILE *f = fopen(vp, "rb");
    if (!f) return true;
    fseek(f, 0, SEEK_END);
    const long nb = ftell(f);
    fseek(f, 0, SEEK_SET);
    int nv = (int)(nb / 4);
    int32_t *ids = malloc((size_t)nb);
    const bool okr = nv > TOPK && fread(ids, 4, (size_t)nv, f) == (size_t)nv;
    fclose(f);
    const sm_qlin *lm = &E->m->lm_head;
    const size_t rb = kq_row_bytes(E->lm.t, E_D);
    bool ok = okr && lm->w && lm->w->data && rb;
    for (int i = 0; ok && i < nv; i++) ok = ids[i] >= 0 && ids[i] < E_V;
    if (!ok) { free(ids); return fail("MTP：%s 不能用", vp); }
    // SALMON_MTP_NV：只留 id 最小的 N 個（BPE 的 id 依合併順序，越小越常見）。預設不砍：65536 個時中文的接受數掉（p1_zh 0.94 → 0.82）
    const int keep = getenv("SALMON_MTP_NV") ? atoi(getenv("SALMON_MTP_NV")) : 0;
    if (keep > TOPK && keep < nv) {
        qsort(ids, (size_t)nv, 4, cmp_i32);
        nv = keep;
    }
    // 這些列再量化成 IQ4_NL（SALMON_MTP_HEAD4=0 不轉）：Q6_K 的 lm_head 是猜一步的一半時間（GB10：0.96 / 1.94 ms），
    // IQ4_NL 小 30%；猜錯只是少接受，輸出由驗證決定（refcmp spec：接受數不變、p3_code 81.8 → 85.3 tok/s）
    const bool h4 = !(getenv("SALMON_MTP_HEAD4") && !atoi(getenv("SALMON_MTP_HEAD4"))) && sm_ggml_dq_ok(E->lm.t) && E_D % 32 == 0;
    const int ty = h4 ? KQ_IQ4_NL : E->lm.t;
    const size_t ob = h4 ? (size_t)E_D / 32 * 18 : rb;
    uint8_t *h = malloc(ob * (size_t)nv);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < nv; i++) {
        const uint8_t *src = (const uint8_t *)lm->w->data + rb * (size_t)ids[i];
        if (!h4) { memcpy(h + rb * (size_t)i, src, rb); continue; }
        float f[E_D];
        sm_ggml_dq_row(E->lm.t, src, f, E_D);
        q_iq4nl(f, h + ob * (size_t)i, E_D);
    }
    void *dw = dalloc(c, ob * (size_t)nv), *dv = dw ? dalloc(c, (size_t)nv * 4) : NULL;
    ok = dv && cudaMemcpy(dw, h, ob * (size_t)nv, cudaMemcpyHostToDevice) == cudaSuccess &&
         cudaMemcpy(dv, ids, (size_t)nv * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    free(h);
    free(ids);
    if (!ok) return fail("MTP：載入 draft vocab 的 lm_head 失敗");
    M->lmw = (eng_wq){dw, ty, nv, E_D};
    M->vocab_d = dv;
    M->nv = nv;
    return true;
}

static bool ws_alloc(eng_mtp *M, eng *E) {
    const int T = E_TMAX;
    struct { void **p; size_t n; } a[] = {
        {(void **)&M->emb, (size_t)T * E_D * 4}, {(void **)&M->en, (size_t)T * E_D * 4}, {(void **)&M->hn, (size_t)T * E_HCD * 4},
        {(void **)&M->fe, (size_t)T * E_D * 4}, {(void **)&M->mh, (size_t)T * E_HCD * 4}, {(void **)&M->x, (size_t)T * E_D * 4},
        {(void **)&M->xo, (size_t)E_D * 4}, {(void **)&M->ho, (size_t)E_HCD * 4}, {(void **)&M->pend, (size_t)E_HCD * 4},
        {(void **)&M->lg, (size_t)E_V * 4}, {(void **)&M->tkv, TOPK * 4}, {(void **)&M->tki, TOPK * 4}, {(void **)&M->zinj, (size_t)T * 16 * 4},
        {(void **)&M->tkws, kops_lm_ws_bytes(1)}, {(void **)&M->st, sizeof(eng_mtp_st)}, {(void **)&M->tapb, (size_t)M->taprows * E_HCD * 4},
    };
    size_t tot = 0;
    for (size_t i = 0; i < sizeof a / sizeof a[0]; i++) tot += (a[i].n + 255) / 256 * 256;
    if (!sm_dbuf_new(E->g, tot, &M->wsb)) return fail("MTP 工作區：%s", sm_gpu_error());
    CU(cudaMemset(M->wsb.dev, 0, tot));
    char *p = M->wsb.dev;
    for (size_t i = 0; i < sizeof a / sizeof a[0]; i++) { *a[i].p = p; p += (a[i].n + 255) / 256 * 256; }
    CU(cudaMallocHost((void **)&M->hst, sizeof(eng_mtp_st)));
    CU(cudaEventCreate(&M->ev[0]));
    CU(cudaEventCreate(&M->ev[1]));
    return true;
}

static bool open_file(eng_mtp *M, eng *E, const char *path) {
    snprintf(M->path, sizeof M->path, "%s", path);
    ld c = {M, E, {0}, -1, NULL, 64u << 20};
    if (!mt_open(path, &c.g)) return false;
    bool ok = cudaMallocHost(&c.stage, c.stage_n) == cudaSuccess || fail("MTP：cudaMallocHost 失敗");
    ok = ok && load_layer(&c) && load_head(&c, E);
    if (c.stage) cudaFreeHost(c.stage);
    mt_close(&c.g);
    return ok;
}

void eng_mtp_close(eng_mtp *M) {
    if (!M) return;
    for (int i = 0; i < M->ngr; i++) cudaGraphExecDestroy(M->gr[i].ex);
    // sm_dbuf_free 要 sm_gpu：buffer 由 cudaMalloc 配置，直接 cudaFree（同 eng_df_close 的 tapb）
    for (int i = 0; i < M->nbuf; i++) cudaFree(M->buf[i].dev);
    if (M->wsb.dev) cudaFree(M->wsb.dev);
    if (M->kvb.dev) cudaFree(M->kvb.dev);
    if (M->hst) cudaFreeHost(M->hst);
    for (int i = 0; i < 2; i++) if (M->ev[i]) cudaEventDestroy(M->ev[i]);
    free(M->mtok);
    free(M);
}

size_t eng_mtp_bytes(const eng_mtp *M) { return M->wbytes + M->wsb.size + M->kvb.size; }

static bool try_open(eng_mtp *M, eng *E, const char *path, char *err, size_t errlen) {
    const double t0 = sm_now();
    if (!open_file(M, E, path)) {
        snprintf(err, errlen, "%s", eng_err());
        for (int i = 0; i < M->nbuf; i++) sm_dbuf_free(E->g, &M->buf[i]);
        M->nbuf = 0;
        M->wbytes = 0;
        return false;
    }
    fprintf(stderr, "[engine] MTP：%s，%.2f GB（draft vocab %d），%.1f 秒\n", path, M->wbytes / 1e9, M->nv, sm_now() - t0);
    return true;
}

eng_mtp *eng_mtp_open(eng *E, char *err, size_t errlen) {
    err[0] = 0;
    if (!E->m->lm_head.w || !E->embed) { snprintf(err, errlen, "MTP：需要 GGUF 的 lm_head / embed"); return NULL; }
    eng_mtp *M = calloc(1, sizeof *M);
    M->win = getenv("SALMON_MTP_WIN") ? atoi(getenv("SALMON_MTP_WIN")) : 2048;
    if (M->win <= 0) M->win = 1 << 30; // 0：整個 prompt
    if (M->win < 8) M->win = 8;
    M->taprows = M->win < eng_pf_tmax(E) ? M->win : eng_pf_tmax(E); // kpf 的一段裡位置 ≥ tap_from 的列
    M->kmax = getenv("SALMON_MTP_K") ? atoi(getenv("SALMON_MTP_K")) : 7;
    if (M->kmax < 1) M->kmax = 1;
    if (M->kmax > SM_SPEC_VBMAX - 1) M->kmax = SM_SPEC_VBMAX - 1;
    M->minp = getenv("SALMON_MTP_MINP") ? (float)atof(getenv("SALMON_MTP_MINP")) : 0.5f;
    M->slot = -1;
    M->pend_pos = -1;
    bool ok = false;
    const char *qp = getenv("SALMON_MTP");
    if (qp) ok = try_open(M, E, qp, err, errlen);
    else { // GGUF 目錄裡、或同層的 *-mtp/ 目錄裡的 mtp-*.gguf（格式不合的跳過，例如 Strata 自己的 qwen4exp-mtp）
        const char *gd = getenv("SALMON_GGUF") ? getenv("SALMON_GGUF") : ".";
        char pat[2][4200];
        snprintf(pat[0], sizeof pat[0], "%s/mtp-*.gguf", gd);
        snprintf(pat[1], sizeof pat[1], "%s/../*-mtp/mtp-*.gguf", gd);
        for (int p = 0; p < 2 && !ok; p++) {
            glob_t gl;
            if (glob(pat[p], 0, NULL, &gl)) continue;
            for (size_t i = 0; i < gl.gl_pathc && !ok; i++) ok = try_open(M, E, gl.gl_pathv[i], err, errlen);
            globfree(&gl);
        }
        if (!ok && getenv("SALMON_MTP_DBG") && err[0]) fprintf(stderr, "[engine] MTP：%s\n", err);
        if (!ok) err[0] = 0; // 沒有能用的檔案 = 沒有 MTP
    }
    if (ok && !ws_alloc(M, E)) { snprintf(err, errlen, "%s", eng_err()); ok = false; }
    if (!ok) { eng_mtp_close(M); return NULL; }
    return M;
}

// ---------------------------------------------------------------- KV
static bool kv_reserve(eng_mtp *M, eng *E, int need) {
    if (need <= M->kv.cap) return true;
    const int cmax = (E->smax - 8) * 4; // kops_qsa_select：smax ≥ 容量 / 4
    if (need > cmax) return fail("MTP KV：%d 超過上限 %d", need, cmax);
    int cap = M->kv.cap + (M->kv.cap / 4 > 4096 ? M->kv.cap / 4 : 4096);
    if (cap < need) cap = need;
    cap = (cap + 4095) / 4096 * 4096;
    if (cap > cmax) cap = cmax;
    const size_t per = (size_t)cap * 2 * 256 * 2 * 2 + (size_t)cap * 128 * 4 + (size_t)(cap / 4 + 1) * 128 * 2;
    sm_dbuf nb;
    if (!sm_dbuf_new(E->g, per, &nb)) return fail("MTP KV %d：%s", cap, sm_gpu_error());
    kops_kv k = {0};
    char *p = nb.dev;
    k.cap = cap;
    k.K = (uint16_t *)p; p += (size_t)cap * 1024;
    k.V = (uint16_t *)p; p += (size_t)cap * 1024;
    k.rawk = (float *)p; p += (size_t)cap * 512;
    k.kblk = (uint16_t *)p;
    if (M->kv.cap) {
        const size_t P = (size_t)M->kv.cap;
        CU(cudaMemcpyAsync(k.K, M->kv.K, P * 1024, cudaMemcpyDeviceToDevice, E->s));
        CU(cudaMemcpyAsync(k.V, M->kv.V, P * 1024, cudaMemcpyDeviceToDevice, E->s));
        CU(cudaMemcpyAsync(k.rawk, M->kv.rawk, P * 512, cudaMemcpyDeviceToDevice, E->s));
        CU(cudaMemcpyAsync(k.kblk, M->kv.kblk, (P / 4 + 1) * 256, cudaMemcpyDeviceToDevice, E->s));
        CU(cudaStreamSynchronize(E->s));
        sm_dbuf_free(E->g, &M->kvb);
    }
    M->kvb = nb;
    M->kv = k;
    M->gen++;
    for (int i = 0; i < M->ngr; i++) cudaGraphExecDestroy(M->gr[i].ex);
    M->ngr = 0;
    return true;
}

// ---------------------------------------------------------------- 一層 forward（T 列；hin [T][HCD]、tok [T]、*pos = 第 0 列的位置，都在裝置上）
// 工作區借 engine 的（驗證已經用完；同一個 stream）；殘差流 mh、輸出 x 是自己的
static bool layer(eng_mtp *M, eng *E, int T, const float *hin, const int32_t *tok, const int32_t *pos) {
    cudaStream_t s = E->s;
    KO(kops_embed(s, T, E->embed_fmt, E->embed, tok, 1, M->emb, E_D));
    KO(kops_rmsnorm(s, T, E_D, M->emb, M->en, M->enorm, 1));
    KO(kops_rmsnorm(s, T, E_HCD, hin, M->hn, M->hnorm, 1)); // 4 條流一起正規化
    KQ(kq_matvec(s, M->eh_e.p, M->eh_e.t, E_D, E_D, M->en, M->fe, T, 0));
    for (int r = 0; r < T * SM_HC; r += E_TMAX) {
        const int n = T * SM_HC - r < E_TMAX ? T * SM_HC - r : E_TMAX;
        KQ(kq_matvec(s, M->eh_h.p, M->eh_h.t, E_D, E_D, M->hn + (size_t)r * E_D, M->mh + (size_t)r * E_D, n, 0));
    }
    KO(kops_resid(s, T, M->mh, M->fe, M->zinj)); // mh[t][s] += fe[t]（inject 部分和 0 → js = 2·sigmoid(0) = 1）
    // attention
    KO(kops_hc(s, T, &M->ahc, 0, M->mh, E->out, E->inj[0], E->inj[1], E->x, E->pd));
    KQ(kq_matvec(s, M->k.p, M->k.t, M->k.N, M->k.K, E->x, E->kk, T, 0));
    KQ(kq_matvec(s, M->v.p, M->v.t, M->v.N, M->v.K, E->x, E->vv, T, 0));
    const kops_mv mm[1] = {{M->idx, 640, E->iqk, 640}};
    KO(kops_bf16_mv(s, T, 1, mm, E_D, E->x, E_D));
    KQ(kq_matvec(s, M->q.p, M->q.t, M->q.N, M->q.K, E->x, E->qg, T, 0));
    KO(kops_attn_prep(s, T, pos, E->qg, E->kk, E->vv, E->iqk, M->qn, M->kn, M->iqn, M->ikn, &M->kv, E->aq, E->iq));
    KO(kops_qsa_select(s, T, pos, E->iq, &M->kv, E->score, E->smax, E->sel));
    KO(kops_attn(s, T, pos, E->aq, &M->kv, E->sel, 0, E->qg, E->part, E->attws, E->ay));
    KQ(kq_matvec(s, M->o.p, M->o.t, M->o.N, M->o.K, E->ay, E->out, T, 0));
    KO(kops_hc(s, T, &M->mhc, 1, M->mh, E->out, E->inj[1], E->inj[0], E->x, E->pd));
    // MoE
    KQ(kq_matvec(s, M->sg.p, M->sg.t, M->sg.N, M->sg.K, E->x, E->shg, T, 0));
    KQ(kq_matvec(s, M->su.p, M->su.t, M->su.N, M->su.K, E->x, E->shu, T, 0));
    KO(kops_silu_mul(s, T * SM_SHARED_INTER, E->shg, E->shu, E->shh));
    KO(kops_router(s, T, M->wr, M->wsg, E->x, E->rlg, E->ids, E->wts, E->w10, E->sgw, NULL));
    KQ(kq_moe_gate_up(s, &M->moe, E->x, E_D, E->ids, E->H, T, 0));
    KQ(kq_moe_down(s, &M->moe, E->H, E->ids, E->w10, E->mws, E->out, E_D, T, 0));
    KQ(kq_matvec_ex(s, M->sd.p, M->sd.t, M->sd.N, M->sd.K, E->shh, SM_SHARED_INTER, E->out, E_D, E->sgw, T, KQ_ACC));
    // MTP 自己的 mixer：mh 加上最後的殘差（連續猜的下一步用它）、x = 輸出
    KO(kops_hc(s, T, &M->head, 1, M->mh, E->out, E->inj[0], E->inj[1], M->x, E->pd));
    return true;
}

// lm_head（draft vocab）→ 前 16 名 → path[n]、prob[n]
static bool head(eng_mtp *M, eng *E, int advance) {
    cudaStream_t s = E->s;
    KQ(kq_matvec(s, M->lmw.p, M->lmw.t, M->lmw.N, M->lmw.K, M->xo, M->lg, 1, 0));
    KO(kops_topk(s, 1, M->lg, M->nv, M->nv, TOPK, M->tki, M->tkv, M->tkws));
    EK(eng_mtp_head_out(s, M->st, M->tki, M->tkv, TOPK, M->vocab_d, advance));
    return true;
}

// 連續猜一步：(上一步的殘差流 ho, 上一步的猜測 ctok)，位置 cpos
static bool step(eng_mtp *M, eng *E) {
    if (!layer(M, E, 1, M->ho, &M->st->ctok, &M->st->cpos)) return false;
    EK(eng_mtp_pick(E->s, M->st, 0, M->x, M->mh, M->xo, M->ho));
    return head(M, E, 1);
}

// kind 0：驗證（nb 列）+ 接受判定之後：各列 = (主模型的殘差流 E->h[t], 下一個 token)，位置 p0 + t；取第 j 列
// kind 1：lm_head → 第一個猜測；kind 2：連續猜一步 → 第一個猜測。1、2 之後接連續猜的迴圈（while 條件節點，裝置上判斷要不要再猜）
static bool capture(eng_mtp *M, eng *E, eng_slot *S, int kind, int nb, cudaGraph_t *out) {
    cudaStream_t s = E->s;
    cudaGraph_t g = NULL, body = NULL;
    CU(cudaGraphCreate(&g, 0));
    cudaGraphConditionalHandle h = 0;
    const bool chain = kind != 0 && M->kmax > 1;
    bool ok = !chain || cudaGraphConditionalHandleCreate(&h, g, 0, 0) == cudaSuccess || fail("MTP：conditional handle");
    ok = ok && (cudaStreamBeginCaptureToGraph(s, g, NULL, NULL, 0, cudaStreamCaptureModeThreadLocal) == cudaSuccess || fail("MTP：capture"));
    if (!ok) { cudaGraphDestroy(g); return false; }
    if (kind == 0) {
        ok = !eng_mtp_ctx_prep(s, M->st, E->jn_d, E->tok_d, S->pos_d, nb - 1) || fail("MTP：ctx_prep");
        ok = ok && layer(M, E, nb, E->h, M->st->rowtok, &M->st->rpos) && (!eng_mtp_pick(s, M->st, 1, M->x, M->mh, M->xo, M->ho) || fail("MTP：pick"));
    } else ok = kind == 1 ? head(M, E, 0) : step(M, E);
    if (ok && chain) {
        ok = !eng_mtp_chain_ctl(s, M->st, M->kmax, M->minp, h) || fail("MTP：chain_ctl");
        enum cudaStreamCaptureStatus cs;
        cudaGraph_t cg;
        const cudaGraphNode_t *dep = NULL;
        size_t nd = 0;
        ok = ok && (cudaStreamGetCaptureInfo(s, &cs, NULL, &cg, &dep, NULL, &nd) == cudaSuccess || fail("MTP：capture info"));
        if (ok) {
            struct cudaGraphNodeParams np;
            memset(&np, 0, sizeof np);
            np.type = cudaGraphNodeTypeConditional;
            np.conditional.handle = h;
            np.conditional.type = cudaGraphCondTypeWhile;
            np.conditional.size = 1;
            cudaGraphNode_t node;
            ok = cudaGraphAddNode(&node, cg, dep, NULL, nd, &np) == cudaSuccess || fail("MTP：while 節點");
            ok = ok && (cudaStreamUpdateCaptureDependencies(s, &node, NULL, 1, cudaStreamSetCaptureDependencies) == cudaSuccess || fail("MTP：capture 相依"));
            body = np.conditional.phGraph_out[0];
        }
    }
    cudaGraph_t g2 = NULL;
    const cudaError_t ce = cudaStreamEndCapture(s, &g2);
    if (ok && ce != cudaSuccess) ok = fail("MTP capture：%s", cudaGetErrorString(ce));
    if (ok && body) { // 迴圈本體：一步 + 條件
        ok = cudaStreamBeginCaptureToGraph(s, body, NULL, NULL, 0, cudaStreamCaptureModeThreadLocal) == cudaSuccess || fail("MTP：capture（迴圈）");
        if (ok) {
            ok = step(M, E) && (!eng_mtp_chain_ctl(s, M->st, M->kmax, M->minp, h) || fail("MTP：chain_ctl"));
            cudaGraph_t b2 = NULL;
            const cudaError_t be = cudaStreamEndCapture(s, &b2);
            if (ok && be != cudaSuccess) ok = fail("MTP capture（迴圈）：%s", cudaGetErrorString(be));
        }
    }
    if (!ok) { cudaGraphDestroy(g); cudaGetLastError(); return false; }
    *out = g;
    return true;
}

static bool run(eng_mtp *M, eng *E, eng_slot *S, int kind, int nb) {
    const int sid = kind == 0 ? S->id : -1;
    const unsigned sgen = kind == 0 ? S->gen : 0;
    for (int i = 0; i < M->ngr; i++) {
        const mgraph *G = &M->gr[i];
        if (G->kind == kind && G->nb == nb && G->sid == sid && G->gen == M->gen && G->sgen == sgen) { CU(cudaGraphLaunch(G->ex, E->s)); return true; }
    }
    if (M->ngr == NGR) { cudaGraphExecDestroy(M->gr[0].ex); memmove(M->gr, M->gr + 1, sizeof(mgraph) * (NGR - 1)); M->ngr--; }
    cudaGraph_t g = NULL;
    if (!capture(M, E, S, kind, nb, &g)) return false;
    mgraph *G = &M->gr[M->ngr];
    const cudaError_t ie = cudaGraphInstantiate(&G->ex, g, 0);
    cudaGraphDestroy(g);
    if (ie != cudaSuccess) return fail("MTP cudaGraphInstantiate：%s", cudaGetErrorString(ie));
    G->kind = kind;
    G->nb = nb;
    G->sid = sid;
    G->gen = M->gen;
    G->sgen = sgen;
    M->ngr++;
    CU(cudaGraphLaunch(G->ex, E->s));
    return true;
}

// 讀回猜測狀態（同步）
static bool readback(eng_mtp *M, eng *E) {
    CU(cudaMemcpyAsync(M->hst, M->st, sizeof(eng_mtp_st), cudaMemcpyDeviceToHost, E->s));
    return eng_sync(E);
}

// ---------------------------------------------------------------- prompt 的 KV（prefill 的每段之後）
static int tap_fn(void *ctx, cudaStream_t s, int nb, const float *h, int ldh, int tap, int row0) {
    (void)ctx; (void)s; (void)nb; (void)h; (void)ldh; (void)tap; (void)row0;
    return 0; // 最後的殘差流已經在 E->tap_h（eng_pf.c）；eng_mtp_fed 直接讀
}

static int lcp(const int32_t *a, int na, const int32_t *b, int nb) {
    int n = na < nb ? na : nb, i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
}

void eng_mtp_begin(eng_mtp *M, eng *E, eng_slot *S, const int32_t *prompt, int start, int np) {
    // 同一個 slot、KV 用過的 token 與這次的 prompt 相同到 start 為止：start 之前的 KV 還能用
    const int lc = M->slot == S->id ? lcp(M->mtok, M->mtok_n, prompt, np) : 0;
    const int valid = M->done < lc - 1 ? M->done : lc - 1;
    const int from = np - M->win > start ? np - M->win : start;
    if (!(M->slot == S->id && valid >= start && from == start && M->base <= start)) M->base = from;
    M->from = from;
    M->done = from;
    M->slot = S->id;
    M->S = S;
    M->pend_pos = -1;
    if (M->mtok_cap < np + 1) {
        M->mtok_cap = np + 4096;
        M->mtok = realloc(M->mtok, sizeof(int32_t) * (size_t)M->mtok_cap);
    }
    memcpy(M->mtok, prompt, sizeof(int32_t) * (size_t)np);
    M->mtok_n = np;
    eng_mtp_tap(M, E);
}

void eng_mtp_tap(eng_mtp *M, eng *E) {
    E->tap = tap_fn;
    E->tap_ctx = M;
    E->tap_from = M->from;
    E->tap_h = M->tapb;
    E->tap_hrows = M->taprows;
    E->tap_last = true;
}

void eng_mtp_end(eng_mtp *M, eng *E) {
    (void)M;
    E->tap = NULL;
    E->tap_ctx = NULL;
    E->tap_h = NULL;
    E->tap_hrows = 0;
    E->tap_last = false;
}

// 位置 q0 … q0 + n − 1 的 KV：殘差流 h [n][HCD]，token = 下一個位置的（slot 的 hist_d）
static bool fill(eng_mtp *M, eng *E, eng_slot *S, const float *h, int q0, int n) {
    for (int i = 0; i < n; i += E_TMAX) {
        const int m = n - i < E_TMAX ? n - i : E_TMAX;
        EK(eng_mtp_set(E->s, M->st, -1, -1, -1, M->base, q0 + i - M->base));
        if (!layer(M, E, m, h + (size_t)i * E_HCD, S->hist_d + q0 + i + 3, &M->st->fpos)) return false;
    }
    return true;
}

bool eng_mtp_fed(eng_mtp *M, eng *E, int pos0, int T, bool pf) {
    const int qf = M->from > pos0 ? M->from : pos0, ql = pos0 + T - 1, n = ql - qf + 1;
    if (n <= 0) return true;
    eng_slot *S = M->S;
    if (!S || S->pos != pos0 + T) return fail("MTP：slot 的位置不對");
    // 列：kpf prefill 是 tap 暫存（第 0 列 = 位置 qf），否則是 forward 的殘差流（第 t 列 = 位置 pos0 + t）
    const float *h = pf ? M->tapb : E->h + (size_t)(qf - pos0) * E_HCD;
    if (!kv_reserve(M, E, pos0 + T + E_TMAX - M->base)) return false;
    if (M->pend_pos >= 0 && M->pend_pos == qf - 1 && !fill(M, E, S, M->pend, M->pend_pos, 1)) return false;
    if (n > 1 && !fill(M, E, S, h, qf, n - 1)) return false;
    CU(cudaMemcpyAsync(M->pend, h + (size_t)(n - 1) * E_HCD, E_HCD * 4, cudaMemcpyDeviceToDevice, E->s));
    M->pend_pos = ql;
    M->done = ql;
    return true;
}

// ---------------------------------------------------------------- 生成迴圈（同 eng_spec_gen；猜測來源 0 = MTP、1 = 後綴）
static bool is_stop(const sm_gen *g, int32_t t) {
    for (int i = 0; i < g->nstop; i++) if (g->stop[i] == t) return true;
    return false;
}

static bool trim(eng *E, eng_slot *S, int p0, int keep) {
    if (keep >= S->spJ) return true;
    const int32_t J = keep, pos = p0 + keep;
    cudaError_t c = cudaMemcpyAsync(&S->sp->J, &J, 4, cudaMemcpyHostToDevice, E->s);
    if (c == cudaSuccess) c = cudaMemcpyAsync(S->pos_d, &pos, 4, cudaMemcpyHostToDevice, E->s);
    if (c != cudaSuccess) return fail("trim：%s", cudaGetErrorString(c));
    if (!eng_sync(E)) return false;
    S->spJ = keep;
    S->pos = S->vlen = pos;
    return true;
}

int eng_mtp_gen(eng_mtp *M, eng *E, eng_slot *S, int np, const int32_t *prompt, int32_t first, const sm_gen *g, sm_tok_cb cb, void *ctx,
                sm_gen_stats *st, int *got, unsigned long long *rng) {
    enum { VB = SM_SPEC_VBMAX };
    const bool greedy = g->temperature <= 0;
    const kops_gen kg = {g->temperature, g->top_p, g->top_k};
    sm_spec_cfg cfg;
    sm_spec_cfg_env(&cfg);
    if (!getenv("SALMON_DF_CONF")) cfg.dconf = M->minp; // conf 的門檻 = 連續猜的門檻
    sm_suf_cfg sc;
    sm_suf_cfg_env(&sc);
    const bool swc = sm_sw_cost_on(&cfg, greedy, true);
    sm_sw_state sws;
    const bool nb8 = getenv("SALMON_KQ_NB8") && atoi(getenv("SALMON_KQ_NB8"));
    sm_sw_init(&sws, nb8 ? &sm_sw_cost_gb10_nb8 : &sm_sw_cost_gb10, cfg.lmax);
    // SALMON_SPEC_STATS：接受統計（0 = MTP、1 = 後綴）、各 NB 的每輪 GPU 時間、連續猜的步數與時間
    const bool sstat = getenv("SALMON_SPEC_STATS") != NULL;
    int ss_j[2][VB] = {{0}}, ss_n[2] = {0}, ss_acc[2] = {0}, ss_nd[2] = {0}, ss_skip = 0, ss_lazy = 0, ss_chain = 0, sp_nb[VB + 1] = {0};
    double ss_gnb[VB + 1] = {0};
    FILE *spdump = getenv("SALMON_SPEC_DUMP") ? fopen(getenv("SALMON_SPEC_DUMP"), "a") : NULL;
    const int n = g->max_tokens;
    int32_t *seq = malloc(sizeof(int32_t) * (size_t)(np + n + 16));
    memcpy(seq, prompt, sizeof(int32_t) * (size_t)np);
    int ns = np;
    seq[ns++] = first;
    int32_t last = first;
    int fin = -1;
    bool have = false, xo_ok = false; // have：hst 的 path / prob 是這一輪的猜測；xo_ok：xo 是上一輪第 j 列（可以補猜）
    if (!kv_reserve(M, E, np + 2 * VB - M->base) || cudaMemcpyAsync(S->rng_d, rng, 8, cudaMemcpyHostToDevice, E->s) != cudaSuccess) {
        fin = SM_FIN_ERROR;
        goto done;
    }
    if (M->pend_pos == np - 1) { // 第一個猜測：prompt 最後一個位置的殘差流 + 第一個生成的 token
        if (eng_mtp_set(E->s, M->st, 0, first, np - 1 - M->base, M->base, -1) ||
            cudaMemcpyAsync(M->ho, M->pend, E_HCD * 4, cudaMemcpyDeviceToDevice, E->s) != cudaSuccess || !run(M, E, S, 2, 1) || !readback(M, E)) {
            fin = SM_FIN_ERROR;
            goto done;
        }
        have = true;
        M->done = np;
    }
    M->pend_pos = -1;
    while (fin < 0) {
        const int p0 = S->pos;
        if (p0 + VB + 2 >= E->max_ctx) { fin = SM_FIN_CTX; break; }
        if (!kv_reserve(M, E, p0 + 2 * VB + 2 - M->base)) { fin = SM_FIN_ERROR; break; }
        sm_suf sf;
        sm_suf_find(&sc, seq, ns, &sf);
        bool lazy = false;
        if (!have && xo_ok && !sf.copy) { // 上一輪省掉了猜測、這輪不是照抄：補猜
            if (!run(M, E, S, 1, 1) || !readback(M, E)) { fin = SM_FIN_ERROR; break; }
            ss_lazy++;
            lazy = have = true;
        }
        int32_t dr[VB], dpath[ENG_MTP_KMAX] = {0};
        float dprob[ENG_MTP_KMAX] = {0};
        const int dn = have ? M->hst->n : 0;
        if (dn > 1) ss_chain += dn - 1;
        memcpy(dpath, M->hst->path, sizeof(int32_t) * (size_t)dn);
        memcpy(dprob, M->hst->prob, sizeof(float) * (size_t)dn);
        int nd = 0;
        bool dfr = false;
        if (have) { // 信心低於門檻截斷（第一個一定收），成本策略再重選
            nd = sm_spec_conf_nd(&cfg, dprob, dn + 1);
            if (swc) { nd = sm_sw_pick(&sws, dprob, dn, nd); dfr = true; }
            for (int i = 0; i < nd; i++) dr[i] = dpath[i];
        }
        const int src = sm_suf_use(&sc, &sf, dr, &nd) ? 1 : 0;
        if (src) st->ngram_rounds++;
        const bool skip = sm_suf_df_skip(&sc, &sf, src == 1, true);
        const bool have_r = have;
        E->in_tok[0] = last;
        memcpy(E->in_tok + 1, dr, sizeof(int32_t) * (size_t)nd);
        const double tr0 = sm_now();
        { // 一輪：驗證、接受判定、MTP 的 nb 列（KV + 第 j 列）、猜下一輪的第一個（skip：不猜）
            const int nb = nd + 1;
            eng_seq q = {S, nb, 0};
            cudaStream_t s = E->s;
            cudaEventRecord(M->ev[0], s);
            bool ok = eng_fwd_async(E, &q, 1, EF_VERIFY);
            const int ea = ok ? kops_spec_accept(s, nd, E->logits, E_V, E_V, E->tok_d + 1, kg, S->rng_d, S->sp, E->jn_d, S->pos_d, S->hist_d, E->spws) : 0;
            if (ea) ok = fail("kops_spec_accept：%s", kops_err_str(ea));
            ok = ok && run(M, E, S, 0, nb) && (skip || run(M, E, S, 1, 1));
            ok = ok && cudaMemcpyAsync(E->jn_h, E->jn_d, 8, cudaMemcpyDeviceToHost, s) == cudaSuccess &&
                 cudaMemcpyAsync(M->hst, M->st, sizeof(eng_mtp_st), cudaMemcpyDeviceToHost, s) == cudaSuccess && cudaEventRecord(M->ev[1], s) == cudaSuccess;
            if (ok) ok = eng_sync(E);
            if (!ok) { fin = SM_FIN_ERROR; break; }
            float ms = 0;
            if (cudaEventElapsedTime(&ms, M->ev[0], M->ev[1]) == cudaSuccess) E->last_ms = ms;
            S->spJ = 0;
        }
        bool bad = false;
        for (int t = 0; t <= nd; t++) bad |= E->bad_h[t] != 0;
        if (bad) { S->bad = true; fin = SM_FIN_ERROR; break; }
        const int j = E->jn_h[0];
        const int32_t nx = E->jn_h[1];
        for (int t = 0; t <= j; t++) S->hist[p0 + 2 + t] = E->in_tok[t];
        S->pos = S->vlen = p0 + j + 1;
        S->exact = -1;
        S->spJ = j + 1;
        M->done = p0 + j + 1;
        have = !skip;
        xo_ok = true;
        st->rounds++;
        st->accepted += j;
        if (swc) {
            if (dfr && src == 0) sm_sw_note_df(&sws, dprob, nd, j);
            sm_sw_note_round(&sws, nd, j, skip, lazy);
        }
        if (spdump) { // SALMON_SPEC_DUMP：同 eng_spec.c（path / prob 只有前 KMAX 個）
            fprintf(spdump, "R %d %d %d %d %d", ns, src, nd, j, (int)have_r);
            for (int i = 0; i < 7; i++) fprintf(spdump, " %d", i < dn ? dpath[i] : 0);
            for (int i = 0; i < 7; i++) fprintf(spdump, " %.4f", i < dn ? dprob[i] : 0.0f);
            fprintf(spdump, " %.3f %d %.3f\n", E->last_ms, (int)skip, (sm_now() - tr0) * 1e3);
        }
        if (sstat) { ss_j[src][j]++; ss_n[src]++; ss_acc[src] += j; ss_nd[src] += nd; ss_gnb[nd + 1] += E->last_ms; ss_skip += skip; }
        sp_nb[nd + 1]++;
        for (int i = 0; i <= j && fin < 0; i++) {
            const int32_t t = i < j ? dr[i] : nx;
            if (is_stop(g, t)) fin = SM_FIN_STOP;
            else {
                seq[ns++] = t;
                ++*got;
                if (cb && !cb(ctx, t)) fin = SM_FIN_CALLBACK;
                else if (*got >= n) fin = SM_FIN_LENGTH;
            }
            if (fin >= 0 && !trim(E, S, p0, i + 1)) fin = SM_FIN_ERROR;
        }
        last = nx;
        if (fin < 0 && g->yield && *g->yield) fin = SM_FIN_YIELD;
    }
done:
    if (!eng_spec_commit(E, S) && fin != SM_FIN_ERROR) fin = SM_FIN_ERROR;
    // KV 用過的 token：prompt + 送出的（位置 q 的 KV 用了 token q + 1）
    if (M->mtok_cap < ns) {
        M->mtok_cap = ns + 4096;
        M->mtok = realloc(M->mtok, sizeof(int32_t) * (size_t)M->mtok_cap);
    }
    memcpy(M->mtok, seq, sizeof(int32_t) * (size_t)ns);
    M->mtok_n = ns;
    if (fin == SM_FIN_ERROR) M->slot = -1;
    if (spdump) {
        fprintf(spdump, "S %d", np);
        for (int i = np; i < ns; i++) fprintf(spdump, " %d", seq[i]);
        fprintf(spdump, "\n");
        fclose(spdump);
    }
    if (sstat && st->rounds) {
        fprintf(stderr, "[stats] %d 輪、生成 %d、每輪平均 %.2f 個 token\n", st->rounds, *got, (double)*got / st->rounds);
        for (int k = 0; k < 2; k++) {
            if (!ss_n[k]) continue;
            fprintf(stderr, "[stats] %s：%d 輪，平均猜 %.2f、接受 %.2f；接受數分布", k ? "後綴" : "MTP", ss_n[k], (double)ss_nd[k] / ss_n[k], (double)ss_acc[k] / ss_n[k]);
            for (int i = 0; i < VB; i++) fprintf(stderr, " %d:%d", i, ss_j[k][i]);
            fprintf(stderr, "\n");
        }
        fprintf(stderr, "[stats] MTP 連續猜 %d 步（裝置上的迴圈）；照抄省掉猜測 %d 輪、補猜 %d 輪\n", ss_chain, ss_skip, ss_lazy);
        fprintf(stderr, "[stats] 各 NB 每輪 GPU ms：");
        for (int i = 1; i <= VB; i++)
            if (sp_nb[i]) fprintf(stderr, " %d:%.2f(%d)", i, ss_gnb[i] / sp_nb[i], sp_nb[i]);
        fprintf(stderr, "\n");
    }
    free(seq);
    return fin;
}
