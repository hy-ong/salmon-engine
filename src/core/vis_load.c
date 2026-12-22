// vision encoder 的權重（說明見 vis_load.h）
#include "vis_load.h"
#include "gguf.h"
#include "json.h"
#include "plat.h"
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zstd.h>

enum { G_F32 = 0, G_BF16 = 30, PAGE16K = 16384, NSEC = 6 };

static void ferr(char *err, size_t errlen, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void ferr(char *err, size_t errlen, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

// ---------------------------------------------------------------- canonical 版面
typedef struct {
    char name[96];
    int nd;
    int64_t sh[5];
    uint64_t bytes, off;
    qv_t *slot;
} centry;

static void cadd(centry *e, int *n, qv_t *slot, int nd, const int64_t *sh, const char *fmt, ...) __attribute__((format(printf, 6, 7)));
static void cadd(centry *e, int *n, qv_t *slot, int nd, const int64_t *sh, const char *fmt, ...) {
    centry *c = &e[(*n)++];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->name, sizeof c->name, fmt, ap);
    va_end(ap);
    c->nd = nd;
    uint64_t numel = 1;
    for (int d = 0; d < nd; d++) c->sh[d] = sh[d], numel *= (uint64_t)sh[d];
    c->bytes = numel * 2;
    c->slot = slot;
}
#define SH(...) ((const int64_t[]){__VA_ARGS__})
static int cmp_centry(const void *a, const void *b) { return strcmp(((const centry *)a)->name, ((const centry *)b)->name); }

// 333 個 tensor 的表：依名稱排序、填好位置與 v 的各欄位。回傳個數
static int canon(sm_vis *v, centry *e) {
    int n = 0;
    const char *P = "model.visual.";
    for (int b = 0; b < QV_DEPTH; b++) {
        qv_block *B = &v->blk[b];
        cadd(e, &n, &B->proj_b, 1, SH(QV_D), "%sblocks.%d.attn.proj.bias", P, b);
        cadd(e, &n, &B->proj_w, 2, SH(QV_D, QV_D), "%sblocks.%d.attn.proj.weight", P, b);
        cadd(e, &n, &B->qkv_b, 1, SH(3 * QV_D), "%sblocks.%d.attn.qkv.bias", P, b);
        cadd(e, &n, &B->qkv_w, 2, SH(3 * QV_D, QV_D), "%sblocks.%d.attn.qkv.weight", P, b);
        cadd(e, &n, &B->fc1_b, 1, SH(QV_FF), "%sblocks.%d.mlp.linear_fc1.bias", P, b);
        cadd(e, &n, &B->fc1_w, 2, SH(QV_FF, QV_D), "%sblocks.%d.mlp.linear_fc1.weight", P, b);
        cadd(e, &n, &B->fc2_b, 1, SH(QV_D), "%sblocks.%d.mlp.linear_fc2.bias", P, b);
        cadd(e, &n, &B->fc2_w, 2, SH(QV_D, QV_FF), "%sblocks.%d.mlp.linear_fc2.weight", P, b);
        cadd(e, &n, &B->n1b, 1, SH(QV_D), "%sblocks.%d.norm1.bias", P, b);
        cadd(e, &n, &B->n1w, 1, SH(QV_D), "%sblocks.%d.norm1.weight", P, b);
        cadd(e, &n, &B->n2b, 1, SH(QV_D), "%sblocks.%d.norm2.bias", P, b);
        cadd(e, &n, &B->n2w, 1, SH(QV_D), "%sblocks.%d.norm2.weight", P, b);
    }
    cadd(e, &n, &v->mfc1_b, 1, SH(QV_MD), "%smerger.linear_fc1.bias", P);
    cadd(e, &n, &v->mfc1_w, 2, SH(QV_MD, QV_MD), "%smerger.linear_fc1.weight", P);
    cadd(e, &n, &v->mfc2_b, 1, SH(QV_OUT), "%smerger.linear_fc2.bias", P);
    cadd(e, &n, &v->mfc2_w, 2, SH(QV_OUT, QV_MD), "%smerger.linear_fc2.weight", P);
    cadd(e, &n, &v->mnb, 1, SH(QV_D), "%smerger.norm.bias", P);
    cadd(e, &n, &v->mnw, 1, SH(QV_D), "%smerger.norm.weight", P);
    cadd(e, &n, &v->patch_b, 1, SH(QV_D), "%spatch_embed.proj.bias", P);
    cadd(e, &n, &v->patch_w, 5, SH(QV_D, QV_IN_CH, QV_TP, QV_PATCH, QV_PATCH), "%spatch_embed.proj.weight", P);
    cadd(e, &n, &v->pos, 2, SH(QV_POS_N, QV_D), "%spos_embed.weight", P);
    qsort(e, (size_t)n, sizeof *e, cmp_centry); // 名稱字典序（版面的順序，也給 cfind 用）
    uint64_t at = 0;
    for (int i = 0; i < n; i++) { // 每個 tensor 起點 256 B 對齊（= 官方 Vision.strata 的 S3 版面）
        e[i].off = at = (at + QV_ALIGN - 1) / QV_ALIGN * QV_ALIGN;
        at += e[i].bytes;
        *e[i].slot = (qv_t){e[i].off, e[i].bytes};
    }
    v->bytes = (at + QV_ALIGN - 1) / QV_ALIGN * QV_ALIGN;
    return n;
}
static const centry *cfind(const centry *e, int n, const char *name) {
    centry k;
    snprintf(k.name, sizeof k.name, "%s", name);
    return bsearch(&k, e, (size_t)n, sizeof *e, cmp_centry);
}

bool sm_vis_find(const sm_vis *v, const char *hf_name, qv_t *out) {
    sm_vis tmp;
    centry e[QV_NT_ULTRA];
    const int n = canon(&tmp, e);
    const centry *c = cfind(e, n, hf_name);
    if (!c) return false;
    (void)v;
    *out = (qv_t){c->off, c->bytes};
    return true;
}

static void addp(sm_vis *v, int kind, int aux, uint64_t off, uint64_t n, uint64_t dev) {
    v->p = realloc(v->p, sizeof *v->p * (size_t)(v->np + 1));
    v->p[v->np++] = (qv_piece){(uint8_t)kind, (uint8_t)aux, off, n, dev};
    v->file_bytes += n;
}
static int cmp_piece(const void *a, const void *b) {
    const qv_piece *x = a, *y = b;
    return x->off < y->off ? -1 : x->off > y->off;
}
// 依檔案位置排序；相鄰（檔案與映像都接續）的 COPY 併成一段
static void finish_plan(sm_vis *v) {
    qsort(v->p, (size_t)v->np, sizeof *v->p, cmp_piece);
    int k = 0;
    for (int i = 0; i < v->np; i++) {
        if (k && v->p[k - 1].kind == QV_P_COPY && v->p[i].kind == QV_P_COPY && v->p[k - 1].off + v->p[k - 1].n == v->p[i].off &&
            v->p[k - 1].dev + v->p[k - 1].n == v->p[i].dev) {
            v->p[k - 1].n += v->p[i].n;
            continue;
        }
        v->p[k++] = v->p[i];
    }
    v->np = k;
}

void sm_vis_close(sm_vis *v) {
    if (!v) return;
    free(v->path);
    free(v->p);
    free(v);
}

// ---------------------------------------------------------------- Ultra：*Vision.strata
static char *unzstd1(const uint8_t *src, size_t n, size_t *out_len) {
    size_t first = ZSTD_findFrameCompressedSize(src, n); // 後面的 skippable frame（補頁）不解
    if (ZSTD_isError(first) || first == 0 || first > n) first = n;
    if (ZSTD_getFrameContentSize(src, first) == ZSTD_CONTENTSIZE_ERROR) return NULL;
    ZSTD_DCtx *dc = ZSTD_createDCtx(); // 串流解（frame 沒寫原始大小時也行），上限 64 MiB
    ZSTD_inBuffer in = {src, first, 0};
    size_t cap = 1 << 20, len = 0, r = 1;
    char *o = malloc(cap + 1);
    while (in.pos < in.size && r) {
        if (cap - len < (1 << 16)) {
            if (cap >= (64u << 20)) break;
            o = realloc(o, (cap *= 2) + 1);
        }
        ZSTD_outBuffer ob = {o + len, cap - len, 0};
        r = ZSTD_decompressStream(dc, &ob, &in);
        if (ZSTD_isError(r)) break;
        len += ob.pos;
    }
    ZSTD_freeDCtx(dc);
    if (r) { free(o); return NULL; } // 錯誤、或 frame 沒解完
    o[len] = 0;
    *out_len = len;
    return o;
}

static bool pread_all(int fd, void *dst, size_t n, uint64_t off) {
    for (size_t got = 0; got < n;) {
        const ssize_t r = pread(fd, (char *)dst + got, n - got, (off_t)(off + got));
        if (r < 0 && errno == EINTR) continue;
        if (r <= 0) return false;
        got += (size_t)r;
    }
    return true;
}

// manifest.vision_config 的常數（HF config.json 的 vision_config 原樣）
static bool vcfg_ok(const js *vc, char *err, size_t errlen) {
    static const struct { const char *k; int v; } want[] = {
        {"depth", QV_DEPTH}, {"hidden_size", QV_D}, {"intermediate_size", QV_FF}, {"num_heads", QV_HEADS}, {"in_channels", QV_IN_CH},
        {"patch_size", QV_PATCH}, {"spatial_merge_size", QV_MERGE}, {"temporal_patch_size", QV_TP}, {"out_hidden_size", QV_OUT},
        {"num_position_embeddings", QV_POS_N},
    };
    if (!vc || vc->t != JS_OBJ) { ferr(err, errlen, "vision：manifest 沒有 vision_config"); return false; }
    for (size_t i = 0; i < sizeof want / sizeof *want; i++)
        if (js_num(vc, want[i].k, -1) != want[i].v) { ferr(err, errlen, "vision：vision_config.%s = %g，salmon-engine 是 %d", want[i].k, js_num(vc, want[i].k, -1), want[i].v); return false; }
    const char *act = js_str(vc, "hidden_act"), *mt = js_str(vc, "model_type");
    if (!act || strcmp(act, "gelu_pytorch_tanh")) { ferr(err, errlen, "vision：vision_config.hidden_act = %s（要 gelu_pytorch_tanh）", act ? act : "?"); return false; }
    if (!mt || strcmp(mt, "qwen4_moe_vision")) { ferr(err, errlen, "vision：vision_config.model_type = %s（要 qwen4_moe_vision）", mt ? mt : "?"); return false; }
    const js *ds = js_get(vc, "deepstack_visual_indexes");
    if (!ds || ds->t != JS_ARR || ds->n != 0) { ferr(err, errlen, "vision：vision_config.deepstack_visual_indexes 不是 []（salmon-engine 不支援 deepstack）"); return false; }
    return true;
}

sm_vis *sm_vis_open_strata(const char *path, char *err, size_t errlen) {
    sm_vis *v = calloc(1, sizeof *v);
    v->src = QV_SRC_STRATA;
    v->path = strdup(path);
    centry e[QV_NT_ULTRA];
    const int ne = canon(v, e);
    bool used[QV_NT_ULTRA] = {0};
    char *man = NULL;
    js *J = NULL;
    uint8_t *z = NULL;
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    struct stat sb;
    uint8_t hdr[PAGE16K];
    if (fd < 0 || fstat(fd, &sb)) { ferr(err, errlen, "vision：開不了 %s", path); goto bad; }
    const uint64_t fsize = (uint64_t)sb.st_size;
    if (fsize < PAGE16K || !pread_all(fd, hdr, sizeof hdr, 0)) { ferr(err, errlen, "vision：%s 太短", path); goto bad; }
    if (memcmp(hdr, "STRATA\0\x01", 8)) { ferr(err, errlen, "vision：%s 的 magic 不是 STRATA\\0\\x01", path); goto bad; }
    uint16_t nsec;
    memcpy(&nsec, hdr + 14, 2);
    if (nsec != NSEC) { ferr(err, errlen, "vision：%s 的 num_sections = %u（要 6）", path, nsec); goto bad; }
    uint64_t so[NSEC], sl[NSEC];
    for (int i = 0; i < NSEC; i++) { // 16 KiB 版面：表在 0x20，每筆 64 B {off, len, sha256[32], id, flags, reserved}
        const uint8_t *t = hdr + 0x20 + 64 * i;
        uint32_t id;
        memcpy(&so[i], t, 8);
        memcpy(&sl[i], t + 8, 8);
        memcpy(&id, t + 48, 4);
        if (id != (uint32_t)i) { ferr(err, errlen, "vision：%s 的 section %d 的 id 是 %u", path, i, id); goto bad; }
        const bool want = i == 0 || i == 3; // vision shard：只有 S0 manifest 與 S3 tensor 區
        if (want != (sl[i] != 0)) { ferr(err, errlen, "vision：%s 的 S%d %s（vision shard 只有 S0 與 S3）", path, i, sl[i] ? "不是空的" : "是空的"); goto bad; }
        if (sl[i] && (so[i] % PAGE16K || so[i] < PAGE16K || so[i] + sl[i] < so[i] || so[i] + sl[i] > fsize)) {
            ferr(err, errlen, "vision：%s 的 S%d 範圍不合法（off %llu、len %llu）", path, i, (unsigned long long)so[i], (unsigned long long)sl[i]);
            goto bad;
        }
    }
    if (so[0] < so[3] + sl[3] && so[3] < so[0] + sl[0]) { ferr(err, errlen, "vision：%s 的 S0 與 S3 重疊", path); goto bad; }
    z = malloc(sl[0]);
    size_t mlen = 0;
    if (!pread_all(fd, z, sl[0], so[0]) || !(man = unzstd1(z, sl[0], &mlen))) { ferr(err, errlen, "vision：%s 的 S0 manifest 讀取 / 解壓失敗", path); goto bad; }
    char jerr[128];
    J = js_parse(man, mlen, jerr, sizeof jerr);
    if (!J || J->t != JS_OBJ) { ferr(err, errlen, "vision：manifest %s", J ? "不是物件" : jerr); goto bad; }
    const char *fmt = js_str(J, "format"), *role = js_str(J, "shard_role");
    if (!fmt || strncmp(fmt, "strata_v1", 9)) { ferr(err, errlen, "vision：manifest format 是 %s（要 strata_v1.x）", fmt ? fmt : "?"); goto bad; }
    if (!role || strcmp(role, "vision_encoder")) { ferr(err, errlen, "vision：manifest shard_role 是 %s（要 vision_encoder）", role ? role : "?"); goto bad; }
    if (!vcfg_ok(js_get(J, "vision_config"), err, errlen)) goto bad;
    const js *ts = js_get(J, "tensors");
    if (!ts || ts->t != JS_ARR) { ferr(err, errlen, "vision：manifest 沒有 tensors"); goto bad; }
    if (js_num(J, "num_tensors", -1) != QV_NT_ULTRA || ts->n != QV_NT_ULTRA) {
        ferr(err, errlen, "vision：tensor 數 %g / %d（要 %d）", js_num(J, "num_tensors", -1), (int)ts->n, QV_NT_ULTRA);
        goto bad;
    }
    for (const js *t = ts->kid; t; t = t->next) {
        const char *nm = js_str(t, "name"), *dt = js_str(t, "dtype");
        const centry *c = nm ? cfind(e, ne, nm) : NULL;
        if (!c) { ferr(err, errlen, "vision：多出 salmon-engine 不認得的 tensor %s", nm ? nm : "?"); goto bad; }
        if (used[c - e]) { ferr(err, errlen, "vision：tensor %s 重複", nm); goto bad; }
        used[c - e] = true;
        const js *sh = js_get(t, "shape");
        int nd = 0;
        bool ok = dt && !strcmp(dt, "BF16") && sh && sh->t == JS_ARR;
        for (const js *d = ok ? sh->kid : NULL; d; d = d->next, nd++) ok = ok && nd < c->nd && d->num == (double)c->sh[nd];
        ok = ok && nd == c->nd && js_num(t, "nbytes", -1) == (double)c->bytes;
        const double o = js_num(t, "offset", -1);
        if (!ok || o < 0 || o + (double)c->bytes > (double)sl[3]) { ferr(err, errlen, "vision：%s 的 dtype / shape / nbytes / offset 不符", nm); goto bad; }
        addp(v, QV_P_COPY, 0, so[3] + (uint64_t)o, c->bytes, c->off);
    }
    v->ntensors = QV_NT_ULTRA;
    finish_plan(v);
    free(z);
    free(man);
    js_free(J);
    close(fd);
    return v;
bad:
    free(z);
    free(man);
    js_free(J);
    if (fd >= 0) close(fd);
    sm_vis_close(v);
    return NULL;
}

// ---------------------------------------------------------------- GGUF：mmproj（clip）
static bool kv_int(const sm_gguf *g, const char *k, int64_t want, char *err, size_t errlen) {
    int64_t x;
    if (!sm_gguf_int(g, k, &x) || x != want) { ferr(err, errlen, "vision：%s 的 %s 不是 %lld", g->path, k, (long long)want); return false; }
    return true;
}
static bool kv_f32s(const sm_gguf *g, const char *k, const float *want, int n, char *err, size_t errlen) {
    const sm_gkv *kv = sm_gguf_get(g, k);
    if (!kv || kv->type != SM_GV_ARR || kv->atype != SM_GV_F32 || kv->n != (uint64_t)n || memcmp(kv->arr, want, (size_t)n * 4)) {
        ferr(err, errlen, "vision：%s 的 %s 不符", g->path, k);
        return false;
    }
    return true;
}

typedef struct {
    const sm_gguf *g;
    bool *used;
    char *err;
    size_t errlen;
    bool ok;
} vg;

static const sm_gtensor *gneed(vg *c, uint32_t type, int nd, const uint64_t *ne, const char *fmt, ...) __attribute__((format(printf, 5, 6)));
static const sm_gtensor *gneed(vg *c, uint32_t type, int nd, const uint64_t *ne, const char *fmt, ...) {
    if (!c->ok) return NULL;
    char name[128];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(name, sizeof name, fmt, ap);
    va_end(ap);
    const sm_gtensor *t = sm_gguf_find(c->g, name);
    bool ok = t && t->type == type && (int)t->nd == nd;
    for (int d = 0; ok && d < nd; d++) ok = t->ne[d] == ne[d];
    if (!ok) { ferr(c->err, c->errlen, "vision：%s 的 %s %s", c->g->path, name, t ? "型別 / 形狀不符" : "找不到"); c->ok = false; return NULL; }
    bool *u = &c->used[t - c->g->t];
    if (*u) { ferr(c->err, c->errlen, "vision：%s 被用了兩次", name); c->ok = false; return NULL; }
    *u = true;
    return t;
}
#define NE(...) ((const uint64_t[]){__VA_ARGS__})

// BF16 矩陣 [out][in]（ggml ne {in, out}）
static void gmat(vg *c, sm_vis *v, qv_t dst, int out, int in, const char *name) {
    const sm_gtensor *t = gneed(c, G_BF16, 2, NE((uint64_t)in, (uint64_t)out), "%s", name);
    if (t) addp(v, QV_P_COPY, 0, t->off, t->bytes, dst.off);
}
// F32 → BF16（ne：nd 個維度，numel 要等於 dst 的元素數）
static void gnar(vg *c, sm_vis *v, qv_t dst, int nd, const uint64_t *ne, const char *name) {
    const sm_gtensor *t = gneed(c, G_F32, nd, ne, "%s", name);
    if (t && t->bytes != dst.bytes * 2) { ferr(c->err, c->errlen, "vision：%s 的大小不符", name); c->ok = false; return; }
    if (t) addp(v, QV_P_NARROW, 0, t->off, t->bytes, dst.off);
}

sm_vis *sm_vis_open_gguf(const sm_gguf *g, char *err, size_t errlen) {
    sm_vis *v = calloc(1, sizeof *v);
    v->src = QV_SRC_GGUF;
    v->path = strdup(g->path);
    centry e[QV_NT_ULTRA];
    canon(v, e);
    vg c = {g, calloc((size_t)g->nt + 1, 1), err, errlen, true};
    const char *pt = sm_gguf_str(g, "clip.projector_type");
    if (!pt || strcmp(pt, "qwen3vl_merger")) { ferr(err, errlen, "vision：%s 的 clip.projector_type 是 %s（要 qwen3vl_merger）", g->path, pt ? pt : "?"); goto bad; }
    if (!kv_int(g, "clip.has_vision_encoder", 1, err, errlen) || !kv_int(g, "clip.vision.projection_dim", QV_OUT, err, errlen) ||
        !kv_int(g, "clip.vision.patch_size", QV_PATCH, err, errlen) || !kv_int(g, "clip.vision.embedding_length", QV_D, err, errlen) ||
        !kv_int(g, "clip.vision.feed_forward_length", QV_FF, err, errlen) || !kv_int(g, "clip.vision.block_count", QV_DEPTH, err, errlen) ||
        !kv_int(g, "clip.vision.attention.head_count", QV_HEADS, err, errlen) || !kv_int(g, "clip.vision.spatial_merge_size", QV_MERGE, err, errlen))
        goto bad;
    double eps;
    if (!sm_gguf_flt(g, "clip.vision.attention.layer_norm_epsilon", &eps) || eps != (double)1e-6f) { ferr(err, errlen, "vision：%s 的 layer_norm_epsilon 不是 1e-6", g->path); goto bad; }
    if (!kv_f32s(g, "clip.vision.image_mean", (const float[]){0.5f, 0.5f, 0.5f}, 3, err, errlen) ||
        !kv_f32s(g, "clip.vision.image_std", (const float[]){0.5f, 0.5f, 0.5f}, 3, err, errlen))
        goto bad;
    const sm_gkv *ds = sm_gguf_get(g, "clip.vision.is_deepstack_layers");
    if (ds) { // 有這個 key 時要 27 個 false
        bool ok = ds->type == SM_GV_ARR && ds->atype == SM_GV_BOOL && ds->n == QV_DEPTH;
        for (uint64_t i = 0; ok && i < ds->n; i++) ok = !((const uint8_t *)ds->arr)[i];
        if (!ok) { ferr(err, errlen, "vision：%s 有 deepstack 層（salmon-engine 不支援）", g->path); goto bad; }
    }
    for (int b = 0; b < QV_DEPTH && c.ok; b++) {
        const qv_block *B = &v->blk[b];
        char nm[96];
#define N_(s) (snprintf(nm, sizeof nm, "v.blk.%d." s, b), nm)
        gnar(&c, v, B->n1w, 1, NE(QV_D), N_("ln1.weight"));
        gnar(&c, v, B->n1b, 1, NE(QV_D), N_("ln1.bias"));
        gnar(&c, v, B->n2w, 1, NE(QV_D), N_("ln2.weight"));
        gnar(&c, v, B->n2b, 1, NE(QV_D), N_("ln2.bias"));
        gmat(&c, v, B->qkv_w, 3 * QV_D, QV_D, N_("attn_qkv.weight"));
        gnar(&c, v, B->qkv_b, 1, NE(3 * QV_D), N_("attn_qkv.bias"));
        gmat(&c, v, B->proj_w, QV_D, QV_D, N_("attn_out.weight"));
        gnar(&c, v, B->proj_b, 1, NE(QV_D), N_("attn_out.bias"));
        gmat(&c, v, B->fc1_w, QV_FF, QV_D, N_("ffn_up.weight"));
        gnar(&c, v, B->fc1_b, 1, NE(QV_FF), N_("ffn_up.bias"));
        gmat(&c, v, B->fc2_w, QV_D, QV_FF, N_("ffn_down.weight"));
        gnar(&c, v, B->fc2_b, 1, NE(QV_D), N_("ffn_down.bias"));
#undef N_
    }
    for (int t = 0; t < QV_TP && c.ok; t++) { // patch embed：幀 t（ggml ne {16, 16, 3, 1152} = [1152][3][16][16]）
        const sm_gtensor *x = gneed(&c, G_F32, 4, NE(QV_PATCH, QV_PATCH, QV_IN_CH, QV_D), t ? "v.patch_embd.weight.1" : "v.patch_embd.weight");
        if (x) addp(v, QV_P_PATCH, t, x->off, x->bytes, v->patch_w.off);
    }
    gnar(&c, v, v->patch_b, 1, NE(QV_D), "v.patch_embd.bias");
    gnar(&c, v, v->pos, 2, NE(QV_D, QV_POS_N), "v.position_embd.weight");
    gnar(&c, v, v->mnw, 1, NE(QV_D), "v.post_ln.weight");
    gnar(&c, v, v->mnb, 1, NE(QV_D), "v.post_ln.bias");
    gmat(&c, v, v->mfc1_w, QV_MD, QV_MD, "mm.0.weight");
    gnar(&c, v, v->mfc1_b, 1, NE(QV_MD), "mm.0.bias");
    gmat(&c, v, v->mfc2_w, QV_OUT, QV_MD, "mm.2.weight");
    gnar(&c, v, v->mfc2_b, 1, NE(QV_OUT), "mm.2.bias");
    if (!c.ok) goto bad;
    for (int i = 0; i < g->nt; i++)
        if (!c.used[i]) { ferr(err, errlen, "vision：%s 多出 salmon-engine 不認得的 tensor %s", g->path, g->t[i].name); goto bad; }
    if (g->nt != QV_NT_GGUF) { ferr(err, errlen, "vision：%s 的 tensor 數 %d（要 %d）", g->path, g->nt, QV_NT_GGUF); goto bad; }
    v->ntensors = g->nt;
    finish_plan(v);
    free(c.used);
    return v;
bad:
    free(c.used);
    sm_vis_close(v);
    return NULL;
}

// ---------------------------------------------------------------- 轉換（CPU；載入與 build_host 共用）
static inline bool bf_ok(uint16_t u) { return (u & 0x7f80u) != 0x7f80u; }
static inline bool f32_ok(uint32_t u) { return (u & 0xffffu) == 0 && (u & 0x7f800000u) != 0x7f800000u; }

// BF16 原樣：全部有限。回傳第一個不合格的索引，全部合格回傳 n
static size_t chk_bf16(const uint16_t *s, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (!bf_ok(s[i])) return i;
    return n;
}
// F32 → BF16（n 個值）；回傳第一個不合格的索引，全部合格回傳 n
static size_t narrow(const uint32_t *s, uint16_t *d, size_t n) {
    for (size_t i = 0; i < n; i++) {
        if (!f32_ok(s[i])) return i;
        d[i] = (uint16_t)(s[i] >> 16);
    }
    return n;
}

bool sm_vis_conv(const qv_sub *u, const uint8_t *hb, uint8_t *cb, size_t *cpos, uint64_t span_a, char *msg, size_t ml, const char *path) {
    const uint8_t *s = hb + u->src;
    if (u->kind == QV_P_COPY) {
        const size_t at = chk_bf16((const uint16_t *)s, u->n / 2);
        if (at != u->n / 2) { snprintf(msg, ml, "vision：%s 的 offset %llu 有非有限的 BF16", path, (unsigned long long)(span_a + u->src + 2 * at)); return false; }
        return true;
    }
    uint16_t *d = (uint16_t *)(cb + *cpos);
    const size_t at = narrow((const uint32_t *)s, d, u->n / 4);
    if (at != u->n / 4) {
        snprintf(msg, ml, "vision：%s 的 offset %llu 的 F32 值 0x%08x 不是有限的 BF16 精確值，不能無損窄化", path, (unsigned long long)(span_a + u->src + 4 * at),
                 ((const uint32_t *)s)[at]);
        return false;
    }
    *cpos += u->n / 2;
    return true;
}

bool sm_vis_build_host(const sm_vis *v, void *dst, char *err, size_t errlen) {
    const int fd = open(v->path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { ferr(err, errlen, "vision：開不了 %s", v->path); return false; }
    uint8_t *have = calloc(v->bytes / 2 + 1, 1); // 每個 BF16 值有沒有來源（檢查計畫鋪滿每個 tensor、不重疊、不寫到空隙）
    memset(dst, 0, v->bytes);
    bool ok = true;
    for (int i = 0; ok && i < v->np; i++) {
        const qv_piece *p = &v->p[i];
        uint8_t *src = malloc(p->n);
        if (!pread_all(fd, src, p->n, p->off)) { ok = false; ferr(err, errlen, "vision：讀 %s 失敗", v->path); free(src); break; }
        qv_sub u = {p->kind, p->aux, 0, p->n, p->dev};
        uint8_t *cb = malloc(p->n / 2 + 64);
        size_t cpos = 0;
        char msg[384];
        if (!sm_vis_conv(&u, src, cb, &cpos, p->off, msg, sizeof msg, v->path)) { ok = false; ferr(err, errlen, "%s", msg); }
        else if (p->kind == QV_P_COPY) memcpy((uint8_t *)dst + p->dev, src, p->n);
        else if (p->kind == QV_P_NARROW) memcpy((uint8_t *)dst + p->dev, cb, p->n / 2);
        else
            for (uint64_t r = 0; r < p->n / (QV_PATCH * QV_PATCH * 4); r++)
                memcpy((uint8_t *)dst + p->dev + r * (2 * QV_PATCH * QV_PATCH * 2) + p->aux * QV_PATCH * QV_PATCH * 2, cb + r * QV_PATCH * QV_PATCH * 2, QV_PATCH * QV_PATCH * 2);
        // 涵蓋記號
        const uint64_t nv = p->kind == QV_P_COPY ? p->n / 2 : p->n / 4;
        for (uint64_t k = 0; ok && k < nv; k++) {
            uint64_t d;
            if (p->kind == QV_P_PATCH) d = p->dev / 2 + (k / 256) * 512 + p->aux * 256 + k % 256;
            else d = p->dev / 2 + k;
            if (d >= v->bytes / 2 || have[d]) { ok = false; ferr(err, errlen, "vision：擺放計畫重疊或超出映像（值 %llu）", (unsigned long long)d); }
            else have[d] = 1;
        }
        free(cb);
        free(src);
    }
    { // 每個 tensor 的每個值都有來源；空隙沒有被寫
        sm_vis tmp;
        centry e[QV_NT_ULTRA];
        const int n = canon(&tmp, e);
        uint8_t *in_t = calloc(v->bytes / 2 + 1, 1);
        for (int i = 0; i < n; i++) memset(in_t + e[i].off / 2, 1, e[i].bytes / 2);
        for (uint64_t k = 0; ok && k < v->bytes / 2; k++)
            if (have[k] != in_t[k]) { ok = false; ferr(err, errlen, "vision：映像的值 %llu %s", (unsigned long long)k, have[k] ? "在空隙裡" : "沒有來源"); }
        free(in_t);
    }
    free(have);
    plat_drop_cache(fd, 0, 0);
    close(fd);
    return ok;
}
