// qwenark: imported from qwental v1.8.0 (src/model.c, tag v1.8.0 = 7ca8eec). Changes for qwenark are marked "qwenark:".
// qwenark: 模型權重對照（Strata 的 .strata；說明見 model.h）：開檔、建區域、依層號組出 tensor 名稱並檢查格式與形狀、norm 前處理
#include "model.h"
#include "gguf.h"
#include "vis_load.h"
#include <dirent.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#define PFX "model.language_model."
enum { MEM_CAP = 8 << 20, MEM_MAXT = 512 };

typedef struct {
    sm_t *slot;
    char name[256];
} fixup;

typedef struct {
    sm_model *m;
    char *err;
    size_t errlen;
    bool ok;
    st_file *mem; // 前處理過的小 tensor（記憶體區域）
    uint64_t mem_used;
    fixup *fx;
    int nfx;
} ctx;

static void fail(ctx *c, const char *fmt, ...) {
    if (!c->ok) return; // 只記第一個錯誤
    c->ok = false;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->err, c->errlen, fmt, ap);
    va_end(ap);
}

// st_tensor 的格式碼（S_K 用 sq，其他照 dtype）
static int tfmt(const st_tensor *t) {
    if (t->sq) return t->sq;
    switch (t->dtype) {
    case ST_F32: return SQ_F32;
    case ST_F16: return SQ_F16;
    case ST_BF16: return SQ_BF16;
    case ST_I16: return SQ_I16;
    case ST_U8: return SQ_U8;
    default: return 0;
    }
}

static st_dtype sq_dtype(int fmt) {
    switch (fmt) {
    case SQ_F32: return ST_F32;
    case SQ_F16: return ST_F16;
    case SQ_BF16: return ST_BF16;
    case SQ_I16: return ST_I16;
    default: return ST_U8; // S_K、U8、BIN
    }
}

static int cmp_tname(const void *a, const void *b) { return strcmp(((const st_tensor *)a)->name, ((const st_tensor *)b)->name); }

static void add_region(st_model *st, st_file *f) {
    st->files = realloc(st->files, sizeof *st->files * (size_t)(st->nfiles + 1));
    st->files[st->nfiles++] = f;
}

// 一個 .strata 的 S1（所有 trunk tensor）與 S4（一個 tensor "strata.S4" 蓋住整段）做成區域，加進 st
static bool strata_regions(st_model *st, const sm_strata *s, st_file **s1, st_file **s4, char *err, size_t errlen) {
    uint64_t base;
    st_file *f = sm_strata_region(s, 1, "（S1 trunk）", &base, err, errlen);
    if (!f) return false;
    f->tensors = calloc((size_t)s->nt + 1, sizeof *f->tensors);
    for (int i = 0; i < s->nt; i++) {
        const sm_strata_tensor *q = &s->t[i];
        st_tensor *t = &f->tensors[f->ntensors++];
        t->name = strdup(q->name);
        t->dtype = sq_dtype(q->fmt);
        t->sq = q->fmt >= 1 && q->fmt <= 8 ? q->fmt : 0;
        t->ndim = q->ndim;
        for (int d = 0; d < q->ndim; d++) t->shape[d] = q->shape[d];
        t->offset = base + q->off;
        t->nbytes = q->bytes;
        t->data = (const char *)f->map + t->offset;
    }
    qsort(f->tensors, (size_t)f->ntensors, sizeof *f->tensors, cmp_tname);
    add_region(st, f);
    *s1 = f;
    *s4 = NULL;
    if (!s->sec[4].len) return true;
    f = sm_strata_region(s, 4, "（S4 expert）", &base, err, errlen);
    if (!f) return false;
    f->tensors = calloc(1, sizeof *f->tensors);
    st_tensor *t = &f->tensors[f->ntensors++];
    t->name = strdup("strata.S4");
    t->dtype = ST_U8;
    t->ndim = 1;
    t->shape[0] = (int64_t)s->sec[4].len;
    t->offset = base;
    t->nbytes = s->sec[4].len;
    t->data = (const char *)f->map + base;
    add_region(st, f);
    *s4 = f;
    return true;
}

// 名稱
static void vname(char *o, size_t n, const char *fmt, va_list ap) { vsnprintf(o, n, fmt, ap); }

static const st_tensor *find(ctx *c, const st_file *r, const char *name) {
    if (!c->ok) return NULL;
    const st_tensor *t = st_find(r, name);
    if (!t) {
        fail(c, "找不到 tensor：%s", name);
        return NULL;
    }
    c->m->total_bytes += t->nbytes;
    c->m->ntensors_used++;
    return t;
}

// 檢查格式與形狀（ndim 個維度）
static bool check(ctx *c, const st_tensor *t, int fmt, int ndim, const int64_t *shape) {
    if (!t) return false;
    bool ok = tfmt(t) == fmt && t->ndim == ndim;
    for (int d = 0; ok && d < ndim; d++) ok = t->shape[d] == shape[d];
    if (!ok) {
        char want[96] = "", got[96] = "";
        for (int d = 0; d < ndim; d++) snprintf(want + strlen(want), sizeof want - strlen(want), "%s%lld", d ? "x" : "", (long long)shape[d]);
        for (int d = 0; d < t->ndim; d++) snprintf(got + strlen(got), sizeof got - strlen(got), "%s%lld", d ? "x" : "", (long long)t->shape[d]);
        fail(c, "%s：預期 %s [%s]，實際 %s [%s]", t->name, sm_sq_name(fmt), want, sm_sq_name(tfmt(t)), got);
    }
    return ok;
}

// 矩陣 [out, in]
static sm_mat mat(ctx *c, const st_file *r, int fmt, int out, int in, const char *fmt_name, ...) {
    char name[256];
    va_list ap;
    va_start(ap, fmt_name);
    vname(name, sizeof name, fmt_name, ap);
    va_end(ap);
    sm_mat q = {0};
    const st_tensor *t = find(c, r, name);
    if (!check(c, t, fmt, 2, (const int64_t[]){out, in})) return q;
    q.t = t;
    q.fmt = fmt;
    q.out = out;
    q.in = in;
    q.row_bytes = (size_t)sm_sq_bytes(fmt, (uint64_t)in);
    return q;
}

// 同一個矩陣的一段列（視圖）
static sm_mat rows(sm_mat a, int r0, int n) {
    if (!a.t) return a;
    a.off += (uint64_t)r0 * a.row_bytes;
    a.out = n;
    return a;
}

// F32 小 tensor（原值，直接指向 S1）；shape 是 numel 個元素（可以是多維，乘起來比）
static sm_t vec(ctx *c, const st_file *r, int64_t numel, const char *fmt_name, ...) {
    char name[256];
    va_list ap;
    va_start(ap, fmt_name);
    vname(name, sizeof name, fmt_name, ap);
    va_end(ap);
    const st_tensor *t = find(c, r, name);
    if (!t) return NULL;
    int64_t n = 1;
    for (int d = 0; d < t->ndim; d++) n *= t->shape[d];
    if (tfmt(t) != SQ_F32 || n != numel) {
        fail(c, "%s：預期 F32 × %lld，實際 %s × %lld", name, (long long)numel, sm_sq_name(tfmt(t)), (long long)n);
        return NULL;
    }
    return t;
}

// 記憶體區域裡新增一個 F32 tensor（n 個元素），回傳可寫的位址；名稱登記到 slot（排序後才填指標）
static float *mem_new(ctx *c, sm_t *slot, const char *name, int64_t n) {
    if (!c->ok) return NULL;
    const uint64_t at = (c->mem_used + 255) / 256 * 256, nb = (uint64_t)n * 4;
    if (at + nb > c->mem->size || c->mem->ntensors >= MEM_MAXT || c->nfx >= MEM_MAXT) {
        fail(c, "前處理區域不夠（%s）", name);
        return NULL;
    }
    st_tensor *t = &c->mem->tensors[c->mem->ntensors++];
    t->name = strdup(name);
    t->dtype = ST_F32;
    t->ndim = 1;
    t->shape[0] = n;
    t->offset = at;
    t->nbytes = nb;
    t->data = (char *)c->mem->map + at;
    c->mem_used = at + nb;
    fixup *f = &c->fx[c->nfx++];
    f->slot = slot;
    snprintf(f->name, sizeof f->name, "%s", name);
    return (float *)t->data;
}

static float bf2f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// 零中心存法的 norm（F32 或 BF16）→ F32 的 1 + w
static void norm1p(ctx *c, sm_t *slot, const st_file *r, int64_t numel, const char *fmt_name, ...) {
    char name[256];
    va_list ap;
    va_start(ap, fmt_name);
    vname(name, sizeof name, fmt_name, ap);
    va_end(ap);
    const st_tensor *t = find(c, r, name);
    if (!t) return;
    int64_t n = 1;
    for (int d = 0; d < t->ndim; d++) n *= t->shape[d];
    const int f = tfmt(t);
    if ((f != SQ_F32 && f != SQ_BF16) || n != numel) {
        fail(c, "%s：預期 F32 / BF16 × %lld，實際 %s × %lld", name, (long long)numel, sm_sq_name(f), (long long)n);
        return;
    }
    char nn[300];
    snprintf(nn, sizeof nn, "%s#1+w", name);
    float *o = mem_new(c, slot, nn, n);
    if (!o) return;
    for (int64_t i = 0; i < n; i++) {
        float w;
        if (f == SQ_F32) memcpy(&w, (const char *)t->data + i * 4, 4);
        else {
            uint16_t b;
            memcpy(&b, (const char *)t->data + i * 2, 2);
            w = bf2f(b);
        }
        o[i] = 1.0f + w;
    }
}

static void hyper(ctx *c, const st_file *r, sm_hyper *h, bool inject, int fmt, const char *base) {
    norm1p(c, &h->norm, r, SM_HCD, "%s.hc_norm.weight", base);
    h->down = mat(c, r, fmt, SM_HC_LOWRANK, SM_HCD, "%s.input_mix_weight_down.weight", base);
    h->up = mat(c, r, fmt, SM_HCD, SM_HC_LOWRANK, "%s.input_mix_weight_up.weight", base);
    if (inject) h->inject = mat(c, r, fmt, SM_HC, SM_HCD, "%s.block_inject_weight.weight", base);
}

static void attn(ctx *c, const st_file *r, sm_attn *A, int fmt, const char *p) {
    const int D = SM_HIDDEN;
    A->q = mat(c, r, fmt, SM_ATT_QH * SM_ATT_HD * 2, D, "%s.self_attn.q_proj.weight", p);
    A->k = mat(c, r, fmt, SM_ATT_KVH * SM_ATT_HD, D, "%s.self_attn.k_proj.weight", p);
    A->v = mat(c, r, fmt, SM_ATT_KVH * SM_ATT_HD, D, "%s.self_attn.v_proj.weight", p);
    A->o = mat(c, r, fmt, D, SM_ATT_QH * SM_ATT_HD, "%s.self_attn.o_proj.weight", p);
    const sm_mat qk = mat(c, r, fmt, (SM_IDX_H + 1) * SM_IDX_D, D, "%s.self_attn.indexer.index_qk_proj.weight", p);
    A->idx_q = rows(qk, 0, SM_IDX_H * SM_IDX_D);
    A->idx_k = rows(qk, SM_IDX_H * SM_IDX_D, SM_IDX_D);
    norm1p(c, &A->q_norm, r, SM_ATT_HD, "%s.self_attn.q_norm.weight", p);
    norm1p(c, &A->k_norm, r, SM_ATT_HD, "%s.self_attn.k_norm.weight", p);
    norm1p(c, &A->idx_q_norm, r, SM_IDX_D, "%s.self_attn.indexer.q_layernorm.weight", p);
    norm1p(c, &A->idx_k_norm, r, SM_IDX_D, "%s.self_attn.indexer.k_layernorm.weight", p);
}

// MLP 的 dense 部分（router、shared expert）
static void mlp(ctx *c, const st_file *r, sm_moe *E, int fmt, const char *p) {
    const int D = SM_HIDDEN;
    E->router = mat(c, r, SQ_BF16, SM_EXPERTS, D, "%s.mlp.gate.weight", p);
    E->sh_gate = mat(c, r, fmt, SM_SHARED_INTER, D, "%s.mlp.shared_expert.gate_proj.weight", p);
    E->sh_up = mat(c, r, fmt, SM_SHARED_INTER, D, "%s.mlp.shared_expert.up_proj.weight", p);
    E->sh_down = mat(c, r, fmt, D, SM_SHARED_INTER, "%s.mlp.shared_expert.down_proj.weight", p);
    E->sh_gate_w = mat(c, r, SQ_BF16, 1, D, "%s.mlp.shared_expert_gate.weight", p);
}

// 一層的 routed expert 目錄
static void experts(sm_moe *E, const sm_strata *s, int layer, const st_file *s4, uint32_t sxd) {
    E->slab = &s4->tensors[0];
    E->sxd = sxd;
    for (int e = 0; e < SM_EXPERTS; e++) {
        const sm_strata_expert *d = &s->dir[layer * SM_EXPERTS + e];
        E->ex[e] = (sm_expert){d->body_offset, d->body_bytes, d->dn_offset, d->gu_code, d->dn_code, d->cluster_id, d->flags};
    }
}

// manifest config 與常數核對
static void check_cfg(ctx *c, const sm_strata *s) {
    const char *fmtv = js_str(s->man, "format");
    if (!fmtv || strncmp(fmtv, "strata_v1", 9)) { fail(c, "%s：manifest format 是 %s（要 strata_v1.x）", s->path, fmtv ? fmtv : "?"); return; }
    const js *tc = js_get(js_get(s->man, "config"), "text_config");
    if (!tc) { fail(c, "%s：manifest 沒有 config.text_config", s->path); return; }
    static const struct { const char *k; int v; } want[] = {
        {"hidden_size", SM_HIDDEN}, {"num_hidden_layers", SM_LAYERS}, {"hc_count", SM_HC}, {"hc_lowrank", SM_HC_LOWRANK},
        {"vocab_size", SM_VOCAB}, {"num_experts", SM_EXPERTS}, {"num_experts_per_tok", SM_TOPK}, {"moe_intermediate_size", SM_MOE_INTER},
        {"shared_expert_intermediate_size", SM_SHARED_INTER}, {"linear_num_key_heads", SM_LIN_KH}, {"linear_num_value_heads", SM_LIN_VH},
        {"linear_key_head_dim", SM_LIN_DK}, {"linear_value_head_dim", SM_LIN_DV}, {"linear_conv_kernel_dim", SM_LIN_CONV},
        {"num_attention_heads", SM_ATT_QH}, {"num_key_value_heads", SM_ATT_KVH}, {"head_dim", SM_ATT_HD}, {"indexer_n_heads", SM_IDX_H},
        {"indexer_head_dim", SM_IDX_D}, {"indexer_compress_ratio", SM_IDX_CR}, {"indexer_budget", SM_IDX_BUDGET},
        {"full_attention_interval", 4}, {"ple_embed_dim", SM_HIDDEN}, {"ple_conv_kernel_size", SM_PLE_CONV}, {"ngram_size", 3},
        {"heads_per_ngram", 8},
    };
    for (size_t i = 0; i < sizeof want / sizeof *want; i++) {
        const double v = js_num(tc, want[i].k, -1);
        if (v != want[i].v) { fail(c, "manifest config.text_config.%s = %g，qwenark 是 %d", want[i].k, v, want[i].v); return; }
    }
    if (js_num(tc, "partial_rotary_factor", 0) * SM_ATT_HD != SM_ROPE_DIM) { fail(c, "manifest 的 partial_rotary_factor 與 RoPE 維度 %d 不符", SM_ROPE_DIM); return; }
    if (js_num(s->man, "fwht_block", 0) != SQ_FWHT) { fail(c, "manifest fwht_block = %g（要 128）", js_num(s->man, "fwht_block", 0)); return; }
    const js *lt = js_get(tc, "layer_types");
    int l = 0;
    for (const js *e = lt && lt->t == JS_ARR ? lt->kid : NULL; e; e = e->next, l++)
        if (l >= SM_LAYERS || !e->s || strcmp(e->s, l % 4 == 3 ? "full_attention" : "linear_attention")) { fail(c, "manifest layer_types 第 %d 層不符", l); return; }
    if (l != SM_LAYERS) { fail(c, "manifest layer_types 有 %d 層", l); return; }
    const js *pl = js_get(tc, "ple_layer_ids");
    if (!pl || pl->n != 1 || !pl->kid || pl->kid->num != SM_PLE_LAYER + 1) { fail(c, "manifest ple_layer_ids 不是 [%d]", SM_PLE_LAYER + 1); return; }
    c->m->eos_id = (int)js_num(tc, "eos_token_id", -1);
    c->m->bos_id = (int)js_num(tc, "bos_token_id", -1);
    if (c->m->eos_id < 0) fail(c, "manifest 沒有 eos_token_id");
}

// 模型目錄裡後綴是 suf 的唯一檔案（沒有回傳 NULL；不只一個時 fail）
static char *pick(ctx *c, const char *dir, const char *suf) {
    DIR *d = opendir(dir);
    if (!d) { fail(c, "開不了模型目錄 %s", dir); return NULL; }
    char *r = NULL;
    const size_t ls = strlen(suf);
    for (struct dirent *de; (de = readdir(d));) {
        const size_t l = strlen(de->d_name);
        if (de->d_name[0] == '.' || l < ls || strcmp(de->d_name + l - ls, suf)) continue;
        if (r) { fail(c, "%s 裡有不只一個 *%s", dir, suf); break; }
        char p[4096];
        snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        r = strdup(p);
    }
    closedir(d);
    return r;
}

void sm_model_close_gguf(sm_model *m); // qwenark: model_gguf.c

sm_model *sm_model_open(const char *dir, char *err, size_t errlen) {
    if (sm_model_gguf_probe(dir)) { // qwenark: GGUF 目錄（model_gguf.c；同時有 *Ultra.strata 時在那裡報錯）
        return sm_model_open_gguf(dir, err, errlen);
    }
    sm_model *m = calloc(1, sizeof *m);
    m->st = calloc(1, sizeof *m->st);
    m->st->dir = strdup(dir);
    ctx c = {m, err, errlen, true, NULL, 0, NULL, 0};
    const int D = SM_HIDDEN;
    char *ple_path = NULL, *vis_path = NULL;
    st_file *u1 = NULL, *u4 = NULL, *t1 = NULL, *t4 = NULL;

    m->ultra_path = pick(&c, dir, "Ultra.strata");
    m->mtp_path = pick(&c, dir, "MTP.strata");
    ple_path = pick(&c, dir, "PLE-Q8_0.gguf");
    vis_path = pick(&c, dir, "Vision.strata"); // qwenark: 可選的 vision encoder
    if (c.ok && !m->ultra_path) fail(&c, "%s 裡沒有 *Ultra.strata", dir);
    if (c.ok && !ple_path) fail(&c, "%s 裡沒有 *PLE-Q8_0.gguf", dir);
    if (!c.ok) goto out;
    if (!(m->ultra = sm_strata_open(m->ultra_path, err, errlen))) { c.ok = false; goto out; }
    check_cfg(&c, m->ultra);
    if (!c.ok) goto out;
    uint32_t sxd = 0;
    if (!sm_strata_load_dir(m->ultra, SM_LAYERS * SM_EXPERTS, 2 * SM_MOE_INTER, D, D, SM_MOE_INTER, &sxd, err, errlen) ||
        !strata_regions(m->st, m->ultra, &u1, &u4, err, errlen)) { c.ok = false; goto out; }
    if (!u4) { fail(&c, "%s 沒有 S4（expert slab）", m->ultra_path); goto out; }
    if (sxd != 2 * SM_MOE_INTER) { fail(&c, "%s 的 expert slab 沒有 S_xd 前綴", m->ultra_path); goto out; }
    { // 前處理用的記憶體區域
        void *map = mmap(NULL, MEM_CAP, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
        if (map == MAP_FAILED) { fail(&c, "配置前處理記憶體失敗"); goto out; }
        c.mem = calloc(1, sizeof *c.mem);
        c.mem->path = strdup("(Strata 前處理)");
        c.mem->fd = -1;
        c.mem->map = map;
        c.mem->size = MEM_CAP;
        c.mem->tensors = calloc(MEM_MAXT, sizeof(st_tensor));
        c.fx = calloc(MEM_MAXT, sizeof *c.fx);
        add_region(m->st, c.mem);
    }

    m->embed = mat(&c, u1, SQ_S8_K, SM_VOCAB, D, PFX "embed_tokens.weight");
    m->lm_head = mat(&c, u1, SQ_S8_K, SM_VOCAB, D, "lm_head.weight");
    m->e8p = find(&c, u1, "sq.e8p_tables");
    check(&c, m->e8p, SQ_U8, 2, (const int64_t[]){256, 8});
    for (int i = 0; i < SM_LAYERS && c.ok; i++) {
        sm_layer *L = &m->layers[i];
        char p[96], hb[128];
        snprintf(p, sizeof p, PFX "layers.%d", i);
        L->full_attn = (i % 4) == 3;
        snprintf(hb, sizeof hb, "%s.attn_hyper_connection", p);
        hyper(&c, u1, &L->attn_hc, true, SQ_S8_K, hb);
        snprintf(hb, sizeof hb, "%s.mlp_hyper_connection", p);
        hyper(&c, u1, &L->mlp_hc, true, SQ_S8_K, hb);
        if (L->full_attn) attn(&c, u1, &L->att, SQ_S8_K, p);
        else {
            sm_deltanet *N = &L->lin;
            const int vd = SM_LIN_VH * SM_LIN_DV;
            N->qkv = mat(&c, u1, SQ_S8_K, SM_LIN_QKV, D, "%s.linear_attn.in_proj_qkv.weight", p);
            N->z = mat(&c, u1, SQ_S8_K, vd, D, "%s.linear_attn.in_proj_z.weight", p);
            N->a = mat(&c, u1, SQ_BF16, SM_LIN_VH, D, "%s.linear_attn.in_proj_a.weight", p);
            N->b = mat(&c, u1, SQ_BF16, SM_LIN_VH, D, "%s.linear_attn.in_proj_b.weight", p);
            N->out = mat(&c, u1, SQ_S8_K, D, vd, "%s.linear_attn.out_proj.weight", p);
            N->conv1d = vec(&c, u1, (int64_t)SM_LIN_QKV * SM_LIN_CONV, "%s.linear_attn.conv1d.weight", p);
            N->dt_bias = vec(&c, u1, SM_LIN_VH, "%s.linear_attn.dt_bias", p);
            N->norm = vec(&c, u1, SM_LIN_DV, "%s.linear_attn.norm.weight", p);
            const sm_t al = vec(&c, u1, SM_LIN_VH, "%s.linear_attn.A_log", p);
            char nn[160];
            snprintf(nn, sizeof nn, "%s.linear_attn.A_neg", p);
            float *o = al ? mem_new(&c, &N->A_neg, nn, SM_LIN_VH) : NULL;
            for (int h = 0; o && h < SM_LIN_VH; h++) {
                float a;
                memcpy(&a, (const char *)al->data + h * 4, 4);
                o[h] = -expf(a);
            }
        }
        mlp(&c, u1, &L->moe, SQ_S8_K, p);
        experts(&L->moe, m->ultra, i, u4, sxd);
        L->has_ple = i == SM_PLE_LAYER;
        if (L->has_ple) {
            sm_ple *P = &L->ple;
            P->key = mat(&c, u1, SQ_S8_K, SM_HCD, D, "%s.ple.key_proj.weight", p);
            P->value = mat(&c, u1, SQ_S8_K, D, SM_PLE_HEADS * SM_PLE_DIM, "%s.ple.value_proj.weight", p);
            norm1p(&c, &P->norm_key, u1, SM_HCD, "%s.ple.norm_key.weight", p);
            norm1p(&c, &P->norm_query, u1, SM_HCD, "%s.ple.norm_query.weight", p);
            norm1p(&c, &P->norm_conv, u1, SM_HCD, "%s.ple.norm_conv.weight", p);
            P->conv1d = vec(&c, u1, (int64_t)SM_HCD * SM_PLE_CONV, "%s.ple.conv1d.weight", p);
        }
    }
    hyper(&c, u1, &m->mixer, false, SQ_S8_K, PFX "hyper_connection_mixer");
    if (!c.ok) goto out;

    // PLE 表
    if (!sm_gguf_ple_open(ple_path, &m->ple_tab, err, errlen)) { c.ok = false; goto out; }
    if (m->ple_tab.dim != SM_PLE_DIM || m->ple_tab.type != 8) { fail(&c, "PLE 表不是 Q8_0 × %d（%s × %d）", SM_PLE_DIM, sm_ggml_name(m->ple_tab.type), m->ple_tab.dim); goto out; }

    // MTP（可選）：矩陣全 BF16；routed expert 用 Ultra 的 e8p 表
    if (m->mtp_path) {
        if (!(m->mtp_file = sm_strata_open(m->mtp_path, err, errlen))) { c.ok = false; goto out; }
        const sm_strata *s = m->mtp_file;
        if (js_num(s->man, "num_experts", 0) != SM_EXPERTS || js_num(s->man, "top_k", 0) != SM_TOPK || js_num(s->man, "fwht_block", 0) != SQ_FWHT) {
            fail(&c, "%s 的 manifest（num_experts / top_k / fwht_block）不符", m->mtp_path);
            goto out;
        }
        uint32_t msxd = 0;
        if (!sm_strata_load_dir(m->mtp_file, SM_EXPERTS, 2 * SM_MOE_INTER, D, D, SM_MOE_INTER, &msxd, err, errlen) ||
            !strata_regions(m->st, s, &t1, &t4, err, errlen)) { c.ok = false; goto out; }
        if (!t4) { fail(&c, "%s 沒有 S4（expert slab）", m->mtp_path); goto out; }
        const char *p = "mtp.layers.0";
        sm_layer *L = &m->mtp;
        L->full_attn = true;
        char hb[128];
        snprintf(hb, sizeof hb, "%s.attn_hyper_connection", p);
        hyper(&c, t1, &L->attn_hc, true, SQ_BF16, hb);
        snprintf(hb, sizeof hb, "%s.mlp_hyper_connection", p);
        hyper(&c, t1, &L->mlp_hc, true, SQ_BF16, hb);
        attn(&c, t1, &L->att, SQ_BF16, p);
        mlp(&c, t1, &L->moe, SQ_BF16, p);
        experts(&L->moe, s, 0, t4, msxd);
        m->mtp_fc_emb = mat(&c, t1, SQ_BF16, D, D, "mtp.fc_embedding.weight");
        m->mtp_fc_hidden = mat(&c, t1, SQ_BF16, D, D, "mtp.fc_hidden.weight");
        norm1p(&c, &m->mtp_norm_emb, t1, D, "mtp.pre_fc_norm_embedding.weight");
        norm1p(&c, &m->mtp_norm_hidden, t1, SM_HCD, "mtp.pre_fc_norm_hidden.weight");
        hyper(&c, t1, &m->mtp_mixer, false, SQ_BF16, "mtp.hyper_connection_mixer");
        m->has_mtp = c.ok;
    }

    if (c.ok && vis_path && !(m->vis = sm_vis_open_strata(vis_path, err, errlen))) c.ok = false; // qwenark: vision（只驗證，不載入）

    if (c.ok) { // 記憶體區域：依名稱排序（st_find 用 bsearch），再把指標填回各欄位；多出來的部分還回去
        qsort(c.mem->tensors, (size_t)c.mem->ntensors, sizeof(st_tensor), cmp_tname);
        for (int i = 0; i < c.nfx; i++) {
            *c.fx[i].slot = st_find(c.mem, c.fx[i].name);
            if (!*c.fx[i].slot) fail(&c, "前處理 tensor %s 不見了", c.fx[i].name);
        }
        const size_t keep = (c.mem_used + 16383) / 16384 * 16384;
        if (keep < c.mem->size) {
            munmap((char *)c.mem->map + keep, c.mem->size - keep);
            c.mem->size = keep;
        }
        mprotect(c.mem->map, c.mem->size, PROT_READ);
    }
out:
    free(ple_path);
    free(vis_path);
    free(c.fx);
    if (!c.ok) {
        sm_model_close(m);
        return NULL;
    }
    return m;
}

void sm_model_close(sm_model *m) {
    if (!m) return;
    if (m->src == SM_SRC_GGUF) { sm_model_close_gguf(m); return; } // qwenark
    st_model_close(m->st);
    sm_strata_close(m->ultra);
    sm_strata_close(m->mtp_file);
    sm_gguf_ple_close(&m->ple_tab);
    sm_vis_close(m->vis); // qwenark
    free(m->ultra_path);
    free(m->mtp_path);
    free(m);
}
