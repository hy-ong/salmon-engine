// qwenark: Strata 模型目錄的檢查與載入量測
//   1. 每個 .strata 的 manifest 摘要、section 表、trunk tensor 依格式的統計（-t 逐個列出）
//   2. model.c 的對應：用到幾個 tensor、哪些 trunk tensor 沒對應到；expert 目錄（筆數、格式組合、S4 範圍）；PLE 表資訊
//   3. 抽查：前處理過的 norm / A_neg 與原值、幾個 S8_K / BF16 / expert 權重的解碼值（給 python 的 qwen4_strata_reader 對照）
//   4. --load：把權重載進 GPU（wload.c：O_DIRECT → pinned → cudaMalloc），量時間與記憶體，--verify N 抽查內容
// 用法：build/strataload [-t] [--no-check] [--load] [--verify N] [--keep 秒] 模型目錄
//   qwenark: 目錄有 vision encoder（*Vision.strata / mmproj）時最後多一段「vision」：白名單結果、裝置映像與擺放計畫；
//   --vis-load：載進 GPU（vis_load.c）並量時間，全量比對裝置內容與 CPU 照計畫組出的映像；--vis-dump 檔：把裝置映像寫出（兩種目錄比 sha256）
//   qwenark: GGUF 模型目錄（OpenUncensored 的 Q8_0 等）走 gguf_main；另有 --views / --plan / --mem 檔案（傾印給 tests/gguf/gguf_vs_ultra.py）
//   載入前先看 /proc/meminfo：MemAvailable 不夠「權重 + QW_GPU_HEADROOM_GB」就不載（GB10 的 OOM 可能讓整台當掉）
#include "../src/gguf.h"
#include "../src/gpu.h"
#include "../src/model.h"
#include "../src/plat.h"
#include "../src/vis_load.h"
#include "../src/wload.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <fcntl.h>
#include <unistd.h>

static void meminfo(const char *when) {
    plat_mem m;
    plat_meminfo(&m);
    size_t gf = 0, gt = 0;
    qw_gpu_mem_info(&gf, &gt);
    printf("[mem] %-10s MemTotal %.1f GB、MemAvailable %.1f GB、MemFree %.1f GB、Cached %.1f GB；cudaMemGetInfo free %.1f / %.1f GB\n", when, m.total / 1e9,
           m.avail / 1e9, m.free / 1e9, m.cached / 1e9, gf / 1e9, gt / 1e9);
}

// ---------------------------------------------------------------- manifest 摘要
static void summary(const qw_strata *s, bool list) {
    printf("## %s\n", s->path);
    printf("檔案 %.2f GB；flags 0x%x、profile %u、%s 版面、tile_layout %u\n", s->fsize / 1e9, s->flags, s->profile, s->page16k ? "16 KiB" : "4 KiB", s->tile_layout);
    static const char *const sn[6] = {"manifest", "trunk", "預取提示", "expert 目錄", "expert slab", "selfcheck"};
    for (int i = 0; i < 6; i++)
        printf("  S%d %-10s off %14llu  len %14llu  flags 0x%x\n", i, sn[i], (unsigned long long)s->sec[i].off, (unsigned long long)s->sec[i].len, s->sec[i].flags);
    const char *keys[] = {"format", "model_name", "tier", "optimization_version", "source_model", "geometry", "shard_role", "tag", "expert_ordering"};
    for (size_t i = 0; i < sizeof keys / sizeof *keys; i++)
        if (js_str(s->man, keys[i])) printf("  %-22s %s\n", keys[i], js_str(s->man, keys[i]));
    printf("  manifest JSON %zu 位元組（zstd %llu）；fwht_block %g\n", s->manifest_len, (unsigned long long)s->sec[0].len, js_num(s->man, "fwht_block", 0));
    uint64_t by[64] = {0}, cnt[64] = {0}, tot = 0;
    for (int i = 0; i < s->nt; i++) {
        const qw_strata_tensor *t = &s->t[i];
        by[t->fmt] += t->bytes;
        cnt[t->fmt]++;
        tot += t->bytes;
        if (list) {
            printf("  T %-80s %-6s [", t->name, qw_sq_name(t->fmt));
            for (int d = 0; d < t->ndim; d++) printf("%s%lld", d ? ", " : "", (long long)t->shape[d]);
            printf("] %llu B @%llu\n", (unsigned long long)t->bytes, (unsigned long long)t->off);
        }
    }
    printf("  trunk tensor %d 個，依格式：", s->nt);
    for (int f = 0; f < 64; f++)
        if (cnt[f]) printf(" %s×%llu（%.3f GB）", qw_sq_name(f), (unsigned long long)cnt[f], by[f] / 1e9);
    printf("；合計 %.3f GB\n", tot / 1e9);
}

// ---------------------------------------------------------------- 對應覆蓋：model 的每個欄位指到哪個 trunk tensor
typedef struct {
    const qw_model *m;
    bool *used[16];
} cover;

static void mark(cover *cv, const st_tensor *t) {
    if (!t) return;
    const st_model *st = cv->m->st;
    for (int i = 0; i < st->nfiles; i++) {
        const st_file *f = st->files[i];
        if (t < f->tensors || t >= f->tensors + f->ntensors) continue;
        if (f->src_path) { cv->used[i][t - f->tensors] = true; return; }
        // 前處理過的：找回原本的 tensor（"…#1+w"、"….A_neg" ← "….A_log"）
        char nm[320];
        snprintf(nm, sizeof nm, "%s", t->name);
        char *h = strstr(nm, "#1+w");
        if (h) *h = 0;
        h = strstr(nm, ".A_neg");
        if (h) strcpy(h, ".A_log");
        for (int j = 0; j < st->nfiles; j++) {
            const st_tensor *o = st->files[j]->src_path ? st_find(st->files[j], nm) : NULL;
            if (o) { cv->used[j][o - st->files[j]->tensors] = true; return; }
        }
        printf("  ！前處理 tensor %s 找不到原本的 %s\n", t->name, nm);
        return;
    }
    printf("  ！%s 不在任何區域\n", t->name);
}
static void mark_hc(cover *cv, const qw_hyper *h) { mark(cv, h->norm); mark(cv, h->down.t); mark(cv, h->up.t); mark(cv, h->inject.t); }
static void mark_layer(cover *cv, const qw_layer *L) {
    mark_hc(cv, &L->attn_hc);
    mark_hc(cv, &L->mlp_hc);
    if (L->full_attn) {
        const qw_attn *A = &L->att;
        mark(cv, A->q.t); mark(cv, A->k.t); mark(cv, A->v.t); mark(cv, A->o.t); mark(cv, A->idx_q.t); mark(cv, A->idx_k.t);
        mark(cv, A->q_norm); mark(cv, A->k_norm); mark(cv, A->idx_q_norm); mark(cv, A->idx_k_norm);
    } else {
        const qw_deltanet *N = &L->lin;
        mark(cv, N->qkv.t); mark(cv, N->z.t); mark(cv, N->a.t); mark(cv, N->b.t); mark(cv, N->out.t);
        mark(cv, N->conv1d); mark(cv, N->A_neg); mark(cv, N->dt_bias); mark(cv, N->norm);
    }
    const qw_moe *E = &L->moe;
    mark(cv, E->router.t); mark(cv, E->sh_gate.t); mark(cv, E->sh_up.t); mark(cv, E->sh_down.t); mark(cv, E->sh_gate_w.t); mark(cv, E->slab);
    if (L->has_ple) {
        const qw_ple *P = &L->ple;
        mark(cv, P->key.t); mark(cv, P->value.t); mark(cv, P->norm_key); mark(cv, P->norm_query); mark(cv, P->norm_conv); mark(cv, P->conv1d);
    }
}

static int coverage(const qw_model *m) {
    cover cv = {m, {0}};
    const st_model *st = m->st;
    for (int i = 0; i < st->nfiles && i < 16; i++) cv.used[i] = calloc((size_t)st->files[i]->ntensors + 1, 1);
    mark(&cv, m->embed.t); mark(&cv, m->lm_head.t); mark(&cv, m->e8p);
    mark_hc(&cv, &m->mixer);
    for (int l = 0; l < QW_LAYERS; l++) mark_layer(&cv, &m->layers[l]);
    if (m->has_mtp) {
        mark_layer(&cv, &m->mtp);
        mark(&cv, m->mtp_fc_emb.t); mark(&cv, m->mtp_fc_hidden.t); mark(&cv, m->mtp_norm_emb); mark(&cv, m->mtp_norm_hidden);
        mark_hc(&cv, &m->mtp_mixer);
    }
    int unused = 0;
    for (int i = 0; i < st->nfiles && i < 16; i++) {
        const st_file *f = st->files[i];
        int u = 0;
        for (int k = 0; k < f->ntensors; k++) u += cv.used[i][k];
        printf("  區域 %d：%-90s %8.3f GB，%3d 個 tensor，對應到 %d 個%s\n", i, f->path, f->size / 1e9, f->ntensors, u, f->src_path ? "" : "（記憶體：前處理）");
        if (!f->src_path) continue;
        for (int k = 0; k < f->ntensors; k++)
            if (!cv.used[i][k]) { // sq.*（expert 排序的統計、rank_map）forward 用不到，不算錯
                printf("    沒對應：%s\n", f->tensors[k].name);
                unused += strncmp(f->tensors[k].name, "sq.", 3) != 0;
            }
    }
    for (int i = 0; i < st->nfiles && i < 16; i++) free(cv.used[i]);
    return unused;
}

// ---------------------------------------------------------------- 解碼（抽查用）
static float h2f(const uint8_t *p) {
    _Float16 x;
    memcpy(&x, p, 2);
    return (float)x;
}
// superblock b（格式 code）的第 i 個權重（0–255）；依 Strata 的 q4_codec.hpp / qwen4_strata_reader.py
static float sk_w(const uint8_t *b, int code, int i, const uint8_t *e8p) {
    const float eff = h2f(b) * (b[2 + (i >> 6)] / 255.0f);
    const uint8_t *pl = b + 6;
    int q;
    float half;
    const int nib = (i & 1) ? pl[i >> 1] >> 4 : pl[i >> 1] & 15;
    switch (code) {
    case SQ_S8_K: return (float)(int8_t)pl[i] * eff;
    case SQ_S2_K: q = (pl[i >> 2] >> (2 * (i & 3))) & 3; half = 1.5f; break;
    case SQ_S3_K: q = ((pl[i >> 2] >> (2 * (i & 3))) & 3) | (((pl[64 + (i >> 3)] >> (i & 7)) & 1) << 2); half = 3.5f; break;
    case SQ_S4_K: q = nib; half = 7.5f; break;
    case SQ_S5_K: q = nib | (((pl[128 + (i >> 3)] >> (i & 7)) & 1) << 4); half = 15.5f; break;
    case SQ_S6_K: q = nib | (((pl[128 + (i >> 2)] >> (2 * (i & 3))) & 3) << 4); half = 31.5f; break;
    case SQ_S2_E8P: {
        const int l = i >> 3, j = i & 7;
        const float mag = e8p[pl[2 * l] * 8 + j];
        return ((pl[2 * l + 1] >> j) & 1 ? -mag : mag) * eff;
    }
    default: return 0.0f / 0.0f;
    }
    return ((float)q - half) * eff;
}
static float bf2f(const uint8_t *p) {
    uint32_t u = (uint32_t)(p[0] | p[1] << 8) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
// 矩陣第 r 列的前 n 個權重
static void mat_row(const char *tag, const qw_mat *a, int r, int n, const uint8_t *e8p) {
    const uint8_t *row = (const uint8_t *)a->t->data + a->off + (uint64_t)r * a->row_bytes;
    printf("  %-44s %s[%d] 列 %d：", tag, qw_sq_name(a->fmt), a->out, r);
    for (int i = 0; i < n; i++) printf(" %.6g", a->fmt == SQ_BF16 ? bf2f(row + 2 * i) : sk_w(row, a->fmt, i, e8p));
    printf("\n");
}
static void vec_show(const char *tag, qw_t t, int n) {
    double s = 0;
    const int64_t ne = (int64_t)(t->nbytes / 4);
    for (int64_t i = 0; i < ne; i++) s += ((const float *)t->data)[i];
    printf("  %-44s [%lld] 平均 %.6f：", tag, (long long)ne, s / (double)ne);
    for (int i = 0; i < n; i++) printf(" %.6g", ((const float *)t->data)[i]);
    printf("\n");
}
static void expert_show(const char *tag, const qw_moe *E, int e, const uint8_t *e8p) {
    const qw_expert *x = &E->ex[e];
    const uint8_t *s = (const uint8_t *)E->slab->data + x->off;
    printf("  %-44s off %llu、%u B、gu %s、dn %s、dn_off %u\n", tag, (unsigned long long)x->off, x->bytes, qw_sq_name(x->gu), qw_sq_name(x->dn), x->dn_off);
    if (E->sxd) printf("    S_xd[0..3]：%.6g %.6g %.6g %.6g\n", h2f(s), h2f(s + 2), h2f(s + 4), h2f(s + 6));
    printf("    W_gu 列 0：");
    for (int i = 0; i < 4; i++) printf(" %.6g", sk_w(s + E->sxd, x->gu, i, e8p));
    printf("\n    W_dn 列 0：");
    for (int i = 0; i < 4; i++) printf(" %.6g", sk_w(s + x->dn_off, x->dn, i, e8p));
    printf("\n");
}

static void spot(const qw_model *m) {
    const uint8_t *e8p = m->e8p->data;
    printf("\n## 抽查（前 4 個值；norm 是前處理後的值）\n");
    const qw_layer *L0 = &m->layers[0], *L3 = &m->layers[3];
    vec_show("L0 attn_hc.norm（1+w）", L0->attn_hc.norm, 4);
    vec_show("mixer.norm（1+w）", m->mixer.norm, 4);
    vec_show("L0 linear_attn.norm（原值）", L0->lin.norm, 4);
    vec_show("L0 linear_attn.A_neg（−exp(A_log)）", L0->lin.A_neg, 4);
    vec_show("L0 linear_attn.dt_bias（原值）", L0->lin.dt_bias, 4);
    vec_show("L3 q_norm（1+w）", L3->att.q_norm, 4);
    vec_show("L3 k_norm（1+w）", L3->att.k_norm, 4);
    vec_show("L3 indexer q_layernorm（1+w）", L3->att.idx_q_norm, 4);
    vec_show("L3 indexer k_layernorm（1+w）", L3->att.idx_k_norm, 4);
    vec_show("L1 ple.norm_key（1+w）", m->layers[1].ple.norm_key, 4);
    vec_show("L1 ple.norm_query（1+w）", m->layers[1].ple.norm_query, 4);
    vec_show("L1 ple.norm_conv（1+w）", m->layers[1].ple.norm_conv, 4);
    mat_row("embed_tokens", &m->embed, 1000, 4, e8p);
    mat_row("lm_head", &m->lm_head, 0, 4, e8p);
    mat_row("L0 in_proj_qkv（v 起點）", &L0->lin.qkv, 4096, 4, e8p);
    mat_row("L0 in_proj_a", &L0->lin.a, 0, 4, e8p);
    mat_row("L0 mlp.gate（router）", &L0->moe.router, 0, 4, e8p);
    mat_row("L3 idx_q", &L3->att.idx_q, 0, 4, e8p);
    mat_row("L3 idx_k（index_qk_proj 列 512）", &L3->att.idx_k, 0, 4, e8p);
    mat_row("L0 attn_hc.inject", &L0->attn_hc.inject, 3, 4, e8p);
    expert_show("L0 expert 0", &L0->moe, 0, e8p);
    expert_show("L39 expert 255", &m->layers[39].moe, 255, e8p);
    if (m->has_mtp) {
        vec_show("MTP pre_fc_norm_hidden（1+w）", m->mtp_norm_hidden, 4);
        vec_show("MTP indexer q_layernorm（BF16 → 1+w）", m->mtp.att.idx_q_norm, 4);
        mat_row("MTP fc_embedding", &m->mtp_fc_emb, 0, 4, e8p);
        mat_row("MTP idx_k", &m->mtp.att.idx_k, 0, 4, e8p);
        expert_show("MTP expert 0", &m->mtp.moe, 0, e8p);
    }
}

static void experts_info(const char *tag, const qw_model *m, const qw_layer *Ls, int nl, uint64_t s4len) {
    int pair[9][9] = {{0}};
    uint64_t bytes = 0, maxend = 0;
    int bad = 0;
    for (int l = 0; l < nl; l++)
        for (int e = 0; e < QW_EXPERTS; e++) {
            const qw_expert *x = &Ls[l].moe.ex[e];
            pair[x->gu][x->dn]++;
            bytes += x->bytes;
            if (x->off + x->bytes > maxend) maxend = x->off + x->bytes;
            bad += x->off % 16384 || x->off + x->bytes > s4len || x->dn_off >= x->bytes;
        }
    printf("  %s：%d 筆（%d 層 × %d），slab 合計 %.3f GB、最大結尾 %llu / S4 %llu，超出或不對齊 %d 筆；S_xd 前綴 %u B\n", tag, nl * QW_EXPERTS, nl, QW_EXPERTS,
           bytes / 1e9, (unsigned long long)maxend, (unsigned long long)s4len, bad, Ls[0].moe.sxd);
    printf("    格式組合（gu, dn）：");
    for (int g = 1; g <= 8; g++)
        for (int d = 1; d <= 8; d++)
            if (pair[g][d]) printf(" (%s, %s) %d", qw_sq_name(g), qw_sq_name(d), pair[g][d]);
    printf("\n");
    if (nl > 1) {
        uint64_t l0 = 0;
        for (int e = 0; e < QW_EXPERTS; e++) l0 += Ls[0].moe.ex[e].bytes;
        printf("    第 0 層 slab 合計 %llu B\n", (unsigned long long)l0);
    }
    (void)m;
}

// ---------------------------------------------------------------- qwenark: GGUF 模式
// 1. 檔案摘要（版本、metadata 數、tensor 依 ggml type）；2. 視圖與擺放計畫的統計、PLE 表；3. 抽查（照計畫從檔案讀回）；
// 4. --load：qw_wload_plan 載入（時間、記憶體）、--verify N：計畫的每一段抽查 + 排列類（V head 排回、beta / alpha、ssm_out 欄、conv1d、
//    ssm_a / dt_bias、eh_proj 切半）由 CPU 依公式重算、router 窄化逐值核對、每層 N 個 expert 的 slab 全量比對；
// --views / --plan / --mem：傾印視圖、計畫、記憶體區域（tests/gguf/gguf_vs_ultra.py 用）
static int gsl_tv(int j) { return (j & 1) * (QW_LIN_VH / 2) + (j >> 1); } // grouped 的 V head j 在 tiled 的位置（與 model_gguf.c 各自寫）

static void gsl_file(const qw_gguf *g) {
    uint64_t by[64] = {0}, cnt[64] = {0}, tot = 0;
    for (int i = 0; i < g->nt; i++) {
        const qw_gtensor *t = &g->t[i];
        if (t->type < 64) { by[t->type] += t->bytes; cnt[t->type]++; }
        tot += t->bytes;
    }
    printf("## %s\n檔案 %llu B；GGUF v%u、%d 個 metadata、%d 個 tensor、alignment %u、資料區 %llu；architecture %s、name %s\n  tensor 依格式：", g->path,
           (unsigned long long)g->fsize, g->version, g->nkv, g->nt, g->align, (unsigned long long)g->data0, qw_gguf_str(g, "general.architecture"),
           qw_gguf_str(g, "general.name") ? qw_gguf_str(g, "general.name") : "?");
    for (int t = 0; t < 64; t++)
        if (cnt[t]) printf(" %s×%llu（%.3f GB）", qw_ggml_name(t), (unsigned long long)cnt[t], by[t] / 1e9);
    printf("；合計 %.3f GB\n", tot / 1e9);
}

static const char *gsl_fmt(int f) { return f == SQ_Q8_0 ? "Q8_0" : qw_sq_name(f); }

// ---- 視圖傾印：V 名稱 區域（0 = 裝置映像、1 = 記憶體）位移 fmt out in row_bytes；X 層 expert slab_off bytes dn_off
typedef struct {
    FILE *f;
    const qw_model *m;
} gsl_vw;
static void gsl_t(gsl_vw *v, const char *name, const st_tensor *t, uint64_t off, int fmt, int out, int in, size_t rb) {
    if (!t) { fprintf(v->f, "V %s - 0 0 0 0 0\n", name); return; }
    const int reg = (const char *)t->data >= (const char *)v->m->mem->map && (const char *)t->data < (const char *)v->m->mem->map + v->m->mem->size;
    const st_file *rf = reg ? v->m->mem : v->m->plan->region;
    fprintf(v->f, "V %s %d %llu %s %d %d %zu\n", name, reg, (unsigned long long)((const char *)t->data - (const char *)rf->map + off), gsl_fmt(fmt), out, in, rb);
}
static void gsl_m(gsl_vw *v, const char *name, const qw_mat *a) { gsl_t(v, name, a->t, a->off, a->fmt, a->out, a->in, a->row_bytes); }
static void gsl_v(gsl_vw *v, const char *name, qw_t t) { gsl_t(v, name, t, 0, SQ_F32, 1, t ? (int)(t->nbytes / 4) : 0, t ? t->nbytes : 0); }
static void gsl_hc(gsl_vw *v, const char *p, const qw_hyper *h) {
    char n[256];
    snprintf(n, sizeof n, "%s.hc_norm.weight", p), gsl_v(v, n, h->norm);
    snprintf(n, sizeof n, "%s.input_mix_weight_down.weight", p), gsl_m(v, n, &h->down);
    snprintf(n, sizeof n, "%s.input_mix_weight_up.weight", p), gsl_m(v, n, &h->up);
    if (h->inject.t) snprintf(n, sizeof n, "%s.block_inject_weight.weight", p), gsl_m(v, n, &h->inject);
}
// 欄位名稱用 Ultra 的 tensor 名稱（norm 的值是 1 + w、A_neg = −exp(A_log)），python 端據此對照
static void gsl_layer(gsl_vw *v, const char *p, const qw_layer *L, int li) {
    char n[256], h[200];
    snprintf(h, sizeof h, "%s.attn_hyper_connection", p), gsl_hc(v, h, &L->attn_hc);
    snprintf(h, sizeof h, "%s.mlp_hyper_connection", p), gsl_hc(v, h, &L->mlp_hc);
    if (L->full_attn) {
        const qw_attn *A = &L->att;
        snprintf(n, sizeof n, "%s.self_attn.q_proj.weight", p), gsl_m(v, n, &A->q);
        snprintf(n, sizeof n, "%s.self_attn.k_proj.weight", p), gsl_m(v, n, &A->k);
        snprintf(n, sizeof n, "%s.self_attn.v_proj.weight", p), gsl_m(v, n, &A->v);
        snprintf(n, sizeof n, "%s.self_attn.o_proj.weight", p), gsl_m(v, n, &A->o);
        snprintf(n, sizeof n, "%s.self_attn.indexer.index_qk_proj.weight#q", p), gsl_m(v, n, &A->idx_q);
        snprintf(n, sizeof n, "%s.self_attn.indexer.index_qk_proj.weight#k", p), gsl_m(v, n, &A->idx_k);
        snprintf(n, sizeof n, "%s.self_attn.q_norm.weight", p), gsl_v(v, n, A->q_norm);
        snprintf(n, sizeof n, "%s.self_attn.k_norm.weight", p), gsl_v(v, n, A->k_norm);
        snprintf(n, sizeof n, "%s.self_attn.indexer.q_layernorm.weight", p), gsl_v(v, n, A->idx_q_norm);
        snprintf(n, sizeof n, "%s.self_attn.indexer.k_layernorm.weight", p), gsl_v(v, n, A->idx_k_norm);
    } else {
        const qw_deltanet *N = &L->lin;
        snprintf(n, sizeof n, "%s.linear_attn.in_proj_qkv.weight", p), gsl_m(v, n, &N->qkv);
        snprintf(n, sizeof n, "%s.linear_attn.in_proj_z.weight", p), gsl_m(v, n, &N->z);
        snprintf(n, sizeof n, "%s.linear_attn.in_proj_a.weight", p), gsl_m(v, n, &N->a);
        snprintf(n, sizeof n, "%s.linear_attn.in_proj_b.weight", p), gsl_m(v, n, &N->b);
        snprintf(n, sizeof n, "%s.linear_attn.out_proj.weight", p), gsl_m(v, n, &N->out);
        snprintf(n, sizeof n, "%s.linear_attn.conv1d.weight", p), gsl_v(v, n, N->conv1d);
        snprintf(n, sizeof n, "%s.linear_attn.A_neg", p), gsl_v(v, n, N->A_neg);
        snprintf(n, sizeof n, "%s.linear_attn.dt_bias", p), gsl_v(v, n, N->dt_bias);
        snprintf(n, sizeof n, "%s.linear_attn.norm.weight", p), gsl_v(v, n, N->norm);
    }
    const qw_moe *E = &L->moe;
    snprintf(n, sizeof n, "%s.mlp.gate.weight", p), gsl_m(v, n, &E->router);
    snprintf(n, sizeof n, "%s.mlp.shared_expert.gate_proj.weight", p), gsl_m(v, n, &E->sh_gate);
    snprintf(n, sizeof n, "%s.mlp.shared_expert.up_proj.weight", p), gsl_m(v, n, &E->sh_up);
    snprintf(n, sizeof n, "%s.mlp.shared_expert.down_proj.weight", p), gsl_m(v, n, &E->sh_down);
    snprintf(n, sizeof n, "%s.mlp.shared_expert_gate.weight", p), gsl_m(v, n, &E->sh_gate_w);
    if (L->has_ple) {
        const qw_ple *P = &L->ple;
        snprintf(n, sizeof n, "%s.ple.key_proj.weight", p), gsl_m(v, n, &P->key);
        snprintf(n, sizeof n, "%s.ple.value_proj.weight", p), gsl_m(v, n, &P->value);
        snprintf(n, sizeof n, "%s.ple.norm_key.weight", p), gsl_v(v, n, P->norm_key);
        snprintf(n, sizeof n, "%s.ple.norm_query.weight", p), gsl_v(v, n, P->norm_query);
        snprintf(n, sizeof n, "%s.ple.norm_conv.weight", p), gsl_v(v, n, P->norm_conv);
        snprintf(n, sizeof n, "%s.ple.conv1d.weight", p), gsl_v(v, n, P->conv1d);
    }
    const uint64_t so = (uint64_t)((const char *)E->slab->data - (const char *)v->m->plan->region->map);
    for (int e = 0; e < QW_EXPERTS; e++) {
        const qw_expert *x = &E->ex[e];
        fprintf(v->f, "X %d %d %llu %u %u %s %s\n", li, e, (unsigned long long)(so + x->off), x->bytes, x->dn_off, gsl_fmt(x->gu), gsl_fmt(x->dn));
    }
}
static bool gsl_dump_views(const qw_model *m, const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) return false;
    gsl_vw v = {f, m};
    fprintf(f, "F 0 %s\n", m->plan->path[0]);
    if (m->plan->path[1]) fprintf(f, "F 1 %s\n", m->plan->path[1]);
    gsl_m(&v, "model.language_model.embed_tokens.weight", &m->embed);
    gsl_m(&v, "lm_head.weight", &m->lm_head);
    gsl_hc(&v, "model.language_model.hyper_connection_mixer", &m->mixer);
    for (int l = 0; l < QW_LAYERS; l++) {
        char p[96];
        snprintf(p, sizeof p, "model.language_model.layers.%d", l);
        gsl_layer(&v, p, &m->layers[l], l);
    }
    if (m->has_mtp) {
        gsl_layer(&v, "mtp.layers.0", &m->mtp, QW_LAYERS);
        gsl_m(&v, "mtp.fc_embedding.weight", &m->mtp_fc_emb);
        gsl_m(&v, "mtp.fc_hidden.weight", &m->mtp_fc_hidden);
        gsl_v(&v, "mtp.pre_fc_norm_embedding.weight", m->mtp_norm_emb);
        gsl_v(&v, "mtp.pre_fc_norm_hidden.weight", m->mtp_norm_hidden);
        gsl_hc(&v, "mtp.hyper_connection_mixer", &m->mtp_mixer);
    }
    return fclose(f) == 0;
}
static bool gsl_dump_plan(const qw_model *m, const char *path) {
    FILE *f = fopen(path, "w");
    if (!f) return false;
    const qw_gplan *pl = m->plan;
    fprintf(f, "D %llu\n", (unsigned long long)pl->dev_bytes);
    for (int i = 0; i < pl->np; i++) {
        const qw_gpiece *p = &pl->p[i];
        if (p->kind == QW_PL_COPY) fprintf(f, "P %u %llu %llu %llu\n", p->file, (unsigned long long)p->off, (unsigned long long)p->n, (unsigned long long)p->dev);
        else if (p->kind == QW_PL_C2D)
            fprintf(f, "Q %u %llu %u %u %u %llu %u\n", p->file, (unsigned long long)p->off, p->width, p->height, p->spitch, (unsigned long long)p->dev, p->dpitch);
        else fprintf(f, "C %u %llu %llu %llu\n", p->file, (unsigned long long)p->off, (unsigned long long)p->n, (unsigned long long)p->dev);
    }
    return fclose(f) == 0;
}

// Q8_0 / BF16 / F32 的一列前 n 個值（照計畫從檔案讀回）
static float gsl_h2f(uint16_t h) { _Float16 x; memcpy(&x, &h, 2); return (float)x; }
static void gsl_row(const qw_model *m, const int fds[2], const char *tag, const qw_mat *a, int r, int n) {
    uint8_t b[4096];
    const st_file *mem = m->mem;
    const bool inmem = (const char *)a->t->data >= (const char *)mem->map && (const char *)a->t->data < (const char *)mem->map + mem->size;
    const size_t need = a->fmt == SQ_Q8_0 ? 34 * (size_t)((n + 31) / 32) : (size_t)n * (a->fmt == SQ_BF16 ? 2 : 4);
    const uint64_t at = (uint64_t)((const char *)a->t->data - (const char *)(inmem ? mem->map : m->plan->region->map)) + a->off + (uint64_t)r * a->row_bytes;
    if (inmem) memcpy(b, (const char *)mem->map + at, need);
    else if (!qw_gplan_read(m->plan, fds, at, b, need)) { printf("  %-44s 讀不到\n", tag); return; }
    printf("  %-44s %s[%d] 列 %d：", tag, gsl_fmt(a->fmt), a->out, r);
    for (int i = 0; i < n; i++) {
        float v;
        if (a->fmt == SQ_Q8_0) { uint16_t d; memcpy(&d, b + 34 * (i / 32), 2); v = gsl_h2f(d) * (float)(int8_t)b[34 * (i / 32) + 2 + i % 32]; }
        else if (a->fmt == SQ_BF16) v = bf2f(b + 2 * i);
        else memcpy(&v, b + 4 * i, 4);
        printf(" %.6g", v);
    }
    printf("\n");
}
static void gsl_vec(const qw_model *m, const int fds[2], const char *tag, qw_t t, int n) {
    qw_mat a = {.t = t, .fmt = SQ_F32, .out = 1, .in = (int)(t->nbytes / 4), .row_bytes = t->nbytes};
    gsl_row(m, fds, tag, &a, 0, n);
}

// ---- 載入後的驗證：排列類由 CPU 依公式重算（不經計畫），與裝置內容全量比對
typedef struct {
    const qw_model *m;
    const qw_wload *w;
    int fds[2];
    qw_stream *s;
    uint8_t *hd, *hf;
    size_t cap;
    int bad, n;
} gsl_ck;
static bool gsl_d2h(gsl_ck *k, const st_tensor *t, uint64_t off, size_t n) {
    void *d = qw_wload_dev(k->w, t);
    return d && qw_memcpy_d2h(k->s, k->hd, (char *)d + off, n) && qw_stream_sync(k->s);
}
static bool gsl_rd(gsl_ck *k, int file, uint64_t off, void *dst, size_t n) { return pread(k->fds[file], dst, n, (off_t)off) == (ssize_t)n; }
static void gsl_res(gsl_ck *k, const char *what, bool ok) {
    k->n++;
    if (!ok) { k->bad++; printf("  ✗ %s\n", what); }
}
static void gsl_verify_perm(gsl_ck *k, int nexp) {
    const qw_model *m = k->m;
    const qw_gguf *g = m->gg;
    char nm[128];
    for (int l = 0; l < QW_LAYERS; l++) {
        const qw_layer *L = &m->layers[l];
        if (!L->full_attn) {
            const qw_deltanet *N = &L->lin;
            // qkv_gate：q、k 原樣；v、z 每 128 列一塊，grouped j ← tiled tv(j)
            snprintf(nm, sizeof nm, "blk.%d.attn_qkv_gate.weight", l);
            const qw_gtensor *t = qw_gguf_find(g, nm);
            const size_t rb = 2176, blk = 128 * rb, n = t->bytes;
            bool ok = gsl_d2h(k, N->qkv.t, N->qkv.off, n) && gsl_rd(k, 0, t->off, k->hf, n);
            for (size_t i = 0; ok && i < 4096 * rb; i++) ok = k->hd[i] == k->hf[i];
            for (int part = 0; ok && part < 2; part++)
                for (int j = 0; ok && j < 32; j++)
                    ok = !memcmp(k->hd + (4096 + part * 4096) * rb + j * blk, k->hf + (4096 + part * 4096) * rb + gsl_tv(j) * blk, blk);
            snprintf(nm, sizeof nm, "第 %d 層 attn_qkv_gate（v / z 排回 grouped）", l), gsl_res(k, nm, ok);
            // beta_alpha → [a = alpha | b = beta]
            snprintf(nm, sizeof nm, "blk.%d.ssm_beta_alpha.weight", l);
            t = qw_gguf_find(g, nm);
            ok = gsl_d2h(k, N->a.t, N->a.off, t->bytes) && gsl_rd(k, 0, t->off, k->hf, t->bytes);
            for (int j = 0; ok && j < 32; j++)
                ok = !memcmp(k->hd + j * 4096, k->hf + (32 + gsl_tv(j)) * 4096, 4096) && !memcmp(k->hd + (32 + j) * 4096, k->hf + gsl_tv(j) * 4096, 4096);
            ok = ok && (const char *)N->b.t->data + N->b.off == (const char *)N->a.t->data + N->a.off + 32 * 4096;
            snprintf(nm, sizeof nm, "第 %d 層 ssm_beta_alpha → a（alpha）/ b（beta），排回 grouped", l), gsl_res(k, nm, ok);
            // ssm_out：每列 32 段 × 136 B，段 j ← tv(j)
            snprintf(nm, sizeof nm, "blk.%d.ssm_out.weight", l);
            t = qw_gguf_find(g, nm);
            ok = gsl_d2h(k, N->out.t, N->out.off, t->bytes) && gsl_rd(k, 0, t->off, k->hf, t->bytes);
            for (int r = 0; ok && r < 2048; r++)
                for (int j = 0; ok && j < 32; j++) ok = !memcmp(k->hd + (size_t)r * 4352 + j * 136, k->hf + (size_t)r * 4352 + gsl_tv(j) * 136, 136);
            snprintf(nm, sizeof nm, "第 %d 層 ssm_out（欄排回 grouped）", l), gsl_res(k, nm, ok);
            // conv1d（記憶體區域，也比裝置上的複本）
            snprintf(nm, sizeof nm, "blk.%d.ssm_conv1d.weight", l);
            t = qw_gguf_find(g, nm);
            ok = gsl_d2h(k, N->conv1d, 0, t->bytes) && gsl_rd(k, 0, t->off, k->hf, t->bytes) && !memcmp(k->hd, N->conv1d->data, t->bytes);
            ok = ok && !memcmp(k->hd, k->hf, 4096 * 16);
            for (int j = 0; ok && j < 32; j++) ok = !memcmp(k->hd + 4096 * 16 + j * 2048, k->hf + 4096 * 16 + gsl_tv(j) * 2048, 2048);
            snprintf(nm, sizeof nm, "第 %d 層 ssm_conv1d（v 通道排回 grouped）", l), gsl_res(k, nm, ok);
            static const char *const vn[2] = {"ssm_a", "ssm_dt.bias"};
            const st_tensor *vt[2] = {N->A_neg, N->dt_bias};
            for (int q = 0; q < 2; q++) {
                snprintf(nm, sizeof nm, "blk.%d.%s", l, vn[q]);
                t = qw_gguf_find(g, nm);
                ok = gsl_d2h(k, vt[q], 0, 128) && gsl_rd(k, 0, t->off, k->hf, 128) && !memcmp(k->hd, vt[q]->data, 128);
                for (int j = 0; ok && j < 32; j++) ok = !memcmp(k->hd + 4 * j, k->hf + 4 * gsl_tv(j), 4);
                snprintf(nm, sizeof nm, "第 %d 層 %s（排回 grouped）", l, vn[q]), gsl_res(k, nm, ok);
            }
        }
        // router、shared_expert_gate：BF16 << 16 == F32 原值（逐值）
        const qw_mat *rm[2] = {&L->moe.router, &L->moe.sh_gate_w};
        static const char *const rn[2] = {"ffn_gate_inp.weight", "ffn_gate_inp_shexp.weight"};
        for (int q = 0; q < 2; q++) {
            snprintf(nm, sizeof nm, "blk.%d.%s", l, rn[q]);
            const qw_gtensor *t = qw_gguf_find(g, nm);
            const size_t ne = t->bytes / 4;
            bool ok = gsl_d2h(k, rm[q]->t, rm[q]->off, ne * 2) && gsl_rd(k, 0, t->off, k->hf, t->bytes);
            for (size_t i = 0; ok && i < ne; i++) {
                uint32_t f;
                uint16_t b;
                memcpy(&f, k->hf + 4 * i, 4);
                memcpy(&b, k->hd + 2 * i, 2);
                ok = ((uint32_t)b << 16) == f;
            }
            snprintf(nm, sizeof nm, "第 %d 層 %s（F32 → BF16 逐值無損）", l, rn[q]), gsl_res(k, nm, ok);
        }
        // expert slab：每層 nexp 個（含 0 與 255）全量
        for (int q = 0; q < nexp; q++) {
            const int e = q == 0 ? 0 : q == 1 ? 255 : (l * 37 + q * 101) % 256;
            static const char *const en[3] = {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"};
            const qw_expert *x = &L->moe.ex[e];
            bool ok = gsl_d2h(k, L->moe.slab, x->off, x->bytes);
            for (int z = 0; ok && z < 3; z++) {
                snprintf(nm, sizeof nm, "blk.%d.%s.weight", l, en[z]);
                const qw_gtensor *t = qw_gguf_find(g, nm);
                ok = gsl_rd(k, 0, t->off + (uint64_t)e * 1114112, k->hf, 1114112) && !memcmp(k->hd + (z == 2 ? (size_t)x->dn_off : (size_t)z * 1114112), k->hf, 1114112);
            }
            snprintf(nm, sizeof nm, "第 %d 層 expert %d 的 slab（gate | up → W_gu、down → dn_off）", l, e), gsl_res(k, nm, ok);
        }
    }
    if (m->has_mtp) { // eh_proj 切半
        const qw_gtensor *t = qw_gguf_find(m->gg_mtp, "blk.40.nextn.eh_proj.weight");
        bool ok = gsl_d2h(k, m->mtp_fc_emb.t, m->mtp_fc_emb.off, t->bytes) && gsl_rd(k, 1, t->off, k->hf, t->bytes);
        for (int r = 0; ok && r < 2048; r++)
            ok = !memcmp(k->hd + (size_t)r * 2176, k->hf + (size_t)r * 4352, 2176) && !memcmp(k->hd + (size_t)(2048 + r) * 2176, k->hf + (size_t)r * 4352 + 2176, 2176);
        ok = ok && (const char *)m->mtp_fc_hidden.t->data + m->mtp_fc_hidden.off == (const char *)m->mtp_fc_emb.t->data + m->mtp_fc_emb.off + 2048 * 2176;
        gsl_res(k, "MTP nextn.eh_proj → fc_embedding | fc_hidden", ok);
    }
}

// ---------------------------------------------------------------- qwenark: vision encoder
static int vis_section(const qw_model *m, bool load, const char *dump) {
    const qw_vis *v = m->vis;
    if (!v) return 0;
    int nk[3] = {0};
    for (int i = 0; i < v->np; i++) nk[v->p[i].kind]++;
    printf("\n## vision encoder\n  %s（%s）：%d 個 tensor 全部對上白名單；裝置映像 %.3f GB（BF16）；擺放計畫 %d 段（COPY %d、F32→BF16 %d、patch 交錯 %d），讀 %.3f GB\n",
           v->path, v->src == QV_SRC_STRATA ? "Vision.strata" : "GGUF mmproj", v->ntensors, v->bytes / 1e9, v->np, nk[0], nk[1], nk[2], v->file_bytes / 1e9);
    if (!load) return 0;
    meminfo("vision 前");
    qw_gpu *g = qw_gpu_open();
    if (!g) { fprintf(stderr, "GPU：%s\n", qw_gpu_error()); return 1; }
    qw_dbuf d;
    qv_load_stat st;
    char err[1024];
    if (!qw_vis_load(g, v, &d, &st, err, sizeof err)) { fprintf(stderr, "%s\n", err); qw_gpu_close(g); return 1; }
    printf("  載入 %.3f GB：%.3f 秒（cudaMalloc %.3f 秒）；從磁碟 %.3f GB（%s，%d 執行緒，%d 段）；各執行緒合計：讀檔 %.3f 秒、檢查 + 轉換 + H2D %.3f 秒\n", v->bytes / 1e9,
           st.secs, st.alloc_secs, st.disk_bytes / 1e9, st.direct ? "O_DIRECT" : "buffered", st.threads, st.nspans, st.read_secs, st.conv_secs);
    meminfo("vision 後");
    int rc = 0;
    void *hd = qw_host_alloc(g, v->bytes), *hc = malloc(v->bytes);
    qw_stream *s = qw_stream_new(g);
    const double t0 = qw_now();
    if (!hd || !hc || !s || !qw_memcpy_d2h(s, hd, d.dev, v->bytes) || !qw_stream_sync(s)) { fprintf(stderr, "vision：D2H 失敗：%s\n", qw_gpu_error()); rc = 1; }
    else if (!qw_vis_build_host(v, hc, err, sizeof err)) { fprintf(stderr, "%s\n", err); rc = 1; }
    else {
        const bool same = !memcmp(hd, hc, v->bytes);
        printf("  全量比對：裝置映像 vs CPU 照計畫組出的映像（涵蓋每個值、不重疊）：%s（%.2f 秒）\n", same ? "逐位元相同" : "不同", qw_now() - t0);
        if (!same) rc = 1;
        if (dump) {
            FILE *f = fopen(dump, "wb");
            if (!f || fwrite(hd, 1, v->bytes, f) != v->bytes || fclose(f)) { fprintf(stderr, "寫不了 %s\n", dump); rc = 1; }
            else printf("  裝置映像寫到 %s\n", dump);
        }
    }
    free(hc);
    qw_host_free(g, hd);
    qw_stream_free(s);
    qw_dbuf_free(g, &d);
    qw_gpu_close(g);
    return rc;
}

static int gguf_main(qw_model *m, double topen, bool list, bool check, bool load, int verify, double keep, const char *dv, const char *dp, const char *dmem,
                     bool vload, const char *vdump) {
    gsl_file(m->gg);
    if (m->gg_mtp) gsl_file(m->gg_mtp);
    if (list)
        for (int k = 0; k < 2; k++) {
            const qw_gguf *g = k ? m->gg_mtp : m->gg;
            for (int i = 0; g && i < g->nt; i++) {
                const qw_gtensor *t = &g->t[i];
                printf("  T %-48s %-5s [", t->name, qw_ggml_name((int)t->type));
                for (uint32_t d = 0; d < t->nd; d++) printf("%s%llu", d ? ", " : "", (unsigned long long)t->ne[d]);
                printf("] %llu B @%llu\n", (unsigned long long)t->bytes, (unsigned long long)t->off);
            }
        }
    const qw_gplan *pl = m->plan;
    int nk[3] = {0};
    for (int i = 0; i < pl->np; i++) nk[pl->p[i].kind]++;
    printf("\n## 模型對應（GGUF，%.2f 秒）\n%d 個 tensor 用到（白名單：主檔 %d、MTP %d 全部對上）、%.3f GB；MTP %s；eos %d、bos %d\n", topen, m->ntensors_used, m->gg->nt,
           m->gg_mtp ? m->gg_mtp->nt : 0, m->total_bytes / 1e9, m->has_mtp ? "有" : "沒有", m->eos_id, m->bos_id);
    printf("  裝置映像 %.3f GB（%d 個 tensor）；前處理（記憶體）%.3f MB（%d 個：BF16 router / shared_expert_gate、grouped 的 conv1d / ssm_a / dt_bias、F32 的 ple_conv1d）\n",
           pl->region->size / 1e9, pl->region->ntensors, m->mem->size / 1e6, m->mem->ntensors);
    printf("  擺放計畫：%d 段（COPY %d、C2D %d、CMP %d）；讀 %.3f GB、只比對 %.3f GB（MTP 與主檔重複的 token_embd / output）\n", pl->np, nk[0], nk[1], nk[2],
           pl->read_bytes / 1e9, pl->cmp_bytes / 1e9);
    const qw_ple_tab *P = &m->ple_tab;
    printf("\n## PLE 表（主檔內）\n  %s\n  %s × dim %d、%llu 列（雜湊用到 %llu、補齊 %d）× %zu B；資料 off %llu（%s 4096 對齊，%% 4096 = %llu）、len %llu（%.2f GB）\n", P->path,
           qw_ggml_name(P->type), P->dim, (unsigned long long)P->rows, (unsigned long long)(P->rows - (uint64_t)m->ple_pad_rows), m->ple_pad_rows, P->row_bytes,
           (unsigned long long)P->off, P->off % 4096 ? "不是" : "是", (unsigned long long)(P->off % 4096), (unsigned long long)P->len, P->len / 1e9);
    printf("  layer_multipliers：%lld %lld %lld\n  head_vocab_sizes：", (long long)P->mult[0], (long long)P->mult[1], (long long)P->mult[2]);
    for (int h = 0; h < 16; h++) printf(" %lld", (long long)P->head_vocab[h]);
    printf("\n  head_offsets：");
    for (int h = 0; h < 16; h++) printf(" %lld", (long long)P->head_off[h]);
    printf("\n");
    int rc = 0;
    if (dv && !gsl_dump_views(m, dv)) { fprintf(stderr, "寫不了 %s\n", dv); rc = 1; }
    if (dp && !gsl_dump_plan(m, dp)) { fprintf(stderr, "寫不了 %s\n", dp); rc = 1; }
    if (dmem) {
        FILE *f = fopen(dmem, "wb");
        if (!f || fwrite(m->mem->map, 1, m->mem->size, f) != m->mem->size || fclose(f)) { fprintf(stderr, "寫不了 %s\n", dmem); rc = 1; }
    }
    int fds[2] = {open(pl->path[0], O_RDONLY | O_CLOEXEC), pl->path[1] ? open(pl->path[1], O_RDONLY | O_CLOEXEC) : -1};
    if (check) {
        printf("\n## 抽查（前 4 個值；照擺放計畫從檔案讀回；norm 是檔案裡的 1 + w）\n");
        const qw_layer *L0 = &m->layers[0], *L3 = &m->layers[3];
        gsl_vec(m, fds, "L0 attn_hc.norm（1+w）", L0->attn_hc.norm, 4);
        gsl_vec(m, fds, "mixer.norm（1+w）", m->mixer.norm, 4);
        gsl_vec(m, fds, "L0 linear_attn.norm（原值）", L0->lin.norm, 4);
        gsl_vec(m, fds, "L0 linear_attn.A_neg（ssm_a，grouped）", L0->lin.A_neg, 4);
        gsl_vec(m, fds, "L0 linear_attn.dt_bias（grouped）", L0->lin.dt_bias, 4);
        gsl_vec(m, fds, "L3 q_norm（1+w）", L3->att.q_norm, 4);
        gsl_vec(m, fds, "L3 indexer q_norm（1+w）", L3->att.idx_q_norm, 4);
        gsl_vec(m, fds, "L1 ple.norm_key（1+w）", m->layers[1].ple.norm_key, 4);
        gsl_vec(m, fds, "L1 ple.conv1d（BF16 → F32）", m->layers[1].ple.conv1d, 4);
        gsl_row(m, fds, "embed_tokens", &m->embed, 1000, 4);
        gsl_row(m, fds, "lm_head", &m->lm_head, 0, 4);
        gsl_row(m, fds, "L0 in_proj_qkv（v 起點，grouped）", &L0->lin.qkv, 4096, 4);
        gsl_row(m, fds, "L0 in_proj_a（alpha）", &L0->lin.a, 0, 4);
        gsl_row(m, fds, "L0 in_proj_b（beta）", &L0->lin.b, 0, 4);
        gsl_row(m, fds, "L0 mlp.gate（router，BF16）", &L0->moe.router, 0, 4);
        gsl_row(m, fds, "L3 idx_q", &L3->att.idx_q, 0, 4);
        gsl_row(m, fds, "L3 idx_k（相鄰的第 512 列）", &L3->att.idx_k, 0, 4);
        gsl_row(m, fds, "L0 attn_hc.inject（down_inject 第 256 列起）", &L0->attn_hc.inject, 3, 4);
        if (m->has_mtp) {
            gsl_vec(m, fds, "MTP hnorm（1+w）", m->mtp_norm_hidden, 4);
            gsl_row(m, fds, "MTP fc_embedding（eh_proj 左半）", &m->mtp_fc_emb, 0, 4);
            gsl_row(m, fds, "MTP fc_hidden（eh_proj 右半）", &m->mtp_fc_hidden, 0, 4);
        }
        printf("  expert 目錄：每層 256 筆，slab %u B、dn_off %u、gu / dn %s；第 0 層 expert 0 在 slab 區 %llu、第 39 層 expert 255 在 %llu\n", m->layers[0].moe.ex[0].bytes,
               m->layers[0].moe.ex[0].dn_off, gsl_fmt(m->layers[0].moe.ex[0].gu), (unsigned long long)m->layers[0].moe.ex[0].off,
               (unsigned long long)m->layers[39].moe.ex[255].off);
    }
    if (!load) {
        for (int f = 0; f < 2; f++) if (fds[f] >= 0) close(fds[f]);
        rc |= vis_section(m, vload, vdump);
        qw_model_close(m);
        return rc;
    }
    printf("\n## 載入 GPU（GGUF 擺放計畫）\n");
    meminfo("載入前");
    qw_gpu *g = qw_gpu_open();
    if (!g) { fprintf(stderr, "GPU：%s\n", qw_gpu_error()); return 1; }
    printf("GPU %s，%d SM；預算 %.0f GB\n", qw_gpu_name(g), qw_gpu_sm_count(g), qw_gpu_budget(g) / 1e9);
    qw_wload w;
    char err[1024];
    if (!qw_wload_open(g, m, &w, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    printf("載入 %.2f GB 進 GPU：%.2f 秒（%.2f GB/s）；從磁碟 %.2f GB（%s，%d 執行緒 × %d MiB，%d 個讀取段；計畫 %.2f GB + 比對 %.2f GB），從記憶體 %.3f GB\n"
           "  其中 cudaMalloc %.2f 秒、讀檔 + 複製 %.2f 秒、比對 %.2f 秒；各執行緒合計：讀檔 %.2f 秒、等複製 %.2f 秒、有限值檢查 %.2f 秒、發出 H2D %.2f 秒\n",
           w.dev_bytes / 1e9, w.secs, w.dev_bytes / w.secs / 1e9, w.disk_bytes / 1e9, w.direct ? "O_DIRECT" : "buffered", w.threads, w.chunk_mb, w.nspans, w.plan_bytes / 1e9,
           w.cmp_bytes / 1e9, w.mem_bytes / 1e9, w.alloc_secs, w.secs - w.alloc_secs - w.cmp_secs, w.cmp_secs, w.read_secs, w.wait_secs, w.fin_secs, w.copy_secs);
    printf("GPU 配置（這個程序）%.2f GB\n", qw_gpu_allocated(g) / 1e9);
    meminfo("載入後");
    if (verify > 0) {
        double t0 = qw_now();
        long nck = 0;
        const int bad = qw_wload_plan_verify(&w, m, 1 << 16, 12345, &nck);
        printf("抽查：計畫的每一段（%ld 段，各取頭 / 尾 / 隨機 64 KiB 或 3 列）+ 記憶體區域全量：%s（%.1f 秒）\n", nck, bad < 0 ? "讀取失敗" : bad ? "有不符" : "全部相同",
               qw_now() - t0);
        t0 = qw_now();
        gsl_ck k = {m, &w, {fds[0], fds[1]}, qw_stream_new(g), NULL, NULL, 32 << 20, 0, 0};
        k.hd = qw_host_alloc(g, k.cap);
        k.hf = malloc(k.cap);
        gsl_verify_perm(&k, verify);
        printf("排列類 CPU 重算 + router 窄化 + 每層 %d 個 expert slab 全量：%d 項，%s（%.1f 秒）\n", verify, k.n, k.bad ? "有不符" : "全部相同", qw_now() - t0);
        qw_host_free(g, k.hd);
        free(k.hf);
        qw_stream_free(k.s);
        if (bad || k.bad) rc = 1;
    }
    if (keep > 0) { printf("保留 %.0f 秒（看 nvidia-smi / free）\n", keep); fflush(stdout); sleep((unsigned)keep); }
    qw_wload_free(&w);
    qw_gpu_close(g);
    meminfo("釋放後");
    for (int f = 0; f < 2; f++) // 抽查 / 傾印用一般 pread 讀過的頁從 page cache 丟掉
        if (fds[f] >= 0) { posix_fadvise(fds[f], 0, 0, POSIX_FADV_DONTNEED); close(fds[f]); }
    rc |= vis_section(m, vload, vdump);
    qw_model_close(m);
    return rc;
}


int main(int argc, char **argv) {
    bool list = false, check = true, load = false;
    int verify = 0;
    double keep = 0;
    const char *dir = NULL;
    const char *dump_views = NULL, *dump_plan = NULL, *dump_mem = NULL; // qwenark: GGUF 模式的傾印（tests/gguf/gguf_vs_ultra.py 用）
    bool vis_load = false; // qwenark: vision encoder 的載入與全量比對
    const char *vis_dump = NULL;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--vis-load")) vis_load = true;
        else if (!strcmp(argv[i], "--vis-dump") && i + 1 < argc) vis_load = true, vis_dump = argv[++i];
        else if (!strcmp(argv[i], "--views") && i + 1 < argc) dump_views = argv[++i];
        else if (!strcmp(argv[i], "--plan") && i + 1 < argc) dump_plan = argv[++i];
        else if (!strcmp(argv[i], "--mem") && i + 1 < argc) dump_mem = argv[++i];
        else if (!strcmp(argv[i], "-t")) list = true;
        else if (!strcmp(argv[i], "--no-check")) check = false;
        else if (!strcmp(argv[i], "--load")) load = true;
        else if (!strcmp(argv[i], "--verify") && i + 1 < argc) verify = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--keep") && i + 1 < argc) keep = atof(argv[++i]);
        else dir = argv[i];
    }
    if (!dir) {
        fprintf(stderr, "用法：%s [-t] [--no-check] [--load] [--verify N] [--keep 秒] [--views 檔] [--plan 檔] [--mem 檔] [--vis-load] [--vis-dump 檔] 模型目錄\n", argv[0]);
        return 2;
    }
    char err[1024];
    double t0 = qw_now();
    qw_model *m = qw_model_open(dir, err, sizeof err);
    if (!m) { fprintf(stderr, "模型對應失敗：%s\n", err); return 1; }
    const double topen = qw_now() - t0;
    if (m->src == QW_SRC_GGUF) return gguf_main(m, topen, list, check, load, verify, keep, dump_views, dump_plan, dump_mem, vis_load, vis_dump);
    summary(m->ultra, list);
    if (m->mtp_file) summary(m->mtp_file, list);
    printf("\n## 模型對應（%.2f 秒）\n%d 個 trunk tensor 用到、%.3f GB；MTP %s；eos %d、bos %d\n", topen, m->ntensors_used, m->total_bytes / 1e9,
           m->has_mtp ? "有" : "沒有", m->eos_id, m->bos_id);
    const int unused = coverage(m);
    size_t reg = 0;
    for (int i = 0; i < m->st->nfiles; i++) reg += m->st->files[i]->size;
    printf("  區域合計 %.2f GB（會放進 GPU）；沒對應的 trunk tensor（不算 sq.*）%d 個\n", reg / 1e9, unused);
    printf("\n## expert 目錄\n");
    experts_info("Ultra", m, m->layers, QW_LAYERS, m->ultra->sec[4].len);
    if (m->has_mtp) experts_info("MTP", m, &m->mtp, 1, m->mtp_file->sec[4].len);
    const qw_ple_tab *P = &m->ple_tab;
    printf("\n## PLE 表\n  %s\n  %s × dim %d、%llu 列 × %zu B；資料 off %llu（%s 4096 對齊）、len %llu（%.2f GB）\n", P->path, qw_ggml_name(P->type), P->dim,
           (unsigned long long)P->rows, P->row_bytes, (unsigned long long)P->off, P->off % 4096 ? "不是" : "是", (unsigned long long)P->len, P->len / 1e9);
    printf("  layer_multipliers：%lld %lld %lld\n  head_vocab_sizes：", (long long)P->mult[0], (long long)P->mult[1], (long long)P->mult[2]);
    for (int h = 0; h < 16; h++) printf(" %lld", (long long)P->head_vocab[h]);
    printf("\n  head_offsets：");
    for (int h = 0; h < 16; h++) printf(" %lld", (long long)P->head_off[h]);
    printf("\n");
    if (check) spot(m);
    if (!load) {
        const int vrc = vis_section(m, vis_load, vis_dump); // qwenark
        qw_model_close(m);
        return unused || vrc ? 1 : 0;
    }

    printf("\n## 載入 GPU\n");
    meminfo("載入前");
    qw_gpu *g = qw_gpu_open();
    if (!g) { fprintf(stderr, "GPU：%s\n", qw_gpu_error()); return 1; }
    printf("GPU %s，%d SM；預算 %.0f GB\n", qw_gpu_name(g), qw_gpu_sm_count(g), qw_gpu_budget(g) / 1e9);
    qw_wload w;
    if (!qw_wload_model(g, m, &w, err, sizeof err)) { fprintf(stderr, "%s\n", err); return 1; }
    printf("載入 %.2f GB 進 GPU：%.2f 秒（%.2f GB/s）；從磁碟 %.2f GB（%s，%d 執行緒 × %d MiB），從記憶體 %.3f GB\n"
           "  其中 cudaMalloc %.2f 秒、讀檔 + 複製 %.2f 秒（%.2f GB/s）；各執行緒合計：讀檔 %.2f 秒、等複製 %.2f 秒\n",
           w.dev_bytes / 1e9, w.secs, w.dev_bytes / w.secs / 1e9, w.disk_bytes / 1e9, w.direct ? "O_DIRECT" : "buffered", w.threads, w.chunk_mb,
           w.mem_bytes / 1e9, w.alloc_secs, w.secs - w.alloc_secs, w.dev_bytes / (w.secs - w.alloc_secs) / 1e9, w.read_secs, w.wait_secs);
    printf("GPU 配置（這個程序）%.2f GB\n", qw_gpu_allocated(g) / 1e9);
    meminfo("載入後");
    if (verify > 0) {
        t0 = qw_now();
        const int bad = qw_wload_verify(&w, verify, 1 << 20, 12345);
        printf("抽查：每個區域 %d + 2 段 × 1 MiB，%s（%.1f 秒）\n", verify, bad < 0 ? "讀取失敗" : bad ? "有不符" : "全部相同", qw_now() - t0);
        if (bad) return 1;
        printf("embed_tokens 的裝置位址：%p\n", qw_wload_dev(&w, m->embed.t));
    }
    if (keep > 0) { printf("保留 %.0f 秒（看 nvidia-smi / free）\n", keep); fflush(stdout); sleep((unsigned)keep); }
    qw_wload_free(&w);
    qw_gpu_close(g);
    meminfo("釋放後");
    const int vrc = vis_section(m, vis_load, vis_dump); // qwenark
    qw_model_close(m);
    return vrc;
}
