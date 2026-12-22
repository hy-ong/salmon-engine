// qwenark: GGUF 模式的模型對照（說明見 model.h 檔頭）：
//   1. 分類目錄裡的 *.gguf：general.architecture = qwen4exp、block_count 40、有 per_layer_token_embd 的是主檔；qwen4exp、
//      nextn_predict_layers ≥ 1、有 blk.40.nextn.* 的是 MTP sidecar；clip 是 mmproj（vision encoder：vis_load.c 驗證白名單，
//      裝置載入另外做；至多一個）；其他報錯。
//   2. 白名單：主檔 882 個、MTP 32 個 tensor，名稱、ggml type、形狀都要對（每個 tensor 剛好用到一次；多一個、少一個都失敗），
//      metadata 常數逐一核對。
//   3. qw_model 視圖 + 擺放計畫（qw_gplan）。裝置映像：一般 tensor 依檔案順序，接著所有 routed expert 的 slab。
//
// GGUF（llama.cpp 的 conversion/qwen4exp.py + qwen.py 的 _LinearAttentionVReorderBase、Qwen3NextModel，commit 59b7165）相對 HF 的差異，
// 以及這裡怎麼排回（tests/gguf/gguf_vs_ultra.py 對 Ultra 實測驗證，含負對照）：
//   - linear attention 的 V head 由 HF 的 grouped（[G0_v0, G0_v1, G1_v0, …]）重排成 tiled（[G0_v0, G1_v0, …, G0_v1, …]）：
//     grouped 的 head j 在 tiled 的位置 tv(j) = (j & 1)·16 + (j >> 1)。受影響：qkv 的 v 列、z（gate）列、beta / alpha 列、
//     ssm_a、ssm_dt.bias、ssm_conv1d 的 v 通道、ssm_out 的欄。引擎依賴「V head j 對應 K head j >> 1」，全部排回 grouped：
//     矩陣以 128 列 / 128 欄（= 4 個 Q8_0 區塊）為單位搬，逐位元不變。
//   - attn_qkv_gate = cat([qkv 8192 列 | z 4096 列])；ssm_beta_alpha = cat([beta 32 | alpha 32])（引擎的 a = alpha、b = beta）；
//     hc_*_down_inject = cat([down 256 | inject 4])；MTP 的 nextn.eh_proj = cat([fc_embedding | fc_hidden], dim = 1)（欄）。
//   - indexer 的 index_qk_proj 拆成 indexer.q_proj [512] / k_proj [128]：裝置映像裡放成相鄰的 [640] 一塊。
//   - norm 的 +1 已在 F32 加好（引擎要的就是 1 + w）；ssm_a 已經是 −exp(A_log)；ssm_norm 原值。
//   - router（ffn_gate_inp）與 ffn_gate_inp_shexp 是 F32，但值都是 BF16 精確值：逐值檢查低 16 位元是 0 之後窄化成 BF16（與 Ultra 同格式）。
//   - PLE 表在主檔裡（per_layer_token_embd，Q8_0，offset 不是 4 KiB 對齊；比雜湊用到的多 498 列補齊）。
#include "gguf.h"
#include "model.h"
#include "vis_load.h"
#include <dirent.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

enum {
    G_Q8 = 8, G_F32 = 0, G_BF16 = 30, // ggml type
    DEV_ALIGN = 256, SLAB_ALIGN = 16384,
    DEV_MAXT = 4096, MEM_MAXT = 1024, GMEM_CAP = 64 << 20,
    Q8_ROW_D = QW_HIDDEN / 32 * 34, // K = 2048 的 Q8_0 一列：2176 B
    EX_GU = 2 * QW_MOE_INTER * Q8_ROW_D,                 // slab 的 W_gu：1024 列 × 2176 B
    EX_DN = QW_HIDDEN * (QW_MOE_INTER / 32 * 34),        // W_dn：2048 列 × 544 B
    EX_SLAB = EX_GU + EX_DN,                             // 3,342,336 B = 204 × 16 KiB
    EX_ONE = QW_MOE_INTER * Q8_ROW_D,                    // GGUF 一個 expert 的 gate（或 up）：1,114,112 B（= down 的大小）
    MTP_LAYER = QW_LAYERS,                               // GGUF 的 MTP block 編號 40
};
_Static_assert(EX_SLAB % SLAB_ALIGN == 0, "Q8_0 slab 是 16 KiB 的倍數");
_Static_assert(EX_DN == EX_ONE, "GGUF 每個 expert 的 gate / up / down 都是 1,114,112 B");

void qw_model_close_gguf(qw_model *m);

typedef struct {
    qw_model *m;
    char *err;
    size_t errlen;
    bool ok;
    qw_gguf *g[2];
    int fd[2];
    bool *used[2];  // 每個 tensor 用到了沒（白名單：最後要全部用到）
    st_file *dev, *mem;
    uint64_t mem_used;
    qw_gplan *pl;
} gctx;

static void fail(gctx *c, const char *fmt, ...) {
    if (!c->ok) return;
    c->ok = false;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(c->err, c->errlen, fmt, ap);
    va_end(ap);
}

static size_t q8_row(int k) { return (size_t)k / 32 * 34; }
static uint64_t up_to(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }
// grouped 的 V head j 在 tiled 順序裡的位置（見檔頭）
static int tv(int j) { return (j & 1) * (QW_LIN_VH / 2) + (j >> 1); }

// ---------------------------------------------------------------- 計畫
static qw_gpiece *piece(gctx *c) {
    qw_gplan *pl = c->pl;
    if (pl->np == pl->cap) pl->p = realloc(pl->p, sizeof *pl->p * (size_t)(pl->cap = pl->cap ? pl->cap * 2 : 4096));
    qw_gpiece *p = &pl->p[pl->np++];
    memset(p, 0, sizeof *p);
    return p;
}
static void p_copy(gctx *c, int file, uint64_t off, uint64_t n, uint64_t dev, int fin) {
    qw_gpiece *p = piece(c);
    p->kind = QW_PL_COPY, p->file = (uint8_t)file, p->fin = (uint8_t)fin, p->off = off, p->n = n, p->dev = dev;
    c->pl->read_bytes += n;
}
static void p_2d(gctx *c, int file, uint64_t off, uint32_t width, uint32_t height, uint32_t spitch, uint64_t dev, uint32_t dpitch, int fin) {
    qw_gpiece *p = piece(c);
    p->kind = QW_PL_C2D, p->file = (uint8_t)file, p->fin = (uint8_t)fin, p->off = off, p->width = width, p->height = height;
    p->spitch = spitch, p->dpitch = dpitch, p->dev = dev, p->n = (uint64_t)width * height;
    c->pl->read_bytes += p->n;
}
static void p_cmp(gctx *c, int file, uint64_t off, uint64_t n, uint64_t dev) {
    qw_gpiece *p = piece(c);
    p->kind = QW_PL_CMP, p->file = (uint8_t)file, p->off = off, p->n = n, p->dev = dev;
    c->pl->cmp_bytes += n;
}

static int fin_of(uint32_t type) { return type == G_Q8 ? QW_FIN_Q8 : type == G_BF16 ? QW_FIN_BF16 : type == G_F32 ? QW_FIN_F32 : QW_FIN_NONE; }

// ---------------------------------------------------------------- 區域裡的 tensor
static st_dtype dtype_of(uint32_t type) { return type == G_F32 ? ST_F32 : type == G_BF16 ? ST_BF16 : ST_U8; }

// 裝置映像新增一個 tensor（還沒有來源；呼叫端加段）
static st_tensor *dev_new(gctx *c, const char *name, uint32_t type, uint64_t bytes, uint64_t align, int nd, int64_t d0, int64_t d1) {
    if (!c->ok) return NULL;
    st_file *f = c->dev;
    if (f->ntensors >= DEV_MAXT) { fail(c, "裝置映像的 tensor 太多"); return NULL; }
    const uint64_t at = up_to(c->pl->dev_bytes, align);
    st_tensor *t = &f->tensors[f->ntensors++];
    t->name = strdup(name);
    t->dtype = dtype_of(type);
    t->gq = type == G_Q8 ? G_Q8 + 1 : 0;
    t->ndim = nd;
    t->shape[0] = d0;
    t->shape[1] = d1;
    t->offset = at;
    t->nbytes = bytes;
    t->data = (const char *)f->map + at; // 只用來算裝置位址（PROT_NONE）
    c->pl->dev_bytes = at + bytes;
    return t;
}

// 記憶體區域新增一個 tensor，回傳可寫的位址
static void *mem_new(gctx *c, const char *name, st_dtype dt, int nd, int64_t d0, int64_t d1, uint64_t bytes, const st_tensor **out) {
    if (!c->ok) return NULL;
    st_file *f = c->mem;
    const uint64_t at = up_to(c->mem_used, DEV_ALIGN);
    if (at + bytes > f->size || f->ntensors >= MEM_MAXT) { fail(c, "前處理區域不夠（%s）", name); return NULL; }
    st_tensor *t = &f->tensors[f->ntensors++];
    t->name = strdup(name);
    t->dtype = dt;
    t->ndim = nd;
    t->shape[0] = d0;
    t->shape[1] = d1;
    t->offset = at;
    t->nbytes = bytes;
    t->data = (char *)f->map + at;
    c->mem_used = at + bytes;
    *out = t;
    return (void *)t->data;
}

// ---------------------------------------------------------------- 白名單
static const char *tname(char *o, size_t n, const char *fmt, va_list ap) {
    vsnprintf(o, n, fmt, ap);
    return o;
}

// 找 tensor 並核對型別與形狀（ne：ggml 順序，nd 個）；每個 tensor 只能用一次
static const qw_gtensor *need_v(gctx *c, int file, uint32_t type, int nd, const uint64_t *ne, const char *fmt, va_list ap) {
    if (!c->ok) return NULL;
    char name[256];
    tname(name, sizeof name, fmt, ap);
    const qw_gguf *g = c->g[file];
    const qw_gtensor *t = qw_gguf_find(g, name);
    if (!t) { fail(c, "%s：找不到 tensor %s", g->path, name); return NULL; }
    bool ok = t->type == type && (int)t->nd == nd;
    for (int d = 0; ok && d < nd; d++) ok = t->ne[d] == ne[d];
    if (!ok) {
        char want[96] = "", got[96] = "";
        for (int d = 0; d < nd; d++) snprintf(want + strlen(want), sizeof want - strlen(want), "%s%llu", d ? ", " : "", (unsigned long long)ne[d]);
        for (uint32_t d = 0; d < t->nd; d++) snprintf(got + strlen(got), sizeof got - strlen(got), "%s%llu", d ? ", " : "", (unsigned long long)t->ne[d]);
        fail(c, "%s：%s 預期 %s [%s]，實際 %s [%s]", g->path, name, qw_ggml_name((int)type), want, qw_ggml_name((int)t->type), got);
        return NULL;
    }
    bool *u = &c->used[file][t - g->t];
    if (*u) { fail(c, "%s：tensor %s 被用了兩次（對照表錯誤）", g->path, name); return NULL; }
    *u = true;
    c->m->ntensors_used++;
    c->m->total_bytes += t->bytes;
    return t;
}
static const qw_gtensor *need(gctx *c, int file, uint32_t type, int nd, const uint64_t *ne, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const qw_gtensor *t = need_v(c, file, type, nd, ne, fmt, ap);
    va_end(ap);
    return t;
}
#define NE(...) ((const uint64_t[]){__VA_ARGS__})

static int sq_of(uint32_t type) { return type == G_Q8 ? SQ_Q8_0 : type == G_BF16 ? SQ_BF16 : SQ_F32; }
static size_t row_bytes(uint32_t type, int in) { return type == G_Q8 ? q8_row(in) : type == G_BF16 ? (size_t)in * 2 : (size_t)in * 4; }

static qw_mat mat_of(const st_tensor *t, uint32_t type, int out, int in) {
    qw_mat q = {0};
    if (!t) return q;
    q.t = t, q.fmt = sq_of(type), q.out = out, q.in = in, q.row_bytes = row_bytes(type, in);
    return q;
}
static qw_mat rows(qw_mat a, int r0, int n) {
    if (!a.t) return a;
    a.off += (uint64_t)r0 * a.row_bytes;
    a.out = n;
    return a;
}

// 矩陣 [out][in]（ggml ne = {in, out}），原樣搬進裝置映像
static qw_mat g_mat(gctx *c, int file, uint32_t type, int out, int in, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const qw_gtensor *g = need_v(c, file, type, 2, NE((uint64_t)in, (uint64_t)out), fmt, ap);
    va_end(ap);
    if (!g) return (qw_mat){0};
    st_tensor *t = dev_new(c, g->name, type, g->bytes, DEV_ALIGN, 2, out, in);
    if (!t) return (qw_mat){0};
    p_copy(c, file, g->off, g->bytes, t->offset, fin_of(type));
    return mat_of(t, type, out, in);
}

// F32 向量（numel 個），原樣搬進裝置映像（norm：GGUF 已是 1 + w；ssm_norm 原值）
static qw_t g_vec(gctx *c, int file, int64_t numel, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const qw_gtensor *g = need_v(c, file, G_F32, 1, NE((uint64_t)numel), fmt, ap);
    va_end(ap);
    if (!g) return NULL;
    st_tensor *t = dev_new(c, g->name, G_F32, g->bytes, DEV_ALIGN, 1, numel, 0);
    if (t) p_copy(c, file, g->off, g->bytes, t->offset, QW_FIN_F32);
    return t;
}

static bool rd(gctx *c, int file, uint64_t off, void *dst, size_t n) {
    for (size_t got = 0; got < n;) {
        const ssize_t r = pread(c->fd[file], (char *)dst + got, n - got, (off_t)(off + got));
        if (r <= 0) { fail(c, "讀 %s 失敗（offset %llu）", c->g[file]->path, (unsigned long long)(off + got)); return false; }
        got += (size_t)r;
    }
    return true;
}
// 開檔時讀的小 tensor 不留在 page cache
static void drop_cache(gctx *c, int file, uint64_t off, uint64_t n) { posix_fadvise(c->fd[file], (off_t)off, (off_t)n, POSIX_FADV_DONTNEED); }

static bool finite_f32(uint32_t u) { return (u & 0x7f800000u) != 0x7f800000u; }

// F32 [rows][cols]（ggml ne = {cols, rows}；cols = 1 時 nd = 1）→ BF16，逐值檢查低 16 位元是 0（不是就失敗：不能無損窄化）
static qw_mat g_bf16_narrow(gctx *c, int file, int rows_, int cols, int nd, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    const qw_gtensor *g = nd == 1 ? need_v(c, file, G_F32, 1, NE((uint64_t)cols), fmt, ap)
                                  : need_v(c, file, G_F32, 2, NE((uint64_t)cols, (uint64_t)rows_), fmt, ap);
    va_end(ap);
    if (!g) return (qw_mat){0};
    const size_t n = (size_t)rows_ * (size_t)cols;
    uint32_t *src = malloc(n * 4);
    const st_tensor *t = NULL;
    char nm[300];
    snprintf(nm, sizeof nm, "%s#bf16", g->name);
    uint16_t *o = mem_new(c, nm, ST_BF16, 2, rows_, cols, n * 2, &t);
    if (o && rd(c, file, g->off, src, n * 4)) {
        for (size_t i = 0; i < n; i++) {
            if ((src[i] & 0xffffu) || !finite_f32(src[i])) {
                fail(c, "%s：第 %zu 個值 0x%08x 不是有限的 BF16 精確值，不能無損窄化", g->name, i, src[i]);
                break;
            }
            o[i] = (uint16_t)(src[i] >> 16);
        }
    }
    drop_cache(c, file, g->off, g->bytes);
    free(src);
    return c->ok ? mat_of(t, G_BF16, rows_, cols) : (qw_mat){0};
}

// ---------------------------------------------------------------- 各部分
// hyper-connection：norm F32 [8192]（1 + w）、down_inject BF16 [260][8192] = [down 256 | inject 4]、up BF16 [8192][256]
static void hyper(gctx *c, int file, qw_hyper *h, bool inject, const char *norm, const char *down, const char *up) {
    h->norm = g_vec(c, file, QW_HCD, "%s", norm);
    if (inject) {
        const qw_mat di = g_mat(c, file, G_BF16, QW_HC_LOWRANK + QW_HC, QW_HCD, "%s", down);
        h->down = rows(di, 0, QW_HC_LOWRANK);
        h->inject = rows(di, QW_HC_LOWRANK, QW_HC);
    } else h->down = g_mat(c, file, G_BF16, QW_HC_LOWRANK, QW_HCD, "%s", down);
    h->up = g_mat(c, file, G_BF16, QW_HCD, QW_HC_LOWRANK, "%s", up);
}

// Gated DeltaNet（第 l 層）
static void deltanet(gctx *c, int l, qw_deltanet *N) {
    const int D = QW_HIDDEN, VD = QW_LIN_VH * QW_LIN_DV, QK = 2 * QW_LIN_KH * QW_LIN_DK; // 4096、4096
    char nm[160];
    // attn_qkv_gate [12288][2048] Q8_0 = [q 2048 | k 2048 | v 4096（tiled）| z 4096（tiled）]：q、k 原樣；v、z 每 128 列一塊排回 grouped
    const qw_gtensor *g = need(c, 0, G_Q8, 2, NE(D, QW_LIN_QKV + VD), "blk.%d.attn_qkv_gate.weight", l);
    if (g) {
        const size_t rb = q8_row(D), blk = (size_t)QW_LIN_DV * rb;
        st_tensor *t = dev_new(c, g->name, G_Q8, g->bytes, DEV_ALIGN, 2, QW_LIN_QKV + VD, D);
        if (t) {
            p_copy(c, 0, g->off, (uint64_t)QK * rb, t->offset, QW_FIN_Q8);
            for (int part = 0; part < 2; part++) { // 0：v（列 4096 起）、1：z（列 8192 起）
                const uint64_t base = (uint64_t)(QK + part * VD) * rb;
                for (int j = 0; j < QW_LIN_VH; j++) p_copy(c, 0, g->off + base + (uint64_t)tv(j) * blk, blk, t->offset + base + (uint64_t)j * blk, QW_FIN_Q8);
            }
            const qw_mat a = mat_of(t, G_Q8, QW_LIN_QKV + VD, D);
            N->qkv = rows(a, 0, QW_LIN_QKV);
            N->z = rows(a, QW_LIN_QKV, VD);
        }
    }
    // ssm_beta_alpha [64][2048] BF16 = [beta 32（tiled）| alpha 32（tiled）] → 裝置映像 [a = alpha 32 | b = beta 32]（grouped）
    g = need(c, 0, G_BF16, 2, NE(D, 2 * QW_LIN_VH), "blk.%d.ssm_beta_alpha.weight", l);
    if (g) {
        const size_t rb = (size_t)D * 2;
        st_tensor *t = dev_new(c, g->name, G_BF16, g->bytes, DEV_ALIGN, 2, 2 * QW_LIN_VH, D);
        if (t) {
            for (int j = 0; j < QW_LIN_VH; j++) {
                p_copy(c, 0, g->off + (uint64_t)(QW_LIN_VH + tv(j)) * rb, rb, t->offset + (uint64_t)j * rb, QW_FIN_BF16);  // a ← alpha
                p_copy(c, 0, g->off + (uint64_t)tv(j) * rb, rb, t->offset + (uint64_t)(QW_LIN_VH + j) * rb, QW_FIN_BF16);  // b ← beta
            }
            const qw_mat a = mat_of(t, G_BF16, 2 * QW_LIN_VH, D);
            N->a = rows(a, 0, QW_LIN_VH);
            N->b = rows(a, QW_LIN_VH, QW_LIN_VH);
        }
    }
    // ssm_out [2048][4096] Q8_0：欄依 tiled 的 V head；每列 32 段 × 136 B（128 欄 = 4 個區塊），段 j ← 段 tv(j)
    g = need(c, 0, G_Q8, 2, NE(VD, D), "blk.%d.ssm_out.weight", l);
    if (g) {
        const uint32_t rb = (uint32_t)q8_row(VD), seg = (uint32_t)q8_row(QW_LIN_DV);
        st_tensor *t = dev_new(c, g->name, G_Q8, g->bytes, DEV_ALIGN, 2, D, VD);
        if (t) {
            for (int j = 0; j < QW_LIN_VH; j++) p_2d(c, 0, g->off + (uint64_t)tv(j) * seg, seg, (uint32_t)D, rb, t->offset + (uint64_t)j * seg, rb, QW_FIN_Q8);
            N->out = mat_of(t, G_Q8, D, VD);
        }
    }
    // ssm_conv1d F32 [8192][4]（ggml ne {4, 8192}）：v 通道（4096 起）每 128 個一塊排回 grouped（記憶體區域）
    g = need(c, 0, G_F32, 2, NE(QW_LIN_CONV, QW_LIN_QKV), "blk.%d.ssm_conv1d.weight", l);
    if (g) {
        float *src = malloc(g->bytes);
        const st_tensor *t = NULL;
        snprintf(nm, sizeof nm, "%s#grouped", g->name);
        float *o = mem_new(c, nm, ST_F32, 2, QW_LIN_QKV, QW_LIN_CONV, g->bytes, &t);
        if (o && rd(c, 0, g->off, src, g->bytes)) {
            const size_t blk = (size_t)QW_LIN_DV * QW_LIN_CONV; // 一個 head 的值數
            memcpy(o, src, (size_t)QK * QW_LIN_CONV * 4);
            for (int j = 0; j < QW_LIN_VH; j++) memcpy(o + (size_t)QK * QW_LIN_CONV + j * blk, src + (size_t)QK * QW_LIN_CONV + tv(j) * blk, blk * 4);
            for (size_t i = 0; i < g->bytes / 4; i++) {
                uint32_t u;
                memcpy(&u, &o[i], 4);
                if (!finite_f32(u)) { fail(c, "%s 有非有限值", g->name); break; }
            }
        }
        drop_cache(c, 0, g->off, g->bytes);
        free(src);
        N->conv1d = t;
    }
    // ssm_a（= −exp(A_log)，即引擎的 A_neg）、ssm_dt.bias：[32]，元素 j ← tv(j)
    static const char *const vn[2] = {"blk.%d.ssm_a", "blk.%d.ssm_dt.bias"};
    for (int k = 0; k < 2; k++) {
        g = need(c, 0, G_F32, 1, NE(QW_LIN_VH), vn[k], l);
        if (!g) break;
        float src[QW_LIN_VH];
        const st_tensor *t = NULL;
        snprintf(nm, sizeof nm, "%s#grouped", g->name);
        float *o = mem_new(c, nm, ST_F32, 1, QW_LIN_VH, 0, sizeof src, &t);
        if (o && rd(c, 0, g->off, src, sizeof src))
            for (int j = 0; j < QW_LIN_VH; j++) {
                o[j] = src[tv(j)];
                uint32_t u;
                memcpy(&u, &o[j], 4);
                if (!finite_f32(u)) fail(c, "%s 有非有限值", g->name);
            }
        drop_cache(c, 0, g->off, g->bytes);
        if (k == 0) N->A_neg = t;
        else N->dt_bias = t;
    }
    N->norm = g_vec(c, 0, QW_LIN_DV, "blk.%d.ssm_norm.weight", l);
}

// QSA attention（主檔第 l 層或 MTP 的 blk.40）
static void attn(gctx *c, int file, int l, qw_attn *A) {
    const int D = QW_HIDDEN;
    A->q = g_mat(c, file, G_Q8, QW_ATT_QH * QW_ATT_HD * 2, D, "blk.%d.attn_q.weight", l);
    A->k = g_mat(c, file, G_Q8, QW_ATT_KVH * QW_ATT_HD, D, "blk.%d.attn_k.weight", l);
    A->v = g_mat(c, file, G_Q8, QW_ATT_KVH * QW_ATT_HD, D, "blk.%d.attn_v.weight", l);
    A->o = g_mat(c, file, G_Q8, D, QW_ATT_QH * QW_ATT_HD, "blk.%d.attn_output.weight", l);
    // indexer：q_proj [512] 與 k_proj [128]（BF16）放成相鄰的 [640]（= Ultra 的 index_qk_proj）
    const qw_gtensor *gq = need(c, file, G_BF16, 2, NE(D, QW_IDX_H * QW_IDX_D), "blk.%d.indexer.q_proj.weight", l);
    const qw_gtensor *gk = need(c, file, G_BF16, 2, NE(D, QW_IDX_D), "blk.%d.indexer.k_proj.weight", l);
    if (gq && gk) {
        char nm[160];
        snprintf(nm, sizeof nm, "blk.%d.indexer.qk_proj.weight", l);
        st_tensor *t = dev_new(c, nm, G_BF16, gq->bytes + gk->bytes, DEV_ALIGN, 2, (QW_IDX_H + 1) * QW_IDX_D, D);
        if (t) {
            p_copy(c, file, gq->off, gq->bytes, t->offset, QW_FIN_BF16);
            p_copy(c, file, gk->off, gk->bytes, t->offset + gq->bytes, QW_FIN_BF16);
            const qw_mat qk = mat_of(t, G_BF16, (QW_IDX_H + 1) * QW_IDX_D, D);
            A->idx_q = rows(qk, 0, QW_IDX_H * QW_IDX_D);
            A->idx_k = rows(qk, QW_IDX_H * QW_IDX_D, QW_IDX_D);
        }
    }
    A->q_norm = g_vec(c, file, QW_ATT_HD, "blk.%d.attn_q_norm.weight", l);
    A->k_norm = g_vec(c, file, QW_ATT_HD, "blk.%d.attn_k_norm.weight", l);
    A->idx_q_norm = g_vec(c, file, QW_IDX_D, "blk.%d.indexer.q_norm.weight", l);
    A->idx_k_norm = g_vec(c, file, QW_IDX_D, "blk.%d.indexer.k_norm.weight", l);
}

// MLP 的 dense 部分：router（F32 → BF16）、shared expert（Q8_0）、shared_expert_gate（F32 → BF16 [1][2048]）
static void mlp(gctx *c, int file, int l, qw_moe *E) {
    const int D = QW_HIDDEN;
    E->router = g_bf16_narrow(c, file, QW_EXPERTS, D, 2, "blk.%d.ffn_gate_inp.weight", l);
    E->sh_gate = g_mat(c, file, G_Q8, QW_SHARED_INTER, D, "blk.%d.ffn_gate_shexp.weight", l);
    E->sh_up = g_mat(c, file, G_Q8, QW_SHARED_INTER, D, "blk.%d.ffn_up_shexp.weight", l);
    E->sh_down = g_mat(c, file, G_Q8, D, QW_SHARED_INTER, "blk.%d.ffn_down_shexp.weight", l);
    E->sh_gate_w = g_bf16_narrow(c, file, 1, D, 1, "blk.%d.ffn_gate_inp_shexp.weight", l);
}

// routed expert：先核對三個 tensor，slab 在所有一般 tensor 之後（expert_slabs）才排
typedef struct {
    const qw_gtensor *gate, *up, *down;
    qw_moe *E;
    int file;
} ex_src;

static void experts_need(gctx *c, int file, int l, qw_moe *E, ex_src *x) {
    const int D = QW_HIDDEN, I = QW_MOE_INTER;
    x->gate = need(c, file, G_Q8, 3, NE(D, I, QW_EXPERTS), "blk.%d.ffn_gate_exps.weight", l);
    x->up = need(c, file, G_Q8, 3, NE(D, I, QW_EXPERTS), "blk.%d.ffn_up_exps.weight", l);
    x->down = need(c, file, G_Q8, 3, NE(I, D, QW_EXPERTS), "blk.%d.ffn_down_exps.weight", l);
    x->E = E;
    x->file = file;
}

// slab（Q8_0，16 KiB 對齊）：[W_gu = gate 512 列 | up 512 列]（各 2176 B）→ dn_off = 2,228,224 起 W_dn 2048 列 × 544 B；共 3,342,336 B
static void expert_slabs(gctx *c, ex_src *xs, int n) {
    if (!c->ok) return;
    st_tensor *t = dev_new(c, "gguf.expert_slabs", G_Q8, (uint64_t)n * QW_EXPERTS * EX_SLAB, SLAB_ALIGN, 1, (int64_t)n * QW_EXPERTS * EX_SLAB, 0);
    if (!t) return;
    t->gq = 0; // 混合內容（目錄定址）
    for (int k = 0; k < n; k++) {
        const ex_src *x = &xs[k];
        x->E->slab = t;
        x->E->sxd = 0;
        for (int e = 0; e < QW_EXPERTS; e++) {
            const uint64_t so = ((uint64_t)k * QW_EXPERTS + e) * EX_SLAB;
            p_copy(c, x->file, x->gate->off + (uint64_t)e * EX_ONE, EX_ONE, t->offset + so, QW_FIN_Q8);
            p_copy(c, x->file, x->up->off + (uint64_t)e * EX_ONE, EX_ONE, t->offset + so + EX_ONE, QW_FIN_Q8);
            p_copy(c, x->file, x->down->off + (uint64_t)e * EX_ONE, EX_ONE, t->offset + so + EX_GU, QW_FIN_Q8);
            x->E->ex[e] = (qw_expert){so, EX_SLAB, EX_GU, SQ_Q8_0, SQ_Q8_0, 0, 0};
        }
    }
}

// ---------------------------------------------------------------- metadata
typedef struct {
    const char *k;
    int64_t v;
} kv_int;

static void want_int(gctx *c, int file, const char *key, int64_t v) {
    int64_t x;
    if (!c->ok) return;
    if (!qw_gguf_int(c->g[file], key, &x)) fail(c, "%s：metadata %s 不存在或不是整數", c->g[file]->path, key);
    else if (x != v) fail(c, "%s：metadata %s = %lld，qwenark 要 %lld", c->g[file]->path, key, (long long)x, (long long)v);
}
static void want_ints(gctx *c, int file, const char *key, const int64_t *v, int n) {
    int64_t x[64];
    if (!c->ok) return;
    const int k = qw_gguf_ints(c->g[file], key, x, 64);
    if (k != n) { fail(c, "%s：metadata %s 不是 %d 個整數的陣列（%d）", c->g[file]->path, key, n, k); return; }
    for (int i = 0; i < n; i++)
        if (x[i] != v[i]) { fail(c, "%s：metadata %s[%d] = %lld，qwenark 要 %lld", c->g[file]->path, key, i, (long long)x[i], (long long)v[i]); return; }
}
static void want_flt(gctx *c, int file, const char *key, double v) {
    double x;
    if (!c->ok) return;
    if (!qw_gguf_flt(c->g[file], key, &x)) fail(c, "%s：metadata %s 不存在或不是浮點數", c->g[file]->path, key);
    else if (x != v) fail(c, "%s：metadata %s = %.9g，qwenark 要 %.9g", c->g[file]->path, key, x, v);
}

// 主檔與 MTP 共同的常數；nblk = block_count（主檔 40、MTP 41）
static void check_meta(gctx *c, int file, int nblk) {
    const qw_gguf *g = c->g[file];
    const char *arch = qw_gguf_str(g, "general.architecture");
    if (!arch || strcmp(arch, "qwen4exp")) { fail(c, "%s：general.architecture 是 %s（要 qwen4exp）", g->path, arch ? arch : "?"); return; }
    static const kv_int k[] = {
        {"qwen4exp.embedding_length", QW_HIDDEN}, {"qwen4exp.attention.head_count", QW_ATT_QH}, {"qwen4exp.attention.head_count_kv", QW_ATT_KVH},
        {"qwen4exp.expert_count", QW_EXPERTS}, {"qwen4exp.expert_used_count", QW_TOPK}, {"qwen4exp.attention.key_length", QW_ATT_HD},
        {"qwen4exp.attention.value_length", QW_ATT_HD}, {"qwen4exp.expert_feed_forward_length", QW_MOE_INTER},
        {"qwen4exp.expert_shared_feed_forward_length", QW_SHARED_INTER}, {"qwen4exp.ssm.conv_kernel", QW_LIN_CONV},
        {"qwen4exp.ssm.state_size", QW_LIN_DK}, {"qwen4exp.ssm.group_count", QW_LIN_KH}, {"qwen4exp.ssm.time_step_rank", QW_LIN_VH},
        {"qwen4exp.ssm.inner_size", QW_LIN_VH * QW_LIN_DV}, {"qwen4exp.full_attention_interval", 4}, {"qwen4exp.rope.dimension_count", QW_ROPE_DIM},
        {"qwen4exp.hyper_connection.count", QW_HC}, {"qwen4exp.hyper_connection.low_rank", QW_HC_LOWRANK},
        {"qwen4exp.attention.indexer.head_count", QW_IDX_H}, {"qwen4exp.attention.indexer.key_length", QW_IDX_D},
        {"qwen4exp.attention.indexer.top_k", QW_IDX_BUDGET}, {"general.quantization_version", 2},
    };
    want_int(c, file, "qwen4exp.block_count", nblk);
    for (size_t i = 0; i < sizeof k / sizeof *k; i++) want_int(c, file, k[i].k, k[i].v);
    want_ints(c, file, "qwen4exp.rope.dimension_sections", (const int64_t[]){11, 11, 10, 0}, 4);
    want_flt(c, file, "qwen4exp.rope.freq_base", 1e7);
    want_flt(c, file, "qwen4exp.attention.layer_norm_rms_epsilon", (double)1e-6f);
    int64_t rec[64], cr[64];
    for (int l = 0; l < nblk; l++) {
        const bool full = l >= QW_LAYERS || l % 4 == 3; // MTP 的 block 40 是 QSA
        rec[l] = !full;
        cr[l] = full ? QW_IDX_CR : 0;
    }
    want_ints(c, file, "qwen4exp.attention.recurrent_layers", rec, nblk);
    want_ints(c, file, "qwen4exp.attention.compress_ratios", cr, nblk);
    const qw_gkv *v = qw_gguf_get(g, "tokenizer.ggml.tokens");
    if (c->ok && (!v || v->type != QW_GV_ARR || v->atype != QW_GV_STR || v->n != QW_VOCAB))
        fail(c, "%s：tokenizer.ggml.tokens 不是 %d 個字串", g->path, QW_VOCAB);
}

// ---------------------------------------------------------------- 分類
typedef enum { GK_OTHER, GK_MAIN, GK_MTP, GK_MMPROJ, GK_PLE } gkind;

static gkind classify(const qw_gguf *g) {
    const char *arch = qw_gguf_str(g, "general.architecture");
    if (!arch) return GK_OTHER;
    if (!strcmp(arch, "clip")) return GK_MMPROJ;
    if (!strcmp(arch, "strata-ple")) return GK_PLE;
    if (strcmp(arch, "qwen4exp")) return GK_OTHER;
    int64_t nb = 0, nn = 0;
    qw_gguf_int(g, "qwen4exp.block_count", &nb);
    qw_gguf_int(g, "qwen4exp.nextn_predict_layers", &nn);
    if (nb == QW_LAYERS && nn == 0 && qw_gguf_find(g, "per_layer_token_embd.weight")) return GK_MAIN;
    if (nn >= 1 && qw_gguf_find(g, "blk.40.nextn.eh_proj.weight")) return GK_MTP;
    return GK_OTHER;
}

static bool ends(const char *s, const char *suf) {
    const size_t a = strlen(s), b = strlen(suf);
    return a >= b && !strcmp(s + a - b, suf);
}

// 目錄裡有 *Ultra.strata：只有同時有 qwen4exp 主檔時才走 GGUF（在 qw_model_open_gguf 報「兩種模型」）；其他（PLE 表的 strata-ple、
// 打不開的 GGUF）照舊走 Ultra，行為不變。沒有 *Ultra.strata：有任何不是 strata-ple 的 *.gguf 就走 GGUF（壞掉的主檔在那裡報確切的原因）
int qw_model_gguf_probe(const char *dir) {
    DIR *d = opendir(dir);
    if (!d) return 0;
    bool ultra = false, main_ = false, other = false;
    char err[256];
    for (struct dirent *de; (de = readdir(d));) {
        if (de->d_name[0] == '.') continue;
        if (ends(de->d_name, "Ultra.strata")) { ultra = true; continue; }
        if (!ends(de->d_name, ".gguf")) continue;
        char p[4096];
        snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        qw_gguf *g = qw_gguf_open(p, err, sizeof err);
        const gkind k = g ? classify(g) : GK_OTHER;
        qw_gguf_close(g);
        main_ |= k == GK_MAIN;
        other |= k != GK_PLE;
    }
    closedir(d);
    return ultra ? main_ : other;
}

// ---------------------------------------------------------------- 計畫的讀回（說明見 model.h）
bool qw_gplan_read(const qw_gplan *pl, const int fds[2], uint64_t dev, void *dst, size_t n) {
    uint8_t *have = calloc(n ? n : 1, 1);
    bool ok = true;
    for (int i = 0; i < pl->np && ok; i++) {
        const qw_gpiece *p = &pl->p[i];
        if (p->kind == QW_PL_CMP) continue;
        const uint64_t h = p->kind == QW_PL_COPY ? 1 : p->height, w = p->kind == QW_PL_COPY ? p->n : p->width;
        const uint64_t dp = p->kind == QW_PL_COPY ? 0 : p->dpitch, sp = p->kind == QW_PL_COPY ? 0 : p->spitch;
        if (p->dev >= dev + n || p->dev + (h - 1) * dp + w <= dev) continue;
        for (uint64_t r = 0; r < h && ok; r++) {
            const uint64_t d0 = p->dev + r * dp, a = d0 > dev ? d0 : dev, b = d0 + w < dev + n ? d0 + w : dev + n;
            if (a >= b) continue;
            const uint64_t so = p->off + r * sp + (a - d0);
            for (uint64_t got = 0; got < b - a;) {
                const ssize_t k = pread(fds[p->file], (char *)dst + (a - dev) + got, b - a - got, (off_t)(so + got));
                if (k <= 0) { ok = false; break; }
                got += (uint64_t)k;
            }
            memset(have + (a - dev), 1, b - a);
        }
    }
    for (size_t i = 0; ok && i < n; i++)
        if (!have[i]) ok = false; // 沒有來源的位元組（對齊的空隙）
    free(have);
    return ok;
}

// ---------------------------------------------------------------- 開檔
static st_file *new_region(const char *path, size_t size, int prot, int maxt) {
    void *map = mmap(NULL, size, prot, MAP_PRIVATE | MAP_ANON | MAP_NORESERVE, -1, 0);
    if (map == MAP_FAILED) return NULL;
    st_file *f = calloc(1, sizeof *f);
    f->path = strdup(path);
    f->fd = -1;
    f->map = map;
    f->size = size;
    f->tensors = calloc((size_t)maxt, sizeof(st_tensor));
    return f;
}
static void add_region(st_model *st, st_file *f) {
    st->files = realloc(st->files, sizeof *st->files * (size_t)(st->nfiles + 1));
    st->files[st->nfiles++] = f;
}

qw_model *qw_model_open_gguf(const char *dir, char *err, size_t errlen) {
    qw_model *m = calloc(1, sizeof *m);
    m->src = QW_SRC_GGUF;
    m->st = calloc(1, sizeof *m->st);
    m->st->dir = strdup(dir);
    gctx c = {.m = m, .err = err, .errlen = errlen, .ok = true, .fd = {-1, -1}};
    const int D = QW_HIDDEN;
    ex_src xs[QW_LAYERS + 1];
    int nx = 0;
    char p[4096];

    // 1. 分類
    DIR *d = opendir(dir);
    if (!d) { fail(&c, "開不了模型目錄 %s", dir); goto out; }
    char *ultra = NULL;
    for (struct dirent *de; c.ok && (de = readdir(d));) {
        if (de->d_name[0] == '.') continue;
        snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        if (ends(de->d_name, "Ultra.strata")) { ultra = strdup(p); continue; }
        if (!ends(de->d_name, ".gguf")) continue;
        qw_gguf *g = qw_gguf_open(p, err, errlen);
        if (!g) { c.ok = false; break; }
        const gkind k = classify(g);
        if (k == GK_MAIN || k == GK_MTP) {
            const int f = k == GK_MTP;
            if (c.g[f]) { fail(&c, "%s 裡有不只一個 GGUF %s（%s、%s）", dir, f ? "MTP" : "主檔", c.g[f]->path, g->path); qw_gguf_close(g); break; }
            c.g[f] = g;
        } else {
            if (k == GK_OTHER) fail(&c, "%s：不認得的 GGUF（architecture %s）", p, qw_gguf_str(g, "general.architecture") ? qw_gguf_str(g, "general.architecture") : "?");
            if (k == GK_MMPROJ && c.ok) { // vision encoder（只驗證，不載入）
                if (m->vis) fail(&c, "%s 裡有不只一個 mmproj（%s、%s）", dir, m->vis->path, p);
                else if (!(m->vis = qw_vis_open_gguf(g, err, errlen))) c.ok = false;
            }
            qw_gguf_close(g); // mmproj（已驗證，路徑在 m->vis）、strata-ple：不留著
        }
    }
    closedir(d);
    if (c.ok && ultra) fail(&c, "%s 裡同時有 Ultra（%s）與 GGUF 主檔：一個目錄只放一種模型", dir, ultra);
    free(ultra);
    if (c.ok && !c.g[0]) fail(&c, "%s 裡沒有 qwen4exp 的 GGUF 主檔", dir);
    if (!c.ok) goto out;
    m->gg = c.g[0];
    m->gg_mtp = c.g[1];
    m->gguf_path = strdup(c.g[0]->path);
    m->gguf_mtp_path = c.g[1] ? strdup(c.g[1]->path) : NULL;
    for (int f = 0; f < 2; f++) {
        if (!c.g[f]) continue;
        c.used[f] = calloc((size_t)c.g[f]->nt + 1, 1);
        if ((c.fd[f] = open(c.g[f]->path, O_RDONLY | O_CLOEXEC)) < 0) { fail(&c, "開不了 %s", c.g[f]->path); goto out; }
    }

    // 2. metadata
    check_meta(&c, 0, QW_LAYERS);
    want_ints(&c, 0, "qwen4exp.ple.layers", (const int64_t[]){QW_PLE_LAYER}, 1);
    want_int(&c, 0, "qwen4exp.ple.ngram_size", 3);
    want_int(&c, 0, "qwen4exp.ple.heads_per_ngram", 8);
    want_int(&c, 0, "qwen4exp.ple.conv_kernel", QW_PLE_CONV);
    want_int(&c, 0, "qwen4exp.embedding_length_per_layer_input", QW_PLE_DIM);
    int64_t eos = -1;
    if (c.ok && !qw_gguf_int(c.g[0], "qwen4exp.ple.eos_token_id", &eos)) fail(&c, "沒有 qwen4exp.ple.eos_token_id");
    m->eos_id = (int)eos;
    int64_t bos = -1;
    m->bos_id = qw_gguf_int(c.g[0], "tokenizer.ggml.bos_token_id", &bos) ? (int)bos : -1;
    if (c.g[1]) {
        check_meta(&c, 1, QW_LAYERS + 1);
        want_int(&c, 1, "qwen4exp.nextn_predict_layers", 1);
    }
    if (!c.ok) goto out;

    // 3. 區域：裝置映像（PROT_NONE 保留，大小先抓上限：兩個檔的 tensor 合計 + 對齊）、記憶體區域
    uint64_t cap = 0;
    for (int f = 0; f < 2; f++)
        for (int i = 0; c.g[f] && i < c.g[f]->nt; i++) cap += up_to(c.g[f]->t[i].bytes, DEV_ALIGN) + DEV_ALIGN;
    cap = up_to(cap + 4 * SLAB_ALIGN, 1 << 21);
    c.dev = new_region("(GGUF 裝置映像)", cap, PROT_NONE, DEV_MAXT);
    c.mem = new_region("(GGUF 前處理)", GMEM_CAP, PROT_READ | PROT_WRITE, MEM_MAXT);
    if (!c.dev || !c.mem) { fail(&c, "保留位址 / 配置前處理記憶體失敗"); goto out; }
    add_region(m->st, c.dev);
    add_region(m->st, c.mem);
    c.pl = m->plan = calloc(1, sizeof *m->plan);
    c.pl->path[0] = strdup(c.g[0]->path);
    c.pl->path[1] = c.g[1] ? strdup(c.g[1]->path) : NULL;
    c.pl->region = c.dev;
    m->mem = c.mem;

    // 4. 主檔：一般 tensor
    m->embed = g_mat(&c, 0, G_Q8, QW_VOCAB, D, "token_embd.weight");
    m->lm_head = g_mat(&c, 0, G_Q8, QW_VOCAB, D, "output.weight");
    hyper(&c, 0, &m->mixer, false, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight");
    for (int l = 0; l < QW_LAYERS && c.ok; l++) {
        qw_layer *L = &m->layers[l];
        char a[96], b[96], u[96];
        L->full_attn = l % 4 == 3;
        snprintf(a, sizeof a, "blk.%d.hc_attn_norm.weight", l);
        snprintf(b, sizeof b, "blk.%d.hc_attn_down_inject.weight", l);
        snprintf(u, sizeof u, "blk.%d.hc_attn_up.weight", l);
        hyper(&c, 0, &L->attn_hc, true, a, b, u);
        snprintf(a, sizeof a, "blk.%d.hc_ffn_norm.weight", l);
        snprintf(b, sizeof b, "blk.%d.hc_ffn_down_inject.weight", l);
        snprintf(u, sizeof u, "blk.%d.hc_ffn_up.weight", l);
        hyper(&c, 0, &L->mlp_hc, true, a, b, u);
        if (L->full_attn) attn(&c, 0, l, &L->att);
        else deltanet(&c, l, &L->lin);
        mlp(&c, 0, l, &L->moe);
        experts_need(&c, 0, l, &L->moe, &xs[nx++]);
        L->has_ple = l == QW_PLE_LAYER;
        if (L->has_ple) {
            qw_ple *P = &L->ple;
            P->key = g_mat(&c, 0, G_Q8, QW_HCD, D, "blk.%d.ple_key.weight", l);
            P->value = g_mat(&c, 0, G_Q8, D, QW_PLE_HEADS * QW_PLE_DIM, "blk.%d.ple_value.weight", l);
            P->norm_key = g_vec(&c, 0, QW_HCD, "blk.%d.ple_norm_key.weight", l);
            P->norm_query = g_vec(&c, 0, QW_HCD, "blk.%d.ple_norm_query.weight", l);
            P->norm_conv = g_vec(&c, 0, QW_HCD, "blk.%d.ple_norm_conv.weight", l);
            // ple_conv1d BF16 [8192][4] → F32（逐值放寬，無損）
            const qw_gtensor *g = need(&c, 0, G_BF16, 2, NE(QW_PLE_CONV, QW_HCD), "blk.%d.ple_conv1d.weight", l);
            if (g) {
                const size_t n = (size_t)QW_HCD * QW_PLE_CONV;
                uint16_t *src = malloc(n * 2);
                const st_tensor *t = NULL;
                snprintf(a, sizeof a, "%s#f32", g->name);
                uint32_t *o = mem_new(&c, a, ST_F32, 2, QW_HCD, QW_PLE_CONV, n * 4, &t);
                if (o && rd(&c, 0, g->off, src, n * 2))
                    for (size_t i = 0; i < n; i++) {
                        o[i] = (uint32_t)src[i] << 16;
                        if (!finite_f32(o[i])) { fail(&c, "%s 有非有限值", g->name); break; }
                    }
                drop_cache(&c, 0, g->off, g->bytes);
                free(src);
                P->conv1d = t;
            }
        }
    }

    // 5. PLE 表（主檔裡，不進裝置映像：引擎自己讀進另一塊裝置記憶體）
    {
        const qw_gtensor *g = need(&c, 0, G_Q8, 2, NE(QW_PLE_DIM, 160003584), "per_layer_token_embd.weight");
        qw_ple_tab *P = &m->ple_tab;
        if (g) {
            P->type = G_Q8;
            P->dim = QW_PLE_DIM;
            P->rows = g->ne[1];
            P->row_bytes = q8_row(QW_PLE_DIM);
            P->off = g->off;
            P->len = g->bytes;
            int64_t mult[4], ho[17], hv[17];
            if (qw_gguf_ints(c.g[0], "qwen4exp.ple.layer_multipliers", mult, 4) != 3 || qw_gguf_ints(c.g[0], "qwen4exp.ple.head_offsets", ho, 17) != 16 ||
                qw_gguf_ints(c.g[0], "qwen4exp.ple.head_vocab_sizes", hv, 17) != 16)
                fail(&c, "PLE：metadata 缺少 layer_multipliers（3）/ head_offsets（16）/ head_vocab_sizes（16）");
            int64_t acc = 0;
            for (int h = 0; c.ok && h < 16; h++) {
                if (ho[h] != acc || hv[h] <= 0) fail(&c, "PLE：head_offsets[%d] = %lld 不等於前面 head_vocab_sizes 的和 %lld", h, (long long)ho[h], (long long)acc);
                acc += hv[h];
            }
            if (c.ok && (uint64_t)acc > P->rows) fail(&c, "PLE：雜湊用到 %lld 列，表只有 %llu 列", (long long)acc, (unsigned long long)P->rows);
            if (c.ok) {
                memcpy(P->mult, mult, sizeof P->mult);
                memcpy(P->head_off, ho, sizeof P->head_off);
                memcpy(P->head_vocab, hv, sizeof P->head_vocab);
                m->ple_pad_rows = (int)(P->rows - (uint64_t)acc);
                const uint64_t pg = (uint64_t)getpagesize(), lo = P->off / pg * pg;
                void *map = mmap(NULL, P->off + P->len - lo, PROT_READ, MAP_SHARED, c.fd[0], (off_t)lo);
                if (map == MAP_FAILED) fail(&c, "PLE：mmap 失敗");
                else {
                    madvise(map, P->off + P->len - lo, MADV_RANDOM);
                    P->map_base = map;
                    P->map_len = P->off + P->len - lo;
                    P->tab = (const uint8_t *)map + (P->off - lo);
                    P->path = strdup(c.g[0]->path);
                }
            }
        }
    }

    // 6. MTP（可選）：blk.40 的 QSA + MoE、nextn.*；token_embd / output 與主檔相同（載入時全量比對，不另外載）
    if (c.g[1]) {
        qw_layer *L = &m->mtp;
        const int l = MTP_LAYER;
        char a[96], b[96], u[96];
        L->full_attn = true;
        snprintf(a, sizeof a, "blk.%d.hc_attn_norm.weight", l);
        snprintf(b, sizeof b, "blk.%d.hc_attn_down_inject.weight", l);
        snprintf(u, sizeof u, "blk.%d.hc_attn_up.weight", l);
        hyper(&c, 1, &L->attn_hc, true, a, b, u);
        snprintf(a, sizeof a, "blk.%d.hc_ffn_norm.weight", l);
        snprintf(b, sizeof b, "blk.%d.hc_ffn_down_inject.weight", l);
        snprintf(u, sizeof u, "blk.%d.hc_ffn_up.weight", l);
        hyper(&c, 1, &L->mlp_hc, true, a, b, u);
        attn(&c, 1, l, &L->att);
        mlp(&c, 1, l, &L->moe);
        experts_need(&c, 1, l, &L->moe, &xs[nx++]);
        snprintf(a, sizeof a, "blk.%d.nextn.hc_head_norm.weight", l);
        snprintf(b, sizeof b, "blk.%d.nextn.hc_head_down.weight", l);
        snprintf(u, sizeof u, "blk.%d.nextn.hc_head_up.weight", l);
        hyper(&c, 1, &m->mtp_mixer, false, a, b, u);
        m->mtp_norm_emb = g_vec(&c, 1, D, "blk.%d.nextn.enorm.weight", l);
        m->mtp_norm_hidden = g_vec(&c, 1, QW_HCD, "blk.%d.nextn.hnorm.weight", l);
        // eh_proj [2048][4096] Q8_0 = 每列 [fc_embedding 2048 欄 | fc_hidden 2048 欄] → 兩塊連續的 [2048][2048]（每列各 64 個區塊，無損）
        const qw_gtensor *g = need(&c, 1, G_Q8, 2, NE(2 * D, D), "blk.%d.nextn.eh_proj.weight", l);
        if (g) {
            const uint32_t half = (uint32_t)q8_row(D);
            st_tensor *t = dev_new(&c, g->name, G_Q8, g->bytes, DEV_ALIGN, 2, 2 * D, D);
            if (t) {
                p_2d(&c, 1, g->off, half, (uint32_t)D, 2 * half, t->offset, half, QW_FIN_Q8);
                p_2d(&c, 1, g->off + half, half, (uint32_t)D, 2 * half, t->offset + (uint64_t)D * half, half, QW_FIN_Q8);
                const qw_mat eh = mat_of(t, G_Q8, 2 * D, D);
                m->mtp_fc_emb = rows(eh, 0, D);
                m->mtp_fc_hidden = rows(eh, D, D);
            }
        }
        static const char *const dup[2] = {"token_embd.weight", "output.weight"};
        const qw_mat *mainm[2] = {&m->embed, &m->lm_head};
        for (int k = 0; k < 2 && c.ok; k++) {
            const qw_gtensor *gd = need(&c, 1, G_Q8, 2, NE(D, QW_VOCAB), "%s", dup[k]);
            if (gd) p_cmp(&c, 1, gd->off, gd->bytes, mainm[k]->t->offset);
        }
        m->has_mtp = c.ok;
    }

    // 7. routed expert 的 slab（所有一般 tensor 之後）
    expert_slabs(&c, xs, nx);

    // 8. 白名單：每個 tensor 都要剛好用到一次
    for (int f = 0; f < 2 && c.ok; f++)
        for (int i = 0; c.g[f] && i < c.g[f]->nt; i++)
            if (!c.used[f][i]) { fail(&c, "%s：多出 qwenark 不認得的 tensor %s", c.g[f]->path, c.g[f]->t[i].name); break; }
    if (c.ok) {
        static const int want_nt[2] = {882, 32};
        for (int f = 0; f < 2; f++)
            if (c.g[f] && c.g[f]->nt != want_nt[f]) fail(&c, "%s：tensor 數 %d（要 %d）", c.g[f]->path, c.g[f]->nt, want_nt[f]);
    }
    if (c.ok) { // 裝置映像的實際大小；記憶體區域多出來的還回去並設成唯讀
        c.pl->dev_bytes = up_to(c.pl->dev_bytes, DEV_ALIGN);
        const size_t pg = (size_t)getpagesize(), dkeep = up_to(c.pl->dev_bytes, pg);
        if (c.pl->dev_bytes > c.dev->size) fail(&c, "裝置映像超過保留的位址（%llu > %zu）", (unsigned long long)c.pl->dev_bytes, c.dev->size);
        else if (dkeep < c.dev->size) { munmap((char *)c.dev->map + dkeep, c.dev->size - dkeep); c.dev->size = dkeep; }
        const size_t keep = up_to(c.mem_used, 16384);
        if (keep < c.mem->size) { munmap((char *)c.mem->map + keep, c.mem->size - keep); c.mem->size = keep; }
        mprotect(c.mem->map, c.mem->size, PROT_READ);
    }
out:
    for (int f = 0; f < 2; f++) { free(c.used[f]); if (c.fd[f] >= 0) close(c.fd[f]); }
    if (!c.ok) {
        if (!m->gg) for (int f = 0; f < 2; f++) qw_gguf_close(c.g[f]);
        qw_model_close_gguf(m);
        return NULL;
    }
    return m;
}

void qw_model_close_gguf(qw_model *m) {
    if (!m) return;
    st_model_close(m->st);
    qw_gguf_close(m->gg);
    qw_gguf_close(m->gg_mtp);
    qw_gguf_ple_close(&m->ple_tab);
    qw_vis_close(m->vis); // qwenark
    if (m->plan) { free(m->plan->p); free(m->plan->path[0]); free(m->plan->path[1]); free(m->plan); }
    free(m->gguf_path);
    free(m->gguf_mtp_path);
    free(m);
}
