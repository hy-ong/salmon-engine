// qwenark: imported from qwental v1.8.0 (src/gguf.c, tag v1.8.0 = 7ca8eec). Changes for qwenark are marked "qwenark:".
// qwenark: GGUF 讀取（說明見 gguf.h）
#include "gguf.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

bool sm_ggml_block(int type, int *qb, int *bb) {
    static const struct { int t, qb, bb; } tab[] = {
        {0, 1, 4},     {1, 1, 2},     {30, 1, 2},    {2, 32, 18},   {3, 32, 20},   {6, 32, 22},   {7, 32, 24},
        {8, 32, 34},   {10, 256, 84}, {11, 256, 110}, {12, 256, 144}, {13, 256, 176}, {14, 256, 210}, {16, 256, 66},
        {17, 256, 74}, {18, 256, 98}, {19, 256, 50}, {20, 32, 18},  {21, 256, 110}, {22, 256, 82}, {23, 256, 136},
        {29, 256, 56}, {42, 64, 18},
    };
    for (size_t i = 0; i < sizeof tab / sizeof *tab; i++)
        if (tab[i].t == type) { *qb = tab[i].qb; *bb = tab[i].bb; return true; }
    return false;
}

const char *sm_ggml_name(int type) {
    switch (type) {
    case 0: return "F32"; case 1: return "F16"; case 30: return "BF16"; case 2: return "Q4_0"; case 3: return "Q4_1";
    case 6: return "Q5_0"; case 7: return "Q5_1"; case 8: return "Q8_0"; case 10: return "Q2_K"; case 11: return "Q3_K";
    case 12: return "Q4_K"; case 13: return "Q5_K"; case 14: return "Q6_K"; case 16: return "IQ2_XXS"; case 17: return "IQ2_XS";
    case 18: return "IQ3_XXS"; case 19: return "IQ1_S"; case 20: return "IQ4_NL"; case 21: return "IQ3_S"; case 22: return "IQ2_S";
    case 23: return "IQ4_XS"; case 29: return "IQ1_M"; case 42: return "Q2_0(42)";
    default: return "?";
    }
}

// ---- 解析
typedef struct {
    char *name;
    uint32_t nd, type;
    uint64_t dims[4], off; // off：相對於資料區
} gtensor;

typedef struct {
    char *path;
    int fd;
    uint64_t fsize, data0;
    gtensor *t;
    int nt;
    // PLE 的常數（metadata 的 <arch>.ple.*）：MLX 目錄是 I64 tensor；沒有 MLX 目錄時由這裡補上
    int64_t ple_meta[3][16];
    int ple_meta_n[3], ple_layer;
} gfile;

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

// PLE 常數的 metadata 名稱（後綴）
static const char *const ple_meta_key[3] = {".ple.layer_multipliers", ".ple.head_offsets", ".ple.head_vocab_sizes"};
static bool key_ends(const char *k, const char *suf) {
    const size_t a = strlen(k), b = strlen(suf);
    return a > b && !strcmp(k + a - b, suf);
}
// 整數陣列（最多 cap 個）讀進 dst；型別不是整數陣列或太長時回傳 false（呼叫端改成略過）
static bool rd_intarr(FILE *f, int64_t *dst, int cap, int *n_out) {
    const off_t at0 = ftello(f);
    uint32_t at;
    uint64_t n;
    if (!rdn(f, &at, 4) || !rdn(f, &n, 8) || n > (uint64_t)cap || !(at == 4 || at == 5 || at == 10 || at == 11)) {
        fseeko(f, at0, SEEK_SET);
        return false;
    }
    for (uint64_t i = 0; i < n; i++) {
        if (at == 4 || at == 5) {
            uint32_t v;
            if (!rdn(f, &v, 4)) return false;
            dst[i] = at == 5 ? (int64_t)(int32_t)v : (int64_t)v;
        } else if (!rdn(f, &dst[i], 8))
            return false;
    }
    *n_out = (int)n;
    return true;
}

static bool gparse(const char *path, gfile *g, char *err, size_t errlen) {
    memset(g, 0, sizeof *g);
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(err, errlen, "GGUF：開不了 %s", path); return false; }
    char magic[4];
    uint32_t ver, align = 32;
    uint64_t nt, nkv;
    if (!rdn(f, magic, 4) || memcmp(magic, "GGUF", 4) || !rdn(f, &ver, 4) || !rdn(f, &nt, 8) || !rdn(f, &nkv, 8) || ver < 2) {
        fclose(f);
        snprintf(err, errlen, "GGUF：%s 不是 GGUF v2+", path);
        return false;
    }
    for (uint64_t i = 0; i < nkv; i++) {
        char *k = rstr(f);
        uint32_t t;
        if (!k || !rdn(f, &t, 4)) { free(k); fclose(f); snprintf(err, errlen, "GGUF：%s 的 metadata 壞掉", path); return false; }
        bool done = false;
        for (int q = 0; q < 3 && t == 9 && !done; q++)
            if (key_ends(k, ple_meta_key[q])) done = rd_intarr(f, g->ple_meta[q], 16, &g->ple_meta_n[q]);
        if (t == 9 && key_ends(k, ".ple.layers")) {
            int64_t l[16];
            int n = 0;
            if ((done = rd_intarr(f, l, 16, &n)) && n == 1) g->ple_layer = (int)l[0];
        }
        if (!done && !skipv(f, t, &align, k)) { free(k); fclose(f); snprintf(err, errlen, "GGUF：%s 的 metadata 壞掉", path); return false; }
        free(k);
    }
    g->t = calloc(nt, sizeof *g->t);
    g->nt = (int)nt;
    for (uint64_t i = 0; i < nt; i++) {
        gtensor *t = &g->t[i];
        t->name = rstr(f);
        if (!t->name || !rdn(f, &t->nd, 4) || t->nd > 4) { fclose(f); snprintf(err, errlen, "GGUF：%s 的 tensor 表壞掉", path); return false; }
        for (uint32_t d = 0; d < t->nd; d++) if (!rdn(f, &t->dims[d], 8)) { fclose(f); return false; }
        if (!rdn(f, &t->type, 4) || !rdn(f, &t->off, 8)) { fclose(f); return false; }
    }
    g->data0 = ((uint64_t)ftello(f) + align - 1) / align * align;
    fclose(f);
    g->path = strdup(path);
    g->fd = open(path, O_RDONLY);
    struct stat sb;
    if (g->fd < 0 || fstat(g->fd, &sb)) { snprintf(err, errlen, "GGUF：開不了 %s", path); return false; }
    g->fsize = (uint64_t)sb.st_size;
    return true;
}

static uint64_t tbytes(const gtensor *t) {
    int qb, bb;
    if (!sm_ggml_block((int)t->type, &qb, &bb)) return 0;
    uint64_t rows = 1;
    for (uint32_t d = 1; d < t->nd; d++) rows *= t->dims[d];
    return rows * (t->dims[0] / (uint64_t)qb) * (uint64_t)bb;
}

// ---- qwenark: Strata 的 PLE n-gram 表（獨立 GGUF，arch strata-ple）
bool sm_gguf_ple_open(const char *path, sm_ple_tab *o, char *err, size_t errlen) {
    memset(o, 0, sizeof *o);
    gfile g;
    if (!gparse(path, &g, err, errlen)) return false;
    bool ok = false;
    const gtensor *t = NULL;
    for (int k = 0; k < g.nt; k++)
        if (!strcmp(g.t[k].name, "per_layer_token_embd.weight")) t = &g.t[k];
    int qb = 0, bb = 0;
    if (!t) { snprintf(err, errlen, "PLE：%s 裡沒有 per_layer_token_embd.weight", path); goto out; }
    if (t->nd != 2 || !sm_ggml_block((int)t->type, &qb, &bb) || t->dims[0] % (uint64_t)qb) {
        snprintf(err, errlen, "PLE：per_layer_token_embd.weight 的形狀或格式不支援（%s）", sm_ggml_name((int)t->type));
        goto out;
    }
    if (g.ple_meta_n[0] != 3 || g.ple_meta_n[1] != 16 || g.ple_meta_n[2] != 16) {
        snprintf(err, errlen, "PLE：%s 缺少 ple.layer_multipliers（3）/ head_offsets（16）/ head_vocab_sizes（16）", path);
        goto out;
    }
    o->type = (int)t->type;
    o->dim = (int)t->dims[0];
    o->rows = t->dims[1];
    o->row_bytes = (size_t)(t->dims[0] / (uint64_t)qb * (uint64_t)bb);
    o->off = g.data0 + t->off;
    o->len = tbytes(t);
    if (o->off + o->len > g.fsize) { snprintf(err, errlen, "PLE：表超出檔案範圍（檔案被截斷？）"); goto out; }
    memcpy(o->mult, g.ple_meta[0], sizeof o->mult);
    memcpy(o->head_off, g.ple_meta[1], sizeof o->head_off);
    memcpy(o->head_vocab, g.ple_meta[2], sizeof o->head_vocab);
    if ((uint64_t)(o->head_off[15] + o->head_vocab[15]) != o->rows) {
        snprintf(err, errlen, "PLE：head_offsets + head_vocab_sizes（%lld）與表的列數 %llu 不符", (long long)(o->head_off[15] + o->head_vocab[15]),
                 (unsigned long long)o->rows);
        goto out;
    }
    { // CPU 抽查用的 mmap（隨機讀幾列：不要預讀）
        const uint64_t pg = (uint64_t)getpagesize(), lo = o->off / pg * pg;
        void *map = mmap(NULL, o->off + o->len - lo, PROT_READ, MAP_SHARED, g.fd, (off_t)lo);
        if (map == MAP_FAILED) { snprintf(err, errlen, "PLE：mmap 失敗"); goto out; }
        madvise(map, o->off + o->len - lo, MADV_RANDOM);
        o->map_base = map;
        o->map_len = o->off + o->len - lo;
        o->tab = (const uint8_t *)map + (o->off - lo);
    }
    o->path = strdup(path);
    ok = true;
out:
    for (int k = 0; k < g.nt; k++) free(g.t[k].name);
    free(g.t);
    free(g.path);
    if (g.fd >= 0) close(g.fd);
    return ok;
}

void sm_gguf_ple_close(sm_ple_tab *o) {
    if (o->map_base) munmap(o->map_base, o->map_len);
    free(o->path);
    memset(o, 0, sizeof *o);
}

// ---------------------------------------------------------------- qwenark: metadata / tensor 表的傾印（tools/ggufload.c 用）
static const char *gtype_name(uint32_t t) {
    static const char *const n[] = {"u8", "i8", "u16", "i16", "u32", "i32", "f32", "bool", "str", "arr", "u64", "i64", "f64"};
    return t <= 12 ? n[t] : "?";
}
static bool print_scalar(FILE *f, uint32_t t, FILE *out) {
    static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (t > 12 || t == 8 || t == 9) return false;
    unsigned char b[8] = {0};
    if (!rdn(f, b, (size_t)sz[t])) return false;
    switch (t) {
    case 0: fprintf(out, "%u", b[0]); break;
    case 1: fprintf(out, "%d", (int8_t)b[0]); break;
    case 2: { uint16_t v; memcpy(&v, b, 2); fprintf(out, "%u", v); break; }
    case 3: { int16_t v; memcpy(&v, b, 2); fprintf(out, "%d", v); break; }
    case 4: { uint32_t v; memcpy(&v, b, 4); fprintf(out, "%u", v); break; }
    case 5: { int32_t v; memcpy(&v, b, 4); fprintf(out, "%d", v); break; }
    case 6: { float v; memcpy(&v, b, 4); fprintf(out, "%g", v); break; }
    case 7: fprintf(out, "%s", b[0] ? "true" : "false"); break;
    case 10: { uint64_t v; memcpy(&v, b, 8); fprintf(out, "%llu", (unsigned long long)v); break; }
    case 11: { int64_t v; memcpy(&v, b, 8); fprintf(out, "%lld", (long long)v); break; }
    case 12: { double v; memcpy(&v, b, 8); fprintf(out, "%g", v); break; }
    }
    return true;
}
static void print_str(const char *s, FILE *out, size_t maxn) {
    fputc('"', out);
    size_t i = 0;
    for (; s[i] && i < maxn; i++) {
        const unsigned char c = (unsigned char)s[i];
        if (c == '\n') fputs("\\n", out);
        else if (c == '"' || c == '\\') { fputc('\\', out); fputc(c, out); }
        else if (c < 0x20) fprintf(out, "\\x%02x", c);
        else fputc(c, out);
    }
    fputc('"', out);
    if (s[i]) fprintf(out, "…（共 %zu bytes）", strlen(s));
}

bool sm_gguf_dump(const char *path, FILE *out, bool tensors, char *err, size_t errlen) {
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(err, errlen, "GGUF：開不了 %s", path); return false; }
    char magic[4];
    uint32_t ver;
    uint64_t nt, nkv;
    if (!rdn(f, magic, 4) || memcmp(magic, "GGUF", 4) || !rdn(f, &ver, 4) || !rdn(f, &nt, 8) || !rdn(f, &nkv, 8)) {
        fclose(f);
        snprintf(err, errlen, "GGUF：%s 不是 GGUF", path);
        return false;
    }
    fprintf(out, "## %s\nGGUF v%u：%llu 個 metadata、%llu 個 tensor\n", path, ver, (unsigned long long)nkv, (unsigned long long)nt);
    bool ok = true;
    for (uint64_t i = 0; i < nkv && ok; i++) {
        char *k = rstr(f);
        uint32_t t;
        if (!k || !rdn(f, &t, 4)) { free(k); ok = false; break; }
        fprintf(out, "  %-48s %-4s ", k, gtype_name(t));
        if (t == 8) {
            char *v = rstr(f);
            if (!v) ok = false;
            else print_str(v, out, 96);
            free(v);
        } else if (t == 9) {
            uint32_t at;
            uint64_t n;
            if (!rdn(f, &at, 4) || !rdn(f, &n, 8)) { ok = false; free(k); break; }
            fprintf(out, "[%s × %llu]", gtype_name(at), (unsigned long long)n);
            if (at == 8) {
                for (uint64_t j = 0; j < n && ok; j++) {
                    char *v = rstr(f);
                    if (!v) { ok = false; break; }
                    if (j < 3) { fputs(j ? ", " : " ", out); print_str(v, out, 24); }
                    free(v);
                }
                if (n > 3) fputs(", …", out);
            } else {
                for (uint64_t j = 0; j < n && ok; j++) {
                    if (j < 16) {
                        fputs(j ? ", " : " ", out);
                        ok = print_scalar(f, at, out);
                    } else {
                        static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
                        if (at > 12 || !sz[at] || fseeko(f, (off_t)((n - j) * (uint64_t)sz[at]), SEEK_CUR)) ok = false;
                        fputs(", …", out);
                        break;
                    }
                }
            }
        } else ok = print_scalar(f, t, out);
        fputc('\n', out);
        free(k);
    }
    if (!ok) { fclose(f); snprintf(err, errlen, "GGUF：%s 的 metadata 壞掉", path); return false; }
    uint64_t by_type[64] = {0}, cnt[64] = {0}, total = 0;
    for (uint64_t i = 0; i < nt; i++) {
        gtensor t = {0};
        t.name = rstr(f);
        if (!t.name || !rdn(f, &t.nd, 4) || t.nd > 4) { free(t.name); ok = false; break; }
        for (uint32_t d = 0; d < t.nd; d++) if (!rdn(f, &t.dims[d], 8)) ok = false;
        if (!ok || !rdn(f, &t.type, 4) || !rdn(f, &t.off, 8)) { free(t.name); ok = false; break; }
        const uint64_t b = tbytes(&t);
        total += b;
        if (t.type < 64) { by_type[t.type] += b; cnt[t.type]++; }
        if (tensors) {
            fprintf(out, "  T %-56s %-8s [", t.name, sm_ggml_name((int)t.type));
            for (uint32_t d = 0; d < t.nd; d++) fprintf(out, "%s%llu", d ? ", " : "", (unsigned long long)t.dims[d]);
            fprintf(out, "] %.2f MB @%llu\n", b / 1e6, (unsigned long long)t.off);
        }
        free(t.name);
    }
    fclose(f);
    if (!ok) { snprintf(err, errlen, "GGUF：%s 的 tensor 表壞掉", path); return false; }
    fprintf(out, "tensor 依格式：");
    for (int t = 0; t < 64; t++)
        if (cnt[t]) fprintf(out, " %s×%llu（%.2f GB）", sm_ggml_name(t), (unsigned long long)cnt[t], by_type[t] / 1e9);
    fprintf(out, "；合計 %.2f GB\n", total / 1e9);
    return true;
}

// ---------------------------------------------------------------- qwenark: 通用 GGUF 讀取（說明見 gguf.h）
static const int gv_size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

static void gkv_free(sm_gkv *k) {
    if (k->type == SM_GV_ARR && k->atype == SM_GV_STR && k->arr)
        for (uint64_t j = 0; j < k->n; j++) free(((char **)k->arr)[j]);
    free(k->arr);
    free(k->s);
    free(k->key);
}

// 讀一個純量（type 不是字串 / 陣列）進 k
static bool rd_scalar(FILE *f, uint32_t t, sm_gkv *k) {
    unsigned char b[8] = {0};
    if (t > SM_GV_F64 || !gv_size[t] || !rdn(f, b, (size_t)gv_size[t])) return false;
    switch (t) {
    case SM_GV_U8: k->u = b[0]; k->i = b[0]; break;
    case SM_GV_I8: k->i = (int8_t)b[0]; k->u = (uint64_t)k->i; break;
    case SM_GV_BOOL: if (b[0] > 1) return false; k->u = b[0]; k->i = b[0]; break;
    case SM_GV_U16: { uint16_t v; memcpy(&v, b, 2); k->u = v; k->i = v; break; }
    case SM_GV_I16: { int16_t v; memcpy(&v, b, 2); k->i = v; k->u = (uint64_t)v; break; }
    case SM_GV_U32: { uint32_t v; memcpy(&v, b, 4); k->u = v; k->i = v; break; }
    case SM_GV_I32: { int32_t v; memcpy(&v, b, 4); k->i = v; k->u = (uint64_t)v; break; }
    case SM_GV_U64: { uint64_t v; memcpy(&v, b, 8); k->u = v; k->i = (int64_t)v; break; }
    case SM_GV_I64: { int64_t v; memcpy(&v, b, 8); k->i = v; k->u = (uint64_t)v; break; }
    case SM_GV_F32: { float v; memcpy(&v, b, 4); k->f = v; break; }
    case SM_GV_F64: { double v; memcpy(&v, b, 8); k->f = v; break; }
    }
    return true;
}

static int cmp_goff(const void *a, const void *b) {
    const sm_gtensor *x = *(const sm_gtensor *const *)a, *y = *(const sm_gtensor *const *)b;
    return x->off < y->off ? -1 : x->off > y->off;
}
static int cmp_str(const void *a, const void *b) { return strcmp(*(const char *const *)a, *(const char *const *)b); }

sm_gguf *sm_gguf_open(const char *path, char *err, size_t errlen) {
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(err, errlen, "GGUF：開不了 %s", path); return NULL; }
    sm_gguf *g = calloc(1, sizeof *g);
    g->path = strdup(path);
    g->align = 32;
    char magic[4];
    uint64_t nt = 0, nkv = 0;
    const char *why = NULL;
    char **names = NULL;
    const sm_gtensor **byoff = NULL;
    struct stat sb;
    if (fstat(fileno(f), &sb)) { why = "fstat 失敗"; goto bad; }
    g->fsize = (uint64_t)sb.st_size;
    if (!rdn(f, magic, 4) || memcmp(magic, "GGUF", 4)) { why = "magic 不是 GGUF"; goto bad; }
    if (!rdn(f, &g->version, 4) || g->version < 2 || g->version > 3) { why = "版本不是 2 或 3"; goto bad; }
    if (!rdn(f, &nt, 8) || !rdn(f, &nkv, 8) || nt > (1u << 20) || nkv > (1u << 20)) { why = "tensor / metadata 數量不合理"; goto bad; }
    g->kv = calloc(nkv ? nkv : 1, sizeof *g->kv);
    for (uint64_t i = 0; i < nkv; i++) {
        sm_gkv *k = &g->kv[g->nkv++];
        if (!(k->key = rstr(f)) || !rdn(f, &k->type, 4)) { why = "metadata 壞掉"; goto bad; }
        if (k->type == SM_GV_STR) {
            if (!(k->s = rstr(f))) { why = "metadata 字串壞掉"; goto bad; }
        } else if (k->type == SM_GV_ARR) {
            if (!rdn(f, &k->atype, 4) || !rdn(f, &k->n, 8) || k->atype == SM_GV_ARR || k->atype > SM_GV_F64 || k->n > (1u << 26)) {
                why = "metadata 陣列壞掉";
                goto bad;
            }
            if (k->atype == SM_GV_STR) {
                char **a = calloc(k->n ? k->n : 1, sizeof *a);
                k->arr = a;
                for (uint64_t j = 0; j < k->n; j++)
                    if (!(a[j] = rstr(f))) { why = "metadata 字串陣列壞掉"; goto bad; }
            } else {
                const size_t nb = (size_t)k->n * (size_t)gv_size[k->atype];
                k->arr = malloc(nb ? nb : 1);
                if (!rdn(f, k->arr, nb)) { why = "metadata 陣列壞掉"; goto bad; }
                if (k->atype == SM_GV_BOOL)
                    for (uint64_t j = 0; j < k->n; j++)
                        if (((uint8_t *)k->arr)[j] > 1) { why = "metadata bool 陣列的值不是 0 / 1"; goto bad; }
            }
        } else if (!rd_scalar(f, k->type, k)) { why = "metadata 純量壞掉"; goto bad; }
        if (!strcmp(k->key, "general.alignment")) {
            if (k->type != SM_GV_U32 || !k->u || (k->u & (k->u - 1))) { why = "general.alignment 不是 2 的冪（u32）"; goto bad; }
            g->align = (uint32_t)k->u;
        }
    }
    names = malloc(sizeof *names * (nkv + nt + 1));
    for (int i = 0; i < g->nkv; i++) names[i] = g->kv[i].key;
    qsort(names, (size_t)g->nkv, sizeof *names, cmp_str);
    for (int i = 1; i < g->nkv; i++)
        if (!strcmp(names[i - 1], names[i])) { snprintf(err, errlen, "GGUF：%s 的 metadata key %s 重複", path, names[i]); goto bad2; }
    g->t = calloc(nt ? nt : 1, sizeof *g->t);
    for (uint64_t i = 0; i < nt; i++) {
        sm_gtensor *t = &g->t[g->nt++];
        if (!(t->name = rstr(f)) || !rdn(f, &t->nd, 4) || t->nd < 1 || t->nd > 4) { why = "tensor 表壞掉（名稱 / 維度數）"; goto bad; }
        for (uint32_t d = 0; d < 4; d++) t->ne[d] = 1;
        for (uint32_t d = 0; d < t->nd; d++)
            if (!rdn(f, &t->ne[d], 8) || !t->ne[d] || t->ne[d] > (1ull << 40)) { why = "tensor 表壞掉（形狀）"; goto bad; }
        if (!rdn(f, &t->type, 4) || !rdn(f, &t->off, 8)) { why = "tensor 表壞掉（型別 / offset）"; goto bad; }
    }
    g->data0 = ((uint64_t)ftello(f) + g->align - 1) / g->align * g->align;
    for (int i = 0; i < g->nt; i++) {
        sm_gtensor *t = &g->t[i];
        int qb, bb;
        if (!sm_ggml_block((int)t->type, &qb, &bb)) { snprintf(err, errlen, "GGUF：%s 的 tensor %s 的 ggml type %u 不認得", path, t->name, t->type); goto bad2; }
        if (t->ne[0] % (uint64_t)qb) { snprintf(err, errlen, "GGUF：%s 的 tensor %s 的 ne[0] 不是 %d 的倍數", path, t->name, qb); goto bad2; }
        if (t->off % g->align) { snprintf(err, errlen, "GGUF：%s 的 tensor %s 的 offset 沒有對齊 %u", path, t->name, g->align); goto bad2; }
        uint64_t rows = 1;
        for (uint32_t d = 1; d < t->nd; d++) rows *= t->ne[d];
        t->bytes = rows * (t->ne[0] / (uint64_t)qb) * (uint64_t)bb;
        t->off += g->data0;
        if (t->off > g->fsize || t->bytes > g->fsize - t->off) { snprintf(err, errlen, "GGUF：%s 的 tensor %s 超出檔案範圍（檔案被截斷？）", path, t->name); goto bad2; }
    }
    for (int i = 0; i < g->nt; i++) names[i] = g->t[i].name;
    qsort(names, (size_t)g->nt, sizeof *names, cmp_str);
    for (int i = 1; i < g->nt; i++)
        if (!strcmp(names[i - 1], names[i])) { snprintf(err, errlen, "GGUF：%s 的 tensor 名稱 %s 重複", path, names[i]); goto bad2; }
    byoff = malloc(sizeof *byoff * (size_t)(g->nt + 1));
    for (int i = 0; i < g->nt; i++) byoff[i] = &g->t[i];
    qsort(byoff, (size_t)g->nt, sizeof *byoff, cmp_goff);
    for (int i = 1; i < g->nt; i++)
        if (byoff[i - 1]->off + byoff[i - 1]->bytes > byoff[i]->off) {
            snprintf(err, errlen, "GGUF：%s 的 tensor %s 與 %s 重疊", path, byoff[i - 1]->name, byoff[i]->name);
            goto bad2;
        }
    free(byoff);
    free(names);
    fclose(f);
    return g;
bad:
    snprintf(err, errlen, "GGUF：%s：%s", path, why);
bad2:
    free(byoff);
    free(names);
    fclose(f);
    sm_gguf_close(g);
    return NULL;
}

void sm_gguf_close(sm_gguf *g) {
    if (!g) return;
    for (int i = 0; i < g->nkv; i++) gkv_free(&g->kv[i]);
    for (int i = 0; i < g->nt; i++) free(g->t[i].name);
    free(g->kv);
    free(g->t);
    free(g->path);
    free(g);
}

const sm_gkv *sm_gguf_get(const sm_gguf *g, const char *key) {
    for (int i = 0; i < g->nkv; i++)
        if (!strcmp(g->kv[i].key, key)) return &g->kv[i];
    return NULL;
}

const sm_gtensor *sm_gguf_find(const sm_gguf *g, const char *name) {
    for (int i = 0; i < g->nt; i++)
        if (!strcmp(g->t[i].name, name)) return &g->t[i];
    return NULL;
}

static bool gv_is_int(uint32_t t) { return t <= SM_GV_I32 ? t != SM_GV_F32 : (t == SM_GV_BOOL || t == SM_GV_U64 || t == SM_GV_I64); }

bool sm_gguf_int(const sm_gguf *g, const char *key, int64_t *v) {
    const sm_gkv *k = sm_gguf_get(g, key);
    if (!k || !gv_is_int(k->type) || (k->type == SM_GV_U64 && k->u > (uint64_t)INT64_MAX)) return false;
    *v = k->i;
    return true;
}

bool sm_gguf_flt(const sm_gguf *g, const char *key, double *v) {
    const sm_gkv *k = sm_gguf_get(g, key);
    if (!k || (k->type != SM_GV_F32 && k->type != SM_GV_F64)) return false;
    *v = k->f;
    return true;
}

const char *sm_gguf_str(const sm_gguf *g, const char *key) {
    const sm_gkv *k = sm_gguf_get(g, key);
    return k && k->type == SM_GV_STR ? k->s : NULL;
}

int sm_gguf_ints(const sm_gguf *g, const char *key, int64_t *dst, int cap) {
    const sm_gkv *k = sm_gguf_get(g, key);
    if (!k || k->type != SM_GV_ARR || !gv_is_int(k->atype)) return -1;
    if (k->n > (uint64_t)cap) return -2;
    for (uint64_t j = 0; j < k->n; j++) {
        const uint8_t *p = (const uint8_t *)k->arr + j * (uint64_t)gv_size[k->atype];
        sm_gkv tmp = {0};
        switch (k->atype) { // 與 rd_scalar 相同的轉換
        case SM_GV_U8: case SM_GV_BOOL: tmp.i = p[0]; break;
        case SM_GV_I8: tmp.i = (int8_t)p[0]; break;
        case SM_GV_U16: { uint16_t v; memcpy(&v, p, 2); tmp.i = v; break; }
        case SM_GV_I16: { int16_t v; memcpy(&v, p, 2); tmp.i = v; break; }
        case SM_GV_U32: { uint32_t v; memcpy(&v, p, 4); tmp.i = v; break; }
        case SM_GV_I32: { int32_t v; memcpy(&v, p, 4); tmp.i = v; break; }
        case SM_GV_U64: { uint64_t v; memcpy(&v, p, 8); if (v > (uint64_t)INT64_MAX) return -1; tmp.i = (int64_t)v; break; }
        case SM_GV_I64: memcpy(&tmp.i, p, 8); break;
        }
        dst[j] = tmp.i;
    }
    return (int)k->n;
}
