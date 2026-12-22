// qwenark: .strata 讀取器（說明與 Strata 原始碼的 MIT 授權聲明見 strata.h）
#include "strata.h"
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zstd.h>

enum { PAGE4K = 4096, PAGE16K = 16384, TAB4K = 0x10, TAB16K = 0x20, NSEC = 6, ENT = 64 };

size_t sm_sq_sb_bytes(int code) {
    static const size_t b[9] = {0, 58, 70, 102, 134, 166, 198, 70, 262};
    return code >= 1 && code <= 8 ? b[code] : 0;
}

uint64_t sm_sq_bytes(int code, uint64_t numel) {
    if (code >= 1 && code <= 8) return numel % SQ_SB ? 0 : numel / SQ_SB * sm_sq_sb_bytes(code);
    switch (code) {
    case SQ_F32: return numel * 4;
    case SQ_F16: case SQ_BF16: case SQ_I16: return numel * 2;
    case SQ_U8: case SQ_BIN: return numel;
    default: return 0;
    }
}

static const struct { int code; const char *name; } sq_names[] = {
    {SQ_S1_5, "S1.5"}, {SQ_S2_K, "S2_K"}, {SQ_S3_K, "S3_K"}, {SQ_S4_K, "S4_K"}, {SQ_S5_K, "S5_K"}, {SQ_S6_K, "S6_K"},
    {SQ_S2_E8P, "S2_E8P"}, {SQ_S8_K, "S8_K"}, {SQ_F32, "F32"}, {SQ_F16, "F16"}, {SQ_BF16, "BF16"}, {SQ_U8, "U8"},
    {SQ_I16, "I16"}, {SQ_BIN, "BIN"},
};

const char *sm_sq_name(int code) {
    for (size_t i = 0; i < sizeof sq_names / sizeof *sq_names; i++)
        if (sq_names[i].code == code) return sq_names[i].name;
    return "?";
}

int sm_sq_code(const char *name) {
    for (size_t i = 0; name && i < sizeof sq_names / sizeof *sq_names; i++)
        if (!strcmp(sq_names[i].name, name)) return sq_names[i].code;
    return 0;
}

bool sm_strata_pread(const sm_strata *s, uint64_t off, void *dst, size_t n) {
    for (size_t got = 0; got < n;) {
        const ssize_t r = pread(s->fd, (char *)dst + got, n - got, (off_t)(off + got));
        if (r <= 0) return false;
        got += (size_t)r;
    }
    return true;
}

// section 表是否符合某個版面（strata_layout.hpp 的 probe_table：id = 索引、對齊、在檔內、不重疊、至少一個非空）
static bool probe(const uint8_t *hdr, size_t tab, uint64_t page, uint64_t fsize, sm_strata_sec *out, bool *aligned_ids_any) {
    bool aligned = true, ids = true, ranges = true, any = false;
    for (int i = 0; i < NSEC; i++) {
        const uint8_t *e = hdr + tab + (size_t)i * ENT;
        memcpy(&out[i].off, e, 8);
        memcpy(&out[i].len, e + 8, 8);
        memcpy(&out[i].id, e + 48, 4);
        memcpy(&out[i].flags, e + 52, 4);
        if (out[i].id != (uint32_t)i) ids = false;
        if (!out[i].len) continue;
        any = true;
        if (out[i].off % page) aligned = false;
        if (out[i].off < PAGE4K || out[i].off + out[i].len < out[i].off || out[i].off + out[i].len > fsize) ranges = false;
    }
    for (int i = 0; ranges && i < NSEC; i++)
        for (int j = 0; j < NSEC; j++)
            if (i != j && out[i].len && out[j].len && out[i].off < out[j].off + out[j].len && out[j].off < out[i].off + out[i].len) ranges = false;
    *aligned_ids_any = aligned && ids && any;
    return aligned && ids && ranges && any;
}

static int cmp_t(const void *a, const void *b) { return strcmp(((const sm_strata_tensor *)a)->name, ((const sm_strata_tensor *)b)->name); }

static char *unzstd(const uint8_t *src, size_t n, size_t *out_len, char *err, size_t errlen) {
    size_t first = ZSTD_findFrameCompressedSize(src, n); // 後面的 skippable frame（補頁）不解
    if (ZSTD_isError(first) || first == 0 || first > n) first = n;
    const unsigned long long sz = ZSTD_getFrameContentSize(src, first);
    if (sz == ZSTD_CONTENTSIZE_ERROR) { snprintf(err, errlen, "S0 manifest 不是 zstd"); return NULL; }
    if (sz != ZSTD_CONTENTSIZE_UNKNOWN) {
        char *o = malloc((size_t)sz + 1);
        const size_t r = ZSTD_decompress(o, (size_t)sz, src, first);
        if (ZSTD_isError(r)) { snprintf(err, errlen, "S0 manifest 解壓失敗：%s", ZSTD_getErrorName(r)); free(o); return NULL; }
        o[r] = 0;
        *out_len = r;
        return o;
    }
    ZSTD_DCtx *dc = ZSTD_createDCtx();
    ZSTD_inBuffer in = {src, first, 0};
    size_t cap = 1 << 20, len = 0;
    char *o = malloc(cap + 1);
    while (in.pos < in.size) {
        if (cap - len < (1 << 16)) o = realloc(o, (cap *= 2) + 1);
        ZSTD_outBuffer ob = {o + len, cap - len, 0};
        const size_t r = ZSTD_decompressStream(dc, &ob, &in);
        if (ZSTD_isError(r)) { snprintf(err, errlen, "S0 manifest 解壓失敗：%s", ZSTD_getErrorName(r)); ZSTD_freeDCtx(dc); free(o); return NULL; }
        len += ob.pos;
        if (r == 0) break;
    }
    ZSTD_freeDCtx(dc);
    o[len] = 0;
    *out_len = len;
    return o;
}

sm_strata *sm_strata_open(const char *path, char *err, size_t errlen) {
    sm_strata *s = calloc(1, sizeof *s);
    s->fd = open(path, O_RDONLY | O_CLOEXEC);
    s->path = strdup(path);
    struct stat sb;
    if (s->fd < 0 || fstat(s->fd, &sb)) { snprintf(err, errlen, "Strata：開不了 %s", path); goto bad; }
    s->fsize = (uint64_t)sb.st_size;
    uint8_t hdr[PAGE4K];
    if (s->fsize < PAGE16K || !sm_strata_pread(s, 0, hdr, sizeof hdr)) { snprintf(err, errlen, "Strata：%s 太短", path); goto bad; }
    if (memcmp(hdr, "STRATA\0\x01", 8)) { snprintf(err, errlen, "Strata：%s 的 magic 不是 STRATA\\0\\x01", path); goto bad; }
    memcpy(&s->flags, hdr + 8, 4);
    memcpy(&s->profile, hdr + 12, 2);
    memcpy(&s->nsec, hdr + 14, 2);
    if (s->nsec != NSEC) { snprintf(err, errlen, "Strata：num_sections = %u（應為 6）", s->nsec); goto bad; }
    {
        sm_strata_sec a[NSEC], b[NSEC];
        bool a_loose, b_loose;
        const bool as = probe(hdr, TAB4K, PAGE4K, s->fsize, a, &a_loose), bs = probe(hdr, TAB16K, PAGE16K, s->fsize, b, &b_loose);
        if (as && bs) { snprintf(err, errlen, "Strata：section 表同時符合 4 KiB 與 16 KiB 版面"); goto bad; }
        if (bs) {
            s->page16k = true;
            memcpy(s->sec, b, sizeof b);
            memcpy(&s->tile_layout, hdr + 0x10, 2);
        } else if (a_loose) memcpy(s->sec, a, sizeof a);
        else { snprintf(err, errlen, "Strata：%s 的 section 表不符合任何版面", path); goto bad; }
    }
    if (!s->sec[0].len || !s->sec[1].len) { snprintf(err, errlen, "Strata：沒有 S0 manifest 或 S1 trunk"); goto bad; }
    { // S0 manifest
        uint8_t *z = malloc(s->sec[0].len);
        if (!sm_strata_pread(s, s->sec[0].off, z, s->sec[0].len)) { free(z); snprintf(err, errlen, "Strata：讀 S0 失敗"); goto bad; }
        s->manifest = unzstd(z, s->sec[0].len, &s->manifest_len, err, errlen);
        free(z);
        if (!s->manifest) goto bad;
        char jerr[128];
        s->man = js_parse(s->manifest, s->manifest_len, jerr, sizeof jerr);
        if (!s->man || s->man->t != JS_OBJ) { snprintf(err, errlen, "Strata：manifest %s", s->man ? "不是物件" : jerr); goto bad; }
    }
    { // trunk tensor 表
        const js *tt = js_get(s->man, "trunk_tensors");
        if (!tt || tt->t != JS_ARR) { snprintf(err, errlen, "Strata：manifest 沒有 trunk_tensors"); goto bad; }
        s->t = calloc((size_t)tt->n + 1, sizeof *s->t);
        for (const js *e = tt->kid; e; e = e->next) {
            sm_strata_tensor *t = &s->t[s->nt++];
            const char *nm = js_str(e, "name"), *fm = js_str(e, "format");
            const js *sh = js_get(e, "shape");
            t->name = strdup(nm ? nm : "");
            t->fmt = sm_sq_code(fm);
            t->off = (uint64_t)js_num(e, "offset", -1);
            t->bytes = (uint64_t)js_num(e, "bytes", -1);
            uint64_t numel = 1;
            for (const js *d = sh && sh->t == JS_ARR ? sh->kid : NULL; d; d = d->next) {
                if (t->ndim < 4) t->shape[t->ndim] = (int64_t)d->num;
                t->ndim++;
                numel *= (uint64_t)d->num;
            }
            if (!nm || !t->fmt || !sh || t->ndim < 1 || t->ndim > 4) {
                snprintf(err, errlen, "Strata：trunk tensor %s 的 format / shape 不認得（%s）", t->name, fm ? fm : "?");
                goto bad;
            }
            if (t->off + t->bytes > s->sec[1].len || t->off + t->bytes < t->off) {
                snprintf(err, errlen, "Strata：trunk tensor %s 超出 S1", t->name);
                goto bad;
            }
            if (sm_sq_bytes(t->fmt, numel) != t->bytes) {
                snprintf(err, errlen, "Strata：trunk tensor %s 的位元組數 %llu 與 %s × %llu 不符", t->name, (unsigned long long)t->bytes, sm_sq_name(t->fmt),
                         (unsigned long long)numel);
                goto bad;
            }
        }
        qsort(s->t, (size_t)s->nt, sizeof *s->t, cmp_t);
        for (int i = 1; i < s->nt; i++)
            if (!strcmp(s->t[i].name, s->t[i - 1].name)) { snprintf(err, errlen, "Strata：trunk tensor %s 重複", s->t[i].name); goto bad; }
    }
    return s;
bad:
    sm_strata_close(s);
    return NULL;
}

void sm_strata_close(sm_strata *s) {
    if (!s) return;
    if (s->fd >= 0) close(s->fd);
    for (int i = 0; i < s->nt; i++) free(s->t[i].name);
    free(s->t);
    free(s->dir);
    js_free(s->man);
    free(s->manifest);
    free(s->path);
    free(s);
}

const sm_strata_tensor *sm_strata_find(const sm_strata *s, const char *name) {
    sm_strata_tensor key = {.name = (char *)name};
    return s->nt ? bsearch(&key, s->t, (size_t)s->nt, sizeof *s->t, cmp_t) : NULL;
}

typedef struct { uint64_t off, len; } span;
static int cmp_span(const void *a, const void *b) {
    const uint64_t x = ((const span *)a)->off, y = ((const span *)b)->off;
    return x < y ? -1 : x > y;
}

bool sm_strata_load_dir(sm_strata *s, int n, int rows_gu, int k_gu, int rows_dn, int k_dn, uint32_t *sxd_bytes, char *err, size_t errlen) {
    const sm_strata_sec *s3 = &s->sec[3], *s4 = &s->sec[4];
    const uint64_t need = (uint64_t)n * sizeof(sm_strata_expert);
    // 16 KiB 版面的 S3 補到 page：筆數以 manifest 為準，補的部分要小於一頁；4 KiB 版面的長度是精確的
    if (need > s3->len || (s->page16k ? s3->len - need >= PAGE16K : s3->len != need)) {
        snprintf(err, errlen, "Strata：S3（%llu B）與 %d 筆 expert 目錄不符", (unsigned long long)s3->len, n);
        return false;
    }
    free(s->dir);
    s->dir = malloc(need ? need : 1);
    s->ndir = 0;
    if (!sm_strata_pread(s, s3->off, s->dir, need)) { snprintf(err, errlen, "Strata：讀 S3 失敗"); return false; }
    s->ndir = n;
    const int per = 256;
    const uint64_t nsb_gu = (uint64_t)rows_gu * k_gu / SQ_SB, nsb_dn = (uint64_t)rows_dn * k_dn / SQ_SB;
    int64_t pre = -1;
    span *sp = malloc(sizeof *sp * (size_t)(n ? n : 1));
    bool ok = false;
    for (int i = 0; i < n; i++) {
        const sm_strata_expert *e = &s->dir[i];
        const int layer = i / per, eid = i % per;
        if (e->expert_id != eid) { snprintf(err, errlen, "Strata：expert（層 %d、id %d）的目錄寫 id %u", layer, eid, e->expert_id); goto out; }
        const size_t bg = sm_sq_sb_bytes(e->gu_code), bd = sm_sq_sb_bytes(e->dn_code);
        if (!bg || !bd) { snprintf(err, errlen, "Strata：expert（層 %d、id %d）的格式碼 %u / %u 不認得", layer, eid, e->gu_code, e->dn_code); goto out; }
        if (e->body_offset % PAGE16K || e->body_bytes % PAGE16K) { snprintf(err, errlen, "Strata：expert（層 %d、id %d）的 slab 不是 16 KiB 對齊", layer, eid); goto out; }
        if (e->body_offset + e->body_bytes > s4->len) { snprintf(err, errlen, "Strata：expert（層 %d、id %d）的 slab 超出 S4", layer, eid); goto out; }
        const int64_t p = (int64_t)e->dn_offset - (int64_t)(nsb_gu * bg);
        if (pre < 0) pre = p;
        if (p != pre || (p != 0 && p != 2 * k_dn)) {
            snprintf(err, errlen, "Strata：expert（層 %d、id %d）的 dn_offset %u 與 gu（%s × %llu SB）加前綴 %lld 不符", layer, eid, e->dn_offset,
                     sm_sq_name(e->gu_code), (unsigned long long)nsb_gu, (long long)pre);
            goto out;
        }
        const uint64_t raw = (uint64_t)e->dn_offset + nsb_dn * bd;
        if (raw > e->body_bytes || e->body_bytes - raw >= PAGE16K) {
            snprintf(err, errlen, "Strata：expert（層 %d、id %d）的 body_bytes %u 不是 slab（%llu）補到 16 KiB", layer, eid, e->body_bytes, (unsigned long long)raw);
            goto out;
        }
        sp[i] = (span){e->body_offset, e->body_bytes};
    }
    qsort(sp, (size_t)n, sizeof *sp, cmp_span);
    uint64_t at = 0;
    for (int i = 0; i < n; i++) {
        if (sp[i].off != at) { snprintf(err, errlen, "Strata：S4 在 %llu 有空隙或重疊", (unsigned long long)at); goto out; }
        at += sp[i].len;
    }
    if (at != s4->len) { snprintf(err, errlen, "Strata：S4 長度 %llu ≠ slab 合計 %llu", (unsigned long long)s4->len, (unsigned long long)at); goto out; }
    *sxd_bytes = (uint32_t)(pre < 0 ? 0 : pre);
    ok = true;
out:
    free(sp);
    return ok;
}

st_file *sm_strata_region(const sm_strata *s, int sec, const char *tag, uint64_t *base, char *err, size_t errlen) {
    const uint64_t pg = (uint64_t)getpagesize(), lo = s->sec[sec].off / pg * pg, hi = s->sec[sec].off + s->sec[sec].len;
    void *map = mmap(NULL, hi - lo, PROT_READ, MAP_SHARED, s->fd, (off_t)lo);
    if (map == MAP_FAILED) { snprintf(err, errlen, "Strata：mmap %s 的 S%d 失敗", s->path, sec); return NULL; }
    st_file *f = calloc(1, sizeof *f);
    char p[1200];
    snprintf(p, sizeof p, "%s%s", s->path, tag);
    f->path = strdup(p);
    f->fd = -1;
    f->map = map;
    f->size = hi - lo;
    f->data_start = lo; // 借用：這個區域在原檔的起點（同 gguf 的區域）
    f->src_path = strdup(s->path);
    f->src_off = lo;
    *base = s->sec[sec].off - lo;
    return f;
}
