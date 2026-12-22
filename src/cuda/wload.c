// qwenark: 權重載入（磁碟 → GPU；說明見 wload.h）
#include "wload.h"
#include "plat.h"
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { DIO_ALIGN = 4096, NBUF = 3 };

typedef struct {
    int region;
    uint64_t off; // 區域內的位移
    size_t n;
} chunk;

typedef struct {
    sm_wload *w;
    chunk *ch;
    int nch;
    _Atomic int next;
    _Atomic bool fail;
    _Atomic bool nodirect; // 有一次 O_DIRECT 失敗（EINVAL）：之後都用一般 pread
    int *fd_d, *fd_p;      // 每個區域：O_DIRECT / 一般的 fd
    size_t chunk_bytes;
    pthread_mutex_t mu;
    double read_secs, wait_secs;
    char err[512];
} ctx_t;

static void fail(ctx_t *c, const char *fmt, const char *a, const char *b) {
    pthread_mutex_lock(&c->mu);
    if (!atomic_load(&c->fail)) snprintf(c->err, sizeof c->err, fmt, a, b);
    atomic_store(&c->fail, true);
    pthread_mutex_unlock(&c->mu);
}

// 讀 [a0, a0 + len) 進 buf（a0、len、buf 都對齊 DIO_ALIGN）；檔尾提早結束可以。回傳讀到的位元組，-1 = 失敗
static ssize_t read_full(ctx_t *c, int region, void *buf, size_t len, uint64_t a0) {
    size_t got = 0;
    while (got < len) {
        const bool dio = !atomic_load(&c->nodirect) && c->fd_d[region] >= 0;
        const int fd = dio ? c->fd_d[region] : c->fd_p[region];
        const ssize_t r = pread(fd, (char *)buf + got, len - got, (off_t)(a0 + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            if (dio && errno == EINVAL) { atomic_store(&c->nodirect, true); continue; } // 檔案系統不支援 O_DIRECT：退回一般讀
            return -1;
        }
        if (r == 0) break;
        got += (size_t)r;
        if (dio && got % DIO_ALIGN) break; // O_DIRECT 讀到不對齊的長度 = 檔尾
    }
    return (ssize_t)got;
}

static void *worker(void *p) {
    ctx_t *c = p;
    sm_wload *w = c->w;
    sm_stream *s = sm_stream_new(w->g);
    void *buf[NBUF] = {0};
    sm_event *ev[NBUF] = {0};
    bool used[NBUF] = {0};
    const size_t cap = c->chunk_bytes + 2 * DIO_ALIGN;
    for (int i = 0; i < NBUF && s; i++) {
        buf[i] = sm_host_alloc(w->g, cap);
        ev[i] = sm_event_new(false);
        if (!buf[i] || !ev[i]) { fail(c, "載入：pinned buffer 配置失敗：%s%s", sm_gpu_error(), ""); goto out; }
    }
    if (!s) { fail(c, "載入：stream 建立失敗：%s%s", sm_gpu_error(), ""); goto out; }
    double rs = 0, ws = 0;
    for (int k = 0;; k++) {
        if (atomic_load(&c->fail)) break;
        const int idx = atomic_fetch_add(&c->next, 1);
        if (idx >= c->nch) break;
        const chunk *q = &c->ch[idx];
        const st_file *f = w->r[q->region].f;
        const int b = k % NBUF;
        const double tw = sm_now();
        if (used[b] && !sm_event_sync(ev[b])) { fail(c, "載入：%s%s", sm_gpu_error(), ""); break; } // 這個 buffer 上一次的複製做完了才能覆寫
        ws += sm_now() - tw;
        const uint64_t fo = f->src_off + q->off, a0 = fo / DIO_ALIGN * DIO_ALIGN, lead = fo - a0;
        const size_t len = (size_t)((lead + q->n + DIO_ALIGN - 1) / DIO_ALIGN * DIO_ALIGN);
        const double t0 = sm_now();
        const ssize_t got = read_full(c, q->region, buf[b], len, a0);
        rs += sm_now() - t0;
        if (got < 0 || (size_t)got < lead + q->n) { fail(c, "載入：讀 %s 失敗（%s）", f->src_path, got < 0 ? strerror(errno) : "檔案太短"); break; }
        if (!sm_memcpy_h2d(s, (char *)w->r[q->region].d.dev + q->off, (char *)buf[b] + lead, q->n) || !sm_event_record(ev[b], s)) {
            fail(c, "載入：%s%s", sm_gpu_error(), "");
            break;
        }
        used[b] = true;
    }
    if (s && !sm_stream_sync(s)) fail(c, "載入：%s%s", sm_gpu_error(), "");
    pthread_mutex_lock(&c->mu);
    c->read_secs += rs;
    c->wait_secs += ws;
    pthread_mutex_unlock(&c->mu);
out:
    for (int i = 0; i < NBUF; i++) { sm_event_free(ev[i]); sm_host_free(w->g, buf[i]); }
    sm_stream_free(s);
    return NULL;
}

static int envi(const char *k, int def, int lo, int hi) {
    const char *v = getenv(k);
    int x = v && *v ? atoi(v) : def;
    return x < lo ? lo : x > hi ? hi : x;
}

bool sm_wload_model(sm_gpu *g, const sm_model *m, sm_wload *out, char *err, size_t errlen) {
    memset(out, 0, sizeof *out);
    out->g = g;
    const st_model *st = m->st;
    out->threads = envi("SALMON_LOAD_THREADS", 4, 1, 32);
    out->chunk_mb = envi("SALMON_LOAD_CHUNK_MB", 8, 1, 256);
    // 先算總量、檢查預算（不要配置到一半才失敗）
    size_t need = 0;
    for (int i = 0; i < st->nfiles; i++) need += st->files[i]->size;
    size_t gfree = 0, gtot = 0;
    sm_gpu_mem_info(&gfree, &gtot);
    plat_mem pm;
    plat_meminfo(&pm);
    if (sm_gpu_allocated(g) + need > sm_gpu_budget(g)) {
        snprintf(err, errlen, "載入：權重 %.2f GB 超過 GPU 預算 %.0f GB（SALMON_GPU_MAX_GB）", need / 1e9, sm_gpu_budget(g) / 1e9);
        return false;
    }
    fprintf(stderr, "[load] 權重 %.2f GB（%d 個區域）；載入前 MemAvailable %.1f GB、cudaMemGetInfo free %.1f / %.1f GB\n", need / 1e9, st->nfiles,
            pm.avail / 1e9, gfree / 1e9, gtot / 1e9);
    const double t0 = sm_now();
    out->r = calloc((size_t)st->nfiles, sizeof *out->r);
    out->n = st->nfiles;
    for (int i = 0; i < st->nfiles; i++) {
        out->r[i].f = st->files[i];
        if (!sm_dbuf_new(g, st->files[i]->size, &out->r[i].d)) {
            snprintf(err, errlen, "載入：%s", sm_gpu_error());
            sm_wload_free(out);
            return false;
        }
        out->dev_bytes += st->files[i]->size;
    }
    out->alloc_secs = sm_now() - t0;
    ctx_t c = {.w = out, .chunk_bytes = (size_t)out->chunk_mb << 20};
    pthread_mutex_init(&c.mu, NULL);
    c.fd_d = malloc(sizeof(int) * (size_t)st->nfiles);
    c.fd_p = malloc(sizeof(int) * (size_t)st->nfiles);
    const bool want_direct = !getenv("SALMON_LOAD_NO_DIRECT");
    int cap = 0;
    sm_stream *ms = sm_stream_new(g);
    for (int i = 0; i < st->nfiles; i++) {
        const st_file *f = st->files[i];
        c.fd_d[i] = c.fd_p[i] = -1;
        if (!f->src_path) { // 記憶體裡的（GGUF 轉換）：直接複製（量小）
            if (!sm_memcpy_h2d(ms, out->r[i].d.dev, f->map, f->size)) { snprintf(err, errlen, "載入：%s", sm_gpu_error()); goto bad; }
            out->mem_bytes += f->size;
            continue;
        }
        c.fd_p[i] = open(f->src_path, O_RDONLY | O_CLOEXEC);
        if (want_direct) c.fd_d[i] = open(f->src_path, O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (c.fd_p[i] < 0) { snprintf(err, errlen, "載入：開不了 %s", f->src_path); goto bad; }
        for (uint64_t o = 0; o < f->size; o += c.chunk_bytes) {
            if (c.nch == cap) c.ch = realloc(c.ch, sizeof *c.ch * (size_t)(cap = cap ? cap * 2 : 4096));
            const size_t n = f->size - o < c.chunk_bytes ? (size_t)(f->size - o) : c.chunk_bytes;
            c.ch[c.nch++] = (chunk){i, o, n};
            out->disk_bytes += (n + DIO_ALIGN - 1) / DIO_ALIGN * DIO_ALIGN;
        }
    }
    {
        pthread_t th[32];
        int nt = 0;
        for (int i = 0; i < out->threads; i++)
            if (!pthread_create(&th[nt], NULL, worker, &c)) nt++;
        for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
        if (!nt) { snprintf(err, errlen, "載入：開不了執行緒"); goto bad; }
    }
    if (!sm_stream_sync(ms)) { snprintf(err, errlen, "載入：%s", sm_gpu_error()); goto bad; }
    if (atomic_load(&c.fail)) { snprintf(err, errlen, "%s", c.err); goto bad; }
    out->secs = sm_now() - t0;
    out->read_secs = c.read_secs;
    out->wait_secs = c.wait_secs;
    out->direct = want_direct && !atomic_load(&c.nodirect);
    for (int i = 0; i < st->nfiles; i++) { if (c.fd_d[i] >= 0) close(c.fd_d[i]); if (c.fd_p[i] >= 0) close(c.fd_p[i]); }
    free(c.fd_d); free(c.fd_p); free(c.ch);
    sm_stream_free(ms);
    pthread_mutex_destroy(&c.mu);
    return true;
bad:
    for (int i = 0; i < st->nfiles; i++) { if (c.fd_d[i] >= 0) close(c.fd_d[i]); if (c.fd_p[i] >= 0) close(c.fd_p[i]); }
    free(c.fd_d); free(c.fd_p); free(c.ch);
    sm_stream_free(ms);
    pthread_mutex_destroy(&c.mu);
    sm_wload_free(out);
    return false;
}

void sm_wload_free(sm_wload *w) {
    if (!w || !w->r) return;
    for (int i = 0; i < w->n; i++) sm_dbuf_free(w->g, &w->r[i].d);
    free(w->r);
    w->r = NULL;
    w->n = 0;
    w->dev_bytes = 0;
}

void *sm_wload_dev(const sm_wload *w, const st_tensor *t) {
    for (int i = 0; i < w->n; i++) {
        const st_file *f = w->r[i].f;
        if ((const char *)t->data >= (const char *)f->map && (const char *)t->data + t->nbytes <= (const char *)f->map + f->size)
            return (char *)w->r[i].d.dev + ((const char *)t->data - (const char *)f->map);
    }
    return NULL;
}

int sm_wload_verify(const sm_wload *w, int nsample, size_t len, unsigned seed) {
    sm_stream *s = sm_stream_new(w->g);
    void *hd = sm_host_alloc(w->g, len);
    char *hf = malloc(len);
    int bad = 0;
    uint64_t x = seed ? seed : 0x9e3779b97f4a7c15ull;
    for (int i = 0; i < w->n && bad >= 0; i++) {
        const st_file *f = w->r[i].f;
        const int fd = f->src_path ? open(f->src_path, O_RDONLY | O_CLOEXEC) : -1;
        if (f->src_path && fd < 0) { bad = -1; break; }
        for (int k = 0; k < nsample + 2; k++) { // 另外加上區域的頭與尾
            const size_t n = f->size < len ? f->size : len;
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            const uint64_t o = k == 0 ? 0 : k == 1 ? f->size - n : x % (f->size - n + 1);
            if (!sm_memcpy_d2h(s, hd, (char *)w->r[i].d.dev + o, n) || !sm_stream_sync(s)) { bad = -1; break; }
            if (fd >= 0) {
                if (pread(fd, hf, n, (off_t)(f->src_off + o)) != (ssize_t)n) { bad = -1; break; }
            } else memcpy(hf, (const char *)f->map + o, n);
            if (memcmp(hd, hf, n)) bad++;
        }
        if (fd >= 0) close(fd);
    }
    free(hf);
    sm_host_free(w->g, hd);
    sm_stream_free(s);
    return bad;
}

// ---------------------------------------------------------------- qwenark: GGUF 擺放計畫的載入（說明見 wload.h）
#include <cuda_runtime_api.h>
#include <stdarg.h>

// 一段讀取（檔案的 [a, b)）與它要做的事（sub：目的段，src 相對 a）
typedef struct {
    uint8_t kind, fin;          // SM_PL_COPY / SM_PL_C2D
    uint32_t width, height, spitch, dpitch;
    uint64_t src, n, dev;       // src：相對讀取段的開頭
} wsub;
typedef struct {
    int file;
    uint64_t a, b;
    int s0, ns;                 // subs[s0 .. s0 + ns)
} wspan;

typedef struct {
    sm_wload *w;
    const sm_gplan *pl;
    wspan *sp;
    int nsp;
    wsub *sub;
    _Atomic int next;
    _Atomic bool fail;
    _Atomic bool nodirect;
    int fd_d[2], fd_p[2];
    size_t cap;                 // 每個 pinned buffer 的大小
    pthread_mutex_t mu;
    double read_secs, wait_secs, fin_secs, copy_secs;
    char err[512];
} pctx;

static void pfail(pctx *c, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void pfail(pctx *c, const char *fmt, ...) {
    pthread_mutex_lock(&c->mu);
    if (!atomic_load(&c->fail)) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(c->err, sizeof c->err, fmt, ap);
        va_end(ap);
    }
    atomic_store(&c->fail, true);
    pthread_mutex_unlock(&c->mu);
}

// O_DIRECT 讀 [a0, a0 + len)（都對齊 DIO_ALIGN）；回傳讀到的位元組，−1 = 失敗
static ssize_t pread_full(pctx *c, int file, void *buf, size_t len, uint64_t a0) {
    size_t got = 0;
    while (got < len) {
        const bool dio = !atomic_load(&c->nodirect) && c->fd_d[file] >= 0;
        const ssize_t r = pread(dio ? c->fd_d[file] : c->fd_p[file], (char *)buf + got, len - got, (off_t)(a0 + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            if (dio && errno == EINVAL) { atomic_store(&c->nodirect, true); continue; }
            return -1;
        }
        if (r == 0) break;
        got += (size_t)r;
        if (dio && got % DIO_ALIGN) break;
    }
    return (ssize_t)got;
}

// 有限值檢查：Q8_0 每 34 B 開頭的 fp16 d、BF16、F32。回傳第一個非有限值的位元組位置，全部有限回傳 n
static size_t fin_scan(int fin, const uint8_t *p, size_t n) {
    switch (fin) {
    case SM_FIN_Q8:
        for (size_t i = 0; i + 34 <= n; i += 34)
            if ((p[i + 1] & 0x7c) == 0x7c) return i;
        return n % 34 ? 0 : n;
    case SM_FIN_BF16:
        for (size_t i = 0; i + 2 <= n; i += 2)
            if ((p[i + 1] & 0x7f) == 0x7f && (p[i] & 0x80)) return i;
        return n;
    case SM_FIN_F32:
        for (size_t i = 0; i + 4 <= n; i += 4)
            if ((p[i + 3] & 0x7f) == 0x7f && (p[i + 2] & 0x80)) return i;
        return n;
    default: return n;
    }
}

static void *pworker(void *arg) {
    pctx *c = arg;
    sm_wload *w = c->w;
    char *dev = w->r[0].d.dev;
    sm_stream *s = sm_stream_new(w->g);
    void *buf[NBUF] = {0};
    sm_event *ev[NBUF] = {0};
    bool used[NBUF] = {0};
    double rs = 0, ws = 0, fs = 0, cs = 0;
    for (int i = 0; i < NBUF && s; i++) {
        buf[i] = sm_host_alloc(w->g, c->cap);
        ev[i] = sm_event_new(false);
        if (!buf[i] || !ev[i]) { pfail(c, "載入：pinned buffer 配置失敗：%s", sm_gpu_error()); goto out; }
    }
    if (!s) { pfail(c, "載入：stream 建立失敗：%s", sm_gpu_error()); goto out; }
    cudaStream_t cs_ = (cudaStream_t)sm_stream_native(s);
    for (int k = 0;; k++) {
        if (atomic_load(&c->fail)) break;
        const int idx = atomic_fetch_add(&c->next, 1);
        if (idx >= c->nsp) break;
        const wspan *q = &c->sp[idx];
        const int b = k % NBUF;
        double t = sm_now();
        if (used[b] && !sm_event_sync(ev[b])) { pfail(c, "載入：%s", sm_gpu_error()); break; }
        ws += sm_now() - t;
        const uint64_t a0 = q->a / DIO_ALIGN * DIO_ALIGN, lead = q->a - a0;
        const size_t len = (size_t)((lead + (q->b - q->a) + DIO_ALIGN - 1) / DIO_ALIGN * DIO_ALIGN);
        t = sm_now();
        const ssize_t got = pread_full(c, q->file, buf[b], len, a0);
        rs += sm_now() - t;
        if (got < 0 || (uint64_t)got < lead + (q->b - q->a)) { pfail(c, "載入：讀 %s 失敗（%s）", c->pl->path[q->file], got < 0 ? strerror(errno) : "檔案太短"); break; }
        const uint8_t *hb = (const uint8_t *)buf[b] + lead;
        t = sm_now();
        for (int j = 0; j < q->ns; j++) { // 有限值檢查（在 pinned buffer 上，複製之前）
            const wsub *u = &c->sub[q->s0 + j];
            const uint64_t h = u->kind == SM_PL_C2D ? u->height : 1, wd = u->kind == SM_PL_C2D ? u->width : u->n;
            for (uint64_t r = 0; r < h; r++) {
                const uint8_t *p = hb + u->src + r * (u->kind == SM_PL_C2D ? u->spitch : 0);
                const size_t at = fin_scan(u->fin, p, wd);
                if (at != wd) { pfail(c, "載入：%s 的 offset %llu 有非有限值（或區塊不完整）", c->pl->path[q->file], (unsigned long long)(q->a + (uint64_t)(p - hb) + at)); goto out; }
            }
        }
        fs += sm_now() - t;
        t = sm_now();
        for (int j = 0; j < q->ns; j++) {
            const wsub *u = &c->sub[q->s0 + j];
            bool ok;
            if (u->kind == SM_PL_COPY) ok = sm_memcpy_h2d(s, dev + u->dev, hb + u->src, u->n);
            else ok = cudaMemcpy2DAsync(dev + u->dev, u->dpitch, hb + u->src, u->spitch, u->width, u->height, cudaMemcpyHostToDevice, cs_) == cudaSuccess;
            if (!ok) { pfail(c, "載入：H2D 失敗：%s", sm_gpu_error()); goto out; }
        }
        if (!sm_event_record(ev[b], s)) { pfail(c, "載入：%s", sm_gpu_error()); break; }
        cs += sm_now() - t;
        used[b] = true;
    }
out:
    if (s && !sm_stream_sync(s)) pfail(c, "載入：%s", sm_gpu_error());
    pthread_mutex_lock(&c->mu);
    c->read_secs += rs, c->wait_secs += ws, c->fin_secs += fs, c->copy_secs += cs;
    pthread_mutex_unlock(&c->mu);
    for (int i = 0; i < NBUF; i++) { sm_event_free(ev[i]); sm_host_free(w->g, buf[i]); }
    sm_stream_free(s);
    return NULL;
}

// 計畫的段 → 讀取段。COPY 依檔案位置排序、空隙 ≤ GAP 就合併、每段至多 cap；C2D 依（檔案、列距、列數、起點在第一段的一列之內）分組，
// 一組（同一個來源 tensor 的各欄區塊）以整列為單位切成讀取段，每列只讀一次
enum { GAP = 64 << 10 };
typedef struct { int i; uint64_t off; int file; } pref;
static int cmp_pref(const void *a, const void *b) {
    const pref *x = a, *y = b;
    if (x->file != y->file) return x->file - y->file;
    return x->off < y->off ? -1 : x->off > y->off;
}

static bool build_spans(pctx *c, size_t chunk) {
    const sm_gplan *pl = c->pl;
    pref *pr = malloc(sizeof *pr * (size_t)(pl->np + 1));
    int npr = 0, nsub = 0, cap_sub = pl->np * 2 + 64, cap_sp = pl->np + 64;
    c->sub = malloc(sizeof *c->sub * (size_t)cap_sub);
    c->sp = malloc(sizeof *c->sp * (size_t)cap_sp);
    for (int i = 0; i < pl->np; i++)
        if (pl->p[i].kind != SM_PL_CMP) pr[npr++] = (pref){i, pl->p[i].off, pl->p[i].file};
    qsort(pr, (size_t)npr, sizeof *pr, cmp_pref);
#define SUB() (nsub == cap_sub ? (c->sub = realloc(c->sub, sizeof *c->sub * (size_t)(cap_sub *= 2))) : 0, &c->sub[nsub++])
#define SPAN() (c->nsp == cap_sp ? (c->sp = realloc(c->sp, sizeof *c->sp * (size_t)(cap_sp *= 2))) : 0, &c->sp[c->nsp++])
    wspan *cur = NULL;
    for (int k = 0; k < npr;) {
        const sm_gpiece *p = &pl->p[pr[k].i];
        if (p->kind == SM_PL_COPY) {
            const uint64_t unit = p->fin == SM_FIN_Q8 ? 34 : p->fin == SM_FIN_F32 ? 4 : 2; // 切開時不切斷區塊 / 值
            for (uint64_t o = 0; o < p->n;) { // 大段切開
                if (!cur || cur->file != p->file || p->off + o < cur->b || p->off + o > cur->b + GAP || p->off + o + unit - cur->a > chunk) {
                    cur = SPAN();
                    *cur = (wspan){p->file, p->off + o, p->off + o, nsub, 0};
                }
                const uint64_t room = chunk - (p->off + o - cur->a);
                uint64_t n = p->n - o;
                if (n > room) n = room / unit * unit;
                wsub *u = SUB();
                *u = (wsub){SM_PL_COPY, p->fin, 0, 0, 0, 0, p->off + o - cur->a, n, p->dev + o};
                cur->ns++;
                cur->b = p->off + o + n;
                o += n;
            }
            k++;
            continue;
        }
        // C2D 一組：起點都在 [base, base + spitch) 之內、列距與列數相同
        const uint64_t base = p->off;
        const uint32_t sp = p->spitch, h = p->height;
        int k1 = k;
        while (k1 < npr && pl->p[pr[k1].i].kind == SM_PL_C2D && pl->p[pr[k1].i].file == p->file && pl->p[pr[k1].i].spitch == sp &&
               pl->p[pr[k1].i].height == h && pl->p[pr[k1].i].off < base + sp)
            k1++;
        uint32_t rows_per = (uint32_t)(chunk / sp);
        if (!rows_per) rows_per = 1;
        for (uint32_t r0 = 0; r0 < h; r0 += rows_per) {
            const uint32_t nr = h - r0 < rows_per ? h - r0 : rows_per;
            cur = SPAN();
            *cur = (wspan){p->file, base + (uint64_t)r0 * sp, base + (uint64_t)(r0 + nr) * sp, nsub, 0};
            for (int j = k; j < k1; j++) {
                const sm_gpiece *g = &pl->p[pr[j].i];
                wsub *u = SUB();
                *u = (wsub){SM_PL_C2D, g->fin, g->width, nr, g->spitch, g->dpitch, g->off - base, (uint64_t)g->width * nr, g->dev + (uint64_t)r0 * g->dpitch};
                cur->ns++;
            }
            cur = NULL; // C2D 的讀取段不與其他段合併
        }
        k = k1;
    }
#undef SUB
#undef SPAN
    free(pr);
    return true;
}

// CMP：MTP 檔的 [off, off + n) 與裝置上已載入的 [dev, dev + n) 比對
static bool cmp_pieces(pctx *c, char *err, size_t errlen) {
    const sm_gplan *pl = c->pl;
    sm_wload *w = c->w;
    sm_stream *s = sm_stream_new(w->g);
    const size_t cap = c->cap;
    void *hf = sm_host_alloc(w->g, cap), *hd = sm_host_alloc(w->g, cap);
    bool ok = s && hf && hd;
    if (!ok) snprintf(err, errlen, "載入：比對用的 buffer 配置失敗：%s", sm_gpu_error());
    for (int i = 0; ok && i < pl->np; i++) {
        const sm_gpiece *p = &pl->p[i];
        if (p->kind != SM_PL_CMP) continue;
        const size_t step = cap - 2 * DIO_ALIGN;
        for (uint64_t o = 0; ok && o < p->n; o += step) {
            const size_t n = p->n - o < step ? (size_t)(p->n - o) : step;
            const uint64_t fo = p->off + o, a0 = fo / DIO_ALIGN * DIO_ALIGN, lead = fo - a0;
            const size_t len = (size_t)((lead + n + DIO_ALIGN - 1) / DIO_ALIGN * DIO_ALIGN);
            if (!sm_memcpy_d2h(s, hd, (char *)w->r[0].d.dev + p->dev + o, n)) { ok = false; snprintf(err, errlen, "載入：%s", sm_gpu_error()); break; }
            const ssize_t got = pread_full(c, p->file, hf, len, a0);
            if (!sm_stream_sync(s)) { ok = false; snprintf(err, errlen, "載入：%s", sm_gpu_error()); break; }
            if (got < 0 || (uint64_t)got < lead + n) { ok = false; snprintf(err, errlen, "載入：讀 %s 失敗", pl->path[p->file]); break; }
            if (memcmp((char *)hf + lead, hd, n)) {
                ok = false;
                snprintf(err, errlen, "載入：%s 的 offset %llu 起的 tensor 與主檔已載入的內容不同（MTP 的重複 tensor 不能共用）", pl->path[p->file], (unsigned long long)p->off);
            }
        }
    }
    sm_host_free(w->g, hf);
    sm_host_free(w->g, hd);
    sm_stream_free(s);
    return ok;
}

bool sm_wload_plan(sm_gpu *g, const sm_model *m, sm_wload *out, char *err, size_t errlen) {
    memset(out, 0, sizeof *out);
    out->g = g;
    const sm_gplan *pl = m->plan;
    if (!pl || !m->mem) { snprintf(err, errlen, "載入：不是 GGUF 模型（沒有擺放計畫）"); return false; }
    out->threads = envi("SALMON_LOAD_THREADS", 4, 1, 32);
    out->chunk_mb = envi("SALMON_LOAD_CHUNK_MB", 8, 1, 256);
    const size_t need = pl->region->size + m->mem->size;
    size_t gfree = 0, gtot = 0;
    sm_gpu_mem_info(&gfree, &gtot);
    plat_mem pm;
    plat_meminfo(&pm);
    if (sm_gpu_allocated(g) + need > sm_gpu_budget(g)) {
        snprintf(err, errlen, "載入：權重 %.2f GB 超過 GPU 預算 %.0f GB（SALMON_GPU_MAX_GB）", need / 1e9, sm_gpu_budget(g) / 1e9);
        return false;
    }
    fprintf(stderr, "[load] GGUF 權重 %.2f GB（裝置映像 %.2f GB + 前處理 %.3f GB，%d 段）；載入前 MemAvailable %.1f GB、cudaMemGetInfo free %.1f / %.1f GB\n",
            need / 1e9, pl->region->size / 1e9, m->mem->size / 1e9, pl->np, pm.avail / 1e9, gfree / 1e9, gtot / 1e9);
    const double t0 = sm_now();
    out->r = calloc(2, sizeof *out->r);
    out->n = 2;
    out->r[0].f = pl->region;
    out->r[1].f = m->mem;
    for (int i = 0; i < 2; i++) {
        if (!sm_dbuf_new(g, out->r[i].f->size, &out->r[i].d)) { snprintf(err, errlen, "載入：%s", sm_gpu_error()); sm_wload_free(out); return false; }
        out->dev_bytes += out->r[i].f->size;
    }
    out->alloc_secs = sm_now() - t0;
    pctx c = {.w = out, .pl = pl, .fd_d = {-1, -1}, .fd_p = {-1, -1}};
    pthread_mutex_init(&c.mu, NULL);
    const size_t chunk = (size_t)out->chunk_mb << 20;
    c.cap = chunk + 2 * DIO_ALIGN;
    const bool want_direct = !getenv("SALMON_LOAD_NO_DIRECT");
    sm_stream *ms = sm_stream_new(g);
    bool ok = ms && sm_memcpy_h2d(ms, out->r[1].d.dev, m->mem->map, m->mem->size);
    if (!ok) snprintf(err, errlen, "載入：%s", sm_gpu_error());
    out->mem_bytes = m->mem->size;
    for (int f = 0; ok && f < 2; f++) {
        if (!pl->path[f]) continue;
        c.fd_p[f] = open(pl->path[f], O_RDONLY | O_CLOEXEC);
        if (want_direct) c.fd_d[f] = open(pl->path[f], O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (c.fd_p[f] < 0) { ok = false; snprintf(err, errlen, "載入：開不了 %s", pl->path[f]); }
    }
    if (ok) {
        build_spans(&c, chunk);
        for (int i = 0; i < c.nsp; i++) {
            const wspan *q = &c.sp[i];
            const uint64_t a0 = q->a / DIO_ALIGN * DIO_ALIGN;
            out->disk_bytes += (q->b - a0 + DIO_ALIGN - 1) / DIO_ALIGN * DIO_ALIGN;
        }
        out->nspans = c.nsp;
        out->plan_bytes = pl->read_bytes;
        pthread_t th[32];
        int nt = 0;
        for (int i = 0; i < out->threads; i++)
            if (!pthread_create(&th[nt], NULL, pworker, &c)) nt++;
        for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
        if (!nt) { ok = false; snprintf(err, errlen, "載入：開不了執行緒"); }
        else if (atomic_load(&c.fail)) { ok = false; snprintf(err, errlen, "%s", c.err); }
    }
    if (ok && !sm_stream_sync(ms)) { ok = false; snprintf(err, errlen, "載入：%s", sm_gpu_error()); }
    if (ok && pl->cmp_bytes) {
        const double tc = sm_now();
        ok = cmp_pieces(&c, err, errlen);
        out->cmp_secs = sm_now() - tc;
        out->cmp_bytes = pl->cmp_bytes;
        out->disk_bytes += pl->cmp_bytes;
    }
    out->secs = sm_now() - t0;
    out->read_secs = c.read_secs;
    out->wait_secs = c.wait_secs;
    out->fin_secs = c.fin_secs;
    out->copy_secs = c.copy_secs;
    out->direct = want_direct && !atomic_load(&c.nodirect);
    for (int f = 0; f < 2; f++) { if (c.fd_d[f] >= 0) close(c.fd_d[f]); if (c.fd_p[f] >= 0) close(c.fd_p[f]); }
    free(c.sp);
    free(c.sub);
    sm_stream_free(ms);
    pthread_mutex_destroy(&c.mu);
    if (!ok) sm_wload_free(out);
    return ok;
}

bool sm_wload_open(sm_gpu *g, const sm_model *m, sm_wload *out, char *err, size_t errlen) {
    return m->src == SM_SRC_GGUF ? sm_wload_plan(g, m, out, err, errlen) : sm_wload_model(g, m, out, err, errlen);
}

int sm_wload_plan_verify(const sm_wload *w, const sm_model *m, size_t len, unsigned seed, long *checked) {
    const sm_gplan *pl = m->plan;
    sm_stream *s = sm_stream_new(w->g);
    const size_t bufn = len > m->mem->size ? len : m->mem->size;
    void *hd = sm_host_alloc(w->g, bufn);
    char *hf = malloc(bufn);
    int fds[2] = {-1, -1}, bad = 0;
    long nck = 0;
    uint64_t x = seed ? seed : 0x9e3779b97f4a7c15ull;
    for (int f = 0; f < 2; f++)
        if (pl->path[f] && (fds[f] = open(pl->path[f], O_RDONLY | O_CLOEXEC)) < 0) bad = -1;
    for (int i = 0; bad >= 0 && i < pl->np; i++) {
        const sm_gpiece *p = &pl->p[i];
        const bool c2 = p->kind == SM_PL_C2D;
        const uint64_t units = c2 ? p->height : 1, w1 = c2 ? p->width : p->n;
        bool pbad = false;
        for (int k = 0; k < 3 && !pbad; k++) {
            x ^= x << 13; x ^= x >> 7; x ^= x << 17;
            uint64_t r = 0, o = 0;
            size_t n = w1 < len ? (size_t)w1 : len;
            if (c2) r = k == 0 ? 0 : k == 1 ? units - 1 : x % units, n = (size_t)w1;
            else o = k == 0 ? 0 : k == 1 ? w1 - n : x % (w1 - n + 1);
            if (n > bufn) n = bufn;
            const uint64_t dev = p->dev + r * (c2 ? p->dpitch : 0) + o, fo = p->off + r * (c2 ? p->spitch : 0) + o;
            if (!sm_memcpy_d2h(s, hd, (char *)w->r[0].d.dev + dev, n) || !sm_stream_sync(s)) { bad = -1; break; }
            if (pread(fds[p->file], hf, n, (off_t)fo) != (ssize_t)n) { bad = -1; break; }
            if (memcmp(hd, hf, n)) pbad = true;
        }
        bad += bad >= 0 && pbad;
        nck++;
    }
    if (bad >= 0) { // 記憶體區域全量
        if (!sm_memcpy_d2h(s, hd, w->r[1].d.dev, m->mem->size) || !sm_stream_sync(s)) bad = -1;
        else if (memcmp(hd, m->mem->map, m->mem->size)) bad++;
        nck++;
    }
    for (int f = 0; f < 2; f++) // 抽查用一般 pread：讀完把這些頁從 page cache 丟掉，不留在記憶體裡
        if (fds[f] >= 0) { posix_fadvise(fds[f], 0, 0, POSIX_FADV_DONTNEED); close(fds[f]); }
    free(hf);
    sm_host_free(w->g, hd);
    sm_stream_free(s);
    if (checked) *checked = nck;
    return bad;
}
