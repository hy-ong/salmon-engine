// qwenark: vision encoder 的權重載進 GPU（說明見 vis_dev.h；檔案的解析、版面與轉換在 src/core/vis_load.c）
#include "vis_dev.h"
#include "plat.h"
#include <cuda_runtime_api.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { DIO = 4096, NBUF = 3, GAP = 64 << 10 };

static void ferr(char *err, size_t errlen, const char *fmt, ...) __attribute__((format(printf, 3, 4)));
static void ferr(char *err, size_t errlen, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, errlen, fmt, ap);
    va_end(ap);
}

// ---------------------------------------------------------------- 載入（磁碟 → GPU）
typedef struct {
    uint64_t a, b;
    int s0, ns;
} vspan;

typedef struct {
    const sm_vis *v;
    sm_gpu *g;
    char *dev;
    vspan *sp;
    int nsp;
    qv_sub *sub;
    _Atomic int next;
    _Atomic bool fail, nodirect;
    int fd_d, fd_p;
    size_t chunk;
    pthread_mutex_t mu;
    double read_secs, conv_secs;
    char err[512];
} lctx;

static void lfail(lctx *c, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
static void lfail(lctx *c, const char *fmt, ...) {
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

static ssize_t dread(lctx *c, void *buf, size_t len, uint64_t a0) {
    size_t got = 0;
    while (got < len) {
        const bool dio = !atomic_load(&c->nodirect) && c->fd_d >= 0;
        const ssize_t r = pread(dio ? c->fd_d : c->fd_p, (char *)buf + got, len - got, (off_t)(a0 + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            if (dio && errno == EINVAL) { atomic_store(&c->nodirect, true); continue; }
            return -1;
        }
        if (r == 0) break;
        got += (size_t)r;
        if (dio && got % DIO) break;
    }
    return (ssize_t)got;
}

static void *lworker(void *arg) {
    lctx *c = arg;
    sm_stream *s = sm_stream_new(c->g);
    void *buf[NBUF] = {0}, *cbuf[NBUF] = {0};
    sm_event *ev[NBUF] = {0};
    bool used[NBUF] = {0};
    double rs = 0, cs = 0;
    for (int i = 0; i < NBUF && s; i++) {
        buf[i] = sm_host_alloc(c->g, c->chunk + 2 * DIO);
        cbuf[i] = sm_host_alloc(c->g, c->chunk / 2 + 64);
        ev[i] = sm_event_new(false);
        if (!buf[i] || !cbuf[i] || !ev[i]) { lfail(c, "vision 載入：pinned buffer 配置失敗：%s", sm_gpu_error()); goto out; }
    }
    if (!s) { lfail(c, "vision 載入：stream 建立失敗：%s", sm_gpu_error()); goto out; }
    cudaStream_t cs_ = (cudaStream_t)sm_stream_native(s);
    for (int k = 0;; k++) {
        if (atomic_load(&c->fail)) break;
        const int idx = atomic_fetch_add(&c->next, 1);
        if (idx >= c->nsp) break;
        const vspan *q = &c->sp[idx];
        const int b = k % NBUF;
        if (used[b] && !sm_event_sync(ev[b])) { lfail(c, "vision 載入：%s", sm_gpu_error()); break; }
        const uint64_t a0 = q->a / DIO * DIO, lead = q->a - a0;
        const size_t len = (size_t)((lead + (q->b - q->a) + DIO - 1) / DIO * DIO);
        double t = sm_now();
        const ssize_t got = dread(c, buf[b], len, a0);
        rs += sm_now() - t;
        if (got < 0 || (uint64_t)got < lead + (q->b - q->a)) { lfail(c, "vision 載入：讀 %s 失敗（%s）", c->v->path, got < 0 ? strerror(errno) : "檔案太短"); break; }
        const uint8_t *hb = (const uint8_t *)buf[b] + lead;
        t = sm_now();
        size_t cpos = 0;
        char msg[384];
        for (int j = 0; j < q->ns; j++) {
            const qv_sub *u = &c->sub[q->s0 + j];
            const size_t c0 = cpos;
            if (!sm_vis_conv(u, hb, cbuf[b], &cpos, q->a, msg, sizeof msg, c->v->path)) { lfail(c, "%s", msg); goto out; }
            bool ok;
            if (u->kind == QV_P_COPY) ok = sm_memcpy_h2d(s, c->dev + u->dev, hb + u->src, u->n);
            else if (u->kind == QV_P_NARROW) ok = sm_memcpy_h2d(s, c->dev + u->dev, (uint8_t *)cbuf[b] + c0, u->n / 2);
            else // PATCH：每 256 個值（一個 (o, c)）→ 映像 [o][c][t][256] 的 t 那一格（列距 1024 B）
                ok = cudaMemcpy2DAsync(c->dev + u->dev, 2 * QV_PATCH * QV_PATCH * 2, (uint8_t *)cbuf[b] + c0, QV_PATCH * QV_PATCH * 2, QV_PATCH * QV_PATCH * 2,
                                       u->n / (QV_PATCH * QV_PATCH * 4), cudaMemcpyHostToDevice, cs_) == cudaSuccess;
            if (!ok) { lfail(c, "vision 載入：H2D 失敗：%s", sm_gpu_error()); goto out; }
        }
        cs += sm_now() - t;
        if (!sm_event_record(ev[b], s)) { lfail(c, "vision 載入：%s", sm_gpu_error()); break; }
        used[b] = true;
    }
out:
    if (s && !sm_stream_sync(s)) lfail(c, "vision 載入：%s", sm_gpu_error());
    pthread_mutex_lock(&c->mu);
    c->read_secs += rs, c->conv_secs += cs;
    pthread_mutex_unlock(&c->mu);
    for (int i = 0; i < NBUF; i++) { sm_event_free(ev[i]); sm_host_free(c->g, buf[i]); sm_host_free(c->g, cbuf[i]); }
    sm_stream_free(s);
    return NULL;
}

// 計畫 → 讀取段：依檔案位置；空隙 ≤ GAP 就併、每段至多 chunk；大段在值 / 列的邊界切開。子段的 dev 是映像內的位移
static void build_spans(lctx *c) {
    const sm_vis *v = c->v;
    int cap_sp = 64, cap_sub = 64;
    c->sp = malloc(sizeof *c->sp * (size_t)cap_sp);
    c->sub = malloc(sizeof *c->sub * (size_t)cap_sub);
    int nsub = 0;
    vspan *cur = NULL;
    for (int i = 0; i < v->np; i++) {
        const qv_piece *p = &v->p[i];
        const uint64_t unit = p->kind == QV_P_COPY ? 2 : p->kind == QV_P_NARROW ? 4 : QV_PATCH * QV_PATCH * 4;
        for (uint64_t o = 0; o < p->n;) {
            const uint64_t at = p->off + o;
            if (!cur || at < cur->b || at > cur->b + GAP || at + unit - cur->a > c->chunk) {
                if (c->nsp == cap_sp) c->sp = realloc(c->sp, sizeof *c->sp * (size_t)(cap_sp *= 2));
                cur = &c->sp[c->nsp++];
                *cur = (vspan){at, at, nsub, 0};
            }
            uint64_t n = p->n - o;
            const uint64_t room = c->chunk - (at - cur->a);
            if (n > room) n = room / unit * unit;
            if (nsub == cap_sub) c->sub = realloc(c->sub, sizeof *c->sub * (size_t)(cap_sub *= 2));
            // 映像位置：COPY 同位移；NARROW 一半；PATCH：o 是 (o_ch, c) 列的整數倍，每列在映像佔 2 格（t = 0 / 1）
            const uint64_t dev = p->kind == QV_P_COPY ? p->dev + o : p->kind == QV_P_NARROW ? p->dev + o / 2 : p->dev + (o / unit) * (2 * unit / 2) + p->aux * (unit / 2);
            c->sub[nsub++] = (qv_sub){p->kind, p->aux, at - cur->a, n, dev};
            cur->ns++;
            cur->b = at + n;
            o += n;
        }
    }
}

static int envi(const char *k, int def, int lo, int hi) {
    const char *s = getenv(k);
    const int x = s && *s ? atoi(s) : def;
    return x < lo ? lo : x > hi ? hi : x;
}

bool sm_vis_load(sm_gpu *g, const sm_vis *v, sm_dbuf *out, qv_load_stat *st, char *err, size_t errlen) {
    memset(out, 0, sizeof *out);
    qv_load_stat dummy;
    if (!st) st = &dummy;
    memset(st, 0, sizeof *st);
    st->threads = envi("SALMON_LOAD_THREADS", 4, 1, 32);
    const int chunk_mb = envi("SALMON_LOAD_CHUNK_MB", 8, 4, 256); // PATCH 一段 3.5 MB 要能放進一段
    const double t0 = sm_now();
    if (!sm_dbuf_new(g, v->bytes, out)) { ferr(err, errlen, "vision 載入：%s", sm_gpu_error()); return false; }
    st->alloc_secs = sm_now() - t0;
    { // tensor 之間的對齊空隙填 0（兩種來源的映像要逐位元相同；載入的段都在這之後的 stream 上）
        sm_stream *zs = sm_stream_new(g);
        const bool zok = zs && sm_memset_d(zs, out->dev, 0, v->bytes) && sm_stream_sync(zs);
        sm_stream_free(zs);
        if (!zok) { ferr(err, errlen, "vision 載入：%s", sm_gpu_error()); sm_dbuf_free(g, out); return false; }
    }
    lctx c = {.v = v, .g = g, .dev = out->dev, .fd_d = -1, .fd_p = -1, .chunk = (size_t)chunk_mb << 20};
    pthread_mutex_init(&c.mu, NULL);
    const bool want_direct = !getenv("SALMON_LOAD_NO_DIRECT");
    bool ok = true;
    c.fd_p = open(v->path, O_RDONLY | O_CLOEXEC);
    if (want_direct) c.fd_d = open(v->path, O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (c.fd_p < 0) { ok = false; ferr(err, errlen, "vision 載入：開不了 %s", v->path); }
    if (ok) {
        build_spans(&c);
        for (int i = 0; i < c.nsp; i++) st->disk_bytes += (c.sp[i].b - c.sp[i].a / DIO * DIO + DIO - 1) / DIO * DIO;
        st->nspans = c.nsp;
        pthread_t th[32];
        int nt = 0;
        for (int i = 0; i < st->threads; i++)
            if (!pthread_create(&th[nt], NULL, lworker, &c)) nt++;
        for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
        if (!nt) { ok = false; ferr(err, errlen, "vision 載入：開不了執行緒"); }
        else if (atomic_load(&c.fail)) { ok = false; ferr(err, errlen, "%s", c.err); }
    }
    st->secs = sm_now() - t0;
    st->read_secs = c.read_secs;
    st->conv_secs = c.conv_secs;
    st->direct = want_direct && c.fd_d >= 0 && !atomic_load(&c.nodirect);
    if (c.fd_d >= 0) close(c.fd_d);
    if (c.fd_p >= 0) close(c.fd_p);
    free(c.sp);
    free(c.sub);
    pthread_mutex_destroy(&c.mu);
    if (!ok) sm_dbuf_free(g, out);
    return ok;
}
