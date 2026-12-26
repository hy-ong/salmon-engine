// SSD 快取檔的搬運（見 qwc_io.h）
#include "qwc_io.h"
#include "eng_const.h"
#include "kops/kops.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------- 檔案的一段 ↔ 各區域
enum { P_HOST, P_ST, P_KV };
typedef struct { int kind; char *p; size_t in, n; } piece; // in：在那一區（P_KV：那一頁）裡的位移
// 檔案位移 o 起、到 end 為止，屬於同一區（同一頁）的一段
static piece piece_at(const qwc_map *m, size_t o, size_t end) {
    piece c = {P_HOST, (char *)m->host + o, o, 0};
    size_t e = m->hb;
    if (o >= m->hb + m->stb) {
        const size_t k = o - m->hb - m->stb, i = k / m->pb;
        c = (piece){P_KV, NULL, k % m->pb, 0};
        c.p = (char *)(uintptr_t)m->pg[i] + c.in;
        e = m->hb + m->stb + (i + 1) * m->pb;
    } else if (o >= m->hb) {
        c = (piece){P_ST, m->st + (o - m->hb), o - m->hb, 0};
        e = m->hb + m->stb;
    }
    c.n = (e < end ? e : end) - o;
    return c;
}
// 一頁 KV 的 [in, in + n) 全是有限值嗎（每個 attention 層：K、V、區塊 key 是 FP16，rawk 是 BF16）
static bool fin_kv(const char *p, size_t in, size_t n) {
    bool ok = true;
    for (const size_t end = in + n; in < end;) {
        const size_t q = in % KOPS_KV_LBYTES, e = q < KOPS_KV_RK ? KOPS_KV_RK : q < KOPS_KV_KB ? KOPS_KV_KB : KOPS_KV_LBYTES;
        const size_t k = e - q < end - in ? e - q : end - in;
        ok &= finite16(p, k, e == KOPS_KV_KB ? 0x7f80u : 0x7c00u);
        p += k;
        in += k;
    }
    return ok;
}
static bool fin_piece(const piece *c, const char *b) { return c->kind == P_HOST || (c->kind == P_ST ? finite32(b, c->n) : fin_kv(b, c->in, c->n)); }

// ---------------------------------------------------------------- 讀
struct qwc_rd {
    char *buf;
    cudaStream_t s[DIO_NT];
    cudaEvent_t ev[DIO_NT][DIO_NBUF];
};
void qwc_rd_free(qwc_rd *r) {
    if (!r) return;
    for (int i = 0; i < DIO_NT; i++) {
        for (int k = 0; k < DIO_NBUF; k++) if (r->ev[i][k]) cudaEventDestroy(r->ev[i][k]);
        if (r->s[i]) cudaStreamDestroy(r->s[i]);
    }
    if (r->buf) cudaFreeHost(r->buf);
    free(r);
}
static qwc_rd *rd_new(void) {
    qwc_rd *r = calloc(1, sizeof *r);
    if (!r) return NULL;
    bool ok = cudaMallocHost((void **)&r->buf, (size_t)DIO_NT * DIO_NBUF * DIO_CHUNK) == cudaSuccess;
    for (int i = 0; i < DIO_NT && ok; i++) {
        ok = cudaStreamCreateWithFlags(&r->s[i], cudaStreamNonBlocking) == cudaSuccess;
        for (int k = 0; k < DIO_NBUF && ok; k++) ok = cudaEventCreateWithFlags(&r->ev[i][k], cudaEventDisableTiming) == cudaSuccess;
    }
    if (ok) return r;
    qwc_rd_free(r);
    return NULL;
}
typedef struct {
    qwc_rd *r;
    dio_fd *f;
    const qwc_map *m;
    size_t end;
    _Atomic size_t next;
    _Atomic int id;
    _Atomic(const char *) why;
} rd_ctx;
static const char *rd_chunk(rd_ctx *c, char *b, size_t o, cudaStream_t s, cudaEvent_t ev) {
    const size_t e = o + DIO_CHUNK < c->end ? o + DIO_CHUNK : c->end;
    size_t q = o < c->m->hb ? c->m->hb : o; // 第一塊的開頭可能是檔頭的尾巴
    const bool st = q < c->m->hb + c->m->stb;
    if (cudaEventSynchronize(ev) != cudaSuccess) return "複製到 GPU 失敗"; // 這塊暫存上一次的複製做完了才能覆寫
    const ssize_t r = dio_rw(c->f, false, b, (e - o + DIO_ALIGN - 1) / DIO_ALIGN * DIO_ALIGN, o);
    if (r < 0 || (size_t)r < e - o) return st ? "讀狀態失敗" : "讀 KV 失敗";
    while (q < e) {
        const piece p = piece_at(c->m, q, e);
        if (!fin_piece(&p, b + (q - o))) return p.kind == P_ST ? "狀態有非有限值" : "KV 有非有限值";
        if (cudaMemcpyAsync(p.p, b + (q - o), p.n, cudaMemcpyHostToDevice, s) != cudaSuccess) return "複製到 GPU 失敗";
        q += p.n;
    }
    return cudaEventRecord(ev, s) == cudaSuccess ? NULL : "複製到 GPU 失敗";
}
static void *rd_thread(void *arg) {
    rd_ctx *c = arg;
    const int id = atomic_fetch_add(&c->id, 1);
    const char *why = NULL;
    for (int k = 0; !why && !atomic_load(&c->why); k = (k + 1) % DIO_NBUF) {
        const size_t o = atomic_fetch_add(&c->next, DIO_CHUNK);
        if (o >= c->end) break;
        why = rd_chunk(c, c->r->buf + ((size_t)id * DIO_NBUF + (size_t)k) * DIO_CHUNK, o, c->r->s[id], c->r->ev[id][k]);
    }
    if (cudaStreamSynchronize(c->r->s[id]) != cudaSuccess && !why) why = "複製到 GPU 失敗";
    const char *none = NULL;
    if (why) atomic_compare_exchange_strong(&c->why, &none, why);
    return NULL;
}
const char *qwc_read(qwc_rd **r, dio_fd *f, const qwc_map *m) {
    if (!*r && !(*r = rd_new())) return "pinned 暫存配置失敗";
    rd_ctx c = {.r = *r, .f = f, .m = m, .end = qwc_size(m), .next = m->hb / DIO_ALIGN * DIO_ALIGN};
    pthread_t th[DIO_NT];
    int nt = 0;
    while (nt < DIO_NT && !pthread_create(&th[nt], NULL, rd_thread, &c)) nt++;
    for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    return nt ? atomic_load(&c.why) : "開不了讀檔的執行緒";
}

// ---------------------------------------------------------------- 寫
enum { JOB_NEW, JOB_OPENING, JOB_WRITING, JOB_CLOSING, JOB_DONE };
struct qwc_wr {
    pthread_mutex_t mu;
    pthread_cond_t work, done;
    qwc_job *head;      // 依放進來的順序；寫完的留到 qwc_wr_reap
    bool stop;
    void (*fin)(void *ctx, qwc_job *j);
    void *ctx;
    char *buf;          // pinned：DIO_NT × DIO_CHUNK = 32 MiB
    cudaStream_t s[DIO_NT];
    pthread_t th[DIO_NT];
    int nt;
    _Atomic int id;
};
typedef struct { const char *why; int er; bool nf; } wr_err;

// 等來源算好、開暫存檔、先把空間配好（平行寫不會一直改檔案大小；空間不夠在這裡就知道）
static wr_err wr_open_file(qwc_job *j) {
    if (cudaEventSynchronize(j->ready) != cudaSuccess) return (wr_err){"CUDA 同步失敗", 0, false};
    if (!dio_open(&j->f, j->tmp, O_WRONLY | O_CREAT | O_TRUNC)) return (wr_err){"開不了暫存檔", errno, false};
    const size_t n = (qwc_size(&j->m) + DIO_ALIGN - 1) / DIO_ALIGN * DIO_ALIGN; // 含檔尾補的 0
    while (fallocate(j->f.p, 0, 0, (off_t)n)) {
        if (errno == EINTR) continue;
        if (errno == EOPNOTSUPP) break;
        return (wr_err){"寫檔失敗", errno, false};
    }
    return (wr_err){0};
}
static wr_err wr_chunk(qwc_job *j, size_t o, char *b, cudaStream_t s) {
    const size_t sz = qwc_size(&j->m), e = o + DIO_CHUNK < sz ? o + DIO_CHUNK : sz;
    bool ok = true;
    for (size_t q = o; q < e && ok;) {
        const piece p = piece_at(&j->m, q, e);
        if (p.kind == P_HOST) memcpy(b + (q - o), p.p, p.n);
        else ok = cudaMemcpyAsync(b + (q - o), p.p, p.n, cudaMemcpyDeviceToHost, s) == cudaSuccess;
        q += p.n;
    }
    if (cudaStreamSynchronize(s) != cudaSuccess || !ok) return (wr_err){"從 GPU 複製失敗", 0, false};
    for (size_t q = o; q < e;) {
        const piece p = piece_at(&j->m, q, e);
        if (!fin_piece(&p, b + (q - o))) return (wr_err){"狀態或 KV 有非有限值", 0, true};
        q += p.n;
    }
    const size_t n = (e - o + DIO_ALIGN - 1) / DIO_ALIGN * DIO_ALIGN; // 檔尾補 0 到對齊，寫完再截掉
    memset(b + (e - o), 0, n - (e - o));
    if (dio_rw(&j->f, true, b, n, o) < 0) return (wr_err){"寫檔失敗", errno, false};
    return (wr_err){0};
}
static void set_err(qwc_job *j, wr_err r) {
    if (r.why && !j->why) { j->why = r.why; j->er = r.er; j->nf = r.nf; }
}
static void wr_close_file(qwc_job *j) {
    if (j->f.p >= 0) {
        if (!j->why && ftruncate(j->f.p, (off_t)qwc_size(&j->m))) set_err(j, (wr_err){"寫檔失敗", errno, false});
        const int er = dio_close(&j->f);
        if (er) set_err(j, (wr_err){"寫檔失敗", er, false});
        if (!j->why && rename(j->tmp, j->path)) set_err(j, (wr_err){"改名失敗", errno, false});
        if (j->why) unlink(j->tmp);
    }
}
static void *wr_thread(void *arg) {
    qwc_wr *w = arg;
    const int id = atomic_fetch_add(&w->id, 1);
    pthread_mutex_lock(&w->mu);
    for (;;) {
        qwc_job *j = w->head;
        while (j && j->phase != JOB_NEW && !(j->phase == JOB_WRITING && !j->why && j->off < qwc_size(&j->m))) j = j->next;
        if (!j) {
            if (w->stop) break;
            pthread_cond_wait(&w->work, &w->mu);
            continue;
        }
        wr_err r;
        j->nin++;
        if (j->phase == JOB_NEW) {
            j->phase = JOB_OPENING;
            pthread_mutex_unlock(&w->mu);
            r = wr_open_file(j);
            pthread_mutex_lock(&w->mu);
            j->phase = JOB_WRITING;
            pthread_cond_broadcast(&w->work);
        } else {
            const size_t o = j->off;
            j->off += DIO_CHUNK;
            pthread_mutex_unlock(&w->mu);
            r = wr_chunk(j, o, w->buf + (size_t)id * DIO_CHUNK, w->s[id]);
            pthread_mutex_lock(&w->mu);
        }
        set_err(j, r);
        if (--j->nin || !(j->why || j->off >= qwc_size(&j->m))) continue;
        j->phase = JOB_CLOSING; // 最後一塊（或失敗後最後一個還在做的）：收尾
        pthread_mutex_unlock(&w->mu);
        wr_close_file(j);
        w->fin(w->ctx, j);
        pthread_mutex_lock(&w->mu);
        j->phase = JOB_DONE;
        pthread_cond_broadcast(&w->done);
    }
    pthread_mutex_unlock(&w->mu);
    return NULL;
}
void qwc_wr_close(qwc_wr *w) {
    if (!w) return;
    pthread_mutex_lock(&w->mu);
    w->stop = true;
    pthread_cond_broadcast(&w->work);
    pthread_mutex_unlock(&w->mu);
    for (int i = 0; i < w->nt; i++) pthread_join(w->th[i], NULL);
    for (int i = 0; i < DIO_NT; i++) if (w->s[i]) cudaStreamDestroy(w->s[i]);
    if (w->buf) cudaFreeHost(w->buf);
    pthread_cond_destroy(&w->work);
    pthread_cond_destroy(&w->done);
    pthread_mutex_destroy(&w->mu);
    free(w);
}
qwc_wr *qwc_wr_open(void (*fin)(void *ctx, qwc_job *j), void *ctx) {
    qwc_wr *w = calloc(1, sizeof *w);
    if (!w) return NULL;
    pthread_mutex_init(&w->mu, NULL);
    pthread_cond_init(&w->work, NULL);
    pthread_cond_init(&w->done, NULL);
    w->fin = fin;
    w->ctx = ctx;
    bool ok = cudaMallocHost((void **)&w->buf, (size_t)DIO_NT * DIO_CHUNK) == cudaSuccess;
    for (int i = 0; i < DIO_NT && ok; i++) ok = cudaStreamCreateWithFlags(&w->s[i], cudaStreamNonBlocking) == cudaSuccess;
    while (ok && w->nt < DIO_NT && !pthread_create(&w->th[w->nt], NULL, wr_thread, w)) w->nt++;
    if (w->nt) return w;
    qwc_wr_close(w);
    return NULL;
}
void qwc_wr_push(qwc_wr *w, qwc_job *j) {
    j->f.d = j->f.p = -1;
    j->next = NULL;
    pthread_mutex_lock(&w->mu);
    qwc_job **p = &w->head;
    while (*p) p = &(*p)->next;
    *p = j;
    pthread_cond_broadcast(&w->work);
    pthread_mutex_unlock(&w->mu);
}
static int pending(const qwc_wr *w) { // 要拿著 mu
    int n = 0;
    for (const qwc_job *j = w->head; j; j = j->next) n += j->phase != JOB_DONE;
    return n;
}
static qwc_job *find(qwc_wr *w, uint64_t h, int len) { // 要拿著 mu
    qwc_job *j = w->head;
    while (j && (j->phase == JOB_DONE || j->h != h || j->len != len)) j = j->next;
    return j;
}
void qwc_wr_wait(qwc_wr *w, int left) {
    pthread_mutex_lock(&w->mu);
    while (pending(w) > left) pthread_cond_wait(&w->done, &w->mu);
    pthread_mutex_unlock(&w->mu);
}
void qwc_wr_wait_for(qwc_wr *w, uint64_t h, int len) {
    pthread_mutex_lock(&w->mu);
    while (find(w, h, len)) pthread_cond_wait(&w->done, &w->mu);
    pthread_mutex_unlock(&w->mu);
}
qwc_job *qwc_wr_reap(qwc_wr *w) {
    pthread_mutex_lock(&w->mu);
    qwc_job **p = &w->head;
    while (*p && (*p)->phase != JOB_DONE) p = &(*p)->next;
    qwc_job *j = *p;
    if (j) *p = j->next;
    pthread_mutex_unlock(&w->mu);
    return j;
}
int qwc_wr_count(qwc_wr *w) {
    pthread_mutex_lock(&w->mu);
    const int n = pending(w);
    pthread_mutex_unlock(&w->mu);
    return n;
}
bool qwc_wr_has(qwc_wr *w, uint64_t h, int len, bool ev) {
    pthread_mutex_lock(&w->mu);
    qwc_job *j = find(w, h, len);
    if (j && ev && j->phase != JOB_CLOSING) j->ev = true; // 收尾時 fin 正在讀它
    pthread_mutex_unlock(&w->mu);
    return j != NULL;
}
int qwc_wr_list(qwc_wr *w, sm_pfx *c, int cap) {
    int n = 0;
    pthread_mutex_lock(&w->mu);
    for (const qwc_job *j = w->head; j && n < cap; j = j->next)
        if (j->phase != JOB_DONE) { c[n] = (sm_pfx){j->h, j->len, n}; n++; }
    pthread_mutex_unlock(&w->mu);
    return n;
}
