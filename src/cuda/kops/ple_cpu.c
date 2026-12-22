// kops：PLE 的 CPU 部分：n-gram 雜湊（同 Strata engine 的 PleHash::rows，src/q4lite/q4_ple.cpp）+ BF16 / Q8_0 查表 + FWHT-128
// （kops_ple_cpu_new_raw：不做 FWHT，給 GGUF 的原始基底 key / value）
// （Strata 的 PLE-Q8_0.gguf per_layer_token_embd，21.76 GB，mmap 在 CPU；GPU 不碰）。
// 查出來的每個 head（128 維）做 FWHT-128：key_proj / value_proj 是 S8_K（旋轉域）。FWHT 的算式同 common.cuh 的 fwht128_warp
// （Strata 的 fwht128，MIT，聲明見 common.cuh），GPU 查表 kops_ple_gather_gpu 與這裡逐位元相同（ple_cpu.o 用 -ffp-contract=off 編）。
// 背景執行緒池：kops_ple_submit 叫醒工作執行緒，16·n 列分給它們；全部做完時序號加一並寫進 pinned 的 flag（release），
// GPU 上的 kops_ple_wait 看到序號就繼續。表沒在 page cache 時一列一次缺頁（~100 µs），多個執行緒可以同時等。
#include "kops.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

enum { PLE_NMAX = 64 }; // 一次最多幾個位置

struct kops_ple_cpu {
    kops_ple_tab t;
    size_t rowb; // 一列的位元組數
    bool raw;    // true：不做 FWHT（kops_ple_cpu_new_raw，GGUF 的 key / value 是原始基底）
    int nth; // 背景執行緒數
    pthread_t *th;
    pthread_mutex_t mu;
    pthread_cond_t cv, done_cv;
    uint64_t gen;     // 第幾份工作（叫醒用）
    bool quit, busy;
    // 目前的工作
    int32_t tk[PLE_NMAX + 2]; // tk[0..1] = 前兩個 token，tk[2 + i] = 第 i 個位置的 token
    int n;
    float *dst;
    _Atomic int next, left;
    uint32_t seq;
    volatile uint32_t *flag;
};

static float h2f(uint16_t h) {
    const uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t u;
    if (e == 0) {
        if (m == 0) u = s;
        else { // subnormal
            int k = 0;
            uint32_t mm = m;
            while (!(mm & 1024)) { mm <<= 1; k++; }
            u = s | ((uint32_t)(113 - k) << 23) | ((mm & 1023) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 112) << 23) | (m << 13);
    float f;
    memcpy(&f, &u, 4);
    return f;
}

// 位置 p（tk[p]，tk[p − 1]、tk[p − 2] 是前兩個）第 h 個 head 的列
// Strata：中間有 EOS 就切斷 context（那個位置當成 EOS）；0–7 bigram、8–15 trigram；mixed 是 uint64，模數取無號的
static inline uint64_t ng_row(const kops_ple_tab *t, int64_t t0, int64_t t1, int64_t t2, int h) {
    const int64_t eos = t->eos;
    const int64_t s1 = t1 != eos ? t1 : eos, s2 = (t1 != eos && t2 != eos) ? t2 : eos;
    uint64_t mixed = (uint64_t)t0 * (uint64_t)t->mult[0] ^ (uint64_t)s1 * (uint64_t)t->mult[1];
    if (h >= 8) mixed ^= (uint64_t)s2 * (uint64_t)t->mult[2];
    return mixed % (uint64_t)t->size[h] + (uint64_t)t->off[h];
}

// FWHT-128（同 Strata 的 CPU fwht128：跨度 1、2 … 64，(a, b) → (a + b, a − b)，最後 × 1/√128）
static void fwht128(float *v) {
    for (int h = 1; h < 128; h <<= 1)
        for (int i = 0; i < 128; i += 2 * h)
            for (int j = i; j < i + h; j++) {
                const float a = v[j], c = v[j + h];
                v[j] = a + c;
                v[j + h] = a - c;
            }
    for (int i = 0; i < 128; i++) v[i] *= 0.08838834764831845f;
}

void kops_ple_rows(const kops_ple_tab *t, const int32_t *tk, int p, uint64_t rows[16]) {
    for (int h = 0; h < 16; h++) rows[h] = ng_row(t, tk[p], tk[p - 1], tk[p - 2], h);
}

// 一個單位：第 i 個位置、第 h 個 head → dst[i][h·dim …]
static void do_unit(kops_ple_cpu *c, int u) {
    const int i = u / 16, h = u % 16, dim = c->t.dim;
    uint64_t row = ng_row(&c->t, c->tk[2 + i], c->tk[1 + i], c->tk[i], h);
    if (row >= c->t.nrows) row = 0; // 不該發生（表的列數 = Σ size）
    const uint8_t *r = c->t.tab + row * c->rowb;
    float *o = c->dst + (size_t)i * KOPS_D + h * dim;
    if (c->t.fmt == KOPS_BF16) {
        for (int j = 0; j < dim; j++) {
            uint16_t b;
            memcpy(&b, r + 2 * j, 2);
            const uint32_t w = (uint32_t)b << 16;
            memcpy(&o[j], &w, 4);
        }
    } else { // Q8_0：32 值 / 34 位元組（d f16、32 個 int8）
        for (int k = 0; k < dim / 32; k++) {
            const uint8_t *b = r + k * 34;
            uint16_t dh;
            memcpy(&dh, b, 2);
            const float d = h2f(dh);
            for (int j = 0; j < 32; j++) o[k * 32 + j] = d * (float)(int8_t)b[2 + j];
        }
    }
    if (!c->raw) fwht128(o);
}

static void finish(kops_ple_cpu *c) {
    pthread_mutex_lock(&c->mu);
    c->seq++;
    if (c->flag) __atomic_store_n(c->flag, c->seq, __ATOMIC_RELEASE);
    c->busy = false;
    pthread_cond_broadcast(&c->done_cv);
    pthread_mutex_unlock(&c->mu);
}

// 拿單位來做；做完最後一個的人收尾
static void work(kops_ple_cpu *c) {
    for (;;) {
        // 晚到的執行緒可能拿到下一份工作的單位：n 在 next 之前寫好（release / acquire），每次重讀
        const int u = atomic_fetch_add_explicit(&c->next, 1, memory_order_acq_rel);
        if (u >= c->n * 16) return;
        do_unit(c, u);
        if (atomic_fetch_sub_explicit(&c->left, 1, memory_order_acq_rel) == 1) finish(c);
    }
}

static void *worker(void *arg) {
    kops_ple_cpu *c = arg;
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&c->mu);
        while (!c->quit && c->gen == seen) pthread_cond_wait(&c->cv, &c->mu);
        if (c->quit) { pthread_mutex_unlock(&c->mu); return NULL; }
        seen = c->gen;
        pthread_mutex_unlock(&c->mu);
        work(c);
    }
}

static kops_ple_cpu *ple_cpu_new(const kops_ple_tab *t, int nthreads, volatile uint32_t *flag, bool raw) {
    const size_t rowb = kops_ple_rowb(t->fmt, t->dim);
    if (!rowb || t->dim != KOPS_PLE_DIM) return NULL;
    kops_ple_cpu *c = calloc(1, sizeof *c);
    if (!c) return NULL;
    c->t = *t;
    c->rowb = rowb;
    c->raw = raw;
    c->flag = flag;
    c->nth = nthreads > 1 ? nthreads - 1 : 0; // 背景執行緒（呼叫端算一個）；0：submit 在呼叫端直接做完
    pthread_mutex_init(&c->mu, NULL);
    pthread_cond_init(&c->cv, NULL);
    pthread_cond_init(&c->done_cv, NULL);
    c->th = calloc((size_t)c->nth, sizeof(pthread_t));
    for (int i = 0; i < c->nth; i++)
        if (pthread_create(&c->th[i], NULL, worker, c)) { c->nth = i; break; }
    if (flag) __atomic_store_n(flag, 0u, __ATOMIC_RELEASE);
    return c;
}

kops_ple_cpu *kops_ple_cpu_new(const kops_ple_tab *t, int nthreads, volatile uint32_t *flag) { return ple_cpu_new(t, nthreads, flag, false); }
kops_ple_cpu *kops_ple_cpu_new_raw(const kops_ple_tab *t, int nthreads, volatile uint32_t *flag) { return ple_cpu_new(t, nthreads, flag, true); }

void kops_ple_cpu_free(kops_ple_cpu *c) {
    if (!c) return;
    kops_ple_cpu_join(c);
    pthread_mutex_lock(&c->mu);
    c->quit = true;
    pthread_cond_broadcast(&c->cv);
    pthread_mutex_unlock(&c->mu);
    for (int i = 0; i < c->nth; i++) pthread_join(c->th[i], NULL);
    free(c->th);
    pthread_mutex_destroy(&c->mu);
    pthread_cond_destroy(&c->cv);
    pthread_cond_destroy(&c->done_cv);
    free(c);
}

void kops_ple_cpu_join(kops_ple_cpu *c) {
    pthread_mutex_lock(&c->mu);
    while (c->busy) pthread_cond_wait(&c->done_cv, &c->mu);
    pthread_mutex_unlock(&c->mu);
}

uint32_t kops_ple_submit(kops_ple_cpu *c, const int32_t *tk, int p0, int n, float *dst) {
    if (n > PLE_NMAX) n = PLE_NMAX;
    kops_ple_cpu_join(c);
    pthread_mutex_lock(&c->mu);
    for (int i = 0; i < n + 2; i++) c->tk[i] = tk[p0 - 2 + i];
    c->n = n;
    c->dst = dst;
    atomic_store_explicit(&c->left, n * 16, memory_order_relaxed);
    atomic_store_explicit(&c->next, 0, memory_order_release);
    c->busy = true;
    c->gen++;
    const uint32_t s = c->seq + 1;
    pthread_cond_broadcast(&c->cv);
    pthread_mutex_unlock(&c->mu);
    if (c->nth == 0) work(c); // 沒有背景執行緒：直接做完
    return s;
}

void kops_ple_gather(kops_ple_cpu *c, const int32_t *tk, int p0, int n, float *dst) {
    while (n > 0) {
        const int m = n < PLE_NMAX ? n : PLE_NMAX;
        kops_ple_submit(c, tk, p0, m, dst);
        work(c); // 呼叫端也一起做
        kops_ple_cpu_join(c);
        p0 += m;
        n -= m;
        dst += (size_t)m * KOPS_D;
    }
}
