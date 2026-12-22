// 平台層裡 Linux 與 macOS 相同的部分：背景執行緒、定時器、signal 執行緒（說明見 plat.h）
#include "plat.h"
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <time.h>

bool plat_thread_nosig(void *(*fn)(void *), void *arg) {
    sigset_t all, old;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &old);
    pthread_t t;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    const int r = pthread_create(&t, &at, fn, arg);
    pthread_attr_destroy(&at);
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    return r == 0;
}

typedef struct {
    double first, every;
    void (*fn)(void *);
    void *ctx;
} timer_arg;
static void sleep_s(double s) {
    struct timespec ts = {.tv_sec = (time_t)s, .tv_nsec = (long)((s - (double)(time_t)s) * 1e9)};
    while (nanosleep(&ts, &ts)) {}
}
static void *timer_main(void *p) {
    timer_arg a = *(timer_arg *)p;
    free(p);
    sleep_s(a.first);
    for (;;) {
        a.fn(a.ctx);
        sleep_s(a.every);
    }
    return NULL;
}
bool plat_timer_start(double first_s, double interval_s, void (*fn)(void *ctx), void *ctx) {
    timer_arg *a = malloc(sizeof *a);
    if (!a) return false;
    *a = (timer_arg){first_s, interval_s > 0 ? interval_s : 1, fn, ctx};
    if (!plat_thread_nosig(timer_main, a)) { free(a); return false; }
    return true;
}

typedef struct {
    sigset_t set;
    void (*fn)(int, void *);
    void *ctx;
} sigw_arg;
static void *sigw_main(void *p) {
    sigw_arg *a = p;
    for (;;) {
        int sig = 0;
        if (sigwait(&a->set, &sig)) continue;
        a->fn(sig, a->ctx);
    }
    return NULL;
}
bool plat_sigwait_start(const int *sigs, int n, void (*fn)(int sig, void *ctx), void *ctx) {
    sigw_arg *a = calloc(1, sizeof *a);
    if (!a) return false;
    sigemptyset(&a->set);
    for (int i = 0; i < n; i++) sigaddset(&a->set, sigs[i]);
    a->fn = fn;
    a->ctx = ctx;
    pthread_sigmask(SIG_BLOCK, &a->set, NULL); // 呼叫者（main）與之後建立的執行緒都擋著：只有 sigwait 收得到
    pthread_t t;
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    const int r = pthread_create(&t, &at, sigw_main, a);
    pthread_attr_destroy(&at);
    return r == 0;
}
