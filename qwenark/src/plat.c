// qwenark: Linux 平台層（說明見 plat.h）
#include "plat.h"
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

double qw_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

// ---------------------------------------------------------------- 記憶體
bool plat_meminfo(plat_mem *m) {
    memset(m, 0, sizeof *m);
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return false;
    char k[64];
    unsigned long long v;
    while (fscanf(f, "%63s %llu kB\n", k, &v) == 2) {
        v *= 1024;
        if (!strcmp(k, "MemTotal:")) m->total = v;
        else if (!strcmp(k, "MemAvailable:")) m->avail = v;
        else if (!strcmp(k, "MemFree:")) m->free = v;
        else if (!strcmp(k, "Cached:")) m->cached = v;
        else if (!strcmp(k, "SwapTotal:")) m->swap_total = v;
        else if (!strcmp(k, "SwapFree:")) m->swap_free = v;
    }
    fclose(f);
    return m->total > 0;
}
unsigned long long plat_mem_total(void) {
    plat_mem m;
    return plat_meminfo(&m) ? m.total : 0;
}
int plat_mem_level(void) {
    plat_mem m;
    if (!plat_meminfo(&m) || !m.total) return -1;
    return (int)(m.avail * 100 / m.total);
}
double plat_swap_used_gb(void) {
    plat_mem m;
    if (!plat_meminfo(&m)) return -1;
    return m.swap_total >= m.swap_free ? (double)(m.swap_total - m.swap_free) / 1e9 : 0;
}
double plat_mem_pressure(void) {
    FILE *f = fopen("/proc/pressure/memory", "r");
    if (!f) return -1;
    double a = -1;
    if (fscanf(f, "some avg10=%lf", &a) != 1) a = -1;
    fclose(f);
    return a;
}
long long plat_rss_bytes(void) { // async-signal-safe：open / read / close，不用 stdio
    const int fd = open("/proc/self/statm", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    char b[128];
    const ssize_t n = read(fd, b, sizeof b - 1);
    close(fd);
    if (n <= 0) return -1;
    b[n] = 0;
    const char *p = b;
    while (*p && *p != ' ') p++; // 第一欄 size，第二欄 resident（頁）
    while (*p == ' ') p++;
    long long pages = 0;
    if (*p < '0' || *p > '9') return -1;
    while (*p >= '0' && *p <= '9') pages = pages * 10 + (*p++ - '0');
    return pages * (long long)sysconf(_SC_PAGESIZE);
}

// ---------------------------------------------------------------- 執行緒、定時器、signal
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

// ---------------------------------------------------------------- NVML（dlopen）
typedef struct { unsigned gpu, memory; } nvml_util;
typedef struct { unsigned pid; unsigned long long used; unsigned gi, ci; } nvml_proc; // nvml.h 的 nvmlProcessInfo_t（v2 / v3 的版面）
static struct {
    pthread_once_t once;
    bool ok;
    void *dev;
    int (*util)(void *, nvml_util *);
    // dashboard 的感測值（找不到的符號是 NULL：那一項回 -1）
    int (*temp)(void *, int, unsigned *);         // nvmlDeviceGetTemperature（sensor 0 = GPU）
    int (*power)(void *, unsigned *);             // nvmlDeviceGetPowerUsage（mW）
    int (*plimit)(void *, unsigned *);            // nvmlDeviceGetEnforcedPowerLimit（mW）
    int (*mem)(void *, unsigned long long *);     // nvmlDeviceGetMemoryInfo（nvmlMemory_t：total、free、used）
    int (*pgen)(void *, unsigned *), (*pgenmax)(void *, unsigned *), (*pwidth)(void *, unsigned *), (*pwidthmax)(void *, unsigned *);
    int (*prx)(void *, int, unsigned *);          // nvmlDeviceGetPcieThroughput（counter 1 = RX，KB/s）
    int (*procs[2])(void *, unsigned *, nvml_proc *); // nvmlDevice{Compute,Graphics}RunningProcesses_v3
    bool ats;                                     // nvmlDeviceGetAddressingMode = NVML_DEVICE_ADDRESSING_MODE_ATS（2）
    int c2c_links;                                // nv_init 讀一次：NVLink-C2C 上線的 link 數（0 = 沒有 C2C）
    double c2c_gb_s;                              // 上線 link 的最高頻寬合計（GB/s）
    char name[96];
} nv = {.once = PTHREAD_ONCE_INIT};
// nvml.h 的 nvmlFieldValue_t（nvmlValue_t 是 8 bytes 的 union）與 nvmlC2cModeInfo_v1_t
typedef struct { unsigned field, scope; long long ts, latency; int vtype, ret; unsigned long long v; } nvml_field;
enum { NVML_FI_C2C_LINK_COUNT = 170, NVML_FI_C2C_LINK_STATUS = 171, NVML_FI_C2C_LINK_MAX_BW = 172, NVML_ADDR_ATS = 2 };
// C2C：link 數、每條的狀態（1 = 上線）與最高頻寬（MBps）。nv_init 裡呼叫
static void nv_c2c(void *h) {
    int (*mode)(void *, unsigned *) = (int (*)(void *, unsigned *))dlsym(h, "nvmlDeviceGetC2cModeInfoV");
    int (*fields)(void *, int, nvml_field *) = (int (*)(void *, int, nvml_field *))dlsym(h, "nvmlDeviceGetFieldValues");
    unsigned on = 0;
    if (!mode || !fields || mode(nv.dev, &on) != 0 || !on) return;
    nvml_field c = {.field = NVML_FI_C2C_LINK_COUNT};
    if (fields(nv.dev, 1, &c) != 0 || c.ret != 0) return;
    const int n = c.v > 32 ? 32 : (int)c.v;
    nvml_field f[64];
    for (int i = 0; i < n; i++) {
        f[2 * i] = (nvml_field){.field = NVML_FI_C2C_LINK_STATUS, .scope = (unsigned)i};
        f[2 * i + 1] = (nvml_field){.field = NVML_FI_C2C_LINK_MAX_BW, .scope = (unsigned)i};
    }
    if (n <= 0 || fields(nv.dev, 2 * n, f) != 0) return;
    for (int i = 0; i < n; i++) {
        if (f[2 * i].ret != 0 || (unsigned)f[2 * i].v != 1 || f[2 * i + 1].ret != 0) continue; // vtype 是 unsigned int：取低 32 位
        nv.c2c_links++;
        nv.c2c_gb_s += (unsigned)f[2 * i + 1].v / 1000.0;
    }
}
static void nv_init(void) {
    void *h = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) return;
    int (*init)(void) = (int (*)(void))dlsym(h, "nvmlInit_v2");
    int (*get)(unsigned, void **) = (int (*)(unsigned, void **))dlsym(h, "nvmlDeviceGetHandleByIndex_v2");
    int (*name)(void *, char *, unsigned) = (int (*)(void *, char *, unsigned))dlsym(h, "nvmlDeviceGetName");
    nv.util = (int (*)(void *, nvml_util *))dlsym(h, "nvmlDeviceGetUtilizationRates");
    if (!init || !get || !nv.util || init() != 0 || get(0, &nv.dev) != 0) return;
    if (name) name(nv.dev, nv.name, sizeof nv.name);
    nv.temp = (int (*)(void *, int, unsigned *))dlsym(h, "nvmlDeviceGetTemperature");
    nv.power = (int (*)(void *, unsigned *))dlsym(h, "nvmlDeviceGetPowerUsage");
    nv.plimit = (int (*)(void *, unsigned *))dlsym(h, "nvmlDeviceGetEnforcedPowerLimit");
    nv.mem = (int (*)(void *, unsigned long long *))dlsym(h, "nvmlDeviceGetMemoryInfo");
    nv.pgen = (int (*)(void *, unsigned *))dlsym(h, "nvmlDeviceGetCurrPcieLinkGeneration");
    nv.pgenmax = (int (*)(void *, unsigned *))dlsym(h, "nvmlDeviceGetMaxPcieLinkGeneration");
    nv.pwidth = (int (*)(void *, unsigned *))dlsym(h, "nvmlDeviceGetCurrPcieLinkWidth");
    nv.pwidthmax = (int (*)(void *, unsigned *))dlsym(h, "nvmlDeviceGetMaxPcieLinkWidth");
    nv.prx = (int (*)(void *, int, unsigned *))dlsym(h, "nvmlDeviceGetPcieThroughput");
    nv.procs[0] = (int (*)(void *, unsigned *, nvml_proc *))dlsym(h, "nvmlDeviceGetComputeRunningProcesses_v3");
    nv.procs[1] = (int (*)(void *, unsigned *, nvml_proc *))dlsym(h, "nvmlDeviceGetGraphicsRunningProcesses_v3");
    int (*amode)(void *, unsigned *) = (int (*)(void *, unsigned *))dlsym(h, "nvmlDeviceGetAddressingMode");
    unsigned am[2] = {(unsigned)sizeof am | 1u << 24, 0}; // nvmlDeviceAddressingMode_v1_t：version = NVML_STRUCT_VERSION(..., 1)、value
    nv.ats = amode && amode(nv.dev, am) == 0 && am[1] == NVML_ADDR_ATS;
    nv_c2c(h);
    nv.ok = true;
}
// NVML 程序清單裡的 GPU 記憶體：全部（compute + graphics，同一個 pid 只算一次）與這個程序的（bytes；-1 = 讀不到 / 不在清單）
static void nv_proc_mem(double *all, double *self) {
    *all = *self = -1;
    static nvml_proc p[2][256];
    unsigned n[2] = {0, 0};
    for (int k = 0; k < 2; k++) {
        n[k] = 256;
        if (!nv.procs[k] || nv.procs[k](nv.dev, &n[k], p[k]) != 0) return; // 超過 256 個程序（Insufficient Size）也當讀不到
    }
    const unsigned me = (unsigned)getpid();
    double sum = 0;
    for (int k = 0; k < 2; k++)
        for (unsigned i = 0; i < n[k]; i++) {
            bool dup = false;
            for (unsigned j = 0; k == 1 && j < n[0] && !dup; j++) dup = p[0][j].pid == p[1][i].pid;
            if (p[k][i].used == ~0ULL || dup) continue; // NVML_VALUE_NOT_AVAILABLE
            sum += (double)p[k][i].used;
            if (p[k][i].pid == me) *self = (double)p[k][i].used;
        }
    *all = sum;
}
void plat_gpu_read(plat_gpu_sensors *s) {
    *s = (plat_gpu_sensors){-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 0, false};
    pthread_once(&nv.once, nv_init);
    if (!nv.ok) return;
    unsigned v;
    if (nv.temp && nv.temp(nv.dev, 0, &v) == 0) s->temp_c = v;
    if (nv.power && nv.power(nv.dev, &v) == 0) s->power_w = v / 1000.0;
    if (nv.plimit && nv.plimit(nv.dev, &v) == 0 && v > 0) s->power_limit_w = v / 1000.0;
    unsigned long long m[3]; // nvmlMemory_t（v1）：total、free、used
    const int mr = nv.mem ? nv.mem(nv.dev, m) : -1;
    if (mr == 0 && m[0] > 0) { s->mem_total = (double)m[0]; s->mem_used = (double)m[2]; }
    double all, self;
    nv_proc_mem(&all, &self);
    s->mem_proc = self;
    // 統一記憶體：沒有自己的顯示記憶體（Not Supported = 3），GPU 經 ATS 用系統 RAM：用量 = GPU 程序用的合計
    s->unified = mr == 3 && nv.ats;
    if (s->unified) s->mem_used = all;
    s->c2c_links = nv.c2c_links;
    if (nv.c2c_links > 0) s->c2c_gb_s = nv.c2c_gb_s;
    if (nv.pgen && nv.pgen(nv.dev, &v) == 0 && v > 0) s->pcie_gen = (int)v;
    if (nv.pgenmax && nv.pgenmax(nv.dev, &v) == 0 && v > 0) s->pcie_gen_max = (int)v;
    if (nv.pwidth && nv.pwidth(nv.dev, &v) == 0 && v > 0) s->pcie_width = (int)v;
    if (nv.pwidthmax && nv.pwidthmax(nv.dev, &v) == 0 && v > 0) s->pcie_width_max = (int)v;
    if (nv.prx && nv.prx(nv.dev, 1, &v) == 0) s->pcie_rx_mb = v / 1024.0;
}
int plat_gpu_util(void) {
    pthread_once(&nv.once, nv_init);
    if (!nv.ok) return -1;
    nvml_util u;
    return nv.util(nv.dev, &u) == 0 ? (int)u.gpu : -1;
}
const char *plat_gpu_name(void) {
    pthread_once(&nv.once, nv_init);
    return nv.ok && nv.name[0] ? nv.name : NULL;
}
