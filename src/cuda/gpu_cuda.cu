// qwenark CUDA 後端（gpu.h 的實作）。nvcc -arch=sm_121a 編譯，C 的部分只看到 gpu.h。
// kernel 直接編進執行檔：每個 kernel 在下面的 kernel 表登記名稱，qw_kernel_get 依名稱找（不用 NVRTC / cubin 檔）。
#include "gpu.h"
#include <cuda_runtime.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// ---------------------------------------------------------------- 錯誤
static thread_local char g_err[512];
static void seterr(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_err, sizeof g_err, fmt, ap);
    va_end(ap);
}
#define CK(call, ret)                                                                              \
    do {                                                                                           \
        cudaError_t e_ = (call);                                                                   \
        if (e_ != cudaSuccess) {                                                                   \
            seterr("%s：%s（%s:%d）", #call, cudaGetErrorString(e_), __FILE__, __LINE__);         \
            return ret;                                                                            \
        }                                                                                          \
    } while (0)
extern "C" const char *qw_gpu_error(void) { return g_err; }

// ---------------------------------------------------------------- 測試用 kernel（證明工具鏈能用；也給 tests/gpu_smoke.c）
// y[i] = a·x[i] + y[i]
__global__ void k_saxpy(float *y, const float *x, float a, unsigned n) {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory"); // PDL：等前一個 kernel 的資料（沒有 PDL 時立即通過）
#endif
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = a * x[i] + y[i];
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}
// 回報編譯的架構與一個簡單的歸約（out[0] = __CUDA_ARCH__，out[1] = Σ x）
__global__ void k_probe(unsigned *out, const unsigned *x, unsigned n) {
    __shared__ unsigned s[256];
    unsigned v = 0;
    for (unsigned i = threadIdx.x; i < n; i += blockDim.x) v += x[i];
    s[threadIdx.x] = v;
    __syncthreads();
    for (unsigned w = blockDim.x / 2; w; w >>= 1) {
        if (threadIdx.x < w) s[threadIdx.x] += s[threadIdx.x + w];
        __syncthreads();
    }
    if (!threadIdx.x) {
#ifdef __CUDA_ARCH__
        out[0] = __CUDA_ARCH__;
#endif
        out[1] = s[0];
    }
}
// 空 kernel（量 launch / graph node 成本）
__global__ void k_empty(void) {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}
// 64-bit FNV-1a 的分塊版：每個 block 算一段的 sum + xor（loader 驗證用；out[2·blockIdx] = Σ, out[2·blockIdx+1] = ⊕）
__global__ void k_bytesum(unsigned long long *out, const unsigned char *p, unsigned long long n, unsigned long long per) {
    const unsigned long long lo = (unsigned long long)blockIdx.x * per, hi = lo + per < n ? lo + per : n;
    unsigned long long s = 0, x = 0;
    for (unsigned long long i = lo + threadIdx.x; i < hi; i += blockDim.x) { s += p[i]; x ^= (unsigned long long)p[i] << ((i & 7) * 8); }
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); x ^= __shfl_xor_sync(0xffffffffu, x, o); }
    __shared__ unsigned long long ss[32], sx[32];
    if ((threadIdx.x & 31) == 0) { ss[threadIdx.x >> 5] = s; sx[threadIdx.x >> 5] = x; }
    __syncthreads();
    if (!threadIdx.x) {
        for (unsigned w = 1; w < blockDim.x / 32; w++) { s += ss[w]; x ^= sx[w]; }
        out[2 * blockIdx.x] = s;
        out[2 * blockIdx.x + 1] = x;
    }
}

struct qw_kernel {
    const char *name;
    const void *fn;
};
static const qw_kernel KTAB[] = {
    {"saxpy", (const void *)k_saxpy},
    {"probe", (const void *)k_probe},
    {"empty", (const void *)k_empty},
    {"bytesum", (const void *)k_bytesum},
};

// ---------------------------------------------------------------- 裝置
struct qw_gpu {
    int dev;
    cudaDeviceProp prop;
    size_t allocated, budget, headroom;
};
struct qw_stream { cudaStream_t s; };
struct qw_event { cudaEvent_t e; };
struct qw_graph { cudaGraphExec_t exec; cudaGraph_t graph; int nodes; };

static double env_gb(const char *k, double def) {
    const char *v = getenv(k);
    return v && *v ? atof(v) : def;
}
// /proc/meminfo 的 MemAvailable（bytes；0 = 讀不到）
static size_t mem_avail(void) {
    FILE *f = fopen("/proc/meminfo", "r");
    if (!f) return 0;
    char k[64];
    unsigned long long v, r = 0;
    while (fscanf(f, "%63s %llu kB\n", k, &v) == 2)
        if (!strcmp(k, "MemAvailable:")) { r = v * 1024; break; }
    fclose(f);
    return (size_t)r;
}

extern "C" qw_gpu *qw_gpu_open(void) {
    int n = 0;
    CK(cudaGetDeviceCount(&n), NULL);
    if (n < 1) { seterr("沒有 CUDA 裝置"); return NULL; }
    qw_gpu *g = (qw_gpu *)calloc(1, sizeof *g);
    g->dev = 0;
    if (cudaSetDevice(0) != cudaSuccess || cudaGetDeviceProperties(&g->prop, 0) != cudaSuccess) {
        seterr("cudaSetDevice / cudaGetDeviceProperties 失敗：%s", cudaGetErrorString(cudaGetLastError()));
        free(g);
        return NULL;
    }
    g->budget = (size_t)(env_gb("QW_GPU_MAX_GB", 100) * 1e9);
    g->headroom = (size_t)(env_gb("QW_GPU_HEADROOM_GB", 8) * 1e9);
    cudaFree(0); // 建 context
    return g;
}
extern "C" void qw_gpu_close(qw_gpu *g) {
    if (!g) return;
    cudaDeviceSynchronize();
    free(g);
}
extern "C" const char *qw_gpu_name(const qw_gpu *g) { return g ? g->prop.name : "?"; }
extern "C" int qw_gpu_sm_count(const qw_gpu *g) { return g ? g->prop.multiProcessorCount : 0; }
extern "C" void qw_gpu_mem_info(size_t *free_b, size_t *total_b) {
    size_t f = 0, t = 0;
    if (cudaMemGetInfo(&f, &t) != cudaSuccess) f = t = 0;
    if (free_b) *free_b = f;
    if (total_b) *total_b = t;
}
extern "C" size_t qw_gpu_allocated(const qw_gpu *g) { return g ? g->allocated : 0; }
extern "C" size_t qw_gpu_budget(const qw_gpu *g) { return g ? g->budget : 0; }
extern "C" bool qw_gpu_sync(qw_gpu *g) {
    (void)g;
    CK(cudaDeviceSynchronize(), false);
    return true;
}

extern "C" bool qw_dbuf_new(qw_gpu *g, size_t size, qw_dbuf *out) {
    memset(out, 0, sizeof *out);
    if (g->allocated + size > g->budget) {
        seterr("GPU 配置 %.2f GB 會超過預算（已配置 %.2f GB，上限 QW_GPU_MAX_GB = %.0f GB）", size / 1e9, g->allocated / 1e9, g->budget / 1e9);
        return false;
    }
    const size_t av = mem_avail();
    if (av && size + g->headroom > av) {
        seterr("GPU 配置 %.2f GB：系統可用記憶體只有 %.2f GB（要留 %.0f GB 餘裕，QW_GPU_HEADROOM_GB）", size / 1e9, av / 1e9, g->headroom / 1e9);
        return false;
    }
    void *p = NULL;
    CK(cudaMalloc(&p, size ? size : 1), false);
    out->dev = p;
    out->size = size;
    g->allocated += size;
    return true;
}
extern "C" void qw_dbuf_free(qw_gpu *g, qw_dbuf *b) {
    if (!b || !b->dev) return;
    cudaFree(b->dev);
    g->allocated -= b->size;
    b->dev = NULL;
    b->size = 0;
}

extern "C" void *qw_host_alloc(qw_gpu *g, size_t size) {
    (void)g;
    void *p = NULL;
    CK(cudaMallocHost(&p, size), NULL);
    return p;
}
extern "C" void qw_host_free(qw_gpu *g, void *p) {
    (void)g;
    if (p) cudaFreeHost(p);
}

// ---------------------------------------------------------------- stream / copy / event
extern "C" qw_stream *qw_stream_new(qw_gpu *g) {
    (void)g;
    qw_stream *s = (qw_stream *)calloc(1, sizeof *s);
    if (cudaStreamCreateWithFlags(&s->s, cudaStreamNonBlocking) != cudaSuccess) {
        seterr("cudaStreamCreateWithFlags 失敗");
        free(s);
        return NULL;
    }
    return s;
}
extern "C" void qw_stream_free(qw_stream *s) {
    if (!s) return;
    cudaStreamSynchronize(s->s);
    cudaStreamDestroy(s->s);
    free(s);
}
extern "C" struct CUstream_st *qw_stream_native(qw_stream *s) { return s ? s->s : nullptr; }

extern "C" bool qw_stream_sync(qw_stream *s) {
    CK(cudaStreamSynchronize(s->s), false);
    return true;
}
extern "C" bool qw_memcpy_h2d(qw_stream *s, void *dst, const void *src, size_t n) {
    CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyHostToDevice, s->s), false);
    return true;
}
extern "C" bool qw_memcpy_d2h(qw_stream *s, void *dst, const void *src, size_t n) {
    CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToHost, s->s), false);
    return true;
}
extern "C" bool qw_memcpy_d2d(qw_stream *s, void *dst, const void *src, size_t n) {
    CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, s->s), false);
    return true;
}
extern "C" bool qw_memset_d(qw_stream *s, void *dst, int v, size_t n) {
    CK(cudaMemsetAsync(dst, v, n, s->s), false);
    return true;
}

extern "C" qw_event *qw_event_new(bool timing) {
    qw_event *e = (qw_event *)calloc(1, sizeof *e);
    if (cudaEventCreateWithFlags(&e->e, timing ? cudaEventDefault : cudaEventDisableTiming) != cudaSuccess) {
        seterr("cudaEventCreate 失敗");
        free(e);
        return NULL;
    }
    return e;
}
extern "C" void qw_event_free(qw_event *e) {
    if (!e) return;
    cudaEventDestroy(e->e);
    free(e);
}
extern "C" bool qw_event_record(qw_event *e, qw_stream *s) {
    CK(cudaEventRecord(e->e, s->s), false);
    return true;
}
extern "C" bool qw_event_sync(qw_event *e) {
    CK(cudaEventSynchronize(e->e), false);
    return true;
}
extern "C" bool qw_event_done(qw_event *e) { return cudaEventQuery(e->e) == cudaSuccess; }
extern "C" bool qw_stream_wait(qw_stream *s, qw_event *e) {
    CK(cudaStreamWaitEvent(s->s, e->e, 0), false);
    return true;
}
extern "C" double qw_event_ms(qw_event *a, qw_event *b) {
    float ms = -1;
    CK(cudaEventElapsedTime(&ms, a->e, b->e), -1);
    return ms;
}

// ---------------------------------------------------------------- CUDA Graph
extern "C" bool qw_graph_begin(qw_stream *s) {
    CK(cudaStreamBeginCapture(s->s, cudaStreamCaptureModeThreadLocal), false);
    return true;
}
extern "C" bool qw_graph_end(qw_stream *s, qw_graph **gp) {
    cudaGraph_t graph = NULL;
    CK(cudaStreamEndCapture(s->s, &graph), false);
    size_t nn = 0;
    cudaGraphGetNodes(graph, NULL, &nn);
    qw_graph *g = *gp;
    if (g) { // 既有的 exec：拓樸相同就只更新參數（比重新 instantiate 便宜很多，見 SPARK.md 2.7）
        cudaGraphExecUpdateResultInfo info;
        if (cudaGraphExecUpdate(g->exec, graph, &info) == cudaSuccess) {
            cudaGraphDestroy(g->graph);
            g->graph = graph;
            g->nodes = (int)nn;
            return true;
        }
        cudaGetLastError(); // 清掉更新失敗的錯誤，改成重建
        cudaGraphExecDestroy(g->exec);
        cudaGraphDestroy(g->graph);
    } else g = (qw_graph *)calloc(1, sizeof *g);
    if (cudaGraphInstantiate(&g->exec, graph, 0) != cudaSuccess) {
        seterr("cudaGraphInstantiate 失敗：%s", cudaGetErrorString(cudaGetLastError()));
        cudaGraphDestroy(graph);
        free(g);
        *gp = NULL;
        return false;
    }
    g->graph = graph;
    g->nodes = (int)nn;
    *gp = g;
    return true;
}
extern "C" bool qw_graph_launch(qw_graph *g, qw_stream *s) {
    CK(cudaGraphLaunch(g->exec, s->s), false);
    return true;
}
extern "C" void qw_graph_free(qw_graph *g) {
    if (!g) return;
    cudaGraphExecDestroy(g->exec);
    cudaGraphDestroy(g->graph);
    free(g);
}
extern "C" int qw_graph_nodes(const qw_graph *g) { return g ? g->nodes : 0; }

// ---------------------------------------------------------------- kernel
extern "C" qw_kernel *qw_kernel_get(qw_gpu *g, const char *name) {
    (void)g;
    for (size_t i = 0; i < sizeof KTAB / sizeof *KTAB; i++)
        if (!strcmp(KTAB[i].name, name)) return (qw_kernel *)&KTAB[i];
    seterr("沒有 kernel「%s」", name);
    return NULL;
}
extern "C" const char *qw_kernel_name(const qw_kernel *k) { return k ? k->name : "?"; }
extern "C" bool qw_kernel_launch(qw_stream *s, const qw_kernel *k, const unsigned grid[3], const unsigned block[3], size_t smem, void **args,
                                 bool pdl) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid[0], grid[1], grid[2]);
    cfg.blockDim = dim3(block[0], block[1], block[2]);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s->s;
    cudaLaunchAttribute at[1];
    if (pdl) {
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = at;
        cfg.numAttrs = 1;
    }
    CK(cudaLaunchKernelExC(&cfg, k->fn, args), false);
    return true;
}

// ---------------------------------------------------------------- profiling（M0：沒有）
extern "C" void *qw_pool_push(void) { return NULL; } // autorelease pool：CUDA 沒有
extern "C" void qw_pool_pop(void *pool) { (void)pool; }
extern "C" int qw_gpu_keepalive_start(qw_gpu *g) { (void)g; return 0; } // CUDA 不會在閒置時放掉 GPU：不需要 keep-alive
extern "C" void qw_profile_enable(qw_gpu *g, bool on) { (void)g; (void)on; }
extern "C" int qw_profile_count(const qw_gpu *g) { (void)g; return 0; }
extern "C" const char *qw_profile_get(const qw_gpu *g, int i, double *us) {
    (void)g;
    (void)i;
    if (us) *us = 0;
    return "";
}
