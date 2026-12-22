// Shared helpers for the GB10 / DGX Spark characterization suite.
// Every benchmark prints machine-parsable lines:
//   RESULT\t<bench>\t<params>\t<metric>\t<median>\t<min>\t<max>\t<unit>\t<n>
// so results/aggregate.py can build cross-config tables.
#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                  \
  do {                                                                         \
    cudaError_t e_ = (x);                                                      \
    if (e_ != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__,  \
              cudaGetErrorString(e_));                                         \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

struct Stats {
  double med, min, max, mean;
};

static inline Stats stats_of(std::vector<double> v) {
  Stats s{0, 0, 0, 0};
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  s.med = (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  s.min = v.front();
  s.max = v.back();
  double t = 0;
  for (double x : v) t += x;
  s.mean = t / n;
  return s;
}

static inline void emit(const char* bench, const std::string& params,
                        const char* metric, const std::vector<double>& v,
                        const char* unit) {
  Stats s = stats_of(v);
  printf("RESULT\t%s\t%s\t%s\t%.6g\t%.6g\t%.6g\t%s\t%zu\n", bench,
         params.c_str(), metric, s.med, s.min, s.max, unit, v.size());
  fflush(stdout);
}

static inline void emit1(const char* bench, const std::string& params,
                         const char* metric, double v, const char* unit) {
  emit(bench, params, metric, std::vector<double>{v}, unit);
}

static inline double now_s() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

struct GpuTimer {
  cudaEvent_t a, b;
  GpuTimer() {
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
  }
  ~GpuTimer() {
    cudaEventDestroy(a);
    cudaEventDestroy(b);
  }
  void start(cudaStream_t s = 0) { CK(cudaEventRecord(a, s)); }
  // returns milliseconds
  float stop(cudaStream_t s = 0) {
    CK(cudaEventRecord(b, s));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms;
  }
};

static inline int env_int(const char* k, int d) {
  const char* v = getenv(k);
  return v ? atoi(v) : d;
}
static inline bool quick() { return env_int("QUICK", 0) != 0; }
static inline int reps() { return env_int("REPS", quick() ? 3 : 7); }

// MemAvailable from /proc/meminfo, in bytes. Used to refuse allocations that
// could push the unified-memory box into a hang instead of an OOM.
static inline double mem_available_bytes() {
  FILE* f = fopen("/proc/meminfo", "r");
  if (!f) return 0;
  char line[256];
  double kb = 0;
  while (fgets(line, sizeof line, f)) {
    if (sscanf(line, "MemAvailable: %lf kB", &kb) == 1) break;
  }
  fclose(f);
  return kb * 1024.0;
}

static constexpr double GB = 1e9;
static constexpr size_t MiB = 1ull << 20;
static constexpr size_t GiB = 1ull << 30;
// Hard cap per benchmark (sum of live allocations): 64 GB.
static constexpr double kMaxLiveBytes = 64e9;

// Returns true when `bytes` more can be allocated while leaving >= 24 GB
// available to the rest of the system.
static inline bool can_alloc(double bytes, double live = 0) {
  if (bytes + live > kMaxLiveBytes) return false;
  return mem_available_bytes() - bytes > 24e9;
}

static inline std::string fmt_size(size_t b) {
  char buf[64];
  if (b >= GiB && b % GiB == 0)
    snprintf(buf, sizeof buf, "%zuGiB", b / GiB);
  else if (b >= MiB && b % MiB == 0)
    snprintf(buf, sizeof buf, "%zuMiB", b / MiB);
  else if (b >= 1024 && b % 1024 == 0)
    snprintf(buf, sizeof buf, "%zuKiB", b / 1024);
  else
    snprintf(buf, sizeof buf, "%zuB", b);
  return buf;
}

static inline int num_sms() {
  int d = 0, n = 0;
  CK(cudaGetDevice(&d));
  CK(cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, d));
  return n;
}
