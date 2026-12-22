// CPU memory bandwidth on the 20-core Grace-derived Arm complex (10x X925 +
// 10x A725): read / write / copy / triad, all threads and single core.
// Build: gcc -O3 -mcpu=native -fopenmp cpubw.c
#define _GNU_SOURCE
#include <omp.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}
static int cmp(const void* a, const void* b) {
  double x = *(double*)a, y = *(double*)b;
  return x < y ? -1 : x > y;
}
static void emit(const char* prm, const char* metric, double* v, int n) {
  qsort(v, n, sizeof(double), cmp);
  double med = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  printf("RESULT\tcpubw\t%s\t%s\t%.6g\t%.6g\t%.6g\tGB/s\t%d\n", prm, metric, med, v[0],
         v[n - 1], n);
  fflush(stdout);
}

int main(int argc, char** argv) {
  size_t n = (size_t)(argc > 1 ? atof(argv[1]) : 1.0) * (1ull << 30) / 8;  // doubles
  int reps = getenv("QUICK") ? 3 : 7;
  double *a = aligned_alloc(1 << 21, n * 8), *b = aligned_alloc(1 << 21, n * 8),
         *c = aligned_alloc(1 << 21, n * 8);
  int maxt = omp_get_max_threads();
  // threads: all, 10, single (cpu pinned via OMP_PLACES by the runner)
  int tset[] = {maxt, maxt / 2, 1};
  for (int ti = 0; ti < 3; ti++) {
    int T = tset[ti];
    omp_set_num_threads(T);
#pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i++) a[i] = 1.0, b[i] = 2.0, c[i] = 0.0;
    double vr[16], vw[16], vc[16], vt[16];
    for (int r = 0; r < reps; r++) {
      double s = 0, t0 = now();
#pragma omp parallel for reduction(+ : s) schedule(static)
      for (size_t i = 0; i < n; i++) s += a[i];
      double t1 = now();
      vr[r] = n * 8 / (t1 - t0) / 1e9;
      if (s == 12345.0) printf("x");
      t0 = now();
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < n; i++) c[i] = 3.0;
      vw[r] = n * 8 / (now() - t0) / 1e9;
      t0 = now();
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < n; i++) c[i] = a[i];
      vc[r] = 2.0 * n * 8 / (now() - t0) / 1e9;
      t0 = now();
#pragma omp parallel for schedule(static)
      for (size_t i = 0; i < n; i++) a[i] = b[i] + 3.0 * c[i];
      vt[r] = 3.0 * n * 8 / (now() - t0) / 1e9;
    }
    char prm[128];
    snprintf(prm, sizeof prm, "threads=%d cpu0=%s array=%.0fGiB", T,
             getenv("CPU_TAG") ? getenv("CPU_TAG") : "-", n * 8.0 / (1ull << 30));
    emit(prm, "read", vr, reps);
    emit(prm, "write", vw, reps);
    emit(prm, "copy(r+w)", vc, reps);
    emit(prm, "triad(2r+w)", vt, reps);
  }
  return 0;
}
