// Sustained load for throttling detection. MODE=mma (FP16 mma.sync) or
// MODE=mem (streaming read of 4 GiB). Prints achieved throughput every 10 s;
// the runner logs nvidia-smi power/clock/temperature alongside.
#include "common.cuh"

__global__ void k_mma(float* out, int iters, unsigned a, unsigned b) {
  float c[4][4] = {};
  for (int it = 0; it < iters; it++)
#pragma unroll
    for (int k = 0; k < 4; k++)
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
          "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3])
          : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b));
  float s = 0;
  for (int k = 0; k < 4; k++)
    for (int j = 0; j < 4; j++) s += c[k][j];
  if (s == 1234.5f) out[0] = s;
}
__global__ void k_rd(const int4* __restrict__ p, size_t n, int* sink) {
  size_t st = (size_t)gridDim.x * blockDim.x;
  int acc = 0;
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  for (; i + 3 * st < n; i += 4 * st) {
    int4 a = __ldg(p + i), b = __ldg(p + i + st), c = __ldg(p + i + 2 * st),
         d = __ldg(p + i + 3 * st);
    acc ^= a.x ^ b.y ^ c.z ^ d.w ^ a.w ^ b.x ^ c.y ^ d.z;
  }
  if (acc == 0x7f7f1234) sink[0] = acc;
}

int main() {
  int dur = env_int("DURATION", 600);
  const char* mode = getenv("MODE") ? getenv("MODE") : "mma";
  bool mma = !strcmp(mode, "mma");
  int sms = num_sms();
  float* out;
  CK(cudaMalloc(&out, 64));
  size_t bytes = 4 * GiB;
  int4* p = nullptr;
  if (!mma) {
    CK(cudaMalloc(&p, bytes));
    CK(cudaMemset(p, 1, bytes));
  }
  double t_start = now_s(), t_win = t_start, work = 0;
  std::vector<double> all;
  GpuTimer tm;
  while (now_s() - t_start < dur) {
    if (mma) {
      k_mma<<<sms * 4, 256>>>(out, 20000, 0x3c003c00u, 0x3c003c00u);
      work += (double)sms * 4 * 8 * 20000 * 4 * 4096;
    } else {
      k_rd<<<sms * 6, 256>>>(p, bytes / 16, (int*)out);
      work += bytes;
    }
    CK(cudaDeviceSynchronize());
    double t = now_s();
    if (t - t_win >= 10.0) {
      double rate = work / (t - t_win) / (mma ? 1e12 : 1e9);
      all.push_back(rate);
      printf("SUSTAIN\t%s\tt=%.0f\t%.4g\t%s\n", mode, t - t_start, rate, mma ? "TFLOPS" : "GB/s");
      fflush(stdout);
      work = 0;
      t_win = t;
    }
  }
  emit("sustained", std::string("mode=") + mode + " dur=" + std::to_string(dur) + "s",
       mma ? "TFLOPS_10s_windows" : "GBps_10s_windows", all, mma ? "TFLOPS" : "GB/s");
  if (all.size() > 2) {
    std::vector<double> first(all.begin(), all.begin() + 3), last(all.end() - 3, all.end());
    emit("sustained", std::string("mode=") + mode, "first_30s", first, mma ? "TFLOPS" : "GB/s");
    emit("sustained", std::string("mode=") + mode, "last_30s", last, mma ? "TFLOPS" : "GB/s");
  }
  return 0;
}
