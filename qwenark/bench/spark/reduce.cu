// Warp shuffle, block reduction, full-array reduction and global atomics.
#include "common.cuh"

__global__ void k_shfl(float* out, int iters) {
  float v = threadIdx.x * 1e-3f;
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    v *= 0.5f;
  }
  if (v == 1234.5f) out[0] = v;
}

__device__ __forceinline__ float block_sum(float v, float* sm) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  int w = threadIdx.x >> 5, l = threadIdx.x & 31;
  if (l == 0) sm[w] = v;
  __syncthreads();
  v = (threadIdx.x < blockDim.x / 32) ? sm[threadIdx.x] : 0.f;
  if (w == 0)
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  __syncthreads();
  return __shfl_sync(0xffffffffu, v, 0);
}

__global__ void k_blockred(float* out, int iters) {
  __shared__ float sm[32];
  float v = threadIdx.x * 1e-3f;
  for (int it = 0; it < iters; it++) v = block_sum(v, sm) * 1e-3f + threadIdx.x;
  if (v == 1234.5f) out[0] = v;
}

// sum of a large float array: RMSNorm-like bandwidth-bound reduction
__global__ void k_arraysum(const float4* __restrict__ p, size_t n, float* out) {
  __shared__ float sm[32];
  size_t st = (size_t)gridDim.x * blockDim.x;
  float a = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += st) {
    float4 v = __ldg(p + i);
    a += v.x + v.y + v.z + v.w;
  }
  a = block_sum(a, sm);
  if (threadIdx.x == 0) atomicAdd(out, a);
}

__global__ void k_atomic_same(float* p, int iters) {
  for (int i = 0; i < iters; i++) atomicAdd(p, 1.f);
}
__global__ void k_atomic_warp(float* p, int iters) {
  int w = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  for (int i = 0; i < iters; i++) atomicAdd(p + w * 32, 1.f);
}
__global__ void k_atomic_distinct(float* p, int iters) {
  size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  for (int i = 0; i < iters; i++) atomicAdd(p + t, 1.f);
}
__global__ void k_atomic_random(float* p, unsigned mask, int iters) {
  unsigned x = (blockIdx.x * blockDim.x + threadIdx.x) * 2654435761u + 1;
  for (int i = 0; i < iters; i++) {
    x = x * 1664525u + 1013904223u;
    atomicAdd(p + (x & mask), 1.f);
  }
}
__global__ void k_red_noreturn_int(unsigned* p, int iters) {
  for (int i = 0; i < iters; i++) atomicAdd(p + ((threadIdx.x * 33) & 1023), 1u);
}

int main() {
  int sms = num_sms();
  float* out;
  CK(cudaMalloc(&out, 1 << 26));
  CK(cudaMemset(out, 0, 1 << 26));
  int blocks = sms * 4, th = 256;
  auto timeit = [&](auto f) {
    f();
    CK(cudaDeviceSynchronize());
    std::vector<double> v;
    for (int r = 0; r < reps(); r++) {
      GpuTimer t;
      t.start();
      f();
      v.push_back(t.stop());
    }
    CK(cudaGetLastError());
    return v;  // ms
  };
  {
    int it = 20000;
    auto ms = timeit([&] { k_shfl<<<blocks, th>>>(out, it); });
    std::vector<double> v;
    for (double m : ms) v.push_back((double)blocks * th / 32 * it * 5 / (m * 1e-3) / 1e9);
    emit("reduce", "warp shfl_xor (5-step reduce)", "Gshfl_per_s", v, "G/s");
    // latency: 1 warp
    auto ms1 = timeit([&] { k_shfl<<<1, 32>>>(out, it); });
    v.clear();
    for (double m : ms1) v.push_back(m * 1e6 / it);
    emit("reduce", "warp 5-step reduce, 1 warp", "ns_per_warp_reduce", v, "ns");
  }
  {
    int it = 5000;
    for (int bt : {256, 1024}) {
      auto ms = timeit([&] { k_blockred<<<1, bt>>>(out, it); });
      std::vector<double> v;
      for (double m : ms) v.push_back(m * 1e6 / it);
      emit("reduce", "block reduce " + std::to_string(bt) + "thr, 1 block",
           "ns_per_block_reduce", v, "ns");
    }
  }
  {
    size_t n = 1 * GiB;
    float4* p;
    CK(cudaMalloc(&p, n));
    CK(cudaMemset(p, 0, n));
    auto ms = timeit([&] { k_arraysum<<<sms * 6, 256>>>(p, n / 16, out); });
    std::vector<double> v;
    for (double m : ms) v.push_back(n / (m * 1e-3) / GB);
    emit("reduce", "array sum 1GiB fp32", "GBps", v, "GB/s");
    cudaFree(p);
  }
  {
    int it = 1000;
    auto conv = [&](std::vector<double> ms, double ops) {
      std::vector<double> v;
      for (double m : ms) v.push_back(ops / (m * 1e-3) / 1e9);
      return v;
    };
    double ops = (double)blocks * th * it;
    emit("atomics", "atomicAdd f32 same address", "Gops",
         conv(timeit([&] { k_atomic_same<<<blocks, th>>>(out, it / 10); }), ops / 10), "G/s");
    emit("atomics", "atomicAdd f32 per-warp address", "Gops",
         conv(timeit([&] { k_atomic_warp<<<blocks, th>>>(out, it); }), ops), "G/s");
    emit("atomics", "atomicAdd f32 distinct addresses", "Gops",
         conv(timeit([&] { k_atomic_distinct<<<blocks, th>>>(out, it); }), ops), "G/s");
    emit("atomics", "atomicAdd f32 random over 16M floats", "Gops",
         conv(timeit([&] { k_atomic_random<<<blocks, th>>>(out, (1u << 24) - 1, it); }), ops),
         "G/s");
    emit("atomics", "atomicAdd u32 1024 hot addresses", "Gops",
         conv(timeit([&] { k_red_noreturn_int<<<blocks, th>>>((unsigned*)out, it); }), ops),
         "G/s");
  }
  return 0;
}
