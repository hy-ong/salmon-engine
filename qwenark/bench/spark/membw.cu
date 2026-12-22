// GPU memory-system characterization for GB10.
// Sections (argv[1], comma list; default all):
//   sweep  read/write/copy bandwidth vs size for each allocation kind
//   width  load width 4/8/16/32 B per thread
//   occ    blocks-per-SM sweep for streaming reads
//   pass   single-pass reads over rotating buffers (decode-like, incl. launch)
//   chase  pointer-chase latency vs working set (L1/L2/DRAM, per kind)
//   onchip shared-memory and L1 bandwidth
//   gather random chunk gather (MoE expert rows) vs chunk size
//   memcpy cudaMemcpy D2D/H2D/D2H
#include <numeric>
#include <random>
#include "alloc.cuh"

template <int W>
__device__ __forceinline__ int ldx(const char* p, size_t i);
template <>
__device__ __forceinline__ int ldx<4>(const char* p, size_t i) {
  return __ldg((const int*)p + i);
}
template <>
__device__ __forceinline__ int ldx<8>(const char* p, size_t i) {
  int2 v = __ldg((const int2*)p + i);
  return v.x ^ v.y;
}
template <>
__device__ __forceinline__ int ldx<16>(const char* p, size_t i) {
  int4 v = __ldg((const int4*)p + i);
  return v.x ^ v.y ^ v.z ^ v.w;
}
template <>
__device__ __forceinline__ int ldx<32>(const char* p, size_t i) {
  const int4* q = (const int4*)p + 2 * i;
  int4 v = __ldg(q), w = __ldg(q + 1);
  return v.x ^ v.y ^ v.z ^ v.w ^ w.x ^ w.y ^ w.z ^ w.w;
}

// Reads `n` W-byte elements `iters` times; 4 independent loads in flight.
template <int W>
__global__ void k_read(const char* __restrict__ p, size_t n, int iters,
                       int* sink) {
  size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t st = (size_t)gridDim.x * blockDim.x;
  int acc = 0;
  for (int it = 0; it < iters; it++) {
    size_t i = tid;
    for (; i + 3 * st < n; i += 4 * st)
      acc ^= ldx<W>(p, i) ^ ldx<W>(p, i + st) ^ ldx<W>(p, i + 2 * st) ^
             ldx<W>(p, i + 3 * st);
    for (; i < n; i += st) acc ^= ldx<W>(p, i);
  }
  if (acc == 0x7f7f1234) sink[0] = acc;
}

__global__ void k_write(int4* __restrict__ p, size_t n, int iters) {
  size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t st = (size_t)gridDim.x * blockDim.x;
  int4 v = make_int4(tid, 1, 2, 3);
  for (int it = 0; it < iters; it++)
    for (size_t i = tid; i < n; i += st) p[i] = v;
}

__global__ void k_copy(const int4* __restrict__ s, int4* __restrict__ d,
                       size_t n, int iters) {
  size_t tid = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t st = (size_t)gridDim.x * blockDim.x;
  for (int it = 0; it < iters; it++) {
    size_t i = tid;
    for (; i + st < n; i += 2 * st) {
      int4 a = __ldg(s + i), b = __ldg(s + i + st);
      d[i] = a;
      d[i + st] = b;
    }
    for (; i < n; i += st) d[i] = __ldg(s + i);
  }
}

static int g_sms;
static int* g_sink;
static int g_bps = 6;  // blocks per SM (256 threads)

static int grid_for(size_t n_elems, int bps = -1) {
  if (bps < 0) bps = g_bps;
  size_t want = (n_elems + 256 * 4 - 1) / (256 * 4);
  size_t g = (size_t)g_sms * bps;
  return (int)std::max<size_t>(1, std::min(g, want));
}

// in-kernel repetition so that each timed launch moves >= ~2 GB
static int iters_for(size_t bytes) {
  size_t target = quick() ? (1ull << 30) : (2ull << 30);
  return (int)std::max<size_t>(1, target / bytes);
}
static int launches_for(size_t bytes) {
  return (int)std::max<size_t>(1, (4ull << 30) / bytes / iters_for(bytes));
}

static double time_read(const char* p, size_t bytes, int w, int iters,
                        int launches, int bps = -1) {
  GpuTimer t;
  size_t n = bytes / w;
  int g = grid_for(n, bps);
  auto go = [&]() {
    switch (w) {
      case 4: k_read<4><<<g, 256>>>(p, n, iters, g_sink); break;
      case 8: k_read<8><<<g, 256>>>(p, n, iters, g_sink); break;
      case 16: k_read<16><<<g, 256>>>(p, n, iters, g_sink); break;
      case 32: k_read<32><<<g, 256>>>(p, n, iters, g_sink); break;
    }
  };
  go();  // warm (TLB / page faults for pageable)
  CK(cudaDeviceSynchronize());
  t.start();
  for (int l = 0; l < launches; l++) go();
  float ms = t.stop();
  CK(cudaGetLastError());
  return (double)bytes * iters * launches / (ms * 1e-3) / GB;
}

static void sec_sweep() {
  std::vector<size_t> sizes_q = {1 * MiB,  8 * MiB,  16 * MiB, 24 * MiB,
                                 32 * MiB, 64 * MiB, 1 * GiB,  4 * GiB};
  std::vector<size_t> sizes_f = {1 * MiB,   2 * MiB,   4 * MiB,   8 * MiB,
                                 12 * MiB,  16 * MiB,  20 * MiB,  24 * MiB,
                                 28 * MiB,  32 * MiB,  48 * MiB,  64 * MiB,
                                 128 * MiB, 256 * MiB, 512 * MiB, 1 * GiB,
                                 2 * GiB,   4 * GiB,   8 * GiB,   16 * GiB,
                                 32 * GiB};
  auto& sizes = quick() ? sizes_q : sizes_f;
  std::vector<Kind> kinds = {Kind::device, Kind::hostreg, Kind::pageable,
                             Kind::pinned, Kind::managed};
  if (quick()) kinds = {Kind::device, Kind::hostreg, Kind::pageable};
  for (Kind k : kinds) {
    size_t cap = (k == Kind::device)                         ? 32 * GiB
                 : (k == Kind::hostreg || k == Kind::pageable) ? 16 * GiB
                                                               : 4 * GiB;
    for (size_t s : sizes) {
      if (s > cap) continue;
      if (!can_alloc((double)s)) {
        fprintf(stderr, "skip %s %zu: low memory\n", kind_name(k), s);
        continue;
      }
      Buf b;
      if (!buf_alloc(&b, k, s)) continue;
      std::string prm = std::string("kind=") + kind_name(k) +
                        " size=" + fmt_size(s);
      int it = iters_for(s), la = launches_for(s);
      std::vector<double> rd, wr, cp;
      for (int r = 0; r < reps(); r++)
        rd.push_back(time_read((const char*)b.dev, s, 16, it, la));
      emit("membw", prm, "read_GBps", rd, "GB/s");
      {
        GpuTimer t;
        size_t n = s / 16;
        int g = grid_for(n);
        k_write<<<g, 256>>>((int4*)b.dev, n, 1);
        CK(cudaDeviceSynchronize());
        for (int r = 0; r < reps(); r++) {
          t.start();
          for (int l = 0; l < la; l++) k_write<<<g, 256>>>((int4*)b.dev, n, it);
          float ms = t.stop();
          wr.push_back((double)s * it * la / (ms * 1e-3) / GB);
        }
        emit("membw", prm, "write_GBps", wr, "GB/s");
      }
      // copy: second buffer of same kind, only up to 16 GiB each
      if (s <= 16 * GiB && can_alloc((double)s, (double)s)) {
        Buf d;
        if (buf_alloc(&d, k, s)) {
          GpuTimer t;
          size_t n = s / 16;
          int g = grid_for(n);
          k_copy<<<g, 256>>>((const int4*)b.dev, (int4*)d.dev, n, 1);
          CK(cudaDeviceSynchronize());
          int it2 = std::max(1, it / 2);
          for (int r = 0; r < reps(); r++) {
            t.start();
            for (int l = 0; l < la; l++)
              k_copy<<<g, 256>>>((const int4*)b.dev, (int4*)d.dev, n, it2);
            float ms = t.stop();
            cp.push_back(2.0 * s * it2 * la / (ms * 1e-3) / GB);
          }
          emit("membw", prm, "copy_GBps(r+w)", cp, "GB/s");
          buf_free(&d);
        }
      }
      CK(cudaGetLastError());
      buf_free(&b);
    }
  }
}

static void sec_width() {
  for (size_t s : {8 * MiB, 1 * GiB}) {
    Buf b;
    if (!buf_alloc(&b, Kind::device, s)) return;
    for (int w : {4, 8, 16, 32}) {
      std::vector<double> v;
      for (int r = 0; r < reps(); r++)
        v.push_back(time_read((const char*)b.dev, s, w, iters_for(s),
                              launches_for(s)));
      emit("membw", "kind=device size=" + fmt_size(s) +
                        " width=" + std::to_string(w) + "B",
           "read_GBps", v, "GB/s");
    }
    buf_free(&b);
  }
}

static void sec_occ() {
  size_t s = 1 * GiB;
  Buf b;
  if (!buf_alloc(&b, Kind::device, s)) return;
  for (int bps : {1, 2, 3, 4, 6, 8, 16, 64}) {
    std::vector<double> v;
    for (int r = 0; r < reps(); r++)
      v.push_back(time_read((const char*)b.dev, s, 16, 1, 4, bps));
    emit("membw", "kind=device size=1GiB blocks_per_sm=" + std::to_string(bps),
         "read_GBps", v, "GB/s");
  }
  buf_free(&b);
}

// Decode-like: each launch reads a different buffer once; total pool >> L2.
static void sec_pass() {
  for (Kind k : {Kind::device, Kind::hostreg}) {
    for (size_t s : {256 * 1024ul, 1 * MiB, 4 * MiB, 16 * MiB, 64 * MiB}) {
      size_t pool = std::max<size_t>(512 * MiB, 8 * s);
      int nb = (int)(pool / s);
      Buf b;
      if (!buf_alloc(&b, k, (size_t)nb * s)) continue;
      size_t n = s / 16;
      int g = grid_for(n);
      int L = std::max(nb, 64);
      std::vector<double> bw, us;
      for (int r = 0; r < reps(); r++) {
        GpuTimer t;
        t.start();
        for (int l = 0; l < L; l++)
          k_read<16><<<g, 256>>>((const char*)b.dev + (size_t)(l % nb) * s, n,
                                 1, g_sink);
        float ms = t.stop();
        bw.push_back((double)s * L / (ms * 1e-3) / GB);
        us.push_back(ms * 1e3 / L);
      }
      std::string prm = std::string("kind=") + kind_name(k) +
                        " size=" + fmt_size(s) + " pool=" + fmt_size(nb * s);
      emit("membw_pass", prm, "eff_read_GBps", bw, "GB/s");
      emit("membw_pass", prm, "us_per_launch", us, "us");
      buf_free(&b);
    }
  }
}

__global__ void k_chase(const unsigned* __restrict__ nx, int steps,
                        unsigned* out) {
  unsigned j = 0;
  for (int i = 0; i < steps; i++) j = nx[j];
  out[0] = j;
}

static void sec_chase() {
  const size_t line = 128;  // bytes between chased elements
  std::vector<size_t> sizes = {16 * 1024ul, 64 * 1024ul, 128 * 1024ul,
                               256 * 1024ul, 1 * MiB,     4 * MiB,
                               8 * MiB,      16 * MiB,    24 * MiB,
                               32 * MiB,     64 * MiB,    256 * MiB,
                               1 * GiB};
  if (quick()) sizes = {64 * 1024ul, 4 * MiB, 64 * MiB, 1 * GiB};
  std::mt19937_64 rng(42);
  unsigned* out;
  CK(cudaMalloc(&out, 64));
  for (Kind k : {Kind::device, Kind::hostreg, Kind::pageable}) {
    for (size_t s : sizes) {
      if (k != Kind::device && s < 4 * MiB) continue;
      size_t nl = s / line;
      std::vector<unsigned> perm(nl);
      std::iota(perm.begin(), perm.end(), 0u);
      // Sattolo: a single cycle through all lines
      for (size_t i = nl - 1; i > 0; i--) {
        size_t j = rng() % i;
        std::swap(perm[i], perm[j]);
      }
      std::vector<unsigned> h(s / 4, 0);
      const unsigned stride = line / 4;
      for (size_t i = 0; i < nl; i++) h[(size_t)i * stride] = perm[i] * stride;
      Buf b;
      if (!buf_alloc(&b, k, s)) continue;
      if (k == Kind::device)
        CK(cudaMemcpy(b.dev, h.data(), s, cudaMemcpyHostToDevice));
      else
        memcpy(b.host, h.data(), s);
      int steps = (int)std::min<size_t>(std::max<size_t>(nl * 2, 20000), 200000);
      k_chase<<<1, 1>>>((const unsigned*)b.dev, (int)std::min<size_t>(nl, 200000),
                        out);  // warm
      CK(cudaDeviceSynchronize());
      std::vector<double> v;
      for (int r = 0; r < reps(); r++) {
        GpuTimer t;
        t.start();
        k_chase<<<1, 1>>>((const unsigned*)b.dev, steps, out);
        float ms = t.stop();
        v.push_back(ms * 1e6 / steps);
      }
      emit("latency", std::string("kind=") + kind_name(k) + " ws=" + fmt_size(s),
           "ns_per_load", v, "ns");
      buf_free(&b);
    }
  }
  cudaFree(out);
}

__global__ void k_smem(int iters, int* sink) {
  __shared__ int4 s[2048];
  for (int i = threadIdx.x; i < 2048; i += blockDim.x)
    s[i] = make_int4(i, i + 1, i + 2, i + 3);
  __syncthreads();
  int acc = 0;
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int k = 0; k < 8; k++) {
      int4 v = s[(threadIdx.x + (it * 8 + k) * 32) & 2047];
      acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  if (acc == 0x7f7f1234) sink[0] = acc;
}

// Each block repeatedly reads its own 16 KiB region: L1 hits after first pass.
__global__ void k_l1(const int4* __restrict__ p, int iters, int* sink) {
  const int4* r = p + (size_t)blockIdx.x * 1024;
  int acc = 0;
  for (int it = 0; it < iters; it++) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
      int4 v = __ldg(r + ((threadIdx.x + k * 256 + it) & 1023));
      acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
  }
  if (acc == 0x7f7f1234) sink[0] = acc;
}

static void sec_onchip() {
  int blocks = g_sms * 4, iters = 20000;
  std::vector<double> v;
  k_smem<<<blocks, 256>>>(10, g_sink);
  CK(cudaDeviceSynchronize());
  for (int r = 0; r < reps(); r++) {
    GpuTimer t;
    t.start();
    k_smem<<<blocks, 256>>>(iters, g_sink);
    float ms = t.stop();
    v.push_back((double)blocks * 256 * iters * 8 * 16 / (ms * 1e-3) / GB);
  }
  emit("onchip", "smem int4 reads", "smem_GBps", v, "GB/s");
  int4* p;
  CK(cudaMalloc(&p, (size_t)blocks * 16 * 1024));
  CK(cudaMemset(p, 1, (size_t)blocks * 16 * 1024));
  v.clear();
  k_l1<<<blocks, 256>>>(p, 10, g_sink);
  CK(cudaDeviceSynchronize());
  for (int r = 0; r < reps(); r++) {
    GpuTimer t;
    t.start();
    k_l1<<<blocks, 256>>>(p, iters, g_sink);
    float ms = t.stop();
    v.push_back((double)blocks * 256 * iters * 4 * 16 / (ms * 1e-3) / GB);
  }
  emit("onchip", "L1 ldg int4 16KiB/block", "l1_GBps", v, "GB/s");
  cudaFree(p);
}

// warp-per-chunk gather of `nchunks` random chunk-aligned offsets
__global__ void k_gather(const char* __restrict__ pool,
                         const size_t* __restrict__ offs, int nchunks,
                         size_t chunk, int* sink) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  int nw = (gridDim.x * blockDim.x) >> 5;
  int acc = 0;
  size_t n16 = chunk / 16;
  for (int c = warp; c < nchunks; c += nw) {
    const int4* q = (const int4*)(pool + offs[c]);
    size_t i = lane;
    for (; i + 32 < n16; i += 64) {
      int4 a = __ldg(q + i), b = __ldg(q + i + 32);
      acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w;
    }
    for (; i < n16; i += 32) {
      int4 a = __ldg(q + i);
      acc ^= a.x ^ a.y ^ a.z ^ a.w;
    }
  }
  if (acc == 0x7f7f1234) sink[0] = acc;
}

static void sec_gather() {
  size_t pool = quick() ? 2 * GiB : 8 * GiB;
  Buf b;
  if (!buf_alloc(&b, Kind::device, pool)) return;
  std::mt19937_64 rng(7);
  std::vector<size_t> chunks = {512, 2048, 8192, 32768, 131072, 524288,
                                1179648 /* 1024x2048 Q4_0 expert */};
  for (size_t c : chunks) {
    size_t total = 1 * GiB;
    int nch = (int)(total / c);
    size_t slots = pool / c;
    // distinct chunks (no replacement) so concurrent duplicates can't hit L2
    std::vector<size_t> perm(slots);
    std::iota(perm.begin(), perm.end(), (size_t)0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<size_t> h(nch);
    for (int i = 0; i < nch; i++) h[i] = perm[i % slots] * c;
    size_t* d;
    CK(cudaMalloc(&d, nch * sizeof(size_t)));
    CK(cudaMemcpy(d, h.data(), nch * sizeof(size_t), cudaMemcpyHostToDevice));
    int g = g_sms * 6;
    k_gather<<<g, 256>>>((const char*)b.dev, d, nch, c, g_sink);
    CK(cudaDeviceSynchronize());
    std::vector<double> v;
    for (int r = 0; r < reps(); r++) {
      GpuTimer t;
      t.start();
      k_gather<<<g, 256>>>((const char*)b.dev, d, nch, c, g_sink);
      float ms = t.stop();
      v.push_back((double)nch * c / (ms * 1e-3) / GB);
    }
    emit("gather", "chunk=" + fmt_size(c) + " pool=" + fmt_size(pool),
         "read_GBps", v, "GB/s");
    cudaFree(d);
  }
  buf_free(&b);
}

static void sec_memcpy() {
  for (size_t s : {64 * MiB, 1 * GiB}) {
    Buf d0, d1, hr, pg;
    if (!buf_alloc(&d0, Kind::device, s) || !buf_alloc(&d1, Kind::device, s) ||
        !buf_alloc(&hr, Kind::hostreg, s) || !buf_alloc(&pg, Kind::pageable, s))
      return;
    struct C {
      const char* n;
      void* dst;
      void* src;
    } cs[] = {{"D2D", d1.dev, d0.dev},
              {"H2D_hostreg", d0.dev, hr.host},
              {"D2H_hostreg", hr.host, d0.dev},
              {"H2D_pageable", d0.dev, pg.host},
              {"D2H_pageable", pg.host, d0.dev}};
    for (auto& c : cs) {
      CK(cudaMemcpy(c.dst, c.src, s, cudaMemcpyDefault));
      CK(cudaDeviceSynchronize());
      std::vector<double> v;
      for (int r = 0; r < reps(); r++) {
        double t0 = now_s();
        CK(cudaMemcpy(c.dst, c.src, s, cudaMemcpyDefault));
        CK(cudaDeviceSynchronize());
        v.push_back(s / (now_s() - t0) / GB);
      }
      emit("memcpy", std::string(c.n) + " size=" + fmt_size(s), "GBps", v,
           "GB/s");
    }
    buf_free(&d0);
    buf_free(&d1);
    buf_free(&hr);
    buf_free(&pg);
  }
}

int main(int argc, char** argv) {
  g_sms = num_sms();
  g_bps = env_int("BPS", 6);
  CK(cudaMalloc(&g_sink, 64));
  std::string secs = argc > 1 ? argv[1]
                              : "width,occ,onchip,pass,gather,chase,memcpy,sweep";
  auto has = [&](const char* s) {
    return ("," + secs + ",").find(std::string(",") + s + ",") !=
           std::string::npos;
  };
  if (has("width")) sec_width();
  if (has("occ")) sec_occ();
  if (has("onchip")) sec_onchip();
  if (has("pass")) sec_pass();
  if (has("gather")) sec_gather();
  if (has("chase")) sec_chase();
  if (has("memcpy")) sec_memcpy();
  if (has("sweep")) sec_sweep();
  return 0;
}
