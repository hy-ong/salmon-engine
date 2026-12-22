// Decode-shaped 4-bit matvec (Q4_0-like weights x Q8_1-like activations,
// dp4a), dense and MoE-gather, batch 1 and 8. Reports effective weight
// bandwidth; aggregate.py divides by the measured membw peak.
//   weights: W[N][K/2] nibbles (byte j: lo = w[j], hi = w[j+16] per 32-block)
//            WS[N][K/32] fp16 scales
//   acts:    X8[B][K] int8, XS[B][K/32] float2 (d, d*sum(q))
#include <cuda_fp16.h>
#include <random>
#include "alloc.cuh"

struct Slot {
  int expert, ntok;
  int tok[8];
};

template <int MAXB, int LPR, bool STREAM>
__device__ __forceinline__ void mv_row(const uint8_t* __restrict__ W,
                                       const half* __restrict__ WS,
                                       const int8_t* __restrict__ X8,
                                       const float2* __restrict__ XS,
                                       float* __restrict__ Y, int row, int N,
                                       int K, int ntok, const int* toks,
                                       int ystride, int yoff) {
  int lane = threadIdx.x & 31, sl = lane % LPR;
  int nb = K / 32;
  bool valid = row < N;
  int r = valid ? row : 0;
  const uint4* wr = (const uint4*)(W + (size_t)r * (K / 2));
  const half* sr = WS + (size_t)r * nb;
  float acc[MAXB];
#pragma unroll
  for (int t = 0; t < MAXB; t++) acc[t] = 0.f;
  const unsigned m = 0x0f0f0f0fu;
  for (int b = sl; b < nb; b += LPR) {
    uint4 w = STREAM ? __ldcs(wr + b) : __ldg(wr + b);
    float dw = __half2float(sr[b]);
#pragma unroll
    for (int t = 0; t < MAXB; t++) {
      if (t < ntok) {
        int tk = toks ? toks[t] : t;
        const int4* xq = (const int4*)(X8 + (size_t)tk * K + b * 32);
        int4 x0 = __ldg(xq), x1 = __ldg(xq + 1);
        int d = 0;
        d = __dp4a((int)(w.x & m), x0.x, d);
        d = __dp4a((int)(w.y & m), x0.y, d);
        d = __dp4a((int)(w.z & m), x0.z, d);
        d = __dp4a((int)(w.w & m), x0.w, d);
        d = __dp4a((int)((w.x >> 4) & m), x1.x, d);
        d = __dp4a((int)((w.y >> 4) & m), x1.y, d);
        d = __dp4a((int)((w.z >> 4) & m), x1.z, d);
        d = __dp4a((int)((w.w >> 4) & m), x1.w, d);
        float2 ds = __ldg(XS + (size_t)tk * nb + b);
        acc[t] += dw * (ds.x * (float)d - 8.f * ds.y);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < MAXB; t++) {
#pragma unroll
    for (int o = LPR / 2; o > 0; o >>= 1)
      acc[t] += __shfl_xor_sync(0xffffffffu, acc[t], o);
  }
  if (valid && sl == 0)
#pragma unroll
    for (int t = 0; t < MAXB; t++)
      if (t < ntok) Y[(size_t)t * ystride + yoff + row] = acc[t];
}

template <int MAXB, int LPR, bool STREAM>
__global__ void __launch_bounds__(256) k_mv_dense(const uint8_t* W, const half* WS,
                                                  const int8_t* X8, const float2* XS,
                                                  float* Y, int N, int K, int B) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  int row = warp * (32 / LPR) + lane / LPR;
  mv_row<MAXB, LPR, STREAM>(W, WS, X8, XS, Y, row, N, K, B, nullptr, N, 0);
}

// grid.y = slot (unique expert); each slot serves up to 8 tokens
template <int MAXB, int LPR>
__global__ void __launch_bounds__(256) k_mv_moe(const uint8_t* W, const half* WS,
                                                const int8_t* X8, const float2* XS,
                                                float* Y, const Slot* slots,
                                                int Ne, int K) {
  Slot s = slots[blockIdx.y];
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  int row = warp * (32 / LPR) + lane / LPR;
  size_t eoff = (size_t)s.expert * Ne;
  mv_row<MAXB, LPR, false>(W + eoff * (K / 2), WS + eoff * (K / 32), X8, XS, Y,
                           row, Ne, K, s.ntok, s.tok, 0,
                           blockIdx.y * Ne);  // Y[slot*Ne + row] for token0..
}

static double q4_bytes(size_t N, size_t K) { return N * K / 2.0 + N * K / 32.0 * 2; }

struct Acts {
  int8_t* x8;
  float2* xs;
  std::vector<int8_t> hx;
  std::vector<float2> hs;
};
static Acts make_acts(int B, int K, std::mt19937& rng) {
  Acts a;
  a.hx.resize((size_t)B * K);
  a.hs.resize((size_t)B * K / 32);
  for (auto& v : a.hx) v = (int8_t)((int)(rng() % 255) - 127);
  for (int t = 0; t < B; t++)
    for (int b = 0; b < K / 32; b++) {
      int s = 0;
      for (int j = 0; j < 32; j++) s += a.hx[(size_t)t * K + b * 32 + j];
      float d = 0.01f;
      a.hs[(size_t)t * (K / 32) + b] = make_float2(d, d * s);
    }
  CK(cudaMalloc(&a.x8, a.hx.size()));
  CK(cudaMalloc(&a.xs, a.hs.size() * sizeof(float2)));
  CK(cudaMemcpy(a.x8, a.hx.data(), a.hx.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(a.xs, a.hs.data(), a.hs.size() * sizeof(float2), cudaMemcpyHostToDevice));
  return a;
}

template <int MAXB, int LPR, bool STREAM>
static void launch_dense(const uint8_t* W, const half* WS, const Acts& a, float* Y,
                         int N, int K, int B, cudaStream_t s) {
  int rows_per_block = 8 * (32 / LPR);
  int g = (N + rows_per_block - 1) / rows_per_block;
  k_mv_dense<MAXB, LPR, STREAM><<<g, 256, 0, s>>>(W, WS, a.x8, a.xs, Y, N, K, B);
}

typedef void (*DenseFn)(const uint8_t*, const half*, const Acts&, float*, int, int,
                        int, cudaStream_t);

static DenseFn pick_dense(int B, int K, bool stream) {
  bool l16 = (K / 32) < 32;
  if (B == 1) {
    if (l16) return stream ? launch_dense<1, 16, true> : launch_dense<1, 16, false>;
    return stream ? launch_dense<1, 32, true> : launch_dense<1, 32, false>;
  }
  if (l16) return stream ? launch_dense<8, 16, true> : launch_dense<8, 16, false>;
  return stream ? launch_dense<8, 32, true> : launch_dense<8, 32, false>;
}

// CPU reference on a few rows to make sure the kernel computes the right thing
static bool verify(const std::vector<uint8_t>& hw, const std::vector<half>& hws,
                   const Acts& a, const std::vector<float>& y, int N, int K, int B) {
  int nb = K / 32;
  for (int t = 0; t < B; t++)
    for (int r = 0; r < std::min(N, 16); r++) {
      double ref = 0;
      for (int b = 0; b < nb; b++) {
        double dw = __half2float(hws[(size_t)r * nb + b]);
        float2 ds = a.hs[(size_t)t * nb + b];
        for (int j = 0; j < 16; j++) {
          uint8_t q = hw[(size_t)r * (K / 2) + b * 16 + j];
          ref += dw * ds.x * ((q & 15) - 8) * a.hx[(size_t)t * K + b * 32 + j];
          ref += dw * ds.x * ((q >> 4) - 8) * a.hx[(size_t)t * K + b * 32 + 16 + j];
        }
      }
      double got = y[(size_t)t * N + r];
      if (fabs(got - ref) > 1e-3 * (1 + fabs(ref))) {
        fprintf(stderr, "verify fail t=%d r=%d got %f ref %f\n", t, r, got, ref);
        return false;
      }
    }
  return true;
}

static void bench_dense(const char* tag, int N, int K, Kind kind, std::mt19937& rng) {
  double wb = q4_bytes(N, K);
  size_t wbytes = (size_t)N * K / 2, sbytes = (size_t)N * (K / 32) * 2;
  size_t one = (wbytes + sbytes + 255) / 256 * 256;
  int copies = (int)std::max<size_t>(2, (size_t)(1.5 * GiB) / one);
  Buf pool;
  if (!can_alloc((double)one * copies) || !buf_alloc(&pool, kind, one * copies)) return;
  std::vector<uint8_t> hw(wbytes);
  std::vector<half> hws((size_t)N * (K / 32));
  for (auto& v : hw) v = (uint8_t)rng();
  for (auto& v : hws) v = __float2half(0.001f * (1 + rng() % 16));
  for (int c = 0; c < copies; c++) {
    char* base = (char*)pool.dev + (size_t)c * one;
    CK(cudaMemcpy(base, hw.data(), wbytes, cudaMemcpyDefault));
    CK(cudaMemcpy(base + wbytes, hws.data(), sbytes, cudaMemcpyDefault));
  }
  Acts a = make_acts(8, K, rng);
  float* Y;
  CK(cudaMalloc(&Y, (size_t)8 * N * sizeof(float)));
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  for (int B : {1, 8}) {
    for (int st = 0; st < 2; st++) {
      DenseFn fn = pick_dense(B, K, st);
      auto W = [&](int c) { return (const uint8_t*)((char*)pool.dev + (size_t)c * one); };
      auto WS = [&](int c) { return (const half*)((char*)pool.dev + (size_t)c * one + wbytes); };
      fn(W(0), WS(0), a, Y, N, K, B, s);
      CK(cudaStreamSynchronize(s));
      CK(cudaGetLastError());
      std::vector<float> hy((size_t)B * N);
      CK(cudaMemcpy(hy.data(), Y, hy.size() * 4, cudaMemcpyDeviceToHost));
      bool ok = verify(hw, hws, a, hy, N, K, B);
      int L = std::max(copies, 50);
      std::vector<double> bw_s, us_s, bw_g;
      for (int r = 0; r < reps(); r++) {
        GpuTimer t;
        t.start(s);
        for (int l = 0; l < L; l++) fn(W(l % copies), WS(l % copies), a, Y, N, K, B, s);
        float ms = t.stop(s);
        bw_s.push_back(wb * L / (ms * 1e-3) / GB);
        us_s.push_back(ms * 1e3 / L);
      }
      // same sequence as a CUDA graph (no host launch gaps)
      cudaGraph_t g;
      cudaGraphExec_t ge;
      CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
      for (int l = 0; l < L; l++) fn(W(l % copies), WS(l % copies), a, Y, N, K, B, s);
      CK(cudaStreamEndCapture(s, &g));
      CK(cudaGraphInstantiate(&ge, g, 0));
      CK(cudaGraphLaunch(ge, s));
      CK(cudaStreamSynchronize(s));
      std::vector<double> us_g;
      for (int r = 0; r < reps(); r++) {
        GpuTimer t;
        t.start(s);
        CK(cudaGraphLaunch(ge, s));
        float ms = t.stop(s);
        bw_g.push_back(wb * L / (ms * 1e-3) / GB);
        us_g.push_back(ms * 1e3 / L);
      }
      cudaGraphExecDestroy(ge);
      cudaGraphDestroy(g);
      char prm[256];
      snprintf(prm, sizeof prm, "%s N=%d K=%d B=%d kind=%s ld=%s verify=%s", tag, N,
               K, B, kind_name(kind), st ? "ldcs" : "ldg", ok ? "ok" : "FAIL");
      emit("matvec", prm, "stream_GBps", bw_s, "GB/s");
      emit("matvec", prm, "stream_us", us_s, "us");
      emit("matvec", prm, "graph_GBps", bw_g, "GB/s");
      emit("matvec", prm, "graph_us", us_g, "us");
    }
  }
  cudaFree(a.x8);
  cudaFree(a.xs);
  cudaFree(Y);
  cudaStreamDestroy(s);
  buf_free(&pool);
}

// E experts of [Ne][K]; each of B tokens picks topk distinct experts.
static void bench_moe(const char* tag, int E, int Ne, int K, int topk, std::mt19937& rng) {
  // 4 layers' worth of experts so consecutive launches never share weights
  const int LAYERS = 4;
  size_t wbytes = (size_t)LAYERS * E * Ne * K / 2,
         sbytes = (size_t)LAYERS * E * Ne * (K / 32) * 2;
  uint8_t* W;
  half* WS;
  if (!can_alloc((double)(wbytes + sbytes))) return;
  CK(cudaMalloc(&W, wbytes));
  CK(cudaMalloc(&WS, sbytes));
  CK(cudaMemset(W, 0x5a, wbytes));
  CK(cudaMemset(WS, 0x10, sbytes));
  Acts a = make_acts(8, K, rng);
  float* Y;
  CK(cudaMalloc(&Y, (size_t)8 * topk * Ne * sizeof(float) * 8));
  Slot* dslots;
  CK(cudaMalloc(&dslots, sizeof(Slot) * 8 * topk * 64));
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  bool l16 = (K / 32) < 32;
  int rows_per_block = 8 * (l16 ? 2 : 1);
  for (int B : {1, 8}) {
    // 64 independent routings ("layers"), so consecutive launches hit new experts
    const int R = 64;
    std::vector<Slot> hs;
    std::vector<int> nslots(R), soff(R);
    double total_bytes = 0;
    for (int r = 0; r < R; r++) {
      std::vector<std::vector<int>> per_e(E);
      for (int t = 0; t < B; t++) {
        std::vector<int> picks;
        while ((int)picks.size() < topk) {
          int e = rng() % E;
          if (std::find(picks.begin(), picks.end(), e) == picks.end()) picks.push_back(e);
        }
        for (int e : picks) per_e[e].push_back(t);
      }
      soff[r] = (int)hs.size();
      for (int e = 0; e < E; e++)
        if (!per_e[e].empty()) {
          Slot sl{};
          sl.expert = e + (r % LAYERS) * E;
          sl.ntok = (int)per_e[e].size();
          for (int i = 0; i < sl.ntok; i++) sl.tok[i] = per_e[e][i];
          hs.push_back(sl);
        }
      nslots[r] = (int)hs.size() - soff[r];
      total_bytes += nslots[r] * q4_bytes(Ne, K);
    }
    CK(cudaFree(dslots));
    CK(cudaMalloc(&dslots, sizeof(Slot) * hs.size()));
    CK(cudaMemcpy(dslots, hs.data(), sizeof(Slot) * hs.size(), cudaMemcpyHostToDevice));
    auto go = [&](int r) {
      dim3 g((Ne + rows_per_block - 1) / rows_per_block, nslots[r]);
      if (B == 1) {
        if (l16) k_mv_moe<1, 16><<<g, 256, 0, s>>>(W, WS, a.x8, a.xs, Y, dslots + soff[r], Ne, K);
        else k_mv_moe<1, 32><<<g, 256, 0, s>>>(W, WS, a.x8, a.xs, Y, dslots + soff[r], Ne, K);
      } else {
        if (l16) k_mv_moe<8, 16><<<g, 256, 0, s>>>(W, WS, a.x8, a.xs, Y, dslots + soff[r], Ne, K);
        else k_mv_moe<8, 32><<<g, 256, 0, s>>>(W, WS, a.x8, a.xs, Y, dslots + soff[r], Ne, K);
      }
    };
    for (int r = 0; r < R; r++) go(r);
    CK(cudaStreamSynchronize(s));
    CK(cudaGetLastError());
    std::vector<double> bw, us;
    for (int rp = 0; rp < reps(); rp++) {
      GpuTimer t;
      t.start(s);
      for (int r = 0; r < R; r++) go(r);
      float ms = t.stop(s);
      bw.push_back(total_bytes / (ms * 1e-3) / GB);
      us.push_back(ms * 1e3 / R);
    }
    double avg_slots = 0;
    for (int n : nslots) avg_slots += n;
    avg_slots /= R;
    char prm[256];
    snprintf(prm, sizeof prm, "%s E=%d Ne=%d K=%d topk=%d B=%d uniq_experts=%.1f", tag, E,
             Ne, K, topk, B, avg_slots);
    emit("matvec_moe", prm, "stream_GBps", bw, "GB/s");
    emit("matvec_moe", prm, "us_per_layer", us, "us");
  }
  cudaFree(W);
  cudaFree(WS);
  cudaFree(a.x8);
  cudaFree(a.xs);
  cudaFree(Y);
  cudaFree(dslots);
  cudaStreamDestroy(s);
}

int main() {
  std::mt19937 rng(1234);
  bench_dense("up", 10240, 2560, Kind::device, rng);
  bench_dense("down", 2560, 10240, Kind::device, rng);
  if (!quick()) {
    bench_dense("lm_head", 151936, 2048, Kind::device, rng);
    bench_dense("up", 10240, 2560, Kind::hostreg, rng);
    bench_dense("up", 10240, 2560, Kind::pageable, rng);
  }
  // Qwen3-Next-like MoE: 512 experts, hidden 2048, expert ffn 512, top-10
  bench_moe("moe_gate_up", 512, 1024, 2048, 10, rng);
  bench_moe("moe_down", 512, 2048, 512, 10, rng);
  return 0;
}
