// Launch-overhead characterization: the decode path is ~900 tiny kernels per
// token, so these numbers bound tokens/s independent of bandwidth.
// Env SCHED=auto|spin|yield|block selects cudaSetDeviceFlags.
// Env LAT_ONLY=1 runs only the synchronous round-trip tests.
#include <cooperative_groups.h>
#include "common.cuh"
namespace cg = cooperative_groups;

__global__ void k_empty() {}
__global__ void k_small(int* p) {
  if (threadIdx.x == 0) p[blockIdx.x] += 1;
}
// PDL-aware variant: wait on the previous grid, then let the next one start.
__global__ void k_pdl(int* p) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  if (threadIdx.x == 0) p[blockIdx.x] += 1;
  asm volatile("griddepcontrol.launch_dependents;");
}

// Batched sampling: `batches` x `per` iterations, stat over batch means (us).
template <class F>
static std::vector<double> sample_us(int batches, int per, F f) {
  std::vector<double> v;
  for (int i = 0; i < per; i++) f();  // warm
  for (int b = 0; b < batches; b++) {
    double t0 = now_s();
    for (int i = 0; i < per; i++) f();
    v.push_back((now_s() - t0) * 1e6 / per);
  }
  return v;
}

static void launch_pdl(cudaStream_t s, int g, int* p) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = g;
  cfg.blockDim = 256;
  cfg.stream = s;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  CK(cudaLaunchKernelEx(&cfg, k_pdl, p));
}

__device__ unsigned g_bar_count;
__device__ volatile unsigned g_bar_gen;

// hand-rolled grid barrier (atomic counter + generation flag)
__device__ __forceinline__ void grid_bar(unsigned nblocks) {
  __syncthreads();
  if (threadIdx.x == 0) {
    unsigned gen = g_bar_gen;
    __threadfence();
    if (atomicAdd(&g_bar_count, 1) == nblocks - 1) {
      g_bar_count = 0;
      __threadfence();
      g_bar_gen = gen + 1;
    } else {
      while (g_bar_gen == gen) {
      }
    }
    __threadfence();
  }
  __syncthreads();
}

__global__ void k_persist_cg(int n, int* p) {
  cg::grid_group g = cg::this_grid();
  for (int i = 0; i < n; i++) {
    if (threadIdx.x == 0) p[blockIdx.x] += 1;
    g.sync();
  }
}
__global__ void k_persist_bar(int n, int* p) {
  for (int i = 0; i < n; i++) {
    if (threadIdx.x == 0) p[blockIdx.x] += 1;
    grid_bar(gridDim.x);
  }
}

int main() {
  const char* sched = getenv("SCHED");
  std::string sn = sched ? sched : "auto";
  unsigned fl = cudaDeviceScheduleAuto;
  if (sn == "spin") fl = cudaDeviceScheduleSpin;
  if (sn == "yield") fl = cudaDeviceScheduleYield;
  if (sn == "block") fl = cudaDeviceScheduleBlockingSync;
  CK(cudaSetDeviceFlags(fl));
  CK(cudaFree(0));
  int sms = num_sms();
  int* p;
  CK(cudaMalloc(&p, 4096 * sizeof(int)));
  CK(cudaMemset(p, 0, 4096 * sizeof(int)));
  cudaStream_t s;
  CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
  const int B = quick() ? 10 : 20, P = quick() ? 200 : 500;
  std::string pre = "sched=" + sn;

  // --- synchronous round trips ---
  emit("launch", pre, "empty_launch_sync_rt_us", sample_us(B, P, [&] {
         k_empty<<<1, 1, 0, s>>>();
         cudaStreamSynchronize(s);
       }),
       "us");
  emit("launch", pre, "small48x256_launch_sync_rt_us", sample_us(B, P, [&] {
         k_small<<<sms, 256, 0, s>>>(p);
         cudaStreamSynchronize(s);
       }),
       "us");
  emit("launch", pre, "idle_stream_sync_us",
       sample_us(B, P, [&] { cudaStreamSynchronize(s); }), "us");
  {
    cudaEvent_t e;
    CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    emit("launch", pre, "event_record_sync_idle_us", sample_us(B, P, [&] {
           cudaEventRecord(e, s);
           cudaEventSynchronize(e);
         }),
         "us");
    emit("launch", pre, "kernel_event_sync_rt_us", sample_us(B, P, [&] {
           k_empty<<<1, 1, 0, s>>>();
           cudaEventRecord(e, s);
           cudaEventSynchronize(e);
         }),
         "us");
    emit("launch", pre, "kernel_event_query_poll_rt_us", sample_us(B, P, [&] {
           k_empty<<<1, 1, 0, s>>>();
           cudaEventRecord(e, s);
           while (cudaEventQuery(e) == cudaErrorNotReady) {
           }
         }),
         "us");
    cudaEventDestroy(e);
  }
  if (env_int("LAT_ONLY", 0)) return 0;

  // --- back-to-back throughput (host enqueue rate and GPU time per kernel) ---
  const int N = quick() ? 2000 : 10000;
  auto chain = [&](const char* name, auto launch1) {
    std::vector<double> host_us, gpu_us;
    for (int i = 0; i < 100; i++) launch1();
    CK(cudaStreamSynchronize(s));
    for (int r = 0; r < reps(); r++) {
      GpuTimer t;
      t.start(s);
      double t0 = now_s();
      for (int i = 0; i < N; i++) launch1();
      double t1 = now_s();
      float ms = t.stop(s);
      host_us.push_back((t1 - t0) * 1e6 / N);
      gpu_us.push_back(ms * 1e3 / N);
    }
    emit("launch", pre + " " + name, "host_enqueue_us_per_kernel", host_us, "us");
    emit("launch", pre + " " + name, "gpu_us_per_kernel", gpu_us, "us");
  };
  chain("stream_empty_1x1", [&] { k_empty<<<1, 1, 0, s>>>(); });
  chain("stream_small_48x256", [&] { k_small<<<sms, 256, 0, s>>>(p); });
  chain("stream_pdl_48x256", [&] { launch_pdl(s, sms, p); });

  // --- CUDA graphs: N-node linear chains, the Strata-like 930 nodes ---
  for (int nodes : {1, 10, 100, 930}) {
    for (int pdl = 0; pdl < 2; pdl++) {
      cudaGraph_t g;
      cudaGraphExec_t ge;
      CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
      for (int i = 0; i < nodes; i++) {
        if (pdl)
          launch_pdl(s, sms, p);
        else
          k_small<<<sms, 256, 0, s>>>(p);
      }
      CK(cudaStreamEndCapture(s, &g));
      double t0 = now_s();
      CK(cudaGraphInstantiate(&ge, g, 0));
      double inst_us = (now_s() - t0) * 1e6;
      CK(cudaGraphUpload(ge, s));
      for (int i = 0; i < 5; i++) CK(cudaGraphLaunch(ge, s));
      CK(cudaStreamSynchronize(s));
      int L = std::max(10, 20000 / nodes);
      std::vector<double> per_node, per_graph_rt, host_launch;
      for (int r = 0; r < reps(); r++) {
        GpuTimer t;
        t.start(s);
        double h0 = now_s();
        for (int i = 0; i < L; i++) cudaGraphLaunch(ge, s);
        double h1 = now_s();
        float ms = t.stop(s);
        per_node.push_back(ms * 1e3 / (L * nodes));
        host_launch.push_back((h1 - h0) * 1e6 / L);
      }
      per_graph_rt = sample_us(B, std::max(5, P / nodes), [&] {
        cudaGraphLaunch(ge, s);
        cudaStreamSynchronize(s);
      });
      std::string prm = pre + " graph nodes=" + std::to_string(nodes) +
                        (pdl ? " pdl=1" : " pdl=0");
      emit("launch", prm, "gpu_us_per_node", per_node, "us");
      emit("launch", prm, "host_us_per_graph_launch", host_launch, "us");
      emit("launch", prm, "graph_launch_sync_rt_us", per_graph_rt, "us");
      emit1("launch", prm, "instantiate_us", inst_us, "us");
      cudaGraphExecDestroy(ge);
      cudaGraphDestroy(g);
    }
  }

  // --- cross-stream event hops ---
  {
    cudaStream_t s2;
    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    cudaEvent_t e1, e2;
    CK(cudaEventCreateWithFlags(&e1, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&e2, cudaEventDisableTiming));
    const int H = quick() ? 500 : 2000;
    std::vector<double> v;
    for (int r = 0; r < reps(); r++) {
      CK(cudaStreamSynchronize(s));
      double t0 = now_s();
      for (int i = 0; i < H; i++) {
        k_small<<<1, 32, 0, s>>>(p);
        cudaEventRecord(e1, s);
        cudaStreamWaitEvent(s2, e1, 0);
        k_small<<<1, 32, 0, s2>>>(p + 64);
        cudaEventRecord(e2, s2);
        cudaStreamWaitEvent(s, e2, 0);
      }
      CK(cudaStreamSynchronize(s));
      v.push_back((now_s() - t0) * 1e6 / (2 * H));
    }
    emit("launch", pre, "cross_stream_hop_us", v, "us");
    cudaStreamDestroy(s2);
  }

  // --- persistent kernel: grid-wide barrier cost replacing a launch ---
  for (int bps : {1, 2, 4}) {
    int nb = 0;
    CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k_persist_cg, 256, 0));
    if (bps > nb) continue;
    int grid = sms * bps;
    int n = quick() ? 5000 : 20000;
    void* args[] = {&n, &p};
    std::vector<double> v, v2;
    for (int r = 0; r < reps(); r++) {
      GpuTimer t;
      t.start(s);
      CK(cudaLaunchCooperativeKernel((void*)k_persist_cg, grid, 256, args, 0, s));
      float ms = t.stop(s);
      v.push_back(ms * 1e3 / n);
      t.start(s);
      k_persist_bar<<<grid, 256, 0, s>>>(n, p);
      ms = t.stop(s);
      v2.push_back(ms * 1e3 / n);
    }
    std::string prm = pre + " grid=" + std::to_string(grid) + "x256";
    emit("persist", prm, "cg_grid_sync_us", v, "us");
    emit("persist", prm, "atomic_grid_barrier_us", v2, "us");
  }
  CK(cudaGetLastError());
  return 0;
}
