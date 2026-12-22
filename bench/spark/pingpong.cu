// CPU <-> GPU coherence latency over NVLink-C2C: a single GPU thread and a
// single CPU thread bounce a counter through CPU-visible memory. This is also
// the doorbell latency a persistent decode kernel would see from the host.
#include <atomic>
#include <thread>
#include "alloc.cuh"

__device__ __forceinline__ unsigned ld_acq_sys(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_rel_sys(unsigned* p, unsigned v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

// f[0]: CPU->GPU ping, f[64]: GPU->CPU pong, f[128]: abort
__global__ void k_pong(unsigned* f, int n) {
  for (int i = 0; i < n; i++) {
    unsigned want = 2 * i + 1;
    while (ld_acq_sys(f) != want) {
      if (ld_acq_sys(f + 128)) return;
    }
    st_rel_sys(f + 64, want + 1);
  }
}

int main() {
  int n = quick() ? 2000 : 20000;
  int batch = n / 20;
  for (Kind k : {Kind::pinned, Kind::hostreg, Kind::pageable, Kind::managed}) {
    Buf b;
    if (!buf_alloc(&b, k, 2 * MiB)) continue;
    memset(b.host, 0, 4096);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    volatile unsigned* h = (volatile unsigned*)b.host;
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    k_pong<<<1, 1, 0, s>>>((unsigned*)b.dev, n);
    std::vector<double> rt;
    bool ok = true;
    double tb = now_s();
    for (int i = 0; i < n && ok; i++) {
      __atomic_store_n((unsigned*)&h[0], 2u * i + 1, __ATOMIC_RELEASE);
      double t0 = now_s();
      while (__atomic_load_n((unsigned*)&h[64], __ATOMIC_ACQUIRE) != 2u * i + 2) {
        if (now_s() - t0 > 5.0) {
          ok = false;
          break;
        }
      }
      if ((i + 1) % batch == 0) {
        double t = now_s();
        rt.push_back((t - tb) * 1e6 / batch);
        tb = t;
      }
    }
    if (!ok) {
      __atomic_store_n((unsigned*)&h[128], 1u, __ATOMIC_RELEASE);
      fprintf(stderr, "pingpong %s: timed out (no coherence?)\n", kind_name(k));
      emit1("pingpong", std::string("kind=") + kind_name(k), "timeout", 1, "bool");
    } else {
      rt.erase(rt.begin());  // first batch includes kernel launch
      emit("pingpong", std::string("kind=") + kind_name(k), "round_trip_us", rt,
           "us");
    }
    CK(cudaStreamSynchronize(s));
    cudaStreamDestroy(s);
    buf_free(&b);
  }
  return 0;
}
