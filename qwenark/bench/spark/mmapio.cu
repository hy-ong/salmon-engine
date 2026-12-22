// File -> memory -> GPU paths for an mmapped GGUF and an SSD prefix cache.
// usage: mmapio <file> ; the file must already exist (runner creates it).
// Cold tests drop the page cache via `sudo -n` (passwordless sudo required).
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <thread>
#include "common.cuh"

static void drop_caches() {
  sync();
  if (system("sudo -n sh -c 'echo 3 > /proc/sys/vm/drop_caches'") != 0)
    fprintf(stderr, "drop_caches failed\n");
}

static double touch_mmap(const char* p, size_t len, int threads, bool full) {
  std::vector<std::thread> th;
  std::vector<unsigned long> sums(threads);
  double t0 = now_s();
  for (int t = 0; t < threads; t++)
    th.emplace_back([&, t] {
      size_t a = len / threads * t, b = (t == threads - 1) ? len : len / threads * (t + 1);
      unsigned long s = 0;
      if (full)
        for (size_t i = a; i < b; i += 8) s += *(const unsigned long*)(p + i);
      else
        for (size_t i = a; i < b; i += 4096) s += p[i];
      sums[t] = s;
    });
  for (auto& x : th) x.join();
  double dt = now_s() - t0;
  if (sums[0] == 42) printf("#");
  return len / dt / GB;
}

static double pread_all(int fd, size_t len, int threads, size_t chunk, bool direct) {
  std::vector<std::thread> th;
  double t0 = now_s();
  for (int t = 0; t < threads; t++)
    th.emplace_back([&, t] {
      void* buf;
      if (posix_memalign(&buf, 4096, chunk)) return;
      for (size_t off = (size_t)t * chunk; off < len; off += (size_t)threads * chunk)
        if (pread(fd, buf, chunk, off) <= 0) break;
      free(buf);
    });
  for (auto& x : th) x.join();
  (void)direct;
  return len / (now_s() - t0) / GB;
}

__global__ void k_read(const int4* __restrict__ p, size_t n, int* sink) {
  size_t st = (size_t)gridDim.x * blockDim.x;
  int acc = 0;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += st) {
    int4 v = __ldg(p + i);
    acc ^= v.x ^ v.y ^ v.z ^ v.w;
  }
  if (acc == 0x7f7f1234) sink[0] = acc;
}

static double gpu_read(const void* p, size_t len, int* sink) {
  GpuTimer t;
  t.start();
  k_read<<<num_sms() * 6, 256>>>((const int4*)p, len / 16, sink);
  float ms = t.stop();
  cudaError_t e = cudaGetLastError();
  if (e != cudaSuccess) {
    fprintf(stderr, "gpu_read: %s\n", cudaGetErrorString(e));
    return -1;
  }
  return len / (ms * 1e-3) / GB;
}

int main(int argc, char** argv) {
  if (argc < 2) return 1;
  const char* path = argv[1];
  int fd = open(path, O_RDONLY);
  struct stat st;
  if (fd < 0 || fstat(fd, &st)) return 1;
  size_t len = st.st_size;
  std::string fsz = "file=" + fmt_size(len);
  int* sink;
  CK(cudaMalloc(&sink, 64));
  int R = quick() ? 2 : 3;
  auto cold = [&](const char* name, auto f) {
    std::vector<double> v;
    for (int r = 0; r < R; r++) {
      drop_caches();
      v.push_back(f());
    }
    emit("mmapio", fsz + " " + name, "GBps", v, "GB/s");
  };
  auto map = [&]() {
    void* p = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
    if (p == MAP_FAILED) exit(1);
    return (const char*)p;
  };
  cold("cold mmap touch-1B/page 1thr", [&] {
    const char* p = map();
    double r = touch_mmap(p, len, 1, false);
    munmap((void*)p, len);
    return r;
  });
  cold("cold mmap touch-1B/page 8thr", [&] {
    const char* p = map();
    double r = touch_mmap(p, len, 8, false);
    munmap((void*)p, len);
    return r;
  });
  cold("cold mmap MADV_SEQUENTIAL full-read 1thr", [&] {
    const char* p = map();
    madvise((void*)p, len, MADV_SEQUENTIAL);
    double r = touch_mmap(p, len, 1, true);
    munmap((void*)p, len);
    return r;
  });
  cold("cold mmap MADV_WILLNEED+touch 8thr", [&] {
    const char* p = map();
    double t0 = now_s();
    madvise((void*)p, len, MADV_WILLNEED);
    touch_mmap(p, len, 8, false);
    double r = len / (now_s() - t0) / GB;
    munmap((void*)p, len);
    return r;
  });
  cold("cold MAP_POPULATE", [&] {
    double t0 = now_s();
    void* p = mmap(nullptr, len, PROT_READ, MAP_SHARED | MAP_POPULATE, fd, 0);
    double r = len / (now_s() - t0) / GB;
    munmap(p, len);
    return r;
  });
  cold("cold pread 8MiB 1thr", [&] { return pread_all(fd, len, 1, 8 * MiB, false); });
  cold("cold pread 8MiB 8thr", [&] { return pread_all(fd, len, 8, 8 * MiB, false); });
  {
    int dfd = open(path, O_RDONLY | O_DIRECT);
    if (dfd >= 0) {
      cold("O_DIRECT pread 8MiB 4thr", [&] { return pread_all(dfd, len, 4, 8 * MiB, true); });
      cold("O_DIRECT pread 8MiB 8thr", [&] { return pread_all(dfd, len, 8, 8 * MiB, true); });
      close(dfd);
    }
  }
  // cold GPU-first access to a file mapping (GPU faults serviced via ATS)
  {
    size_t gl = std::min<size_t>(len, 1 * GiB);
    cold("cold mmap GPU-first read 1GiB", [&] {
      const char* p = map();
      double r = gpu_read(p, gl, sink) * gl / gl;
      munmap((void*)p, len);
      return r;
    });
  }
  // warm page cache
  {
    const char* p = map();
    touch_mmap(p, len, 8, false);
    std::vector<double> v1, v8, g, gr, reg;
    for (int r = 0; r < R; r++) {
      v1.push_back(touch_mmap(p, len, 1, true));
      v8.push_back(touch_mmap(p, len, 8, true));
    }
    emit("mmapio", fsz + " warm mmap full-read 1thr", "GBps", v1, "GB/s");
    emit("mmapio", fsz + " warm mmap full-read 8thr", "GBps", v8, "GB/s");
    gpu_read(p, len, sink);
    for (int r = 0; r < R + 2; r++) g.push_back(gpu_read(p, len, sink));
    emit("mmapio", fsz + " warm mmap GPU read (ATS, unregistered)", "GBps", g, "GB/s");
    for (int r = 0; r < R; r++) {
      double t0 = now_s();
      cudaError_t e = cudaHostRegister((void*)p, len, cudaHostRegisterReadOnly);
      double dt = now_s() - t0;
      if (e != cudaSuccess) {
        fprintf(stderr, "cudaHostRegister(mmap, ReadOnly): %s\n", cudaGetErrorString(e));
        cudaGetLastError();
        break;
      }
      reg.push_back(len / dt / GB);
      gpu_read(p, len, sink);
      gr.push_back(gpu_read(p, len, sink));
      cudaHostUnregister((void*)p);
    }
    if (!reg.empty()) {
      emit("mmapio", fsz + " cudaHostRegister(mmap,ReadOnly) rate", "GBps", reg, "GB/s");
      emit("mmapio", fsz + " warm mmap GPU read (registered)", "GBps", gr, "GB/s");
    }
    munmap((void*)p, len);
  }
  close(fd);
  return 0;
}
