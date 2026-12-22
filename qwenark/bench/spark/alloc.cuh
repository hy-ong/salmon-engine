// Allocation kinds compared on GB10's unified LPDDR5x.
//   device    cudaMalloc
//   hostreg   posix_memalign(2 MiB) + CPU touch + cudaHostRegister
//   pinned    cudaMallocHost
//   pageable  posix_memalign + CPU touch, GPU reads it directly (ATS/HMM)
//   managed   cudaMallocManaged (reference only; forum advice is to avoid it)
#pragma once
#include <sys/mman.h>
#include "common.cuh"

enum class Kind { device, hostreg, pinned, pageable, managed };

static inline const char* kind_name(Kind k) {
  switch (k) {
    case Kind::device: return "device";
    case Kind::hostreg: return "hostreg";
    case Kind::pinned: return "pinned";
    case Kind::pageable: return "pageable";
    case Kind::managed: return "managed";
  }
  return "?";
}

static inline bool parse_kind(const char* s, Kind* k) {
  for (Kind c : {Kind::device, Kind::hostreg, Kind::pinned, Kind::pageable,
                 Kind::managed})
    if (!strcmp(s, kind_name(c))) {
      *k = c;
      return true;
    }
  return false;
}

struct Buf {
  Kind kind;
  size_t bytes = 0;
  void* host = nullptr;  // CPU pointer when CPU-visible
  void* dev = nullptr;   // pointer the GPU dereferences
};

static inline bool buf_alloc(Buf* b, Kind kind, size_t bytes,
                             bool cpu_touch = true) {
  b->kind = kind;
  b->bytes = bytes;
  b->host = b->dev = nullptr;
  cudaError_t e = cudaSuccess;
  switch (kind) {
    case Kind::device:
      e = cudaMalloc(&b->dev, bytes);
      if (e == cudaSuccess) e = cudaMemset(b->dev, 1, bytes);
      break;
    case Kind::pinned:
      e = cudaMallocHost(&b->host, bytes);
      if (e == cudaSuccess) {
        memset(b->host, 1, bytes);
        b->dev = b->host;
      }
      break;
    case Kind::managed:
      e = cudaMallocManaged(&b->dev, bytes);
      if (e == cudaSuccess) {
        b->host = b->dev;
        CK(cudaMemset(b->dev, 1, bytes));
      }
      break;
    case Kind::hostreg:
    case Kind::pageable: {
      void* p = nullptr;
      if (posix_memalign(&p, 2 * MiB, bytes) != 0) return false;
      madvise(p, bytes, MADV_HUGEPAGE);
      if (cpu_touch) memset(p, 1, bytes);
      b->host = b->dev = p;
      if (kind == Kind::hostreg) e = cudaHostRegister(p, bytes, 0);
      break;
    }
  }
  if (e != cudaSuccess) {
    fprintf(stderr, "alloc %s %zu failed: %s\n", kind_name(kind), bytes,
            cudaGetErrorString(e));
    cudaGetLastError();
    return false;
  }
  CK(cudaDeviceSynchronize());
  return true;
}

static inline void buf_free(Buf* b) {
  switch (b->kind) {
    case Kind::device: cudaFree(b->dev); break;
    case Kind::pinned: cudaFreeHost(b->host); break;
    case Kind::managed: cudaFree(b->dev); break;
    case Kind::hostreg:
      cudaHostUnregister(b->host);
      free(b->host);
      break;
    case Kind::pageable: free(b->host); break;
  }
  b->host = b->dev = nullptr;
}
