// Peak arithmetic throughput on GB10: CUDA-core FMA and warp-level mma.sync
// tensor-core instructions per data type. Build for sm_121 / sm_121a /
// sm_121f to see which instructions each target exposes.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "common.cuh"

#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
#define HAVE_FP4_MMA 1
#else
#define HAVE_FP4_MMA 0
#endif

__global__ void k_ffma(float* out, int iters, float b, float c) {
  float a[8];
#pragma unroll
  for (int i = 0; i < 8; i++) a[i] = threadIdx.x * 1e-7f + i;
  for (int it = 0; it < iters; it++)
#pragma unroll
    for (int i = 0; i < 8; i++) a[i] = fmaf(a[i], b, c);
  float s = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) s += a[i];
  if (s == 1234.5f) out[0] = s;
}
__global__ void k_hfma2(float* out, int iters, float bf, float cf) {
  half2 a[8], b = __float2half2_rn(bf), c = __float2half2_rn(cf);
#pragma unroll
  for (int i = 0; i < 8; i++) a[i] = __float2half2_rn(threadIdx.x * 1e-4f + i);
  for (int it = 0; it < iters; it++)
#pragma unroll
    for (int i = 0; i < 8; i++) a[i] = __hfma2(a[i], b, c);
  float s = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) s += __low2float(a[i]) + __high2float(a[i]);
  if (s == 1234.5f) out[0] = s;
}
__global__ void k_bfma2(float* out, int iters, float bf, float cf) {
  __nv_bfloat162 a[8], b = __float2bfloat162_rn(bf), c = __float2bfloat162_rn(cf);
#pragma unroll
  for (int i = 0; i < 8; i++) a[i] = __float2bfloat162_rn(threadIdx.x * 1e-4f + i);
  for (int it = 0; it < iters; it++)
#pragma unroll
    for (int i = 0; i < 8; i++) a[i] = __hfma2(a[i], b, c);
  float s = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) s += __low2float(a[i]) + __high2float(a[i]);
  if (s == 1234.5f) out[0] = s;
}

// 4 independent accumulators per warp; operands from kernel args (opaque).
#define ACC_F32 float c[4][4] = {};
#define SINK_F32                                         \
  float s = 0;                                           \
  for (int k = 0; k < 4; k++)                            \
    for (int j = 0; j < 4; j++) s += c[k][j];            \
  if (s == 1234.5f) out[0] = s;

__global__ void k_mma_f16_f32(float* out, int iters, unsigned a, unsigned b) {
  ACC_F32
  for (int it = 0; it < iters; it++)
#pragma unroll
    for (int k = 0; k < 4; k++)
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, "
          "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3])
          : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b));
  SINK_F32
}
__global__ void k_mma_f16_f16(float* out, int iters, unsigned a, unsigned b) {
  unsigned c[4][2] = {};
  for (int it = 0; it < iters; it++)
#pragma unroll
    for (int k = 0; k < 4; k++)
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, "
          "{%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
          : "+r"(c[k][0]), "+r"(c[k][1])
          : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b));
  unsigned s = 0;
  for (int k = 0; k < 4; k++) s ^= c[k][0] ^ c[k][1];
  if (s == 0x12345u) out[0] = s;
}
__global__ void k_mma_bf16_f32(float* out, int iters, unsigned a, unsigned b) {
  ACC_F32
  for (int it = 0; it < iters; it++)
#pragma unroll
    for (int k = 0; k < 4; k++)
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, "
          "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3])
          : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b));
  SINK_F32
}
__global__ void k_mma_tf32_f32(float* out, int iters, unsigned a, unsigned b) {
  ACC_F32
  for (int it = 0; it < iters; it++)
#pragma unroll
    for (int k = 0; k < 4; k++)
      asm volatile(
          "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3}, "
          "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3])
          : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b));
  SINK_F32
}
__global__ void k_mma_e4m3_f32(float* out, int iters, unsigned a, unsigned b) {
  ACC_F32
  for (int it = 0; it < iters; it++)
#pragma unroll
    for (int k = 0; k < 4; k++)
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, "
          "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3])
          : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b));
  SINK_F32
}
__global__ void k_mma_s8_s32(float* out, int iters, unsigned a, unsigned b) {
  int c[4][4] = {};
  for (int it = 0; it < iters; it++)
#pragma unroll
    for (int k = 0; k < 4; k++)
      asm volatile(
          "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, "
          "{%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+r"(c[k][0]), "+r"(c[k][1]), "+r"(c[k][2]), "+r"(c[k][3])
          : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b));
  int s = 0;
  for (int k = 0; k < 4; k++)
    for (int j = 0; j < 4; j++) s ^= c[k][j];
  if (s == 0x12345) out[0] = s;
}
// FP4 family (needs sm_121a or sm_121f). If the build target lacks them the
// kernel writes a sentinel and the host reports "unsupported".
__global__ void k_mma_e2m1_f8f6f4(float* out, int iters, unsigned a, unsigned b) {
#if HAVE_FP4_MMA
  ACC_F32
  for (int it = 0; it < iters; it++)
#pragma unroll
    for (int k = 0; k < 4; k++)
      asm volatile(
          "mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e2m1.e2m1.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
          : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3])
          : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b));
  SINK_F32
#else
  if (threadIdx.x == 0 && blockIdx.x == 0) out[1] = -1.f;
#endif
}
__global__ void k_mma_nvfp4(float* out, int iters, unsigned a, unsigned b) {
#if HAVE_FP4_MMA
  ACC_F32
  unsigned sfa = 0x38383838u, sfb = 0x38383838u;  // ue4m3 1.0
  unsigned short z = 0;
  for (int it = 0; it < iters; it++)
#pragma unroll
    for (int k = 0; k < 4; k++)
      asm volatile(
          "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64."
          "row.col.f32.e2m1.e2m1.f32.ue4m3 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
          "{%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
          : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3])
          : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b), "r"(sfa), "h"(z),
            "h"(z), "r"(sfb), "h"(z), "h"(z));
  SINK_F32
#else
  if (threadIdx.x == 0 && blockIdx.x == 0) out[1] = -1.f;
#endif
}
__global__ void k_mma_mxfp4(float* out, int iters, unsigned a, unsigned b) {
#if HAVE_FP4_MMA
  ACC_F32
  unsigned sfa = 0x7f7f7f7fu, sfb = 0x7f7f7f7fu;  // ue8m0 1.0
  unsigned short z = 0;
  for (int it = 0; it < iters; it++)
#pragma unroll
    for (int k = 0; k < 4; k++)
      asm volatile(
          "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64."
          "row.col.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
          "{%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
          : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3])
          : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b), "r"(sfa), "h"(z),
            "h"(z), "r"(sfb), "h"(z), "h"(z));
  SINK_F32
#else
  if (threadIdx.x == 0 && blockIdx.x == 0) out[1] = -1.f;
#endif
}
__global__ void k_mma_mxfp8(float* out, int iters, unsigned a, unsigned b) {
#if HAVE_FP4_MMA
  ACC_F32
  unsigned sfa = 0x7f7f7f7fu, sfb = 0x7f7f7f7fu;
  unsigned short z = 0;
  for (int it = 0; it < iters; it++)
#pragma unroll
    for (int k = 0; k < 4; k++)
      asm volatile(
          "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32."
          "row.col.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
          "{%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
          : "+f"(c[k][0]), "+f"(c[k][1]), "+f"(c[k][2]), "+f"(c[k][3])
          : "r"(a), "r"(a), "r"(a), "r"(a), "r"(b), "r"(b), "r"(sfa), "h"(z),
            "h"(z), "r"(sfb), "h"(z), "h"(z));
  SINK_F32
#else
  if (threadIdx.x == 0 && blockIdx.x == 0) out[1] = -1.f;
#endif
}

typedef void (*KF)(float*, int, unsigned, unsigned);
typedef void (*KFf)(float*, int, float, float);

int main() {
  int sms = num_sms();
  float* out;
  CK(cudaMalloc(&out, 64));
  int threads = 256, blocks = sms * 4;
  int r = reps();

  struct FC {
    const char* name;
    KFf f;
    double flop_per_iter_thread;
  } fcs[] = {{"fp32_ffma", k_ffma, 8 * 2.0},
             {"fp16_hfma2", k_hfma2, 8 * 4.0},
             {"bf16_hfma2", k_bfma2, 8 * 4.0}};
  for (auto& c : fcs) {
    int iters = 20000;
    c.f<<<blocks, threads>>>(out, 100, 1.0001f, 0.999f);
    CK(cudaDeviceSynchronize());
    std::vector<double> v;
    for (int i = 0; i < r; i++) {
      GpuTimer t;
      t.start();
      c.f<<<blocks, threads>>>(out, iters, 1.0001f, 0.999f);
      float ms = t.stop();
      v.push_back((double)blocks * threads * iters * c.flop_per_iter_thread /
                  (ms * 1e-3) / 1e12);
    }
    emit("compute", c.name, "TFLOPS", v, "TFLOPS");
  }

  struct MC {
    const char* name;
    KF f;
    double flop_per_mma;
    unsigned a, b;
  } mcs[] = {
      {"mma_f16_f32acc_m16n8k16", k_mma_f16_f32, 2.0 * 16 * 8 * 16, 0x3c003c00u, 0x3c003c00u},
      {"mma_f16_f16acc_m16n8k16", k_mma_f16_f16, 2.0 * 16 * 8 * 16, 0x3c003c00u, 0x3c003c00u},
      {"mma_bf16_f32acc_m16n8k16", k_mma_bf16_f32, 2.0 * 16 * 8 * 16, 0x3f803f80u, 0x3f803f80u},
      {"mma_tf32_f32acc_m16n8k8", k_mma_tf32_f32, 2.0 * 16 * 8 * 8, 0x3f800000u, 0x3f800000u},
      {"mma_e4m3_f32acc_m16n8k32", k_mma_e4m3_f32, 2.0 * 16 * 8 * 32, 0x38383838u, 0x38383838u},
      {"mma_s8_s32acc_m16n8k32", k_mma_s8_s32, 2.0 * 16 * 8 * 32, 0x01010101u, 0x01010101u},
      {"mma_e2m1_f8f6f4_m16n8k32", k_mma_e2m1_f8f6f4, 2.0 * 16 * 8 * 32, 0x02020202u, 0x02020202u},
      {"mma_mxfp8_e4m3_blockscale_m16n8k32", k_mma_mxfp8, 2.0 * 16 * 8 * 32, 0x38383838u, 0x38383838u},
      {"mma_mxfp4_blockscale_m16n8k64", k_mma_mxfp4, 2.0 * 16 * 8 * 64, 0x22222222u, 0x22222222u},
      {"mma_nvfp4_blockscale_m16n8k64", k_mma_nvfp4, 2.0 * 16 * 8 * 64, 0x22222222u, 0x22222222u},
  };
  for (auto& c : mcs) {
    float flag = 0;
    CK(cudaMemset(out, 0, 64));
    c.f<<<blocks, threads>>>(out, 10, c.a, c.b);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
      fprintf(stderr, "%s: %s\n", c.name, cudaGetErrorString(e));
      emit1("compute", c.name, "error", 1, "bool");
      return 1;
    }
    CK(cudaMemcpy(&flag, out + 1, 4, cudaMemcpyDeviceToHost));
    if (flag == -1.f) {
      emit1("compute", c.name, "unsupported_in_build", 1, "bool");
      continue;
    }
    int iters = 4000;
    std::vector<double> v;
    for (int i = 0; i < r; i++) {
      GpuTimer t;
      t.start();
      c.f<<<blocks, threads>>>(out, iters, c.a, c.b);
      float ms = t.stop();
      v.push_back((double)blocks * (threads / 32) * iters * 4 * c.flop_per_mma /
                  (ms * 1e-3) / 1e12);
    }
    emit("compute", c.name, "TFLOPS", v, "TFLOPS");
  }
  return 0;
}
