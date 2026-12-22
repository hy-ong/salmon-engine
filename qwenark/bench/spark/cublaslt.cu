// cuBLASLt GEMM peak on sm_121 for each data type, and whether a heuristic
// algorithm exists at all. TN layout (A^T * B), as required for FP8/FP4.
#include <cublasLt.h>
#include <cuda_fp16.h>
#include "common.cuh"

#define CKB(x)                                                          \
  do {                                                                  \
    cublasStatus_t s_ = (x);                                            \
    if (s_ != CUBLAS_STATUS_SUCCESS) {                                  \
      fprintf(stderr, "cublas %s -> %d (line %d)\n", #x, (int)s_, __LINE__); \
      ok = false;                                                       \
      goto done;                                                        \
    }                                                                   \
  } while (0)

struct Case {
  const char* name;
  cudaDataType_t ab, cd;
  cublasComputeType_t comp;
  cudaDataType_t scale;
  int ab_bits;
  int blockscale;  // 0 none, 16 = VEC16_UE4M3 (NVFP4), 32 = VEC32_UE8M0 (MX)
  bool tensor_scale;
};

static bool run_case(cublasLtHandle_t lt, const Case& c, int M, int N, int K,
                     void* ws, size_t wsz) {
  bool ok = true;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t A = nullptr, B = nullptr, C = nullptr;
  cublasLtMatmulPreference_t pref = nullptr;
  cublasLtMatmulHeuristicResult_t heur[8];
  int nres = 0;
  void *dA = 0, *dB = 0, *dC = 0, *sA = 0, *sB = 0, *ts = 0;
  size_t abytes = (size_t)M * K * c.ab_bits / 8, bbytes = (size_t)N * K * c.ab_bits / 8;
  size_t cbytes = (size_t)M * N * (c.cd == CUDA_R_32F || c.cd == CUDA_R_32I ? 4 : 2);
  float alpha = 1.f, beta = 0.f;
  int ialpha = 1, ibeta = 0;
  half halpha = __float2half(1.f), hbeta = __float2half(0.f);
  void *pa = &alpha, *pb = &beta;
  if (c.scale == CUDA_R_32I) pa = &ialpha, pb = &ibeta;
  if (c.scale == CUDA_R_16F) pa = &halpha, pb = &hbeta;
  cublasOperation_t tA = CUBLAS_OP_T, tB = CUBLAS_OP_N;
  std::string prm = std::string(c.name) + " M=" + std::to_string(M) +
                    " N=" + std::to_string(N) + " K=" + std::to_string(K);
  CK(cudaMalloc(&dA, abytes));
  CK(cudaMalloc(&dB, bbytes));
  CK(cudaMalloc(&dC, cbytes));
  CK(cudaMemset(dA, 0x22, abytes));
  CK(cudaMemset(dB, 0x22, bbytes));
  CKB(cublasLtMatmulDescCreate(&op, c.comp, c.scale));
  CKB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof tA));
  CKB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof tB));
  if (c.blockscale) {
    cublasLtMatmulMatrixScale_t mode = c.blockscale == 16
                                           ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
                                           : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    size_t sbA = (size_t)((M + 127) / 128 * 128) * ((K / c.blockscale + 3) / 4 * 4);
    size_t sbB = (size_t)((N + 127) / 128 * 128) * ((K / c.blockscale + 3) / 4 * 4);
    CK(cudaMalloc(&sA, sbA));
    CK(cudaMalloc(&sB, sbB));
    CK(cudaMemset(sA, c.blockscale == 16 ? 0x38 : 0x7f, sbA));
    CK(cudaMemset(sB, c.blockscale == 16 ? 0x38 : 0x7f, sbB));
    CKB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &mode, sizeof mode));
    CKB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &mode, sizeof mode));
    CKB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof sA));
    CKB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof sB));
  } else if (c.tensor_scale) {
    float one = 1.f;
    CK(cudaMalloc(&ts, 16));
    CK(cudaMemcpy(ts, &one, 4, cudaMemcpyHostToDevice));
    CKB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &ts, sizeof ts));
    CKB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &ts, sizeof ts));
  }
  CKB(cublasLtMatrixLayoutCreate(&A, c.ab, K, M, K));
  CKB(cublasLtMatrixLayoutCreate(&B, c.ab, K, N, K));
  CKB(cublasLtMatrixLayoutCreate(&C, c.cd, M, N, M));
  CKB(cublasLtMatmulPreferenceCreate(&pref));
  CKB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsz, sizeof wsz));
  {
    cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, op, A, B, C, C, pref, 8, heur, &nres);
    if (st != CUBLAS_STATUS_SUCCESS || nres == 0) {
      fprintf(stderr, "%s: no algorithm (status %d)\n", prm.c_str(), (int)st);
      emit1("cublaslt", prm, "supported", 0, "bool");
      goto done;
    }
  }
  {
    // pick the fastest of the returned algorithms
    int best = -1;
    double best_ms = 1e30;
    for (int i = 0; i < nres; i++) {
      cublasStatus_t st = cublasLtMatmul(lt, op, pa, dA, A, dB, B, pb, dC, C, dC, C,
                                         &heur[i].algo, ws, wsz, 0);
      if (st != CUBLAS_STATUS_SUCCESS) continue;
      if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaGetLastError();
        continue;
      }
      GpuTimer t;
      t.start();
      for (int j = 0; j < 3; j++)
        cublasLtMatmul(lt, op, pa, dA, A, dB, B, pb, dC, C, dC, C, &heur[i].algo, ws, wsz, 0);
      double ms = t.stop() / 3;
      if (ms < best_ms) best_ms = ms, best = i;
    }
    if (best < 0) {
      emit1("cublaslt", prm, "supported", 0, "bool");
      goto done;
    }
    std::vector<double> v;
    int L = std::max(3, (int)(200.0 / best_ms));
    for (int r = 0; r < reps(); r++) {
      GpuTimer t;
      t.start();
      for (int j = 0; j < L; j++)
        cublasLtMatmul(lt, op, pa, dA, A, dB, B, pb, dC, C, dC, C, &heur[best].algo, ws, wsz, 0);
      double ms = t.stop() / L;
      v.push_back(2.0 * M * N * K / (ms * 1e-3) / 1e12);
    }
    emit1("cublaslt", prm, "supported", 1, "bool");
    emit("cublaslt", prm, "TFLOPS", v, "TFLOPS");
  }
done:
  CK(cudaGetLastError());
  if (pref) cublasLtMatmulPreferenceDestroy(pref);
  if (A) cublasLtMatrixLayoutDestroy(A);
  if (B) cublasLtMatrixLayoutDestroy(B);
  if (C) cublasLtMatrixLayoutDestroy(C);
  if (op) cublasLtMatmulDescDestroy(op);
  cudaFree(dA);
  cudaFree(dB);
  cudaFree(dC);
  cudaFree(sA);
  cudaFree(sB);
  cudaFree(ts);
  return ok;
}

int main() {
  cublasLtHandle_t lt;
  if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) return 1;
  printf("# cublasLt version %zu\n", cublasLtGetVersion());
  size_t wsz = 64 * MiB;
  void* ws;
  CK(cudaMalloc(&ws, wsz));
  Case cases[] = {
      {"fp16_f32acc", CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_32F, CUDA_R_32F, 16, 0, false},
      {"fp16_f16acc", CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F, CUDA_R_16F, 16, 0, false},
      {"bf16_f32acc", CUDA_R_16BF, CUDA_R_16BF, CUBLAS_COMPUTE_32F, CUDA_R_32F, 16, 0, false},
      {"tf32", CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F, 32, 0, false},
      {"int8_s32", CUDA_R_8I, CUDA_R_32I, CUBLAS_COMPUTE_32I, CUDA_R_32I, 8, 0, false},
      {"fp8_e4m3_tensorscale", CUDA_R_8F_E4M3, CUDA_R_16BF, CUBLAS_COMPUTE_32F, CUDA_R_32F, 8, 0, true},
      {"mxfp8_e4m3_vec32", CUDA_R_8F_E4M3, CUDA_R_16BF, CUBLAS_COMPUTE_32F, CUDA_R_32F, 8, 32, false},
      {"nvfp4_e2m1_vec16", CUDA_R_4F_E2M1, CUDA_R_16BF, CUBLAS_COMPUTE_32F, CUDA_R_32F, 4, 16, false},
  };
  std::vector<int> sizes = quick() ? std::vector<int>{4096} : std::vector<int>{2048, 4096, 8192};
  for (auto& c : cases)
    for (int s : sizes) run_case(lt, c, s, s, s, ws, wsz);
  // decode/prefill-shaped: M=weights rows, N=tokens
  for (auto& c : cases)
    for (int n : {8, 128, 512}) run_case(lt, c, 10240, n, 2560, ws, wsz);
  cudaFree(ws);
  cublasLtDestroy(lt);
  return 0;
}
