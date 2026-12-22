// qwenark engine 的非有限值掃描（介面見 eng_nf.h）
#include <cuda_runtime.h>
#include <math.h>
#include "eng_nf.h"

// 每個執行緒讀 float4（grid-stride），block 內 OR 起來，有才寫旗標
__global__ void __launch_bounds__(1024) k_nf_scan(const float4 *__restrict__ x, size_t n4, const float *__restrict__ tail, int ntail,
                                                  int32_t *flag) {
    int b = 0;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n4; i += (size_t)gridDim.x * blockDim.x) {
        const float4 v = x[i];
        b |= !isfinite(v.x) | !isfinite(v.y) | !isfinite(v.z) | !isfinite(v.w);
    }
    if (blockIdx.x == 0 && (int)threadIdx.x < ntail) b |= !isfinite(tail[threadIdx.x]);
    if (__syncthreads_or(b) && threadIdx.x == 0) *flag = 1;
}

extern "C" int eng_nf_scan(eng_stream s, const float *x, size_t n, int32_t *flag) {
    if (!n) return 0;
    const size_t n4 = n / 4;
    size_t nb = (n4 + 1023) / 1024;
    if (nb > 48 * 8) nb = 48 * 8; // GB10：48 個 SM
    if (!nb) nb = 1;
    k_nf_scan<<<(unsigned)nb, 1024, 0, (cudaStream_t)s>>>((const float4 *)x, n4, x + n4 * 4, (int)(n % 4), flag);
    return (int)cudaGetLastError();
}
