// MoE：expert 權重串流的頻寬（與 GEMM 同樣的 block 劃分：每個 block 讀一個 expert 的 2 × 64 列 gate / up，每列 980 位元組）
//   mode 0：每段（一個 256 值超區塊）用 4 位元組 cp.async 搬到 shared
//   mode 1：同上，但先把整塊預取到 L2
//   mode 2：16 位元組 ld.global（整塊連續讀）
//   mode 3：16 位元組 cp.async，整塊 3 段管線
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include <vector>
#include <algorithm>

__device__ __forceinline__ uint32_t sa(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
template <int MODE> __global__ void __launch_bounds__(256, 1) k_bw(const uint8_t *W0, const uint8_t *W1, int nexp, uint32_t *sink) {
    __shared__ __align__(16) uint32_t buf[3][128 * 32];
    const int e = blockIdx.y % nexp, nb = blockIdx.x * 64, tid = threadIdx.x;
    constexpr int RB = 980, BB = 98;
    uint32_t acc = 0;
    const size_t o = ((size_t)e * 640 + nb) * RB;
    if (MODE == 1)
        for (int a = tid * 128; a < 64 * RB; a += 256 * 128) {
            asm volatile("prefetch.global.L2 [%0];" ::"l"(W0 + o + a));
            asm volatile("prefetch.global.L2 [%0];" ::"l"(W1 + o + a));
        }
    if (MODE <= 1) {
        for (int st = 0; st < 10; st++) {
            const int adj = (st * BB) & 3, wd = (BB + 2) / 4;
            for (int idx = tid; idx < 128 * wd; idx += 256) {
                const int r = idx / wd, w = idx % wd;
                const uint8_t *src = ((r >> 6) ? W1 : W0) + o + (size_t)(r & 63) * RB + st * BB - adj + 4 * w;
                asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(sa(&buf[st % 3][r * 32 + w])), "l"(src));
            }
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            acc ^= buf[(st + 2) % 3][tid];
        }
    } else if (MODE == 2) {
        const uint4 *p0 = (const uint4 *)(W0 + o), *p1 = (const uint4 *)(W1 + o);
        for (int i = tid; i < 64 * RB / 16; i += 256) {
            const uint4 a = p0[i], b = p1[i];
            acc ^= a.x ^ b.y;
        }
    } else {
        const uint8_t *p0 = W0 + o, *p1 = W1 + o;
        constexpr int CH = 64 * RB / 16; // 3920 個 16 位元組
        for (int c0 = 0, st = 0; c0 < CH; c0 += 1024, st++) {
            for (int i = tid; i < 1024 && c0 + i < CH; i += 256) {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa(&buf[st % 3][4 * (i & 511)])), "l"(p0 + 16 * (c0 + i)));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(sa(&buf[st % 3][2048 + 4 * (i & 511)])), "l"(p1 + 16 * (c0 + i)));
            }
            asm volatile("cp.async.commit_group;");
            asm volatile("cp.async.wait_group 1;" ::: "memory");
            __syncthreads();
            acc ^= buf[(st + 2) % 3][tid];
        }
    }
    if (acc == 0x12345678u) sink[0] = acc;
}

int main() {
    const size_t bytes = (size_t)512 * 640 * 980;
    uint8_t *W0, *W1;
    uint32_t *sink;
    cudaMalloc(&W0, bytes);
    cudaMalloc(&W1, bytes);
    cudaMalloc(&sink, 4);
    cudaMemset(W0, 1, bytes);
    cudaMemset(W1, 2, bytes);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    void (*ks[4])(const uint8_t *, const uint8_t *, int, uint32_t *) = {k_bw<0>, k_bw<1>, k_bw<2>, k_bw<3>};
    for (int m = 0; m < 4; m++) {
        std::vector<float> ts;
        for (int r = 0; r < 7; r++) {
            cudaEventRecord(a);
            ks[m]<<<dim3(10, 512), 256>>>(W0, W1, 512, sink);
            cudaEventRecord(b);
            cudaEventSynchronize(b);
            float ms;
            cudaEventElapsedTime(&ms, a, b);
            ts.push_back(ms);
        }
        std::sort(ts.begin(), ts.end());
        printf("mode %d: %.3f ms  %.1f GB/s\n", m, ts[3], 2.0 * bytes / ts[3] * 1e-6);
    }
    printf("%s\n", cudaGetErrorString(cudaDeviceSynchronize()));
}
