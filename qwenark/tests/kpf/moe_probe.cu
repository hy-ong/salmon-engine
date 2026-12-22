// MoE：block-scaled mma 的 scale 暫存器排列探測（mxf8f6f4 1X ue8m0 m16n8k32、mxf4nvf4 4X ue4m3 m16n8k64）
// 每個 warp 一種設定：某個 lane 的某個 scale byte 設成 2，看哪些輸出改變。A / B 的資料只在第 g 組 K 非零。
#include <cstdio>
#include <cuda_runtime.h>

#if defined(__CUDA_ARCH_SPECIFIC__) || defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
#define BS_OK 1
#else
#define BS_OK 0
#endif
__device__ void mma_f8(float *c, const unsigned *a, const unsigned *b, unsigned sfa, unsigned sfb) {
#if BS_OK
    unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
#endif
}
__device__ void mma_f4(float *c, const unsigned *a, const unsigned *b, unsigned sfa, unsigned sfb) {
#if BS_OK
    unsigned short z = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sfa), "h"(z), "h"(z), "r"(sfb), "h"(z), "h"(z));
#endif
}

// cfg：side（0 = A、1 = B）、L、q、g（資料非零的 K 組；f8：K 32 只有一組，g = 0）
// 輸出 out[cfg][16][8]
template <int F4>
__global__ void k_probe(float *out, int ncfg) {
    const int cfg = blockIdx.x, lane = threadIdx.x;
    if (cfg >= ncfg) return;
    const int G = F4 ? 4 : 1;
    int c = cfg;
    const int g = c % G; c /= G;
    const int q = c % 4; c /= 4;
    const int L = c % 32; c /= 32;
    const int side = c;
    const int t = lane & 3;
    // 資料：k 在第 g 組（每組 16 個 fp4 / 32 個 fp8）的位置設 1，其他 0
    unsigned a[4], b[2];
    if (F4) {
        // a0/a1：k 8t..8t+7、a2/a3：32 + 8t..；e2m1 的 1.0 = 0x2
        for (int r = 0; r < 4; r++) {
            const int k0 = (r >= 2 ? 32 : 0) + 8 * t;
            unsigned v = 0;
            for (int i = 0; i < 8; i++)
                if ((k0 + i) / 16 == g) v |= 2u << (4 * i);
            a[r] = v;
        }
        for (int r = 0; r < 2; r++) {
            const int k0 = (r ? 32 : 0) + 8 * t;
            unsigned v = 0;
            for (int i = 0; i < 8; i++)
                if ((k0 + i) / 16 == g) v |= 2u << (4 * i);
            b[r] = v;
        }
    } else {
        for (int r = 0; r < 4; r++) a[r] = 0x38383838u; // e4m3 1.0
        for (int r = 0; r < 2; r++) b[r] = 0x38383838u;
    }
    const unsigned one = F4 ? 0x38u : 0x7fu, two = F4 ? 0x40u : 0x80u;
    unsigned sfa = one * 0x01010101u, sfb = one * 0x01010101u;
    if (lane == L) {
        unsigned &s = side ? sfb : sfa;
        s = (s & ~(0xffu << (8 * q))) | (two << (8 * q));
    }
    float d[4] = {0, 0, 0, 0};
    if (F4) mma_f4(d, a, b, sfa, sfb);
    else mma_f8(d, a, b, sfa, sfb);
    const int gr = lane >> 2;
    float *o = out + (size_t)cfg * 128;
    o[gr * 8 + 2 * t] = d[0];
    o[gr * 8 + 2 * t + 1] = d[1];
    o[(gr + 8) * 8 + 2 * t] = d[2];
    o[(gr + 8) * 8 + 2 * t + 1] = d[3];
}

template <int F4> void run() {
    const int G = F4 ? 4 : 1, n = 2 * 32 * 4 * G;
    float *d;
    cudaMalloc(&d, (size_t)n * 128 * 4);
    k_probe<F4><<<n, 32>>>(d, n);
    float *h = new float[(size_t)n * 128];
    cudaMemcpy(h, d, (size_t)n * 128 * 4, cudaMemcpyDeviceToHost);
    printf("== %s\n", F4 ? "mxf4nvf4 4X" : "mxf8f6f4 1X");
    const float base = F4 ? 16 : 32;
    for (int cfg = 0; cfg < n; cfg++) {
        int c = cfg;
        const int g = c % G; c /= G;
        const int q = c % 4; c /= 4;
        const int L = c % 32; c /= 32;
        const int side = c;
        char buf[512];
        int len = 0, any = 0;
        for (int r = 0; r < 16; r++)
            for (int col = 0; col < 8; col++) {
                const float v = h[(size_t)cfg * 128 + r * 8 + col];
                if (v != base) {
                    any = 1;
                    if (len < 480) len += snprintf(buf + len, 512 - len, " (%d,%d)=%g", r, col, v);
                }
            }
        if (any) printf("%s lane %2d byte %d group %d:%s\n", side ? "B" : "A", L, q, g, buf);
    }
    cudaFree(d);
    delete[] h;
}
int main() {
    run<0>();
    run<1>();
    printf("err %s\n", cudaGetErrorString(cudaDeviceSynchronize()));
}
