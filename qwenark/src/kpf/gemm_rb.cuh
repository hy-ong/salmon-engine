// qwenark kpf：F16 GEMM 的「B 在暫存器」版本（GGUF 現場解碼，不經 shared）。gemm_f16.cu 實體化。
//
// CTA tile：BM（128 / 64）× 128，8 個 warp 全部排在 N 方向，warp tile BM × 16（MT = BM/16 個 m16、2 個 n8）。
// 每步 64 個 k。k 在步內重新排列（GEMM 對 k 的順序無關，A、B 用同一個排列）：
//   lane (g, t) 在第 j 個 k16 用實體 k = 16t + 4j … 16t + 4j + 3（mma 的邏輯 k 2t、2t+1、2t+8、2t+9）。
//   於是每個執行緒每步只需要自己那兩列（n = g、g + 8）的 16 個連續值：兩次 dech8（gemm_dec.cuh），直接放進 B 片段，
//   每個權重每 CTA 只解碼一次、B 不寫 shared、沒有 B 的同步。
// A（FP16 activation）NS 級 cp.async 進 shared（每列 128 位元組，16 位元組格 XOR 列號交錯），片段用 ld.shared.v2 讀（無 bank 衝突）。
// 解碼與 mma 交錯：第 j 個 k16 的 mma 送出後，解碼下一步的第 j 份（4 份 = 2 列 × 2 組 8 值）。下下步的權重先 prefetch 進 L1。
#pragma once
#include "gemm.cuh"

namespace kgemm {

#ifndef KG_RB_NS
#define KG_RB_NS 4
#endif
template <int BM> struct RbCfg {
    static constexpr int NS = KG_RB_NS, KBY = 128;
    static constexpr size_t SMEM = (size_t)NS * BM * KBY;
};

template <int TY, int BM> __global__ void __launch_bounds__(NT, 1) gemm_rb_k(const P p0) {
    // split-K（gridDim.y 份）：第 blockIdx.y 份算 K 的第 blockIdx.y 段（p0.nk 步，段首是 QB 的倍數），寫到 y + blockIdx.y·sstr
    P p = p0;
    if (gridDim.y > 1) {
        const size_t k0 = (size_t)blockIdx.y * p.nk * 64;
        p.A += k0 * 2;
        p.W += k0 / kq::TT<TY>::QB * kq::TT<TY>::BB;
        p.y += blockIdx.y * p.sstr;
    }
    using namespace kmma;
    constexpr int NS = RbCfg<BM>::NS, KBY = 128, MT = BM / 16;
    constexpr int QB = kq::TT<TY>::QB, BB = kq::TT<TY>::BB;
    extern __shared__ __align__(128) uint8_t sm[];

    const int GMr = p.gm, pid = blockIdx.x, grp = pid / (GMr * p.ntl), fm = grp * GMr, gsz = min(p.mt - fm, GMr);
    const int mtile = fm + (pid % (GMr * p.ntl)) % gsz, ntile = (pid % (GMr * p.ntl)) / gsz;
    const int m0 = mtile * BM, n0 = ntile * BN;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;

    auto loadA = [&](int st, int i) {
        uint8_t *as = sm + st * BM * KBY;
#pragma unroll
        for (int idx = tid; idx < BM * 8; idx += NT) {
            const int r = idx >> 3, c = idx & 7, tt = m0 + r;
            const uint8_t *src = p.A + (size_t)min(tt, p.T - 1) * p.lda + i * KBY + c * 16;
            cp16(as + r * KBY + ((c ^ (r & 7)) << 4), src, tt < p.T ? 16 : 0);
        }
    };
    // 本執行緒的兩列（n = n0 + 16·warp + g + 8·ni）
    const int nr0 = n0 + warp * 16 + g;
    const bool ok0 = nr0 < p.N, ok1 = nr0 + 8 < p.N;
    const uint8_t *w0 = p.W + (size_t)min(nr0, p.N - 1) * p.ldw, *w1 = p.W + (size_t)min(nr0 + 8, p.N - 1) * p.ldw;
    // 第 s 步、第 part 份（ni = part >> 1，8 值組 = part & 1）
    auto dec = [&](int s, int part) -> uint4 {
        const int ni = part >> 1, k = s * 64 + 16 * t + 8 * (part & 1);
        if (!(ni ? ok1 : ok0)) return make_uint4(0, 0, 0, 0);
        return dech8<TY>((ni ? w1 : w0) + (k / QB) * BB, (k % QB) / 8);
    };
    auto pref = [&](int s) { // 第 s 步這個執行緒要讀的區塊先進 L1
        if (s >= p.nk) return;
        const int k = s * 64 + 16 * t;
        const uint8_t *a = w0 + (k / QB) * BB, *b = w1 + (k / QB) * BB;
        asm volatile("prefetch.global.L1 [%0];" ::"l"(a));
        asm volatile("prefetch.global.L1 [%0];" ::"l"(b));
        if (BB > 64) {
            asm volatile("prefetch.global.L1 [%0];" ::"l"(a + BB - 1));
            asm volatile("prefetch.global.L1 [%0];" ::"l"(b + BB - 1));
        }
    };

    float acc[MT][2][4];
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int b = 0; b < 2; b++)
#pragma unroll
            for (int c = 0; c < 4; c++) acc[a][b][c] = 0;

    const int nk = p.nk;
#pragma unroll
    for (int s = 0; s < NS - 1; s++) {
        if (s < nk) loadA(s, s);
        cp_commit();
    }
    uint4 bc[4], bn[4];
    pref(1);
#pragma unroll
    for (int q = 0; q < 4; q++) bc[q] = dec(0, q);

    for (int i = 0; i < nk; i++) {
        cp_wait<NS - 2>();
        __syncthreads();
        const int nx = i + NS - 1;
        if (nx < nk) loadA(nx % NS, nx);
        cp_commit();
#ifndef KG_EXP_NODEC
        pref(i + 2);
#endif
        const uint8_t *as = sm + (i % NS) * BM * KBY;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            uint32_t bf[2][2];
#pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                const uint4 &v = bc[2 * ni + (j >> 1)];
                bf[ni][0] = (j & 1) ? v.z : v.x;
                bf[ni][1] = (j & 1) ? v.w : v.y;
            }
#pragma unroll
            for (int mi = 0; mi < MT; mi++) {
                const int r = mi * 16 + g, c = 2 * t + (j >> 1), off = 8 * (j & 1);
                const uint2 lo = *(const uint2 *)(as + r * KBY + ((c ^ (r & 7)) << 4) + off);
                const uint2 hi = *(const uint2 *)(as + (r + 8) * KBY + ((c ^ ((r + 8) & 7)) << 4) + off);
                const uint32_t af[4] = {lo.x, hi.x, lo.y, hi.y};
                mma_f16(acc[mi][0], af, bf[0]);
                mma_f16(acc[mi][1], af, bf[1]);
            }
#ifdef KG_EXP_NODEC
            bn[j] = make_uint4(i, j, 0, 0);
#else
            if (i + 1 < nk) bn[j] = dec(i + 1, j);
#endif
        }
#pragma unroll
        for (int q = 0; q < 4; q++) bc[q] = bn[q];
    }

    // 收尾
    const bool v2 = !(p.ldy & 1) && !((uintptr_t)p.y & 7) && (p.mode != KPF_GM_SILU || (!(p.ldg & 1) && !((uintptr_t)p.g & 7)));
#pragma unroll
    for (int mi = 0; mi < MT; mi++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const int tt = m0 + mi * 16 + g + 8 * h;
            if (tt >= p.T) continue;
            float *yr = p.y + (size_t)tt * p.ldy;
            const float *gr = p.g + (size_t)tt * p.ldg;
            const float rs = p.mode == KPF_GM_ROWS ? p.g[tt] : 1.f;
#pragma unroll
            for (int ni = 0; ni < 2; ni++) {
                const int n = n0 + warp * 16 + ni * 8 + 2 * t;
                if (n >= p.N) continue;
                float v[2] = {acc[mi][ni][2 * h] * p.osc * rs, acc[mi][ni][2 * h + 1] * p.osc * rs};
                const bool two = n + 1 < p.N;
                if (two && v2) {
                    float2 *yp = (float2 *)(yr + n);
                    if (p.mode == KPF_GM_ACC) { const float2 o = *yp; v[0] += o.x, v[1] += o.y; }
                    else if (p.mode == KPF_GM_SILU) { const float2 o = *(const float2 *)(gr + n); v[0] *= silu(o.x), v[1] *= silu(o.y); }
                    *yp = make_float2(v[0], v[1]);
                } else
                    for (int e = 0; e < (two ? 2 : 1); e++) {
                        if (p.mode == KPF_GM_ACC) v[e] += yr[n + e];
                        else if (p.mode == KPF_GM_SILU) v[e] *= silu(gr[n + e]);
                        yr[n + e] = v[e];
                    }
            }
        }
}

template <int TY, int BM> int launch_rb(cudaStream_t s, const P &p) {
    constexpr size_t sb = RbCfg<BM>::SMEM;
    static bool attr = false;
    if (!attr) {
        cudaError_t e = cudaFuncSetAttribute(gemm_rb_k<TY, BM>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sb);
        if (e) return e;
        attr = true;
    }
    gemm_rb_k<TY, BM><<<dim3(p.mt * p.ntl, p.ks), NT, sb, s>>>(p);
    return cudaGetLastError();
}

} // namespace kgemm
