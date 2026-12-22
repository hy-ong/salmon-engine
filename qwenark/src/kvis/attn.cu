// qwenark kvis：非因果全注意力（flash 的寫法，記憶體 O(N)；數值定義見 kvis.h）。
//
// CTA = 一個 head × NW·16 個 query（warp = 16 列），key 依序每 BKV 個一塊、cp.async 雙緩衝（K hi、K lo、V hi、V lo 各 [BKV][72]，
// 列距 144 B：ldmatrix 的 8 列落在不同 bank，不用交錯）。Q 片段直接從 global 讀進暫存器（每個 CTA 只讀一次）。
// S = qh·kh + qh·kl + ql·kh（72 = 4 個 k16 + 1 個 k8），t = S·(72^−½·log2 e)，線上 softmax（每列 max、exp2、每個 thread 的部分和），
// P 的累加器直接當下一個 mma 的 A 片段（拆 hi / lo），O += ph·vh + ph·vl + pl·vh（V 用 ldmatrix.trans）。
// 跨塊的順序固定（塊 0、1、2…），每列的部分和最後在 quad 內依 lane 順序合併 → 結果只跟這張圖有關。
#include "common.cuh"
#include "kvis_int.h"

namespace kv {

// 累加：S 的主項（qh·kh）與交叉項（qh·kl + ql·kh）各一組 mma 累加器（每塊 key 重新歸零）；O 每塊 key 的三項乘積先 mma 進歸零的暫存 t，
// 再 o = fma(o, α, t)（IEEE 就近，順便做了線上 softmax 的重新縮放）。mma 的 FP32 累加會截斷 running sum，三項都直接累加進 o 時
// Np = 1000 的實作誤差是 numpy float32 基準的 0.99×，這樣是 0.41×，時間只多 1.7%。
template <int NW, int BKV>
__global__ void __launch_bounds__(NW * 32, 1) k_attn(const uint16_t *__restrict__ qkvh, const uint16_t *__restrict__ qkvl, int Np,
                                                     uint16_t *__restrict__ oh, uint16_t *__restrict__ ol, float csc, int qt0) {
    constexpr int HD = KVIS_HD, CH = HD / 8, NTH = NW * 32, NJ = BKV / 8, PL = BKV * HD; // CH = 9 格 / 列
    extern __shared__ __align__(128) uint16_t smk[];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tq = lane & 3;
    const int h = blockIdx.y, q0 = (qt0 + blockIdx.x) * NW * 16;
    const size_t plane = (size_t)KVIS_HEADS * Np * HD, hoff = (size_t)h * Np * HD;
    const uint16_t *Qh = qkvh + hoff, *Ql = qkvl + hoff;
    const uint16_t *src[4] = {qkvh + plane + hoff, qkvl + plane + hoff, qkvh + 2 * plane + hoff, qkvl + 2 * plane + hoff}; // K hi、K lo、V hi、V lo

    // Q 片段：列 r0 = q0 + warp·16 + g、r1 = r0 + 8
    const int r0 = q0 + warp * 16 + g, r1 = r0 + 8;
    auto ldq = [&](const uint16_t *b, int r, int c) -> uint32_t { return r < Np ? *(const uint32_t *)(b + (size_t)r * HD + c) : 0u; };
    uint32_t qh[4][4], ql[4][4], qh8[2], ql8[2];
#pragma unroll
    for (int c = 0; c < 4; c++) {
        const int k = c * 16 + 2 * tq;
        qh[c][0] = ldq(Qh, r0, k), qh[c][1] = ldq(Qh, r1, k), qh[c][2] = ldq(Qh, r0, k + 8), qh[c][3] = ldq(Qh, r1, k + 8);
        ql[c][0] = ldq(Ql, r0, k), ql[c][1] = ldq(Ql, r1, k), ql[c][2] = ldq(Ql, r0, k + 8), ql[c][3] = ldq(Ql, r1, k + 8);
    }
    qh8[0] = ldq(Qh, r0, 64 + 2 * tq), qh8[1] = ldq(Qh, r1, 64 + 2 * tq);
    ql8[0] = ldq(Ql, r0, 64 + 2 * tq), ql8[1] = ldq(Ql, r1, 64 + 2 * tq);

    const int nkb = (Np + BKV - 1) / BKV;
    auto issue = [&](int kb, uint16_t *st) {
#pragma unroll 1
        for (int c = tid; c < 4 * BKV * CH; c += NTH) {
            const int p = c / (BKV * CH), rem = c % (BKV * CH), r = rem / CH, ch = rem % CH, key = kb * BKV + r;
            const bool ok = key < Np;
            cp16(st + p * PL + r * HD + ch * 8, src[p] + (ok ? (size_t)key * HD + ch * 8 : 0), ok ? 16 : 0);
        }
    };
    float o[9][4], ox[9][4], m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 9; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) o[i][e] = 0.f;
#pragma unroll
    for (int i = 0; i < 9; i++)
#pragma unroll
        for (int e = 0; e < 4; e++) ox[i][e] = 0.f;
    issue(0, smk);
    cp_commit();
    for (int kb = 0; kb < nkb; kb++) {
        const uint16_t *st = smk + (kb & 1) * 4 * PL;
        if (kb + 1 < nkb) {
            issue(kb + 1, smk + ((kb + 1) & 1) * 4 * PL);
            cp_commit();
            cp_wait<1>();
        } else cp_wait<0>();
        __syncthreads();
        const uint16_t *Kh = st, *Kl = st + PL, *Vh = st + 2 * PL, *Vl = st + 3 * PL;
        // ---- S = Q·Kᵀ
        float s[NJ][4], sx[NJ][4];
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                s[j][e] = 0.f;
                sx[j][e] = 0.f;
            }
#pragma unroll
        for (int j = 0; j < NJ; j += 2) {
            const int kr = j * 8 + (lane & 7) + ((lane >> 4) << 3);
#pragma unroll
            for (int c = 0; c < 4; c++) {
                const int off = kr * HD + (c * 2 + ((lane >> 3) & 1)) * 8;
                uint32_t bh[4], bl[4];
                ldsm_x4(bh[0], bh[1], bh[2], bh[3], Kh + off);
                ldsm_x4(bl[0], bl[1], bl[2], bl[3], Kl + off);
#pragma unroll
                for (int u = 0; u < 2; u++) {
                    mma16(s[j + u], qh[c], bh[2 * u], bh[2 * u + 1]);
                    float *x = sx[j + u];
                    mma16(x, qh[c], bl[2 * u], bl[2 * u + 1]);
                    mma16(x, ql[c], bh[2 * u], bh[2 * u + 1]);
                }
            }
            { // dims 64–71：k8
                const int off = (j * 8 + (lane & 7) + ((lane >> 3) & 1) * 8) * HD + 64;
                uint32_t bh[2], bl[2];
                ldsm_x2(bh[0], bh[1], Kh + off);
                ldsm_x2(bl[0], bl[1], Kl + off);
#pragma unroll
                for (int u = 0; u < 2; u++) {
                    mma8(s[j + u], qh8[0], qh8[1], bh[u]);
                    float *x = sx[j + u];
                    mma8(x, qh8[0], qh8[1], bl[u]);
                    mma8(x, ql8[0], ql8[1], bh[u]);
                }
            }
        }
        // ---- 線上 softmax（列 g：e = 0、1；列 g + 8：e = 2、3）
        const bool tail = (kb + 1) * BKV > Np;
        float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                float v = s[j][e];
                v += sx[j][e];
                v *= csc;
                if (tail && kb * BKV + j * 8 + 2 * tq + (e & 1) >= Np) v = -INFINITY;
                s[j][e] = v;
                mx[e >> 1] = fmaxf(mx[e >> 1], v);
            }
        float al[2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 1));
            mx[i] = fmaxf(mx[i], __shfl_xor_sync(0xffffffffu, mx[i], 2));
            const float mn = fmaxf(m[i], mx[i]);
            al[i] = exp2f(m[i] - mn); // m = −∞（第一塊）時是 0
            m[i] = mn;
            l[i] *= al[i];
        }
#pragma unroll
        for (int dt = 0; dt < 9; dt++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                ox[dt][e] = 0.f; // 這一塊的暫存
            }
#pragma unroll
        for (int j = 0; j < NJ; j++)
#pragma unroll
            for (int e = 0; e < 4; e++) {
                const float p = exp2f(s[j][e] - m[e >> 1]);
                s[j][e] = p;
                l[e >> 1] += p;
            }
        // ---- O += P·V
#pragma unroll
        for (int kc = 0; kc < BKV / 16; kc++) {
            uint32_t ph[4], pl[4];
            split2(s[2 * kc][0], s[2 * kc][1], ph[0], pl[0]);
            split2(s[2 * kc][2], s[2 * kc][3], ph[1], pl[1]);
            split2(s[2 * kc + 1][0], s[2 * kc + 1][1], ph[2], pl[2]);
            split2(s[2 * kc + 1][2], s[2 * kc + 1][3], ph[3], pl[3]);
            const int vr = kc * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
            for (int dt = 0; dt < 8; dt += 2) {
                const int off = vr * HD + (dt + (lane >> 4)) * 8;
                uint32_t bh[4], bl[4];
                ldsm_x4_t(bh[0], bh[1], bh[2], bh[3], Vh + off);
                ldsm_x4_t(bl[0], bl[1], bl[2], bl[3], Vl + off);
#pragma unroll
                for (int u = 0; u < 2; u++) {
                    mma16(ox[dt + u], ph, bh[2 * u], bh[2 * u + 1]);
                    float *x = ox[dt + u];
                    mma16(x, ph, bl[2 * u], bl[2 * u + 1]);
                    mma16(x, pl, bh[2 * u], bh[2 * u + 1]);
                }
            }
            {
                const int off = vr * HD + 64;
                uint32_t bh[2], bl[2];
                ldsm_x2_t(bh[0], bh[1], Vh + off);
                ldsm_x2_t(bl[0], bl[1], Vl + off);
                mma16(ox[8], ph, bh[0], bh[1]);
                float *x = ox[8];
                mma16(x, ph, bl[0], bl[1]);
                mma16(x, pl, bh[0], bh[1]);
            }
        }
#pragma unroll
        for (int dt = 0; dt < 9; dt++)
#pragma unroll
            for (int e = 0; e < 4; e++) o[dt][e] = __fmaf_rn(o[dt][e], al[e >> 1], ox[dt][e]);
        __syncthreads(); // 下一輪的 issue 會覆寫這一塊
    }
    // ---- O / l → hi / lo
#pragma unroll
    for (int i = 0; i < 2; i++) {
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 1);
        l[i] += __shfl_xor_sync(0xffffffffu, l[i], 2);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int r = i ? r1 : r0;
        if (r >= Np) continue;
        const float inv = 1.0f / l[i];
#pragma unroll
        for (int dt = 0; dt < 9; dt++) {
            float a = o[dt][2 * i], b = o[dt][2 * i + 1];
            uint32_t hh, ll;
            split2(a * inv, b * inv, hh, ll);
            const size_t at = (size_t)r * KVIS_D + h * HD + dt * 8 + 2 * tq;
            *(uint32_t *)(oh + at) = hh;
            *(uint32_t *)(ol + at) = ll;
        }
    }
}

template <int NW, int BKV> static int launch(cudaStream_t s, const uint16_t *qh, const uint16_t *ql, int Np, int qt0, int nqt, uint16_t *oh, uint16_t *ol) {
    constexpr int smem = 2 * 4 * BKV * KVIS_HD * 2;
    static bool init = false;
    if (!init) {
        const cudaError_t e = cudaFuncSetAttribute(k_attn<NW, BKV>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if (e != cudaSuccess) return (int)e;
        init = true;
    }
    const float csc = (float)(1.4426950408889634 / 8.48528137423857); // log2(e) / √72
    k_attn<NW, BKV><<<dim3(nqt, KVIS_HEADS), NW * 32, smem, s>>>(qh, ql, Np, oh, ol, csc, qt0);
    return (int)cudaGetLastError();
}

int attention(cudaStream_t s, const uint16_t *qkvh, const uint16_t *qkvl, int Np, uint16_t *oh, uint16_t *ol) {
    return attention_rows(s, qkvh, qkvl, Np, 0, (Np + ATTN_QT - 1) / ATTN_QT, oh, ol);
}
// 剛好填滿整數個 wave 的最少 query 塊數：一塊 KVIS_HEADS 個 CTA、一個 wave = SM 數 × 每個 SM 的 CTA 數（分段送出時少一點就會多一個半空的 wave）
int attention_wave_qt() {
    static int qt = 0;
    if (!qt) {
        int dev = 0, nsm = 0, occ = 0;
        constexpr int smem = 2 * 4 * 64 * KVIS_HD * 2;
        if (cudaGetDevice(&dev) || cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev) ||
            cudaFuncSetAttribute(k_attn<8, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) ||
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k_attn<8, 64>, 8 * 32, smem) || nsm * occ < 1)
            return 1;
        int a = nsm * occ, b = KVIS_HEADS; // lcm(wave, 16) / 16
        while (b) { const int t = a % b; a = b, b = t; }
        qt = nsm * occ / a;
    }
    return qt;
}
int attention_rows(cudaStream_t s, const uint16_t *qkvh, const uint16_t *qkvl, int Np, int qt0, int nqt, uint16_t *oh, uint16_t *ol) {
    if (Np < 1 || !qkvh || !qkvl || !oh || !ol || (((uintptr_t)qkvh | (uintptr_t)qkvl) & 15) || (((uintptr_t)oh | (uintptr_t)ol) & 3)) return KVIS_EARG;
    if (qt0 < 0 || nqt < 1 || (long)(qt0 + nqt - 1) * ATTN_QT >= Np) return KVIS_EARG;
    static_assert(ATTN_QT == 8 * 16, "query 塊 = NW·16");
    return launch<8, 64>(s, qkvh, qkvl, Np, qt0, nqt, oh, ol); // 8 warp：4 warp 時慢 44%（每個 SM 只有 1 個 CTA，暫存器 200 / thread）
}

} // namespace kv
