// kq：Strata 的 routed expert（kq.h 的 kq_sxmoe）。由 kq.cu 在匿名 namespace 裡 include（用它的 launch、PDL、al16 與
// kq_dec.cuh 的 sraw / s_eff / h2f / sp1）。只支援 Qwen4 的形狀：D = 2048、I = 512、topk ≤ 8。
//
// 數值定義：每格（token n 的第 k 個 expert）的結果只跟權重與這格的輸入有關，跟 NB、跟同一批還有哪些格子、跟 kernel 形狀都無關
//   - activation 每 64 個值量化成 KQ_QX_NS（3）片 int8：x ≈ ((q1·254 + q2)·254 + q3)·xs（kq_qact.cuh）。gate_up 讀呼叫端給的 kq_qx；
//     down 的輸入 A 先做 FWHT-128（同 kops 的 fwht128_warp）再量化（k_sx_fq）
//   - 權重是 S_K superblock 裡的整數：code 3–6 2q − (2^b − 1)（scale 另乘 0.5）、7 ±|q|、8 q，都在 int8 範圍。每 64 個值的三個內積
//     S1、S2、S3 是精確的整數（dp4a），G = (S1·254 + S2)·254 + S3（float）
//   - 每列 acc = 0，依 (superblock, 組) 由小到大 acc = fmaf(G, s_eff·FAC·xs, acc)
//   - gate_up：A = silu(g)·u / S_xd；down：部分結果寫 ws，k_sx_comb 依 k 由小到大 fmaf(w_k, ws, ·) 合併
//   相對誤差（Ultra 第 4 層真實權重，對 FP64）約 3.5e-7；兩片時約 3.8e-5
//
// 做法（頻寬瓶頸：每個用到的 expert 的權重只從 DRAM 讀一次；參考 Strata engine 與 inferd 依 expert 分組的 MoE，
// Strata 是 MIT License，Copyright (c) 2026 Niko1221 and the Strata contributors；inferd 是 Apache-2.0。這裡是重寫，沒有照抄程式碼）：
//   - grid = (列塊, 這批用到的第 y 個 expert)：每個 block 掃 ids，找出自己的 expert 與指到它的格子（依格子編號由小到大），不用工作區
//   - 一個 warp 一條管線，一項 = gate_up 的 gate j、up j 兩列 / down 的連續 4 列（在 W 裡相鄰）；權重用 TMA 的 bulk copy
//     （cp.async.bulk + mbarrier）整段搬進 shared memory，shared 端與 global 的 128 B 對齊一致。實測（GB10，只搬不算的骨架）：
//     整段 bulk copy 到頻寬的 84–89%；16 B cp.async 有對齊 79–82%、沒對齊 65–75%
//   - 一個 lane 負責一組 64 個值（gate_up：K = 2048 = 32 組，每個 lane 算 gate、up 兩列；down：K = 512 = 8 組 × 4 列），
//     權重每項只解碼一次，各格共用；每格每組的 (G, scale) 寫進 shared memory，再由一個 lane 依組的順序串 fmaf
//   - 一個 expert 超過 CM 格時每 CM 格一輪，權重重搬（多半從 L2 來）
//   - 一個 expert 有 2 格以上時，每格的 activation（每個 lane 一組 64 值的 SX_NSL 片 + xs）每次從 L2 讀進暫存器：一次 JI 項
//     （權重各解一次）共用同一份，L2 的讀取量是 1/JI（NB 64 時每項每格都讀，activation 的 L2 讀取量是權重的好幾倍）。
//     整輪的 activation 先搬進 shared memory（block 共用）也試過：shared memory 變大、每個 SM 的 block 變少，gate_up 反而慢
//   - 形狀（NW 個 warp × 每個 warp IPW 項、每個 warp 的權重 buffer BUD、每輪 CM 格、JI；GB10 實測選的）：
//     gate_up：NB ≤ 8 用 4 × 4、10240、8、1，NB > 8 用 2 × 8、9216、4、2；down：NB ≤ 5 用 4 × 4、10240、8、1，NB ≥ 6 用 2 × 8、10240、8、2
constexpr int SX_D = 2048, SX_I = 512, SX_TOPK = 8; // 支援的形狀
constexpr int SX_RMAX = KQ_SXMOE_NB_MAX * SX_TOPK;  // 一批最多幾格
constexpr int SX_EMAX = 1024;                        // E 上限（bitmap 32 個字）
constexpr int SX_NSL = KQ_QX_NS;                     // activation 的 int8 片數（kq.h，同 dense）
static_assert(SX_NSL == 2 || SX_NSL == 3, "KQ_QX_NS");

__device__ __forceinline__ bool sx_code_ok(int c) { return c >= 3 && c <= 8; }

struct SxArgs {
    const uint8_t *base;
    const kq_sx_ent *dir;
    const int32_t *ids;
    const float *wts;    // down
    const int8_t *q[3];  // gate_up 的 activation（token t 在 t·D）
    const float *xs;
    float *out;          // gate_up：A [NB][topk][I]；down：out（列距 ldo）
    float *ws;           // down：部分結果 [NB][topk][D]
    int E, topk, nbatch, ldo, sxd;
    unsigned flags;
};

// down 的 activation：每格 FWHT-128 後量化（排列同 kq_qx：第 s 片在 g_sx_q + s·SX_QCAP，格 c 在 c·I；xs 在 g_sx_xs + c·I / 64）。
// static：同時只能在一條 stream 上跑 kq_sxmoe_fwht_down
constexpr int SX_QCAP = SX_RMAX * SX_I;
__device__ __align__(16) int8_t g_sx_q[SX_NSL * SX_QCAP];
__device__ __align__(16) float g_sx_xs[SX_QCAP / 64];
// 一個 warp 一段 128 個值
__global__ void __launch_bounds__(256) k_sx_fq(const float *__restrict__ A, int ncell, unsigned pdl) {
    if (pdl) pdl_wait_go(pdl);
    constexpr int CPR = SX_I / 128;
    const int lane = threadIdx.x & 31, wg = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (wg < ncell * CPR) {
        const size_t o = (size_t)wg * 128 + 4 * lane;
        const float4 v4 = ldx4(A + o);
        float v[4] = {v4.x, v4.y, v4.z, v4.w};
        kops::fwht128_warp(v, lane);
        kq_qx_put4(v, lane, g_sx_q, g_sx_q + SX_QCAP, SX_NSL == 3 ? g_sx_q + 2 * SX_QCAP : nullptr, g_sx_xs, o);
    }
    if (pdl) pdl_trigger();
}

// 找出這個 block 的 expert（這批用到的第 blockIdx.y 個，由小到大）與指到它的格子 list[0…cnt)（由小到大）。沒有時回傳 −1
template <int NTH> __device__ __forceinline__ int sx_route(const SxArgs &a, int *list, int &cnt, uint32_t *bm, int *wsum) {
    constexpr int PER = (SX_RMAX + NTH - 1) / NTH;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int R = a.nbatch * a.topk;
    // 照這批的格數平分給 NTH 個執行緒（以前照上限 PER：格數少時集中在前幾個執行緒，列數上限加大後 NB 32 每次慢 ~2%）
    const int per = (R + NTH - 1) / NTH, i0 = tid * per, i1 = min(i0 + per, R);
    const int nw = (a.E + 31) >> 5;
    for (int w = tid; w < nw; w += NTH) bm[w] = 0;
    __syncthreads();
    int idv[PER];
#pragma unroll
    for (int q = 0; q < PER; q++) {
        if (q >= per) break;
        const int i = i0 + q;
        int e = i < i1 ? a.ids[i] : -1;
        if (e >= a.E) e = -1;
        idv[q] = e;
        if (e >= 0) atomicOr(&bm[e >> 5], 1u << (e & 31));
    }
    __syncthreads();
    if (warp == 0) {
        const uint32_t b = lane < nw ? bm[lane] : 0u;
        const int c = __popc(b);
        int inc = c;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, d);
            if (lane >= d) inc += v;
        }
        const int y = blockIdx.y, exc = inc - c;
        if (lane == 0) wsum[8] = -1;
        __syncwarp();
        if (y >= exc && y < inc) wsum[8] = lane * 32 + __fns(b, 0, y - exc + 1);
    }
    __syncthreads();
    const int e = wsum[8];
    if (e < 0) return -1;
    int c = 0;
#pragma unroll
    for (int q = 0; q < PER; q++) {
        if (q >= per) break;
        c += idv[q] == e;
    }
    int inc = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, inc, d);
        if (lane >= d) inc += v;
    }
    __syncthreads(); // wsum[8] 讀完了
    if (lane == 31) wsum[warp] = inc;
    __syncthreads();
    int pos = inc - c;
    for (int w = 0; w < warp; w++) pos += wsum[w];
    int tot = 0;
    for (int w = 0; w < NTH / 32; w++) tot += wsum[w];
    cnt = tot;
#pragma unroll
    for (int q = 0; q < PER; q++) {
        if (q >= per) break;
        if (idv[q] == e) list[pos++] = i0 + q;
    }
    __syncthreads();
    return e;
}

// |v| < 2^22 的 int → float（精確，不用 I2F）
__device__ __forceinline__ float sx_i2f(int v) { return __int_as_float(v + 0x4B400000) - 12582912.0f; }
// 一組 64 個值的和（以最後一片的單位）：(S1·254 + S2)·254 + S3（兩片：S1·254 + S2）；每片 |和| ≤ 64·128·127 < 2^22
__device__ __forceinline__ float sx_gsum(const int (&S)[SX_NSL]) {
    float f = sx_i2f(S[0]);
#pragma unroll
    for (int s = 1; s < SX_NSL; s++) f = fmaf(f, 254.f, sx_i2f(S[s]));
    return f;
}
// 4 個原始位元組（sraw 的一個字）→ 4 個 int8（精確）：code 3–6：2q − (2^b − 1)；8：原樣；7：±|q|（|q| ≤ 4，sg 的第 i 位元是負號）
template <int C> __device__ __forceinline__ uint32_t sx_s8(uint32_t w, uint32_t sg) {
    if constexpr (C == 8) {
        return w;
    } else if constexpr (C == 7) {
        const uint32_t m = sp1(sg & 15u) * 255u; // 負的位元組 = 0xff
        return (((w & ~m) | 0x80808080u) - (w & m)) ^ 0x80808080u;
    } else {
        constexpr uint32_t K = (128u - ((1u << C) - 1u)) * 0x01010101u; // 2q + 128 − (2^b − 1) ≤ 191：位元組之間不進位
        return ((w << 1) + K) ^ 0x80808080u;
    }
}

// TMA bulk copy 與 mbarrier
__device__ __forceinline__ unsigned sx_sa(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void sx_mb_init(uint64_t *b) { asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;\n" ::"r"(sx_sa(b)) : "memory"); }
__device__ __forceinline__ void sx_mb_expect(uint64_t *b, int bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(sx_sa(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void sx_mb_wait(uint64_t *b, int ph) {
    asm volatile("{\n.reg .pred p;\nSXW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra SXW;\n}\n" ::"r"(sx_sa(b)), "r"(ph) : "memory");
}
__device__ __forceinline__ void sx_bulk(void *dst, const void *src, int bytes, uint64_t *b) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n" ::"r"(sx_sa(dst)), "l"(src), "r"(bytes),
                 "r"(sx_sa(b)) : "memory");
}

// kernel 的形狀：每個 block NW 個 warp、每個 warp IPW 項、每個 warp 的權重 buffer BUD 位元組；每輪最多 CM 格；
// JI：一次 JI 項（權重先各解一次）共用同一份 activation 暫存器，一個 expert 有 2 格以上時每格的 activation 每 JI 項才從 L2 讀一次
template <int NW_, int IPW_, int BUD_, int CM_, int JI_> struct SxShape {
    static constexpr int NW = NW_, IPW = IPW_, BUD = BUD_, CM = CM_, JI = JI_;
};
// 一項的權重：gate_up 2 列（gate j、up j）各一個 slot；down 4 列在 W 裡相鄰，一個 slot。列都是 16 B 的倍數（8·BB、BB 是偶數），
// slab 16 KiB 對齊，所以 bulk copy 的起點、長度都是 16 的倍數。slot 是 128 B 的倍數，資料放在 slot + (src & 127)
template <bool GU, int BB, int BUD> struct SxP {
    static constexpr int K = GU ? SX_D : SX_I, RB = K / 256 * BB, NC = GU ? 2 : 1, CB = GU ? RB : 4 * RB;
    static constexpr int SLOT = (CB + 142 + 127) / 128 * 128, STG = NC * SLOT;
    static constexpr int NS = BUD / STG < 2 ? 2 : BUD / STG > 8 ? 8 : BUD / STG; // stage 數
};
// 每個 warp 的 (G, scale)：[列][格][組]，組數 + 1（gate_up 2 列 × 33，down 4 列 × 9）
__host__ __device__ constexpr int sx_gm(bool gu, int cm) { return (gu ? 2 * 33 : 4 * 9) * cm * 8; }
template <class Sh> constexpr size_t sx_smem(bool gu, int NB) { return (size_t)Sh::NW * (Sh::BUD + Sh::JI * sx_gm(gu, std::min(NB, Sh::CM))); }

template <int C, bool GU, class Sh>
__device__ __forceinline__ void sx_body(const SxArgs &a, const uint8_t *w, const uint8_t *sx, const int *list, int cnt, uint8_t *sm,
                                        uint64_t *bar) {
    constexpr int NW = Sh::NW, IPW = Sh::IPW, BUD = Sh::BUD, CM = Sh::CM;
    using P = SxP<GU, TT<KQ_STRATA + C>::BB, BUD>;
    constexpr int K = P::K, RB = P::RB, BB = TT<KQ_STRATA + C>::BB, SLOT = P::SLOT, NS = P::NS;
    constexpr int NR = GU ? 2 : 1, GS = GU ? 33 : 9; // 這個 lane 算的列數；gm 每 (列, 格) 的長度
    constexpr int JI = Sh::JI, NRI = GU ? 2 : 4;     // 一次 JI 項共用 activation 的暫存器；一項的列數
    static_assert(NS >= JI && NS * P::STG <= BUD && IPW % JI == 0 && (!GU || CM * JI <= 16), "stage");
    constexpr float FAC = (C == 7 || C == 8) ? 1.f : 0.5f;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, cm = min(a.nbatch, CM);
    const int nit = GU ? SX_I : SX_D / 4, it0 = (blockIdx.x * NW + warp) * IPW, nl = min(IPW, nit - it0);
    uint8_t *buf = sm + warp * BUD;
    float2 *gm = (float2 *)(sm + NW * BUD + warp * JI * sx_gm(GU, cm));
    uint64_t *mb = bar + warp * 8;
    if (lane < NS) sx_mb_init(mb + lane);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    __syncwarp();
    // 第 i 項第 r 個 bulk copy 的來源
    auto src = [&](int i, int r) { return w + (size_t)(GU ? r * SX_I + it0 + i : 4 * (it0 + i)) * RB; };
    auto issue = [&](int i, int st) {
        uint64_t *b = mb + st % NS;
        uint8_t *dst = buf + (st % NS) * P::STG;
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); // 這個 stage 上一輪的讀取在 bulk copy 寫入之前
        if (lane == 0) sx_mb_expect(b, P::NC * P::CB);
        __syncwarp();
        if (lane < P::NC) {
            const uint8_t *s = src(i, lane);
            sx_bulk(dst + lane * SLOT + ((uintptr_t)s & 127), s, P::CB, b);
        }
    };
    // 格 cell 的 activation 在 global 的位置（第 s 片、xs）
    auto qsrc = [&](int cell, int s) -> const int8_t * {
        if constexpr (GU) return a.q[s] + (size_t)(cell / a.topk) * K;
        else return g_sx_q + (size_t)s * SX_QCAP + (size_t)cell * K;
    };
    auto xsrc = [&](int cell) -> const float * {
        if constexpr (GU) return a.xs + (size_t)(cell / a.topk) * (K / 64);
        else return g_sx_xs + (size_t)cell * (K / 64);
    };
    const int grp = GU ? lane : (lane & 7), kb = grp >> 2, g64 = grp & 3;
    uint2 av[SX_NSL][8];
    float xs = 0.f;
    auto load_g = [&](int cell) { // 從 global（L2）
#pragma unroll
        for (int s = 0; s < SX_NSL; s++)
#pragma unroll
            for (int o = 0; o < 8; o += 2) {
                const uint4 u = __ldg((const uint4 *)(qsrc(cell, s) + grp * 64 + 8 * o));
                av[s][o] = make_uint2(u.x, u.y), av[s][o + 1] = make_uint2(u.z, u.w);
            }
        xs = __ldg(xsrc(cell) + grp);
    };
    // 每輪最多 CM 格；權重的 stage 編號 gi 跨輪連續（mbarrier 的 phase）
    for (int c0 = 0, gi = 0; c0 < cnt; c0 += CM, gi += max(nl, 0)) {
        const int cc = min(CM, cnt - c0);
        for (int q = 0; q < NS - JI && q < nl; q++) issue(q, gi + q);
        if (cc == 1) load_g(list[c0]);
        for (int i = 0; i < nl; i += JI) {
#pragma unroll
            for (int j = 0; j < JI; j++)
                if (i + NS - JI + j < nl) issue(i + NS - JI + j, gi + i + NS - JI + j);
            // 這 JI 項的權重（這個 lane 的組）解一次，各格共用
            uint32_t wq[JI][NR][16];
            float e[JI][NR];
#pragma unroll
            for (int j = 0; j < JI; j++) {
                sx_mb_wait(mb + (gi + i + j) % NS, ((gi + i + j) / NS) & 1);
                const uint8_t *sb = buf + ((gi + i + j) % NS) * P::STG;
#pragma unroll
                for (int rr = 0; rr < NR; rr++) {
                    const int r = GU ? rr : lane >> 3;
                    const uint8_t *b = GU ? sb + r * SLOT + ((uintptr_t)src(i + j, r) & 127) + kb * BB
                                          : sb + ((uintptr_t)src(i + j, 0) & 127) + r * RB + kb * BB;
#pragma unroll
                    for (int o = 0; o < 8; o++) {
                        uint32_t xa, xb;
                        sraw<C>(b, 8 * g64 + o, xa, xb);
                        const uint32_t sg = C == 7 ? b[7 + 2 * (8 * g64 + o)] : 0u;
                        wq[j][rr][2 * o] = sx_s8<C>(xa, sg), wq[j][rr][2 * o + 1] = sx_s8<C>(xb, sg >> 4);
                    }
                    e[j][rr] = s_eff(b, 8 * g64) * FAC;
                }
            }
            for (int c = 0; c < cc; c++) {
                if (cc > 1) load_g(list[c0 + c]);
#pragma unroll
                for (int j = 0; j < JI; j++)
#pragma unroll
                    for (int rr = 0; rr < NR; rr++) {
                        int S[SX_NSL];
#pragma unroll
                        for (int s = 0; s < SX_NSL; s++) S[s] = 0;
#pragma unroll
                        for (int o = 0; o < 8; o++)
#pragma unroll
                            for (int s = 0; s < SX_NSL; s++)
                                S[s] = __dp4a((int)wq[j][rr][2 * o + 1], (int)av[s][o].y, __dp4a((int)wq[j][rr][2 * o], (int)av[s][o].x, S[s]));
                        const int row = GU ? rr : lane >> 3;
                        gm[((j * NRI + row) * cc + c) * GS + grp] = make_float2(sx_gsum(S), e[j][rr] * xs);
                    }
            }
            __syncwarp();
            if constexpr (GU) {
                // gate、up 的鏈各一個 lane（各自依組由小到大串 fmaf）：JI = 1 時 lane c / 16 + c；JI = 2 時 lane 16·j + 8·(up) + c
                constexpr int CW = JI == 1 ? 16 : 8;
                const int c = lane & (CW - 1), rr = (lane / CW) & 1, j = JI == 1 ? 0 : lane >> 4;
                float acc = 0.f;
                if (c < cc) {
                    const float2 *g = gm + ((j * NRI + rr) * cc + c) * GS;
                    for (int l = 0; l < 32; l++) acc = fmaf(g[l].x, g[l].y, acc);
                }
                const float up = __shfl_sync(0xffffffffu, acc, (lane & ~(2 * CW - 1)) + CW + c);
                if (rr == 0 && c < cc) {
                    const int jj = it0 + i + j;
                    const float d = sx ? h2f(sx + 2 * jj) : 1.f;
                    a.out[(size_t)list[c0 + c] * SX_I + jj] = acc / (1.0f + expf(-acc)) * up / d;
                }
            } else if (lane < 4 * cc) {
                // lane L：第 L % 4 列、第 L / 4 格
                const int row = lane & 3, c = lane >> 2;
#pragma unroll
                for (int j = 0; j < JI; j++) {
                    const float2 *g = gm + ((j * NRI + row) * cc + c) * GS;
                    float acc = 0.f;
#pragma unroll
                    for (int l = 0; l < 8; l++) acc = fmaf(g[l].x, g[l].y, acc);
                    a.ws[(size_t)list[c0 + c] * SX_D + 4 * (it0 + i + j) + row] = acc;
                }
            }
            __syncwarp();
        }
    }
}

template <bool GU, class Sh> __global__ void __launch_bounds__(32 * Sh::NW) k_sx(const __grid_constant__ SxArgs a) {
    extern __shared__ __align__(128) uint8_t sm[];
    __shared__ int list_s[SX_RMAX];
    __shared__ uint32_t bm[SX_EMAX / 32];
    __shared__ int wsum[9];
    __shared__ __align__(8) uint64_t bar[Sh::NW * 8];
    if (a.flags & KQ_PDL) pdl_wait_go(a.flags);
    int cnt = 0;
    const int e = sx_route<32 * Sh::NW>(a, list_s, cnt, bm, wsum);
    if (e >= 0) {
        const kq_sx_ent *de = a.dir + e;
        const int gc = de->gu_code;
        const uint8_t *slab = a.base + de->body_offset;
        if constexpr (GU) {
            const uint8_t *w = slab + (a.sxd ? 2 * SX_I : 0), *sx = a.sxd ? slab : nullptr;
            switch (gc) {
            case 3: sx_body<3, true, Sh>(a, w, sx, list_s, cnt, sm, bar); break;
            case 4: sx_body<4, true, Sh>(a, w, sx, list_s, cnt, sm, bar); break;
            case 5: sx_body<5, true, Sh>(a, w, sx, list_s, cnt, sm, bar); break;
            case 6: sx_body<6, true, Sh>(a, w, sx, list_s, cnt, sm, bar); break;
            case 7: sx_body<7, true, Sh>(a, w, sx, list_s, cnt, sm, bar); break;
            case 8: sx_body<8, true, Sh>(a, w, sx, list_s, cnt, sm, bar); break;
            default: break;
            }
        } else {
            const uint8_t *w = slab + de->dn_offset;
            switch (sx_code_ok(gc) ? de->dn_code : 0) {
            case 3: sx_body<3, false, Sh>(a, w, nullptr, list_s, cnt, sm, bar); break;
            case 4: sx_body<4, false, Sh>(a, w, nullptr, list_s, cnt, sm, bar); break;
            case 5: sx_body<5, false, Sh>(a, w, nullptr, list_s, cnt, sm, bar); break;
            case 6: sx_body<6, false, Sh>(a, w, nullptr, list_s, cnt, sm, bar); break;
            case 7: sx_body<7, false, Sh>(a, w, nullptr, list_s, cnt, sm, bar); break;
            case 8: sx_body<8, false, Sh>(a, w, nullptr, list_s, cnt, sm, bar); break;
            default: break;
            }
        }
    }
    if (a.flags & KQ_PDL) pdl_trigger();
}

// 合併：out[n][row] (+)= Σ_k w_k·ws[n][k][row]（k 由小到大），跳過 id 不合法或 code 不支援的 expert（它的部分結果沒寫）。
// 先把 topk 筆的 id、權重、部分結果一起讀進來（相依的讀取不串成一長串），加總順序不變
__global__ void __launch_bounds__(256) k_sx_comb(const __grid_constant__ SxArgs a) {
    if (a.flags & KQ_PDL) pdl_wait_go(a.flags);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.nbatch * SX_D) {
        const int n = i / SX_D, row = i - n * SX_D;
        int e[SX_TOPK] = {};
        float w[SX_TOPK] = {}, p[SX_TOPK] = {};
#pragma unroll
        for (int k = 0; k < SX_TOPK; k++)
            if (k < a.topk) {
                e[k] = a.ids[n * a.topk + k];
                w[k] = a.wts[n * a.topk + k];
                p[k] = a.ws[((size_t)n * a.topk + k) * SX_D + row];
            }
        bool ok[SX_TOPK];
#pragma unroll
        for (int k = 0; k < SX_TOPK; k++) ok[k] = k < a.topk && e[k] >= 0 && e[k] < a.E && sx_code_ok(a.dir[e[k]].gu_code) && sx_code_ok(a.dir[e[k]].dn_code);
        float v = 0.f;
#pragma unroll
        for (int k = 0; k < SX_TOPK; k++)
            if (ok[k]) v = fmaf(w[k], p[k], v);
        float *op = a.out + (size_t)n * a.ldo + row;
        *op = (a.flags & KQ_ACC) ? *op + v : v;
    }
    if (a.flags & KQ_PDL) pdl_trigger();
}

bool sxmoe_ok(const kq_sxmoe *m, int NB) {
    return m && m->dir && m->E > 0 && m->E <= SX_EMAX && m->D == SX_D && m->I == SX_I && m->topk > 0 && m->topk <= SX_TOPK && NB >= 1 &&
           NB <= KQ_SXMOE_NB_MAX && al16(m->base);
}
SxArgs sx_args(const kq_sxmoe *m, const int32_t *ids, int NB, unsigned flags) {
    SxArgs a = {};
    a.base = (const uint8_t *)m->base;
    a.dir = m->dir;
    a.ids = ids;
    a.E = m->E, a.topk = m->topk, a.nbatch = NB, a.sxd = m->sxd ? 1 : 0, a.flags = pdl_e(flags, PDLE_MOE);
    return a;
}

// dynamic shared memory 超過 48 KB 要先開；carveout 開到最大
template <bool GU, class Sh> int sx_go(kq_stream s, const SxArgs &a) {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(k_sx<GU, Sh>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sx_smem<Sh>(GU, KQ_SXMOE_NB_MAX));
        cudaFuncSetAttribute(k_sx<GU, Sh>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        done = true;
    }
    constexpr int nit = GU ? SX_I : SX_D / 4;
    static_assert(nit % (Sh::NW * Sh::IPW) == 0, "列塊整除");
    const dim3 grid(nit / (Sh::NW * Sh::IPW), std::min(a.E, a.nbatch * a.topk));
    return launch(k_sx<GU, Sh>, grid, dim3(32 * Sh::NW), sx_smem<Sh>(GU, a.nbatch), s, a.flags & KQ_PDL, a);
}
// 依 NB 選形狀（結果逐位元相同，只影響速度；GB10 實測見檔頭）
template <bool GU> int sx_run(kq_stream s, const SxArgs &a) {
    using Small = SxShape<4, 4, 10240, 8, 1>;
    if constexpr (GU) return a.nbatch <= 8 ? sx_go<GU, Small>(s, a) : sx_go<GU, SxShape<2, 8, 9216, 4, 2>>(s, a);
    else return a.nbatch <= 5 ? sx_go<GU, Small>(s, a) : sx_go<GU, SxShape<2, 8, 10240, 8, 2>>(s, a);
}

// ================================================================ GGUF Q8_0 的 routed expert（kq_sxmoe_q8_gate_up / kq_sxmoe_q8_down）
// 跟上面同一個做法（路由、TMA bulk copy 管線、每個 lane 一組 64 個值、權重每項解一次各格共用、鏈 lane 依序 fmaf），只換權重格式：
//   - 一組 64 個值 = 兩個 Q8_0 區塊（68 B：d0、qs0[32]、d1、qs1[32]），列 16 B 對齊，所以組在 shared 裡 4 B 對齊：
//     讀 17 個字，qs0 = 第 0…8 個字右移 2 B（funnel shift），d0 = 第 0 個字的低半、d1 = 第 8 個字的高半，qs1 = 第 9…16 個字
//   - 每個區塊一筆 (G, d·xs)：G = sx_gsum(32 個值的三片整數和)，鏈 lane 依區塊由小到大 acc = fmaf(G, d·xs, acc)
//   - gate_up 沒有 S_xd：A = silu(g)·u；down 的 A 不做 FWHT，直接量化（k_sxq_q，排列同 k_sx_fq，共用 g_sx_q / g_sx_xs）
// 官方的 k_sx / k_sx_fq / k_sx_comb 一行不改（新的 kernel 名稱）
template <bool GU, int BUD> struct SxQP {
    static constexpr int K = GU ? SX_D : SX_I, RB = K / 32 * 34, NC = GU ? 2 : 1, CB = GU ? RB : 4 * RB;
    static constexpr int SLOT = (CB + 112 + 127) / 128 * 128, STG = NC * SLOT; // 資料在 slot + (src & 127)，src 16 B 對齊（≤ 112）
    static constexpr int NS = BUD / STG < 2 ? 2 : BUD / STG > 8 ? 8 : BUD / STG;
};
// 每個 warp 的 (G, scale)：[列][格][區塊]，區塊數 + 1（gate_up 2 列 × 65，down 4 列 × 17）
__host__ __device__ constexpr int sxq_gm(bool gu, int cm) { return (gu ? 2 * 65 : 4 * 17) * cm * 8; }
template <class Sh> constexpr size_t sxq_smem(bool gu, int NB) { return (size_t)Sh::NW * (Sh::BUD + Sh::JI * sxq_gm(gu, std::min(NB, Sh::CM))); }

// 這個 warp 做第 it0 … it0 + nl − 1 項。EW：在這裡等前一個 kernel（PDL），第一輪的 mbarrier 初始化與頭幾項權重的 bulk copy 排在 wait 之前
template <bool GU, class Sh, bool EW = false>
__device__ __forceinline__ void sxq_body(const SxArgs &a, const uint8_t *w, const int *list, int cnt, uint8_t *sm, uint64_t *bar, int it0, int nl) {
    constexpr int NW = Sh::NW, IPW = Sh::IPW, BUD = Sh::BUD, CM = Sh::CM;
    using P = SxQP<GU, BUD>;
    constexpr int K = P::K, RB = P::RB, SLOT = P::SLOT, NS = P::NS;
    constexpr int NR = GU ? 2 : 1, GS = GU ? 65 : 17;
    constexpr int JI = Sh::JI, NRI = GU ? 2 : 4;
    static_assert(NS >= JI && NS * P::STG <= BUD && IPW % JI == 0 && (!GU || CM * JI <= 16), "stage");
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, cm = min(a.nbatch, CM);
    uint8_t *buf = sm + warp * BUD;
    float2 *gm = (float2 *)(sm + NW * BUD + warp * JI * sxq_gm(GU, cm));
    uint64_t *mb = bar + warp * 8;
    if (lane < NS) sx_mb_init(mb + lane);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    __syncwarp();
    auto src = [&](int i, int r) { return w + (size_t)(GU ? r * SX_I + it0 + i : 4 * (it0 + i)) * RB; };
    auto issue = [&](int i, int st) {
        uint64_t *b = mb + st % NS;
        uint8_t *dst = buf + (st % NS) * P::STG;
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        if (lane == 0) sx_mb_expect(b, P::NC * P::CB);
        __syncwarp();
        if (lane < P::NC) {
            const uint8_t *s = src(i, lane);
            sx_bulk(dst + lane * SLOT + ((uintptr_t)s & 127), s, P::CB, b);
        }
    };
    auto qsrc = [&](int cell, int s) -> const int8_t * {
        if constexpr (GU) return a.q[s] + (size_t)(cell / a.topk) * K;
        else return g_sx_q + (size_t)s * SX_QCAP + (size_t)cell * K;
    };
    auto xsrc = [&](int cell) -> const float * {
        if constexpr (GU) return a.xs + (size_t)(cell / a.topk) * (K / 64);
        else return g_sx_xs + (size_t)cell * (K / 64);
    };
    const int grp = GU ? lane : (lane & 7);
    uint2 av[SX_NSL][8];
    float xs = 0.f;
    auto load_g = [&](int cell) {
#pragma unroll
        for (int s = 0; s < SX_NSL; s++)
#pragma unroll
            for (int o = 0; o < 8; o += 2) {
                const uint4 u = __ldg((const uint4 *)(qsrc(cell, s) + grp * 64 + 8 * o));
                av[s][o] = make_uint2(u.x, u.y), av[s][o + 1] = make_uint2(u.z, u.w);
            }
        xs = __ldg(xsrc(cell) + grp);
    };
    for (int c0 = 0, gi = 0; c0 < cnt; c0 += CM, gi += max(nl, 0)) {
        const int cc = min(CM, cnt - c0);
        for (int q = 0; q < NS - JI && q < nl; q++) issue(q, gi + q);
        if constexpr (EW)
            if (c0 == 0 && (a.flags & KQ_PDL)) pdl_wait_go(a.flags);
        if (cc == 1) load_g(list[c0]);
        for (int i = 0; i < nl; i += JI) {
#pragma unroll
            for (int j = 0; j < JI; j++)
                if (i + NS - JI + j < nl) issue(i + NS - JI + j, gi + i + NS - JI + j);
            uint32_t wq[JI][NR][16];
            float e[JI][NR][2];
#pragma unroll
            for (int j = 0; j < JI; j++) {
                sx_mb_wait(mb + (gi + i + j) % NS, ((gi + i + j) / NS) & 1);
                const uint8_t *sb = buf + ((gi + i + j) % NS) * P::STG;
#pragma unroll
                for (int rr = 0; rr < NR; rr++) {
                    const int r = GU ? rr : lane >> 3;
                    const uint32_t *b = (const uint32_t *)(GU ? sb + r * SLOT + ((uintptr_t)src(i + j, r) & 127) + grp * 68
                                                              : sb + ((uintptr_t)src(i + j, 0) & 127) + r * RB + grp * 68);
                    uint32_t v[17];
#pragma unroll
                    for (int k = 0; k < 17; k++) v[k] = b[k];
#pragma unroll
                    for (int k = 0; k < 8; k++) wq[j][rr][k] = __funnelshift_r(v[k], v[k + 1], 16), wq[j][rr][8 + k] = v[9 + k];
                    e[j][rr][0] = h2f((const uint8_t *)b), e[j][rr][1] = __half2float(__ushort_as_half((unsigned short)(v[8] >> 16)));
                }
            }
            for (int c = 0; c < cc; c++) {
                if (cc > 1) load_g(list[c0 + c]);
#pragma unroll
                for (int j = 0; j < JI; j++)
#pragma unroll
                    for (int rr = 0; rr < NR; rr++) {
                        const int row = GU ? rr : lane >> 3;
#pragma unroll
                        for (int hb = 0; hb < 2; hb++) { // 這組的第 hb 個區塊：權重字 8·hb…、activation av[·][4·hb…]
                            int S[SX_NSL];
#pragma unroll
                            for (int s = 0; s < SX_NSL; s++) S[s] = 0;
#pragma unroll
                            for (int o = 0; o < 4; o++)
#pragma unroll
                                for (int s = 0; s < SX_NSL; s++)
                                    S[s] = __dp4a((int)wq[j][rr][8 * hb + 2 * o + 1], (int)av[s][4 * hb + o].y,
                                                  __dp4a((int)wq[j][rr][8 * hb + 2 * o], (int)av[s][4 * hb + o].x, S[s]));
                            gm[((j * NRI + row) * cc + c) * GS + 2 * grp + hb] = make_float2(sx_gsum(S), e[j][rr][hb] * xs);
                        }
                    }
            }
            __syncwarp();
            if constexpr (GU) {
                constexpr int CW = JI == 1 ? 16 : 8;
                const int c = lane & (CW - 1), rr = (lane / CW) & 1, j = JI == 1 ? 0 : lane >> 4;
                float acc = 0.f;
                if (c < cc) {
                    const float2 *g = gm + ((j * NRI + rr) * cc + c) * GS;
                    for (int l = 0; l < 64; l++) acc = fmaf(g[l].x, g[l].y, acc);
                }
                const float up = __shfl_sync(0xffffffffu, acc, (lane & ~(2 * CW - 1)) + CW + c);
                if (rr == 0 && c < cc) a.out[(size_t)list[c0 + c] * SX_I + it0 + i + j] = acc / (1.0f + expf(-acc)) * up;
            } else if (lane < 4 * cc) {
                const int row = lane & 3, c = lane >> 2;
#pragma unroll
                for (int j = 0; j < JI; j++) {
                    const float2 *g = gm + ((j * NRI + row) * cc + c) * GS;
                    float acc = 0.f;
#pragma unroll
                    for (int l = 0; l < 16; l++) acc = fmaf(g[l].x, g[l].y, acc);
                    a.ws[(size_t)list[c0 + c] * SX_D + 4 * (it0 + i + j) + row] = acc;
                }
            }
            __syncwarp();
        }
    }
}

template <bool GU, class Sh> __global__ void __launch_bounds__(32 * Sh::NW) k_sxq(const __grid_constant__ SxArgs a) {
    extern __shared__ __align__(128) uint8_t sm[];
    __shared__ int list_s[SX_RMAX];
    __shared__ uint32_t bm[SX_EMAX / 32];
    __shared__ int wsum[9];
    __shared__ __align__(8) uint64_t bar[Sh::NW * 8];
    if (a.flags & KQ_PDL) pdl_wait_go(a.flags);
    int cnt = 0;
    const int e = sx_route<32 * Sh::NW>(a, list_s, cnt, bm, wsum);
    if (e >= 0) {
        const kq_sx_ent *de = a.dir + e;
        if (de->gu_code == KQ_SX_Q8_0 && (GU || de->dn_code == KQ_SX_Q8_0)) {
            const uint8_t *slab = a.base + de->body_offset;
            const int nit = GU ? SX_I : SX_D / 4, it0 = (blockIdx.x * Sh::NW + (threadIdx.x >> 5)) * Sh::IPW;
            sxq_body<GU, Sh>(a, GU ? slab : slab + de->dn_offset, list_s, cnt, sm, bar, it0, min(Sh::IPW, nit - it0));
        }
    }
    if (a.flags & KQ_PDL) pdl_trigger();
}
// down 的 activation：A 直接量化（不做 FWHT），排列同 k_sx_fq。
// 放行（提早或尾端）都在 wait 之後，前面加 release fence：k_sxq_dc 在自己的 wait 之前讀 ids（見那裡）
__global__ void __launch_bounds__(256) k_sxq_q(const float *__restrict__ A, int ncell, unsigned pdl) {
    if (pdl) {
        pdl_wait();
        __threadfence();
        if (pdl & KQ_PDL_E) pdl_trigger();
    }
    constexpr int CPR = SX_I / 128;
    const int lane = threadIdx.x & 31, wg = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (wg < ncell * CPR) {
        const size_t o = (size_t)wg * 128 + 4 * lane;
        const float4 v4 = ldx4(A + o);
        const float v[4] = {v4.x, v4.y, v4.z, v4.w};
        kq_qx_put4(v, lane, g_sx_q, g_sx_q + SX_QCAP, SX_NSL == 3 ? g_sx_q + 2 * SX_QCAP : nullptr, g_sx_xs, o);
    }
    if (pdl) pdl_trigger();
}
// 合併 token n 的第 row 列：同 k_sx_comb，有效的格子 = id 合法且 gate_up / down 的 code 都是 KQ_SX_Q8_0，k 由小到大 fmaf。
// CG：部分結果是同一個 kernel 的其他 block 寫的，從 L2 讀（不讀 L1 的舊值）
template <bool CG> __device__ __forceinline__ void sxq_comb_row(const SxArgs &a, int n, int row) {
    int e[SX_TOPK] = {};
    float w[SX_TOPK] = {}, p[SX_TOPK] = {};
#pragma unroll
    for (int k = 0; k < SX_TOPK; k++)
        if (k < a.topk) {
            e[k] = a.ids[n * a.topk + k];
            w[k] = a.wts[n * a.topk + k];
            const float *pp = a.ws + ((size_t)n * a.topk + k) * SX_D + row;
            p[k] = CG ? __ldcg(pp) : *pp;
        }
    bool ok[SX_TOPK];
#pragma unroll
    for (int k = 0; k < SX_TOPK; k++)
        ok[k] = k < a.topk && e[k] >= 0 && e[k] < a.E && a.dir[e[k]].gu_code == KQ_SX_Q8_0 && a.dir[e[k]].dn_code == KQ_SX_Q8_0;
    float v = 0.f;
#pragma unroll
    for (int k = 0; k < SX_TOPK; k++)
        if (ok[k]) v = fmaf(w[k], p[k], v);
    float *op = a.out + (size_t)n * a.ldo + row;
    *op = (a.flags & KQ_ACC) ? *op + v : v;
}
__global__ void __launch_bounds__(256) k_sxq_comb(const __grid_constant__ SxArgs a) {
    if (a.flags & KQ_PDL) pdl_wait_go(a.flags);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.nbatch * SX_D) {
        const int n = i / SX_D;
        sxq_comb_row<false>(a, n, i - n * SX_D);
    }
    if (a.flags & KQ_PDL) pdl_trigger();
}
// down + 合併一個 kernel（預設關，SALMON_DOWN_MERGE=1 開）：grid (GX, 這批用到的第 y 個 expert)。
//   - 512 項（一項 4 列）平均分給 GX 個 block 的 warp（每個 warp 連續的一段，長度差最多 1 個 JI）；各 expert 用同一個分法
//   - 每個 block（沒有 expert 的也算）做完就把第 x 段的計數加 1，最後到的那個合併第 x 段的列（sxq_comb_row，式子與 k 的順序同
//     k_sxq_comb，讀的部分結果也相同 → 逐位元相同），計數歸 0
//   - PDL：路由、mbarrier 初始化、頭幾項權重的 bulk copy 排在 wait 之前。路由讀 ids，不是權重：前一個 kernel 一定是 k_sxq_q，它放行時
//     已經過了自己的 wait（router、gate_up 與更早的都做完、寫的值看得到），而且放行之前有 release fence，所以 ids 這時已經是最終值。
//     g_sx_q / g_sx_xs、wts、out 都在 wait 之後才碰
//   - GX：NB ≤ 5 用 12。每個 block 約 46 KB shared，GB10 每個 SM 放 2 個，48 個 SM 常駐 96 個 = 12 × 8 個 expert（NB 1 剛好一波，
//     原本 32 × 8 = 256 是 2.67 波）；NB ≥ 6 沿用 32（block 數遠多於常駐數，尾波的影響小）
__device__ unsigned g_sxq_cnt[32];
template <class Sh, int GX> __global__ void __launch_bounds__(32 * Sh::NW) k_sxq_dc(const __grid_constant__ SxArgs a) {
    extern __shared__ __align__(128) uint8_t sm[];
    __shared__ int list_s[SX_RMAX];
    __shared__ uint32_t bm[SX_EMAX / 32];
    __shared__ int wsum[9];
    __shared__ __align__(8) uint64_t bar[Sh::NW * 8];
    constexpr int NTH = 32 * Sh::NW, NU = SX_D / 4 / Sh::JI, NWT = GX * Sh::NW; // NU 個單位（JI 項）分給 NWT 個 warp
    static_assert(GX <= 32 && NU >= NWT, "GX");
    const int bx = blockIdx.x, tid = threadIdx.x, wi = bx * Sh::NW + (tid >> 5);
    int cnt = 0;
    const int e = sx_route<NTH>(a, list_s, cnt, bm, wsum);
    const kq_sx_ent *de = e >= 0 ? a.dir + e : nullptr;
    if (de && de->gu_code == KQ_SX_Q8_0 && de->dn_code == KQ_SX_Q8_0) {
        const int it0 = wi * NU / NWT * Sh::JI, it1 = (wi + 1) * NU / NWT * Sh::JI;
        sxq_body<false, Sh, true>(a, a.base + de->body_offset + de->dn_offset, list_s, cnt, sm, bar, it0, it1 - it0);
    } else if (a.flags & KQ_PDL) pdl_wait_go(a.flags);
    __threadfence(); // 部分結果先於計數
    __syncthreads();
    if (tid == 0) wsum[0] = atomicAdd(&g_sxq_cnt[bx], 1u) == gridDim.y - 1;
    __syncthreads();
    if (wsum[0]) {
        __threadfence();
        const int r0 = bx * Sh::NW * NU / NWT * Sh::JI * 4, nr = (bx + 1) * Sh::NW * NU / NWT * Sh::JI * 4 - r0;
        for (int i = tid; i < nr * a.nbatch; i += NTH) sxq_comb_row<true>(a, i / nr, r0 + i % nr);
        if (tid == 0) g_sxq_cnt[bx] = 0;
    }
    if (a.flags & KQ_PDL) pdl_trigger();
}
template <bool GU, class Sh> int sxq_go(kq_stream s, const SxArgs &a) {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(k_sxq<GU, Sh>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sxq_smem<Sh>(GU, KQ_SXMOE_NB_MAX));
        cudaFuncSetAttribute(k_sxq<GU, Sh>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        done = true;
    }
    constexpr int nit = GU ? SX_I : SX_D / 4;
    static_assert(nit % (Sh::NW * Sh::IPW) == 0, "列塊整除");
    const dim3 grid(nit / (Sh::NW * Sh::IPW), std::min(a.E, a.nbatch * a.topk));
    return launch(k_sxq<GU, Sh>, grid, dim3(32 * Sh::NW), sxq_smem<Sh>(GU, a.nbatch), s, a.flags & KQ_PDL, a);
}
// 依 NB 選形狀（結果逐位元相同，只影響速度）
template <bool GU> int sxq_run(kq_stream s, const SxArgs &a) {
    using Small = SxShape<4, 4, 10240, 8, 1>;
    if constexpr (GU) return a.nbatch <= 8 ? sxq_go<GU, Small>(s, a) : sxq_go<GU, SxShape<2, 8, 9216, 4, 2>>(s, a);
    else return a.nbatch <= 5 ? sxq_go<GU, Small>(s, a) : sxq_go<GU, SxShape<2, 8, 10240, 8, 2>>(s, a);
}
bool sxq_merge() {
    static const bool v = getenv("SALMON_DOWN_MERGE") && atoi(getenv("SALMON_DOWN_MERGE"));
    return v;
}
template <class Sh, int GX> int sxq_dc_go(kq_stream s, const SxArgs &a) {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(k_sxq_dc<Sh, GX>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sxq_smem<Sh>(false, KQ_SXMOE_NB_MAX));
        cudaFuncSetAttribute(k_sxq_dc<Sh, GX>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        done = true;
    }
    return launch(k_sxq_dc<Sh, GX>, dim3(GX, std::min(a.E, a.nbatch * a.topk)), dim3(32 * Sh::NW), sxq_smem<Sh>(false, a.nbatch), s, a.flags & KQ_PDL, a);
}
int sxq_dc_run(kq_stream s, const SxArgs &a) { // 形狀同 sxq_run<false>
    return a.nbatch <= 5 ? sxq_dc_go<SxShape<4, 4, 10240, 8, 1>, 12>(s, a) : sxq_dc_go<SxShape<2, 8, 10240, 8, 2>, 32>(s, a);
}
