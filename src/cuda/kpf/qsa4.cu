// kpf：Qwen4 QSA attention 的 prefill（分頁 KV，kops_kv；格式見 KvFmt）。呼叫前先 kops_attn_prep（K / V、raw k、區塊 key 寫進 cache；q、iq）。
//   1. k_score：indexer 分數，與 kops_qsa_select 的分數逐位元相同（同樣的加總順序：每個 head 8 段各 16 維 fmaf、
//               樹狀相加、relu、依 head 加）。64 個 token × 64 個區塊一個 block，區塊 key 讀一次給 64 個 token 用
//   2. k_topk ：前 512 個區塊（kops 的 radix select），與 kops 逐位元相同
//   3. k_attn ：8 個 token × 一個 kv head 的 8 個 q head（64 列）一個 block。讀這 8 個 token 要看的區塊的聯集（依位置，
//               每次 8 個區塊 = 32 個 key），K / V 轉 FP16、Q FP16（× 1/16）、遮罩、online softmax、P 拆 hi + lo 都同 kops_attn；
//               差別是一個 block 依序走完整個聯集（不分段、不用合併）。輸出乘 sigmoid(gate) 後做 FWHT-128（o_proj 是 S8_K），
//               直接量化成 o_proj 的 activation（kpf_q4_qa 的版面，不寫 FP32）。
// 一個 token 的結果只跟它那一組（這段的第 8g … 8g + 7 個 token）有關：在 8 的倍數切開的 prefill 與一次做完逐位元相同。
#include "kpf_q4.h"
#include "kpf_ms.h"
#include <algorithm>
#include <type_traits>
#include "../kops/select.cuh"
#include "../kops/kv.cuh"

namespace kq4a {
using namespace kops;

constexpr int QH = KOPS_QH, KVH = KOPS_KVH, HD = KOPS_HDIM, IH = KOPS_IH, ID = KOPS_ID, CR = KOPS_CR, SEL = KOPS_SEL;
constexpr int GQA = QH / KVH, DMAX = KOPS_DENSE_MAX;
static_assert(GQA == 8 && HD == 256 && IH == 4 && ID == 128 && CR == 4, "QSA 的形狀");

__host__ __device__ __forceinline__ bool sparse(int pos) { return pos + 1 > DMAX; }

// ---------------------------------------------------------------- 1. 分數
constexpr int SC_T = 64, SC_B = 64, SC_KS = ID + 4; // 64 個 token × 64 個區塊；k 的列距 132 個 float（LDS.128 不衝突）
constexpr int SC_SMEM = (SC_T * ID + SC_B * SC_KS) * 4;

// grid (⌈nvmax / 64⌉, ⌈nr / 64⌉) × 256：這段的第 ta … ta + nr − 1 個 token（位置 p0 + t），分數寫到 score 的第 t − ta 列。
// warp w 管 8 個 token（8w …），lane 管 2 個區塊（lane、lane + 32）
// 本體：一塊 = 第 tb … tb + nt − 1 個 token（nt ≤ 64）× 第 n0 … n0 + 63 個區塊；第 tb + t 個 token 的分數寫到 so 的第 t 列
__device__ __forceinline__ void score_body(int p0, int tb, int nt, int n0, const float *iq, const kops_kv &kv, float *so, int smax) {
    extern __shared__ __align__(16) float sm[];
    float *qs = sm, *ks = sm + SC_T * ID;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int nvl = (p0 + tb + nt) / CR; // 這塊最後一個 token 的區塊數
    if (n0 >= nvl) return;
    for (int i = tid; i < SC_B * (ID / 8); i += 256) {
        const int b = i / (ID / 8), c = i % (ID / 8), n = n0 + b;
        float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        if (n < nvl) {
            const uint4 u = *(const uint4 *)(kv_kblk(kv, n) + c * 8);
            const uint32_t x[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
            for (int j = 0; j < 4; j++) {
                const float2 v = __half22float2(*(const __half2 *)&x[j]);
                f[2 * j] = v.x;
                f[2 * j + 1] = v.y;
            }
        }
        *(float4 *)(ks + b * SC_KS + c * 8) = make_float4(f[0], f[1], f[2], f[3]);
        *(float4 *)(ks + b * SC_KS + c * 8 + 4) = make_float4(f[4], f[5], f[6], f[7]);
    }
    float s[8][2];
#pragma unroll
    for (int a = 0; a < 8; a++) s[a][0] = s[a][1] = 0.0f;
#pragma unroll 1
    for (int h = 0; h < IH; h++) {
        __syncthreads(); // 上一個 head 的 q 用完了
        for (int i = tid; i < SC_T * (ID / 4); i += 256) {
            const int t = i / (ID / 4), c = i % (ID / 4);
            const float4 v = t < nt ? *(const float4 *)(iq + (size_t)(tb + t) * IH * ID + h * ID + c * 4) : make_float4(0, 0, 0, 0);
            *(float4 *)(qs + t * ID + c * 4) = v;
        }
        __syncthreads();
        // 每對 (token, 區塊)：8 段 d_g（各 16 維 fmaf），((d0 + d1) + (d2 + d3)) + ((d4 + d5) + (d6 + d7))（= kops 的 xor 1、2、4 加總）
        float t0[8][2], t4[8][2], tx[8][2], sh[8][2];
#pragma unroll
        for (int g = 0; g < 8; g++) {
            float d[8][2];
#pragma unroll
            for (int a = 0; a < 8; a++) d[a][0] = d[a][1] = 0.0f;
#pragma unroll
            for (int jq = 0; jq < 4; jq++) {
                const float4 k0 = *(const float4 *)(ks + lane * SC_KS + g * 16 + jq * 4);
                const float4 k1 = *(const float4 *)(ks + (lane + 32) * SC_KS + g * 16 + jq * 4);
#pragma unroll
                for (int a = 0; a < 8; a++) {
                    const float4 q = *(const float4 *)(qs + (w * 8 + a) * ID + g * 16 + jq * 4);
                    d[a][0] = fmaf(q.x, k0.x, d[a][0]); d[a][0] = fmaf(q.y, k0.y, d[a][0]);
                    d[a][0] = fmaf(q.z, k0.z, d[a][0]); d[a][0] = fmaf(q.w, k0.w, d[a][0]);
                    d[a][1] = fmaf(q.x, k1.x, d[a][1]); d[a][1] = fmaf(q.y, k1.y, d[a][1]);
                    d[a][1] = fmaf(q.z, k1.z, d[a][1]); d[a][1] = fmaf(q.w, k1.w, d[a][1]);
                }
            }
#pragma unroll
            for (int a = 0; a < 8; a++)
#pragma unroll
                for (int i = 0; i < 2; i++) {
                    switch (g) {
                    case 0: t0[a][i] = d[a][i]; break;
                    case 1: t0[a][i] = t0[a][i] + d[a][i]; break;
                    case 2: tx[a][i] = d[a][i]; break;
                    case 3: t0[a][i] = t0[a][i] + (tx[a][i] + d[a][i]); break;
                    case 4: t4[a][i] = d[a][i]; break;
                    case 5: t4[a][i] = t4[a][i] + d[a][i]; break;
                    case 6: tx[a][i] = d[a][i]; break;
                    default: sh[a][i] = t0[a][i] + (t4[a][i] + (tx[a][i] + d[a][i])); break;
                    }
                }
        }
#pragma unroll
        for (int a = 0; a < 8; a++) {
            s[a][0] += fmaxf(sh[a][0], 0.0f);
            s[a][1] += fmaxf(sh[a][1], 0.0f);
        }
    }
    const float sc = rsqrtf((float)ID);
#pragma unroll
    for (int a = 0; a < 8; a++) {
        const int t = w * 8 + a;
        if (t >= nt) break;
        const int nv = (p0 + tb + t + 1) / CR;
        float *o = so + (size_t)t * smax;
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int n = n0 + lane + 32 * i;
            if (n < nv) o[n] = s[a][i] * sc;
        }
    }
}
__global__ void __launch_bounds__(256) k_score(int p0, int ta, int nr, const float *iq, kops_kv kv, float *score, int smax) {
    const int tb = ta + blockIdx.y * SC_T, nt = min(SC_T, ta + nr - tb), n0 = blockIdx.x * SC_B;
    score_body(p0, tb, nt, n0, iq, kv, score + (size_t)(tb - ta) * smax, smax);
}
// 多序列（kpf_ms_qsa）：grid = 這一輪各塊的 block 數合計；這一輪第 k 塊的分數寫到 score 的第 64k … 列（列距 sd）
__device__ __forceinline__ kops_kv ms_kv(const kpf_mseq *s, int ai) {
    kops_kv kv = s->kv;
    kv.lofs += ai * KOPS_KV_LBYTES;
    return kv;
}
__global__ void __launch_bounds__(256) k_score_ms(const kpf_mseq *sq, const kpf_mstile *ts, int nt, int ai, const float *iq, float *score, int sd) {
    const int b = blockIdx.x + ts[0].cum;
    int lo = 0, hi = nt - 1; // 最後一個 cum ≤ b 的塊
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (ts[mid].cum <= b) lo = mid;
        else hi = mid - 1;
    }
    const kpf_mstile t = ts[lo];
    const kpf_mseq *s = sq + t.seq;
    score_body(s->p0, t.ta, t.nr, (b - t.cum) * SC_B, iq + (size_t)s->r0 * IH * ID, ms_kv(s, ai), score + (size_t)lo * SC_T * sd, sd);
}

// ---------------------------------------------------------------- 2. 前 512 個（同 kops 的 k_qsa_topk）：一個 token 一個 block
constexpr int TK_T = 1024;
__device__ __forceinline__ uint32_t skey(float f) { // 分數 ≥ 0：位元當 uint 比大小（−0 當 0）
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? 0u : u;
}
__device__ __forceinline__ void topk_body(int p0, int t, const float *sc, uint32_t *sel) { // 第 t 個 token：分數 sc → sel [SEL]
    __shared__ sel_smem S;
    const int tid = threadIdx.x, nv = (p0 + t + 1) / CR;
    if (nv <= SEL) {
        for (int i = tid; i < nv; i += TK_T) sel[i] = i;
        return;
    }
    auto key = [sc](int i) { return skey(sc[i]); };
    int need;
    const uint32_t thr = radix_kth<TK_T>(key, nv, SEL, S, need);
    radix_emit<TK_T>(key, nv, thr, need, S, [sel](uint32_t o, int i) { sel[o] = (uint32_t)i; });
}
__global__ void __launch_bounds__(TK_T) k_topk(int p0, int ta, const float *score, int smax, uint32_t *sel0) {
    const int t = ta + blockIdx.x;
    topk_body(p0, t, score + (size_t)blockIdx.x * smax, sel0 + (size_t)t * SEL);
}
// 多序列：grid = 這一輪的塊數 × 64；sel0 是整段的（第 r 列 = 這段第 r 列）
__global__ void __launch_bounds__(TK_T) k_topk_ms(const kpf_mseq *sq, const kpf_mstile *ts, const float *score, int sd, uint32_t *sel0) {
    const kpf_mstile t = ts[blockIdx.x / SC_T];
    const int i = blockIdx.x % SC_T;
    if (i >= t.nr) return;
    const kpf_mseq *s = sq + t.seq;
    topk_body(s->p0, t.ta + i, score + (size_t)blockIdx.x * sd, sel0 + (size_t)(s->r0 + t.ta + i) * SEL);
}

// ---------------------------------------------------------------- 3. attention 核心
constexpr int AT_T = 256, TK = 32, GT = 8;  // 8 個 warp；一次 32 個 key（8 個區塊）；一組 8 個 token
constexpr int NTAB = 4;                     // protoC A1：tile 表的份數（第 j 個 tile 用第 j % 4 份；第 j + 2 個在第 j 輪寫）
constexpr int UMAX = GT * SEL + 3;          // 稀疏組的聯集上限（各自的 512 個 + 尾端最多 3 個區塊）
constexpr int KVB = TK * HD * 2;            // 一份 K 或 V（FP16）的位元組
constexpr int OFF_POS = 4 * KVB;            // 兩份 K / V 之後：mpos [2][TK]、mmsk [2][TK]
constexpr int OFF_PLAN = OFF_POS + 4 * TK * 4;
// 聯集的點陣圖一次最多 BMW 個字（65536 個區塊 = 262144 個位置）：更長的 context 分幾個視窗依序做（shared 用量與 context 長度無關）
constexpr int BMW = 2048;
__host__ __device__ constexpr size_t al16(size_t n) { return (n + 15) & ~(size_t)15; }
// 聯集的暫存：ulist [uc] u32、umask [uc] u8、點陣圖 [bw] u32、每個字之前的個數 [bw] u16、block_exscan 的 33 個 u32
__host__ __device__ constexpr int at_uc(int nblk) { return nblk < UMAX ? nblk : UMAX; }
__host__ __device__ constexpr int at_bw(int nblk) { return (nblk + 31) / 32 < BMW ? (nblk + 31) / 32 : BMW; }
__host__ __device__ constexpr size_t at_smem(int nblk) {
    const int uc = at_uc(nblk), bw = at_bw(nblk);
    return OFF_PLAN + al16((size_t)uc * 4) + al16((size_t)uc) + al16((size_t)bw * 4) + al16((size_t)bw * 2) + 33 * 4;
}
// kOPT（GGUF prefill）的版面：聯集的 ulist、umask 之後，A2 的交換區 [warp][lane][8] FP32（FQ 時開頭先放 rope 的 cos / sin）與
// 點陣圖、每字個數、exscan 暫存共用一塊（後者只在聯集時用），再來是 tile 表 kptr [NTAB][2][TK] u64、kvm [NTAB] u32、tmk [NTAB][GT] u32，
// DC 時最後是 8 個 mbarrier。長 context（點陣圖 2048 字）時最多 101248 位元組（每 block 上限 101376）
constexpr size_t TAB_BYTES = (size_t)NTAB * 2 * TK * 8 + NTAB * 4 + NTAB * GT * 4;
constexpr size_t XS_BYTES = (size_t)(AT_T / 32) * 32 * 8 * 4;
constexpr size_t MB_BYTES = 8 * 8;
__host__ __device__ constexpr size_t at_offb(int nblk) { return OFF_PLAN + al16((size_t)at_uc(nblk) * 4) + al16((size_t)at_uc(nblk)); }
__host__ __device__ constexpr size_t at_xsz(int nblk) {
    return al16(al16((size_t)at_bw(nblk) * 4) + al16((size_t)at_bw(nblk) * 2) + 33 * 4 > XS_BYTES
                    ? al16((size_t)at_bw(nblk) * 4) + al16((size_t)at_bw(nblk) * 2) + 33 * 4 : XS_BYTES);
}
__host__ __device__ constexpr size_t at_smem_opt(int nblk, bool dc) { return at_offb(nblk) + at_xsz(nblk) + TAB_BYTES + (dc ? MB_BYTES : 0); }
// shared 用量隨 nblk 單調增加，到 uc = UMAX、bw = BMW 封頂：封頂值不可超過 GB10 每 block 的上限（opt-in 101376 位元組），
// 任何 context 長度、T、pos0 都不會因 shared 不夠而失敗（qsa_run 另外對實際裝置的上限再檢查一次）
constexpr int AT_NBLK_CAP = UMAX > BMW * 32 ? UMAX : BMW * 32;
constexpr size_t AT_SMEM_LIMIT = 101376;
static_assert(at_smem(AT_NBLK_CAP) <= AT_SMEM_LIMIT && at_smem_opt(AT_NBLK_CAP, true) <= AT_SMEM_LIMIT, "k_attn 的 shared 封頂超過每 block 上限");

__device__ __forceinline__ uint32_t smem_u32(const void *p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(uint32_t a, uint32_t *r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void ldsm4t(uint32_t a, uint32_t *r) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void mma16816(float *c, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *(const uint32_t *)&h;
}
// 一列 256 個 half（32 段 16 位元組），段號與列號低 3 位元 XOR（同 kops）
__device__ __forceinline__ int swz(int row, int c) { return row * HD + ((c ^ (row & 7)) << 3); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void *src, bool valid) { // valid = false：不讀、寫 0
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void mb_init(uint64_t *b, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void mb_arrive(uint64_t *b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(b)) : "memory"); }
__device__ __forceinline__ void mb_cp_arrive(uint64_t *b) { // 這個執行緒之前的 cp.async 都完成時 arrive（不加預期數）
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(b)) : "memory");
}
__device__ __forceinline__ void mb_wait(uint64_t *b, uint32_t ph) {
    asm volatile("{\n.reg .pred p;\nAWT_%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra AWT_%=;\n}\n" ::"r"(smem_u32(b)), "r"(ph) : "memory");
}

// ---- KV 的格式（cache 版面由 C 決定，kv.cuh 的 helper）：k_attn 每個 tile 是 32 個 key × (K, V) × 256 維 FP16，
//      切成 16 位元組的段（一份 K 或 V 一個 key 有 SEGS 段），cp.async 直接放進 shared（swz 排列）。
//      段 i：isv = i / (TK·SEGS)、key = (i / SEGS) % TK、c = i % SEGS；src 是段 c 在 cache 裡的位址
struct KvF16 {
    static constexpr int SEGS = HD * 2 / 16;
    __device__ __forceinline__ static const void *src(const kops_kv &kv, int isv, int pos, int kvh, int c) {
        return (isv ? kv_v16(kv, pos, kvh) : kv_k16(kv, pos, kvh)) + c * 8;
    }
};
using KvFmt = KvF16; // cache 的格式換了只要換這裡（要解量化的格式另外寫 tile 的載入）
// GGUF（o_proj 是原始基底的 Q8_0）：同一個 KV 格式，輸出不做 FWHT（k_attn 的新實例；官方的 k_attn<KvF16> 不變）
struct KvF16NR : KvF16 {};
template <class KF> constexpr bool kNR = false;
template <> constexpr bool kNR<KvF16NR> = true;
// GGUF prefill 用的版本（kpf_q8_qsa / kpf_q8_qsa_fq）：同 KvF16NR，運算與順序都不變（與 k_attn<KvF16NR> 逐位元相同），只改排程：
//   tile 表：提前兩個 tile 算好 32 個 key 的 K / V 來源位址、可讀遮罩、每個 token 的 32 位元有效遮罩（8 個 warp 分工：warp z 做 token z
//   的 ballot、warp 0 / 1 寫 K / V 位址、warp 2 寫可讀遮罩），載入每段只要一次 LDS 廣播、遮罩每個值只要移位；al 全是 1 時跳過 acc 的
//   重新縮放（× 1 是恆等）。
//   S 分半：同一個 m-tile 的兩個 warp（dh 0 / 1）不再各算一次一樣的 S：warp dh 只算第 dh 半（16 個 key）的 S，經 shared 交換另一半。
//   block 依大到小派（每個 kv head 內組號反過來；token 多的組 tile 多）。兩個 kv head 交錯派的版本在長 context 慢 1–5%
//   （同時在跑的 block 要的 KV 多一倍、L2 裝不下），已改掉。FQ 的 rope 讀 kops_rope_tab 的表（與現算的值相同）。
//   DC（FQ 且 qg 是 FP16，正式的 GGUF 路徑）：q 在開頭用 cp.async 搬進 shared（跟聯集重疊）；每個 tile 不用 __syncthreads，改 mbarrier：
//   fullK / fullV（cp.async 完成，各 128 個執行緒）、emptyK / emptyV（用完）。warp 0–3 搬 K、warp 4–7 搬 V，兩組可以錯開
//   （一組 softmax 時另一組做 mma）；gate 當作第 ntile 個 tile（K 那份放 token 0–3、V 那份放 4–7），收尾從 shared 讀。
//   DC 的主迴圈還把同一個 warp 下一個 tile 的 QK 跟這個 tile 的 softmax 放在同一個 basic block 交錯（K_{j+2} 在 softmax_j 之後搬、
//   V_{j+2} 在 PV_j 之後搬）。pf10k/attn exp-at（GB10，k_attn 冷 L2 µs，ρ 0.95，T 512 / 2048 / 4096 / 8192）：
//   b8aff40 169.8 / 1221 / 3898 / 10530 → 125.3 / 1000 / 3117 / 8576（實驗版 v127）
struct KvF16NRT : KvF16NR {};
template <> constexpr bool kNR<KvF16NRT> = true;
template <class KF> constexpr bool kOPT = false;
template <> constexpr bool kOPT<KvF16NRT> = true;


// grid (⌈n / 8⌉, KVH) × 256。第 g 組 = 這段的第 8g … 8g + 7 個 token（位置 p0 + t）；列 r = 8z + h（token z、q head kvh·8 + h）。
// warp w：m-tile w >> 1（token 2(w >> 1)、2(w >> 1) + 1 的 8 個 head），輸出維度 (w & 1)·128 … + 127
// FQ：q 的 RMSNorm（× q_norm）+ RoPE 在這裡做（讀 qg 的 q 半；kops_attn_prep_nq 不寫 q）：算式與順序同 kops 的 attn_prep_body
// （block_sum 的兩層 xor 加總、x·r·w、rope 的兩個 FFMA），逐位元相同。q 不是 NULL 時另把 FP32 的結果寫到 q（驗證用）。
// GH：qg 是 FP16（GEMM 的 KPF_GM_F16；轉 FP32 後算式不變 = 吃 FP32(qg16) 逐位元相同）
// rt（FQ）：rope 的 cos / sin 表（kops_rope_tab，第 t 列 = 位置 p0 + t）
// 本體：第 bx 組、kv head kvh（k_attn 與多序列的 k_attn_ms 共用；指標都指到這個序列的第 0 列）
template <class KF, bool FQ, bool GH>
__device__ __forceinline__ void attn_body(int bx, int kvh, int p0, int n, const float *q, const void *qg, const kops_kv &kv, const uint32_t *sel0,
                                          int8_t *__restrict__ y1, int8_t *__restrict__ y2, float2 *__restrict__ ysc, const kops_w &qn,
                                          const float2 *__restrict__ rt) {
    extern __shared__ __align__(16) uint8_t smem[];
    int *mpos = (int *)(smem + OFF_POS);
    uint32_t *mmsk = (uint32_t *)(mpos + 2 * TK);
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    constexpr bool OPT = kOPT<KF>, DC = OPT && FQ && GH;
    static_assert(!FQ || OPT, "FQ 只配 kOPT");
    const int t0 = bx * GT, nz = min(GT, n - t0), pf = p0 + t0, Lmax = pf + nz, nblk = (Lmax + CR - 1) / CR;
    const int uc = at_uc(nblk), nw = (nblk + 31) / 32, bw = at_bw(nblk);
    uint32_t *ulist = (uint32_t *)(smem + OFF_PLAN);
    uint8_t *um = (uint8_t *)ulist + al16((size_t)uc * 4);
    uint32_t *bm = (uint32_t *)(um + al16((size_t)uc));
    uint16_t *wpre = (uint16_t *)((uint8_t *)bm + al16((size_t)bw * 4));
    uint32_t *wsum = (uint32_t *)((uint8_t *)wpre + al16((size_t)bw * 2));
    const uint32_t *sel = sel0 + (size_t)t0 * SEL;
    if constexpr (DC) { // q（FP16）64 列 × 512 位元組 → 第 0 份 K / V（swz 版面），不足 8 個 token 的列寫 0
#pragma unroll
        for (int k = 0; k < 8; k++) {
            const int i = tid + k * AT_T, r = i >> 5, c = i & 31, z = r >> 3, h = r & 7;
            const bool ok = z < nz;
            const __half *src = (const __half *)qg + (size_t)(t0 + (ok ? z : 0)) * 2 * QH * HD + (kvh * GQA + h) * 2 * HD + c * 8;
            cp_async16(smem_u32(smem + (size_t)swz(r, c) * 2), src, ok);
        }
        cp_commit();
    }
    // ---- 聯集：有 dense 的 token → 0 … nblk − 1 全部（ulist 不寫）；全部稀疏 → 各自的 512 個 ∪ 尾端（第 ⌊(pf + 1) / 4⌋ 塊起）
    const bool anyd = !sparse(pf);
    const int zs = anyd ? DMAX - pf : 0; // 第一個稀疏的 token
    int U;
    if (anyd) {
        U = nblk;
        for (int i = tid; i < (U + 3) / 4; i += AT_T) ((uint32_t *)um)[i] = 0;
        __syncthreads();
        // 每個區塊：哪些稀疏的 token 選了它（位元 z）
        if (zs < nz)
            for (int i = zs * SEL + tid; i < nz * SEL; i += AT_T) {
                const uint32_t e = sel[i];
                atomicOr((uint32_t *)um + (e >> 2), (1u << (i / SEL)) << (8 * (e & 3)));
            }
    } else {
        // 點陣圖逐視窗（字 [w0, w0 + bw)，區塊 [32·w0, 32·(w0 + bw))）做：清單依區塊遞增接下去，聯集項目的編號 = 之前視窗的個數 + 視窗內的排名
        for (int i = tid; i < (uc + 3) / 4; i += AT_T) ((uint32_t *)um)[i] = 0;
        uint32_t carry = 0;
        for (int w0 = 0; w0 < nw; w0 += bw) {
            const int wn = nw - w0 < bw ? nw - w0 : bw;
            const uint32_t b0 = (uint32_t)w0 * 32, bn = (uint32_t)wn * 32;
            for (int i = tid; i < wn; i += AT_T) bm[i] = 0;
            __syncthreads();
            const int tb = (pf + 1) / CR > (int)b0 ? (pf + 1) / CR : (int)b0, te = nblk < (int)(b0 + bn) ? nblk : (int)(b0 + bn);
            for (int b = tb + tid; b < te; b += AT_T) atomicOr(&bm[(b - b0) >> 5], 1u << (b & 31));
            for (int i = tid; i < nz * SEL; i += AT_T) {
                const uint32_t b = sel[i] - b0;
                if (b < bn) atomicOr(&bm[b >> 5], 1u << (b & 31));
            }
            __syncthreads();
            for (int base = 0; base < wn; base += AT_T) {
                const int wi = base + tid;
                const uint32_t bits = wi < wn ? bm[wi] : 0u;
                uint32_t tot;
                uint32_t o = carry + block_exscan<AT_T>(__popc(bits), wsum, tot);
                if (wi < wn) wpre[wi] = (uint16_t)o;
                for (uint32_t x = bits; x; x &= x - 1) ulist[o++] = b0 + (uint32_t)(wi * 32 + __ffs(x) - 1);
                carry += tot;
            }
            __syncthreads();
            // 每個聯集項目：哪些 token 選了它（位元 z）
            for (int i = tid; i < nz * SEL; i += AT_T) {
                const uint32_t b = sel[i] - b0;
                if (b >= bn) continue;
                const uint32_t e = wpre[b >> 5] + __popc(bm[b >> 5] & ((1u << (b & 31)) - 1u));
                atomicOr((uint32_t *)um + (e >> 2), (1u << (i / SEL)) << (8 * (e & 3)));
            }
            __syncthreads(); // 下一個視窗要清點陣圖
        }
        U = (int)carry;
    }
    // ---- tile 表（kOPT）：第 j 個 tile 的 32 個 key（lane = key）
    uint8_t *const xsb = smem + at_offb(nblk); // A2 的交換區（與點陣圖暫存共用）
    uint64_t *kptr = (uint64_t *)(smem + at_offb(nblk) + at_xsz(nblk));
    uint64_t *mbar = (uint64_t *)((uint8_t *)kptr + TAB_BYTES); // DC：fullK[2]、fullV[2]、emptyK[2]、emptyV[2]
    if constexpr (DC)
        if (tid == 0) {
            for (int i = 0; i < 4; i++) mb_init(mbar + i, AT_T / 2);
            for (int i = 4; i < 8; i++) mb_init(mbar + i, AT_T); // 每個執行緒都 arrive
        } // 下面聯集的 __syncthreads 之後才用
    uint32_t *kvm = (uint32_t *)(kptr + NTAB * 2 * TK), *tmk = kvm + NTAB;
    auto build_tab = [&](int j) { // 8 個 warp 分工
        const int sl = j & (NTAB - 1), e = 8 * j + (lane >> 2);
        const int pos = e < U ? (int)(anyd ? (uint32_t)e : ulist[e]) * CR + (lane & 3) : -1;
        const bool v = e < U && pos < Lmax;
        const int pl = v ? pos : 0;
        if (w < 2) kptr[(sl * 2 + w) * TK + lane] = (uint64_t)(uintptr_t)KF::src(kv, w, pl, kvh, 0);
        if (w == 2) {
            const uint32_t vm = __ballot_sync(0xffffffffu, v);
            if (lane == 0) kvm[sl] = vm;
        }
        const int mp = v ? pos : -1;
        const uint32_t mk = e < U ? um[e] : 0u;
        const int z = w, pz = pf + z;
        const bool ok = z < nz && mp >= 0 && mp <= pz && (!sparse(pz) || mp >= (pz + 1) / CR * CR || ((mk >> z) & 1u));
        const uint32_t m = __ballot_sync(0xffffffffu, ok);
        if (lane == 0) tmk[sl * GT + z] = m;
    };
    if constexpr (OPT) {
        __syncthreads(); // 聯集的 um（atomicOr）都寫完（有 dense 的組上面沒有同步）
        build_tab(0);
        build_tab(1);
    }
    // ---- Q → FP16（× 1/16）放在第 1 份 K / V 的位置
    __half *qs = (__half *)(smem + 2 * KVB);
    if constexpr (FQ) {
        // [GT][32] 的 (cos, sin)：放 A2 的交換區（聯集已做完，主迴圈之前不用）
        float2 *rc = (float2 *)xsb;
        if (w < nz) rc[w * 32 + lane] = rt[(size_t)(t0 + w) * 32 + lane];
        if constexpr (DC) cp_wait<0>(); // q 到齊
        __syncthreads();
        const int z = w; // warp w：token z 的 8 個 head
#pragma unroll 1
        for (int h = 0; h < 8; h++) {
            const int r = z * 8 + h;
            if (z < nz) {
                const size_t qo = (size_t)(t0 + z) * 2 * QH * HD + (kvh * GQA + h) * 2 * HD;
                float x[8], p[8];
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    if constexpr (DC) {
                        const int d = 32 * k + lane;
                        x[k] = __half2float(((const __half *)smem)[swz(r, d >> 3) + (d & 7)]);
                    } else if constexpr (GH) x[k] = __half2float(((const __half *)qg)[qo + 32 * k + lane]);
                    else x[k] = ((const float *)qg)[qo + 32 * k + lane];
                }
#pragma unroll
                for (int k = 0; k < 8; k++) p[k] = warp_sum(x[k] * x[k]); // block_sum 第一層：warp k 的 32 個（lane = 維度 32k + lane）
                float ts = 0.0f;
#pragma unroll
                for (int k = 0; k < 8; k++) ts = lane == k ? p[k] : ts; // 第二層：lane < 8 放 tmp[lane]，其餘 0
                const float rr = rsqrtf(warp_sum(ts) / HD + KOPS_EPS);
                float v[8];
#pragma unroll
                for (int k = 0; k < 8; k++) v[k] = x[k] * rr * ldw(qn, 32 * k + lane);
                const float2 cs = rc[z * 32 + lane];
                const float a = v[0], b = v[1]; // 第 lane、lane + 32 維（RD = 64：前 32 對）
                v[0] = __fmaf_rn(cs.x, a, -__fmul_rn(cs.y, b)); // a·c − b·s（kops 的 SASS：FFMA(c, a, −(s·b))）
                v[1] = __fmaf_rn(cs.y, a, __fmul_rn(cs.x, b));  // b·c + a·s（FFMA(s, a, c·b)）
                if (q) {
                    float *qd = (float *)q + ((size_t)(t0 + z) * QH + kvh * GQA + h) * HD;
#pragma unroll
                    for (int k = 0; k < 8; k++) qd[32 * k + lane] = v[k];
                }
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const int d = 32 * k + lane;
                    qs[swz(r, d >> 3) + (d & 7)] = __float2half_rn(v[k] * 0.0625f);
                }
            } else {
#pragma unroll
                for (int k = 0; k < 8; k++) {
                    const int d = 32 * k + lane;
                    qs[swz(r, d >> 3) + (d & 7)] = __float2half_rn(0.0f);
                }
            }
        }
    } else
    for (int i = tid; i < 8 * GT * 32; i += AT_T) {
        const int r = i >> 5, c = i & 31, z = r >> 3, h = r & 7;
        uint4 o = make_uint4(0, 0, 0, 0);
        if (z < nz) {
            const float4 *src = (const float4 *)(q + ((size_t)(t0 + z) * QH + kvh * GQA + h) * HD + c * 8);
            const float4 a = src[0], b = src[1];
            o.x = pack_h2(a.x * 0.0625f, a.y * 0.0625f); o.y = pack_h2(a.z * 0.0625f, a.w * 0.0625f);
            o.z = pack_h2(b.x * 0.0625f, b.y * 0.0625f); o.w = pack_h2(b.z * 0.0625f, b.w * 0.0625f);
        }
        *(uint4 *)(qs + swz(r, c)) = o;
    }
    __syncthreads(); // 聯集、遮罩、Q 都好了
    const int ntile = (U + 7) / 8;
    // ---- K / V 一個 tile（第 j 個 → 第 st 份）：cp.async 直接放進 shared（無效的 key 寫 0、位置記 −1）
    auto load_tile = [&](int j, int st) {
        if constexpr (OPT) {
            const int sl = j & (NTAB - 1);
            const uint32_t vm = kvm[sl];
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const int isv = k >> 2, key = w + 8 * (k & 3);
                const char *b = (const char *)(uintptr_t)kptr[(sl * 2 + isv) * TK + key];
                cp_async16(smem_u32(smem + (size_t)(st * 2 + isv) * KVB + (size_t)swz(key, lane) * 2), b + lane * 16, (vm >> key) & 1u);
            }
            cp_commit();
            return;
        }
#pragma unroll
        for (int k = 0; k < 2 * TK * KF::SEGS / AT_T; k++) {
            const int i = tid + k * AT_T, isv = i / (TK * KF::SEGS), key = (i / KF::SEGS) % TK, c = i % KF::SEGS;
            const int e = 8 * j + (key >> 2);
            int pos = e < U ? (int)(anyd ? (uint32_t)e : ulist[e]) * CR + (key & 3) : 0;
            const bool v = e < U && pos < Lmax;
            if (!v) pos = 0; // 不讀（src-size 0），位址只要合法
            cp_async16(smem_u32(smem + (size_t)(st * 2 + isv) * KVB + (size_t)swz(key, c) * 2), KF::src(kv, isv, pos, kvh, c), v);
        }
        cp_commit();
        if (tid < TK) {
            const int e = 8 * j + (tid >> 2);
            const int pos = e < U ? (int)(anyd ? (uint32_t)e : ulist[e]) * CR + (tid & 3) : -1;
            mpos[st * TK + tid] = pos < Lmax ? pos : -1;
            mmsk[st * TK + tid] = e < U ? um[e] : 0u;
        }
    };
    // DC：第 jn 個 tile（jn = ntile：gate）的一半（warp 0–3：K、4–7：V）搬進第 jn & 1 份，完成時 arrive full
    auto load_dc = [&](int jn) {
        const int sn = jn & 1, isv = w >> 2;
        uint8_t *dst = smem + (size_t)(sn * 2 + isv) * KVB;
        if (jn < ntile) {
            const int sl = jn & (NTAB - 1);
            const uint32_t vm = kvm[sl];
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const int key = (w & 3) + 4 * k;
                const char *b = (const char *)(uintptr_t)kptr[(sl * 2 + isv) * TK + key];
                cp_async16(smem_u32(dst + (size_t)swz(key, lane) * 2), b + lane * 16, (vm >> key) & 1u);
            }
        } else {
#pragma unroll
            for (int k = 0; k < 8; k++) {
                const int rl = (w & 3) + 4 * k, r = isv * 32 + rl, z = r >> 3, h = r & 7;
                const bool ok = z < nz;
                const __half *src = (const __half *)qg + (size_t)(t0 + (ok ? z : 0)) * 2 * QH * HD + (kvh * GQA + h) * 2 * HD + HD + lane * 8;
                cp_async16(smem_u32(dst + (size_t)swz(rl, lane) * 2), src, ok);
            }
        }
        mb_cp_arrive(mbar + isv * 2 + sn);
    };
    if constexpr (DC) load_dc(0);
    else if (ntile > 0) load_tile(0, 0);
    const int mt = w >> 1, dh = w & 1, g = lane >> 2, t4 = lane & 3, mi = lane & 7, mat = lane >> 3;
    uint32_t qa[16][4];
#pragma unroll
    for (int ks = 0; ks < 16; ks++) ldsm4(smem_u32(qs + swz(mt * 16 + (mat & 1) * 8 + mi, 2 * ks + (mat >> 1))), qa[ks]);
    __syncthreads(); // Q 讀完了（它佔的第 1 份要放 tile）
    // 這個執行緒的兩列（g、g + 8）= token 2mt、2mt + 1 的 head g
    int lim[2], nv4[2];
    bool zv[2], dn[2];
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        const int z = 2 * mt + hh, pz = pf + z;
        zv[hh] = z < nz;
        lim[hh] = pz;
        nv4[hh] = (pz + 1) / CR * CR;
        dn[hh] = !sparse(pz);
    }
    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
    float m[2] = {-INFINITY, -INFINITY}, ls[2] = {0.0f, 0.0f};
    if constexpr (DC) {
        // 這個 warp 的那一半 S（dh：第 dh·16 … 個 key），不分支（dh 只進位址）
        auto qk_half = [&](int jt, float (&Sh)[2][4]) {
            const __half *Ks = (const __half *)(smem + (size_t)((jt & 1) * 2) * KVB);
#pragma unroll
            for (int i = 0; i < 2; i++) Sh[i][0] = Sh[i][1] = Sh[i][2] = Sh[i][3] = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 16; ks++) {
                uint32_t b[4];
                ldsm4(smem_u32(Ks + swz(dh * 16 + (mat >> 1) * 8 + mi, 2 * ks + (mat & 1))), b);
                mma16816(Sh[0], qa[ks], b[0], b[1]);
                mma16816(Sh[1], qa[ks], b[2], b[3]);
            }
        };
        // 交換：寫自己的一半、同一對 warp 同步、讀對方的一半，組成整個 S（第 jt 個 tile）
        auto exch = [&](int jt, const float (&Sh)[2][4], float (&S)[4][4]) {
            if (jt > 0) asm volatile("bar.sync %0, 64;" ::"r"(5 + mt) : "memory");
            float4 *xo = (float4 *)xsb + (w * 32 + lane) * 2;
            xo[0] = make_float4(Sh[0][0], Sh[0][1], Sh[0][2], Sh[0][3]);
            xo[1] = make_float4(Sh[1][0], Sh[1][1], Sh[1][2], Sh[1][3]);
            asm volatile("bar.sync %0, 64;" ::"r"(1 + mt) : "memory");
            const float4 *xi = (const float4 *)xsb + ((w ^ 1) * 32 + lane) * 2;
            const float4 a0 = xi[0], a1 = xi[1];
            const float O[2][4] = {{a0.x, a0.y, a0.z, a0.w}, {a1.x, a1.y, a1.z, a1.w}};
#pragma unroll
            for (int i = 0; i < 2; i++)
#pragma unroll
                for (int e = 0; e < 4; e++) {
                    S[i][e] = dh ? O[i][e] : Sh[i][e];
                    S[2 + i][e] = dh ? Sh[i][e] : O[i][e];
                }
        };
        auto softmax = [&](int jt, float (&S)[4][4], float (&al)[2]) {
            const uint2 tm2 = *(const uint2 *)(tmk + (jt & (NTAB - 1)) * GT + 2 * mt);
#pragma unroll
            for (int hh = 0; hh < 2; hh++) {
                float mx = -INFINITY;
#pragma unroll
                for (int nt = 0; nt < 4; nt++)
#pragma unroll
                    for (int e2 = 0; e2 < 2; e2++) {
                        const int kk = nt * 8 + 2 * t4 + e2;
                        const bool v = ((hh ? tm2.y : tm2.x) >> kk) & 1u;
                        const float sv = v ? S[nt][hh * 2 + e2] : -INFINITY;
                        S[nt][hh * 2 + e2] = sv;
                        mx = fmaxf(mx, sv);
                    }
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                const float mn = fmaxf(m[hh], mx);
                al[hh] = mn == -INFINITY ? 1.0f : __expf(m[hh] - mn);
                float sum = 0.0f;
#pragma unroll
                for (int nt = 0; nt < 4; nt++)
#pragma unroll
                    for (int e2 = 0; e2 < 2; e2++) {
                        float &p = S[nt][hh * 2 + e2];
                        p = mn == -INFINITY ? 0.0f : __expf(p - mn);
                        sum += p;
                    }
                ls[hh] = ls[hh] * al[hh] + sum;
                m[hh] = mn;
            }
        };
        auto pv = [&](int jt, const float (&S)[4][4]) {
            const __half *Vs = (const __half *)(smem + (size_t)((jt & 1) * 2 + 1) * KVB);
#pragma unroll
            for (int k2 = 0; k2 < 2; k2++) {
                const float x[8] = {S[2 * k2][0], S[2 * k2][1], S[2 * k2][2], S[2 * k2][3],
                                    S[2 * k2 + 1][0], S[2 * k2 + 1][1], S[2 * k2 + 1][2], S[2 * k2 + 1][3]};
                float r[8];
#pragma unroll
                for (int k = 0; k < 8; k++) r[k] = x[k] - __half2float(__float2half_rn(x[k]));
                const uint32_t ah[4] = {pack_h2(x[0], x[1]), pack_h2(x[2], x[3]), pack_h2(x[4], x[5]), pack_h2(x[6], x[7])};
                const uint32_t alo[4] = {pack_h2(r[0], r[1]), pack_h2(r[2], r[3]), pack_h2(r[4], r[5]), pack_h2(r[6], r[7])};
#pragma unroll
                for (int nn = 0; nn < 8; nn++) {
                    uint32_t b[4];
                    ldsm4t(smem_u32(Vs + swz(16 * k2 + (mat & 1) * 8 + mi, dh * 16 + 2 * nn + (mat >> 1))), b);
                    mma16816(acc[2 * nn], ah, b[0], b[1]);
                    mma16816(acc[2 * nn], alo, b[0], b[1]);
                    mma16816(acc[2 * nn + 1], ah, b[2], b[3]);
                    mma16816(acc[2 * nn + 1], alo, b[2], b[3]);
                }
            }
        };
        const bool ga = w < 4; // warp 0–3 搬 K、4–7 搬 V
        load_dc(1);            // 第 1 份（Q 已讀進暫存器）：tile 1 或 gate
        float Sc[4][4];
        {
            float Sh[2][4];
            mb_wait(mbar + 0, 0);
            qk_half(0, Sh);
            if (2 < ntile) build_tab(2);
            mb_arrive(mbar + 4); // K_0 用完
            exch(0, Sh, Sc);
        }
        for (int j = 0; j < ntile; j++) {
            const int st = j & 1;
            const bool hn = j + 1 < ntile;
            if (hn) mb_wait(mbar + ((j + 1) & 1), ((j + 1) >> 1) & 1); // K_{j+1} 到齊
            float Sh[2][4], al[2];
            qk_half(j + 1, Sh); // 沒有下一個時算的是用不到的值
            softmax(j, Sc, al);
            if (j + 3 < ntile) build_tab(j + 3);
            if (hn) mb_arrive(mbar + 4 + ((j + 1) & 1)); // K_{j+1} 用完
            if (ga && j + 2 <= ntile) { // K_{j+2}（或 gate 的前半）→ K_j 那份：QK_j 大家都做完
                mb_wait(mbar + 4 + st, (j >> 1) & 1);
                load_dc(j + 2);
            }
            if (__any_sync(0xffffffffu, al[0] != 1.0f || al[1] != 1.0f))
#pragma unroll
                for (int i = 0; i < 16; i++) { acc[i][0] *= al[0]; acc[i][1] *= al[0]; acc[i][2] *= al[1]; acc[i][3] *= al[1]; }
            mb_wait(mbar + 2 + st, (j >> 1) & 1); // V_j 到齊
            pv(j, Sc);
            mb_arrive(mbar + 6 + st); // V_j 用完
            if (!ga && j + 2 <= ntile) { // V_{j+2}（或 gate 的後半）→ V_j 那份：PV_j 大家都做完
                mb_wait(mbar + 6 + st, (j >> 1) & 1);
                load_dc(j + 2);
            }
            if (hn) exch(j + 1, Sh, Sc);
        }
    } else
    for (int j = 0; j < ntile; j++) {
        if (j + 1 < ntile) { // 第 j + 1 個放進另一份（它的上一個 tile 大家都用完了：上一輪結尾的同步）
            load_tile(j + 1, (j + 1) & 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads(); // 第 j 份到齊
        const int st = j & 1;
        const __half *Ks = (const __half *)(smem + (size_t)(st * 2) * KVB), *Vs = (const __half *)(smem + (size_t)(st * 2 + 1) * KVB);
        float S[4][4];
#pragma unroll
        for (int i = 0; i < 4; i++) S[i][0] = S[i][1] = S[i][2] = S[i][3] = 0.0f;
        if constexpr (OPT) {
            auto half = [&](auto NHc) {
                constexpr int nh = decltype(NHc)::value;
#pragma unroll
                for (int ks = 0; ks < 16; ks++) {
                    uint32_t b[4];
                    ldsm4(smem_u32(Ks + swz(nh * 16 + (mat >> 1) * 8 + mi, 2 * ks + (mat & 1))), b);
                    mma16816(S[2 * nh], qa[ks], b[0], b[1]);
                    mma16816(S[2 * nh + 1], qa[ks], b[2], b[3]);
                }
                float4 *xo = (float4 *)xsb + (w * 32 + lane) * 2;
                xo[0] = make_float4(S[2 * nh][0], S[2 * nh][1], S[2 * nh][2], S[2 * nh][3]);
                xo[1] = make_float4(S[2 * nh + 1][0], S[2 * nh + 1][1], S[2 * nh + 1][2], S[2 * nh + 1][3]);
                asm volatile("bar.sync %0, 64;" ::"r"(1 + mt) : "memory");
                const float4 *xi = (const float4 *)xsb + ((w ^ 1) * 32 + lane) * 2;
                const float4 a0 = xi[0], a1 = xi[1];
                constexpr int oh = 1 - nh;
                S[2 * oh][0] = a0.x; S[2 * oh][1] = a0.y; S[2 * oh][2] = a0.z; S[2 * oh][3] = a0.w;
                S[2 * oh + 1][0] = a1.x; S[2 * oh + 1][1] = a1.y; S[2 * oh + 1][2] = a1.z; S[2 * oh + 1][3] = a1.w;
            };
            if (dh == 0) half(std::integral_constant<int, 0>());
            else half(std::integral_constant<int, 1>());
        } else
#pragma unroll
        for (int ks = 0; ks < 16; ks++)
#pragma unroll
            for (int nh = 0; nh < 2; nh++) {
                uint32_t b[4];
                ldsm4(smem_u32(Ks + swz(nh * 16 + (mat >> 1) * 8 + mi, 2 * ks + (mat & 1))), b);
                mma16816(S[2 * nh], qa[ks], b[0], b[1]);
                mma16816(S[2 * nh + 1], qa[ks], b[2], b[3]);
            }
        // 遮罩 + online softmax（每列 4 個 lane：shfl_xor 1、2）
        float al[2];
        uint2 tm2 = make_uint2(0, 0);
        if constexpr (OPT) tm2 = *(const uint2 *)(tmk + (j & (NTAB - 1)) * GT + 2 * mt);
#pragma unroll
        for (int hh = 0; hh < 2; hh++) {
            float mx = -INFINITY;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e2 = 0; e2 < 2; e2++) {
                    const int kk = nt * 8 + 2 * t4 + e2;
                    bool v;
                    if constexpr (OPT) v = ((hh ? tm2.y : tm2.x) >> kk) & 1u;
                    else {
                        const int pos = mpos[st * TK + kk];
                        v = zv[hh] && pos >= 0 && pos <= lim[hh] && (dn[hh] || pos >= nv4[hh] || ((mmsk[st * TK + kk] >> (2 * mt + hh)) & 1u));
                    }
                    const float sv = v ? S[nt][hh * 2 + e2] : -INFINITY;
                    S[nt][hh * 2 + e2] = sv;
                    mx = fmaxf(mx, sv);
                }
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
            const float mn = fmaxf(m[hh], mx);
            al[hh] = mn == -INFINITY ? 1.0f : __expf(m[hh] - mn);
            float sum = 0.0f;
#pragma unroll
            for (int nt = 0; nt < 4; nt++)
#pragma unroll
                for (int e2 = 0; e2 < 2; e2++) {
                    float &p = S[nt][hh * 2 + e2];
                    p = mn == -INFINITY ? 0.0f : __expf(p - mn);
                    sum += p;
                }
            ls[hh] = ls[hh] * al[hh] + sum;
            m[hh] = mn;
        }
        if (!OPT || __any_sync(0xffffffffu, al[0] != 1.0f || al[1] != 1.0f))
#pragma unroll
            for (int i = 0; i < 16; i++) { acc[i][0] *= al[0]; acc[i][1] *= al[0]; acc[i][2] *= al[1]; acc[i][3] *= al[1]; }
        // P·V：每 16 個 key 一個 k 步（P 拆 hi + lo）
#pragma unroll
        for (int k2 = 0; k2 < 2; k2++) {
            const float x[8] = {S[2 * k2][0], S[2 * k2][1], S[2 * k2][2], S[2 * k2][3],
                                S[2 * k2 + 1][0], S[2 * k2 + 1][1], S[2 * k2 + 1][2], S[2 * k2 + 1][3]};
            float r[8];
#pragma unroll
            for (int k = 0; k < 8; k++) r[k] = x[k] - __half2float(__float2half_rn(x[k]));
            const uint32_t ah[4] = {pack_h2(x[0], x[1]), pack_h2(x[2], x[3]), pack_h2(x[4], x[5]), pack_h2(x[6], x[7])};
            const uint32_t alo[4] = {pack_h2(r[0], r[1]), pack_h2(r[2], r[3]), pack_h2(r[4], r[5]), pack_h2(r[6], r[7])};
#pragma unroll
            for (int nn = 0; nn < 8; nn++) {
                uint32_t b[4];
                ldsm4t(smem_u32(Vs + swz(16 * k2 + (mat & 1) * 8 + mi, dh * 16 + 2 * nn + (mat >> 1))), b);
                mma16816(acc[2 * nn], ah, b[0], b[1]);
                mma16816(acc[2 * nn], alo, b[0], b[1]);
                mma16816(acc[2 * nn + 1], ah, b[2], b[3]);
                mma16816(acc[2 * nn + 1], alo, b[2], b[3]);
            }
        }
        if constexpr (OPT)
            if (j + 2 < ntile) build_tab(j + 2);
        __syncthreads(); // 第 st 份用完了（下一輪要放第 j + 2 個）
    }
    if constexpr (DC) { // gate（第 ntile 個）到齊
        mb_wait(mbar + (ntile & 1), (ntile >> 1) & 1);
        mb_wait(mbar + 2 + (ntile & 1), (ntile >> 1) & 1);
    }
    // ---- 輸出：o / l · sigmoid(gate)，再 FWHT-128（這個 warp 的 128 維剛好一塊；維度 d = 8nt + 2t4 + e2：
    //      跨度 1 = e2、2 / 4 = t4 的位元（shuffle）、8 … 64 = nt，順序與運算同 kops 的 fwht128_warp）
#pragma unroll
    for (int hh = 0; hh < 2; hh++) {
        ls[hh] += __shfl_xor_sync(0xffffffffu, ls[hh], 1);
        ls[hh] += __shfl_xor_sync(0xffffffffu, ls[hh], 2);
        const int z = 2 * mt + hh, t = t0 + (zv[hh] ? z : 0), qh = kvh * GQA + g;
        const size_t go = (size_t)t * 2 * QH * HD + qh * 2 * HD + HD + dh * 128;
        float v[16][2];
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            float2 gv = make_float2(0.0f, 0.0f);
            if (zv[hh]) {
                if constexpr (DC) {
                    const __half *gb = (const __half *)(smem + (size_t)((ntile & 1) * 2 + (z >> 2)) * KVB);
                    gv = __half22float2(*(const __half2 *)(gb + swz((z & 3) * 8 + g, dh * 16 + nt) + 2 * t4));
                } else if constexpr (GH) gv = __half22float2(*(const __half2 *)((const __half *)qg + go + nt * 8 + 2 * t4));
                else gv = *(const float2 *)((const float *)qg + go + nt * 8 + 2 * t4);
            }
            v[nt][0] = acc[nt][2 * hh] / ls[hh] * sigm(gv.x);
            v[nt][1] = acc[nt][2 * hh + 1] / ls[hh] * sigm(gv.y);
        }
        if constexpr (!kNR<KF>) {
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            const float a = v[nt][0], b = v[nt][1];
            v[nt][0] = __fadd_rn(a, b);
            v[nt][1] = __fsub_rn(a, b);
        }
#pragma unroll
        for (int mask = 1; mask <= 2; mask <<= 1) {
            const bool hi = (t4 & mask) != 0;
#pragma unroll
            for (int nt = 0; nt < 16; nt++)
#pragma unroll
                for (int e2 = 0; e2 < 2; e2++) {
                    const float o = __shfl_xor_sync(0xffffffffu, v[nt][e2], mask);
                    v[nt][e2] = hi ? __fsub_rn(o, v[nt][e2]) : __fadd_rn(v[nt][e2], o);
                }
        }
#pragma unroll
        for (int sp = 1; sp < 16; sp <<= 1)
#pragma unroll
            for (int nt = 0; nt < 16; nt++)
                if (!(nt & sp))
#pragma unroll
                    for (int e2 = 0; e2 < 2; e2++) {
                        const float a = v[nt][e2], b = v[nt + sp][e2];
                        v[nt][e2] = __fadd_rn(a, b);
                        v[nt + sp][e2] = __fsub_rn(a, b);
                    }
        } // !kNR
        if (!zv[hh]) continue;
        if constexpr (!kNR<KF>) {
#pragma unroll
        for (int nt = 0; nt < 16; nt++) {
            v[nt][0] = __fmul_rn(v[nt][0], FWHT_NORM);
            v[nt][1] = __fmul_rn(v[nt][1], FWHT_NORM);
        }
        }
        // 直接量化成 o_proj 的 activation（kpf_q4_qa 的版面；算式同 kq8::qa4，逐位元相同）：每 64 維一組 = nt 0–7、8–15，
        // 同一個 token 的 4 個 lane（t4）合起來。維度 8nt + 2t4 + e2 在 32 個一段裡的存放位置見 q4mm.cuh 檔頭：
        // t4 < 2 → 4·(nt & 3) + 2t4，否則 16 + 4·(nt & 3) + 2t4 − 4（e2 = 0、1 相鄰）
        const int c0 = qh * HD + dh * 128;
        int8_t *r1 = y1 + (size_t)t * QH * HD + c0, *r2 = y2 + (size_t)t * QH * HD + c0;
        const int po = t4 < 2 ? 2 * t4 : 12 + 2 * t4;
        if (!y2) { // 單片（q4mm.cuh 的 qa4_one 的式子）：每 32 維（nt 4 個）一個 scale，q 存在 y1 的同樣位置
#pragma unroll
            for (int gi = 0; gi < 2; gi++) {
                float st[2];
#pragma unroll
                for (int b = 0; b < 2; b++) {
                    const int n0 = 8 * gi + 4 * b;
                    float am = fmaxf(fabsf(v[n0][0]), fabsf(v[n0][1]));
#pragma unroll
                    for (int nt = n0 + 1; nt < n0 + 4; nt++) am = fmaxf(am, fmaxf(fabsf(v[nt][0]), fabsf(v[nt][1])));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                    const float inv = am > 0.f ? 127.f / am : 0.f;
                    st[b] = am / 127.f;
#pragma unroll
                    for (int nt = n0; nt < n0 + 4; nt++) {
                        const int o = (nt >> 2) * 32 + 4 * (nt & 3) + po;
                        *(uint16_t *)(r1 + o) = (uint16_t)(((uint32_t)(int)rintf(v[nt][0] * inv) & 255u) | (((uint32_t)(int)rintf(v[nt][1] * inv) & 255u) << 8));
                    }
                }
                if (t4 == 0) ysc[(size_t)t * (QH * HD / 64) + c0 / 64 + gi] = make_float2(st[0], st[1]);
            }
            continue;
        }
#pragma unroll
        for (int gi = 0; gi < 2; gi++) {
            float am = fmaxf(fabsf(v[8 * gi][0]), fabsf(v[8 * gi][1]));
#pragma unroll
            for (int nt = 8 * gi; nt < 8 * gi + 8; nt++) am = fmaxf(am, fmaxf(fabsf(v[nt][0]), fabsf(v[nt][1])));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
            const float inv = am > 0.f ? 127.f / am : 0.f;
            int sm = 0;
#pragma unroll
            for (int nt = 8 * gi; nt < 8 * gi + 8; nt++) {
                const float u0 = v[nt][0] * inv, u1 = v[nt][1] * inv, a0 = rintf(u0), a1 = rintf(u1);
                const float d0 = rintf((u0 - a0) * 254.f), d1 = rintf((u1 - a1) * 254.f);
                const int o = (nt >> 2) * 32 + 4 * (nt & 3) + po;
                *(uint16_t *)(r1 + o) = (uint16_t)(((uint32_t)(int)a0 & 255u) | (((uint32_t)(int)a1 & 255u) << 8));
                *(uint16_t *)(r2 + o) = (uint16_t)(((uint32_t)(int)d0 & 255u) | (((uint32_t)(int)d1 & 255u) << 8));
                sm += 254 * ((int)a0 + (int)a1) + (int)d0 + (int)d1;
            }
            sm += __shfl_xor_sync(0xffffffffu, sm, 1);
            sm += __shfl_xor_sync(0xffffffffu, sm, 2);
            if (t4 == 0) ysc[(size_t)t * (QH * HD / 64) + c0 / 64 + gi] = make_float2(am / (127.f * 254.f), __int_as_float(sm));
        }
    }
}
template <class KF, bool FQ = false, bool GH = false>
__global__ void __launch_bounds__(AT_T, 1) k_attn(int p0, int n, const float *q, const void *qg, kops_kv kv, const uint32_t *sel0,
                                                  int8_t *__restrict__ y1, int8_t *__restrict__ y2, float2 *__restrict__ ysc, kops_w qn,
                                                  const float2 *__restrict__ rt) {
    int bx = blockIdx.x;
    if constexpr (kOPT<KF>)
        bx = gridDim.x - 1 - blockIdx.x; // 每個 kv head 的組依大到小（head 0 的全部先派：同時在跑的 block 選到的 KV 重疊，長 context 時 L2 重用跟原本一樣）
    attn_body<KF, FQ, GH>(bx, blockIdx.y, p0, n, q, qg, kv, sel0, y1, y2, ysc, qn, rt);
}
// 多序列（kpf_ms_qsa，正式的 GGUF 路徑 DC）：grid (組數, KVH)，第 x 組查表 g；qg、sel、y、rt 是整段的
__global__ void __launch_bounds__(AT_T, 1) k_attn_ms(const kpf_mseq *sq, const kpf_msgrp *gs, int ai, const __half *qg, const uint32_t *sel0,
                                                     int8_t *__restrict__ y1, int8_t *__restrict__ y2, float2 *__restrict__ ysc, kops_w qn,
                                                     const float2 *__restrict__ rt) {
    const kpf_msgrp g = gs[blockIdx.x];
    const kpf_mseq *s = sq + g.seq;
    const size_t r = (size_t)s->r0;
    attn_body<KvF16NRT, true, true>(g.t0 / GT, blockIdx.y, s->p0, s->n, nullptr, qg + r * 2 * QH * HD, ms_kv(s, ai), sel0 + r * SEL, y1 + r * QH * HD,
                                    y2 ? y2 + r * QH * HD : nullptr, ysc + r * (QH * HD / 64), qn, rt + r * 32);
}

// 分數一輪幾個 token：暫存 [R][smax] 約 64 MB 以內，64 的倍數
static int score_rows(int tmax, int smax) {
    long r = (64L << 20) / (4L * smax) / SC_T * SC_T;
    if (r < SC_T) r = SC_T;
    const long tm = ((long)tmax + SC_T - 1) / SC_T * SC_T;
    return (int)(r < tm ? r : tm);
}
static size_t al256(size_t n) { return (n + 255) & ~(size_t)255; }

} // namespace kq4a

using namespace kq4a;

extern "C" size_t kpf_q4_qsa_ws_bytes(int tmax, int smax) {
    return al256((size_t)tmax * SEL * 4) + al256((size_t)score_rows(tmax, smax) * smax * 4);
}

template <class KF, bool FQ = false, bool GH = false>
static int qsa_run(kpf_stream s, int n, int pos0, const float *q, const float *iq, const void *qg, const kops_kv *kv, int smax, int tmax,
                   void *ws, void *ybuf, int yT, int r0, kpf_q4a *a, kops_w qn = kops_w{}, const float *rt = nullptr, int one = 0) {
    if (n < 1 || n > tmax || pos0 < 0 || pos0 + n > kv->cap || smax < kv->cap / CR || r0 < 0 || r0 + n > yT || !a || (FQ && !rt)) return KPF_EARG;
    if (((uintptr_t)ws | (uintptr_t)ybuf) & 255) return KPF_EALIGN;
    kpf_q4_qa_view(ybuf, yT, QH * HD, a);
    if (one) a->q2 = nullptr; // 單片：y2 = NULL（k_attn 收尾改寫單片）
    int8_t *y1 = (int8_t *)a->q1 + (size_t)r0 * QH * HD, *y2 = one ? nullptr : (int8_t *)a->q2 + (size_t)r0 * QH * HD;
    float2 *ysc = (float2 *)a->sc + (size_t)r0 * (QH * HD / 64);
    const cudaStream_t st = (cudaStream_t)s;
    uint32_t *sel = (uint32_t *)ws;
    float *score = (float *)((char *)ws + al256((size_t)tmax * SEL * 4));
    static int dev_smem = 0;
    if (!dev_smem) {
        int dev = 0;
        cudaError_t e = cudaGetDevice(&dev);
        if (e == cudaSuccess) e = cudaDeviceGetAttribute(&dev_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (e == cudaSuccess) e = cudaFuncSetAttribute(k_score, cudaFuncAttributeMaxDynamicSharedMemorySize, SC_SMEM);
        if (e == cudaSuccess) e = cudaFuncSetAttribute(k_attn<KF, FQ, GH>, cudaFuncAttributeMaxDynamicSharedMemorySize, dev_smem);
        if (e != cudaSuccess) {
            dev_smem = 0;
            return (int)e;
        }
    }
    const int nb_ = (pos0 + n + CR - 1) / CR;
    const size_t asm_ = kOPT<KF> ? at_smem_opt(nb_, FQ && GH) : at_smem(nb_);
    if (asm_ > (size_t)dev_smem) return KPF_EARG;
    // 選取（只有稀疏的 token：位置 + 1 > 2048），每輪 R 個
    const int R = score_rows(tmax, smax);
    for (int ta = sparse(pos0) ? 0 : DMAX - pos0; ta < n; ta += R) {
        const int nr = n - ta < R ? n - ta : R, nvmax = (pos0 + ta + nr) / CR;
        k_score<<<dim3((nvmax + SC_B - 1) / SC_B, (nr + SC_T - 1) / SC_T), 256, SC_SMEM, st>>>(pos0, ta, nr, iq, *kv, score, smax);
        k_topk<<<nr, TK_T, 0, st>>>(pos0, ta, score, smax, sel);
    }
    k_attn<KF, FQ, GH><<<dim3((n + GT - 1) / GT, KVH), AT_T, asm_, st>>>(pos0, n, q, qg, *kv, sel, y1, y2, ysc, qn, (const float2 *)rt);
    return (int)cudaGetLastError();
}
extern "C" int kpf_q4_qsa(kpf_stream s, int n, int pos0, const float *q, const float *iq, const float *qg, const kops_kv *kv, int smax,
                          int tmax, void *ws, void *ybuf, int yT, int r0, kpf_q4a *a) {
    return qsa_run<KvFmt>(s, n, pos0, q, iq, qg, kv, smax, tmax, ws, ybuf, yT, r0, a);
}
extern "C" int kpf_q8_qsa(kpf_stream s, int n, int pos0, const float *q, const float *iq, const float *qg, const kops_kv *kv, int smax,
                          int tmax, void *ws, void *ybuf, int yT, int r0, kpf_q4a *a) {
    return qsa_run<KvF16NRT>(s, n, pos0, q, iq, qg, kv, smax, tmax, ws, ybuf, yT, r0, a);
}
extern "C" int kpf_q8_qsa1(kpf_stream s, int n, int pos0, const float *q, const float *iq, const float *qg, const kops_kv *kv, int smax,
                           int tmax, void *ws, void *ybuf, int yT, int r0, kpf_q4a *a, int one) {
    return qsa_run<KvF16NRT>(s, n, pos0, q, iq, qg, kv, smax, tmax, ws, ybuf, yT, r0, a, kops_w{}, nullptr, one);
}
// q 在 k_attn 裡做（呼叫前用 kops_attn_prep_nq：只寫 KV、raw k、區塊 key 與 iq）；qg16：qg 是 FP16。qdbg 不是 NULL 時寫 FP32 的 q（驗證用）。
// rt：kops_rope_tab 的表（這段的第 t 列 = 位置 pos0 + t）
extern "C" int kpf_q8_qsa_fq(kpf_stream s, int n, int pos0, kops_w q_norm, const float *iq, const void *qg, int qg16, const kops_kv *kv, int smax,
                             int tmax, void *ws, void *ybuf, int yT, int r0, kpf_q4a *a, float *qdbg, const float *rt) {
    return kpf_q8_qsa_fq1(s, n, pos0, q_norm, iq, qg, qg16, kv, smax, tmax, ws, ybuf, yT, r0, a, qdbg, rt, 0);
}
// one：輸出量化成單片（*a 的 q2 = NULL）
extern "C" int kpf_q8_qsa_fq1(kpf_stream s, int n, int pos0, kops_w q_norm, const float *iq, const void *qg, int qg16, const kops_kv *kv, int smax,
                              int tmax, void *ws, void *ybuf, int yT, int r0, kpf_q4a *a, float *qdbg, const float *rt, int one) {
    if (qg16) return qsa_run<KvF16NRT, true, true>(s, n, pos0, qdbg, iq, qg, kv, smax, tmax, ws, ybuf, yT, r0, a, q_norm, rt, one);
    return qsa_run<KvF16NRT, true>(s, n, pos0, qdbg, iq, qg, kv, smax, tmax, ws, ybuf, yT, r0, a, q_norm, rt, one);
}
// 多序列一次 launch（kpf_ms.h）：分數一輪放得下幾塊（64 個 token）由分數暫存的大小與這段最多的區塊數決定
extern "C" int kpf_ms_qsa(kpf_stream s, const kpf_ms *m, int ai, kops_w q_norm, const float *iq, const void *qg16, int smax, int tmax, void *ws,
                          void *ybuf, kpf_q4a *a, const float *rt, int one) {
    if (!m || m->T > tmax || m->nvmax > smax || ai < 0 || ai >= KOPS_NATT || !iq || !qg16 || !rt || !a) return KPF_EARG;
    if (((uintptr_t)ws | (uintptr_t)ybuf) & 255) return KPF_EALIGN;
    kpf_q4_qa_view(ybuf, m->T, QH * HD, a);
    if (one) a->q2 = nullptr;
    const cudaStream_t st = (cudaStream_t)s;
    uint32_t *sel = (uint32_t *)ws;
    float *score = (float *)((char *)ws + al256((size_t)tmax * SEL * 4));
    static int dev_smem = 0;
    if (!dev_smem) {
        int dev = 0, v = 0;
        cudaError_t e = cudaGetDevice(&dev);
        if (e == cudaSuccess) e = cudaDeviceGetAttribute(&v, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        if (e == cudaSuccess) e = cudaFuncSetAttribute(k_score_ms, cudaFuncAttributeMaxDynamicSharedMemorySize, SC_SMEM);
        if (e == cudaSuccess) e = cudaFuncSetAttribute(k_attn_ms, cudaFuncAttributeMaxDynamicSharedMemorySize, v);
        if (e != cudaSuccess) return (int)e;
        dev_smem = v;
    }
    // shared 用量隨區塊數單調增加（at_smem_opt）：整次 launch 用最長那個序列的
    const size_t sb = at_smem_opt(m->nblk, true);
    if (sb > (size_t)dev_smem) return KPF_EARG;
    if (m->nt) {
        const int sd = std::min((m->nvmax + 15) & ~15, smax);
        const long nk = (long)((size_t)score_rows(tmax, smax) * smax / ((size_t)SC_T * sd)); // 一輪幾塊
        for (int k0 = 0; k0 < m->nt; k0 += (int)nk) {
            const int k1 = m->nt - k0 < nk ? m->nt : k0 + (int)nk;
            const kpf_mstile *l = m->ht + k1 - 1;
            const int nb = l->cum + l->nb - m->ht[k0].cum;
            k_score_ms<<<nb, 256, SC_SMEM, st>>>(m->sq, m->t + k0, k1 - k0, ai, iq, score, sd);
            k_topk_ms<<<(k1 - k0) * SC_T, TK_T, 0, st>>>(m->sq, m->t + k0, score, sd, sel);
        }
    }
    k_attn_ms<<<dim3(m->ng, KVH), AT_T, sb, st>>>(m->sq, m->g, ai, (const __half *)qg16, sel, (int8_t *)a->q1, (int8_t *)a->q2, (float2 *)a->sc, q_norm,
                                                  (const float2 *)rt);
    return (int)cudaGetLastError();
}
