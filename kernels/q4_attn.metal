// Qwen4 的 QSA attention（10 層；同 qwenark attn.cu / attn_tc.cu 的數學）。前面接 q4_base.metal。
//   q4_attn_prep ：q / k 的 RMSNorm + RoPE、k / v 寫進 cache；indexer q 的 RMSNorm + RoPE；raw k（BF16）、湊滿 4 個 token 算區塊 key
//   q4_qsa_score ：score[n] = Σ_h max(iq_h · kblk_n, 0) / √128（位置 + 1 > 2048 的 token 才需要）
//   q4_qsa_topk  ：分數最高的 512 個區塊（同分取位置小的），依位置排序
//   q4_attn      ：attention 核心，分 16 段各自做 online softmax
//   q4_attn_merge：合併各段，乘 output gate σ(g)
// KV cache：單一對話、每層一塊連續記憶體（元素型別同 qwenark：K / V / 區塊 key FP16、raw k BF16；qwenark 的 64 token 分頁是給多對話共用前綴的）
//   K、V [cap][2][256]、rawk [cap][128]、kblk [cap / 4][128]
// token 是 grid 的一維，每個 token 的結果與一次幾個 token 無關
#define Q4_NCH 16
#define Q4_SEL 512
struct q4_attn_args {
    uint pos;     // 第 0 個 token 的位置
    uint sstride; // score 的列距（≥ 最後一個 token 看得到的區塊數）
};
inline bool q4_sparse(uint pos) { return pos + 1 > 2048; }
inline float q4_bfr(float x) { return q4_bf2f(q4_f2bf(x)); }

// 前 64 維做 RoPE（v 是 threadgroup 暫存；前後都同步）
inline void q4_rope_tg(threadgroup float *v, uint tid, uint pos) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        float c, s;
        q4_rope_cs(tid, pos, c, s);
        const float a = v[tid], b = v[tid + 32];
        v[tid] = a * c - b * s;
        v[tid + 32] = b * c + a * s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
// grid：(23, token) × 256。x：0–15 q head、16–17 k / v head、18–21 indexer q head、22 raw k 與區塊 key
kernel void q4_attn_prep(device const float *qg [[buffer(0)]],   // [t][16][q 256 | gate 256]
                         device const float *kin [[buffer(1)]],  // [t][2][256]
                         device const float *vin [[buffer(2)]],  // [t][2][256]
                         device const float *iqk [[buffer(3)]],  // [t][indexer q 4 × 128 | raw k 128]
                         device const float *qn [[buffer(4)]], device const float *kn [[buffer(5)]], device const float *iqn [[buffer(6)]],
                         device const float *ikn [[buffer(7)]], device half *K [[buffer(8)]], device half *V [[buffer(9)]],
                         device ushort *rawk [[buffer(10)]], device half *kblk [[buffer(11)]], device float *q [[buffer(12)]], // [t][16][256]
                         device float *iq [[buffer(13)]],                                                                       // [t][4][128]
                         constant q4_attn_args &a [[buffer(14)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tmp[32], v[256];
    const uint hh = tg.x, pos = a.pos + tg.y;
    const ulong t = tg.y;
    if (hh < 18) {
        const uint kh = hh - 16;
        const float x = hh < 16 ? qg[t * 8192 + hh * 512 + tid] : kin[t * 512 + kh * 256 + tid];
        const float r = rsqrt(q4_block_sum(x * x, tmp, tid, 256) / 256 + Q4_EPS);
        v[tid] = x * r * (hh < 16 ? qn[tid] : kn[tid]);
        q4_rope_tg(v, tid, pos);
        if (hh < 16) q[t * 4096 + hh * 256 + tid] = v[tid];
        else {
            const ulong o = ((ulong)pos * 2 + kh) * 256 + tid;
            K[o] = half(v[tid]);
            V[o] = half(vin[t * 512 + kh * 256 + tid]);
        }
        return;
    }
    const bool on = tid < 128;
    if (hh < 22) {
        const uint h = hh - 18;
        const float x = on ? iqk[t * 640 + h * 128 + tid] : 0.0f;
        const float r = rsqrt(q4_block_sum(x * x, tmp, tid, 256) / 128 + Q4_EPS);
        if (on) v[tid] = x * r * iqn[tid];
        q4_rope_tg(v, tid, pos);
        if (on) iq[t * 512 + h * 128 + tid] = v[tid];
        return;
    }
    if (on) rawk[(ulong)pos * 128 + tid] = q4_f2bf(iqk[t * 640 + 512 + tid]);
    if ((pos + 1) % 4) return;
    const uint p4 = pos - 3; // 這個區塊的第一個位置；同一批的 raw k 從 iqk 直接算，之前的從 cache 讀
    float m = 0;
    if (on)
        for (uint p = p4; p <= pos; p++) m += p >= a.pos ? q4_bfr(iqk[(ulong)(p - a.pos) * 640 + 512 + tid]) : q4_bf2f(rawk[(ulong)p * 128 + tid]);
    m = q4_bfr(m * 0.25f);
    const float r = rsqrt(q4_block_sum(m * m, tmp, tid, 256) / 128 + Q4_EPS);
    if (on) v[tid] = m * r * ikn[tid];
    q4_rope_tg(v, tid, p4);
    if (on) kblk[(ulong)(p4 / 4) * 128 + tid] = half(v[tid]);
}

// 一個 SIMD group 一個區塊。grid：(ceil(最大的區塊數 / 8), token) × 256
kernel void q4_qsa_score(device const float *iq [[buffer(0)]], device const half *kblk [[buffer(1)]], device float *score [[buffer(2)]],
                         constant q4_attn_args &a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint n = tg.x * 8 + sg, pos = a.pos + tg.y;
    if (!q4_sparse(pos) || n >= (pos + 1) / 4) return;
    const float4 k = float4(((device const half4 *)(kblk + (ulong)n * 128))[lane]);
    float4 d;
#pragma unroll
    for (uint h = 0; h < 4; h++) d[h] = dot(((device const float4 *)(iq + (ulong)tg.y * 512 + h * 128))[lane], k);
    d = max(simd_sum(d), 0.0f);
    if (lane == 0) score[(ulong)tg.y * a.sstride + n] = (d.x + d.y + d.z + d.w) * 0.08838834764831845f;
}

// 16 個 SIMD group 的 exclusive prefix sum
#define Q4_TKT 512
inline uint q4_exscan(uint v, threadgroup uint *ws, uint sg, uint lane) {
    const uint x = simd_prefix_exclusive_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 31) ws[sg] = x + v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return x + simd_sum(lane < sg ? ws[lane] : 0u);
}
// 第 512 大的分數用三輪直方圖（11 + 11 + 10 位元）找；輸出 = 所有大於它的 + 依位置前 need 個等於它的。grid：token × 512
kernel void q4_qsa_topk(device const float *score [[buffer(0)]], device uint *sel [[buffer(1)]], constant q4_attn_args &a [[buffer(2)]],
                        uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint hist[2048];
    threadgroup uint ws[16], sh[2];
    const uint pos = a.pos + t;
    if (!q4_sparse(pos)) return;
    const uint n = (pos + 1) / 4;
    device const uint *sc = (device const uint *)score + (ulong)t * a.sstride; // 分數 ≥ 0：位元當無號整數比大小
    device uint *out = sel + (ulong)t * Q4_SEL;
    if (n <= Q4_SEL) {
        if (tid < n) out[tid] = tid;
        return;
    }
    uint prefix = 0, pmask = 0, need = Q4_SEL;
    for (uint p = 0; p < 3; p++) {
        const uint shf = p == 0 ? 21 : p == 1 ? 10 : 0, nbin = p == 2 ? 1024 : 2048;
        for (uint i = tid; i < 2048; i += Q4_TKT) atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = tid; i < n; i += Q4_TKT) {
            const uint u = sc[i];
            if ((u & pmask) == prefix) atomic_fetch_add_explicit(&hist[(u >> shf) & (nbin - 1)], 1u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) { // 由高往低，lane 管 nbin / 32 格
            const uint per = nbin / 32, top = nbin - 1 - lane * per;
            uint s = 0;
            for (uint j = 0; j < per; j++) s += atomic_load_explicit(&hist[top - j], memory_order_relaxed);
            uint above = simd_prefix_exclusive_sum(s);
            if (above < need && above + s >= need)
                for (uint j = 0; j < per; j++) {
                    const uint c = atomic_load_explicit(&hist[top - j], memory_order_relaxed);
                    if (above + c >= need) {
                        sh[0] = top - j;
                        sh[1] = above;
                        break;
                    }
                    above += c;
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prefix |= sh[0] << shf;
        pmask |= (nbin - 1) << shf;
        need -= sh[1];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const uint per = (n + Q4_TKT - 1) / Q4_TKT, i0 = min(n, tid * per), i1 = min(n, i0 + per);
    uint gt = 0, eq = 0;
    for (uint i = i0; i < i1; i++) {
        gt += sc[i] > prefix;
        eq += sc[i] == prefix;
    }
    const uint eb = q4_exscan(eq, ws, sg, lane), take = eb >= need ? 0 : min(eq, need - eb);
    uint o = q4_exscan(gt + take, ws, sg, lane), ne = 0;
    for (uint i = i0; i < i1; i++) {
        const uint u = sc[i];
        if ((u > prefix || (u == prefix && ne++ < take)) && o < Q4_SEL) out[o++] = i;
    }
}

// 第 c 段看清單的 [c·per, (c + 1)·per) 個區塊；清單 = 稀疏時 sel 的 512 個、否則全部滿的區塊。未滿 4 個的尾端給最後一段。
// 一個 SIMD group 一個 q head（8 個共用 KV head y）。part [t][16 段][16 head][acc 256 | max | sum]。grid：(16, 2, token) × 256
kernel void q4_attn(device const float *q [[buffer(0)]], device const half *K [[buffer(1)]], device const half *V [[buffer(2)]],
                    device const uint *sel [[buffer(3)]], device float *part [[buffer(4)]], constant q4_attn_args &a [[buffer(5)]],
                    uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    const uint ch = tg.x, qh = tg.y * 8 + sg, L = a.pos + tg.z + 1, nv = L / 4;
    const bool sp = q4_sparse(L - 1);
    const uint nblk = sp ? Q4_SEL : nv, per = (nblk + Q4_NCH - 1) / Q4_NCH, k0 = min(nblk, ch * per), k1 = min(nblk, k0 + per);
    const uint tail = ch == Q4_NCH - 1 ? L % 4 : 0;
    device const uint *st = sel + (ulong)tg.z * Q4_SEL;
    device const float4 *qp = (device const float4 *)(q + ((ulong)tg.z * 16 + qh) * 256 + lane * 8);
    const float4 q0 = qp[0] * 0.0625f, q1 = qp[1] * 0.0625f; // 1 / √256
    float4 a0 = 0, a1 = 0;
    float m = -1e30f, l = 0; // fast-math 下不用 inf：空的段 l = 0，合併時不算
    for (uint k = k0; k < k1 + (tail ? 1 : 0); k++) {
        const uint b = k == k1 ? nv : sp ? st[k] : k, cnt = k == k1 ? tail : 4;
        device const half4 *kp = (device const half4 *)(K + ((ulong)b * 8 + tg.y) * 256 + lane * 8);
        device const half4 *vp = (device const half4 *)(V + ((ulong)b * 8 + tg.y) * 256 + lane * 8);
        float4 s;
#pragma unroll
        for (uint u = 0; u < 4; u++) s[u] = u < cnt ? dot(float4(kp[u * 128]), q0) + dot(float4(kp[u * 128 + 1]), q1) : 0.0f;
        s = simd_sum(s);
        const bool4 ok = uint4(0, 1, 2, 3) < cnt;
        const float4 sv = select(float4(-1e30f), s, ok);
        const float mn = max(m, max(max(sv.x, sv.y), max(sv.z, sv.w))), al = exp(m - mn);
        const float4 p = select(float4(0), exp(s - mn), ok);
        l = l * al + p.x + p.y + p.z + p.w;
        a0 *= al;
        a1 *= al;
#pragma unroll
        for (uint u = 0; u < 4; u++)
            if (u < cnt) {
                a0 = fma(float4(vp[u * 128]), float4(p[u]), a0);
                a1 = fma(float4(vp[u * 128 + 1]), float4(p[u]), a1);
            }
        m = mn;
    }
    device float *o = part + (((ulong)tg.z * Q4_NCH + ch) * 16 + qh) * 260;
    ((device float4 *)(o + lane * 8))[0] = a0;
    ((device float4 *)(o + lane * 8))[1] = a1;
    if (lane == 0) {
        o[256] = m;
        o[257] = l;
    }
}
// 一個 SIMD group 一個 head。grid：(2, token) × 256
kernel void q4_attn_merge(device const float *part [[buffer(0)]], device const float *qg [[buffer(1)]], device float *y [[buffer(2)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    const uint qh = tg.x * 8 + sg;
    device const float *p = part + ((ulong)tg.y * Q4_NCH * 16 + qh) * 260;
    float m = -1e30f, l = 0;
    if (lane < Q4_NCH) {
        l = p[lane * 4160 + 257];
        if (l > 0) m = p[lane * 4160 + 256];
    }
    const float M = simd_max(m), w = l > 0 ? exp(m - M) : 0.0f, Ls = simd_sum(l * w);
    float4 a0 = 0, a1 = 0;
#pragma unroll
    for (uint c = 0; c < Q4_NCH; c++) {
        device const float4 *pc = (device const float4 *)(p + c * 4160 + lane * 8);
        const float4 wc = simd_shuffle(w, (ushort)c);
        a0 = fma(pc[0], wc, a0);
        a1 = fma(pc[1], wc, a1);
    }
    device const float4 *g = (device const float4 *)(qg + (ulong)tg.y * 8192 + qh * 512 + 256 + lane * 8);
    device float4 *o = (device float4 *)(y + ((ulong)tg.y * 16 + qh) * 256 + lane * 8);
    o[0] = a0 / Ls / (1.0f + exp(-g[0]));
    o[1] = a1 / Ls / (1.0f + exp(-g[1]));
}
