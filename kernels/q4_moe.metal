// Qwen4 的 MoE（256 個 routed expert、top-8 + shared；同 qwenark router.cuh、kq_sxmoe_q8_* 的數學）。前面接 q4_base.metal 與 q4_dense.metal。
//   logits：q4_bf_mv（router [256][2048] 與 shared_expert_gate [1][2048]，寫同一列 [257]）
//   q4_router_sel：前 8 名（同值取編號小的）、softmax（只對這 8 個）、σ(shared gate)
//   q4_moe_gu    ：A[t][k] = silu(W_gate[e]·x)·(W_up[e]·x)
//   q4_moe_dn    ：P[t][k] = W_down[e]·A[t][k]
//   q4_moe_cmb   ：out[t] += Σ_k w_k·P[t][k]（out 先由 shared 的 down 寫好，scale = σ(shared gate)）
// 權重：gate、up、down 各自的 buffer 與「一個 expert 的間距」，所以 qwenark 的 slab（間距 3342336、三段相鄰）與 GGUF 原樣的
// 三個 tensor（間距 1114112，可以直接 mmap）都能用
#define Q4_EXP 256
#define Q4_TOPK 8

// 一個 SIMD group 一個 token。grid：token 個 threadgroup × 32
kernel void q4_router_sel(device const float *logits [[buffer(0)]], device uint *ids [[buffer(1)]], // [t][8]
                          device float *w8 [[buffer(2)]],                                            // [t][8]
                          device float *sgate [[buffer(3)]],                                         // [t]
                          uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    device const float *lg = logits + (ulong)t * (Q4_EXP + 1);
    constexpr float NONE = -3.0e38f; // 已選走的（fast-math 下不用 inf）
    float v[8];
#pragma unroll
    for (uint j = 0; j < 8; j++) v[j] = lg[j * 32 + lane];
    float pk = 0, best = NONE;
    uint id = 0, bj = 0;
    for (uint k = 0; k < Q4_TOPK; k++) {
        best = NONE;
        bj = 0;
#pragma unroll
        for (uint j = 0; j < 8; j++)
            if (v[j] > best) { best = v[j]; bj = j; }
        const float m = simd_max(best);
        const uint i = simd_min(best == m ? bj * 32 + lane : 0xffffffffu);
        if (lane == k) { pk = m; id = i; }
        if (lane == (i & 31))
#pragma unroll
            for (uint j = 0; j < 8; j++)
                if (j == (i >> 5)) v[j] = NONE;
    }
    const float ex = exp(pk - simd_shuffle(pk, 0));
    const float sm = simd_sum(lane < Q4_TOPK ? ex : 0.0f);
    if (lane < Q4_TOPK) {
        ids[t * Q4_TOPK + lane] = id & (Q4_EXP - 1); // logits 有 NaN 時 id 可能不合法：夾住，不讓後面讀出界（NaN 由 q4_nonfinite 報）
        w8[t * Q4_TOPK + lane] = ex / sm;
    }
    if (lane == 0) sgate[t] = q4_sigm(lg[Q4_EXP]);
}
// 一個 SIMD group 2 個 j（gate、up 各 2 列，共用 x）。grid：(32, 8 · token) × 256
kernel void q4_moe_gu(device const uchar *Wg [[buffer(0)]], device const uchar *Wu [[buffer(1)]], device const float *x [[buffer(2)]],
                      device const uint *ids [[buffer(3)]], device float *A [[buffer(4)]], constant ulong &stride [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint j0 = (tg.x * 8 + sg) * 2;
    const ulong o = ids[tg.y] * stride + j0 * 2176;
    device const float *xt = x + (ulong)(tg.y / Q4_TOPK) * 2048;
    float4 acc = 0;
#pragma unroll
    for (uint s = lane; s < 64; s += 32) {
        float4 xv[8];
        q4_ld32(xt + 32 * s, xv);
        acc.x += q4_q8_dot(Wg + o, s, xv);
        acc.y += q4_q8_dot(Wg + o + 2176, s, xv);
        acc.z += q4_q8_dot(Wu + o, s, xv);
        acc.w += q4_q8_dot(Wu + o + 2176, s, xv);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        A[(ulong)tg.y * 512 + j0] = q4_silu(acc.x) * acc.z;
        A[(ulong)tg.y * 512 + j0 + 1] = q4_silu(acc.y) * acc.w;
    }
}
// 一個 SIMD group 8 列（前、後 16 個 lane 各 4 列）。grid：(32, 8 · token) × 256
kernel void q4_moe_dn(device const uchar *Wd [[buffer(0)]], device const float *A [[buffer(1)]], device const uint *ids [[buffer(2)]],
                      device float *P [[buffer(3)]], constant ulong &stride [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg.x * 8 + sg) * 8, hi = lane >> 4;
    device const uchar *w = Wd + ids[tg.y] * stride + (r0 + hi * 4) * 544;
    float4 xv[8], p;
    q4_ld32(A + (ulong)tg.y * 512 + 32 * (lane & 15), xv);
#pragma unroll
    for (uint r = 0; r < 4; r++) p[r] = q4_q8_dot(w + r * 544, lane & 15, xv);
    const float4 p0 = simd_sum(select(p, float4(0), bool4(hi == 1))), p1 = simd_sum(select(p, float4(0), bool4(hi == 0)));
    if (lane == 0) {
        device float4 *o = (device float4 *)(P + (ulong)tg.y * 2048 + r0);
        o[0] = p0;
        o[1] = p1;
    }
}
// grid：(512, token) 個執行緒
kernel void q4_moe_cmb(device const float4 *P [[buffer(0)]], device const float *w8 [[buffer(1)]], device float4 *out [[buffer(2)]],
                       uint2 i [[thread_position_in_grid]]) {
    float4 v = 0;
#pragma unroll
    for (uint k = 0; k < Q4_TOPK; k++) v = fma(P[((ulong)i.y * Q4_TOPK + k) * 512 + i.x], float4(w8[i.y * Q4_TOPK + k]), v);
    out[(ulong)i.y * 512 + i.x] += v;
}

// ---------------------------------------------------------------- prefill：把 (token, 名次) 依 expert 分組，GEMM 在 q4_mm.metal
// 列 = 分組後的第幾個。order[列] = t·8 + k（同一個 expert 裡照原順序）、rank[t·8 + k] = 列；
// tiles[i] = {expert, 起始列, 結束列, 0}，每塊最多 64 列；用不到的塊起始 = 結束（dispatch 用上限 q4_tile_max(P) = P / 64 + 256）
// 一個 threadgroup 256 個執行緒，一個執行緒一個 expert。grid：1 × 256
kernel void q4_moe_sort(device const uint *ids [[buffer(0)]], device uint *order [[buffer(1)]], device uint *rank [[buffer(2)]],
                        device uint4 *tiles [[buffer(3)]], constant uint &P [[buffer(4)]], uint e [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uint2 tot[8];
    uint c = 0;
    for (uint i = 0; i < P; i++) c += ids[i] == e;
    const uint2 me = uint2(c, (c + 63) / 64), sum = simd_sum(me);
    if (lane == 0) tot[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 at = simd_prefix_exclusive_sum(me), all = 0;
#pragma unroll
    for (uint k = 0; k < 8; k++) {
        if (k < sg) at += tot[k];
        all += tot[k];
    }
    for (uint i = 0; i < me.y; i++) tiles[at.y + i] = uint4(e, at.x + i * 64, at.x + min(c, (i + 1) * 64), 0);
    for (uint i = all.y + e; i < P / 64 + 256; i += 256) tiles[i] = uint4(0);
    uint r = at.x;
    for (uint i = 0; i < P; i++)
        if (ids[i] == e) {
            order[r] = i;
            rank[i] = r++;
        }
}
// 依分組順序排好 x（FP16，列的 scale 照抄）。grid：(512, P) 個執行緒
kernel void q4_moe_gather(device const half4 *X [[buffer(0)]], device const float *sx [[buffer(1)]], device const uint *order [[buffer(2)]],
                          device half4 *Xg [[buffer(3)]], device float *sg [[buffer(4)]], uint2 i [[thread_position_in_grid]]) {
    const uint t = order[i.y] / Q4_TOPK;
    Xg[(ulong)i.y * 512 + i.x] = X[(ulong)t * 512 + i.x];
    if (i.x == 0) sg[i.y] = sx[t];
}
// out[t] += Σ_k w_k · Pg[rank[t·8 + k]]。grid：(512, token) 個執行緒
kernel void q4_moe_scatter(device const float4 *Pg [[buffer(0)]], device const float *w8 [[buffer(1)]], device float4 *out [[buffer(2)]],
                           device const uint *rank [[buffer(3)]], uint2 i [[thread_position_in_grid]]) {
    float4 v = 0;
#pragma unroll
    for (uint k = 0; k < Q4_TOPK; k++) v = fma(Pg[(ulong)rank[i.y * Q4_TOPK + k] * 512 + i.x], float4(w8[i.y * Q4_TOPK + k]), v);
    out[(ulong)i.y * 512 + i.x] += v;
}
