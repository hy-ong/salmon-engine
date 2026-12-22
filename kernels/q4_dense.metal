// Qwen4 的 dense 運算（decode；每列只看自己的輸入，一列一個 token）。前面接 q4_base.metal。
//   q4_q8_mv / q4_q8_mv512 ：y[t][n] = Σ_k W[n][k]·x[t][k]，W 是 GGUF 原樣的 Q8_0（34 B：fp16 d + 32 個 int8）
//   q4_bf_mv               ：同上，W 是 BF16（in_proj_a / b、indexer、router、shared_expert_gate）
//   q4_silu_mul            ：y = silu(g)·u（shared expert）
//   q4_embed               ：token_embd（Q8_0）的一列 → 4 條殘差流
//   q4_resid               ：h[t][s] += out[t]·js[t][s]（PLE 之前把延後的殘差補上）
//   q4_nonfinite           ：每列有沒有 NaN / inf（看位元，fast-math 下 isnan 會被拿掉）
// 數學同 qwenark 的 kq_gemm（Q8_0）、kops_bf16_mv、kops_silu_mul_qx、kops_embed、kops_resid。activation 是 FP32：
// qwenark 把它量化成三片 int8 是為了 INT8 tensor core，Apple GPU 直接用 FP32 乘 int8 的指令比較少，也沒有量化誤差。
// token 是 grid 的一維，一個 threadgroup 只算一個 token：每列的結果與一次幾個 token 無關

#define Q4_MV_ACC 1u   // y += 結果
#define Q4_MV_SCALE 2u // 結果先乘 scale[t]
struct q4_mv_args {
    uint N, K, ldx, ldy, flags;
};

// 第 seg 個 Q8_0 區塊的 32 個 int8 與 x 的 32 個值的內積，已乘 d。區塊只有 2 B 對齊，所以一次讀 4 個 ushort
inline float q4_q8_dot(device const uchar *row, uint seg, thread const float4 *xv) {
    device const uchar *b = row + seg * 34;
    device const packed_ushort4 *q = (device const packed_ushort4 *)(b + 2);
    float s = 0;
#pragma unroll
    for (uint i = 0; i < 4; i++) {
        const uint2 w = as_type<uint2>(ushort4(q[i]));
        s += dot(float4(as_type<char4>(w.x)), xv[2 * i]) + dot(float4(as_type<char4>(w.y)), xv[2 * i + 1]);
    }
    return s * float(*(device const half *)b);
}
inline void q4_ld32(device const float *x, thread float4 *xv) {
#pragma unroll
    for (uint i = 0; i < 8; i++) xv[i] = ((device const float4 *)x)[i];
}
inline void q4_mv_put(device float *y, uint row, float v, constant q4_mv_args &a, float sc) {
    if (row >= a.N) return;
    y[row] = (a.flags & Q4_MV_ACC) ? y[row] + v * sc : v * sc;
}

// K 是 1024 的倍數。一個 SIMD group 4 列（共用讀進來的 x），每個 lane 一次一個區塊。grid：(ceil(N / 32), token) × 256
kernel void q4_q8_mv(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                     constant q4_mv_args &a [[buffer(3)]], device const float *scale [[buffer(4)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg.x * 8 + sg) * 4;
    if (r0 >= a.N) return;
    const ulong rb = a.K / 32 * 34;
    device const float *xt = x + (ulong)tg.y * a.ldx;
    float4 acc = 0;
    for (uint s = lane; s < a.K / 32; s += 32) {
        float4 xv[8];
        q4_ld32(xt + 32 * s, xv);
#pragma unroll
        for (uint r = 0; r < 4; r++) acc[r] += q4_q8_dot(W + min(r0 + r, a.N - 1) * rb, s, xv);
    }
    acc = simd_sum(acc);
    if (lane) return;
    const float sc = (a.flags & Q4_MV_SCALE) ? scale[tg.y] : 1.0f;
#pragma unroll
    for (uint r = 0; r < 4; r++) q4_mv_put(y + (ulong)tg.y * a.ldy, r0 + r, acc[r], a, sc);
}
// K = 512（shared expert 的 down）：一列只有 16 個區塊，SIMD group 的前、後 16 個 lane 各做 4 列。grid：(ceil(N / 64), token) × 256
kernel void q4_q8_mv512(device const uchar *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                        constant q4_mv_args &a [[buffer(3)]], device const float *scale [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg.x * 8 + sg) * 8, hi = lane >> 4;
    if (r0 >= a.N) return;
    float4 xv[8], p;
    q4_ld32(x + (ulong)tg.y * a.ldx + 32 * (lane & 15), xv);
#pragma unroll
    for (uint r = 0; r < 4; r++) p[r] = q4_q8_dot(W + (ulong)min(r0 + hi * 4 + r, a.N - 1) * 544, lane & 15, xv);
    const float4 p0 = simd_sum(select(p, float4(0), bool4(hi == 1))), p1 = simd_sum(select(p, float4(0), bool4(hi == 0)));
    if (lane) return;
    const float sc = (a.flags & Q4_MV_SCALE) ? scale[tg.y] : 1.0f;
#pragma unroll
    for (uint r = 0; r < 4; r++) {
        q4_mv_put(y + (ulong)tg.y * a.ldy, r0 + r, p0[r], a, sc);
        q4_mv_put(y + (ulong)tg.y * a.ldy, r0 + 4 + r, p1[r], a, sc);
    }
}
// BF16，K 是 128 的倍數。grid：(ceil(N / 32), token) × 256
kernel void q4_bf_mv(device const bfloat *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                     constant q4_mv_args &a [[buffer(3)]], device const float *scale [[buffer(4)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    const uint r0 = (tg.x * 8 + sg) * 4;
    if (r0 >= a.N) return;
    device const float4 *xt = (device const float4 *)(x + (ulong)tg.y * a.ldx);
    float4 acc = 0;
    for (uint i = lane; i < a.K / 4; i += 32) {
        const float4 xv = xt[i];
#pragma unroll
        for (uint r = 0; r < 4; r++) acc[r] += dot(float4(((device const bfloat4 *)(W + (ulong)min(r0 + r, a.N - 1) * a.K))[i]), xv);
    }
    acc = simd_sum(acc);
    if (lane) return;
    const float sc = (a.flags & Q4_MV_SCALE) ? scale[tg.y] : 1.0f;
#pragma unroll
    for (uint r = 0; r < 4; r++) q4_mv_put(y + (ulong)tg.y * a.ldy, r0 + r, acc[r], a, sc);
}

// grid：n / 4 個執行緒
kernel void q4_silu_mul(device const float4 *g [[buffer(0)]], device const float4 *u [[buffer(1)]], device float4 *y [[buffer(2)]],
                        uint i [[thread_position_in_grid]]) {
    const float4 v = g[i];
    y[i] = v / (1.0f + exp(-v)) * u[i];
}
// grid：(64, token) 個執行緒，一個執行緒一個區塊
kernel void q4_embed(device const uchar *W [[buffer(0)]], device const int *tok [[buffer(1)]], device float *h [[buffer(2)]],
                     uint2 i [[thread_position_in_grid]]) {
    device const uchar *b = W + (ulong)tok[i.y] * 2176 + i.x * 34;
    const float d = float(*(device const half *)b);
    for (uint j = 0; j < 32; j++) {
        const float v = d * float(((device const char *)b)[2 + j]);
        for (uint s = 0; s < 4; s++) h[(ulong)i.y * 8192 + s * 2048 + i.x * 32 + j] = v;
    }
}
// raw [t][4]：inject 的輸出；js = 2σ(raw / 4)。grid：(512, 4, token) 個執行緒
inline float q4_js(float raw) { return 2.0f / (1.0f + exp(-raw * 0.25f)); }
kernel void q4_resid(device float4 *h [[buffer(0)]], device const float4 *out [[buffer(1)]], device const float *raw [[buffer(2)]],
                     uint3 i [[thread_position_in_grid]]) {
    h[(ulong)i.z * 2048 + i.y * 512 + i.x] = fma(out[(ulong)i.z * 512 + i.x], float4(q4_js(raw[i.z * 4 + i.y])), h[(ulong)i.z * 2048 + i.y * 512 + i.x]);
}
// bad[t] 只設不清（呼叫端先清 0）。grid：(n / 4, 列) 個執行緒；n 是 4 的倍數
kernel void q4_nonfinite(device const uint4 *x [[buffer(0)]], device atomic_uint *bad [[buffer(1)]], constant uint &ld4 [[buffer(2)]],
                         uint2 i [[thread_position_in_grid]]) {
    if (any((x[(ulong)i.y * ld4 + i.x] & 0x7f800000u) == 0x7f800000u)) atomic_store_explicit(bad + i.y, 1u, memory_order_relaxed);
}
