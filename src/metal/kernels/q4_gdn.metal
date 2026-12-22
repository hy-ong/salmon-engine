// Qwen4 的 Gated DeltaNet（30 層；同 qwenark gdn.cu 的數學）。前面接 q4_base.metal。
//   q4_gdn_conv：conv1d（kernel 4）+ SiLU → cv [token][8192]（q 2048 | k 2048 | v 4096）
//   q4_gdn_gate：la = A_neg·softplus(a + dt_bias)、β = σ(b)
//   q4_gdn_step：q / k 的 L2 正規化（x·rsqrt(Σx² + eps)，q 另乘 1/√128）；S = e^la·S；δ = β(v − Sᵀk)；S += k δᵀ；o = Sᵀq
//   q4_gdn_out ：gy = o·rsqrt(mean(o²) + eps)·norm·σ(z)
// head 是 HF 的順序：value head h 配 key head h >> 1。conv 與 step 依序處理 n 個 token（n 任意，decode 是 1、prefill 是一段），
// 每個 token 的算式與 n 無關

// conv 狀態 st [3][8192]（舊的在前）。grid：8192 個執行緒（一個執行緒一個通道，依序做 n 個 token，狀態才不會跟輸入搶讀寫）
kernel void q4_gdn_conv(device const float *qkv [[buffer(0)]], device const float4 *cw [[buffer(1)]], device float *st [[buffer(2)]],
                        device float *cv [[buffer(3)]], constant uint &n [[buffer(4)]], uint g [[thread_position_in_grid]]) {
    float4 s = float4(0, st[g], st[8192 + g], st[16384 + g]);
    const float4 w = cw[g];
    for (uint t = 0; t < n; t++) {
        s = float4(s.yzw, qkv[(ulong)t * 8192 + g]);
        cv[(ulong)t * 8192 + g] = q4_silu(dot(w, s));
    }
    st[g] = s.y;
    st[8192 + g] = s.z;
    st[16384 + g] = s.w;
}
// a、b、la、β 都是 [token][64] 的前、後 32 個。grid：(32, token) 個執行緒
kernel void q4_gdn_gate(device const float *ab [[buffer(0)]], device const float *aneg [[buffer(1)]], device const float *dtb [[buffer(2)]],
                        device float *gab [[buffer(3)]], uint2 i [[thread_position_in_grid]]) {
    const float xa = ab[i.y * 64 + i.x] + dtb[i.x];
    // softplus = log(1 + e^x)。e ≤ 1 時 1 + e 會丟掉 e 的低位：改用 2·atanh(z)、z = e / (2 + e) ≤ 1/3 的級數（MSL 沒有 log1p）
    const float e = exp(min(xa, 20.0f)), z = e / (2.0f + e), z2 = z * z;
    const float ser = 2.0f * z * (1.0f + z2 * (1.0f / 3 + z2 * (1.0f / 5 + z2 * (1.0f / 7 + z2 * (1.0f / 9 + z2 * (1.0f / 11 + z2 / 13))))));
    const float spl = xa > 20.0f ? xa : e <= 1.0f ? ser : log(1.0f + e);
    gab[i.y * 64 + i.x] = aneg[i.x] * spl;
    gab[i.y * 64 + 32 + i.x] = q4_sigm(ab[i.y * 64 + 32 + i.x]);
}
// S [32][128 (dk)][128 (dv)]，就地更新。一個 threadgroup 管一個 value head 的 32 欄，SIMD group 4 欄，lane 4 列（狀態整步都在暫存器）。
// grid：(32, 4) × 256
kernel void q4_gdn_step(device const float *cv [[buffer(0)]], device const float *gab [[buffer(1)]], device float *S [[buffer(2)]],
                        device float *o [[buffer(3)]], constant uint &n [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const uint hv = tg.x, hk = hv >> 1, c0 = tg.y * 32 + sg * 4;
    device float *Sh = S + (ulong)hv * 16384 + lane * 512 + c0;
    float4 s[4];
#pragma unroll
    for (uint i = 0; i < 4; i++) s[i] = *(device const float4 *)(Sh + i * 128);
    for (uint t = 0; t < n; t++) {
        device const float *ct = cv + (ulong)t * 8192;
        float4 q = ((device const float4 *)(ct + hk * 128))[lane], k = ((device const float4 *)(ct + 2048 + hk * 128))[lane];
        const float2 nn = simd_sum(float2(dot(q, q), dot(k, k)));
        q *= rsqrt(nn.x + Q4_EPS) * 0.08838834764831845f;
        k *= rsqrt(nn.y + Q4_EPS);
        const float dec = exp(gab[t * 64 + hv]), be = gab[t * 64 + 32 + hv];
        float4 m = 0;
#pragma unroll
        for (uint i = 0; i < 4; i++) {
            s[i] *= dec;
            m = fma(s[i], float4(k[i]), m);
        }
        const float4 d = be * (*(device const float4 *)(ct + 4096 + hv * 128 + c0) - simd_sum(m));
        float4 y = 0;
#pragma unroll
        for (uint i = 0; i < 4; i++) {
            s[i] = fma(float4(k[i]), d, s[i]);
            y = fma(s[i], float4(q[i]), y);
        }
        y = simd_sum(y);
        if (lane == 0) *(device float4 *)(o + (ulong)t * 4096 + hv * 128 + c0) = y;
    }
#pragma unroll
    for (uint i = 0; i < 4; i++) *(device float4 *)(Sh + i * 128) = s[i];
}
// 一個 SIMD group 一個 head；gy 可以等於 o。grid：(4, token) × 256
kernel void q4_gdn_out(device const float *o [[buffer(0)]], device const float *z [[buffer(1)]], device const float4 *nw [[buffer(2)]],
                       device float *gy [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    const ulong b = (ulong)tg.y * 4096 + (tg.x * 8 + sg) * 128;
    const float4 v = ((device const float4 *)(o + b))[lane];
    const float r = rsqrt(simd_sum(dot(v, v)) / 128 + Q4_EPS);
    ((device float4 *)(gy + b))[lane] = v * r * nw[lane] / (1.0f + exp(-((device const float4 *)(z + b))[lane]));
}
