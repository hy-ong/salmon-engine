// Qwen4 的 hyper-connection（BF16 權重、原始基底；同 CUDA 後端 hc_bf16.cu 的數學）。前面接 q4_base.metal 與 q4_dense.metal（q4_js）。
//   h' = h + out·js（js[s] = 2σ(raw[s] / 4)，raw 是上一個 HC 的 inject 輸出）
//   hn = h' · rsqrt(mean(h'²) + eps) · norm（每條流各自的 RMS）
//   [t 256 | raw_out 4] = down_inject [260][8192] · hn；d = silu(t / 4)；u = up [8192][256] · d；x[i] = Σ_s σ(u[s][i])·hn[s][i] / 4
// decode：q4_hc_down → q4_hc_up（兩個 dispatch；每個 threadgroup 自己重算 hn，省一次同步）
// prefill：q4_hc_pre → GEMM（hn · down_inject）→ q4_hc_mid → GEMM（d · up）→ q4_hc_mix；GEMM 在 q4_mm.metal
struct q4_hc_args {
    uint apply;  // 1：先套用延後的殘差（out、raw_in），並由 q4_hc_up / q4_hc_pre 寫回 h
    uint inject; // 1：寫 raw_out（最後的 mixer 是 0）
};

// grid：(inject ? 33 : 32, 4 條流, token) × 256。x < 32：down 的 8 列；x = 32：inject 的 4 列。
// SIMD group w 管這條流的第 w 段 256 欄；lane = sub·8 + 列，各 64 欄
kernel void q4_hc_down(device const float *h [[buffer(0)]], device const float *out [[buffer(1)]], device const float *raw [[buffer(2)]],
                       device const float *norm [[buffer(3)]], device const bfloat *Wdi [[buffer(4)]],
                       device float *part [[buffer(5)]], // [token][4 流][260]
                       device float *rstd [[buffer(6)]], // [token][4]
                       constant q4_hc_args &a [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float4 hn[512];
    threadgroup float red[8][8], ssr[8];
    const uint s = tg.y;
    const ulong t = tg.z;
    device const float4 *hs = (device const float4 *)(h + t * 8192 + s * 2048);
    float4 v[2];
    const float js = a.apply ? q4_js(raw[t * 4 + s]) : 0.0f;
#pragma unroll
    for (uint j = 0; j < 2; j++) {
        const uint c = sg * 64 + j * 32 + lane;
        v[j] = hs[c];
        if (a.apply) v[j] = fma(((device const float4 *)(out + t * 2048))[c], float4(js), v[j]);
    }
    const float ss = simd_sum(dot(v[0], v[0]) + dot(v[1], v[1]));
    if (lane == 0) ssr[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0;
#pragma unroll
    for (uint k = 0; k < 8; k++) tot += ssr[k];
    const float r = rsqrt(tot / 2048 + Q4_EPS);
    if (tg.x == 0 && tid == 0) rstd[t * 4 + s] = r;
#pragma unroll
    for (uint j = 0; j < 2; j++) {
        const uint c = sg * 64 + j * 32 + lane;
        hn[c] = v[j] * r * ((device const float4 *)(norm + s * 2048))[c];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup); // 下面只讀自己這個 SIMD group 寫的 256 欄
    const uint row = lane & 7, sub = lane >> 3, nr = tg.x == 32 ? 4 : 8;
    float p = 0;
    if (row < nr) {
        device const bfloat4 *w = (device const bfloat4 *)(Wdi + (ulong)(tg.x * 8 + row) * 8192 + s * 2048) + sg * 64 + sub * 16;
#pragma unroll
        for (uint k = 0; k < 16; k++) p += dot(float4(w[k]), hn[sg * 64 + sub * 16 + k]);
    }
    p += simd_shuffle_xor(p, 8);
    p += simd_shuffle_xor(p, 16);
    if (sub == 0) red[sg][row] = p;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < nr) {
        float q = 0;
#pragma unroll
        for (uint k = 0; k < 8; k++) q += red[k][tid];
        part[(t * 4 + s) * 260 + tg.x * 8 + tid] = q;
    }
}
// grid：(128, token) × 256：16 個 i × 4 條流。SIMD group w：流 w / 2 的 8 個 i；lane = sub·8 + 列
kernel void q4_hc_up(device float *h [[buffer(0)]], device const float *out [[buffer(1)]], device const float *raw [[buffer(2)]],
                     device const float *norm [[buffer(3)]], device const bfloat *Wu [[buffer(4)]], device const float *part [[buffer(5)]],
                     device const float *rstd [[buffer(6)]], constant q4_hc_args &a [[buffer(7)]],
                     device float *raw_out [[buffer(8)]], // [token][4]，不能等於 raw
                     device float *x [[buffer(9)]],       // [token][2048]
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float d[256], ms[4][16];
    const ulong t = tg.y;
    device const float *pt = part + t * 1040;
    const float v = pt[tid] + pt[260 + tid] + pt[520 + tid] + pt[780 + tid];
    d[tid] = q4_silu(v * 0.25f);
    if (a.inject && tg.x == 0 && tid < 4) raw_out[t * 4 + tid] = pt[256 + tid] + pt[516 + tid] + pt[776 + tid] + pt[1036 + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint s = sg >> 1, ii = (sg & 1) * 8 + (lane & 7), sub = lane >> 3, i = tg.x * 16 + ii;
    device const bfloat4 *w = (device const bfloat4 *)(Wu + (ulong)(s * 2048 + i) * 256) + sub * 16;
    threadgroup const float4 *d4 = (threadgroup const float4 *)d + sub * 16;
    float u = 0;
#pragma unroll
    for (uint k = 0; k < 16; k++) u += dot(float4(w[k]), d4[k]);
    u += simd_shuffle_xor(u, 8);
    u += simd_shuffle_xor(u, 16);
    if (sub == 0) {
        device float *hp = h + t * 8192 + s * 2048 + i;
        float hv = *hp;
        if (a.apply) {
            hv = fma(out[t * 2048 + i], q4_js(raw[t * 4 + s]), hv);
            *hp = hv;
        }
        ms[s][ii] = q4_sigm(u) * (hv * rstd[t * 4 + s] * norm[s * 2048 + i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 16) x[t * 2048 + tg.x * 16 + tid] = (ms[0][tid] + ms[1][tid] + ms[2][tid] + ms[3][tid]) * 0.25f;
}

// ---- prefill。hn、d 存 FP16 給 GEMM（RMS 正規化之後的值，不需要另外的 scale）
// grid：(4 條流, token) × 256
kernel void q4_hc_pre(device float *h [[buffer(0)]], device const float *out [[buffer(1)]], device const float *raw [[buffer(2)]],
                      device const float *norm [[buffer(3)]], device half *hn [[buffer(4)]], constant q4_hc_args &a [[buffer(5)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tmp[32];
    const uint s = tg.x;
    const ulong t = tg.y;
    device float4 *hs = (device float4 *)(h + t * 8192 + s * 2048);
    const float js = a.apply ? q4_js(raw[t * 4 + s]) : 0.0f;
    float4 v[2];
#pragma unroll
    for (uint j = 0; j < 2; j++) {
        const uint c = j * 256 + tid;
        v[j] = hs[c];
        if (a.apply) {
            v[j] = fma(((device const float4 *)(out + t * 2048))[c], float4(js), v[j]);
            hs[c] = v[j];
        }
    }
    const float r = rsqrt(q4_block_sum(dot(v[0], v[0]) + dot(v[1], v[1]), tmp, tid, 256) / 2048 + Q4_EPS);
#pragma unroll
    for (uint j = 0; j < 2; j++)
        ((device half4 *)(hn + t * 8192 + s * 2048))[j * 256 + tid] = half4(v[j] * r * ((device const float4 *)(norm + s * 2048))[j * 256 + tid]);
}
// tr [token][ldt]：[t 256 | raw 4]。grid：(260, token) 個執行緒（mixer 是 256）
kernel void q4_hc_mid(device const float *tr [[buffer(0)]], device half *d [[buffer(1)]], device float *raw_out [[buffer(2)]],
                      constant uint &ldt [[buffer(3)]], uint2 i [[thread_position_in_grid]]) {
    const float v = tr[(ulong)i.y * ldt + i.x];
    if (i.x < 256) d[(ulong)i.y * 256 + i.x] = half(q4_silu(v * 0.25f));
    else raw_out[(ulong)i.y * 4 + i.x - 256] = v;
}
// grid：(512, token) 個執行緒
kernel void q4_hc_mix(device const half4 *hn [[buffer(0)]], device const float4 *u [[buffer(1)]], device float4 *x [[buffer(2)]],
                      uint2 i [[thread_position_in_grid]]) {
    float4 a = 0;
#pragma unroll
    for (uint s = 0; s < 4; s++) {
        const ulong o = (ulong)i.y * 2048 + s * 512 + i.x;
        a += float4(hn[o]) / (1.0f + exp(-u[o]));
    }
    x[(ulong)i.y * 512 + i.x] = a * 0.25f;
}
