// Qwen4 的 PLE（只有第 1 層；同 CUDA 後端 ple.cu 的數學，GGUF 的原始基底：不做 FWHT）。前面接 q4_base.metal。
//   q4_ple_gather：n-gram 雜湊 + 查表（Q8_0，一列 128 維 136 B）→ e [token][2048]
//   （key = key_proj · e、value = value_proj · e 走 q4_dense 的 q4_q8_mv）
//   q4_ple_gate  ：g[s] = Σ rms(key)·nk · rms(h)·nq / √D → sqrt(|g|)·sign(g)；gated = σ(g)·value；cn = rms(gated)·nc；h += gated
//   q4_ple_conv  ：h += silu(conv1d(cn；kernel 4、dilation 3，狀態 [9][8192]））
struct q4_ple_args {
    ulong mult[3], off[16], size[16], nrows;
    int eos;
    uint pos; // 第 0 個 token 的位置；位置 p 的 token 在 hist[p + 2]（前面兩個是 EOS）
};
// 一個執行緒一個區塊。grid：(64, token) 個執行緒
kernel void q4_ple_gather(device const uchar *tab [[buffer(0)]], device const int *hist [[buffer(1)]], device float *e [[buffer(2)]],
                          constant q4_ple_args &a [[buffer(3)]], uint2 i [[thread_position_in_grid]]) {
    const uint h = i.x >> 2, p = a.pos + i.y + 2;
    const long eos = a.eos, t0 = hist[p], t1 = hist[p - 1], t2 = hist[p - 2];
    // 中間有 EOS 就切斷：那個位置（與更早的）當成 EOS。head 0–7 bigram、8–15 trigram
    const long s2 = (t1 != eos && t2 != eos) ? t2 : eos;
    ulong mixed = (ulong)t0 * a.mult[0] ^ (ulong)t1 * a.mult[1];
    if (h >= 8) mixed ^= (ulong)s2 * a.mult[2];
    ulong row = mixed % a.size[h] + a.off[h];
    if (row >= a.nrows) row = 0;
    device const uchar *b = tab + row * 136 + (i.x & 3) * 34;
    const float d = float(*(device const half *)b);
    for (uint j = 0; j < 32; j++) e[(ulong)i.y * 2048 + i.x * 32 + j] = d * float(((device const char *)b)[2 + j]);
}
// grid：(4 條流, token) × 256
kernel void q4_ple_gate(device float *h [[buffer(0)]], device const float *key [[buffer(1)]], device const float *val [[buffer(2)]],
                        device const float *nk [[buffer(3)]], device const float *nq [[buffer(4)]], device const float *nc [[buffer(5)]],
                        device float *cn [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float tmp[32];
    const ulong s0 = tg.x * 2048, o = (ulong)tg.y * 8192 + s0;
    float4 k[2], q[2], v[2];
    float sk = 0, sq = 0, dt = 0, sv = 0;
#pragma unroll
    for (uint j = 0; j < 2; j++) {
        const uint c = j * 256 + tid;
        k[j] = ((device const float4 *)(key + o))[c];
        q[j] = ((device const float4 *)(h + o))[c];
        v[j] = ((device const float4 *)(val + (ulong)tg.y * 2048))[c];
        sk += dot(k[j], k[j]);
        sq += dot(q[j], q[j]);
        sv += dot(v[j], v[j]);
        dt += dot(k[j] * ((device const float4 *)(nk + s0))[c], q[j] * ((device const float4 *)(nq + s0))[c]);
    }
    // 四個和都不依賴彼此（rms 的倒數可以提到 Σ 外面、gated 的平方和 = σ(g)²·Σv²）：一次同步算完
    sk = simd_sum(sk); sq = simd_sum(sq); dt = simd_sum(dt); sv = simd_sum(sv);
    threadgroup float4 *red = (threadgroup float4 *)tmp;
    if ((tid & 31) == 0) red[tid >> 5] = float4(sk, sq, dt, sv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 r = 0;
#pragma unroll
    for (uint j = 0; j < 8; j++) r += red[j];
    float g = r.z * rsqrt(r.x / 2048 + Q4_EPS) * rsqrt(r.y / 2048 + Q4_EPS) * rsqrt(2048.0f);
    g = sqrt(max(fabs(g), 1e-6f)) * sign(g);
    const float sg = q4_sigm(g), rc = sg * rsqrt(sg * sg * r.w / 2048 + Q4_EPS);
#pragma unroll
    for (uint j = 0; j < 2; j++) {
        const uint c = j * 256 + tid;
        ((device float4 *)(cn + o))[c] = v[j] * rc * ((device const float4 *)(nc + s0))[c];
        ((device float4 *)(h + o))[c] = q[j] + v[j] * sg;
    }
}
// 狀態 st [9][8192]（舊的在前）。一個執行緒一個通道，依序做 n 個 token。grid：8192 個執行緒
kernel void q4_ple_conv(device float *h [[buffer(0)]], device const float *cn [[buffer(1)]], device const float4 *cw [[buffer(2)]],
                        device float *st [[buffer(3)]], constant uint &n [[buffer(4)]], uint c [[thread_position_in_grid]]) {
    const float4 w = cw[c];
    float s[9];
#pragma unroll
    for (uint q = 0; q < 9; q++) s[q] = st[q * 8192 + c];
    for (uint t = 0; t < n; t++) {
        const float x = cn[(ulong)t * 8192 + c];
        h[(ulong)t * 8192 + c] += q4_silu(dot(w, float4(s[0], s[3], s[6], x)));
#pragma unroll
        for (uint q = 0; q < 8; q++) s[q] = s[q + 1];
        s[8] = x;
    }
#pragma unroll
    for (uint q = 0; q < 9; q++) st[q * 8192 + c] = s[q];
}
