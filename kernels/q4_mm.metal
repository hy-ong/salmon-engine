// Qwen4 prefill 的矩陣乘法 Y [T][N] = X [T][K] · Wᵀ（W：Q8_0 或 BF16），用 Metal 4 的 tensor 運算（M5 走 GPU 的矩陣單元）。
// 前面接 q4_base.metal。
//   q4_mm_in     ：FP32 的 x → FP16 的 X 與每列的 scale（X = x / max|x|，不會溢位；y 再乘回來）；GU 版的輸入先算 silu(g)·u
//   q4_mm_q8 / _bf        ：dense
//   q4_moe_mm_gu / _dn    ：routed expert（列已依 expert 分組，見 q4_moe.metal 的 q4_moe_sort）
// 一個 threadgroup 64 列 × 64 欄；K 每 64 個一段：把權重解成 FP16 放進 threadgroup memory，再累加進 FP32（同 qmm.metal 的作法與尺寸）。
// FP16 的捨入：X、W 各 2^-12 相對誤差（隨機），權重本身的 Q8_0 量化誤差比它大一個數量級以上
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

struct q4_mm_args {
    uint T, N, K, ldy;
    uint flags;   // 1：y += 結果、2：結果乘 scale[t]（同 q4_mv_args）、4：X 有每列的 scale sx
    uint pad;
    ulong stride; // MoE：一個 expert 的權重間距（位元組）
};
// 一列一個 threadgroup，K 是 4 的倍數、≤ 4096。grid：T × 256
#define Q4_MM_IN(NAME, SILU)                                                                                                      \
    kernel void NAME(device const float4 *x [[buffer(0)]], device const float4 *u [[buffer(1)]], device half4 *X [[buffer(2)]],  \
                     device float *sx [[buffer(3)]], constant uint &K [[buffer(4)]], uint t [[threadgroup_position_in_grid]],     \
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {                      \
        threadgroup float tmp[8];                                                                                                 \
        const uint n4 = K / 4;                                                                                                    \
        float4 v[4];                                                                                                              \
        float m = 0;                                                                                                              \
        for (uint j = 0; j < 4; j++) {                                                                                            \
            const uint i = j * 256 + tid;                                                                                         \
            v[j] = i < n4 ? x[(ulong)t * n4 + i] : float4(0);                                                                     \
            if (SILU && i < n4) v[j] = v[j] / (1.0f + exp(-v[j])) * u[(ulong)t * n4 + i];                                         \
            const float4 f = fabs(v[j]);                                                                                          \
            m = max(m, max(max(f.x, f.y), max(f.z, f.w)));                                                                        \
        }                                                                                                                         \
        m = simd_max(m);                                                                                                          \
        if ((tid & 31) == 0) tmp[sg] = m;                                                                                         \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                                                          \
        for (uint j = 0; j < 8; j++) m = max(m, tmp[j]);                                                                          \
        const float inv = m > 0 ? 1.0f / m : 0.0f;                                                                                \
        for (uint j = 0; j < 4; j++) {                                                                                            \
            const uint i = j * 256 + tid;                                                                                         \
            if (i < n4) X[(ulong)t * n4 + i] = half4(v[j] * inv);                                                                 \
        }                                                                                                                         \
        if (tid == 0) sx[t] = m;                                                                                                  \
    }
Q4_MM_IN(q4_mm_in, false)
Q4_MM_IN(q4_mm_in_silu, true)

// 權重第 n0 列起 64 列、第 k0 個起 64 個值 → FP16。每個執行緒一次 32 個值（一個 Q8_0 區塊）
template <bool Q8> inline void q4_mm_fill(device const uchar *W, uint n0, uint N, uint K, uint k0, threadgroup half *Wt, uint tid) {
    const uint n = n0 + (tid >> 1), seg = k0 / 32 + (tid & 1);
    threadgroup half4 *d = (threadgroup half4 *)(Wt + tid * 32);
    if (n >= N) {
#pragma unroll
        for (uint i = 0; i < 8; i++) d[i] = 0;
    } else if (Q8) {
        device const uchar *b = W + (ulong)n * (K / 32 * 34) + seg * 34;
        const float s = float(*(device const half *)b);
        device const packed_ushort4 *q = (device const packed_ushort4 *)(b + 2);
#pragma unroll
        for (uint i = 0; i < 4; i++) {
            const uint2 w = as_type<uint2>(ushort4(q[i]));
            d[2 * i] = half4(s * float4(as_type<char4>(w.x)));
            d[2 * i + 1] = half4(s * float4(as_type<char4>(w.y)));
        }
    } else {
        device const bfloat4 *q = (device const bfloat4 *)(W + ((ulong)n * K + seg * 32) * 2);
#pragma unroll
        for (uint i = 0; i < 8; i++) d[i] = half4(float4(q[i]));
    }
}
using q4_T2 = dextents<int32_t, 2>;
constant constexpr auto Q4_MMD = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);

// X 的 buffer 要有補到 64 的倍數的列數（多的列讀得到、不寫出）
template <bool Q8>
kernel void q4_mm(device half *X [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *Y [[buffer(2)]],
                  constant q4_mm_args &a [[buffer(3)]], device const float *sx [[buffer(4)]], device const float *scale [[buffer(5)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Wt[64 * 64];
    const uint n0 = tg.x * 64, m0 = tg.y * 64;
    tensor<device half, q4_T2, tensor_inline> tX(X, q4_T2(a.K, (a.T + 63) / 64 * 64));
    tensor<threadgroup half, q4_T2, tensor_inline> tW(Wt, q4_T2(64, 64));
    matmul2d<Q4_MMD, execution_simdgroups<4>> op;
    auto x0 = tX.slice(0, m0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(x0), decltype(tW), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;
    for (uint k0 = 0; k0 < a.K; k0 += 64) {
        q4_mm_fill<Q8>(W, n0, a.N, a.K, k0, Wt, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto xs = tX.slice(k0, m0);
        op.run(xs, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) {
            auto ix = acc.get_multidimensional_index(i);
            const uint n = n0 + ix[0], m = m0 + ix[1];
            if (n >= a.N || m >= a.T) continue;
            float v = acc[i];
            if (a.flags & 4u) v *= sx[m];
            if (a.flags & 2u) v *= scale[m];
            device float *y = Y + (ulong)m * a.ldy + n;
            *y = (a.flags & 1u) ? *y + v : v;
        }
}
// grid：(ceil(N / 64), ceil(T / 64)) × 128
template [[host_name("q4_mm_q8")]] kernel void q4_mm<true>(device half *, device const uchar *, device float *, constant q4_mm_args &,
                                                           device const float *, device const float *, uint2, uint);
template [[host_name("q4_mm_bf")]] kernel void q4_mm<false>(device half *, device const uchar *, device float *, constant q4_mm_args &,
                                                            device const float *, device const float *, uint2, uint);

// routed expert：tiles[tg.y] = {expert, 起始列, 結束列}（起始 = 結束：沒用到，直接返回）。X 的列數要多留 64 列（最後一塊讀得到、不寫出）。
// _gu：Y [P][512] = silu(gate)·up；_dn：Y [P][2048]。都是 FP32（gu 的輸出再過 q4_mm_in 給 dn）
// grid：(N / 64, P / 64 + 256) × 128
kernel void q4_moe_mm_gu(device half *X [[buffer(0)]], device const uchar *Wg [[buffer(1)]], device const uchar *Wu [[buffer(2)]],
                         device float *Y [[buffer(3)]], constant q4_mm_args &a [[buffer(4)]], device const float *sx [[buffer(5)]],
                         device const uint4 *tiles [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Wt[64 * 64], Wt2[64 * 64];
    const uint4 tl = tiles[tg.y];
    if (tl.z <= tl.y) return;
    const uint n0 = tg.x * 64, m0 = tl.y;
    Wg += tl.x * a.stride;
    Wu += tl.x * a.stride;
    tensor<device half, q4_T2, tensor_inline> tX(X, q4_T2(a.K, a.T + 64));
    tensor<threadgroup half, q4_T2, tensor_inline> tW(Wt, q4_T2(64, 64)), tW2(Wt2, q4_T2(64, 64));
    matmul2d<Q4_MMD, execution_simdgroups<4>> op;
    auto x0 = tX.slice(0, m0);
    auto g = op.get_destination_cooperative_tensor<decltype(x0), decltype(tW), float>();
    auto u = op.get_destination_cooperative_tensor<decltype(x0), decltype(tW), float>();
#pragma unroll
    for (uint16_t i = 0; i < g.get_capacity(); ++i)
        if (g.is_valid_element(i)) { g[i] = 0; u[i] = 0; }
    for (uint k0 = 0; k0 < a.K; k0 += 64) {
        q4_mm_fill<true>(Wg, n0, a.N, a.K, k0, Wt, tid);
        q4_mm_fill<true>(Wu, n0, a.N, a.K, k0, Wt2, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto xs = tX.slice(k0, m0);
        op.run(xs, tW, g);
        op.run(xs, tW2, u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (uint16_t i = 0; i < g.get_capacity(); ++i)
        if (g.is_valid_element(i)) {
            auto ix = g.get_multidimensional_index(i);
            const uint n = n0 + ix[0], m = m0 + ix[1];
            if (m < tl.z && n < a.N) Y[(ulong)m * a.ldy + n] = q4_silu(g[i] * sx[m]) * (u[i] * sx[m]);
        }
}
kernel void q4_moe_mm_dn(device half *X [[buffer(0)]], device const uchar *W [[buffer(1)]], device float *Y [[buffer(3)]],
                         constant q4_mm_args &a [[buffer(4)]], device const float *sx [[buffer(5)]], device const uint4 *tiles [[buffer(6)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup half Wt[64 * 64];
    const uint4 tl = tiles[tg.y];
    if (tl.z <= tl.y) return;
    const uint n0 = tg.x * 64, m0 = tl.y;
    W += tl.x * a.stride;
    tensor<device half, q4_T2, tensor_inline> tX(X, q4_T2(a.K, a.T + 64));
    tensor<threadgroup half, q4_T2, tensor_inline> tW(Wt, q4_T2(64, 64));
    matmul2d<Q4_MMD, execution_simdgroups<4>> op;
    auto x0 = tX.slice(0, m0);
    auto acc = op.get_destination_cooperative_tensor<decltype(x0), decltype(tW), float>();
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) acc[i] = 0;
    for (uint k0 = 0; k0 < a.K; k0 += 64) {
        q4_mm_fill<true>(W, n0, a.N, a.K, k0, Wt, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto xs = tX.slice(k0, m0);
        op.run(xs, tW, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
#pragma unroll
    for (uint16_t i = 0; i < acc.get_capacity(); ++i)
        if (acc.is_valid_element(i)) {
            auto ix = acc.get_multidimensional_index(i);
            const uint n = n0 + ix[0], m = m0 + ix[1];
            if (m < tl.z && n < a.N) Y[(ulong)m * a.ldy + n] = acc[i] * sx[m];
        }
}
