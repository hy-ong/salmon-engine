// kops：PLE 查表的本體（同 ple_cpu.c 的 ng_row / do_unit + FWHT-128，逐位元相同）。ple.cu 與 kpf/pfms.cu（多序列 prefill）共用
#pragma once
#include "common.cuh"

namespace kops {

// grid：nb × 16 個 warp（warp h = 第 h 個 head 的 128 維，lane 4 個值）。
// RAW（GGUF：key / value 是原始基底的 Q8_0）：不做 FWHT，e 原值寫進 dst，eq 不是 NULL 時同時量化（第 z 列，K = D）。RAW = false 的實例（官方路徑）不受影響
template <bool RAW = false>
__device__ __forceinline__ void ple_gather_body(const kops_ple_tab &t, size_t rowb, const int32_t *hist, const int32_t *pos_p, float *dst, int z,
                                                bool ed, const kops_qx &eq = kops_qx{}) {
    gdep_wait_go(ed);
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31, p = *pos_p + z + 2;
    const int64_t eos = t.eos, t0 = hist[p], t1 = hist[p - 1], t2 = hist[p - 2];
    const int64_t s1 = t1 != eos ? t1 : eos, s2 = (t1 != eos && t2 != eos) ? t2 : eos;
    uint64_t mixed = (uint64_t)t0 * (uint64_t)t.mult[0] ^ (uint64_t)s1 * (uint64_t)t.mult[1];
    if (h >= 8) mixed ^= (uint64_t)s2 * (uint64_t)t.mult[2];
    uint64_t row = mixed % (uint64_t)t.size[h] + (uint64_t)t.off[h];
    if (row >= t.nrows) row = 0;
    const uint8_t *r = t.tab + row * rowb;
    float v[4];
    if (t.fmt == KOPS_BF16) { // 8 位元組（表的起點 16 位元組對齊，列 256 位元組）
        const uint2 b = *(const uint2 *)(r + lane * 8);
        v[0] = bf_lo(b.x); v[1] = bf_hi(b.x); v[2] = bf_lo(b.y); v[3] = bf_hi(b.y);
    } else { // Q8_0：一塊 34 位元組（d f16、32 個 int8）；列 136 位元組不一定對齊，逐位元組讀
        const uint8_t *b = r + (lane >> 3) * 34;
        const float d = __half2float(__ushort_as_half((uint16_t)(b[0] | (b[1] << 8))));
#pragma unroll
        for (int j = 0; j < 4; j++) v[j] = __fmul_rn(d, (float)(int8_t)b[2 + (lane & 7) * 4 + j]);
    }
    if constexpr (RAW) {
        const size_t o = (size_t)z * KOPS_D + h * KOPS_PLE_DIM + lane * 4;
        *(float4 *)(dst + o) = make_float4(v[0], v[1], v[2], v[3]);
        if (eq.xs) qx_put4(eq, v, lane, o);
        return;
    }
    fwht128_warp(v, lane);
    *(float4 *)(dst + (size_t)z * KOPS_D + h * KOPS_PLE_DIM + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
}

} // namespace kops
