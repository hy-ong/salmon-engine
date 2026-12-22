// qwenark kpf：影子權重的 GEMM（INT8 / FP8 / NVFP4 / MXFP4，與 FP16 影子）的實體化。kernel 本體在 gemm.cuh。
#include "gemm.cuh"

#ifndef KG_KBYL
#define KG_KBYL 64
#endif
namespace kgemm {
// kby：每步每列位元組（64 或 KG_KBYL）
int run_lp(int fmt, int bm, int kby, cudaStream_t s, const P &p) {
#define KG_F(F)                                                                                                                       \
    case F:                                                                                                                           \
        if (kby == KG_KBYL) return bm == 128 ? launch<F, 0, 128, KG_KBYL>(s, p) : launch<F, 0, 64, KG_KBYL>(s, p);                    \
        return bm == 128 ? launch<F, 0, 128, 64>(s, p) : launch<F, 0, 64, 64>(s, p);
    switch (fmt) {
        KG_F(KPF_GF_I8) KG_F(KPF_GF_E4M3) KG_F(KPF_GF_NVF4) KG_F(KPF_GF_MXF4) KG_F(F16S)
    default: return KPF_EARG;
    }
#undef KG_F
}
int lp_kby() { return KG_KBYL; }
} // namespace kgemm
