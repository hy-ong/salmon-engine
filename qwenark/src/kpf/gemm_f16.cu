// qwenark kpf：F16 GEMM（GGUF 現場解碼）的實體化與型別分派。kernel 本體在 gemm.cuh。
#include "gemm.cuh"
#include "gemm_rb.cuh"

#ifndef KG_KBYF
#define KG_KBYF 64
#endif
#ifndef KG_F16RB
#define KG_F16RB 1 // 1：B 在暫存器的版本（gemm_rb.cuh）
#endif
namespace kgemm {
// 回傳 cudaError，KPF_ETYPE = 不支援的型別
int run_f16(int type, int bm, cudaStream_t s, const P &p) {
#define KG_T(TY)                                                                                                                      \
    case TY:                                                                                                                          \
        if (KG_F16RB) return bm == 128 ? launch_rb<TY, 128>(s, p) : launch_rb<TY, 64>(s, p);                                          \
        return bm == 128 ? launch<KPF_GF_F16, TY, 128, KG_KBYF>(s, p) : launch<KPF_GF_F16, TY, 64, KG_KBYF>(s, p);
    switch (type) {
        KG_T(1) KG_T(30) KG_T(7) KG_T(8) KG_T(12) KG_T(13) KG_T(14) KG_T(18) KG_T(20) KG_T(21) KG_T(22) KG_T(23) KG_T(42) KG_T(208)
    default: return KPF_ETYPE;
    }
#undef KG_T
}
// F16 每步幾個值、raw 段的設定（RAW = 0 時 spr / cb 不用）
int f16_rbk() { return KG_F16RB; }
int f16_kstep() { return KG_F16RB ? 64 : KG_KBYF / 2; }
int f16_raw() { return KG_F16RB ? 0 : Cfg<KPF_GF_F16, 14, 128, KG_KBYF>::RAW; }
int f16_ns() { return Cfg<KPF_GF_F16, 14, 128, KG_KBYF>::NS; }
// 型別的預設 raw 段值數（0 = 不支援）、每塊值數
int raw_k(int type, int *qb) {
#define KG_T(TY)                                                                                                                      \
    case TY: *qb = RawT<TY>::QB; return RawT<TY>::RAWK;
    switch (type) {
        KG_T(1) KG_T(30) KG_T(7) KG_T(8) KG_T(12) KG_T(13) KG_T(14) KG_T(18) KG_T(20) KG_T(21) KG_T(22) KG_T(23) KG_T(42) KG_T(208)
    default: return 0;
    }
#undef KG_T
}
} // namespace kgemm
