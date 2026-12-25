// kpf_gdn.h：Gated DeltaNet prefill（Qwen4：30 層，32 個 value head、16 個 key head），一段 T 個 token = kops_gdn_in + kops_gdn_step 逐 token 的語意（src/cuda/kops/gdn.cu）。
// chunked WY 表示法，chunk 64（從這段的第 0 個 token 起算），FP16 mma.sync / FP32 累加；狀態留在暫存器裡，整段一個 kernel。
// 一個 value head 一個 block（每個序列 32 個 block × 256 執行緒），依序跑完所有 chunk；另一個小 kernel 更新 conv 狀態。分段版見 kpf_gdn_sp。
// 多個序列（各自的狀態、各自從第 0 個 token 起）同一次 launch（grid = 32 × 序列數），每個序列的結果跟分開 launch 逐位元相同。
//
// 每個 chunk（γ_i = Π_{j≤i} e^{la_j}、塊內前綴和 G）：
//   L_ij = β_i (k_i·k_j) e^{G_i−G_j}（j < i）、X = (I + L)⁻¹（FP32，16×16 分塊）、A_ij = (q_i·k_j) e^{G_i−G_j}（j ≤ i）
//   R = diag(β)(V − diag(γ) K S)、Δ = X R、O = diag(γ) Q S + A Δ、S ← γ_C S + (diag(γ_C/γ) K)ᵀ Δ
// 與位置無關（沒有 pos0 參數）：上一段（或 decode）留下的 S / conv_st 就是全部的歷史。
#pragma once
#include "kpf.h"
#include "kops/kops.h" // kops_w

#ifdef __cplusplus
extern "C" {
#endif

enum {
    KPF_GDN_GY16 = 1, // （不支援：gy 要 FP32，kernel 把每個 chunk 的 V 暫放在 gy；給了回 KPF_EARG）
    KPF_GDN_IN16 = 2, // qkv、z 是 FP16（GEMM 的 epilogue 直接寫 FP16 時；讀取量減半）。conv_st 仍是 FP32
    KPF_GDN_QNR = 4,  // qo 不做 FWHT（GGUF：out_proj 是原始基底的 Q8_0）：gy 原值直接量化（算式同 kpf_q4_qa，逐位元相同）
};
// qkv [T][8192]（q 2048、k 2048、v 4096，列距 8192）、z [T][4096]：FP32（或 FP16，見 flags）；a / b [T][ldab] FP32（用第 0…31 欄）。
// conv_w（[8192][4]）、A_neg [32] F32、dt_bias [32]、norm_w [128]：kops_w（F32 / BF16 / F16）。value head h 用 key head h >> 1。
// conv_st [3][8192]（舊的在前）與 S [32][128 dk][128 dv] FP32：就地更新成這段最後一個 token 之後的狀態（格式同 kops）。
// gy [T][4096] FP32 = rmsnorm(o)·norm_w·sigmoid(z)（沒有 FWHT：out_proj 是 S8_K 時呼叫端另做 kops_fwht128）。
// 精度：會影響狀態的乘積拆成 FP16 hi / lo 三次 mma（見 gdn.cu），與 kops 的逐 token FP32 遞迴相近。
// qo 不是 NULL 時另把 FWHT-128(gy) 量化成 out_proj 的 activation 寫到 qo（kpf_q4_qa 的版面；算式同 kops_fwht128 + kpf_q4_qa，逐位元相同；q1、q2 [T][4096]、
// sc [T][64] 的 float2，指到這段第 0 列）。同一批（一次 launch）的序列都有 qo 時 gy 不讀不寫（V 留在暫存器、y 經 shared 直接量化）；
// 有任何一個序列沒有 qo 時照舊：gy 照寫（kernel 拿它暫放 V）。
// 1 ≤ T ≤ KPF_TMAX；qkv、z、conv_st、S、gy 要 16 位元組對齊。不需要暫存（kpf_gdn_ws_bytes = 0）。兩個 kernel，可以放進 CUDA Graph。
// 段中檢查點（prefix cache 的快照）：sn.n > 0 時，前 q[k] 個 token（64 的倍數，64…T − 1）之後的
// S 寫到 S[k]、conv 狀態寫到 conv[k]（格式同 S / conv_st，與它們不重疊）。與這段在 q[k] 結束時的狀態逐位元相同（chunk 從段首算）
enum { KPF_GDN_SNAP_MAX = 4 };
typedef struct { int n, q[KPF_GDN_SNAP_MAX]; kops_gdn_st *S[KPF_GDN_SNAP_MAX]; float *conv[KPF_GDN_SNAP_MAX]; } kpf_gdn_snap;
typedef struct { int8_t *q1, *q2; void *sc; } kpf_gdn_qout; // q2 = NULL：單片（q4mm.cuh 的 qa4_one；GGUF dense 第 PF_ONE_L 層起）
// 一個序列：上面的 T、qkv、a、b、z、conv_st、S、gy、sn（n = 0：沒有檢查點）、qo（q1 = NULL：不量化）。
// 1 ≤ n ≤ KPF_GDN_SEQ_MAX 個序列，彼此的狀態（conv_st、S、檢查點）與輸出不能重疊
enum { KPF_GDN_SEQ_MAX = 128 };
typedef struct {
    int T;
    const void *qkv;
    const float *a, *b;
    const void *z;
    float *conv_st;
    kops_gdn_st *S;
    void *gy;
    kpf_gdn_snap sn;
    kpf_gdn_qout qo;
    int32_t *nf; // 不是 NULL：這段之後的 S、conv_st 有 NaN / inf 時 *nf = 1（沒有就不寫；檢查點不看），省掉另外掃一次狀態。只在整批都有 qo、
                 // 沒有 KPF_GDN_IN16 時可用（否則 KPF_EARG）
} kpf_gdn_seq;
int kpf_gdn(kpf_stream s, int n, const kpf_gdn_seq *q, int ldab, kops_w conv_w, const float *A_neg, kops_w dt_bias, kops_w norm_w, int flags);
size_t kpf_gdn_ws_bytes(int T);
// 分段版（gdn.cu 的 k_gdn_sp）：結果與 kpf_gdn 逐位元相同。與 S 無關的部分（conv、KKᵀ / QKᵀ、三角求逆）拆成獨立的 block，跟遞迴同時在不同 SM 上做
// （kpf_gdn 單序列只有 32 個 block，48 個 SM 閒 16 個）。每 B 個 chunk 一次 launch，共 ⌈chunk 數 / B⌉ + 1 次（兩個序列平分 B）＋ conv 狀態一次。
// 1 ≤ nq ≤ 2、nq ≤ B ≤ KPF_GDN_SP_BMAX，每個序列都要有 qo，flags 只能是 0 或 KPF_GDN_QNR。
// ws：kpf_gdn_sp_bytes(B)（128 位元組對齊；兩批中間結果，一個 chunk 約 2.3 MB：B ≤ 4 才留得住 GB10 的 24 MiB L2）
enum { KPF_GDN_SP_BMAX = 8 };
size_t kpf_gdn_sp_bytes(int B);
int kpf_gdn_sp(kpf_stream s, int nq, const kpf_gdn_seq *q, int ldab, kops_w conv_w, const float *A_neg, kops_w dt_bias, kops_w norm_w, int flags,
               void *ws, int B);

// 量測用：只跑主 kernel 的一部分（mask：1 conv-in、2 chunk 內（KKᵀ / QKᵀ / 三角求逆 / XR / AΔ）、4 chunk 間（Sᵀ Kᵀ、Sᵀ Qᵀ、S 更新）、
// 8 out（gated RMSNorm + z + 寫出）；可用 1、3、7、15，flags ≠ 0 時只有 15）。結果只在 mask = 15 時正確；conv 狀態不更新。
int kpf_gdn_part(kpf_stream s, int T, const void *qkv, const float *a, const float *b, int ldab, const void *z, kops_w conv_w,
                 const float *A_neg, kops_w dt_bias, kops_w norm_w, const float *conv_st, kops_gdn_st *S, void *gy, int flags, int mask);

#ifdef __cplusplus
}
#endif
