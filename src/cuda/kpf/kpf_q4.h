// kpf_q4.h：Qwen4（Strata Ultra）prefill 用的小 op（src/cuda/kpf/q4.cu）。約定同 kpf.h。
#pragma once
#include "kpf.h"
#include "../kq/kq.h"
#include "../kops/kops.h"

#ifdef __cplusplus
extern "C" {
#endif

// router 的選取（同 kops_router 的 k_router_select，T 個 token；logits 由 GEMM 算）：
// logits [T][ldl]（ldl ≥ 257；前 256 是 expert、第 256 是 shared_expert_gate）→ ids [T][8]（依名次，同值取編號小的；NaN 當 −∞）、
// wts [T][9]（softmax(前 8 名)，第 8 個是 sigmoid(shared gate)）、w10 [T][8]（同 wts 的前 8 個）、sg [T]（同 wts 的第 8 個）
// router 的 logits，FP32：y [T][ldy] 的前 N 個 = W（BF16 [N][K]）· x（FP32 [T][K]），K 是 128 的倍數，x、W 16 位元組對齊
int kpf_q4_router_logits(kpf_stream s, int T, int N, int K, const float *x, const void *w_bf16, float *y, int ldy);
int kpf_q4_router_sel(kpf_stream s, int T, const float *logits, int ldl, int32_t *ids, float *wts, float *w10, float *sg);

// Strata S_K 權重的精確 INT8 GEMM（src/cuda/kpf/q4mm.cu；tensor core 直接吃權重的整數）。activation 每列每 64 個值一個 scale、
// 量化成兩片 int8（約 15 位元，算法同 kq_gemm 的前兩片；kq_gemm 預設 3 片），由 kpf_q4_qa 從 FP32 [T][K]（列距 ldx；K、ldx 是 128、4 的倍數，
// x 16 位元組對齊）寫進 buf（kpf_q4_qa_bytes，256 位元組對齊）。
// 每列的結果只跟該列有關（跟 T、tile 怎麼切無關）
typedef struct {
    const int8_t *q1, *q2;
    const void *sc; // [T][K / 64] 的 (scale, Σ 整數值)
    int T, K;
} kpf_q4a;
size_t kpf_q4_qa_bytes(int T, int K);
int kpf_q4_qa(kpf_stream s, int T, int K, const float *x, int ldx, void *buf, kpf_q4a *a);
// 同上，先算 silu(g)·u、對每 128 個做 FWHT-128（同 kops_silu_mul_fwht，逐位元相同；g、u 列距 ldx）再量化
int kpf_q4_qa_silu(kpf_stream s, int T, int K, const float *g, const float *u, int ldx, void *buf, kpf_q4a *a);
// buf（kpf_q4_qa_bytes(T, K)）的版面填進 *a（不送 kernel；給直接寫這個版面的 producer，例如 kpf_q4_qsa）
void kpf_q4_qa_view(void *buf, int T, int K, kpf_q4a *a);
// y [T][ldy] 的前 N 行 = W · a。type：kq 的 Strata 型別（KQ_S4_K / S5_K / S6_K / S8_K，W 是 N 列、列距 kq_row_bytes），
// K 是 256 的倍數，N、ldy 是偶數；mode：KPF_GM_STORE / KPF_GM_ACC / KPF_GM_ROWS（g [T]）
// type 也可以是 KQ_Q8_0（GGUF Q8_0 原樣：每列 K/32 個 34 位元組區塊 = fp16 d + 32 × int8，交錯不重排；W 16 位元組對齊，否則 KPF_EALIGN）。
// Q8_0 的數值定義（activation 同上：每 64 個值一個 scale xs、兩片 int8 q1 / q2）：每個區塊 b（32 個值）的整數和
//   v_b = 254·Σ q1·w + Σ q2·w（int32 精確），每 64 個值（區塊 2g、2g + 1）一次：u = fl(v_2g)·d_2g（RN）、u = fmaf(fl(v_2g+1), d_2g+1, u)、
//   acc = fmaf(u, xs_g, acc)，g 由小到大；fl = int32 → FP32 就近捨入，d = fp16 → FP32（精確）。每列的結果只跟該列的 activation
//   與權重有關（跟 T、tile、kernel 無關）：以任何方式切段的 prefill 與一次做完逐位元相同。不要求與 decode（kq_gemm，3 片）逐位元相同
int kpf_q4_gemm(kpf_stream s, const kpf_q4a *a, const void *W, int type, int N, float *y, int ldy, int mode, const float *g);
// 單片 activation（GGUF dense 第 PF_ONE_L 層起）：kpf_q4a 的 q2 = NULL 表示單片：q1 = 每個值一個 int8（存放順序同兩片的 q1），
// sc [T][K/64] = (前 32 個的 scale, 後 32 個的 scale)，值 ≈ q·scale（scale = 這 32 個的 max|v| / 127，q = rint(v·127 / max|v|)）。
// Q8_0 的 kpf_q4_gemm 與 kpf_q8pk_gemm 都吃：每個 Q8_0 區塊 b 依 K 的順序 acc = fmaf(fl(Σ q·w)·d_b, scale_b, acc)，各路徑逐位元相同。
// 產生者：kpf_q8_qa1（FP32）、kpf_q8_hc_post2、kpf_bf_hc_up_q2 / _hq_q2、kpf_gdn（qo.q2 = NULL）、kpf_q8_qsa_fq1、kpf_q8_qa_silu_dc1
int kpf_q8_qa1(kpf_stream s, int T, int K, const float *x, int ldx, void *buf, kpf_q4a *a);
// 測試 / 量測用（不是執行緒安全）：Q8_0 的 kpf_q4_gemm 強制走某條路徑。path 0 = 自動、1 = 小 T kernel、2 = 128 × 128 tile、
// 3 = 128 × 64、4 = 128 × 32、5 = 64 × 32（各路徑結果逐位元相同）
void kpf_q4_gemm_path(int path);
// Q8_0 dense 的預排權重複本（src/cuda/kpf/q8pk.cu；原型）：kpf_q8pk_pack 把 N 列 Q8_0（K 是 128 的倍數）排成 kpf_q8pk_bytes(N, K) 的複本，
// kpf_q8pk_gemm 用複本算 kpf_q4_gemm（KQ_Q8_0）的同一個定義（逐位元相同）。N 是 128 的倍數。variant：1 = cp.async＋每步同步、2… = TMA＋mbarrier
size_t kpf_q8pk_bytes(int N, int K);
int kpf_q8pk_pack(kpf_stream s, const void *W, int N, int K, void *pk);
int kpf_q8pk_gemm(kpf_stream s, const kpf_q4a *a, const void *pk, int N, float *y, int ldy, int mode, const float *g, int variant);
// variant 0 = 自動（主迴圈見 q8pk.cu）；kpf_q8pk_ok：這個形狀用複本比較快（否則呼叫端用 kpf_q4_gemm）
int kpf_q8pk_ok(int T, int N, int K);
// 兩個同形狀的複本（N、K 相同）吃同一份 activation、一次 launch：y1 = pk1 · a、y2 = pk2 · a（STORE；與各自呼叫逐位元相同）
int kpf_q8pk_gemm2(kpf_stream s, const kpf_q4a *a, const void *pk1, const void *pk2, int N, float *y1, float *y2, int ldy);
// routed expert（Strata 目錄定址，kq.h 的 kq_sxmoe；算式同 kq_sxmoe_gate_up → kq_sxmoe_fwht_down 的 KQ_ACC，activation 是兩片 int8，
// 跟 decode 的 kq_sxmoe（KQ_QX_NS 片）不逐位元相同）：
//   out [T][ldo] += Σ_k w10[t·topk + k] · W_dn[e]·FWHT(silu(g)·u / S_xd)，k 由小到大；e = ids[t·topk + k]（不在 [0, E) 的格子跳過）。
// x：已 FWHT 的輸入（xr）的 kpf_q4_qa（K = D，前 T 列）。expert 的 code 支援 4、5、6、8（其他 code 的 expert 不算：那幾格的輸出未定）。
// D、I 是 256 的倍數，E ≤ 1024；ws：kpf_q4_moe_ws_bytes(T, m)（256 位元組對齊）。每列的結果只跟該列有關
size_t kpf_q4_moe_ws_bytes(int T, const kq_sxmoe *m);
int kpf_q4_moe(kpf_stream s, const kq_sxmoe *m, const kpf_q4a *x, const int32_t *ids, const float *w10, int T, void *ws, float *out, int ldo);
// GGUF Q8_0 的 routed expert（INTERFACES.md 的 G1 / G2 slab：[gate_e I 列 | up_e I 列 | down_e D 列]，每列 Q8_0 原樣，dn_offset 在目錄裡；
// 目錄 code = KQ_SX_Q8_0（40），其他 code 的 expert 不算（那幾格的輸出未定）；m->sxd 必須是 0，否則 KPF_EARG）：
//   out [T][ldo] += Σ_k w10[t·topk + k] · W_dn[e]·q(silu(g)·u)，k 由小到大；g / u = W_gu 第 j / I + j 列 · x（kpf_q4_gemm 的 Q8_0 定義），
//   silu(g)·u = g / (1 + expf(−g))·u（FP32），q = kpf_q4_qa 的量化（不做 FWHT）；down 同 kpf_q4_gemm 的 Q8_0 定義，結果 y 存成區塊 int16
//   （每格每 32 個值：amax = max|y|，inv = 32767 / amax，q = clamp(rint(y·inv), ±32767)，s = amax / 32767，值 = (float)q·s；amax = 0 時值 = 0）
//   再合併（順序與 fmaf 同 kpf_q4_moe）。
// x：**未旋轉**的輸入的 kpf_q4_qa（K = D）。ws：kpf_q4_moe_ws_bytes(T, m)。其餘限制同 kpf_q4_moe。每列的結果只跟該列有關
size_t kpf_q8_shared_ws_bytes(void);
int kpf_q8_shared_gu(kpf_stream s, const kpf_q4a *x, const void *Wg, const void *Wu, int T, int D, int I, void *ws, void *buf, kpf_q4a *a);
int kpf_q8_moe(kpf_stream s, const kq_sxmoe *m, const kpf_q4a *x, const int32_t *ids, const float *w10, int T, void *ws, float *out, int ldo);

// hyper-connection over T：算式同 kops_hc_pre / kops_hc_mid / kops_hc_mix（kops.h），差別是給 GEMM 的輸入直接量化成
// kpf_q4_gemm 的 activation（qa：kpf_q4_qa_bytes(T, K) 的 buffer、256 位元組對齊；*a 填好），mix 融合在 up GEMM 的收尾：
//   pre：殘差 + RMSNorm，寫 rot 的量化（K = HCD）與每份的 RMS 倒數 r [T][HC]（不寫 hn）；mid：trot 的量化（K = LR）；
//   up：u = W_up（N = HCD）· trot，x [T][D] = Σ_s sigmoid(u_s)·hn_s / HC（hn_s = h_s·r_s·norm_s，與 pre 算 hn 的式子相同）；
//   post：FWHT-128(x) 的量化（K = D）；wa 不是 NULL 時同一個 kernel 另算 DeltaNet 的 in_proj_a / b：ab [T][64] 的第 0…31 欄 = W_a · x、
//   32…63 欄 = W_b · x（W BF16 [32][D]，x、W 16 位元組對齊；每個值的算式與加總順序同 kops_bf16_mv，與 decode 的 a / b 逐位元相同）
int kpf_q4_hc_pre(kpf_stream s, int T, float *h, const float *out, const float *inj, const float *norm, float *r, void *qa, kpf_q4a *a);
int kpf_q4_hc_mid(kpf_stream s, int T, const float *t, int ldt, const float *raw, int ldraw, void *qa, kpf_q4a *a, float *inj);
int kpf_q4_hc_up(kpf_stream s, const kpf_q4a *a, const void *W, int type, const float *h, const float *r, const float *norm, float *x);
int kpf_q4_hc_post(kpf_stream s, int T, const float *x, const void *wa, const void *wb, float *ab, void *qa, kpf_q4a *a);

// PLE（只有 layers.1）over T：算式同 kops_ple（逐位元相同；h 要先套用殘差），T 個 token 一次做完。key [T][HCD]、val [T][D]、
// st：conv 狀態 [9][HCD]（讀舊的、寫最後 9 個）；cn：暫存 [T][HCD]
int kpf_q4_ple(kpf_stream s, int T, float *h, const float *key, const float *val, kops_w nk, kops_w nq, kops_w nc, kops_w conv_w, float *st,
               float *cn);

// QSA attention 的 prefill（src/cuda/kpf/qsa4.cu）：kops_attn_prep（K / V、raw k、區塊 key 寫進 cache；q、iq）之後，這段 n 個 token
// （位置 pos0 …）的選取 + attention + output gate，輸出 FWHT-128 之後的值（o_proj 是 S8_K）直接量化成 o_proj 的 activation：
// ybuf 是 kpf_q4_qa_bytes(yT, 16·256) 的 buffer（256 位元組對齊），第 i 個 token 寫在第 r0 + i 列（等於 kpf_q4_qa 量化 FP32 的
// 輸出，逐位元相同），*a = 整個 ybuf 的版面（yT 列）。語意同 kops_qsa_select + kops_attn（分數與選取逐位元相同；attention 一個
// block 依序走完 8 個 token 的聯集，加總順序與 kops 不同）。q [n][16][256]、iq [n][4][128]、qg [n][8192]（每個 head [q 256 | gate 256]）。
// n ≤ tmax，smax ≥ kv->cap / 4；ws：kpf_q4_qsa_ws_bytes(tmax, smax)（256 位元組對齊）。在 8 的倍數切開的 prefill 與一次做完逐位元相同
size_t kpf_q4_qsa_ws_bytes(int tmax, int smax);
int kpf_q4_qsa(kpf_stream s, int n, int pos0, const float *q, const float *iq, const float *qg, const kops_kv *kv, int smax, int tmax,
               void *ws, void *ybuf, int yT, int r0, kpf_q4a *a);

// ================================================================ GGUF（OpenUncensored Qwen4 Q8_0）原生路徑
// 權重原值進 kernel：dense / expert 是 Q8_0（kpf_q4_gemm 的 KQ_Q8_0、kpf_q8_moe），HC 與 indexer 是 BF16（kpf_bf_*），
// 全部在原始基底（沒有 FWHT），所以 producer 輸出的是**未旋轉**的 activation（kpf_q4_qa 的版面、同一套量化式子）。

// 不旋轉的 producer（官方的旋轉版不變）：
//   kpf_q8_qa_silu：silu(g)·u（同 kpf_q4_qa_silu 的式子）直接量化（shared expert 的 down）
//   kpf_q8_hc_post：x 直接量化（K = D）；wa 不是 NULL 時同一個 kernel 另算 DeltaNet 的 a / b（同 kpf_q4_hc_post：與 decode 的
//     kops_bf16_mv 逐位元相同）。x 16 位元組對齊
//   kpf_q8_qsa：同 kpf_q4_qsa，輸出（o / l · sigmoid(gate)）不做 FWHT 直接量化成 o_proj（Q8_0）的 activation
//   kpf_gdn 的 KPF_GDN_QNR（kpf_gdn.h）：qo = gy 原值的量化
int kpf_q8_qa_silu(kpf_stream s, int T, int K, const float *g, const float *u, int ldx, void *buf, kpf_q4a *a);
// 同 kpf_q8_qa_silu，但讀完後 g、u 從 L2 丟掉、不寫回 DRAM（之後內容未定義）：g、u 128 位元組對齊、ldx 是 32 的倍數。
// GB10 冷 L2（exp-sh：shared expert 一段＋之後 64 MiB 串流）T 2048 683 → 661 µs、T 4096 976 → 948
int kpf_q8_qa_silu_dc(kpf_stream s, int T, int K, const float *g, const float *u, int ldx, void *buf, kpf_q4a *a);
int kpf_q8_hc_post(kpf_stream s, int T, const float *x, const void *wa, const void *wb, float *ab, void *qa, kpf_q4a *a);
// qa（兩片，可 NULL）與 qa1（單片，可 NULL）一次寫
int kpf_q8_hc_post2(kpf_stream s, int T, const float *x, const void *wa, const void *wb, float *ab, void *qa, kpf_q4a *a, void *qa1, kpf_q4a *a1);
int kpf_q8_qa_silu_dc1(kpf_stream s, int T, int K, const float *g, const float *u, int ldx, void *buf, kpf_q4a *a, int one);
int kpf_q8_qsa(kpf_stream s, int n, int pos0, const float *q, const float *iq, const float *qg, const kops_kv *kv, int smax, int tmax,
               void *ws, void *ybuf, int yT, int r0, kpf_q4a *a);
// 同 kpf_q8_qsa，但 q 的 RMSNorm（× q_norm）+ RoPE 在 kernel 裡從 qg 做（配 kops_attn_prep_nq；與 kops_attn_prep 寫 q 再讀逐位元相同）。
// qg16：qg 是 FP16（__half；GEMM 的 KPF_GM_F16；= 吃 FP32(qg) 逐位元相同），否則 FP32。qdbg 不是 NULL 時另寫 FP32 的 q（驗證用）。
// rt：kops_rope_tab 的表（第 t 列 = 位置 pos0 + t），不可 NULL
int kpf_q8_qsa_fq(kpf_stream s, int n, int pos0, kops_w q_norm, const float *iq, const void *qg, int qg16, const kops_kv *kv, int smax, int tmax,
                  void *ws, void *ybuf, int yT, int r0, kpf_q4a *a, float *qdbg, const float *rt);
int kpf_q8_qsa1(kpf_stream s, int n, int pos0, const float *q, const float *iq, const float *qg, const kops_kv *kv, int smax, int tmax, void *ws,
                void *ybuf, int yT, int r0, kpf_q4a *a, int one); // one：輸出單片（同 kpf_q8_qsa_fq1）
int kpf_q8_qsa_fq1(kpf_stream s, int n, int pos0, kops_w q_norm, const float *iq, const void *qg, int qg16, const kops_kv *kv, int smax, int tmax,
                   void *ws, void *ybuf, int yT, int r0, kpf_q4a *a, float *qdbg, const float *rt, int one); // one：輸出單片（*a 的 q2 = NULL）

// BF16 權重的 GEMM（src/cuda/kpf/bf16mm.cu）：activation FP32（global），讀進 kernel 時拆成 hi = bf16_rn(a)、lo = bf16_rn(a − hi)，
// 各一次 mma.m16n8k16（BF16 × BF16 → FP32 累加）。每個輸出的算式：K 每 16 個一組依序 acc = mma(hi 組)、acc = mma(lo 組)；
// 只跟該列 activation 與該列權重有關（跟 T、tile 無關：任意切段與一次做完逐位元相同）。不要求與 decode（FP32 CUDA core）逐位元相同。
//   kpf_bf_gemm：y [T][ldy] 的前 N 行 = W（BF16 [N][K]，GGUF 原樣）· x（FP32 [T][ldx]）。K 是 64 的倍數，N 偶數；x、W 16 位元組對齊、
//     y 8 位元組對齊。indexer：W = [q_proj 512 | k_proj 128] 相鄰的 640 列（G1 的 qk 視圖）、x = kpf_q4_hc_up 之後的 x（未旋轉）
int kpf_bf_gemm(kpf_stream s, int T, int K, const float *x, int ldx, const void *W, int N, float *y, int ldy);

// GGUF 的 hyper-connection over T（算式同 kpf_q4_hc_*，但 down / inject / up 是 BF16 原樣、不旋轉；mix 融合在 up GEMM 的收尾）：
//   pre：殘差（out 不是 NULL 時 h += out·js，寫回）、r [T][HC] = 每條流 RMS 的倒數；w_inject（= down_inject 起點 + 256 列，BF16 [4][HCD]）
//     不是 NULL 時另算 inject：inj_out [T][16] 的 [s][q] = Σ_{流 s 的 k} hn[k]·W_inj[q][k]（hn = (h·r_s)·norm，FP32 CUDA core；
//     下一個 HC 的 js 依 s 的順序相加 = 完整的 inject，語意同 kpf_q4_hc_mid 寫的 inj）。inj_out ≠ inj
//   down：tr 的部分和 = W_down（BF16 [256][HCD]，down_inject 的前 256 列）· hn（hn 在 GEMM 讀 h 時算：(h·r_s)·norm，不寫出），
//     split-K 4 份（每份一條流），寫進 ws 的 [4][T][256]
//   mid：v [T][256] = silu((((p0 + p1) + p2) + p3) / HC)（寫進 ws 的 [4·T·256] 之後）
//   up：u = W_up（BF16 [HCD][256]）· v，x [T][D] = Σ_s sigmoid(u_s)·hn_s / HC（hn_s 由 h、r、norm 重算，同 pre 的式子）
//   之後 x → kpf_q8_hc_post（Q8_0 的 activation，DeltaNet 層另算 a / b）、kpf_bf_gemm（indexer）、kpf_q4_router_logits（router）。
// ws：kpf_bf_hc_ws_bytes(T)（16 位元組對齊；pre 不用）。h、W 16 位元組對齊。norm = hc_*_norm（F32 [HCD]，GGUF 已含 +1）
size_t kpf_bf_hc_ws_bytes(int T);
int kpf_bf_hc_pre(kpf_stream s, int T, float *h, const float *out, const float *inj, const float *norm, const void *w_inject, float *r,
                  float *inj_out);
int kpf_bf_hc_down(kpf_stream s, int T, const float *h, const float *r, const float *norm, const void *w_down, void *ws);
int kpf_bf_hc_mid(kpf_stream s, int T, void *ws);
int kpf_bf_hc_up(kpf_stream s, int T, const void *ws, const void *w_up, const float *h, const float *r, const float *norm, float *x);
// 測試 / 量測用（不是執行緒安全）：BF16 GEMM 強制用某個 tile（0 = 自動、1 = 64 × 64、2 = 128 × 128、3 = 32 × 32；結果逐位元相同）
void kpf_bf_path(int path);
// up_q：同 up，x 在收尾直接量化（S3；同 kpf_q8_hc_post 的 x 量化，x 與量化都逐位元相同；tile 64 × 256）：q1、q2 [T][D]、
//   sc [T][D / 64] 的 float2（kpf_q4a 的版面），指到這段第 0 列。之後 DeltaNet 層的 a / b 用 kpf_q8_hc_ab（只算 a / b）。
int kpf_bf_hc_up_q(kpf_stream s, int T, const void *ws, const void *w_up, const float *h, const float *r, const float *norm, float *x,
                   int8_t *q1, int8_t *q2, void *sc);
int kpf_q8_hc_ab(kpf_stream s, int T, const float *x, const void *wa, const void *wb, float *ab);
// h-i16（區塊 int16 的殘差流 h）：hq [T][HCD] int16、hs [T][HCD / 32] FP32，值 = (float)q·s。轉換 kpf_bf_h2q / kpf_bf_q2h（n = 元素數，32 的倍數）：
//   q = clamp(rint(h·(32767 / amax)), ±32767)、s = amax / 32767（每 32 個；amax = 0 時 q = s = 0；非有限值：q = 0、s = NaN）。
//   kpf_bf_hc_pre_hq / down_hq / up_hq / up_hq_q：同 kpf_bf_hc_pre / down / up / up_q，h 換成 hq / hs；pre 有殘差時寫回前照同一式子
//   重新量化，r 與 inject 用量化後的值（= 殘差更新後的 FP32 h 先 kpf_bf_h2q 再還原，逐位元相同）。
//   h-i16 的 mid 用 kpf_bf_hc_mid_hq（同 mid，v 直接拆成 BF16 hi / lo 給 up_hq / up_hq_q；ws 版面不同，不能跟 kpf_bf_hc_up 混用）。
//   down_hq、up_hq、up_hq_q 的 r、norm 要 16 位元組對齊。
int kpf_bf_h2q(kpf_stream s, long n, const float *h, short *hq, float *hs);
int kpf_bf_q2h(kpf_stream s, long n, const short *hq, const float *hs, float *h);
int kpf_bf_hc_pre_hq(kpf_stream s, int T, short *hq, float *hs, const float *out, const float *inj, const float *norm, const void *w_inject,
                     float *r, float *inj_out);
int kpf_bf_hc_down_hq(kpf_stream s, int T, const short *hq, const float *hs, const float *r, const float *norm, const void *w_down, void *ws);
int kpf_bf_hc_mid_hq(kpf_stream s, int T, void *ws);
int kpf_bf_hc_up_hq(kpf_stream s, int T, const void *ws, const void *w_up, const short *hq, const float *hs, const float *r, const float *norm,
                    float *x);
int kpf_bf_hc_up_hq_q(kpf_stream s, int T, const void *ws, const void *w_up, const short *hq, const float *hs, const float *r,
                      const float *norm, float *x, int8_t *q1, int8_t *q2, void *sc);
// _q2：q2 = NULL 時不寫兩片；q1s 不是 NULL 時另寫單片到 q1s / scs（版面同 kpf_q4a 的 q1 / sc）
int kpf_bf_hc_up_q2(kpf_stream s, int T, const void *ws, const void *w_up, const float *h, const float *r, const float *norm, float *x,
                    int8_t *q1, int8_t *q2, void *sc, int8_t *q1s, void *scs);
int kpf_bf_hc_up_hq_q2(kpf_stream s, int T, const void *ws, const void *w_up, const short *hq, const float *hs, const float *r,
                       const float *norm, float *x, int8_t *q1, int8_t *q2, void *sc, int8_t *q1s, void *scs);

#ifdef __cplusplus
}
#endif
