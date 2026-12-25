// kpf_ms.h：多序列 prefill 的「一次 launch 做所有序列」版本（GGUF、沒有圖片的路徑）。一段 T 列由 nq 個序列的連續位置組成，每個 kernel 的
// 一個 block 從裝置上的表查它屬於哪個序列；每列的算式與逐序列呼叫的版本相同（逐位元）。
//   kpf_ms_gather ＝ 每個序列一次 kops_ple_gather_raw_pf（eq = NULL）
//   kpf_ms_rope   ＝ 每個序列一次 kops_rope_tab
//   kpf_ms_ple    ＝ 每個序列、每個切點一次 kpf_q4_ple（切點之後的 conv 狀態直接寫到 mid[k]）
//   kpf_ms_prep   ＝ 每個序列一次 kops_attn_prep_nq
//   kpf_ms_qsa    ＝ 每個序列一次 kpf_q8_qsa_fq1（qg 是 FP16）
#pragma once
#include "kpf_q4.h"
#include "../kops/kops.h"

#ifdef __cplusplus
extern "C" {
#endif

enum { KPF_MS_NQ = 128, KPF_MS_MID = 4 };
typedef struct {
    int n, r0, p0; // token 數、在這段的起始列、起點位置
    int nmid, mid[KPF_MS_MID];     // 段中檢查點：前 mid[k] 個 token（≥ 9）之後的 PLE conv 狀態寫到 mst[k]
    float *mst[KPF_MS_MID];
    const int32_t *hist;           // token 歷史（位置 p 的 token 在 hist[p + 2]）
    float *plest;                  // PLE conv 狀態 [9][HCD]
    kops_kv kv;                    // 第 0 個 attention 層的；第 ai 層的 lofs = kv.lofs + ai · KOPS_KV_LBYTES
} kpf_mseq;
typedef struct { int seq, t0; } kpf_msgrp;             // attention 的一組：序列 seq 的第 t0 … t0 + 7 個 token
typedef struct { int seq, ta, nr, nb, cum; } kpf_mstile; // 分數的一塊：序列 seq 的第 ta … ta + nr − 1 個 token（nr ≤ 64）× 全部區塊，nb 個 block（各 64 個區塊）；cum = 前面各塊的 nb 合計
typedef struct { int seq, a1; float *dst; } kpf_msst;  // PLE conv 狀態的一份：前 a1 個 token 之後的寫到 dst

// 一次 forward 的表：kpf_ms_build 在 host 排好、送一次到裝置，之後各層共用。h* = host 那份（到下一次 build 之前不變）
typedef struct {
    int nq, T, ng, nt, nst, nvmax, nblk;
    const kpf_mseq *sq;
    const int32_t *rs; // [T]：第 r 列屬於哪個序列
    const kpf_msgrp *g;
    const kpf_mstile *t, *ht;
    const kpf_msst *st;
} kpf_ms;
size_t kpf_ms_bytes(int tmax);
// host（pinned）、dev：各 kpf_ms_bytes(tmax)，16 位元組對齊。host 在這次 forward 做完之前不能改
int kpf_ms_build(kpf_stream s, int nq, const kpf_mseq *q, int tmax, void *host, void *dev, kpf_ms *m);

int kpf_ms_gather(kpf_stream s, const kpf_ms *m, const kops_ple_tab *t, float *dst);
int kpf_ms_rope(kpf_stream s, const kpf_ms *m, float *rt);
int kpf_ms_ple(kpf_stream s, const kpf_ms *m, float *h, const float *key, const float *val, kops_w nk, kops_w nq, kops_w nc, kops_w conv_w, float *cn);
int kpf_ms_prep(kpf_stream s, const kpf_ms *m, int ai, const float *k, const float *v, const float *iqk, kops_w k_norm, kops_w iq_norm, kops_w ik_norm,
                float *iq, const float *rt);
// iq、qg16、rt、ybuf 都是整段的（第 r 列 = 這段第 r 列）；ws、smax、tmax 同 kpf_q8_qsa_fq1
int kpf_ms_qsa(kpf_stream s, const kpf_ms *m, int ai, kops_w q_norm, const float *iq, const void *qg16, int smax, int tmax, void *ws, void *ybuf,
               kpf_q4a *a, const float *rt, int one);

#ifdef __cplusplus
}
#endif
