// qwenark engine：MTP（multi-token prediction，nextn 層）drafter 的推測解碼（單一對話：generate_ex / par_solo）。
// eng_spec.c 的 eng_df_* 在選了 MTP 時轉到這裡（SALMON_DRAFT=mtp | dflash2）。對照 qwental 1.8.0 src/engine.c 的 mtp_draft_from（一個位置）
// 與 sm_engine_mtp_chain（連續猜）。
//
// 權重：llama.cpp nextn 版面的 GGUF（例如 SC117 的 mtp-Qwen3.8-Flash-Next-Q8_0.gguf）裡 blk.N.* 的那一層：
//   一般的 block（attention + MoE + 兩個 hyper-connection，名稱同主模型的 GGUF）+ nextn.eh_proj（[D][2D]：前半 embedding、後半 hidden）、
//   nextn.enorm、nextn.hnorm、nextn.hc_head_*（MTP 自己的 mixer）。embed 與 lm_head 共用主模型的（lm_head 只取 draft vocab 的列，載入時轉成 IQ4_NL）。
//   block 用跟主模型相同的 kops / kq kernel；GGUF 的格式不合 kernel 的（hyper-connection 的 mix、router）載入時轉成 BF16。
// 一步（位置 p，主模型處理完 token x_p 的殘差流 h_p [HC][D]，下一個 token x_{p+1}）：
//   e = eh_emb·enorm(embed(x_{p+1}))；hn = hnorm(h_p)（4 條流一起正規化）；r[s] = eh_hid·hn[s] + e
//   → attn HC → attention（MTP 自己的 KV，位置 p）→ mlp HC → MoE → mixer HC → x → lm_head → x_{p+2} 的猜測
//   連續猜（chain）：h 換成上一步 MTP 自己的殘差流（mixer 之後），位置 p + 1，token = 上一步的猜測。
//
// KV：MTP 層一份（不在 slot 裡，記是哪個 slot 的），位置相對於 base（RoPE 只看相對位置）：
//   prompt 只填最後 SALMON_MTP_WIN（預設 2048；0 = 整個 prompt）個位置（prefill 的每段之後，用主模型的最後殘差流），同一個 slot 接著的對話沿用。
//   視窗的大小量不出接受數的差別（refcmp long_code 32K prompt：8、2048、整個都是每輪接受 1.38），整個 prompt 只多花 prefill 的時間。
// 一輪（同一個 stream，CPU 只等一次）：驗證 [last, d…] → kops_spec_accept → MTP 的 nb 列（位置 p0 … p0 + nd，token = 接受的 / 下一個）
//   → 第 j 列 → lm_head → 下一輪的第一個猜測；之後 CPU 依信心決定要不要再連續猜（每步一個 graph）。
#pragma once
#include "eng_core.h"

typedef struct eng_mtp eng_mtp;

// SALMON_MTP（GGUF 檔）或在 GGUF 目錄與同層的 *-mtp/ 目錄找 mtp-*.gguf。找不到：NULL 且 err 為空字串；載入失敗：NULL、err 是原因
eng_mtp *eng_mtp_open(eng *E, char *err, size_t errlen);
void eng_mtp_close(eng_mtp *M);
size_t eng_mtp_bytes(const eng_mtp *M);
void eng_mtp_begin(eng_mtp *M, eng *E, eng_slot *S, const int32_t *prompt, int start, int np);
void eng_mtp_tap(eng_mtp *M, eng *E);
bool eng_mtp_fed(eng_mtp *M, eng *E, int pos0, int T, bool pf);
void eng_mtp_end(eng_mtp *M, eng *E);
int eng_mtp_gen(eng_mtp *M, eng *E, eng_slot *S, int np, const int32_t *prompt, int32_t first, const sm_gen *g, sm_tok_cb cb, void *ctx,
                sm_gen_stats *st, int *got, unsigned long long *rng);

