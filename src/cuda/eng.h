// CUDA engine 自己的小 kernel（src/cuda/eng_k.cu）：token 歷史 / 位置、
// 裝置端的取樣與 decode 迴圈控制（CUDA Graph 的 while 條件節點）。
// 約定同 kops.h：只送 kernel、不同步、不配置，可以放進 CUDA Graph；PDL 開著時每個 kernel 開頭 griddepcontrol.wait。
// 回傳 0 = 成功，否則是 cudaError_t 的數值。
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CUstream_st *eng_stream;

void eng_set_pdl(bool on);
bool eng_pdl_on(void);

// hist[*pos + 2 + t] = tok[t]（t < nb）
int eng_hist_put(eng_stream s, int nb, const int32_t *tok, int32_t *hist, const int32_t *pos);
// *pos += n
int eng_pos_add(eng_stream s, int32_t *pos, int n);
// out[t] = *pos + t（t < n；驗證的 attention 逐列算）
int eng_pos_seq(eng_stream s, int32_t *out, const int32_t *pos, int n);
// 多序列（kops.h 的 kops_seq 表，每個序列 1 個 token）：hist_put / pos_add 一個 kernel 做全部序列
struct kops_seq;
int eng_hist_put_ms(eng_stream s, int ns, const struct kops_seq *sq, const int32_t *tok);
int eng_pos_add_ms(eng_stream s, int ns, const struct kops_seq *sq);
// 驗證的多序列（kops_seq 表，序列 i 有 sq[i].n 個 token）：vpos[row + t] = *pos + t
int eng_vpos_ms(eng_stream s, int ns, const struct kops_seq *sq, int32_t *vpos);

// ---- 推測解碼：把待重放的 J 步寫回遞迴狀態（不跑 forward；運算同 kops_gdn_in / kops_gdn_step / kops_ple 的重放，逐位元相同）。
// sp = kops_spec（[0] = J、[1] = 讀第幾組）；S [30][32][128][128]、conv [30][3][8192]、plest [9][8192]；
// pend 的版面同 kops.h：gdn [30][2][KOPS_GDN_PEND]、conv [30][2][KOPS_CONV_PEND]、ple [2][KOPS_PLE_PEND]。J 不歸零（之後 kops_spec_clear）
int eng_spec_replay(eng_stream s, const int32_t *sp, float *S, float *conv, float *plest, const float *gdn_pend, const float *conv_pend,
                    const float *ple_pend);
// 同上，只有 DeltaNet 的 S（kops_gdn_step_lz 累積的步數；sp = lz）
int eng_spec_replay_S(eng_stream s, const int32_t *sp, float *S, const float *gdn_pend);
// 非有限值檢查：bad[t] = logits 第 t 列有 NaN / inf（列距 ld）
int eng_nonfinite(eng_stream s, int nb, const float *logits, int n, int ld, int32_t *bad);

// ---- decode 迴圈控制（while 條件節點的本體最後一個 kernel）：
// 新 token *tok 寫進 ring（pinned host），n 加一；遇到停止 token、n ≥ max、ctl->cancel（host 寫）或 *bad 時把條件設成 0
typedef struct {
    volatile int32_t n;      // 已生成（含停止 token）
    volatile int32_t done;   // 1 = 迴圈結束（GPU 寫）
    volatile int32_t cancel; // host 寫 1 = 停
    int32_t max;             // 最多幾個（含第一個，由 host 寫進 ring[0]）
    int32_t nstop;
    int32_t stop[16];
    volatile int32_t ring[]; // 生成的 token
} eng_ring;
int eng_loop_ctl(eng_stream s, const int32_t *tok, eng_ring *ring, const int32_t *bad, unsigned long long handle);

// ---- hyper-connection 的 FP8 影子（Qwen38 的 BF16 HC 用；Qwen4 第 1 階段停用，eng_hc.cu 不建置）：算式同 kops_hc，mix_down / mix_up 讀 FP8 E4M3 + 每列 scale
typedef struct {
    const float *norm;
    const uint8_t *d8; const float *ds; // mix_down [320][10240]、scale [320]
    const uint8_t *u8; const float *us; // mix_up [10240][320]、scale [10240]
    const uint16_t *inject;             // BF16（mixer 是 NULL）
} eng_hc8;
int eng_hc_fp8_make(eng_stream s, const uint16_t *down, const uint16_t *up, uint8_t *d8, float *ds, uint8_t *u8, float *us);
int eng_hc_fp8(eng_stream s, int nb, const eng_hc8 *w, int apply, float *h, const float *out, const float *inj_in, float *inj_out, float *x,
               float *pd);

#ifdef __cplusplus
}
#endif
