// qwenark engine：重用狀態的自我檢查（SALMON_VERIFY_REUSE=N；同 qwental 1.8.0 src/engine.c 的 vr_*）。沒設時這些都不做事。
// 每次 prompt 算完（par_prefill_to 的最後一段、並發模式單獨跑的 prefill）：這個 prompt 用到了別處來的狀態（從快照接續、xs_copy、SSD）時，
// 每 N 次記一次「token + 最後位置的 logits + 這組 slot 這段期間發生過的事（eng_vr_note）」。引擎閒置時 serve 呼叫 sm_engine_par_verify：
// engine_cuda.c 在另一組 slot 從 0 算同一段 token（不接任何快取），交給 eng_vr_check 比 logits：
// KL(ref‖重算) > SALMON_VERIFY_KL（預設 1.0）= MISMATCH，argmax 不同 = TIE，否則 OK；結果寫到 stderr（[verify] …）。
// SALMON_VERIFY_ALL=1：沒有重用的也抽（量雜訊底線）；SALMON_VERIFY_MAXTOK：太長的不驗（預設 65536）
#pragma once
#include <stdbool.h>
#include <stdint.h>

int eng_vr_on(void);                                                       // N（0 = 關）
void eng_vr_note(int sid, const char *fmt, ...) __attribute__((format(printf, 2, 3))); // 這組 slot 發生的事（紀錄用）
void eng_vr_mark(int sid);                                                 // 這個 prompt 用到了別處來的狀態
void eng_vr_capture(int sid, int tag, const int32_t *ids, int n, const float *lg); // prompt 算完（lg = 最後位置的 logits）

typedef struct {
    int tag, sid, n;
    int32_t *ids;
    float *lg;
    char how[512];
} eng_vr_ev;
int eng_vr_pending(void);
void eng_vr_stats(int out[5]); // OK、TIE、MISMATCH、跳過、等著的
bool eng_vr_take(eng_vr_ev *v); // 取最早的一筆（沒有：false）
// 重算的結果：lg = NULL 表示重算失敗（記成跳過）。釋放 v
void eng_vr_check(eng_vr_ev *v, const float *lg, double secs);
void eng_vr_running(bool on); // 重算期間：不記紀錄、不抽樣
