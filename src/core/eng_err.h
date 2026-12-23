// 引擎層最近一次失敗的原因（每個執行緒各一份；兩個後端共用）
#pragma once
#include <stdbool.h>

const char *eng_err(void); // 沒有是空字串
bool eng_fail(const char *fmt, ...) __attribute__((format(printf, 1, 2))); // 記錯誤訊息，回傳 false
void eng_err_clear(void);
