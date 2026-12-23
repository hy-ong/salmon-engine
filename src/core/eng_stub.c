// engine.h 裡兩個後端都還沒實作、回報方式也相同的函式。某個後端做好哪一個，就把這裡的搬到還沒做的那個後端。
// 其他沒實作的（mtp_draft、generate_mtp、par_vstep、par_vdraft、hctest…）兩邊寫到 stderr 的訊息不同，留在各自的後端
#include "engine.h"

const void *sm_engine_trace_vb(sm_engine *e, const int32_t *toks, int k) { (void)e; (void)toks; (void)k; return NULL; }
int sm_engine_par_vaccept(sm_engine *e, const int *acc, const int32_t *nx) { (void)e; (void)acc; (void)nx; return -1; }
int sm_engine_par_draft(sm_engine *e, int sid, int32_t *dr, float *pr) { (void)e; (void)sid; (void)dr; (void)pr; return 0; }
void sm_engine_par_keepdf(sm_engine *e, bool on) { (void)e; (void)on; }
