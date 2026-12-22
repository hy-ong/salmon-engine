// engine.h 裡 Metal 後端還沒有 kernel 的部分：MTP / DFlash2 推測解碼、vision、run 的除錯與測試模式。
// 這裡只照 engine.h 既有的「不可用」約定回報（同 CUDA 沒載 MTP 檔、沒有 mmproj 時），呼叫端走一般 decode、帶圖片的請求回 400；
// 不回傳假資料。做好哪一項，就把那一項搬到自己的檔。
#include "engine.h"
#include "run.h"
#include <stdio.h>

// 每一項第一次用到時在 stderr 寫一行（vb_bench 之類會連續呼叫很多次）
enum { X_GEN_MTP, X_MTP, X_MTP_FILE, X_VSPEC, X_VIS_FILE, X_VB, X_KBENCH, X_HCTEST, X_DF, X_TRACE, X_RUN_VIS, X_N };
static void sm_mext_unsupported(int id, const char *what) {
    static bool seen[X_N];
    if (!__atomic_exchange_n(&seen[id], true, __ATOMIC_RELAXED)) fprintf(stderr, "[engine] Metal 後端未支援：%s\n", what);
}

// ---------------------------------------------------------------- MTP（單一對話）
int32_t sm_engine_mtp_draft(sm_engine *e, int32_t next, int pos, double *gpu_ms) {
    (void)e; (void)next; (void)pos;
    if (gpu_ms) *gpu_ms = 0;
    sm_mext_unsupported(X_MTP, "MTP 猜測（mtp_draft / mtp_chain）");
    return -1;
}
int32_t sm_engine_mtp_chain(sm_engine *e, int32_t next, int pos, double *gpu_ms) { return sm_engine_mtp_draft(e, next, pos, gpu_ms); }
int sm_engine_generate_mtp(sm_engine *e, const int32_t *prompt, int np, int n, int32_t *out, int *stats, double *times) {
    (void)e; (void)prompt; (void)np; (void)n; (void)out; (void)stats; (void)times;
    sm_mext_unsupported(X_GEN_MTP, "generate_mtp");
    return -1;
}

// ---------------------------------------------------------------- 並發 MTP：B = 0（serve 啟動時問能不能用）也回 −1，之後都走 par_decode
int sm_engine_par_mtp(sm_engine *e, const int *sids, const int32_t *toks, int B, const sm_gen *const *g, unsigned long long *const *rng,
                      int32_t (*out)[8], int *n, double *gpu_ms) {
    (void)sids; (void)toks; (void)B; (void)g; (void)rng; (void)out; (void)n;
    if (gpu_ms) *gpu_ms = 0;
    const sm_model *m = e ? sm_engine_model(e) : NULL;
    if (m && m->has_mtp) sm_mext_unsupported(X_MTP_FILE, "MTP 推測解碼（模型有 MTP 權重，不使用，走一般 decode）");
    return -1;
}
bool sm_engine_par_mtp_keep(sm_engine *e, int sid, int keep) { (void)e; (void)sid; (void)keep; return false; }
const float *sm_engine_par_mtp_logits(sm_engine *e, int i, int t) { (void)e; (void)i; (void)t; return NULL; }

// ---------------------------------------------------------------- 並發 DFlash2（SALMON_PAR_VSPEC）：vdraft 第一次就失敗，serve 改回一起 decode
int sm_engine_par_vdraft(sm_engine *e, const int *sids, const int32_t *anchors, int B) {
    (void)e; (void)sids; (void)anchors; (void)B;
    sm_mext_unsupported(X_VSPEC, "一起推測解碼（DFlash2）");
    return -1;
}
int sm_engine_par_draft(sm_engine *e, int sid, int32_t *dr, float *pr) { (void)e; (void)sid; (void)dr; (void)pr; return 0; }
const float *sm_engine_par_vstep(sm_engine *e, const int *sids, const int *n, const int32_t *toks, int B, double *gpu_ms) {
    (void)e; (void)sids; (void)n; (void)toks; (void)B;
    if (gpu_ms) *gpu_ms = 0;
    sm_mext_unsupported(X_VSPEC, "一起推測解碼（DFlash2）");
    return NULL;
}
int sm_engine_par_vaccept(sm_engine *e, const int *acc, const int32_t *nx) { (void)e; (void)acc; (void)nx; return -1; }

// ---------------------------------------------------------------- vision
bool sm_engine_vis_available(const sm_engine *e) {
    const sm_model *m = e ? sm_engine_model(e) : NULL;
    if (m && m->vis) sm_mext_unsupported(X_VIS_FILE, "圖片輸入（模型目錄有 vision 權重，不使用）");
    return false;
}
static int vis_err(const sm_engine *e) { return !e ? SM_VIS_E_ARG : sm_engine_model(e)->vis ? SM_VIS_E_UNSUPPORTED : SM_VIS_E_NOVIS; }
int sm_engine_vis_submit(sm_engine *e, sm_vis_img *p) { // p 不論成敗都由引擎釋放
    sm_vis_img_free(p);
    return vis_err(e);
}
int sm_engine_vis_poll(sm_engine *e, int h) { (void)h; return vis_err(e); }
bool sm_engine_vis_get(sm_engine *e, int h, int r0, sm_img *out) { (void)e; (void)h; (void)r0; (void)out; return false; }
void sm_engine_vis_release(sm_engine *e, int h) { (void)e; (void)h; }
void sm_engine_vis_stats(const sm_engine *e, long long *encoded, long long *hits) {
    (void)e;
    if (encoded) *encoded = 0;
    if (hits) *hits = 0;
}
// 空的表 = 純文字，照收；有圖的表 Metal 的 prefill 不會讀，所以拒絕（CUDA 沒有 mmproj 時仍收，因為它的 prefill 會用）
bool sm_engine_set_images(sm_engine *e, int sid, const sm_img *im, int n) {
    (void)im;
    return e && sid < SM_PAR_MAX && n == 0;
}

// ---------------------------------------------------------------- run 的除錯與測試模式
double sm_engine_vb_bench(sm_engine *e, const int32_t *toks, int k, int reps) { // serve 啟動時的預熱也會呼叫：−1 = 沒有這個寬度
    (void)e; (void)toks; (void)k; (void)reps;
    sm_mext_unsupported(X_VB, "一次驗證多個 token（vb_bench）");
    return -1;
}
int sm_engine_kbench(sm_engine *e, int reps) { (void)e; (void)reps; sm_mext_unsupported(X_KBENCH, "kbench"); return -1; }
int sm_engine_hctest(sm_engine *e, const char *dir) { (void)e; (void)dir; sm_mext_unsupported(X_HCTEST, "hctest"); return -1; }
int sm_engine_df_test(sm_engine *e, const float *feats, const int32_t *toks, int n, int npr) {
    (void)e; (void)feats; (void)toks; (void)n; (void)npr;
    sm_mext_unsupported(X_DF, "df_test（DFlash2）");
    return 1;
}
const void *sm_engine_trace_buf(sm_engine *e, int tok) { // NULL = 沒有 trace
    (void)e; (void)tok;
    sm_mext_unsupported(X_TRACE, "逐層 trace");
    return NULL;
}
size_t sm_engine_trace_bytes(void) { return 0; }
int run_vis_main(sm_engine *e, int N) {
    (void)e; (void)N;
    sm_mext_unsupported(X_RUN_VIS, "SALMON_VIS（vision 引擎測試）");
    return 1;
}
