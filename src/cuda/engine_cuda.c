// CUDA engine。engine.h 的 API 實作在這裡；模型、slot、forward 與 CUDA Graph 在 eng_core.c。
//   - 單一對話（step / prefill / generate / generate_ex）用 slot 0（並發模式的 par_solo 用指定的 slot）
//   - 純 CPU 的函式（取樣、接受判定、par_clip）在 engine_cpu.c，與 v1.8.0 相同
#include "eng_core.h"
#include "eng_spec.h"
#include "gguf.h"
#include "eng_vr.h"
#include "eng_vis.h"
#include "plat.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <utime.h>
#include <stdlib.h>
#include <string.h>

// 離開了 slot、又沒留在 SSD 的前綴狀態（slot 釋放時沒寫、slot 換 prompt 時丟掉、檔被 SSD 快取上限刪掉）：
// 之後的 prompt 讀不到 SSD 時拿來對照，log 寫出那段狀態去了哪裡（只用在 log）
typedef struct { uint64_t h; int len; char why; } dc_lost;
enum { DC_LOST_N = 256 };
// 一個 prompt 的 persist / snapat 對齊後的位置（pf_plan 算）：pin = 兩者（淘汰時最後才丟）、persist = 存完快照要寫 SSD 的
typedef struct { int pin[16], npin, persist[8], npersist; } pf_pins;

struct sm_engine {
    eng E;
    int cur;            // 單一對話模式的 slot
    char cache_dir[1024];
    bool trace;         // SALMON_TRACE：sm_engine_step 時記 trace
    eng_trace *trace_h; // trace 的 host 複本
    // 前綴快取 / 並發
    bool par;           // 用過 par_* API（並發模式：存續接用的非 cross 快照）
    unsigned long long clk, nf_bad;
    pf_pins pp;         // 正在算的 prompt 的
    int persist[8], npersist;
    int snapat[SM_PAR_SNAPAT_MAX], npin_at;
    int xs_n;
    int pf0[SM_PAR_MAX];
    float *par_lg;      // [SM_PAR_MAX][V]
    double cost[E_BMAX + 1];
    int cost_n[E_BMAX + 1];
    // drafter（eng_spec.c）：第一次要推測解碼時載入；dfa = 這次生成（gen_run）用了 eng_df_begin（收尾時 eng_df_end）
    eng_df *df;
    bool df_tried, dfa;
    char *dc_stage;      // SSD 快取的 pinned 暫存（2 × DC_STAGE，第一次用時配置）
    cudaEvent_t dc_ev[2]; // dc_get：兩半各自的拷貝做完了沒
    int dc_k;
    long long dcs[SM_DC_NSTAT]; // SSD 快取的累計（sm_engine_dc_stats；serve 的 /status 從別的執行緒讀：__atomic）
    dc_lost lost[DC_LOST_N];    // 最近的 DC_LOST_N 筆（環狀）
    int nlost;
    int lgr; // 最後一次 feed / pf_feed 的最後一個 token 的 logits 在 E->logits 第幾列（prompt 算完在裝置上取樣：pf_smp）
    cudaEvent_t smev;    // pf_smq 排的取樣做完了（第一次用時建立）
    int smn;             // pf_smq 排了幾個、還沒 pf_smw（0 = 沒有）
    int smr[E_BMAX];     // 各自的 logits 列（借用的位置）
    // 連續批次（sm_engine_par_pf_begin / sm_engine_par_pfstep）：各 slot 這次 prompt 的檢查點
    int cbck[SM_PAR_MAX][24], cbnck[SM_PAR_MAX];
    pf_pins cbpp[SM_PAR_MAX]; // 同上的 pp：幾個 prompt 交錯算，pfstep 存檢查點前換成那個 prompt 的
    eng_slot vslot; // SALMON_VERIFY_REUSE（eng_vr.c）：從頭重算用的 slot（編號 = slot 數，不與並發的 slot 共用）
    char fp_model[96]; // SSD 快取指紋的模型身分（GGUF：「|pf=<q8tc5|dec>|gguf=<主檔大小>-<檔頭雜湊>」；Ultra：空字串，指紋與以前相同）
    bool pf_dec;       // GGUF 且 SALMON_GGUF_PF_DEC：prompt 逐 token 走 decode（測試用的參考路徑；指紋另記 pf=dec）
    // vision：sm_engine_set_images 給的表，下一次以那個 slot 的 prompt 為輸入的呼叫（restore）取走。第 SM_PAR_MAX 格 = 單一對話模式（sid < 0）
    sm_img *pim[SM_PAR_MAX + 1];
    int pn[SM_PAR_MAX + 1];
    bool pset[SM_PAR_MAX + 1];
    eng_vis *vis; // 圖片 → embedding（eng_vis.c；第一次用到 sm_engine_vis_* 時建立）
};

static const char NOT_IMPL[] = "CUDA engine: not supported";
static void note(const char *what) { // 每種呼叫第一次失敗時寫一行（不洗版）
    static char seen[64][48];
    static int ns;
    for (int i = 0; i < ns; i++)
        if (!strcmp(seen[i], what)) return;
    if (ns < 64) snprintf(seen[ns++], sizeof seen[0], "%s", what);
    fprintf(stderr, "[engine] %s：%s\n", what, eng_err()[0] ? eng_err() : NOT_IMPL);
}

// GGUF 模型的身分（SSD 快取指紋用）：主檔大小 + 檔頭（metadata 與 tensor 表，[0, data0)）的 FNV-1a 64。
// 狀態另由 prefill 的算法決定：kpf 的 Q8_0 / BF16 prefill 是 pf=q8tc5；SALMON_GGUF_PF_DEC（逐 token 走 decode）是 pf=dec。
// 以前（只有逐 token）寫的 pf=dec 檔不會被 kpf 路徑讀到。q8tc5（dsens，2026-12-17）：q8tc4 加上第 11–39 層 dense GEMM 的 activation 改單片 int8（eng_pf.c 的 PF_ONE_L），數值不同、舊檔不讀（失效一次）；
// q8tc4：attention 的 qg 存 FP16、routed down 的 y 與殘差流 h 存區塊 int16，
// 數值與 q8tc 不同，舊的 pf=q8tc 檔不讀（q8tc2、q8tc3 是沒上線的測試版，也不讀）
static bool fp_model_gguf(sm_engine *e, char *err, size_t errlen) {
    const sm_gguf *g = e->E.m->gg;
    const int fd = g ? open(g->path, O_RDONLY | O_CLOEXEC) : -1;
    if (fd < 0) { snprintf(err, errlen, "SSD 快取指紋：開不了 GGUF 主檔"); return false; }
    uint64_t h = 1469598103934665603ull, done = 0;
    static unsigned char b[1 << 20];
    while (done < g->data0) {
        const size_t want = g->data0 - done < sizeof b ? (size_t)(g->data0 - done) : sizeof b;
        const ssize_t r = pread(fd, b, want, (off_t)done);
        if (r <= 0) { close(fd); snprintf(err, errlen, "SSD 快取指紋：讀 GGUF 檔頭失敗"); return false; }
        for (ssize_t i = 0; i < r; i++) h = (h ^ b[i]) * 1099511628211ull;
        done += (uint64_t)r;
    }
    close(fd);
    snprintf(e->fp_model, sizeof e->fp_model, "|pf=%s|gguf=%llu-%016llx", e->pf_dec ? "dec" : "q8tc5", (unsigned long long)g->fsize,
             (unsigned long long)h);
    return true;
}

sm_engine *sm_engine_open(const char *model_dir, int max_ctx, char *err, size_t errlen) {
    sm_engine *e = calloc(1, sizeof *e);
    int slots = getenv("SALMON_SLOTS") ? atoi(getenv("SALMON_SLOTS")) : 3;
    if (slots < 1) slots = 1;
    if (slots > SM_PAR_MAX) slots = SM_PAR_MAX;
    if (!eng_open(&e->E, model_dir, max_ctx, slots, err, errlen)) {
        eng_close(&e->E);
        free(e);
        return NULL;
    }
    e->trace = getenv("SALMON_TRACE") != NULL;
    e->pf_dec = e->E.gguf && getenv("SALMON_GGUF_PF_DEC");
    if (e->pf_dec) fprintf(stderr, "[engine] SALMON_GGUF_PF_DEC：prompt 逐 token 走 decode（測試用）\n");
    if (e->E.gguf && !fp_model_gguf(e, err, errlen)) {
        eng_close(&e->E);
        free(e);
        return NULL;
    }
    if (!eng_slot_alloc(&e->E, &e->E.slots[0])) {
        snprintf(err, errlen, "%s", eng_err());
        eng_close(&e->E);
        free(e);
        return NULL;
    }
    return e;
}

void sm_engine_close(sm_engine *e) {
    if (!e) return;
    if (e->E.s) cudaStreamSynchronize(e->E.s);
    eng_df_close(e->df);
    eng_vis_free(e->vis);
    eng_slot_free(&e->E, &e->vslot);
    free(e->vslot.hist);
    eng_close(&e->E);
    free(e->trace_h);
    if (e->dc_stage) cudaFreeHost(e->dc_stage);
    for (int i = 0; i < 2; i++) if (e->dc_ev[i]) cudaEventDestroy(e->dc_ev[i]);
    if (e->smev) cudaEventDestroy(e->smev);
    for (int i = 0; i <= SM_PAR_MAX; i++) free(e->pim[i]);
    free(e);
}

const char *sm_engine_backend_error(const sm_engine *e) { return e ? NULL : NOT_IMPL; } // NULL engine（單元測試）：照原本的訊息

static eng_slot *cur(sm_engine *e) { return &e->E.slots[e->cur]; }
// prefill 一段最多幾個 token（SALMON_GGUF_PF_DEC：pf_feed 逐 token 走 decode，一段不限）
static int pf_cap(const sm_engine *e) { return e->pf_dec ? INT_MAX / 2 : eng_pf_tmax(&e->E); }
// sm_gen 的取樣設定 → kops_sample 的一列（top_k 的換算在 kops 裡，同 make_dist）
static kops_samp ksamp(const sm_gen *g, unsigned long long rng) { return (kops_samp){{g->temperature, g->top_p, g->top_k}, rng}; }
// prompt 算完：第一個 token 在裝置上取樣（同 decode 的 kops_sample，logits 不拿回 host）。n 個，第 i 個的 logits 在 E->logits 第 r[i] 列，
// 依 *g[i] 取樣、*rng[i] 前進，token 寫到 out[i]；設定與結果借 sps_d / tok_d / bad_d 與 sps_h / stok_h 的第 r[i] 個（同一個 forward 裡
// decode 的列在前面、prompt 的列 r[i] 在它們之後：不碰 decode 列的取樣結果）。這些列的非有限值 prefill 時已經檢查過。
// pf_smq 把取樣排在 E->s 上、記 e->smev；pf_smw 只等這個 event（不等整條 stream）、讀結果。forward 一回來就排：之後排的工作
// （例如 prompt 最後一段延後寫的 MTP KV，eng_pf_mtp_flush）不擋第一個 token（同 host 取樣時）
static bool pf_smq(sm_engine *e, int n, const int *r, const sm_gen *const *g, unsigned long long *const *rng) {
    eng *E = &e->E;
    bool ok = e->smev || cudaEventCreateWithFlags(&e->smev, cudaEventDisableTiming) == cudaSuccess;
    for (int i = 0; ok && i < n; i++) {
        const int k = e->smr[i] = r[i];
        E->sps_h[k] = ksamp(g[i], *rng[i]);
        ok = cudaMemcpyAsync(E->sps_d + k, E->sps_h + k, sizeof(kops_samp), cudaMemcpyHostToDevice, E->s) == cudaSuccess &&
             !kops_sample(E->s, 1, E->logits + (size_t)k * E_V, E_V, E_V, E->sps_d + k, E->tok_d + k, E->bad_d + k, E->sws) &&
             cudaMemcpyAsync(E->stok_h + k, E->tok_d + k, 4, cudaMemcpyDeviceToHost, E->s) == cudaSuccess &&
             cudaMemcpyAsync(E->sps_h + k, E->sps_d + k, sizeof(kops_samp), cudaMemcpyDeviceToHost, E->s) == cudaSuccess;
    }
    ok = ok && cudaEventRecord(e->smev, E->s) == cudaSuccess;
    if (!ok) { note("prefill 後取樣"); cudaGetLastError(); return false; }
    e->smn = n;
    return true;
}
static bool pf_smw(sm_engine *e, unsigned long long *const *rng, int32_t *out) {
    eng *E = &e->E;
    const int n = e->smn;
    e->smn = 0;
    if (cudaEventSynchronize(e->smev) != cudaSuccess) { note("prefill 後取樣"); cudaGetLastError(); return false; }
    for (int i = 0; i < n; i++) { out[i] = E->stok_h[e->smr[i]]; *rng[i] = E->sps_h[e->smr[i]].rng; }
    return true;
}
// 單一序列：prompt 的最後一段（feed / pf_feed，帶 sg）排的取樣，等它（呼叫端進來時 e->smn = 0）
static bool pf_smp1(unsigned long long *rng, sm_engine *e, int32_t *out) {
    if (e->smn != 1) { note("prefill 後取樣：沒有排"); return false; }
    return pf_smw(e, &rng, out);
}

// ---- 單一對話
// 一個 slot 餵 n 個 token（≤ E_TMAX），fl 同 eng_fwd；最後一個 token 的 logits 在 E->logits 第 e->lgr 列（每列都算）。
// sg：prompt 的最後一段，forward 一回來就排第一個 token 的取樣（pf_smq，*sg、*srng；之後 pf_smp1 只等它）
static bool feed(sm_engine *e, eng_slot *S, const int32_t *t, int n, unsigned fl, const sm_gen *sg, unsigned long long *srng) {
    if (S->pos + n > e->E.max_ctx) return false;
    for (int i = 0; i < n; i++) // 逐 token 的路徑（decode 的 embed）只有文字：圖片位置（虛擬 id）只能走 kpf 的 prefill
        if (t[i] < 0) { eng_fail("位置 %d：圖片位置不能逐 token 算", S->pos + i); note("forward"); return false; }
    memcpy(e->E.in_tok, t, sizeof(int32_t) * (size_t)n);
    eng_seq q = {S, n, 0};
    if (!eng_fwd(&e->E, &q, 1, fl)) { note("forward"); return false; }
    e->lgr = n - 1;
    if (e->E.bad_h[n - 1]) { S->bad = true; return false; }
    if (sg && !pf_smq(e, 1, &e->lgr, &sg, &srng)) return false;
    return true;
}

// prefill 的一段（≤ eng_pf_tmax 個；EF_PF 與 fl）：一次 kpf 的 forward。
// lg：算最後一個 token 的 logits，在 E->logits 第 e->lgr 列（只在 lg 時算）；fl 帶 EF_LOGITS 時
// 也複製到 lg_h 第 0 列（要同時給 lg）。段中檢查點（nmid 個）見 eng_pf_fwd_ms。
// lg 且 sg：forward 一回來就排第一個 token 的取樣（pf_smq，*sg、*srng；之後 pf_smp1 只等它）
static bool pf_feed(sm_engine *e, eng_slot *S, const int32_t *t, int n, bool lg, unsigned fl, int nmid, const int *mid, const sm_gen *sg,
                    unsigned long long *srng) {
    eng *E = &e->E;
    if (S->pos + n > E->max_ctx) return false;
    if (e->pf_dec) { // SALMON_GGUF_PF_DEC（GGUF 的測試參考）：逐 token 走 decode（一次 1 個 token 的 forward；最後一個 token 的 logits 在第 0 列）
        if (nmid) { eng_fail("GGUF：逐 token 的 prompt 沒有段中檢查點"); note("prefill"); return false; }
        if (S->nimg) { eng_fail("GGUF：逐 token 的 prompt 不支援圖片"); note("prefill"); return false; }
        double ms = 0;
        for (int i = 0; i < n; i++) {
            const bool last = i + 1 == n;
            if (!feed(e, S, t + i, 1, last && lg ? fl : 0, last && lg ? sg : NULL, srng)) return false;
            ms += E->last_ms;
        }
        E->last_ms = ms;
        return true;
    }
    eng_pfseq q = {S, t, n, lg, nmid, {0}};
    if (nmid) memcpy(q.mid, mid, sizeof(int) * (size_t)nmid);
    if (!eng_pf_fwd_ms(E, &q, 1, EF_PF | fl)) { note("prefill"); return false; }
    e->lgr = 0;
    if (E->bad_h[0]) { S->bad = true; return false; }
    if (lg && sg && !pf_smq(e, 1, &e->lgr, &sg, &srng)) return false;
    return true;
}

const float *sm_engine_step(sm_engine *e, int32_t token, float *dump_layers) {
    eng_slot *S = cur(e);
    const bool tr = e->trace || dump_layers;
    if (!feed(e, S, &token, 1, EF_LOGITS | (tr ? EF_TRACE : 0), NULL, NULL)) return NULL;
    if (tr) {
        if (!e->trace_h) e->trace_h = malloc(sizeof(eng_trace));
        cudaMemcpyAsync(e->trace_h, e->E.trace_d, sizeof(eng_trace), cudaMemcpyDeviceToHost, e->E.s);
        cudaStreamSynchronize(e->E.s);
        if (dump_layers) memcpy(dump_layers, e->trace_h->resid_out, sizeof e->trace_h->resid_out);
    }
    return e->E.lg_h;
}

static int32_t argmax_h(const float *lg) {
    int best = 0;
    for (int v = 1; v < SM_VOCAB; v++) if (lg[v] > lg[best]) best = v;
    return best;
}

// greedy 生成 n 個：裝置端的 decode 迴圈（一個 graph、while 條件節點，host 不逐 token 同步）
int sm_engine_generate(sm_engine *e, int n, int32_t *out, double *gpu_ms) {
    eng *E = &e->E;
    eng_slot *S = cur(e);
    if (gpu_ms) *gpu_ms = 0;
    if (S->pos + n + 1 > E->max_ctx) n = E->max_ctx - S->pos - 1;
    if (n <= 0) return 0;
    const int32_t first = argmax_h(E->lg_h + 0); // 最後一次 step 的 logits（第 0 列）
    out[0] = first;
    if (n == 1) return 1;
    eng_ring *R = E->ring;
    R->n = 1; R->done = 0; R->cancel = 0; R->max = n; R->nstop = 0;
    R->ring[0] = first;
    if (cudaMemcpyAsync(E->tok_d, &first, 4, cudaMemcpyHostToDevice, E->s) != cudaSuccess) return 0;
    const kops_samp gr = {{0, 1, 0}, 0}; // greedy
    cudaEvent_t a, b;
    cudaEventCreate(&a); cudaEventCreate(&b);
    cudaEventRecord(a, E->s);
    if (!eng_loop_launch(E, S, &gr)) { note("generate"); return 0; }
    cudaEventRecord(b, E->s);
    if (!eng_sync(E)) { note("generate"); return 0; }
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a); cudaEventDestroy(b);
    if (gpu_ms) *gpu_ms = ms;
    const int got = R->n;
    for (int i = 0; i < got; i++) out[i] = R->ring[i];
    // host 的位置與歷史：迴圈餵了 ring[0 … got − 2]
    for (int i = 0; i + 1 < got; i++) S->hist[S->pos + 2 + i] = R->ring[i];
    S->pos += got - 1;
    S->vlen = S->pos;
    // 最後的 logits（下一個 token 的分佈）不在 host：之後的 step 會重算
    return got;
}

// prefill：每段（≤ eng_pf_tmax 個）一個 kpf forward，從目前的位置接著算
static bool img_take(sm_engine *e, int k, const int32_t *prompt, int np, const sm_img **im, int *n);
const float *sm_engine_prefill(sm_engine *e, const int32_t *ids, int n, float *dump, double *gpu_ms) {
    (void)dump;
    eng_slot *S = cur(e);
    // vision：從 0 起的 prompt 換上 set_images（sid < 0）給的表（沒給 = 純文字）；接著算的（pos > 0）照舊用目前的表
    if (e->pset[SM_PAR_MAX] || (S->pos == 0 && S->nimg)) {
        const sm_img *im;
        int ni;
        if (S->pos) { e->pset[SM_PAR_MAX] = false; eng_fail("圖片表只能給從頭算的 prompt"); note("prefill"); return NULL; }
        if (!img_take(e, SM_PAR_MAX, ids, n, &im, &ni) || !eng_pf_mtp_flush(&e->E) || !eng_img_set(&e->E, S, im, ni)) { note("prefill"); return NULL; }
    }
    const int cap = pf_cap(e);
    double t = 0;
    for (int i = 0; i < n; i += cap) {
        const int m = n - i < cap ? n - i : cap;
        if (!pf_feed(e, S, ids + i, m, i + m == n, i + m == n ? (EF_LOGITS | EF_LAST) : 0, 0, NULL, NULL, NULL)) return NULL;
        t += e->E.last_ms;
    }
    if (gpu_ms) *gpu_ms = t;
    return e->E.lg_h;
}
static eng_df *df_get(sm_engine *e);
// 驗證 k 個 token（目前位置起）的 GPU ms，reps 次取最快（同 v1.8.0：狀態與位置不變；目前位置之後的 KV / hist 被寫過，之後會蓋掉）。
// 有 DFlash2 時照推測解碼的驗證送 tap（同一份 graph：serve 啟動時的暖機就是推測解碼要用的 graph；量的時間含 tap）
double sm_engine_vb_bench(sm_engine *e, const int32_t *toks, int k, int reps) {
    eng *E = &e->E;
    eng_slot *S = cur(e);
    if (k < 1 || k > E_TMAX || S->pos + k > E->max_ctx) return -1;
    eng_df *D = df_get(e);
    if (D) eng_df_tap(D, E);
    double best = 1e30;
    for (int r = 0; r < reps && best > 0; r++) {
        if (!eng_verify(E, S, toks, k, 0)) { note("vb_bench"); best = -1; break; }
        if (E->last_ms > 0 && E->last_ms < best) best = E->last_ms;
    }
    if (D) eng_df_end(D, E);
    return best > 0 && best < 1e30 ? best : -1;
}
eng *sm_engine_eng(sm_engine *e) { return &e->E; }
const sm_model *sm_engine_model(const sm_engine *e) { return e->E.m; }
const char *sm_engine_backend_name(void) { return "cuda"; }
size_t sm_engine_trace_bytes(void) { return sizeof(eng_trace); }
// ---------------------------------------------------------------- 沒有的功能（還沒有猜測模型）
int32_t sm_engine_mtp_draft(sm_engine *e, int32_t next, int pos, double *gpu_ms) { (void)e; (void)next; (void)pos; if (gpu_ms) *gpu_ms = 0; return -1; }
int32_t sm_engine_mtp_chain(sm_engine *e, int32_t next, int pos, double *gpu_ms) { (void)e; (void)next; (void)pos; if (gpu_ms) *gpu_ms = 0; return -1; }
int sm_engine_generate_mtp(sm_engine *e, const int32_t *prompt, int np, int n, int32_t *out, int *stats, double *times) {
    (void)e; (void)prompt; (void)np; (void)n; (void)out; (void)stats; (void)times;
    note("generate_mtp");
    return -1;
}
int sm_engine_hctest(sm_engine *e, const char *dir) { (void)e; (void)dir; note("hctest"); return -1; }
// 第一次要用時載入 DFlash2（沒有打包檔 → NULL：照一般 decode）
static eng_df *df_get(sm_engine *e) {
    if (!e->df_tried) {
        char err[1024];
        e->df_tried = true;
        e->df = eng_df_open(&e->E, err, sizeof err);
        if (!e->df && err[0]) fprintf(stderr, "[engine] drafter 載入失敗（不推測解碼）：%s\n", err);
    }
    return e->df;
}
int sm_engine_df_test(sm_engine *e, const float *feats, const int32_t *toks, int n, int npr) {
    eng_df *D = df_get(e);
    if (!D) { fprintf(stderr, "沒有載入 DFlash2\n"); return 1; }
    return eng_df_test(D, &e->E, feats, toks, n, npr);
}
const void *sm_engine_trace_vb(sm_engine *e, const int32_t *toks, int k) { (void)e; (void)toks; (void)k; return NULL; }
const void *sm_engine_trace_buf(sm_engine *e, int tok) { (void)tok; return e ? e->trace_h : NULL; } // eng_trace（eng_core.h）的 host 複本
const float *sm_engine_par_vstep(sm_engine *e, const int *sids, const int *n, const int32_t *toks, int B, double *gpu_ms) {
    (void)e; (void)sids; (void)n; (void)toks; (void)B;
    if (gpu_ms) *gpu_ms = 0;
    return NULL;
}
int sm_engine_par_vaccept(sm_engine *e, const int *acc, const int32_t *nx) { (void)e; (void)acc; (void)nx; return -1; }
int sm_engine_par_vdraft(sm_engine *e, const int *sids, const int32_t *anchors, int B) { (void)e; (void)sids; (void)anchors; (void)B; return -1; }
void sm_engine_par_keepdf(sm_engine *e, bool on) { (void)e; (void)on; }
int sm_engine_par_draft(sm_engine *e, int sid, int32_t *dr, float *pr) { (void)e; (void)sid; (void)dr; (void)pr; return 0; }

void sm_engine_reset(sm_engine *e) { if (e) eng_slot_reset(&e->E, cur(e)); }
int sm_engine_pos(const sm_engine *e) { return e ? e->E.slots[e->cur].pos : 0; }
sm_gpu *sm_engine_gpu(sm_engine *e) { return e ? e->E.g : NULL; }
double sm_engine_last_gpu_ms(const sm_engine *e) { return e ? e->E.last_ms : 0; }
int sm_engine_par_slots(sm_engine *e) { return e ? e->E.nslots : 0; }

// ================================================================ 前綴快取（同 v1.8.0 的 slot / 快照 / SSD；見 engine.c）
// PF：單獨跑的長 prompt 每幾個 token 問一次讓不讓（新來的請求最壞約等一段，6144 約 1.8 秒；16K 分 3 段）。
// PF_TAIL：讓出的分段之後剩這麼多以內的尾巴併進前一段（見 gen_run1 的 prefill）
enum { CK = 64, PF = 6144, PF_TAIL = PF / 8 };
static double env_f(const char *k, double d) { const char *v = getenv(k); return v && *v ? atof(v) : d; }
static int lcp(const int32_t *a, int na, const int32_t *b, int nb) {
    int n = na < nb ? na : nb, i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
}
static bool sn_cross(const eng_snap *n) { return n->pos > 0 && n->exact && n->pos % CK == 0; }
static bool sn_cont(const eng_snap *n, int np, int tag) { return tag >= 0 && n->tag == tag && n->pos == np - 1; }
static bool sn_ok(const eng_snap *n, int np, int tag) { return n->pos > 0 && n->pos <= np - 1 && (sn_cross(n) || sn_cont(n, np, tag)); }
static int toks_n(const eng_slot *S) { return S->kvlen; }
static const int32_t *toks(const eng_slot *S) { return S->hist + 2; }

static int snap_cap(sm_engine *e) {
    if (!e->par) return E_SNAP_MAX;
    if (getenv("SALMON_PAR_SNAPS")) { int v = atoi(getenv("SALMON_PAR_SNAPS")); return v < 1 ? 1 : v > E_SNAP_MAX ? E_SNAP_MAX : v; }
    int used = 0;
    for (int i = 0; i < e->E.nslots; i++) used += e->E.slots[i].live;
    int c = 24 / (used ? used : 1);
    return c < 4 ? 4 : c > E_SNAP_MAX ? E_SNAP_MAX : c;
}
static bool is_pin(sm_engine *e, int pos) {
    for (int i = 0; i < e->pp.npin; i++) if (e->pp.pin[i] == pos) return true;
    return false;
}
// 狀態 src（位置 pos；src = NULL 是目前狀態、pos = S->pos）存成快照（policy 同 v1.8.0 snap_save_k）。
// exact：src 與從 0 開始的 prefill 逐位元相同
static void snap_put_at(sm_engine *e, eng_slot *S, const void *src, int pos, bool exact) {
    eng *E = &e->E;
    if (pos <= 0 || S->bad) return;
    const bool cross = exact && pos % CK == 0;
    if (!e->par && !cross) return; // 非並發：只存跨請求能用的
    int at = -1;
    for (int i = 0; i < S->nsnap; i++)
        if (S->snaps[i].pos == pos) {
            if (sn_cross(&S->snaps[i]) && !cross) return;
            at = i;
        }
    if (at < 0 && !cross)
        for (int i = 0; i < S->nsnap; i++) if (!sn_cross(&S->snaps[i])) at = i;
    if (at < 0 && S->nsnap < snap_cap(e)) {
        if (!eng_snap_save(E, S, src, pos)) { note("snapshot"); return; }
        at = S->nsnap - 1;
    } else {
        if (at < 0) { // 滿了：最舊的非 cross；否則最短、不是最長、沒 pin 的 cross（同長取最舊）；再不行就忽略 pin
            int lon = 0;
            for (int i = 1; i < S->nsnap; i++) if (S->snaps[i].pos > S->snaps[lon].pos) lon = i;
            for (int i = 0; i < S->nsnap; i++)
                if (!sn_cross(&S->snaps[i]) && (at < 0 || S->snaps[i].age < S->snaps[at].age)) at = i;
            for (int pass = 0; pass < 2 && at < 0; pass++)
                for (int i = 0; i < S->nsnap; i++) {
                    if (i == lon || (!pass && S->snaps[i].pin)) continue;
                    if (at < 0 || S->snaps[i].pos < S->snaps[at].pos || (S->snaps[i].pos == S->snaps[at].pos && S->snaps[i].age < S->snaps[at].age)) at = i;
                }
            if (at < 0) at = 0;
        }
        if (!eng_snap_store(E, S, at, src, pos)) { note("snapshot"); return; }
    }
    eng_snap *n = &S->snaps[at];
    n->exact = exact;
    n->pin = is_pin(e, pos);
    n->tag = e->par ? S->tag : -1;
    n->age = ++e->clk;
}
static void snap_put(sm_engine *e, eng_slot *S) { snap_put_at(e, S, NULL, S->pos, S->exact == S->pos); }
static void snap_inval(sm_engine *e, eng_slot *S, int common) { // 比共同前綴長的快照都不能用
    for (int i = S->nsnap - 1; i >= 0; i--)
        if (S->snaps[i].pos > common) eng_snap_drop(&e->E, S, i);
}
static int snap_best(const eng_slot *S, int np, int tag) {
    int b = -1;
    for (int i = 0; i < S->nsnap; i++)
        if (sn_ok(&S->snaps[i], np, tag) && (b < 0 || S->snaps[i].pos > S->snaps[b].pos)) b = i;
    return b;
}
static int snap_keep(const eng_slot *S) { // 最長的 cross（≤ kvlen）
    int k = 0;
    for (int i = 0; i < S->nsnap; i++) if (sn_cross(&S->snaps[i]) && S->snaps[i].pos <= S->kvlen && S->snaps[i].pos > k) k = S->snaps[i].pos;
    return k;
}

// NaN / inf：狀態與快照全部作廢
static void poison(sm_engine *e, eng_slot *S) {
    for (int i = S->nsnap - 1; i >= 0; i--) eng_snap_drop(&e->E, S, i);
    eng_slot_reset(&e->E, S);
    S->kvlen = 0;
    e->nf_bad |= 1ull << S->id;
    eng_vr_note(S->id, "non-finite logits: state dropped; ");
    fprintf(stderr, "[engine] slot %d：logits 有 NaN / inf，狀態與快照丟掉\n", S->id);
}

// ---------------------------------------------------------------- vision：圖片表
static int32_t img_ple(const sm_img *g) { return g->ple ? g->ple : SM_IMG_TOKEN; }
static bool img_same(const sm_img *a, const sm_img *b) {
    return a->r0 == b->r0 && a->gh == b->gh && a->gw == b->gw && img_ple(a) == img_ple(b) && !memcmp(a->sha, b->sha, 32);
}
// token 的共同前綴 c（tokens 在 [0, c) 相同）之內，兩張表的圖都要一樣（r0、gh、gw、ple、完整 sha）；第一張不一樣的圖從它的 r0 起不算共同。
// 兩表都依 r0 遞增：合併走一次
static int img_lcp(const sm_img *a, int na, const sm_img *b, int nb, int c) {
    int i = 0, j = 0;
    while ((i < na && a[i].r0 < c) || (j < nb && b[j].r0 < c)) {
        const int ra = i < na ? a[i].r0 : INT_MAX, rb = j < nb ? b[j].r0 : INT_MAX;
        if (ra != rb || !img_same(&a[i], &b[j])) return ra < rb ? ra : rb;
        i++, j++;
    }
    return c;
}
// ---------------------------------------------------------------- SSD 快取（QWC5：Qwen4 的狀態 + 分頁的 KV；QWC3（連續的 KV）、
// QWC4（狀態存 BF16 的試作，7701eb4）、QWC2（Qwen3.8）排列不同，都不讀）
_Static_assert(sizeof(kops_gdn_st) == 4, "SSD 快取把整個遞迴狀態當 FP32 檢查有限值（kops.h 的 kops_gdn_st）");
typedef struct { char magic[4]; uint32_t len, last_eos, fp; uint64_t hash; } qwc_hdr;
static uint64_t tok_hash(const int32_t *t, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) h = (h ^ (uint32_t)t[i]) * 1099511628211ull;
    return h;
}
static uint32_t qwc_fp(const sm_engine *e) { // 狀態由模型與 prefill 的格式決定（逐位元），不同的檔不能混用
    char s[2048];
    // pf=tc：prefill 一律是 kpf（字串照舊，現有的檔還能讀；以前借 decode forward 算的 prefill 是 pf=dec，指紋不同、不會讀到）。
    // Ultra 的字串不變（e->fp_model 是空字串）；GGUF 另接模型身分（fp_model_gguf），Ultra 留下的檔不會被讀到
    snprintf(s, sizeof s, "qwenark-cuda-1|%s|%s|pf=tc%s", getenv("SALMON_GGUF") ? getenv("SALMON_GGUF") : "", getenv("SALMON_GGUF_PARTS") ? getenv("SALMON_GGUF_PARTS") : "",
             e->fp_model);
    uint64_t h = 1469598103934665603ull;
    for (const char *c = s; *c; c++) h = (h ^ (uint8_t)*c) * 1099511628211ull;
    return (uint32_t)(h ^ (h >> 32)) | 1u;
}
static int last_eos_of(const eng_slot *S, int len) {
    for (int i = len - 1; i >= 0; i--) if (S->hist[2 + i] == E_EOS) return i + 1;
    return 1;
}
static double dc_lim(void) { return env_f("SALMON_CACHE_GB", 20) * 1e9; } // SSD 快取目錄的上限（位元組）
static double evict_min(void) { return env_f("SALMON_EVICT_PERSIST_MIN", 4096); } // slot 釋放時至少這麼長的狀態才寫 SSD
static void dc_add(sm_engine *e, int k, long long v) { __atomic_fetch_add(&e->dcs[k], v, __ATOMIC_RELAXED); }
void sm_engine_dc_stats(sm_engine *e, long long out[SM_DC_NSTAT]) {
    for (int k = 0; k < SM_DC_NSTAT; k++) out[k] = e ? __atomic_load_n(&e->dcs[k], __ATOMIC_RELAXED) : 0;
}
static void dc_lost_put(sm_engine *e, uint64_t h, int len, char why) {
    e->lost[e->nlost % DC_LOST_N] = (dc_lost){h, len, why};
    e->nlost++;
}
// prompt 的前綴裡最長的、記在 dc_lost 的狀態（have < len ≤ np − 1）：回傳原因（0 = 沒有），長度寫到 *len
static char dc_lost_find(const sm_engine *e, const int32_t *prompt, int np, int have, int *len) {
    char w = 0;
    *len = 0;
    const int n = e->nlost < DC_LOST_N ? e->nlost : DC_LOST_N;
    for (int i = 0; i < n; i++) {
        const dc_lost *l = &e->lost[i];
        if (l->len > have && l->len <= np - 1 && l->len > *len && tok_hash(prompt, l->len) == l->h) { *len = l->len; w = l->why; }
    }
    return w;
}
static const char *dc_lost_why(char w) {
    return w == 'e' ? "在 slot 釋放時沒寫 SSD" : w == 'f' ? "在 slot 釋放時寫 SSD 失敗" : w == 't' ? "在 slot 換 prompt 時丟掉（沒寫 SSD）"
         : w == 'd' ? "的檔已被 SSD 快取上限刪掉" : "?";
}
static void dc_trim_dir(sm_engine *e) {
    const double lim = dc_lim();
    const uint32_t fp = qwc_fp(e);
    for (;;) {
        DIR *d = opendir(e->cache_dir);
        if (!d) return;
        double tot = 0, osz = 0;
        time_t oldest = 0;
        char op[1400] = "";
        for (struct dirent *de; (de = readdir(d));) {
            const size_t l = strlen(de->d_name);
            if (l < 5 || strcmp(de->d_name + l - 4, ".qwc")) continue;
            char p[1400];
            snprintf(p, sizeof p, "%s/%s", e->cache_dir, de->d_name);
            struct stat sb;
            if (stat(p, &sb)) continue;
            tot += (double)sb.st_size;
            if (!op[0] || sb.st_atime < oldest) { oldest = sb.st_atime; osz = (double)sb.st_size; snprintf(op, sizeof op, "%s", p); }
        }
        closedir(d);
        if (tot <= lim || !op[0] || unlink(op)) return; // 刪不掉：再掃一次還是同一個檔，停
        dc_add(e, SM_DC_DELETED, 1);
        const char *b = strrchr(op, '/');
        b = b ? b + 1 : op;
        unsigned long long h;
        unsigned f;
        int len = 0;
        if (sscanf(b, "%16llx_%8x_%d.qwc", &h, &f, &len) == 3 && f == fp) dc_lost_put(e, h, len, 'd');
        fprintf(stderr, "[ssd] SSD 快取超過 %.0f GB：刪掉 %s（%d 個 token，%.2f GB）\n", lim / 1e9, b, len, osz / 1e9);
    }
}
// 要寫到 SSD（或剛讀回）的內容全是有限值嗎（同 v1.8.0 的 dc_finite；dc_put / dc_get 逐段、dc_put_kv / dc_get_kv 逐頁檢查）：
// 狀態（FP32），每個 attention 層的 K、V、區塊 key（FP16）與 rawk（BF16）
static bool fin_f32(const void *p, size_t bytes) {
    const uint32_t *w = p;
    uint32_t bad = 0;
    for (size_t i = 0; i < bytes / 4; i++) bad |= (w[i] & 0x7f800000u) == 0x7f800000u;
    return !bad;
}
static bool fin_f16(const void *p, size_t bytes) {
    const uint16_t *w = p;
    uint32_t bad = 0;
    for (size_t i = 0; i < bytes / 2; i++) bad |= (w[i] & 0x7c00u) == 0x7c00u;
    return !bad;
}
// SSD 快取的狀態與 KV 經 pinned 的暫存分段搬（每段 DC_STAGE），邊搬邊檢查有限值。
// 一次 cudaMemcpy 到 / 從 malloc 的 pageable 緩衝區在 GB10 上只有 ~130 MB/s：persist 點在 prefill 中間同步寫，
// 44K 的 prompt（1.5 GB）光讀回就 11 秒，pinned 分段不到 1 秒。讀檔（dc_get）用兩半輪流：讀下一段時上一段在拷貝
enum { DC_STAGE = 64 << 20 };
static bool dc_stage_get(sm_engine *e) {
    if (e->dc_stage) return true;
    if (cudaMallocHost((void **)&e->dc_stage, 2 * (size_t)DC_STAGE) != cudaSuccess) { e->dc_stage = NULL; return false; }
    if (cudaEventCreateWithFlags(&e->dc_ev[0], cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&e->dc_ev[1], cudaEventDisableTiming) != cudaSuccess) return false;
    return true;
}
static bool dc_get(sm_engine *e, FILE *fi, void *dev, size_t n, bool f16, bool *nf) {
    for (size_t o = 0; o < n; o += DC_STAGE) {
        const size_t m = n - o < DC_STAGE ? n - o : DC_STAGE;
        const int k = e->dc_k;
        char *b = e->dc_stage + (size_t)k * DC_STAGE;
        if (cudaEventSynchronize(e->dc_ev[k]) != cudaSuccess || fread(b, 1, m, fi) != m) return false; // 這一半上次的拷貝做完了
        if (!(f16 ? fin_f16 : fin_f32)(b, m)) { *nf = true; return false; }
        if (cudaMemcpyAsync((char *)dev + o, b, m, cudaMemcpyHostToDevice, e->E.s) != cudaSuccess || cudaEventRecord(e->dc_ev[k], e->E.s) != cudaSuccess)
            return false;
        e->dc_k = k ^ 1;
    }
    return true;
}
// 讀回（dc_put / dc_put_kv）也走 E->s：E->s 是 non-blocking，legacy stream 的 cudaMemcpy 不等它。ck_save 的快照複製
// （eng_snap_save）在 E->s 上排在 forward 之後，用 cudaMemcpy 會先讀到快照緩衝區的舊內容，寫進 SSD 的狀態就錯了
static bool dc_put(sm_engine *e, FILE *fo, const void *dev, size_t n, bool f16, bool *nf) {
    for (size_t o = 0; o < n; o += DC_STAGE) {
        const size_t m = n - o < DC_STAGE ? n - o : DC_STAGE;
        if (cudaMemcpyAsync(e->dc_stage, (const char *)dev + o, m, cudaMemcpyDeviceToHost, e->E.s) != cudaSuccess ||
            cudaStreamSynchronize(e->E.s) != cudaSuccess)
            return false;
        if (!(f16 ? fin_f16 : fin_f32)(e->dc_stage, m)) { *nf = true; return false; }
        if (fwrite(e->dc_stage, 1, m, fo) != m) return false;
    }
    return true;
}
static bool fin_bf16(const void *p, size_t bytes) {
    const uint16_t *w = p;
    uint32_t bad = 0;
    for (size_t i = 0; i < bytes / 2; i++) bad |= (w[i] & 0x7f80u) == 0x7f80u;
    return !bad;
}
// 一頁 KV 全是有限值嗎（每個 attention 層：K、V、區塊 key 是 FP16，rawk 是 BF16）
static bool fin_kv(const char *p, size_t pb) {
    bool ok = true;
    for (size_t o = 0; o < pb; o += KOPS_KV_LBYTES)
        ok &= fin_f16(p + o + KOPS_KV_K16, KOPS_KV_RK - KOPS_KV_K16) && fin_bf16(p + o + KOPS_KV_RK, KOPS_KV_KB - KOPS_KV_RK) &&
              fin_f16(p + o + KOPS_KV_KB, KOPS_KV_LBYTES - KOPS_KV_KB);
    return ok;
}
// KV 的前 np 頁（整頁，排列同頁池）
static bool dc_put_kv(sm_engine *e, FILE *fo, eng_slot *S, int np, bool *nf) {
    const size_t pb = eng_kv_page_bytes(&e->E);
    const int per = (int)(DC_STAGE / pb);
    for (int i = 0; i < np; i += per) {
        const int n = np - i < per ? np - i : per;
        for (int j = 0; j < n; j++)
            if (cudaMemcpyAsync(e->dc_stage + (size_t)j * pb, eng_kv_page(&e->E, S, i + j), pb, cudaMemcpyDeviceToHost, e->E.s) != cudaSuccess) return false;
        if (cudaStreamSynchronize(e->E.s) != cudaSuccess) return false;
        for (int j = 0; j < n; j++) if (!fin_kv(e->dc_stage + (size_t)j * pb, pb)) { *nf = true; return false; }
        if (fwrite(e->dc_stage, pb, (size_t)n, fo) != (size_t)n) return false;
    }
    return true;
}
static bool dc_get_kv(sm_engine *e, FILE *fi, eng_slot *S, int np, bool *nf) {
    const size_t pb = eng_kv_page_bytes(&e->E);
    const int per = (int)(DC_STAGE / pb);
    for (int i = 0; i < np; i += per) {
        const int n = np - i < per ? np - i : per;
        const int k = e->dc_k;
        char *b = e->dc_stage + (size_t)k * DC_STAGE;
        if (cudaEventSynchronize(e->dc_ev[k]) != cudaSuccess || fread(b, pb, (size_t)n, fi) != (size_t)n) return false; // 這一半上次的拷貝做完了
        for (int j = 0; j < n; j++) if (!fin_kv(b + (size_t)j * pb, pb)) { *nf = true; return false; }
        for (int j = 0; j < n; j++)
            if (cudaMemcpyAsync(eng_kv_page(&e->E, S, i + j), b + (size_t)j * pb, pb, cudaMemcpyHostToDevice, e->E.s) != cudaSuccess) return false;
        if (cudaEventRecord(e->dc_ev[k], e->E.s) != cudaSuccess) return false;
        e->dc_k = k ^ 1;
    }
    return true;
}
// 快照 i（cross，位置 len）+ KV 前 len 個 token 寫成檔案（狀態，再 KV 的前 len / 64 頁）
// QWC6 的圖片表：uint32 張數，每張 {int32 r0, gh, gw, ple; uint8 sha[32]}（ple 是實際用的 token）
typedef struct { int32_t r0, gh, gw, ple; uint8_t sha[32]; } qwc_img;
static bool dc_put_img(FILE *fo, const sm_img *im, int n) {
    const uint32_t u = (uint32_t)n;
    if (fwrite(&u, 4, 1, fo) != 1) return false;
    for (int i = 0; i < n; i++) {
        qwc_img w = {im[i].r0, im[i].gh, im[i].gw, img_ple(&im[i]), {0}};
        memcpy(w.sha, im[i].sha, 32);
        if (fwrite(&w, sizeof w, 1, fo) != 1) return false;
    }
    return true;
}
// 檔裡的圖片表要與 slot 的表（這個 prompt 的）在前 len 個 token 內一樣
static bool dc_get_img(FILE *fi, const eng_slot *S, int len) {
    uint32_t u;
    int nim = 0;
    while (nim < S->nimg && S->img[nim].r0 < len) nim++;
    if (fread(&u, 4, 1, fi) != 1 || u != (uint32_t)nim) return false;
    for (int i = 0; i < nim; i++) {
        qwc_img w;
        if (fread(&w, sizeof w, 1, fi) != 1) return false;
        sm_img g = {w.r0, w.gh, w.gw, {0}, NULL, w.ple};
        memcpy(g.sha, w.sha, 32);
        if (!img_same(&g, &S->img[i])) return false;
    }
    return true;
}
// 快照 i 寫成 SSD 檔；回傳 true = SSD 現在有這個檔（剛寫的或本來就有）。ev：slot 釋放之前寫的（log 寫「釋放」、本來就有也寫一行；
// 否則是 persist 點）。寫了、失敗、檔太大都在 stderr 寫一行 [ssd]
static bool dc_write(sm_engine *e, eng_slot *S, int i, bool ev) {
    const eng_snap *n = &S->snaps[i];
    const int len = n->pos;
    if (!e->cache_dir[0] || len < 256 || !sn_cross(n) || len > S->kvlen) return false;
    const char *src = ev ? "釋放" : "persist";
    // 檔比整個快取目錄的上限還大：寫了 dc_trim_dir 也會馬上刪掉（連同其他檔），不寫
    const double fb = (double)E_STATE_BYTES + (double)(len / KOPS_KV_PAGE) * (double)eng_kv_page_bytes(&e->E) + 12.0 * len;
    if (fb > dc_lim()) {
        dc_add(e, SM_DC_WRITE_FAILED, 1);
        fprintf(stderr, "[ssd] 不寫（%s slot %d）：%d 個 token 的檔約 %.2f GB，超過 SSD 快取上限 %.0f GB\n", src, S->id, len, fb / 1e9, dc_lim() / 1e9);
        return false;
    }
    const uint32_t fp = qwc_fp(e);
    const uint64_t h = tok_hash(toks(S), len);
    char path[1400], tmp[1500];
    snprintf(path, sizeof path, "%s/%016llx_%08x_%d.qwc", e->cache_dir, (unsigned long long)h, fp, len);
    if (!access(path, F_OK)) {
        if (ev) fprintf(stderr, "[ssd] 不寫（釋放 slot %d）：%d 個 token 的檔已經有了\n", S->id, len);
        return true;
    }
    const double t0 = sm_now();
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    const char *why = NULL; // 失敗的原因
    int er = 0;
    long wb = 0;
    bool nf = false;
    FILE *fo = NULL;
    if (!dc_stage_get(e)) why = "pinned 暫存配置失敗";
    else if (!(fo = fopen(tmp, "wb"))) { why = "開不了暫存檔"; er = errno; }
    else {
        errno = 0; // 之後失敗時 errno 只看寫檔的（access 剛留下 ENOENT；CUDA 的錯不設 errno）
        // vision：前 len 個 token 有圖時是 QWC6（QWC5 之後接圖片表），純文字照舊是 QWC5
        int nim = 0;
        while (nim < S->nimg && S->img[nim].r0 < len) nim++;
        qwc_hdr hd = {{'Q', 'W', 'C', nim ? '6' : '5'}, (uint32_t)len, (uint32_t)last_eos_of(S, len), fp, h};
        bool ok = fwrite(&hd, sizeof hd, 1, fo) == 1 && fwrite(toks(S), 4, (size_t)len, fo) == (size_t)len &&
                  fwrite(S->hist, 4, (size_t)len + 2, fo) == (size_t)len + 2 && fwrite(S->hist, 4, (size_t)len + 2, fo) == (size_t)len + 2;
        if (ok && nim) ok = dc_put_img(fo, S->img, nim);
        ok = ok && dc_put(e, fo, n->d.dev, E_STATE_BYTES, false, &nf) &&
                  dc_put_kv(e, fo, S, len / KOPS_KV_PAGE, &nf);
        if (!ok) er = errno;
        if (nf) fprintf(stderr, "[nan] 要寫到 SSD 的狀態（%d 個 token）有非有限值：不寫\n", len);
        wb = ftell(fo);
        if (fclose(fo) != 0 && ok) { ok = false; er = errno; }
        if (!ok) why = nf ? "狀態或 KV 有非有限值" : "寫檔失敗";
        else if (rename(tmp, path) != 0) { why = "改名失敗"; er = errno; }
        if (!ok) unlink(tmp);
    }
    if (why) {
        dc_add(e, SM_DC_WRITE_FAILED, 1);
        fprintf(stderr, "[ssd] 寫入失敗（%s slot %d）：%d 個 token：%s%s%s%s\n", src, S->id, len, why, er ? "（" : "", er ? strerror(er) : "", er ? "）" : "");
        return false;
    }
    dc_add(e, SM_DC_WRITTEN, 1);
    dc_add(e, SM_DC_WRITE_BYTES, wb);
    fprintf(stderr, "[ssd] 寫入（%s slot %d）：%d 個 token，%.2f GB，%.0f ms\n", src, S->id, len, wb / 1e9, (sm_now() - t0) * 1e3);
    if (getenv("SALMON_CACHE_DBG")) fprintf(stderr, "[cache] 寫 SSD：%d 個 token（%s）\n", len, path);
    dc_trim_dir(e);
    return true;
}
// 找最長的檔（min_len < len ≤ np − 1、64 的倍數、雜湊相同）：回傳長度（0 = 沒有），路徑寫到 bp
static int dc_find(sm_engine *e, const int32_t *prompt, int np, int min_len, char *bp, size_t nbp, bool dbg) {
    DIR *d = opendir(e->cache_dir);
    if (!d) return 0;
    const uint32_t fp = qwc_fp(e);
    if (dbg && getenv("SALMON_CACHE_DBG")) fprintf(stderr, "[cache] 找 SSD 檔：指紋 %08x\n", fp);
    int best = 0;
    for (struct dirent *de; (de = readdir(d));) {
        unsigned long long h;
        unsigned f;
        int len;
        if (sscanf(de->d_name, "%16llx_%8x_%d.qwc", &h, &f, &len) != 3 || f != fp || len <= min_len || len > np - 1 || len % CK || len <= best) continue;
        const size_t l = strlen(de->d_name);
        if (l < 4 || strcmp(de->d_name + l - 4, ".qwc")) continue;
        if (tok_hash(prompt, len) != h) continue;
        best = len;
        snprintf(bp, nbp, "%s/%s", e->cache_dir, de->d_name);
    }
    closedir(d);
    return best;
}
// SSD 沒有可用的檔：這個 prompt 的前綴（比 have 長的）有沒有在 dc_lost 裡，寫進 log（沒有 = 沒存過：新內容，或那段狀態太久以前離開）
static void dc_miss_log(sm_engine *e, const eng_slot *S, const int32_t *prompt, int np, int have) {
    int ll;
    const char w = dc_lost_find(e, prompt, np, have, &ll);
    if (w) fprintf(stderr, "[ssd] 讀不到（slot %d）：prompt %d 個 token、已有 %d；這個前綴 %d 個 token 的狀態%s\n", S->id, np, have, ll, dc_lost_why(w));
    else fprintf(stderr, "[ssd] 讀不到（slot %d）：prompt %d 個 token、已有 %d；最近 %d 筆丟掉的狀態裡沒有這個前綴\n", S->id, np, have, DC_LOST_N);
}
// 讀最長的檔（dc_find）進 slot S。回傳讀到的長度（0 = 沒有）
static int dc_load(sm_engine *e, eng_slot *S, const int32_t *prompt, int np, int min_len) {
    eng *E = &e->E;
    if (!e->cache_dir[0]) return 0;
    const double t0 = sm_now();
    char bp[1400] = "";
    const int best = dc_find(e, prompt, np, min_len, bp, sizeof bp, true);
    if (!best) {
        dc_add(e, SM_DC_READ_MISSES, 1);
        dc_miss_log(e, S, prompt, np, min_len);
        return 0;
    }
    const char *bn = strrchr(bp, '/') ? strrchr(bp, '/') + 1 : bp;
    FILE *fi = fopen(bp, "rb");
    if (!fi) {
        const int er = errno;
        dc_add(e, SM_DC_READ_FAILED, 1);
        fprintf(stderr, "[ssd] 讀回失敗（slot %d）：%s：開不了檔（%s）\n", S->id, bn, strerror(er));
        return 0;
    }
    const int len = best;
    const uint32_t fp = qwc_fp(e);
    qwc_hdr hd;
    int32_t *tk = malloc(sizeof(int32_t) * ((size_t)len * 3 + 4));
    bool nf = false;
    // QWC6（有圖）：圖片表也要一樣（token 的雜湊與虛擬 id 都只有 31 位元，完整的 sha 在這裡比）；QWC5：前 len 個 token 沒有虛擬 id，
    // 這個 prompt 在那裡也就沒有圖（img_check）。why：失敗的原因（順序同以前一個 && 串起來的檢查）
    const char *why = NULL;
    if (!tk) why = "記憶體不夠";
    else if (!dc_stage_get(e)) why = "pinned 暫存配置失敗";
    else if (fread(&hd, sizeof hd, 1, fi) != 1 || (memcmp(hd.magic, "QWC5", 4) && memcmp(hd.magic, "QWC6", 4))) why = "檔頭不對";
    else if (hd.len != (uint32_t)len || hd.fp != fp) why = "檔頭的長度或指紋與檔名不符";
    else if (fread(tk, 4, (size_t)len * 3 + 4, fi) != (size_t)len * 3 + 4) why = "讀 token 失敗";
    else if (memcmp(tk, prompt, (size_t)len * 4)) why = "token 與 prompt 不同（雜湊碰撞）";
    else if (hd.magic[3] != '5' && !dc_get_img(fi, S, len)) why = "圖片表不同";
    else if (!eng_kv_own(E, S, 0, len)) why = "配置 KV 失敗";
    else if (!dc_get(e, fi, S->st.dev, E_STATE_BYTES, false, &nf)) why = nf ? "狀態有非有限值" : "讀狀態失敗";
    else if (!dc_get_kv(e, fi, S, len / KOPS_KV_PAGE, &nf)) why = nf ? "KV 有非有限值" : "讀 KV 失敗";
    const long rb = ftell(fi);
    fclose(fi);
    if (cudaStreamSynchronize(E->s) != cudaSuccess && !why) why = "CUDA 同步失敗"; // 最後幾段的拷貝（暫存之後還要用）
    if (!why) {
        memcpy(S->hist, tk + len, sizeof(int32_t) * ((size_t)len + 2));
        S->pos = S->vlen = S->kvlen = len;
        S->exact = len;
        const bool ok = cudaMemcpyAsync(S->pos_d, &S->pos, 4, cudaMemcpyHostToDevice, E->s) == cudaSuccess &&
                        (S->nimg ? eng_hist_upload(E, S, len) // vision：圖片位置換成 ple
                                 : cudaMemcpyAsync(S->hist_d, S->hist, sizeof(int32_t) * ((size_t)len + 2), cudaMemcpyHostToDevice, E->s) == cudaSuccess);
        if (!ok) why = "上傳位置或 token 失敗";
    }
    free(tk);
    if (why) {
        dc_add(e, SM_DC_READ_FAILED, 1);
        fprintf(stderr, "[ssd] 讀回失敗（slot %d）：%s：%s\n", S->id, bn, why);
        if (getenv("SALMON_CACHE_DBG")) fprintf(stderr, "[cache] SSD 檔讀取失敗：%s\n", bp);
        snap_inval(e, S, 0);
        eng_slot_reset(E, S);
        S->kvlen = 0;
        return 0;
    }
    snap_inval(e, S, 0);
    snap_put(e, S);
    utime(bp, NULL);
    dc_add(e, SM_DC_READ_HITS, 1);
    dc_add(e, SM_DC_READ_TOKENS, len);
    dc_add(e, SM_DC_READ_BYTES, rb);
    fprintf(stderr, "[ssd] 讀回（slot %d）：%d 個 token（原本已有 %d，prompt %d），%.2f GB，%.0f ms\n", S->id, len, min_len, np, rb / 1e9, (sm_now() - t0) * 1e3);
    if (getenv("SALMON_CACHE_DBG")) fprintf(stderr, "[cache] 讀 SSD：%d 個 token\n", len);
    return len;
}

// ---------------------------------------------------------------- 從別的 slot 複製前綴（xs_copy）
static int xs_copy(sm_engine *e, eng_slot *S, const int32_t *prompt, int np, int have) {
    int bl = 0, bs = -1, bi = -1;
    for (int i = 0; i < e->E.nslots; i++) {
        eng_slot *o = &e->E.slots[i];
        if (o == S || !o->live || o->bad) continue;
        int c = lcp(toks(o), toks_n(o), prompt, np);
        if (o->nimg || S->nimg) c = img_lcp(o->img, o->nimg, S->img, S->nimg, c); // S 的表已是這個 prompt 的（restore）
        for (int k = 0; k < o->nsnap; k++) {
            const eng_snap *n = &o->snaps[k];
            if (sn_cross(n) && n->pos > have && n->pos <= c && n->pos <= np - 1 && n->pos <= o->pos && n->pos > bl) { bl = n->pos; bs = i; bi = k; }
        }
    }
    if (bs < 0 || bl - have < 256) return 0;
    eng_slot *o = &e->E.slots[bs];
    snap_inval(e, S, 0);
    if (!eng_state_copy(&e->E, S, o, o->snaps[bi].d.dev, bl)) { note("xs_copy"); eng_slot_reset(&e->E, S); S->kvlen = 0; return 0; }
    S->exact = bl;
    S->kvlen = bl;
    snap_put(e, S);
    if (getenv("SALMON_CACHE_DBG")) fprintf(stderr, "[cache] slot %d ← slot %d 的前綴 %d 個 token\n", S->id, bs, bl);
    return bl;
}

// ---------------------------------------------------------------- prefill 的一段（[S->pos, end)），每 eng_pf_tmax 個一個 pf_feed；
// ck：要存快照的位置（升冪），persist：存完寫 SSD 的位置。lg / lf：最後一段的 logits（同 pf_feed）。
// 段裡的檢查點（離段首 64 的倍數，最多 E_PF_MID 個）由 kpf 順便存狀態（段中檢查點），不在那裡切段：每一段都要讀一次全部權重，
// 10K 的 prompt 照檢查點切成 128、64、384、128、54 個 token 的小段時，光這幾段就要 ~1.2 秒。其餘（沒對齊、超過份數）照舊切段
static void ck_save(sm_engine *e, eng_slot *S, const void *src, int pos, bool exact) {
    if (S->kvlen < pos) S->kvlen = pos;
    snap_put_at(e, S, src, pos, exact);
    for (int p = 0; p < e->pp.npersist; p++) // persist：對齊後的位置 = 這裡
        if (e->pp.persist[p] == pos)
            for (int k = 0; k < S->nsnap; k++) if (S->snaps[k].pos == pos && sn_cross(&S->snaps[k])) dc_write(e, S, k, false);
}
static bool pf_range(sm_engine *e, eng_slot *S, const int32_t *prompt, int end, const int *ck, int nck, bool lg, unsigned lf, const sm_gen *sg,
                     unsigned long long *srng) {
    const int cap = pf_cap(e), mmax = e->pf_dec ? 0 : E_PF_MID; // 逐 token（SALMON_GGUF_PF_DEC）：沒有段中檢查點，檢查點處切段（ck_save 存目前的狀態）
    int ci = 0;
    while (ci < nck && ck[ci] <= S->pos) ci++;
    while (S->pos < end) {
        int n = end - S->pos;
        if (n > cap) n = cap;
        int nm = 0, mid[E_PF_MID];
        for (int k = ci; k < nck && ck[k] < S->pos + n; k++) {
            const int q = ck[k] - S->pos;
            if (nm < mmax && q % CK == 0) mid[nm++] = q;
            else { n = q; break; }
        }
        const bool last = S->pos + n == end;
        const int pos0 = S->pos;
        if (!pf_feed(e, S, prompt + S->pos, n, last && lg, last && lg ? lf : 0, nm, mid, sg, srng)) {
            if (S->bad) poison(e, S);
            return false;
        }
        const bool ex = S->exact == S->pos; // 這段的起點 exact（eng_pf_fwd_ms）：段中檢查點也是
        for (int k = 0; k < nm; k++) ck_save(e, S, eng_pf_mid(&e->E, k), pos0 + mid[k], ex);
        ci += nm;
        while (ci < nck && ck[ci] <= S->pos) {
            if (ck[ci] == S->pos) ck_save(e, S, NULL, S->pos, S->exact == S->pos);
            ci++;
        }
    }
    return true;
}

// 檢查點（同 v1.8.0 的 pf 規劃）：np − 2048、np − 512、np − 128、⌊np / 64⌋·64、persist / snapat，從 s0 起對齊到 64
static int pf_plan(sm_engine *e, int s0, int start, int np, int *out) {
    int c[24], n = 0;
    const int back[3] = {2048, 512, 128}, need[3] = {4096, 4096, 512};
    int prev = -1000000;
    for (int i = 0; i < 3; i++) {
        const int p = np - back[i];
        if (np - start > need[i] && p > start + 64 && p - prev > 32) { c[n++] = p; prev = p; }
    }
    if (np / CK * CK > start && np % CK) c[n++] = np / CK * CK;
    for (int i = 0; i < e->npersist && n < 20; i++) c[n++] = e->persist[i];
    for (int i = 0; i < e->npin_at && n < 24; i++) c[n++] = e->snapat[i];
    int m = 0;
    for (int i = 0; i < n; i++) {
        const int a = s0 + (c[i] - s0) / CK * CK;
        if (a <= start || a >= np) continue;
        bool dup = false;
        for (int k = 0; k < m; k++) dup |= out[k] == a;
        if (!dup) out[m++] = a;
    }
    for (int i = 1; i < m; i++) for (int k = i; k > 0 && out[k] < out[k - 1]; k--) { int t = out[k]; out[k] = out[k - 1]; out[k - 1] = t; }
    // persist / snapat 對齊後的位置記成 pin（淘汰時最後才丟）
    pf_pins *p = &e->pp;
    p->npin = p->npersist = 0;
    for (int i = 0; i < e->npersist && p->npin < 16; i++) p->pin[p->npin++] = p->persist[p->npersist++] = s0 + (e->persist[i] - s0) / CK * CK;
    for (int i = 0; i < e->npin_at && p->npin < 16; i++) p->pin[p->npin++] = s0 + (e->snapat[i] - s0) / CK * CK;
    return m;
}

// set_images 的表對 prompt 檢查：依 r0 遞增、不重疊、在 prompt 裡；表項範圍的 token 都是它的虛擬 id；表外沒有虛擬 id
static bool img_check(const sm_img *im, int n, const int32_t *prompt, int np) {
    int end = 0, k = 0;
    for (int i = 0; i < n; i++) {
        const sm_img *g = &im[i];
        if (g->r0 < end || g->r0 + g->gh * g->gw > np) return eng_fail("圖片 %d：位置 %d、%d×%d 超出 prompt（%d）或與前一張重疊", i, g->r0, g->gh, g->gw, np);
        const int32_t v = sm_img_vid(g->sha);
        for (; k < g->r0; k++) if (prompt[k] < 0) return eng_fail("位置 %d：虛擬 id 不在圖片表裡", k);
        for (end = g->r0 + g->gh * g->gw; k < end; k++) if (prompt[k] != v) return eng_fail("位置 %d：不是圖片 %d 的虛擬 id", k, i);
    }
    for (; k < np; k++) if (prompt[k] < 0) return eng_fail("位置 %d：虛擬 id 不在圖片表裡", k);
    return true;
}
// 取走第 k 格的表（沒給 = 純文字，n = 0），對 prompt 檢查
static bool img_take(sm_engine *e, int k, const int32_t *prompt, int np, const sm_img **im, int *n) {
    *im = NULL;
    *n = 0;
    if (!e->pset[k]) return true;
    e->pset[k] = false;
    *im = e->pim[k];
    *n = e->pn[k];
    return img_check(*im, *n, prompt, np);
}
bool sm_engine_set_images(sm_engine *e, int sid, const sm_img *im, int n) {
    if (!e || sid >= e->E.nslots || n < 0 || n > SM_IMG_MAX || (n && !im)) return false;
    const int k = sid < 0 ? SM_PAR_MAX : sid;
    for (int i = 0; i < n; i++) // 形狀與順序（對 prompt 的檢查在取走時）
        if (im[i].r0 < 0 || im[i].gh < 1 || im[i].gw < 1 || (long long)im[i].gh * im[i].gw > e->E.max_ctx || im[i].ple < 0 || im[i].ple >= E_V ||
            (i && im[i].r0 < im[i - 1].r0 + im[i - 1].gh * im[i - 1].gw))
            return false;
    if (n && !e->pim[k] && !(e->pim[k] = malloc(sizeof(sm_img) * SM_IMG_MAX))) return false;
    if (n) memcpy(e->pim[k], im, sizeof(sm_img) * (size_t)n);
    e->pn[k] = n;
    e->pset[k] = true;
    return true;
}

// 還原到最好的狀態（快照 / 別的 slot / SSD）；回傳起點（0 = 從頭）。cont：是同一個請求的續接（下一個 token 走 decode）
static int restore(sm_engine *e, eng_slot *S, const int32_t *prompt, int np, int tag, bool *cont) {
    eng *E = &e->E;
    *cont = false;
    e->xs_n = 0;
    const bool no_reuse = getenv("SALMON_NO_REUSE") || getenv("SALMON_NO_CACHE");
    if (!eng_slot_alloc(E, S)) return -1;
    const sm_img *im;
    int ni;
    if (!img_take(e, S->id, prompt, np, &im, &ni)) return -1;
    int common = lcp(toks(S), toks_n(S), prompt, np);
    const bool vis = S->nimg || ni; // vision：舊的或新的 prompt 有圖（純文字照舊，不碰圖片表）
    if (vis) {
        common = img_lcp(S->img, S->nimg, im, ni, common);
        if (!eng_pf_mtp_flush(E)) return -1; // 延後的 MTP KV 讀舊的表
    }
    if (e->cache_dir[0]) { // 這個 slot 原本的狀態超過共同前綴的部分下面就丟掉了：SSD 也沒有那個檔時寫一行、記進 dc_lost（只用在 log）
        const int k0 = snap_keep(S);
        int g = 0;
        for (int k = 0; k < S->nsnap; k++) if (sn_cross(&S->snaps[k]) && S->snaps[k].pos <= common && S->snaps[k].pos > g) g = S->snaps[k].pos;
        if (k0 - g >= evict_min()) {
            const uint64_t h = tok_hash(toks(S), k0);
            char path[1400];
            snprintf(path, sizeof path, "%s/%016llx_%08x_%d.qwc", e->cache_dir, (unsigned long long)h, qwc_fp(e), k0);
            if (access(path, F_OK)) {
                dc_add(e, SM_DC_TAKEOVER_LOST, 1);
                dc_lost_put(e, h, k0, 't');
                fprintf(stderr, "[ssd] slot %d 換 prompt：原本 %d 個 token 的狀態與新 prompt 共同 %d 個，丟掉 %d 個 token（SSD 沒有這個檔）\n", S->id, k0, common,
                        k0 - g);
            }
        }
    }
    snap_inval(e, S, common);
    if (vis && !eng_img_set(E, S, im, ni)) return -1; // 留下的快照都在共同前綴內：新舊兩張表在那裡一樣
    int b = no_reuse ? -1 : snap_best(S, np, tag);
    int have = b >= 0 ? S->snaps[b].pos : 0;
    bool ext = false; // 快照從別處換進來了（xs_copy、SSD）
    if (!no_reuse && e->par) {
        const int x = xs_copy(e, S, prompt, np, have);
        if (x > 0) { ext = true; e->xs_n = x; eng_vr_note(S->id, "xs_copy %d; ", x); }
        b = snap_best(S, np, tag); // 複製失敗時快照也已經全部丟掉：之前選的編號不能再用
        have = b >= 0 ? S->snaps[b].pos : 0;
    }
    if (!no_reuse && e->cache_dir[0] && have < np / 2) {
        const bool ld = dc_load(e, S, prompt, np, have) > 0;
        b = snap_best(S, np, tag); // 讀到一半失敗時快照也已經全部丟掉
        have = b >= 0 ? S->snaps[b].pos : 0;
        if (ld) { ext = true; eng_vr_note(S->id, "SSD %d; ", have); }
    } else if (!no_reuse && e->cache_dir[0] && have < np - 1) { // 已有的 ≥ prompt 的一半，不查 SSD：SSD 有更長的檔時寫一行（只用在 log）
        char bp[1400];
        const int f = dc_find(e, prompt, np, have, bp, sizeof bp, false);
        if (f) {
            dc_add(e, SM_DC_NOT_READ, 1);
            fprintf(stderr, "[ssd] 不讀（slot %d）：SSD 有 %d 個 token 的檔，但已有 %d 個 ≥ prompt %d 的一半\n", S->id, f, have, np);
        }
    }
    // MTP：換進來的快照可能不是 slot 原本那條 token 序列的，slot 的 MTP 留著的最後一列（位置 last_pos 的 fc_hidden）作廢
    // （那一格之後不補：只影響猜中率）。只有自己的快照時不必：snap_inval 已經丟掉與 prompt 分岔之後的快照，還原的狀態與留著的列同一條序列
    if (ext) {
        if (!eng_pf_mtp_flush(E)) return -1; // 延後的 MTP KV 先寫完再 reset
        eng_df_reset(e->df, S->id);
    }
    if (b >= 0) {
        *cont = sn_cont(&S->snaps[b], np, tag) && !sn_cross(&S->snaps[b]);
        for (int i = S->snaps[b].pos; *cont && S->nimg && i < np; i++) *cont = prompt[i] >= 0; // 剩下的有圖片位置：走 kpf（逐 token 只有文字）
        if (!eng_snap_restore(E, S, b)) return -1;
        S->kvlen = S->pos;
        eng_vr_note(S->id, "restore %d→%d%s (kvcap %d); ", S->pos, np, *cont ? " cont" : "", S->kvcap);
        eng_vr_mark(S->id);
        return S->pos;
    }
    if (!eng_slot_reset(E, S)) return -1;
    S->kvlen = 0;
    eng_vr_note(S->id, "from 0→%d; ", np);
    return 0;
}

// restore 現在能直接還原到哪（同 restore 的選法：自己的快照 → 別的 slot（xs_copy）→ SSD），不動任何狀態。
// serve 合併前綴（coal_plan）用：自己已經有的前綴比交接點長時，等別人算到那裡只是白等。圖片的對話（新舊）不估：回 0
int sm_engine_par_have(sm_engine *e, int sid, const int32_t *prompt, int np) {
    if (!e || sid < 0 || sid >= e->E.nslots || np <= 1 || getenv("SALMON_NO_REUSE") || getenv("SALMON_NO_CACHE")) return 0;
    const eng_slot *S = &e->E.slots[sid];
    if (S->nimg) return 0;
    int have = 0;
    if (S->live) {
        const int c = lcp(toks(S), toks_n(S), prompt, np);
        for (int k = 0; k < S->nsnap; k++)
            if (S->snaps[k].pos <= c && sn_ok(&S->snaps[k], np, S->tag) && S->snaps[k].pos > have) have = S->snaps[k].pos;
    }
    int x = 0;
    for (int i = 0; i < e->E.nslots; i++) { // 同 xs_copy
        const eng_slot *o = &e->E.slots[i];
        if (o == S || !o->live || o->bad || o->nimg) continue;
        const int c = lcp(toks(o), toks_n(o), prompt, np);
        for (int k = 0; k < o->nsnap; k++) {
            const eng_snap *n = &o->snaps[k];
            if (sn_cross(n) && n->pos > x && n->pos <= c && n->pos <= np - 1 && n->pos <= o->pos) x = n->pos;
        }
    }
    if (x - have >= 256) have = x;
    if (e->cache_dir[0] && have < np / 2) { // 同 dc_load 的選法（只看檔名與 token 的雜湊，不讀檔）
        DIR *d = opendir(e->cache_dir);
        if (d) {
            const uint32_t fp = qwc_fp(e);
            for (struct dirent *de; (de = readdir(d));) {
                unsigned long long h;
                unsigned f;
                int len;
                if (sscanf(de->d_name, "%16llx_%8x_%d.qwc", &h, &f, &len) != 3 || f != fp || len <= have || len > np - 1 || len % CK) continue;
                const size_t l = strlen(de->d_name);
                if (l < 4 || strcmp(de->d_name + l - 4, ".qwc") || tok_hash(prompt, len) != h) continue;
                have = len;
            }
            closedir(d);
        }
    }
    return have;
}

// ---------------------------------------------------------------- 生成（generate_ex / par_solo）
static bool is_stop(const sm_gen *g, int32_t t) {
    for (int i = 0; i < g->nstop; i++) if (g->stop[i] == t) return true;
    return false;
}
static void spin_wait(void) { struct timespec ts = {0, 20000}; nanosleep(&ts, NULL); }

static int gen_run1(sm_engine *e, eng_slot *S, const int32_t *prompt, int np, const sm_gen *g, sm_tok_cb cb, void *ctx, sm_gen_stats *st) {
    eng *E = &e->E;
    sm_gen_stats dummy;
    if (!st) st = &dummy;
    memset(st, 0, sizeof *st);
    st->prompt = np;
    const double t0 = sm_now();
    e->nf_bad &= ~(1ull << S->id);
    if (np <= 0 || np + 2 >= E->max_ctx) return SM_FIN_CTX;
    if (g->max_tokens <= 0) return SM_FIN_LENGTH;
    unsigned long long rng = g->seed ? g->seed : 0x1234567ull;
    e->smn = 0;
    // 持久化點（同 v1.8.0 generate_ex 的 g->persist）：prefill 處理到這些位置（對齊後）時存快照、寫到 SSD
    e->npersist = 0;
    for (int i = 0; i < g->npersist && e->npersist < 8; i++) e->persist[e->npersist++] = g->persist[i];
    // 推測解碼（DFlash2）：環狀 KV 在 restore 之前的 token 與 prompt 的共同前綴內還能用
    eng_df *D = g->spec ? df_get(e) : NULL;
    const int common = S->live ? lcp(toks(S), toks_n(S), prompt, np) : 0;
    bool cont;
    const int start = restore(e, S, prompt, np, e->par ? S->tag : -1, &cont);
    if (start < 0) { note("restore"); return SM_FIN_ERROR; }
    st->cached = start;
    S->used = ++e->clk;
    S->last = sm_now();
    if (!eng_kv_reserve(E, S, (np + g->max_tokens + 24 < E->max_ctx ? np + g->max_tokens + 24 : E->max_ctx))) { note("kv"); return SM_FIN_ERROR; }
    if (D) { eng_df_begin(D, E, S, prompt, start, np, common); e->dfa = true; } // gen_run 收尾時 eng_df_end
    // prefill（pf_yield：每 PF 個 token 問一次）。最後剩 ≤ PF_TAIL 個、併起來也不超過 kpf 一段（eng_pf_tmax）時不在那裡切：
    // 尾巴單獨一次 forward 也要讀一遍全部權重（6150 個 token 切成 6144 + 6 時，那 6 個要 ~0.1 秒），而讓出最多只晚這幾百個 token
    int ck[24];
    const int nck = pf_plan(e, start, start, np, ck);
    const unsigned lf = e->par && eng_vr_on() ? EF_LOGITS | EF_LAST : 0; // 第一個 token 在裝置上取樣；SALMON_VERIFY_REUSE 要 host 的 logits
    if (cont) {
        while (S->pos < np)
            if (!feed(e, S, prompt + S->pos, 1, lf, S->pos + 1 == np ? g : NULL, &rng)) { if (S->bad) poison(e, S); return SM_FIN_ERROR; }
    } else {
        int i = start;
        while (i < np) {
            const int r = np - i;
            const int end = g->pf_yield && r > PF && (r - PF > PF_TAIL || r > pf_cap(e)) ? i + PF : np;
            if (!pf_range(e, S, prompt, end, ck, nck, end == np, lf, g, &rng)) return SM_FIN_ERROR;
            i = end;
            S->kvlen = i;
            if (i < np && g->pf_yield && g->pf_yield(ctx)) {
                snap_put(e, S);
                st->pf_done = i;
                st->prefill_ms = (sm_now() - t0) * 1e3;
                return SM_FIN_YIELD;
            }
        }
    }
    S->kvlen = np;
    snap_put(e, S);
    if (e->par && !S->nimg) eng_vr_capture(S->id, S->tag, prompt, np, E->lg_h); // SALMON_VERIFY_REUSE：並發模式單獨跑的 prompt（有圖的不驗：重算的 slot 沒有圖片表）
    st->prefill_ms = (sm_now() - t0) * 1e3;
    const double t1 = sm_now();
    int got = 0, fin = SM_FIN_LENGTH;
    int32_t t;
    if (!pf_smp1(&rng, e, &t)) return SM_FIN_ERROR;
    // EMIT：停止 token 不送出、不餵；cb 回傳 false → CALLBACK；got ≥ max → LENGTH
#define EMIT(tk)                                                     \
    do {                                                             \
        if (is_stop(g, tk)) { fin = SM_FIN_STOP; goto done; }        \
        got++;                                                       \
        if (cb && !cb(ctx, tk)) { fin = SM_FIN_CALLBACK; goto done; } \
        if (got >= g->max_tokens) { fin = SM_FIN_LENGTH; goto done; } \
    } while (0)
    EMIT(t);
    if (g->yield && *g->yield) { fin = SM_FIN_YIELD; goto done; }
    if (D) { // 推測解碼（eng_spec.c）：結束時狀態已寫回
        fin = eng_spec_gen(D, E, S, np, prompt, t, g, cb, ctx, st, &got, &rng);
        if (fin == SM_FIN_ERROR) {
            if (S->bad) poison(e, S);
            else note("speculative decode");
            goto out;
        }
        goto done;
    }
    // 裝置端的 decode 迴圈：token 從 pinned ring 讀，cb 在這裡呼叫；停止 / 取消由裝置判斷
    eng_ring *R = E->ring;
    int lim = g->max_tokens - got + 1; // ring[0] = t（已送出）
    if (S->pos + lim + 2 >= E->max_ctx) lim = E->max_ctx - S->pos - 2;
    if (lim < 2) { fin = SM_FIN_CTX; goto done; }
    R->n = 1; R->done = 0; R->cancel = 0; R->max = lim;
    R->nstop = g->nstop < 16 ? g->nstop : 16;
    for (int i = 0; i < R->nstop; i++) R->stop[i] = g->stop[i];
    R->ring[0] = t;
    kops_samp sp = ksamp(g, rng);
    if (cudaMemcpyAsync(E->tok_d, &t, 4, cudaMemcpyHostToDevice, E->s) != cudaSuccess) { fin = SM_FIN_ERROR; goto done; }
    if (!eng_loop_launch(E, S, &sp)) { note("decode loop"); fin = SM_FIN_ERROR; goto done; }
    int seen = 1;
    fin = -100;
    for (;;) {
        const int n = R->n;
        while (seen < n && fin == -100) {
            const int32_t tk = R->ring[seen++];
            if (is_stop(g, tk)) { fin = SM_FIN_STOP; break; }
            got++;
            if (cb && !cb(ctx, tk)) { fin = SM_FIN_CALLBACK; break; }
            if (got >= g->max_tokens) { fin = SM_FIN_LENGTH; break; }
        }
        // 要讓出：裝置這時多半已經餵了最後送出的 token。停下迴圈、把它已經算出的 token 也送完，狀態才會停在最後送出的 token 之前，
        // 快照（prompt + 已生成 − 1）下一段接得上（sn_cont）；不送的話快照多一個位置，生成的部分要重新 prefill
        if (fin != -100 || (g->yield && *g->yield)) R->cancel = 1;
        if (R->done && seen >= R->n) break;
        if (fin != -100 && R->done) break;
        spin_wait();
    }
    int32_t bad = 0;
    cudaMemcpyAsync(&bad, E->bad_d, 4, cudaMemcpyDeviceToHost, E->s);
    cudaMemcpyAsync(&sp, E->sps_d, sizeof sp, cudaMemcpyDeviceToHost, E->s);
    eng_sync(E);
    // 迴圈餵了 ring[0 … fed)
    const int fed = R->n - 1 + (E->bad_h[0] ? 1 : 0);
    for (int i = 0; i < fed; i++) S->hist[S->pos + 2 + i] = R->ring[i];
    S->pos += fed;
    S->vlen = S->pos;
    S->exact = -1;
    if (bad) { poison(e, S); fin = SM_FIN_ERROR; goto out; }
    if (fin == -100) fin = g->yield && *g->yield ? SM_FIN_YIELD : S->pos + 2 >= E->max_ctx ? SM_FIN_CTX : SM_FIN_LENGTH;
    rng = sp.rng;
#undef EMIT
done:
    if (S->pos > np) { // 生成確定餵進去的 token 也算前綴
        S->kvlen = S->pos;
        snap_put(e, S);
    }
out:
    st->gen = got;
    st->gen_ms = (sm_now() - t1) * 1e3;
    return fin;
}

static int gen_run(sm_engine *e, eng_slot *S, const int32_t *prompt, int np, const sm_gen *g, sm_tok_cb cb, void *ctx, sm_gen_stats *st) {
    const int fin = gen_run1(e, S, prompt, np, g, cb, ctx, st);
    if (e->dfa) {
        eng_df_end(e->df, &e->E);
        e->dfa = false;
    }
    return fin;
}

// 非並發：選 slot（共同前綴最長的；太短就用新的 / 最久沒用的）
static int slot_pick1(sm_engine *e, const int32_t *prompt, int np) {
    int best = -1, bl = -1;
    for (int i = 0; i < e->E.nslots; i++) {
        eng_slot *S = &e->E.slots[i];
        if (!S->live) continue;
        const int c = lcp(toks(S), toks_n(S), prompt, np);
        if (c > bl) { bl = c; best = i; }
    }
    if (best >= 0 && (bl >= 1024 || bl >= np / 2)) return best;
    for (int i = 0; i < e->E.nslots; i++) if (!e->E.slots[i].live) return i;
    int o = 0;
    for (int i = 1; i < e->E.nslots; i++) if (e->E.slots[i].used < e->E.slots[o].used) o = i;
    return o;
}

int sm_engine_generate_ex(sm_engine *e, const int32_t *prompt, int np, const sm_gen *g, sm_tok_cb cb, void *ctx, sm_gen_stats *st) {
    if (!e->par) e->cur = slot_pick1(e, prompt, np);
    if (e->pset[SM_PAR_MAX]) { // vision：單一對話模式的表給選到的 slot
        sm_img *t = e->pim[e->cur];
        e->pim[e->cur] = e->pim[SM_PAR_MAX];
        e->pim[SM_PAR_MAX] = t;
        e->pn[e->cur] = e->pn[SM_PAR_MAX];
        e->pset[e->cur] = true;
        e->pset[SM_PAR_MAX] = false;
    }
    return gen_run(e, cur(e), prompt, np, g, cb, ctx, st);
}

void sm_engine_set_cache_dir(sm_engine *e, const char *dir) {
    if (!e) return;
    snprintf(e->cache_dir, sizeof e->cache_dir, "%s", dir ? dir : "");
    if (e->cache_dir[0]) mkdir(e->cache_dir, 0755);
}

// ================================================================ 並發
static eng_slot *par_slot(sm_engine *e, int sid) {
    if (!e || sid < 0 || sid >= e->E.nslots) return NULL;
    e->par = true;
    return &e->E.slots[sid];
}

int sm_engine_par_pick(sm_engine *e, const int32_t *prompt, int np, unsigned long long busy) {
    e->par = true;
    const double now = sm_now(), age = env_f("SALMON_SLOT_AGE", 900);
    int best = -1, bc = -1, bloss = 0;
    for (int i = 0; i < e->E.nslots; i++) {
        eng_slot *S = &e->E.slots[i];
        if (busy >> i & 1) { S->last = now; continue; }
        if (!S->live) continue;
        const int c = lcp(toks(S), toks_n(S), prompt, np);
        int g = 0;
        for (int k = 0; k < S->nsnap; k++) if (sn_cross(&S->snaps[k]) && S->snaps[k].pos <= c && S->snaps[k].pos <= np - 1 && S->snaps[k].pos > g) g = S->snaps[k].pos;
        const int keep = snap_keep(S), loss = keep > c ? keep - g : 0;
        if ((c >= 1024 || c >= np / 2) && loss <= (16384 > c ? 16384 : c) && (c > bc || (c == bc && loss < bloss))) { best = i; bc = c; bloss = loss; }
    }
    if (best >= 0) return best;
    for (int i = 0; i < e->E.nslots; i++) if (!(busy >> i & 1) && !e->E.slots[i].live) return i;
    double bs = 1e300;
    for (int i = 0; i < e->E.nslots; i++) {
        eng_slot *S = &e->E.slots[i];
        if (busy >> i & 1) continue;
        const int keep = snap_keep(S), c = lcp(toks(S), toks_n(S), prompt, np);
        const double loss = keep > c ? keep : 0, rec = 1.0 / (1.0 + (now - S->last) / age), sc = loss * rec;
        if (sc < bs || (sc == bs && best >= 0 && S->used < e->E.slots[best].used)) { bs = sc; best = i; }
    }
    return best;
}

void sm_engine_par_tag(sm_engine *e, int sid, int id) { eng_slot *S = par_slot(e, sid); if (S) S->tag = id; }
void sm_engine_par_persist(sm_engine *e, const int *pos, int n) {
    e->npersist = 0;
    for (int i = 0; i < n && i < 8; i++) e->persist[e->npersist++] = pos[i];
    e->npin_at = 0;
}
void sm_engine_par_snapat(sm_engine *e, const int *pos, int n) {
    e->npin_at = 0;
    for (int i = 0; i < n && i < SM_PAR_SNAPAT_MAX; i++) e->snapat[e->npin_at++] = pos[i];
}
int sm_engine_par_copied(sm_engine *e) { return e ? e->xs_n : 0; }

// g = NULL：每段結尾的 logits 拿回 host（lg_h 第 0 列）；否則 prompt 算完時在裝置上取樣第一個 token（*g、*rng；pf_smp）寫到 *tok
static bool par_prefill_to1(sm_engine *e, int sid, const int32_t *prompt, int np, int chunk, int *done, int *cached, const sm_gen *g,
                            unsigned long long *rng, int32_t *tok);
const float *sm_engine_par_prefill_to(sm_engine *e, int sid, const int32_t *prompt, int np, int chunk, int *done, int *cached) {
    return par_prefill_to1(e, sid, prompt, np, chunk, done, cached, NULL, NULL, NULL) ? e->E.lg_h : NULL;
}
bool sm_engine_par_prefill_tok(sm_engine *e, int sid, const int32_t *prompt, int np, int chunk, int *done, int *cached, const sm_gen *g,
                               unsigned long long *rng, int32_t *tok) {
    return par_prefill_to1(e, sid, prompt, np, chunk, done, cached, g, rng, tok);
}
// 第 sid 格沒有新給的圖片表，或給的與 slot 上的表完全一樣（張數、每張的 r0、gh、gw、ple、sha）
static bool img_pending_same(const sm_engine *e, int sid, const eng_slot *S) {
    if (!e->pset[sid]) return true;
    if (e->pn[sid] != S->nimg) return false;
    for (int i = 0; i < S->nimg; i++) if (!img_same(&e->pim[sid][i], &S->img[i])) return false;
    return true;
}
static bool par_prefill_to1(sm_engine *e, int sid, const int32_t *prompt, int np, int chunk, int *done, int *cached, const sm_gen *g,
                            unsigned long long *rng, int32_t *tok) {
    eng_slot *S = par_slot(e, sid);
    if (!S || np <= 0 || np + 2 >= e->E.max_ctx) return false;
    const unsigned lf = !g || eng_vr_on() ? EF_LOGITS | EF_LAST : 0; // SALMON_VERIFY_REUSE 要 host 的 logits
    e->smn = 0;
    e->nf_bad &= ~(1ull << sid);
    S->used = ++e->clk;
    S->last = sm_now();
    const int d0 = done ? *done : 0;
    int start, end, s0;
    // 接續（新給的圖片表與 slot 上的不同時不是）。serve 的分段 prefill（pf_chunk）每段都會再給一次同一張表：以前只要給了表就走 restore，
    // 退回上一個快照、段尾（不是檢查點）的進度丟掉，下一段又從同一個快照算同一段 → 離下一個檢查點比一段遠時永遠不前進
    if (d0 > 0 && d0 < np && img_pending_same(e, sid, S) && S->live && S->pos == d0 && S->kvlen == d0 &&
        !memcmp(toks(S), prompt, sizeof(int32_t) * (size_t)d0)) {
        e->pset[sid] = false; // 同一張表已經在 slot 上
        start = d0;
        s0 = e->pf0[sid];
        end = chunk > 0 && np - start > chunk + 64 ? start + chunk : np;
        end = sm_engine_par_clip(s0, start, end, e->snapat, e->npin_at, CK);
    } else {
        bool cont;
        start = restore(e, S, prompt, np, S->tag, &cont);
        if (start < 0) return false;
        if (cached) *cached = start;
        e->pf0[sid] = s0 = start;
        if (cont) { // 同一個請求的續接：剩下的（通常 1 個）走 decode
            while (S->pos < np)
                if (!feed(e, S, prompt + S->pos, 1, lf, S->pos + 1 == np ? g : NULL, rng)) { if (S->bad) poison(e, S); return false; }
            S->kvlen = np;
            snap_put(e, S);
            if (done) *done = np;
            if (!S->nimg) eng_vr_capture(S->id, S->tag, prompt, np, e->E.lg_h);
            return !g || pf_smp1(rng, e, tok);
        }
        end = chunk > 0 && np - start > chunk + 64 ? start + chunk : np;
        end = sm_engine_par_clip(s0, start, end, e->snapat, e->npin_at, CK);
    }
    if (!eng_kv_reserve(&e->E, S, np + 2 * E_TMAX + 8)) return false;
    int ck[24];
    const int nck = pf_plan(e, s0, start, np, ck);
    bool isck = false;
    for (int i = 0; i < nck; i++) isck |= ck[i] == end;
    if (!pf_range(e, S, prompt, end, ck, nck, !g || end == np, lf, g, rng)) return false;
    S->kvlen = end;
    if (end == np || isck) snap_put(e, S);
    if (done) *done = end;
    if (end < np) return true;
    if (!S->nimg) eng_vr_capture(S->id, S->tag, prompt, np, e->E.lg_h);
    return !g || pf_smp1(rng, e, tok);
}
const float *sm_engine_par_prefill(sm_engine *e, int sid, const int32_t *prompt, int np, int *cached) {
    int d = 0;
    return sm_engine_par_prefill_to(e, sid, prompt, np, 0, &d, cached);
}

// B 個對話各一個 token；每組最多 E_BMAX 個一起算（一次 forward；SALMON_PAR_GROUP 可以改小）
static int par_group(void) {
    static int g = 0;
    if (!g) {
        g = getenv("SALMON_PAR_GROUP") ? atoi(getenv("SALMON_PAR_GROUP")) : E_BMAX;
        if (g < 1 || g > E_BMAX) g = E_BMAX;
    }
    return g;
}
// 一起 decode 的取樣（裝置上，EF_SAMPLE）：對話 i 依 *g[i] 取樣、*rng[i] 前進，token 寫到 out[i]
typedef struct {
    const sm_gen *const *g;
    unsigned long long *const *rng;
    int32_t *out;
} par_smp;
// 取樣設定上傳到 sps_d（前 nb 列；接在前一個 forward 之後，stream 上）
static bool smp_put(eng *E, const par_smp *sm, int i0, int nb) {
    for (int i = 0; i < nb; i++) E->sps_h[i] = ksamp(sm->g[i0 + i], *sm->rng[i0 + i]);
    E->nsamp = nb;
    return cudaMemcpyAsync(E->sps_d, E->sps_h, (size_t)nb * sizeof(kops_samp), cudaMemcpyHostToDevice, E->s) == cudaSuccess;
}
// forward 之後：第 i 列抽出的 token 與前進過的 rng（有非有限值的列 token 是 0，呼叫端用 sm_engine_par_bad 結束它）
static void smp_get(const eng *E, const par_smp *sm, int i0, int nb) {
    for (int i = 0; i < nb; i++) {
        sm->out[i0 + i] = E->bad_h[i] ? 0 : E->stok_h[i];
        *sm->rng[i0 + i] = E->sps_h[i].rng;
    }
}

// sm = NULL：logits 拿回 host（*lg，[B][V]）；否則在裝置上取樣（logits 不複製）
static bool par_step_(sm_engine *e, const int *sids, const int32_t *toks_in, int B, const par_smp *sm, const float **lg, double *gpu_ms) {
    eng *E = &e->E;
    if (B < 1 || B > SM_PAR_MAX) return false;
    if (!sm && !e->par_lg) e->par_lg = malloc((size_t)SM_PAR_MAX * E_V * 4);
    double gt = 0;
    const double w0 = sm_now();
    const int G = par_group();
    for (int g0 = 0; g0 < B; g0 += G) {
        const int nb = B - g0 < G ? B - g0 : G;
        eng_seq q[E_BMAX];
        for (int i = 0; i < nb; i++) {
            eng_slot *S = par_slot(e, sids[g0 + i]);
            if (!S || !S->live || S->pos + 2 >= E->max_ctx) return false;
            for (int k = 0; k < i; k++) if (q[k].s == S) return false; // 同一個 slot 不能在同一步出現兩次
            q[i] = (eng_seq){S, 1, i};
            E->in_tok[i] = toks_in[g0 + i];
        }
        const unsigned fl = sm ? EF_SAMPLE : EF_LOGITS;
        if (sm && !smp_put(E, sm, g0, nb)) { note("par_step 取樣設定"); return false; }
        if (!eng_fwd(E, q, nb, fl)) { note("par_step"); return false; }
        gt += E->last_ms;
        if (sm) smp_get(E, sm, g0, nb);
        const bool inplace = B <= G; // 一組：logits 直接用 lg_h 的前 B 列（不再複製一份）
        for (int i = 0; i < nb; i++) {
            eng_slot *S = q[i].s;
            S->exact = -1;
            S->last = sm_now();
            if (sm) {
                if (E->bad_h[i]) poison(e, S);
                continue;
            }
            if (inplace) {
                if (E->bad_h[i]) { poison(e, S); memset(E->lg_h + (size_t)i * E_V, 0, E_V * 4); }
                continue;
            }
            float *dst = e->par_lg + (size_t)(g0 + i) * E_V;
            if (E->bad_h[i]) { poison(e, S); memset(dst, 0, E_V * 4); }
            else memcpy(dst, E->lg_h + (size_t)i * E_V, E_V * 4);
        }
    }
    const double wall = (sm_now() - w0) * 1e3;
    if (B <= G) { // 成本表（牆鐘 ms 的 EMA；第一次不算：可能含 graph capture）
        if (e->cost_n[B]++ == 1) e->cost[B] = wall;
        else if (e->cost_n[B] > 1) e->cost[B] = 0.9 * e->cost[B] + 0.1 * wall;
    }
    if (gpu_ms) *gpu_ms = gt;
    if (lg) *lg = B <= G ? E->lg_h : e->par_lg;
    return true;
}
const float *sm_engine_par_step(sm_engine *e, const int *sids, const int32_t *toks_in, int B, double *gpu_ms) {
    const float *lg = NULL;
    return par_step_(e, sids, toks_in, B, NULL, &lg, gpu_ms) ? lg : NULL;
}
int sm_engine_par_decode(sm_engine *e, const int *sids, const int32_t *toks, int B, const sm_gen *const *g, unsigned long long *const *rng, int32_t *out,
                         double *gpu_ms) {
    const par_smp sm = {g, rng, out};
    return par_step_(e, sids, toks, B, &sm, NULL, gpu_ms) ? 0 : -1;
}

// ---------------------------------------------------------------- 連續批次（W45）
// 開始一個 prompt 的 prefill：還原最好的前綴（快照 / 別的 slot / SSD），規劃檢查點（persist / snapat 照呼叫前的設定），不算任何 token。
// 回傳 1 = 已經算完（同一個請求的續接，第一個 token 在裝置上取樣：*g、*rng，寫到 *tok）、0 = 從 *done 起要算（之後用 sm_engine_par_pfstep）、
// −1 = 失敗
int sm_engine_par_pf_begin(sm_engine *e, int sid, const int32_t *prompt, int np, int *done, int *cached, const sm_gen *g, unsigned long long *rng,
                           int32_t *tok) {
    eng_slot *S = par_slot(e, sid);
    if (!S || np <= 0 || np + 2 >= e->E.max_ctx) return -1;
    e->smn = 0;
    e->nf_bad &= ~(1ull << sid);
    S->used = ++e->clk;
    S->last = sm_now();
    bool cont;
    const int start = restore(e, S, prompt, np, S->tag, &cont);
    if (start < 0) return -1;
    if (cached) *cached = start;
    e->pf0[sid] = start;
    if (cont) { // 同 sm_engine_par_prefill_to：剩下的走 decode
        const unsigned lf = eng_vr_on() ? EF_LOGITS : 0; // SALMON_VERIFY_REUSE 要 host 的 logits
        while (S->pos < np)
            if (!feed(e, S, prompt + S->pos, 1, lf, S->pos + 1 == np ? g : NULL, rng)) { if (S->bad) poison(e, S); return -1; }
        S->kvlen = np;
        snap_put(e, S);
        *done = np;
        if (!S->nimg) eng_vr_capture(S->id, S->tag, prompt, np, e->E.lg_h);
        return pf_smp1(rng, e, tok) ? 1 : -1;
    }
    if (start >= np || !eng_kv_reserve(&e->E, S, np + 2 * E_TMAX + 8)) return -1;
    e->cbnck[sid] = pf_plan(e, start, start, np, e->cbck[sid]);
    e->cbpp[sid] = e->pp;
    *done = start;
    return 0;
}

// 連續批次（kpf）：P 個 prompt 依序（優先順序）各排一段，合計 ≤ budget 個 token，一次多序列的 kpf forward（eng_pf_fwd_ms）。
// 每段從 slot 目前的位置（= pf[i].done）起，停在檢查點、或（不是 prompt 結尾時）64 的倍數；排不進的這次不算（done 不變）。
// 回傳算了幾個 token（−1 = 失敗）。pf[i].done 前進；prompt 算完時（done = np）第一個 token 在裝置上取樣（pf[i].g、*pf[i].rng，
// 寫到 pf[i].tok），失敗（NaN 等）時 pf[i].done = −1
int sm_engine_par_pfstep(sm_engine *e, sm_pfseg *pf, int P, int budget, double *gpu_ms) {
    eng *E = &e->E;
    if (P < 1 || P > SM_PAR_MAX) return -1;
    if (budget > eng_pf_tmax(E)) budget = eng_pf_tmax(E);
    eng_pfseq q[E_BMAX];
    int pi[E_BMAX], nq = 0, T = 0, nm = 0, m0[E_BMAX];
    for (int i = 0; i < P; i++) {
        eng_slot *S = par_slot(e, pf[i].sid);
        const int d = pf[i].done;
        if (!S || !S->live || d < 0 || d >= pf[i].np || S->pos != d || S->kvlen != d) return -1;
        const int s0 = e->pf0[S->id];
        for (int k = 0; k < nq; k++) if (q[k].s == S) return -1;
        int end = d + (budget - T < pf[i].np - d ? budget - T : pf[i].np - d);
        if (end < pf[i].np) end = s0 + (end - s0) / CK * CK; // 段尾（不是 prompt 結尾時）同檢查點對齊到 s0 起 64 的倍數
        // 檢查點：段中的由 kpf 順便存（離段首 64 的倍數，每個序列 ≤ E_PF_MID、這段合計 ≤ E_PF_MIDS 個），放不下的在那裡切段
        eng_pfseq sq = {S, pf[i].prompt + d, 0, false, 0, {0}};
        for (int k = 0; k < e->cbnck[S->id]; k++) {
            const int c = e->cbck[S->id][k];
            if (c <= d || c >= end) continue;
            if ((c - d) % CK || sq.nmid == E_PF_MID || nm + sq.nmid == E_PF_MIDS) { end = c; break; }
            sq.mid[sq.nmid++] = c - d;
        }
        if (end <= d) continue;
        sq.n = end - d;
        sq.lg = end == pf[i].np;
        pi[nq] = i;
        m0[nq] = nm;
        nm += sq.nmid;
        q[nq++] = sq;
        T += end - d;
        if (T >= budget || nq == E_BMAX) break;
    }
    if (!nq) return 0;
    if (!eng_pf_fwd_ms(E, q, nq, EF_PF | (eng_vr_on() ? EF_LOGITS : 0))) { note("prefill（多序列）"); return -1; } // logits 拿回 host：只有 SALMON_VERIFY_REUSE 要
    if (gpu_ms) *gpu_ms = E->last_ms;
    // prompt 算完的序列：第一個 token 的取樣先排（這段延後寫的 MTP KV 在下一次用到之前才寫，eng_pf_mtp_flush），最後只等它
    int nf = 0, fr[E_BMAX];
    const sm_gen *fg[E_BMAX];
    unsigned long long *frng[E_BMAX];
    int32_t ft[E_BMAX];
    sm_pfseg *fs[E_BMAX];
    for (int k = 0; k < nq; k++)
        if (q[k].lg && !E->bad_h[k]) { fr[nf] = k; fg[nf] = pf[pi[k]].g; frng[nf] = pf[pi[k]].rng; fs[nf++] = &pf[pi[k]]; }
    if (nf && !pf_smq(e, nf, fr, fg, frng)) return -1;
    for (int k = 0; k < nq; k++) {
        sm_pfseg *g = &pf[pi[k]];
        eng_slot *S = q[k].s;
        if (E->bad_h[k]) { S->bad = true; poison(e, S); g->done = -1; continue; }
        e->pp = e->cbpp[S->id];
        const bool ex = S->exact == S->pos; // 這段的起點 exact：段中檢查點也是
        const int d = S->pos - q[k].n;
        for (int c = 0; c < q[k].nmid; c++) ck_save(e, S, eng_pf_mid(E, m0[k] + c), d + q[k].mid[c], ex);
        S->kvlen = S->pos;
        g->done = S->pos;
        for (int c = 0; c < e->cbnck[S->id]; c++)
            if (e->cbck[S->id][c] == S->pos) ck_save(e, S, NULL, S->pos, S->exact == S->pos);
        if (S->pos == g->np) {
            snap_put(e, S);
            if (!S->nimg) eng_vr_capture(S->id, S->tag, g->prompt, g->np, E->lg_h + (size_t)k * E_V);
        }
    }
    if (nf && !pf_smw(e, frng, ft)) return -1;
    for (int i = 0; i < nf; i++) fs[i]->tok = ft[i];
    return T;
}

int sm_engine_par_pf_max(sm_engine *e) { return eng_pf_tmax(&e->E); }

void sm_engine_par_finish(sm_engine *e, int sid, const int32_t *gen, int ngen) {
    eng_slot *S = par_slot(e, sid);
    if (!S || !S->live || (e->nf_bad >> sid & 1)) return;
    S->last = sm_now();
    const int np = S->kvlen, fed = S->pos - np;
    if (fed > 0 && fed <= ngen && !memcmp(toks(S) + np, gen, sizeof(int32_t) * (size_t)fed)) {
        S->kvlen += fed;
        snap_put(e, S);
    }
}

int sm_engine_par_solo(sm_engine *e, int sid, const int32_t *prompt, int np, const sm_gen *g, sm_tok_cb cb, void *ctx, sm_gen_stats *st) {
    eng_slot *S = par_slot(e, sid);
    if (!S) return SM_FIN_ERROR;
    return gen_run(e, S, prompt, np, g, cb, ctx, st);
}

// 並發 MTP 推測解碼（eng_spec.c 的 eng_spec_par）
int sm_engine_par_mtp(sm_engine *e, const int *sids, const int32_t *toks, int B, const sm_gen *const *g, unsigned long long *const *rng,
                      int32_t (*out)[8], int *n, double *gpu_ms) {
    if (!e || B < 0 || B > SM_PAR_MAX) return -1;
    eng_df *D = df_get(e);
    if (!D) return -1;
    if (!B) return 0;
    eng *E = &e->E;
    eng_slot *sv[SM_PAR_MAX];
    kops_gen kg[SM_PAR_MAX];
    uint64_t rg[SM_PAR_MAX];
    for (int i = 0; i < B; i++) {
        eng_slot *S = par_slot(e, sids[i]);
        if (!S || !S->live) return -1;
        for (int k = 0; k < i; k++) if (sv[k] == S) return -1; // 同一個 slot 不能在同一步出現兩次
        sv[i] = S;
        kg[i] = (kops_gen){g[i]->temperature, g[i]->top_p, g[i]->top_k};
        rg[i] = *rng[i];
    }
    const int r = eng_spec_par(D, E, sv, toks, B, kg, rg, out, n, gpu_ms);
    if (r < 0) { note("par_mtp"); return -1; }
    if (r > 0) { // 這輪不推測：一起 decode 一步（同 sm_engine_par_decode；非有限值的 slot 在裡面 poison）
        int32_t t1[SM_PAR_MAX];
        if (sm_engine_par_decode(e, sids, toks, B, g, rng, t1, gpu_ms)) return -1;
        for (int i = 0; i < B; i++) {
            n[i] = !E->bad_h[i];
            out[i][0] = t1[i];
        }
        eng_spec_par_plain(D, sv, B, n);
        return 0;
    }
    for (int i = 0; i < B; i++) {
        *rng[i] = rg[i];
        if (!n[i] && sv[i]->bad) poison(e, sv[i]);
    }
    return 0;
}
const float *sm_engine_par_mtp_logits(sm_engine *e, int i, int t) {
    const int r = e && e->df ? eng_spec_par_row(e->df, i, t) : -1;
    if (r < 0) return NULL;
    if (!e->par_lg) e->par_lg = malloc((size_t)SM_PAR_MAX * E_V * 4);
    if (cudaMemcpyAsync(e->par_lg, e->E.logits + (size_t)r * E_V, (size_t)E_V * 4, cudaMemcpyDeviceToHost, e->E.s) != cudaSuccess ||
        cudaStreamSynchronize(e->E.s) != cudaSuccess) { note("par_mtp_logits"); return NULL; }
    return e->par_lg;
}
bool sm_engine_par_mtp_keep(sm_engine *e, int sid, int keep) {
    eng_slot *S = par_slot(e, sid);
    if (!S || !e->df) return false;
    if (!eng_spec_par_keep(e->df, &e->E, S, keep)) { note("par_mtp_keep"); return false; }
    return true;
}

double sm_engine_par_cost(sm_engine *e, int B) {
    if (!e || B < 1) return 0;
    // 最佳分組：每組 ≤ par_group()（量過的組大小；沒量過的用線性外插）
    const int G = par_group();
    double c[E_BMAX + 1];
    bool any = false;
    for (int b = 1; b <= G; b++) { c[b] = e->cost_n[b] > 1 ? e->cost[b] : 0; any |= c[b] > 0; }
    if (!any) return 0;
    for (int b = 1; b <= G; b++)
        if (c[b] <= 0) {
            int lo = 0, hi = 0;
            for (int k = b - 1; k >= 1 && !lo; k--) if (c[k] > 0) lo = k;
            for (int k = b + 1; k <= G && !hi; k++) if (c[k] > 0) hi = k;
            c[b] = lo && hi ? c[lo] + (c[hi] - c[lo]) * (b - lo) / (hi - lo) : lo ? c[lo] * b / lo : c[hi] * b / hi;
        }
    double *dp = calloc((size_t)B + 1, sizeof(double));
    for (int n = 1; n <= B; n++) {
        dp[n] = 1e300;
        for (int k = 1; k <= G && k <= n; k++) if (dp[n - k] + c[k] <= dp[n]) dp[n] = dp[n - k] + c[k];
    }
    const double r = dp[B];
    free(dp);
    return r;
}

size_t sm_engine_par_mem(sm_engine *e) {
    if (!e) return 0;
    size_t b = eng_vis_bytes(e->vis); // vision：embedding 快取與 ws（權重常駐，不算在這裡）
    for (int i = 0; i < e->E.nslots; i++) {
        if (e->E.slots[i].live) b += eng_slot_bytes(&e->E.slots[i]);
        b += eng_df_slot_bytes(e->df, i); // MTP 的 KV（主 KV 的約 1/10；以前沒算進來、slot 釋放時也沒放，各 slot 停在用過的最長位置）
    }
    return b;
}

size_t sm_engine_par_need(sm_engine *e, int ntok, int nlive) {
    if (!e) return 0;
    const size_t ch = 512; // eng_kv.c 的 chunk（E_KV_CHUNK 頁）
    const size_t pages = ((size_t)ntok + E_TMAX + ch - 1) / ch * ch / KOPS_KV_PAGE;
    int ns = E_SNAP_MAX; // 快照的份數上限：同 snap_cap（並發時依同時在用的 slot 數）
    if (e->par) {
        if (getenv("SALMON_PAR_SNAPS")) ns = snap_cap(e);
        else { ns = 24 / (nlive > 0 ? nlive : 1); ns = ns < 4 ? 4 : ns > E_SNAP_MAX ? E_SNAP_MAX : ns; }
    }
    // 狀態 + 快照 + 待重放緩衝區（spb，小於一份狀態）
    return pages * eng_kv_page_bytes(&e->E) + eng_df_kv_bytes(e->df, (int)(pages * KOPS_KV_PAGE)) + (size_t)(2 + ns) * E_STATE_BYTES;
}

// 閒置 slot：快照只留最長的 SALMON_IDLE_SNAPS 份 cross（+ 最長的 pin）；KV 的頁只留到 max(kvlen, pos) + 餘量
static size_t shrink1(sm_engine *e, eng_slot *S) {
    if (!S->live) return 0;
    const size_t b0 = eng_slot_bytes(S);
    int keepn = (int)env_f("SALMON_IDLE_SNAPS", 2);
    keepn = keepn < 1 ? 1 : keepn > E_SNAP_MAX ? E_SNAP_MAX : keepn;
    for (int i = S->nsnap - 1; i >= 0; i--) if (!sn_cross(&S->snaps[i]) || S->snaps[i].pos > S->kvlen) eng_snap_drop(&e->E, S, i);
    while (S->nsnap > keepn) {
        int lp = -1, sh = -1;
        for (int i = 0; i < S->nsnap; i++) if (S->snaps[i].pin && (lp < 0 || S->snaps[i].pos > S->snaps[lp].pos)) lp = i;
        for (int i = 0; i < S->nsnap; i++) {
            if (i == lp && S->nsnap > keepn + 0) { bool longer = false; for (int k = 0; k < S->nsnap; k++) longer |= S->snaps[k].pos > S->snaps[i].pos; if (longer && keepn > 1) continue; }
            if (sh < 0 || S->snaps[i].pos < S->snaps[sh].pos) sh = i;
        }
        eng_snap_drop(&e->E, S, sh);
    }
    eng_snap_spare_free(&e->E, S); // 丟掉的快照留下的備用 buffer
    eng_kv_drop(&e->E, S, (S->kvlen > S->pos ? S->kvlen : S->pos) + 24); // 後面沒用到的頁放回頁池
    const size_t b1 = eng_slot_bytes(S);
    return b0 > b1 ? b0 - b1 : 0;
}
size_t sm_engine_par_shrink(sm_engine *e, unsigned long long busy) {
    size_t f = 0;
    for (int i = 0; e && i < e->E.nslots; i++) if (!(busy >> i & 1)) f += shrink1(e, &e->E.slots[i]);
    return f;
}
int sm_engine_par_trim(sm_engine *e, unsigned long long busy, size_t budget, bool one) {
    if (!e) return 0;
    const double now = sm_now(), idle = env_f("SALMON_SHRINK_IDLE", 60), age = env_f("SALMON_SLOT_AGE", 900);
    if (one || sm_engine_par_mem(e) > budget) {
        const size_t f = eng_vis_trim(e->vis) + sm_engine_par_shrink(e, busy); // 先丟沒人用的圖片 embedding（重算比對話的狀態便宜）
        if (one && f >= 256u << 20) return 0;
    } else
        for (int i = 0; i < e->E.nslots; i++)
            if (!(busy >> i & 1) && e->E.slots[i].live && now - e->E.slots[i].last > idle) shrink1(e, &e->E.slots[i]);
    int freed = 0;
    while (one ? freed < 1 : sm_engine_par_mem(e) > budget) {
        int v = -1;
        double vs = 1e300;
        for (int i = 0; i < e->E.nslots; i++) {
            eng_slot *S = &e->E.slots[i];
            if ((busy >> i & 1) || !S->live || (!e->par && i == e->cur)) continue;
            const double sc = (double)snap_keep(S) / (1.0 + (now - S->last) / age);
            if (sc < vs) { vs = sc; v = i; }
        }
        if (v < 0) break;
        eng_slot *S = &e->E.slots[v];
        const int keep = snap_keep(S);
        if (e->cache_dir[0]) { // 最長的可接續狀態寫到 SSD；每次釋放都有一行 [ssd]（寫了、檔已經有了、寫失敗、沒寫的原因）
            const bool off = getenv("SALMON_NO_EVICT_PERSIST"), shrt = keep < evict_min() || keep < 256;
            bool saved = false;
            if (!off && !shrt)
                for (int k = 0; k < S->nsnap; k++) if (S->snaps[k].pos == keep && sn_cross(&S->snaps[k])) saved |= dc_write(e, S, k, true);
            if (!saved) {
                dc_add(e, SM_DC_EVICT_UNSAVED, 1);
                if (keep >= 256) dc_lost_put(e, tok_hash(toks(S), keep), keep, off || shrt ? 'e' : 'f');
                if (off || shrt)
                    fprintf(stderr, "[ssd] 不寫（釋放 slot %d）：最長的可接續狀態 %d 個 token（%s）\n", S->id, keep,
                            off ? "SALMON_NO_EVICT_PERSIST" : "少於 SALMON_EVICT_PERSIST_MIN");
            }
        }
        if (e->df) eng_pf_mtp_flush(&e->E); // 延後寫的 MTP KV 可能是這個 slot 的：先寫完再放
        eng_slot_free(&e->E, S);
        eng_df_slot_free(e->df, v); // MTP 的 KV 跟著 slot 放掉（以前留著，各 slot 停在用過的最長位置，不在 slot 的記憶體裡）
        S->kvlen = 0;
        eng_vr_note(v, "slot evicted; ");
        freed++;
    }
    return freed;
}

// ---------------------------------------------------------------- 重用狀態的自我檢查（SALMON_VERIFY_REUSE；佇列與比對在 eng_vr.c）
int sm_engine_par_verify_pending(sm_engine *e) { (void)e; return eng_vr_pending(); }
void sm_engine_par_verify_stats(sm_engine *e, int out[5]) { (void)e; eng_vr_stats(out); }
// 跑一筆（serve 在 GPU 閒置時呼叫）：另一組 slot 從 0 一段段 prefill 同一段 token（一段 eng_pf_tmax 個，從 0 起 64 的倍數，
// 與一次算完逐位元相同；不接快照、不 xs_copy、不讀寫 SSD），比最後位置的 logits，算完放掉那組 slot。回傳還剩幾筆，-1 = 沒有
int sm_engine_par_verify(sm_engine *e) {
    eng_vr_ev v;
    if (!e || !eng_vr_take(&v)) return -1;
    eng *E = &e->E;
    eng_slot *S = &e->vslot;
    S->id = E->nslots;
    const double t0 = sm_now();
    eng_vr_running(true);
    const float *lg = NULL;
    if (eng_slot_alloc(E, S) && eng_slot_reset(E, S) && eng_kv_reserve(E, S, v.n + 2 * E_TMAX + 8)) {
        const int cap = eng_pf_tmax(E);
        bool ok = true;
        while (ok && S->pos < v.n) {
            const int m = v.n - S->pos < cap ? v.n - S->pos : cap;
            ok = pf_feed(e, S, v.ids + S->pos, m, S->pos + m == v.n, S->pos + m == v.n ? (EF_LOGITS | EF_LAST) : 0, 0, NULL, NULL, NULL);
        }
        if (ok) lg = E->lg_h;
    }
    eng_vr_running(false);
    eng_vr_check(&v, lg, sm_now() - t0);
    eng_slot_free(E, S);
    return eng_vr_pending();
}

bool sm_engine_par_snap(sm_engine *e, int sid) {
    eng_slot *S = par_slot(e, sid);
    if (!S || !S->live || (e->nf_bad >> sid & 1) || S->kvlen <= 0 || S->pos != S->kvlen) return false;
    for (int i = 0; i < S->nsnap; i++) if (S->snaps[i].pos == S->kvlen && sn_cross(&S->snaps[i])) return true;
    snap_put(e, S);
    for (int i = 0; i < S->nsnap; i++) if (S->snaps[i].pos == S->kvlen && sn_cross(&S->snaps[i])) return true;
    return false;
}

bool sm_engine_par_bad(sm_engine *e, int sid) {
    if (!e) return false;
    if (sid < 0) sid = e->cur;
    return sid < 64 && (e->nf_bad >> sid & 1);
}

// ---------------------------------------------------------------- 各段的時間（SALMON_KBENCH）：見 eng_bench.c
int sm_engine_kbench(sm_engine *e, int reps) { return eng_kbench(&e->E, reps); }

// ---------------------------------------------------------------- vision：圖片 → embedding（eng_vis.c）
bool sm_engine_vis_available(const sm_engine *e) { return e && e->E.m->vis; }
static eng_vis *vis_of(sm_engine *e) {
    if (!e || !e->E.m->vis) return NULL;
    if (!e->vis) e->vis = eng_vis_new(&e->E);
    return e->vis;
}
eng_vis *sm_engine_vis_ctx(sm_engine *e) { return vis_of(e); }
int sm_engine_vis_submit(sm_engine *e, sm_vis_img *p) {
    if (!e) { sm_vis_img_free(p); return SM_VIS_E_ARG; }
    if (!e->E.m->vis) { sm_vis_img_free(p); return SM_VIS_E_NOVIS; }
    eng_vis *V = vis_of(e);
    if (!V) { sm_vis_img_free(p); return SM_VIS_E_GPU; }
    return eng_vis_submit(V, p);
}
int sm_engine_vis_poll(sm_engine *e, int h) { return e && e->vis ? eng_vis_poll(e->vis, h) : e && !e->E.m->vis ? SM_VIS_E_NOVIS : SM_VIS_E_ARG; }
bool sm_engine_vis_get(sm_engine *e, int h, int r0, sm_img *out) { return e && eng_vis_get(e->vis, h, r0, out); }
void sm_engine_vis_release(sm_engine *e, int h) { if (e) eng_vis_release(e->vis, h); }
void sm_engine_vis_stats(const sm_engine *e, long long *encoded, long long *hits) { eng_vis_counts(e ? e->vis : NULL, encoded, hits); }
int sm_engine_vis_encode(sm_engine *e, const void *buf, size_t len, int max_tokens, int r0, sm_img *out, int *h) {
    if (!e || !out || !h) return SM_VIS_E_ARG;
    *h = -1;
    if (!e->E.m->vis) return SM_VIS_E_NOVIS;
    sm_vis_img *p;
    int rc = sm_vis_prep(buf, len, max_tokens, &p);
    if (rc) return rc;
    const int k = sm_engine_vis_submit(e, p);
    if (k < 0) return k;
    rc = eng_vis_wait(e->vis, k);
    if (rc < 0) { eng_vis_release(e->vis, k); return rc; }
    eng_vis_get(e->vis, k, r0, out);
    *h = k;
    return 0;
}
