// Metal 的 Qwen4 引擎內部介面（engine.h 的實作共用；src/core 不引入）。
//   eng_core.c   ：權重、slot、forward（這個檔的 sm_meng_* / sm_mslot_*）
//   eng_cache.c  ：前綴快取（快照、別的 slot、SSD；sm_mc_*）
//   engine_metal.c：engine.h 的基本 API 與單一對話（step / prefill / generate / generate_ex）
// 並發（par_*）、MTP、vision 在各自的檔，私有狀態並發的掛在 sm_engine 的 par，關閉時由 sm_mpar_free 釋放。
// 數值照 CUDA 後端（src/cuda/eng_core.c 的 encode，GGUF 分支）；kernel 在 kernels/q4_*.metal。只支援 GGUF Q8_0（SM_SRC_GGUF）。
// 所有函式都在引擎執行緒呼叫，同步執行完才回傳（回傳後 CPU 可以直接讀寫 buffer）
#pragma once
#include "engine.h"
#include "gpu.h"

enum {
    SM_M_SBYTES = SM_LIN_VH * SM_LIN_DK * SM_LIN_DV * 4, // 一層 DeltaNet 的 S（FP32）
    SM_M_NLIN = 30, SM_M_NATT = 10,
    SM_M_CONVB = 3 * SM_LIN_QKV * 4,                     // 一層 conv 狀態
    SM_M_PLEB = 9 * SM_HCD * 4,                          // PLE conv 狀態
    SM_M_KVTOK = 2 * 1024 + 256 + 64,                    // 一層一個 token 的 KV：K、V 各 1024、raw k 256、區塊 key 256 / 4
    SM_M_KVALIGN = 4096,                                 // KV 容量的對齊（token）
    SM_M_DECMAX = 72,                                    // decode kernel 一次最多幾列；也是一次最多幾列 logits
    SM_M_SNAPS = 8,
    SM_M_MIDS = 4,                                       // 一段最多幾個段中檢查點
};
#define SM_M_STBYTES ((size_t)SM_M_NLIN * (SM_M_SBYTES + SM_M_CONVB) + SM_M_PLEB) // 遞迴狀態：S [30]、conv [30]、PLE conv

// 一塊權重：buffer 與位元組位移（不擁有）
typedef struct { const sm_buf *b; size_t off; } sm_mref;
typedef struct { sm_mref w; int N, K, bf; } sm_mmat; // [N][K]；bf：BF16，否則 Q8_0
typedef struct { sm_mref norm; sm_mmat di, up; bool inject; } sm_mhc; // di：[260 或 256][8192]（down 與 inject 相鄰）
typedef struct {
    bool att;
    sm_mhc ahc, mhc;
    sm_mmat qkv, z, a, b, out;       // DeltaNet
    sm_mref conv, aneg, dtb, nrm;
    sm_mmat q, k, v, o, idx;         // attention（idx [640][2048]：q 512 | k 128）
    sm_mref qn, kn, iqn, ikn;
    sm_mmat router, sgw, sg, su, sd; // MoE
    sm_mref eg, eu, ed;              // routed expert 的 gate / up / down（第 e 個在 off + e·estride）
    uint64_t estride;
} sm_mlayer;

enum { // kernel（sm_meng.k[]）
    MK_Q8, MK_Q8S, MK_BF, MK_SILUMUL, MK_EMBED, MK_RESID, MK_NF, MK_HCD, MK_HCU, MK_HCPRE, MK_HCMID, MK_HCMIX, MK_GCONV, MK_GGATE, MK_GSTEP, MK_GOUT,
    MK_PGATHER, MK_PGATE, MK_PCONV, MK_RSEL, MK_MGU, MK_MDN, MK_MCMB, MK_MSORT, MK_MGATHER, MK_MSCAT, MK_APREP, MK_SCORE, MK_TOPK, MK_ATTN, MK_AMERGE,
    MK_MIN, MK_MINS, MK_MMQ8, MK_MMBF, MK_MMGU, MK_MMDN, MK_COPY, MK_N
};

typedef struct sm_meng {
    sm_gpu *g;
    sm_model *m;
    int max_ctx, tmax;               // tmax：一次 forward 最多幾列（prefill kernel）
    sm_kernel *k[MK_N];
    // 權重
    struct sm_mweights *w;
    sm_mlayer L[SM_LAYERS], mtp;     // mtp：m->has_mtp 時有效
    sm_mhc mixer, mtp_mixer;
    sm_mmat lm, ple_key, ple_val, mtp_fc_emb, mtp_fc_hidden;
    sm_mref embed, ple_tab, ple_nk, ple_nq, ple_nc, ple_cw, mtp_ne, mtp_nh;
    // 工作區（列 = 這次 forward 的第幾個 token）
    sm_buf tok, h, out, raw[2], x;                 // h [T][4][2048]、out [T][2048]（還沒加進 h 的殘差）、raw [T][4]、x [T][2048]
    sm_buf part, rstd, hn, hd, tr, hu;             // HC
    sm_buf X, sx, X2, sx2;                         // GEMM 的輸入
    sm_buf qkv, z, ab, cv, gab, gy;                // DeltaNet
    sm_buf kk, vv, iqk, aq, iq, score, sel, apart; // attention（qg 用 qkv、ay 用 gy）
    sm_buf rlg, ids, w8, sgate, shg, shu, shh;     // MoE
    sm_buf A, P, ord, rank, tiles, Xg, sxg, Ah, sa;
    sm_buf pe, pk, pv, pcn;                        // PLE
    sm_buf logits, bad, xl;                        // logits [SM_M_DECMAX][V]、bad [tmax + SM_M_DECMAX]
    sm_buf nul;                                    // 不用的綁定
    size_t work_bytes, weight_bytes;
    double last_ms;                                // 最近一次 forward 的 GPU 時間
} sm_meng;

typedef struct {
    int pos;
    sm_buf st;                       // SM_M_STBYTES
    unsigned long long age;
    bool exact, pin;                 // exact：狀態全由 prefill kernel 從 0 算出（可以跨請求用）
    int tag;
} sm_msnap;

typedef struct sm_mslot {
    int id;
    bool live;
    int pos;                         // 處理過的 token 數
    int cap;                         // KV 容量（token）
    sm_buf st;                       // 遞迴狀態（排列見 SM_M_STBYTES）
    sm_buf hist;                     // int32 [max_ctx + 2]：前兩格 EOS、位置 p 的 token 在 [p + 2]
    sm_buf kv[SM_M_NATT];            // 一層一塊：K [cap][2][256] | V [cap][2][256] | rawk [cap][128] | kblk [cap / 4][128]
    int kvlen;                       // 前綴快取用：hist 的前 kvlen 個 token 已確定
    int exact;                       // 到這個位置為止全由 prefill kernel 算出（−1 = 不是）
    bool bad;                        // logits 有 NaN / inf：狀態作廢
    int tag;
    unsigned long long used;
    double last;
    sm_msnap snap[SM_M_SNAPS];
    int nsnap;
} sm_mslot;
static inline int32_t *sm_mslot_toks(const sm_mslot *S) { return (int32_t *)S->hist.ptr + 2; }
// 遞迴狀態各段的 CPU 指標（st = slot 或快照的 buffer，li = 第幾個 DeltaNet 層）；全是 FP32
static inline float *sm_mst_S(const sm_buf *st, int li) { return (float *)((char *)st->ptr + (size_t)li * SM_M_SBYTES); }          // [32][128][128]
static inline float *sm_mst_conv(const sm_buf *st, int li) { return (float *)((char *)st->ptr + (size_t)SM_M_NLIN * SM_M_SBYTES + (size_t)li * SM_M_CONVB); } // [3][8192]
static inline float *sm_mst_ple(const sm_buf *st) { return (float *)((char *)st->ptr + (size_t)SM_M_NLIN * (SM_M_SBYTES + SM_M_CONVB)); } // [9][8192]
// KV 各段在一層的 buffer 裡的位元組位移（容量 cap 個 token）；一個 token 的大小：K 1024、V 1024（FP16）、rawk 256（BF16）；kblk 每 4 個 token 256（FP16）
static inline size_t sm_mkv_K(int cap) { (void)cap; return 0; }
static inline size_t sm_mkv_V(int cap) { return (size_t)cap * 1024; }
static inline size_t sm_mkv_rawk(int cap) { return (size_t)cap * 2048; }
static inline size_t sm_mkv_kblk(int cap) { return (size_t)cap * 2304; }

// ---------------------------------------------------------------- eng_core.c
const char *sm_merr(void);
bool sm_mfail(const char *fmt, ...) __attribute__((format(printf, 1, 2))); // 記錯誤訊息，回傳 false
bool sm_meng_open(sm_meng *E, const char *dir, int max_ctx, char *err, size_t errlen);
void sm_meng_close(sm_meng *E);
bool sm_mbind_mat(sm_meng *E, const sm_mat *m, sm_mmat *o); // 模型的矩陣 / 小 tensor → buffer
bool sm_mbind_vec(sm_meng *E, sm_t t, sm_mref *o);

sm_mslot *sm_mslot_new(sm_meng *E, int ctx);                // KV 容量至少 ctx 個 token（0 = 之後 reserve 才配）；id 由呼叫端設。失敗回傳 NULL（sm_merr）
void sm_mslot_free(sm_mslot *S);
bool sm_mslot_alloc(sm_meng *E, sm_mslot *S);               // release 過的再配置（已配置就不做事；KV 由 reserve 配）
void sm_mslot_release(sm_mslot *S);                         // 放掉全部記憶體（S 本身不 free，之後可以再 alloc）
void sm_mslot_reset(sm_mslot *S);                           // pos = 0、遞迴狀態歸零（KV、快照不動）
bool sm_mslot_reserve(sm_meng *E, sm_mslot *S, int need);   // KV 至少放得下 need 個 token（長大時複製前 pos 個）
bool sm_mslot_shrink(sm_meng *E, sm_mslot *S, int need);    // KV 縮到剛好放得下 need 個（≥ pos、kvlen）
bool sm_mslot_copy(sm_meng *E, sm_mslot *d, const sm_mslot *s); // d = s 目前的狀態（不含快照）
bool sm_mslot_copy_at(sm_meng *E, sm_mslot *d, const sm_mslot *s, const sm_buf *st, int upto); // d = s 的 KV 前 upto 個 + 位置 upto 的狀態 st
size_t sm_mslot_bytes(const sm_meng *E, int ctx);           // 放 ctx 個 token 的 slot 佔多少（不含快照）
size_t sm_mslot_used(const sm_mslot *S);                    // 目前佔多少（含快照）

// 一段：slot 從目前位置接著 n 個 token。段中檢查點：前 mid[k] 個 token 之後的遞迴狀態寫到 midst[k]（SM_M_STBYTES；mid 升冪、0 < mid < n）
typedef struct {
    sm_mslot *s;
    const int32_t *tok;
    int n;
    int nmid, mid[SM_M_MIDS];
    const sm_buf *midst[SM_M_MIDS];
} sm_mseq;
enum {
    SM_MF_PF = 1,   // 走 prefill kernel（GEMM）；沒有的話是 decode kernel，Σn ≤ SM_M_DECMAX
    SM_MF_LAST = 2, // 每段最後一列的 logits（段 i 在 logits 第 i 列；nq ≤ SM_M_DECMAX）
    SM_MF_ALL = 4,  // 每一列的 logits（第 r 列；Σn ≤ SM_M_DECMAX）
    SM_MF_HID = 8,  // 算完時 E->h 的每一列都是完整的最後殘差流（MTP 用；沒有的話最後一個子層的殘差可能還在 out）
    SM_MF_HOLD = 16, // 不動 S->pos / kvlen / exact（推測解碼的驗證：遞迴狀態仍會前進，呼叫端先存、之後還原）
};
// 多段一次 forward（各段是不同的 slot，Σn ≤ E->tmax）：dense 部分一起算，狀態相關的各段各自算。成功時更新各 slot 的 hist、pos、exact。
// logits 有 NaN / inf 的段：S->bad = true（函式仍回傳 true）。回傳 false = 失敗（sm_merr），slot 的狀態不能再用（要 reset 或還原快照）
bool sm_meng_fwd(sm_meng *E, const sm_mseq *q, int nq, unsigned fl);
static inline float *sm_meng_logits(const sm_meng *E, int row) { return (float *)E->logits.ptr + (size_t)row * SM_VOCAB; }
// 單一 slot（失敗回 −1；負的 token id = 圖片的虛擬 id，拒絕）：n = 1 走 decode kernel、n > 1 走 prefill kernel（自動切成 ≤ tmax 的段）。logits_last 非 NULL：最後一個 token 的 logits。0 = 成功、−1 = 失敗
int sm_meng_forward(sm_meng *E, sm_mslot *S, const int *tok, int n, float *logits_last);

// 單一 slot 的 decode 迴圈（GPU 跑這一步時先編好下一步）：enc（pos = 那一步的位置，KV 要先 reserve 好）→ run（送出）→ wait（logits 在第 0 列；
// NaN / inf 回傳 false、S->bad）。編好又不用的用 sm_batch_cancel 丟掉
sm_batch *sm_meng_dec_enc(sm_meng *E, sm_mslot *S, int pos);
void sm_meng_dec_run(sm_meng *E, sm_mslot *S, sm_batch *b, int32_t tok);
bool sm_meng_dec_wait(sm_meng *E, sm_mslot *S, sm_batch *b);

// 編碼用的積木（concurrent batch；函式開頭假設輸入已可讀，結尾已下 barrier）。MTP 的那一層也用這些
typedef struct {
    sm_meng *E;
    sm_batch *b;
    bool pf;      // GEMM 路徑
    int T;        // 列數
    bool pending; // out 還沒加進 h
    int ji;       // raw 目前那份
} sm_menc;
void sm_me_mv(sm_menc *c, const sm_mmat *W, const sm_buf *x, size_t xo, const sm_buf *y, size_t yo, int ldy, unsigned flags, const sm_buf *scale); // 不下 barrier；pf 時 x 要先經 sm_me_in
void sm_me_in(sm_menc *c, const sm_buf *x, int K);          // pf：x → X、sx（不下 barrier）；decode 不做事
void sm_me_hc(sm_menc *c, const sm_mhc *H);                 // h、out、raw → x（並套用延後的殘差）
void sm_me_moe(sm_menc *c, const sm_mlayer *L);             // x → out（pending = true）
// x → out。各段的 KV 在 kv[i]（容量 cap[i]）、位置 pos[i] 起 n[i] 列，列依序排
void sm_me_attn(sm_menc *c, const sm_mlayer *L, int nq, const sm_buf *const *kv, const int *cap, const int *pos, const int *n);

// ---------------------------------------------------------------- struct sm_engine（engine_metal.c 開 / 關）
// 分工：快照、SSD、還原、prefill 分段都在 eng_cache.c（單一對話與並發共用同一份），並發層直接呼叫 sm_mc_*，不要另寫一份。
// KV 長大 / 縮小用 sm_mslot_reserve / sm_mslot_shrink（就地換 buffer，slot 指標不變）。
// 沒有逐層 trace 結構（CUDA 的 eng_trace）：trace_buf / trace_bytes 維持 NULL / 0
struct sm_mpar; // 並發層的私有狀態（並發層自己配置、定義 sm_mpar_free）
struct sm_engine {
    sm_meng *E;
    int max_ctx;
    sm_mslot *slots[SM_PAR_MAX];     // open 時全部建好（沒配置記憶體的 live = false，用到才 sm_mslot_alloc）
    int nslots, cur;                 // cur：單一對話模式的 slot
    bool par_on;                     // 用過 par_* API（並發層設）
    unsigned long long clk, nf_bad;  // nf_bad：位元 = slot 因 NaN / inf 丟掉過
    int persist[8], persist_a[8], npersist;
    int snapat[SM_PAR_SNAPAT_MAX], npin_at;
    int pin[16], npin;
    int xs_n;                        // 上一次 restore 從別的 slot 複製了幾個
    char cache_dir[1024], fp_model[96];
    long long dcs[SM_DC_NSTAT];
    struct sm_mpar *par;
};
void sm_mpar_free(struct sm_mpar *p); // sm_engine_close 在 par 不是 NULL 時呼叫

// ---------------------------------------------------------------- eng_cache.c（規則同 CUDA：engine_cuda.c 的 snap_* / dc_* / xs_copy / restore / pf_plan）
enum { SM_M_CK = 64 };
int sm_mc_lcp(const int32_t *a, int na, const int32_t *b, int nb);
bool sm_mc_cross(const sm_msnap *n);                                  // 跨請求能用（exact、64 的倍數）
void sm_mc_snap(sm_engine *e, sm_mslot *S);                           // 目前狀態存快照
void sm_mc_drop_after(sm_mslot *S, int common);                       // 丟掉比 common 長的快照
int sm_mc_restore(sm_engine *e, sm_mslot *S, const int32_t *prompt, int np, int tag, bool *cont); // 還原到最好的狀態；回傳起點、−1 = 失敗
int sm_mc_have(sm_engine *e, int sid, const int32_t *prompt, int np); // 同 restore 的選法，不動狀態
int sm_mc_plan(sm_engine *e, int start, int np, int *out);            // 檢查點（升冪，最多 24 個）
// 從 S->pos prefill 到 end（ck：檢查點，存快照、persist 點寫 SSD）；last_lg：最後一個 token 的 logits 在第 0 列。false = 失敗（NaN 時已作廢）
bool sm_mc_prefill(sm_engine *e, sm_mslot *S, const int32_t *prompt, int end, const int *ck, int nck, bool last_lg, double *gpu_ms);
// 檢查點：狀態（own = 段中檢查點的 buffer，取得所有權；NULL = 目前狀態）存成位置 pos 的快照，persist 點寫 SSD。多段 prefill（sm_meng_fwd）自己呼叫
void sm_mc_ck(sm_engine *e, sm_mslot *S, sm_buf *own, int pos, bool exact);
void sm_mc_poison(sm_engine *e, sm_mslot *S);                         // NaN / inf：狀態與快照作廢
bool sm_mc_evict(sm_engine *e, sm_mslot *S);                          // slot 釋放前：夠長就寫 SSD。true = SSD 有這份狀態
bool sm_mc_open(sm_engine *e, char *err, size_t errlen);              // 模型身分（SSD 指紋）

// ---------------------------------------------------------------- engine_metal.c
// 在 slot S 跑一個請求（generate_ex 與 par_solo 共用；同 CUDA 的 gen_run）。g->spec 不看：Metal 沒有推測解碼，一律一般 decode
int sm_mgen_run(sm_engine *e, sm_mslot *S, const int32_t *prompt, int np, const sm_gen *g, sm_tok_cb cb, void *ctx, sm_gen_stats *st);
