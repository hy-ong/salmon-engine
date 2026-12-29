// from v1.8.0 (src/engine.h, tag v1.8.0 = 7ca8eec).
// 推論 engine 的 API（目前：decode 路徑，一次一個 token；prompt 也逐個 token 餵入）
// 後端無關：serve.c / run.c 只經由這個檔用引擎，連結時選後端（src/cuda/engine_cuda.c 或 src/metal/engine_metal.c）。
#pragma once

#define SM_VERSION "0.2.5" // CUDA 引擎沿用的版本號，每次部署到 Spark 加一版；合併後正式發布也沿用 0.x
#define SM_BASE_VERSION "v1.8.0"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "gpu_api.h"
#include "model.h"

typedef struct sm_engine sm_engine;

// 開啟模型目錄（v1.8.0：權重 mmap 後直接包成 Metal buffer；CUDA：O_DIRECT 讀進 cudaMalloc）。max_ctx：最多幾個 token。
sm_engine *sm_engine_open(const char *model_dir, int max_ctx, char *err, size_t errlen);
void sm_engine_close(sm_engine *e);
const char *sm_engine_backend_name(void); // "cuda" / "metal"（/status 的 profile）
const sm_model *sm_engine_model(const sm_engine *e); // 開著的模型：目錄的種類（src）、各檔路徑、有沒有 MTP。引擎持有

// 餵入一個 token，算出下一個 token 的 logits（FP32，長度 SM_VOCAB），回傳指標（engine 內部的記憶體）。
// dump_layers 非 NULL 時，把每一層之後的殘差流（[48][HC·D] FP32）複製進去（除錯比對用）。
const float *sm_engine_step(sm_engine *e, int32_t token, float *dump_layers);

// 流水線 greedy 生成 n 個 token（第一個是最後一次 sm_engine_step 的 logits 的 argmax）。
// argmax 在 GPU 上做，CPU 在 GPU 執行第 t 步時編碼第 t+1 步。回傳實際生成數，gpu_ms 為 GPU 時間合計。
int sm_engine_generate(sm_engine *e, int n, int32_t *out, double *gpu_ms);

// 一次 prefill 多個 token（context ≤ 2048 的部分批次處理；更長的暫時逐 token）。
// 回傳最後一個 token 的 logits。dump 非 NULL 時（n ≤ 2048）存每層殘差流 [48][n][HC·D]。
const float *sm_engine_prefill(sm_engine *e, const int32_t *ids, int n, float *dump, double *gpu_ms);

// MTP 猜一個 token（必須緊接在主模型處理位置 pos 的那一步之後）：next 是主模型選出的下一個 token，
// 回傳 MTP 預測的再下一個 token（沒有 MTP 權重時回傳 −1）
int32_t sm_engine_mtp_draft(sm_engine *e, int32_t next, int pos, double *gpu_ms);
double sm_engine_vb_bench(sm_engine *e, const int32_t *toks, int k, int reps); // 驗證 k 個 token 的 GPU ms（實驗）
int32_t sm_engine_mtp_chain(sm_engine *e, int32_t next, int pos, double *gpu_ms); // 接著上一次猜下一個（實驗）

// MTP 推測解碼（greedy）：逐 token 處理 prompt（同時填 MTP 的 cache），之後每輪一次驗證 2 個 token。
// 回傳生成數；stats = [輪數, 猜中數]；times = [prompt 的 GPU ms, 生成的 GPU ms, 生成的牆鐘 ms]
int sm_engine_generate_mtp(sm_engine *e, const int32_t *prompt, int np, int n, int32_t *out, int *stats, double *times);

// 一般生成（給 server 用）：處理 prompt → 每生成一個 token 呼叫 cb（回傳 false 就停）
typedef struct {
    float temperature;     // ≤ 0：greedy
    int top_k;             // ≤ 0 或 > 256：取前 256
    float top_p;           // 1：不截斷
    unsigned long long seed;
    int max_tokens;
    const int32_t *stop;   // 遇到就停（不送出），例如 <|im_end|>
    int nstop;
    bool spec;             // 推測解碼（MTP + n-gram）
    const int *persist;    // 處理到這些位置時把狀態存到 SSD（例如 system 訊息結尾）；需要 sm_engine_set_cache_dir
    int npersist;
    volatile bool *yield; // 非 NULL 且為 true 時：在推測解碼一輪結束（或不推測時一個 token）後停下，回傳 SM_FIN_YIELD（並發模式切換用）
    bool (*pf_yield)(void *ctx); // 非 NULL：長 prompt 每 PF 個 token 一段，段與段之間問一次（ctx 同 cb），true 就存快照、回傳 SM_FIN_YIELD（st->pf_done = 算到哪）
} sm_gen;
typedef bool (*sm_tok_cb)(void *ctx, int32_t tok);
typedef struct {
    int prompt, cached, gen, rounds, accepted, ngram_rounds;
    int pf_done; // > 0：prompt 只 prefill 到這裡就讓出（pf_yield），還沒生成
    double prefill_ms, gen_ms;
} sm_gen_stats;
enum { SM_FIN_STOP, SM_FIN_LENGTH, SM_FIN_CALLBACK, SM_FIN_CTX, SM_FIN_YIELD, SM_FIN_ERROR = -1 };
int sm_engine_generate_ex(sm_engine *e, const int32_t *prompt, int np, const sm_gen *g, sm_tok_cb cb, void *ctx, sm_gen_stats *st);
void sm_engine_reset(sm_engine *e); // 回到空的 context
// 後端還不能生成時回傳原因（例如 M0 的空殼 engine），可以生成時回傳 NULL
const char *sm_engine_backend_error(const sm_engine *e);
void sm_engine_set_cache_dir(sm_engine *e, const char *dir); // 持久化前綴快取的目錄

int sm_engine_pos(const sm_engine *e);
sm_gpu *sm_engine_gpu(sm_engine *e);
double sm_engine_last_gpu_ms(const sm_engine *e);
// 各段的穩態時間（真實權重、同一段連續跑 reps 次）。0 = 成功、−1 = 失敗或後端未支援
int sm_engine_kbench(sm_engine *e, int reps);
int sm_engine_hctest(sm_engine *e, const char *dir); // hyper-connection 的 kernel 測試（輸入輸出寫到 dir）；0 = 成功、−1 = 失敗或後端未支援
int sm_engine_df_test(sm_engine *e, const float *feats, const int32_t *toks, int n, int npr); // DFlash2 離線測試 // prefill 各部分的微基準（在最後一段的資料上）

// 除錯（SALMON_TRACE）：驗證與 decode 逐層比對
const void *sm_engine_trace_vb(sm_engine *e, const int32_t *toks, int k);
const void *sm_engine_trace_buf(sm_engine *e, int tok); // 最近一次記的 trace（版面由後端定義；CUDA：eng_core.h 的 eng_trace）
size_t sm_engine_trace_bytes(void);                     // 一份 trace 的位元組

// ---- 並發：每個對話一個 slot（SALMON_SLOTS ≥ 並發數；做完的對話留在 slot 裡，下次接續）。GGUF 與單獨跑逐位元相同；MLX 只在 SALMON_EXACT_SPEC 時相同（否則捨入略有不同）
int sm_engine_par_slots(sm_engine *e);
enum { SM_PAR_MAX = 64 }; // 最多幾個對話同時進行（每步超過 8 個時分組算）；slot 數不受它限制
// busy（以下幾個函式）：[sm_engine_par_slots]，busy[i] = slot i 正在用；NULL = 都沒有
int sm_engine_par_pick(sm_engine *e, const int32_t *prompt, int np, const bool *busy); // 選沒在用的 slot（不為了共用前綴蓋掉長對話），-1 = 沒有
const float *sm_engine_par_prefill(sm_engine *e, int sid, const int32_t *prompt, int np, int *cached); // 回傳最後位置的 logits
const float *sm_engine_par_prefill_to(sm_engine *e, int sid, const int32_t *prompt, int np, int chunk, int *done, int *cached); // 分段：一次最多 chunk 個，*done = 算到哪（> 0 從那裡接著算）
// 同 sm_engine_par_prefill_to（chunk = 0：一次算完），但 logits 不拿回 host：prompt 算完時（*done = np）第一個 token 在裝置上取樣
// （同 sm_engine_par_decode 的 kops_sample；*g，*rng 前進）寫到 *tok。回傳 false = 失敗
bool sm_engine_par_prefill_tok(sm_engine *e, int sid, const int32_t *prompt, int np, int chunk, int *done, int *cached, const sm_gen *g,
                               unsigned long long *rng, int32_t *tok);
void sm_engine_par_persist(sm_engine *e, const int *pos, int n); // 接下來的 par_prefill 處理到這些位置時把狀態存到 SSD（同 sm_gen.persist）
// 共用前綴的交接點（serve 合併同時進來、前綴相同的 prompt）：接下來的 par_prefill_to 算到這些位置時段尾停在那裡、記快照（只在記憶體，不寫 SSD），
// 別的 slot 的 par_prefill_to 再由 xs_copy 複製過去。位置照這組 slot 第一段的起點對齊到 GDN 分塊（合法的分段點：結果與一次算完逐位元相同）。
// 每次 sm_engine_par_persist 都會清掉，要在它之後呼叫；最多 SM_PAR_SNAPAT_MAX 個
enum { SM_PAR_SNAPAT_MAX = 4 };
void sm_engine_par_snapat(sm_engine *e, const int *pos, int n);
int sm_engine_par_copied(sm_engine *e); // 上一次 par_prefill_to 從別的 slot 複製了幾個 token 的前綴（0 = 沒有）
// slot sid 開始 prefill 這個 prompt 時能直接還原到哪（自己的快照、別的 slot、SSD；同 restore 的選法，不動狀態）。e = NULL 或有圖片時 0
int sm_engine_par_have(sm_engine *e, int sid, const int32_t *prompt, int np);
int sm_engine_par_clip(int s0, int start, int end, const int *pts, int n, int cc); // 純函式（測試用）：pts 對齊後落在 (start, end) 的最小位置，沒有就是 end
const float *sm_engine_par_step(sm_engine *e, const int *sids, const int32_t *toks, int B, double *gpu_ms); // [B][vocab] logits（比對 logits 的測試用）
// 一起 decode 一步並在裝置上取樣（同 par_step，logits 不複製回 host）：out[i] = 對話 i 依 *g[i] 抽出的下一個 token、*rng[i] 前進
// （與單獨跑的裝置端 decode 迴圈同一個取樣器 kops_sample）。logits 有 NaN / inf 的對話 out 是 0、狀態已丟掉（sm_engine_par_bad）。
// 回傳 0 = 成功、−1 = 失敗
int sm_engine_par_decode(sm_engine *e, const int *sids, const int32_t *toks, int B, const sm_gen *const *g, unsigned long long *const *rng, int32_t *out,
                         double *gpu_ms);
void sm_engine_par_finish(sm_engine *e, int sid, const int32_t *gen, int ngen); // 生成結束：存快照給下次接續
int sm_engine_par_solo(sm_engine *e, int sid, const int32_t *prompt, int np, const sm_gen *g, sm_tok_cb cb, void *ctx,
                       sm_gen_stats *st); // 只有一個請求：在 slot sid 走一般生成（推測解碼）；cb 回傳 false 中途停下
double sm_engine_par_cost(sm_engine *e, int B); // B 個對話一起 decode 一步的預估牆鐘 ms（最佳分組；0 = 還沒量過）
size_t sm_engine_par_mem(sm_engine *e); // 各 slot 佔的記憶體合計（位元組）；已經放掉、只等背景寫進 SSD 的不算（CUDA，見 sm_engine_ssd_held）
size_t sm_engine_par_slot_mem(sm_engine *e, int sid); // slot sid 佔的（par_mem 裡它的那一份；沒載入 = 0）
size_t sm_engine_par_need(sm_engine *e, int ntok, int nlive); // nlive 個 slot 同時在用時，一個 slot 放 ntok 個 token 最多佔多少（KV 照 chunk 取整 + 狀態、快照（snap_cap）、待重放緩衝區；位元組）
int sm_engine_par_trim(sm_engine *e, const bool *busy, size_t budget, bool one); // 超過 budget 就釋放閒置 slot（重算成本 × 近期度最小的先放；one：只放一組）；回傳放了幾組
// slot sid 重啟後最用得到的狀態（主線的接續點，沒有時是最長的可接續狀態；longest：最長的那份，離接續點很近時沒有）寫到 SSD，不釋放 slot（停服務用）。
// 1 = SSD 有這個檔，或已排進背景寫檔；0 = 不用寫（太短、SSD 已經有別的 slot 涵蓋它的檔）或寫失敗；−1 = 檔比 max 個位元組大，沒寫
int sm_engine_par_save(sm_engine *e, int sid, bool longest, double max);
// serve 的 slot 記憶體調校值：各後端一份（engine_cuda.c、eng_metal_par.c），照那台機器量的，不做通用折衷
typedef struct {
    int level_min;     // 系統可用記憶體低於這個 % 就每秒放一組閒置的 slot（SALMON_MEM_LEVEL_MIN 可改）
    int level_pad;     // slot 用滿預算時，系統可用記憶體要在 level_min + level_pad % 之上
    double reserve_gb; // 沒設 SALMON_SLOT_MEM_GB 時：預算 = 實體記憶體 − 權重檔 − 這麼多
    // 0：預算只在啟動時算一次；進場時每個對話預留到 prompt + max_tokens。
    // > 0：預算隨系統實際可用記憶體重算；每個對話只先預留往後這麼多個 token，載入與長大之前先放掉閒置的 slot（serve.c 的 mem_plan）
    int grow;
    // serve 並發、沒設 SALMON_SLOTS / --slots 時的 slot 數 = 實體記憶體 ÷ 這麼多（一組對話最少佔的：遞迴狀態），一次配好、只受記憶體限制：
    // 沒用到的 slot 不佔裝置記憶體，實際留幾組由 slot 預算決定（par_trim）。0：slot 數 = 並發數
    size_t slot_min;
    double stop_s;     // SIGTERM / SIGINT：最多花幾秒把各 slot 的狀態寫到 SSD 再結束（0 = 不寫，直接結束）
} sm_mem_tune;
extern const sm_mem_tune sm_engine_mem;
// 縮小閒置的 slot（busy 的不動）：KV 容量縮到 max(kvlen, pos) + 餘量、對齊 4096；快照只留 SALMON_IDLE_SNAPS 份（預設 2：最長的與主線的接續點）。
// 要在 GPU 閒置時呼叫（引擎執行緒、兩步之間）。回傳省下的位元組。par_trim 在超過 budget / one 模式時會先呼叫它，
// 平常也會縮閒置超過 SALMON_SHRINK_IDLE 秒（預設 60）的；serve 一般不必自己叫
size_t sm_engine_par_shrink(sm_engine *e, const bool *busy);
// 分段 prefill（par_prefill_to）中途停下時（客戶端取消、逾時）呼叫：slot sid 停在段尾（pos == kvlen）就把狀態記成快照，
// 同一個 prompt 重送時 par_pick 會選回這組、par_prefill_to（*done = 0）從這裡接續，結果與一次算完逐位元相同。
// 沒載入的 slot 也可以。回傳 true = 這組現在有長度 kvlen 的快照；false = 不在段界（例如已在生成，改用 par_finish）或 sid 無效
bool sm_engine_par_snap(sm_engine *e, int sid);
// 非有限值（NaN / inf）的 logits：engine 在每個 lm_head 之後檢查，找到時那個 slot 的狀態與快照全部丟掉（不存快照、不寫 SSD），
// 這次呼叫失敗（prefill / 單獨生成回傳 NULL / SM_FIN_ERROR）；一起 decode / 驗證時只丟那個對話、它的 logits 列換成 0。
// true = slot sid 這樣丟掉過、之後還沒有新的 prefill（sid < 0：非並發模式目前的 slot）。serve 用來結束那個請求、回報原因
bool sm_engine_par_bad(sm_engine *e, int sid);
const float *sm_engine_par_vstep(sm_engine *e, const int *sids, const int *n, const int32_t *toks, int B,
                                 double *gpu_ms); // 並發推測解碼：對話 i 驗證 n[i] 個 token（toks 依序排，Σn ≤ 8；GGUF）；回傳 [Σn][vocab] logits
int sm_engine_par_vaccept(sm_engine *e, const int *acc, const int32_t *nx); // 上一次 vstep 之後：對話 i 接受了 acc[i] 個猜測（狀態寫回、位置前進）；
                                                                          // nx 非 NULL：接著從 nx[i] 猜下一塊（DFlash2，sm_engine_par_draft 取）
int sm_engine_par_vdraft(sm_engine *e, const int *sids, const int32_t *anchors, int B); // 各對話從目前位置、anchor 猜一塊
void sm_engine_par_keepdf(sm_engine *e, bool on); // 一起 decode 時也維持各對話的 DFlash2 上下文（之後要換成一起推測解碼時用）
int sm_engine_par_draft(sm_engine *e, int sid, int32_t *dr, float *pr); // 這個對話最近一次的猜測（回傳個數；pr = 各位置的信心）
// 重用狀態的自我檢查（SALMON_VERIFY_REUSE=N，除錯；沒設時這些都不做事）：用到快照 / xs_copy / SSD 的 prompt 每 N 個記一個，
// 閒置時 sm_engine_par_verify 在空的 slot 從頭重算、比對最後位置的 logits，結果寫到 stderr（[verify] OK / TIE / MISMATCH）
void sm_engine_par_tag(sm_engine *e, int sid, int id); // 請求 id（紀錄用）：選好 slot 後呼叫
int sm_engine_par_verify_pending(sm_engine *e);      // 等著檢查的筆數
int sm_engine_par_verify(sm_engine *e);              // 跑一筆（GPU 閒置時）；回傳還剩幾筆，-1 = 沒有
void sm_engine_par_verify_stats(sm_engine *e, int out[5]); // OK、TIE、MISMATCH、跳過、等著的
// SSD 快取的累計（sm_engine_set_cache_dir 之後；每件事 engine 也在 stderr 寫一行 [ssd]）。哪個執行緒都可以讀
enum {
    SM_DC_WRITTEN,       // 寫了幾個檔（slot 釋放前、persist 點）
    SM_DC_WRITE_BYTES,   // 寫的位元組
    SM_DC_WRITE_FAILED,  // 寫失敗（含非有限值、檔超過 SALMON_CACHE_GB）
    SM_DC_EVICT_UNSAVED, // slot 釋放時狀態沒留在 SSD（太短、寫失敗；檔已經有了、別的 slot 涵蓋的不算）
    SM_DC_READ_HITS,     // 從 SSD 讀回幾次
    SM_DC_READ_TOKENS,   // 讀回的 token
    SM_DC_READ_BYTES,    // 讀回的位元組
    SM_DC_READ_FAILED,   // 找到檔但讀回失敗
    SM_DC_READ_MISSES,   // 查了 SSD、沒有可用的檔
    SM_DC_NOT_READ,      // SSD 有更長的檔，但沒讀（CUDA：讀檔比重算慢；Metal：已有的前綴 ≥ prompt 的一半）
    SM_DC_DELETED,       // 超過 SALMON_CACHE_GB 刪掉的檔
    SM_DC_TAKEOVER_LOST, // slot 換 prompt 時丟掉、SSD 也沒有的狀態（≥ SALMON_EVICT_PERSIST_MIN 個 token）
    SM_DC_EVICT_COVERED, // slot 釋放、停服務時不寫的狀態：別的 slot 有同一段前綴、更後面的狀態
    SM_DC_NSTAT
};
void sm_engine_dc_stats(sm_engine *e, long long out[SM_DC_NSTAT]);
// 等到排進背景的 SSD 寫入全部寫完（成功或失敗都算；成功的都已改名成正式的檔）。結束程序之前要呼叫，不然還沒寫完的狀態就丟了；
// 哪個執行緒都可以呼叫，但等的時候引擎執行緒不能再排新的。Metal 的寫入是同步的：立刻回來
void sm_engine_ssd_wait(sm_engine *e);
// slot 已經放掉、只等背景寫檔的記憶體（位元組；不在 par_mem 裡，寫完就放掉）。只能在引擎執行緒呼叫。Metal：0
size_t sm_engine_ssd_held(sm_engine *e);
// 連續批次（W45）：多個 prompt 的 prefill 分段與一起 decode 交錯。先 sm_engine_par_pf_begin（還原快取的前綴、規劃檢查點；
// persist / snapat 照呼叫前的設定），之後每步 decode（par_step）之外，另一次 forward 用 sm_engine_par_pfstep 把幾個 prompt 的
// 下一段合成一段算（多序列 kpf，合計 ≤ budget 個 token；段停在檢查點與 64 的倍數）
typedef struct {
    int sid;
    const int32_t *prompt;
    int np;
    int done;                 // prompt 算到哪（pfstep 更新；−1 = 失敗）
    const sm_gen *g;          // 第一個 token 的取樣設定：prompt 算完時（done = np）在裝置上取樣，*rng 前進
    unsigned long long *rng;
    int32_t tok;              // prompt 算完時取樣出的第一個 token（pfstep 設）
} sm_pfseg;
// pf_begin 回傳 1 = 已經算完（同一個請求的續接；第一個 token 同 sm_engine_par_prefill_tok 寫到 *tok）、0 = 從 *done 起要算、−1 = 失敗
int sm_engine_par_pf_begin(sm_engine *e, int sid, const int32_t *prompt, int np, int *done, int *cached, const sm_gen *g, unsigned long long *rng,
                           int32_t *tok);
// pfstep 回傳算了幾個 token（0 = 這次一段都排不進、−1 = 失敗）
int sm_engine_par_pfstep(sm_engine *e, sm_pfseg *pf, int P, int budget, double *gpu_ms);
int sm_engine_par_pf_max(sm_engine *e); // 一次 sm_engine_par_pfstep 最多幾個 token（kpf 一段的上限）
// 並發 MTP 推測解碼（Qwen4，eng_spec.c）：取代 sm_engine_par_step + 取樣。B 個對話一輪：對話 i 的上一個 token toks[i]（已送出、還沒餵；
// 剛 prefill 完時就是由 prefill 的 logits 取樣出的第一個 token），各自用上一輪 MTP 的猜測（猜幾個：依猜中率與驗證列數的 GPU 成本，
// 選每秒期望 token 最多的），一次 forward 驗證全部，裝置上接受判定（g[i] 的取樣設定；取樣時 *rng[i] 前進），MTP 一起猜下一輪。
// out[i][0 … n[i]) = 這輪對話 i 產生的 token（接受的猜測 + 下一個，1 … 8 個；n[i] = 0：logits 有 NaN / inf，狀態已丟掉，同 sm_engine_par_bad）。
// 每步的對話組合可以不同（B ≤ SM_PAR_MAX）。≤ 8 個對話時 greedy 的輸出與單獨跑（也與 par_step 一起 decode）逐位元相同；
// 更多時驗證走 tensor core（同 par_step 超過 8 列），不保證與單獨跑相同。
// 回傳 0 = 成功、−1 = 失敗或不支援（沒有 MTP / SALMON_NO_MTP）。B = 0：只載入 drafter，回傳能不能用
int sm_engine_par_mtp(sm_engine *e, const int *sids, const int32_t *toks, int B, const sm_gen *const *g, unsigned long long *const *rng,
                      int32_t (*out)[8], int *n, double *gpu_ms);
// 上一次 sm_engine_par_mtp 之後，對話 sid 在 out[sid][keep − 1] 停下（那個是停止 token、或送出的最後一個：max_tokens、思考上限等）：
// 狀態退回到同 decode 停在那裡（last 與 out 的前 keep − 1 個算過，第 keep − 1 個不算）。keep ≥ 這輪的 n 時不做事
bool sm_engine_par_mtp_keep(sm_engine *e, int sid, int keep);
// 測試用（build/run 的 SALMON_PARM + SALMON_PAR_KL）：上一次 sm_engine_par_mtp 第 i 個對話產生 out[i][t] 的那列 logits（驗證的那列，複製到主機；
// 下一次呼叫 engine 之前有效）。沒有那列時 NULL
const float *sm_engine_par_mtp_logits(sm_engine *e, int i, int t);
int32_t sm_engine_sample(const float *logits, const sm_gen *g, unsigned long long *rng);

// ---- vision（圖片輸入）。prompt 仍是 int32 陣列：一張圖展開成 N = gh·gw 個虛擬 id（sm_img_vid(sha)，一律是負數，不會與 vocab 撞），
// 另附一張圖片表。<|vision_start|> / <|vision_end|> 是普通 token，由呼叫端照 chat template 放。位置照 HF 的 get_rope_index（3D M-RoPE：
// 圖片第 k 個 token 的 (t, h, w) = (s, s + k / gw, s + k % gw)，s = 目前的 rope 位置；整張圖只佔 max(gh, gw) 個位置），PLE 在圖片位置用 ple
// （0 = <|image_pad|> 248056）。快取（快照、別的 slot、SSD）比 token 之後再比圖片表的 r0 / gh / gw / 完整 sha，不同就截到那張圖之前。
enum { SM_IMG_MAX = 1024, SM_IMG_TOKEN = 248056 };
typedef struct {
    int r0;           // prompt 中這張圖第一個 token 的位置
    int gh, gw;       // merge 之後的格數（token 數 gh·gw）
    uint8_t sha[32];  // 完整 SHA-256（正規化後的像素 + 尺寸）
    const float *emb; // 裝置 FP32 [gh·gw][2048]，列優先、連續；第 k 列 = 第 k / gw 行、第 k % gw 欄（HF 的 merge 區塊順序）。要算到的列才讀
    int32_t ple;      // PLE 在這些位置用的 token（0 = SM_IMG_TOKEN；測試用）
} sm_img;
static inline int32_t sm_img_vid(const uint8_t sha[32]) {
    const uint32_t h = (uint32_t)sha[0] | (uint32_t)sha[1] << 8 | (uint32_t)sha[2] << 16 | (uint32_t)sha[3] << 24;
    return (int32_t)(0x80000000u | (h & 0x7fffffffu));
}
// 下一次以 slot sid 的 prompt 為輸入的呼叫（par_pf_begin / par_prefill_to / par_prefill_tok / par_solo；sid < 0：generate_ex / prefill）用這張表
// （複製；emb 要一直有效到那個 prompt 算完）。表項依 r0 遞增、不重疊、n ≤ SM_IMG_MAX；prompt 的虛擬 id 要剛好被表項涵蓋，否則那次呼叫失敗。
// 純文字的 prompt 不必呼叫。回傳 false = 表本身不合（n、gh、gw、r0 的順序）
bool sm_engine_set_images(sm_engine *e, int sid, const sm_img *im, int n);

// ---- vision：圖片 bytes → embedding（CPU 端 src/core/vis_img.c、GPU 端由後端實作：src/cuda/eng_vis.c；呼叫流程見 INTERFACES 第 4 節）
enum {
    SM_VIS_E_ARG = -1,       // 參數錯（NULL、len 0、max_tokens 不合理、handle 無效）
    SM_VIS_E_FORMAT = -2,    // 不是 JPEG / PNG（WebP、GIF…）
    SM_VIS_E_16BIT = -3,     // 16-bit PNG
    SM_VIS_E_DECODE = -4,    // 損壞 / 不完整
    SM_VIS_E_TOO_LARGE = -5, // 原圖像素太多（> 89478485）
    SM_VIS_E_ASPECT = -6,    // 長寬比 > 200
    SM_VIS_E_NOMEM = -7,     // 主機記憶體不夠
    SM_VIS_E_NOVIS = -8,     // 模型目錄沒有 vision 權重（Ultra 的 *Vision.strata、GGUF 的 mmproj）
    SM_VIS_E_GPU = -9,       // 權重載入、GPU 記憶體或 kernel 失敗（細節寫在 stderr 的 [vision] 行）
    SM_VIS_E_UNSUPPORTED = -10, // 模型有 vision 權重，但這個後端還不支援圖片輸入
};
enum { SM_VIS_MIN_TOKENS = 64, SM_VIS_MAX_TOKENS = 16384 }; // 每張圖的 token 數（HF preprocessor_config）
const char *sm_vis_strerror(int err);
// CPU（任何執行緒、不需要 engine）。max_tokens ≤ 0 = SM_VIS_MAX_TOKENS；超過照 HF smart_resize 縮小。
// probe：只讀檔頭，回傳 token 數 (*gh)·(*gw)（merge 之後的格數）或 SM_VIS_E_*；與 prep 的結果一定相同
int sm_vis_probe(const void *buf, size_t len, int max_tokens, int *gh, int *gw);
typedef struct sm_vis_img sm_vis_img; // 前處理好的圖（resize 後的 RGB + sha）
int sm_vis_prep(const void *buf, size_t len, int max_tokens, sm_vis_img **out); // 0 或 SM_VIS_E_*（逐位元同 HF 的前處理）
void sm_vis_img_info(const sm_vis_img *p, int *gh, int *gw, uint8_t sha[32]);
void sm_vis_img_free(sm_vis_img *p);
// 原圖像素上限（解壓炸彈防護，檔頭的寬高檢查）：≤ 0 = 預設 89478485（PIL 的 MAX_IMAGE_PIXELS）。啟動時呼叫一次，之後 probe / prep 只讀
void sm_vis_set_max_pixels(long long n);
// engine 執行緒
bool sm_engine_vis_available(const sm_engine *e);
int sm_engine_vis_submit(sm_engine *e, sm_vis_img *p);       // 取得 p（成功失敗都由引擎釋放）；handle ≥ 0 或 SM_VIS_E_*；同一張圖共用、不重算
int sm_engine_vis_poll(sm_engine *e, int h);                  // 推進排程：1 = 好了、0 = 還在算、< 0 = 失敗（handle 仍要 release）
bool sm_engine_vis_get(sm_engine *e, int h, int r0, sm_img *out); // 好了之後填 sm_img（emb 是裝置 FP32 [gh·gw][2048]，ple = 0）
void sm_engine_vis_release(sm_engine *e, int h);              // 用到它的 prompt 算完之後才呼叫
void sm_engine_vis_stats(const sm_engine *e, long long *encoded, long long *hits); // GPU 實際編碼的張數、embedding 快取命中（含排隊中共用）的張數
// 同步的便利版：prep + submit + 等到好 + get。回 0 或 SM_VIS_E_*；成功時 *h 之後要 release
int sm_engine_vis_encode(sm_engine *e, const void *buf, size_t len, int max_tokens, int r0, sm_img *out, int *h);
int sm_engine_spec_accept(const float *lg, const int32_t *dr, int nd, const sm_gen *g, unsigned long long *rng,
                          int32_t *nx); // 推測解碼的接受判定：回傳接受幾個猜測，*nx = 下一個 token // 同 sm_engine_generate_ex 的取樣（rng 會前進）
