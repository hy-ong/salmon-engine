// from v1.8.0 (tools/serve.c, tag v1.8.0 = 7ca8eec).
// HTTP server（源自 v1.8.0；engine 在連結時選後端）：Anthropic Messages API（/v1/messages，含串流）與 OpenAI Chat Completions（/v1/chat/completions）
// 最多 PAR_DEF 個請求同時進行，多的排隊；做完的對話留在 slot 裡等下次接續，組數只受記憶體限制（sm_mem_tune 的 slot_min）。
// --parallel N（1 … 64，1 = 一次一個）改同時進行的上限：測試與量測用，不寫進 --help。
// 照當下的請求數與實測速度自動選推測解碼（輪流，≤ 3 個對話時才考慮；SALMON_PAR_SLICE_MAX）或一起 decode（超過 8 個時分組），
// 一起 decode 的 greedy 輸出與單獨跑逐位元相同（推測解碼的驗證只差捨入，near-tie 處可能分岔）。
// 串流時每 10 秒沒有輸出就送 keepalive（ping）；用戶端斷線就取消請求（GPU 停下、slot 放出來）。思考太長時收尾、留空間給回答
// （同 Strata 的 answer_room；SALMON_NO_ANSWER_ROOM=1 關掉）；思考進了迴圈就提早收尾，歷史裡的迴圈只留之前的部分（SALMON_NO_LOOP_TRIM=1 關掉後者）。
// 並發時：預估 prompt 要等超過 SALMON_MAX_WAIT_S 秒（預設 90，0 = 關）才算完就先回 529 + retry-after；有人在生成時分段 prefill
// 一段約 SALMON_PAR_CHUNK_MS（預設 200）、兩段之間生成至少 max(一段的時間, SALMON_PAR_DECODE_MS（預設 200）)；系統可用記憶體低於
// SALMON_MEM_LEVEL_MIN %（預設：Metal 20、CUDA 10）時逐一釋放閒置的 slot。同時在 prefill、共用至少 SALMON_COAL_MIN（預設 2048，0 = 關）個 token 前綴的 prompt
// 只算一次共用的部分，其他的從那個 slot 複製（coal_plan）。
// 用法：build/salmon-serve [--model models/qwen4-ultra] [--port 8080] [--ctx 131072] [--host 127.0.0.1] [--slots N] [--cache-dir cache] [--stats-file PATH] [--version]
// --model：模型目錄（預設 models/qwen4-ultra），src/core/model.c 依目錄內容分辨兩種：
//   官方：Strata 官方 Qwen4-35B-A3B 的 *Ultra.strata、*MTP.strata、*PLE-Q8_0.gguf（tokenizer 用 tokenizer/tokenizer.json；+ 可選的 *Vision.strata：圖片輸入）；
//   GGUF：qwen4exp 的 GGUF 主檔（例如 OpenUncensored 的 Qwen4-35B-A3B-Uncensored-Q8_0.gguf）+ 可選的 mtp-*.gguf（+ 可選的 mmproj：圖片輸入），
//   tokenizer 用主檔內建的（與官方 tokenizer.json 相同：tools/tokcheck.c 的 --cmp）。chat template 兩者都用 src/core/chat.c。
// --gguf DIR：舊選項，現在等同 --model DIR（以前只設 SALMON_GGUF：影響 tokenizer 來源、權重大小估計與狀態文字，不載權重）。
// --int8、--int8-qk、--int8-hyper、--fast-head、--exact-spec：v1.8.0 的選項，CUDA engine 沒有實作（從來沒有作用）；照舊接受但忽略，並印一行說明。
#include <limits.h>
#include <arpa/inet.h>
#include <ctype.h>
#include <errno.h>
#include <math.h>
#include <pthread.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#include "chat.h"
#include "eng_util.h"
#include "engine.h"
#include "json.h"
#include "plat.h" // 系統記憶體、定時器與 signal 執行緒
#include "think_loop.h"
#include "tok.h"
// ---- diag（遺言 / 記憶體紀錄；src/plat/diag.h）
#include "diag.h"
#include "sysstat.h"

#define SM_MODEL_ID "qwen4-35b-a3b" // 官方模型在 /v1/models 與 /status 的模型名稱
// /v1/models 與 /status 的模型名稱、顯示名稱與 profile：官方 = SM_MODEL_ID / "Qwen4 35B A3B (salmon-engine)" / 後端名稱（cuda、metal）；
// GGUF 模型 = 主檔檔名去掉 .gguf（只留英數與 . _ -）/ "<名稱> (GGUF, salmon-engine)" / gguf（main 載入後設定）
static char MODEL_ID[128] = SM_MODEL_ID, MODEL_NAME[192] = "Qwen4 35B A3B (salmon-engine)";
static const char *PROFILE = "";
static const char dashboard_html[] = { // GET /dashboard（與 /）：即時狀態頁（讀 /status）
#if defined(__has_embed)
#embed "dashboard.html"
#else // gcc 13 沒有 #embed：Makefile 把 dashboard.html 轉成位元組清單（build/dashboard_html.inc）
#include "dashboard_html.inc"
#endif
};

static const char *MODEL_DIR = "models/qwen4-ultra";
static sm_engine *E;
// engine 失敗的原因：logits 出現非有限值（NaN / inf）時 engine 已經把那個對話的狀態丟掉，重送會從頭算
static const char NF_MSG[] = "non-finite logits (NaN/inf); conversation state discarded, retry the request";
static const char *srv_eng_err(int sid, const char *msg) {
    if (sm_engine_par_bad(E, sid)) return NF_MSG;
    const char *be = sm_engine_backend_error(E); // 後端還不能生成時回報原因（M0 的 CUDA engine 是空殼）
    return be ? be : msg;
}
static sm_tok *TK;
static int32_t IM_END, EOT;
static int CTX;

// ---------------------------------------------------------------- HTTP
// 輸出一律先排進連線自己的緩衝（engine 執行緒只做記憶體複製，不碰 socket）；寫 socket 的只有連線執行緒（pump_step）。
// 用戶端不讀（Ctrl-Z、網路卡住）只會卡住它自己的連線：一次寫超過 SNDTIMEO_S 秒、或緩衝超過 OUT_MAX 就當成斷線（dead），
// engine 在下一個 token / prefill 段之間看到 dead 就結束這個請求（GPU 停下、slot 放出來）。
// 連線執行緒閒著時（排隊、prefill、tool call 還在緩衝）每 PING_S 秒送一個 keepalive，並檢查用戶端是否已經斷線
enum { PING_S = 10, SNDTIMEO_S = 30, RCVTIMEO_S = 30, REQ_DEADLINE_S = 300 };
static size_t BODY_MAX = (size_t)256 << 20; // request body 上限（百萬 token 的對話也還有餘裕）；--max-body-mb 可調（內嵌圖片也算在裡面）
#define HDR_MAX ((size_t)1 << 20)
#define OUT_MAX ((size_t)64 << 20)
typedef struct {
    int fd;
    atomic_bool dead;
    pthread_mutex_t mu;
    pthread_cond_t cv;
    sbuf out;          // 還沒寫出去的（mu 保護）
    double last_q;     // 最近一次排進輸出的時間（mu 保護；keepalive 用）
    double last_probe; // 最近一次檢查斷線（只有寫 socket 的執行緒用）
    int sse;           // 串流的回應標頭已送出：1 Anthropic（ping 事件）、2 OpenAI（SSE 註解）
} conn;

static void conn_init(conn *c, int fd) {
    memset(c, 0, sizeof *c);
    c->fd = fd;
    atomic_init(&c->dead, false);
    pthread_mutex_init(&c->mu, NULL);
    pthread_cond_init(&c->cv, NULL);
    c->last_q = sm_now();
}
static void conn_free(conn *c) {
    sb_free(&c->out);
    pthread_cond_destroy(&c->cv);
    pthread_mutex_destroy(&c->mu);
}
static bool conn_dead(conn *c) { return atomic_load_explicit(&c->dead, memory_order_relaxed); }
static void conn_kill(conn *c) { atomic_store(&c->dead, true); }

static bool wr(conn *c, const char *s, size_t n) {
    if (conn_dead(c)) return false;
    pthread_mutex_lock(&c->mu);
    if (c->out.n + n > OUT_MAX) {
        conn_kill(c);
        fprintf(stderr, "[http] 用戶端一直沒讀取輸出（緩衝超過 %zu MiB）：當成斷線\n", OUT_MAX >> 20);
    } else if (n) {
        sb_put(&c->out, s, n);
        c->last_q = sm_now();
        pthread_cond_signal(&c->cv);
    }
    pthread_mutex_unlock(&c->mu);
    return !conn_dead(c);
}
// 直接寫 socket（只有連線執行緒）：SO_SNDTIMEO 內寫不出去就當成斷線
static void send_all(conn *c, const char *s, size_t n) {
    while (n && !conn_dead(c)) {
        const ssize_t k = write(c->fd, s, n);
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) { conn_kill(c); break; }
        s += k;
        n -= (size_t)k;
    }
}
// 用戶端關了連線（FIN 或 RST）？請求已經整個讀完，之後讀得到資料只會是下一個請求（不算斷線）
static void conn_probe(conn *c) {
    char b;
    const ssize_t k = recv(c->fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
    if (k == 0 || (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) conn_kill(c);
}
// 連線執行緒的一步：等輸出（最多 0.5 秒；*stop 變 true 時也會被叫醒）→ 寫出去；閒著時檢查斷線、太久沒輸出就送 keepalive。
// 緩衝裡永遠是完整的 SSE 事件（sse() 一次排一整個），ping 接在後面不會插進事件中間
static void pump_step(conn *c, atomic_bool *stop) {
    pthread_mutex_lock(&c->mu);
    if (!c->out.n && !(stop && atomic_load(stop))) { // 斷線了也照樣等（等 engine 結束這個請求，不要空轉）
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += 500 * 1000000L;
        if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
        pthread_cond_timedwait(&c->cv, &c->mu, &ts);
    }
    sbuf o = c->out;
    c->out = (sbuf){0};
    const double lq = c->last_q;
    pthread_mutex_unlock(&c->mu);
    if (o.n) send_all(c, o.p, o.n);
    sb_free(&o);
    if (conn_dead(c)) return;
    const double now = sm_now();
    if (now - c->last_probe >= 0.5) { c->last_probe = now; conn_probe(c); }
    if (c->sse && now - lq >= PING_S) {
        const char *pg = c->sse == 1 ? "event: ping\ndata: {\"type\": \"ping\"}\n\n" : ": ping\n\n";
        wr(c, pg, strlen(pg));
    }
}
// 把剩下的輸出全部寫出去（回應結束、關連線之前）
static void pump_drain(conn *c) {
    for (;;) {
        pthread_mutex_lock(&c->mu);
        sbuf o = c->out;
        c->out = (sbuf){0};
        pthread_mutex_unlock(&c->mu);
        const bool any = o.n > 0;
        if (any) send_all(c, o.p, o.n);
        sb_free(&o);
        if (!any) break;
    }
}

static const char *http_reason(int code) {
    switch (code) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 408: return "Request Timeout";
    case 411: return "Length Required";
    case 413: return "Content Too Large";
    case 415: return "Unsupported Media Type";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    case 529: return "Overloaded";
    default: return code < 500 ? "Bad Request" : "Internal Server Error";
    }
}
// Anthropic 的錯誤類型（Claude Code 對 529 / 500 會重試）
static const char *err_type(int code) {
    switch (code) {
    case 404: return "not_found_error";
    case 413: return "request_too_large";
    case 408: return "timeout_error";
    case 500: return "api_error";
    case 503:
    case 529: return "overloaded_error";
    default: return "invalid_request_error";
    }
}

// extra：另外的標頭行（每行以 \r\n 結尾，例如 "retry-after: 5\r\n"），NULL = 沒有
static void respond_x(conn *c, int code, const char *ctype, const char *extra, const char *body, size_t n) {
    char h[512];
    const int hn = snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%sConnection: close\r\n\r\n", code,
                            http_reason(code), ctype, n, extra ? extra : "");
    wr(c, h, (size_t)hn);
    wr(c, body, n);
}
static void respond(conn *c, int code, const char *ctype, const char *body, size_t n) { respond_x(c, code, ctype, NULL, body, n); }

static void respond_err_x(conn *c, int code, const char *extra, const char *msg) {
    sbuf b = {0};
    sb_printf(&b, "{\"type\":\"error\",\"error\":{\"type\":\"%s\",\"message\":", err_type(code));
    sb_json_str(&b, msg, strlen(msg), false);
    sb_puts(&b, "}}");
    respond_x(c, code, "application/json", extra, b.p, b.n);
    sb_free(&b);
}
static void respond_err(conn *c, int code, const char *msg) { respond_err_x(c, code, NULL, msg); }

// 標頭行 l（到 \r 為止）的值裡有沒有 word（不分大小寫）
static bool hdr_has(const char *l, const char *word) {
    const char *e = strchr(l, '\r');
    const size_t n = e ? (size_t)(e - l) : strlen(l), m = strlen(word);
    for (size_t i = 0; i + m <= n; i++)
        if (!strncasecmp(l + i, word, m)) return true;
    return false;
}

// 讀一個請求：回傳 body（呼叫端 free），method / path 寫進參數。失敗回傳 NULL：*status = 要回的錯誤（emsg 為訊息），0 = 連線斷了
// 每次 read 最多等 RCVTIMEO_S 秒（SO_RCVTIMEO），整個請求最多 REQ_DEADLINE_S 秒；標頭最多 HDR_MAX、body 最多 BODY_MAX（超過回 413）
static char *read_req(conn *c, char *method, char *path, size_t *blen, int *status, char *emsg, size_t emlen) {
    const double t0 = sm_now();
    *status = 0;
    size_t cap = 65536, n = 0;
    char *buf = malloc(cap + 1), *he = NULL, *body = NULL;
    if (!buf) { *status = 500; snprintf(emsg, emlen, "out of memory"); return NULL; }
    while (!he) {
        if (n == cap) {
            if (cap >= HDR_MAX) { *status = 431; snprintf(emsg, emlen, "request headers too large"); goto fail; }
            char *nb = realloc(buf, cap * 2 + 1);
            if (!nb) { *status = 500; snprintf(emsg, emlen, "out of memory"); goto fail; }
            buf = nb;
            cap *= 2;
        }
        if (sm_now() - t0 > REQ_DEADLINE_S) { *status = 408; snprintf(emsg, emlen, "request timeout"); goto fail; }
        const ssize_t k = read(c->fd, buf + n, cap - n);
        if (k < 0 && errno == EINTR) continue;
        if (k < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) && n) { *status = 408; snprintf(emsg, emlen, "request timeout"); goto fail; }
        if (k <= 0) goto fail; // 什麼都沒送就關了（或閒置太久）：不回應
        const size_t from = n > 3 ? n - 3 : 0;
        n += (size_t)k;
        buf[n] = 0;
        he = memmem(buf + from, n - from, "\r\n\r\n", 4);
    }
    const size_t hl = (size_t)(he + 4 - buf);
    he[2] = 0; // 標頭（每行都以 \r\n 結尾）變成一個字串
    if (sscanf(buf, "%15s %1023s", method, path) != 2) { *status = 400; snprintf(emsg, emlen, "malformed request line"); goto fail; }
    size_t clen = 0;
    bool chunked = false, expect = false;
    for (char *l = strstr(buf, "\r\n"); l && l[2]; l = strstr(l, "\r\n")) {
        l += 2;
        if (!strncasecmp(l, "Content-Length:", 15)) {
            char *e;
            const unsigned long long v = strtoull(l + 15, &e, 10);
            while (*e == ' ' || *e == '\t') e++;
            if (e == l + 15 || *e != '\r') { *status = 400; snprintf(emsg, emlen, "invalid Content-Length"); goto fail; }
            if (v > BODY_MAX) {
                *status = 413;
                snprintf(emsg, emlen, "request body too large: %llu bytes > %zu maximum (--max-body-mb)", v, BODY_MAX);
                goto fail;
            }
            clen = (size_t)v;
        } else if (!strncasecmp(l, "Transfer-Encoding:", 18) && hdr_has(l + 18, "chunked")) chunked = true;
        else if (!strncasecmp(l, "Expect:", 7) && hdr_has(l + 7, "100-continue")) expect = true;
    }
    if (chunked) { *status = 411; snprintf(emsg, emlen, "chunked request bodies are not supported: send Content-Length"); goto fail; }
    body = malloc(clen + 1);
    if (!body) { *status = 500; snprintf(emsg, emlen, "out of memory"); goto fail; }
    size_t got = n - hl > clen ? clen : n - hl;
    memcpy(body, buf + hl, got);
    free(buf);
    buf = NULL;
    if (expect && got < clen) send_all(c, "HTTP/1.1 100 Continue\r\n\r\n", 25);
    while (got < clen) {
        if (sm_now() - t0 > REQ_DEADLINE_S) { *status = 408; snprintf(emsg, emlen, "request timeout"); goto fail; }
        const ssize_t k = read(c->fd, body + got, clen - got);
        if (k < 0 && errno == EINTR) continue;
        if (k < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) { *status = 408; snprintf(emsg, emlen, "request timeout"); goto fail; }
        if (k <= 0) goto fail;
        got += (size_t)k;
    }
    body[clen] = 0;
    *blen = clen;
    return body;
fail:
    free(buf);
    free(body);
    return NULL;
}

// ---------------------------------------------------------------- 生成的共用部分
typedef struct {
    conn *c;
    bool stream, openai;
    const char *model;
    char id[48];
    chat_parser parser;
    char u8[8]; // 不完整的 UTF-8 尾巴
    int u8n;
    // Anthropic 串流：目前開著的區塊
    int block;      // 已開的區塊數
    int open_type;  // 0 無、1 thinking、2 text
    // 非串流：累積
    sbuf think, text, calls; // calls：Anthropic tool_use 區塊（逗號分隔）或 OpenAI tool_calls
    int ncalls;
    int out_tokens;
    const char *stops[4]; // 停止字串（只比對回答的文字，不含思考與 tool call）
    int nstops;
    size_t maxstop;       // 最長的停止字串
    sbuf hold;            // 還沒送出的文字尾巴（最長停止字串 − 1 個位元組：跨事件的停止字串也不會先送出一半）
    const char *hit;      // 命中的停止字串
    // 思考上限（Strata 的 answer_room）：思考到 think_cap 個 token 就收尾，留空間給回答
    int think_cap, think_n;
    int think_tok;        // 思考的 token 數（含思考裡的 tool call；log 用，不受 think_cap 影響）
    int wrap;             // 要插入的收尾：1 = 到上限（WRAP_IDS）、2 = 還在思考就停了（CLOSE_IDS）、3 = 思考在迴圈裡（WRAP_IDS）
    bool wrapped, closed; // 各只做一次
    bool loop_on;         // 偵測思考的迴圈（think_loop.h；沒有 think_cap 的請求也要）
    sm_loop loop;
} gen_ctx;

static void sse(gen_ctx *g, const char *event, sbuf *data) {
    sbuf b = {0};
    if (event) { sb_puts(&b, "event: "); sb_puts(&b, event); sb_puts(&b, "\n"); }
    sb_puts(&b, "data: ");
    sb_put(&b, data->p, data->n);
    sb_puts(&b, "\n\n");
    wr(g->c, b.p, b.n);
    sb_free(&b);
}

static void anth_close_block(gen_ctx *g) {
    if (!g->open_type) return;
    sbuf d = {0};
    if (g->open_type == 1) { // thinking 區塊需要 signature
        sb_printf(&d, "{\"type\":\"content_block_delta\",\"index\":%d,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"salmon-engine\"}}", g->block - 1);
        sse(g, "content_block_delta", &d);
        d.n = 0;
    }
    sb_printf(&d, "{\"type\":\"content_block_stop\",\"index\":%d}", g->block - 1);
    sse(g, "content_block_stop", &d);
    sb_free(&d);
    g->open_type = 0;
}

static void emit_event(gen_ctx *g, chat_ev_type t, const char *s, size_t n, const chat_call *call) {
    if (!g->stream) {
        if (t == CEV_THINK) sb_put(&g->think, s, n);
        else if (t == CEV_TEXT) sb_put(&g->text, s, n);
        else {
            if (g->ncalls++) sb_puts(&g->calls, ",");
            sbuf a = {0};
            js_dump(&a, call->args, false);
            if (g->openai) {
                sb_puts(&g->calls, "{\"id\":");
                sb_json_str(&g->calls, call->id, strlen(call->id), false);
                sb_puts(&g->calls, ",\"type\":\"function\",\"function\":{\"name\":");
                sb_json_str(&g->calls, call->name, strlen(call->name), false);
                sb_puts(&g->calls, ",\"arguments\":");
                sb_json_str(&g->calls, a.p, a.n, false);
                sb_puts(&g->calls, "}}");
            } else {
                sb_puts(&g->calls, "{\"type\":\"tool_use\",\"id\":");
                sb_json_str(&g->calls, call->id, strlen(call->id), false);
                sb_puts(&g->calls, ",\"name\":");
                sb_json_str(&g->calls, call->name, strlen(call->name), false);
                sb_puts(&g->calls, ",\"input\":");
                sb_put(&g->calls, a.p, a.n);
                sb_puts(&g->calls, "}");
            }
            sb_free(&a);
        }
        return;
    }
    sbuf d = {0};
    if (g->openai) {
        sb_printf(&d, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", g->id, (long)time(NULL));
        sb_json_str(&d, g->model, strlen(g->model), false);
        sb_puts(&d, ",\"choices\":[{\"index\":0,\"delta\":{");
        if (t == CEV_THINK) { sb_puts(&d, "\"reasoning_content\":"); sb_json_str(&d, s, n, false); }
        else if (t == CEV_TEXT) { sb_puts(&d, "\"content\":"); sb_json_str(&d, s, n, false); }
        else {
            sbuf a = {0};
            js_dump(&a, call->args, false);
            sb_printf(&d, "\"tool_calls\":[{\"index\":%d,\"id\":", g->ncalls++);
            sb_json_str(&d, call->id, strlen(call->id), false);
            sb_puts(&d, ",\"type\":\"function\",\"function\":{\"name\":");
            sb_json_str(&d, call->name, strlen(call->name), false);
            sb_puts(&d, ",\"arguments\":");
            sb_json_str(&d, a.p, a.n, false);
            sb_puts(&d, "}}]");
            sb_free(&a);
        }
        sb_puts(&d, "},\"finish_reason\":null}]}");
        sse(g, NULL, &d);
        sb_free(&d);
        return;
    }
    // Anthropic：依類型開關區塊
    const int want = t == CEV_THINK ? 1 : t == CEV_TEXT ? 2 : 3;
    if (g->open_type != want || want == 3) {
        anth_close_block(g);
        if (want == 1) sb_printf(&d, "{\"type\":\"content_block_start\",\"index\":%d,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}", g->block);
        else if (want == 2) sb_printf(&d, "{\"type\":\"content_block_start\",\"index\":%d,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}", g->block);
        else {
            sb_printf(&d, "{\"type\":\"content_block_start\",\"index\":%d,\"content_block\":{\"type\":\"tool_use\",\"id\":", g->block);
            sb_json_str(&d, call->id, strlen(call->id), false);
            sb_puts(&d, ",\"name\":");
            sb_json_str(&d, call->name, strlen(call->name), false);
            sb_puts(&d, ",\"input\":{}}}");
        }
        sse(g, "content_block_start", &d);
        d.n = 0;
        g->block++;
        g->open_type = want;
        g->ncalls += want == 3;
    }
    if (want == 3) {
        sbuf a = {0};
        js_dump(&a, call->args, false);
        sb_printf(&d, "{\"type\":\"content_block_delta\",\"index\":%d,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":", g->block - 1);
        sb_json_str(&d, a.p, a.n, false);
        sb_puts(&d, "}}");
        sb_free(&a);
        sse(g, "content_block_delta", &d);
        d.n = 0;
        sb_printf(&d, "{\"type\":\"content_block_stop\",\"index\":%d}", g->block - 1);
        sse(g, "content_block_stop", &d);
        g->open_type = 0;
    } else {
        sb_printf(&d, "{\"type\":\"content_block_delta\",\"index\":%d,\"delta\":{\"type\":\"%s\",\"%s\":", g->block - 1,
                  want == 1 ? "thinking_delta" : "text_delta", want == 1 ? "thinking" : "text");
        sb_json_str(&d, s, n, false);
        sb_puts(&d, "}}");
        sse(g, "content_block_delta", &d);
    }
    sb_free(&d);
}

// 停止字串：只在回答的文字（CEV_TEXT）裡比對。文字留最長停止字串 − 1 個位元組不送（不切開 UTF-8 字元），
// 命中時只送出它之前的部分；之後的事件（含 chat_parser_end 吐出來的）都不送
static void stop_flush(gen_ctx *g) {
    if (g->hold.n && !g->hit) emit_event(g, CEV_TEXT, g->hold.p, g->hold.n, NULL);
    g->hold.n = 0;
}
static void stop_text(gen_ctx *g, const char *s, size_t n) {
    sb_put(&g->hold, s, n);
    const char *best = NULL;
    int bi = -1;
    for (int i = 0; i < g->nstops; i++) {
        const char *h = memmem(g->hold.p, g->hold.n, g->stops[i], strlen(g->stops[i]));
        if (h && (!best || h < best)) { best = h; bi = i; }
    }
    if (best) {
        const size_t upto = (size_t)(best - g->hold.p);
        if (upto) emit_event(g, CEV_TEXT, g->hold.p, upto, NULL);
        g->hit = g->stops[bi];
        g->hold.n = 0;
        return;
    }
    if (g->hold.n < g->maxstop) return;
    size_t cut = g->hold.n - (g->maxstop - 1);
    while (cut > 0 && cut < g->hold.n && ((unsigned char)g->hold.p[cut] & 0xC0) == 0x80) cut--;
    if (!cut) return;
    emit_event(g, CEV_TEXT, g->hold.p, cut, NULL);
    memmove(g->hold.p, g->hold.p + cut, g->hold.n - cut);
    g->hold.n -= cut;
}
static void on_event(void *ctx, chat_ev_type t, const char *s, size_t n, const chat_call *call) {
    gen_ctx *g = ctx;
    if (g->hit) return;
    if (g->nstops) {
        if (t == CEV_TEXT) { stop_text(g, s, n); return; }
        stop_flush(g);
    }
    emit_event(g, t, s, n, call);
}

// 解析器在 <think> 的一般文字裡、可以插入收尾（chat.h：chat_parser.state 0 = 思考；3 = 思考裡的 tool call 不算：
// 收尾會插進 call 中間；pend 留著完整的 </think> 時已經算結束）
static bool parser_thinking(const chat_parser *p) {
    return p->state == 0 && !(p->pend.n && memmem(p->pend.p, p->pend.n, "</think>", 8));
}

// 每個 token：解碼成 bytes，湊滿完整的 UTF-8 字元才送進解析器。回傳 false = 停（用戶端斷線、命中停止字串）
static bool on_token(void *ctx, int32_t t) {
    gen_ctx *g = ctx;
    g->out_tokens++;
    if (g->parser.state == 0 || g->parser.state == 3) g->think_tok++;
    if (g->think_cap && !g->wrapped) { // 思考 token 數（含思考裡的 tool call）；到上限且在可以插入的地方才收尾
        if (g->parser.state == 0 || g->parser.state == 3) g->think_n++;
        if (g->think_n >= g->think_cap && parser_thinking(&g->parser)) { g->wrap = 1; g->wrapped = true; }
    }
    // 迴圈：只算純思考的 token（不含思考裡的 tool call），收尾同上
    if (g->loop_on && !g->wrapped && g->parser.state == 0 && sm_loop_push(&g->loop, t, SM_LOOP_LIVE) && parser_thinking(&g->parser)) {
        g->wrap = 3;
        g->wrapped = true;
    }
    char buf[300];
    memcpy(buf, g->u8, (size_t)g->u8n);
    int n = g->u8n + sm_tok_decode1(TK, t, buf + g->u8n);
    // 尾巴的不完整字元留到下次
    int cut = n, k = n - 1;
    while (k >= 0 && k >= n - 4 && ((unsigned char)buf[k] & 0xC0) == 0x80) k--;
    if (k >= 0 && k >= n - 4) {
        const unsigned char c = (unsigned char)buf[k];
        const int need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
        if (n - k < need) cut = k;
    }
    g->u8n = n - cut;
    memcpy(g->u8, buf + cut, (size_t)g->u8n);
    if (cut && getenv("SALMON_LOG_RAW")) fwrite(buf, 1, (size_t)cut, stderr);
    if (cut) chat_parser_feed(&g->parser, buf, (size_t)cut, on_event, g);
    return !g->hit && !conn_dead(g->c);
}

static void gen_id(char *id, const char *prefix) {
    snprintf(id, 48, "%s%08x%08x", prefix, (unsigned)arc4random(), (unsigned)arc4random());
}

// 一個生成請求：解析（chat_begin）→ 生成（單一請求：sm_engine_generate_ex；--parallel：engine 執行緒）→ 收尾（chat_end）
typedef struct job {
    conn *c;
    bool openai;
    js *b;
    chat_req r;
    sbuf prompt;
    int32_t *ids; // prompt，生成的 token 接在後面（容量 np + max_tokens + 2）
    int np;
    gen_ctx g;
    sm_gen gp;
    int32_t stops[2];
    int persist[4]; // PERSIST_MAX
    int fin;
    int ecode;        // fin = SM_FIN_ERROR 時：529（暫時沒辦法，重試）或 500（engine 失敗）
    const char *emsg; // 同上：錯誤訊息
    sm_gen_stats st;
    // --parallel：engine 執行緒的狀態
    int sid, got, base;
    bool preempt, cbstop, inb; // inb：在一起 decode 裡（last 還沒餵）
    bool pfing; // 分段 prefill 中（別人在跑時，長 prompt 一次只算一段）
    int pfd;    // 分段 prefill 算到哪
    bool cbs;   // 連續批次：prompt 的 prefill 已經開始（sm_engine_par_pf_begin），之後每輪由 sm_engine_par_pfstep 算一段
    bool pfy;   // 單獨跑時 prompt 只 prefill 一部分就讓出了（之後分段接著算）
    bool hasd;  // 一起推測解碼：engine 裡有從 last 猜好的一塊
    int mtk;    // 並發 MTP 一輪送出中：送到這輪的第 mtk 個（在這裡停下時 engine 的狀態先退回，sm_engine_par_mtp_keep）
    volatile bool yflag;
    double srate; // 這個對話推測解碼的實測速度（tok/s）
    int32_t last;
    int32_t *gen;
    unsigned long long rng;
    double t0, tg0;
    int id;    // 流水號（/status）
    double tc; // 收到請求的時間（/status 的 age_s）
    double pfc_ms; // prefill 實際計算的時間（ms；不含排隊、分段之間等別人）
    int glim;      // 記憶體（mem_plan）：prompt + 生成的長度到這裡之前的 KV 都預留好了；單獨跑到這裡先讓出，預留之後再接著算（0 = 不限）
    bool held;     // 記憶體（mem_plan）：再長下去別人可能會配不到，這一輪先不生成
    int est_new;   // 進場時估的要新算的 prompt token 數（admission control、/status 的排隊估計）
    // 合併同時在 prefill、前綴相同的 prompt（coal_plan）：lead = 等著的領頭請求 id（0 = 沒有），lead_at = 交接點（共用前綴，64 的倍數）；
    // coal_copy = 領頭的已經算到交接點、下一段從它的 slot 複製；coal_done = 跟過一次了（不再跟，免得來回）；
    // coal_pts = 自己當領頭時要停下來記快照的交接點；pfx = 單獨跑讓出時 prompt 算到哪（排領頭順序用）；
    // cl_* = 與其他請求的共用前綴長度（逐 token 比對一次就記住，prompt 在 prefill 中不會變）
    int lead, lead_at, pfx;
    bool coal_copy, coal_done;
    int have;     // 開始 prefill 時能直接還原到哪（自己的快照、別的 slot、SSD；coal_have 第一次用到時問 engine）
    bool have_ok; // have 問過了
    int coal_pts[SM_PAR_SNAPAT_MAX], ncoal_pts;
    int ncl, cl_id[SM_PAR_MAX], cl_n[SM_PAR_MAX];
    bool out_moved; // 生成的 token 數已經在 par_done 從 /status 的 active 移到 output_tokens（chat_end 不再加）
    double t1st;       // 單獨跑（推測解碼一段跑完 prompt 與生成）時第一個 token 的時間：/status 在這段還沒回來前就能顯示 TTFT 與 decode 速度
    int brounds, bacc; // 一起推測解碼 / 並發 MTP 的輪數與接受的猜測數（/status、dashboard；單獨推測解碼的在 st.rounds / st.accepted）
    atomic_bool done; // engine 做完了（在 c->mu 裡設，之後 engine 不再碰這個 job）
    // 圖片（chat_begin 前處理好；engine 執行緒 submit → poll → get，prompt 每次送進引擎前 set_images，結束時 release）
    int nvi;
    sm_vis_img **vpre; // 前處理好、還沒交給引擎的（submit 之後 NULL）
    int *vh;           // engine 的 handle（−1 = 還沒 submit）
    sm_img *vtab;      // set_images 的表（依 r0 遞增；emb 在 get 之後填）
    int *vord;         // vtab[k] 是第 vord[k] 張圖（請求裡的順序）
    bool vready;       // 每張圖都 get 好了
    int vtok;          // 圖片佔的 token 數（每張 N + 2）
    double vprep_ms, tv0; // 前處理（解碼、resize）的時間；開始等編碼的時間
    char vmsg[320];    // engine 執行緒的圖片錯誤訊息（emsg 指向這裡）
    struct job *next;
} job;

// 思考收尾的 token（main 裡 tokenize 好）：到上限時同 Strata 的 REASONING_WRAP_UP，還在思考就停了時同 REASONING_CLOSE
// Qwen4 的 </think> 前後沒有換行（思考</think>回答）
static const char *WRAP_TEXT = "\n\nI have thought about this long enough; time to give my answer.</think>";
static const char *CLOSE_TEXT = "</think>";
static int32_t WRAP_IDS[64], CLOSE_IDS[16];
static int NWRAP, NCLOSE;

// 除錯（SALMON_LOG_PROMPT=目錄）：每個請求的完整 prompt 存成檔案。存的是人讀的版本（chat_unmark 拿掉 SM_TOK_PLAIN 標記）；
// encode 一定用帶標記的原版
static void log_prompt(const sbuf *prompt) {
    const char *dir = getenv("SALMON_LOG_PROMPT");
    if (!dir) return;
    static atomic_int seq;
    char pth[1024];
    snprintf(pth, sizeof pth, "%s/req%03d.txt", dir, atomic_fetch_add(&seq, 1));
    sbuf u = {0};
    sb_put(&u, prompt->p ? prompt->p : "", prompt->n);
    chat_unmark(&u);
    FILE *f = fopen(pth, "wb");
    if (f) { fwrite(u.p, 1, u.n, f); fclose(f); }
    sb_free(&u);
}

// ---- 持久化點（prompt 處理到這些位置時把狀態寫到 SSD，之後前綴相同的請求從那裡接續）
// Claude Code 的 prompt（chat_render，Qwen4）：第一個 system 回合（思考強度＋<tools>…</tools>＋工具說明）<|im_end|> →
// system prompt 自己一個 system 回合 <|im_end|> → 第一個 user 訊息
// （開頭是 system-reminder 區塊：CLAUDE.md、memory、skills…，接著才是任務）。實際抓到的請求（ccapture cap-c_agent）：
//   主對話與 subagent 的工具清單不同（subagent 少了 ScheduleWakeup、Workflow 等，順序相同），system prompt 也不同，
//   所以兩者共用的只有「第一個不同的工具之前」那段工具定義（約 4.5K token）；之後的 system-reminder 雖然內容一樣，
//   但前面已經不同，KV 不能共用（causal）。
//   同一種 subagent 的多個實例（平行派出）：工具、system、system-reminder 都相同，只差任務文字 → system-reminder 結尾是共用前綴的終點。
// 所以存四個點：(1) 與最近看過的其他工具清單共用到哪（到第一個不同的工具之前；主對話 ↔ subagent）、(2) </tools>、
// (3) system 結尾（開頭連續的 system 回合最後一個 <|im_end|> 之後，呼叫端用 token 找，見 lead_sys_turns）、
// (4) 第一個 user 訊息開頭最後一個 </system-reminder> 之後
enum { PERSIST_MAX = 4, TOOLSET_MAX = 8 };
// prompt 開頭連續的 system 回合數：chat_render 的第一個 system 回合（思考強度＋工具），加上請求開頭連續的 system 訊息
// （Anthropic 的 system、OpenAI 開頭的 system / developer；Qwen4 每個各自一個回合）。system 結尾 = 第這麼多個 <|im_end|> 之後
static int lead_sys_turns(const chat_req *r) {
    int k = 0;
    while (k < r->n && r->m[k].role == CHAT_SYSTEM) k++;
    return 1 + k;
}
static pthread_mutex_t ts_mu = PTHREAD_MUTEX_INITIALIZER;
static struct { char *p; size_t n; unsigned long long used; } toolsets[TOOLSET_MAX]; // 最近看過的工具清單（<tools> 到 </tools> 之間）
static unsigned long long ts_clock;
// 這份工具清單 t（n 個位元組，每個工具是 "\n{…}"）與最近看過的其他清單共用到哪：回傳最長的共用前綴裡最後一個完整工具之後的位置
// （"\n{" 的 "\n"；0 = 沒有可用的：完全相同、或第一個工具就不同），並記下這份清單
static size_t toolset_diverge(const char *t, size_t n) {
    size_t best = 0;
    if (!n) return 0;
    pthread_mutex_lock(&ts_mu);
    int self = -1, lru = -1; // lru：空的位置優先，否則最久沒用的
    for (int i = 0; i < TOOLSET_MAX; i++) {
        if (!toolsets[i].p) { if (lru < 0 || toolsets[lru].p) lru = i; continue; }
        if (lru < 0 || (toolsets[lru].p && toolsets[i].used < toolsets[lru].used)) lru = i;
        if (toolsets[i].n == n && !memcmp(toolsets[i].p, t, n)) { self = i; continue; }
        const size_t m = toolsets[i].n < n ? toolsets[i].n : n;
        size_t l = 0;
        while (l < m && toolsets[i].p[l] == t[l]) l++;
        // l = 第一個不同的位元組；共用的工具到 l 之前最後一個工具開頭（"\n{"）為止。l == n：t 整份是對方的前綴（對方多了工具）→ 已經有 </tools> 那個點
        if (l >= n) continue;
        size_t b = l;
        while (b > 0 && !(t[b] == '\n' && b + 1 < n && t[b + 1] == '{')) b--;
        if (b > best) best = b;
    }
    if (self >= 0) toolsets[self].used = ++ts_clock;
    else {
        char *cp = malloc(n);
        if (cp) {
            memcpy(cp, t, n);
            free(toolsets[lru].p);
            toolsets[lru].p = cp;
            toolsets[lru].n = n;
            toolsets[lru].used = ++ts_clock;
        }
    }
    pthread_mutex_unlock(&ts_mu);
    return best;
}
// 第一個 user 訊息開頭連續的 <system-reminder> 區塊結束在哪（最後一個 </system-reminder> 之後的位置；0 = 沒有）
static size_t reminder_end(const char *u, size_t n) {
    static const char US[] = "<|im_start|>user\n", RO[] = "<system-reminder>", RC[] = "</system-reminder>", IE[] = "<|im_end|>";
    const char *s = memmem(u, n, US, sizeof US - 1);
    if (!s) return 0;
    const char *p = s + sizeof US - 1, *end = u + n, *me = memmem(p, (size_t)(end - p), IE, sizeof IE - 1);
    if (!me) me = end;
    size_t last = 0;
    for (;;) {
        while (p < me && (*p == '\n' || *p == ' ' || *p == '\r' || *p == '\t')) p++;
        if ((size_t)(me - p) < sizeof RO - 1 || memcmp(p, RO, sizeof RO - 1)) break;
        const char *c = memmem(p, (size_t)(me - p), RC, sizeof RC - 1);
        if (!c) break;
        p = c + sizeof RC - 1;
        last = (size_t)(p - u);
    }
    return last;
}
// 持久化點的位元組位置（拿掉標記的 prompt 文字 u），由小到大、不重複；回傳個數（≤ PERSIST_MAX − 1，system 結尾另外用 token 找）
static int persist_offsets(const char *u, size_t n, size_t *offs) {
    int k = 0;
    const char *ts = memmem(u, n, "<tools>", 7), *te = memmem(u, n, "</tools>", 8);
    if (ts && te && te > ts) {
        const size_t d = toolset_diverge(ts + 7, (size_t)(te - ts - 7));
        if (d) offs[k++] = (size_t)(ts + 7 - u) + d;
    }
    if (te) offs[k++] = (size_t)(te - u);
    const size_t r = reminder_end(u, n);
    if (r && (!k || r > offs[k - 1])) offs[k++] = r;
    return k;
}

// ---- 圖片（vision）
static bool VIS_OK;                   // 模型目錄有 vision 權重（main 啟動時查一次；HTTP 執行緒只讀）
static int VIS_ERR = SM_VIS_E_NOVIS;  // VIS_OK 是 false 時的原因：模型沒有 vision 權重，或後端未支援（同上，之後只讀）
// 每張圖的 token 上限預設 4096（HF 是 16384）：encoder 是整張圖的全 attention，4096 → 1.74 s、16384 → 21.7 s，編碼期間別人的 decode 約慢一半
// （INTERFACES 4.5 / 4.6 的 Spark 實測）；4096 涵蓋 2048×2048 以內的圖不縮小
enum { IMG_MAX_TOKENS_DEF = 4096 };
static int IMG_MAX_TOKENS = IMG_MAX_TOKENS_DEF; // --image-max-tokens：每張圖的 token 上限（64…16384；超過照 HF smart_resize 縮小）
static long long IMG_MAX_PIXELS = 89478485;     // --image-max-pixels：原圖像素上限（解壓炸彈防護；PIL 的 MAX_IMAGE_PIXELS）
static long long st_vis_enc, st_vis_hit;        // /status：GPU 實際編碼的張數、embedding 快取命中的張數（engine 執行緒在每個請求的圖好了時更新）
static size_t IMG_MAX_BYTES = (size_t)20 << 20; // --image-max-mb：單張圖解碼後的位元組上限
static long long st_img, st_img_tok;   // /status：收到的圖片數、圖片 token 數
static int vis_http(int e) { return e == SM_VIS_E_FORMAT || e == SM_VIS_E_16BIT ? 415 : e == SM_VIS_E_NOMEM || e == SM_VIS_E_GPU ? 503 : 400; }
static void vis_errmsg(char *m, size_t mn, int k, const chat_img *ci, int e) {
    if (ci && ci->mime && ci->mn && e == SM_VIS_E_FORMAT)
        snprintf(m, mn, "image %d (declared %.*s): %s", k + 1, (int)(ci->mn > 64 ? 64 : ci->mn), ci->mime, sm_vis_strerror(e));
    else snprintf(m, mn, "image %d: %s", k + 1, sm_vis_strerror(e));
}

// base64（RFC 4648 標準字母，= 補齊；中間可以有空白與換行，其他字元、錯的補齊都拒絕）→ 位元組。
// 成功回 0（*out malloc）；失敗回 HTTP 狀態碼（400 / 413 / 500），m 為訊息
static int b64_decode(const char *s, size_t n, int k, uint8_t **out, size_t *on, char *m, size_t mn) {
    static int8_t tab[256];
    static bool init;
    if (!init) {
        memset(tab, -1, sizeof tab);
        const char *a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        for (int i = 0; i < 64; i++) tab[(uint8_t)a[i]] = (int8_t)i;
        init = true; // 只寫同樣的值：多個執行緒同時初始化也一樣
    }
    size_t nc = 0, pad = 0;
    for (size_t i = 0; i < n; i++) {
        const uint8_t c = (uint8_t)s[i];
        if (c == ' ' || c == '\n' || c == '\r' || c == '\t') continue;
        if (c == '=') { pad++; continue; }
        if (tab[c] < 0 || pad) {
            snprintf(m, mn, "image %d: invalid base64 data (unexpected %s at offset %zu)", k + 1, pad ? "data after '=' padding" : "character", i);
            return 400;
        }
        nc++;
    }
    if (!nc) { snprintf(m, mn, "image %d: empty image data", k + 1); return 400; }
    if ((nc + pad) % 4 || pad > 2 || (pad && (nc + pad) % 4)) { snprintf(m, mn, "image %d: invalid base64 data (length is not a multiple of 4 with '=' padding)", k + 1); return 400; }
    const size_t len = nc / 4 * 3 + (nc % 4 ? nc % 4 - 1 : 0);
    if (nc % 4 == 1) { snprintf(m, mn, "image %d: invalid base64 data (truncated)", k + 1); return 400; }
    if (len > IMG_MAX_BYTES) {
        snprintf(m, mn, "image %d is too large: %zu bytes > %zu maximum (--image-max-mb)", k + 1, len, IMG_MAX_BYTES);
        return 413;
    }
    uint8_t *o = malloc(len ? len : 1);
    if (!o) { snprintf(m, mn, "out of memory"); return 500; }
    uint32_t acc = 0;
    int bits = 0;
    size_t w = 0;
    for (size_t i = 0; i < n; i++) {
        const int8_t v = tab[(uint8_t)s[i]];
        if (v < 0) continue;
        acc = acc << 6 | (uint32_t)v;
        bits += 6;
        if (bits >= 8) { bits -= 8; o[w++] = (uint8_t)(acc >> bits); }
    }
    if (acc & ((1u << bits) - 1)) { free(o); snprintf(m, mn, "image %d: invalid base64 data (non-zero padding bits)", k + 1); return 400; }
    *out = o;
    *on = w;
    return 0;
}

// 請求裡的圖片 → token 數（probe）。bytes[k] / n[k] = 解碼後的位元組（呼叫端 free），gh / gw = merge 之後的格數。
// 回傳 0 或 HTTP 狀態碼（m 為訊息）
static int vis_probe_all(const chat_req *r, uint8_t **bytes, size_t *nb, int *gh, int *gw, char *m, size_t mn) {
    if (!VIS_OK) { snprintf(m, mn, "%s", sm_vis_strerror(VIS_ERR)); return 400; }
    if (r->nimg > SM_IMG_MAX) { snprintf(m, mn, "too many images: %d > %d maximum", r->nimg, SM_IMG_MAX); return 400; }
    for (int k = 0; k < r->nimg; k++) {
        const int c = b64_decode(r->img[k].b64, r->img[k].n, k, &bytes[k], &nb[k], m, mn);
        if (c) return c;
        const int e = sm_vis_probe(bytes[k], nb[k], IMG_MAX_TOKENS, &gh[k], &gw[k]);
        if (e < 0) { vis_errmsg(m, mn, k, &r->img[k], e); return vis_http(e); }
    }
    return 0;
}

// prompt（帶圖片標記）→ token id：每張圖 <|vision_start|> + N 個 −1 + <|vision_end|>（vid 由呼叫端從 r0 填）。ids NULL = 只計數。
// 回傳 token 數，−1 = 標記不合
static int vis_encode_prompt(const sbuf *prompt, int nimg, const int *gh, const int *gw, int *r0, int32_t *ids, int cap) {
    sm_tok_img *ti = malloc(sizeof(sm_tok_img) * (size_t)nimg);
    if (!ti) return -1;
    for (int k = 0; k < nimg; k++) ti[k] = (sm_tok_img){.vid = -1, .n = gh[k] * gw[k]};
    const int n = sm_tok_encode_img(TK, prompt->p ? prompt->p : "", prompt->n, ti, nimg, ids, cap);
    for (int k = 0; r0 && k < nimg; k++) r0[k] = ti[k].r0;
    free(ti);
    return n;
}

static void vis_free(job *j) { // 還沒交給引擎的前處理結果（handle 由 engine 執行緒 release）
    for (int k = 0; k < j->nvi; k++)
        if (j->vpre && j->vpre[k]) sm_vis_img_free(j->vpre[k]);
    free(j->vpre);
    free(j->vh);
    free(j->vtab);
    free(j->vord);
    j->vpre = NULL;
    j->vh = NULL;
    j->vtab = NULL;
    j->vord = NULL;
    j->nvi = 0;
}
// engine 執行緒：交出、推進編碼。回傳 1 = 都好了（vtab 的 emb 填好）、0 = 還在算、< 0 = 失敗（j->vmsg、*code）
static int vis_step(job *j, int *code) {
    if (j->vready) return 1;
    if (!j->tv0) j->tv0 = sm_now();
    int done = 0;
    for (int i = 0; i < j->nvi; i++) {
        const int k = j->vord[i];
        if (j->vh[k] < 0) {
            const int h = sm_engine_vis_submit(E, j->vpre[k]);
            j->vpre[k] = NULL; // 成功失敗都由引擎釋放
            if (h < 0) { vis_errmsg(j->vmsg, sizeof j->vmsg, k, NULL, h); *code = vis_http(h); return h; }
            j->vh[k] = h;
        }
        const int st = sm_engine_vis_poll(E, j->vh[k]);
        if (st < 0) { vis_errmsg(j->vmsg, sizeof j->vmsg, k, NULL, st); *code = vis_http(st); return st; }
        done += st == 1;
    }
    if (done < j->nvi) return 0;
    for (int i = 0; i < j->nvi; i++) {
        sm_img o;
        if (!sm_engine_vis_get(E, j->vh[j->vord[i]], j->vtab[i].r0, &o) || o.gh != j->vtab[i].gh || o.gw != j->vtab[i].gw ||
            memcmp(o.sha, j->vtab[i].sha, 32)) {
            snprintf(j->vmsg, sizeof j->vmsg, "image %d: vision encoder returned an inconsistent result", j->vord[i] + 1);
            *code = 500;
            return -1;
        }
        j->vtab[i] = o;
    }
    j->vready = true;
    long long enc = 0, hit = 0;
    sm_engine_vis_stats(E, &enc, &hit);
    __atomic_store_n(&st_vis_enc, enc, __ATOMIC_RELAXED);
    __atomic_store_n(&st_vis_hit, hit, __ATOMIC_RELAXED);
    fprintf(stderr, "[vision] #%d：%d 張圖、%d 個 token；前處理 %.0f ms、編碼（含等候）%.0f ms\n", j->id, j->nvi, j->vtok, j->vprep_ms,
            (sm_now() - j->tv0) * 1e3);
    return 1;
}
static void vis_release(job *j) { // engine 執行緒：請求結束（prompt 一定算完了或不會再算）
    for (int k = 0; k < j->nvi; k++)
        if (j->vh && j->vh[k] >= 0) { sm_engine_vis_release(E, j->vh[k]); j->vh[k] = -1; }
}
// prompt 送進引擎之前（sid < 0 = generate_ex）：這個請求的圖片表。回傳 false = 表不合（不該發生）
static bool vis_set(job *j, int sid) {
    if (!j->nvi) return true;
    if (sm_engine_set_images(E, sid, j->vtab, j->nvi)) return true;
    snprintf(j->vmsg, sizeof j->vmsg, "internal error: image table rejected by the engine");
    return false;
}

static void job_free(job *j) {
    vis_free(j);
    gen_ctx *gg = &j->g;
    sb_free(&gg->think);
    sb_free(&gg->text);
    sb_free(&gg->calls);
    sb_free(&gg->hold);
    sm_loop_free(&gg->loop);
    chat_parser_free(&gg->parser);
    free(j->ids);
    sb_free(&j->prompt);
    chat_free(&j->r);
    js_free(j->b);
    free(j);
}

// 帶圖片的請求（HTTP 執行緒）：base64 → probe（token 數）→ context 檢查 → 前處理（解碼、resize、sha）→ token id。
// 成功回 true（*np、*ids；j->nvi… 設好）；失敗時已回應錯誤（4xx / 5xx），回 false。context 超過時回 true、圖片不前處理（呼叫端照舊回 400）
static bool vis_begin(job *j, conn *c, const chat_req *r, const sbuf *prompt, int *np, int32_t **ids) {
    const int n = r->nimg;
    uint8_t **bytes = calloc((size_t)n, sizeof *bytes);
    size_t *nb = calloc((size_t)n, sizeof *nb);
    int *gh = calloc((size_t)n, sizeof *gh), *gw = calloc((size_t)n, sizeof *gw), *r0 = calloc((size_t)n, sizeof *r0);
    j->vpre = calloc((size_t)n, sizeof *j->vpre);
    j->vh = malloc(sizeof(int) * (size_t)n);
    j->vtab = calloc((size_t)n, sizeof *j->vtab);
    j->vord = malloc(sizeof(int) * (size_t)n);
    char m[320];
    int code = 0;
    if (!bytes || !nb || !gh || !gw || !r0 || !j->vpre || !j->vh || !j->vtab || !j->vord) { code = 500; snprintf(m, sizeof m, "out of memory"); goto out; }
    j->nvi = n;
    for (int k = 0; k < n; k++) j->vh[k] = -1;
    if ((code = vis_probe_all(r, bytes, nb, gh, gw, m, sizeof m))) goto out;
    j->vtok = 0;
    for (int k = 0; k < n; k++) j->vtok += gh[k] * gw[k] + 2;
    const size_t cap = sm_tok_max(TK, prompt->n) + (size_t)j->vtok;
    *ids = malloc(sizeof(int32_t) * cap);
    if (!*ids) { code = 500; snprintf(m, sizeof m, "out of memory"); goto out; }
    *np = vis_encode_prompt(prompt, n, gh, gw, r0, *ids, (int)cap); // 圖片的位置先是 −1，前處理算出 sha 後填 vid
    if (*np < 0) { code = 400; snprintf(m, sizeof m, "image placeholder mismatch in the prompt (a message contains the private-use character U+F0E02)"); goto out; }
    if (*np + 64 > CTX) goto out; // 呼叫端回「prompt is too long」（不必前處理）
    const double t0 = sm_now();
    for (int k = 0; k < n; k++) {
        const int e = sm_vis_prep(bytes[k], nb[k], IMG_MAX_TOKENS, &j->vpre[k]);
        free(bytes[k]);
        bytes[k] = NULL;
        if (e < 0) { vis_errmsg(m, sizeof m, k, &r->img[k], e); code = vis_http(e); goto out; }
        int h2, w2;
        uint8_t sha[32];
        sm_vis_img_info(j->vpre[k], &h2, &w2, sha);
        if (h2 != gh[k] || w2 != gw[k]) { code = 500; snprintf(m, sizeof m, "image %d: internal error: probe and preprocessing disagree on the size", k + 1); goto out; }
        const int32_t vid = sm_img_vid(sha);
        for (int i = 0; i < gh[k] * gw[k]; i++) (*ids)[r0[k] + i] = vid;
        memcpy(j->vtab[k].sha, sha, 32);
    }
    j->vprep_ms = (sm_now() - t0) * 1e3;
    { // 表：依 r0 遞增（tool 結果重排後，排出的順序可能與請求裡的不同）
        for (int k = 0; k < n; k++) j->vord[k] = k;
        for (int a = 1; a < n; a++)
            for (int q = a; q > 0 && r0[j->vord[q - 1]] > r0[j->vord[q]]; q--) { const int t = j->vord[q]; j->vord[q] = j->vord[q - 1]; j->vord[q - 1] = t; }
        sm_img *tab = calloc((size_t)n, sizeof *tab);
        if (!tab) { code = 500; snprintf(m, sizeof m, "out of memory"); goto out; }
        for (int i = 0; i < n; i++) {
            const int k = j->vord[i];
            tab[i] = (sm_img){.r0 = r0[k], .gh = gh[k], .gw = gw[k]};
            memcpy(tab[i].sha, j->vtab[k].sha, 32);
        }
        free(j->vtab);
        j->vtab = tab;
    }
    __atomic_fetch_add(&st_img, n, __ATOMIC_RELAXED);
    __atomic_fetch_add(&st_img_tok, j->vtok, __ATOMIC_RELAXED);
out:
    for (int k = 0; bytes && k < n; k++) free(bytes[k]);
    free(bytes);
    free(nb);
    free(gh);
    free(gw);
    free(r0);
    if (code) {
        free(*ids);
        *ids = NULL;
        vis_free(j);
        fprintf(stderr, "[vision] 請求的圖片不收（%d）：%s\n", code, m);
        respond_err(c, code, m);
        return false;
    }
    return true;
}

// 歷史裡的思考如果是迴圈（被收尾切斷的），只留迴圈之前的部分：原樣放回 prompt 時，下一輪多半又進迴圈。
// 切在哪只由那段文字決定，每一輪都一樣；不是迴圈的一個字都不動。回傳剪了幾段，*cut = 剪掉幾個 token。SALMON_NO_LOOP_TRIM=1 關掉
static bool loop_trim_on(void) { return !getenv("SALMON_NO_LOOP_TRIM"); }
static long long st_loop_stop, st_trim_req, st_trim_blk, st_trim_tok; // /status：迴圈提早收尾的次數；剪過歷史的請求數、段數、token 數
static int trim_loops(chat_req *r, int *cut) {
    int nb = 0;
    *cut = 0;
    if (!loop_trim_on()) return 0;
    for (int i = 0; i < r->n; i++) {
        sbuf *s = &r->m[i].reasoning;
        if (s->n < SM_LOOP_W) continue; // 一個 token 至少一個位元組
        const size_t cap = sm_tok_max(TK, s->n);
        int32_t *ids = malloc(sizeof *ids * cap);
        int *end = malloc(sizeof *end * cap);
        const int n = ids && end ? sm_tok_encode(TK, s->p, s->n, ids, (int)cap) : 0;
        size_t a = 0;
        bool same = n >= SM_LOOP_W; // decode 回來要與原文逐位元組相同（有 NFC 或標記字元時不同）：位置才對得上
        for (int k = 0; same && k < n; k++) {
            char tb[300];
            const size_t l = (size_t)sm_tok_decode1(TK, ids[k], tb);
            same = a + l <= s->n && !memcmp(s->p + a, tb, l);
            end[k] = (int)(a += l);
        }
        if (same && a == s->n) {
            const size_t keep = sm_loop_keep(s->p, s->n, ids, end, n);
            if (keep < s->n) {
                int k = 0;
                while (k < n && (size_t)end[k] <= keep) k++;
                *cut += n - k;
                nb++;
                s->n = keep;
                s->p[keep] = 0;
            }
        }
        free(ids);
        free(end);
    }
    return nb;
}

static job *chat_begin(conn *c, const char *body, size_t blen, bool openai) {
    char err[256];
    js *b = js_parse(body, blen, err, sizeof err);
    if (!b) { respond_err(c, 400, err); return NULL; }
    job *j = calloc(1, sizeof *j);
    if (!j) { respond_err(c, 500, "out of memory"); js_free(b); return NULL; }
    j->c = c;
    j->openai = openai;
    j->b = b;
    static atomic_int job_seq;
    j->id = atomic_fetch_add(&job_seq, 1) + 1;
    j->tc = sm_now();
    chat_req r;
    if (!(openai ? chat_from_openai(b, &r, err, sizeof err) : chat_from_anthropic(b, &r, err, sizeof err))) {
        respond_err(c, 400, err);
        js_free(b);
        free(j);
        return NULL;
    }
    if (getenv("SALMON_NO_THINK")) r.thinking = false;
    if (getenv("SALMON_LOG_REQ")) { // 除錯：請求的參數（不含訊息內容）
        fprintf(stderr, "[req]");
        for (const js *k = b->kid; k; k = k->next) {
            if (!strcmp(k->key, "messages") || !strcmp(k->key, "system") || !strcmp(k->key, "tools")) { fprintf(stderr, " %s(%d)", k->key, k->n); continue; }
            sbuf v = {0};
            js_dump(&v, k, false);
            fprintf(stderr, " %s=%.200s", k->key, v.p);
            sb_free(&v);
        }
        fprintf(stderr, "\n");
    }
    int tcut;
    const int tblk = trim_loops(&r, &tcut);
    if (tblk) {
        __atomic_fetch_add(&st_trim_req, 1, __ATOMIC_RELAXED);
        __atomic_fetch_add(&st_trim_blk, tblk, __ATOMIC_RELAXED);
        __atomic_fetch_add(&st_trim_tok, tcut, __ATOMIC_RELAXED);
        fprintf(stderr, "[think] 歷史裡 %d 段思考是迴圈：只留迴圈之前的部分，少 %d 個 token\n", tblk, tcut);
    }
    sbuf prompt = {0};
    chat_render(&r, &prompt);
    log_prompt(&prompt);
    int np = 0;
    int32_t *ids = NULL;
    if (!r.nimg) { // 純文字（與加入圖片之前完全相同）
        const size_t cap = sm_tok_max(TK, prompt.n);
        ids = malloc(sizeof(int32_t) * (cap + 1)); // 多的在下面 realloc 時縮掉
        if (ids) np = sm_tok_encode(TK, prompt.p, prompt.n, ids, (int)cap);
    } else if (!vis_begin(j, c, &r, &prompt, &np, &ids)) { // 圖片（錯誤已回應）
        sb_free(&prompt);
        chat_free(&r);
        js_free(b);
        free(j);
        return NULL;
    }
    if (!ids || np <= 0 || np + 64 > CTX) { // 超過 context：回 Anthropic 標準錯誤，Claude Code 會自動壓縮對話
        char m[160];
        if (ids && np > 0) snprintf(m, sizeof m, "prompt is too long: %d tokens > %d maximum", np, CTX - 64);
        else snprintf(m, sizeof m, ids ? "empty prompt" : "out of memory");
        respond_err(c, ids ? 400 : 500, m);
        free(ids);
        vis_free(j);
        sb_free(&prompt);
        chat_free(&r);
        js_free(b);
        free(j);
        return NULL;
    }
    const char *model = js_str(b, "model"); // 回應裡照抄請求的模型名稱（claude-haiku-… 等都接受）
    j->g = (gen_ctx){.c = c, .stream = js_bool(b, "stream", false), .openai = openai, .model = model && *model ? model : "salmon-engine"};
    gen_id(j->g.id, openai ? "chatcmpl-" : "msg_");
    chat_parser_init(&j->g.parser, r.thinking, r.tools);
    int max_tokens = (int)js_num(b, "max_tokens", openai ? js_num(b, "max_completion_tokens", 32768) : 4096);
    if (max_tokens > CTX - np - 16) max_tokens = CTX - np - 16;
    // 生成的 token 接在 prompt 後面（切換單獨 / 一起、思考收尾後接續時整段就是新的 prompt）
    int32_t *ni = realloc(ids, sizeof(int32_t) * (size_t)(np + (max_tokens > 0 ? max_tokens : 0) + 2));
    if (!ni) {
        respond_err(c, 500, "out of memory");
        chat_parser_free(&j->g.parser);
        vis_free(j);
        free(ids);
        sb_free(&prompt);
        chat_free(&r);
        js_free(b);
        free(j);
        return NULL;
    }
    ids = ni;
    // 思考上限（Strata 的 answer_room / reasoning budget）：max_tokens 也算思考，思考太長會沒有回答。
    // 留 max(512, max_tokens / 4)（最多一半）給回答：有 thinking.budget_tokens 時取兩者小的；沒有時 max_tokens ≥ 1024 才限制
    // （SALMON_NO_ANSWER_ROOM=1 關掉自動的部分）
    if (r.thinking && max_tokens > 1) {
        const js *th = openai ? NULL : js_get(b, "thinking");
        const int budget = th && th->t == JS_OBJ ? (int)js_num(th, "budget_tokens", 0) : 0;
        int reserve = max_tokens / 4 > 512 ? max_tokens / 4 : 512;
        if (reserve > max_tokens / 2) reserve = max_tokens / 2;
        int cap = 0;
        if (budget > 0) cap = budget < max_tokens - reserve ? budget : max_tokens - reserve;
        else if (max_tokens >= 1024 && !getenv("SALMON_NO_ANSWER_ROOM")) cap = max_tokens - reserve;
        j->g.think_cap = cap > 0 ? cap : 0;
    }
    j->g.loop_on = r.thinking && !getenv("SALMON_NO_ANSWER_ROOM");
    // stop_sequences（Anthropic）/ stop（OpenAI）：在回答的文字裡比對
    const js *ss = js_get(b, openai ? "stop" : "stop_sequences");
    if (ss && ss->t == JS_STR && ss->len) { j->g.stops[0] = ss->s; j->g.nstops = 1; }
    for (const js *x = ss && ss->t == JS_ARR ? ss->kid : NULL; x && j->g.nstops < 4; x = x->next)
        if (x->t == JS_STR && x->len) j->g.stops[j->g.nstops++] = x->s;
    for (int i = 0; i < j->g.nstops; i++)
        if (strlen(j->g.stops[i]) > j->g.maxstop) j->g.maxstop = strlen(j->g.stops[i]);
    j->stops[0] = IM_END;
    j->stops[1] = EOT;
    const char *ev = getenv("SALMON_TEMP");
    // 持久化點（見 persist_offsets）：主對話與 subagent 共用的工具前綴、工具定義結束、system 訊息結尾（lead_sys_turns 個 <|im_end|> 之後）、
    // 第一個 user 訊息開頭的 system-reminder 結尾
    int *persist = j->persist, npersist = 0;
    {
        sbuf u = {0}; // 位元組位置要對得上 decode 出來的文字：拿掉 SM_TOK_PLAIN 標記再找
        sb_put(&u, prompt.p, prompt.n);
        chat_unmark(&u);
        size_t offs[PERSIST_MAX];
        const int no = u.p ? persist_offsets(u.p, u.n, offs) : 0;
        sb_free(&u);
        if (no) { // 位元組位置 → 包含那個位元組的 token（它之前的 token 都在位置之前）
            size_t acc = 0;
            char tb[300];
            int k = 0;
            for (int i = 0; i < np && k < no; i++) {
                // 圖片的虛擬 id（負數）在拿掉標記的文字裡是一個 "<|image_pad|>"（13 個位元組）：算在每張圖的第一個 id
                const size_t l = ids[i] < 0 ? (i && ids[i - 1] == ids[i] ? 0 : 13) : (size_t)sm_tok_decode1(TK, ids[i], tb);
                while (k < no && acc + l > offs[k]) {
                    if (i >= 1024 && i < np && (!npersist || persist[npersist - 1] != i)) persist[npersist++] = i;
                    k++;
                }
                acc += l;
            }
        }
        for (int i = 0, ns = lead_sys_turns(&r); i < np && npersist < PERSIST_MAX; i++)
            if (ids[i] == IM_END && !--ns) {
                bool dup = false;
                for (int q = 0; q < npersist; q++) dup |= persist[q] == i + 1;
                if (!dup && i + 1 >= 1024 && i + 1 < np) persist[npersist++] = i + 1;
                break;
            }
    }
    j->gp = (sm_gen){.temperature = (float)js_num(b, "temperature", ev ? atof(ev) : 0.7),
                 .top_k = (int)js_num(b, "top_k", 20),
                 .top_p = (float)js_num(b, "top_p", 0.95),
                 .seed = (unsigned long long)js_num(b, "seed", (double)arc4random()),
                 .max_tokens = max_tokens,
                 .stop = j->stops,
                 .nstop = 2,
                 .spec = !getenv("SALMON_NO_SPEC"),
                 .persist = persist,
                 .npersist = npersist};
    j->r = r;
    j->prompt = prompt;
    j->ids = ids;
    j->gen = ids + np;
    j->np = np;
    return j;
}

// 串流：送出回應標頭（與 Anthropic 的 message_start）。之後連線執行緒閒著時就會送 keepalive
static void stream_start(job *j) {
    if (!j->g.stream) return;
    conn *c = j->c;
    const char *h = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
    wr(c, h, strlen(h));
    if (!j->openai) { // usage 在這裡只能說整個 prompt；最後的數字在 message_delta（同 Strata）
        sbuf d = {0};
        sb_printf(&d, "{\"type\":\"message_start\",\"message\":{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":", j->g.id);
        sb_json_str(&d, j->g.model, strlen(j->g.model), false);
        sb_printf(&d, ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":%d,\"output_tokens\":0}}}", j->np);
        sse(&j->g, "message_start", &d);
        sb_free(&d);
    }
    c->sse = j->openai ? 2 : 1;
}

// ---- 思考收尾（answer_room）：思考到上限、思考在迴圈裡、或還在 <think> 裡就停了（只做一次）時，把收尾的 token 當成輸出接在後面（照樣串流），
// 之後從 prompt + 已生成接著生成（slot 的快照 / 前綴快取：只多算這幾個 token）
static bool close_ok(job *j) { // 模型還在思考就停了：收尾一次、讓它回答（同 Strata 的 reasoning_close_retry）
    return NCLOSE && !j->g.closed && !j->g.hit && !conn_dead(j->c) && parser_thinking(&j->g.parser) && !getenv("SALMON_NO_ANSWER_ROOM") &&
           j->got + NCLOSE + 1 <= j->gp.max_tokens;
}
static bool wrap_fits(const job *j) {
    const int k = j->g.wrap == 2 ? NCLOSE : NWRAP;
    return k && j->got + k + 1 <= j->gp.max_tokens;
}
// 插入 j->g.wrap 要的收尾（並清掉 wrap）。回傳 false = 沒插（已經不在思考裡、或沒空間了：照常生成到 max_tokens）
static bool wrap_inject(job *j) {
    const int kind = j->g.wrap;
    j->g.wrap = 0;
    if (!kind || !parser_thinking(&j->g.parser) || conn_dead(j->c) || j->g.hit) return false;
    j->g.wrap = kind;
    const bool fits = wrap_fits(j);
    j->g.wrap = 0;
    if (!fits) return false;
    const int32_t *t = kind == 2 ? CLOSE_IDS : WRAP_IDS;
    const int k = kind == 2 ? NCLOSE : NWRAP;
    if (kind == 2) j->g.closed = true;
    j->g.wrapped = true; // 收尾的 token 不再算思考上限
    if (kind == 3) {
        __atomic_fetch_add(&st_loop_stop, 1, __ATOMIC_RELAXED);
        fprintf(stderr, "[think] 思考在迴圈裡（%d 個 token）：提早收尾、接著回答\n", j->g.think_tok);
    } else
        fprintf(stderr, kind == 2 ? "[think] 還在思考就停了（%d 個 token）：收尾一次、接著回答\n"
                                  : "[think] 思考到上限（%d 個 token，max_tokens %d）：收尾、留空間給回答\n",
                j->g.think_n, j->gp.max_tokens);
    for (int i = 0; i < k; i++) {
        j->gen[j->got++] = t[i];
        on_token(&j->g, t[i]);
    }
    return true;
}

// ---- /status：累計數字（兩種模式都有）
static double T_START;
static long long st_done, st_in, st_cached, st_out, st_cancel, st_err; // 完成的請求、prompt token、重用的 token、生成的 token、用戶端斷線、錯誤
static long long st_rejected; // 進場控制回 529 的次數
// dashboard（/status）的平均速度（同 Strata 的 totals），分子分母只算同一批請求：
//   prefill：prompt 算完的請求（st.prompt > 0）要新算的 token（np − cached）與它們的 prefill 計算時間（pfc_ms）
//   decode：生成 ≥ 2 個 token 的請求的 token 數與生成時間（第一個 token → 結束，gen_ms）
//   端到端：與 decode 同一批請求，token 數 ÷ 收到請求 → 結束的時間（含排隊與 prefill）
static long long st_pf_tok, st_pfms_us, st_dec_tok, st_decms_us, st_e2e_us;
static long long st_reused_n; // 重用了一部分 prompt（cached > 0）的請求數
// engine 執行緒的 prefill 呼叫：牆鐘合計（µs）與算了幾個 prompt token（不含從快取還原的）。dashboard 用兩次輪詢之間的增量：
// prefill 占用比例 = Δ牆鐘 ÷ 經過時間；prefill 速度 = Δtoken ÷ Δ牆鐘。每段 prefill 加一次
static long long st_pfwall_us, st_pfwall_tok;
static void pfw_add(double ms, int ntok) {
    if (ms > 0) __atomic_fetch_add(&st_pfwall_us, (long long)(ms * 1e3), __ATOMIC_RELAXED);
    if (ntok > 0) __atomic_fetch_add(&st_pfwall_tok, ntok, __ATOMIC_RELAXED);
}
// 最近一輪一起 decode 的列數與做法（0 一起 decode、1 一起推測解碼、2 並發 MTP、3 輪流推測解碼）：engine 執行緒每輪寫一次
static int st_rnd_rows, st_rnd_mode;
static void lt_count(int np, int cached, int gen, bool dead, bool err); // 跨重啟的累計：加到今天的 bucket（下面）
static void rq_add(const job *j, bool dead); // dashboard 的最近請求（下面）
static void chat_end(job *j) {
    conn *c = j->c;
    const bool openai = j->openai, dead = conn_dead(c);
    gen_ctx *gg = &j->g;
    const int np = j->np, fin = j->fin;
    const sm_gen_stats st = j->st;
    __atomic_fetch_add(&st_done, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&st_in, np, __ATOMIC_RELAXED);
    __atomic_fetch_add(&st_cached, st.cached, __ATOMIC_RELAXED);
    if (!j->out_moved) __atomic_fetch_add(&st_out, st.gen, __ATOMIC_RELAXED); // --parallel：par_done 已經加了（st_retire）
    if (dead) __atomic_fetch_add(&st_cancel, 1, __ATOMIC_RELAXED);
    if (fin == SM_FIN_ERROR) __atomic_fetch_add(&st_err, 1, __ATOMIC_RELAXED);
    lt_count(np, st.cached, st.gen, dead, fin == SM_FIN_ERROR);
    if (st.prompt > 0) {
        __atomic_fetch_add(&st_pf_tok, np - (st.cached < 0 ? 0 : st.cached), __ATOMIC_RELAXED);
        __atomic_fetch_add(&st_pfms_us, (long long)(j->pfc_ms * 1e3), __ATOMIC_RELAXED);
    }
    if (st.gen >= 2 && st.gen_ms > 0) {
        __atomic_fetch_add(&st_dec_tok, st.gen, __ATOMIC_RELAXED);
        __atomic_fetch_add(&st_decms_us, (long long)(st.gen_ms * 1e3), __ATOMIC_RELAXED);
    }
    if (st.cached > 0) __atomic_fetch_add(&st_reused_n, 1, __ATOMIC_RELAXED);
    rq_add(j, dead);
    // 被截斷（max_tokens、context 滿、取消）：沒寫完的 tool call 當成文字輸出、不變成 tool_use（parser.cut_call），stop_reason 是 max_tokens
    chat_parser_finish(&gg->parser, fin == SM_FIN_LENGTH || fin == SM_FIN_CTX || dead, on_event, gg);
    if (gg->nstops) stop_flush(gg);
    fprintf(stderr, "[%s] prompt %d（重用 %d）%.0f ms；生成 %d 個 token %.0f ms（%.1f tok/s）；%d 輪、接受 %d 個猜測（n-gram %d 輪）；結束 %d%s%s%s"
                    // 輪數與接受數含並發 MTP 的（同 /status、dashboard；以前只算單獨推測解碼的，並發 MTP 生成的請求印 0 輪）
                    // 接在最後（前面的格式不變，舊的 log 分析照舊）：思考 token 數；排隊（收到 → engine 收進來）；prefill 實際計算的時間
                    // （prompt 後面那個 ms 是收進來到開始生成的牆鐘，含分段之間讓別人 decode）
                    "；思考 %d 個 token；排隊 %.0f ms；prefill 計算 %.0f ms\n",
            openai ? "openai" : "anthropic", np, st.cached, st.prefill_ms, st.gen, st.gen_ms, st.gen && st.gen_ms > 0 ? st.gen / st.gen_ms * 1e3 : 0.0,
            st.rounds + j->brounds, st.accepted + j->bacc, st.ngram_rounds, fin, dead ? "；用戶端已斷線（取消）" : "", fin == SM_FIN_ERROR ? "；錯誤" : "",
            gg->parser.cut_call ? "；tool call 沒寫完（max_tokens）" : "", gg->think_tok, j->t0 > 0 ? (j->t0 - j->tc) * 1e3 : 0.0, j->pfc_ms);
    if (getenv("SALMON_LOG_ID") || getenv("SALMON_VERIFY_REUSE")) // 除錯：請求編號（[par] #id、[verify] #id）↔ 回應的 id
        fprintf(stderr, "[req] #%d %s slot %d prompt %d cached %d gen %d fin %d%s\n", j->id, gg->id, j->sid, np, st.cached, st.gen, fin, dead ? " cancelled" : "");
    if (gg->parser.rescued || gg->parser.unread)
        fprintf(stderr, "[%s] 從思考裡救出 %d 個 tool call；%d 個沒宣告的工具當成文字\n", openai ? "openai" : "anthropic", gg->parser.rescued, gg->parser.unread);
    const bool tool = gg->ncalls > 0;
    const bool cut = fin == SM_FIN_LENGTH || fin == SM_FIN_CTX;
    const char *sr = gg->hit ? (openai ? "stop" : "stop_sequence") : cut ? (openai ? "length" : "max_tokens")
                   : tool ? (openai ? "tool_calls" : "tool_use") : (openai ? "stop" : "end_turn");
    // usage（同 Strata）：這次新讀的 prompt 算 cache 寫入、重用的算 cache 讀取；input_tokens 留 1（0 會讓 Claude Code 把 prompt 算兩次）
    const int reused = st.cached < 0 ? 0 : st.cached > np - 1 ? np - 1 : st.cached, fresh = np - reused;
    char usage[192];
    snprintf(usage, sizeof usage, "{\"input_tokens\":1,\"cache_creation_input_tokens\":%d,\"cache_read_input_tokens\":%d,\"output_tokens\":%d}",
             fresh - 1, reused, st.gen);
    char ousage[192];
    snprintf(ousage, sizeof ousage, "{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d,\"prompt_tokens_details\":{\"cached_tokens\":%d}}", np,
             st.gen, np + st.gen, reused);
    if (fin == SM_FIN_ERROR) { // 已經開始串流：SSE error 事件（Claude Code 對 overloaded_error 會重試）；還沒：HTTP 529 / 500
        const char *m = j->emsg ? j->emsg : "inference engine error";
        if (gg->stream) {
            sbuf d = {0};
            if (openai) {
                sb_puts(&d, "{\"error\":{\"message\":");
                sb_json_str(&d, m, strlen(m), false);
                sb_puts(&d, ",\"type\":\"server_error\"}}");
                sse(gg, NULL, &d);
            } else {
                sb_puts(&d, "{\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":");
                sb_json_str(&d, m, strlen(m), false);
                sb_puts(&d, "}}");
                sse(gg, "error", &d);
            }
            sb_free(&d);
        } else respond_err(c, j->ecode ? j->ecode : 500, m);
    } else if (gg->stream) {
        sbuf d = {0};
        if (openai) {
            sb_printf(&d, "{\"id\":\"%s\",\"object\":\"chat.completion.chunk\",\"created\":%ld,\"model\":", gg->id, (long)time(NULL));
            sb_json_str(&d, gg->model, strlen(gg->model), false);
            sb_printf(&d, ",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}],\"usage\":%s}", sr, ousage);
            sse(gg, NULL, &d);
            wr(c, "data: [DONE]\n\n", 14);
        } else {
            anth_close_block(gg);
            sb_printf(&d, "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"%s\",\"stop_sequence\":", sr);
            if (gg->hit) sb_json_str(&d, gg->hit, strlen(gg->hit), false);
            else sb_puts(&d, "null");
            sb_printf(&d, "},\"usage\":%s}", usage);
            sse(gg, "message_delta", &d);
            d.n = 0;
            sb_puts(&d, "{\"type\":\"message_stop\"}");
            sse(gg, "message_stop", &d);
        }
        sb_free(&d);
    } else {
        sbuf o = {0};
        if (openai) {
            sb_printf(&o, "{\"id\":\"%s\",\"object\":\"chat.completion\",\"created\":%ld,\"model\":", gg->id, (long)time(NULL));
            sb_json_str(&o, gg->model, strlen(gg->model), false);
            sb_puts(&o, ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":");
            sb_json_str(&o, gg->text.p ? gg->text.p : "", gg->text.n, false);
            if (gg->think.n) { sb_puts(&o, ",\"reasoning_content\":"); sb_json_str(&o, gg->think.p, gg->think.n, false); }
            if (tool) { sb_puts(&o, ",\"tool_calls\":["); sb_put(&o, gg->calls.p, gg->calls.n); sb_puts(&o, "]"); }
            sb_printf(&o, "},\"finish_reason\":\"%s\"}],\"usage\":%s}", sr, ousage);
        } else {
            sb_printf(&o, "{\"id\":\"%s\",\"type\":\"message\",\"role\":\"assistant\",\"model\":", gg->id);
            sb_json_str(&o, gg->model, strlen(gg->model), false);
            sb_puts(&o, ",\"content\":[");
            int k = 0;
            if (gg->think.n) {
                sb_puts(&o, "{\"type\":\"thinking\",\"thinking\":");
                sb_json_str(&o, gg->think.p, gg->think.n, false);
                sb_puts(&o, ",\"signature\":\"salmon-engine\"}");
                k++;
            }
            if (gg->text.n) {
                if (k++) sb_puts(&o, ",");
                sb_puts(&o, "{\"type\":\"text\",\"text\":");
                sb_json_str(&o, gg->text.p, gg->text.n, false);
                sb_puts(&o, "}");
            }
            if (tool) { if (k++) sb_puts(&o, ","); sb_put(&o, gg->calls.p, gg->calls.n); }
            sb_printf(&o, "],\"stop_reason\":\"%s\",\"stop_sequence\":", sr);
            if (gg->hit) sb_json_str(&o, gg->hit, strlen(gg->hit), false);
            else sb_puts(&o, "null");
            sb_printf(&o, ",\"usage\":%s}", usage);
        }
        respond(c, 200, "application/json", o.p, o.n);
        sb_free(&o);
    }
    job_free(j);
}

// ---- 單一請求（--parallel 1）：生成在這個執行緒，另一個執行緒負責寫 socket（keepalive、斷線偵測）
typedef struct {
    conn *c;
    atomic_bool stop;
} pump_arg;
static void *pump_main(void *a) {
    pump_arg *p = a;
    while (!atomic_load(&p->stop)) pump_step(p->c, &p->stop);
    return NULL;
}
static bool serial_cb(void *ctx, int32_t t) {
    job *j = ctx;
    j->gen[j->got++] = t;
    return on_token(&j->g, t) && !j->g.wrap; // 思考到上限：停下來插入收尾再接著生成
}
static bool serial_pfy(void *ctx) { return conn_dead(((job *)ctx)->c); } // 長 prompt 的 prefill 段之間：用戶端斷線就停（快照留著，重試時接續）

static void handle_chat(conn *c, const char *body, size_t blen, bool openai) {
    job *j = chat_begin(c, body, blen, openai);
    if (!j) return;
    stream_start(j);
    pump_arg pa = {.c = c};
    atomic_init(&pa.stop, false);
    pthread_t pt;
    const bool pumping = !pthread_create(&pt, NULL, pump_main, &pa);
    j->rng = j->gp.seed;
    j->t0 = sm_now(); // 單一請求：沒有排隊
    int fin = SM_FIN_LENGTH;
    bool vskip = false; // 圖片編碼失敗 / 編碼中斷線：不生成
    if (j->nvi) { // 圖片編碼（這個執行緒就是 engine 執行緒）；用戶端斷線就停
        int code = 0, v;
        while ((v = vis_step(j, &code)) == 0 && !conn_dead(c)) {
            const struct timespec ts = {0, 1000000};
            nanosleep(&ts, NULL);
        }
        if (v < 0) { fin = SM_FIN_ERROR; j->ecode = code; j->emsg = j->vmsg; vskip = true; }
        else if (v == 0) { fin = SM_FIN_CALLBACK; vskip = true; }
    }
    for (bool first = true; !vskip; first = false) {
        if (j->got >= j->gp.max_tokens) { fin = SM_FIN_LENGTH; break; }
        sm_gen g2 = j->gp;
        g2.max_tokens = j->gp.max_tokens - j->got;
        g2.seed = j->rng; // 第一段 = 請求的 seed（與以前相同）
        g2.pf_yield = serial_pfy;
        sm_gen_stats s2 = {0};
        if (!vis_set(j, -1)) { fin = SM_FIN_ERROR; j->ecode = 500; j->emsg = j->vmsg; break; }
        fin = sm_engine_generate_ex(E, j->ids, j->np + j->got, &g2, serial_cb, j, &s2);
        if (first) { j->st = s2; j->pfc_ms = s2.prefill_ms; }
        else {
            j->st.rounds += s2.rounds;
            j->st.accepted += s2.accepted;
            j->st.ngram_rounds += s2.ngram_rounds;
            j->st.gen_ms += s2.gen_ms + s2.prefill_ms;
        }
        j->rng = j->rng * 6364136223846793005ull + 1442695040888963407ull;
        if (fin == SM_FIN_YIELD) { fin = SM_FIN_CALLBACK; break; } // 只有 serial_pfy 會讓出：用戶端斷線
        if (conn_dead(c) || j->g.hit) break;
        if (fin == SM_FIN_CALLBACK && j->g.wrap) { wrap_inject(j); continue; } // 插不進去也接著生成（思考到 max_tokens）
        if (fin == SM_FIN_STOP && close_ok(j)) { j->g.wrap = 2; if (wrap_inject(j)) continue; }
        break;
    }
    j->fin = fin;
    j->st.gen = j->got;
    if (fin == SM_FIN_ERROR && !j->emsg) { j->ecode = 500; j->emsg = srv_eng_err(-1, "inference engine error"); }
    vis_release(j);
    if (pumping) {
        pthread_mutex_lock(&c->mu);
        atomic_store(&pa.stop, true);
        pthread_cond_signal(&c->cv);
        pthread_mutex_unlock(&c->mu);
        pthread_join(pt, NULL);
    }
    chat_end(j);
}

// ---------------------------------------------------------------- --parallel N：多個請求一起 decode
// 連線執行緒：讀請求、解析（chat_begin）→ 排進佇列 → 等 engine 執行緒做完 → 收尾（chat_end）
// engine 執行緒：新請求逐一 prefill（期間其他對話暫停），之後每步一起 decode（sm_engine_par_step），token 經 on_token 串流給各自的連線
enum { PAR_DEF = 12 };
static int PAR = PAR_DEF; // 同時最多幾個請求
static pthread_mutex_t q_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t q_cv = PTHREAD_COND_INITIALIZER;
static job *q_head, *q_tail;
static int q_len;                 // 佇列裡幾個（q_mu）
enum { QUEUE_MAX = 64 };          // 排隊超過這麼多就回 529（Claude Code 會退避重試）
static volatile int par_na;       // engine 執行緒：目前進行中的對話數（讓出前看新請求進不進得來）

// 收到 SIGTERM / SIGINT、要把各 slot 的狀態寫到 SSD（stop_wait / stop_save）：不再收請求，engine 在下一個停得下來的地方收尾
static atomic_bool stopping;
// 佇列最前面的請求在等記憶體（par_loop 每輪更新；/status 也用）、上一次看它放不放得下的時間
static atomic_bool st_qmem;
static double qmem_t;
enum { QMEM_RETRY_S = 5 };
static const char STOP_MSG[] = "overloaded: the server is shutting down; retry later";

// 有排隊、而且進得來：已經 PAR 個、或最前面的剛看過放不下（st_qmem）時讓出沒有用，只會白白切換。放不下的要等別人做完，或系統可用記憶體
// 變多（別的程式放掉、那個請求斷線），後者每 QMEM_RETRY_S 秒讓一次重看
static bool q_admit(void) {
    if (par_na >= PAR || (atomic_load(&st_qmem) && sm_now() - qmem_t < QMEM_RETRY_S)) return false;
    pthread_mutex_lock(&q_mu);
    const bool p = q_head != NULL;
    pthread_mutex_unlock(&q_mu);
    return p;
}
// 生成的 token 接在 prompt 後面（j->ids[np + k]，j->gen = j->ids + np），切換單獨 / 一起時整段就是新的 prompt。
// j->base：slot 的 KV 內容目前記到哪（上一次 prefill 的長度），結束時從這裡之後記快照。
// 取消（用戶端斷線，fin = SM_FIN_CALLBACK）也走這裡：分段 prefill 中途停下時 slot 停在段界（kvlen = pos = 算到的位置），
// 狀態一致；單獨跑的 prefill 從 pf_yield 讓出時 engine 已在那裡記了快照，重試的請求直接接續
// ---- 進場控制（admission control）：預估新請求的 prompt 要等多久才算完，超過 MAX_WAIT_S（SALMON_MAX_WAIT_S，預設 90；0 = 關）就在開始串流之前
// 回 HTTP 529 overloaded_error + retry-after（Claude Code 會退避重試：0.5、1、2.5、4、8、19、36… 秒），而不是讓用戶端等好幾分鐘逾時、
// 斷線再重試（實測：長 prompt 在「分段 prefill 中」等 70–370 秒，同一個 prompt 重試 10 次、每次都從頭算）。
// 要新算的 token 數：與最近完成 / 取消的請求（RC_MAX 個）共用的前綴不算（slot 或 SSD 上多半還有；估得偏樂觀）
enum { RC_MAX = 32 };
static pthread_mutex_t rc_mu = PTHREAD_MUTEX_INITIALIZER;
static struct { int32_t *t; int n; unsigned long long used; } rc[RC_MAX];
static unsigned long long rc_clock;
static void rc_put(const int32_t *t, int n) { // 記下這段已經算過的 token（同一個對話的舊紀錄是它的前綴：換掉）
    if (n < 256) return;
    pthread_mutex_lock(&rc_mu);
    int k = -1;
    for (int i = 0; i < RC_MAX && k < 0; i++)
        if (rc[i].t && lcp(rc[i].t, rc[i].n, t, n) >= (rc[i].n < n ? rc[i].n : n)) k = i;
    if (k < 0)
        for (int i = 0; i < RC_MAX; i++)
            if (k < 0 || !rc[i].t || (rc[k].t && rc[i].used < rc[k].used)) { k = i; if (!rc[i].t) break; }
    if (rc[k].t && rc[k].n >= n && lcp(rc[k].t, rc[k].n, t, n) >= n) rc[k].used = ++rc_clock; // 已經有更長的
    else {
        int32_t *cp = malloc(sizeof(int32_t) * (size_t)n);
        if (cp) {
            memcpy(cp, t, sizeof(int32_t) * (size_t)n);
            free(rc[k].t);
            rc[k].t = cp;
            rc[k].n = n;
            rc[k].used = ++rc_clock;
        }
    }
    pthread_mutex_unlock(&rc_mu);
}
static int rc_lcp(const int32_t *t, int n) { // 與最近算過的最長共用前綴
    int best = 0;
    pthread_mutex_lock(&rc_mu);
    for (int i = 0; i < RC_MAX; i++)
        if (rc[i].t) { const int l = lcp(rc[i].t, rc[i].n, t, n); if (l > best) best = l; }
    pthread_mutex_unlock(&rc_mu);
    return best;
}
// 進行中（排隊、prefill、生成）的 prompt：同時進來、前綴相同的請求只算一次共用的部分（coal_plan），進場估計也不算那段。
// 連線執行緒在排進佇列時記下、結束時拿掉（自己一份複製，engine 結束 job 之後也安全）
enum { INF_MAX = SM_PAR_MAX + QUEUE_MAX };
static struct { int id; int32_t *t; int n; } inf[INF_MAX];
static void inf_put(const job *j) {
    if (j->np < 256) return;
    pthread_mutex_lock(&rc_mu);
    for (int i = 0; i < INF_MAX; i++)
        if (!inf[i].t) {
            inf[i].t = malloc(sizeof(int32_t) * (size_t)j->np);
            if (inf[i].t) { memcpy(inf[i].t, j->ids, sizeof(int32_t) * (size_t)j->np); inf[i].n = j->np; inf[i].id = j->id; }
            break;
        }
    pthread_mutex_unlock(&rc_mu);
}
static void inf_del(int id) {
    pthread_mutex_lock(&rc_mu);
    for (int i = 0; i < INF_MAX; i++)
        if (inf[i].t && inf[i].id == id) { free(inf[i].t); inf[i].t = NULL; inf[i].n = 0; inf[i].id = 0; }
    pthread_mutex_unlock(&rc_mu);
}
static int inf_lcp(const int32_t *t, int n) { // 與進行中的 prompt 的最長共用前綴
    int best = 0;
    pthread_mutex_lock(&rc_mu);
    for (int i = 0; i < INF_MAX; i++)
        if (inf[i].t) { const int l = lcp(inf[i].t, inf[i].n, t, n); if (l > best) best = l; }
    pthread_mutex_unlock(&rc_mu);
    return best;
}
// rem[i]：前面各請求還要 prefill 的 token 數；own：這個請求要 prefill 的；dec：有對話在生成（prefill 只分到約一半的時間）；
// rate：prefill 速度（token / ms；0 = 還沒量過，用 0.8）。排程是「剩最少的先算」：比自己多的只算到和自己一樣多（加上 aging 的輪流，近似處理器分享）。
// 回傳預估幾秒後這個請求的 prompt 算完；*ahead_s = 其中因為前面的請求多等的秒數
static double wait_est(const int *rem, int n, int own, bool dec, double rate, double *ahead_s) {
    const double eff = (rate > 0 ? rate : 0.8) * 1e3 * (dec ? 0.5 : 1.0); // token / s
    double w = 0;
    for (int i = 0; i < n; i++) w += rem[i] < own ? rem[i] : own;
    *ahead_s = w / eff;
    return (w + (own > 0 ? own : 0)) / eff;
}
static double MAX_WAIT_S = 90;
// 被拒絕過的 prompt（同一個 prompt 的重試 token 相同）：第一次被拒絕之後超過 2 × MAX_WAIT_S 就一定收（不會一直被新請求擠掉）
enum { REJ_MAX = 32 };
static struct { unsigned long long h; double t; } rej[REJ_MAX];
static pthread_mutex_t rej_mu = PTHREAD_MUTEX_INITIALIZER;
static unsigned long long ids_hash(const int32_t *t, int n) {
    unsigned long long h = 1469598103934665603ull ^ (unsigned)n;
    for (int i = 0; i < n; i++) h = (h ^ (uint32_t)t[i]) * 1099511628211ull;
    return h;
}
// 回傳 true = 已經被拒絕超過 limit 秒（這次要收）；false = 記下（第一次）或還沒到
static bool rej_overdue(unsigned long long h, double now, double limit) {
    pthread_mutex_lock(&rej_mu);
    int k = -1, old = 0;
    for (int i = 0; i < REJ_MAX; i++) {
        if (rej[i].h == h && rej[i].t > 0) { k = i; break; }
        if (rej[i].t < rej[old].t) old = i;
    }
    bool due = false;
    if (k < 0 || now - rej[k].t > 4 * limit) { rej[k < 0 ? old : k].h = h; rej[k < 0 ? old : k].t = now; } // 第一次、或很久以前的拒絕：重新起算
    else if (now - rej[k].t > limit) { due = true; rej[k].t = 0; rej[k].h = 0; }
    pthread_mutex_unlock(&rej_mu);
    return due;
}

static void st_retire(job *j); // /status：生成的 token 數從 active 移到 output_tokens（下面）
static void par_done(job *j, int fin) {
    vis_release(j); // 這個請求的 prompt 不會再算了
    j->fin = fin;
    j->st.gen = j->got;
    j->st.gen_ms = (sm_now() - j->tg0) * 1e3;
    st_retire(j);
    if (j->mtk) sm_engine_par_mtp_keep(E, j->sid, j->mtk);
    if (j->sid >= 0) sm_engine_par_finish(E, j->sid, j->ids + j->base, j->np + j->got - j->base);
    // 算過的前綴（進場控制估重用）：完成的 = prompt + 生成；分段 prefill 中取消的 = 算到的位置（有 par_snap 存快照時才接得上）
    int kept = j->st.prompt ? j->np + j->got : 0;
    if (j->pfing) kept = j->pfd;
    if (j->sid >= 0 && fin != SM_FIN_ERROR) rc_put(j->ids, kept);
    conn *c = j->c;
    pthread_mutex_lock(&c->mu); // 在 c->mu 裡設 done：連線執行緒只會在這之後釋放 job / conn
    atomic_store(&j->done, true);
    pthread_cond_signal(&c->cv);
    pthread_mutex_unlock(&c->mu);
}
static void par_fail(job *j, int code, const char *msg) {
    j->ecode = code;
    j->emsg = msg;
    fprintf(stderr, "[par] 請求失敗（%d）：%s\n", code, msg);
    par_done(j, SM_FIN_ERROR);
}
// 思考收尾之後要重新加入的對話（離開了一起 decode，下一輪從 prompt + 已生成接續）
static job *rejoin[SM_PAR_MAX];
static int nrejoin;
static void leave_batch(job *j);
// 一起 decode 中要插入思考收尾：離開 batch（記快照）→ 插入 → 下一輪重新加入。回傳 true = 不用插（照常留在 batch）
static bool par_wrap(job *j) {
    if (!parser_thinking(&j->g.parser) || !wrap_fits(j)) { j->g.wrap = 0; return true; }
    if (j->inb) leave_batch(j);
    wrap_inject(j);
    // 快照停在插入之前（leave_batch 記的）：之後取消時 par_finish 不能把插入的 token 當成已經進模型的（ngen = 0 → 不記）
    j->base = j->np + j->got;
    if (j->g.hit || conn_dead(j->c)) { par_done(j, SM_FIN_CALLBACK); return false; }
    if (j->got >= j->gp.max_tokens) { par_done(j, SM_FIN_LENGTH); return false; }
    rejoin[nrejoin++] = j;
    return false;
}
// 送出一個 token（同 sm_engine_generate_ex 的 EMIT）：回傳 false = 這個請求不在這一輪了（結束、或等著重新加入）
static bool par_emit(job *j, int32_t t) {
    for (int q = 0; q < j->gp.nstop; q++)
        if (j->gp.stop[q] == t) {
            if (close_ok(j)) { j->g.wrap = 2; return par_wrap(j); } // 還在思考就停了：收尾、接著回答（停止 token 不留）
            par_done(j, SM_FIN_STOP);
            return false;
        }
    j->gen[j->got++] = t;
    if (!on_token(&j->g, t)) { par_done(j, SM_FIN_CALLBACK); return false; }
    if (j->got >= j->gp.max_tokens) { par_done(j, SM_FIN_LENGTH); return false; }
    j->last = t;
    if (j->g.wrap) return par_wrap(j);
    return true;
}
// ---- 排程：從實測速度選比較快的做法（不必指定幾路）
//   推測解碼輪流跑（一次一個對話、時間片 SLICE_MS）：總速度用牆鐘實測（rr_rate：一段時間內輪流生成的 token ÷ 經過的時間，
//     含 slot 切換、快照存取、排程本身；分段 prefill 的時間扣掉）。還沒量過時用各對話推測解碼速度的平均估（偏樂觀）
//   一起 decode：總速度 = B / 一步的時間（實測；還沒量過的 B 用 engine 的各組時間估）
// 輪流只在 ≤ SLICE_MAX_N 個對話時考慮（SALMON_PAR_SLICE_MAX；更多時切換成本一定吃掉推測解碼的好處：實測 15 個輪流總共只有約 4 tok/s，
// 一起 decode 約 160 tok/s）；換做法之後至少維持 MODE_HOLD_S 秒（免得來回切）；輪流時每個對話至少跑 MIN_SLICE_MS 才讓出。
// 兩種做法的 greedy 輸出只差捨入（一起 decode 與單獨跑逐位元相同；推測解碼的驗證不是），主要差在快慢；只有一個請求時一定是推測解碼
enum { SLICE_MS = 300, MIN_SLICE_MS = 250, MODE_HOLD_S = 5, PF_AGE_S = 30 };
static int SLICE_MAX_N = 3;
static volatile int par_others; // 單獨跑的時候，另外還有幾個進行中的對話在等（> 0 才切時間片）
static volatile bool par_pfwait; // 有對話在分段 prefill：時間片縮短（prefill 多分一點時間）
static double seg_t0;
static double spec_rate;                 // 推測解碼的實測速度（tok/s，EMA；一段之內，不含切換）
static double rr_rate[SM_PAR_MAX + 1];   // n 個對話輪流推測解碼的實測總速度（tok/s，EMA，牆鐘、含切換）
static double bat_rate[SM_PAR_MAX + 1];  // 一起 decode B 個的實測總速度（tok/s，EMA；兩種一起的做法取快的）
static double pl_rate[SM_PAR_MAX + 1], vs_rate[SM_PAR_MAX + 1], mt_rate[SM_PAR_MAX + 1]; // 一起 decode / 一起推測解碼 / 並發 MTP 各自的實測（tok/s，EMA）
static bool bsw; // 這一步換了一起的做法（一起 decode / 一起推測解碼 / 並發 MTP）：切換的成本（MTP 待重放的步數寫回、第一輪沒有猜測）
                 // 不算進實測速度（以前算進去：剛換過去的那一步拉低 EMA 的起點，一起 decode 量成 B=16 156 tok/s，實際約 198）
static double bat_best(int nb) { // 一起的做法裡最快的
    double r = pl_rate[nb];
    if (vs_rate[nb] > r) r = vs_rate[nb];
    if (mt_rate[nb] > r) r = mt_rate[nb];
    return r;
}
// prefill 與 decode 分時間：有人在分段 prefill、也有人在生成時，一段 prefill 約 PF_SEG_MS（SALMON_PAR_CHUNK_MS，預設 200），
// 兩段之間生成的對話至少跑 max(上一段 prefill 的時間, DEC_MIN_MS)（SALMON_PAR_DECODE_MS，預設 200）→ 生成至少分到一半的時間
// （以前一段 500 ms、之間只給生成 200 ms：有人 prefill 時生成最多 29%，6 個對話時輸出常常整段停住）。沒有人在生成時一段接一段
static double PF_SEG_MS = 200, DEC_MIN_MS = 200;
static double pf_rate;   // prefill 的實測速度（token / ms，EMA；context 越長越慢）：段長與排隊估計用
static double pf_seg_ms; // 上一段分段 prefill 實際花的時間（ms）
static double pf_last;   // 上一段分段 prefill（pf_chunk 或連續批次的 pfstep）結束的時間：兩段之間至少隔 pf_gap_ms
static void st_live(job *j); // /status：生成中的 token 數即時更新（下面）
static double pf_gap_ms(void) { return pf_seg_ms > DEC_MIN_MS ? pf_seg_ms : DEC_MIN_MS; } // 兩段 prefill 之間至少讓生成跑多久
static job *vw[SM_PAR_MAX]; // 等圖片編碼的請求（engine 執行緒；已經離開佇列、還沒選 slot）
static int nvw;
// 單獨跑的途中推進圖片編碼（encoder 只在 poll 時送出下一段，每次最多排兩段；沒有做完的段時只是查一次 event）。
// 回傳 true = 有請求的圖片都好了或失敗了：要讓出，par_loop 才能收進來 / 回報。以前單獨跑時不推進也不讓出，圖片請求要等別人整個生成完
static bool vw_step(void) {
    bool ready = false;
    for (int i = 0; i < nvw; i++) {
        int code = 0;
        ready |= vis_step(vw[i], &code) != 0; // 失敗的：par_loop 再呼叫一次會得到同樣的錯誤，在那裡結束請求
    }
    return ready;
}
static int mem_len(const job *j) { return j->np + j->got + 24; } // 對話現在的長度（還沒算的 prompt 也算；+ engine 配 KV 的餘量）
static int job_cap(const job *j) { // 最多長到幾個 token
    const int c = j->np + (j->gp.max_tokens > 0 ? j->gp.max_tokens : 0) + 24;
    return c < CTX ? c : CTX;
}
static bool solo_cb(void *ctx, int32_t t) { // 要讓出時只設 yield：這一輪的 token 送完才停（模型狀態停在最後一個 token 之前）
    job *j = ctx;
    if (!j->got && !j->st.prompt) j->t1st = sm_now();
    j->gen[j->got++] = t;
    if (!on_token(&j->g, t)) { j->cbstop = true; return false; }
    // 思考到上限：馬上停（同 serial_cb、一起 decode 的 par_emit）。以前是「這一輪送完才停」：推測解碼一輪接受的其餘 token 也送出，
    // 思考超過上限、收尾插入的位置與單獨跑不同（cache_fuzz：開頭相同、第 100 個字元左右開始不同）
    if (j->g.wrap) return false;
    const bool vrdy = vw_step();
    const double ms = (sm_now() - seg_t0) * 1e3;
    if (!j->yflag && atomic_load(&stopping)) j->yflag = true;
    if (!j->yflag && ms >= MIN_SLICE_MS && ((par_others && ms > (par_pfwait ? pf_gap_ms() : SLICE_MS)) || vrdy || q_admit())) j->yflag = true;
    st_live(j);
    return true;
}
static double ema(double o, double x, double w) { return o > 0 ? (1 - w) * o + w * x : x; }
static void pf_rate_note(int n, double ms) { if (n >= 256 && ms > 1) pf_rate = ema(pf_rate, n / ms, 0.3); } // n 個 token 花了 ms
// 單獨跑的長 prompt：每段 prefill 之間，用戶端斷線就停；有進得來的新請求、或等圖片的請求編好了（且這段至少跑了 MIN_SLICE_MS）就讓出。
// 讓出時 engine 在段界記快照（st->pf_done），之後接著算；取消的請求重試時也從這裡接續
static bool solo_pfy(void *ctx) {
    job *j = ctx;
    if (conn_dead(j->c) || atomic_load(&stopping)) return true;
    const bool vrdy = vw_step();
    return (sm_now() - seg_t0) * 1e3 >= MIN_SLICE_MS && (vrdy || q_admit());
}
// 推測解碼跑一段（到結束、有新請求、或時間片用完）。回傳 true = 還沒結束（狀態留在 slot，下次從 prompt + 已生成接續）
// *ng = 這一段生成了幾個 token、*pf = 其中花在 prefill 的 ms（呼叫端量輪流速度用；j 結束後就不能再碰，所以從這裡帶出來）
static bool run_solo(job *j, int *ng_out, double *pf_out) {
    sm_gen g2 = j->gp;
    g2.max_tokens = j->gp.max_tokens - j->got;
    const bool cut = j->glim && j->glim < job_cap(j); // 記憶體只預留到 glim（mem_plan）：這一段最多生成到那裡（engine 照 max_tokens 配 KV），到了當成讓出
    if (cut) g2.max_tokens = j->glim - mem_len(j);
    g2.seed = j->rng;
    j->preempt = j->cbstop = j->yflag = false;
    g2.yield = &j->yflag;
    g2.pf_yield = solo_pfy;
    sm_gen_stats s2;
    const int got0 = j->got;
    const bool first = !j->st.prompt;
    seg_t0 = sm_now();
    if (!vis_set(j, j->sid)) { par_fail(j, 500, j->vmsg); *ng_out = 0; *pf_out = 0; return false; }
    int fin = sm_engine_par_solo(E, j->sid, j->ids, j->np + j->got, &g2, solo_cb, j, &s2);
    if (fin == SM_FIN_CALLBACK && !j->cbstop && j->g.wrap) fin = SM_FIN_YIELD; // 思考到上限停下（solo_cb）：當成讓出，下面插入收尾
    if (cut && fin == SM_FIN_LENGTH) fin = SM_FIN_YIELD;
    double ms = (sm_now() - seg_t0) * 1e3;
    *ng_out = 0;
    *pf_out = 0;
    if (fin == SM_FIN_YIELD && s2.pf_done > 0) { // prompt 還沒算完就讓出：之後分段 prefill 接著算（快照在 pf_done）
        j->pfy = true;
        j->pfx = s2.pf_done;
        j->st.cached = s2.cached;
        j->pfc_ms += ms;
        pfw_add(ms, s2.pf_done - s2.cached);
        pf_rate_note(s2.pf_done - s2.cached, ms);
        *pf_out = ms;
        return true;
    }
    if (first) { // 第一段扣掉 prompt
        j->st.prompt = j->np;
        if (!j->pfy) j->st.cached = s2.cached; // 讓出過：重用的是第一次的（之後從自己的快照接續不算）
        j->st.prefill_ms = (sm_now() - j->t0) * 1e3 - (ms - s2.prefill_ms); // 收進來到 prompt 算完的牆鐘
        j->tg0 = j->t0 + j->st.prefill_ms / 1e3; // 第一個 token 的時間：生成時間（gen_ms = 結束 − tg0）不含 prompt（同其他路徑）
        j->pfc_ms += s2.prefill_ms;
        pfw_add(s2.prefill_ms, j->np - (j->pfy ? j->pfx : s2.cached));
        if (!j->pfy) pf_rate_note(j->np - s2.cached, s2.prefill_ms);
        ms -= s2.prefill_ms;
        *pf_out = s2.prefill_ms;
    }
    // 之後每段開頭從快照接續的部分是切換成本：不扣（輪流的實測速度要含它）
    const int ng = j->got - got0;
    *ng_out = ng;
    if (ng >= 8 && ms > 1) { j->srate = ema(j->srate, ng * 1e3 / ms, 0.5); spec_rate = ema(spec_rate, ng * 1e3 / ms, 0.3); }
    j->st.rounds += s2.rounds;
    j->st.accepted += s2.accepted;
    j->st.ngram_rounds += s2.ngram_rounds;
    j->base = j->np + j->got; // generate_ex 結束時記了快照（不一定到最後一個 token，par_prefill / par_solo 會找能用的）
    j->rng = j->rng * 6364136223846793005ull + 1442695040888963407ull;
    if (fin == SM_FIN_STOP && close_ok(j)) j->g.wrap = 2; // 還在思考就停了：收尾、接著回答（停止 token 不在 gen 裡）
    if (j->g.wrap && (fin == SM_FIN_YIELD || fin == SM_FIN_STOP)) { // 下一段從 prompt + 已生成 + 收尾接續（快照在 generate_ex 結束時記了）
        const bool injected = wrap_inject(j);
        j->base = j->np + j->got; // 同 par_wrap：插入的 token 還沒進模型，取消時不能記進快照
        if (fin == SM_FIN_YIELD || injected) {
            if (j->g.hit || conn_dead(j->c)) { par_done(j, SM_FIN_CALLBACK); return false; }
            if (j->got >= j->gp.max_tokens) { par_done(j, SM_FIN_LENGTH); return false; }
            return true;
        }
    }
    if (fin == SM_FIN_ERROR) { par_fail(j, 500, srv_eng_err(j->sid, "inference engine error (solo decode)")); return false; }
    if (fin != SM_FIN_YIELD) { par_done(j, fin); return false; }
    if (j->got >= j->gp.max_tokens) { par_done(j, SM_FIN_LENGTH); return false; }
    return true;
}
// 加入一起 decode：從快照接續 prompt + 已生成的部分，取第一個 token（之後每步餵 j->last）
static bool join_batch(job *j) {
    int cached = 0;
    const double tj = sm_now();
    sm_engine_par_persist(E, j->gp.persist, j->gp.npersist);
    int done = 0;
    int32_t t = 0;
    if (!vis_set(j, j->sid)) { par_fail(j, 500, j->vmsg); return false; }
    const bool ok = sm_engine_par_prefill_tok(E, j->sid, j->ids, j->np + j->got, 0, &done, &cached, &j->gp, &j->rng, &t);
    pfw_add((sm_now() - tj) * 1e3, ok ? j->np + j->got - cached : 0);
    j->base = j->np + j->got;
    if (!ok) { par_fail(j, 500, srv_eng_err(j->sid, "inference engine error (prefill)")); return false; }
    if (!j->st.prompt) {
        j->st.prompt = j->np;
        j->st.cached = cached;
        j->st.prefill_ms = (sm_now() - j->t0) * 1e3;
        j->tg0 = sm_now();
        j->pfc_ms += (j->tg0 - tj) * 1e3;
        pf_rate_note(j->np - cached, (j->tg0 - tj) * 1e3);
    }
    j->inb = true;
    j->hasd = false;
    return par_emit(j, t);
}
// ---- 合併同時在 prefill、前綴相同的 prompt（coalescing）
// Claude Code 一次派出好幾個同一種 subagent：工具、system、開頭的 system-reminder 都相同（約 14K token），只差任務文字。
// 它們同時進來時誰都還沒算完那段前綴，以前每個都自己從頭算一次（實測 11 個各等 40–117 秒、重用 0）。
// 現在：B 與一個「進度比較前面」的 A 共用至少 COAL_MIN（SALMON_COAL_MIN，預設 2048；0 = 關）個 token 時，B 先不算，
// 等 A 算到交接點（共用前綴往下對齊到 64 的倍數）；A 的分段在交接點停下並記快照（sm_engine_par_snapat），
// 之後 B 的下一段由 par_prefill_to 的 xs_copy 從 A 的 slot 複製那段前綴（KV 前 L 列只由這些 token 決定、快照在合法的分段點：
// 與自己從頭算逐位元相同），只算自己的後綴。10 個相同的 14K 前綴 ≈ 1 × 14K + 10 × 後綴。
// 排程：等著的 B 不排 prefill；A 算到交接點之後，B 先跑（複製）、A 暫停到它的 B 都複製完（A 往後的檢查點不會把交接快照擠掉）。
// 不會卡死：只跟「進度（prog，同進度時 id 小的）比自己前面」的，順序固定 → 沒有環；A 被取消 / 結束 → B 下一輪重新選（或自己算）；
// 交接快照不在了（被擠掉）→ xs_copy 找不到就照常從頭算（coal_done：只跟一次，不會來回）
static int COAL_MIN = 2048;
static long long st_coal, st_coal_n; // /status：從領頭的請求複製的 token 數、跟過的請求數
static int coal_prog(const job *j) { return j->pfd > j->pfx ? j->pfd : j->pfx; } // prompt 算到哪（單獨跑讓出的進度也算）
static bool coal_ahead(const job *a, const job *b) { // a 排在 b 前面（嚴格的全序：進度多的、同進度時 id 小的）
    const int pa = coal_prog(a), pb = coal_prog(b);
    return pa > pb || (pa == pb && a->id < b->id);
}
static int coal_lcp(job *a, job *b) { // 共用前綴長度（記在兩邊，同一對只比一次）
    for (int i = 0; i < a->ncl; i++) if (a->cl_id[i] == b->id) return a->cl_n[i];
    const int l = lcp(a->ids, a->np, b->ids, b->np);
    job *jj[2] = {a, b};
    for (int k = 0; k < 2; k++) {
        job *x = jj[k];
        if (x->ncl >= SM_PAR_MAX) x->ncl = 0; // 滿了：重新記（id 不會重複，舊的只是用不到）
        x->cl_id[x->ncl] = k ? a->id : b->id;
        x->cl_n[x->ncl++] = l;
    }
    return l;
}
static job *coal_find(job **act, int na, int id) {
    for (int i = 0; i < na; i++) if (act[i]->id == id) return act[i];
    return NULL;
}
static bool coal_waiting(const job *j) { return j->lead && !j->coal_copy; }
static int coal_have(job *j) { // 開始 prefill 時能直接還原到哪（問一次就記住）
    if (!j->have_ok) {
        j->have = j->nvi ? 0 : sm_engine_par_have(E, j->sid, j->ids, j->np);
        j->have_ok = true;
    }
    return j->have;
}
// 自己開始算之前 prompt 會到哪：已經算 / 讓出的進度；還沒開始的會先還原快取的前綴；在等領頭的會複製到交接點。
// 跟隨的請求在這之內的前綴不必等別人；領頭的交接點在這之內就不會停在那裡記快照（從更後面還原或複製過去）
static int coal_from(job *j) {
    int p = coal_prog(j);
    if (!j->pfd && !j->cbs && coal_have(j) > p) p = j->have;
    if (coal_waiting(j) && j->lead_at > p) p = j->lead_at;
    return p;
}
// 每輪排 prefill 之前：決定誰跟誰、誰可以複製了，並算出每個領頭的要停下來記快照的交接點
static void coal_plan(job **act, int na) {
    for (int i = 0; i < na; i++) act[i]->ncoal_pts = 0;
    if (COAL_MIN <= 0) return;
    for (int i = 0; i < na; i++) {
        job *j = act[i];
        if (!j->pfing) { j->lead = 0; j->coal_copy = false; continue; }
        if (j->coal_copy) continue; // 等著複製（下一段）
        if (j->lead) {
            job *L = coal_find(act, na, j->lead);
            if (L && L->pfing && coal_prog(L) + 64 <= j->lead_at && coal_from(L) + 64 <= j->lead_at) continue; // 領頭的還沒到交接點：繼續等
            if (L && L->pfing && coal_prog(L) + 64 <= j->lead_at) { // 領頭的不會自己算過交接點（後來也在等別人、或會從更後面還原）：不等了
                fprintf(stderr, "[par] #%d：#%d 不會停在交接點 %d，不等了\n", j->id, j->lead, j->lead_at);
                j->lead = 0;
            } else if (L) { // 到了（或已經算完整個 prompt）：下一段複製
                // 領頭的剛好停在交接點附近（≤ 交接點的段尾）但沒有那裡的快照時補記（已經有就直接回傳）
                if (L->pfing && L->pfd > 0 && L->pfd <= j->lead_at) sm_engine_par_snap(E, L->sid);
                j->coal_copy = true;
                j->coal_done = true;
                continue;
            } else {
                fprintf(stderr, "[par] #%d 等的 #%d 不在了（取消或結束）：重新找\n", j->id, j->lead);
                j->lead = 0;
            }
        }
        if (j->coal_done) continue;
        job *best = NULL;
        int bs = 0;
        for (int k = 0; k < na; k++) {
            job *L = act[k];
            if (L == j || !L->pfing || !coal_ahead(L, j)) continue;
            int sh = coal_lcp(j, L);
            if (sh > j->np - 1) sh = j->np - 1; // 至少留最後一個 token 自己算（要它的 logits）
            sh = sh / 64 * 64;
            // 省不了多少（自己快取的前綴也算：以前不算，快取了 87K 的 prompt 等別人算到 27K、白等 91 秒）
            if (sh < COAL_MIN || sh < coal_from(j) + COAL_MIN) continue;
            // 已經過了交接點、或不會自己算過交接點（從更後面的快照還原、或自己也在等著複製到更後面）：那裡沒有快照，不用等，
            // xs_copy 有什麼就用什麼（以前會跟：等到領頭的跳過交接點才發現「交接快照不在了」，白等 96 秒）
            if (coal_from(L) + 64 > sh) continue;
            if (!best || sh > bs || (sh == bs && coal_ahead(L, best))) { best = L; bs = sh; }
        }
        if (best) {
            j->lead = best->id;
            j->lead_at = bs;
            fprintf(stderr, "[par] #%d 與 #%d 共用前綴 %d 個 token（prompt %d / %d）：等 #%d 算到那裡再複製，不重算\n", j->id, best->id, bs, j->np,
                    best->np, best->id);
        }
    }
    for (int i = 0; i < na; i++) { // 領頭的交接點：還沒到的、由小到大、不重複，最多 SM_PAR_SNAPAT_MAX 個
        job *f = act[i];
        if (!coal_waiting(f)) continue;
        job *L = coal_find(act, na, f->lead);
        if (!L || f->lead_at <= coal_prog(L)) continue;
        int k = 0;
        while (k < L->ncoal_pts && L->coal_pts[k] < f->lead_at) k++;
        if (k < L->ncoal_pts && L->coal_pts[k] == f->lead_at) continue;
        if (L->ncoal_pts == SM_PAR_SNAPAT_MAX) { if (k == SM_PAR_SNAPAT_MAX) continue; L->ncoal_pts--; } // 滿了：丟最遠的
        memmove(&L->coal_pts[k + 1], &L->coal_pts[k], sizeof(int) * (size_t)(L->ncoal_pts - k));
        L->coal_pts[k] = f->lead_at;
        L->ncoal_pts++;
    }
}
// 領頭的暫停：有跟它的請求等著複製（先讓它們複製，免得往後的檢查點把交接快照擠掉）
static bool coal_held(const job *L, job **act, int na) {
    for (int i = 0; i < na; i++) if (act[i]->lead == L->id && act[i]->coal_copy) return true;
    return false;
}
// 選這一輪要 prefill 的：等著複製的先（最早來的）；否則剩最少的先算（短的新請求不必等長的算完），
// 等超過 PF_AGE_S 秒的最舊的每隔一段輪到一次（不會一直被插隊；領頭的年紀算它和跟它的請求裡最早的）。
// 等著領頭的、暫停中的領頭不選。沒有可以算的回傳 NULL
static job *pf_pick(job **act, int na, double now) {
    job *pj = NULL, *old = NULL, *cp = NULL;
    double ot = 0;
    for (int i = 0; i < na; i++) {
        job *j = act[i];
        if (!j->pfing) continue;
        if (j->coal_copy) { if (!cp || j->t0 < cp->t0) cp = j; continue; }
        if (coal_waiting(j) || coal_held(j, act, na)) continue;
        if (!pj || j->np - j->pfd < pj->np - pj->pfd) pj = j;
        double t = j->t0;
        for (int k = 0; k < na; k++) if (act[k]->lead == j->id && act[k]->t0 < t) t = act[k]->t0;
        if (now - t > PF_AGE_S && (!old || t < ot)) { old = j; ot = t; }
    }
    if (cp) return cp;
    static bool age_turn;
    if (old && old != pj && (age_turn = !age_turn)) pj = old;
    return pj;
}
// 跟隨的請求複製完（pf_chunk 之後）：記數字、清掉跟隨狀態
static void coal_after(job *j, int copied) {
    if (copied > 0) {
        __atomic_fetch_add(&st_coal, copied, __ATOMIC_RELAXED);
        __atomic_fetch_add(&st_coal_n, 1, __ATOMIC_RELAXED);
        fprintf(stderr, "[par] #%d 跟著 #%d：複製共用前綴 %d 個 token（交接點 %d），只算後綴 %d 個\n", j->id, j->lead, copied, j->lead_at, j->np - copied);
    } else fprintf(stderr, "[par] #%d：#%d 的交接快照不在了，照常 prefill\n", j->id, j->lead);
    j->lead = 0;
    j->coal_copy = false;
}
// 分段 prefill 一段：段長照實測速度調成約 PF_SEG_MS（SALMON_PAR_CHUNK_MS，預設 200 ms：其他對話最多停這麼久），64 的倍數、256…8192 個 token
// （engine 再對齊到 GDN 分塊與檢查點）；整段算完就取第一個 token、進入一起 decode。回傳 false = 這個請求結束了
static bool pf_chunk(job *j) {
    int ch = pf_rate > 0 ? (int)(pf_rate * PF_SEG_MS) / 64 * 64 : 256;
    ch = ch < 256 ? 256 : ch > 8192 ? 8192 : ch;
    const bool copy = j->coal_copy;
    if (copy) { // 領頭的算到交接點了：pfd 歸零 → par_prefill_to 重新找快照，xs_copy 從它的 slot 複製最長的可用前綴
        if (j->pfd > 0) sm_engine_par_snap(E, j->sid); // 自己已經算的部分先記快照（複製不成時從這裡接）
        j->pfd = 0;
    }
    int cached = 0;
    const bool first = j->pfd == 0;
    const int d0 = j->pfd;
    const double t = sm_now();
    sm_engine_par_persist(E, j->gp.persist, j->gp.npersist);
    sm_engine_par_snapat(E, j->coal_pts, j->ncoal_pts); // 當領頭時：段尾停在交接點、記快照
    int32_t tk = 0;
    if (!vis_set(j, j->sid)) { par_fail(j, 500, j->vmsg); return false; }
    const bool ok = sm_engine_par_prefill_tok(E, j->sid, j->ids, j->np, ch, &j->pfd, &cached, &j->gp, &j->rng, &tk);
    if (copy) coal_after(j, ok ? sm_engine_par_copied(E) : 0);
    const double dt = (sm_now() - t) * 1e3;
    j->pfc_ms += dt;
    pfw_add(dt, ok ? j->pfd - (first ? cached : d0) : 0);
    pf_seg_ms = dt;
    if (ok) pf_rate_note(j->pfd - (first ? cached : d0), dt);
    if (!ok) { par_fail(j, 500, srv_eng_err(j->sid, "inference engine error (chunked prefill)")); return false; }
    if (first && !j->pfy) j->st.cached = cached;
    if (j->pfd < j->np) return true;
    j->pfing = false;
    j->base = j->np;
    j->st.prompt = j->np;
    j->st.prefill_ms = (sm_now() - j->t0) * 1e3;
    j->tg0 = sm_now();
    j->inb = true;
    j->hasd = false;
    return par_emit(j, tk);
}
// ---- 連續批次（W45；SALMON_PAR_CB=0 關掉）：分段 prefill 不再與 decode 輪流：每輪一次多序列 kpf forward（sm_engine_par_pfstep：
// 剩最少的 prompt 先排，合計 ≤ kpf_budget 個 token）＋ 一步一起 decode，decode 不會因為別人的 prompt 停住；新請求隨時加入、
// 算完 prompt 就從下一輪起一起 decode。前綴合併（coal_plan）牽涉到的請求照舊走 pf_chunk
static int CB = 1, KPF; // KPF：kpf 一段最多幾個 token（sm_engine_par_pf_max）
// kpf 每輪 prefill 的 token 數（wait：等著 prefill 的 token 數）：
// - 只有一個 prompt、沒有人在 decode：整段（KPF：每次 forward 固定讀一遍權重，段越大越快）
// - KPF_DEC 個以上在 decode：KPF_MIX（decode 每輪停 ≤ 約 0.75 秒）
// - 其他（好幾個 prompt、decode 的人少）：√(KPF_C × wait)，介於 KPF_MIX 與 KPF。每輪的固定成本（讀一遍權重＋中間那步 decode，
//   約 KPF_C 個 token 的時間）攤給等著的 prompt：一樣長的 prompt 平均完成時間最小的每輪 token 數；等的少時就是 KPF_MIX
// 有人在 decode 時，兩段之間 decode 至少跑 pf_gap_ms（同 pf_chunk）→ 生成至少分到一半的時間（par_loop）。段長不照 PF_SEG_MS 縮短：
// 一次 kpf forward 不論段長都要讀一遍權重（實測 384 個 token 約 175 ms），90K 的 prompt 一段 200 ms 時 prefill 慢 1.9 倍
// （TTFT 105 s vs 55 s），decode 也沒有比較快
enum { KPF_MIX = 2048, KPF_DEC = 8, KPF_C = 500 };
static int kpf_budget(int nb, int nc, long wait) {
    const int lo = KPF > KPF_MIX ? KPF_MIX : KPF;
    if (!nb && nc <= 1) return KPF;
    if (nb >= KPF_DEC) return lo;
    const int t = (int)sqrt((double)KPF_C * (double)wait);
    return t < lo ? lo : t > KPF ? KPF : t;
}
static bool MTP; // 並發 MTP 能用（main 在任何 prefill 之前載入 drafter：之後的 prefill 才會順便餵 MTP 的 KV）
// 並發 MTP（≤ MTP_MAX 個對話，與一起 decode 照實測選快的）：≤ 8 個對話時驗證走 exact 路徑，greedy 輸出與單獨跑逐位元相同；
// 更多時驗證走 tensor core，對單獨跑的偏離與一起 decode（超過 8 列也走 tensor core）相當（16 / 32 個不同的 prompt：
// B = 16 逐項相同，B = 32 不合格的對話數相同、KL 較低）
enum { MTP_MAX = SM_PAR_MAX };
static bool cb_ok(const job *j) { return CB && j->pfing && !j->lead && !j->coal_copy && !j->ncoal_pts; }
// 閒著時進來的請求（q_mu 拿著）：同一波一起送來的（實測 8、16 個間隔幾 ms）一起收，prompt 才會在同一次 kpf forward 裡 prefill
// （以前第一個單獨 prefill，其他的在佇列等它算完：N=8 時各等約 0.43 秒）。BURST_GAP_MS 內沒有新的、要算的 prompt 夠一段 kpf、
// 到並發上限、或等滿 BURST_MS 就開始（只有一個請求時多等 BURST_GAP_MS）
enum { BURST_GAP_MS = 4, BURST_MS = 25 };
static void burst_wait(void) {
    const double t0 = sm_now();
    for (;;) {
        int n = 0, nt = 0;
        for (const job *j = q_head; j; j = j->next) { n++; nt += j->est_new; }
        if (n >= PAR || nt >= kpf_budget(0, n, 0) || (sm_now() - t0) * 1e3 >= BURST_MS) return;
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += BURST_GAP_MS * 1000000L;
        if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
        const int n0 = q_len;
        pthread_cond_timedwait(&q_cv, &q_mu, &ts);
        if (q_len == n0) return;
    }
}
// prompt 算完（pfstep 或 pf_begin 的續接）：同 pf_chunk 的收尾，送出第一個 token（t，engine 在裝置上取樣的）、進入一起 decode。
// 回傳 false = 這個請求結束了
static bool cb_finish(job *j, int32_t t) {
    j->pfing = false;
    j->cbs = false;
    j->base = j->np;
    j->st.prompt = j->np;
    j->st.prefill_ms = (sm_now() - j->t0) * 1e3;
    j->tg0 = sm_now();
    j->inb = true;
    j->hasd = false;
    return par_emit(j, t);
}
// 開始 prefill（還原快取的前綴）。回傳 false = 這個請求結束了
static bool cb_begin(job *j) {
    int cached = 0;
    int32_t t = 0;
    sm_engine_par_persist(E, j->gp.persist, j->gp.npersist);
    sm_engine_par_snapat(E, NULL, 0);
    if (!vis_set(j, j->sid)) { par_fail(j, 500, j->vmsg); return false; }
    const int r = sm_engine_par_pf_begin(E, j->sid, j->ids, j->np, &j->pfd, &cached, &j->gp, &j->rng, &t);
    if (r < 0) { par_fail(j, 500, srv_eng_err(j->sid, "inference engine error (prefill)")); return false; }
    if (!j->pfy) j->st.cached = cached;
    j->cbs = true;
    return r == 1 ? cb_finish(j, t) : true;
}
static int cb_cmp(const void *a, const void *b) {
    const job *x = *(job *const *)a, *y = *(job *const *)b;
    const int rx = x->np - x->pfd, ry = y->np - y->pfd;
    return rx != ry ? (rx > ry) - (rx < ry) : (x->id > y->id) - (x->id < y->id);
}
// 連續批次的一段 prefill（act 裡 cb 中的 prompt 合成一次多序列 kpf forward，剩最少的先）：算完 prompt 的送出第一個 token、
// 進入一起 decode；結束 / 失敗的從 act 拿掉。nb = 這段之後要 decode 的對話數（段長，kpf_budget）。回傳花的時間（ms）
static double cb_step(job **act, int *na, int nb, bool prof) {
    const double t0 = sm_now();
    job *cj[SM_PAR_MAX];
    int nc = 0;
    for (int i = 0; i < *na; i++) if (cb_ok(act[i]) && act[i]->cbs) cj[nc++] = act[i];
    qsort(cj, (size_t)nc, sizeof cj[0], cb_cmp);
    sm_pfseg sg[SM_PAR_MAX];
    long wt = 0; // 等著 prefill 的 token 數
    for (int i = 0; i < nc; i++) {
        sg[i] = (sm_pfseg){cj[i]->sid, cj[i]->ids, cj[i]->np, cj[i]->pfd, &cj[i]->gp, &cj[i]->rng, 0};
        wt += cj[i]->np - cj[i]->pfd;
    }
    double gms = 0;
    const int ptok = sm_engine_par_pfstep(E, sg, nc, kpf_budget(nb, nc, wt), &gms);
    const double cdt = (sm_now() - t0) * 1e3;
    pfw_add(cdt, ptok);
    for (int i = 0; i < nc; i++) {
        job *j = cj[i];
        bool alive = true;
        if (ptok < 0 || sg[i].done < 0) { par_fail(j, 500, srv_eng_err(j->sid, "inference engine error (batched prefill)")); alive = false; }
        else if (sg[i].done != j->pfd) {
            j->pfd = sg[i].done;
            j->pfc_ms += cdt;
            if (sg[i].done == j->np) alive = cb_finish(j, sg[i].tok);
        }
        if (alive) continue;
        int keep = 0;
        for (int q = 0; q < *na; q++) if (act[q] != j) act[keep++] = act[q];
        *na = keep;
    }
    if (ptok > 0) pf_rate_note(ptok, cdt);
    pf_last = sm_now();
    pf_seg_ms = cdt;
    if (prof) fprintf(stderr, "[cb] prefill %d 個 token（%d 個 prompt 在等）：%.1f ms（GPU %.1f）；decode %d 列\n", ptok, nc, cdt, gms, nb);
    return cdt;
}
// 離開一起 decode：記快照（最後送出、還沒餵的 token 留給下一段當 prompt 結尾）
static void leave_batch(job *j) {
    if (j->mtk) { sm_engine_par_mtp_keep(E, j->sid, j->mtk); j->mtk = 0; }
    sm_engine_par_finish(E, j->sid, j->ids + j->base, j->np + j->got - j->base);
    j->inb = false;
    j->hasd = false;
}
// ---- 一起推測解碼（實驗，SALMON_PAR_VSPEC=1；GGUF + DFlash2）：每個對話用自己的 DFlash2 猜一塊，2…VS_MAX 個對話時共 ≤ 8 列一起驗證。
// 實測與一起 decode 差不多快（多驗證一列約 3 ms、猜中率約 70%，加上每輪猜測 / 接受的成本），所以預設關
static int VS_MAX = 3; // 4 個以上一起 decode 已經夠快（實測推測解碼不會更快）
static double vs_conf = 0.8; // 猜測的信心低於這個就截斷（同單獨推測解碼的 SALMON_DF_CONF）
// 後綴猜測（同 sm_engine_generate_ex 的 prompt lookup）：最近 3 個 token 在前文出現過時，提出前文接在後面的（最多 7 個）。
// 回傳個數，*mlen = 匹配長度
static int suffix_draft(const int32_t *seq, int ns, int32_t *sf, int *mlen) {
    int best_i = -1, best_m = 0, ks = 0;
    if (ns >= 4)
        for (int i = ns - 2; i >= 2 && best_m < 32; i--) {
            if (seq[i] != seq[ns - 1] || seq[i - 1] != seq[ns - 2] || seq[i - 2] != seq[ns - 3]) continue;
            int m = 3;
            while (m < 32 && i - m >= 0 && seq[i - m] == seq[ns - 1 - m]) m++;
            if (m > best_m) { best_m = m; best_i = i; }
            if (best_m >= 8) break;
        }
    if (best_i >= 0) while (ks < 7 && best_i + 1 + ks < ns) { sf[ks] = seq[best_i + 1 + ks]; ks++; }
    *mlen = best_m;
    return ks;
}
// 一輪：沒有猜測的先猜 → 依信心分配列數 → 驗證 → 接受判定 → 狀態寫回並猜下一塊 → 送出 token。回傳還活著的放進 out
static int vspec_round(job **bj, int nb, job **out) {
    int sids[8], need[8], nn = 0, n[8], nd[8], cl[8];
    int32_t anc[8], dr[8][8], toks[8];
    float pp[8][8];
    for (int i = 0; i < nb; i++) if (!bj[i]->hasd) { need[nn] = bj[i]->sid; anc[nn++] = bj[i]->last; }
    if (nn && sm_engine_par_vdraft(E, need, anc, nn)) return -1;
    int rows = nb;
    for (int i = 0; i < nb; i++) {
        bj[i]->hasd = true;
        sids[i] = bj[i]->sid;
        const int m = sm_engine_par_draft(E, sids[i], dr[i], pp[i]);
        int k = 0;
        while (k < m && k < 7 && (k == 0 || pp[i][k] >= vs_conf)) k++;
        // 後綴：照抄（匹配 ≥ 20 且給得出 7 個）、或比 DFlash2 長且（匹配 ≥ 8、DFlash2 沒把握、或第一個一致）時改用（同單獨推測解碼）
        int32_t sf[8];
        int ml = 0;
        const int ks = suffix_draft(bj[i]->ids, bj[i]->np + bj[i]->got, sf, &ml);
        bool agree = true;
        for (int q = 0; q < k && agree; q++) agree = sf[q] == dr[i][q];
        const bool copy = ks == 7 && ml >= 20 && (k < 7 || agree);
        if (ks >= 2 && (copy || (ks > k && (ml >= 8 || k < 2 || sf[0] == dr[i][0])))) { memcpy(dr[i], sf, sizeof(int32_t) * (size_t)ks); k = ks; }
        cl[i] = k;
        nd[i] = 0;
    }
    for (bool more = true; more && rows < 8;) { // 輪流加一列，給還有把握的猜測
        more = false;
        for (int i = 0; i < nb && rows < 8; i++) if (nd[i] < cl[i]) { nd[i]++; rows++; more = true; }
    }
    int r = 0;
    for (int i = 0; i < nb; i++) {
        n[i] = 1 + nd[i];
        toks[r++] = bj[i]->last;
        for (int t = 0; t < nd[i]; t++) toks[r++] = dr[i][t];
    }
    const double t0 = sm_now();
    double gms = 0;
    const float *lg = sm_engine_par_vstep(E, sids, n, toks, nb, &gms);
    if (!lg) return -1;
    int acc[8], r0[8];
    int32_t nx[8];
    for (int i = 0, q = 0; i < nb; i++) { r0[i] = q; q += n[i]; }
    int *accp = acc, *r0p = r0, *ndp = nd;
    int32_t *nxp = nx, (*drp)[8] = dr;
    job **bjp = bj;
    #pragma omp parallel for schedule(dynamic, 1) // dispatch_apply → OpenMP
    for (int i = 0; i < nb; i++)
        accp[i] = sm_engine_spec_accept(lg + (size_t)r0p[i] * SM_VOCAB, drp[i], ndp[i], &bjp[i]->gp, &bjp[i]->rng, &nxp[i]);
    if (sm_engine_par_vaccept(E, acc, nx)) return -1;
    const double dt = (sm_now() - t0) * 1e3;
    int ntok = 0, no = 0;
    for (int i = 0; i < nb; i++) ntok += acc[i] + 1;
    if (dt > 0 && !bsw) vs_rate[nb] = ema(vs_rate[nb], ntok * 1e3 / dt, 0.1);
    bat_rate[nb] = bat_best(nb);
    static int prof = -1;
    if (prof < 0) prof = getenv("SALMON_PAR_PROF") != NULL;
    if (prof) { static int c = 0; if (++c % 20 == 0) fprintf(stderr, "[parv] B=%d %d 列：%.1f ms、%d 個 token（%.0f tok/s，GPU 驗證 %.1f ms）\n", nb, r, dt, ntok, ntok * 1e3 / dt, gms); }
    for (int i = 0; i < nb; i++) {
        job *j = bj[i];
        if (sm_engine_par_bad(E, j->sid)) { par_fail(j, 500, NF_MSG); continue; }
        j->brounds++;
        j->bacc += acc[i];
        bool alive = true;
        for (int t = 0; t < acc[i] && alive; t++) alive = par_emit(j, dr[i][t]);
        if (alive) alive = par_emit(j, nx[i]);
        if (alive && j->np + j->got + 10 >= CTX) { par_done(j, SM_FIN_CTX); alive = false; }
        if (alive) out[no++] = j;
    }
    return no;
}
// 並發 MTP 推測解碼一輪（sm_engine_par_mtp，Qwen4）：每個對話送出這輪產生的 1…8 個 token。中途停下的（停止 token、上限、
// 思考收尾、斷線）在 par_done / leave_batch 先把 engine 的狀態退回到停下的地方（j->mtk）。回傳還在 batch 的個數（−1 = engine 失敗）
static int mtp_round(job **bj, int nb, job **out) {
    int sids[SM_PAR_MAX], n[SM_PAR_MAX];
    int32_t toks[SM_PAR_MAX], o[SM_PAR_MAX][8];
    const sm_gen *g[SM_PAR_MAX];
    unsigned long long *rg[SM_PAR_MAX];
    for (int i = 0; i < nb; i++) {
        sids[i] = bj[i]->sid;
        toks[i] = bj[i]->last;
        g[i] = &bj[i]->gp;
        rg[i] = &bj[i]->rng;
    }
    const double t0 = sm_now();
    double gms = 0;
    if (sm_engine_par_mtp(E, sids, toks, nb, g, rg, o, n, &gms)) return -1;
    const double dt = (sm_now() - t0) * 1e3;
    int ntok = 0, no = 0;
    for (int i = 0; i < nb; i++) ntok += n[i];
    if (dt > 0 && !bsw) mt_rate[nb] = ema(mt_rate[nb], ntok * 1e3 / dt, 0.1);
    bat_rate[nb] = bat_best(nb);
    static int prof = -1;
    if (prof < 0) prof = getenv("SALMON_PAR_PROF") != NULL;
    if (prof) { static int c = 0; if (++c % 50 == 0) fprintf(stderr, "[parm] B=%d：%.1f ms（GPU %.1f）、%d 個 token（%.0f tok/s；一起 decode %.0f tok/s）\n", nb, dt, gms, ntok, ntok * 1e3 / dt, pl_rate[nb]); }
    for (int i = 0; i < nb; i++) {
        job *j = bj[i];
        if (!n[i]) { par_fail(j, 500, NF_MSG); continue; }
        j->brounds++; // 這輪送出 n[i] 個：1 個驗證出來的 + n[i] − 1 個接受的猜測
        j->bacc += n[i] - 1;
        bool alive = true;
        for (int k = 0; k < n[i] && alive; k++) {
            j->mtk = k + 1;
            alive = par_emit(j, o[i][k]);
        }
        if (!alive) continue; // 結束的不能再碰（連線執行緒會釋放）；思考收尾的已經離開 batch（mtk 歸零了）
        j->mtk = 0;
        if (j->np + j->got + 10 >= CTX) { par_done(j, SM_FIN_CTX); continue; }
        out[no++] = j;
    }
    return no;
}
// 一起的兩種做法選快的：ar / pr = 另一種（一起推測解碼 / 並發 MTP）與一起 decode 各個 B 的實測；差不到 5% 不換。
// 這個 B 還有一邊沒量過時，照最近的、兩邊都量過的 B 的比例選（都沒有時先用另一種）。每個 B 的第 8–15 輪與之後每 300 輪的
// 最後 8 輪試沒選的那一邊（內容變了也跟得上）。以前每個新的 B 都先用另一種 30 輪：並發 MTP 在 B 大時比較慢，
// 64 個對話的前 30 輪都走慢的。cnt / cur：這個 B 的輪數與目前的選擇
static bool pick_alt(int nb, const double *ar, const double *pr, int *cnt, int *cur, const char *name) {
    const int n = (*cnt)++, c = n % 300;
    double a = ar[nb], p = pr[nb];
    int k = nb;
    if (a <= 0 || p <= 0) {
        k = 0;
        for (int d = 1; !k && d < SM_PAR_MAX; d++) {
            if (nb - d >= 1 && ar[nb - d] > 0 && pr[nb - d] > 0) k = nb - d;
            else if (nb + d <= SM_PAR_MAX && ar[nb + d] > 0 && pr[nb + d] > 0) k = nb + d;
        }
        a = k ? ar[k] : 1;
        p = k ? pr[k] : 0;
    }
    const bool best = *cur ? a > p * 0.95 : a > p * 1.05;
    if ((n >= 8 && n < 16) || c >= 292) return !best;
    if (best != (bool)*cur && k) fprintf(stderr, "[par] %d 個對話：改成%s（%s%.0f vs %.0f tok/s）\n", nb, best ? name : "一起 decode",
                                         k == nb ? "" : k < nb ? "照少一點的對話數：" : "照多一點的對話數：", a, p);
    *cur = best;
    return best;
}
// 這 n 個對話：輪流推測解碼比一起 decode 快嗎（cur = 目前的做法，差不多時不換，免得來回切）
// ---- 記憶體保護：slot（KV、狀態、快照）合計不超過 SLOT_BUDGET；系統可用記憶體低於 SALMON_MEM_LEVEL_MIN 時再縮小 / 放掉閒置的
// （調校值各後端一份：engine.h 的 sm_mem_tune）
static size_t SLOT_CAP;    // SLOT_BUDGET 的上限（SALMON_SLOT_MEM_GB 或「實體 − 權重 − reserve_gb」）：單獨一個請求超過這個才回 400
static size_t SLOT_BUDGET; // 現在的預算；sm_engine_mem.grow > 0 的後端由 budget_update 隨系統可用記憶體重算
static size_t st_mem; // /status：slot 目前佔的記憶體（mem_guard 更新）
// 系統記憶體：可用記憶體 %（-1 = 讀不到）、已用 swap（GB）
static int mem_level(void) { return plat_mem_level(); }
static double swap_used_gb(void) { return plat_swap_used_gb(); }
// 可用記憶體低於 MEM_LEVEL_MIN %（SALMON_MEM_LEVEL_MIN，預設 sm_engine_mem.level_min）就每秒多放一組閒置的 slot
static int MEM_LEVEL_MIN;
// slot 用滿時系統可用記憶體還要在 MEM_LEVEL_MIN + level_pad % 之上：slot 最多可以佔多少（現在佔的、已經放掉只等寫進 SSD 的都算回可用的；
// 後者還沒寫完就要配新的時，engine 會等它）。讀不到時 pm->total = 0
static double mem_room(plat_mem *pm) {
    if (!plat_meminfo(pm)) pm->total = 0;
    if (!pm->total) return 0;
    return (double)pm->avail + (double)sm_engine_par_mem(E) + (double)sm_engine_ssd_held(E) - (double)pm->total * (MEM_LEVEL_MIN + sm_engine_mem.level_pad) / 100;
}
// 依現在的可用記憶體重算 SLOT_BUDGET（每秒一次；now = 馬上）：別人占著時變小、放掉之後自己恢復，不必重啟。差 1 GB 以上才寫 log
static void budget_update(bool now) {
    static double last, logged = -1;
    if (!sm_engine_mem.grow || (!now && sm_now() - last < 1)) return;
    last = sm_now();
    plat_mem pm = {0};
    double b = mem_room(&pm);
    if (!pm.total) return; // 讀不到：照原本的
    if (b < 0) b = 0;
    if (b > (double)SLOT_CAP) b = (double)SLOT_CAP;
    SLOT_BUDGET = (size_t)b;
    if (logged < 0) logged = (double)SLOT_CAP;
    if (fabs(b - logged) < 1e9) return;
    fprintf(stderr, "[mem] 系統可用 %.1f GB / %.1f GB：slot 預算 %.1f → %.1f GB（上限 %.1f GB）\n", pm.avail / 1e9, pm.total / 1e9, logged / 1e9, b / 1e9,
            SLOT_CAP / 1e9);
    logged = b;
}
// 進行中的對話的記憶體：use = 現在佔的 + 已經答應的，cap = 長到 prompt + max_tokens 時
typedef struct { size_t use, cap; } mem_res;
// 每個對話都一定做得完嗎（銀行家演算法，只有一種資源）：有一個順序，輪到的對話用剩下的預算就能長到上限，做完把 use 還回來給下一個。
// 只要一直維持這個條件，就算大家的上限加起來超過預算，也不會有人因為配不到 KV 而失敗：最多是有人先停一下（held）。
// use = cap（grow = 0 的後端）時就是「上限合計 ≤ 預算」
static bool mem_safe(const mem_res *r, int n, size_t budget) {
    size_t used = 0;
    for (int i = 0; i < n; i++) used += r[i].use;
    if (used > budget) return false;
    size_t left = budget - used;
    unsigned long long done = 0;
    for (int k = 0; k < n; k++) {
        int f = -1;
        for (int i = 0; i < n && f < 0; i++) if (!(done >> i & 1) && r[i].cap - r[i].use <= left) f = i;
        if (f < 0) return false;
        done |= 1ull << f;
        left += r[f].use;
    }
    return true;
}
// 對話 j 預留到 ntok 個 token（不超過上限）時的記憶體；live = 進行中的對話數。slot 實際佔的比較多時（上一個對話留下的頁）照實際的算
static mem_res mem_of(const job *j, int ntok, int live) {
    const int c = job_cap(j);
    mem_res r = {.cap = sm_engine_par_need(E, c, live)};
    r.use = ntok < c ? sm_engine_par_need(E, ntok, live) : r.cap;
    const size_t m = sm_engine_mem.grow && j->sid >= 0 ? sm_engine_par_slot_mem(E, j->sid) : 0;
    if (r.use < m) r.use = m;
    if (r.cap < r.use) r.cap = r.use;
    return r;
}
// 新請求 j 現在放得下嗎（閒置 slot 的快取不算：mem_guard 會讓出）
static bool mem_fits(job **act, int na, const job *j) {
    mem_res r[SM_PAR_MAX + 1];
    for (int i = 0; i <= na; i++) {
        const job *a = i < na ? act[i] : j;
        r[i] = mem_of(a, sm_engine_mem.grow ? mem_len(a) + sm_engine_mem.grow : INT_MAX, na + 1);
    }
    return mem_safe(r, na + 1, SLOT_BUDGET);
}
// grow > 0：決定每個對話這一輪可以長到哪（glim）、誰先停一下（held）。回傳 slot 合計（par_mem）要壓在多少以內，
// 進行中的對話接下來要配的才放得下（呼叫端先放掉閒置的 slot）。全部長到上限也放得下時不限制任何人
static size_t mem_plan(job **act, int na) {
    mem_res r[SM_PAR_MAX];
    size_t mem[SM_PAR_MAX], want = sm_engine_par_mem(E);
    int ord[SM_PAR_MAX];
    for (int i = 0; i < na; i++) {
        job *j = act[i];
        mem[i] = sm_engine_par_slot_mem(E, j->sid);
        r[i] = mem_of(j, j->glim > mem_len(j) ? j->glim : mem_len(j), na); // 答應過的算已經用掉
        want += r[i].cap - mem[i];
        int k = i; // 離上限最近的在前
        for (; k > 0 && r[ord[k - 1]].cap - r[ord[k - 1]].use > r[i].cap - r[i].use; k--) ord[k] = ord[k - 1];
        ord[k] = i;
    }
    if (want <= SLOT_BUDGET) {
        for (int i = 0; i < na; i++) { act[i]->held = false; act[i]->glim = 0; }
        return SLOT_BUDGET;
    }
    for (int k = 0; k < na; k++) {
        const int i = ord[k];
        job *j = act[i];
        const bool was = j->held;
        j->held = false;
        // prompt 進場時就整段預留了；上次答應的還夠下一輪（一輪最多送出 8 個）就不用再問：不會每輪換人停
        if (j->pfing || j->glim >= mem_len(j) + 16) continue;
        const mem_res r0 = r[i];
        j->glim = mem_len(j) + sm_engine_mem.grow;
        r[i] = mem_of(j, j->glim, na);
        // 離上限最近的一定讓它跑：條件成立時它本來就放得下；預算剛變小、條件不成立時也要有人往前，做完才有記憶體還回來
        if (k && !mem_safe(r, na, SLOT_BUDGET)) { r[i] = r0; j->held = true; j->glim = 0; }
        if (j->held != was) fprintf(stderr, "[mem] #%d %s（%d 個 token，slot 預算 %.1f GB）\n", j->id, was ? "接著生成" : "先停一下，等別的對話做完", j->np + j->got, SLOT_BUDGET / 1e9);
    }
    size_t grow = 0;
    for (int i = 0; i < na; i++) grow += r[i].use - mem[i];
    return grow < SLOT_BUDGET ? SLOT_BUDGET - grow : 0;
}
// 進行中的對話用的 slot（engine.h 的 busy）。引擎執行緒專用；下一次呼叫之前有效
static const bool *busy_slots(job **act, int na) {
    static bool *b;
    const size_t n = (size_t)sm_engine_par_slots(E);
    if (!b && !(b = malloc(n))) { fprintf(stderr, "❌ 記憶體不夠（slot 表）\n"); exit(1); }
    memset(b, 0, n);
    for (int i = 0; i < na; i++) b[act[i]->sid] = true;
    return b;
}
static void mem_guard(job **act, int na) {
    const bool *busy = busy_slots(act, na);
    const size_t lim = sm_engine_mem.grow ? mem_plan(act, na) : SLOT_BUDGET;
    if (sm_engine_par_mem(E) > lim) { // 先縮閒置 slot 的 KV 容量（不丟快取的內容），還是超過才整組釋放
        const size_t f = sm_engine_par_shrink(E, busy);
        if (f) { fprintf(stderr, "[mem] slot 超過 %.1f GB：縮小閒置 slot 的 KV，放掉 %.2f GB\n", lim / 1e9, f / 1e9); diag_mem("[mem] 縮小 KV 之後"); }
    }
    const int n = sm_engine_par_trim(E, busy, lim, false);
    st_mem = sm_engine_par_mem(E);
    if (n) { fprintf(stderr, "[mem] slot 超過 %.1f GB：釋放 %d 組閒置的\n", lim / 1e9, n); diag_mem("[mem] 釋放 slot 之後"); }
    static double last;
    if (sm_now() - last > 1) {
        last = sm_now();
        int lvl = mem_level();
        const size_t held = sm_engine_ssd_held(E); // 上一組還在寫 SSD：寫完就會放掉，算可用的
        if (held && lvl >= 0) lvl += (int)((double)held * 100 / (double)plat_mem_total());
        if (lvl >= 0 && lvl < MEM_LEVEL_MIN) {
            const size_t f = sm_engine_par_shrink(E, busy);
            if (f) { fprintf(stderr, "[mem] 系統可用記憶體 %d%%：縮小閒置 slot 的 KV，放掉 %.2f GB\n", lvl, f / 1e9); diag_mem("[mem] 縮小 KV 之後"); st_mem = sm_engine_par_mem(E); return; }
            if (sm_engine_par_trim(E, busy, 0, true)) { fprintf(stderr, "[mem] 系統可用記憶體 %d%%：釋放一組閒置的 slot\n", lvl); diag_mem("[mem] 釋放 slot 之後"); }
            st_mem = sm_engine_par_mem(E);
        }
    }
}
static bool want_slice(job **act, int n, bool cur) {
    if (n <= 1) return true;
    if (n > SLICE_MAX_N) return false;
    double rs = rr_rate[n]; // 實測（含切換）；還沒量過：各對話一段之內的速度平均
    if (rs <= 0) {
        for (int i = 0; i < n; i++) rs += act[i]->srate > 0 ? act[i]->srate : spec_rate;
        rs /= n;
    }
    double rb = bat_rate[n];
    if (rb <= 0 && MTP) return false; // 並發 MTP 的速度估不出來：先一起跑、量到再比（以前用一起 decode 的成本估，3 個對話時選了輪流就一直不會量一起的）
    if (rb <= 0) { const double c = sm_engine_par_cost(E, n); rb = c > 0 ? n * 1e3 / c : 0; }
    if (rs <= 0 || rb <= 0) return false; // 沒數字：一起（2 個以上通常比較快）
    return rs > rb * (cur ? 0.95 : 1.05);
}
// /status 的即時狀態（par_loop 每輪更新）
static pthread_mutex_t st_mu = PTHREAD_MUTEX_INITIALIZER;
static struct {
    int id, np, cached, got, prefilled;
    int rem; // 還要 prefill 幾個 token（估計；進場控制用）
    int follows; // 等著複製哪個請求的前綴（id；0 = 沒有）
    char state;
    double tps, t0;
    char model[64]; // 複製（job 結束後就被釋放）
    int sid, maxt;      // KV slot、max_tokens（dashboard 的每路狀態）
    int rounds, acc;    // 推測解碼（單獨 + 一起 / 並發 MTP）的輪數與接受的猜測數
    double queue_s;     // 排隊（收到 → engine 收進來）
    double tg0, pub_t;  // 第一個 token 的時間、got 更新的時間（這路的 decode 速度 = got ÷ (pub_t − tg0)，同請求結束時的算法）
    double ttft_s;      // 收到 → prompt 算完、第一個 token（< 0 = 還在 prefill）
} st_job[SM_PAR_MAX];
static int st_n;
static const char *st_mode = "idle";
static void st_publish(job **act, int na, const char *mode) {
    int ninb = 0;
    for (int i = 0; i < na; i++) ninb += act[i]->inb;
    pthread_mutex_lock(&st_mu);
    st_n = na;
    for (int i = 0; i < na; i++) {
        job *j = act[i];
        st_job[i].id = j->id;
        st_job[i].np = j->np;
        st_job[i].cached = j->st.cached;
        st_job[i].got = j->got;
        st_job[i].prefilled = j->pfing ? j->pfd : j->st.prompt ? j->np : 0;
        st_job[i].rem = j->st.prompt ? 0 : j->pfing && j->pfd > 0 ? j->np - j->pfd : j->est_new;
        st_job[i].state = j->pfing ? 'p' : j->inb ? 'b' : 's';
        st_job[i].follows = j->pfing ? j->lead : 0;
        // 每個對話的速度：一起 decode 時 = 實測總速度 ÷ 人數；輪流時 = 它自己推測解碼的實測（一段之內）
        st_job[i].tps = j->inb ? (ninb > 0 && bat_rate[ninb] > 0 ? bat_rate[ninb] / ninb : 0) : j->srate;
        st_job[i].t0 = j->tc;
        snprintf(st_job[i].model, sizeof st_job[i].model, "%s", j->g.model);
        st_job[i].sid = j->sid;
        st_job[i].maxt = j->gp.max_tokens;
        st_job[i].rounds = j->st.rounds + j->brounds;
        st_job[i].acc = j->st.accepted + j->bacc;
        st_job[i].queue_s = j->t0 > 0 ? j->t0 - j->tc : 0;
        st_job[i].ttft_s = j->st.prompt ? (j->t0 - j->tc) + j->st.prefill_ms / 1e3 : j->t1st > 0 ? j->t1st - j->tc : -1;
        st_job[i].tg0 = j->st.prompt ? j->tg0 : j->t1st;
        st_job[i].pub_t = sm_now();
    }
    if (mode) st_mode = mode;
    pthread_mutex_unlock(&st_mu);
}
// 請求結束（par_done）：在同一個 st_mu 區段裡把它的 token 數加到 output_tokens、並從 active 拿掉。
// dashboard 的即時輸出速度 = Δ(output_tokens + Σ active[].generated)（live_output_tokens），兩邊要同時換手：
// 以前 output_tokens 在連線執行緒的 chat_end 才加、active 等到下一次 st_publish 才拿掉，中間那段時間（一段 prefill、
// 只剩 prefill 的對話時更久）同一批 token 被算兩次、或先少算再補回來；dashboard 只累計增加的部分（mono），
// 所以每結束一個請求就多算一次它全部的輸出 → 藍線尖峰（約 900 tok/s）
static void st_retire(job *j) {
    pthread_mutex_lock(&st_mu);
    __atomic_fetch_add(&st_out, j->got, __ATOMIC_RELAXED);
    j->out_moved = true;
    for (int i = 0; i < st_n; i++)
        if (st_job[i].id == j->id) {
            memmove(&st_job[i], &st_job[i + 1], sizeof st_job[0] * (size_t)(st_n - i - 1));
            st_n--;
            break;
        }
    pthread_mutex_unlock(&st_mu);
}
// 輪流推測解碼的一段可能很長（只有一個對話時直到結束）：生成的 token 數每 0.2 秒更新一次（dashboard 用 generated 的增量算即時輸出速度）
static void st_live(job *j) {
    static double last;
    const double now = sm_now();
    if (now - last < 0.2) return;
    last = now;
    pthread_mutex_lock(&st_mu);
    for (int i = 0; i < st_n; i++)
        if (st_job[i].id == j->id) {
            st_job[i].got = j->got;
            st_job[i].pub_t = now;
            if (st_job[i].ttft_s < 0 && j->t1st > 0) { st_job[i].ttft_s = j->t1st - j->tc; st_job[i].tg0 = j->t1st; } // 單獨跑：prompt 已算完
            break;
        }
    pthread_mutex_unlock(&st_mu);
}
// ---- 累計數字跨重啟保留（--cache-dir 裡的 stats.json，或 --stats-file）
// 檔案存「之前幾次」的總和（base）與每天（本地時區的日期）的 bucket；這次的總數仍是 st_*，base + st_* 就是 lifetime。
// 每個請求完成時加到當天的 bucket；服務時間（開始監聽之後）每 30 秒、/status 與存檔時記到當天，跨過午夜就拆到兩天。
// 只留最近 LT_KEEP_DAYS 天的 bucket。每 30 秒檢查一次：數字變了（或距上次存超過 10 分鐘）就寫；SIGTERM / SIGINT 時先寫再結束。
// 寫法：暫存檔 + fsync + rename
enum { LT_KEEP_DAYS = 400, LT_DAYS_MAX = 512 };
typedef struct {
    long long since, done, in, cached, out, cancel, err; // since = 第一次記錄的 unix 時間
    double uptime;                                        // 累計服務秒數
} lt_stats;
typedef struct {
    char date[11]; // YYYY-MM-DD（本地時區）
    long long done, in, cached, out, cancel, err;
    double uptime;
} lt_day;
static char *LT_PATH;    // NULL = 不保留
static lt_stats lt_base; // 載入時的值（之前幾次的總和）
static pthread_mutex_t lt_mu = PTHREAD_MUTEX_INITIALIZER; // 保護 lt_days / lt_nd / lt_up_t / 存檔
static lt_day lt_days[LT_DAYS_MAX];                       // 依日期排序（舊 → 新）
static int lt_nd;
static double lt_up_t;       // 服務時間記到哪個時間點（unix 秒；0 = 還沒開始服務）
static long long lt_last[6]; // 上次存檔時的 done / in / cached / out / cancel / err
static double lt_last_t;     // 上次存檔的時間（sm_now）
static double wall_now(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec / 1e6;
}
static void lt_date(double t, char out[11]) {
    const time_t s = (time_t)t;
    struct tm tm;
    localtime_r(&s, &tm);
    strftime(out, 11, "%Y-%m-%d", &tm);
}
static double lt_next_midnight(double t) { // t 之後的下一個本地午夜
    const time_t s = (time_t)t;
    struct tm tm;
    localtime_r(&s, &tm);
    tm.tm_hour = tm.tm_min = tm.tm_sec = 0;
    tm.tm_mday++;
    tm.tm_isdst = -1;
    return (double)mktime(&tm);
}
static bool lt_date_ok(const char *s) {
    if (!s || strlen(s) != 10 || s[4] != '-' || s[7] != '-') return false;
    for (int i = 0; i < 10; i++)
        if (i != 4 && i != 7 && (s[i] < '0' || s[i] > '9')) return false;
    return true;
}
static void lt_prune(double now) { // 刪掉 LT_KEEP_DAYS 天以前的 bucket（lt_mu 持有）
    char cut[11];
    lt_date(now - LT_KEEP_DAYS * 86400.0, cut);
    int k = 0;
    while (k < lt_nd && strcmp(lt_days[k].date, cut) < 0) k++;
    if (k) { memmove(lt_days, lt_days + k, sizeof *lt_days * (size_t)(lt_nd - k)); lt_nd -= k; }
}
static lt_day *lt_day_get(const char *date) { // date 的 bucket，沒有就照日期順序插入（lt_mu 持有）
    int i = lt_nd;
    while (i > 0 && strcmp(lt_days[i - 1].date, date) > 0) i--;
    if (i > 0 && !strcmp(lt_days[i - 1].date, date)) return &lt_days[i - 1];
    if (lt_nd == LT_DAYS_MAX) { // 滿了：丟最舊的（比全部都舊的就不收）
        if (i == 0) return NULL;
        memmove(lt_days, lt_days + 1, sizeof *lt_days * (size_t)(lt_nd - 1));
        lt_nd--;
        i--;
    }
    memmove(lt_days + i + 1, lt_days + i, sizeof *lt_days * (size_t)(lt_nd - i));
    lt_days[i] = (lt_day){0};
    memcpy(lt_days[i].date, date, 11);
    lt_nd++;
    return &lt_days[i];
}
static void lt_up_flush(double now) { // 服務時間記到各天（跨過午夜就拆開）（lt_mu 持有）
    if (lt_up_t <= 0 || now <= lt_up_t) return;
    for (double t = lt_up_t; t < now;) {
        const double m = lt_next_midnight(t), e = m > t && m < now ? m : now;
        char d[11];
        lt_date(t, d);
        lt_day *b = lt_day_get(d);
        if (b) b->uptime += e - t;
        t = e;
    }
    lt_up_t = now;
}
static void lt_serving(void) { // 開始監聽：服務時間從這裡起算
    if (!LT_PATH) return;
    pthread_mutex_lock(&lt_mu);
    lt_up_t = wall_now();
    pthread_mutex_unlock(&lt_mu);
}
static void lt_count(int np, int cached, int gen, bool dead, bool err) { // 一個請求完成：加到今天的 bucket
    if (!LT_PATH) return;
    char d[11];
    lt_date(wall_now(), d);
    pthread_mutex_lock(&lt_mu);
    lt_day *b = lt_day_get(d);
    if (b) { b->done++; b->in += np; b->cached += cached; b->out += gen; b->cancel += dead; b->err += err; }
    pthread_mutex_unlock(&lt_mu);
}
static lt_stats lt_now(void) { // base + 這次的數字
    lt_stats s = lt_base;
    s.done += __atomic_load_n(&st_done, __ATOMIC_RELAXED);
    s.in += __atomic_load_n(&st_in, __ATOMIC_RELAXED);
    s.cached += __atomic_load_n(&st_cached, __ATOMIC_RELAXED);
    s.out += __atomic_load_n(&st_out, __ATOMIC_RELAXED);
    s.cancel += __atomic_load_n(&st_cancel, __ATOMIC_RELAXED);
    s.err += __atomic_load_n(&st_err, __ATOMIC_RELAXED);
    if (T_START > 0) s.uptime += sm_now() - T_START;
    return s;
}
static bool lt_num(const js *v, const char *k, long long *o) { // 非負整數欄位
    const double x = js_num(v, k, -1);
    if (!(x >= 0 && x < 9e15)) return false;
    *o = (long long)x;
    return true;
}
// 讀 path（總數與每天的 bucket）：沒有檔案 → 從零開始；壞掉（不是 JSON、總數欄位缺少或是負的）→ 改名成 .bad、從零開始。
// 都只記一行。不合格的單日 bucket 略過
static bool lt_load(const char *path, lt_stats *out) {
    *out = (lt_stats){.since = (long long)time(NULL)};
    lt_nd = 0;
    FILE *f = fopen(path, "rb");
    if (!f) {
        if (errno == ENOENT) fprintf(stderr, "[stats] %s 不存在：累計數字從零開始\n", path);
        else fprintf(stderr, "[stats] 讀不到 %s（%s）：累計數字從零開始\n", path, strerror(errno));
        return false;
    }
    enum { CAP = 8 << 20 };
    char *buf = malloc(CAP);
    const size_t n = buf ? fread(buf, 1, CAP - 1, f) : 0;
    fclose(f);
    char err[128] = "";
    js *v = buf && n < CAP - 1 ? js_parse(buf, n, err, sizeof err) : NULL;
    free(buf);
    bool ok = v && v->t == JS_OBJ;
    lt_stats s = {0};
    if (ok) {
        ok = lt_num(v, "since", &s.since) && lt_num(v, "done", &s.done) && lt_num(v, "prompt_tokens", &s.in) &&
             lt_num(v, "cached_tokens", &s.cached) && lt_num(v, "output_tokens", &s.out) && lt_num(v, "cancelled", &s.cancel) &&
             lt_num(v, "errors", &s.err);
        s.uptime = js_num(v, "uptime_s", -1);
        if (!(s.uptime >= 0 && s.uptime < 9e15)) ok = false;
    }
    if (ok) {
        const js *days = js_get(v, "days");
        if (days && days->t == JS_OBJ)
            for (const js *k = days->kid; k; k = k->next) {
                lt_day b = {0};
                const double up = js_num(k, "uptime_s", 0);
                if (k->t != JS_OBJ || !lt_date_ok(k->key) || !(up >= 0 && up < 9e15)) continue;
                if (!(lt_num(k, "done", &b.done) && lt_num(k, "prompt_tokens", &b.in) && lt_num(k, "cached_tokens", &b.cached) &&
                      lt_num(k, "output_tokens", &b.out)))
                    continue;
                lt_num(k, "cancelled", &b.cancel);
                lt_num(k, "errors", &b.err);
                lt_day *d = lt_day_get(k->key);
                if (d) { d->done += b.done; d->in += b.in; d->cached += b.cached; d->out += b.out; d->cancel += b.cancel; d->err += b.err; d->uptime += up; }
            }
        lt_prune(wall_now());
    }
    js_free(v);
    if (!ok) {
        lt_nd = 0;
        char bad[1100];
        snprintf(bad, sizeof bad, "%s.bad", path);
        rename(path, bad);
        fprintf(stderr, "[stats] %s 格式不對（%s）：改名成 .bad，累計數字從零開始\n", path, *err ? err : "欄位缺少或不合理");
        return false;
    }
    if (s.since <= 0) s.since = (long long)time(NULL);
    *out = s;
    return true;
}
// 總數；days > 0 時加上最近 days 天（含今天）的 bucket，days < 0 = 全部（lt_mu 持有）
static void lt_json(sbuf *o, const lt_stats *s, int days) {
    sb_printf(o, "{\"since\":%lld,\"uptime_s\":%.0f,\"done\":%lld,\"prompt_tokens\":%lld,\"cached_tokens\":%lld,\"output_tokens\":%lld,"
                 "\"cancelled\":%lld,\"errors\":%lld",
              s->since, s->uptime, s->done, s->in, s->cached, s->out, s->cancel, s->err);
    if (days) {
        char cut[11] = "";
        if (days > 0) lt_date(wall_now() - (days - 1) * 86400.0, cut);
        sb_puts(o, ",\"days\":{");
        bool first = true;
        for (int i = 0; i < lt_nd; i++) {
            const lt_day *b = &lt_days[i];
            if (strcmp(b->date, cut) < 0) continue;
            sb_printf(o, "%s\"%s\":{\"done\":%lld,\"prompt_tokens\":%lld,\"cached_tokens\":%lld,\"output_tokens\":%lld,\"cancelled\":%lld,"
                         "\"errors\":%lld,\"uptime_s\":%.0f}",
                      first ? "" : ",", b->date, b->done, b->in, b->cached, b->out, b->cancel, b->err, b->uptime);
            first = false;
        }
        sb_puts(o, "}");
    }
    sb_puts(o, "}");
}
// 寫到 path.tmp.<pid>、fsync、rename（不會留下寫一半的檔）。目錄不在時建一層（lt_mu 持有）
static bool lt_write(const char *path, const lt_stats *s) {
    char tmp[1100];
    snprintf(tmp, sizeof tmp, "%s.tmp.%d", path, (int)getpid());
    FILE *f = fopen(tmp, "wb");
    if (!f && errno == ENOENT) {
        char dir[1100];
        snprintf(dir, sizeof dir, "%s", path);
        char *sl = strrchr(dir, '/');
        if (sl && sl != dir) { *sl = 0; mkdir(dir, 0755); f = fopen(tmp, "wb"); }
    }
    if (!f) return false;
    sbuf o = {0};
    lt_json(&o, s, -1);
    sb_puts(&o, "\n");
    bool ok = fwrite(o.p, 1, o.n, f) == o.n && fflush(f) == 0 && fsync(fileno(f)) == 0;
    ok = fclose(f) == 0 && ok;
    sb_free(&o);
    if (ok && rename(tmp, path) == 0) return true;
    const int e = errno;
    unlink(tmp);
    errno = e;
    return false;
}
// force = 一定寫（結束時）；否則數字變了、或距上次存超過 600 秒（只有服務時間變）才寫
static void lt_save(bool force) {
    if (!LT_PATH) return;
    pthread_mutex_lock(&lt_mu);
    const double w = wall_now();
    lt_up_flush(w);
    lt_prune(w);
    const lt_stats s = lt_now();
    const long long cur[6] = {s.done, s.in, s.cached, s.out, s.cancel, s.err};
    const double now = sm_now();
    if (force || memcmp(cur, lt_last, sizeof cur) || now - lt_last_t >= 600) {
        if (lt_write(LT_PATH, &s)) { memcpy(lt_last, cur, sizeof cur); lt_last_t = now; }
        else fprintf(stderr, "[stats] 寫不進 %s（%s）\n", LT_PATH, strerror(errno));
    }
    pthread_mutex_unlock(&lt_mu);
}
static void lt_init(const char *path) { // 載入；path NULL = 不保留
    if (!path) return;
    LT_PATH = strdup(path);
    pthread_mutex_lock(&lt_mu);
    const bool had = lt_load(LT_PATH, &lt_base);
    pthread_mutex_unlock(&lt_mu);
    const lt_stats b = lt_base;
    const long long l[6] = {b.done, b.in, b.cached, b.out, b.cancel, b.err};
    memcpy(lt_last, l, sizeof lt_last);
    lt_last_t = sm_now();
    if (had)
        fprintf(stderr, "[stats] 累計（%s）：%lld 個請求、prompt %lld 個 token、生成 %lld 個 token；%d 天的紀錄\n", LT_PATH, b.done, b.in, b.out, lt_nd);
}
// ---- 停服務（sm_engine_mem.stop_s > 0 的後端、--parallel、有 --cache-dir）：不再收請求，engine 執行緒把各 slot 的狀態寫到 SSD，
// 重啟後的對話從那裡接續。期限從收到 signal 起算：寫不完的 slot 不開始寫（stop_save）；engine 卡住時 signal 執行緒多等 STOP_SLACK_S 秒就照樣結束
static const char *SYS_CACHE_DIR = ""; // --cache-dir（/status 的 sys.disk_* 與 sys.cache_gb 也用）
enum { STOP_SLACK_S = 5 };
static atomic_bool par_up, stop_done; // par_loop 在跑、stop_save 做完了
static double stop_t;                 // 收到 signal 的時間（stopping 之前寫好）
static bool stop_wait(void) { // signal 執行緒：請 engine 執行緒收尾並等它。回傳 false = 沒有要寫的
    if (sm_engine_mem.stop_s <= 0 || !*SYS_CACHE_DIR || !atomic_load(&par_up)) return false;
    stop_t = sm_now();
    pthread_mutex_lock(&q_mu);
    atomic_store(&stopping, true);
    pthread_cond_broadcast(&q_cv);
    pthread_mutex_unlock(&q_mu);
    while (!atomic_load(&stop_done) && sm_now() - stop_t < sm_engine_mem.stop_s + STOP_SLACK_S) usleep(20 * 1000);
    if (!atomic_load(&stop_done)) fprintf(stderr, "[stop] engine %.0f 秒還沒收尾：直接結束\n", sm_now() - stop_t);
    else usleep(200 * 1000); // 連線執行緒把最後的錯誤訊息送完
    return true;
}
// 每 30 秒存一次；SIGTERM / SIGINT 先存再照預設行為結束（launcher 用 SIGTERM 停 server）。沒有保留、也不用存 slot 時什麼都不裝
// dispatch timer / signal source → plat_timer_start（背景執行緒）與 plat_sigwait_start（main 先擋掉 signal，
// 之後的執行緒都繼承，只有 sigwait 執行緒收得到；I/O 不在 signal handler 裡做）
static void lt_tick(void *ctx) { (void)ctx; lt_save(false); }
static void lt_on_signal(int sig, void *ctx) {
    (void)ctx;
    diag_signal_note(sig, NULL); // diag：先寫遺言（含時間、記憶體）再存
    lt_save(true);
    if (LT_PATH) fprintf(stderr, "[stats] 收到 %s：累計數字已存到 %s，結束\n", sig == SIGTERM ? "SIGTERM" : "SIGINT", LT_PATH);
    signal(sig, SIG_DFL); // 照預設行為結束（結束狀態同以前：被 sig 終止）
    sigset_t m;
    sigemptyset(&m);
    sigaddset(&m, sig);
    pthread_sigmask(SIG_UNBLOCK, &m, NULL); // 這個執行緒擋著 sig（sigwait 用）：解開後 raise 送給自己（等 stop_wait 時再收到一次也會立刻結束）
    if (stop_wait()) lt_save(true); // 第一次存完之後才完成的請求
    else sm_engine_ssd_wait(E);     // slot 不寫（--parallel 1、還在載入）：已經排進背景的還是等它寫完
    raise(sig);
    usleep(200 * 1000); // 還在就用 shell 慣例的 128 + sig 結束
    _exit(128 + sig);
}
static void lt_start(void) {
    if (!LT_PATH && sm_engine_mem.stop_s <= 0) return;
    if (LT_PATH) plat_timer_start(30, 30, lt_tick, NULL);
    const int sigs[2] = {SIGTERM, SIGINT};
    plat_sigwait_start(sigs, 2, lt_on_signal, NULL);
}
// ---- dashboard 的最近請求（同 Strata /metrics 的 requests：保留最近 RQ_KEEP 個，/status 預設送最新的 12 個，?requests=all 全部）
// 與最近用過的 SLOT_SHOW 個 KV slot 各自最後完成的請求（並發監看的每路狀態）。chat_end 每個請求寫一次（連線執行緒，rq_mu）
typedef struct {
    int id, slot, np, cached, gen, rounds, acc;
    char fin;                    // 's' 停止、'l' max_tokens、'c' context 滿、'd' 用戶端斷線、'e' 錯誤
    double t, dur, ttft, pf_ms, dec_ms; // t = 結束的 unix 時間；dur = 收到 → 結束；ttft < 0 = prompt 沒算完
    double queue; // 排隊（收到 → engine 收進來；沒收進來就結束的 = dur）
} rq_rec;
enum { RQ_KEEP = 500, RQ_SHOW = 12, SLOT_SHOW = 16 };
static rq_rec rq_ring[RQ_KEEP];
static int rq_n, rq_pos;               // 保留幾筆、下一筆寫在哪
static pthread_mutex_t rq_mu = PTHREAD_MUTEX_INITIALIZER;
static void rq_add(const job *j, bool dead) {
    const sm_gen_stats *st = &j->st;
    rq_rec r = {.id = j->id, .slot = PAR > 1 && j->sid >= 0 ? j->sid : -1, .np = j->np, .cached = st->cached,
                .gen = st->gen, .rounds = st->rounds + j->brounds, .acc = st->accepted + j->bacc,
                .fin = dead ? 'd' : j->fin == SM_FIN_ERROR ? 'e' : j->fin == SM_FIN_LENGTH ? 'l' : j->fin == SM_FIN_CTX ? 'c' : 's',
                .t = wall_now(), .dur = sm_now() - j->tc, .ttft = st->prompt ? (j->t0 > 0 ? j->t0 - j->tc : 0) + st->prefill_ms / 1e3 : -1,
                .pf_ms = j->pfc_ms, .dec_ms = st->gen_ms};
    r.queue = j->t0 > 0 ? j->t0 - j->tc : r.dur;
    if (r.gen >= 2 && r.dec_ms > 0) __atomic_fetch_add(&st_e2e_us, (long long)(r.dur * 1e6), __ATOMIC_RELAXED); // 同 st_dec_tok 的條件
    pthread_mutex_lock(&rq_mu);
    rq_ring[rq_pos] = r;
    rq_pos = (rq_pos + 1) % RQ_KEEP;
    if (rq_n < RQ_KEEP) rq_n++;
    pthread_mutex_unlock(&rq_mu);
}
static void rq_json(sbuf *o, const rq_rec *r, bool slot) { // 一筆（slot：並發監看用的精簡版）
    const char *fin = r->fin == 'l' ? "length" : r->fin == 'c' ? "context" : r->fin == 'd' ? "disconnect" : r->fin == 'e' ? "error" : "stop";
    sb_printf(o, "{\"id\":%d,\"slot\":%d,\"time\":%.3f,\"finish\":\"%s\",\"prompt_tokens\":%d,\"reused\":%d,\"output_tokens\":%d,"
                 "\"duration_s\":%.3f,\"rounds\":%d,\"accepted\":%d",
              r->id, r->slot, r->t, fin, r->np, r->cached, r->gen, r->dur, r->rounds, r->acc);
    if (r->ttft >= 0) sb_printf(o, ",\"ttft_s\":%.3f", r->ttft);
    else sb_puts(o, ",\"ttft_s\":null");
    if (r->gen >= 2 && r->dec_ms > 0) sb_printf(o, ",\"decode_tok_s\":%.2f", r->gen / r->dec_ms * 1e3); // 同 Strata：一個 token 沒有速度
    else sb_puts(o, ",\"decode_tok_s\":null");
    if (r->gen >= 2 && r->dec_ms > 0 && r->dur > 0) sb_printf(o, ",\"e2e_tok_s\":%.2f", r->gen / r->dur);
    else sb_puts(o, ",\"e2e_tok_s\":null");
    sb_printf(o, ",\"queue_s\":%.3f", r->queue);
    if (!slot) sb_printf(o, ",\"prompt_ms\":%.1f,\"decode_ms\":%.1f", r->pf_ms, r->dec_ms);
    sb_puts(o, "}");
}
static void handle_status(conn *c, const char *qs) { // qs：查詢字串（days=N：lifetime 加上最近 N 天的 bucket）
    sbuf o = {0};
    int queued = 0;
    double q_tc = 0; // 排隊中最早收到的那個
    pthread_mutex_lock(&q_mu);
    for (job *q = q_head; q; q = q->next)
        if (!queued++ || q->tc < q_tc) q_tc = q->tc;
    pthread_mutex_unlock(&q_mu);
    // output_tokens 與 live_output_tokens 在同一個 st_mu 區段裡讀（st_retire 在裡面換手：兩者的和不會跳）
    long long out, live = 0, backlog = 0;
    pthread_mutex_lock(&st_mu);
    out = __atomic_load_n(&st_out, __ATOMIC_RELAXED);
    for (int i = 0; i < st_n; i++) { live += st_job[i].got; backlog += st_job[i].rem; }
    pthread_mutex_unlock(&st_mu);
    sb_printf(&o, "{\"version\":\"%s\",\"profile\":\"%s\",\"uptime_s\":%.0f,\"parallel\":%d,\"done\":%lld,\"prompt_tokens\":%lld,"
                  "\"cached_tokens\":%lld,\"output_tokens\":%lld,\"queued\":%d,\"cancelled\":%lld,\"errors\":%lld",
              SM_VERSION, PROFILE, sm_now() - T_START, PAR, st_done, st_in, st_cached, out, queued, st_cancel, st_err);
    if (queued) sb_printf(&o, ",\"queue_wait_max_s\":%.1f", sm_now() - q_tc);
    else sb_puts(&o, ",\"queue_wait_max_s\":null");
    // 圖片輸入：能不能用、每張圖的 token 上限、收到的圖片數與它們佔的 token 數
    sb_printf(&o, ",\"vision\":{\"available\":%s,\"image_max_tokens\":%d,\"images\":%lld,\"image_tokens\":%lld,\"encoded\":%lld,\"cache_hits\":%lld}",
              VIS_OK ? "true" : "false", IMG_MAX_TOKENS, __atomic_load_n(&st_img, __ATOMIC_RELAXED), __atomic_load_n(&st_img_tok, __ATOMIC_RELAXED),
              __atomic_load_n(&st_vis_enc, __ATOMIC_RELAXED), __atomic_load_n(&st_vis_hit, __ATOMIC_RELAXED));
    // 系統記憶體（dashboard 顯示 swap 警告）：mem_level = 可用 %（MemAvailable / MemTotal），swap_used_gb = 已用 swap
    if (getenv("SALMON_VERIFY_REUSE")) { // 重用狀態的自我檢查（SALMON_VERIFY_REUSE）的累計
        int v[5];
        sm_engine_par_verify_stats(E, v);
        sb_printf(&o, ",\"verify\":{\"ok\":%d,\"tie\":%d,\"mismatch\":%d,\"skipped\":%d,\"pending\":%d}", v[0], v[1], v[2], v[3], v[4]);
    }
    if (*SYS_CACHE_DIR) { // SSD 快取的累計（engine 的 sm_engine_dc_stats；每件事 log 也有一行 [ssd]）
        long long d[SM_DC_NSTAT];
        sm_engine_dc_stats(E, d);
        sb_printf(&o, ",\"ssd\":{\"written\":%lld,\"write_gb\":%.2f,\"write_failed\":%lld,\"evict_unsaved\":%lld,\"read_hits\":%lld,\"read_tokens\":%lld,"
                      "\"read_gb\":%.2f,\"read_failed\":%lld,\"read_misses\":%lld,\"not_read\":%lld,\"deleted\":%lld,\"takeover_lost\":%lld}",
                  d[SM_DC_WRITTEN], d[SM_DC_WRITE_BYTES] / 1e9, d[SM_DC_WRITE_FAILED], d[SM_DC_EVICT_UNSAVED], d[SM_DC_READ_HITS], d[SM_DC_READ_TOKENS],
                  d[SM_DC_READ_BYTES] / 1e9, d[SM_DC_READ_FAILED], d[SM_DC_READ_MISSES], d[SM_DC_NOT_READ], d[SM_DC_DELETED], d[SM_DC_TAKEOVER_LOST]);
    }
    const int ml = mem_level();
    const double sw = swap_used_gb();
    if (ml >= 0) sb_printf(&o, ",\"mem_level\":%d", ml);
    else sb_puts(&o, ",\"mem_level\":null");
    if (sw >= 0) sb_printf(&o, ",\"swap_used_gb\":%.2f", sw);
    else sb_puts(&o, ",\"swap_used_gb\":null");
    { // 系統即時數字（dashboard 的 CPU / GPU / RAM / 磁碟）：見 src/plat/{linux,macos}/sysstat.h；cache_gb 最多 30 秒重算一次
        char sj[1024];
        sys_json(sj, sizeof sj, SYS_CACHE_DIR);
        sb_puts(&o, sj);
    }
    sb_printf(&o, ",\"rejected\":%lld", st_rejected);
    // 思考的迴圈：提早收尾的次數；歷史剪過的請求數、段數、token 數（同一段每一輪都會再算一次）
    sb_printf(&o, ",\"think_loop\":{\"stopped\":%lld,\"history_trim\":%s,\"trimmed_requests\":%lld,\"trimmed_blocks\":%lld,\"trimmed_tokens\":%lld}",
              __atomic_load_n(&st_loop_stop, __ATOMIC_RELAXED), loop_trim_on() ? "true" : "false", __atomic_load_n(&st_trim_req, __ATOMIC_RELAXED),
              __atomic_load_n(&st_trim_blk, __ATOMIC_RELAXED), __atomic_load_n(&st_trim_tok, __ATOMIC_RELAXED));
    // dashboard（同 Strata 的 engine / totals / requests）：模型、context、完成的請求的 prefill / 生成時間合計、engine 花在 prefill 的牆鐘、
    // 最近的請求（新的在前；預設 RQ_SHOW 個，?requests=all 全部）
    sb_printf(&o, ",\"model\":\"%s\",\"ctx\":%d,\"prefill_tokens\":%lld,\"prompt_ms\":%.1f,\"decode_tokens\":%lld,\"decode_ms\":%.1f,\"e2e_ms\":%.1f,"
                  "\"prefill_wall_ms\":%.1f,\"prefill_wall_tokens\":%lld,\"requests_reused\":%lld",
              MODEL_ID, CTX, __atomic_load_n(&st_pf_tok, __ATOMIC_RELAXED), __atomic_load_n(&st_pfms_us, __ATOMIC_RELAXED) / 1e3,
              __atomic_load_n(&st_dec_tok, __ATOMIC_RELAXED), __atomic_load_n(&st_decms_us, __ATOMIC_RELAXED) / 1e3,
              __atomic_load_n(&st_e2e_us, __ATOMIC_RELAXED) / 1e3,
              __atomic_load_n(&st_pfwall_us, __ATOMIC_RELAXED) / 1e3, __atomic_load_n(&st_pfwall_tok, __ATOMIC_RELAXED),
              __atomic_load_n(&st_reused_n, __ATOMIC_RELAXED));
    {
        const char *rq = qs ? strstr(qs, "requests=all") : NULL;
        const bool all = rq && (rq == qs || rq[-1] == '&');
        pthread_mutex_lock(&rq_mu);
        const int show = all || rq_n < RQ_SHOW ? rq_n : RQ_SHOW;
        sb_printf(&o, ",\"requests_kept\":%d,\"requests\":[", rq_n);
        for (int k = 0; k < show; k++) {
            if (k) sb_puts(&o, ",");
            rq_json(&o, &rq_ring[(rq_pos - 1 - k + RQ_KEEP) % RQ_KEEP], false);
        }
        sb_puts(&o, "]");
        pthread_mutex_unlock(&rq_mu);
    }
    if (LT_PATH) { // 跨重啟的累計（含這次）；沒有保留時不送
        const char *dq = qs ? strstr(qs, "days=") : NULL;
        int nd = dq && (dq == qs || dq[-1] == '&') ? atoi(dq + 5) : 0;
        if (nd < 0) nd = 0;
        if (nd > LT_KEEP_DAYS + 1) nd = LT_KEEP_DAYS + 1;
        pthread_mutex_lock(&lt_mu);
        lt_up_flush(wall_now());
        const lt_stats l = lt_now();
        sb_puts(&o, ",\"lifetime\":");
        lt_json(&o, &l, nd);
        pthread_mutex_unlock(&lt_mu);
    }
    if (PAR > 1) {
        pthread_mutex_lock(&st_mu);
        // queue_reason：為什麼有請求在排隊。進場看並發上限（engine 每輪開頭收到 PAR 個為止）與記憶體（mem_fits）：
        //   "limit" = 已經有 PAR 個在跑；"memory" = 還沒到上限，但佇列最前面的請求放不進 slot 預算，等進行中的做完；
        //   "busy" = engine 正在跑一段工作（一段 prefill、輪流的時間片、加入 batch、SSD 寫入），下一個排程點就收；null = 沒有排隊
        sb_printf(&o, ",\"queue_reason\":%s,\"live_output_tokens\":%lld,\"prefill_backlog_tokens\":%lld",
                  !queued ? "null" : st_n >= PAR ? "\"limit\"" : atomic_load(&st_qmem) ? "\"memory\"" : "\"busy\"", live, backlog);
        sb_printf(&o, ",\"coalesced_tokens\":%lld,\"coalesced_requests\":%lld", __atomic_load_n(&st_coal, __ATOMIC_RELAXED),
                  __atomic_load_n(&st_coal_n, __ATOMIC_RELAXED));
        sb_printf(&o, ",\"mode\":\"%s\",\"slot_mem_gb\":%.2f,\"slot_budget_gb\":%.1f,\"active\":[", st_n ? st_mode : "idle", st_mem / 1e9,
                  SLOT_BUDGET / 1e9);
        const double now = sm_now();
        for (int i = 0; i < st_n; i++) {
            sb_printf(&o, "%s{\"id\":%d,\"prompt\":%d,\"cached\":%d,\"prefilled\":%d,\"generated\":%d,\"state\":\"%s\",\"tps\":%.1f,\"age_s\":%.1f,\"prefill_left\":%d,\"follows\":%d,"
                          "\"slot\":%d,\"max_tokens\":%d,\"queue_s\":%.2f,\"rounds\":%d,\"accepted\":%d,",
                      i ? "," : "", st_job[i].id, st_job[i].np, st_job[i].cached, st_job[i].prefilled, st_job[i].got,
                      st_job[i].state == 'p' ? "prefill" : st_job[i].state == 'b' ? "batch" : "solo", st_job[i].tps, now - st_job[i].t0, st_job[i].rem,
                      st_job[i].follows, st_job[i].sid, st_job[i].maxt, st_job[i].queue_s, st_job[i].rounds, st_job[i].acc);
            if (st_job[i].ttft_s >= 0) sb_printf(&o, "\"ttft_s\":%.3f,", st_job[i].ttft_s);
            else sb_puts(&o, "\"ttft_s\":null,");
            // 這路的 decode 速度：第一個 token 到 got 更新時生成的 token ÷ 經過時間（同結束時的 decode_tok_s；< 2 個 token 沒有）
            const double gs = st_job[i].pub_t - st_job[i].tg0, es = st_job[i].pub_t - st_job[i].t0;
            if (st_job[i].tg0 > 0 && st_job[i].got >= 2 && es > 0) sb_printf(&o, "\"e2e_tok_s\":%.2f,", st_job[i].got / es);
            else sb_puts(&o, "\"e2e_tok_s\":null,");
            if (st_job[i].tg0 > 0 && st_job[i].got >= 2 && gs > 0) sb_printf(&o, "\"decode_tok_s\":%.2f,\"model\":", st_job[i].got / gs);
            else sb_puts(&o, "\"decode_tok_s\":null,\"model\":");
            sb_json_str(&o, st_job[i].model, strlen(st_job[i].model), false);
            sb_puts(&o, "}");
        }
        pthread_mutex_unlock(&st_mu);
        sb_puts(&o, "],\"queue\":["); // 排隊中的（還沒有 slot）：最多 SM_PAR_MAX 個
        pthread_mutex_lock(&q_mu);
        int nq = 0;
        for (const job *q = q_head; q && nq < SM_PAR_MAX; q = q->next, nq++)
            sb_printf(&o, "%s{\"id\":%d,\"prompt\":%d,\"wait_s\":%.1f}", nq ? "," : "", q->id, q->np, now - q->tc);
        pthread_mutex_unlock(&q_mu);
        sb_puts(&o, "],\"slots_last\":["); // 最近用過的 slot 各自最後完成的請求（新的在前）：slot 可能上千個，只送 SLOT_SHOW 個
        pthread_mutex_lock(&rq_mu);
        int shown[SLOT_SHOW], ns = 0;
        for (int k = 0; k < rq_n && ns < SLOT_SHOW; k++) {
            const rq_rec *r = &rq_ring[(rq_pos - 1 - k + RQ_KEEP) % RQ_KEEP];
            bool dup = r->slot < 0;
            for (int i = 0; i < ns; i++) dup |= shown[i] == r->slot;
            if (dup) continue;
            if (ns) sb_puts(&o, ",");
            shown[ns++] = r->slot;
            rq_json(&o, r, true);
        }
        pthread_mutex_unlock(&rq_mu);
        const int rm = __atomic_load_n(&st_rnd_mode, __ATOMIC_RELAXED);
        sb_printf(&o, "],\"round\":{\"rows\":%d,\"mode\":\"%s\"}", __atomic_load_n(&st_rnd_rows, __ATOMIC_RELAXED),
                  rm == 1 ? "vspec" : rm == 2 ? "mtp" : rm == 3 ? "solo" : "decode");
        sb_printf(&o, ",\"rate\":{\"spec\":%.1f,\"prefill\":%.0f", spec_rate, pf_rate * 1e3);
        for (int n = 2; n <= SM_PAR_MAX; n++) if (bat_rate[n] > 0) sb_printf(&o, ",\"batch%d\":%.1f", n, bat_rate[n]);
        for (int n = 2; n <= SM_PAR_MAX; n++) if (rr_rate[n] > 0) sb_printf(&o, ",\"slice%d\":%.1f", n, rr_rate[n]);
        sb_printf(&o, "}");
    }
    sb_printf(&o, "}");
    respond(c, 200, "application/json", o.p, o.n);
    sb_free(&o);
}
// 停服務（engine 執行緒，兩步之間）：進行中與排隊的請求回 529（用戶端會重試），再把各 slot 的可接續狀態寫到 SSD。分兩輪，
// 先寫每個 slot 的主線接續點（par_save；沒有就是最長的）：下一輪不論接在旁支前面還是後面都用得到；再寫最長的（par_trim 釋放 slot 時寫，
// 同平常的淘汰）：只有最後一個請求是主線時才用得到，少了也只要重算一輪。各輪大的先寫（重算最貴）；
// 照實測的寫入速度估，期限前寫不完的不開始寫：寫到一半被 systemd 殺掉只會留下暫存檔
static void stop_save(job **act, int na) {
    pthread_mutex_lock(&q_mu);
    job *q = q_head;
    q_head = q_tail = NULL;
    q_len = 0;
    pthread_mutex_unlock(&q_mu);
    for (job *nx; q; q = nx) { nx = q->next; par_fail(q, 529, STOP_MSG); }
    for (int i = 0; i < nvw; i++) par_fail(vw[i], 529, STOP_MSG);
    for (int i = 0; i < na; i++) {
        if (act[i]->pfing && act[i]->pfd > 0) sm_engine_par_snap(E, act[i]->sid); // 同用戶端斷線：prompt 算到一半的也存
        par_fail(act[i], 529, STOP_MSG);
    }
    const int ns = sm_engine_par_slots(E);
    sm_engine_ssd_wait(E); // 之前排進背景的先寫完：下面量到的才是這一組自己的時間
    double rate = 1e9; // 位元組 / 秒；還沒量過時保守一點（實測約 2.5 GB/s）
    int saved[2] = {0}, left[2] = {0};
    bool *seen = calloc((size_t)ns, 1), *keep = malloc((size_t)ns); // 處理過的；par_trim 這次不能放的
    if (!seen || !keep) { free(seen); free(keep); return; }
    memset(keep, true, (size_t)ns);
    long long d0[SM_DC_NSTAT], d1[SM_DC_NSTAT];
    for (int pass = 0; pass < 2;) {
        int s = -1;
        size_t b = 0;
        for (int i = 0; i < ns; i++) {
            const size_t m = seen[i] ? 0 : sm_engine_par_slot_mem(E, i);
            if (m > b) { b = m; s = i; }
        }
        if (s < 0) { pass++; memset(seen, 0, (size_t)ns); continue; }
        seen[s] = true;
        const double t = sm_now();
        if ((double)b / rate > stop_t + sm_engine_mem.stop_s - t) { left[pass]++; continue; }
        sm_engine_dc_stats(E, d0);
        if (!pass) sm_engine_par_save(E, s);
        else {
            keep[s] = false;
            sm_engine_par_trim(E, keep, 0, false); // 只放這一組（CUDA 只是排進背景寫檔）
            keep[s] = true;
        }
        sm_engine_ssd_wait(E);                         // 寫完才算：量得到速度，程序結束時也沒有寫到一半的
        sm_engine_dc_stats(E, d1);
        saved[pass]++;
        const double w = (double)(d1[SM_DC_WRITE_BYTES] - d0[SM_DC_WRITE_BYTES]);
        if (w > 256e6) rate = w / (sm_now() - t);
    }
    free(seen);
    free(keep);
    fprintf(stderr, "[stop] slot 的狀態寫到 SSD：主線處理 %d 組、來不及 %d 組；最長的處理 %d 組、來不及 %d 組；從收到 signal 起 %.1f 秒\n",
            saved[0], left[0], saved[1], left[1], sm_now() - stop_t);
}
static void *par_loop(void *arg) {
    (void)arg;
    job *act[SM_PAR_MAX];
    int na = 0, rr = 0;
    bool slice = false;
    int sids[SM_PAR_MAX];
    int32_t toks[SM_PAR_MAX];
    static int prof = -1;
    if (prof < 0) prof = getenv("SALMON_PAR_PROF") != NULL;
    double mode_t = 0;              // 上一次換做法的時間（MODE_HOLD_S）
    int rr_n = 0, rr_tok = 0;       // 輪流推測解碼的牆鐘實測：目前在量幾個對話、累計 token 與時間
    double rr_ms = 0;
    void *pool = NULL;
    for (;;) {
        sm_pool_pop(pool); // 每輪一個 autorelease pool（迴圈裡有 continue：在下一輪開頭清上一輪的）
        pool = sm_pool_push();
        for (int i = 0; i < nrejoin; i++) act[na++] = rejoin[i]; // 思考收尾後重新加入
        nrejoin = 0;
        if (atomic_load(&stopping)) {
            stop_save(act, na);
            sm_pool_pop(pool);
            atomic_store(&stop_done, true);
            return NULL;
        }
        { // 用戶端斷線（連線執行緒偵測到）：結束這個請求，GPU 不再為它算、slot 放出來
            int keep = 0;
            for (int i = 0; i < na; i++) {
                job *j = act[i];
                if (!conn_dead(j->c)) { act[keep++] = j; continue; }
                fprintf(stderr, "[par] 用戶端斷線：取消請求（prompt %d，%s，已生成 %d 個 token）\n", j->np,
                        j->pfing ? "分段 prefill 中" : j->pfy ? "prefill 讓出中" : j->inb ? "一起 decode 中" : "輪流中", j->got);
                // 分段 prefill 中途：slot 停在段界（狀態一致），在那裡記快照 → 用戶端重試同一個 prompt 時從這裡接著算
                // （以前每次重試都從頭：實測同一個 31K 的 prompt 重試 11 次、每次重用 0）
                if (j->pfing && j->pfd > 0 && j->sid >= 0 && sm_engine_par_snap(E, j->sid))
                    fprintf(stderr, "[par] 記下分段 prefill 的進度（%d / %d 個 token）：重試時接著算\n", j->pfd, j->np);
                par_done(j, SM_FIN_CALLBACK);
            }
            na = keep;
        }
        par_na = na;
        if (!na) st_publish(act, 0, "idle");
        if (!na && sm_engine_par_verify_pending(E) > 0) { // SALMON_VERIFY_REUSE：閒置時從頭重算一筆用過快取的 prompt 比對（一次一筆，之間看有沒有新請求）
            pthread_mutex_lock(&q_mu);
            const bool idle = !q_head;
            pthread_mutex_unlock(&q_mu);
            if (idle && sm_engine_par_verify(E) >= 0) continue;
        }
        pthread_mutex_lock(&q_mu);
        while (!na && !q_head && !nvw && !atomic_load(&stopping)) pthread_cond_wait(&q_cv, &q_mu);
        if (!na && !nvw) burst_wait();
        job *adm[SM_PAR_MAX];
        int nadm = 0;
        while (q_head && na + nvw + nadm < PAR) {
            adm[nadm++] = q_head;
            q_head = q_head->next;
            q_len--;
            if (!q_head) q_tail = NULL;
        }
        pthread_mutex_unlock(&q_mu);
        { // 帶圖片的請求先編碼（每圈推進一點，別人照常 decode / prefill；單獨跑的途中由 vw_step 推進）；都好了才選 slot、開始 prefill
            job *in[2 * SM_PAR_MAX];
            int nin = 0, keep = 0;
            for (int i = 0; i < nvw; i++) in[nin++] = vw[i];
            for (int k = 0; k < nadm; k++) in[nin++] = adm[k];
            nadm = nvw = 0;
            for (int i = 0; i < nin; i++) {
                job *j = in[i];
                if (!j->nvi) { adm[nadm++] = j; continue; }
                if (conn_dead(j->c)) { par_done(j, SM_FIN_CALLBACK); continue; }
                int code = 0;
                const int v = vis_step(j, &code);
                if (v < 0) par_fail(j, code, j->vmsg);
                else if (v == 1) adm[nadm++] = j;
                else vw[keep++] = j;
            }
            nvw = keep;
            if (nvw && !na && !nadm) { // 只有在等編碼：不要空轉
                const struct timespec ts = {0, 1000000};
                nanosleep(&ts, NULL);
            }
        }
        const double t_it = sm_now();
        double pf_ms = 0; // 這一輪花在 prefill 的時間（輪流速度的實測扣掉）
        bool qmem = false; // 有請求因為記憶體留在佇列
        budget_update(nadm > 0);
        for (int k = 0; k < nadm; k++) { // 新請求：選 slot
            job *j = adm[k];
            { // 記憶體：加上這一個之後，每個對話都還要保證長得到 prompt + max_tokens（mem_safe；閒置 slot 的快取由 mem_guard 讓出）；
              // 放不下就照順序留在佇列前頭等別人做完。單獨一個就超過上限的回 400；只是現在的預算放不下（系統記憶體被別人占著）的回 529，重試就好
                const size_t need = sm_engine_par_need(E, job_cap(j), na + 1);
                if (need > SLOT_CAP) {
                    snprintf(j->vmsg, sizeof j->vmsg, "prompt + max_tokens needs %.1f GB of KV memory, over the server's slot memory limit (%.1f GB)",
                             need / 1e9, SLOT_CAP / 1e9);
                    par_fail(j, 400, j->vmsg);
                    continue;
                }
                const bool fits = mem_fits(act, na, j);
                if (!fits && !na) {
                    snprintf(j->vmsg, sizeof j->vmsg, "overloaded: prompt + max_tokens needs %.1f GB of KV memory, %.1f GB available now; retry later",
                             need / 1e9, SLOT_BUDGET / 1e9);
                    par_fail(j, 529, j->vmsg);
                    continue;
                }
                if (!fits) {
                    qmem = true;
                    pthread_mutex_lock(&q_mu);
                    for (int r = nadm - 1; r >= k; r--) {
                        adm[r]->next = q_head;
                        q_head = adm[r];
                        if (!q_tail) q_tail = adm[r];
                        q_len++;
                    }
                    pthread_mutex_unlock(&q_mu);
                    break;
                }
            }
            j->t0 = j->tg0 = sm_now();
            j->rng = j->gp.seed ? j->gp.seed : 0x1234567ull;
            if (conn_dead(j->c)) { par_done(j, SM_FIN_CALLBACK); continue; } // 排隊時就斷線了
            j->sid = sm_engine_par_pick(E, j->ids, j->np, busy_slots(act, na));
            if (j->sid < 0) { par_fail(j, 529, "overloaded: no free KV slot"); continue; }
            sm_engine_par_tag(E, j->sid, j->id);
            if (j->gp.max_tokens <= 0) { par_done(j, SM_FIN_LENGTH); continue; }
            act[na++] = j;
        }
        par_na = na;
        atomic_store(&st_qmem, qmem);
        qmem_t = sm_now();
        if (!na) continue;
        mem_guard(act, na); // 選好 slot、開始載入（SSD 讀回、prefill）之前：grow > 0 時先放掉閒置的，騰出這些請求要配的
        // 新請求：有別人在跑時分段 prefill（每輪一段，其他對話照常前進）
        for (int i = 0; i < na; i++) {
            job *j = act[i];
            if (na > 1 && !j->inb && !j->got && !j->st.prompt && !j->pfing) j->pfing = true;
        }
        { // 兩段之間至少讓其他對話生成 max(上一段的時間, DEC_MIN_MS)（pf_gap_ms；沒有別人可以生成時直接下一段）
            int nready = 0;
            for (int i = 0; i < na; i++) nready += !act[i]->pfing && !act[i]->held;
            const bool go = nready == 0 || (sm_now() - pf_last) * 1e3 >= pf_gap_ms();
            const double now = sm_now();
            coal_plan(act, na); // 前綴相同的：誰等誰、誰可以複製了
            if (CB) { // 連續批次：新的 prompt 先還原快取的前綴（之後隨 decode 每步算一段）；其他的（前綴合併）照舊分段
                int keep = 0;
                for (int i = 0; i < na; i++) {
                    job *j = act[i];
                    if (cb_ok(j) && !j->cbs && !cb_begin(j)) continue;
                    act[keep++] = j;
                }
                na = keep;
            }
            job *oj[SM_PAR_MAX];
            int no = 0;
            for (int i = 0; i < na; i++) if (!cb_ok(act[i])) oj[no++] = act[i];
            job *pj = go ? pf_pick(oj, no, now) : NULL;
            // 分段 prefill（pf_chunk）與連續批次（pfstep）共用同一個節奏（pf_last）：這一段給剩最少的（連續批次裡剩最少的比較少時讓它，
            // 這一輪的 pfstep 接著算；以前 pfstep 每輪都算，不受節奏限制）
            for (int i = 0; pj && !pj->coal_copy && i < na; i++)
                if (cb_ok(act[i]) && act[i]->cbs && act[i]->np - act[i]->pfd < pj->np - pj->pfd) pj = NULL;
            const bool ok = !pj || pf_chunk(pj);
            if (pj) { pf_last = sm_now(); pf_ms += (pf_last - now) * 1e3; }
            int keep = 0;
            for (int i = 0; i < na; i++)
                if (ok || act[i] != pj) act[keep++] = act[i];
            na = keep;
        }
        job *rd[SM_PAR_MAX]; // 可以生成的（不在分段 prefill 中、沒有因為記憶體先停著）
        int nr = 0, ncb = 0;
        for (int i = 0; i < na; i++) if (!act[i]->pfing && !act[i]->held) rd[nr++] = act[i];
        for (int i = 0; i < na; i++) ncb += cb_ok(act[i]) && act[i]->cbs;
        if (!nr && !ncb) continue;
        bool s2 = nr ? want_slice(rd, nr, slice) : false;
        // 換做法之後至少維持 MODE_HOLD_S 秒（只有一個對話、或超過 SLICE_MAX_N 個時照規則直接換）
        if (s2 != slice && nr > 1 && nr <= SLICE_MAX_N && sm_now() - mode_t < MODE_HOLD_S) s2 = slice;
        st_publish(act, na, s2 ? "spec" : "batch");
        if (s2 != slice) {
            mode_t = sm_now();
            if (nr > 1) fprintf(stderr, "[par] %d 個對話：改成%s\n", nr, s2 ? "輪流推測解碼" : "一起 decode");
        }
        slice = s2;
        if (!slice || nr != rr_n) { rr_n = slice ? nr : 0; rr_tok = 0; rr_ms = 0; }
        if (slice) { // 推測解碼：輪流，一次一個（有人在分段 prefill 時也切時間片）
            for (int i = 0; i < nr; i++) if (rd[i]->inb) leave_batch(rd[i]);
            // 連續批次的 prompt：同一起 decode 的節奏（兩段之間至少 pf_gap_ms），段與段之間推測解碼跑一個時間片（par_pfwait：約 pf_gap_ms）。
            // 以前有 prompt 在連續批次 prefill 時一律改成一起 decode：只有一個對話在生成時也是 B = 1（約 35–50 tok/s，推測解碼約 70）
            if (ncb && (sm_now() - pf_last) * 1e3 >= pf_gap_ms()) pf_ms += cb_step(act, &na, nr, prof);
            job *j = rd[rr % nr];
            rr = rr % nr + 1;
            __atomic_store_n(&st_rnd_rows, 1, __ATOMIC_RELAXED);
            __atomic_store_n(&st_rnd_mode, 3, __ATOMIC_RELAXED);
            par_others = na - 1;
            par_pfwait = na > nr;
            int ng = 0;
            double spf = 0;
            const bool alive = run_solo(j, &ng, &spf);
            par_others = 0;
            par_pfwait = false;
            if (nr > 1) { // 輪流的總速度：牆鐘（含切換、快照、排程），扣掉 prefill；每量滿 1 秒更新一次
                rr_tok += ng;
                rr_ms += (sm_now() - t_it) * 1e3 - pf_ms - spf;
                if (rr_ms >= 1000) {
                    rr_rate[nr] = ema(rr_rate[nr], rr_tok * 1e3 / rr_ms, 0.3);
                    if (prof) fprintf(stderr, "[par] 輪流 %d 個：實測 %.1f tok/s（%d 個 token / %.0f ms）\n", nr, rr_tok * 1e3 / rr_ms, rr_tok, rr_ms);
                    rr_tok = 0;
                    rr_ms = 0;
                }
            }
            if (!alive) {
                int keep = 0;
                for (int i = 0; i < na; i++) if (act[i] != j) act[keep++] = act[i];
                na = keep;
            }
            continue;
        }
        job *pf[SM_PAR_MAX], *bj[SM_PAR_MAX]; // 一起 decode：還沒加入的先接上（結束的請求之後不能再碰：連線執行緒會釋放）
        int npf = 0, nb = 0;
        for (int i = 0; i < na; i++) if (act[i]->pfing || act[i]->held) pf[npf++] = act[i];
        for (int i = 0; i < nr; i++) {
            job *j = rd[i];
            if (j->inb || join_batch(j)) bj[nb++] = j;
        }
        na = 0;
        for (int i = 0; i < npf; i++) act[na++] = pf[i];
        if (!nb && !ncb) continue;
        static int vs_on = -1;
        if (vs_on < 0) {
            vs_on = getenv("SALMON_PAR_VSPEC") && atoi(getenv("SALMON_PAR_VSPEC")); // 預設關：目前與一起 decode 差不多快（猜測、接受各多一次 GPU 往返）
            if (getenv("SALMON_PAR_VSMAX")) VS_MAX = atoi(getenv("SALMON_PAR_VSMAX"));
            if (getenv("SALMON_DF_CONF")) vs_conf = atof(getenv("SALMON_DF_CONF"));
        }
        // 一起推測解碼 / 並發 MTP vs 一起 decode：照實測選快的（pick_alt）
        static int vs_cnt[SM_PAR_MAX + 1], vs_cur[SM_PAR_MAX + 1], mt_cnt[SM_PAR_MAX + 1], mt_cur[SM_PAR_MAX + 1];
        bool use_vs = !ncb && vs_on > 0 && nb >= 2 && nb <= VS_MAX && pick_alt(nb, vs_rate, pl_rate, &vs_cnt[nb], &vs_cur[nb], "一起推測解碼");
        bool use_mt = false;
        // 有 prompt 在連續批次 prefill 時也可以用並發 MTP：prefill 的段照時間排（兩段之間 pf_gap_ms），MTP 一輪比較長不會讓 prefill 晚做完
        // （以前每輪都算一段 prefill，所以那時不用 MTP）
        if (MTP && nb > 0 && nb <= MTP_MAX && !use_vs) {
            bool fits = true; // 一輪最多送出 8 個：離 context 上限太近的照常 decode
            for (int i = 0; i < nb; i++) fits &= bj[i]->np + bj[i]->got + 10 < CTX;
            use_mt = fits && pick_alt(nb, mt_rate, pl_rate, &mt_cnt[nb], &mt_cur[nb], "並發 MTP");
        }
        static int bmode = -1;
        const int mode = use_vs ? 1 : use_mt ? 2 : 0;
        __atomic_store_n(&st_rnd_rows, nb, __ATOMIC_RELAXED);
        __atomic_store_n(&st_rnd_mode, mode, __ATOMIC_RELAXED);
        bsw = mode != bmode;
        bmode = mode;
        if (use_vs) { // 一起推測解碼
            job *alive[8];
            const int no = vspec_round(bj, nb, alive);
            if (no >= 0) { for (int i = 0; i < no; i++) act[na++] = alive[i]; continue; }
            fprintf(stderr, "[par] 一起推測解碼不能用（沒有 DFlash2）：改回一起 decode\n");
            vs_on = 0; // 失敗只會在第一次（engine 不支援）發生，狀態沒有動過
        }
        int32_t nx[SM_PAR_MAX]; // 一起 decode：裝置上取樣的下一個 token
        const sm_gen *gv[SM_PAR_MAX];
        unsigned long long *rv[SM_PAR_MAX];
        for (int i = 0; i < nb; i++) { sids[i] = bj[i]->sid; toks[i] = bj[i]->last; gv[i] = &bj[i]->gp; rv[i] = &bj[i]->rng; bj[i]->hasd = false; }
        sm_engine_par_keepdf(E, vs_on > 0 && nb >= 2 && nb <= VS_MAX);
        double ts0 = sm_now();
        double gms = 0;
        bool ok; // 一起 decode 成功
        // 連續批次（kpf）：各 prompt 的下一段合成一次多序列 prefill（剩最少的先），之後照常一起 decode；有人在 decode 時
        // 兩段之間至少隔 pf_gap_ms（這段時間只 decode），沒有人在 decode 時每輪一段
        if (ncb && (!nb || (sm_now() - pf_last) * 1e3 >= pf_gap_ms())) {
            cb_step(act, &na, nb, prof);
            if (!nb) continue;
            ts0 = sm_now();
            ok = !use_mt && !sm_engine_par_decode(E, sids, toks, nb, gv, rv, nx, &gms);
        } else ok = !use_mt && !sm_engine_par_decode(E, sids, toks, nb, gv, rv, nx, &gms);
        if (use_mt) { // 並發 MTP：取樣在裝置上，送出在 mtp_round 裡
            job *alive[SM_PAR_MAX];
            const int no = mtp_round(bj, nb, alive);
            if (no < 0) for (int i = 0; i < nb; i++) par_fail(bj[i], 500, srv_eng_err(bj[i]->sid, "inference engine error (batch MTP)"));
            for (int i = 0; i < no; i++) act[na++] = alive[i];
            continue;
        }
        const double dt = (sm_now() - ts0) * 1e3;
        if (ok && dt > 0 && !bsw) {
            pl_rate[nb] = ema(pl_rate[nb], nb * 1e3 / dt, 0.1);
            bat_rate[nb] = bat_best(nb);
        }
        if (prof) { static int c = 0; if (++c % 50 == 0) fprintf(stderr, "[par] B=%d：一起 decode %.2f ms（GPU %.2f）；一起 %.0f tok/s、推測 %.0f tok/s\n", nb, dt, gms, bat_rate[nb], spec_rate); }
        for (int i = 0; i < nb; i++) {
            job *j = bj[i];
            if (!ok) { par_fail(j, 500, srv_eng_err(j->sid, "inference engine error (batch decode)")); continue; }
            if (sm_engine_par_bad(E, j->sid)) { par_fail(j, 500, NF_MSG); continue; }
            if (j->np + j->got + 2 >= CTX) { par_done(j, SM_FIN_CTX); continue; }
            if (par_emit(j, nx[i])) act[na++] = j;
        }
    }
    return NULL;
}
// 排隊中就斷線了：直接從佇列拿掉（engine 不必碰它）。回傳 true = 拿掉了
static bool q_cancel(job *j) {
    bool got = false;
    pthread_mutex_lock(&q_mu);
    for (job **p = &q_head, *prev = NULL; *p; prev = *p, p = &(*p)->next)
        if (*p == j) {
            *p = j->next;
            if (q_tail == j) q_tail = prev;
            q_len--;
            got = true;
            break;
        }
    pthread_mutex_unlock(&q_mu);
    if (got) {
        j->fin = SM_FIN_CALLBACK;
        atomic_store(&j->done, true);
        fprintf(stderr, "[par] 用戶端斷線：取消排隊中的請求（prompt %d）\n", j->np);
    }
    return got;
}
// 進場控制（見 wait_est）：前面還要 prefill 的（進行中的 + 排隊的）與這個請求自己的，預估超過 MAX_WAIT_S 秒、而且前面的請求佔了至少 1 秒時拒絕
// （只有自己很長時照收：拒絕也不會變快）。*ra = retry-after 秒數（前面的大約要多久，2…60），*est / *ahead = 預估（秒）
static bool adm_reject(const job *j, int *ra, double *est, double *ahead) {
    if (MAX_WAIT_S <= 0) return false;
    int rem[SM_PAR_MAX + QUEUE_MAX], n = 0;
    bool dec = false;
    pthread_mutex_lock(&st_mu);
    for (int i = 0; i < st_n; i++) {
        if (st_job[i].rem > 0) rem[n++] = st_job[i].rem;
        else dec = true;
    }
    pthread_mutex_unlock(&st_mu);
    pthread_mutex_lock(&q_mu);
    for (const job *q = q_head; q && n < SM_PAR_MAX + QUEUE_MAX; q = q->next) rem[n++] = q->est_new;
    pthread_mutex_unlock(&q_mu);
    *est = wait_est(rem, n, j->est_new, dec, pf_rate, ahead);
    if (*est <= MAX_WAIT_S || *ahead < 1) return false;
    if (rej_overdue(ids_hash(j->ids, j->np), sm_now(), 2 * MAX_WAIT_S)) {
        fprintf(stderr, "[par] 預估 %.0f 秒，但這個 prompt 已經被拒絕超過 %.0f 秒：照收\n", *est, 2 * MAX_WAIT_S);
        return false;
    }
    *ra = (int)(*ahead + 0.999);
    *ra = *ra < 2 ? 2 : *ra > 60 ? 60 : *ra;
    return true;
}
static void par_chat(conn *c, const char *body, size_t blen, bool openai) {
    job *j = chat_begin(c, body, blen, openai);
    if (!j) return;
    j->sid = -1;
    pthread_mutex_lock(&q_mu);
    const bool full = q_len >= QUEUE_MAX;
    pthread_mutex_unlock(&q_mu);
    if (atomic_load(&stopping)) {
        respond_err(c, 529, STOP_MSG);
        job_free(j);
        return;
    }
    if (full) { // 還沒送任何東西：回 HTTP 529，Claude Code 會退避重試
        respond_err(c, 529, "overloaded: too many queued requests");
        fprintf(stderr, "[par] 排隊已滿（%d 個）：回 529\n", QUEUE_MAX);
        job_free(j);
        return;
    }
    { // 要新算的：最近算過的、或進行中的請求共用的前綴不算（後者由 coal_plan 合併；COAL_MIN 以下的不合併）
        const int lr = rc_lcp(j->ids, j->np), li = COAL_MIN > 0 ? inf_lcp(j->ids, j->np) : 0;
        j->est_new = j->np - (li >= COAL_MIN && li > lr ? li : lr);
    }
    int ra = 0;
    double est = 0, ahead = 0;
    if (adm_reject(j, &ra, &est, &ahead)) {
        char m[200], h[48];
        snprintf(m, sizeof m, "overloaded: prompt processing would take about %.0f s (%d new prompt tokens); retry later", est, j->est_new);
        snprintf(h, sizeof h, "retry-after: %d\r\n", ra);
        respond_err_x(c, 529, h, m);
        fprintf(stderr, "[par] 預估 %.0f 秒後 prompt 才算完（要新算 %d 個 token，前面的請求佔 %.0f 秒）：回 529、retry-after %d\n", est, j->est_new,
                ahead, ra);
        __atomic_fetch_add(&st_rejected, 1, __ATOMIC_RELAXED);
        job_free(j);
        return;
    }
    stream_start(j);
    inf_put(j);
    pthread_mutex_lock(&q_mu);
    if (q_tail) q_tail->next = j;
    else q_head = j;
    q_tail = j;
    q_len++;
    pthread_cond_signal(&q_cv);
    pthread_mutex_unlock(&q_mu);
    // 等 engine 做完：這段時間輸出在這裡寫出去（keepalive、斷線偵測也在這裡）
    while (!atomic_load(&j->done)) {
        pump_step(c, &j->done);
        if (conn_dead(c) && !atomic_load(&j->done) && q_cancel(j)) break;
    }
    inf_del(j->id);
    chat_end(j);
}

static void handle_count(conn *c, const char *body, size_t blen) {
    char err[256];
    js *b = js_parse(body, blen, err, sizeof err);
    if (!b) { respond_err(c, 400, err); return; }
    chat_req r;
    if (!chat_from_anthropic(b, &r, err, sizeof err)) { respond_err(c, 400, err); js_free(b); return; }
    int tcut;
    trim_loops(&r, &tcut); // 同 chat_begin：數的要是實際送進模型的
    sbuf prompt = {0};
    chat_render(&r, &prompt);
    log_prompt(&prompt);
    int np;
    if (!r.nimg) {
        np = sm_tok_encode(TK, prompt.p, prompt.n, NULL, 0);
    } else { // 圖片：每張 N + 2 個（N 由檔頭算，不必解碼像素）
        const int n = r.nimg;
        uint8_t **bytes = calloc((size_t)n, sizeof *bytes);
        size_t *nb = calloc((size_t)n, sizeof *nb);
        int *gh = calloc((size_t)n, sizeof *gh), *gw = calloc((size_t)n, sizeof *gw);
        char m[320] = "out of memory";
        int code = !bytes || !nb || !gh || !gw ? 500 : vis_probe_all(&r, bytes, nb, gh, gw, m, sizeof m);
        if (!code && (np = vis_encode_prompt(&prompt, n, gh, gw, NULL, NULL, 0)) < 0) {
            code = 400;
            snprintf(m, sizeof m, "image placeholder mismatch in the prompt (a message contains the private-use character U+F0E02)");
        }
        for (int k = 0; bytes && k < n; k++) free(bytes[k]);
        free(bytes);
        free(nb);
        free(gh);
        free(gw);
        if (code) {
            respond_err(c, code, m);
            sb_free(&prompt);
            chat_free(&r);
            js_free(b);
            return;
        }
    }
    char o[64];
    const int n = snprintf(o, sizeof o, "{\"input_tokens\":%d}", np);
    respond(c, 200, "application/json", o, (size_t)n);
    sb_free(&prompt);
    chat_free(&r);
    js_free(b);
}

// 一個連線：讀請求 → 處理 → 把輸出寫完 → 關掉。par：--parallel（生成交給 engine 執行緒），否則在這個執行緒生成
static void serve_conn(int fd, bool par) {
    const int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
#ifdef SO_NOSIGPIPE // Linux 沒有 SO_NOSIGPIPE；main 已經 signal(SIGPIPE, SIG_IGN)
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
    const struct timeval rt = {.tv_sec = RCVTIMEO_S}, st = {.tv_sec = SNDTIMEO_S};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rt, sizeof rt);
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &st, sizeof st);
    conn c;
    conn_init(&c, fd);
    char method[16], path[1024], emsg[160];
    size_t blen = 0;
    int status = 0;
    char *body = read_req(&c, method, path, &blen, &status, emsg, sizeof emsg);
    if (body) {
        char *q = strchr(path, '?');
        if (q) *q = 0;
        const char *qs = q ? q + 1 : "";
        const char *p = path;
        if (!strncmp(p, "/v1/v1/", 7)) p += 3; // base URL 多寫了一次 /v1（同 Strata）
        const bool post = !strcmp(method, "POST"), get = !strcmp(method, "GET");
        if (post && !strcmp(p, "/v1/messages")) (par ? par_chat : handle_chat)(&c, body, blen, false);
        else if (post && !strcmp(p, "/v1/chat/completions")) (par ? par_chat : handle_chat)(&c, body, blen, true);
        else if (post && !strcmp(p, "/v1/messages/count_tokens")) handle_count(&c, body, blen);
        else if (get && (!strcmp(p, "/v1/models") || !strcmp(p, "/models"))) {
            char m[512];
            snprintf(m, sizeof m, "{\"object\":\"list\",\"data\":[{\"id\":\"%s\",\"object\":\"model\",\"type\":\"model\",\"display_name\":\"%s\","
                     "\"input_modalities\":[\"text\"%s]}]}", // 有 vision 權重時多 "image"
                     MODEL_ID, MODEL_NAME, VIS_OK ? ",\"image\"" : "");
            respond(&c, 200, "application/json", m, strlen(m));
        } else if (!strcmp(p, "/health")) respond(&c, 200, "application/json", "{\"ok\":true}", 11);
        else if (get && (!strcmp(p, "/dashboard") || !strcmp(p, "/"))) respond(&c, 200, "text/html; charset=utf-8", dashboard_html, sizeof dashboard_html);
        else if (get && !strcmp(p, "/status")) handle_status(&c, qs);
        else {
            char m[1100];
            snprintf(m, sizeof m, "not found: %s %s", method, path);
            respond_err(&c, 404, m);
        }
        free(body);
    } else if (status) {
        fprintf(stderr, "[http] 請求有問題（%d）：%s\n", status, emsg);
        respond_err(&c, status, emsg);
    }
    pump_drain(&c);
    close(fd);
    conn_free(&c);
}

// --parallel：一個連線（執行緒）
static void *conn_main(void *arg) {
    const int fd = *(int *)arg;
    free(arg);
    serve_conn(fd, true);
    return NULL;
}

int main(int argc, char **argv) {
    int port = 8080, ctx = 131072;
    const char *host = "127.0.0.1", *cache_dir = "cache"; // 持久化前綴快取（SSD），"" = 不用
    const char *stats_file = NULL; // 累計數字的檔案：NULL = cache_dir/stats.json（cache_dir 是 "" 時不保留），"" = 不保留
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--version")) { printf("salmon-engine %s\n", SM_VERSION); return 0; }
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--help") || !strcmp(argv[i], "-h")) {
            printf("salmon-engine %s: Anthropic / OpenAI compatible server for Qwen4-35B-A3B on NVIDIA DGX Spark (CUDA) and Apple silicon (Metal)\n\n"
                   "usage: salmon-serve [--model DIR] [--port 8080] [--host 127.0.0.1] [--ctx 131072]\n"
                   "                     [--cache-dir cache] [--stats-file PATH] [--slots N] [--anthropic-thinking on_request|always] [--version]\n\n"
                   "  --model DIR     model directory (default models/qwen4-ultra)\n"
                   "                  CUDA: the official Strata files (Ultra.strata, MTP.strata, PLE-Q8_0.gguf, tokenizer/) or a qwen4exp GGUF\n"
                   "                  (e.g. Qwen4-35B-A3B-Uncensored-Q8_0.gguf, optional mtp-*.gguf); image input needs the vision\n"
                   "                  weights in the same directory (*Vision.strata or mmproj-*.gguf), otherwise images get HTTP 400\n"
                   "                  Metal: a qwen4exp GGUF only; MTP files are not used and images get HTTP 400\n"
                   "  --cache-dir D   SSD prefix cache (\"\" = off); also holds stats.json (lifetime totals)\n"
                   "  --stats-file F  lifetime totals + per-day usage (default D/stats.json, \"\" = off); saved every 30 s and on SIGTERM/SIGINT\n"
                   "  --slots N       KV slots, each caches one conversation (default: CUDA as many as memory allows, Metal %d)\n"
                   "  --anthropic-thinking M  Anthropic requests that do not ask for thinking: on_request (default, no thinking) or always\n"
                   "  --image-max-tokens N  tokens per image (64..16384, default %d); larger images are resized down like HF smart_resize\n"
                   "  --image-max-mb N      bytes per image after base64 decoding (default 20)\n"
                   "  --image-max-pixels N  source pixels per image, width x height (default 89478485)\n"
                   "  --max-body-mb N       request body size, inline images included (default 256)\n\n"
                   "endpoints: POST /v1/messages, /v1/messages/count_tokens, /v1/chat/completions; GET /v1/models, /health, /status[?days=N], /dashboard\n",
                   SM_VERSION, PAR_DEF, IMG_MAX_TOKENS_DEF);
            return 0;
        }
    for (int i = 1; i < argc; i++) {
        // v1.8.0 的選項：CUDA engine 沒有實作（SALMON_INT8 / SALMON_LM_TC / SALMON_EXACT_SPEC 在 engine 沒有讀取者）。照舊接受（不吃掉下一個參數），只印說明
        if (!strcmp(argv[i], "--int8") || !strcmp(argv[i], "--int8-qk") || !strcmp(argv[i], "--int8-hyper") || !strcmp(argv[i], "--fast-head") ||
            !strcmp(argv[i], "--exact-spec")) {
            fprintf(stderr, "⚠️  %s 沒有作用（v1.8.0 的選項，CUDA engine 沒有實作），忽略\n", argv[i]);
            continue;
        }
        if (!strcmp(argv[i], "--parallel") && (i + 1 >= argc || argv[i + 1][0] < '0' || argv[i + 1][0] > '9')) { PAR = PAR_DEF; continue; } // 不給數字：預設的上限
        if (i + 1 >= argc) break;
        if (!strcmp(argv[i], "--gguf")) { MODEL_DIR = argv[i + 1]; fprintf(stderr, "⚠️  --gguf 是舊選項，等同 --model %s\n", argv[i + 1]); }
        else if (!strcmp(argv[i], "--port")) port = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--ctx")) ctx = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--host")) host = argv[i + 1];
        else if (!strcmp(argv[i], "--model")) MODEL_DIR = argv[i + 1];
        else if (!strcmp(argv[i], "--slots")) setenv("SALMON_SLOTS", argv[i + 1], 1);
        else if (!strcmp(argv[i], "--cache-dir")) cache_dir = argv[i + 1];
        else if (!strcmp(argv[i], "--stats-file")) stats_file = argv[i + 1];
        else if (!strcmp(argv[i], "--parallel")) PAR = atoi(argv[i + 1]);
        else if (!strcmp(argv[i], "--image-max-tokens")) { // 圖片
            IMG_MAX_TOKENS = atoi(argv[i + 1]);
            if (IMG_MAX_TOKENS < SM_VIS_MIN_TOKENS || IMG_MAX_TOKENS > SM_VIS_MAX_TOKENS) {
                fprintf(stderr, "❌ --image-max-tokens 要在 %d…%d 之間\n", SM_VIS_MIN_TOKENS, SM_VIS_MAX_TOKENS);
                return 1;
            }
        } else if (!strcmp(argv[i], "--image-max-mb") || !strcmp(argv[i], "--max-body-mb")) {
            const double v = atof(argv[i + 1]);
            if (!(v > 0 && v <= 4096)) { fprintf(stderr, "❌ %s 要在 0…4096 之間\n", argv[i]); return 1; }
            *(argv[i][2] == 'i' ? &IMG_MAX_BYTES : &BODY_MAX) = (size_t)(v * 1048576.0);
        } else if (!strcmp(argv[i], "--image-max-pixels")) {
            IMG_MAX_PIXELS = atoll(argv[i + 1]);
            if (IMG_MAX_PIXELS < 1024 || IMG_MAX_PIXELS > 89478485) { fprintf(stderr, "❌ --image-max-pixels 要在 1024…89478485 之間\n"); return 1; }
        }
        else if (!strcmp(argv[i], "--anthropic-thinking")) { // Anthropic 請求沒提思考時：on_request（預設，不思考）/ always（思考）
            if (strcmp(argv[i + 1], "always") && strcmp(argv[i + 1], "on_request")) { fprintf(stderr, "❌ --anthropic-thinking 要是 on_request 或 always\n"); return 1; }
            chat_think_unasked = !strcmp(argv[i + 1], "always");
        }
        i++;
    }
    // ≤ 8 個對話一起 decode 與單獨跑逐位元相同（README 的 Correctness）
    if (PAR > SM_PAR_MAX) PAR = SM_PAR_MAX;
    if (PAR > 1) { // slot 數：沒指定時只受記憶體限制（slot_min），至少每個並發的對話一個。--parallel 1 沒有 mem_guard：照 env_slots 的 3 組
        const char *v = getenv("SALMON_SLOTS");
        long long n = v && *v ? atoll(v) : sm_engine_mem.slot_min ? (long long)(plat_mem_total() / sm_engine_mem.slot_min) : 0;
        char s[24];
        snprintf(s, sizeof s, "%lld", n < PAR ? PAR : n);
        setenv("SALMON_SLOTS", s, 1);
    }
    signal(SIGPIPE, SIG_IGN);
    diag_install(60); // diag：遺言 handler + atexit + 每 60 秒的記憶體紀錄（要在 lt_start 之前：它接手 SIGTERM / SIGINT）
    { // 累計數字（跨重啟）：--stats-file，或 cache_dir/stats.json
        char sp[1100];
        if (!stats_file) { if (*cache_dir) snprintf(sp, sizeof sp, "%s/stats.json", cache_dir); else sp[0] = 0; }
        else snprintf(sp, sizeof sp, "%s", stats_file);
        lt_init(*sp ? sp : NULL);
        lt_start();
    }
    char err[1024];
    if (getenv("SALMON_PAR_SLICE_MAX")) SLICE_MAX_N = atoi(getenv("SALMON_PAR_SLICE_MAX"));
    if (getenv("SALMON_PAR_CHUNK_MS") && atof(getenv("SALMON_PAR_CHUNK_MS")) > 0) PF_SEG_MS = atof(getenv("SALMON_PAR_CHUNK_MS"));
    if (getenv("SALMON_PAR_DECODE_MS")) DEC_MIN_MS = atof(getenv("SALMON_PAR_DECODE_MS"));
    if (getenv("SALMON_COAL_MIN")) COAL_MIN = atoi(getenv("SALMON_COAL_MIN")); // 合併前綴相同的 prefill 的門檻（token；0 = 關）
    if (getenv("SALMON_PAR_CB")) CB = atoi(getenv("SALMON_PAR_CB")) > 0;
    if (getenv("SALMON_MAX_WAIT_S")) MAX_WAIT_S = atof(getenv("SALMON_MAX_WAIT_S"));
    MEM_LEVEL_MIN = sm_engine_mem.level_min;
    if (getenv("SALMON_MEM_LEVEL_MIN")) MEM_LEVEL_MIN = atoi(getenv("SALMON_MEM_LEVEL_MIN"));
    const double t0 = sm_now();
    CTX = ctx;
    E = sm_engine_open(MODEL_DIR, ctx, err, sizeof err);
    if (!E) { fprintf(stderr, "❌ %s\n", err); return 1; }
    // 模型目錄的種類由 src/core/model.c 分辨（官方 Ultra 或 GGUF）。GGUF：tokenizer 用分類好的主檔（目錄裡還有 mtp-*.gguf、mmproj-*.gguf，
    // 不靠檔名順序找），模型名稱用主檔檔名
    const sm_model *mm = sm_engine_model(E);
    PROFILE = sm_engine_backend_name();
    const bool gguf = mm->src == SM_SRC_GGUF;
    if (gguf) {
        const char *b = strrchr(mm->gguf_path, '/');
        b = b ? b + 1 : mm->gguf_path;
        size_t n = 0;
        for (; b[n] && n + 1 < sizeof MODEL_ID; n++) MODEL_ID[n] = isalnum((unsigned char)b[n]) || strchr("._-", b[n]) ? b[n] : '_';
        MODEL_ID[n] = 0;
        if (n > 5 && !strcmp(MODEL_ID + n - 5, ".gguf")) MODEL_ID[n - 5] = 0;
        snprintf(MODEL_NAME, sizeof MODEL_NAME, "%s (GGUF, salmon-engine)", MODEL_ID);
        PROFILE = "gguf";
    }
    TK = sm_tok_open_any(MODEL_DIR, gguf ? mm->gguf_path : NULL, err, sizeof err);
    if (!TK) { fprintf(stderr, "❌ %s\n", err); return 1; }
    IM_END = sm_tok_special(TK, "<|im_end|>");
    EOT = sm_tok_special(TK, "<|endoftext|>");
    // 圖片輸入（只看 vision 檔的檔頭；權重第一張圖才載入）。par_loop 還沒開：這裡就是 engine 執行緒
    sm_vis_set_max_pixels(IMG_MAX_PIXELS); // probe / prep 之後只讀
    const bool vis_avail = sm_engine_vis_available(E);
    if (mm->vis && !vis_avail) VIS_ERR = SM_VIS_E_UNSUPPORTED;
    VIS_OK = vis_avail && sm_tok_special(TK, "<|vision_start|>") >= 0 && sm_tok_special(TK, "<|vision_end|>") >= 0;
    if (VIS_OK) fprintf(stderr, "vision：可以收圖片（JPEG / PNG，每張最多 %d 個 token、%.0f MB、%lld 像素）\n", IMG_MAX_TOKENS, IMG_MAX_BYTES / 1048576.0, IMG_MAX_PIXELS);
    else if (VIS_ERR == SM_VIS_E_UNSUPPORTED) fprintf(stderr, "vision：模型目錄有 vision 權重，但 %s 後端尚未支援圖片輸入：帶圖片的請求回 400\n", sm_engine_backend_name());
    else fprintf(stderr, "vision：模型目錄沒有 vision 權重（*Vision.strata / mmproj-*.gguf）：帶圖片的請求回 400\n");
    { // 思考收尾的 token（</think> 是特殊 token，encode 會認出來）
        const int nw = sm_tok_encode(TK, WRAP_TEXT, strlen(WRAP_TEXT), NULL, 0), nc = sm_tok_encode(TK, CLOSE_TEXT, strlen(CLOSE_TEXT), NULL, 0);
        if (nw > 0 && nw <= (int)(sizeof WRAP_IDS / sizeof *WRAP_IDS)) NWRAP = sm_tok_encode(TK, WRAP_TEXT, strlen(WRAP_TEXT), WRAP_IDS, nw);
        if (nc > 0 && nc <= (int)(sizeof CLOSE_IDS / sizeof *CLOSE_IDS)) NCLOSE = sm_tok_encode(TK, CLOSE_TEXT, strlen(CLOSE_TEXT), CLOSE_IDS, nc);
    }
    fprintf(stderr, "歷史思考的迴圈：%s\n", loop_trim_on() ? "只留迴圈之前的部分（SALMON_NO_LOOP_TRIM=1 關掉）" : "原樣保留（SALMON_NO_LOOP_TRIM）");
    KPF = sm_engine_par_pf_max(E); // kpf：連續批次的 prefill 用多序列 kpf 的一段（sm_engine_par_pfstep）
    MTP = PAR > 1 && sm_engine_par_mtp(E, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL) == 0;
    sm_engine_set_cache_dir(E, cache_dir);
    SYS_CACHE_DIR = cache_dir;
    { // slot 的記憶體預算：SALMON_SLOT_MEM_GB，或「實體記憶體 − 權重檔 − sm_engine_mem.reserve_gb」（至少 4 GB）
        // 權重檔 = engine 實際開的檔：GGUF = 主檔 + MTP sidecar（主檔含留在 CPU 的 PLE 表）；
        // Ultra = *Ultra.strata + *MTP.strata + *PLE-Q8_0.gguf（v1.8.0 照 MLX 目錄算 *.safetensors，Ultra 目錄沒有，會算成 0）
        const unsigned long long mem = plat_mem_total();
        const char *wf[3] = {gguf ? mm->gguf_path : mm->ultra_path, gguf ? mm->gguf_mtp_path : mm->mtp_path, gguf ? NULL : mm->ple_tab.path};
        size_t w = 0;
        for (int i = 0; i < 3; i++) {
            struct stat ws;
            if (wf[i] && !stat(wf[i], &ws)) w += (size_t)ws.st_size;
        }
        const double gb = getenv("SALMON_SLOT_MEM_GB") ? atof(getenv("SALMON_SLOT_MEM_GB")) : ((double)mem - (double)w) / 1e9 - sm_engine_mem.reserve_gb;
        SLOT_BUDGET = SLOT_CAP = (size_t)((gb < 4 ? 4 : gb) * 1e9);
    }
    // 後端還不能生成（M0 的 CUDA engine 是空殼）時跳過所有預熱；server 照常啟動，生成請求回報錯誤原因
    const char *backend_err = sm_engine_backend_error(E);
    if (backend_err) fprintf(stderr, "⚠️  %s：跳過預熱，生成請求會回 500\n", backend_err);
    // 先跑一次短生成：把 prefill / 驗證用的 kernel 都編好
    if (!backend_err) {
        const int32_t w[4] = {760, 6511, 314, 9338};
        sm_gen g = {.temperature = 0, .max_tokens = 4, .stop = NULL, .nstop = 0, .spec = !getenv("SALMON_NO_SPEC")};
        sm_engine_generate_ex(E, w, 4, &g, NULL, NULL, NULL);
        // 驗證 k 個 token 的 kernel 依 k（2…8）分別編譯（vk、dn / gh kernel、router），上面的短生成只用到其中幾個：
        // 每個寬度各驗證一次（同 run 的 SALMON_VB_BENCH 暖機），第一個推測解碼的請求就不必在中途編譯。SALMON_NO_VB_WARM=1 跳過。
        // sm_engine_vb_bench 會改動目前位置之後的 KV / tok、DeltaNet / conv 的暫存狀態：之後 sm_engine_reset，
        // 下一個請求不是從快照恢復（快照是另存的）就是從 0 開始，輸出不受影響
        if (g.spec && !getenv("SALMON_NO_VB_WARM")) {
            const double tw = sm_now();
            const int32_t vt[8] = {760, 6511, 314, 9338, 760, 6511, 314, 9338};
            int nk = 0;
            for (int k = 2; k <= 8; k++) nk += sm_engine_vb_bench(E, vt, k, 1) > 0;
            sm_engine_reset(E);
            fprintf(stderr, "推測解碼驗證 kernel 預熱（%d 種寬度）%.1f 秒\n", nk, sm_now() - tw);
        }
    }
    if (!backend_err && PAR > 1) { // 並發：slot 至少要有並發數那麼多；各個並發數的 kernel 先編好
        const double tw = sm_now();
        bool ok = true;
        int32_t w[4];
        int sids[8];
        const int WB = PAR < 8 ? PAR : 8; // 每步超過 8 個時分組，kernel 只到 8
        const sm_gen wg = {.temperature = 0};
        unsigned long long wr[8] = {0};
        for (int k = 0; k < WB && ok; k++) {
            for (int i = 0; i < 4; i++) w[i] = 760 + 13 * k + i;
            sids[k] = k;
            int d = 0;
            int32_t f;
            if (!sm_engine_par_prefill_tok(E, k, w, 4, 0, &d, NULL, &wg, &wr[k], &f)) { ok = false; break; }
        }
        int32_t t[8] = {0}, nx[8];
        const sm_gen *gv[8];
        unsigned long long *rv[8];
        for (int k = 0; k < 8; k++) { gv[k] = &wg; rv[k] = &wr[k]; }
        for (int r = 0; r < 4 && ok; r++) // 第一次編 kernel，之後量各組大小一步的時間（排程與分組用）
            for (int k = 1; k <= WB; k++)
                if (sm_engine_par_decode(E, sids, t, k, gv, rv, nx, NULL)) { ok = false; break; }
        if (!ok) { fprintf(stderr, "❌ 並發預熱失敗\n"); return 1; }
        fprintf(stderr, "並發最多 %d 個（自動選推測解碼或一起 decode）：kernel 預熱 %.1f 秒；一步 B=1 %.1f ms、B=%d %.1f ms；slot %d 組、記憶體上限 %.0f GB\n", PAR,
                sm_now() - tw, sm_engine_par_cost(E, 1), WB, sm_engine_par_cost(E, WB), sm_engine_par_slots(E), SLOT_BUDGET / 1e9);
    }
    // slot 預算與 MEM_LEVEL_MIN 要一致：slot 用滿預算時，系統可用記憶體還要在 MEM_LEVEL_MIN + level_pad %（餘量給 host 端隨 slot 長的小東西）之上。
    // 否則 slot 還沒到預算、可用記憶體就先低於門檻，mem_guard 每秒放掉一組閒置的 slot，預算形同虛設。預熱的 slot 還在，算回可用的
    if (sm_engine_mem.grow) budget_update(true); // 之後執行中也會重算
    else {
        plat_mem pm = {0};
        const double room = mem_room(&pm);
        if (pm.total) {
            if (room < (double)SLOT_BUDGET) {
                const size_t nb = (size_t)(room < 4e9 ? 4e9 : room);
                fprintf(stderr, "[mem] slot 預算 %.1f GB 用滿時系統可用記憶體會低於 %d%%（現在可用 %.1f GB / %.1f GB）：slot 預算改成 %.1f GB\n",
                        SLOT_BUDGET / 1e9, MEM_LEVEL_MIN, pm.avail / 1e9, pm.total / 1e9, nb / 1e9);
                SLOT_BUDGET = SLOT_CAP = nb;
            }
        }
    }
    if (sm_gpu_keepalive_start(sm_engine_gpu(E))) // 預熱之後才開（載入期間一直有工作）
        fprintf(stderr, "GPU keep-alive：閒置時每 %s ms，最多 %s 秒（SALMON_GPU_KEEPALIVE_MS=0 關掉）\n",
                getenv("SALMON_GPU_KEEPALIVE_MS") ? getenv("SALMON_GPU_KEEPALIVE_MS") : "250", getenv("SALMON_GPU_KEEPALIVE_WINDOW_S") ? getenv("SALMON_GPU_KEEPALIVE_WINDOW_S") : "120");
    fprintf(stderr, "salmon-engine %s：模型載入與預熱 %.1f 秒，context %d%s%s%s，監聽 http://%s:%d\n", SM_VERSION, sm_now() - t0, ctx,
            gguf ? "，GGUF " : "", gguf ? mm->gguf_path : "", gguf && !mm->has_mtp ? "（沒有 MTP sidecar）" : "", host, port);
    T_START = sm_now();
    lt_serving();
    const int ls = socket(AF_INET, SOCK_STREAM, 0);
    const int one = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    struct sockaddr_in a = {.sin_family = AF_INET, .sin_port = htons((uint16_t)port)};
    inet_pton(AF_INET, host, &a.sin_addr);
    if (bind(ls, (struct sockaddr *)&a, sizeof a) < 0 || listen(ls, 16) < 0) { perror("bind/listen"); return 1; }
    if (PAR > 1) {
        pthread_t th;
        atomic_store(&par_up, !pthread_create(&th, NULL, par_loop, NULL));
        for (;;) { // 每個連線一個執行緒
            const int fd = accept(ls, NULL, NULL);
            if (fd < 0) continue;
            int *a2 = malloc(sizeof(int));
            if (!a2) { close(fd); continue; }
            *a2 = fd;
            pthread_t ct;
            pthread_attr_t at;
            pthread_attr_init(&at);
            pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
            pthread_attr_setstacksize(&at, 8 << 20);
            if (pthread_create(&ct, &at, conn_main, a2)) { close(fd); free(a2); }
            pthread_attr_destroy(&at);
        }
    }
    for (;;) {
        const int fd = accept(ls, NULL, NULL);
        if (fd < 0) continue;
        serve_conn(fd, false);
    }
}
