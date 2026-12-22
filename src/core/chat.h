// qwenark: imported from qwental v1.8.0 (src/chat.h, tag v1.8.0 = 7ca8eec). Changes for qwenark are marked "qwenark:".
// 對話格式：把訊息排成 Qwen4 的 prompt（qwenark: 等同官方的 encoding_qwen4.py），並解析模型輸出（思考、文字、tool call）
#pragma once
#include <stdbool.h>
#include "json.h"

typedef struct {
    char *name;
    js *args; // 物件（擁有）
    char *id;
} chat_call;

typedef struct {
    int role; // CHAT_SYSTEM / USER / ASSISTANT / TOOL
    sbuf content;
    sbuf reasoning; // assistant 的思考
    chat_call *calls;
    int ncalls;
    char *tool_id; // tool 訊息對應的 tool_use id
} chat_msg;

enum { CHAT_SYSTEM, CHAT_USER, CHAT_ASSISTANT, CHAT_TOOL };

// qwenark: 請求裡的一張圖（只收內嵌的 base64：OpenAI image_url / input_image 的 data URL、Anthropic image 的 source.type base64）。
// 位元組的解碼與驗證在 serve.c。b64、mime 指向請求 body 的 js 字串：body 要活得比 chat_req 久
typedef struct {
    const char *b64; // base64 本文（還沒驗證）
    size_t n;
    const char *mime; // 宣告的 media type（Anthropic media_type、data URL 的類型；可為 NULL）：只用在錯誤訊息
    size_t mn;
} chat_img;

typedef struct {
    chat_msg *m;
    int n;
    // qwenark: 圖片（出現在 system / user / tool / assistant 的內容區塊；encoding_qwen4.py 的 _render_content 四種角色都排）。
    // 內容裡圖片的位置放 SM_TOK_IMG + 十進位編號（img 的索引）+ ";"，前後各是一個 segment；chat_render 照原樣排，
    // sm_tok_encode_img 展開成 <|vision_start|> + N 個虛擬 id + <|vision_end|>。排出的順序可能與索引不同（tool 結果重排）
    chat_img *img;
    int nimg;
    char ierr[256]; // qwenark: 解析時遇到不收的圖片 / 影片：第一個錯誤（chat_from_* 回 false 時放進 err）
    // OpenAI 形式的工具陣列 [{"type":"function","function":{...}}]（擁有），可為 NULL。
    // 外層帶 "defer_loading":true 的是延後載入的工具（Anthropic tool search）：不排進 prompt 的 <tools>，但解析器認得它
    js *tools;
    bool thinking;       // false = Reasoning effort off
    const char *effort;  // thinking 時："xhigh"、"high"（預設）、"low"
    bool thinking_asked; // 請求自己指定了思考（thinking / output_config.effort / budget_tokens；OpenAI：reasoning_effort 等）
    bool deferred;       // 有 defer_loading 的工具：解析器把沒宣告的工具名稱也當成 tool call（客戶端會自己執行）
} chat_req;

// Anthropic 請求完全沒提思考（沒有 thinking、effort、budget）時要不要思考。
// 預設 false（"on_request"：不思考——Claude Code 的標題、話題判斷等小請求不用花 token 想）；serve.c 可用旗標改成 true
extern bool chat_think_unasked;

// qwenark: 每個 CHAT_SYSTEM 訊息（開頭或對話中途的 system / developer）各自是一個 system 回合（encoding_qwen4.py）。
// 同一個訊息的多個內容區塊之間有 SM_TOK_SEG（各自 tokenize）。
chat_msg *chat_add(chat_req *r, int role);
void chat_free(chat_req *r);

// Anthropic Messages API 的 request body → chat_req；err 為錯誤訊息
// qwenark: 圖片用 http(s) URL、file_id、不是 base64 的 data URL，或有影片（video / video_url / input_video）時也失敗（err 說明原因；serve 回 400）
bool chat_from_anthropic(const js *body, chat_req *r, char *err, size_t errlen);
// OpenAI Chat Completions 的 request body → chat_req
bool chat_from_openai(const js *body, chat_req *r, char *err, size_t errlen);

// 依 Qwen4 的協定排出 prompt（含 generation prompt "<|im_start|>assistant\n<think>"，effort off 時再加 "</think>"）。
// 每個 segment 前面有 SM_TOK_SEG（tok.h，sm_tok_encode 在那裡切開 = 逐段 tokenize）；資料 segment（訊息內容、思考、工具定義、
// tool call）裡的特殊 token 字面前面會插 SM_TOK_PLAIN，sm_tok_encode 把它們當一般文字編碼；協定本身的標記照常是特殊 token。
// 要看「人讀的」prompt（記錄、比對 encoding_qwen4.py 的 render_string）用 chat_unmark 拿掉兩種標記
// （qwenark: 圖片標記換成 render_string 的 "<|vision_start|><|image_pad|><|vision_end|>"）。
void chat_render(const chat_req *r, sbuf *out);
void chat_unmark(sbuf *s);

// ---------------------------------------------------------------- 串流解析模型輸出
typedef enum { CEV_THINK, CEV_TEXT, CEV_CALL } chat_ev_type;
typedef void (*chat_ev_cb)(void *ctx, chat_ev_type t, const char *s, size_t n, const chat_call *call);

typedef struct {
    int fence_ch, fence_len; // 開著的 code fence（``` 或 ~~~）
    int ticks, lticks;       // 這段落已完成的行裡的反引號數、目前這行的反引號數
    bool blank;              // 目前這行到目前為止只有空白
    int run_ch, run_len;     // 這行開頭連續的 ` 或 ~
    bool in_run, rest3;
    int rest_seq;
    char last;               // 最後一個輸出的字元
} chat_track;

typedef struct chat_pcall chat_pcall;

typedef struct {
    int state; // 0 思考、1 文字、2 tool call、3 思考裡的 tool call
    sbuf pend; // 還不能確定的尾巴（可能是標籤的開頭）
    const js *tools;
    bool has_tools, deferred;
    int ncalls;
    bool text_started; // 文字段是否已輸出過非空白
    bool after_think;  // 思考已在 </think> 結束（之後行首的 </think> 是多餘的，丟掉）
    bool bare;         // 目前的 call 沒有 <tool_call>，直接以 <function= 開頭
    bool drop_close;   // 文字開頭多出來的 </tool_call> 丟掉
    long ckd;          // call 狀態：pend 前面這麼多 byte 已確認沒有結尾標籤（-1 = 出現過：之後有新的 '>' 才完整走一遍）
    long ckn;          // ckd = -1 時上次完整走過的長度
    chat_track tr;
    chat_pcall *pc; // 思考裡的 tool call：等到思考結束（或回合自然結束）才算數
    int npc;
    // 結果（給 serve.c 記錄／回報）
    bool cut_call; // 輸出結束時還在沒寫完的 tool call 裡：當成文字輸出了，沒有變成 tool_use
    int rescued;   // 從思考裡救出來的 tool call 數
    int unread;    // 寫成 <tool_call> 但工具沒宣告、當成文字的次數
} chat_parser;

void chat_parser_init(chat_parser *p, bool thinking, const js *tools);
void chat_parser_feed(chat_parser *p, const char *s, size_t n, chat_ev_cb cb, void *ctx);
// 輸出結束。cut = 因 max_tokens（或取消）被截斷：沒寫完的 tool call 不會變成 tool_use，思考裡的 call 也不算數
void chat_parser_finish(chat_parser *p, bool cut, chat_ev_cb cb, void *ctx);
// 同 chat_parser_finish(p, false, …)（舊介面）
void chat_parser_end(chat_parser *p, chat_ev_cb cb, void *ctx);
void chat_parser_free(chat_parser *p);
