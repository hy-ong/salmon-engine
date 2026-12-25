// from v1.8.0 (src/tok.h, tag v1.8.0 = 7ca8eec).
// Qwen 的 byte-level BPE tokenizer（讀模型目錄的 vocab.json、merges.txt、tokenizer.json 的特殊 token，或 GGUF 的 tokenizer.ggml.*）
// NFC 正規化只在 tokenizer 本身有做時才做（tokenizer.json 的 normalizer 是 NFC；GGUF 的 tokenizer.ggml.pre 不是 qwen4）。
// Qwen4（tiktoken）不做 NFC
#pragma once
#include <stddef.h>
#include <stdint.h>

// 開好之後只讀：encode / decode 可以在多個執行緒同時呼叫，不用鎖
typedef struct sm_tok sm_tok;

sm_tok *sm_tok_open(const char *model_dir, char *err, size_t errlen);
// 從 GGUF 的 tokenizer.ggml.*（tokens、token_type、merges）讀；path 是 .gguf 檔或放分片的目錄。結果與 tokenizer.json 版相同
sm_tok *sm_tok_open_gguf(const char *path, char *err, size_t errlen);
// model_dir 有 vocab.json 就用 sm_tok_open；否則有 tokenizer/tokenizer.json 或 tokenizer.json 就只讀那一個檔
// （model.vocab、model.merges、added_tokens）；都沒有才用 gguf（沒給時用 model_dir）的 GGUF tokenizer
sm_tok *sm_tok_open_any(const char *model_dir, const char *gguf, char *err, size_t errlen);
void sm_tok_close(sm_tok *t);

// 「後面這個 '<' 是一般文字」的標記（U+F0E00，私用區）：chat_render 把它插在訊息內容裡的特殊 token 字面（"<|im_end|>"、
// "</think>"、"<tool_call>"…）前面；sm_tok_encode 會拿掉標記，並把那段字面當一般文字編碼（不變成控制 token）
#define SM_TOK_PLAIN "\xF3\xB0\xB8\x80"
// 「這裡是 segment 邊界」的標記（U+F0E01，私用區）：Qwen4 的 chat 協定每個 segment 分開 tokenize（encoding_qwen4.py），
// chat_render 在每個 segment 之間插這個標記；sm_tok_encode 拿掉標記，並在這裡強制切開（前後的文字不會併成同一個 pretoken）
#define SM_TOK_SEG "\xF3\xB0\xB8\x81"

// 文字 → token id。特殊 token（<|im_start|> 等）原樣出現在文字裡時直接對應；前面有 SM_TOK_PLAIN 的則當一般文字；
// SM_TOK_SEG 處切開（每段各自 tokenize，等於 tiktoken 逐段 encode 再相接）。
// 回傳 token 數；out 為 NULL 或 cap 不夠時只計數。
int sm_tok_encode(const sm_tok *t, const char *text, size_t len, int32_t *out, int cap);
// len 個位元組最多編成幾個 token（配置 out 用，編一次就好）：一個 token 至少一個位元組；有做 NFC 時 UTF-8 最多先變長成 3 倍
size_t sm_tok_max(const sm_tok *t, size_t len);

// 圖片的位置（U+F0E02，私用區）：chat.c 在內容裡放 SM_TOK_IMG + 十進位編號 + ";"（編號 = chat_req.img 的索引），
// 前後都是 segment 邊界（encoding_qwen4.py 的圖片是自己一個 _sp segment："<|vision_start|><|image_pad|><|vision_end|>"）
#define SM_TOK_IMG "\xF3\xB0\xB8\x82"
typedef struct {
    int32_t vid; // 這張圖每個位置的 id（engine.h 的 sm_img_vid；測試用 248056 = <|image_pad|> 可對 HF 未展開 / 展開的 input_ids）
    int n;       // token 數 N（merge 之後的 gh·gw）
    int r0;      // 輸出：第一個 vid 在結果裡的位置（<|vision_start|> 的下一個）
} sm_tok_img;
// 同 sm_tok_encode，另外把圖片標記展開成 <|vision_start|> + n 個 vid + <|vision_end|>（= HF processor 把一個 <|image_pad|> 換成 N 個）。
// 標記兩側切開、各段照 sm_tok_encode 編碼。每張圖必須剛好出現一次；標記格式錯、編號超出、重複、少了，或 tokenizer 沒有
// <|vision_start|> / <|vision_end|> 時回傳 −1。純文字請求請用 sm_tok_encode（結果相同，這裡只多掃一次標記）
int sm_tok_encode_img(const sm_tok *t, const char *text, size_t len, sm_tok_img *im, int nim, int32_t *out, int cap);

// 一個 token → bytes（UTF-8 片段，可能是不完整的字元）。回傳長度；buf 至少 256 bytes。
int sm_tok_decode1(const sm_tok *t, int32_t id, char *buf);

// 特殊 token 的 id（找不到回傳 −1）
int32_t sm_tok_special(const sm_tok *t, const char *content);
int sm_tok_vocab(const sm_tok *t);
