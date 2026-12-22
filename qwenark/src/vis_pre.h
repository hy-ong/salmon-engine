// qwenark: vision 前處理（CPU）。對齊 HF transformers 5.27 的 Qwen4 路徑（以 HF 為準）：
//   Qwen4VLProcessor → image_processor.fetch_images（torchvision decode_image，mode RGB，套用 EXIF 方向）
//   → Qwen2VLImageProcessor（torchvision 後端）：smart_resize（factor 32）→ tvF.resize(uint8, BICUBIC, antialias=True)
//   → 融合的 rescale＋normalize：(u8 − 127.5f) / 127.5f（float32 除法）→ 依 2×2 merge 區塊順序 patchify。
// 解碼：JPEG 用 libjpeg-turbo（系統的 libjpeg.so.8，照 torchvision decode_jpeg 的呼叫方式），PNG 用 src/third_party/stb_image.h。
//
// 與 HF 的對齊（tests/vis/pre_test.c 對 HF 傾印逐位元檢查）：
//   - PNG：解碼、透明度（直接丟掉 alpha，不和白底合成；與 HF 的 URL / base64 / 路徑輸入相同）、灰階轉 RGB（複製三份）、
//     調色盤含 tRNS（取調色盤的 RGB）、Adam7 交錯、eXIf 方向：逐位元相同。
//   - resize（PyTorch 2.10 CPU 的 uint8 antialias bicubic：Pillow 式的 int16 定點權重、先水平後垂直、中間結果存 uint8）、
//     normalize、patchify：給同一份 uint8 RGB 時逐位元相同。
//   - JPEG：解碼（baseline、progressive、各種色度取樣、灰階、CMYK/YCCK）、APP1 的 EXIF 方向：逐位元相同
//     （libjpeg-turbo 2.1.5 與 3.1.2、SIMD 開或關結果都相同，見 src/third_party/README.md）。資料不完整的 JPEG 與 HF 一樣報錯。
//   - 明確拒絕（回傳錯誤碼，不會崩潰）：WebP 與其他非 JPEG/PNG 格式、16-bit PNG（HF 的 torchvision 路徑會把 uint16 當
//     0–255 正規化，得到最大 513 的值，不是有意義的行為）、長寬比 > 200（HF 的 smart_resize 會丟 ValueError）、
//     解碼前的像素數超過上限、損壞的檔案。
#pragma once
#include <stddef.h>
#include <stdint.h>

enum {
    VIS_OK = 0,
    VIS_E_ARG = -1,        // 參數錯誤（NULL、len 0、選項不合理）
    VIS_E_FORMAT = -2,     // 不支援的格式（WebP、GIF、BMP、…；只收 JPEG、PNG）
    VIS_E_16BIT = -3,      // 16-bit PNG（不支援）
    VIS_E_DECODE = -4,     // 損壞、不完整，或解碼器不支援的 JPEG/PNG 變體（12-bit／無損 JPEG…）
    VIS_E_TOO_LARGE = -5,  // 原圖像素數超過 max_src_pixels
    VIS_E_ASPECT = -6,     // 長寬比 > 200（與 HF 相同的檢查）
    VIS_E_NOMEM = -7,
};

// patch / merge 的固定參數（Qwen4 vision：patch 16、temporal 2、merge 2）
#define VIS_PATCH 16
#define VIS_TPATCH 2
#define VIS_MERGE 2
#define VIS_FACTOR (VIS_PATCH * VIS_MERGE)                      // 32：resize 後的長寬都是它的倍數
#define VIS_PATCH_DIM (3 * VIS_TPATCH * VIS_PATCH * VIS_PATCH)  // 1536：pixel_values 一列

// HF preprocessor_config.json 的預設：每張圖 64～16384 個 token（像素 65536～16777216）
#define VIS_DEF_MIN_TOKENS 64
#define VIS_DEF_MAX_TOKENS 16384
#define VIS_DEF_MAX_SRC_PIXELS 89478485LL  // 與 PIL 的 MAX_IMAGE_PIXELS 相同（解壓炸彈防護）

typedef struct {
    int min_tokens;          // 0 → VIS_DEF_MIN_TOKENS
    int max_tokens;          // 0 → VIS_DEF_MAX_TOKENS；超過就照 smart_resize 縮小（不是拒絕）
    long long max_src_pixels;// 0 → VIS_DEF_MAX_SRC_PIXELS；解碼前用檔頭的寬高檢查（JPEG 是 jpeg_read_header 的結果）
} vis_pre_opts;

typedef struct {
    int src_w, src_h;   // 解碼並套用 EXIF 方向後的大小
    int w, h;           // smart_resize 後的大小（32 的倍數）
    int gh, gw;         // patch 格數 = h/16、w/16
    int n_tokens;       // gh·gw/4 = 這張圖在主幹佔的 token 數
    uint8_t *rgb;       // resize 後的 RGB，HWC [h][w][3]（malloc，vis_image_free 釋放）
    double ms_decode, ms_orient, ms_resize;  // 各階段時間
} vis_image;

// smart_resize（HF qwen2_vl image_processing 的同名函式；Python 的 round 是四捨六入五成雙）。
// 回傳 VIS_OK 或 VIS_E_ASPECT / VIS_E_ARG。
int vis_smart_resize(int h, int w, int factor, long long min_pixels, long long max_pixels, int *oh, int *ow);

// 解碼 → RGB → EXIF 方向 → smart_resize → bicubic resize。out 由呼叫端提供；失敗時 out->rgb 為 NULL。
int vis_pre_load(const void *buf, size_t len, const vis_pre_opts *opts, vis_image *out);
// 只讀檔頭（JPEG：jpeg_read_header 與 APP1 的方向；PNG：IHDR、16-bit、關鍵 chunk 的 CRC、eXIf）到 smart_resize：
// 填 src_w / src_h / w / h / gh / gw / n_tokens（rgb = NULL，不必 free）。與 vis_pre_load 同一段程式碼，成功時大小一定相同；
// 像素資料壞掉的檔 probe 可能成功、load 才回 VIS_E_DECODE
int vis_pre_probe(const void *buf, size_t len, const vis_pre_opts *opts, vis_image *out);
void vis_image_free(vis_image *im);

// 只做 resize：src 為 HWC [sh][sw][3] uint8，dst 為 HWC [dh][dw][3]（PyTorch 2.10 CPU uint8 antialias bicubic 的算法）。
int vis_resize_bicubic_aa(const uint8_t *src, int sw, int sh, uint8_t *dst, int dw, int dh);

// HF 的 pixel_values：[gh·gw][1536] float32，列序 = (區塊列, 區塊行, 區塊內列, 區塊內行)，
// 一列內 = (通道 3, 時間 2（同一張圖複製）, 16, 16)。值 = (u8 − 127.5f) / 127.5f。
void vis_pixel_values_f32(const vis_image *im, float *out);
// 同上但直接給 bf16（float32 值四捨五入到偶數的 bf16，等於 HF 在 get_image_features 把 pixel_values 轉成 bf16）
void vis_pixel_values_bf16(const vis_image *im, uint16_t *out);
// 單一像素值的對照表（u8 → float32 / bf16 位元），給 GPU 端直接從 uint8 RGB 讀的 kernel 用
float vis_norm_f32(uint8_t v);
uint16_t vis_norm_bf16(uint8_t v);

// 引擎快取用的圖片雜湊（engine.h qw_img.sha）：SHA-256( "QWVIS1\0\0" ‖ u32le w ‖ u32le h ‖ rgb[h][w][3] )。
// encoder 的輸入（resize 後的像素與大小）完全相同 ⇔ 雜湊相同；前處理改版造成像素不同時雜湊自然不同。
void vis_image_sha256(const vis_image *im, uint8_t out[32]);

const char *vis_strerror(int err);
