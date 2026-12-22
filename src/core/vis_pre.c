// qwenark: vision 前處理（CPU）。說明與對齊範圍見 vis_pre.h；對照的上游原始碼：
//   PyTorch v2.10.0 aten/src/ATen/native/cpu/UpSampleKernel.cpp（uint8 antialias：_compute_indices_min_size_weights_aa、
//     _compute_index_ranges_int16_weights、basic_loop_aa_horizontal/vertical<uint8_t>、separable_upsample_generic_Nd_kernel_impl）
//   torchvision v0.25.0 csrc/io/image/cpu/exif.h（EXIF 方向的讀法與 8 種轉換）、decode_png.cpp（eXIf）
//   transformers 5.27.1 models/qwen2_vl/image_processing_qwen2_vl.py（smart_resize、patchify）、
//     image_processing_backends.py（融合 rescale＋normalize：mean·255、std·255，tvF.normalize 的 (x−m)/s）
//   torchvision v0.25.0 csrc/io/image/cpu/decode_jpeg.cpp（JPEG：libjpeg-turbo 預設設定、CMYK/YCCK → RGB 的換算、APP1 取方向）
#include "vis_pre.h"

#include <limits.h>
#include <math.h>
#include <setjmp.h>
#include <stdio.h>  // jpeglib.h 需要先有 FILE
#include <stdlib.h>
#include <string.h>
#include <time.h>

// libjpeg-turbo：標頭在 third_party（jpeg8 ABI），連系統的 libjpeg.so.8；理由見 src/third_party/README.md
#include "third_party/libjpeg-turbo/jpeglib.h"
#include "third_party/libjpeg-turbo/jerror.h"

#define STBI_ONLY_PNG  // JPEG 走 libjpeg-turbo（與 HF 的 torchvision 逐位元相同；stb 的 JPEG 解碼差 1–4 LSB）
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STBI_NO_GIF  // STBI_ONLY_* 在標頭後段才定義 STBI_NO_GIF，前段的 static 宣告會留下「宣告未定義」的警告
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#include "third_party/stb_image.h"
#pragma GCC diagnostic pop

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec * 1e-6;
}

const char *vis_strerror(int err) {
    switch (err) {
    case VIS_OK: return "ok";
    case VIS_E_ARG: return "invalid argument";
    case VIS_E_FORMAT: return "unsupported image format (only JPEG and PNG are supported)";
    case VIS_E_16BIT: return "16-bit PNG is not supported";
    case VIS_E_DECODE: return "corrupt or unsupported JPEG/PNG data";
    case VIS_E_TOO_LARGE: return "image has too many pixels";
    case VIS_E_ASPECT: return "image aspect ratio must be smaller than 200";
    case VIS_E_NOMEM: return "out of memory";
    }
    return "unknown error";
}

// ---------------------------------------------------------------- smart_resize
int vis_smart_resize(int h, int w, int factor, long long min_pixels, long long max_pixels, int *oh, int *ow) {
    if (h <= 0 || w <= 0 || factor <= 0 || min_pixels < 0 || max_pixels <= 0 || !oh || !ow) return VIS_E_ARG;
    double hd = h, wd = w;
    if ((h > w ? hd : wd) / (h > w ? wd : hd) > 200) return VIS_E_ASPECT;
    // Python round(): 四捨六入五成雙；nearbyint 在預設捨入模式（FE_TONEAREST）下相同
    long long hb = (long long)nearbyint(hd / factor) * factor;
    long long wb = (long long)nearbyint(wd / factor) * factor;
    if (hb * wb > max_pixels) {
        double beta = sqrt((double)((long long)h * w) / (double)max_pixels);
        hb = (long long)floor(hd / beta / factor) * factor;
        wb = (long long)floor(wd / beta / factor) * factor;
        if (hb < factor) hb = factor;
        if (wb < factor) wb = factor;
    } else if (hb * wb < min_pixels) {
        double beta = sqrt((double)min_pixels / (double)((long long)h * w));
        hb = (long long)ceil(hd * beta / factor) * factor;
        wb = (long long)ceil(wd * beta / factor) * factor;
    }
    if (hb <= 0 || wb <= 0 || hb > INT_MAX || wb > INT_MAX) return VIS_E_ARG;
    *oh = (int)hb;
    *ow = (int)wb;
    return VIS_OK;
}

// ---------------------------------------------------------------- bicubic antialias（uint8）
// 一個軸的權重：每個輸出位置一段連續的輸入 [xmin, xmin+xsize)，int16 定點權重，精度 prec 位
typedef struct {
    int taps;      // max_interp_size
    int prec;      // weights_precision
    int *xmin, *xsize;
    int16_t *w;    // [out][taps]
} axis_w;

static double cubic_aa_filter(double x) {  // PyTorch HelperInterpCubic::aa_filter<double, true>（a = −0.5，同 Pillow）
    const double a = -0.5;
    x = fabs(x);
    if (x < 1.0) return ((a + 2) * x - (a + 3)) * x * x + 1;
    if (x < 2.0) return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
    return 0.0;
}

static void axis_free(axis_w *a) {
    free(a->xmin);
    free(a->xsize);
    free(a->w);
}

static int axis_weights(int in, int out, axis_w *a) {
    memset(a, 0, sizeof *a);
    double scale = (double)in / out;                       // area_pixel_compute_scale（無 scale 參數）
    double support = (scale >= 1.0) ? (4 * 0.5) * scale : 4 * 0.5;
    int taps = (int)ceil(support) * 2 + 1;
    double *wd = malloc(sizeof(double) * (size_t)out * taps);
    a->xmin = malloc(sizeof(int) * (size_t)out);
    a->xsize = malloc(sizeof(int) * (size_t)out);
    a->w = malloc(sizeof(int16_t) * (size_t)out * taps);
    if (!wd || !a->xmin || !a->xsize || !a->w) { free(wd); axis_free(a); return VIS_E_NOMEM; }
    double wt_max = 0.0;
    for (int i = 0; i < out; i++) {
        double center = scale * (i + 0.5);
        double invscale = (scale >= 1.0) ? 1.0 / scale : 1.0;
        long long xmin = (long long)(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        long long xmax = (long long)(center + support + 0.5);
        if (xmax > in) xmax = in;
        long long xsize = xmax - xmin;
        if (xsize < 0) xsize = 0;
        if (xsize > taps) xsize = taps;
        double *wp = wd + (size_t)i * taps, total = 0.0;
        long long j = 0;
        for (; j < xsize; j++) {
            double w = cubic_aa_filter(((double)(j + xmin) - center + 0.5) * invscale);
            wp[j] = w;
            total += w;
        }
        if (total != 0.0)
            for (j = 0; j < xsize; j++) {
                wp[j] /= total;
                if (wp[j] > wt_max) wt_max = wp[j];
            }
        for (; j < taps; j++) wp[j] = 0.0;
        a->xmin[i] = (int)xmin;
        a->xsize[i] = (int)xsize;
    }
    int prec;
    for (prec = 0; prec < 22; ++prec) {
        int next_value = (int)(0.5 + wt_max * (1 << (prec + 1)));
        if (next_value >= (1 << 15)) break;
    }
    for (size_t k = 0; k < (size_t)out * taps; k++) {
        double v = wd[k] * (1 << prec);
        a->w[k] = (int16_t)((v < 0) ? (int)(-0.5 + v) : (int)(0.5 + v));
    }
    free(wd);
    a->taps = taps;
    a->prec = prec;
    return prec > 0 ? VIS_OK : VIS_E_ARG;
}

static inline uint8_t clip8(int v) { return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }

// 水平：src [rows][sw][3] → dst [rows][dw][3]
static void pass_h(const uint8_t *src, int sw, int rows, uint8_t *dst, int dw, const axis_w *a) {
    const int prec = a->prec, half = 1 << (prec - 1);
#pragma omp parallel for schedule(static) if ((long long)rows * dw > 262144)
    for (int y = 0; y < rows; y++) {
        const uint8_t *s = src + (size_t)y * sw * 3;
        uint8_t *d = dst + (size_t)y * dw * 3;
        for (int x = 0; x < dw; x++) {
            const uint8_t *p = s + (size_t)a->xmin[x] * 3;
            const int16_t *w = a->w + (size_t)x * a->taps;
            int r = half, g = half, b = half;
            for (int j = 0, n = a->xsize[x]; j < n; j++) {
                r += p[3 * j + 0] * w[j];
                g += p[3 * j + 1] * w[j];
                b += p[3 * j + 2] * w[j];
            }
            d[3 * x + 0] = clip8(r >> prec);
            d[3 * x + 1] = clip8(g >> prec);
            d[3 * x + 2] = clip8(b >> prec);
        }
    }
}

// 垂直：src [sh][rowlen] → dst [dh][rowlen]（rowlen = 寬 × 3）
static void pass_v(const uint8_t *src, int rowlen, uint8_t *dst, int dh, const axis_w *a) {
    const int prec = a->prec, half = 1 << (prec - 1);
#pragma omp parallel if ((long long)dh * rowlen > 786432)
    {
        int *acc = malloc(sizeof(int) * (size_t)rowlen);
#pragma omp for schedule(static)
        for (int y = 0; y < dh; y++) {
            const int16_t *w = a->w + (size_t)y * a->taps;
            const uint8_t *s0 = src + (size_t)a->xmin[y] * rowlen;
            uint8_t *d = dst + (size_t)y * rowlen;
            if (!acc) {  // 配置失敗時退回逐點（結果相同）
                for (int k = 0; k < rowlen; k++) {
                    int v = half;
                    for (int j = 0; j < a->xsize[y]; j++) v += s0[(size_t)j * rowlen + k] * w[j];
                    d[k] = clip8(v >> prec);
                }
                continue;
            }
            for (int k = 0; k < rowlen; k++) acc[k] = half;
            for (int j = 0, n = a->xsize[y]; j < n; j++) {
                const uint8_t *s = s0 + (size_t)j * rowlen;
                const int wj = w[j];
                for (int k = 0; k < rowlen; k++) acc[k] += s[k] * wj;
            }
            for (int k = 0; k < rowlen; k++) d[k] = clip8(acc[k] >> prec);
        }
        free(acc);
    }
}

int vis_resize_bicubic_aa(const uint8_t *src, int sw, int sh, uint8_t *dst, int dw, int dh) {
    if (!src || !dst || sw <= 0 || sh <= 0 || dw <= 0 || dh <= 0) return VIS_E_ARG;
    if (sw == dw && sh == dh) {  // torchvision：大小相同直接回傳原圖
        memcpy(dst, src, (size_t)sw * sh * 3);
        return VIS_OK;
    }
    int rc;
    if (sw != dw && sh != dh) {  // 先水平（輸入全部列）再垂直，中間結果是 uint8
        axis_w ax, ay;
        if ((rc = axis_weights(sw, dw, &ax))) return rc;
        if ((rc = axis_weights(sh, dh, &ay))) { axis_free(&ax); return rc; }
        uint8_t *tmp = malloc((size_t)sh * dw * 3);
        if (!tmp) { axis_free(&ax); axis_free(&ay); return VIS_E_NOMEM; }
        pass_h(src, sw, sh, tmp, dw, &ax);
        pass_v(tmp, dw * 3, dst, dh, &ay);
        free(tmp);
        axis_free(&ax);
        axis_free(&ay);
    } else if (sw != dw) {
        axis_w ax;
        if ((rc = axis_weights(sw, dw, &ax))) return rc;
        pass_h(src, sw, sh, dst, dw, &ax);
        axis_free(&ax);
    } else {
        axis_w ay;
        if ((rc = axis_weights(sh, dh, &ay))) return rc;
        pass_v(src, sw * 3, dst, dh, &ay);
        axis_free(&ay);
    }
    return VIS_OK;
}

// ---------------------------------------------------------------- EXIF 方向（照 torchvision exif.h 的讀法）
typedef struct { const uint8_t *p; size_t n; int le; } exr;
static unsigned ex16(const exr *e, size_t off) {
    if (off + 1 >= e->n) return 0xFFFF;  // INCORRECT_TAG
    return e->le ? (unsigned)(e->p[off] | e->p[off + 1] << 8) : (unsigned)(e->p[off] << 8 | e->p[off + 1]);
}
static uint32_t ex32(const exr *e, size_t off) {
    if (off + 3 >= e->n) return 0xFFFF;  // torchvision 回傳 uint16 的 −1 轉成 uint32
    const uint8_t *q = e->p + off;
    return e->le ? (uint32_t)q[0] | (uint32_t)q[1] << 8 | (uint32_t)q[2] << 16 | (uint32_t)q[3] << 24
                 : (uint32_t)q[0] << 24 | (uint32_t)q[1] << 16 | (uint32_t)q[2] << 8 | (uint32_t)q[3];
}
static int tiff_orientation(const uint8_t *p, size_t n) {
    exr e = {p, n, 0};
    // get_endianness：只有 p[0]==p[1]=='I' 才是小端；其他（含 0）都走大端分支
    e.le = (n >= 1 && !(n > 1 && p[0] != p[1]) && p[0] == 'I');
    if (ex16(&e, 2) != 0x2a) return -1;
    size_t off = ex32(&e, 4);
    size_t num = ex16(&e, off);
    off += 2;
    for (size_t i = 0; i < num; i++) {
        unsigned tag = ex16(&e, off);
        if (tag == 0xFFFF) break;
        if (tag == 0x0112) return (int)ex16(&e, off + 8);
        off += 12;
    }
    return -1;
}

// ---------------------------------------------------------------- JPEG（libjpeg-turbo，照 torchvision decode_jpeg.cpp／common_jpeg）：
// 預設的 DCT（JDCT_ISLOW）與 fancy upsampling；CMYK/YCCK 讀成 CMYK 再用 Pillow 的式子換成 RGB；
// 資料提早結束 → 錯誤（torchvision 的 source manager 在 fill_input_buffer 直接報錯，不像 jpeg_mem_src 補 EOI）；
// 其他 libjpeg 警告不算錯。錯誤 → VIS_E_DECODE（記憶體不足 → VIS_E_NOMEM）
typedef struct {
    struct jpeg_error_mgr pub;
    jmp_buf jb;
} vis_jerr;

static void vis_jerr_exit(j_common_ptr ci) { longjmp(((vis_jerr *)ci->err)->jb, 1); }
static void vis_jerr_silent(j_common_ptr ci) { (void)ci; }  // 不印到 stderr

// torchvision torch_jpeg_set_source_mgr 的 source manager（整段資料一次給；用完就是錯誤；跳過超出 → 只剩一個 EOI 位元組）
static const JOCTET vis_eoi[1] = {JPEG_EOI};
static void vis_src_init(j_decompress_ptr ci) { (void)ci; }
static boolean vis_src_fill(j_decompress_ptr ci) {
    ci->err->msg_code = JERR_INPUT_EOF;
    longjmp(((vis_jerr *)ci->err)->jb, 1);
}
static void vis_src_skip(j_decompress_ptr ci, long n) {
    struct jpeg_source_mgr *s = ci->src;
    if (s->bytes_in_buffer < (size_t)n) {
        s->next_input_byte = vis_eoi;
        s->bytes_in_buffer = 1;
    } else {
        s->next_input_byte += n;
        s->bytes_in_buffer -= (size_t)n;
    }
}
static void vis_src_term(j_decompress_ptr ci) { (void)ci; }

static inline uint8_t cmyk_rgb(int k, int cmy) {  // torchvision clamped_cmyk_rgb_convert（Pillow Convert.c）
    int v = k * cmy + 128;
    v = ((v >> 8) + v) >> 8;
    v = k - v;
    return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v);
}

// 讀檔頭 → 檢查像素上限 → 取 EXIF 方向 → 回呼 plan（smart_resize）→ 解碼成 RGB。*px 為 malloc 的 [h][w][3]
// ppx = NULL：只讀檔頭（寬高、方向；不配置、不解碼像素：vis_pre_probe）
static int jpeg_decode(const uint8_t *b, size_t len, long long max_px, int *pw, int *ph, int *pori, uint8_t **ppx) {
    struct jpeg_decompress_struct ci;
    vis_jerr je;
    uint8_t *volatile px = NULL, *volatile line = NULL;
    ci.err = jpeg_std_error(&je.pub);
    je.pub.error_exit = vis_jerr_exit;
    je.pub.output_message = vis_jerr_silent;
    if (setjmp(je.jb)) {
        int nomem = je.pub.msg_code == JERR_OUT_OF_MEMORY;
        jpeg_destroy_decompress(&ci);
        free(px);
        free(line);
        return nomem ? VIS_E_NOMEM : VIS_E_DECODE;
    }
    jpeg_create_decompress(&ci);
    struct jpeg_source_mgr src = {.next_input_byte = b, .bytes_in_buffer = len, .init_source = vis_src_init,
                                  .fill_input_buffer = vis_src_fill, .skip_input_data = vis_src_skip,
                                  .resync_to_restart = jpeg_resync_to_restart, .term_source = vis_src_term};
    ci.src = &src;
    jpeg_save_markers(&ci, JPEG_APP0 + 1, 0xffff);
    jpeg_read_header(&ci, TRUE);
    int cmyk = ci.jpeg_color_space == JCS_CMYK || ci.jpeg_color_space == JCS_YCCK;
    ci.out_color_space = cmyk ? JCS_CMYK : JCS_RGB;
    jpeg_calc_output_dimensions(&ci);
    int w = (int)ci.output_width, h = (int)ci.output_height;
    if (w <= 0 || h <= 0) longjmp(je.jb, 1);
    if ((long long)w * h > max_px) {
        jpeg_destroy_decompress(&ci);
        return VIS_E_TOO_LARGE;
    }
    int ori = -1;  // torchvision fetch_jpeg_exif_orientation：第一個 APP1，略過前 6 個位元組
    for (jpeg_saved_marker_ptr m = ci.marker_list; m; m = m->next)
        if (m->marker == JPEG_APP0 + 1) {
            if (m->data_length > 6) ori = tiff_orientation(m->data + 6, m->data_length - 6);
            break;
        }
    if (!ppx) {
        jpeg_destroy_decompress(&ci);
        *pw = w;
        *ph = h;
        *pori = ori;
        return VIS_OK;
    }
    px = malloc((size_t)w * h * 3);
    if (cmyk) line = malloc((size_t)w * 4);
    if (!px || (cmyk && !line)) {
        jpeg_destroy_decompress(&ci);
        free(px);
        free(line);
        return VIS_E_NOMEM;
    }
    jpeg_start_decompress(&ci);
    if (ci.output_components != (cmyk ? 4 : 3)) longjmp(je.jb, 1);
    while (ci.output_scanline < ci.output_height) {
        uint8_t *row = px + (size_t)ci.output_scanline * w * 3;
        JSAMPROW r = cmyk ? line : row;
        if (jpeg_read_scanlines(&ci, &r, 1) != 1) longjmp(je.jb, 1);
        if (cmyk)
            for (int x = 0; x < w; x++) {
                int k = line[4 * x + 3];
                row[3 * x] = cmyk_rgb(k, 255 - line[4 * x]);
                row[3 * x + 1] = cmyk_rgb(k, 255 - line[4 * x + 1]);
                row[3 * x + 2] = cmyk_rgb(k, 255 - line[4 * x + 2]);
            }
    }
    jpeg_finish_decompress(&ci);
    jpeg_destroy_decompress(&ci);
    free(line);
    *pw = w;
    *ph = h;
    *pori = ori;
    *ppx = px;
    return VIS_OK;
}

// ---------------------------------------------------------------- PNG chunk CRC（stb_image 不檢查；libpng 預設：
// 關鍵 chunk 的 CRC 錯 → 錯誤，輔助 chunk 的 CRC 錯 → 警告並丟掉該 chunk。這裡照 libpng）
#if defined(__aarch64__)
#include <arm_acle.h>
__attribute__((target("+crc"))) static uint32_t crc32_upd(uint32_t c, const uint8_t *p, size_t n) {
    for (; n >= 8; n -= 8, p += 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        c = __crc32d(c, v);
    }
    for (; n; n--) c = __crc32b(c, *p++);
    return c;
}
#else
static uint32_t crc32_upd(uint32_t c, const uint8_t *p, size_t n) {
    static uint32_t tab[256];
    static int init;
    if (!init) {  // 多執行緒同時初始化也只會寫入相同的值
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t r = i;
            for (int k = 0; k < 8; k++) r = (r >> 1) ^ (0xEDB88320u & (0u - (r & 1)));
            tab[i] = r;
        }
        init = 1;
    }
    for (; n; n--) c = tab[(c ^ *p++) & 0xFF] ^ (c >> 8);
    return c;
}
#endif
static int png_chunk_crc_ok(const uint8_t *t, size_t len) {  // t 指向 type；後面是 data 與 CRC
    uint32_t want = (uint32_t)t[4 + len] << 24 | (uint32_t)t[5 + len] << 16 | (uint32_t)t[6 + len] << 8 | t[7 + len];
    return (crc32_upd(0xFFFFFFFFu, t, 4 + len) ^ 0xFFFFFFFFu) == want;
}
// 關鍵 chunk 全部 CRC 正確才回傳 1（到 IEND 為止；結構錯誤交給 stb_image 判斷）
static int png_critical_crc_ok(const uint8_t *b, size_t n) {
    size_t i = 8;
    while (i + 12 <= n) {
        size_t len = (size_t)b[i] << 24 | (size_t)b[i + 1] << 16 | (size_t)b[i + 2] << 8 | b[i + 3];
        if (len > n - i - 12) return 1;
        const uint8_t *t = b + i + 4;
        if (!(t[0] & 0x20) && !png_chunk_crc_ok(t, len)) return 0;
        if (!memcmp(t, "IEND", 4)) return 1;
        i += 12 + len;
    }
    return 1;
}

static int png_orientation(const uint8_t *b, size_t n) {  // 第一個 eXIf；libpng 只收 "II"/"MM" 開頭的
    size_t i = 8;
    while (i + 12 <= n) {
        size_t len = (size_t)b[i] << 24 | (size_t)b[i + 1] << 16 | (size_t)b[i + 2] << 8 | b[i + 3];
        const uint8_t *t = b + i + 4;
        if (len > n - i - 12) return -1;
        if (!memcmp(t, "eXIf", 4)) {
            if (!png_chunk_crc_ok(t, len)) return -1;
            const uint8_t *d = t + 4;
            if (len < 2 || d[0] != d[1] || (d[0] != 'I' && d[0] != 'M')) return -1;
            return tiff_orientation(d, len);
        }
        if (!memcmp(t, "IEND", 4)) return -1;
        i += 12 + len;
    }
    return -1;
}

// torchvision exif_orientation_transform（CHW 上的 flip / transpose），這裡用 HWC。回傳新緩衝區（或 NULL）
static uint8_t *apply_orientation(const uint8_t *s, int w, int h, int ori, int *ow, int *oh) {
    int swap = ori >= 5 && ori <= 8;
    int W = swap ? h : w, H = swap ? w : h;
    uint8_t *d = malloc((size_t)W * H * 3);
    if (!d) return NULL;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int sx, sy;
            switch (ori) {
            case 2: sx = w - 1 - x; sy = y; break;              // flip(-1)
            case 3: sx = w - 1 - x; sy = h - 1 - y; break;      // flip(-2,-1)
            case 4: sx = x; sy = h - 1 - y; break;              // flip(-2)
            case 5: sx = y; sy = x; break;                      // transpose
            case 6: sx = y; sy = h - 1 - x; break;              // transpose → flip(-1)
            case 7: sx = w - 1 - y; sy = h - 1 - x; break;      // transpose → flip(-2,-1)
            default: sx = w - 1 - y; sy = x; break;             // 8：transpose → flip(-2)
            }
            memcpy(d + ((size_t)y * W + x) * 3, s + ((size_t)sy * w + sx) * 3, 3);
        }
    *ow = W;
    *oh = H;
    return d;
}

// PNG 檔頭（IHDR，必須是第一個 chunk）宣告的像素數；不對回傳 −1
static long long png_header_pixels(const uint8_t *b, size_t n) {
    if (n < 24 || memcmp(b + 12, "IHDR", 4)) return -1;
    long long w = (long long)b[16] << 24 | b[17] << 16 | b[18] << 8 | b[19];
    long long h = (long long)b[20] << 24 | b[21] << 16 | b[22] << 8 | b[23];
    return w * h;
}

// ---------------------------------------------------------------- 主流程
// probe：只做到 smart_resize（檔頭的寬高與方向），out->rgb = NULL
static int pre_run(const void *buf, size_t len, const vis_pre_opts *opts, vis_image *out, int probe) {
    if (!out) return VIS_E_ARG;
    memset(out, 0, sizeof *out);
    if (!buf || len < 8) return buf ? VIS_E_DECODE : VIS_E_ARG;
    vis_pre_opts o = opts ? *opts : (vis_pre_opts){0};
    if (o.min_tokens <= 0) o.min_tokens = VIS_DEF_MIN_TOKENS;
    if (o.max_tokens <= 0) o.max_tokens = VIS_DEF_MAX_TOKENS;
    if (o.max_src_pixels <= 0) o.max_src_pixels = VIS_DEF_MAX_SRC_PIXELS;
    if (o.min_tokens > o.max_tokens) return VIS_E_ARG;
    const uint8_t *b = buf;
    int is_jpeg = b[0] == 0xFF && b[1] == 0xD8 && b[2] == 0xFF;
    int is_png = !memcmp(b, "\x89PNG\r\n\x1a\n", 8);
    if (!is_jpeg && !is_png) return VIS_E_FORMAT;
    if (len > INT_MAX) return VIS_E_TOO_LARGE;
    double t0 = now_ms();
    int w, h, ori;
    uint8_t *px = NULL;
    int rc;
    if (is_jpeg) {
        // 檔頭讀完就先檢查上限與長寬比，通過才配置並解碼（smart_resize 只需要寬高與方向）
        rc = jpeg_decode(b, len, o.max_src_pixels, &w, &h, &ori, probe ? NULL : &px);
        if (rc) return rc;
    } else {
        // 先用 IHDR 宣告的寬高檢查上限（stb_image 對太大的圖只回報 "unknown image type"，分不出來）
        int comp;
        long long hw = png_header_pixels(b, len);
        if (hw < 0) return VIS_E_DECODE;
        if (hw > o.max_src_pixels) return VIS_E_TOO_LARGE;
        if (!stbi_info_from_memory(b, (int)len, &w, &h, &comp)) return VIS_E_DECODE;
        if (w <= 0 || h <= 0 || (long long)w * h != hw) return VIS_E_DECODE;
        if (stbi_is_16_bit_from_memory(b, (int)len)) return VIS_E_16BIT;
        if (!png_critical_crc_ok(b, len)) return VIS_E_DECODE;
        ori = png_orientation(b, len);
    }
    if (ori < 2 || ori > 8) ori = 1;
    int sw = (ori >= 5) ? h : w, sh = (ori >= 5) ? w : h;
    int rh, rw;
    rc = vis_smart_resize(sh, sw, VIS_FACTOR, (long long)o.min_tokens * VIS_FACTOR * VIS_FACTOR,
                          (long long)o.max_tokens * VIS_FACTOR * VIS_FACTOR, &rh, &rw);
    if (rc) { free(px); return rc; }
    if (probe) {
        out->src_w = sw;
        out->src_h = sh;
        out->w = rw;
        out->h = rh;
        out->gw = rw / VIS_PATCH;
        out->gh = rh / VIS_PATCH;
        out->n_tokens = out->gw * out->gh / (VIS_MERGE * VIS_MERGE);
        return VIS_OK;
    }
    if (!is_jpeg) {
        int dw, dh, dn;
        uint8_t *sp = stbi_load_from_memory(b, (int)len, &dw, &dh, &dn, 3);
        if (!sp) {
            const char *why = stbi_failure_reason();
            return (why && !strcmp(why, "outofmem")) ? VIS_E_NOMEM : VIS_E_DECODE;
        }
        if (dw != w || dh != h) { stbi_image_free(sp); return VIS_E_DECODE; }
        // stbi_image_free 就是 free（STBI_FREE 預設），之後兩條路一律用 free
        px = sp;
    }
    double t1 = now_ms();
    uint8_t *img = px;
    if (ori != 1) {
        int ow2, oh2;
        img = apply_orientation(px, w, h, ori, &ow2, &oh2);
        free(px);
        px = NULL;
        if (!img) return VIS_E_NOMEM;
    }
    double t2 = now_ms();
    uint8_t *res = malloc((size_t)rw * rh * 3);
    if (!res) { free(img); return VIS_E_NOMEM; }
    rc = vis_resize_bicubic_aa(img, sw, sh, res, rw, rh);
    free(img);
    if (rc) { free(res); return rc; }
    double t3 = now_ms();
    out->src_w = sw;
    out->src_h = sh;
    out->w = rw;
    out->h = rh;
    out->gw = rw / VIS_PATCH;
    out->gh = rh / VIS_PATCH;
    out->n_tokens = out->gw * out->gh / (VIS_MERGE * VIS_MERGE);
    out->rgb = res;
    out->ms_decode = t1 - t0;
    out->ms_orient = t2 - t1;
    out->ms_resize = t3 - t2;
    return VIS_OK;
}

int vis_pre_load(const void *buf, size_t len, const vis_pre_opts *opts, vis_image *out) { return pre_run(buf, len, opts, out, 0); }
int vis_pre_probe(const void *buf, size_t len, const vis_pre_opts *opts, vis_image *out) { return pre_run(buf, len, opts, out, 1); }

void vis_image_free(vis_image *im) {
    if (!im) return;
    free(im->rgb);
    im->rgb = NULL;
}

// ---------------------------------------------------------------- normalize / patchify
float vis_norm_f32(uint8_t v) {  // tvF.normalize：(x − mean) / std，mean = std = 0.5·255 = 127.5（float32）
    volatile float m = 127.5f;   // volatile：不讓編譯器把除法換成乘倒數（結果不同）
    return ((float)v - m) / m;
}

static uint16_t f32_to_bf16(float f) {  // 四捨五入到偶數（torch 的 float → bfloat16）；這裡的值都有限
    uint32_t u;
    memcpy(&u, &f, 4);
    u += 0x7FFF + ((u >> 16) & 1);
    return (uint16_t)(u >> 16);
}

uint16_t vis_norm_bf16(uint8_t v) { return f32_to_bf16(vis_norm_f32(v)); }

#define PATCHIFY(NAME, T, LUTF)                                                                    \
    void NAME(const vis_image *im, T *out) {                                                      \
        T lut[256];                                                                               \
        for (int v = 0; v < 256; v++) lut[v] = LUTF((uint8_t)v);                                  \
        const int W = im->w, bh = im->gh / 2, bw = im->gw / 2;                                    \
        _Pragma("omp parallel for schedule(static) if (bh * bw > 1024)")                          \
        for (int by = 0; by < bh; by++)                                                           \
            for (int bx = 0; bx < bw; bx++)                                                       \
                for (int my = 0; my < 2; my++)                                                    \
                    for (int mx = 0; mx < 2; mx++) {                                              \
                        T *row = out + ((((size_t)by * bw + bx) * 2 + my) * 2 + mx) * VIS_PATCH_DIM; \
                        const int y0 = (by * 2 + my) * VIS_PATCH, x0 = (bx * 2 + mx) * VIS_PATCH;    \
                        for (int c = 0; c < 3; c++)                                               \
                            for (int py = 0; py < VIS_PATCH; py++) {                              \
                                const uint8_t *s = im->rgb + ((size_t)(y0 + py) * W + x0) * 3 + c; \
                                T *d0 = row + (c * 2 + 0) * 256 + py * 16, *d1 = d0 + 256;        \
                                for (int px = 0; px < VIS_PATCH; px++) d0[px] = d1[px] = lut[s[px * 3]]; \
                            }                                                                     \
                    }                                                                             \
    }
PATCHIFY(vis_pixel_values_f32, float, vis_norm_f32)
PATCHIFY(vis_pixel_values_bf16, uint16_t, vis_norm_bf16)

// ---------------------------------------------------------------- 圖片雜湊（引擎快取的 key；engine.h 的 qw_img.sha）
// SHA-256( "QWVIS1\0\0" ‖ u32le w ‖ u32le h ‖ rgb[h][w][3] )：encoder 的輸入完全相同 ⇔ 雜湊相同（前處理改版時改標籤）
static const uint32_t sha_k[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
    0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
    0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
    0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
    0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
    0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#define ROR32(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static void sha256_blocks_c(uint32_t st[8], const uint8_t *p, size_t nblk) {
    for (; nblk; nblk--, p += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = ROR32(w[i - 15], 7) ^ ROR32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = ROR32(w[i - 2], 17) ^ ROR32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = st[0], b = st[1], c = st[2], d = st[3], e = st[4], f = st[5], g = st[6], h = st[7];
        for (int i = 0; i < 64; i++) {
            uint32_t t1 = h + (ROR32(e, 6) ^ ROR32(e, 11) ^ ROR32(e, 25)) + ((e & f) ^ (~e & g)) + sha_k[i] + w[i];
            uint32_t t2 = (ROR32(a, 2) ^ ROR32(a, 13) ^ ROR32(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        st[0] += a; st[1] += b; st[2] += c; st[3] += d; st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    }
}

#if defined(__aarch64__) && defined(__GNUC__)
#include <arm_neon.h>
#include <sys/auxv.h>
__attribute__((target("+sha2"))) static void sha256_blocks_arm(uint32_t st[8], const uint8_t *p, size_t nblk) {
    uint32x4_t s0 = vld1q_u32(st), s1 = vld1q_u32(st + 4);
    for (; nblk; nblk--, p += 64) {
        const uint32x4_t a0 = s0, a1 = s1;
        uint32x4_t m0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p)));
        uint32x4_t m1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 16)));
        uint32x4_t m2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 32)));
        uint32x4_t m3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(p + 48)));
        for (int i = 0; i < 16; i++) {
            const uint32x4_t t = vaddq_u32(m0, vld1q_u32(sha_k + 4 * i)), s0p = s0;
            s0 = vsha256hq_u32(s0, s1, t);
            s1 = vsha256h2q_u32(s1, s0p, t);
            if (i < 12) m0 = vsha256su1q_u32(vsha256su0q_u32(m0, m1), m2, m3);
            const uint32x4_t r = m0;
            m0 = m1; m1 = m2; m2 = m3; m3 = r;
        }
        s0 = vaddq_u32(s0, a0);
        s1 = vaddq_u32(s1, a1);
    }
    vst1q_u32(st, s0);
    vst1q_u32(st + 4, s1);
}
static int sha_hw(void) {
#ifdef HWCAP_SHA2
    static int v = -1;
    if (v < 0) v = (getauxval(AT_HWCAP) & HWCAP_SHA2) != 0;
    return v;
#else
    return 0;
#endif
}
#endif

typedef struct { uint32_t st[8]; uint8_t buf[64]; size_t nbuf; uint64_t total; int hw; } sha_ctx;
static void sha_blocks(sha_ctx *c, const uint8_t *p, size_t n) {
#if defined(__aarch64__) && defined(__GNUC__)
    if (c->hw) { sha256_blocks_arm(c->st, p, n); return; }
#endif
    sha256_blocks_c(c->st, p, n);
}
static void sha_init(sha_ctx *c, int allow_hw) {
    static const uint32_t iv[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    memcpy(c->st, iv, sizeof iv);
    c->nbuf = 0;
    c->total = 0;
    c->hw = 0;
#if defined(__aarch64__) && defined(__GNUC__)
    c->hw = allow_hw && sha_hw();
#else
    (void)allow_hw;
#endif
}
static void sha_update(sha_ctx *c, const void *data, size_t n) {
    const uint8_t *p = data;
    c->total += n;
    if (c->nbuf) {
        size_t k = 64 - c->nbuf < n ? 64 - c->nbuf : n;
        memcpy(c->buf + c->nbuf, p, k);
        c->nbuf += k; p += k; n -= k;
        if (c->nbuf < 64) return;
        sha_blocks(c, c->buf, 1);
        c->nbuf = 0;
    }
    if (n >= 64) { sha_blocks(c, p, n / 64); p += n / 64 * 64; n %= 64; }
    memcpy(c->buf, p, n);
    c->nbuf = n;
}
static void sha_final(sha_ctx *c, uint8_t out[32]) {
    uint64_t bits = c->total * 8;
    uint8_t pad[72] = {0x80};
    size_t np = (c->nbuf < 56) ? 56 - c->nbuf : 120 - c->nbuf;
    for (int i = 0; i < 8; i++) pad[np + i] = (uint8_t)(bits >> (56 - 8 * i));
    sha_update(c, pad, np + 8);
    for (int i = 0; i < 8; i++) {
        out[4 * i] = (uint8_t)(c->st[i] >> 24); out[4 * i + 1] = (uint8_t)(c->st[i] >> 16);
        out[4 * i + 2] = (uint8_t)(c->st[i] >> 8); out[4 * i + 3] = (uint8_t)c->st[i];
    }
}

void vis_image_sha256(const vis_image *im, uint8_t out[32]) {
    sha_ctx c;
    sha_init(&c, 1);
    uint8_t hdr[16] = "QWVIS1";
    for (int i = 0; i < 4; i++) { hdr[8 + i] = (uint8_t)((uint32_t)im->w >> (8 * i)); hdr[12 + i] = (uint8_t)((uint32_t)im->h >> (8 * i)); }
    sha_update(&c, hdr, 16);
    sha_update(&c, im->rgb, (size_t)im->w * im->h * 3);
    sha_final(&c, out);
}
