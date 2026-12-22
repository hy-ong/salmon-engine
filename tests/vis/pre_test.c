// qwenark: vision 前處理（src/core/vis_pre.c）對 HF transformers 的檢查。不用 GPU、不用模型。
//   pre_test <tests/vis 目錄> [HF 傾印目錄（tests/vis/hf_ref.py 的輸出）]
//   JPEG 用 libjpeg-turbo（見 src/third_party/README.md）
// 1. smart_resize：smart_resize_cases.txt（HF 的 smart_resize 算出的 6000+ 組，含邊界、五成雙、長寬比 200、token 上限）全部相同
// 2. bicubic resize：resize_cases.txt（同一張 splitmix64 雜訊圖，torch 2.10 CPU 的 uint8 antialias bicubic）雜湊全部相同
// 3. 每張測試圖：狀態（成功 / 拒絕的錯誤碼）、原圖與 resize 後大小、token 數；JPEG 與 PNG 的 resize 結果與 pixel_values
//    都必須和 HF 逐位元相同。給 HF 傾印目錄時，另外比對解碼（＋EXIF 方向）後的 RGB 與 HF 的 rgb_u8
// 4. 錯誤輸入：損壞、截斷、偽造檔頭、像素上限、隨機位元翻轉（不可崩潰，回傳值必須是已定義的錯誤碼）
// 5. 各階段時間
#include "../../src/core/vis_pre.c"

#include <errno.h>
#include <stdio.h>
#include <sys/stat.h>

static int fails;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

static uint8_t *read_file(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *b = malloc(sz > 0 ? (size_t)sz : 1);
    if (b && fread(b, 1, (size_t)sz, f) != (size_t)sz) { free(b); b = NULL; }
    fclose(f);
    if (b) *n = (size_t)sz;
    return b;
}

// 與 gen_pre_cases.py 的 h64 相同：Σ mix(word_i + (i+1)·K) mod 2^64（8 位元組小端字、尾端補 0），再 xor 長度
static uint64_t mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static uint64_t h64(const void *p, size_t n) {
    const uint8_t *b = p;
    uint64_t s = 0, i = 1;
    size_t k = 0;
    for (; k + 8 <= n; k += 8, i++) {
        uint64_t w;
        memcpy(&w, b + k, 8);
        s += mix64(w + i * 0x9E3779B97F4A7C15ULL);
    }
    if (k < n) {
        uint64_t w = 0;
        memcpy(&w, b + k, n - k);
        s += mix64(w + i * 0x9E3779B97F4A7C15ULL);
    }
    return s ^ (uint64_t)n;
}

static void splitmix_img(uint64_t seed, uint8_t *o, size_t n) {
    for (size_t i = 0; i < n; i++) o[i] = (uint8_t)(mix64(seed * 0x100000001ULL + i + 0x9E3779B97F4A7C15ULL) >> 56);
}

static void test_smart_resize(const char *dir) {
    char p[4096];
    snprintf(p, sizeof p, "%s/smart_resize_cases.txt", dir);
    FILE *f = fopen(p, "r");
    CHECK(f, "open %s", p);
    if (!f) return;
    char line[256];
    int n = 0, bad = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        int h, w, eh, ew;
        long long mn, mx;
        char tail[32];
        if (sscanf(line, "%d %d %lld %lld %31s", &h, &w, &mn, &mx, tail) != 5) continue;
        int oh = 0, ow = 0, rc = vis_smart_resize(h, w, 32, mn, mx, &oh, &ow);
        n++;
        if (!strcmp(tail, "aspect")) {
            if (rc != VIS_E_ASPECT) { bad++; if (bad < 10) printf("  smart_resize %d %d: want aspect, got rc %d (%dx%d)\n", h, w, rc, oh, ow); }
        } else {
            sscanf(line, "%*d %*d %*d %*d %d %d", &eh, &ew);
            if (rc || oh != eh || ow != ew) { bad++; if (bad < 10) printf("  smart_resize %d %d [%lld,%lld]: want %dx%d got rc %d %dx%d\n", h, w, mn, mx, eh, ew, rc, oh, ow); }
        }
    }
    fclose(f);
    CHECK(bad == 0, "smart_resize: %d of %d cases differ from HF", bad, n);
    printf("smart_resize: %d cases, %d differ\n", n, bad);
}

static void test_resize_sweep(const char *dir) {
    char p[4096];
    snprintf(p, sizeof p, "%s/resize_cases.txt", dir);
    FILE *f = fopen(p, "r");
    CHECK(f, "open %s", p);
    if (!f) return;
    char line[256];
    int n = 0, bad = 0;
    double ms = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        int sw, sh, dw, dh;
        unsigned long long seed, want;
        if (sscanf(line, "%d %d %d %d %llu %llx", &sw, &sh, &dw, &dh, &seed, &want) != 6) continue;
        uint8_t *src = malloc((size_t)sw * sh * 3), *dst = malloc((size_t)dw * dh * 3);
        splitmix_img(seed, src, (size_t)sw * sh * 3);
        double t0 = now_ms();
        int rc = vis_resize_bicubic_aa(src, sw, sh, dst, dw, dh);
        ms += now_ms() - t0;
        uint64_t got = h64(dst, (size_t)dw * dh * 3);
        n++;
        if (rc || got != want) { bad++; if (bad < 10) printf("  resize %dx%d -> %dx%d: rc %d hash %016llx want %016llx\n", sw, sh, dw, dh, rc, (unsigned long long)got, want); }
        free(src);
        free(dst);
    }
    fclose(f);
    CHECK(bad == 0, "resize: %d of %d cases differ from torch", bad, n);
    printf("resize sweep: %d cases vs torch 2.10 uint8 bicubic aa, %d differ (%.1f ms total)\n", n, bad, ms);
}

static int status_rc(const char *st) {
    if (!strcmp(st, "ok")) return VIS_OK;
    if (!strcmp(st, "16bit")) return VIS_E_16BIT;
    if (!strcmp(st, "format")) return VIS_E_FORMAT;
    if (!strcmp(st, "aspect")) return VIS_E_ASPECT;
    if (!strcmp(st, "decode")) return VIS_E_DECODE;
    return 1;
}

static void test_images(const char *dir, const char *ref) {
    char p[4096];
    snprintf(p, sizeof p, "%s/pre_expected.txt", dir);
    FILE *f = fopen(p, "r");
    CHECK(f, "open %s", p);
    if (!f) return;
    char line[512];
    printf("%-24s %-6s %9s %9s %5s  %s\n", "image", "rc", "src", "resized", "tok", "vs HF");
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#') continue;
        char name[256], st[32], hr[32], hp[32];
        int sw, sh, w, h, tok;
        int nf = sscanf(line, "%255s %31s %d %d %d %d %d %31s %31s", name, st, &sw, &sh, &w, &h, &tok, hr, hp);
        if (nf < 2) continue;
        snprintf(p, sizeof p, "%s/img/%s", dir, name);
        size_t len = 0;
        uint8_t *buf = read_file(p, &len);
        CHECK(buf, "read %s", p);
        if (!buf) continue;
        vis_image im;
        int rc = vis_pre_load(buf, len, NULL, &im);
        int want = status_rc(st);
        if (want != VIS_OK) {
            CHECK(rc == want, "%s: want rc %d (%s) got %d", name, want, st, rc);
            CHECK(im.rgb == NULL, "%s: rgb not NULL on error", name);
            printf("%-24s %-6d %9s %9s %5s  rejected as HF-%s: %s\n", name, rc, "-", "-", "-", st, vis_strerror(rc));
            free(buf);
            continue;
        }
        CHECK(rc == VIS_OK, "%s: rc %d %s", name, rc, vis_strerror(rc));
        if (rc) { free(buf); continue; }
        CHECK(im.src_w == sw && im.src_h == sh && im.w == w && im.h == h && im.n_tokens == tok,
              "%s: sizes %dx%d -> %dx%d tok %d, want %dx%d -> %dx%d tok %d", name, im.src_w, im.src_h, im.w, im.h,
              im.n_tokens, sw, sh, w, h, tok);
        size_t npv = (size_t)im.gh * im.gw * VIS_PATCH_DIM;
        float *pv = malloc(npv * sizeof(float));
        vis_pixel_values_f32(&im, pv);
        unsigned long long wr = strtoull(hr, NULL, 16), wp = strtoull(hp, NULL, 16);
        int same_r = h64(im.rgb, (size_t)w * h * 3) == wr, same_p = h64(pv, npv * sizeof(float)) == wp;
        CHECK(same_r && same_p, "%s: must be bit-identical to HF (resized %s, pixel_values %s)", name, same_r ? "same" : "DIFF",
              same_p ? "same" : "DIFF");
        printf("%-24s %-6d %4dx%-4d %4dx%-4d %5d  %s\n", name, rc, sw, sh, w, h, tok,
               same_r && same_p ? "bit-identical (resized RGB and pixel_values)" : "DIFF");
        if (ref) {  // 解碼＋方向後、resize 前的 RGB 對 HF 的 rgb_u8
            char rp[4096];
            size_t n1 = 0;
            snprintf(rp, sizeof rp, "%s/%s/rgb_u8", ref, name);
            uint8_t *hrgb = read_file(rp, &n1);
            uint8_t *dec = NULL;
            int dw = 0, dh = 0, ori = 1;
            if (buf[0] == 0xFF) {
                if (jpeg_decode(buf, len, LLONG_MAX, &dw, &dh, &ori, &dec)) dec = NULL;
            } else {
                int dn;
                dec = stbi_load_from_memory(buf, (int)len, &dw, &dh, &dn, 3);
                ori = png_orientation(buf, len);
            }
            if (dec && ori >= 2 && ori <= 8) {
                int ow2, oh2;
                uint8_t *o2 = apply_orientation(dec, dw, dh, ori, &ow2, &oh2);
                free(dec);
                dec = o2;
            }
            int ok = hrgb && dec && n1 == (size_t)sw * sh * 3 && !memcmp(dec, hrgb, n1);
            CHECK(ok, "%s: decoded RGB differs from HF rgb_u8", name);
            printf("    decoded RGB vs HF rgb_u8: %s\n", ok ? "bit-identical" : "DIFF");
            free(dec);
            free(hrgb);
        }
        free(pv);
        vis_image_free(&im);
        free(buf);
    }
    fclose(f);
}

static int valid_rc(int rc) { return rc == VIS_OK || (rc <= VIS_E_ARG && rc >= VIS_E_NOMEM); }

static void put32be(uint8_t *p, uint32_t v) { p[0] = v >> 24; p[1] = v >> 16; p[2] = v >> 8; p[3] = v; }

static void test_errors(const char *dir) {
    vis_image im;
    char p[4096];
    size_t n;
    CHECK(vis_pre_load(NULL, 10, NULL, &im) == VIS_E_ARG, "NULL buf");
    CHECK(vis_pre_load("x", 1, NULL, NULL) == VIS_E_ARG, "NULL out");
    uint8_t junk[64] = {0};
    CHECK(vis_pre_load(junk, 0, NULL, &im) == VIS_E_ARG || vis_pre_load(junk, 0, NULL, &im) == VIS_E_DECODE, "len 0");
    CHECK(vis_pre_load(junk, sizeof junk, NULL, &im) == VIS_E_FORMAT, "zeros -> format");
    memcpy(junk, "GIF89a", 6);
    CHECK(vis_pre_load(junk, sizeof junk, NULL, &im) == VIS_E_FORMAT, "GIF -> format");
    memcpy(junk, "BM", 2);
    CHECK(vis_pre_load(junk, sizeof junk, NULL, &im) == VIS_E_FORMAT, "BMP -> format");
    // JPEG / PNG 檔頭後面是垃圾
    uint8_t fake[256];
    for (int i = 0; i < 256; i++) fake[i] = (uint8_t)(i * 37 + 11);
    memcpy(fake, "\xFF\xD8\xFF\xE0", 4);
    CHECK(vis_pre_load(fake, sizeof fake, NULL, &im) == VIS_E_DECODE, "fake JPEG -> decode");
    memcpy(fake, "\x89PNG\r\n\x1a\n", 8);
    CHECK(vis_pre_load(fake, sizeof fake, NULL, &im) == VIS_E_DECODE, "fake PNG -> decode");
    // 截斷：每張 JPEG / PNG 取前 1/3 → DECODE（HF 也報錯：torchvision 的 JPEG source manager 資料用完即錯誤）
    const char *names[] = {"text_800x600.png", "noise_1024x768.jpg", "progressive_170x130.jpg", "interlaced_61x45.png", "rgba_150x100.png"};
    for (int k = 0; k < 5; k++) {
        snprintf(p, sizeof p, "%s/img/%s", dir, names[k]);
        uint8_t *b = read_file(p, &n);
        CHECK(b, "read %s", p);
        if (!b) continue;
        int rc = vis_pre_load(b, n / 3, NULL, &im);
        CHECK(rc == VIS_E_DECODE, "%s truncated: rc %d", names[k], rc);
        printf("truncated %-24s -> %d (%s)\n", names[k], rc, vis_strerror(rc));
        vis_image_free(&im);
        // 像素上限
        vis_pre_opts o = {0};
        o.max_src_pixels = 100;
        CHECK(vis_pre_load(b, n, &o, &im) == VIS_E_TOO_LARGE, "%s max_src_pixels", names[k]);
        free(b);
    }
    // PNG：IDAT 的 CRC 錯 → DECODE（libpng 也拒絕）；eXIf 的 CRC 錯 → 忽略方向（libpng 丟掉該 chunk）
    snprintf(p, sizeof p, "%s/img/tiny_12x9.png", dir);
    uint8_t *b = read_file(p, &n);
    if (b) {
        for (size_t i = 8; i + 12 <= n;) {
            uint32_t L = (uint32_t)b[i] << 24 | b[i + 1] << 16 | b[i + 2] << 8 | b[i + 3];
            if (!memcmp(b + i + 4, "IDAT", 4)) { b[i + 8 + L] ^= 1; break; }
            i += 12 + L;
        }
        CHECK(vis_pre_load(b, n, NULL, &im) == VIS_E_DECODE, "PNG bad IDAT CRC");
        free(b);
    }
    snprintf(p, sizeof p, "%s/img/exif8_36x20.png", dir);
    b = read_file(p, &n);
    if (b) {
        for (size_t i = 8; i + 12 <= n;) {
            uint32_t L = (uint32_t)b[i] << 24 | b[i + 1] << 16 | b[i + 2] << 8 | b[i + 3];
            if (!memcmp(b + i + 4, "eXIf", 4)) { b[i + 8 + L] ^= 1; break; }
            i += 12 + L;
        }
        int rc = vis_pre_load(b, n, NULL, &im);
        CHECK(rc == VIS_OK && im.src_w == 36 && im.src_h == 20, "PNG bad eXIf CRC: rc %d src %dx%d (want unrotated 36x20)", rc, im.src_w, im.src_h);
        vis_image_free(&im);
        free(b);
    }
    // 偽造的 PNG 檔頭宣稱 10000×10000（> 上限 89.5 Mpx）與 100000×100000：解碼前就拒絕（不配置記憶體）
    for (int k = 0; k < 2; k++) {
        uint8_t big[64] = "\x89PNG\r\n\x1a\n";
        uint32_t side = k ? 100000 : 10000;
        put32be(big + 8, 13);
        memcpy(big + 12, "IHDR", 4);
        put32be(big + 16, side);
        put32be(big + 20, side);
        big[24] = 8; big[25] = 2;
        put32be(big + 29, crc32_upd(0xFFFFFFFFu, big + 12, 17) ^ 0xFFFFFFFFu);
        int rc = vis_pre_load(big, 33, NULL, &im);
        CHECK(rc == VIS_E_TOO_LARGE, "%ux%u PNG header -> too large, got %d", side, side, rc);
    }
    // token 上下限的選項
    snprintf(p, sizeof p, "%s/img/noise_1024x768.jpg", dir);
    b = read_file(p, &n);
    if (b) {
        vis_pre_opts o = {.max_tokens = 256};
        int rc = vis_pre_load(b, n, &o, &im);
        int eh, ew;
        vis_smart_resize(768, 1024, 32, 64LL * 1024, 256LL * 1024, &eh, &ew);
        CHECK(rc == VIS_OK && im.h == eh && im.w == ew && im.n_tokens <= 256, "max_tokens 256: rc %d %dx%d tok %d", rc, im.w, im.h, im.n_tokens);
        printf("max_tokens=256: 1024x768 -> %dx%d, %d tokens\n", im.w, im.h, im.n_tokens);
        vis_image_free(&im);
        o = (vis_pre_opts){.min_tokens = 500, .max_tokens = 100};
        CHECK(vis_pre_load(b, n, &o, &im) == VIS_E_ARG, "min > max");
        free(b);
    }
    // 隨機位元翻轉：回傳值必須是已定義的值，不可崩潰（用 -fsanitize=address,undefined 建置時也跑）
    const char *fz[] = {"odd_77x51_420.jpg", "progressive_170x130.jpg", "interlaced_61x45.png", "palette_trns_80x64.png", "exif6_100x60.jpg", "cmyk_90x70.jpg"};
    uint64_t s = 12345;
    int counts[16] = {0};
    for (int k = 0; k < 6; k++) {
        snprintf(p, sizeof p, "%s/img/%s", dir, fz[k]);
        uint8_t *orig = read_file(p, &n);
        if (!orig) continue;
        uint8_t *m = malloc(n);
        for (int it = 0; it < 400; it++) {
            memcpy(m, orig, n);
            int flips = 1 + (int)((s = mix64(s + 1)) % 8);
            for (int q = 0; q < flips; q++) {
                s = mix64(s + 7);
                m[2 + s % (n - 2)] ^= (uint8_t)(1u << (s >> 60 & 7));
            }
            int rc = vis_pre_load(m, n, NULL, &im);
            CHECK(valid_rc(rc), "fuzz %s it %d: rc %d", fz[k], it, rc);
            if (valid_rc(rc)) counts[-rc]++;
            CHECK((rc == VIS_OK) == (im.rgb != NULL), "fuzz %s: rgb/rc mismatch", fz[k]);
            vis_image_free(&im);
        }
        free(m);
        free(orig);
    }
    printf("bit-flip fuzz: 2400 inputs ->");
    for (int c = 0; c <= -VIS_E_NOMEM; c++) if (counts[c]) printf(" %s: %d;", c ? vis_strerror(-c) : "ok", counts[c]);
    printf("\n");
}

static void hex32(const uint8_t *h, char *o) { for (int i = 0; i < 32; i++) sprintf(o + 2 * i, "%02x", h[i]); }

// SHA-256：標準向量、硬體（ARMv8 SHA2）與純量版逐位元相同、圖片雜湊對 Python hashlib（HF resize 結果 + 前綴）
static void test_sha(const char *dir) {
    struct { const char *msg, *hex; } v[] = {
        {"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
        {"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
        {"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"}};
    for (int k = 0; k < 3; k++)
        for (int hw = 0; hw < 2; hw++) {
            sha_ctx c;
            uint8_t o[32];
            char hx[65];
            sha_init(&c, hw);
            sha_update(&c, v[k].msg, strlen(v[k].msg));
            sha_final(&c, o);
            hex32(o, hx);
            CHECK(!strcmp(hx, v[k].hex), "sha256 vector %d hw %d: %s", k, hw, hx);
        }
    uint8_t *buf = malloc(1 << 20);
    splitmix_img(99, buf, 1 << 20);
    uint64_t s = 1;
    for (int it = 0; it < 200; it++) {  // 隨機長度、隨機切段，兩種實作必須相同
        size_t n = (size_t)((s = mix64(s + it)) % (1 << 20));
        uint8_t a[32], b[32];
        for (int hw = 0; hw < 2; hw++) {
            sha_ctx c;
            sha_init(&c, hw);
            size_t off = 0;
            while (off < n) {
                size_t k = 1 + (size_t)((s = mix64(s)) % 5000);
                if (k > n - off) k = n - off;
                sha_update(&c, buf + off, k);
                off += k;
            }
            sha_final(&c, hw ? b : a);
        }
        CHECK(!memcmp(a, b, 32), "sha256 hw/scalar differ at len %zu", n);
    }
    free(buf);
    const char *names[] = {"tiny_12x9.png", "text_800x600.png"};
    const char *want[] = {"dc080d9af841dc2f4a20dae7fa79979d6e4280009c84c13866440b969bf9d5c0",
                          "5bb319a58e1492afacdf98dc5d3941706d72f95ed1f8762fc758252dc1950c2f"};
    for (int k = 0; k < 2; k++) {
        char p[4096], hx[65];
        size_t n;
        snprintf(p, sizeof p, "%s/img/%s", dir, names[k]);
        uint8_t *b = read_file(p, &n), o[32];
        vis_image im;
        if (!b || vis_pre_load(b, n, NULL, &im)) { CHECK(0, "load %s", names[k]); free(b); continue; }
        vis_image_sha256(&im, o);
        hex32(o, hx);
        CHECK(!strcmp(hx, want[k]), "%s image sha %s", names[k], hx);
        vis_image_free(&im);
        free(b);
    }
    printf("sha256: vectors, hw==scalar (200 random splits), image hash vs hashlib: done\n");
}

static void test_timing(const char *dir) {
    const char *names[] = {"big_5000x4000.jpg", "noise_1024x768.jpg", "text_800x600.png"};
    for (int k = 0; k < 3; k++) {
        char p[4096];
        size_t n;
        snprintf(p, sizeof p, "%s/img/%s", dir, names[k]);
        uint8_t *b = read_file(p, &n);
        if (!b) continue;
        double best[6] = {1e30, 1e30, 1e30, 1e30, 1e30, 1e30};
        vis_image im;
        for (int r = 0; r < 3; r++) {
            if (vis_pre_load(b, n, NULL, &im)) break;
            size_t np = (size_t)im.gh * im.gw * VIS_PATCH_DIM;
            float *pf = malloc(np * 4);
            uint16_t *pb = malloc(np * 2);
            double t0 = now_ms();
            vis_pixel_values_f32(&im, pf);
            double t1 = now_ms();
            vis_pixel_values_bf16(&im, pb);
            double t2 = now_ms();
            uint8_t sh[32];
            vis_image_sha256(&im, sh);
            double t3 = now_ms();
            double v[6] = {im.ms_decode, im.ms_orient, im.ms_resize, t1 - t0, t2 - t1, t3 - t2};
            for (int q = 0; q < 6; q++) if (v[q] < best[q]) best[q] = v[q];
            free(pf);
            free(pb);
            if (r < 2) vis_image_free(&im);
        }
        printf("time %-20s %dx%d -> %dx%d (%d tok): decode %.2f ms, orient %.2f ms, resize %.2f ms, pixel_values f32 %.2f ms / bf16 %.2f ms, sha256 %.2f ms\n",
               names[k], im.src_w, im.src_h, im.w, im.h, im.n_tokens, best[0], best[1], best[2], best[3], best[4], best[5]);
        vis_image_free(&im);
        free(b);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <tests/vis dir> [HF ref dir]\n", argv[0]); return 2; }
    const char *dir = argv[1], *ref = argc > 2 ? argv[2] : NULL;
    // 對照表本身：bf16 / f32 LUT 與定義一致
    for (int v = 0; v < 256; v++) {
        float want = ((float)v - 127.5f) / 127.5f;
        CHECK(memcmp(&(float){vis_norm_f32((uint8_t)v)}, &want, 4) == 0, "norm lut %d", v);
    }
    test_smart_resize(dir);
    test_resize_sweep(dir);
    test_images(dir, ref);
    test_errors(dir);
    test_sha(dir);
    if (!getenv("PRE_TEST_NO_TIMING")) test_timing(dir);
    printf(fails ? "pre_test: %d FAILED\n" : "pre_test: all passed\n", fails);
    return fails ? 1 : 0;
}
