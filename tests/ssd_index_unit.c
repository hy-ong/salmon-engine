// ssd_index.c（SSD 前綴快取的索引與指紋）的單元測試；純 CPU。期望值由兩個後端原本各自的程式（57d3af3）算出：變了 = 既有的快取檔讀不到。
// 用法：build/ssd_index_unit <暫存用的目錄>
#include "ssd_index.h"
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utime.h>

static int fails;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)
enum { NT = 5000 };
static int32_t T[NT];
static char D[1024];

static void test_names(void) {
    const struct { int n; uint64_t h; } w[] = {{0, 0x14650fb0739d0383}, {1, 0x44bd2bd473ccf799}, {64, 0x754c037ef6926d83},
                                               {256, 0xf46d80d937c78b83}, {4096, 0xd31e0efe3f376383}, {5000, 0xf3123059ac09b343}};
    for (int i = 0; i < 6; i++) CHECK(tok_hash(T, w[i].n) == w[i].h);
    char p[1400];
    sm_dc_path("/c", tok_hash(T, 4096), 0xea39b2a3, 4096, ".qwc", p, sizeof p);
    CHECK(!strcmp(p, "/c/d31e0efe3f376383_ea39b2a3_4096.qwc"));
    sm_dc_path("/c", tok_hash(T, 4096), 0x01270443, 4096, ".qwc", p, sizeof p); // 指紋補滿 8 位
    CHECK(!strcmp(p, "/c/d31e0efe3f376383_01270443_4096.qwc"));
    sm_dc_path("/c", tok_hash(T, 4096), 0x34d3d143, 4096, ".smc", p, sizeof p);
    CHECK(!strcmp(p, "/c/d31e0efe3f376383_34d3d143_4096.smc"));
}

// 指紋：字串是兩個後端各自的（engine_cuda.c 的 qwc_fp、eng_cache.c 的 dc_fp）
static void test_fp(void) {
    char p[1400], id[64], s[256];
    snprintf(p, sizeof p, "%s/hdr.gguf", D);
    FILE *f = fopen(p, "wb");
    if (!f) { perror(p); exit(1); }
    for (int i = 0; i < 2 << 20; i++) fputc((i * 31 + (i >> 8) * 7) & 255, f);
    fclose(f);
    sm_gguf g = {.path = p, .fsize = 123456789012, .data0 = (3u << 20) / 2 + 7}; // 檔頭比一次讀的 1 MB 長
    CHECK(sm_dc_gguf_id(&g, id, sizeof id) == 0 && !strcmp(id, "gguf=123456789012-3317543aba340980"));
    g.data0 = (2 << 20) + 1; // 檔比檔頭短
    CHECK(sm_dc_gguf_id(&g, s, sizeof s) == 2);
    unlink(p);
    CHECK(sm_dc_gguf_id(&g, s, sizeof s) == 1);
    CHECK(sm_dc_fp("qwenark-cuda-1|||pf=tc") == 0x2e6719ed);
    snprintf(s, sizeof s, "qwenark-cuda-1|||pf=tc|pf=q8tc5|%s", id);
    CHECK(sm_dc_fp(s) == 0xea39b2a3);
    snprintf(s, sizeof s, "qwenark-cuda-1|||pf=tc|pf=dec|%s", id);
    CHECK(sm_dc_fp(s) == 0x01270443);
    snprintf(s, sizeof s, "salmon-metal-1|pf=mm|%s", id);
    CHECK(sm_dc_fp(s) == 0x34d3d143);
}

static void mk(const char *path, int bytes, time_t at, time_t mt) {
    FILE *f = fopen(path, "wb");
    if (!f || ftruncate(fileno(f), bytes) || fclose(f)) { perror(path); exit(1); }
    utime(path, &(struct utimbuf){.actime = at, .modtime = mt});
}
static void test_find(void) {
    char p[1400], bp[1400] = "";
    const struct { int len; uint32_t fp; const char *ext; } f[] = {{256, 7, ".qwc"}, {512, 7, ".qwc"}, {1024, 9, ".qwc"}, {1024, 7, ".smc"}, {2048, 7, ".qwc.tmp"}, {1000, 7, ".qwc"}};
    CHECK(sm_dc_find(D, ".qwc", 7, T, NT, 0, bp, sizeof bp) == 0);
    for (int i = 0; i < 6; i++) { sm_dc_path(D, tok_hash(T, f[i].len), f[i].fp, f[i].len, f[i].ext, p, sizeof p); mk(p, 1, 1, 1); }
    char bad[1400];
    sm_dc_path(D, tok_hash(T, 768) ^ 1, 7, 768, ".qwc", bad, sizeof bad); // 別的 prompt
    mk(bad, 1, 1, 1);
    // 別的指紋、別的副檔名、寫到一半的 .tmp、不是 64 的倍數、雜湊不同的都不算
    CHECK(sm_dc_find(D, ".qwc", 7, T, NT, 0, bp, sizeof bp) == 512);
    sm_dc_path(D, tok_hash(T, 512), 7, 512, ".qwc", p, sizeof p);
    CHECK(!strcmp(bp, p));
    CHECK(sm_dc_find(D, ".qwc", 7, T, 513, 0, NULL, 0) == 512); // len ≤ np − 1
    CHECK(sm_dc_find(D, ".qwc", 7, T, 512, 0, NULL, 0) == 256);
    CHECK(sm_dc_find(D, ".qwc", 7, T, NT, 512, NULL, 0) == 0);  // len > min_len
    CHECK(sm_dc_find(D, ".smc", 7, T, NT, 0, NULL, 0) == 1024);
    for (int i = 0; i < 6; i++) { sm_dc_path(D, tok_hash(T, f[i].len), f[i].fp, f[i].len, f[i].ext, p, sizeof p); unlink(p); }
    unlink(bad);
    snprintf(p, sizeof p, "%s/none", D);
    CHECK(sm_dc_find(p, ".qwc", 7, T, NT, 0, NULL, 0) == -1);
}

static void test_trim(void) {
    char a[1400], b[1400], c[1400], op[1400];
    double sz = 0;
    snprintf(a, sizeof a, "%s/a.qwc", D);
    snprintf(b, sizeof b, "%s/b.qwc", D);
    snprintf(c, sizeof c, "%s/c.smc", D);
    mk(a, 100, 1000, 4000); // a 最久沒讀、b 最早寫
    mk(b, 200, 3000, 2000);
    mk(c, 5000, 1, 1);      // 別的副檔名：不算大小、不刪
    CHECK(!sm_dc_trim1(D, ".qwc", true, 300, op, sizeof op, &sz)); // 剛好等於上限
    CHECK(!chmod(D, 0555));
    if (access(D, W_OK)) CHECK(!sm_dc_trim1(D, ".qwc", true, 299, op, sizeof op, &sz) && !access(a, F_OK)); // 刪不掉：停（root 不適用）
    CHECK(!chmod(D, 0755));
    CHECK(sm_dc_trim1(D, ".qwc", true, 299, op, sizeof op, &sz) && !strcmp(op, a) && sz == 100 && access(a, F_OK));
    CHECK(!sm_dc_trim1(D, ".qwc", true, 299, op, sizeof op, &sz));
    mk(a, 100, 1000, 4000);
    CHECK(sm_dc_trim1(D, ".qwc", false, 299, op, sizeof op, &sz) && !strcmp(op, b) && sz == 200 && access(b, F_OK));
    CHECK(!access(c, F_OK));
    unlink(a);
    unlink(c);
}

static void test_finite(void) {
    float f[9] = {0, -1.5f, 3e38f, 1e-45f};
    CHECK(finite32(f, sizeof f));
    f[8] = NAN;
    CHECK(!finite32(f, sizeof f));
    f[8] = -INFINITY;
    CHECK(!finite32(f, sizeof f));
    uint16_t h[9] = {0, 0x7bff, 0xfbff, 0x0001}, g[9] = {0, 0x7f7f, 0xff7f, 0x7c00}; // FP16、BF16 的最大值；0x7c00 在 BF16 是有限值
    CHECK(finite16(h, sizeof h, 0x7c00u) && finite16(g, sizeof g, 0x7f80u) && !finite16(g, sizeof g, 0x7c00u));
    h[8] = 0xfc00;
    g[8] = 0x7fc0;
    CHECK(!finite16(h, sizeof h, 0x7c00u) && !finite16(g, sizeof g, 0x7f80u));
}

static void test_env(void) {
    unsetenv("SALMON_CACHE_GB");
    unsetenv("SALMON_EVICT_PERSIST_MIN");
    CHECK(dc_lim(20) == 20e9 && dc_lim(300) == 300e9 && evict_min() == 4096);
    setenv("SALMON_CACHE_GB", "1.5", 1);
    setenv("SALMON_EVICT_PERSIST_MIN", "0", 1);
    CHECK(dc_lim(20) == 1.5e9 && evict_min() == 0);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "用法：%s <暫存用的目錄>\n", argv[0]); return 2; }
    for (int i = 0; i < NT; i++) T[i] = (int32_t)((uint32_t)i * 2654435761u);
    snprintf(D, sizeof D, "%s/ssd_index.%d", argv[1], (int)getpid());
    if (mkdir(D, 0755)) { perror(D); return 1; }
    test_names();
    test_fp();
    test_find();
    test_trim();
    test_finite();
    test_env();
    if (rmdir(D)) { perror(D); fails++; }
    if (fails) { fprintf(stderr, "ssd_index_unit：%d 項失敗\n", fails); return 1; }
    printf("ssd_index_unit OK\n");
    return 0;
}
