// vision（圖片輸入）的引擎測試，src/core/run.c 的 SALMON_VIS 模式（run.h 的 run_vis_main）（engine.h 的 sm_img / sm_engine_set_images）。
// SALMON_VIS=<案例檔>：每行一個案例「名稱 ids 檔 [圖 …]」，# 起頭是註解。ids 檔是逗號分隔的 token（圖片的位置放什麼都可以，這裡換成虛擬 id）。
// 圖：「r0,gh,gw,來源[,選項…]」，來源：
//   rand:種子     固定種子的隨機 embedding [gh·gw][2048]（大小照 prompt 文字 token 的 embedding 的 RMS）
//   file:路徑     FP32 [gh·gw][2048] 的原始檔（VA / VB 產出的真實 embedding）
//   tok           ids 檔在這張圖位置上原本的文字 token 的 embedding（ids 檔放真的文字；speed 用來排除內容造成的 MoE routing 差異）
//   degen         退化：gh = gw = 1，embedding = 這個位置原本 token 的 embedding、PLE 用原本的 token（應與純文字逐位元相同）
//   degen:a:b     同上，位置 a … b − 1 每個 token 一張 1×1 的圖（r0、gh、gw 不用寫，整個欄位就是 degen:a:b）
//   img:路徑[@上限] 真實的圖檔（整個欄位就是 img:…）：走引擎的完整路徑（sm_vis_probe → sm_vis_prep → sm_engine_vis_submit / poll → get）。
//                 ids 檔裡下一個單獨的 <|image_pad|>（248056，chat template 展開前的樣子）換成 N 個虛擬 id（N 由 probe 決定），
//                 純文字版（text 測試、.ids）是 N 個 248056 = HF processor 的 input_ids。上限 = 每張圖的 token 上限（預設 SALMON_VIS_MAXTOK，再預設 16384）
// 選項：sha=<64 個 16 進位>（覆寫）、coll=<k>（sha 前 4 位元組不變、最後一個位元組 xor k：虛擬 id 相同、完整 sha 不同）、ple=<token>
// SALMON_VIS_TEST=逗號分隔（預設 alone）：
//   alone   每個案例單獨（放掉所有 slot、從頭）：prefill + 生成數量 − 1 步 greedy decode；印每步 logits 的雜湊。之後的測試都跟它比
//   text    案例的 ids 檔原樣當純文字跑，與 alone 比（退化案例要逐位元相同）
//   chunk   SALMON_VIS_CHUNK=c1,c2,…：par_prefill_to 每段 c 個（段尾照引擎的規則對齊）與 alone 比
//   batch   所有案例一起：par_pf_begin + par_pfstep（SALMON_VIS_BUDGET，預設 kpf 一段）多序列 prefill，再一起 decode（par_step）
//   seq     所有案例各自 prefill 再一起 decode（par_step）
//   mtp     並發 MTP（par_mtp，greedy）：所有案例一起、再各自單獨（B = 1）；token 與驗證列的 logits 雜湊與 alone 比
//   cache   不放掉 slot 再跑一次（要命中、逐位元）；換圖（種子 + 1000）與強制碰撞（coll=1）的變體不能命中圖片之後，結果與變體單獨跑相同
//   ssd     SALMON_VIS_SSD=<空目錄>：在最後一個 64 的倍數寫 SSD、放掉 slot 後讀回（要命中、逐位元）；碰撞變體不能讀到
//   neg     負對照（kops_set_vis_neg：1 = 1D rope、2 = 區塊 key 用列號、3 = 不扣 Δ、5 = 圖片的 h / w 對調；4 = PLE 用別的 token）：
//           最後 logits 對正確結果的 KL（SALMON_VIS_NEG=1,3,…：只跑這幾種）
//   speed   帶圖 prefill 與同長度純文字（ids 檔原樣）交替 SALMON_VIS_REP 次的牆鐘中位數
//   pos     各案例每列的 rope 位置 (t, h, w) 寫到 SALMON_VIS_OUT/<名稱>.pos（int32 [n + 16][3]：prompt 之後 16 列是 decode 的位置），
//           給 tests/vc_hfpos.py 對 HF get_rope_index 比
//   emb     img: 的圖：embedding 寫到 SALMON_VIS_OUT/<名稱>.e<k>.f32（FP32 [N][2048]，對 kvis_run / HF 比）；再放掉、不分段重編一次，必須逐位元相同
//   errs    SALMON_VIS_ERRS=檔:預期錯誤碼,…（0 = 要成功）：sm_vis_probe 與 sm_vis_prep 的錯誤碼（SALMON_VIS_MAXPIX=n：先 sm_vis_set_max_pixels(n)）
//   vtime   img: 的圖：從位元組到第一個 token 的時間拆解（probe、解碼、方向、resize、SHA、encode、prefill），與 embedding 快取命中時
//   interf  編碼一張大圖時其他對話 decode 的影響：SALMON_VIS_IFILE=圖[@上限],…、SALMON_VIS_IB=對話數,…（預設 1,8）、SALMON_VIS_ISLICE=分段 ms,…（預設 8；0 = 不分段）
// SALMON_VIS_OUT=目錄：alone 的最後 logits 寫到 <名稱>.lg（FP32 [V]），生成的 token 寫到 <名稱>.gen，展開後的純文字 ids 寫到 <名稱>.ids
// SALMON_VIS_TOK=1：alone 另印生成的文字（tokenizer：SALMON_MODEL）
#include "eng_vis.h"
#include "plat.h"
#include "run.h"
#include "tok.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { VC_MAX = 64, VI_MAX = SM_IMG_MAX };
typedef struct {
    char name[64];
    int32_t *ids, *txt; // 換成虛擬 id 之後 / ids 檔原樣
    int n, ni;
    sm_img im[VI_MAX];
    float *dev[VI_MAX]; // 各圖的 embedding（裝置）
    int pend;           // img:：下一個 <|image_pad|> 從這裡找
    int hd[VI_MAX];     // img: 的 handle（−1 = 不是 img:）
    char *path[VI_MAX];
    int maxt[VI_MAX];
    double tm[VI_MAX][8]; // img:：probe、解碼、方向、resize、SHA、prep 合計、encode 的 GPU、encode 的牆鐘（ms）
} vcase;
typedef struct {
    uint64_t h[4096];
    int32_t t[4096];
    int cached;
} vres;

static uint64_t vc_mix(uint64_t *x) { // splitmix64
    uint64_t z = (*x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static void vc_sha(const char *src, uint8_t sha[32]) { // 測試用的「sha」：來源字串決定（不是真的 SHA-256；引擎只比位元組）
    uint64_t x = 1469598103934665603ull;
    for (const char *c = src; *c; c++) x = (x ^ (uint8_t)*c) * 1099511628211ull;
    for (int i = 0; i < 4; i++) { const uint64_t v = vc_mix(&x); memcpy(sha + 8 * i, &v, 8); }
}
static int32_t *vc_read_ids(const char *path, int *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    int32_t *t = malloc(sizeof(int32_t) * 400000);
    long v;
    char c;
    *n = 0;
    while (*n < 400000 && fscanf(f, "%ld", &v) == 1) { t[(*n)++] = (int32_t)v; if (fscanf(f, "%c", &c) != 1) break; }
    fclose(f);
    return t;
}
// 文字 token 的 embedding（kops_embed，ncopy = 1）→ 裝置 [n][2048]
static float *vc_embed(sm_engine *e, const int32_t *tok, int n) {
    eng *E = sm_engine_eng(e);
    int32_t *td;
    float *d;
    if (cudaMalloc((void **)&td, sizeof(int32_t) * (size_t)n) || cudaMalloc((void **)&d, sizeof(float) * (size_t)n * E_D)) return NULL;
    cudaMemcpy(td, tok, sizeof(int32_t) * (size_t)n, cudaMemcpyHostToDevice);
    const int fmt = E->m->src == SM_SRC_GGUF ? KOPS_Q8_0 : KOPS_S8_K;
    if (kops_embed(E->s, n, fmt, E->embed, td, 1, d, E_D) || cudaStreamSynchronize(E->s)) return NULL;
    cudaFree(td);
    return d;
}
static double vc_rms_text(sm_engine *e, const int32_t *tok, int n) {
    int m = 0;
    int32_t *t = malloc(sizeof(int32_t) * (size_t)n);
    for (int i = 0; i < n; i++) if (tok[i] >= 0 && tok[i] < E_V) t[m++] = tok[i];
    if (m > 256) m = 256;
    float *d = m ? vc_embed(e, t, m) : NULL;
    double s = 0;
    if (d) {
        float *h = malloc(sizeof(float) * (size_t)m * E_D);
        cudaMemcpy(h, d, sizeof(float) * (size_t)m * E_D, cudaMemcpyDeviceToHost);
        for (size_t i = 0; i < (size_t)m * E_D; i++) s += (double)h[i] * h[i];
        s = sqrt(s / ((double)m * E_D));
        free(h);
        cudaFree(d);
    }
    free(t);
    return s > 0 ? s : 0.02;
}
// 一張圖：來源與選項 → embedding、sha、虛擬 id 寫進 ids
static char *vc_read_file(const char *path, size_t *len) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *b = malloc(n > 0 ? (size_t)n : 1);
    *len = fread(b, 1, (size_t)(n > 0 ? n : 0), f);
    fclose(f);
    return b;
}
// poll 到好（引擎沒有別的事時就是等 GPU）
static int vc_vis_wait(sm_engine *e, int h) {
    int rc;
    while (!(rc = sm_engine_vis_poll(e, h))) { struct timespec ts = {0, 50000}; nanosleep(&ts, NULL); }
    return rc;
}
// img:路徑[@上限]：ids 的下一個單獨 <|image_pad|> 換成 N 個虛擬 id，embedding 走引擎的完整路徑
static bool vc_img_file(sm_engine *e, vcase *C, char *spec) {
    char *path = spec + 4, *at = strrchr(path, '@');
    int mt = getenv("SALMON_VIS_MAXTOK") ? atoi(getenv("SALMON_VIS_MAXTOK")) : 0;
    if (at) { *at = 0; mt = atoi(at + 1); }
    if (C->ni == VI_MAX) return false;
    size_t len;
    char *buf = vc_read_file(path, &len);
    if (!buf) { fprintf(stderr, "開不了 %s\n", path); return false; }
    double t0 = sm_now();
    int gh, gw;
    const int N = sm_vis_probe(buf, len, mt, &gh, &gw);
    const double tprobe = (sm_now() - t0) * 1e3;
    if (N < 0) { fprintf(stderr, "%s：probe：%s\n", path, sm_vis_strerror(N)); free(buf); return false; }
    int p = -1;
    for (int i = C->pend; i < C->n && p < 0; i++)
        if (C->txt[i] == SM_IMG_TOKEN && (i == 0 || C->txt[i - 1] != SM_IMG_TOKEN) && (i + 1 == C->n || C->txt[i + 1] != SM_IMG_TOKEN)) p = i;
    if (p < 0) { fprintf(stderr, "%s：ids 裡沒有下一個單獨的 <|image_pad|>\n", path); free(buf); return false; }
    const int n2 = C->n + N - 1;
    C->txt = realloc(C->txt, sizeof(int32_t) * (size_t)n2);
    C->ids = realloc(C->ids, sizeof(int32_t) * (size_t)n2);
    memmove(C->txt + p + N, C->txt + p + 1, sizeof(int32_t) * (size_t)(C->n - p - 1));
    memmove(C->ids + p + N, C->ids + p + 1, sizeof(int32_t) * (size_t)(C->n - p - 1));
    for (int i = p; i < p + N; i++) C->txt[i] = SM_IMG_TOKEN;
    C->n = n2;
    C->pend = p + N;
    t0 = sm_now();
    sm_vis_img *pi;
    int rc = sm_vis_prep(buf, len, mt, &pi);
    const double tprep = (sm_now() - t0) * 1e3;
    free(buf);
    if (rc) { fprintf(stderr, "%s：prep：%s\n", path, sm_vis_strerror(rc)); return false; }
    double ms[4];
    eng_vis_img_ms(pi, ms);
    int pgh, pgw;
    sm_vis_img_info(pi, &pgh, &pgw, NULL);
    if (pgh != gh || pgw != gw) { fprintf(stderr, "%s：probe %dx%d 與 prep %dx%d 不同\n", path, gh, gw, pgh, pgw); return false; }
    t0 = sm_now();
    const int h = sm_engine_vis_submit(e, pi);
    if (h < 0) { fprintf(stderr, "%s：submit：%s\n", path, sm_vis_strerror(h)); return false; }
    rc = vc_vis_wait(e, h);
    const double tenc = (sm_now() - t0) * 1e3;
    if (rc < 0) { fprintf(stderr, "%s：encode：%s\n", path, sm_vis_strerror(rc)); return false; }
    sm_img *g = &C->im[C->ni];
    if (!sm_engine_vis_get(e, h, p, g)) return false;
    double st[3];
    eng_vis_stats(sm_engine_vis_ctx(e), h, st);
    C->hd[C->ni] = h;
    C->path[C->ni] = strdup(path);
    C->maxt[C->ni] = mt;
    const double tt[8] = {tprobe, ms[0], ms[1], ms[2], ms[3], tprep, st[1], tenc};
    memcpy(C->tm[C->ni], tt, sizeof tt);
    C->dev[C->ni++] = NULL;
    const int32_t v = sm_img_vid(g->sha);
    for (int i = p; i < p + N; i++) C->ids[i] = v;
    printf("img %s %s：%d token（%dx%d），r0 %d；probe %.3f ms、prep %.1f ms、encode %.1f ms（GPU %.1f）\n", C->name, path, N, gh, gw, p, tprobe, tprep, tenc, st[1]);
    return true;
}
static bool vc_img(sm_engine *e, vcase *C, char *spec, double rms) {
    if (!strncmp(spec, "img:", 4)) return vc_img_file(e, C, spec);
    if (!strncmp(spec, "degen", 5)) { // 退化：每個 token 一張 1×1 的圖
        int a, b;
        if (spec[5] == ':') { if (sscanf(spec + 6, "%d:%d", &a, &b) != 2) return false; }
        else return false;
        if (a < 0 || b > C->n || a >= b || C->ni + (b - a) > VI_MAX) return false;
        float *d = vc_embed(e, C->txt + a, b - a);
        if (!d) return false;
        for (int p = a; p < b; p++) {
            sm_img *g = &C->im[C->ni];
            char s[96];
            snprintf(s, sizeof s, "degen-%d-%d", p, C->txt[p]);
            *g = (sm_img){p, 1, 1, {0}, d + (size_t)(p - a) * E_D, C->txt[p]};
            vc_sha(s, g->sha);
            C->dev[C->ni++] = p == a ? d : NULL;
            C->ids[p] = sm_img_vid(g->sha);
        }
        return true;
    }
    int r0, gh, gw, k = 0;
    if (sscanf(spec, "%d,%d,%d,%n", &r0, &gh, &gw, &k) != 3 || !k || C->ni == VI_MAX) return false;
    char *src = spec + k, *opt = strchr(src, ',');
    if (opt) *opt++ = 0;
    const int N = gh * gw;
    if (r0 < 0 || r0 + N > C->n) return false;
    sm_img *g = &C->im[C->ni];
    *g = (sm_img){r0, gh, gw, {0}, NULL, 0};
    float *h = malloc(sizeof(float) * (size_t)N * E_D);
    if (!strncmp(src, "rand:", 5)) {
        uint64_t x = strtoull(src + 5, NULL, 10) * 0x2545f4914f6cdd1dull + 1;
        const double a = rms * sqrt(3.0);
        for (size_t i = 0; i < (size_t)N * E_D; i++) h[i] = (float)(((double)(vc_mix(&x) >> 11) / 9007199254740992.0 * 2 - 1) * a);
    } else if (!strncmp(src, "file:", 5)) {
        FILE *f = fopen(src + 5, "rb");
        const size_t got = f ? fread(h, sizeof(float), (size_t)N * E_D, f) : 0;
        if (f) fclose(f);
        if (got != (size_t)N * E_D) { fprintf(stderr, "%s：要 %d×2048 個 float，讀到 %zu\n", src + 5, N, got); return false; }
    } else if (!strcmp(src, "tok")) { // ids 檔在 r0 … r0 + N − 1 原本的文字 token 的 embedding（speed：只差位置與 PLE，routing 跟文字接近）
        float *d = vc_embed(e, C->txt + r0, N);
        if (!d) return false;
        cudaMemcpy(h, d, sizeof(float) * (size_t)N * E_D, cudaMemcpyDeviceToHost);
        cudaFree(d);
    } else return false;
    char sb[512];
    snprintf(sb, sizeof sb, "%s/%dx%d", src, gh, gw);
    vc_sha(sb, g->sha);
    for (char *o = opt; o && *o;) {
        char *nx = strchr(o, ',');
        if (nx) *nx++ = 0;
        if (!strncmp(o, "sha=", 4) && strlen(o + 4) == 64)
            for (int i = 0; i < 32; i++) { unsigned v; sscanf(o + 4 + 2 * i, "%2x", &v); g->sha[i] = (uint8_t)v; }
        else if (!strncmp(o, "coll=", 5)) g->sha[31] ^= (uint8_t)atoi(o + 5);
        else if (!strncmp(o, "ple=", 4)) g->ple = atoi(o + 4);
        else return false;
        o = nx;
    }
    float *d;
    if (cudaMalloc((void **)&d, sizeof(float) * (size_t)N * E_D)) return false;
    cudaMemcpy(d, h, sizeof(float) * (size_t)N * E_D, cudaMemcpyHostToDevice);
    free(h);
    g->emb = d;
    C->dev[C->ni++] = d;
    const int32_t v = sm_img_vid(g->sha);
    for (int p = r0; p < r0 + N; p++) C->ids[p] = v;
    return true;
}
static int vc_load(sm_engine *e, const char *path, vcase *cs) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int nc = 0;
    char ln[1 << 16];
    while (nc < VC_MAX && fgets(ln, sizeof ln, f)) {
        char *s = ln;
        while (isspace((unsigned char)*s)) s++;
        if (!*s || *s == '#') continue;
        vcase *C = &cs[nc];
        memset(C, 0, sizeof *C);
        char *tk = strtok(s, " \t\r\n"), *ip = strtok(NULL, " \t\r\n");
        if (!tk || !ip) return -1;
        snprintf(C->name, sizeof C->name, "%s", tk);
        if (!(C->txt = vc_read_ids(ip, &C->n))) { fprintf(stderr, "開不了 %s\n", ip); return -1; }
        C->ids = malloc(sizeof(int32_t) * (size_t)C->n);
        memcpy(C->ids, C->txt, sizeof(int32_t) * (size_t)C->n);
        for (int i = 0; i < VI_MAX; i++) C->hd[i] = -1;
        const double rms = vc_rms_text(e, C->txt, C->n);
        for (char *sp; (sp = strtok(NULL, " \t\r\n"));)
            if (!vc_img(e, C, sp, rms)) { fprintf(stderr, "案例 %s：圖「%s」不合\n", C->name, sp); return -1; }
        nc++;
    }
    fclose(f);
    return nc;
}
// 變體：換圖（種子 + 1000：sha 與 embedding 都換）或強制碰撞（coll：虛擬 id 不變、完整 sha 換；embedding 也換，結果才看得出來）
static void vc_variant(sm_engine *e, const vcase *A, vcase *B, bool coll) {
    *B = *A;
    snprintf(B->name, sizeof B->name, "%s.%s", A->name, coll ? "coll" : "other");
    B->ids = malloc(sizeof(int32_t) * (size_t)A->n);
    memcpy(B->ids, A->ids, sizeof(int32_t) * (size_t)A->n);
    for (int i = 0; i < B->ni; i++) {
        sm_img *g = &B->im[i];
        const int N = g->gh * g->gw;
        float *h = malloc(sizeof(float) * (size_t)N * E_D), *d;
        cudaMemcpy(h, A->im[i].emb, sizeof(float) * (size_t)N * E_D, cudaMemcpyDeviceToHost);
        for (size_t k = 0; k < (size_t)N * E_D; k++) h[k] = -h[k] * 0.75f + 0.001f * (float)(k % 7);
        cudaMalloc((void **)&d, sizeof(float) * (size_t)N * E_D);
        cudaMemcpy(d, h, sizeof(float) * (size_t)N * E_D, cudaMemcpyHostToDevice);
        free(h);
        g->emb = d;
        if (coll) g->sha[31] ^= 1;
        else {
            g->sha[0] ^= 0x5a;
            const int32_t v = sm_img_vid(g->sha);
            for (int p = g->r0; p < g->r0 + N; p++) B->ids[p] = v;
        }
    }
    (void)e;
}
static int vc_argmax(const float *l) {
    int b = 0;
    for (int v = 1; v < E_V; v++) if (l[v] > l[b]) b = v;
    return b;
}
static double vc_kl(const float *p, const float *q) { // KL(p ‖ q)，log-softmax 用 double
    int ap = vc_argmax(p), aq = vc_argmax(q);
    double zp = 0, zq = 0, kl = 0;
    for (int v = 0; v < E_V; v++) { zp += exp((double)p[v] - p[ap]); zq += exp((double)q[v] - q[aq]); }
    for (int v = 0; v < E_V; v++) {
        const double lp = (double)p[v] - p[ap] - log(zp), lq = (double)q[v] - q[aq] - log(zq);
        kl += exp(lp) * (lp - lq);
    }
    return kl;
}
// 單獨跑（從 slot 已有的狀態：caller 決定要不要先放掉）：prefill（chunk > 0 時分段）+ N − 1 步 greedy decode
static bool vc_run(sm_engine *e, const vcase *C, bool img, int N, int chunk, vres *R, float *last) {
    const int32_t *ids = img ? C->ids : C->txt;
    const int sid = sm_engine_par_pick(e, ids, C->n, 0);
    if (sid < 0) return false;
    if (img && C->ni && !sm_engine_set_images(e, sid, C->im, C->ni)) { fprintf(stderr, "%s：set_images 失敗\n", C->name); return false; }
    int done = 0, cached = -1;
    const float *l = NULL;
    do {
        l = sm_engine_par_prefill_to(e, sid, ids, C->n, chunk, &done, &cached);
        if (!l) { fprintf(stderr, "%s：prefill 失敗：%s\n", C->name, eng_err()); return false; }
    } while (done < C->n);
    R->cached = cached;
    if (last) memcpy(last, l, sizeof(float) * E_V);
    for (int k = 0; k < N; k++) {
        R->h[k] = par_hash(l);
        R->t[k] = vc_argmax(l);
        if (k + 1 < N && !(l = sm_engine_par_step(e, &sid, &R->t[k], 1, NULL))) { fprintf(stderr, "%s：decode 失敗\n", C->name); return false; }
    }
    sm_engine_par_finish(e, sid, R->t, N - 1);
    return true;
}
static int vc_cmp(const vres *a, const vres *b, int N) { // 第一個不同的步（−1 = 都相同）
    for (int k = 0; k < N; k++) if (a->h[k] != b->h[k]) return k;
    return -1;
}
static void vc_free_all(sm_engine *e) { sm_engine_par_trim(e, 0, 0, false); }

int run_vis_main(sm_engine *e, int N) {
    static vcase cs[VC_MAX];
    static vres ra[VC_MAX], rb[VC_MAX];
    if (N < 1) N = 1;
    if (N > 4096) N = 4096;
    const int nc = vc_load(e, getenv("SALMON_VIS"), cs);
    if (nc <= 0) { fprintf(stderr, "SALMON_VIS：案例檔讀不了或沒有案例\n"); return 1; }
    const char *tests = getenv("SALMON_VIS_TEST") ? getenv("SALMON_VIS_TEST") : "alone";
    const char *od = getenv("SALMON_VIS_OUT");
    float *la = malloc(sizeof(float) * E_V * VC_MAX), *lb = malloc(sizeof(float) * E_V);
    int fails = 0;
    sm_tok *tk = NULL;
    if (getenv("SALMON_VIS_TOK")) {
        char err[512];
        const sm_model *mm = sm_engine_eng(e)->m;
        tk = sm_tok_open_any(getenv("SALMON_MODEL") ? getenv("SALMON_MODEL") : "models/qwen4-ultra", mm->src == SM_SRC_GGUF ? mm->gguf_path : NULL, err, sizeof err);
        if (!tk) fprintf(stderr, "tokenizer：%s\n", err);
    }
#define HAS(t) (strstr(tests, t) != NULL)
    // alone（其他測試的基準）
    for (int c = 0; c < nc; c++) {
        vc_free_all(e);
        const double t0 = sm_now();
        if (!vc_run(e, &cs[c], true, N, 0, &ra[c], la + (size_t)c * E_V)) return 1;
        printf("alone %s：prompt %d（圖 %d 張）%.0f ms，第一個 token %d，雜湊 %016llx\n", cs[c].name, cs[c].n, cs[c].ni, (sm_now() - t0) * 1e3, ra[c].t[0],
               (unsigned long long)ra[c].h[0]);
        printf("  gen：");
        for (int k = 0; k < N; k++) printf("%d%s", ra[c].t[k], k + 1 < N ? "," : "\n");
        if (od) {
            char p[1200];
            snprintf(p, sizeof p, "%s/%s.lg", od, cs[c].name);
            FILE *f = fopen(p, "wb");
            if (f) { fwrite(la + (size_t)c * E_V, sizeof(float), E_V, f); fclose(f); }
            snprintf(p, sizeof p, "%s/%s.gen", od, cs[c].name);
            if ((f = fopen(p, "w"))) { for (int k = 0; k < N; k++) fprintf(f, "%d%s", ra[c].t[k], k + 1 < N ? "," : "\n"); fclose(f); }
            snprintf(p, sizeof p, "%s/%s.ids", od, cs[c].name);
            if ((f = fopen(p, "w"))) { for (int k = 0; k < cs[c].n; k++) fprintf(f, "%d%s", cs[c].txt[k], k + 1 < cs[c].n ? "," : "\n"); fclose(f); }
        }
        if (tk) {
            char b[256];
            printf("  text：");
            for (int k = 0; k < N; k++) { const int m = sm_tok_decode1(tk, ra[c].t[k], b); fwrite(b, 1, (size_t)m, stdout); }
            printf("\n");
        }
    }
    if (HAS("pos") && od) {
        eng *E = sm_engine_eng(e);
        for (int c = 0; c < nc; c++) {
            vc_free_all(e);
            vres tmp;
            if (!vc_run(e, &cs[c], true, 1, 0, &tmp, NULL)) return 1;
            int sid = -1;
            for (int i = 0; i < E->nslots; i++) if (E->slots[i].live && E->slots[i].kvlen == cs[c].n) sid = i;
            const eng_slot *S = &E->slots[sid];
            const int nr = cs[c].n + 16; // prompt 之後 16 列（decode 的位置 = 列號 − Δ）
            int32_t *pd, *ph = malloc(sizeof(int32_t) * 3 * (size_t)nr);
            cudaMalloc((void **)&pd, sizeof(int32_t) * 3 * (size_t)nr);
            kops_vpos(E->s, S->nimg ? S->vt_d : NULL, nr, pd);
            cudaMemcpy(ph, pd, sizeof(int32_t) * 3 * (size_t)nr, cudaMemcpyDeviceToHost);
            char p[1200];
            snprintf(p, sizeof p, "%s/%s.pos", od, cs[c].name);
            FILE *f = fopen(p, "wb");
            if (f) { fwrite(ph, sizeof(int32_t), 3 * (size_t)nr, f); fclose(f); }
            printf("pos %s：寫 %s\n", cs[c].name, p);
            cudaFree(pd);
            free(ph);
        }
    }
    if (HAS("text"))
        for (int c = 0; c < nc; c++) {
            vc_free_all(e);
            if (!vc_run(e, &cs[c], false, N, 0, &rb[c], lb)) return 1;
            const int d = vc_cmp(&ra[c], &rb[c], N);
            printf("text %s：純文字 vs 帶圖：%s（KL 最後 logits %.3e）\n", cs[c].name, d < 0 ? "逐位元相同" : "不同", vc_kl(lb, la + (size_t)c * E_V));
            if (d >= 0) printf("  第一個不同的步 %d\n", d);
        }
    if (HAS("chunk") && getenv("SALMON_VIS_CHUNK"))
        for (const char *q = getenv("SALMON_VIS_CHUNK"); *q;) {
            char *end;
            const int ch = (int)strtol(q, &end, 10);
            q = *end ? end + 1 : end;
            for (int c = 0; c < nc; c++) {
                vc_free_all(e);
                if (!vc_run(e, &cs[c], true, N, ch, &rb[c], NULL)) return 1;
                const int d = vc_cmp(&ra[c], &rb[c], N);
                fails += d >= 0;
                printf("chunk %d %s：%s\n", ch, cs[c].name, d < 0 ? "PASS（逐位元）" : "FAIL");
                if (d >= 0) printf("  第一個不同的步 %d\n", d);
            }
        }
    if (HAS("seq") || HAS("batch")) {
        for (int mode = 0; mode < 2; mode++) {
            if (!(mode ? HAS("batch") : HAS("seq"))) continue;
            vc_free_all(e);
            int sid[VC_MAX];
            bool *busy = calloc((size_t)sm_engine_par_slots(e), sizeof *busy);
            int32_t tok[VC_MAX];
            const sm_gen gg = {.temperature = 0, .max_tokens = N};
            unsigned long long rng[VC_MAX];
            sm_pfseg pf[VC_MAX];
            for (int c = 0; c < nc; c++) {
                sid[c] = sm_engine_par_pick(e, cs[c].ids, cs[c].n, busy);
                if (sid[c] < 0) { fprintf(stderr, "沒有空的 slot（SALMON_SLOTS）\n"); return 1; }
                busy[sid[c]] = true;
                if (cs[c].ni && !sm_engine_set_images(e, sid[c], cs[c].im, cs[c].ni)) return 1;
                rng[c] = 1;
                if (!mode) {
                    const float *l = sm_engine_par_prefill(e, sid[c], cs[c].ids, cs[c].n, NULL);
                    if (!l) { fprintf(stderr, "prefill 失敗：%s\n", eng_err()); return 1; }
                    rb[c].h[0] = par_hash(l);
                    tok[c] = vc_argmax(l);
                } else {
                    int done = 0;
                    if (sm_engine_par_pf_begin(e, sid[c], cs[c].ids, cs[c].n, &done, NULL, &gg, &rng[c], &tok[c]) != 0) return 1;
                    pf[c] = (sm_pfseg){sid[c], cs[c].ids, cs[c].n, done, &gg, &rng[c], 0};
                }
            }
            free(busy);
            if (mode) {
                const int bud = getenv("SALMON_VIS_BUDGET") ? atoi(getenv("SALMON_VIS_BUDGET")) : sm_engine_par_pf_max(e);
                for (;;) {
                    int left = 0;
                    sm_pfseg q[VC_MAX];
                    int qi[VC_MAX];
                    for (int c = 0; c < nc; c++) if (pf[c].done < pf[c].np) { qi[left] = c; q[left++] = pf[c]; }
                    if (!left) break;
                    if (sm_engine_par_pfstep(e, q, left, bud, NULL) < 0) { fprintf(stderr, "pfstep 失敗：%s\n", eng_err()); return 1; }
                    for (int k = 0; k < left; k++) pf[qi[k]] = q[k];
                }
                for (int c = 0; c < nc; c++) { tok[c] = pf[c].tok; rb[c].h[0] = ra[c].h[0]; } // 第一個 token 在裝置上取樣（logits 不回 host）
            }
            for (int c = 0; c < nc; c++) rb[c].t[0] = tok[c];
            for (int k = 1; k < N; k++) {
                const float *l = sm_engine_par_step(e, sid, tok, nc, NULL);
                if (!l) { fprintf(stderr, "par_step 失敗\n"); return 1; }
                for (int c = 0; c < nc; c++) {
                    rb[c].h[k] = par_hash(l + (size_t)c * E_V);
                    rb[c].t[k] = tok[c] = vc_argmax(l + (size_t)c * E_V);
                }
            }
            for (int c = 0; c < nc; c++) {
                const int d = vc_cmp(&ra[c], &rb[c], N), tf = rb[c].t[0] != ra[c].t[0];
                fails += d >= 0 || tf;
                printf("%s B=%d %s：%s\n", mode ? "batch" : "seq", nc, cs[c].name, d < 0 && !tf ? "PASS（每步 logits 逐位元）" : "FAIL");
                if (d >= 0 || tf) printf("  第一個不同的步 %d、第一個 token %d vs %d\n", d, rb[c].t[0], ra[c].t[0]);
            }
        }
    }
    if (HAS("mtp")) {
        if (sm_engine_par_mtp(e, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL)) { fprintf(stderr, "沒有 MTP\n"); return 1; }
        for (int grp = 0; grp < 2; grp++) { // 0：所有案例一起；1：各自單獨
            for (int c0 = 0; c0 < nc; c0 += grp ? 1 : nc) {
                const int c1 = grp ? c0 + 1 : nc, B = c1 - c0;
                vc_free_all(e);
                int sid[VC_MAX], cnt[VC_MAX], bad[VC_MAX];
                int32_t last[VC_MAX], got[VC_MAX][512];
                bool *busy = calloc((size_t)sm_engine_par_slots(e), sizeof *busy);
                unsigned long long rs[VC_MAX];
                const sm_gen gg = {.temperature = 0, .max_tokens = N};
                for (int c = c0; c < c1; c++) {
                    const int i = c - c0;
                    sid[i] = sm_engine_par_pick(e, cs[c].ids, cs[c].n, busy);
                    if (sid[i] < 0) { fprintf(stderr, "沒有空的 slot（SALMON_SLOTS）\n"); return 1; }
                    busy[sid[i]] = true;
                    if (cs[c].ni && !sm_engine_set_images(e, sid[i], cs[c].im, cs[c].ni)) return 1;
                    const float *l = sm_engine_par_prefill(e, sid[i], cs[c].ids, cs[c].n, NULL);
                    if (!l) { fprintf(stderr, "prefill 失敗：%s\n", eng_err()); return 1; }
                    got[i][0] = last[i] = vc_argmax(l);
                    cnt[i] = 1;
                    bad[i] = par_hash(l) != ra[c].h[0] ? 0 : -1;
                    rs[i] = 1;
                }
                free(busy);
                const int NN = N < 512 ? N : 512;
                for (;;) {
                    int s2[VC_MAX], as[VC_MAX], na = 0, no[VC_MAX];
                    int32_t tk[VC_MAX], out[VC_MAX][8];
                    const sm_gen *g2[VC_MAX];
                    unsigned long long *r2[VC_MAX];
                    for (int i = 0; i < B; i++) if (cnt[i] < NN) { as[na] = i; s2[na] = sid[i]; tk[na] = last[i]; g2[na] = &gg; r2[na] = &rs[i]; na++; }
                    if (!na) break;
                    if (sm_engine_par_mtp(e, s2, tk, na, g2, r2, out, no, NULL)) { fprintf(stderr, "par_mtp 失敗：%s\n", eng_err()); return 1; }
                    for (int q = 0; q < na; q++) {
                        const int i = as[q];
                        int m = no[q];
                        if (!m) return 1;
                        if (cnt[i] + m > NN) { m = NN - cnt[i]; if (!sm_engine_par_mtp_keep(e, sid[i], m)) return 1; }
                        for (int t = 0; t < m; t++) {
                            const float *r = sm_engine_par_mtp_logits(e, q, t);
                            if (bad[i] < 0 && r && got[i][cnt[i] + t - 1] == ra[c0 + i].t[cnt[i] + t - 1] && par_hash(r) != ra[c0 + i].h[cnt[i] + t]) bad[i] = cnt[i] + t;
                            got[i][cnt[i] + t] = out[q][t];
                        }
                        cnt[i] += m;
                        last[i] = out[q][m - 1];
                    }
                }
                for (int i = 0; i < B; i++) {
                    int same = 0;
                    while (same < NN && got[i][same] == ra[c0 + i].t[same]) same++;
                    fails += same < NN || bad[i] >= 0;
                    printf("mtp B=%d %s：token %d/%d 相同、驗證列 logits %s\n", B, cs[c0 + i].name, same, NN, bad[i] < 0 ? "逐位元" : "不同");
                    if (bad[i] >= 0) printf("  第一個 logits 不同的步 %d\n", bad[i]);
                }
            }
        }
    }
    if (HAS("cache"))
        for (int c = 0; c < nc; c++) {
            if (!cs[c].ni) continue;
            vcase vo, vk;
            vc_variant(e, &cs[c], &vo, false);
            vc_variant(e, &cs[c], &vk, true);
            vres a0, a1;
            // 變體各自單獨（基準）
            vc_free_all(e);
            if (!vc_run(e, &vo, true, N, 0, &a0, NULL)) return 1;
            vc_free_all(e);
            if (!vc_run(e, &vk, true, N, 0, &a1, NULL)) return 1;
            const int r0 = cs[c].im[0].r0;
            // 同一張圖：先跑一次（留著 slot），再跑一次要命中
            vc_free_all(e);
            if (!vc_run(e, &cs[c], true, N, 0, &rb[c], NULL) || !vc_run(e, &cs[c], true, N, 0, &rb[c], NULL)) return 1;
            int d = vc_cmp(&ra[c], &rb[c], N);
            const int want = (cs[c].n - 1) / 64 * 64; // 跨請求能用的快照在 64 的倍數（同純文字）
            bool ok = d < 0 && rb[c].cached == want;
            fails += !ok;
            printf("cache %s 同一張圖：命中 %d 個 token（應為 %d%s），%s → %s\n", cs[c].name, rb[c].cached, want, want ? "" : "：prompt 不到 64，沒有可命中的快照",
                   d < 0 ? "逐位元" : "不同", ok ? "PASS" : "FAIL");
            for (int v = 0; v < 2; v++) { // 換圖 / 碰撞：slot 留著原本那張圖的狀態
                const vcase *V = v ? &vk : &vo;
                const vres *A = v ? &a1 : &a0;
                vres r;
                if (!vc_run(e, &cs[c], true, N, 0, &r, NULL) || !vc_run(e, V, true, N, 0, &r, NULL)) return 1;
                d = vc_cmp(A, &r, N);
                ok = d < 0 && r.cached <= r0;
                fails += !ok;
                printf("cache %s %s：命中 %d 個 token（第一張圖在 %d），與變體單獨跑 %s → %s\n", cs[c].name, v ? "強制碰撞（虛擬 id 相同、sha 不同）" : "換一張圖",
                       r.cached, r0, d < 0 ? "逐位元" : "不同", ok ? "PASS" : "FAIL");
            }
        }
    if (HAS("ssd") && getenv("SALMON_VIS_SSD")) {
        sm_engine_set_cache_dir(e, getenv("SALMON_VIS_SSD"));
        for (int c = 0; c < nc; c++) {
            const int p = (cs[c].n - 1) / 64 * 64;
            if (p < 256) { printf("ssd %s：prompt 太短（%d），跳過\n", cs[c].name, cs[c].n); continue; }
            vcase vk;
            vc_variant(e, &cs[c], &vk, true);
            vres a1, r;
            vc_free_all(e);
            if (!vc_run(e, &vk, true, N, 0, &a1, NULL)) return 1; // 碰撞變體的基準（沒有 persist：不寫檔）
            sm_engine_par_persist(e, &p, 1);
            vc_free_all(e);
            if (!vc_run(e, &cs[c], true, N, 0, &r, NULL)) return 1; // 寫 SSD
            sm_engine_par_persist(e, &p, 0);
            vc_free_all(e);
            if (!vc_run(e, &cs[c], true, N, 0, &rb[c], NULL)) return 1; // 讀回
            int d = vc_cmp(&ra[c], &rb[c], N);
            bool ok = d < 0 && rb[c].cached == p;
            fails += !ok;
            printf("ssd %s 讀回：命中 %d（寫在 %d），%s → %s\n", cs[c].name, rb[c].cached, p, d < 0 ? "逐位元" : "不同", ok ? "PASS" : "FAIL");
            vc_free_all(e);
            if (cs[c].ni) {
                if (!vc_run(e, &vk, true, N, 0, &r, NULL)) return 1;
                d = vc_cmp(&a1, &r, N);
                ok = d < 0 && r.cached <= cs[c].im[0].r0;
                fails += !ok;
                printf("ssd %s 強制碰撞：命中 %d（第一張圖在 %d），與變體單獨跑 %s → %s\n", cs[c].name, r.cached, cs[c].im[0].r0, d < 0 ? "逐位元" : "不同",
                       ok ? "PASS" : "FAIL");
            }
        }
        sm_engine_set_cache_dir(e, "");
    }
    if (HAS("neg"))
        for (int c = 0; c < nc; c++) {
            if (!cs[c].ni) continue;
            static const char *nm[] = {"", "圖片用 1D rope", "區塊 key 用列號旋轉", "不扣 Δ", "PLE 用別的 token（151643）", "圖片的 h、w 對調"};
            for (int m = 1; m <= 5; m++) { // SALMON_VIS_NEG=逗號分隔：只跑這幾種
                if (getenv("SALMON_VIS_NEG")) { char k[8]; snprintf(k, sizeof k, "%d", m); if (!strstr(getenv("SALMON_VIS_NEG"), k)) continue; }
                vcase V = cs[c];
                if (m == 4) for (int i = 0; i < V.ni; i++) V.im[i].ple = 151643;
                else kops_set_vis_neg(m == 5 ? KOPS_VNEG_SWAPHW : m);
                vres r;
                vc_free_all(e);
                const bool ok = vc_run(e, &V, true, N, 0, &r, lb);
                kops_set_vis_neg(KOPS_VNEG_NONE);
                if (!ok) return 1;
                if (od) { // 負對照的最後 logits（tests/vc_kl.py 對 llama.cpp 比）
                    char p[1200];
                    snprintf(p, sizeof p, "%s/%s.neg%d.lg", od, cs[c].name, m);
                    FILE *f = fopen(p, "wb");
                    if (f) { fwrite(lb, sizeof(float), E_V, f); fclose(f); }
                }
                int same = 0;
                while (same < N && r.t[same] == ra[c].t[same]) same++;
                printf("neg %s %s：最後 logits KL(正確‖負對照) %.4e，token 前 %d/%d 相同\n", cs[c].name, nm[m], vc_kl(la + (size_t)c * E_V, lb), same, N);
                if (tk) {
                    char b[256];
                    printf("  text：");
                    for (int k = 0; k < N; k++) { const int n2 = sm_tok_decode1(tk, r.t[k], b); fwrite(b, 1, (size_t)n2, stdout); }
                    printf("\n");
                }
            }
        }
    if (HAS("speed")) { // 帶圖 prefill vs 同長度的純文字（ids 檔原樣：圖片位置是 <|image_pad|> 等文字 token）：交替 SALMON_VIS_REP 次（預設 5），牆鐘的中位數
        const int R = getenv("SALMON_VIS_REP") ? atoi(getenv("SALMON_VIS_REP")) : 5;
        for (int c = 0; c < nc; c++) {
            double tv[32], tt[32];
            for (int r = 0; r < R && r < 32; r++)
                for (int mm = 0; mm < 2; mm++) {
                    const int m = mm ^ (r & 1); // 先後順序每輪交換
                    vc_free_all(e);
                    const bool aa = getenv("SALMON_VIS_SPEED_AA") != NULL; // 對照：兩邊都跑純文字（看量法本身的偏差）
                    const int32_t *ids = m || aa ? cs[c].txt : cs[c].ids;
                    const int sid = sm_engine_par_pick(e, ids, cs[c].n, 0);
                    if (!m && !aa && cs[c].ni && !sm_engine_set_images(e, sid, cs[c].im, cs[c].ni)) return 1;
                    int done = 0;
                    const double t0 = sm_now(); // 牆鐘（par_prefill_to 回傳時 logits 已在 host；含 slot 配置等兩邊相同的開銷）
                    while (done < cs[c].n)
                        if (!sm_engine_par_prefill_to(e, sid, ids, cs[c].n, 0, &done, NULL)) return 1;
                    (m ? tt : tv)[r] = (sm_now() - t0) * 1e3;
                }
            const int k = R < 32 ? R : 32;
            for (int i = 1; i < k; i++) for (int j = i; j > 0 && tv[j] < tv[j - 1]; j--) { double x = tv[j]; tv[j] = tv[j - 1]; tv[j - 1] = x; }
            for (int i = 1; i < k; i++) for (int j = i; j > 0 && tt[j] < tt[j - 1]; j--) { double x = tt[j]; tt[j] = tt[j - 1]; tt[j - 1] = x; }
            int nimg = 0;
            for (int i = 0; i < cs[c].ni; i++) nimg += cs[c].im[i].gh * cs[c].im[i].gw;
            printf("speed %s：prompt %d（圖片 token %d）帶圖 %.2f ms（%.0f tok/s）、純文字 %.2f ms（%.0f tok/s），差 %+.2f%%（中位數，%d 次交替；min 帶圖 %.2f、文字 %.2f）\n",
                   cs[c].name, cs[c].n, nimg, tv[k / 2], cs[c].n / tv[k / 2] * 1e3, tt[k / 2], cs[c].n / tt[k / 2] * 1e3, (tv[k / 2] / tt[k / 2] - 1) * 100, k, tv[0],
                   tt[0]);
        }
    }
    if (HAS("emb") && od) // 引擎完整路徑的 embedding（對 kvis_run / HF 比）；放掉、不分段重編，必須逐位元相同
        for (int c = 0; c < nc; c++)
            for (int k = 0; k < cs[c].ni; k++) {
                if (cs[c].hd[k] < 0) continue;
                sm_img *g = &cs[c].im[k];
                const size_t nb = (size_t)g->gh * g->gw * E_D * sizeof(float);
                float *a = malloc(nb), *b = malloc(nb);
                cudaMemcpy(a, g->emb, nb, cudaMemcpyDeviceToHost);
                char p[1200];
                snprintf(p, sizeof p, "%s/%s.e%d.f32", od, cs[c].name, k);
                FILE *f = fopen(p, "wb");
                if (f) { fwrite(a, 1, nb, f); fclose(f); }
                eng_vis *V = sm_engine_vis_ctx(e);
                sm_engine_vis_release(e, cs[c].hd[k]);
                eng_vis_trim(V); // 這張圖沒人用了：丟掉，下面重編
                size_t len;
                char *buf = vc_read_file(cs[c].path[k], &len);
                sm_vis_img *pi;
                if (!buf || sm_vis_prep(buf, len, cs[c].maxt[k], &pi)) return 1;
                free(buf);
                eng_vis_set_slice(V, 0);
                const int h = sm_engine_vis_submit(e, pi);
                const double t0 = sm_now();
                if (h < 0 || vc_vis_wait(e, h) != 1 || !sm_engine_vis_get(e, h, g->r0, g)) return 1;
                const double tw = (sm_now() - t0) * 1e3;
                eng_vis_set_slice(V, getenv("SALMON_VIS_SLICE_MS") ? atof(getenv("SALMON_VIS_SLICE_MS")) : 8);
                cs[c].hd[k] = h;
                cudaMemcpy(b, g->emb, nb, cudaMemcpyDeviceToHost);
                const bool same = !memcmp(a, b, nb);
                fails += !same;
                printf("emb %s 圖 %d（%dx%d）：寫 %s；分段 vs 一次送完（%.1f ms vs %.1f ms）%s\n", cs[c].name, k, g->gh, g->gw, p, cs[c].tm[k][7], tw,
                       same ? "逐位元相同 PASS" : "不同 FAIL");
                free(a);
                free(b);
            }
    if (HAS("errs") && getenv("SALMON_VIS_ERRS")) // SALMON_VIS_ERRS=檔:預期錯誤碼,…：probe 與 prep 都要回那個錯誤碼（0 = 要成功）；SALMON_VIS_MAXPIX：sm_vis_set_max_pixels
        for (char *it = (sm_vis_set_max_pixels(getenv("SALMON_VIS_MAXPIX") ? atoll(getenv("SALMON_VIS_MAXPIX")) : 0), strtok(strdup(getenv("SALMON_VIS_ERRS")), ",")); it;
             it = strtok(NULL, ",")) {
            char *col = strrchr(it, ':');
            if (!col) continue;
            *col = 0;
            const int want = atoi(col + 1);
            size_t len;
            char *buf = vc_read_file(it, &len);
            int gh = 0, gw = 0;
            const int rp = buf ? sm_vis_probe(buf, len, 0, &gh, &gw) : -100;
            sm_vis_img *pi = NULL;
            const int rq = buf ? sm_vis_prep(buf, len, 0, &pi) : -100;
            sm_vis_img_free(pi);
            free(buf);
            const bool ok = rq == want && (want ? rp == want || (want == SM_VIS_E_DECODE && rp > 0) : rp > 0); // 像素資料壞掉：probe 只看檔頭，可以成功
            fails += !ok;
            printf("errs %s：probe %d、prep %d（預期 %d：%s）→ %s\n", it, rp, rq, want, sm_vis_strerror(want), ok ? "PASS" : "FAIL");
        }
    if (HAS("vtime")) // 位元組 → 第一個 token：probe / 解碼 / 方向 / resize / SHA / encode / prefill；快取命中
        for (int c = 0; c < nc; c++) {
            if (cs[c].ni != 1 || cs[c].hd[0] < 0) continue;
            const double *t = cs[c].tm[0];
            vc_free_all(e); // 前綴快取也放掉：prefill 從頭算
            const int sid = sm_engine_par_pick(e, cs[c].ids, cs[c].n, 0);
            const double t0 = sm_now();
            if (!sm_engine_set_images(e, sid, cs[c].im, 1)) return 1;
            int done = 0;
            while (done < cs[c].n) if (!sm_engine_par_prefill_to(e, sid, cs[c].ids, cs[c].n, 0, &done, NULL)) return 1;
            const double tpf = (sm_now() - t0) * 1e3;
            // 快取命中：同一份 bytes 再 prep（sha 要從 resize 後的像素算）+ submit（命中，不編碼）
            size_t len;
            char *buf = vc_read_file(cs[c].path[0], &len);
            const double t1 = sm_now();
            sm_vis_img *pi;
            if (!buf || sm_vis_prep(buf, len, cs[c].maxt[0], &pi)) return 1;
            const double t2 = sm_now();
            const int h = sm_engine_vis_submit(e, pi);
            if (h < 0 || vc_vis_wait(e, h) != 1) return 1;
            const double t3 = sm_now();
            sm_engine_vis_release(e, h);
            free(buf);
            const int N = cs[c].im[0].gh * cs[c].im[0].gw;
            printf("vtime %s：%d token（prompt %d）| probe %.3f | 解碼 %.1f 方向 %.1f resize %.1f SHA %.1f（prep %.1f）| encode GPU %.1f 牆鐘 %.1f | prefill %.1f |"
                   " 合計 %.1f ms | 快取命中：prep %.1f + submit→好了 %.3f ms\n",
                   cs[c].name, N, cs[c].n, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], tpf, t[5] + t[7] + tpf, (t2 - t1) * 1e3, (t3 - t2) * 1e3);
        }
    if (HAS("interf") && getenv("SALMON_VIS_IFILE")) { // 編碼期間其他對話的 decode：每步牆鐘（par_decode，greedy）
        eng_vis *V = sm_engine_vis_ctx(e);
        const char *ib = getenv("SALMON_VIS_IB") ? getenv("SALMON_VIS_IB") : "1,8", *isl = getenv("SALMON_VIS_ISLICE") ? getenv("SALMON_VIS_ISLICE") : "8";
        const int np = cs[0].n < 512 ? cs[0].n : 512;
        char *files = strdup(getenv("SALMON_VIS_IFILE"));
        for (char *fs = strtok(files, ","); fs; fs = strtok(NULL, ",")) {
            char path[1024];
            snprintf(path, sizeof path, "%s", fs);
            char *at = strrchr(path, '@');
            const int mt = at ? atoi(at + 1) : 0;
            if (at) *at = 0;
            size_t len;
            char *buf = vc_read_file(path, &len);
            if (!buf) { fprintf(stderr, "開不了 %s\n", path); return 1; }
            for (const char *q = ib; *q;) {
                char *end;
                const int B = (int)strtol(q, &end, 10);
                q = *end ? end + 1 : end;
                for (const char *r = isl; *r;) {
                    const double sl = strtod(r, &end);
                    r = *end ? end + 1 : end;
                    vc_free_all(e);
                    eng_vis_set_slice(V, sl);
                    int sid[SM_PAR_MAX];
                    int32_t tok[SM_PAR_MAX];
                    bool *busy = calloc((size_t)sm_engine_par_slots(e), sizeof *busy);
                    unsigned long long rng[SM_PAR_MAX];
                    const sm_gen gg = {.temperature = 0};
                    const sm_gen *gp[SM_PAR_MAX];
                    unsigned long long *rp[SM_PAR_MAX];
                    for (int i = 0; i < B; i++) {
                        sid[i] = sm_engine_par_pick(e, cs[0].txt, np, busy);
                        if (sid[i] < 0) { fprintf(stderr, "沒有空的 slot（SALMON_SLOTS）\n"); return 1; }
                        busy[sid[i]] = true;
                        const float *l = sm_engine_par_prefill(e, sid[i], cs[0].txt, np, NULL);
                        if (!l) return 1;
                        tok[i] = vc_argmax(l);
                        rng[i] = 1, gp[i] = &gg, rp[i] = &rng[i];
                    }
                    free(busy);
                    enum { KB = 40, KMAX = 20000 };
                    static double ts[KMAX];
                    int nb = 0, nd = 0;
                    double tenc = 0;
                    int h = -1;
                    sm_vis_img *pi = NULL;
                    if (sm_vis_prep(buf, len, mt, &pi)) return 1;
                    int32_t tout[SM_PAR_MAX];
#define VC_DEC() (sm_engine_par_decode(e, sid, tok, B, gp, rp, tout, NULL) || (memcpy(tok, tout, sizeof(int32_t) * (size_t)B), 0))
                    for (int k = 0; B && k < 5; k++) if (VC_DEC()) return 1; // 暖機
                    for (int phase = 0; phase < 2; phase++) { // 0：基準 KB 步；1：submit，邊 poll 邊 decode 到好
                        double t0 = sm_now();
                        if (phase) { h = sm_engine_vis_submit(e, pi); if (h < 0) return 1; }
                        for (int k = 0;; k++) {
                            if (phase) {
                                const int rc = sm_engine_vis_poll(e, h);
                                if (rc < 0) return 1;
                                if (rc) { tenc = (sm_now() - t0) * 1e3; break; }
                                if (!B) { struct timespec tq = {0, 50000}; nanosleep(&tq, NULL); continue; }
                            } else if (k == KB || !B) break;
                            const double a = sm_now();
                            if (VC_DEC()) return 1;
                            const double d = (sm_now() - a) * 1e3;
                            if (phase && nd < KMAX) ts[KB + nd++] = d;
                            else if (!phase) ts[nb++] = d;
                        }
                    }
#undef VC_DEC
                    double st[3];
                    eng_vis_stats(V, h, st);
                    sm_engine_vis_release(e, h);
                    eng_vis_trim(V);
                    // 中位數 / p90 / 最大
                    double *bs = ts, *ds = ts + KB;
                    for (int i = 1; i < nb; i++) for (int j = i; j > 0 && bs[j] < bs[j - 1]; j--) { double x = bs[j]; bs[j] = bs[j - 1]; bs[j - 1] = x; }
                    for (int i = 1; i < nd; i++) for (int j = i; j > 0 && ds[j] < ds[j - 1]; j--) { double x = ds[j]; ds[j] = ds[j - 1]; ds[j - 1] = x; }
                    int ggh, ggw;
                    sm_vis_probe(buf, len, mt, &ggh, &ggw);
                    if (B)
                        printf("interf %s（%d token）B=%d 分段 %.0f ms：decode 一步 基準 中位 %.2f ms（%.1f tok/s）｜編碼期間 %d 步 中位 %.2f（%.1f tok/s，%+.0f%%）"
                               " p90 %.2f 最大 %.2f ms｜編碼牆鐘 %.0f ms（GPU %.0f）\n",
                               path, ggh * ggw, B, sl, bs[nb / 2], B * 1e3 / bs[nb / 2], nd, nd ? ds[nd / 2] : 0, nd ? B * 1e3 / ds[nd / 2] : 0,
                               nd ? (bs[nb / 2] / ds[nd / 2] - 1) * 100 : 0, nd ? ds[nd * 9 / 10] : 0, nd ? ds[nd - 1] : 0, tenc, st[1]);
                    else printf("interf %s（%d token）B=0 分段 %.0f ms：編碼牆鐘 %.0f ms（GPU %.0f）\n", path, ggh * ggw, sl, tenc, st[1]);
                    fflush(stdout);
                }
            }
            free(buf);
        }
        free(files);
        eng_vis_set_slice(V, getenv("SALMON_VIS_SLICE_MS") ? atof(getenv("SALMON_VIS_SLICE_MS")) : 8);
    }
#undef HAS
    if (tk) sm_tok_close(tk);
    vc_free_all(e);
    printf("SALMON_VIS：%s（失敗 %d）\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
