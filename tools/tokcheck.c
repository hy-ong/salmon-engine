// from v1.8.0 (tools/tokcheck.c, tag v1.8.0 = 7ca8eec).
// tokenizer 對照：把檔案編碼成 token id（逗號分隔印出），並檢查解碼後是否還原原文、多個執行緒同時編碼的結果是否與單獨編碼相同
// 用法：build/tokcheck 檔案 [-q]（SALMON_TOK_GGUF=GGUF 檔或目錄，或 tokenizer.json 所在 / Strata 模型目錄，預設 models/qwen4-iq3s）
// 比對模式 build/tokcheck --cmp GGUF檔 tokenizer.json [語料檔…]：GGUF metadata 的 tokenizer 對官方 tokenizer.json，
//   比 vocab（每個 id 的位元組）、merges（逐條）、特殊 token（added_tokens 的 id 與 token_type）、語料的編碼結果；只報差異，不決定用哪個
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "gguf.h"
#include "json.h"
#include "plat.h"
#include "tok.h"

// ---------------------------------------------------------------- 比對模式
static char *cmp_slurp(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    *n = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc(*n + 1);
    if (fread(s, 1, *n, f) != *n) { free(s); fclose(f); return NULL; }
    s[*n] = 0;
    fclose(f);
    return s;
}

static int cmp_main(int argc, char **argv) {
    char err[512];
    int diff = 0;
#define DIFF(...) do { if (diff++ < 50) { printf("  差異："); printf(__VA_ARGS__); printf("\n"); } } while (0)
    sm_gguf *g = sm_gguf_open(argv[2], err, sizeof err);
    if (!g) { fprintf(stderr, "%s\n", err); return 2; }
    size_t tn;
    char *tj = cmp_slurp(argv[3], &tn);
    js *root = tj ? js_parse(tj, tn, err, sizeof err) : NULL;
    if (!root) { fprintf(stderr, "讀不了 %s %s\n", argv[3], tj ? err : ""); return 2; }
    const js *model = js_get(root, "model"), *vocab = js_get(model, "vocab"), *merges = js_get(model, "merges"), *added = js_get(root, "added_tokens");
    const sm_gkv *gt = sm_gguf_get(g, "tokenizer.ggml.tokens"), *gm = sm_gguf_get(g, "tokenizer.ggml.merges"), *gty = sm_gguf_get(g, "tokenizer.ggml.token_type");
    if (!gt || !gm || !gty || gt->type != SM_GV_ARR || gt->atype != SM_GV_STR || gm->atype != SM_GV_STR || gty->atype != SM_GV_I32 || !vocab || !merges || !added) {
        fprintf(stderr, "缺 tokenizer 欄位\n");
        return 2;
    }
    char **tok = gt->arr, **mer = gm->arr;
    const int32_t *ty = gty->arr;
    const uint64_t nv = gt->n;
    printf("GGUF：%s\n  tokenizer.ggml.model %s、pre %s；tokens %llu、merges %llu、token_type %llu\n", argv[2], sm_gguf_str(g, "tokenizer.ggml.model"),
           sm_gguf_str(g, "tokenizer.ggml.pre"), (unsigned long long)nv, (unsigned long long)gm->n, (unsigned long long)gty->n);
    printf("tokenizer.json：%s\n  model.type %s；vocab %d、merges %d、added_tokens %d\n", argv[3], js_str(model, "type"), vocab->n, merges->n, added->n);
    // 1. vocab：tokenizer.json 的每個 (字串, id) → GGUF tokens[id] 相同且 token_type = 1
    int nt[8] = {0};
    for (uint64_t i = 0; i < gty->n; i++) nt[ty[i] >= 0 && ty[i] < 8 ? ty[i] : 0]++;
    printf("  GGUF token_type 分布：1（一般）%d、3（control）%d、4（user defined）%d、5（未使用）%d、其他 %d\n", nt[1], nt[3], nt[4], nt[5], nt[0] + nt[2] + nt[6] + nt[7]);
    char *seen = calloc(nv, 1);
    int vbad = 0;
    for (const js *k = vocab->kid; k; k = k->next) {
        const int id = (int)k->num;
        if (id < 0 || (uint64_t)id >= nv) { DIFF("vocab %s 的 id %d 超出 GGUF tokens", k->key, id); vbad++; continue; }
        if (strcmp(tok[id], k->key)) { DIFF("id %d：tokenizer.json %s、GGUF %s", id, k->key, tok[id]); vbad++; }
        if (ty[id] != 1) { DIFF("id %d（%s）在 tokenizer.json 是一般 vocab，GGUF token_type %d", id, k->key, ty[id]); vbad++; }
        seen[id] = 1;
    }
    printf("vocab：%d 筆逐一比對，差異 %d\n", vocab->n, vbad);
    // 2. added_tokens：id、內容、special ↔ token_type（special → 3、非 special → 4）
    int abad = 0;
    for (const js *k = added->kid; k; k = k->next) {
        const int id = (int)js_num(k, "id", -1);
        const char *c = js_str(k, "content");
        const bool sp = js_bool(k, "special", false);
        if (id < 0 || (uint64_t)id >= nv || !c) { DIFF("added_token id %d 超出", id); abad++; continue; }
        if (strcmp(tok[id], c)) { DIFF("added id %d：tokenizer.json %s、GGUF %s", id, c, tok[id]); abad++; }
        if (ty[id] != (sp ? 3 : 4)) { DIFF("added id %d（%s，special=%d）GGUF token_type %d", id, c, sp, ty[id]); abad++; }
        if (seen[id]) { DIFF("id %d 同時在 vocab 與 added_tokens", id); abad++; }
        seen[id] = 2;
    }
    int extra = 0, extra_non5 = 0;
    for (uint64_t i = 0; i < nv; i++)
        if (!seen[i]) { extra++; if (ty[i] != 5) { extra_non5++; DIFF("GGUF id %llu（%s，type %d）不在 tokenizer.json", (unsigned long long)i, tok[i], ty[i]); } }
    printf("added_tokens：%d 筆，差異 %d；GGUF 多出（tokenizer.json 沒有）的 id %d 個，其中 token_type 不是 5（未使用）的 %d 個\n", added->n, abad, extra, extra_non5);
    // 3. merges：逐條（tokenizer.json 是 "a b" 或 ["a", "b"]）
    int mbad = 0, i = 0;
    if ((uint64_t)merges->n != gm->n) { DIFF("merges 數：tokenizer.json %d、GGUF %llu", merges->n, (unsigned long long)gm->n); mbad++; }
    for (const js *k = merges->kid; k && (uint64_t)i < gm->n; k = k->next, i++) {
        char buf[1024];
        if (k->t == JS_STR) snprintf(buf, sizeof buf, "%s", k->s);
        else if (k->t == JS_ARR && k->n == 2) snprintf(buf, sizeof buf, "%s %s", k->kid->s, k->kid->next->s);
        else { DIFF("merge %d 格式不認得", i); mbad++; continue; }
        if (strcmp(buf, mer[i])) { DIFF("merge %d：tokenizer.json「%s」、GGUF「%s」", i, buf, mer[i]); mbad++; }
    }
    printf("merges：%d 條逐條比對（依 rank），差異 %d\n", i, mbad);
    // 4. 特殊 id 的 metadata
    int64_t v;
    printf("GGUF 特殊 id：");
    const char *keys[] = {"tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id", "tokenizer.ggml.unknown_token_id",
                          "tokenizer.ggml.add_bos_token", "tokenizer.ggml.add_eos_token"};
    for (int k = 0; k < 6; k++) {
        const sm_gkv *e = sm_gguf_get(g, keys[k]);
        if (!e) printf("%s 沒有；", keys[k] + 15);
        else if (e->type == SM_GV_BOOL) printf("%s %s；", keys[k] + 15, e->u ? "true" : "false");
        else if (sm_gguf_int(g, keys[k], &v)) printf("%s %lld（%s）；", keys[k] + 15, (long long)v, v >= 0 && (uint64_t)v < nv ? tok[v] : "?");
    }
    printf("\n");
    // 5. 語料：兩邊的 salmon-engine tokenizer 各自編碼（GGUF 版 = sm_tok_open_gguf，tokenizer.json 版 = sm_tok_open_any(目錄)）
    sm_tok *a = sm_tok_open_gguf(argv[2], err, sizeof err);
    char dir[4096];
    snprintf(dir, sizeof dir, "%s", argv[3]);
    char *sl = strrchr(dir, '/');
    if (sl) *sl = 0; else snprintf(dir, sizeof dir, ".");
    sm_tok *b = a ? sm_tok_open_any(dir, NULL, err, sizeof err) : NULL;
    if (!a || !b) { fprintf(stderr, "%s\n", err); return 2; }
    printf("salmon-engine tokenizer：GGUF 版 vocab %d、tokenizer.json 版 vocab %d\n", sm_tok_vocab(a), sm_tok_vocab(b));
    int dbad = 0;
    const int nvb = sm_tok_vocab(b);
    for (int id = 0; id < nvb; id++) {
        char x[256], y[256];
        const int lx = sm_tok_decode1(a, id, x), ly = sm_tok_decode1(b, id, y);
        if (lx != ly || memcmp(x, y, (size_t)lx)) { DIFF("decode1(%d) 不同", id); dbad++; }
    }
    printf("decode1：id 0–%d 逐一比對位元組，差異 %d\n", nvb - 1, dbad);
    int cbad = 0;
    for (int f = 4; f < argc; f++) {
        size_t n;
        char *s = cmp_slurp(argv[f], &n);
        if (!s) { fprintf(stderr, "讀不了 %s\n", argv[f]); return 2; }
        const int ca = sm_tok_encode(a, s, n, NULL, 0), cb = sm_tok_encode(b, s, n, NULL, 0);
        int32_t *ia = malloc(sizeof(int32_t) * (size_t)(ca + 1)), *ib = malloc(sizeof(int32_t) * (size_t)(cb + 1));
        sm_tok_encode(a, s, n, ia, ca);
        sm_tok_encode(b, s, n, ib, cb);
        int first = -1;
        for (int k = 0; k < (ca < cb ? ca : cb) && first < 0; k++)
            if (ia[k] != ib[k]) first = k;
        if (first < 0 && ca != cb) first = ca < cb ? ca : cb;
        printf("  %s：%zu bytes → GGUF %d、tokenizer.json %d 個 token，%s\n", argv[f], n, ca, cb, first < 0 ? "完全相同" : "不同");
        if (first >= 0) { DIFF("%s 第 %d 個 token 起不同", argv[f], first); cbad++; }
        free(ia); free(ib); free(s);
    }
    printf("語料：%d 個檔案，不同 %d 個\n", argc - 4, cbad);
    printf("== %s（差異共 %d 項）\n", diff ? "不同" : "完全相同", diff);
    sm_tok_close(a); sm_tok_close(b);
    js_free(root); free(tj); free(seen);
    sm_gguf_close(g);
    return diff ? 1 : 0;
#undef DIFF
}

// 多個執行緒共用一個剛開好的 tokenizer 同時編碼（serve 的連線執行緒沒有鎖）
enum { NTHR = 8 };
typedef struct {
    const sm_tok *t;
    const char *s;
    size_t n;
    int32_t *ids;
    int cnt;
} enc_arg;
static void *enc_main(void *p) {
    enc_arg *a = p;
    a->ids = malloc(sizeof(int32_t) * (a->n + 1));
    a->cnt = sm_tok_encode(a->t, a->s, a->n, a->ids, (int)a->n + 1);
    return NULL;
}

int main(int argc, char **argv) {
    if (argc >= 4 && !strcmp(argv[1], "--cmp")) return cmp_main(argc, argv); // 比對模式
    if (argc < 2) { fprintf(stderr, "用法：%s 檔案 [-q]\n", argv[0]); return 2; }
    char err[512];
    double t0 = sm_now();
    sm_tok *t = sm_tok_open_any(getenv("SALMON_TOK_GGUF") ? getenv("SALMON_TOK_GGUF") : "models/qwen4-iq3s", NULL, err, sizeof err); // Qwen4 GGUF 或 tokenizer.json
    if (!t) { fprintf(stderr, "%s\n", err); return 1; }
    const double tl = sm_now() - t0;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return 1;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = malloc((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) return 1;
    fclose(f);
    enc_arg ea[NTHR]; // 先跑：tokenizer 第一次使用就是同時的
    pthread_t th[NTHR];
    for (int i = 0; i < NTHR; i++) {
        ea[i] = (enc_arg){.t = t, .s = s, .n = (size_t)n};
        if (pthread_create(&th[i], NULL, enc_main, &ea[i])) return 1;
    }
    for (int i = 0; i < NTHR; i++) pthread_join(th[i], NULL);
    t0 = sm_now();
    const int cnt = sm_tok_encode(t, s, (size_t)n, NULL, 0);
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)(cnt + 1));
    sm_tok_encode(t, s, (size_t)n, ids, cnt);
    const double te = sm_now() - t0;
    int par_same = 1;
    for (int i = 0; i < NTHR; i++) {
        par_same &= ea[i].cnt == cnt && !memcmp(ea[i].ids, ids, sizeof(int32_t) * (size_t)cnt);
        free(ea[i].ids);
    }
    char *back = malloc((size_t)cnt * 256 + 1);
    size_t bl = 0;
    for (int i = 0; i < cnt; i++) bl += (size_t)sm_tok_decode1(t, ids[i], back + bl);
    const int same = bl == (size_t)n && !memcmp(back, s, (size_t)n);
    if (argc < 3)
        for (int i = 0; i < cnt; i++) printf("%d%s", ids[i], i + 1 < cnt ? "," : "\n");
    fprintf(stderr, "載入 %.2f 秒；%ld bytes → %d 個 token（%.1f ms，%.1f MB/s）；解碼還原：%s；%d 個執行緒同時編碼：%s\n", tl, n, cnt, te * 1e3,
            n / te / 1e6, same ? "相同" : "不同", NTHR, par_same ? "相同" : "不同");
    sm_tok_close(t);
    return !par_same;
}
