// from v1.8.0 (tools/run.c, tag v1.8.0 = 7ca8eec).
#include <math.h>
// 用 engine 跑一段 token：prompt 走 prefill（給 dump 目錄時逐個餵入），再 greedy 生成。
// 用法：build/run "760,6511,314,9338,369" [生成數量] [dump 目錄]
//   dump 目錄：每個 prompt 位置存一份每層殘差流（layers_t{t}.bin，[40][8192] float），以及最後的 logits
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "engine.h"
#include "plat.h"
#include "run.h"
#include "tok.h"

static bool print_cb(void *ctx, int32_t t) {
    char buf[256];
    const int n = sm_tok_decode1(ctx, t, buf);
    fwrite(buf, 1, (size_t)n, stdout);
    fflush(stdout);
    return true;
}

// SALMON_PAR_KL=1：大 batch（不要求逐位元）的檢查。單獨跑的每步記下前 PKL 個 token 的 log 機率與 top-2 差；並發的每步（token 還與單獨相同時）
// 算 KL(單獨‖並發)（只在單獨的前 PKL 個 token 上），並記下第一個不同 token 的位置與那步單獨的 top-2 差
enum { PKL = 256 };
typedef struct { float l; int32_t id; } kl_e;
static int kl_cmp(const void *a, const void *b) { const float x = ((const kl_e *)a)->l, y = ((const kl_e *)b)->l; return (x < y) - (x > y); }
static double kl_lse(const float *l) {
    float m = l[0];
    for (int v = 1; v < 248320; v++) m = l[v] > m ? l[v] : m;
    double s = 0;
    for (int v = 0; v < 248320; v++) s += exp((double)l[v] - m);
    return m + log(s);
}
static void kl_sift(kl_e *h, int q) { // 最小堆下沉
    for (;;) {
        int c = 2 * q + 1;
        if (c >= PKL) return;
        if (c + 1 < PKL && h[c + 1].l < h[c].l) c++;
        if (h[q].l <= h[c].l) return;
        const kl_e t = h[q]; h[q] = h[c]; h[c] = t; q = c;
    }
}
static void kl_top(const float *l, int32_t *id, float *lp, float *gap) { // 前 PKL 大的 token（由大到小）、log 機率、top-2 差
    kl_e h[PKL];
    for (int v = 0; v < PKL; v++) h[v] = (kl_e){l[v], v};
    for (int q = PKL / 2 - 1; q >= 0; q--) kl_sift(h, q);
    for (int v = PKL; v < 248320; v++)
        if (l[v] > h[0].l) { h[0] = (kl_e){l[v], v}; kl_sift(h, 0); }
    qsort(h, PKL, sizeof h[0], kl_cmp);
    const double lse = kl_lse(l);
    for (int j = 0; j < PKL; j++) { id[j] = h[j].id; lp[j] = (float)(h[j].l - lse); }
    *gap = h[0].l - h[1].l;
}
static double kl_div(const int32_t *id, const float *lp, const float *q) {
    const double lq = kl_lse(q);
    double s = 0;
    for (int j = 0; j < PKL; j++) s += exp((double)lp[j]) * (lp[j] - (q[id[j]] - lq));
    return s;
}

enum { PM = 64 }; // SALMON_PAR 最多幾個對話
// SALMON_PAR 計時的迴圈裡的 greedy：與 serve 相同，B 列平行呼叫 sm_engine_sample（原本單執行緒逐列掃每列約 0.7 ms，
// 整段算進牆鐘：nb=64 每步多 43 ms）。B ≤ 8 逐列呼叫：每列約 0.07 ms，比叫醒 OpenMP 的執行緒（約 1.1 ms）快
static void par_greedy(const float *bl, int B, int32_t *out) {
    static const sm_gen g = {.temperature = 0};
#pragma omp parallel for schedule(dynamic, 1) if (B > 8)
    for (int i = 0; i < B; i++) {
        unsigned long long r = 0;
        out[i] = sm_engine_sample(bl + (size_t)i * 248320, &g, &r);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "用法：%s token,token,...|@檔案 [生成數量] [dump 目錄]（SALMON_CTX=最大 context，預設 4096）\n", argv[0]);
        return 2;
    }
    int ngen = argc > 2 ? atoi(argv[2]) : 16;
    const char *dump = argc > 3 ? argv[3] : NULL;
    // token 可以直接給，或用 @檔案（逗號分隔）
    char *text = argv[1];
    if (text[0] == '@') {
        FILE *f = fopen(text + 1, "rb");
        if (!f) { fprintf(stderr, "開不了 %s\n", text + 1); return 1; }
        fseek(f, 0, SEEK_END);
        long len = ftell(f);
        fseek(f, 0, SEEK_SET);
        text = malloc((size_t)len + 1);
        text[fread(text, 1, (size_t)len, f)] = 0;
        fclose(f);
    }
    const int maxn = 1 << 20;
    int32_t *ids = malloc(sizeof(int32_t) * maxn);
    int n = 0;
    for (char *s = text; *s && n < maxn;) {
        char *e0 = s;
        long v = strtol(s, &s, 10);
        if (s == e0) break;
        ids[n++] = (int32_t)v;
        if (*s == ',') s++;
    }
    const int ctx = getenv("SALMON_CTX") ? atoi(getenv("SALMON_CTX")) : (n + ngen + 64 > 4096 ? n + ngen + 64 : 4096);
    char err[1024];
    double t0 = sm_now();
    sm_engine *e = sm_engine_open(getenv("SALMON_MODEL") ? getenv("SALMON_MODEL") : "models/qwen4-ultra", ctx, err, sizeof err);
    if (!e) {
        fprintf(stderr, "❌ %s\n", err);
        return 1;
    }
    printf("載入 %.1f 秒\n", sm_now() - t0);
    if (getenv("SALMON_VIS")) { const int rc = run_vis_main(e, ngen); sm_engine_close(e); return rc; } // vision（run.h；argv[1] 不用）
    static float layers[40 * 8192];
    const float *lg = NULL;
    if (getenv("SALMON_GEN")) { // 一般生成：取樣參數由環境變數設定，印出解碼後的文字
        // 模型目錄可以是 Ultra 或 GGUF：GGUF 模型沒有 tokenizer.json 時用分類好的主檔的 tokenizer（不是依檔名順序找）
        const sm_model *mm = sm_engine_model(e);
        const char *tg = getenv("SALMON_GGUF") ? getenv("SALMON_GGUF") : mm->src == SM_SRC_GGUF ? mm->gguf_path : NULL;
        sm_tok *tk = sm_tok_open_any(getenv("SALMON_MODEL") ? getenv("SALMON_MODEL") : "models/qwen4-ultra", tg, err, sizeof err);
        if (!tk) { fprintf(stderr, "%s\n", err); return 1; }
        const int32_t stops[2] = {248046, 248044};
        sm_gen g = {.temperature = getenv("SALMON_TEMP") ? (float)atof(getenv("SALMON_TEMP")) : 0.7f, .top_k = 20, .top_p = 0.95f,
                    .seed = getenv("SALMON_SEED") ? strtoull(getenv("SALMON_SEED"), NULL, 10) : 1, .max_tokens = ngen, .stop = stops, .nstop = 2,
                    .spec = !getenv("SALMON_NO_SPEC")};
        sm_gen_stats st;
        if (getenv("SALMON_CACHE_DIR")) sm_engine_set_cache_dir(e, getenv("SALMON_CACHE_DIR")); // SSD 快取（tests/gguf_cache_fp.sh：Ultra 寫的檔 GGUF 不能讀）
        printf("----\n");
        int fin = sm_engine_generate_ex(e, ids, n, &g, print_cb, tk, &st);
        printf("\n----\n結束原因 %d；prompt %d（%.0f ms）；生成 %d 個 token %.0f ms（%.1f tok/s）；%d 輪、接受 %d 個猜測\n", fin, st.prompt,
               st.prefill_ms, st.gen, st.gen_ms, st.gen / st.gen_ms * 1e3, st.rounds, st.accepted);
        sm_tok_close(tk);
        sm_engine_close(e);
        return 0;
    }
    if (getenv("SALMON_MTP")) {
        int32_t out[4096];
        int st[2] = {0, 0};
        double tm[3] = {0};
        int got = sm_engine_generate_mtp(e, ids, n, ngen, out, st, tm);
        if (got < 0) { fprintf(stderr, "SALMON_MTP 失敗：generate_mtp 出錯或後端未支援\n"); sm_engine_close(e); return 1; }
        printf("生成：");
        for (int i = 0; i < got; i++) printf("%d%s", out[i], i + 1 < got ? "," : "\n");
        printf("MTP：%d 輪、猜中 %d 次（%.1f%%），每輪平均產出 %.2f 個 token；每輪 GPU %.2f ms\n", st[0], st[1],
               100.0 * st[1] / (st[0] ? st[0] : 1), (double)(got - 1) / (st[0] ? st[0] : 1), tm[1] / (st[0] ? st[0] : 1));
        printf("生成 %d 個 token：GPU %.0f ms（%.1f tok/s）、牆鐘 %.0f ms（%.1f tok/s）\n", got - 1, tm[1], (got - 1) / tm[1] * 1e3, tm[2],
               (got - 1) / tm[2] * 1e3);
        sm_engine_close(e);
        return 0;
    }
    if (getenv("SALMON_PF_SPLIT")) { // 從中間接續的 prefill 與一次 prefill 的最後 logits 差多少：SALMON_PF_SPLIT=k1,k2,…（先 prefill [0,k)，再 [k,n)）；
                                 // k 後面加 +s：先 prefill [0,k)、decode 一步一步餵到 k+s（像生成結束的快照），再 prefill 其餘
        double pm = 0;
        sm_engine_reset(e);
        const float *a = sm_engine_prefill(e, ids, n, NULL, &pm);
        if (!a) return 1;
        float *ac = malloc(248320 * 4);
        memcpy(ac, a, 248320 * 4);
        if (getenv("SALMON_PF_SPLIT_REF")) { // 基準改成逐 token decode（慢；短 prompt 用），並先印一次 prefill 與它的差
            float *full = malloc(248320 * 4);
            memcpy(full, ac, 248320 * 4);
            sm_engine_reset(e);
            const float *r = NULL;
            for (int i = 0; i < n; i++) if (!(r = sm_engine_step(e, ids[i], NULL))) return 1;
            memcpy(ac, r, 248320 * 4);
            int ar = 0, an = 0;
            for (int i = 1; i < 248320; i++) { if (ac[i] > ac[ar]) ar = i; if (full[i] > full[an]) an = i; }
            double zr = 0, zn = 0, kl = 0, num = 0, den = 0;
            for (int i = 0; i < 248320; i++) { zr += exp((double)ac[i] - ac[ar]); zn += exp((double)full[i] - full[an]); }
            for (int i = 0; i < 248320; i++) {
                const double d = (double)ac[i] - full[i], lr = (double)ac[i] - ac[ar] - log(zr), ln = (double)full[i] - full[an] - log(zn);
                kl += exp(lr) * (lr - ln); num += d * d; den += (double)ac[i] * ac[i];
            }
            printf("一次 prefill vs 逐 token decode：argmax %d/%d、KL %.2e、rel %.2e\n", ar, an, kl, sqrt(num / den));
            free(full);
        }
        for (const char *q = getenv("SALMON_PF_SPLIT"); *q;) {
            char *end;
            const int k = (int)strtol(q, &end, 10);
            int sd = 0;
            if (*end == '+') sd = (int)strtol(end + 1, &end, 10);
            q = *end ? end + 1 : end;
            if (k <= 0 || k + sd >= n) continue;
            sm_engine_reset(e);
            const float *b = sm_engine_prefill(e, ids, k, NULL, &pm);
            for (int i = k; b && i < k + sd; i++) b = sm_engine_step(e, ids[i], NULL);
            if (b) b = sm_engine_prefill(e, ids + k + sd, n - k - sd, NULL, &pm);
            if (!b) return 1;
            int ar = 0, an = 0;
            for (int i = 1; i < 248320; i++) { if (ac[i] > ac[ar]) ar = i; if (b[i] > b[an]) an = i; }
            double zr = 0, zn = 0, kl = 0, num = 0, den = 0, mx = 0;
            for (int i = 0; i < 248320; i++) { zr += exp((double)ac[i] - ac[ar]); zn += exp((double)b[i] - b[an]); }
            for (int i = 0; i < 248320; i++) {
                const double d = (double)ac[i] - b[i], lr = (double)ac[i] - ac[ar] - log(zr), ln = (double)b[i] - b[an] - log(zn);
                kl += exp(lr) * (lr - ln); num += d * d; den += (double)ac[i] * ac[i]; if (fabs(d) > mx) mx = fabs(d);
            }
            printf("split %d+%d（k %% 64 = %d）：argmax %d/%d、KL %.2e、max|Δ| %.3f、rel %.2e%s\n", k, sd, k % 64, ar, an, kl, mx, sqrt(num / den),
                   memcmp(ac, b, 248320 * 4) ? "" : "（逐位元相同）");
        }
        sm_engine_close(e);
        return 0;
    }
    if (getenv("SALMON_PF_CHUNK")) { // 分段 prefill（每段 SALMON_PF_CHUNK 個 token，接著上一段）與一次 prefill 的最後 logits 比
        const int C = atoi(getenv("SALMON_PF_CHUNK"));
        double pm = 0;
        sm_engine_reset(e);
        const float *a = sm_engine_prefill(e, ids, n, NULL, &pm);
        if (!a) return 1;
        float *ac = malloc(248320 * 4);
        memcpy(ac, a, 248320 * 4);
        const float *s1 = sm_engine_step(e, 760, NULL);
        float *sc = malloc(248320 * 4);
        memcpy(sc, s1, 248320 * 4);
        sm_engine_reset(e);
        const float *b = NULL;
        for (int i = 0; i < n; i += C) if (!(b = sm_engine_prefill(e, ids + i, n - i < C ? n - i : C, NULL, &pm))) return 1;
        printf("分段 %d：prefill logits %s", C, memcmp(ac, b, 248320 * 4) ? "不同" : "相同");
        const float *s2 = sm_engine_step(e, 760, NULL);
        printf("、下一步 %s\n", memcmp(sc, s2, 248320 * 4) ? "不同" : "相同");
        sm_engine_close(e);
        return 0;
    }
    if (getenv("SALMON_PAR_TR")) { // 逐層比：一般 decode 一步 vs 並發（B = 1）一步（prompt 的最後一個 token；SALMON_TRACE 要設）
        enum { REC = 10240 * 4 + 2560 * 2 };
        double pm = 0;
        sm_engine_reset(e);
        if (!sm_engine_prefill(e, ids, n - 1, NULL, &pm)) return 1;
        sm_engine_trace_buf(e, 0);
        const float *dl = sm_engine_step(e, ids[n - 1], NULL);
        float *dlc = malloc(248320 * 4);
        memcpy(dlc, dl, 248320 * 4);
        uint8_t *a = malloc((size_t)48 * 2 * REC);
        const void *ta = sm_engine_trace_buf(e, 0);
        if (!ta) { fprintf(stderr, "SALMON_PAR_TR 失敗：沒有逐層 trace（後端未支援，或沒設 SALMON_TRACE）\n"); sm_engine_close(e); return 1; }
        memcpy(a, ta, (size_t)48 * 2 * REC);
        setenv("SALMON_SLOTS", "3", 1);
        const int TB = atoi(getenv("SALMON_PAR_TR")) > 1 ? atoi(getenv("SALMON_PAR_TR")) : 1; // SALMON_PAR_TR=k：同一個 prompt k 份一起，各欄都與 decode 比
        int sidv[8];
        int32_t tkv[8];
        bool *busy = calloc((size_t)sm_engine_par_slots(e), sizeof *busy);
        for (int q = 0; q < TB; q++) {
            sidv[q] = sm_engine_par_pick(e, ids, n - 1, busy);
            if (sidv[q] < 0) { fprintf(stderr, "沒有空的 slot（SALMON_SLOTS）\n"); return 1; }
            busy[sidv[q]] = true;
            if (!sm_engine_par_prefill(e, sidv[q], ids, n - 1, NULL)) return 1;
            tkv[q] = ids[n - 1];
        }
        free(busy);
        const float *plg = sm_engine_par_step(e, sidv, tkv, TB, NULL);
        if (!plg) return 1;
        for (int q = 0; q < TB; q++) printf("第 %d 欄 logits：%s\n", q, memcmp(plg + (size_t)q * 248320, dlc, 248320 * 4) ? "不同" : "相同");
        const uint8_t *c0 = sm_engine_trace_buf(e, 0);
        if (!c0) { fprintf(stderr, "SALMON_PAR_TR 失敗：並發的一步沒有逐層 trace\n"); sm_engine_close(e); return 1; }
        for (int q = 0; q < TB; q++) {
        const uint8_t *c = c0 + (size_t)q * 48 * 2 * REC;
        printf("第 %d 欄：", q);
        for (int l = 0; l < 48; l++)
            for (int pt = 0; pt < 2; pt++) {
                const size_t o = ((size_t)l * 2 + pt) * REC;
                const bool hs = !memcmp(a + o, c + o, 10240 * 4), os = !memcmp(a + o + 10240 * 4, c + o + 10240 * 4, 2560 * 2);
                if (!hs || !os) { printf("第 %d 層%s：h %s、out %s\n", l, pt ? "（MoE 之後）" : "（attention / DeltaNet 之後）", hs ? "同" : "不同", os ? "同" : "不同"); l = 48; break; }
            }
        }
        printf("比完\n");
        sm_engine_close(e);
        return 0;
    }
    if (getenv("SALMON_PAR_LG")) { // 一個 prompt：一般 decode（prefill + sm_engine_step）與並發路徑（B = 1）逐步比 logits，印出第一個不同的步
        const int N = ngen;
        float *ref = malloc((size_t)N * 248320 * 4);
        int32_t *rt = malloc(sizeof(int32_t) * (size_t)N);
        double pm = 0;
        sm_engine_reset(e);
        const float *l0 = sm_engine_prefill(e, ids, n, NULL, &pm);
        for (int k = 0; k < N; k++) {
            memcpy(ref + (size_t)k * 248320, l0, 248320 * 4);
            int bst = 0;
            for (int v = 1; v < 248320; v++) if (l0[v] > l0[bst]) bst = v;
            rt[k] = bst;
            l0 = sm_engine_step(e, bst, NULL);
        }
        setenv("SALMON_SLOTS", "3", 1);
        const int sid = sm_engine_par_pick(e, ids, n, 0);
        const float *pl = sm_engine_par_prefill(e, sid, ids, n, NULL);
        int first = -1; double mx = 0;
        for (int k = 0; k < N; k++) {
            const float *r = ref + (size_t)k * 248320;
            double d = 0;
            for (int v = 0; v < 248320; v++) { const double q = fabs((double)pl[v] - r[v]); if (q > d) d = q; }
            if (d > 0 && first < 0) first = k;
            if (d > mx) mx = d;
            if (d > 0 && k < first + 3) printf("第 %d 步（位置 %d）：logits 最大差 %.3g\n", k, n + k - 1, d);
            int32_t tk = rt[k];
            pl = sm_engine_par_step(e, &sid, &tk, 1, NULL);
            if (!pl) return 1;
        }
        printf("%s；最大差 %.3g\n", first < 0 ? "全部逐位元相同" : "有差異", mx);
        sm_engine_close(e);
        return 0;
    }
    if (getenv("SALMON_TTFT")) { // 首 token 時間（並發 API：prefill + 裝置上取樣第一個 token 的牆鐘）。SALMON_TTFT=<SSD 快取目錄（空的）>：
        // 冷（整個 prompt，m = n − 256 往下對齊 64 處寫 SSD；SSD 檔只在 prompt 中途經過 m 時寫）→ 放掉所有 slot → 冷（前 m 個）
        // → RAM 快照命中（同一個 slot 接著算整個 prompt）→ 放掉所有 slot → SSD 命中（讀回前 m 個再算其餘）。每種的第一個 token 都要相同
        sm_engine_set_cache_dir(e, getenv("SALMON_TTFT"));
        const int m = (n - 256) / 64 * 64;
        if (m < 256) { fprintf(stderr, "prompt 太短\n"); return 1; }
        const sm_gen g = {.temperature = 0, .top_k = 1, .top_p = 1, .max_tokens = 1};
        const char *nm[4] = {"冷（整個 prompt）", "冷（前 m 個）", "RAM 快照命中", "SSD 命中"};
        int32_t tok[4] = {-1, -1, -1, -1};
        for (int r = 0; r < 4; r++) {
            const int np = r == 1 ? m : n;
            sm_engine_par_persist(e, &m, r == 0);
            const int sid = sm_engine_par_pick(e, ids, np, 0);
            int done = 0, cached = -1;
            unsigned long long rng = 1;
            const double w0 = sm_now();
            if (sid < 0 || !sm_engine_par_prefill_tok(e, sid, ids, np, 0, &done, &cached, &g, &rng, &tok[r])) { fprintf(stderr, "prefill 失敗\n"); return 1; }
            printf("TTFT %s：%d 個 token、從 %d 接續，%.1f ms，第一個 token %d\n", nm[r], np, cached, (sm_now() - w0) * 1e3, tok[r]);
            if (r == 0 || r == 2) sm_engine_par_trim(e, 0, 0, false); // 放掉所有 slot：下一輪只能從頭算 / 從 SSD 讀回
        }
        printf("TTFT：第一個 token %s\n", tok[0] == tok[2] && tok[0] == tok[3] ? "相同" : "不同！");
        sm_engine_close(e);
        return 0;
    }
    if (getenv("SALMON_SSD_RT")) { // SSD 快取讀回 == 從頭算：SALMON_SSD_RT=<空的目錄>（寫 SSD 快取檔），prompt = argv[1]（tests/q4_vs_strata.sh；
        // prompt ≥ 4096 個 token 時要 SALMON_NO_EVICT_PERSIST=1，不然放掉 slot 時另寫的檔比 p 長、之後都讀那個）。
        // 同 serve 走並發路徑，先載入 MTP drafter（prefill 順便餵它的 KV）。第 0 輪從頭 prefill 當基準；每輪在 p（⌊np / 2⌋ 起 64 的倍數，
        // 每輪往後 64）寫 SSD、放掉所有 slot，下一輪從 SSD 讀回最長的那個檔接著算：最後的 logits 都要與基準逐位元相同（從 64 的倍數接續的
        // prefill 是 exact）。寫檔若沒照 stream 的順序讀快照，檔裡的狀態有時是舊的（看時機），所以寫好幾個檔
        enum { RT = 6 };
        sm_engine_set_cache_dir(e, getenv("SALMON_SSD_RT"));
        if (sm_engine_par_mtp(e, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL)) printf("（沒有 MTP drafter）\n");
        float *ref = malloc(sizeof(float) * 248320);
        int bad = 0, prev = 0;
        for (int r = 0; r <= RT; r++) {
            const int p = (n / 2 + 64 * r) / 64 * 64;
            if (r < RT && (p < 256 || p > n - 2)) { fprintf(stderr, "prompt 太短（%d 個 token）\n", n); return 1; }
            sm_engine_par_persist(e, &p, r < RT);
            const int sid = sm_engine_par_pick(e, ids, n, 0);
            int cached = -1;
            const float *l = sid < 0 ? NULL : sm_engine_par_prefill(e, sid, ids, n, &cached);
            if (!l) { fprintf(stderr, "prefill 失敗\n"); return 1; }
            double mx = 0;
            if (!r) memcpy(ref, l, sizeof(float) * 248320);
            else for (int v = 0; v < 248320; v++) mx = fabs((double)l[v] - ref[v]) > mx ? fabs((double)l[v] - ref[v]) : mx;
            const bool ok = !memcmp(l, ref, sizeof(float) * 248320) && cached == prev; // 第 r 輪讀回上一輪寫的檔
            bad += !ok;
            printf("SSD 第 %d 輪：從 %d 接續%s，max|Δ| %.4g（%s）\n", r, cached, r < RT ? "，寫 SSD" : "", mx, ok ? "ok" : "FAIL");
            prev = p;
            sm_engine_par_trim(e, 0, 0, false); // 放掉所有 slot：下一輪只能從 SSD 讀回
        }
        printf("SSD 快取讀回：%s\n", bad ? "FAIL" : "PASS");
        sm_engine_close(e);
        return bad ? 1 : 0;
    }
    if (getenv("SALMON_PAR")) { // SALMON_PAR=檔案,檔案,…（各一個 prompt 的 token id）：先各自單獨 greedy（原本的路徑），再一起並發 greedy，逐 token 比較。
        // 量並發速度時每個對話要用不同的 prompt（tests/par_prompts.sh）：同一個 prompt 的幾份每步 token 都一樣，
        // MoE 每層用到的 expert 少很多，每步 GPU 時間會低估
        int32_t *pid[PM]; int pn[PM], B = 0;
        char *lst = strdup(getenv("SALMON_PAR"));
        for (char *f = strtok(lst, ","); f && B < PM; f = strtok(NULL, ",")) {
            FILE *fp = fopen(f, "rb");
            if (!fp) { fprintf(stderr, "開不了 %s\n", f); return 1; }
            pid[B] = malloc(sizeof(int32_t) * 200000); pn[B] = 0;
            long v; char c;
            while (fscanf(fp, "%ld", &v) == 1) { pid[B][pn[B]++] = (int32_t)v; if (fscanf(fp, "%c", &c) != 1) break; }
            fclose(fp);
            B++;
        }
        const int N = ngen;
        static int32_t ref[PM][4096], got[PM][4096];
        static uint64_t rh[PM][4096];
        static float rgap[PM][4096]; // SALMON_PARM：單獨跑每步的 top-2 差
        const bool skip_ref = getenv("SALMON_PAR_NOREF") != NULL;
        const bool kl = getenv("SALMON_PAR_KL") && !skip_ref; // 每列 [B][N][PKL]：單獨跑的前 PKL 個 token 與 log 機率；kgap：單獨每步的 top-2 差
        int32_t *kid = kl ? malloc(sizeof(int32_t) * B * N * PKL) : NULL;
        float *klp = kl ? malloc(sizeof(float) * B * N * PKL) : NULL, *kgap = kl ? malloc(sizeof(float) * B * N) : NULL;
        double *kv = kl ? malloc(sizeof(double) * B * N) : NULL; // 每步的 KL（判定只取到單獨跑的第一個 EOS）
        double ksum[PM] = {0}, kmax[PM] = {0};
        int kcnt[PM] = {0}, kdiff[PM];
        for (int i = 0; i < PM; i++) kdiff[i] = -1;
#define KL_AT(i, k) ((size_t)(i) * N + (k))
#define KL_ROW(i, k, r) do { if (kl && kdiff[i] < 0) { /* token 到上一步都相同才比 */ \
            const double d = kl_div(kid + KL_AT(i, k) * PKL, klp + KL_AT(i, k) * PKL, r); \
            ksum[i] += d; kmax[i] = d > kmax[i] ? d : kmax[i]; kv[KL_AT(i, k)] = d; kcnt[i]++; \
            if (got[i][k] != ref[i][k]) kdiff[i] = k; } } while (0)
// 給 tests/q4_vs_strata.sh 解析：KL 對話 i 比的步數 平均 最大 第一個不同的步（-1 = 沒有） 那步單獨的 top-2 差，
// 再加 eos E（單獨跑到第一個 EOS 為止的步數，含預測 EOS 那步；沒有 EOS = N）與這 E 步內的步數 平均 最大
#define KL_PRINT(i) do { if (kl) { \
            const int d = kdiff[i]; \
            int E = 0; \
            while (E < N && ref[i][E] != 248044 && ref[i][E] != 248046) E++; /* <|endoftext|>、<|im_end|> */ \
            E = E < N ? E + 1 : N; \
            const int cn = kcnt[i] < E ? kcnt[i] : E; \
            double cs = 0, cx = 0; \
            for (int k = 0; k < cn; k++) { cs += kv[KL_AT(i, k)]; cx = kv[KL_AT(i, k)] > cx ? kv[KL_AT(i, k)] : cx; } \
            printf("KL 對話 %d steps %d mean %.6f max %.6f diff %d gap %.4f eos %d csteps %d cmean %.6f cmax %.6f\n", i, kcnt[i], \
                   kcnt[i] ? ksum[i] / kcnt[i] : 0.0, kmax[i], d, d >= 0 ? kgap[KL_AT(i, d)] : 0.0f, E, cn, cn ? cs / cn : 0.0, cx); } } while (0)
        const char *pdump = getenv("SALMON_PAR_DUMP"); // 目錄：每個對話寫 p<i>.lg（prompt 最後一列的 logits）與 p<i>.tok（greedy 的 token 與 top-2 差），寫完就結束
        for (int i = 0; i < B && !skip_ref; i++) { // 基準：一般 decode（prefill + sm_engine_step，greedy），每步 logits 的雜湊
            double pm = 0;
            sm_engine_reset(e);
            const float *l0 = sm_engine_prefill(e, pid[i], pn[i], NULL, &pm);
            FILE *ft = NULL;
            if (pdump && l0) {
                char p[512];
                snprintf(p, sizeof p, "%s/p%02d.lg", pdump, i);
                FILE *f = fopen(p, "wb");
                if (f) { fwrite(l0, sizeof(float), 248320, f); fclose(f); }
                snprintf(p, sizeof p, "%s/p%02d.tok", pdump, i);
                ft = fopen(p, "w");
            }
            for (int k = 0; k < N && l0; k++) {
                if (ft) {
                    int b1 = 0;
                    for (int v = 1; v < 248320; v++) if (l0[v] > l0[b1]) b1 = v;
                    float s2 = -INFINITY;
                    for (int v = 0; v < 248320; v++) if (v != b1 && l0[v] > s2) s2 = l0[v];
                    fprintf(ft, "%d %.6f\n", b1, l0[b1] - s2);
                }
                rh[i][k] = par_hash(l0);
                if (kl) kl_top(l0, kid + KL_AT(i, k) * PKL, klp + KL_AT(i, k) * PKL, kgap + KL_AT(i, k));
                int bst = 0;
                for (int v = 1; v < 248320; v++) if (l0[v] > l0[bst]) bst = v;
                ref[i][k] = bst;
                if (getenv("SALMON_PARM")) {
                    float s2 = -INFINITY;
                    for (int v = 0; v < 248320; v++) if (v != bst && l0[v] > s2) s2 = l0[v];
                    rgap[i][k] = l0[bst] - s2;
                }
                if (k + 1 < N) l0 = sm_engine_step(e, bst, NULL);
            }
            if (ft) fclose(ft);
        }
        if (getenv("SALMON_PAR_HASH") && !skip_ref) // 兩個 build 的單獨跑比對：每個對話每步 logits 雜湊串起來的雜湊（逐位元相同 ⇔ 這行相同）
            for (int i = 0; i < B; i++) {
                uint64_t h = 1469598103934665603ull;
                for (int k = 0; k < N; k++) h = (h ^ rh[i][k]) * 1099511628211ull;
                printf("HASH 對話 %d steps %d %016llx\n", i, N, (unsigned long long)h);
            }
        if (pdump) { sm_engine_close(e); return 0; }
        int lgbad[PM], lgn[PM] = {0}; // lgn：SALMON_PARM + SALMON_PAR_KL 時比過雜湊的列數（token 到上一步都與單獨相同的列）
        for (int i = 0; i < PM; i++) lgbad[i] = -1;
        int sid[PM]; int32_t last[PM];
        bool *busy = calloc((size_t)sm_engine_par_slots(e), sizeof *busy);
        // SALMON_PARM：drafter 在並發 prefill 之前載入（prefill 順便餵各 slot 的 MTP KV）
        if (getenv("SALMON_PARM") && sm_engine_par_mtp(e, NULL, NULL, 0, NULL, NULL, NULL, NULL, NULL)) { fprintf(stderr, "沒有 MTP（SALMON_NO_MTP？）\n"); return 1; }
        double tp = sm_now();
        for (int i = 0; i < B; i++) {
            sid[i] = sm_engine_par_pick(e, pid[i], pn[i], busy);
            if (sid[i] < 0) { fprintf(stderr, "沒有空的 slot（SALMON_SLOTS）\n"); return 1; }
            busy[sid[i]] = true;
            const float *pl = sm_engine_par_prefill(e, sid[i], pid[i], pn[i], NULL);
            if (!pl) { fprintf(stderr, "prefill 失敗\n"); return 1; }
            int bst = 0;
            for (int v = 1; v < 248320; v++) if (pl[v] > pl[bst]) bst = v;
            got[i][0] = last[i] = bst;
            if (!skip_ref && par_hash(pl) != rh[i][0] && lgbad[i] < 0) lgbad[i] = 0;
            lgn[i] = !skip_ref;
            KL_ROW(i, 0, pl);
        }
        free(busy);
        tp = sm_now() - tp;
        if (getenv("SALMON_PARM")) { // 一起 MTP 推測解碼（sm_engine_par_mtp，greedy）：各對話生成到 N 個（超過的用 par_mtp_keep 截掉；做完的退出，B 跟著變小），
                                 // token 與單獨跑比（≤ 8 個對話應逐位元相同；更多時印第一個不同的步與那步單獨的 top-2 差）
            const sm_gen gg = {.temperature = 0, .max_tokens = N};
            unsigned long long rs[PM];
            int cnt[PM], rounds = 0, gen = 0, asum = 0, act = 0, fr = 0, fg = 0; // fr、fg、fw、fgs：B 個都還在的輪（跟一起 decode 比的速度）
            for (int i = 0; i < B; i++) { cnt[i] = 1; rs[i] = 1; }
            double gs = 0, t0 = sm_now(), fw = 0, fgs = 0, lgt = 0; // lgt：LG 雜湊的 CPU 時間（不算進 tok/s，與加 LG 之前的量法相同）
            for (;;) {
                int s2[PM], as[PM], na = 0, no[PM];
                int32_t tk[PM], out[PM][8];
                const sm_gen *g2[PM];
                unsigned long long *r2[PM];
                for (int i = 0; i < B; i++)
                    if (cnt[i] < N) { as[na] = i; s2[na] = sid[i]; tk[na] = last[i]; g2[na] = &gg; r2[na] = &rs[i]; na++; }
                if (!na) break;
                if (rounds == 3) { t0 = sm_now(); gs = 0; gen = 0; asum = 0; act = 0; lgt = 0; } // 前 3 輪含 kernel 編譯，不算
                double gm = 0;
                const double tr = sm_now();
                const int g0 = gen;
                const double lg0 = lgt;
                if (sm_engine_par_mtp(e, s2, tk, na, g2, r2, out, no, &gm)) { fprintf(stderr, "par_mtp 失敗\n"); return 1; }
                gs += gm;
                rounds++;
                act += na;
                for (int q = 0; q < na; q++) {
                    const int i = as[q];
                    if (!no[q]) { fprintf(stderr, "對話 %d：logits 有 NaN / inf\n", i); return 1; }
                    int m = no[q];
                    if (cnt[i] + m > N) {
                        m = N - cnt[i];
                        if (!sm_engine_par_mtp_keep(e, sid[i], m)) { fprintf(stderr, "par_mtp_keep 失敗\n"); return 1; }
                    }
                    memcpy(&got[i][cnt[i]], out[q], sizeof(int32_t) * (size_t)m);
                    for (int t = 0; kl && t < m; t++) { // SALMON_PAR_KL：產生第 cnt + t 個 token 的那列（驗證的列）與單獨跑那步比
                        const float *r = sm_engine_par_mtp_logits(e, q, t);
                        if (!r) { fprintf(stderr, "par_mtp_logits 失敗\n"); return 1; }
                        if (kdiff[i] < 0) { // 逐位元：驗證的列（token 到上一步都相同）的 logits 雜湊與單獨跑那步比
                            lgn[i]++;
                            const double th = sm_now();
                            if (lgbad[i] < 0 && par_hash(r) != rh[i][cnt[i] + t]) lgbad[i] = cnt[i] + t;
                            lgt += sm_now() - th;
                        }
                        KL_ROW(i, cnt[i] + t, r);
                    }
                    cnt[i] += m;
                    last[i] = out[q][m - 1];
                    gen += m;
                    asum += no[q] - 1;
                }
                if (na == B && rounds > 3) { fr++; fg += gen - g0; fw += sm_now() - tr - (lgt - lg0); fgs += gm; }
            }
            const double tt = sm_now() - t0 - lgt;
            int nsame = 0;
            for (int i = 0; i < B; i++) {
                int same = 0;
                while (same < N && got[i][same] == ref[i][same]) same++;
                nsame += same == N;
                if (skip_ref) printf("對話 %d（slot %d，prompt %d）\n", i, sid[i], pn[i]);
                else if (same == N) printf("對話 %d（slot %d，prompt %d）：%d 個 token 都與單獨跑相同 ✓\n", i, sid[i], pn[i], N);
                else printf("對話 %d（slot %d，prompt %d）：前 %d / %d 個 token 相同，第一個不同的步單獨的 top-2 差 %.4f\n", i, sid[i], pn[i], same, N, rgap[i][same]);
                KL_PRINT(i);
                // 給 tests/gguf_verify.sh 解析：LG 對話 i 比過雜湊的列數 第一個 logits 不同的步（-1 = 沒有）
                if (kl) printf("LG 對話 %d rows %d bad %d\n", i, lgn[i], lgbad[i]);
            }
            const int mr = rounds > 3 ? rounds - 3 : rounds;
            printf("並發 MTP %d 個對話：%d 輪、每個對話每輪 %.2f 個 token（接受 %.2f）；GPU 每輪 %.2f ms；%.1f tok/s（含 CPU）；token 全同 %d / %d\n", B, rounds,
                   act ? (double)gen / act : 0., act ? (double)asum / act : 0., gs / mr, gen / tt, nsame, B);
            if (fr) printf("  %d 個都在的 %d 輪：GPU 每輪 %.2f ms；%.1f tok/s（含 CPU）\n", B, fr, fgs / fr, fg / fw);
            sm_engine_close(e);
            return 0;
        }
        if (getenv("SALMON_PARV")) { // SALMON_PARV=k：一起推測解碼（每個對話最多猜 k 個；猜測 = 正確答案，每 3 輪故意弄錯一個），比每列 logits
            const int K = atoi(getenv("SALMON_PARV")) > 0 ? atoi(getenv("SALMON_PARV")) : 1;
            int cnt[PM], vbad[PM], rows = 0, rounds = 0, gen = 0, dsum = 0, asum = 0;
            for (int i = 0; i < B; i++) { cnt[i] = 1; vbad[i] = -1; }
            const bool usedf = getenv("SALMON_PARV_DF") != NULL; // 猜測用各對話自己的 DFlash2（信心 < 0.8 截斷），不用正確答案
            if (usedf && sm_engine_par_vdraft(e, sid, last, B)) { fprintf(stderr, "par_vdraft 失敗\n"); return 1; }
            double gs = 0, t0 = sm_now();
            for (;;) {
                int as[PM], na = 0;
                for (int i = 0; i < B; i++) if (cnt[i] < N) as[na++] = i;
                if (!na) break;
                const int per = 8 / na - 1 < K ? 8 / na - 1 : K; // 每個對話最多猜幾個（共 ≤ 8 列）
                if (na > 8) { fprintf(stderr, "SALMON_PARV：最多 8 個對話\n"); return 1; }
                int s2[8], n2[8], nd[8];
                int32_t tk[8], dr[8][8];
                int r = 0;
                for (int q = 0; q < na; q++) {
                    const int i = as[q];
                    nd[q] = per < N - 1 - cnt[i] ? per : N - 1 - cnt[i];
                    if (nd[q] < 0) nd[q] = 0;
                    s2[q] = sid[i];
                    n2[q] = 1 + nd[q];
                    tk[r++] = last[i];
                    if (usedf) {
                        int32_t pd[8];
                        float pp[8];
                        const int m = sm_engine_par_draft(e, sid[i], pd, pp);
                        int k2 = 0;
                        while (k2 < nd[q] && k2 < m && (k2 == 0 || pp[k2] >= 0.8f)) { dr[q][k2] = pd[k2]; k2++; }
                        nd[q] = k2;
                        n2[q] = 1 + k2;
                        dsum += k2;
                    }
                    for (int t = 0; t < nd[q]; t++) {
                        if (!usedf) {
                            dr[q][t] = skip_ref ? last[i] : ref[i][cnt[i] + t];
                            if (t == 1 && (rounds + i) % 3 == 0) dr[q][t] = (dr[q][t] + 1) % 248320; // 故意錯
                        }
                        tk[r++] = dr[q][t];
                    }
                }
                if (rounds == 3) { t0 = sm_now(); gs = 0; gen = 0; } // 前 3 輪含 kernel 編譯，不算
                double gm = 0;
                const float *bl = sm_engine_par_vstep(e, s2, n2, tk, na, &gm);
                if (!bl) { fprintf(stderr, "par_vstep 失敗\n"); return 1; }
                gs += gm;
                rounds++;
                int acc[8];
                int32_t nxa[8];
                r = 0;
                for (int q = 0; q < na; q++) {
                    const int i = as[q];
                    int am[8];
                    for (int t = 0; t <= nd[q]; t++) {
                        const float *lr = bl + (size_t)(r + t) * 248320;
                        int bst = 0;
                        for (int v = 1; v < 248320; v++) if (lr[v] > lr[bst]) bst = v;
                        am[t] = bst;
                        bool pre = got[i][cnt[i] - 1] == ref[i][cnt[i] - 1]; // 這列之前餵的都正確：logits 應與單獨跑相同
                        for (int u = 0; u < t && pre; u++) pre = dr[q][u] == ref[i][cnt[i] + u];
                        if (!skip_ref && pre) { rows++; if (par_hash(lr) != rh[i][cnt[i] + t] && vbad[i] < 0) vbad[i] = cnt[i] + t; }
                    }
                    int j = 0;
                    while (j < nd[q] && am[j] == dr[q][j]) j++;
                    for (int t = 0; t < j; t++) got[i][cnt[i] + t] = dr[q][t];
                    got[i][cnt[i] + j] = am[j];
                    last[i] = am[j];
                    cnt[i] += j + 1;
                    gen += j + 1;
                    acc[q] = j;
                    nxa[q] = am[j];
                    asum += j;
                    r += nd[q] + 1;
                }
                if (sm_engine_par_vaccept(e, acc, usedf ? nxa : NULL)) { fprintf(stderr, "par_vaccept 失敗\n"); return 1; }
            }
            const double tt = sm_now() - t0;
            for (int i = 0; i < B; i++) {
                int same = 0;
                while (same < N && got[i][same] == ref[i][same]) same++;
                printf("對話 %d（slot %d，prompt %d）：前 %d / %d 個 token 相同；%s\n", i, sid[i], pn[i], same, N,
                       vbad[i] < 0 ? "比過的列 logits 都與單獨跑逐位元相同 ✓" : "logits 不同 ✗");
                if (vbad[i] >= 0) printf("  第一個不同：位置 %d\n", vbad[i]);
            }
            if (usedf) printf("DFlash2：每個對話每輪平均猜 %.2f、接受 %.2f\n", (double)dsum / (rounds * B), (double)asum / (rounds * B));
            printf("一起推測解碼 %d 個對話、每個最多猜 %d 個：%d 輪、比了 %d 列；GPU 每輪 %.2f ms；%.1f tok/s（含 CPU argmax）\n", B, K, rounds,
                   rows, gs / (rounds - 3), gen / tt);
            sm_engine_close(e);
            return 0;
        }
        double gsum = 0, tw = sm_now();
        for (int k = 1; k < N; k++) {
            if (k == 2) { tw = sm_now(); gsum = 0; } // 第一步含 kernel 編譯，不算
            double gm = 0;
            const float *bl = sm_engine_par_step(e, sid, last, B, &gm);
            if (!bl) { fprintf(stderr, "par_step 失敗\n"); return 1; }
            gsum += gm;
            int32_t am[PM];
            par_greedy(bl, B, am);
            for (int i = 0; i < B; i++) {
                const float *r = bl + (size_t)i * 248320;
                if (!skip_ref && lgbad[i] < 0 && got[i][k - 1] == ref[i][k - 1] && par_hash(r) != rh[i][k]) lgbad[i] = k;
                got[i][k] = last[i] = am[i];
                KL_ROW(i, k, r);
            }
        }
        tw = sm_now() - tw;
        if (getenv("SALMON_PAR_KPROF")) { // 再跑一步，逐 dispatch 計時、依 kernel 名稱加總
            sm_gpu *g = sm_engine_gpu(e);
            sm_profile_enable(g, true);
            sm_engine_par_step(e, sid, last, B, NULL);
            const int nd = sm_profile_count(g);
            typedef struct { const char *name; double us; int cnt; } agg;
            static agg ag[512];
            int na = 0;
            double tot = 0;
            for (int q = 0; q < nd; q++) {
                double us;
                const char *nm = sm_profile_get(g, q, &us);
                tot += us;
                int j = 0;
                while (j < na && strcmp(ag[j].name, nm)) j++;
                if (j == na && na < 512) ag[na++] = (agg){nm, 0, 0};
                if (j < na) { ag[j].us += us; ag[j].cnt++; }
            }
            for (int x = 0; x < na; x++)
                for (int y = x + 1; y < na; y++)
                    if (ag[y].us > ag[x].us) { agg t = ag[x]; ag[x] = ag[y]; ag[y] = t; }
            printf("\n## 並發 %d 一步的 kernel（%d 個 dispatch，合計 %.2f ms）\n", B, nd, tot / 1e3);
            for (int x = 0; x < na && x < 22; x++) printf("| %s | %d | %.3f ms |\n", ag[x].name, ag[x].cnt, ag[x].us / 1e3);
            sm_profile_enable(g, false);
        }
        for (int i = 0; i < B; i++) {
            int same = 0;
            while (same < N && got[i][same] == ref[i][same]) same++;
            if (skip_ref) printf("對話 %d（slot %d，prompt %d）\n", i, sid[i], pn[i]);
            else if (lgbad[i] >= 0) printf("對話 %d（slot %d，prompt %d）：前 %d / %d 個 token 相同，logits 從第 %d 步起不同 ✗\n", i, sid[i], pn[i], same, N, lgbad[i]);
            else printf("對話 %d（slot %d，prompt %d）：%d 個 token、每步 logits 都與單獨跑逐位元相同%s\n", i, sid[i], pn[i], N, same == N ? " ✓" : "（token 卻不同？）✗");
            KL_PRINT(i);
        }
        const int ns = N - 2 > 0 ? N - 2 : 1; // 計時的步數（第一步不算）
        printf("並發 %d：prefill 共 %.0f ms；decode %d 步，每步 GPU %.2f ms、牆鐘 %.2f ms → 總共 %.1f tok/s（每個對話 %.1f）\n", B, tp * 1e3, N - 1,
               gsum / ns, tw * 1e3 / ns, B * ns / tw, ns / tw);
        sm_engine_close(e);
        return 0;
    }
    if (getenv("SALMON_VB_BENCH")) { // SALMON_VB_BENCH=次數：prefill 前 n−8 個 token，再用最後 8 個 token 量驗證 1…8 個 token 的 GPU 時間
        const int reps = atoi(getenv("SALMON_VB_BENCH")) > 0 ? atoi(getenv("SALMON_VB_BENCH")) : 10;
        double pm = 0;
        if (!sm_engine_prefill(e, ids, n - 8, NULL, &pm)) return 1;
        for (int k = 1; k <= 8; k++) // 暖機（編譯）
            if (sm_engine_vb_bench(e, ids + n - 8, k, k == 1 ? 2 : 1) < 0) {
                fprintf(stderr, "SALMON_VB_BENCH 失敗：驗證 %d 個 token 出錯或後端未支援\n", k);
                sm_engine_close(e);
                return 1;
            }
        for (double tw = sm_now(); sm_now() - tw < 1.5;) sm_engine_vb_bench(e, ids + n - 8, 8, 1); // 讓 GPU 時脈拉起來
        if (getenv("SALMON_VB_PROF")) { // SALMON_VB_PROF=k：驗證 k 個 token 一次，逐 dispatch 計時，依 kernel 名稱加總
            const int k = atoi(getenv("SALMON_VB_PROF"));
            sm_gpu *g = sm_engine_gpu(e);
            sm_profile_enable(g, true);
            if (sm_engine_vb_bench(e, ids + n - 8, k, 1) < 0) { fprintf(stderr, "SALMON_VB_PROF 失敗：驗證 %d 個 token 出錯\n", k); sm_engine_close(e); return 1; }
            const int nd = sm_profile_count(g);
            typedef struct { const char *name; double us; int cnt; } agg;
            agg a[256];
            int na = 0;
            double tot = 0;
            for (int i = 0; i < nd; i++) {
                double us;
                const char *nm = sm_profile_get(g, i, &us);
                tot += us;
                int j = 0;
                while (j < na && strcmp(a[j].name, nm)) j++;
                if (j == na && na < 256) a[na++] = (agg){nm, 0, 0};
                if (j < na) { a[j].us += us; a[j].cnt++; }
            }
            for (int i = 0; i < na; i++)
                for (int j = i + 1; j < na; j++)
                    if (a[j].us > a[i].us) { agg t = a[i]; a[i] = a[j]; a[j] = t; }
            printf("\n## 驗證 %d 個 token 的每個 kernel（%d 個 dispatch，合計 %.2f ms）\n\n| kernel | 次數 | 合計 | 每次 |\n|---|---|---|---|\n", k, nd, tot / 1e3);
            for (int i = 0; i < na; i++) printf("| %s | %d | %.3f ms | %.1f µs |\n", a[i].name, a[i].cnt, a[i].us / 1e3, a[i].us / a[i].cnt);
            sm_profile_enable(g, false);
            sm_engine_close(e);
            return 0;
        }
        double t1 = 0;
        printf("context %d；", n - 8);
        for (int k = 1; k <= 8; k++) {
            const double t = sm_engine_vb_bench(e, ids + n - 8, k, reps);
            if (t < 0) { fprintf(stderr, "\nSALMON_VB_BENCH 失敗：驗證 %d 個 token 出錯\n", k); sm_engine_close(e); return 1; }
            if (k == 1) t1 = t;
            printf(" %d:%.2f", k, t);
        }
        printf(" ms（1 = 一般 decode %.2f）\n", t1);
        sm_engine_close(e);
        return 0;
    }
    if (getenv("SALMON_MTP_CHAIN")) {
        // 量 MTP 鏈（一輪猜 K 個）：逐 token 跑主模型（greedy），每步之後用真實殘差流猜第 1 個，再用 MTP 自己的殘差流連續猜到第 K 個。
        // 下一步主模型用真實殘差流重跑 MTP，蓋掉鏈寫進 MTP cache 的位置（同 NInfer 的 history repair）
        const int K = atoi(getenv("SALMON_MTP_CHAIN")) < 1 ? 1 : atoi(getenv("SALMON_MTP_CHAIN")) > 8 ? 8 : atoi(getenv("SALMON_MTP_CHAIN"));
        const int total = n + ngen;
        int32_t *seq = malloc(sizeof(int32_t) * (size_t)(total + 16));
        int32_t (*dr)[8] = calloc((size_t)total + 16, sizeof *dr);
        double m1 = 0, mc = 0;
        int nc = 0;
        memcpy(seq, ids, sizeof(int32_t) * (size_t)n);
        for (int t = 0; t < total - 1; t++) {
            const float *l2 = sm_engine_step(e, seq[t], NULL);
            if (!l2) return 1;
            int best = 0;
            for (int v = 1; v < 248320; v++) if (l2[v] > l2[best]) best = v;
            if (t + 1 >= n) seq[t + 1] = best;
            double ms = 0;
            int32_t d = sm_engine_mtp_draft(e, seq[t + 1], t, &ms); // 猜 seq[t+2]
            m1 += ms;
            if (t + 1 >= n - 1) { // 生成區：dr[t+1] = 從 seq[t+1] 之後猜的 K 個
                dr[t + 1][0] = d;
                for (int k = 1; k < K; k++) {
                    d = sm_engine_mtp_chain(e, d, t + k, &ms);
                    mc += ms;
                    nc++;
                    dr[t + 1][k] = d;
                }
            }
        }
        // 生成遇到停止 token 就截斷（之後的內容沒有意義）
        int tot2 = total;
        for (int i = n; i < total; i++) if (seq[i] == 248046 || seq[i] == 248044) { tot2 = i + 1; break; }
        const int total_ = total;
        (void)total_;
#define total tot2
        // 核對：位置 a（已決定的 anchor）之後猜的 K 個 vs seq[a+1..a+K]
        int hist[9] = {0}, cnt = 0, hitk[8] = {0};
        for (int a = n - 1; a + K < total; a++) {
            int j = 0;
            while (j < K && dr[a][j] == seq[a + 1 + j]) j++;
            hist[j]++;
            cnt++;
            for (int k = 0; k < K; k++) hitk[k] += dr[a][k] == seq[a + 1 + k];
        }
        // 模擬實際推測解碼的輪次：從 anchor 開始，每輪前進 1 + 接受數
        int rounds = 0, adv = 0;
        for (int a = n - 1; a + K < total;) {
            int j = 0;
            while (j < K && dr[a][j] == seq[a + 1 + j]) j++;
            rounds++;
            adv += 1 + j;
            a += 1 + j;
        }
        if (getenv("SALMON_MTP_OUT")) { FILE *fo = fopen(getenv("SALMON_MTP_OUT"), "w"); for (int i = n; i < total; i++) fprintf(fo, "%d%s", seq[i], i + 1 < total ? "," : "\n"); fclose(fo); }
        printf("MTP 鏈 K=%d：%d 個 anchor；連續猜中數分布", K, cnt);
        for (int j = 0; j <= K; j++) printf(" %d:%d", j, hist[j]);
        printf("\n各步猜中率（不管前面）：");
        for (int k = 0; k < K; k++) printf(" 第%d個 %.1f%%", k + 1, 100.0 * hitk[k] / (cnt ? cnt : 1));
        printf("\n模擬推測：%d 輪前進 %d 個 token，每輪 %.2f 個；MTP 第 1 步平均 %.2f ms、鏈每步 %.2f ms\n", rounds, adv,
               (double)adv / (rounds ? rounds : 1), m1 / (total - 1), nc ? mc / nc : 0);
#undef total
        sm_engine_close(e);
        return 0;
    }
    if (getenv("SALMON_MTP_TEST")) {
        // 量 MTP 的猜中率：逐 token 跑主模型，每步之後讓 MTP 猜「再下一個」token，下一步對答案
        int hit = 0, tot = 0;
        double mt = 0;
        int32_t draft = -1;
        const float *l2 = NULL;
        int32_t cur = ids[0];
        int total = n + ngen;
        printf("生成：");
        for (int t = 0; t < total - 1; t++) {
            l2 = sm_engine_step(e, cur, NULL);
            int best = 0;
            for (int v = 1; v < 248320; v++) if (l2[v] > l2[best]) best = v;
            const int32_t next = t + 1 < n ? ids[t + 1] : best; // prompt 內用真實 token，之後用 greedy
            if (t + 1 >= n) {
                if (draft >= 0) { tot++; hit += draft == best; }
                printf("%d%s", best, (draft == best) ? "✓," : ",");
            }
            double ms = 0;
            draft = getenv("SALMON_MTP_OFF") ? -1 : sm_engine_mtp_draft(e, next, t, &ms);
            mt += ms;
            cur = next;
        }
        printf("\nMTP 猜中率：%d / %d = %.1f%%；每次猜的 GPU 時間平均 %.2f ms\n", hit, tot, 100.0 * hit / (tot ? tot : 1), mt / (total - 1));
        sm_engine_close(e);
        return 0;
    }
    if (getenv("SALMON_DF_TEST")) { // SALMON_DF_TEST=taps 檔（SALMON_TAPS 寫的）；位置 0..n−1 是 prompt（n 由 ids 長度決定）
        FILE *f = fopen(getenv("SALMON_DF_TEST"), "rb");
        if (!f) return 1;
        fseek(f, 0, SEEK_END);
        const long sz = ftell(f);
        fseek(f, 0, SEEK_SET);
        const int rec = 8 + 4 * 5 * 2560, m = (int)(sz / rec);
        float *feats = malloc((size_t)m * 5 * 2560 * 4);
        int32_t *tk = malloc((size_t)m * 4);
        for (int i = 0; i < m; i++) {
            int32_t hd[2];
            if (fread(hd, 4, 2, f) != 2 || fread(feats + (size_t)i * 5 * 2560, 4, 5 * 2560, f) != 5 * 2560) break;
            tk[i] = hd[1];
        }
        fclose(f);
        return sm_engine_df_test(e, feats, tk, m, n);
    }
    if (getenv("SALMON_TAPS")) { // DFlash2 用的特徵：逐 token（prompt + greedy 生成 ngen 個），每個位置寫 [pos, token, 5 × 2560 float]
        static const int tl[5] = {5, 15, 25, 35, 45};
        FILE *f = fopen(getenv("SALMON_TAPS"), "wb");
        static float all[48 * 10240];
        float row[5 * 2560];
        int32_t tok = ids[0];
        for (int i = 0; i < n + ngen; i++) {
            if (i < n) tok = ids[i];
            const float *L = sm_engine_step(e, tok, all);
            if (!L) break;
            for (int k = 0; k < 5; k++)
                for (int d = 0; d < 2560; d++) {
                    const float *h = all + (size_t)tl[k] * 10240;
                    row[k * 2560 + d] = (h[d] + h[2560 + d] + h[5120 + d] + h[7680 + d]) / 4;
                }
            const int32_t hd[2] = {i, tok};
            fwrite(hd, 4, 2, f);
            fwrite(row, 4, 5 * 2560, f);
            if (i + 1 >= n) { // 下一個 token：greedy
                int best = 0;
                for (int v = 1; v < 248320; v++) if (L[v] > L[best]) best = v;
                tok = best;
            }
        }
        fclose(f);
        printf("taps：%d 個位置\n", n + ngen);
        return 0;
    }
    if (getenv("SALMON_TRACE")) { // SALMON_TRACE=k、SALMON_TRACE_MODE=dec|vb、SALMON_TRACE_OUT=檔案：前 n−k 個 token 逐個 decode，最後 k 個用 decode 或一次驗證，寫出逐層 trace
        const int k = atoi(getenv("SALMON_TRACE"));
        const bool vb = getenv("SALMON_TRACE_MODE") && !strcmp(getenv("SALMON_TRACE_MODE"), "vb");
        for (int i = 0; i < n - k; i++) if (!sm_engine_step(e, ids[i], NULL)) return 1;
        // 輸出：每一步一份 trace（sm_engine_trace_bytes 位元組；CUDA 是 eng_core.h 的 eng_trace），依序 k 份
        if (vb) { fprintf(stderr, "trace 失敗：SALMON_TRACE_MODE=vb 不支援\n"); return 1; }
        FILE *f = fopen(getenv("SALMON_TRACE_OUT"), "wb");
        if (!f) { fprintf(stderr, "開不了 SALMON_TRACE_OUT\n"); return 1; }
        for (int i = 0; i < k; i++) {
            if (!sm_engine_step(e, ids[n - k + i], layers)) return 1; // dump_layers 不是 NULL：這一步記 trace 並拷回 host
            const void *tr = sm_engine_trace_buf(e, i);
            if (!tr || fwrite(tr, 1, sm_engine_trace_bytes(), f) != sm_engine_trace_bytes()) { fprintf(stderr, "trace 失敗\n"); return 1; }
        }
        fclose(f);
        return 0;
    }
    if (getenv("SALMON_PPL")) { // 困惑度：逐 token（decode 路徑），第 i 個位置的 logits 對第 i+1 個 token 的 −log p
        // SALMON_PPL_PF=N：前 N 個 token 走批次 prefill（量 prefill 路徑對後續輸出的影響），從位置 N−1 起計分與 dump
        const int npf = getenv("SALMON_PPL_PF") ? atoi(getenv("SALMON_PPL_PF")) : 0;
        if (npf >= n) { fprintf(stderr, "SALMON_PPL_PF 必須小於 token 數\n"); return 1; }
        double nll = 0;
        int cnt = 0;
        for (int i = npf > 0 ? npf - 1 : 0; i + 1 < n; i++) {
            double pms;
            const float *L = npf > 0 && i == npf - 1 ? sm_engine_prefill(e, ids, npf, NULL, &pms) : sm_engine_step(e, ids[i], NULL);
            if (!L) break;
            static FILE *pd = NULL; // SALMON_PPL_DUMP=檔案：每個位置的 logits（float32 × 248320）依序寫出，給 tools/vs_strata_logits.py 對照
            if (!pd && getenv("SALMON_PPL_DUMP")) pd = fopen(getenv("SALMON_PPL_DUMP"), "wb");
            // SALMON_PPL_DUMP_FROM=k：只寫位置 ≥ k 的列（長 prompt 只比生成區時不必寫 GB 級的檔）
            if (pd && i >= (getenv("SALMON_PPL_DUMP_FROM") ? atoi(getenv("SALMON_PPL_DUMP_FROM")) : 0)) fwrite(L, 4, 248320, pd);
            float mx = L[0];
            for (int v = 1; v < 248320; v++) if (L[v] > mx) mx = L[v];
            double z = 0;
            for (int v = 0; v < 248320; v++) z += exp((double)L[v] - mx);
            if (i >= (npf > 0 ? npf - 1 : 32)) { nll += log(z) + mx - L[ids[i + 1]]; cnt++; }
        }
        printf("困惑度：%d 個 token，平均 NLL %.4f，PPL %.3f\n", cnt, nll / cnt, exp(nll / cnt));
        return 0;
    }
    if (getenv("SALMON_PREFILL")) {
        // 批次 prefill；dump 時存成與逐 token 相同的檔案格式
        float *all = dump ? malloc((size_t)40 * n * 8192 * 4) : NULL;
        double pms = 0, tw0 = sm_now();
        lg = sm_engine_prefill(e, ids, n, all, &pms);
        double tw = sm_now() - tw0;
        for (int r = 1; r < (getenv("SALMON_PF_REP") ? atoi(getenv("SALMON_PF_REP")) : 1); r++) { // 重複量測（第一次含暖機）
            printf("prefill：%d 個 token，GPU %.1f ms，牆鐘 %.1f ms\n", n, pms, tw * 1e3);
            sm_engine_reset(e);
            tw0 = sm_now();
            lg = sm_engine_prefill(e, ids, n, NULL, &pms);
            tw = sm_now() - tw0;
        }
        if (!lg) { fprintf(stderr, "prefill 失敗\n"); return 1; }
        if (getenv("SALMON_LOGITS")) { // 最後位置的 logits 寫到檔案（精度比較用）
            FILE *f = fopen(getenv("SALMON_LOGITS"), "wb");
            fwrite(lg, sizeof(float), 248320, f);
            fclose(f);
        }
        printf("prefill：%d 個 token，GPU %.1f ms（%.0f tok/s），牆鐘 %.1f ms\n", n, pms, n / pms * 1e3, tw * 1e3);
        if (dump)
            for (int t = 0; t < n; t++) {
                for (int l = 0; l < 40; l++) memcpy(layers + (size_t)l * 8192, all + ((size_t)l * n + t) * 8192, 8192 * 4);
                char p[512];
                snprintf(p, sizeof p, "%s/layers_t%d.bin", dump, t);
                FILE *f = fopen(p, "wb");
                fwrite(layers, sizeof layers, 1, f);
                fclose(f);
            }
        free(all);
        n = 0; // 跳過逐 token 迴圈
    }
    // prompt 走 prefill（同 serve、Strata --ids）；逐 token 每步 host 同步並拷回 logits（~18 ms），16K 要 ~5 分鐘。
    // 只有 dump（每個位置的每層殘差流）才逐 token
    if (!dump && n > 0) {
        double pms = 0;
        if (!(lg = sm_engine_prefill(e, ids, n, NULL, &pms))) { fprintf(stderr, "prefill 失敗\n"); return 1; }
        n = 0;
    }
    for (int t = 0; t < n; t++) {
        lg = sm_engine_step(e, ids[t], dump ? layers : NULL);
        if (!lg) { fprintf(stderr, "step 失敗\n"); return 1; }
        if (dump) {
            char p[512];
            snprintf(p, sizeof p, "%s/layers_t%d.bin", dump, t);
            FILE *f = fopen(p, "wb");
            fwrite(layers, sizeof layers, 1, f);
            fclose(f);
        }
    }
    if (dump) {
        char p[512];
        snprintf(p, sizeof p, "%s/logits_last.bin", dump);
        FILE *f = fopen(p, "wb");
        fwrite(lg, sizeof(float), 248320, f);
        fclose(f);
    }
    if (getenv("SALMON_HCTEST")) {
        const int rc = sm_engine_hctest(e, getenv("SALMON_HCTEST"));
        sm_engine_close(e);
        return rc ? 1 : 0;
    }
    if (getenv("SALMON_KBENCH")) {
        const int rc = sm_engine_kbench(e, 48);
        sm_engine_close(e);
        return rc ? 1 : 0;
    }
    if (getenv("SALMON_PROFILE")) {
        // 多跑幾步，取最後一步的每個 dispatch 時間，依 kernel 名稱加總
        sm_gpu *g = sm_engine_gpu(e);
        sm_profile_enable(g, true);
        lg = sm_engine_step(e, 11751, NULL);
        int n = sm_profile_count(g);
        typedef struct { const char *name; double us; int cnt; } agg;
        agg a[256];
        int na = 0;
        double tot = 0;
        for (int i = 0; i < n; i++) {
            double us;
            const char *nm = sm_profile_get(g, i, &us);
            tot += us;
            int j = 0;
            while (j < na && strcmp(a[j].name, nm)) j++;
            if (j == na) a[na++] = (agg){nm, 0, 0};
            a[j].us += us;
            a[j].cnt++;
        }
        for (int i = 0; i < na; i++)
            for (int j = i + 1; j < na; j++)
                if (a[j].us > a[i].us) { agg t = a[i]; a[i] = a[j]; a[j] = t; }
        printf("\n## 每個 kernel 的 GPU 時間（一個 token，%d 個 dispatch，合計 %.2f ms）\n\n| kernel | 次數 | 合計 | 每次 | 佔比 |\n|---|---|---|---|---|\n", n, tot / 1e3);
        for (int i = 0; i < na; i++)
            printf("| %s | %d | %.3f ms | %.1f µs | %.1f%% |\n", a[i].name, a[i].cnt, a[i].us / 1e3, a[i].us / a[i].cnt, a[i].us / tot * 100);
        sm_profile_enable(g, false);
        sm_engine_close(e);
        return 0;
    }
    if (!getenv("SALMON_NO_PIPE")) {
        int32_t out[4096];
        double gms = 0, tw0 = sm_now();
        int got = sm_engine_generate(e, ngen, out, &gms);
        double tw = sm_now() - tw0;
        printf("生成：");
        for (int i = 0; i < got; i++) printf("%d%s", out[i], i + 1 < got ? "," : "\n");
        printf("decode（流水線）：每個 token GPU 時間平均 %.2f ms（%.1f tok/s）；牆鐘時間 %.2f ms（%.1f tok/s）\n", gms / got,
               1000.0 * got / gms, tw / got * 1e3, got / tw);
        sm_engine_close(e);
        return 0;
    }
    printf("生成：");
    double tg = 0, tw0 = sm_now();
    for (int i = 0; i < ngen; i++) {
        int best = 0;
        for (int v = 1; v < 248320; v++)
            if (lg[v] > lg[best]) best = v;
        printf("%d%s", best, i + 1 < ngen ? "," : "\n");
        fflush(stdout);
        lg = sm_engine_step(e, best, NULL);
        tg += sm_engine_last_gpu_ms(e);
    }
    double tw = sm_now() - tw0;
    printf("decode：每個 token GPU 時間平均 %.2f ms（%.1f tok/s）；牆鐘時間 %.2f ms（%.1f tok/s）\n", tg / ngen, 1000.0 * ngen / tg,
           tw / ngen * 1e3, ngen / tw);
    sm_engine_close(e);
    return 0;
}
