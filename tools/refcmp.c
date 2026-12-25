// refcmp：CUDA engine 與 v1.8.0 的黃金參考（tests/ref/README.md，檔案在 refs/）比對。
// 用法：build/refcmp [--refs refs] [--prompts tests/ref/prompts] [模式 …]
//   trace    prompt 1 的逐層 trace（位置 0、27、28）：每層殘差流、子層輸出、router 的最大誤差
//   logits   三個 prompt 的 dec logits（prompt 逐 token 餵、之後餵參考的 8 個 greedy token）：top-1、KL、max |Δ|
//   ppl      q300 decode-only PPL（位置 32 … 298 計分），對 1.3207
//   prefill  kpf prefill：對參考（top-1、KL）、分段 == 一次（逐位元）、q300 的 prefill PPL
//   batch    並發 decode（3 個 slot 一起）與各自單獨跑的 logits 逐位元比較
//   verify   推測解碼的驗證（nb = 2…8、接受 j = 0…nb − 1）：驗證的 logits 對逐 token decode（top-1 相同、KL < 0.01）；接受判定正確；
//            接受之後的遞迴狀態與逐 token 跑 j + 1 個比（重放寫回後直接比，與下一輪驗證開頭重放後比；只列逐位元相同數與 max |Δ|），
//            之後的 logits 也對 decode（top-1、KL）。驗證是 nb 列一起算，與 decode 只差捨入
//            p1_zh 與 3000 個 token（> 2048，稀疏 QSA）兩種 context
//   long     長 context（refs/long 的 8K–47K，code / en / zh）：L − 64 個 token 一次 prefill、之後 decode 63 個，64 列 logits 對
//            v1.8.0 的 def 參考：top-1、KL、PPL（要 SALMON_CTX ≥ 48192）。long=code_8192,en_32768 只跑指定的
//   spec     DFlash2 推測解碼：refs/spec 的 p1_zh、p2_en、p3_code、long_code greedy 生成 SPEC_N（512）個 token，推測 == 不推測（逐 token）；
//            另印與 v1.8.0 輸出（<p>.auto.dump 的 S 行）第一個不同的位置、每輪平均 token 數、tok/s（SPEC_REP 次）。
//            spec=p2_en,p3_code 只跑指定的；long_code 要 SALMON_CTX ≥ 33000
//   pfdet=N  4096 個 token prefill + decode 32 步跑 N 次，logits 逐位元與多數結果相同（決定性）
//            加 pfdet_steps=K 改 decode 步數；K=0 只做 prefill，比最後一個位置的 logits
// 沒給模式 = 全部。需要 SALMON_GGUF（或 --gguf DIR）= 模型目錄（Ultra 或 GGUF 都可以；GGUF 模型這個階段只有單路 decode，
// prefill / batch / verify 等模式會明確失敗）。結束碼：有任何一項超出門檻 = 1
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "engine.h"
#include "eng_core.h"

static const char *REFS = "refs", *PROM = "tests/ref/prompts";
static int FAILS = 0;
enum { V = SM_VOCAB };

static void *rdfile(const char *path, size_t *n) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "開不了 %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    void *p = malloc((size_t)len + 1);
    if (fread(p, 1, (size_t)len, f) != (size_t)len) { fprintf(stderr, "讀 %s 失敗\n", path); exit(1); }
    ((char *)p)[len] = 0;
    fclose(f);
    if (n) *n = (size_t)len;
    return p;
}
static void *rdref(size_t *n, const char *fmt, ...) {
    char p[1024], q[1200];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(p, sizeof p, fmt, ap);
    va_end(ap);
    snprintf(q, sizeof q, "%s/%s", REFS, p);
    return rdfile(q, n);
}
static int rdids(const char *path, int32_t *out, int max) {
    char *t = rdfile(path, NULL), *s = t;
    int n = 0;
    while (*s && n < max) {
        char *e0 = s;
        long v = strtol(s, &s, 10);
        if (s == e0) { s++; continue; }
        out[n++] = (int32_t)v;
    }
    free(t);
    return n;
}

static double maxabs(const float *a, const float *b, size_t n, double *ref_max) {
    double m = 0, r = 0;
    for (size_t i = 0; i < n; i++) {
        const double d = fabs((double)a[i] - b[i]);
        if (!(d <= m)) m = d; // NaN 也算
        if (fabs(b[i]) > r) r = fabs(b[i]);
    }
    if (ref_max) *ref_max = r;
    return m;
}
static int argmax(const float *l) {
    int b = 0;
    for (int i = 1; i < V; i++) if (l[i] > l[b]) b = i;
    return b;
}
// KL(ref ‖ got)（自然對數）
static double kl(const float *ref, const float *got) {
    double mr = -INFINITY, mg = -INFINITY;
    for (int i = 0; i < V; i++) { if (ref[i] > mr) mr = ref[i]; if (got[i] > mg) mg = got[i]; }
    double zr = 0, zg = 0;
    for (int i = 0; i < V; i++) { zr += exp(ref[i] - mr); zg += exp(got[i] - mg); }
    const double lr = mr + log(zr), lgz = mg + log(zg);
    double k = 0;
    for (int i = 0; i < V; i++) {
        const double pr = exp(ref[i] - lr);
        if (pr > 0) k += pr * ((ref[i] - lr) - (got[i] - lgz));
    }
    return k;
}
static double nll(const float *lg, int tok) {
    double m = -INFINITY;
    for (int i = 0; i < V; i++) if (lg[i] > m) m = lg[i];
    double z = 0;
    for (int i = 0; i < V; i++) z += exp(lg[i] - m);
    return m + log(z) - lg[tok];
}

static const char *PN[3] = {"p1_zh", "p2_en", "p3_code"};
static int load_prompt(int p, int32_t *ids, int32_t *gen) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.ids", PROM, PN[p]);
    const int n = rdids(path, ids, 4096);
    snprintf(path, sizeof path, "%s/%s/dec/gen.ids", REFS, PN[p]);
    if (rdids(path, gen, 8) != 8) { fprintf(stderr, "%s：gen.ids 不是 8 個\n", PN[p]); exit(1); }
    return n;
}

// ---------------------------------------------------------------- trace
static void cmp_rows(const char *name, const float *got, const float *ref, int rows, size_t w, double tol_rel) {
    double worst = 0, wref = 0;
    int wl = -1;
    printf("  %-14s", name);
    for (int l = 0; l < rows; l++) {
        double rm;
        const double d = maxabs(got + (size_t)l * w, ref + (size_t)l * w, w, &rm);
        if (rows > 1 && (l % 12 == 0)) printf(" L%-2d %.2e", l, d);
        if (!(d / (rm > 0 ? rm : 1) <= worst / (wref > 0 ? wref : 1))) { worst = d; wref = rm; wl = l; }
    }
    const double rel = worst / (wref > 0 ? wref : 1);
    printf("  | 最差 L%d max|Δ| %.3e（|ref| %.3g，相對 %.2e）%s\n", wl, worst, wref, rel, rel <= tol_rel ? "" : "  ← 超出");
    if (!(rel <= tol_rel)) FAILS++;
}
static void mode_trace(sm_engine *e) {
    int32_t ids[4096], gen[8];
    const int n = load_prompt(0, ids, gen);
    const int want[3] = {0, 27, 28};
    printf("## trace（p1_zh，逐 token decode）\n");
    sm_engine_reset(e);
    int wi = 0;
    for (int p = 0; p <= 28 && wi < 3; p++) {
        const int32_t t = p < n ? ids[p] : gen[p - n];
        float *dump = malloc(sizeof(float) * SM_LAYERS * E_HCD);
        if (!sm_engine_step(e, t, p == want[wi] ? dump : NULL)) { printf("step 失敗\n"); FAILS++; return; }
        free(dump);
        if (p != want[wi]) continue;
        wi++;
        const eng_trace *T = sm_engine_trace_buf(e, 0);
        printf("### pos %d\n", p);
        float *r;
        r = rdref(NULL, "p1_zh/trace/pos%d/resid_in.bin", p); cmp_rows("resid_in", &T->resid_in[0][0], r, SM_LAYERS, E_HCD, 2e-2); free(r);
        r = rdref(NULL, "p1_zh/trace/pos%d/mixer_out.bin", p); cmp_rows("mixer_out", &T->mixer_out[0][0], r, SM_LAYERS, E_D, 2e-2); free(r);
        r = rdref(NULL, "p1_zh/trace/pos%d/resid_mid.bin", p); cmp_rows("resid_mid", &T->resid_mid[0][0], r, SM_LAYERS, E_HCD, 2e-2); free(r);
        r = rdref(NULL, "p1_zh/trace/pos%d/router_logits.bin", p); cmp_rows("router_logits", &T->router_logits[0][0], r, SM_LAYERS, E_E + 1, 2e-2); free(r);
        r = rdref(NULL, "p1_zh/trace/pos%d/moe_out.bin", p); cmp_rows("moe_out", &T->moe_out[0][0], r, SM_LAYERS, E_D, 2e-2); free(r);
        r = rdref(NULL, "p1_zh/trace/pos%d/resid_out.bin", p); cmp_rows("resid_out", &T->resid_out[0][0], r, SM_LAYERS, E_HCD, 2e-2); free(r);
        r = rdref(NULL, "p1_zh/trace/pos%d/ple_h_in.bin", p); cmp_rows("ple_h_in", T->ple_h_in, r, 1, E_HCD, 2e-2); free(r);
        r = rdref(NULL, "p1_zh/trace/pos%d/ple_h_out.bin", p); cmp_rows("ple_h_out", T->ple_h_out, r, 1, E_HCD, 2e-2); free(r);
        r = rdref(NULL, "p1_zh/trace/pos%d/final_x.bin", p); cmp_rows("final_x", T->final_x, r, 1, E_D, 2e-2); free(r);
        { // router：top-10 的集合與名次、權重、shared gate
            int32_t *ri = rdref(NULL, "p1_zh/trace/pos%d/router_ids.bin", p);
            float *rw = rdref(NULL, "p1_zh/trace/pos%d/router_weights.bin", p), *sg = rdref(NULL, "p1_zh/trace/pos%d/shared_gate.bin", p);
            int same_rank = 0, same_set = 0;
            double dw = 0, dg = 0;
            for (int l = 0; l < SM_LAYERS; l++) {
                same_rank += !memcmp(T->router_ids[l], ri + l * E_TOPK, E_TOPK * 4);
                int hit = 0;
                for (int a = 0; a < E_TOPK; a++) for (int b = 0; b < E_TOPK; b++) hit += T->router_ids[l][a] == ri[l * E_TOPK + b];
                same_set += hit == E_TOPK;
                for (int k = 0; k < E_TOPK; k++) if (fabs(T->router_wts[l][k] - rw[l * E_TOPK + k]) > dw) dw = fabs(T->router_wts[l][k] - rw[l * E_TOPK + k]);
                if (fabs(T->router_wts[l][E_TOPK] - sg[l]) > dg) dg = fabs(T->router_wts[l][E_TOPK] - sg[l]);
            }
            printf("  router ids：名次相同 %d / 40 層、集合相同 %d / 40 層；權重 max|Δ| %.2e；shared gate max|Δ| %.2e\n", same_rank, same_set, dw, dg);
            if (same_set < 46) FAILS++;
            free(ri); free(rw); free(sg);
        }
    }
}

// ---------------------------------------------------------------- logits（三個 prompt × 8 步）
static void mode_logits(sm_engine *e) {
    printf("## dec logits（prompt 逐 token，之後餵參考的 greedy token）\n| prompt | 步 | top-1 | KL(ref‖ours) | max |Δ| |\n|---|---|---|---|---|\n");
    double kmax = 0;
    int top_ok = 0, top_n = 0;
    for (int p = 0; p < 3; p++) {
        int32_t ids[4096], gen[8];
        const int n = load_prompt(p, ids, gen);
        float *ref = rdref(NULL, "%s/dec/logits.bin", PN[p]);
        sm_engine_reset(e);
        const float *lg = NULL;
        for (int i = 0; i < n; i++) if (!(lg = sm_engine_step(e, ids[i], NULL))) { printf("step 失敗\n"); FAILS++; return; }
        for (int k = 0; k < 8; k++) {
            const float *r = ref + (size_t)k * V;
            const int a = argmax(lg), b = argmax(r);
            const double K = kl(r, lg), d = maxabs(lg, r, V, NULL);
            top_ok += a == b;
            top_n++;
            if (K > kmax || isnan(K)) kmax = K;
            printf("| %s | %d | %s（%d / %d） | %.2e | %.3f |\n", PN[p], k, a == b ? "=" : "≠", a, b, K, d);
            if (k < 7 && !(lg = sm_engine_step(e, gen[k], NULL))) { printf("step 失敗\n"); FAILS++; return; }
        }
        free(ref);
    }
    printf("\ntop-1 相同 %d / %d；KL 最大 %.3e（門檻 0.01）\n", top_ok, top_n, kmax);
    if (top_ok != top_n || !(kmax < 0.01)) FAILS++;
}

// ---------------------------------------------------------------- ppl
// q300 decode-only 的 mean NLL（位置 32 … 298 計分；失敗 = NaN）
static double dec_nll(sm_engine *e, int *cnt_out) {
    int32_t ids[4096];
    char path[1024];
    snprintf(path, sizeof path, "%s/q300.ids", PROM);
    const int n = rdids(path, ids, 4096);
    sm_engine_reset(e);
    double s = 0;
    int cnt = 0;
    for (int i = 0; i + 1 < n; i++) {
        const float *lg = sm_engine_step(e, ids[i], NULL);
        if (!lg) { printf("step 失敗\n"); return NAN; }
        if (i >= 32) { s += nll(lg, ids[i + 1]); cnt++; }
    }
    *cnt_out = cnt;
    return s / cnt;
}
static void mode_ppl(sm_engine *e) {
    int cnt = 0;
    const double t0 = sm_now(), m = dec_nll(e, &cnt);
    if (isnan(m)) { FAILS++; return; }
    const double s = m * cnt, ppl = exp(m), ref = 1.3207488470980695;
    printf("## q300 decode-only PPL\n%d 個 token 計分：mean NLL %.5f，PPL %.4f（參考 %.4f，差 %+.2f%%，門檻 0.5%%）；%.1f 秒\n", cnt, s / cnt, ppl, ref,
           (ppl / ref - 1) * 100, sm_now() - t0);
    if (!(fabs(ppl / ref - 1) < 0.005)) FAILS++;
}

// ---------------------------------------------------------------- prefill（kpf；SALMON_PF_FMT 選格式）
//   refs：prompt 一次 prefill，之後 decode 參考的 greedy token，logits 對 dec 參考（top-1、KL < 0.01）
//   分段：同一段 token 一次 prefill 與在 64 的倍數處分段 prefill，最後的 logits 與之後 decode 4 步逐位元相同
//   ppl ：q300 每個計分位置 i 各從頭一次 prefill ids[0 … i]，對 salmon-engine 的 decode 版 PPL（門檻 0.5%；另列 v1.8.0 參考 1.3207）
static int pf_run(sm_engine *e, const int32_t *ids, const int *cut, int ncut, float *out, int ndec) {
    sm_engine_reset(e);
    const float *lg = NULL;
    for (int i = 0; i + 1 < ncut; i++)
        if (!(lg = sm_engine_prefill(e, ids + cut[i], cut[i + 1] - cut[i], NULL, NULL))) return -1;
    memcpy(out, lg, (size_t)V * 4);
    for (int k = 0; k < ndec; k++) {
        if (!(lg = sm_engine_step(e, argmax(out + (size_t)k * V), NULL))) return -1;
        memcpy(out + (size_t)(k + 1) * V, lg, (size_t)V * 4);
    }
    return 0;
}
static void mode_prefill(sm_engine *e) {
    printf("## prefill（kpf）對參考：prompt 一次 prefill，之後 decode\n| prompt | 步 | top-1 | KL(ref‖ours) | max |Δ| |\n|---|---|---|---|---|\n");
    double kmax = 0;
    int top_ok = 0, top_n = 0;
    for (int p = 0; p < 3; p++) {
        int32_t ids[4096], gen[8];
        const int n = load_prompt(p, ids, gen);
        float *ref = rdref(NULL, "%s/dec/logits.bin", PN[p]);
        sm_engine_reset(e);
        const float *lg = sm_engine_prefill(e, ids, n, NULL, NULL);
        if (!lg) { printf("prefill 失敗\n"); FAILS++; return; }
        for (int k = 0; k < 8; k++) {
            const float *r = ref + (size_t)k * V;
            const int a = argmax(lg), b = argmax(r);
            const double K = kl(r, lg), d = maxabs(lg, r, V, NULL);
            top_ok += a == b;
            top_n++;
            if (K > kmax || isnan(K)) kmax = K;
            printf("| %s | %d | %s（%d / %d） | %.2e | %.3f |\n", PN[p], k, a == b ? "=" : "≠", a, b, K, d);
            if (k < 7 && !(lg = sm_engine_step(e, gen[k], NULL))) { printf("step 失敗\n"); FAILS++; return; }
        }
        free(ref);
    }
    printf("\ntop-1 相同 %d / %d；KL 最大 %.3e（門檻 0.01）\n", top_ok, top_n, kmax);
    if (top_ok != top_n || !(kmax < 0.01)) FAILS++;

    int32_t q[4096];
    char path[1024];
    snprintf(path, sizeof path, "%s/q300.ids", PROM);
    const int nq = rdids(path, q, 4096);
    int32_t *L = malloc(sizeof(int32_t) * 4096);
    for (int i = 0; i < 4096; i++) L[i] = q[i % nq];
    static const struct { int n, ncut, cut[8]; } cs[] = {
        {300, 4, {0, 64, 256, 300}},
        {4096, 5, {0, 1024, 2112, 4032, 4096}},
        {4096, 2, {0, 4096}}, // 同一個輸入跑兩次（決定性）
        {4094, 4, {0, 3904, 4032, 4094}}, // serve 的 4094 個 token：檢查點 np − 128、⌊np / 64⌋·64 切出來的段
    };
    printf("## 分段 prefill 與一次 prefill（最後的 logits + 之後 decode 4 步，逐位元）\n");
    float *a = malloc((size_t)5 * V * 4), *b = malloc((size_t)5 * V * 4);
    for (size_t c = 0; c < sizeof cs / sizeof cs[0]; c++) {
        const int one[2] = {0, cs[c].n};
        if (pf_run(e, L, one, 2, a, 4) || pf_run(e, L, cs[c].cut, cs[c].ncut, b, 4)) { printf("prefill 失敗\n"); FAILS++; break; }
        int same = 0;
        double d = 0;
        for (int k = 0; k < 5; k++) {
            same += !memcmp(a + (size_t)k * V, b + (size_t)k * V, (size_t)V * 4);
            const double dd = maxabs(a + (size_t)k * V, b + (size_t)k * V, V, NULL);
            if (dd > d) d = dd;
            if (getenv("REFCMP_V")) printf("    列 %d：max |Δ| %.3e\n", k, dd);
        }
        printf("  %d 個 token，段界%s", cs[c].n, cs[c].ncut == 2 ? "（無，跑兩次）" : "");
        for (int i = 1; i + 1 < cs[c].ncut; i++) printf(" %d", cs[c].cut[i]);
        printf("：5 列 logits 中 %d 列逐位元相同，max |Δ| %.3e\n", same, d);
        if (same != 5) FAILS++;
    }
    free(a); free(b); free(L);

    double s = 0;
    int cnt = 0;
    const double t0 = sm_now();
    for (int i = 32; i + 1 < nq; i++) {
        sm_engine_reset(e);
        const float *lg = sm_engine_prefill(e, q, i + 1, NULL, NULL);
        if (!lg) { printf("prefill 失敗\n"); FAILS++; return; }
        const double v = nll(lg, q[i + 1]);
        if (getenv("REFCMP_V")) printf("    pos %d nll %.5f\n", i, v);
        s += v;
        cnt++;
    }
    int dn = 0;
    const double ppl = exp(s / cnt), ref = 1.3207488470980695, dec = exp(dec_nll(e, &dn));
    printf("## q300 PPL（每個位置各一次 prefill）\n%d 個 token 計分：mean NLL %.5f，PPL %.4f；salmon-engine decode 版 %.4f（差 %+.2f%%，門檻 0.5%%）；"
           "v1.8.0 參考 %.4f（差 %+.2f%%）；%.1f 秒\n", cnt, s / cnt, ppl, dec, (ppl / dec - 1) * 100, ref, (ppl / ref - 1) * 100, sm_now() - t0);
    if (!(fabs(ppl / dec - 1) < 0.005)) FAILS++;
}

// ---------------------------------------------------------------- 同一個輸入跑兩次（決定性）
static void mode_repeat(sm_engine *e) {
    int32_t ids[4096], gen[8];
    const int n = load_prompt(0, ids, gen);
    float *a = malloc((size_t)n * V * 4);
    int same = 0, first_bad = -1;
    for (int r = 0; r < 2; r++) {
        sm_engine_reset(e);
        for (int i = 0; i < n; i++) {
            const float *lg = sm_engine_step(e, ids[i], NULL);
            if (!r) memcpy(a + (size_t)i * V, lg, (size_t)V * 4);
            else {
                const bool eq = !memcmp(a + (size_t)i * V, lg, (size_t)V * 4);
                same += eq;
                if (!eq && first_bad < 0) first_bad = i;
            }
        }
    }
    printf("## 決定性：p1_zh 逐 token 跑兩次，%d / %d 列 logits 逐位元相同（第一個不同：位置 %d）\n", same, n, first_bad);
    if (same != n) FAILS++;
    free(a);
}

// ---------------------------------------------------------------- 決定性（prefill + decode）：q300 重複成 4096 個 token 一次 prefill、之後 decode 32 步，
// 跑 N 次，每次 33 列 logits 都要與第一次逐位元相同
static int PFDET_ND = 32;
static void mode_pfdet(sm_engine *e, int N) {
    int32_t q[4096];
    char path[1024];
    snprintf(path, sizeof path, "%s/q300.ids", PROM);
    const int nq = rdids(path, q, 4096);
    int32_t *L = malloc(sizeof(int32_t) * 4096);
    for (int i = 0; i < 4096; i++) L[i] = q[i % nq];
    const int one[2] = {0, 4096}, ND = PFDET_ND;
    const size_t nb = (size_t)(ND + 1) * V * 4;
    float *a = malloc(nb);
    uint64_t *h = calloc((size_t)N, sizeof *h);
    int done = 0;
    for (; done < N; done++) { // 每次的 logits 取 FNV-1a 雜湊，最後跟多數結果比
        if (pf_run(e, L, one, 2, a, ND)) { printf("prefill 失敗\n"); FAILS++; break; }
        uint64_t x = 1469598103934665603ull;
        for (size_t i = 0; i < nb; i++) x = (x ^ ((const unsigned char *)a)[i]) * 1099511628211ull;
        h[done] = x;
    }
    int best = 0, bc = 0, kinds = 0;
    for (int i = 0; i < done; i++) {
        int c = 0, seen = 0;
        for (int j = 0; j < done; j++) { c += h[j] == h[i]; seen |= j < i && h[j] == h[i]; }
        kinds += !seen;
        if (c > bc) { bc = c; best = i; }
    }
    const int bad = done - bc;
    for (int i = 0; i < done; i++) if (h[i] != h[best]) printf("  第 %d 次與多數結果不同\n", i);
    printf("## 決定性（4096 個 token prefill + decode %d 步）：%d 次中 %d 次與多數結果不同（%d 種結果）\n", ND, done, bad, kinds);
    if (bad || done < N) FAILS++;
    free(a); free(h); free(L);
}

// ---------------------------------------------------------------- 速度：context ctx（q300 的文字重複）prefill，之後 decode 128 個（裝置端迴圈）
static void mode_speed(sm_engine *e, int ctx) {
    int32_t q[4096];
    char path[1024];
    snprintf(path, sizeof path, "%s/q300.ids", PROM);
    const int nq = rdids(path, q, 4096);
    int32_t *ids = malloc(sizeof(int32_t) * (size_t)ctx);
    for (int i = 0; i < ctx; i++) ids[i] = q[i % nq];
    sm_engine_reset(e);
    double pf = 0;
    const double t0 = sm_now();
    if (!sm_engine_prefill(e, ids, ctx, NULL, &pf)) { printf("prefill 失敗\n"); FAILS++; return; }
    const double pw = sm_now() - t0;
    const int N = 128;
    int32_t out[128];
    double gms = 0;
    const double t1 = sm_now();
    const int got = sm_engine_generate(e, N, out, &gms);
    const double w = (sm_now() - t1) * 1e3;
    printf("## 速度（context %d）\nprefill %d 個 token：%.0f ms（%.0f tok/s）\ndecode %d 個（裝置端迴圈，一個 graph）：GPU %.1f ms → %.2f tok/s；牆鐘 %.1f ms → %.2f tok/s\n", ctx, ctx,
           pw * 1e3, ctx / pw, got - 1, gms, (got - 1) / gms * 1e3, w, (got - 1) / w * 1e3);
    if (getenv("REFCMP_KBENCH") && sm_engine_kbench(e, 24) < 0) { printf("kbench 失敗\n"); FAILS++; }
    free(ids);
}

// ---------------------------------------------------------------- 推測解碼（DFlash2）的生成
typedef struct { int32_t *t; int n, max; } coll;
static bool coll_cb(void *c, int32_t t) {
    coll *x = c;
    if (x->n < x->max) x->t[x->n++] = t;
    return true;
}
// v1.8.0 的 dump：S 行（生成的 token）、R 行數與接受數合計
static int qt_dump(const char *p, int32_t *out, int max, int *rounds, int *acc) {
    char path[1024];
    snprintf(path, sizeof path, "%s/spec/%s.auto.dump", REFS, p);
    FILE *f = fopen(path, "r");
    *rounds = *acc = 0;
    if (!f) return -1;
    static char line[1 << 20];
    int n = -1;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == 'R') {
            int ns, src, nd, j;
            if (sscanf(line, "R %d %d %d %d", &ns, &src, &nd, &j) == 4) { (*rounds)++; *acc += j; }
        } else if (line[0] == 'S') {
            char *s = line + 2;
            strtol(s, &s, 10);
            n = 0;
            for (char *e0 = s; n < max; e0 = s) {
                const long v = strtol(s, &s, 10);
                if (s == e0) break;
                out[n++] = (int32_t)v;
            }
        }
    }
    fclose(f);
    return n;
}
static void mode_spec(sm_engine *e, const char *only) {
    static const char *P[] = {"p1_zh", "p2_en", "p3_code", "long_code"};
    const int N = getenv("SPEC_N") ? atoi(getenv("SPEC_N")) : 512, REP = getenv("SPEC_REP") ? atoi(getenv("SPEC_REP")) : 1;
    enum { MAXP = 40000 };
    int32_t *ids = malloc(sizeof(int32_t) * MAXP), *a = malloc(sizeof(int32_t) * (size_t)N), *b = malloc(sizeof(int32_t) * (size_t)N),
            *q = malloc(sizeof(int32_t) * (size_t)(N + 16));
    const int32_t stops[2] = {248046, 248044};
    printf("## 推測解碼（greedy %d 個 token；不推測 vs 推測）\n", N);
    for (int p = 0; p < 4; p++) {
        if (only && !strstr(only, P[p])) continue;
        char path[1024];
        if (p < 3) snprintf(path, sizeof path, "%s/%s.ids", PROM, P[p]);
        else snprintf(path, sizeof path, "%s/spec/%s.ids", REFS, P[p]);
        const int np = rdids(path, ids, MAXP);
        const int ctx = getenv("SALMON_CTX") ? atoi(getenv("SALMON_CTX")) : 8192;
        if (np + N + 16 > ctx) { printf("%s：prompt %d 個 token，SALMON_CTX 不夠，跳過\n", P[p], np); continue; }
        for (int r = 0; r < REP; r++) {
            sm_gen g = {.temperature = 0, .max_tokens = N, .stop = stops, .nstop = 2, .spec = false};
            sm_gen_stats s0, s1;
            coll ca = {a, 0, N}, cb = {b, 0, N};
            sm_engine_generate_ex(e, ids, np, &g, coll_cb, &ca, &s0);
            g.spec = true;
            sm_engine_generate_ex(e, ids, np, &g, coll_cb, &cb, &s1);
            int d = 0;
            while (d < ca.n && d < cb.n && a[d] == b[d]) d++;
            const bool same = ca.n == cb.n && d == ca.n;
            if (!same) FAILS++;
            int qr, qa;
            const int qn = qt_dump(P[p], q, N + 16, &qr, &qa);
            int qd = 0;
            while (qd < qn && qd < cb.n && q[qd] == b[qd]) qd++;
            printf("%s（prompt %d）：%s，生成 %d / %d 個%s；不推測 %.1f tok/s、推測 %.1f tok/s（%.2f×）；%d 輪、每輪 %.2f 個 token、接受 %.2f；"
                   "v1.8.0：%d 輪、每輪 %.2f、接受 %.2f，輸出相同到第 %d 個\n",
                   P[p], np, same ? "相同" : "❌ 不同", cb.n, ca.n, same ? "" : "（第一個不同的位置見下）", s0.gen / s0.gen_ms * 1e3,
                   s1.gen / s1.gen_ms * 1e3, (s1.gen / s1.gen_ms) / (s0.gen / s0.gen_ms), s1.rounds, s1.rounds ? (double)s1.gen / s1.rounds : 0.0,
                   s1.rounds ? (double)s1.accepted / s1.rounds : 0.0, qr, qr ? (double)qn / qr : 0.0, qr ? (double)qa / qr : 0.0, qd);
            if (!same) printf("  第一個不同：第 %d 個（不推測 %d、推測 %d）\n", d, d < ca.n ? a[d] : -1, d < cb.n ? b[d] : -1);
        }
    }
    free(ids); free(a); free(b); free(q);
}

// ---------------------------------------------------------------- MoE expert 的聯集（驗證 / 並發時 nb 個 token 要讀幾個不同的 expert）
// q300 逐 token decode，記每層 router 的 top-10；連續 nb 個 token（推測解碼的驗證）與相隔 37 個位置的 nb 個 token（不同對話一起 decode 的近似）
static void mode_union(sm_engine *e) {
    int32_t ids[4096];
    char path[1024];
    snprintf(path, sizeof path, "%s/q300.ids", PROM);
    const int n = rdids(path, ids, 4096) - 1;
    int32_t (*sel)[SM_LAYERS][E_TOPK] = malloc(sizeof(*sel) * (size_t)n);
    float *dump = malloc(sizeof(float) * SM_LAYERS * E_HCD);
    sm_engine_reset(e);
    for (int i = 0; i < n; i++) {
        if (!sm_engine_step(e, ids[i], dump)) { printf("step 失敗\n"); FAILS++; return; }
        const eng_trace *T = sm_engine_trace_buf(e, 0);
        memcpy(sel[i], T->router_ids, sizeof sel[i]);
    }
    printf("## routed expert 的聯集（q300，%d 個位置、40 層平均）\n| nb | 連續 nb 個（驗證） | 相隔 37 個（並發近似） | 相對 nb × 8 |\n|---|---|---|---|\n", n);
    for (int nb = 1; nb <= 8; nb++) {
        double uc = 0, us = 0;
        int cc = 0, cs = 0;
        for (int mode = 0; mode < 2; mode++) {
            const int step = mode ? 37 : 1;
            for (int p0 = 0; p0 + (nb - 1) * step < n; p0 += mode ? 1 : nb)
                for (int l = 0; l < SM_LAYERS; l++) {
                    uint8_t seen[E_E] = {0};
                    int u = 0;
                    for (int k = 0; k < nb; k++)
                        for (int j = 0; j < E_TOPK; j++) { const int x = sel[p0 + k * step][l][j]; u += !seen[x]; seen[x] = 1; }
                    if (mode) { us += u; cs++; } else { uc += u; cc++; }
                }
        }
        printf("| %d | %.1f | %.1f | %.2f / %.2f |\n", nb, uc / cc, us / cs, uc / cc / (nb * E_TOPK), us / cs / (nb * E_TOPK));
    }
    free(sel);
    free(dump);
}

// ---------------------------------------------------------------- 並發 decode 的速度：B 個 slot（各自 prefill 一段 prompt）一起 decode
static void mode_bstep(sm_engine *e) {
    if (sm_engine_par_slots(e) < 8) { printf("  需要 SALMON_SLOTS ≥ 8，跳過\n"); return; }
    int32_t ids[3][4096], gen[3][8];
    int n[3];
    for (int p = 0; p < 3; p++) n[p] = load_prompt(p, ids[p], gen[p]);
    int sids[8];
    int32_t t[8];
    for (int k = 0; k < 8; k++) { sids[k] = k; t[k] = gen[k % 3][0]; if (!sm_engine_par_prefill(e, k, ids[k % 3], n[k % 3], NULL)) { FAILS++; return; } }
    printf("## 並發 decode（par_step，每個 B 跑 24 步取後 16 步）\n| B | ms / 步 | 每個對話 tok/s | 合計 tok/s |\n|---|---|---|---|\n");
    for (int B = 1; B <= 8; B++) {
        double t0 = 0;
        for (int k = 0; k < 24; k++) {
            if (k == 8) t0 = sm_now();
            const float *lg = sm_engine_par_step(e, sids, t, B, NULL);
            if (!lg) { printf("par_step 失敗\n"); FAILS++; return; }
            for (int b = 0; b < B; b++) t[b] = argmax(lg + (size_t)b * V);
        }
        const double ms = (sm_now() - t0) * 1e3 / 16;
        printf("| %d | %.1f | %.1f | %.1f |\n", B, ms, 1e3 / ms, B * 1e3 / ms);
    }
}

// ---------------------------------------------------------------- verify == decode
static void *st_copy(eng_slot *S) {
    void *h = malloc(E_STATE_BYTES);
    if (cudaMemcpy(h, S->st.dev, E_STATE_BYTES, cudaMemcpyDeviceToHost) != cudaSuccess) { fprintf(stderr, "cudaMemcpy 失敗\n"); exit(1); }
    return h;
}
static bool st_same(eng_slot *S, const void *ref, double *dmax) {
    void *h = st_copy(S);
    const bool eq = !memcmp(h, ref, E_STATE_BYTES);
    const double d = maxabs(h, ref, E_STATE_BYTES / 4, NULL); // S、conv、PLE conv 全是 FP32
    if (!(d <= *dmax)) *dmax = d;
    free(h);
    return eq;
}
// 驗證 ≈ decode 的門檻（同對參考）：top-1 相同、KL < 0.01；same 記逐位元相同
static bool lg_ok(const float *got, const float *ref, int *same, double *kmax) {
    *same += !memcmp(got, ref, (size_t)V * 4);
    const double K = kl(ref, got);
    if (!(K <= *kmax)) *kmax = K;
    return argmax(got) == argmax(ref) && K < 0.01;
}
// 一個 context：prefill ids 之後逐 token decode NR 步當參考（logits、每步之後的遞迴狀態），再對每個 (nb, j) 從頭 prefill、驗證、接受。
// path 0：eng_spec_commit 重放寫回 → 比狀態 → decode 下一個 token；path 1：下一輪驗證（2 個）開頭重放 → 比狀態與 logits → 接受、重放 → 比狀態
static void vf_ctx(sm_engine *e, const char *name, const int32_t *ids, int n) {
    enum { NR = 10 };
    eng *E = sm_engine_eng(e);
    eng_slot *S = &E->slots[0];
    sm_engine_reset(e);
    const float *lg = sm_engine_prefill(e, ids, n, NULL, NULL);
    if (!lg) { printf("prefill 失敗\n"); FAILS++; return; }
    int32_t g[NR + 1];
    g[0] = argmax(lg);
    float *R = malloc((size_t)NR * V * 4);
    void *Sr[NR];
    for (int k = 0; k < NR; k++) {
        if (!(lg = sm_engine_step(e, g[k], NULL))) { printf("step 失敗\n"); FAILS++; return; }
        memcpy(R + (size_t)k * V, lg, (size_t)V * 4);
        g[k + 1] = argmax(lg);
        if (!eng_spec_commit(E, S)) { printf("重放失敗：%s\n", eng_err()); FAILS++; return; } // SALMON_GDN_LAZY > 1：累積的步數先寫回再比
        Sr[k] = st_copy(S);
    }
    printf("### %s（%d 個 token）\n| nb | 驗證的 logits 列（過門檻 / 比較，逐位元） | KL 最大 | 接受 j、下一個 token 正確 | 接受後的狀態（逐位元 / 比較，max |Δ|） | 之後的 logits 列（過門檻 / 比較，逐位元） |\n|---|---|---|---|---|---|\n", name, n);
    const kops_gen greedy = {0, 1, 0};
    for (int nb = 2; nb <= E_TMAX; nb++) {
        int lr = 0, ln = 0, ac = 0, an = 0, sr = 0, sn = 0, fr = 0, fn = 0, lb = 0, fb = 0;
        double km = 0, sd = 0;
        for (int j = 0; j < nb; j++)
            for (int path = 0; path < 2; path++) {
                sm_engine_reset(e);
                if (!sm_engine_prefill(e, ids, n, NULL, NULL)) { printf("prefill 失敗\n"); FAILS++; return; }
                int32_t tok[E_TMAX];
                for (int t = 0; t < nb; t++) tok[t] = g[t];
                if (j + 1 < nb) tok[j + 1] = (g[j + 1] + 1) % V; // 第 j + 1 個猜錯：接受 j 個
                if (!eng_verify(E, S, tok, nb, EF_LOGITS)) { printf("驗證失敗：%s\n", eng_err()); FAILS++; return; }
                for (int t = 0; t <= j; t++) {
                    const bool eq = lg_ok(E->lg_h + (size_t)t * V, R + (size_t)t * V, &lb, &km);
                    lr += eq; ln++;
                    if (!eq && getenv("REFCMP_V")) printf("    nb %d j %d 列 %d：max |Δ| %.3e\n", nb, j, t, maxabs(E->lg_h + (size_t)t * V, R + (size_t)t * V, V, NULL));
                }
                int jj;
                int32_t nx;
                if (!eng_verify_accept(E, S, nb, greedy, &jj, &nx)) { printf("接受判定失敗：%s\n", eng_err()); FAILS++; return; }
                ac += jj == j && nx == g[j + 1];
                an++;
                if (jj != j) continue; // 之後的比較都假設接受了 j 個
                if (path == 0) {
                    if (!eng_spec_commit(E, S)) { printf("重放失敗：%s\n", eng_err()); FAILS++; return; }
                    sr += st_same(S, Sr[j], &sd); sn++;
                    if (!(lg = sm_engine_step(e, nx, NULL))) { printf("step 失敗\n"); FAILS++; return; }
                    fr += lg_ok(lg, R + (size_t)(j + 1) * V, &fb, &km); fn++;
                } else {
                    const int32_t t2[2] = {nx, g[j + 2]};
                    if (!eng_verify(E, S, t2, 2, EF_LOGITS)) { printf("驗證失敗：%s\n", eng_err()); FAILS++; return; }
                    sr += st_same(S, Sr[j], &sd); sn++; // 開頭重放的結果寫回了，這次的遞迴沒寫
                    for (int t = 0; t < 2; t++) { fr += lg_ok(E->lg_h + (size_t)t * V, R + (size_t)(j + 1 + t) * V, &fb, &km); fn++; }
                    if (!eng_verify_accept(E, S, 2, greedy, &jj, &nx)) { printf("接受判定失敗：%s\n", eng_err()); FAILS++; return; }
                    ac += jj == 1 && nx == g[j + 3]; an++;
                    if (!eng_spec_commit(E, S)) { printf("重放失敗：%s\n", eng_err()); FAILS++; return; }
                    sr += st_same(S, Sr[j + 2], &sd); sn++;
                }
            }
        printf("| %d | %d / %d（%d） | %.2e | %d / %d | %d / %d，%.2e | %d / %d（%d） |\n", nb, lr, ln, lb, km, ac, an, sr, sn, sd, fr, fn, fb);
        if (lr != ln || ac != an || fr != fn) FAILS++;
    }
    // vb_bench（serve 啟動時的寬度暖機）：只列時間
    sm_engine_reset(e);
    sm_engine_prefill(e, ids, n, NULL, NULL);
    printf("vb_bench（ms）：");
    for (int k = 1; k <= E_TMAX; k++) printf(" k=%d %.2f", k, sm_engine_vb_bench(e, g, k, 3));
    printf("\n");
    for (int k = 0; k < NR; k++) free(Sr[k]);
    free(R);
}
static void mode_verify(sm_engine *e) {
    printf("## 推測解碼的驗證 ≈ 逐 token decode（top-1 相同、KL < 0.01）\n");
    int32_t ids[4096], gen[8];
    const int n = load_prompt(0, ids, gen);
    vf_ctx(e, "p1_zh", ids, n);
    int32_t q[4096];
    char path[1024];
    snprintf(path, sizeof path, "%s/q300.ids", PROM);
    const int nq = rdids(path, q, 4096);
    int32_t *L = malloc(sizeof(int32_t) * 3000);
    for (int i = 0; i < 3000; i++) L[i] = q[i % nq];
    vf_ctx(e, "q300 重複到 3000", L, 3000);
    free(L);
}

// ---------------------------------------------------------------- 長 context 對 v1.8.0（refs/long）
// 診斷：top-1 與第二名的 logit 差
static double margin(const float *l, int *top) {
    int a = argmax(l), b = a ? 0 : 1;
    for (int i = 0; i < V; i++) if (i != a && l[i] > l[b]) b = i;
    if (top) *top = a;
    return (double)l[a] - l[b];
}
static void mode_long(sm_engine *e, const char *only) {
    static const char *D[3] = {"code", "en", "zh"};
    static const int LS[3] = {8192, 32768, 48128};
    printf("## 長 context（L − 64 個 token 一次 prefill、之後 decode 63 個；對 v1.8.0 def）\n"
           "| prompt | top-1 相同 | KL 平均 | KL 最大 | PPL ours | PPL ref | PPL 差 | prefill 秒 |\n|---|---|---|---|---|---|---|---|\n");
    int32_t *ids = malloc(sizeof(int32_t) * 65536);
    float *got = malloc((size_t)V * 4);
    for (int d = 0; d < 3; d++)
        for (int li = 0; li < 3; li++) {
            char nm[64], path[1024];
            snprintf(nm, sizeof nm, "%s_%d", D[d], LS[li]);
            if (only && !strstr(only, nm)) continue;
            const int L = LS[li];
            snprintf(path, sizeof path, "%s/long/%s.ids", REFS, nm);
            if (rdids(path, ids, 65536) != L) { printf("%s：ids 不是 %d 個\n", nm, L); FAILS++; continue; }
            float *ref = rdref(NULL, "long/%s.def.logits.bin", nm);
            double *rn = rdref(NULL, "long/%s.def.nll.bin", nm);
            sm_engine_reset(e);
            const double t0 = sm_now();
            const float *lg = sm_engine_prefill(e, ids, L - 64, NULL, NULL);
            const double pfs = sm_now() - t0;
            if (!lg) { printf("%s：prefill 失敗\n", nm); FAILS++; free(ref); free(rn); continue; }
            int top = 0;
            double ks = 0, km = 0, ns = 0, rs = 0;
            // 診斷（REFCMP_V）：v1.8.0 的 int8 參考當雜訊底線；每列 KL、兩邊 top-2 差；REFCMP_PFROWS 用 prefill 重算指定列
            const int dv = getenv("REFCMP_V") != NULL;
            char i8p[1024];
            snprintf(i8p, sizeof i8p, "%s/long/%s.int8.logits.bin", REFS, nm);
            FILE *i8f = dv ? fopen(i8p, "rb") : NULL;
            float *i8 = NULL, *dec = NULL;
            if (i8f) { fclose(i8f); i8 = rdref(NULL, "long/%s.int8.logits.bin", nm); }
            if (dv) dec = malloc((size_t)64 * V * 4);
            double k8s = 0, k8m = 0, kr8s = 0, kr8m = 0;
            int t8 = 0, tr8 = 0;
            for (int r = 0; r < 64; r++) {
                if (r && !(lg = sm_engine_step(e, ids[L - 65 + r], NULL))) { printf("%s：step 失敗\n", nm); FAILS++; break; }
                memcpy(got, lg, (size_t)V * 4);
                const float *rr = ref + (size_t)r * V;
                const int a = argmax(got), b = argmax(rr);
                const double K = kl(rr, got);
                top += a == b;
                ks += K;
                if (K > km || isnan(K)) km = K;
                ns += nll(got, ids[L - 64 + r]);
                rs += rn[r];
                if (dv) {
                    memcpy(dec + (size_t)r * V, got, (size_t)V * 4);
                    double K8 = -1, KR8 = -1;
                    if (i8) {
                        const float *q8 = i8 + (size_t)r * V;
                        K8 = kl(q8, got); KR8 = kl(rr, q8);
                        k8s += K8; if (K8 > k8m) k8m = K8; t8 += argmax(q8) == a;
                        kr8s += KR8; if (KR8 > kr8m) kr8m = KR8; tr8 += argmax(q8) == b;
                    }
                    printf("    %s 列 %2d：KL %.3e%s top-1 ours %d / ref %d，top-2 差 ours %.4f / ref %.4f；KL(ours‖int8) %.3e，KL(def‖int8) %.3e\n",
                           nm, r, K, a != b ? " ≠" : "", a, b, margin(got, NULL), margin(rr, NULL), K8, KR8);
                }
            }
            if (dv && i8)
                printf("    %s 底線：ours 對 int8 top-1 %d/64 KL 平均 %.2e 最大 %.2e；def 對 int8 top-1 %d/64 KL 平均 %.2e 最大 %.2e\n",
                       nm, t8, k8s / 64, k8m, tr8, kr8s / 64, kr8m);
            if (dv && getenv("REFCMP_PFROWS")) { // 指定列改用 prefill（L − 64 + r 個 token 一次）算，比 ref 與 decode 的那列
                char *rl = strdup(getenv("REFCMP_PFROWS")), *sv = NULL;
                for (char *t = strtok_r(rl, ",", &sv); t; t = strtok_r(NULL, ",", &sv)) {
                    const int r = atoi(t);
                    if (r < 0 || r > 63) continue;
                    sm_engine_reset(e);
                    const float *pl = sm_engine_prefill(e, ids, L - 64 + r, NULL, NULL);
                    if (!pl) { printf("    prefill 失敗\n"); continue; }
                    const float *rr = ref + (size_t)r * V;
                    printf("    %s 列 %2d 改用 prefill：KL(ref‖pf) %.3e、KL(ref‖dec) %.3e、KL(dec‖pf) %.3e，top-1 pf %d / ref %d\n", nm, r,
                           kl(rr, pl), kl(rr, dec + (size_t)r * V), kl(dec + (size_t)r * V, pl), argmax(pl), argmax(rr));
                }
                free(rl);
            }
            free(i8); free(dec);
            const double po = exp(ns / 64), pr = exp(rs / 64), dp = (po / pr - 1) * 100;
            printf("| %s | %d / 64 | %.2e | %.2e | %.4f | %.4f | %+.2f%% | %.1f |\n", nm, top, ks / 64, km, po, pr, dp, pfs);
            fflush(stdout);
            if (top != 64 || !(km < 0.01) || !(fabs(dp) < 0.5)) FAILS++;
            free(ref); free(rn);
        }
    free(ids); free(got);
}

// ---------------------------------------------------------------- batch == alone
static void mode_batch(sm_engine *e) {
    printf("## 並發 decode（3 個 slot 一起）與單獨跑\n");
    if (sm_engine_par_slots(e) < 3) { printf("  需要 SALMON_SLOTS ≥ 3，跳過\n"); return; }
    int32_t ids[3][4096], gen[3][8];
    int n[3];
    for (int p = 0; p < 3; p++) n[p] = load_prompt(p, ids[p], gen[p]);
    float *alone = malloc((size_t)3 * 8 * V * 4);
    for (int p = 0; p < 3; p++) { // 單獨：par_prefill + par_step（B = 1）
        int sid = p;
        const float *lg = sm_engine_par_prefill(e, sid, ids[p], n[p], NULL);
        if (!lg) { printf("par_prefill 失敗\n"); FAILS++; return; }
        for (int k = 0; k < 8; k++) {
            lg = sm_engine_par_step(e, &sid, &gen[p][k], 1, NULL);
            if (!lg) { printf("par_step 失敗\n"); FAILS++; return; }
            memcpy(alone + ((size_t)p * 8 + k) * V, lg, (size_t)V * 4);
        }
    }
    for (int p = 0; p < 3; p++) sm_engine_par_prefill(e, p, ids[p], n[p], NULL);
    int sids[3] = {0, 1, 2}, same = 0;
    for (int k = 0; k < 8; k++) {
        int32_t t[3] = {gen[0][k], gen[1][k], gen[2][k]};
        const float *lg = sm_engine_par_step(e, sids, t, 3, NULL);
        if (!lg) { printf("par_step 失敗\n"); FAILS++; return; }
        for (int p = 0; p < 3; p++) {
            const bool eq = !memcmp(lg + (size_t)p * V, alone + ((size_t)p * 8 + k) * V, (size_t)V * 4);
            same += eq;
            if (!eq && getenv("REFCMP_V")) printf("    步 %d %s：max |Δ| %.3e\n", k, PN[p], maxabs(lg + (size_t)p * V, alone + ((size_t)p * 8 + k) * V, V, NULL));
        }
    }
    printf("  24 列 logits 中 %d 列逐位元相同\n", same);
    if (same != 24) FAILS++;
    free(alone);
}

int main(int argc, char **argv) {
    const char *modes[8];
    int nm = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--refs") && i + 1 < argc) REFS = argv[++i];
        else if (!strcmp(argv[i], "--prompts") && i + 1 < argc) PROM = argv[++i];
        else if (!strncmp(argv[i], "pfdet_steps=", 12)) PFDET_ND = atoi(argv[i] + 12);
        else if (!strcmp(argv[i], "--gguf") && i + 1 < argc) { setenv("SALMON_GGUF", argv[++i], 1); setenv("SALMON_GGUF_PARTS", "all", 0); }
        else if (nm < 8) modes[nm++] = argv[i];
    }
    if (!getenv("SALMON_GGUF")) { fprintf(stderr, "需要 --gguf DIR 或 SALMON_GGUF\n"); return 2; }
    if (!getenv("SALMON_GGUF_PARTS")) setenv("SALMON_GGUF_PARTS", "all", 1);
    if (!getenv("SALMON_SLOTS")) setenv("SALMON_SLOTS", "8", 1);
    if (!nm) { static const char *all[] = {"trace", "logits", "ppl", "repeat", "prefill", "batch"}; memcpy(modes, all, sizeof all); nm = 6; }
    char err[1024];
    sm_engine *e = sm_engine_open(getenv("SALMON_GGUF"), getenv("SALMON_CTX") ? atoi(getenv("SALMON_CTX")) : 8192, err, sizeof err);
    if (!e) { fprintf(stderr, "❌ %s\n", err); return 1; }
    for (int i = 0; i < nm; i++) {
        if (!strcmp(modes[i], "trace")) mode_trace(e);
        else if (!strcmp(modes[i], "logits")) mode_logits(e);
        else if (!strcmp(modes[i], "ppl")) mode_ppl(e);
        else if (!strcmp(modes[i], "prefill")) mode_prefill(e);
        else if (!strcmp(modes[i], "batch")) mode_batch(e);
        else if (!strcmp(modes[i], "repeat")) mode_repeat(e);
        else if (!strcmp(modes[i], "verify")) mode_verify(e);
        else if (!strncmp(modes[i], "long", 4)) mode_long(e, modes[i][4] == '=' ? modes[i] + 5 : NULL);
        else if (!strcmp(modes[i], "union")) mode_union(e);
        else if (!strcmp(modes[i], "bstep")) mode_bstep(e);
        else if (!strncmp(modes[i], "spec", 4)) mode_spec(e, modes[i][4] == '=' ? modes[i] + 5 : NULL);
        else if (!strncmp(modes[i], "pfdet", 5)) mode_pfdet(e, modes[i][5] == '=' ? atoi(modes[i] + 6) : 64);
        else if (!strncmp(modes[i], "speed", 5)) mode_speed(e, modes[i][5] == '=' ? atoi(modes[i] + 6) : 100);
        else { fprintf(stderr, "不認得的模式 %s\n", modes[i]); return 2; }
        fflush(stdout);
    }
    sm_engine_close(e);
    printf("\n%s\n", FAILS ? "❌ 有項目超出門檻" : "✅ 全部通過");
    return FAILS ? 1 : 0;
}
