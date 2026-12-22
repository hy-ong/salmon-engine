// MTP drafter 的傾印與量測（GGUF 或 Ultra 模型目錄；#include eng_mtp4.c 直接呼叫它的 static 函式）。
// 用法：build/mtp_dump <模型目錄> <ids 檔（逗號或空白分隔的 token id）> <輸出目錄> [K（預設 3）] [量測次數（預設 0）]
//   1. 逐 token 餵 prompt（sm_engine_step；MTP 的 hook 每步寫 KV），每步之後存主模型的殘差流 h（mixer 之前，[HCD]）→ h.f32 [np][HCD]、
//      最後位置的 greedy token = first
//   2. 同 eng_mtp4_start（位置 np − 1、token first）一步一步猜 K 個，每步存 draft head 的 logits（前 lm.N 列）、MTP 的殘差流 Rm、猜測：
//      lg.f32 [K][N]、rm.f32 [K][HCD]、dtok.i32 [K]、pr.f32 [K]；meta.txt（np first K N）
//   3. GGUF：fc_embedding / fc_hidden 在 GPU 上的位元組 → fce.bin、fch.bin（與 GGUF 的 eh_proj 左右半欄比對用）
//   4. 量測次數 > 0：連續猜一步（cstep，一個 CUDA Graph）重播 n 次的平均 GPU 時間、整輪（eng_mtp4_round 的 graph：第一個猜測 + 連續猜到 K）
//      重播 n 次的平均（印出）
#include "../../src/cuda/eng_mtp4.c"
#include "engine.h"
#include <errno.h>
#include <sys/stat.h>

static void wfile(const char *dir, const char *name, const void *p, size_t n) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    if (!f || fwrite(p, 1, n, f) != n) { fprintf(stderr, "寫 %s 失敗\n", path); exit(1); }
    fclose(f);
}
static int read_ids(const char *path, int32_t *ids, int cap) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int n = 0, c;
    long v = 0;
    bool in = false;
    while ((c = fgetc(f)) != EOF) {
        if (c >= '0' && c <= '9') { v = v * 10 + (c - '0'); in = true; }
        else if (in) { if (n < cap) ids[n++] = (int32_t)v; v = 0; in = false; }
    }
    if (in && n < cap) ids[n++] = (int32_t)v;
    fclose(f);
    return n;
}
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s：%s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); return 1; } } while (0)
#define OK(x) do { if (!(x)) { fprintf(stderr, "%s:%d %s 失敗：%s\n", __FILE__, __LINE__, #x, eng_err()); return 1; } } while (0)

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "用法：%s <模型目錄> <ids 檔> <輸出目錄> [K] [量測次數]\n", argv[0]); return 2; }
    const int K = argc > 4 ? atoi(argv[4]) : 3, nrep = argc > 5 ? atoi(argv[5]) : 0;
    static int32_t ids[65536];
    const int np = read_ids(argv[2], ids, 65536);
    if (np < 2) { fprintf(stderr, "ids 檔 %s 讀不到（至少 2 個）\n", argv[2]); return 2; }
    mkdir(argv[3], 0755);
    char err[2048];
    sm_engine *e = sm_engine_open(argv[1], np + 64 > 4096 ? np + 64 : 4096, err, sizeof err);
    if (!e) { fprintf(stderr, "engine：%s\n", err); return 1; }
    eng *E = sm_engine_eng(e);
    eng_mtp4 *M = eng_mtp4_open(E, K, err, sizeof err);
    if (!M) { fprintf(stderr, "MTP：%s\n", err[0] ? err : "模型沒有 MTP"); return 1; }
    E->mtp = eng_mtp4_feed;
    E->mtp_ctx = M;
    fprintf(stderr, "[mtp_dump] %s 模型、prompt %d 個、K = %d、draft head %d 列\n", M->gg ? "GGUF" : "Ultra", np, M->K, M->lm.N);
    if (M->gg) {
        const size_t qb = (size_t)E_D * (E_D / 32 * 34);
        void *b = malloc(qb);
        CK(cudaMemcpy(b, M->ge.p, qb, cudaMemcpyDeviceToHost));
        wfile(argv[3], "fce.bin", b, qb);
        CK(cudaMemcpy(b, M->gh.p, qb, cudaMemcpyDeviceToHost));
        wfile(argv[3], "fch.bin", b, qb);
        free(b);
    }
    // 1. prompt
    sm_engine_reset(e);
    float *hh = malloc((size_t)np * E_HCD * 4);
    const float *lg = NULL;
    for (int p = 0; p < np; p++) {
        lg = sm_engine_step(e, ids[p], NULL);
        if (!lg) { fprintf(stderr, "第 %d 個 token 失敗：%s\n", p, eng_err()); return 1; }
        CK(cudaStreamSynchronize(E->s));
        CK(cudaMemcpy(hh + (size_t)p * E_HCD, E->h, (size_t)E_HCD * 4, cudaMemcpyDeviceToHost));
    }
    int32_t first = 0;
    for (int v = 1; v < E_V; v++) if (lg[v] > lg[first]) first = v;
    wfile(argv[3], "h.f32", hh, (size_t)np * E_HCD * 4);
    free(hh);
    // 2. 一步一步猜（同 eng_mtp4_start，每步之後讀回）
    eng_slot *S = &E->slots[0];
    for (int i = 0; i < E->nslots; i++) if (E->slots[i].pos == np) S = &E->slots[i];
    const int sid = S->id;
    if (M->sl[sid].last_pos != np - 1) { fprintf(stderr, "hook 留著的列位置 %d（要 %d）\n", M->sl[sid].last_pos, np - 1); return 1; }
    M->sl[sid].last_pos = -1;
    OK(mkv_need(M, E, sid, np + M->K + 1, np + M->K));
    int32_t *hd = M->rt_h + 2 * WR, *dd = M->rt_d + 2 * WR;
    hd[0] = first;
    hd[1] = HR + sid;
    hd[2] = np - 1;
    CK(cudaMemcpyAsync(dd, hd, 3 * 4, cudaMemcpyHostToDevice, E->s));
    const bseg sg = {sid, 0, 1, dd + 2};
    eng_slot *sv[1] = {S};
    const int N = M->lm.N;
    float *lgs = malloc((size_t)M->K * N * 4), *rms = malloc((size_t)M->K * E_HCD * 4), *prs = malloc((size_t)M->K * 4);
    int32_t *dts = malloc((size_t)M->K * 4);
    for (int k = 0; k < M->K; k++) {
        OK(k == 0 ? body(M, E, 1, NULL, dd + 1, dd, 1, &sg, NULL) && head(M, E, 1, 0) : cstep(M, E, 1, sv, NULL, dd + 2, NULL, k));
        CK(cudaStreamSynchronize(E->s));
        CK(cudaMemcpy(lgs + (size_t)k * N, M->lg, (size_t)N * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rms + (size_t)k * E_HCD, M->Rm, (size_t)E_HCD * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(dts + k, M->dtok + (size_t)k * WR, 4, cudaMemcpyDeviceToHost));
        mtp4_rep r;
        CK(cudaMemcpy(&r, M->rep_d, sizeof r, cudaMemcpyDeviceToHost));
        prs[k] = r.pr[k];
        fprintf(stderr, "[mtp_dump] 第 %d 步：猜 %d（p = %.4f）\n", k, dts[k], prs[k]);
    }
    wfile(argv[3], "lg.f32", lgs, (size_t)M->K * N * 4);
    wfile(argv[3], "rm.f32", rms, (size_t)M->K * E_HCD * 4);
    wfile(argv[3], "dtok.i32", dts, (size_t)M->K * 4);
    wfile(argv[3], "pr.f32", prs, (size_t)M->K * 4);
    char meta[256];
    const int ml = snprintf(meta, sizeof meta, "%d %d %d %d\n", np, first, M->K, N);
    wfile(argv[3], "meta.txt", meta, (size_t)ml);
    // 3. 量測：連續猜一步（cstep k = 1，狀態不變、同一個位置重寫 KV）抓成 graph 重播；整輪用 eng_mtp4_round 的 graph（rows：驗證 1 列，j = 0）
    if (nrep > 0) {
        cudaEvent_t a, b;
        cudaEventCreate(&a);
        cudaEventCreate(&b);
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(E->s, cudaStreamCaptureModeThreadLocal));
        const bool cok = cstep(M, E, 1, sv, NULL, dd + 2, NULL, 1);
        CK(cudaStreamEndCapture(E->s, &g));
        OK(cok);
        CK(cudaGraphInstantiate(&ge, g, 0));
        for (int i = 0; i < 20; i++) CK(cudaGraphLaunch(ge, E->s));
        float best = 1e30f, tot = 0;
        for (int t = 0; t < 5; t++) {
            CK(cudaEventRecord(a, E->s));
            for (int i = 0; i < nrep; i++) CK(cudaGraphLaunch(ge, E->s));
            CK(cudaEventRecord(b, E->s));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            ms /= (float)nrep;
            tot += ms;
            if (ms < best) best = ms;
        }
        printf("[mtp_dump] 連續猜一步（graph）：最快 %.4f ms、平均 %.4f ms（%d 次 × 5 輪）\n", best, tot / 5, nrep);
        cudaGraphExecDestroy(ge);
        cudaGraphDestroy(g);
        // 整輪：eng_mtp4_round（B = 1，驗證列 = 第 0 列，jn = (0, first)）。h 的第 0 列是最後一次 forward 的殘差（hook 的 H2 已經算好的列不重算：
        // round 從 H2 的第 j 列讀，這裡 r0 = 0 → H2 的第 0 列是 hook 最後一塊的第 0 列）
        const int32_t jn[2] = {0, first};
        CK(cudaMemcpy(eng_mtp4_jn(M), jn, sizeof jn, cudaMemcpyHostToDevice));
        const mtp4_row row = {0, 1};
        const int p0 = S->pos;
        for (int i = 0; i < 20; i++) { S->pos = p0; OK(eng_mtp4_round(M, E, 1, sv, &row)); }
        best = 1e30f, tot = 0;
        for (int t = 0; t < 5; t++) {
            CK(cudaEventRecord(a, E->s));
            for (int i = 0; i < nrep; i++) OK(eng_mtp4_round(M, E, 1, sv, &row));
            CK(cudaEventRecord(b, E->s));
            CK(cudaEventSynchronize(b));
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            ms /= (float)nrep;
            tot += ms;
            if (ms < best) best = ms;
        }
        printf("[mtp_dump] 整輪 K = %d（eng_mtp4_round 的 graph，conf %.2f）：最快 %.4f ms、平均 %.4f ms\n", M->K, M->conf, best, tot / 5);
    }
    eng_mtp4_close(M);
    E->mtp = NULL;
    sm_engine_close(e);
    return 0;
}
