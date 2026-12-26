// CUDA engine：DFlash2 推測解碼（用法見 eng_spec.h）。對照 v1.8.0 src/engine.c 的 sm_engine_generate_ex（DFlash2、gacc 路徑）、
// df_init、df_tap_after、sm_engine_df_test。
//
// 一輪（同一個 stream 送完，CPU 只等一次；同 v1.8.0 的 gacc：接受判定在 GPU 上、猜下一塊接在驗證後面）：
//   eng_fwd_async（驗證 [last, dr…]，開頭重放上一輪，tap 寫 tap 列 0 … nd）→ kdraft_ctx（位置 = state.s = p0）→
//   kops_spec_accept（greedy = argmax；取樣 = 依機率接受，同 v1.8.0 sm_engine_spec_accept）→ kdraft_commit →
//   kdraft_draft（照抄中省掉，下一輪需要時補猜）→ 讀回 [j, 下一個 token] 與 drafter 狀態
// 取樣時接受判定也在 GPU 上（v1.8.0 是 CPU、上下文只寫接受的 j + 1 個）；驗證過沒接受的位置照 kdraft.h 的約定寫進環狀 KV，
//   之後走到時會重寫。驗證與逐 token decode 逐位元相同（eng_core.h 的 eng_verify），greedy 的輸出與不推測時相同。
// 送出途中停下（停止 token、cb 回傳 false、到 max_tokens）時，待重放的步數改成剛好到那個 token（kops_spec.J），
//   狀態與逐 token decode 停在同一個 token 相同（v1.8.0 是整輪接受的都留著）。
// Qwen4 第 1 階段：DFlash2（只適用 Qwen3.8）與 MTP（照 GGUF nextn 版面寫的）都還沒改成 Strata 的 Qwen4，
// 這段不建置（SM_SPEC_QWEN38 沒定義）；Qwen4 的 MTP 推測解碼在檔尾的 #else。
//
// Qwen4 的 MTP 推測解碼改寫自 Strata q4-lite 的 SpecDecoder::decode 與 Q4Mtp::spec_enqueue_wait（https://github.com/Niko1221/Strata），依 MIT License：
//   MIT License — Copyright (c) 2026 Niko1221 and the Strata contributors
//   Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation
//   files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy,
//   modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software
//   is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be
//   included in all copies or substantial portions of the Software.
//   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES
//   OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE
//   LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
//   IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
#ifdef SM_SPEC_QWEN38
#include "eng_spec.h"
#include "eng_mtp.h"
#include "kdraft/kdraft.h"
#include "plat.h"
#include "spec_policy.h"
#include "spec_suffix.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

struct eng_df {
    eng_mtp *mtp;      // 不是 NULL：drafter 是 MTP（eng_mtp.c），底下的欄位不用
    kdraft *kd;
    kdraft_state *dst; // 裝置
    kdraft_state *hst; // pinned 的複本（每輪讀回）
    sm_dbuf tapb;      // kpf prefill 的 tap 暫存（E->tap_h）
    cudaEvent_t ev[2];
    int slot, done;    // 環狀 KV 是哪個 slot 的、寫到哪個位置之前（同 v1.8.0 df_slot / df_done）
    int lo, from;      // 這次生成：環狀 KV 有效的最小位置、prompt 從哪個位置起要上下文
};

static int tap_fn(void *ctx, cudaStream_t s, int nb, const float *h, int ldh, int tap, int row0) {
    return kdraft_tap((kdraft *)ctx, s, nb, h, ldh, tap, row0);
}

eng_df *eng_df_open(eng *E, char *err, size_t errlen) {
    err[0] = 0;
    if (getenv("SALMON_NO_DFLASH")) return NULL;
    const char *dm = getenv("SALMON_DRAFT");
    if (dm && !strcmp(dm, "mtp")) {
        eng_mtp *M = eng_mtp_open(E, err, errlen);
        if (M) {
            eng_df *D = calloc(1, sizeof *D);
            D->mtp = M;
            return D;
        }
        return NULL; // SALMON_DRAFT=mtp 但沒有或載入失敗：不推測（不悄悄換成 DFlash2）
    }
    // dflash2/ 與 GGUF 目錄同層（同 v1.8.0）；SALMON_DF_PACK 指定打包檔
    const char *gd = getenv("SALMON_GGUF") ? getenv("SALMON_GGUF") : ".";
    char dp[4200], vp[4200];
    if (getenv("SALMON_DF_PACK")) snprintf(dp, sizeof dp, "%s", getenv("SALMON_DF_PACK"));
    else {
        snprintf(dp, sizeof dp, "%s/../dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack", gd);
        if (access(dp, R_OK)) snprintf(dp, sizeof dp, "%s/../dflash2/qwen3.8-flash-next-dflash2.q4_0.pack", gd);
    }
    snprintf(vp, sizeof vp, "%s/../dflash2/draft_vocab.bin", gd);
    if (access(dp, R_OK)) return NULL;
    const sm_qlin *lm = &E->m->lm_head;
    if (!lm->w || !lm->gq) { snprintf(err, errlen, "DFlash2：需要 GGUF 的 lm_head"); return NULL; }
    eng_df *D = calloc(1, sizeof *D);
    const double t0 = sm_now();
    const kdraft_cfg cfg = {dp, vp, lm->w->data, lm->gq - 1, lm->out, E->embed, E->embed_fmt, KDRAFT_WIN, 0};
    D->kd = kdraft_new(&cfg, err, errlen);
    if (!D->kd) { free(D); return NULL; }
    D->dst = kdraft_dstate(D->kd);
    if (!sm_dbuf_new(E->g, (size_t)KDRAFT_WIN * E_HCD * 4, &D->tapb) || cudaMallocHost((void **)&D->hst, sizeof(kdraft_state)) != cudaSuccess ||
        cudaEventCreate(&D->ev[0]) != cudaSuccess || cudaEventCreate(&D->ev[1]) != cudaSuccess) {
        snprintf(err, errlen, "DFlash2：配置記憶體失敗");
        eng_df_close(D);
        return NULL;
    }
    D->slot = -1;
    const size_t b = eng_df_bytes(D);
    fprintf(stderr, "[engine] DFlash2：%s，%.2f GB，%.1f 秒\n", dp, b / 1e9, sm_now() - t0);
    return D;
}

void eng_df_close(eng_df *D) {
    if (!D) return;
    if (D->mtp) { eng_mtp_close(D->mtp); free(D); return; }
    if (D->kd) kdraft_free(D->kd);
    if (D->tapb.dev) cudaFree(D->tapb.dev);
    if (D->hst) cudaFreeHost(D->hst);
    for (int i = 0; i < 2; i++) if (D->ev[i]) cudaEventDestroy(D->ev[i]);
    free(D);
}

// 權重 + 環狀 KV（5 層 × 2064 × 8 × 128 × FP16 × 2）+ tap 列 + tap 暫存
size_t eng_df_bytes(const eng_df *D) {
    if (D->mtp) return eng_mtp_bytes(D->mtp);
    return kdraft_weight_bytes(D->kd) + (size_t)KDRAFT_NTAPS * KDRAFT_RING * 8 * 128 * 2 * 2 + (size_t)KDRAFT_WIN * KDRAFT_TAPW * 2 +
           (size_t)KDRAFT_WIN * E_HCD * 4;
}

const char *eng_df_name(const eng_df *D) { return D->mtp ? "MTP" : "DFlash2"; }

void eng_df_begin(eng_df *D, eng *E, eng_slot *S, const int32_t *prompt, int start, int np, int common) {
    if (D->mtp) { eng_mtp_begin(D->mtp, E, S, prompt, start, np); return; }
    // 環狀 KV 在同一個 slot、寫到的位置之前的 token 都沒變時，start 之前的部分還能用（同 v1.8.0：lo = df_done − 環的大小 + 1）
    const int done = D->done < common ? D->done : common;
    int lo = start;
    if (D->slot == S->id && done >= start) lo = done - KDRAFT_RING + 1 > 0 ? done - KDRAFT_RING + 1 : 0;
    if (lo > start) lo = start;
    D->lo = lo;
    D->from = np - KDRAFT_WIN > start ? np - KDRAFT_WIN : start; // 第一塊的視窗 [np − 2047, np)
    D->done = start;
    D->slot = S->id;
    eng_df_tap(D, E);
}

void eng_df_tap(eng_df *D, eng *E) {
    if (D->mtp) { eng_mtp_tap(D->mtp, E); return; }
    E->tap = tap_fn;
    E->tap_ctx = D->kd;
    E->tap_from = D->from;
    E->tap_h = D->tapb.dev;
    E->tap_hrows = KDRAFT_WIN;
}

bool eng_df_fed(eng_df *D, eng *E, int pos0, int T, bool pf) {
    if (D->mtp) return eng_mtp_fed(D->mtp, E, pos0, T, pf);
    const int r0 = D->from > pos0 ? D->from - pos0 : 0, n = T - r0;
    D->done = pos0 + T;
    if (n <= 0) return true;
    const int e = kdraft_ctx(D->kd, E->s, pf ? 0 : r0, n, NULL, pos0 + r0);
    return !e || eng_fail("kdraft_ctx：%s", kdraft_err_str(e));
}

void eng_df_end(eng_df *D, eng *E) {
    if (D->mtp) { eng_mtp_end(D->mtp, E); return; }
    E->tap = NULL;
    E->tap_ctx = NULL;
    E->tap_h = NULL;
    E->tap_hrows = 0;
}

static bool is_stop(const sm_gen *g, int32_t t) {
    for (int i = 0; i < g->nstop; i++) if (g->stop[i] == t) return true;
    return false;
}

// 猜一塊並讀回狀態（第一塊、補猜）
static bool draft_now(eng_df *D, eng *E) {
    const int e = kdraft_draft(D->kd, E->s);
    if (e) return eng_fail("kdraft_draft：%s", kdraft_err_str(e));
    const cudaError_t c = cudaMemcpyAsync(D->hst, D->dst, sizeof(kdraft_state), cudaMemcpyDeviceToHost, E->s);
    if (c != cudaSuccess) return eng_fail("drafter 狀態：%s", cudaGetErrorString(c));
    return eng_sync(E);
}

// 一輪：驗證 nb = nd + 1 個 token（E->in_tok）、接受判定、drafter 上下文與下一塊（skip：不猜）。同步完才回傳
static bool round_run(eng_df *D, eng *E, eng_slot *S, int nd, kops_gen kg, bool skip) {
    const int nb = nd + 1;
    eng_seq q = {S, nb, 0};
    cudaStream_t s = E->s;
    cudaEventRecord(D->ev[0], s);
    if (!eng_fwd_async(E, &q, 1, EF_VERIFY)) return false;
    int e = kdraft_ctx(D->kd, s, 0, nb, &D->dst->s, 0);
    if (e) return eng_fail("kdraft_ctx：%s", kdraft_err_str(e));
    e = kops_spec_accept(s, nd, E->logits, E_V, E_V, E->tok_d + 1, kg, S->rng_d, S->sp, E->jn_d, S->pos_d, S->hist_d, E->spws);
    if (e) return eng_fail("kops_spec_accept：%s", kops_err_str(e));
    e = kdraft_commit(D->kd, s, E->jn_d);
    if (!e && !skip) e = kdraft_draft(D->kd, s);
    if (e) return eng_fail("kdraft：%s", kdraft_err_str(e));
    cudaError_t c = cudaMemcpyAsync(E->jn_h, E->jn_d, 8, cudaMemcpyDeviceToHost, s);
    if (c == cudaSuccess) c = cudaMemcpyAsync(D->hst, D->dst, sizeof(kdraft_state), cudaMemcpyDeviceToHost, s);
    if (c == cudaSuccess) c = cudaEventRecord(D->ev[1], s);
    if (c != cudaSuccess) return eng_fail("驗證：%s", cudaGetErrorString(c));
    if (!eng_sync(E)) return false;
    float ms = 0;
    if (cudaEventElapsedTime(&ms, D->ev[0], D->ev[1]) == cudaSuccess) E->last_ms = ms;
    S->spJ = 0; // 驗證的開頭重放過了（接受判定再設）
    return true;
}

// 待重放的步數改成 keep（< j + 1）：送出途中停下時，狀態停在送出的最後一個 token 之前（同 decode）
static bool trim(eng *E, eng_slot *S, int p0, int keep) {
    if (keep >= S->spJ) return true;
    const int32_t J = keep, pos = p0 + keep;
    cudaError_t c = cudaMemcpyAsync(&S->sp->J, &J, 4, cudaMemcpyHostToDevice, E->s);
    if (c == cudaSuccess) c = cudaMemcpyAsync(S->pos_d, &pos, 4, cudaMemcpyHostToDevice, E->s);
    if (c != cudaSuccess) return eng_fail("trim：%s", cudaGetErrorString(c));
    if (!eng_sync(E)) return false;
    S->spJ = keep;
    S->pos = S->vlen = pos;
    return true;
}

int eng_spec_gen(eng_df *D, eng *E, eng_slot *S, int np, const int32_t *prompt, int32_t first, const sm_gen *g, sm_tok_cb cb, void *ctx,
                 sm_gen_stats *st, int *got, unsigned long long *rng) {
    if (D->mtp) return eng_mtp_gen(D->mtp, E, S, np, prompt, first, g, cb, ctx, st, got, rng);
    enum { VB = SM_SPEC_VBMAX, ND = KDRAFT_ND };
    const bool greedy = g->temperature <= 0;
    const kops_gen kg = {g->temperature, g->top_p, g->top_k};
    sm_spec_cfg cfg;
    sm_spec_cfg_env(&cfg);
    sm_suf_cfg sc;
    sm_suf_cfg_env(&sc);
    // greedy 時視窗只影響捨入（不用亂數），同 v1.8.0 GGUF 預設照 cost
    const bool swc = sm_sw_cost_on(&cfg, greedy, true);
    sm_sw_state sws;
    // 成本表：GB10 實測（spec_policy.c）
    sm_sw_init(&sws, &sm_sw_cost_gb10, cfg.lmax);
    // SALMON_SPEC_STATS：接受統計（依猜測來源：0 = DFlash2、1 = 後綴）與各 NB 的每輪 GPU 時間（含下一塊的猜測）
    const bool sstat = getenv("SALMON_SPEC_STATS") != NULL;
    int ss_j[2][VB] = {{0}}, ss_n[2] = {0}, ss_acc[2] = {0}, ss_nd[2] = {0}, ss_skip = 0, ss_lazy = 0, sp_nb[VB + 1] = {0};
    double ss_gnb[VB + 1] = {0}, ss_lazy_ms = 0;
    FILE *spdump = getenv("SALMON_SPEC_DUMP") ? fopen(getenv("SALMON_SPEC_DUMP"), "a") : NULL;
    const int n = g->max_tokens;
    int32_t *seq = malloc(sizeof(int32_t) * (size_t)(np + n + 16));
    memcpy(seq, prompt, sizeof(int32_t) * (size_t)np);
    int ns = np;
    seq[ns++] = first;
    int32_t last = first; // 已送出、模型還沒處理的 token
    int fin = -1;
    bool df_have = true; // hst 的 path / prob 是這一輪的猜測（上一輪照抄省掉猜測時沒有）
    // 第一塊：anchor = 第一個生成的 token（位置 np）；亂數狀態交給裝置上的接受判定
    int e = kdraft_set(D->kd, E->s, np, first, D->lo);
    if (e) { eng_fail("kdraft_set：%s", kdraft_err_str(e)); fin = SM_FIN_ERROR; goto done; }
    if (cudaMemcpyAsync(S->rng_d, rng, 8, cudaMemcpyHostToDevice, E->s) != cudaSuccess || !draft_now(D, E)) { fin = SM_FIN_ERROR; goto done; }
    while (fin < 0) {
        const int p0 = S->pos;
        if (p0 + VB + 2 >= E->max_ctx) { fin = SM_FIN_CTX; break; }
        sm_suf sf;
        sm_suf_find(&sc, seq, ns, &sf);
        bool lazy = false;
        if (!df_have && !sf.copy) { // 上一輪省掉了猜測，但這輪不是照抄：補猜（anchor / 位置是接受判定寫好的）
            const double tl0 = sm_now();
            if (!draft_now(D, E)) { fin = SM_FIN_ERROR; break; }
            ss_lazy++;
            ss_lazy_ms += (sm_now() - tl0) * 1e3;
            lazy = df_have = true;
        }
        int32_t dr[VB], dpath[ND];
        float dprob[ND];
        memcpy(dpath, D->hst->path, sizeof dpath);
        memcpy(dprob, D->hst->prob, sizeof dprob);
        int nd = 0;
        bool dfr = false;
        if (df_have) { // DFlash2 的路徑：信心低於 SALMON_DF_CONF 截斷，成本策略再重選
            nd = sm_spec_conf_nd(&cfg, dprob, KDRAFT_BLOCK);
            if (swc) { nd = sm_sw_pick(&sws, dprob, sm_spec_df_max(&cfg, KDRAFT_BLOCK), nd); dfr = true; }
            for (int i = 0; i < nd; i++) dr[i] = dpath[i];
        }
        const int src = sm_suf_use(&sc, &sf, dr, &nd) ? 1 : 0;
        if (src) st->ngram_rounds++;
        const bool skip = sm_suf_df_skip(&sc, &sf, src == 1, true); // 照抄中：這輪不猜下一塊
        const bool df_have_r = df_have;
        E->in_tok[0] = last;
        memcpy(E->in_tok + 1, dr, sizeof(int32_t) * (size_t)nd);
        const double tr0 = sm_now();
        if (!round_run(D, E, S, nd, kg, skip)) { fin = SM_FIN_ERROR; break; }
        bool bad = false;
        for (int t = 0; t <= nd; t++) bad |= E->bad_h[t] != 0;
        if (bad) { S->bad = true; fin = SM_FIN_ERROR; break; }
        const int j = E->jn_h[0];
        const int32_t nx = E->jn_h[1];
        for (int t = 0; t <= j; t++) S->hist[p0 + 2 + t] = E->in_tok[t];
        S->pos = S->vlen = p0 + j + 1;
        S->exact = -1;
        S->spJ = j + 1;
        D->done = p0 + j + 1;
        df_have = !skip;
        st->rounds++;
        st->accepted += j;
        if (swc) {
            if (dfr && src == 0) sm_sw_note_df(&sws, dprob, nd, j);
            sm_sw_note_round(&sws, nd, j, skip, lazy);
        }
        if (spdump) { // SALMON_SPEC_DUMP：每輪「R ns src nd j df_have path×7 prob×7 gpu_ms skip wall_ms」，結束時「S np 生成的 token」（同 v1.8.0）
            fprintf(spdump, "R %d %d %d %d %d", ns, src, nd, j, (int)df_have_r);
            for (int i = 0; i < ND; i++) fprintf(spdump, " %d", df_have_r ? dpath[i] : 0);
            for (int i = 0; i < ND; i++) fprintf(spdump, " %.4f", df_have_r ? dprob[i] : 0.0f);
            fprintf(spdump, " %.3f %d %.3f\n", E->last_ms, (int)skip, (sm_now() - tr0) * 1e3);
        }
        if (sstat) { ss_j[src][j]++; ss_n[src]++; ss_acc[src] += j; ss_nd[src] += nd; ss_gnb[nd + 1] += E->last_ms; ss_skip += skip; }
        sp_nb[nd + 1]++;
        if (getenv("SALMON_DF_DBG")) {
            fprintf(stderr, "[r] p0=%d nd=%d j=%d dr=", p0, nd, j);
            for (int i = 0; i < nd; i++) fprintf(stderr, "%d,", dr[i]);
            fprintf(stderr, " nx=%d\n", nx);
        }
        // 送出 dr[0 … j − 1]、nx。在第 i 個停下：模型只該處理 last 與前 i 個（停止 token 不餵、送出的最後一個不餵）
        for (int i = 0; i <= j && fin < 0; i++) {
            const int32_t t = i < j ? dr[i] : nx;
            if (is_stop(g, t)) fin = SM_FIN_STOP;
            else {
                seq[ns++] = t;
                ++*got;
                if (cb && !cb(ctx, t)) fin = SM_FIN_CALLBACK;
                else if (*got >= n) fin = SM_FIN_LENGTH;
            }
            if (fin >= 0 && !trim(E, S, p0, i + 1)) fin = SM_FIN_ERROR;
        }
        last = nx;
        if (fin < 0 && g->yield && *g->yield) fin = SM_FIN_YIELD; // 這一輪的 token 都送出了：模型處理到 nx 之前
    }
done:
    if (!eng_spec_commit(E, S) && fin != SM_FIN_ERROR) fin = SM_FIN_ERROR;
    if (spdump) {
        fprintf(spdump, "S %d", np);
        for (int i = np; i < ns; i++) fprintf(spdump, " %d", seq[i]);
        fprintf(spdump, "\n");
        fclose(spdump);
    }
    if (sstat && st->rounds) {
        fprintf(stderr, "[stats] %d 輪、生成 %d、每輪平均 %.2f 個 token\n", st->rounds, *got, (double)*got / st->rounds);
        for (int k = 0; k < 2; k++) {
            if (!ss_n[k]) continue;
            fprintf(stderr, "[stats] %s：%d 輪，平均猜 %.2f、接受 %.2f；接受數分布", k ? "後綴" : "DFlash2", ss_n[k], (double)ss_nd[k] / ss_n[k],
                    (double)ss_acc[k] / ss_n[k]);
            for (int i = 0; i < VB; i++) fprintf(stderr, " %d:%d", i, ss_j[k][i]);
            fprintf(stderr, "\n");
        }
        if (ss_skip) fprintf(stderr, "[stats] 照抄省掉猜測 %d 輪、補猜 %d 輪（補猜每次 %.2f ms）\n", ss_skip, ss_lazy, ss_lazy ? ss_lazy_ms / ss_lazy : 0.0);
        fprintf(stderr, "[stats] 各 NB 每輪 GPU ms：");
        for (int i = 2; i <= VB; i++)
            if (sp_nb[i]) fprintf(stderr, " %d:%.2f(%d)", i, ss_gnb[i] / sp_nb[i], sp_nb[i]);
        fprintf(stderr, "\n");
    }
    free(seq);
    return fin;
}

// ---------------------------------------------------------------- 離線測試（同 v1.8.0 sm_engine_df_test）
static uint16_t f2h(float f) { // FP32 → FP16（就近捨入）
    _Float16 h = (_Float16)f;
    uint16_t u;
    memcpy(&u, &h, 2);
    return u;
}

int eng_df_test(eng_df *D, eng *E, const float *feats, const int32_t *toks, int n, int npr) {
    if (D->mtp) { fprintf(stderr, "df_test：drafter 是 MTP（SALMON_DRAFT=dflash2 才是 DFlash2）\n"); return 1; }
    enum { W = KDRAFT_TAPW, R = KDRAFT_BLOCK };
    uint16_t *tp = malloc((size_t)R * W * 2);
    uint16_t *tb = kdraft_tap_buf(D->kd);
    FILE *dumpf = getenv("SALMON_DF_DUMP") ? fopen(getenv("SALMON_DF_DUMP"), "wb") : NULL; // 每塊寫 path、prob（逐位元比對用）
    kdraft_set(D->kd, E->s, 0, 0, 0);
    int done = 0;
    long acc = 0, cnt = 0;
    double gms = 0;
    for (int s = npr; s + KDRAFT_BLOCK < n; s++) {
        while (done < s) { // 上下文補到 s − 1
            const int r = s - done < R ? s - done : R;
            for (int i = 0; i < r; i++)
                for (int j = 0; j < W; j++) tp[(size_t)i * W + j] = f2h(feats[(size_t)(done + i) * W + j]);
            if (cudaMemcpyAsync(tb, tp, (size_t)r * W * 2, cudaMemcpyHostToDevice, E->s) != cudaSuccess || kdraft_ctx(D->kd, E->s, 0, r, NULL, done) ||
                !eng_sync(E)) {
                fprintf(stderr, "df_test：上下文失敗\n");
                free(tp);
                return 1;
            }
            done += r;
        }
        cudaEventRecord(D->ev[0], E->s);
        if (kdraft_set(D->kd, E->s, s, toks[s], -1) || kdraft_draft(D->kd, E->s)) { fprintf(stderr, "df_test：猜測失敗\n"); free(tp); return 1; }
        cudaEventRecord(D->ev[1], E->s);
        cudaMemcpyAsync(D->hst, D->dst, sizeof(kdraft_state), cudaMemcpyDeviceToHost, E->s);
        if (!eng_sync(E)) { free(tp); return 1; }
        float ms = 0;
        cudaEventElapsedTime(&ms, D->ev[0], D->ev[1]);
        gms += ms;
        if (dumpf) { fwrite(D->hst->path, 4, KDRAFT_ND, dumpf); fwrite(D->hst->prob, 4, KDRAFT_ND, dumpf); }
        int k = 0;
        while (k < KDRAFT_ND && D->hst->path[k] == toks[s + 1 + k]) k++;
        acc += k;
        cnt++;
        if (getenv("SALMON_DF_N") && cnt >= atoi(getenv("SALMON_DF_N"))) break;
    }
    if (dumpf) fclose(dumpf);
    free(tp);
    D->slot = -1; // 環狀 KV 被測試蓋過
    printf("DFlash2（GPU）：%ld 塊，平均猜中 %.2f 個（最多 %d），每塊 GPU %.2f ms\n", cnt, cnt ? (double)acc / cnt : 0.0, KDRAFT_ND, cnt ? gms / cnt : 0.0);
    return 0;
}

#else // !SM_SPEC_QWEN38：Qwen4 的 MTP 推測解碼（drafter 是 Strata 官方 MTP.strata，eng_mtp4.c）
// 一輪（同一個 stream，CPU 只等一次；同 Strata q4-lite 的 SpecDecoder::decode + Q4Mtp::spec_enqueue_wait）：
//   eng_fwd_async（驗證 [last, d1 … dn]：遞迴狀態不寫回，開頭重放上一輪接受的步數；之後的 hook 把這幾列寫進 MTP 的 KV）
//   → kops_spec_accept（greedy = 逐一比 argmax）→ eng_mtp4_round（取驗證的第 j 列猜下一輪的 d1，再連續猜到 dK；一個 graph）
//   → 讀回 [j, 下一個 token, 猜測, 機率]
// 每輪最多猜幾個：SALMON_MTP_K（預設 3，上限 MTP4_KMAX）；SALMON_MTP_CONF（預設 0.4；0 = 固定猜 K 個）：依 draft head 的 top-1 機率累乘，
// 低於它就截短（至少 1 個）。GB10 實測（bench.py short，decode tok/s，code / prose）：K=2 固定 98.3 / 74.2（Strata 官方 --spec 2 是 88.0 / 68.4）、
// K=3 固定 103.4 / 75.7、K=3 + 0.4 103.1 / 77.0、K=4 + 0.4 106.7 / 72.4。
// 接受太少時自動退回一般 decode（adapt_*；SALMON_MTP_ADAPT=0 一直開）。bench.py short + 中文（zh：中文筆記與問題；zhq：英文筆記、中文問題），
// decode tok/s，code / prose / zh / zhq：不推測 55.4 / 54.2 / 55.8 / 55.6、一直開 102.1 / 76.2 / 44.9 / 51.3、自動退回 102.2 / 76.8 / 55.4 / 55.3
// （zh、zhq 與不推測交替各量兩次：不推測 55.7 / 55.5，輸出全部相同）。
// SALMON_NO_MTP：不推測。greedy 的接受判定本身無損，驗證的 attention 又逐列算（n 列一起算時 kops_attn 的段數 nch 依 MT = ⌈8n / 16⌉ 各自取、
// 每段長 ⌈U / nch⌉ 個區塊，U 是 n 個 token 的區塊聯集，捨入與逐 token decode 不同，near-tie 處 argmax 會翻轉），一直開時 bench code、
// prose、zh、zhq 的輸出與不推測逐字相同。
#include "eng_spec.h"
#include "eng_mtp4.h"
#include "eng_util.h"
#include "plat.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// 並發（eng_spec_par）時每個 slot 的猜測：上一輪 MTP 猜的 dr / pr，在 slot 的位置是 pos 時有效
typedef struct {
    int32_t dr[MTP4_KMAX];
    float pr[MTP4_KMAX];
    int nd, pos;
    int p0, n; // 上一輪：第 0 列的位置、產生的 token 數（eng_spec_par_keep）
} pslot;

// draft head 的 top-1 機率不是猜中率：GB10、2e4b34c 上固定深度驗證全部 draft 時，tests/par_prompts.sh 的 64 個 prompt 在 0.75 只中 0.39、
// 0.93 中 0.61，serve 的 bench.py concurrent prompt 在 0.73 中 0.57、0.93 中 0.80（內容不同差很多，一張固定的表不行）。
// 所以並發時依機率分格記實際的猜中率（每輪更新，衰減 HIT_DECAY），par_depth 用它當猜中率。第 t 個 draft 的猜中率是「前面都接受時
// 它對不對」：驗證到的看接受了沒；前面驗證的全部接受時，這輪最後產生的 token 就是第一個沒驗證的 draft 的答案，所以它也算。
// 因此每一格都會被量到（不會因為估太低就永遠不驗、學不到），而且只用到前面都接受的樣本、沒有偏差。
// 第 1 個與之後的分開記：同一個機率，之後的猜中率低很多（serve 的 prompt 在 0.93 是 0.86 對 0.76、0.97 是 0.92 對 0.83），混在一起會
// 高估之後的、低估第 1 個。起點 HIT0 是上面兩種 prompt 實測的平均（HIT_N0 個虛擬樣本）。格：0.05 寬 20 格，0.95 以上再分
// 0.95–0.99、0.99–0.999、≥ 0.999
enum { HIT_NB = 23 };
static const float HIT_N0 = 4.f, HIT_DECAY = 0.995f, LAM_DECAY = 0.95f, SKIP_DECAY = 0.99f;
static const float HIT0[2][HIT_NB] = {
    {0.00f, 0.00f, 0.01f, 0.02f, 0.03f, 0.03f, 0.05f, 0.09f, 0.25f, 0.31f, 0.38f, 0.41f,
     0.42f, 0.44f, 0.48f, 0.58f, 0.61f, 0.68f, 0.74f, 0.74f, 0.84f, 0.92f, 0.99f},
    {0.00f, 0.00f, 0.02f, 0.02f, 0.04f, 0.07f, 0.07f, 0.09f, 0.11f, 0.30f, 0.38f, 0.45f,
     0.45f, 0.45f, 0.50f, 0.53f, 0.54f, 0.64f, 0.67f, 0.67f, 0.76f, 0.91f, 0.99f}};
static int hit_bin(float p) {
    if (p >= 0.999f) return 22;
    if (p >= 0.99f) return 21;
    if (p >= 0.95f) return 20;
    const int g = (int)(p * 20.f);
    return g < 0 ? 0 : g > 19 ? 19 : g;
}

static void par_prof(const eng_df *D);
typedef struct par_cf par_cf;
struct eng_df {
    eng_mtp4 *m;
    const par_cf *pc;   // 並發的成本係數（Ultra / GGUF）
    int rmax, fix;      // 並發一輪最多驗證幾列（SALMON_PAR_ROWS）；量測用的固定深度（SALMON_PAR_FIX，-1 = 依成本選）
    float conf;
    bool ad;    // 自動退回（SALMON_MTP_ADAPT，預設開）
    float cov0; // prompt 最後 ADAPT_COVN 個 token 的覆蓋率（eng_df_begin；不退回時 1）
    // 這次生成（單一對話）：slot、prompt
    int sid, np;
    const int32_t *prompt;
    pslot *ps; // [E->nslots]
    cudaEvent_t pev[2];
    bool prof;          // SALMON_PAR_PROF
    long long nr, nrow; // 並發推測的輪數、驗證的列數合計（par_prof）
    struct { int n; float mn; double ms; } (*pt)[E_BMAX + 1]; // [B][列數] 的輪數、每輪 GPU ms 的最小值與合計（SALMON_PAR_PROF；前 3 輪不算）
    int pB, pr0[E_BMAX], pn[E_BMAX]; // 上一輪並發：slot 數、各 slot 驗證的第一列、產生幾個（eng_spec_par_row）
    float hn[2][HIT_NB], ha[2][HIT_NB]; // 並發的猜中率：[第 1 個 / 之後的] draft，依機率分格，量到的數與猜中數（指數衰減；見 hit_bin）
    float lc[E_BMAX + 1], lt[E_BMAX + 1]; // 並發 B 個 slot 時每輪的成本（par_cost / par_plain）與產生的 token 數（指數衰減）：λ = lc / lt（ms / token）
    float sg[E_BMAX + 1], sq[E_BMAX + 1], sw[E_BMAX + 1]; // 並發 B 個 slot、手上有猜測的輪：猜測的盈餘 σ（par_depth）的和、平方和、樣本數（指數衰減；見 par_skip）
};

// ---------------------------------------------------------------- 自動退回一般 decode
// MTP 只在每輪接受夠多時划算：猜 nd 個的一輪（驗證 nd + 1 列 + MTP 連猜 K 個）的時間約等於一般 decode 的 be(nd) 個 token。
// 開著時記最近 ADAPT_WIN 輪 (j + 1) − be(nd) 的平均，猜過 ADAPT_NMIN 輪後低於 0 就暫停：之後每輪只驗證 last、不跑 MTP（每個 token
// 的 GPU 時間同一般 decode）。暫停滿 wait 個 token、而且最近的 token 落在 draft head 範圍內（id < eng_mtp4_vocab，預設前 65,536 列；
// 中文多半在外面，猜不到）的比例 ≥ ADAPT_COV 才試探（恢復 MTP）；試探又失敗就把 wait 加倍（到 ADAPT_WMAX），連續開著 ADAPT_NOK 輪
// 後回到 ADAPT_W0。起點：prompt 最後 ADAPT_COVN 個 token 的覆蓋率 < ADAPT_COV 就從暫停開始（wait = 0：輸出轉成英文 / 程式碼就試探）。
// MTP 的 KV 由主模型 forward 之後的 hook 寫（eng_mtp4_feed）。從暫停開始時 prefill 照樣寫：試探時的猜測要看最近的 prompt（GB10：中文提問、
// 回答轉成程式碼的那一輪，不寫時多 11% 的輪數、decode 慢 3%）。暫停的那幾輪不寫（EF_NOMTP；寫的話接受數不變，bench short zh decode 慢 ~1%）。
// GB10 實測（SALMON_SPEC_STATS 的每輪 GPU 時間，以暫停時每個 token 的 18.0 ms 為 1）：驗證 1 … 5 列 18.4、22.0、26.0、28.1、30.5 ms；
// MTP 連猜 K = 2 … 5 個 2.8、4.05、5.4、6.7 ms。bench（decode tok/s）見檔頭的說明。
static const float ADAPT_V[MTP4_KMAX + 1] = {1.02f, 1.22f, 1.44f, 1.56f, 1.69f, 1.83f, 1.97f}; // 驗證 nd + 1 列
static float adapt_be(int nd, int K) { return ADAPT_V[nd] + 0.01f + 0.072f * (float)K; }
enum { ADAPT_WIN = 16, ADAPT_NMIN = 8, ADAPT_NOK = 32, ADAPT_W0 = 32, ADAPT_WMAX = 512, ADAPT_COVN = 64 };
static const float ADAPT_COV = 0.6f, ADAPT_CA = 1.f / 32;

typedef struct {
    bool on;        // MTP 開著
    int nr;         // 這段開著、猜過（nd ≥ 1）的輪數
    float gain;     // 最近 ADAPT_WIN 輪 (j + 1) − be(nd) 的平均（前幾輪是累計平均，之後是 EMA）
    int wait, back; // 暫停時：還要幾個 token 才試探；下次暫停的長度
    float cov;      // 最近 token 的覆蓋率（EMA）
    int pr, np;     // 統計：暫停時的輪數、暫停次數
} adapt;

static void adapt_init(adapt *A, float cov0) {
    *A = (adapt){.back = ADAPT_W0, .cov = cov0};
    A->on = cov0 >= ADAPT_COV;
}
static void adapt_tok(adapt *A, int32_t t, int V) { A->cov += ADAPT_CA * ((t < V ? 1.f : 0.f) - A->cov); }
// 一輪之後：nd 個猜測、接受 j 個
static void adapt_round(adapt *A, int nd, int j, int K) {
    if (!A->on) {
        A->wait -= j + 1;
        if (A->wait <= 0 && A->cov >= ADAPT_COV) { A->on = true; A->nr = 0; A->gain = 0; }
        return;
    }
    if (nd < 1) return; // 試探的第一輪（還沒有猜測）
    ++A->nr;
    A->gain += ((float)(j + 1) - adapt_be(nd, K) - A->gain) / (float)(A->nr < ADAPT_WIN ? A->nr : ADAPT_WIN);
    if (A->nr == ADAPT_NOK) A->back = ADAPT_W0;
    if (A->nr >= ADAPT_NMIN && A->gain < 0) {
        A->on = false;
        A->np++;
        A->wait = A->back;
        A->back = A->back * 2 < ADAPT_WMAX ? A->back * 2 : ADAPT_WMAX;
    }
}

static void par_open(eng_df *D, const eng *E);
eng_df *eng_df_open(eng *E, char *err, size_t errlen) {
    if (errlen) err[0] = 0;
    if (getenv("SALMON_NO_MTP")) return NULL;
    const int K = getenv("SALMON_MTP_K") ? atoi(getenv("SALMON_MTP_K")) : 3;
    const double t0 = sm_now();
    eng_mtp4 *M = eng_mtp4_open(E, K, err, errlen);
    if (!M) return NULL;
    eng_df *D = calloc(1, sizeof *D);
    D->m = M;
    D->conf = getenv("SALMON_MTP_CONF") ? (float)atof(getenv("SALMON_MTP_CONF")) : 0.4f;
    eng_mtp4_conf(M, D->conf);
    D->ad = !getenv("SALMON_MTP_ADAPT") || atoi(getenv("SALMON_MTP_ADAPT"));
    D->ps = calloc((size_t)E->nslots, sizeof(pslot));
    D->prof = getenv("SALMON_PAR_PROF") != NULL;
    if (D->prof) D->pt = calloc(E_BMAX + 1, sizeof *D->pt);
    par_open(D, E);
    for (int t = 0; t < 2; t++)
        for (int g = 0; g < HIT_NB; g++) D->hn[t][g] = HIT_N0, D->ha[t][g] = HIT_N0 * HIT0[t][g];
    cudaEventCreate(&D->pev[0]);
    cudaEventCreate(&D->pev[1]);
    const size_t b = eng_mtp4_bytes(M);
    E->mtp = eng_mtp4_feed; // 主模型每次 forward 之後寫 MTP 的 KV
    E->mtp_ctx = M;
    fprintf(stderr, "[engine] MTP drafter：每輪猜 %d 個%s，KV + 工作區 %.2f GB，%.2f 秒\n", eng_mtp4_k(M), D->conf > 0 ? "（依機率截短）" : "", b / 1e9,
            sm_now() - t0);
    return D;
}
void eng_df_close(eng_df *D) {
    if (!D) return;
    if (D->prof) par_prof(D);
    for (int b = 1; D->pt && b <= E_BMAX; b++)
        for (int r = b; r <= E_BMAX; r++)
            if (D->pt[b][r].n) fprintf(stderr, "[cost] B %d R %d n %d ms %.3f min %.3f\n", b, r, D->pt[b][r].n, D->pt[b][r].ms / D->pt[b][r].n, D->pt[b][r].mn);
    free(D->pt);
    eng_mtp4_close(D->m);
    for (int i = 0; i < 2; i++) if (D->pev[i]) cudaEventDestroy(D->pev[i]);
    free(D->ps);
    free(D);
}
size_t eng_df_bytes(const eng_df *D) { return eng_mtp4_bytes(D->m); }
const char *eng_df_name(const eng_df *D) { (void)D; return "MTP"; }
void eng_df_begin(eng_df *D, eng *E, eng_slot *S, const int32_t *prompt, int start, int np, int common) {
    (void)E; (void)start; (void)common; // MTP 的 KV 在 start 之前的位置是這個 slot 舊的內容（可能是別的對話的）：只影響猜中率。
    // GB10 實測影響很小：4,864 個 token 的前綴從別的 slot 複製（xs_copy）、這裡的 MTP KV 全是 0 時，之後單獨 decode 的 ~285 個 token 107 輪（全部重算的 109 輪）
    D->sid = S->id;
    D->prompt = prompt;
    D->np = np;
    const int V = eng_mtp4_vocab(D->m), n0 = np > ADAPT_COVN ? np - ADAPT_COVN : 0;
    int c = 0;
    for (int i = n0; i < np; i++) c += prompt[i] >= 0 && prompt[i] < V; // 圖片位置（虛擬 id，負數）不算
    D->cov0 = D->ad && np > n0 ? (float)c / (float)(np - n0) : 1.f;
}
void eng_df_reset(eng_df *D, int sid) {
    if (D) eng_mtp4_reset(D->m, sid);
}
size_t eng_df_slot_bytes(const eng_df *D, int sid) { return D ? eng_mtp4_slot_bytes(D->m, sid) : 0; }
void eng_df_slot_free(eng_df *D, int sid) {
    if (D) eng_mtp4_slot_free(D->m, sid);
}
size_t eng_df_kv_bytes(const eng_df *D, int ntok) { return D ? eng_mtp4_kv_bytes(D->m, ntok) : 0; }
void eng_df_tap(eng_df *D, eng *E) { (void)D; (void)E; }
void eng_df_end(eng_df *D, eng *E) {
    (void)E;
    D->prompt = NULL;
    D->np = 0;
}

// 待重放的步數改成 keep（< j + 1）：送出途中停下時，狀態停在送出的最後一個 token 之前（同 decode）
static bool trim(eng *E, eng_slot *S, int p0, int keep) {
    if (keep >= S->spJ) return true;
    const int32_t J = keep, pos = p0 + keep;
    cudaError_t c = cudaMemcpyAsync(&S->sp->J, &J, 4, cudaMemcpyHostToDevice, E->s);
    if (c == cudaSuccess) c = cudaMemcpyAsync(S->pos_d, &pos, 4, cudaMemcpyHostToDevice, E->s);
    if (c != cudaSuccess) return eng_fail("trim：%s", cudaGetErrorString(c));
    if (!eng_sync(E)) return false;
    S->spJ = keep;
    S->pos = S->vlen = pos;
    return true;
}

int eng_spec_gen(eng_df *D, eng *E, eng_slot *S, int np, const int32_t *prompt, int32_t first, const sm_gen *g, sm_tok_cb cb, void *ctx,
                 sm_gen_stats *st, int *got, unsigned long long *rng) {
    (void)prompt;
    eng_mtp4 *M = D->m;
    const int K = eng_mtp4_k(M);
    const mtp4_rep *R = eng_mtp4_rep(M);
    const kops_gen kg = {g->temperature, g->top_p, g->top_k};
    const bool sstat = getenv("SALMON_SPEC_STATS") != NULL;
    int ss_j[MTP4_KMAX + 1] = {0}, ss_nd[MTP4_KMAX + 1] = {0};
    double ss_vms[MTP4_KMAX + 1] = {0}, ss_mms[MTP4_KMAX + 1] = {0}, ss_pms = 0; // 依猜測數分的驗證、MTP GPU 時間；暫停時每輪（SALMON_SPEC_STATS）
    cudaEvent_t ev[3] = {0};
    if (sstat) for (int i = 0; i < 3; i++) cudaEventCreate(&ev[i]);
    int32_t last = first, dr[MTP4_KMAX] = {0};
    float pr[MTP4_KMAX] = {0};
    int fin = -1, have = 0;
    bool ok;
    const int V = eng_mtp4_vocab(M);
    const bool ad = D->ad;
    adapt A;
    adapt_init(&A, D->cov0);
    adapt_tok(&A, first, V);
    if (cudaMemcpyAsync(S->rng_d, rng, 8, cudaMemcpyHostToDevice, E->s) != cudaSuccess) { eng_fail("rng"); fin = SM_FIN_ERROR; goto done; }
    if (!eng_pf_mtp_flush(E)) { fin = SM_FIN_ERROR; goto done; } // prompt 最後一段延後的 MTP KV（第一輪的猜測要讀）
    if (A.on && eng_mtp4_start(M, E, S, first, np, &ok)) { // 第一輪的猜測：位置 np − 1 的列（token = first）
        if (!eng_mtp4_report(M, E, 1) || !eng_sync(E)) { fin = SM_FIN_ERROR; goto done; }
        memcpy(dr, R->dr, sizeof dr);
        memcpy(pr, R->pr, sizeof pr);
        have = 1;
    } else if (A.on && !ok) { fin = SM_FIN_ERROR; goto done; }
    while (fin < 0) {
        const int p0 = S->pos;
        if (p0 + MTP4_KMAX + 3 >= E->max_ctx) { fin = SM_FIN_CTX; break; }
        int nd = have && A.on ? K : 0;
        if (nd && D->conf > 0) { // 依 top-1 機率累乘截短（至少 1 個）
            float cum = 1;
            nd = 0;
            while (nd < K && cum * pr[nd] >= D->conf) cum *= pr[nd++];
            if (nd < 1) nd = 1;
        }
        E->in_tok[0] = last;
        memcpy(E->in_tok + 1, dr, sizeof(int32_t) * (size_t)nd);
        eng_seq q = {S, nd + 1, 0};
        if (sstat) cudaEventRecord(ev[0], E->s);
        const bool mtp = A.on; // 這輪跑 MTP（暫停時只驗證 last，j 一定是 0）
        if (!eng_fwd_async(E, &q, 1, EF_VERIFY | (mtp ? 0 : EF_NOMTP))) { fin = SM_FIN_ERROR; break; }
        const int e = kops_spec_accept(E->s, nd, E->logits, E_V, E_V, E->tok_d + 1, kg, S->rng_d, S->sp, mtp ? eng_mtp4_jn(M) : E->jn_d, S->pos_d,
                                       S->hist_d, E->spws);
        if (e) { eng_fail("kops_spec_accept：%s", kops_err_str(e)); fin = SM_FIN_ERROR; break; }
        if (sstat) cudaEventRecord(ev[1], E->s);
        const mtp4_row row = {0, nd + 1};
        if (mtp ? !eng_mtp4_round(M, E, 1, &S, &row) || !eng_mtp4_report(M, E, 1)
                : cudaMemcpyAsync(E->jn_h, E->jn_d, 8, cudaMemcpyDeviceToHost, E->s) != cudaSuccess) { fin = SM_FIN_ERROR; break; }
        if (sstat) cudaEventRecord(ev[2], E->s);
        if (!eng_sync(E)) { fin = SM_FIN_ERROR; break; }
        if (sstat) {
            float a = 0, b = 0;
            cudaEventElapsedTime(&a, ev[0], ev[1]);
            cudaEventElapsedTime(&b, ev[1], ev[2]);
            if (mtp) { ss_vms[nd] += a; ss_mms[nd] += b; }
            else ss_pms += a + b;
        }
        S->spJ = 0; // 驗證的開頭重放過了
        bool bad = false;
        for (int t = 0; t <= nd; t++) bad |= E->bad_h[t] != 0;
        if (bad) { S->bad = true; fin = SM_FIN_ERROR; break; }
        const int j = mtp ? R->j : E->jn_h[0];
        const int32_t nx = mtp ? R->next : E->jn_h[1];
        int32_t win[MTP4_KMAX];
        memcpy(win, dr, sizeof win);
        if (mtp) {
            memcpy(dr, R->dr, sizeof dr);
            memcpy(pr, R->pr, sizeof pr);
        }
        have = mtp;
        for (int t = 0; t <= j; t++) S->hist[p0 + 2 + t] = E->in_tok[t];
        S->pos = S->vlen = p0 + j + 1;
        S->exact = -1;
        S->spJ = j + 1;
        st->rounds++;
        st->accepted += j;
        if (sstat && mtp) { ss_j[j]++; ss_nd[nd]++; }
        A.pr += !mtp;
        for (int t = 0; t < j; t++) adapt_tok(&A, win[t], V);
        adapt_tok(&A, nx, V);
        if (ad) adapt_round(&A, nd, j, K);
        if (getenv("SALMON_DF_DBG")) fprintf(stderr, "[r] p0=%d nd=%d j=%d nx=%d%s gain=%.2f cov=%.2f\n", p0, nd, j, nx, mtp ? "" : " (暫停)", A.gain, A.cov);
        // 送出 win[0 … j − 1]、nx。在第 i 個停下：模型只該處理 last 與前 i 個（停止 token 不餵、送出的最後一個不餵）
        for (int i = 0; i <= j && fin < 0; i++) {
            const int32_t t = i < j ? win[i] : nx;
            if (is_stop(g, t)) fin = SM_FIN_STOP;
            else {
                ++*got;
                if (cb && !cb(ctx, t)) fin = SM_FIN_CALLBACK;
                else if (*got >= g->max_tokens) fin = SM_FIN_LENGTH;
            }
            if (fin >= 0 && !trim(E, S, p0, i + 1)) fin = SM_FIN_ERROR;
        }
        last = nx;
        if (fin < 0 && g->yield && *g->yield) fin = SM_FIN_YIELD;
    }
done:
    if (!eng_spec_commit(E, S) && fin != SM_FIN_ERROR) fin = SM_FIN_ERROR;
    if (sstat && st->rounds) {
        const int mr = st->rounds - A.pr, mt = *got - A.pr;
        int ndr = 0;
        for (int i = 0; i <= MTP4_KMAX; i++) ndr += i * ss_nd[i];
        fprintf(stderr, "[stats] MTP：%d 輪、生成 %d；開著 %d 輪、%d 個 token、每輪 %.2f 個、接受率 %.3f；暫停 %d 次、%d 輪；接受數分布", st->rounds, *got,
                mr, mt, mr ? (double)mt / mr : 0., ndr ? (double)st->accepted / ndr : 0., A.np, A.pr);
        for (int i = 0; i <= MTP4_KMAX; i++) fprintf(stderr, " %d:%d", i, ss_j[i]);
        fprintf(stderr, "；每輪 GPU（猜測數:輪數 驗證+接受/MTP ms）");
        for (int i = 0; i <= MTP4_KMAX; i++)
            if (ss_nd[i]) fprintf(stderr, " %d:%d %.2f/%.2f", i, ss_nd[i], ss_vms[i] / ss_nd[i], ss_mms[i] / ss_nd[i]);
        if (A.pr) fprintf(stderr, "；暫停時每輪 %.2f ms", ss_pms / A.pr);
        fprintf(stderr, "\n");
    }
    for (int i = 0; i < 3; i++) if (ev[i]) cudaEventDestroy(ev[i]);
    return fin;
}
// ---------------------------------------------------------------- 並發：B 個 slot 一起推測解碼（eng_spec.h 的 eng_spec_par）
// 一輪：各 slot 依上一輪 MTP 的猜測決定這輪驗證幾個（深度見 par_depth）→ 一次 forward 驗證全部（EF_VERIFY，多個 slot；hook 寫 MTP 的 KV）
// → 每個 slot 一次 kops_spec_accept（裝置上）→ eng_mtp4_round（各 slot 從第 j 列猜下一輪）→ 讀回、CPU 只等一次。
// 驗證的每一列與一起 decode 的那一列逐位元相同（slot 數不限）：dense（含 lm_head）的 kq_gemm_qx 每列只跟 (N, K) 有關，
// routed MoE（kq_sxmoe）每格只跟這格的輸入有關，HC（kops_hcf）每個 token 的結果與列數無關（見 eng_core.c 的 hc）。
// ≤ 8 個 slot 時不選 tensor core：它與單獨跑的 greedy 在較長的生成裡會在 top-2 差 0.3 的地方分岔，過不了門檻。
// 一輪的 GPU 時間（ms，GB10 實測擬合：2e4b34c 的 decode 路徑，64 個不同的 prompt；固定深度 0 … 3（B = 2 … 64）與前 x 個 slot 各多驗 1 個
// （B = 32 … 64），49 點兩輪平均，誤差 mean 1.1%、max 4.8%（B = 2、R = 2））。B 個 slot、驗證 R 列 + MTP 吃 R 列並連續猜：
// 固定 + 每 slot + 讀到的 expert 數 + 每列。expert 數用 256 (1 − (1 − 16/256)^Rx)：16/256 與 Rx = B + 0.55 (R − B)（draft 列多半跟本列
// 選同一批 expert）是擬合出來的形狀參數。所有列數走同一個 int8 定義（941f19e、1d09deb、fd4ade2），不再分 ≤ 8 / > 8 兩段。
// 驗證改走多序列的 kernel 之後，這組係數在新路徑上平均高估 9.9%（max 17.9%）；照新路徑重擬合（49 點 mean 1.2%）在 SALMON_PARM 量起來
// B ≤ 48 持平（±0.7%）、B = 64 慢 1.7%（B = 64 落在推測與一起 decode 打平的邊緣，改成反覆重新開始推測），所以沿用
// 係數依模型分兩組（eng_df.pc，依 E->gguf）：上面的擬合都是 Ultra。GGUF 那組 2026-12-26 擬合（一輪最多 128 列，57 點，平均誤差 1.7%、max 5.4%；
// 以前用 Ultra 的值，平均低估 8.9%）。量測步驟見 docs/GGUF_QWEN4.md 的 Concurrent MTP cost model and rows per round
struct par_cf {
    float c0, cb, ce, cr, rx; // 推測的一輪：固定、每 slot、每個讀到的 expert、每列；draft 列算幾個本列（expert 數）
    float p0, pb, pe;         // 一起 decode 一步：固定、每 slot、每個讀到的 expert
};
static const par_cf PAR_ULTRA = {16.1f, 1.043f, 0.1937f, 0.905f, 0.55f, 11.81f, 1.427f, 0.1883f};
static const par_cf PAR_GGUF = {16.4141f, 0.8369f, 0.2465f, 1.0061f, 0.51f, 12.8775f, 1.4725f, 0.2302f};
static float par_cost(const par_cf *c, int B, int R) {
    const float rx = (float)B + c->rx * (float)(R - B);
    return c->c0 + c->cb * B + c->ce * (float)E_E * (1.f - powf(1.f - 16.f / E_E, rx)) + c->cr * R;
}

// 不推測的一輪：一起 decode 一步（sm_engine_par_decode：多序列的 kernel、graph；hook 照寫 MTP 的 KV）的 GPU 時間（ms，GB10 實測擬合：dcec8b9 的
// SALMON_PAR，tests/par_prompts.sh 的前 B 個 prompt 各 128 個 token，B = 1 … 64 共 11 點，誤差 max 1.6%；形狀同 par_cost）。
// 並發 MTP 深度 0 的一輪（par_cost(B, B)）比它多：draft head（B = 8 … 64：6.1 … 10.8 ms）與驗證的 forward 本身（驗證走多序列的 kernel
// 之後剩 hook、待重放緩衝區、沒有 graph：1.0 … 2.1 ms；之前每個 slot 各自 launch 時 3.6 … 23.2 ms）
static float par_plain(const par_cf *c, int B) { return c->p0 + c->pb * B + c->pe * (float)E_E * (1.f - powf(1.f - 16.f / E_E, (float)B)); }

// 並發的設定。一輪的列數上限預設是這個 build 的上限（E_BMAX）；SALMON_PAR_ROWS 可以改小
static void par_open(eng_df *D, const eng *E) {
    D->pc = E->gguf ? &PAR_GGUF : &PAR_ULTRA;
    D->rmax = getenv("SALMON_PAR_ROWS") ? atoi(getenv("SALMON_PAR_ROWS")) : E_BMAX;
    if (D->rmax < 1 || D->rmax > E_BMAX) {
        fprintf(stderr, "[engine] SALMON_PAR_ROWS=%d 超出這個 build 的範圍（1 … %d）：用 %d\n", D->rmax, E_BMAX, E_BMAX);
        D->rmax = E_BMAX;
    }
    D->fix = getenv("SALMON_PAR_FIX") ? atoi(getenv("SALMON_PAR_FIX")) : -1;
}

// 深度：讓整體吞吐最大。slot i 猜 n 個時期望產生 1 + Σ_{k≤n} Π_{m≤k} q[m] 個（q = 這格的實際猜中率，見 hit_bin），所以先猜整體期望增加最多的
// （每個 slot 依序；最多 K 個，SALMON_MTP_K），猜 X 個（X = 0 … eng_df.rmax − B；SALMON_PAR_ROWS）裡選「期望 token 數 × λ − 成本」最大的：
// 多驗的列只要每個期望 token 的邊際成本低於目前整體的每 token 成本 λ（同樣 B 的最近幾輪，lc / lt）就划算（每輪各自取「token ÷ 成本」最大，門檻是這輪自己的比值，
// 不是整體的）。同樣 B 還沒跑過時用這輪的比值。成本見 par_cost。
// SALMON_PAR_FIX=d（量測用）：不看成本，每個 slot 猜 d 個（列數上限不夠時照同樣的順序取到滿）
static float par_depth(const eng_df *D, int K, const pslot *const *ps, int B, eng_slot *const *sv, int *nd) {
    float a[E_BMAX][MTP4_KMAX];
    int mx[E_BMAX], at[E_BMAX], pick[E_BMAX];
    for (int i = 0; i < B; i++) {
        const pslot *P = ps[i];
        mx[i] = P->nd > 0 && P->pos == sv[i]->pos ? (P->nd < K ? P->nd : K) : 0;
        if (D->fix >= 0 && mx[i] > D->fix) mx[i] = D->fix;
        float c = 1;
        for (int k = 0; k < mx[i]; k++) {
            const int g = hit_bin(P->pr[k]);
            a[i][k] = c *= D->ha[k > 0][g] / D->hn[k > 0][g];
        }
        nd[i] = at[i] = 0;
    }
    const float lam = D->lt[B] > 0 ? D->lc[B] / D->lt[B] : 0;
    float gain = (float)B, best = lam > 0 ? gain * lam - par_cost(D->pc, B, B) : gain / par_cost(D->pc, B, B);
    int bx = 0;
    for (int x = 0; B + x < D->rmax; x++) {
        int b = -1;
        for (int i = 0; i < B; i++) if (at[i] < mx[i] && (b < 0 || a[i][at[i]] > a[b][at[b]])) b = i;
        if (b < 0) break;
        gain += a[b][at[b]++];
        pick[x] = b;
        const float r = lam > 0 ? gain * lam - par_cost(D->pc, B, B + x + 1) : gain / par_cost(D->pc, B, B + x + 1);
        if (r > best || D->fix >= 0) { best = r; bx = x + 1; }
    }
    for (int x = 0; x < bx; x++) nd[pick[x]]++;
    int has = 0;
    for (int i = 0; i < B; i++) has |= mx[i];
    return lam > 0 && has ? best - ((float)B * lam - par_cost(D->pc, B, B)) : -1.f;
}

// 這輪整輪不推測（不驗證猜測、不跑 draft head，改成一起 decode 一步：eng_spec_par 回傳 1）嗎。推測的一輪比一起 decode 多 h(B) =
// par_cost(B, B) − par_plain(B)（draft head + 驗證路徑；見 par_plain），換來下一輪手上的猜測；手上的猜測值多少 = 那一輪 par_depth 的最佳值
// 減深度 0 的值（σ，同一個 λ 準則：期望 token × λ − 成本），所以整輪不推測划算 ⇔ σ 的期望 < h(B)。σ 依 B 分開記（λ、成本都跟 B 有關），
// 只在手上有猜測的輪有樣本。樣本少（< 2）或不確定時推測：σ 的平均 + 2 倍標準誤 < h 才不推測。不推測的輪沒有猜測、量不到 σ：樣本照
// SKIP_DECAY 淡出（平均不變、標準誤變大），差距越小越早回來推測一輪（深度 0，跑 draft head）、下一輪手上有猜測再量一次。
// GB10、dcec8b9：tests/par_prompts.sh 的 64 個 prompt 在 B = 64 時 σ ≈ 13–16、h ≈ 39 → 不推測；B = 48 σ ≈ 36、h ≈ 31，B ≤ 32 σ 是 h 的 2 倍以上
static bool par_skip(const eng_df *D, int B) {
    const float w = D->sw[B];
    if (w < 2.f || D->fix >= 0) return false;
    const float m = D->sg[B] / w, v = D->sq[B] / w - m * m;
    return m + 2.f * sqrtf((v > 0 ? v : 0) / w) < par_cost(D->pc, B, B) - par_plain(D->pc, B);
}

// SALMON_PAR_PROF：並發推測的輪數、每輪平均驗證列數、猜測的 graph（每 50 輪與關閉時；關閉時另印每個 (B, 列數) 的 GPU ms，擬合 par_cf 用）
static void par_prof(const eng_df *D) {
    fprintf(stderr, "[spec] 並發推測 %lld 輪，平均每輪驗證 %.1f 列\n", D->nr, D->nr ? (double)D->nrow / D->nr : 0.);
    eng_mtp4_prof(D->m);
}

int eng_spec_par(eng_df *D, eng *E, eng_slot *const *sv, const int32_t *last, int B, const kops_gen *kg, uint64_t *rng, int32_t (*out)[8],
                 int *nout, double *gpu_ms) {
    eng_mtp4 *M = D->m;
    if (B < 1 || B > E_BMAX) { eng_fail("並發 MTP：B = %d", B); return -1; }
    int nd[E_BMAX];
    const pslot *ps[E_BMAX];
    for (int i = 0; i < B; i++) ps[i] = &D->ps[sv[i]->id];
    const float sig = par_depth(D, eng_mtp4_k(M), ps, B, sv, nd);
    if (sig >= 0) D->sg[B] = D->sg[B] * LAM_DECAY + sig, D->sq[B] = D->sq[B] * LAM_DECAY + sig * sig, D->sw[B] = D->sw[B] * LAM_DECAY + 1.f;
    if (par_skip(D, B)) return 1;
    eng_seq q[E_BMAX];
    mtp4_row rows[E_BMAX];
    int T = 0;
    bool samp = false;
    for (int i = 0; i < B; i++) {
        eng_slot *S = sv[i];
        const pslot *P = &D->ps[S->id];
        if (S->pos + 1 + nd[i] + MTP4_KMAX + 3 >= E->max_ctx) { eng_fail("並發 MTP：slot %d 的 context 滿了", S->id); return -1; }
        q[i] = (eng_seq){S, 1 + nd[i], T};
        rows[i] = (mtp4_row){T, 1 + nd[i]};
        E->in_tok[T] = last[i];
        memcpy(E->in_tok + T + 1, P->dr, sizeof(int32_t) * (size_t)nd[i]);
        T += 1 + nd[i];
        if (kg[i].temperature > 0) {
            samp = true;
            if (cudaMemcpyAsync(S->rng_d, &rng[i], 8, cudaMemcpyHostToDevice, E->s) != cudaSuccess) { eng_fail("rng"); return -1; }
        }
    }
    if (gpu_ms) cudaEventRecord(D->pev[0], E->s);
    if (!eng_fwd_async(E, q, B, EF_VERIFY)) return -1;
    int32_t *jn = eng_mtp4_jn(M);
    for (int i = 0; i < B; i++) {
        eng_slot *S = sv[i];
        const int r0 = rows[i].r0;
        const int e = kops_spec_accept(E->s, nd[i], E->logits + (size_t)r0 * E_V, E_V, E_V, E->tok_d + r0 + 1, kg[i], S->rng_d, S->sp, jn + 2 * i,
                                       S->pos_d, S->hist_d, E->spws);
        if (e) { eng_fail("kops_spec_accept：%s", kops_err_str(e)); return -1; }
    }
    if (!eng_mtp4_round(M, E, B, sv, rows) || !eng_mtp4_report(M, E, B)) return -1;
    if (gpu_ms) cudaEventRecord(D->pev[1], E->s);
    D->nr++;
    D->nrow += T;
    if (D->prof && D->nr % 50 == 0) { par_prof(D); eng_graph_prof(E); }
    if (!eng_sync(E)) return -1;
    if (gpu_ms) {
        float ms = 0;
        cudaEventElapsedTime(&ms, D->pev[0], D->pev[1]);
        *gpu_ms = ms;
        if (D->pt && D->nr > 3) {
            if (!D->pt[B][T].n++ || ms < D->pt[B][T].mn) D->pt[B][T].mn = ms;
            D->pt[B][T].ms += ms;
        }
    }
    const mtp4_rep *R = eng_mtp4_rep(M);
    const int K = eng_mtp4_k(M);
    int ntok = 0;
    D->pB = B;
    for (int i = 0; i < B; i++) {
        eng_slot *S = sv[i];
        pslot *P = &D->ps[S->id];
        D->pr0[i] = rows[i].r0;
        D->pn[i] = 0;
        S->spJ = 0; // 驗證的開頭重放過了
        S->last = sm_now();
        bool bad = false;
        for (int t = 0; t < rows[i].n; t++) bad |= E->bad_h[rows[i].r0 + t] != 0;
        if (bad) { S->bad = true; nout[i] = 0; P->nd = 0; continue; }
        const int j = R[i].j, p0 = S->pos;
        if (P->pos == p0) // 前面都接受的 draft：驗證到的看接受了沒（j > t），第一個沒驗證的（t = nd[i] = j）看這輪最後的 token
            for (int t = 0; t <= j && t < P->nd; t++) {
                const int g = hit_bin(P->pr[t]);
                D->hn[t > 0][g] = D->hn[t > 0][g] * HIT_DECAY + 1.f;
                D->ha[t > 0][g] = D->ha[t > 0][g] * HIT_DECAY + ((t < nd[i] ? j > t : R[i].next == P->dr[t]) ? 1.f : 0.f);
            }
        ntok += j + 1;
        for (int t = 0; t < j; t++) out[i][t] = P->dr[t];
        out[i][j] = R[i].next;
        nout[i] = D->pn[i] = j + 1;
        for (int t = 0; t <= j; t++) S->hist[p0 + 2 + t] = E->in_tok[rows[i].r0 + t];
        S->pos = S->vlen = p0 + j + 1;
        S->exact = -1;
        S->spJ = j + 1;
        memcpy(P->dr, R[i].dr, sizeof P->dr);
        memcpy(P->pr, R[i].pr, sizeof P->pr);
        P->nd = K;
        P->pos = S->pos;
        P->p0 = p0;
        P->n = j + 1;
        if (samp && kg[i].temperature > 0 && cudaMemcpy(&rng[i], S->rng_d, 8, cudaMemcpyDeviceToHost) != cudaSuccess) { eng_fail("rng"); return -1; }
    }
    if (ntok > 0) D->lc[B] = D->lc[B] * LAM_DECAY + par_cost(D->pc, B, T), D->lt[B] = D->lt[B] * LAM_DECAY + (float)ntok;
    return 0;
}

void eng_spec_par_plain(eng_df *D, eng_slot *const *sv, int B, const int *nout) {
    int ntok = 0;
    D->pB = B;
    for (int i = 0; i < B; i++) {
        pslot *P = &D->ps[sv[i]->id];
        P->nd = P->n = 0; // 猜測作廢；這步不必退回（eng_spec_par_keep）
        D->pr0[i] = i;
        D->pn[i] = nout[i];
        ntok += nout[i];
    }
    D->sg[B] *= SKIP_DECAY;
    D->sq[B] *= SKIP_DECAY;
    D->sw[B] *= SKIP_DECAY;
    if (ntok > 0) D->lc[B] = D->lc[B] * LAM_DECAY + par_plain(D->pc, B), D->lt[B] = D->lt[B] * LAM_DECAY + (float)ntok;
}

int eng_spec_par_row(const eng_df *D, int i, int t) { return i >= 0 && i < D->pB && t >= 0 && t < D->pn[i] ? D->pr0[i] + t : -1; }

bool eng_spec_par_keep(eng_df *D, eng *E, eng_slot *S, int keep) {
    pslot *P = &D->ps[S->id];
    if (keep < 1 || keep >= P->n || S->pos != P->p0 + P->n) return true;
    P->nd = 0; // 猜測是接在整輪之後的
    return trim(E, S, P->p0, keep);
}

int eng_df_test(eng_df *D, eng *E, const float *feats, const int32_t *toks, int n, int npr) {
    (void)D; (void)E; (void)feats; (void)toks; (void)n; (void)npr;
    fprintf(stderr, "df_test：Qwen4 的 drafter 是 MTP，沒有離線測試\n");
    return 1;
}
#endif
