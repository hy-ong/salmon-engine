// CUDA engine：各段的時間與讀取量（SALMON_KBENCH / sm_engine_kbench）。
// 每一段單獨 capture 成一個 graph（遮罩 kb_mask 只編碼那一段，40 層全部），連續重播 reps 次取平均；
// 讀取量用權重的實際位元組（routed expert 用每層 8 個的平均），得到每段的 µs / token、GB / token 與有效頻寬。
#include "eng_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static double wq_bytes(const eng_wq *w) { return w->p ? (double)kq_row_bytes(w->t, w->K) * w->N : 0; }

static double time_graph(eng *E, eng_slot *S, int T, unsigned mask, int reps) {
    E->kb_mask = mask;
    eng_seq q[E_TMAX];
    for (int i = 0; i < T; i++) q[i] = (eng_seq){S, 1, i};
    cudaGraphExec_t ex = NULL;
    // T > 1：同一個 slot 的 T 個 token（prefill / 驗證的形狀）
    eng_seq one = {S, T, 0};
    const bool ok = eng_capture(E, T > 1 ? &one : q, 1, 0, &ex);
    E->kb_mask = KB_ALL;
    if (!ok) { fprintf(stderr, "kbench：%s\n", eng_err()); return -1; }
    const int p0 = S->pos;
    cudaGraphLaunch(ex, E->s); // 暖機
    cudaStreamSynchronize(E->s);
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    double best = 1e30;
    for (int t = 0; t < 3; t++) {
        cudaEventRecord(a, E->s);
        for (int r = 0; r < reps; r++) cudaGraphLaunch(ex, E->s);
        cudaEventRecord(b, E->s);
        cudaEventSynchronize(b);
        float ms = 0;
        cudaEventElapsedTime(&ms, a, b);
        if (ms < best) best = ms;
    }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaGraphExecDestroy(ex);
    // 位置退回（KB_MISC 的 pos_add 會前進）
    S->pos = p0;
    cudaMemcpyAsync(S->pos_d, &S->pos, 4, cudaMemcpyHostToDevice, E->s);
    return best / reps * 1e3; // µs
}

int eng_kbench(eng *E, int reps) {
    if (reps < 1) reps = 20;
    eng_slot *S = &E->slots[0];
    if (!S->live && !eng_slot_alloc(E, S)) return -1;
    if (S->pos < 1) { // 至少要有一個位置（attention）
        int32_t t = 760;
        memcpy(E->in_tok, &t, 4);
        eng_seq q = {S, 1, 0};
        eng_fwd(E, &q, 1, 0);
    }
    const int T = getenv("SALMON_KBENCH_T") ? atoi(getenv("SALMON_KBENCH_T")) : 1;
    if (!eng_kv_reserve(E, S, S->pos + 4 * reps * T + 64)) return -1;
    double b_dnp = 0, b_dno = 0, b_atp = 0, b_ato = 0, b_sh = 0, b_exp = 0;
    double b_hc = 0, b_rt = 0;
    for (int l = 0; l < SM_LAYERS; l++) {
        const eng_lw *W = &E->L[l];
        if (W->att) {
            b_atp += wq_bytes(&W->q) + wq_bytes(&W->k) + wq_bytes(&W->v) + wq_bytes(&W->idx);
            b_ato += wq_bytes(&W->o);
        } else {
            b_dnp += wq_bytes(&W->qkv) + wq_bytes(&W->z) + 2.0 * E_VH * E_D * 2;
            b_dno += wq_bytes(&W->out);
        }
        b_sh += wq_bytes(&W->sg) + wq_bytes(&W->su) + wq_bytes(&W->sd);
        b_exp += E_TOPK * W->moe_bytes_per_expert;
        b_hc += wq_bytes(&W->ahc.down) + wq_bytes(&W->ahc.up) + wq_bytes(&W->ahc.inject) + wq_bytes(&W->mhc.down) + wq_bytes(&W->mhc.up) +
                wq_bytes(&W->mhc.inject);
        b_rt += (E_E + 1.0) * E_D * 2;
    }
    b_hc += wq_bytes(&E->mixer.down) + wq_bytes(&E->mixer.up);
    const double b_ple = wq_bytes(&E->ple_key) + wq_bytes(&E->ple_val) + 16 * 136, b_lm = wq_bytes(&E->lm), b_dnc = E_NLIN * (double)E_VH * 128 * 128 * 4 * 2,
                 b_atc = E_NATT * (double)S->pos * 2 * 1024; // K + V 讀（短 context 時很小）
    struct { const char *name; unsigned m; double bytes; } sec[] = {
        {"embed", KB_EMBED, E_D / 256.0 * 262},
        {"PLE（GPU 查表 + 投影 + conv）", KB_PLE, b_ple},
        {"hyper-connection（81 次）", KB_HC, b_hc},
        {"DeltaNet 投影 qkv / z / a / b", KB_DNP, b_dnp},
        {"DeltaNet 核心（conv + 遞迴）", KB_DNC, b_dnc},
        {"DeltaNet out", KB_DNO, b_dno},
        {"attention 投影 q / k / v / indexer", KB_ATP, b_atp},
        {"attention 核心（prep / 選取 / attn）", KB_ATC, b_atc},
        {"attention o", KB_ATO, b_ato},
        {"router（+ 權重拆開）", KB_RT, b_rt},
        {"routed experts（gate_up + down）", KB_EXP, b_exp},
        {"shared expert", KB_SH, b_sh},
        {"lm_head", KB_LM, b_lm},
        {"其他（token、位置、NaN 檢查、複製）", KB_MISC, 0},
    };
    const int ns = (int)(sizeof sec / sizeof sec[0]);
    printf("各段的時間（T = %d，位置 %d，每段單獨一個 graph、重播 %d 次）\n\n| 段 | µs / 步 | MB / 步 | 有效 GB/s |\n|---|---|---|---|\n", T, S->pos, reps);
    double tot_us = 0, tot_b = 0;
    bool ok = true;
    for (int i = 0; i < ns; i++) {
        const double us = time_graph(E, S, T, sec[i].m, reps);
        if (us < 0) ok = false; // 原因 time_graph 已寫在 stderr
        tot_us += us;
        tot_b += sec[i].bytes;
        printf("| %s | %.1f | %.1f | %.0f |\n", sec[i].name, us, sec[i].bytes / 1e6, sec[i].bytes > 0 ? sec[i].bytes / us / 1e3 : 0);
        fflush(stdout);
    }
    const double full = time_graph(E, S, T, KB_ALL, reps);
    if (full < 0) ok = false;
    printf("| **各段合計** | %.1f | %.1f | %.0f |\n| **整步（一個 graph）** | %.1f | | %.0f |\n\n", tot_us, tot_b / 1e6, tot_b / tot_us / 1e3, full,
           tot_b / full / 1e3);
    printf("整步 %.2f ms → %.1f tok/s（T = %d：%.1f token/s）；讀取量 %.2f GB / 步；頻寬上限（262 GB/s）%.1f 步/s\n", full / 1e3, 1e6 / full, T,
           T * 1e6 / full, tot_b / 1e9, 262e9 / tot_b);
    return ok ? 0 : -1;
}
