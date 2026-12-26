// CUDA engine：Qwen4（Strata Ultra）的 prefill。一段 T 個 token（同一個 slot 的連續位置）一次 forward，
// 順序同 eng_core.c 的 encode（Strata q4-lite 的 run_layer）：
//   PLE 查表 + key / value 投影 → embed → 40 層 [（第 1 層）殘差 + PLE → attn HC → DeltaNet / QSA → mlp HC → MoE]
//   → mixer HC（只算最後一個 token）→ lm_head（同上）
// 權重大的部分 T 列一起算：
//   - dense 投影（S8_K：HC down｜inject / up、DeltaNet qkv / z / out、QSA q / k / v / indexer / o、shared expert、PLE key / value）：
//     kpf_q4_gemm（精確 INT8 tensor core：權重的整數直接進 mma，activation 每 64 個值一個 scale 的兩片 int8，算法同 kq_gemm 的前兩片）
//   - BF16 的 in_proj_a / b：FP32 CUDA core，跟 x 的量化同一個 kernel（kpf_q4_hc_post；與 decode 的 kops_bf16_mv 逐位元相同）
//   - router｜shared_expert_gate：FP32 的 logits（kpf_q4_router_logits；選 expert 是離散的，FP16 activation 會換掉排名接近的）
//   - routed expert：kpf_q4_moe（T 列一次：依 expert 分組的 INT8 grouped GEMM，同 dense 的精度）
//   - HC 的 pre / mid / up（mix 融合在 up GEMM 的收尾）/ post：kpf_q4_hc_*（T 列一次，GEMM 的 INT8 輸入直接寫出）
//   - DeltaNet：kpf_gdn（chunk 64 的 WY 形式，tensor core；V − S·K 會相消，影響狀態的乘積拆成 FP16 hi / lo 做三次 mma）
//   - QSA：kops_attn_prep 一次整段（K / V、raw k、區塊 key 寫進 cache；q、iq），選取 + attention 用 kpf_q4_qsa
//     （分數與選取同 kops_qsa_select，逐位元相同；attention 每 8 個 token 一組走完那組選到的區塊的聯集）
//   - PLE：kpf_q4_ple（T 個一次，同 kops_ple，逐位元相同）
// 寫的狀態跟 decode 完全一樣（DeltaNet 的 S / conv、KV cache、PLE 的 conv 狀態、pos / hist），prefill 完直接接 decode。
//
// GGUF 模型（E->gguf，OpenUncensored Q8_0；INTERFACES.md 的 G5 段）：權重原值進 kernel、activation 一律未旋轉，順序不變，各步換成
//   dense：kpf_q4_gemm 的 KQ_Q8_0（eng_lw 的 Q8_0 視圖）；HC：kpf_bf_hc_pre / down / mid / up（BF16 down_inject / up 零複製，不要複本）
//   + kpf_q8_hc_post；indexer：kpf_bf_gemm（BF16 [q 512 | k 128]，吃 FP32 的 x）；DeltaNet：kpf_gdn 的 KPF_GDN_QNR；QSA：kpf_q8_qsa；
//   shared down 的輸入：kpf_q8_qa_silu；routed：kpf_q8_moe；PLE：kops_ple_gather_raw_pf；embed：KOPS_Q8_0；結尾 eng_mixer_lm 走 kops_hcb。
// 每列只跟該列有關的性質不變（切段、多序列與單獨跑逐位元相同）；prefill 與 decode 不逐位元相同（官方也一樣）。
//
// SALMON_PF_CHUNK：一段最多幾個 token（預設 8192，64 的倍數）。
// 下面幾個開關各換一段 launch 的切法，每列的算式與順序不變（設計上與預設路徑逐位元相同）；預設都關，還沒在 GPU 上驗證與量測：
//   SALMON_PF_PK2=1：attention 的 k 與 v、shared expert 的 gate 與 up 各併成一次 launch（kpf_q8pk_gemm2，預排複本的形狀才用）
//   SALMON_PF_NF=1：狀態的非有限值檢查併進寫狀態的 kernel（kpf_gdn 的 nf），PLE 狀態、殘差流與位置更新所有序列一次 launch（eng_pf_tail）
//   SALMON_PF_MS=1：GGUF、兩個以上的序列、都沒有圖片時，PLE 查表與投影、rope 表、attention 的 prep 與 QSA 所有序列一次 launch（kpf_ms.h）
//   SALMON_PF_GDN=B（1 … 8，0 = 關）：最多兩個序列、最長的 ≥ PF_GDN_SPT 個 token 時 DeltaNet 走分段版（kpf_gdn_sp，一批 B 個 chunk；環借用 gy）
// 段中檢查點（nmid 個）：同一次 forward 裡由 kpf_gdn（DeltaNet 的 S / conv）與 PLE 那組之後的複製寫到 eng_pf_mid（切開各自 forward 時每段都要多讀一次權重）。
// exact（「分段 prefill == 一次 prefill」）：DeltaNet 的 chunk 與 kops 的 8 個一組都從段首算，段首是 64 的倍數時才維持
// （GEMM、router、MoE 每列的結果跟 T 無關）。
// 非有限值：每段掃即時狀態（DeltaNet S / conv / PLE）與殘差流 h，有就當成這段的 logits 壞了（bad_h[0]）。
// 多序列（eng_pf_fwd_ms）：一段 T 列由幾個 slot 的連續位置組成；逐列的部分（HC、GEMM、router、MoE）照樣一次吃 T 列，
// 每個 slot 自己的部分（hist、PLE、DeltaNet、QSA、tap、非有限值、位置、最後一列的 logits）逐序列算。每列的結果與單獨算那個 slot 逐位元相同。
//
// prefill 的順序改寫自 Strata q4-lite 的 run_layer（https://github.com/Niko1221/Strata），依 MIT License：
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
#include "eng_core.h"
#include "eng_nf.h"
#include "kpf/kpf.h"
#include "kpf/kpf_ms.h"
#include "plat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { PF_ALIGN = 64, PF_G = E_TMAX, PF_GDN_SPT = 1024, PF_SPLIT_N = 640 }; // PF_SPLIT_N：kpf GEMM 會 split-K 的 N 上限（5 個 N tile）；PF_GDN_SPT：DeltaNet 分段版的 T 下限（還沒量過）

typedef struct {
    kpf_gw di, up; // HC：down 與 inject 接在一起的複本 [260][HCD]（一個 GEMM 寫 tr 的 t | raw）、up（mixer 不在這裡：只算最後一個 token）
} pf_hcw;

typedef struct {
    pf_hcw ahc, mhc;
    kpf_gw qkv, z, out;         // DeltaNet（in_proj_a / b 直接用 eng_lw 的 BF16 權重：kpf_q4_hc_post）
    kpf_gw q, k, v, o, idx;     // QSA
    kpf_gw sg, su, sd;          // shared expert
    kpf_gw rt;                  // router + shared_expert_gate 接在一起的複本 [257][D] BF16
} pf_lw;

struct eng_pf {
    int tmax, smax; // smax：QSA 分數暫存的列距（= E->smax）
    bool gg;        // GGUF 模型（E->gguf）：HC 走 kpf_bf_hc_*（hcws），不要 HC 複本與 tr
    int tap0; // 這次 forward 第一個序列的起點位置
    // 延後寫的 MTP KV（要 logits 的段，eng_pf_mtp_flush）：hook 的參數（tok 指向 tok_h），h / out / inj[mji] 留到下一次 encode 之前
    bool mpend;
    int mnq, mji;
    eng_mseq mq[E_BMAX];
    float *hrow; // mixer 的殘差流複本 [E_BMAX][E_HCD]（序列數 ≤ E_BMAX，eng_pf_fwd_ms 開頭檢查）：有延後的 MTP KV 時 kops_hcf 把殘差寫回這裡，不動 h
    sm_dbuf ws, mid, cat; // cat：接在一起的權重複本（HC down | inject、router | shared gate）
    int32_t *tok_h, *pos_h; // pinned：tok [tmax]、[tmax] 之後是各序列的非有限值旗標 [E_BMAX]；pos [tmax / PF_G + E_BMAX]（各序列每 8 個一組）
    int32_t *tok, *posv, *nf;
    float *h, *hr, *tr, *x, *out, *inj[2]; // hr：HC 每份的 RMS 倒數 [T][HC]（量化的 rot / trot 在 qa / qa2）
    // GGUF、這次 forward 的 T ≥ PF_HQ（hqon）：層之間的殘差流存區塊 int16（kpf_bf_h2q 的定義）：hq [T][HCD]、hs [T][HCD / 32]。
    // h（FP32）只在 embed、第 1 層的 PLE、tap 與 forward 結束（MTP、mixer、非有限值檢查）時用：embed 之後轉成 hq，PLE 前後轉回／轉成，結尾整段轉回 h
    short *hq;
    float *hs;
    bool hqon;
    void *hcws; // GGUF：kpf_bf_hc_* 的工作區（kpf_bf_hc_ws_bytes(tmax)；官方路徑不配）
    float *qkv, *z, *ab, *gy;
    float *qg, *kk, *vv, *iqk, *aq, *iq;
    float *rlg, *wts, *w10, *sgw, *shg, *shu;
    void *mw;  // kpf_q4_moe 的工作區
    void *qsa; // kpf_q4_qsa 的工作區（選取 sel [tmax][512]、分數）
    float *rt; // GGUF：rope 的 cos / sin 表 [tmax][32][2]（kops_rope_tab，第 r 列 = 這段第 r 列的位置；各 attention 層共用）
    int32_t *ids;
    float *ple_e, *ple_k, *ple_v;
    float *sws; // kpf GEMM 的 split-K 部分和 [8][T][PF_SPLIT_N]
    void *qa, *qa2; // kpf_q4_gemm 的 activation（qa2：同時要兩份時的第二份，K ≤ E_FF）
    pf_lw L[SM_LAYERS];
    kpf_gw ple_key, ple_val;
    cudaEvent_t ev[2];
    // vision：這段圖片列的 embedding（第 r 列 = 這段的第 r 列；只寫圖片列），給 MTP 的 hook（延後寫的 MTP KV 在呼叫端的 emb 可能已經放掉之後才算）。
    // 第一次有圖片列又有 MTP 時配置 [tmax][D]
    sm_dbuf vb;
    bool vin; // 這段有圖片列（pf_mtp 給 hook 的 ve）
    // 開關（檔頭；eng_pf_open 讀一次）
    bool o_pk2, o_nf, o_ms;
    int o_gdn;
    sm_dbuf msb; // kpf_ms 的表（裝置；o_ms 才配）
    void *ms_h;  // 同上的 pinned host 那份
};

#define pfail eng_fail
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return pfail("%s:%d %s：%s", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); } while (0)
#define KF(x) do { int e_ = (x); if (e_) return pfail("%s:%d %s：%s", __FILE__, __LINE__, #x, kpf_err_str(e_)); } while (0)
#define KO(x) do { int e_ = (x); if (e_) return pfail("%s:%d %s：%s", __FILE__, __LINE__, #x, kops_err_str(e_)); } while (0)
#define EK(x) do { int e_ = (x); if (e_) return pfail("%s:%d %s：%s", __FILE__, __LINE__, #x, cudaGetErrorString((cudaError_t)e_)); } while (0)

static size_t al(size_t n) { return (n + 255) / 256 * 256; }
static int envi(const char *k) { const char *v = getenv(k); return v ? atoi(v) : 0; }

// ---------------------------------------------------------------- 設定
static int cfg_tmax(void) {
    int t = getenv("SALMON_PF_CHUNK") ? atoi(getenv("SALMON_PF_CHUNK")) : 8192;
    t = t / PF_ALIGN * PF_ALIGN;
    if (t < PF_ALIGN) t = PF_ALIGN;
    if (t > KPF_TMAX) t = KPF_TMAX;
    return t;
}

// kq 型別（KQ_STRATA + 格式碼）就是 kpf 的權重型別（kq_dec.cuh 共用）
static kpf_gw gw_q(const eng_wq *W) { return (kpf_gw){W->p, W->t, W->N, W->K, KPF_GF_F16, NULL}; }
static kpf_gw gw_bf(const void *p, int N, int K) { return (kpf_gw){p, 30, N, K, KPF_GF_F16, NULL}; }
// 複本的位元組：每個 HC（attn、mlp）的 down | inject、每層的 router | shared gate
static size_t cat_hc_bytes(const eng_hcw *H) { return al(kq_row_bytes(H->down.t, E_HCD) * (size_t)(E_LR + E_HC)); }
static size_t cat_rt_bytes(void) { return al((size_t)(E_E + 1) * E_D * 2); }

// GGUF：eng_lw 的 Q8_0 視圖（t = KQ_Q8_0）原樣當 kpf 的權重；HC up 與 indexer 是 BF16，由 hc() / encode 直接用 eng_lw 的指標
static void bind(eng *E, eng_pf *P) {
    for (int l = 0; l < SM_LAYERS; l++) {
        const eng_lw *W = &E->L[l];
        pf_lw *L = &P->L[l];
        memset(L, 0, sizeof *L);
        if (!P->gg) {
            L->ahc.up = gw_q(&W->ahc.up);
            L->mhc.up = gw_q(&W->mhc.up);
        }
        if (W->att) {
            L->q = gw_q(&W->q); L->k = gw_q(&W->k); L->v = gw_q(&W->v); L->o = gw_q(&W->o);
            if (!P->gg) L->idx = gw_q(&W->idx);
        } else {
            L->qkv = gw_q(&W->qkv); L->z = gw_q(&W->z); L->out = gw_q(&W->out);
        }
        L->sg = gw_q(&W->sg); L->su = gw_q(&W->su); L->sd = gw_q(&W->sd);
    }
    P->ple_key = gw_q(&E->ple_key);
    P->ple_val = gw_q(&E->ple_val);
}

// 工作區：一次排好（base = NULL：只算大小）
static size_t carve(eng_pf *P, char *base) {
    const size_t T = (size_t)P->tmax;
    struct { void **p; size_t n; } a[] = {
        {(void **)&P->tok, T * 4}, {(void **)&P->posv, (T / PF_G + E_BMAX) * 4}, {(void **)&P->nf, E_BMAX * 4},
        {(void **)&P->h, T * E_HCD * 4}, {(void **)&P->hq, P->gg ? T * E_HCD * 2 : 0},
        {(void **)&P->hs, P->gg ? T * (E_HCD / 32) * 4 : 0}, {(void **)&P->hrow, (size_t)E_BMAX * E_HCD * 4}, {(void **)&P->hr, T * E_HC * 4},
        {(void **)&P->tr, P->gg ? 0 : T * E_TR * 4}, {(void **)&P->hcws, P->gg ? kpf_bf_hc_ws_bytes(P->tmax) : 0}, {(void **)&P->x, T * E_D * 4},
        {(void **)&P->out, T * E_D * 4}, {(void **)&P->inj[0], T * 16 * 4}, {(void **)&P->inj[1], T * 16 * 4},
        {(void **)&P->qkv, T * E_QKV * 4}, {(void **)&P->z, T * E_Z * 4}, {(void **)&P->ab, T * 2 * E_VH * 4}, {(void **)&P->gy, T * E_Z * 4},
        {(void **)&P->qg, T * E_QG * 4}, {(void **)&P->kk, T * 512 * 4}, {(void **)&P->vv, T * 512 * 4}, {(void **)&P->iqk, T * E_IQK * 4},
        {(void **)&P->aq, T * E_AY * 4}, {(void **)&P->iq, T * 512 * 4},
        {(void **)&P->rlg, T * (E_E + 1) * 4}, {(void **)&P->wts, T * (E_TOPK + 1) * 4}, {(void **)&P->w10, T * E_TOPK * 4},
        {(void **)&P->sgw, T * 4}, {(void **)&P->ids, T * E_TOPK * 4},
        {(void **)&P->shg, T * E_FF * 4}, {(void **)&P->shu, T * E_FF * 4},
        {(void **)&P->mw, kpf_q4_moe_ws_bytes(P->tmax, &(kq_sxmoe){NULL, NULL, E_E, E_D, E_FF, E_TOPK, 1})},
        {(void **)&P->sws, 8 * T * PF_SPLIT_N * 4}, {(void **)&P->ple_e, T * E_D * 4}, {(void **)&P->ple_k, T * E_HCD * 4}, {(void **)&P->ple_v, T * E_D * 4},
        {(void **)&P->qa, kpf_q4_qa_bytes(P->tmax, E_HCD)}, {(void **)&P->qa2, kpf_q4_qa_bytes(P->tmax, E_FF)},
        {(void **)&P->qsa, kpf_q4_qsa_ws_bytes(P->tmax, P->smax)}, {(void **)&P->rt, P->gg ? T * 64 * 4 : 0},
    };
    size_t off = 0;
    for (size_t i = 0; i < sizeof a / sizeof a[0]; i++) {
        if (base) *a[i].p = base + off;
        off += al(a[i].n);
    }
    return off;
}

// 一個 dense Q8_0 權重的預排複本（kpf_q8pk）：大小（base = NULL）或打包到 base + off 並記在 w->sh；不是 Q8_0 或形狀不合的回傳 0
static size_t pk_one(eng *E, kpf_gw *w, char *base, size_t off) {
    if (!w->w || w->type != KQ_Q8_0 || w->N % 128 || w->K % 128) return 0;
    if (base) {
        if (kpf_q8pk_pack(E->s, w->w, w->N, w->K, base + off)) return 0;
        w->sh = base + off;
    }
    return al(kpf_q8pk_bytes(w->N, w->K));
}
// 同上的大小，權重還沒載入時用模型的形狀（eng_pf_need）：DeltaNet 層 qkv / z / out、attention 層 q / k / v / o、每層 shared g / u / down、ple
static size_t pk_need(void) {
    size_t n = 0;
    for (int l = 0; l < SM_LAYERS; l++) {
        if (l % 4 == 3) // model_gguf.c：full_attn = l % 4 == 3
            n += al(kpf_q8pk_bytes(E_QG, E_D)) + 2 * al(kpf_q8pk_bytes(512, E_D)) + al(kpf_q8pk_bytes(E_D, E_AY));
        else n += al(kpf_q8pk_bytes(E_QKV, E_D)) + al(kpf_q8pk_bytes(E_Z, E_D)) + al(kpf_q8pk_bytes(E_D, E_Z));
        n += 2 * al(kpf_q8pk_bytes(E_FF, E_D)) + al(kpf_q8pk_bytes(E_D, E_FF));
    }
    return n + al(kpf_q8pk_bytes(E_HCD, E_D)) + al(kpf_q8pk_bytes(E_D, E_D));
}

// 接在一起的權重複本（base = NULL：只算大小）。GGUF：HC 的 down | inject 本來就相鄰（down_inject 的列視圖），不要複本
static size_t cats(eng *E, eng_pf *P, char *base) {
    size_t off = 0;
    for (int l = 0; l < SM_LAYERS; l++) {
        const eng_lw *W = &E->L[l];
        pf_lw *L = &P->L[l];
        const eng_hcw *hs[2] = {&W->ahc, &W->mhc};
        pf_hcw *ps[2] = {&L->ahc, &L->mhc};
        for (int i = 0; !P->gg && i < 2; i++) {
            const size_t rb = kq_row_bytes(hs[i]->down.t, E_HCD);
            if (base) {
                if (cudaMemcpyAsync(base + off, hs[i]->down.p, rb * E_LR, cudaMemcpyDeviceToDevice, E->s) != cudaSuccess ||
                    cudaMemcpyAsync(base + off + rb * E_LR, hs[i]->inject.p, rb * E_HC, cudaMemcpyDeviceToDevice, E->s) != cudaSuccess)
                    return 0;
                ps[i]->di = (kpf_gw){base + off, hs[i]->down.t, E_LR + E_HC, E_HCD, KPF_GF_F16, NULL};
            }
            off += cat_hc_bytes(hs[i]);
        }
        if (base) {
            if (cudaMemcpyAsync(base + off, W->wr.p, (size_t)E_E * E_D * 2, cudaMemcpyDeviceToDevice, E->s) != cudaSuccess ||
                cudaMemcpyAsync(base + off + (size_t)E_E * E_D * 2, W->wsg.p, (size_t)E_D * 2, cudaMemcpyDeviceToDevice, E->s) != cudaSuccess)
                return 0;
            L->rt = gw_bf(base + off, E_E + 1, E_D);
        }
        off += cat_rt_bytes();
    }
    // GGUF：dense Q8_0 的預排複本（kpf_q8pk，同 Q8_0 大小；放在 sh，gemm() 在 kpf_q8pk_ok 的範圍用）
    for (int l = 0; P->gg && l < SM_LAYERS; l++) {
        pf_lw *L = &P->L[l];
        kpf_gw *ws[] = {&L->qkv, &L->z, &L->out, &L->q, &L->k, &L->v, &L->o, &L->sg, &L->su, &L->sd};
        for (size_t i = 0; i < sizeof ws / sizeof ws[0]; i++) off += pk_one(E, ws[i], base, off);
    }
    if (P->gg) {
        off += pk_one(E, &P->ple_key, base, off);
        off += pk_one(E, &P->ple_val, base, off);
    }
    return off;
}

size_t eng_pf_need(eng *E) {
    // smax 同 ws_alloc 的 E->smax（KV 容量上限 / 4 + 8；這時還沒算）
    eng_pf P = {.tmax = cfg_tmax(), .smax = (E->max_ctx + E_TMAX + E_KV_ALIGN - 1) / E_KV_ALIGN * E_KV_ALIGN / 4 + 8, .gg = E->gguf};
    // 複本：權重還沒載入，用模型的形狀（每個 HC 的 down | inject 是 S8_K [260][HCD]；GGUF 沒有 HC 複本）
    const size_t cb = SM_LAYERS * ((E->gguf ? 0 : 2 * al((size_t)(E_LR + E_HC) * (E_HCD / 256) * 262)) + cat_rt_bytes());
    const size_t pkb = E->gguf ? pk_need() : 0;
    return carve(&P, NULL) + (size_t)E_PF_MIDS * E_STATE_BYTES + cb + pkb;
}

bool eng_pf_open(eng *E) {
    const int tmax = cfg_tmax();
    E->pf = NULL;
    eng_pf *P = calloc(1, sizeof *P);
    if (!P) return pfail("calloc");
    E->pf = P;
    P->tmax = tmax;
    P->smax = E->smax;
    P->gg = E->gguf;
    bind(E, P);
    const size_t wsb = carve(P, NULL);
    if (!sm_dbuf_new(E->g, wsb, &P->ws)) return pfail("prefill 工作區 %.2f GB：%s", wsb / 1e9, sm_gpu_error());
    carve(P, P->ws.dev);
    kpf_gemm_set_splitws(P->sws, (size_t)8 * P->tmax * PF_SPLIT_N);
    if (!sm_dbuf_new(E->g, (size_t)E_PF_MIDS * E_STATE_BYTES, &P->mid)) return pfail("段中檢查點暫存：%s", sm_gpu_error());
    const size_t cb = cats(E, P, NULL);
    if (!sm_dbuf_new(E->g, cb, &P->cat)) return pfail("prefill 權重複本 %.2f GB：%s", cb / 1e9, sm_gpu_error());
    if (cats(E, P, P->cat.dev) != cb) return pfail("prefill 權重複本：%s", cudaGetErrorString(cudaGetLastError()));
    CU(cudaMallocHost((void **)&P->tok_h, (size_t)(P->tmax + E_BMAX) * 4));
    CU(cudaMallocHost((void **)&P->pos_h, (size_t)(P->tmax / PF_G + E_BMAX) * 4));
    P->o_pk2 = envi("SALMON_PF_PK2") > 0;
    P->o_nf = envi("SALMON_PF_NF") > 0;
    P->o_ms = P->gg && envi("SALMON_PF_MS") > 0;
    P->o_gdn = envi("SALMON_PF_GDN");
    if (P->o_gdn < 0) P->o_gdn = 0;
    if (P->o_gdn > KPF_GDN_SP_BMAX) P->o_gdn = KPF_GDN_SP_BMAX;
    if (P->o_ms) {
        const size_t mb = kpf_ms_bytes(P->tmax);
        if (!sm_dbuf_new(E->g, mb, &P->msb)) return pfail("多序列 prefill 的表：%s", sm_gpu_error());
        CU(cudaMallocHost(&P->ms_h, mb));
    }
    CU(cudaEventCreate(&P->ev[0]));
    CU(cudaEventCreate(&P->ev[1]));
    fprintf(stderr, "[engine] prefill%s：tensor core GEMM + chunked DeltaNet，一段最多 %d 個 token；工作區 %.2f GB、權重複本 %.2f GB\n",
            P->gg ? "（GGUF Q8_0 / BF16）" : "", P->tmax, wsb / 1e9, cb / 1e9);
    return true;
}

void eng_pf_close(eng *E) {
    eng_pf *P = E->pf;
    if (!P) return;
    sm_dbuf_free(E->g, &P->ws);
    sm_dbuf_free(E->g, &P->mid);
    sm_dbuf_free(E->g, &P->cat);
    sm_dbuf_free(E->g, &P->vb);
    sm_dbuf_free(E->g, &P->msb);
    if (P->ms_h) cudaFreeHost(P->ms_h);
    if (P->tok_h) cudaFreeHost(P->tok_h);
    if (P->pos_h) cudaFreeHost(P->pos_h);
    if (P->ev[0]) cudaEventDestroy(P->ev[0]);
    if (P->ev[1]) cudaEventDestroy(P->ev[1]);
    free(P);
    E->pf = NULL;
}

int eng_pf_tmax(const eng *E) { return E->pf->tmax; }
static void *mid_st(const eng_pf *P, int k) { return (char *)P->mid.dev + (size_t)k * E_STATE_BYTES; }
const void *eng_pf_mid(const eng *E, int k) { return k >= 0 && k < E_PF_MIDS ? mid_st(E->pf, k) : NULL; }

// ---------------------------------------------------------------- 一段
// y [T][ldy] = W · x（x FP32 [T][K] → kpf_q4_gemm 的 activation，存在 buf）
static bool act(eng *E, int T, const float *x, int K, void *buf, kpf_q4a *a) {
    KF(kpf_q4_qa(E->s, T, K, x, K, buf, a));
    return true;
}
static bool gemm(eng *E, const kpf_q4a *a, const kpf_gw *w, float *y, int ldy, int mode, const float *g) {
    // 預排複本（GGUF dense）：逐位元同 kpf_q4_gemm，tile 數夠多時較快
    if (w->sh && w->type == KQ_Q8_0 && kpf_q8pk_ok(a->T, w->N, w->K)) KF(kpf_q8pk_gemm(E->s, a, w->sh, w->N, y, ldy, mode, g, 0));
    else KF(kpf_q4_gemm(E->s, a, w->w, w->type, w->N, y, ldy, mode, g));
    return true;
}

// 同一份 activation 的兩個同形狀的 GEMM（STORE）。SALMON_PF_PK2：兩個都有預排複本時一次 launch（逐位元同分開做）
static bool gemm2(eng *E, const kpf_q4a *a, const kpf_gw *w1, float *y1, const kpf_gw *w2, float *y2, int ldy) {
    if (E->pf->o_pk2 && w1->sh && w2->sh && w1->type == KQ_Q8_0 && w2->type == KQ_Q8_0 && w1->N == w2->N && w1->K == w2->K &&
        kpf_q8pk_ok(a->T, w1->N, w1->K)) {
        KF(kpf_q8pk_gemm2(E->s, a, w1->sh, w2->sh, w1->N, y1, y2, ldy));
        return true;
    }
    return gemm(E, a, w1, y1, ldy, KPF_GM_STORE, NULL) && gemm(E, a, w2, y2, ldy, KPF_GM_STORE, NULL);
}

// hyper-connection over T（同 eng_core.c 的 hc）：out 不是 NULL 時先套用延後的殘差。輸出 x（FP32）與給 GEMM 的
// FWHT(x) 的量化（qa，*axr）；wa 不是 NULL 時同一個 kernel 另算 DeltaNet 的 a / b（P->ab）。mix 融合在 up GEMM 的收尾
// GGUF：kpf_bf_hc_pre（殘差、RMS 倒數、inject 部分和寫 io）→ down（split-K 4 份進 hcws）→ mid → up（x）→ kpf_q8_hc_post（x 直接量化）；
// down / inject / up 是 down_inject 與 up 的 BF16 原樣（eng_hcw 的零複製視圖）
//   pre → down → mid → up 每 PF_HCSUB 個 token 一段：這段的 h（PF_HCSUB × 32 KB）寫完還在 L2，down、up 再讀時不必回 DRAM。
//   每列只跟自己有關（split-K 的份數只由 K 決定），與一次做完逐位元相同。GB10 實測（4K / 16K / 32K prompt、整段 prefill）：
//   不分段 3834 / 3945 / 3817 tok/s；512 → 4015 / 4086 / 3975；256 → 3755 / 3829 / 3723；128 → 3352 / 3307 / 3251。
//   T ≥ 4096 時改 384 一段：down 一段剛好 48 個 CTA（64 × 128 tile，見 bf16mm.cu），HC 整段 exp-hc 冷 L2 T 4096 3020 → 2969 µs、
//   T 8192 6141 → 6031（T 2048 時 384 不快，T 512 時較慢）。x 在 up 收尾量化時（見 hc()）T ≥ 2048 就用 384：q8_test exp-seg（兩輪，µs）
//   T 2048 1461 / 1441 → 1436 / 1409、3072 2203 / 2173 → 2099 / 2061、4096 2956 / 2901 → 2842 / 2789
// PF_HQ：這次 forward 的 T 到這個數才用 h-i16。q8_test exp-seg（兩輪，µs，FP32 → h-i16）：沒有 a / b 的 HC T 256 169 / 169 → 176 / 179、
// 384 234 / 230 → 214 / 217、512 344 / 342 → 293 / 299；DeltaNet 層的 HC T 256 184 / 182 → 190 / 192、384 246 / 242 → 227 / 231；
// 格式轉換（h2q + q2h，一次 forward 2 對）T 384 約 105 µs
// h-i16 時一段 PF_HCSUB_Q = 768：down 一段 6 × 2 × 4 = 48 個 CTA（128 × 128 tile；512 一段只有 32 個，48 SM 用 2/3）、up 一段 12 × 32 = 384 個 = 8 波整。
// q8_test exp-hc2（h-i16 HC 整段，冷 L2 µs，兩輪）：T 4096 沒有 a / b 2582 / 2588 → 2292 / 2299、DeltaNet 層 2516 / 2534 → 2195 / 2209；
// T 2048 1283 / 1275 → 1152 / 1153；T 8192 5216 / 5602 → 4645 / 4702（舊的 down / up kernel 量的；分段不改數值）
// PF_ONE_L：GGUF 的 dense Q8_0 GEMM 從第幾層起吃單片 activation（kpf_q4.h；第 0–10 層、PLE 投影、routed expert 仍是兩片）。
// 對象：mixer 的輸入（DeltaNet qkv / z、attention q / k / v）、DeltaNet out 與 attention o 的輸入、shared gate / up 與 down 的輸入。
// dsens（2026-12-17）：完整模型 132 個 prompt 的 teacher-forced KL，第 0–9 層的誤差主導；11–39 層對 b8aff40 的 mean 0.0050（門檻 0.0067）
enum { PF_ONE_L = 11 };
enum { PF_HCSUB = 512, PF_HCSUB_L = 384, PF_HCSUB_Q = 768, PF_SHGU = 5632, PF_SHGU_PK = 16384, PF_HQ = 384 }; // GGUF 的 HC 分段（見下）、shared expert gate / up 融合的門檻（見 shared expert 那段）
// one（只 GGUF）：0 = x 量化成兩片到 qa（*axr）；1 = 單片到 qa（*axr，q2 = NULL）；2 = 兩片到 qa（*axr）＋單片到 qa1()（*a1）
static void *qa1(const eng_pf *P) { return (char *)P->qa + kpf_q4_qa_bytes(P->tmax, E_D); } // qa 配的是 K = E_HCD，K = E_D 的兩份放得下
static bool hc(eng *E, int T, const eng_hcw *hw, const pf_hcw *w, const float *out, const float *ii, float *io, const uint16_t *wa,
               const uint16_t *wb, kpf_q4a *axr, int one, kpf_q4a *a1) {
    eng_pf *P = E->pf;
    if (P->gg) {
        // x 的量化併進 up 的收尾（kpf_bf_hc_up_q，與 kpf_q8_hc_post 逐位元相同）：只在沒有 a / b 的 HC、T ≤ 64 或 T ≥ 1536
        // （q8_test exp-seg 兩輪都變快的範圍，例：T 64 112 / 110 → 102 / 98 µs、1536 1095 / 1080 → 1085 / 1067、4096 2925 / 2922 → 2823 / 2779；
        // 128 … 1024 有快有慢；DeltaNet 層的 post 本來就把 x 放 shared，量化幾乎不花時間）
        // h-i16（hqon）時另量過：up 收尾量化 T ≥ 512 就較快（768 500 / 493 → 481 / 491、1024 643 / 648 → 614 / 626 µs），
        // 384 一段不再比 512 快（T 2048 1336 / 1316 vs 1264 / 1261、4096 2616 / 2561 vs 2555 / 2554）→ 一律一段（後來改 768，見 PF_HCSUB_Q）
        const bool uq = !wa && (P->hqon ? T >= 512 : T <= 64 || T >= 1536);
        if (uq) {
            kpf_q4_qa_view(P->qa, T, E_D, axr);
            if (one == 1) axr->q2 = NULL;
            if (one == 2) {
                kpf_q4_qa_view(qa1(P), T, E_D, a1);
                a1->q2 = NULL;
            }
        }
        // 收尾量化的目的地（_q2：q2 = NULL 不寫兩片、q1s 不是 NULL 另寫單片）
        int8_t *u1 = NULL, *u2 = NULL, *us = NULL;
        char *usc = NULL, *uss = NULL;
        if (uq) {
            if (one != 1) u1 = (int8_t *)axr->q1, u2 = (int8_t *)axr->q2, usc = (char *)axr->sc;
            if (one == 1) us = (int8_t *)axr->q1, uss = (char *)axr->sc;
            if (one == 2) us = (int8_t *)a1->q1, uss = (char *)a1->sc;
        }
        const int sub = P->hqon ? PF_HCSUB_Q : T >= 4096 || (uq && T >= 2048) ? PF_HCSUB_L : PF_HCSUB;
        for (int r0 = 0; r0 < T; r0 += sub) {
            const int n = T - r0 < sub ? T - r0 : sub;
            float *h = P->h + (size_t)r0 * E_HCD, *hr = P->hr + (size_t)r0 * E_HC;
            if (P->hqon) { // h-i16：同下面四步，h 是 hq / hs
                short *hq = P->hq + (size_t)r0 * E_HCD;
                float *hs = P->hs + (size_t)r0 * (E_HCD / 32);
                KF(kpf_bf_hc_pre_hq(E->s, n, hq, hs, out ? out + (size_t)r0 * E_D : NULL, ii ? ii + (size_t)r0 * 16 : NULL, hw->norm, hw->inject.p, hr,
                                    io + (size_t)r0 * 16));
                KF(kpf_bf_hc_down_hq(E->s, n, hq, hs, hr, hw->norm, hw->down.p, P->hcws));
                KF(kpf_bf_hc_mid_hq(E->s, n, P->hcws));
                if (uq)
                    KF(kpf_bf_hc_up_hq_q2(E->s, n, P->hcws, hw->up.p, hq, hs, hr, hw->norm, P->x + (size_t)r0 * E_D, u1 ? u1 + (size_t)r0 * E_D : NULL,
                                          u2 ? u2 + (size_t)r0 * E_D : NULL, usc ? usc + (size_t)r0 * (E_D / 64) * 8 : NULL, us ? us + (size_t)r0 * E_D : NULL,
                                          uss ? uss + (size_t)r0 * (E_D / 64) * 8 : NULL));
                else KF(kpf_bf_hc_up_hq(E->s, n, P->hcws, hw->up.p, hq, hs, hr, hw->norm, P->x + (size_t)r0 * E_D));
                continue;
            }
            KF(kpf_bf_hc_pre(E->s, n, h, out ? out + (size_t)r0 * E_D : NULL, ii ? ii + (size_t)r0 * 16 : NULL, hw->norm, hw->inject.p, hr,
                             io + (size_t)r0 * 16));
            KF(kpf_bf_hc_down(E->s, n, h, hr, hw->norm, hw->down.p, P->hcws));
            KF(kpf_bf_hc_mid(E->s, n, P->hcws));
            if (uq)
                KF(kpf_bf_hc_up_q2(E->s, n, P->hcws, hw->up.p, h, hr, hw->norm, P->x + (size_t)r0 * E_D, u1 ? u1 + (size_t)r0 * E_D : NULL,
                                   u2 ? u2 + (size_t)r0 * E_D : NULL, usc ? usc + (size_t)r0 * (E_D / 64) * 8 : NULL, us ? us + (size_t)r0 * E_D : NULL,
                                   uss ? uss + (size_t)r0 * (E_D / 64) * 8 : NULL));
            else KF(kpf_bf_hc_up(E->s, n, P->hcws, hw->up.p, h, hr, hw->norm, P->x + (size_t)r0 * E_D));
        }
        if (!uq) {
            if (one == 1) KF(kpf_q8_hc_post2(E->s, T, P->x, wa, wb, P->ab, NULL, NULL, P->qa, axr));
            else KF(kpf_q8_hc_post2(E->s, T, P->x, wa, wb, P->ab, P->qa, axr, one == 2 ? qa1(P) : NULL, a1));
        }
        return true;
    }
    kpf_q4a a;
    KF(kpf_q4_hc_pre(E->s, T, P->h, out, ii, hw->norm, P->hr, P->qa, &a));
    if (!gemm(E, &a, &w->di, P->tr, E_TR, KPF_GM_STORE, NULL)) return false;
    KF(kpf_q4_hc_mid(E->s, T, P->tr, E_TR, P->tr + E_LR, E_TR, P->qa2, &a, io));
    KF(kpf_q4_hc_up(E->s, &a, w->up.w, w->up.type, P->h, P->hr, hw->norm, P->x));
    KF(kpf_q4_hc_post(E->s, T, P->x, wa, wb, P->ab, P->qa, axr));
    return true;
}

// routed expert：kpf_q4_moe（x = xr 的量化）。out 已有 shared expert 的結果（加上去）；每列的結果跟這段怎麼切無關（exact）
static bool moe(eng *E, int T, const eng_lw *W, const kpf_q4a *x) {
    eng_pf *P = E->pf;
    if (P->gg) KF(kpf_q8_moe(E->s, &W->moe, x, P->ids, P->w10, T, P->mw, P->out, E_D)); // Q8 slab（sxd = 0），x 未旋轉
    else KF(kpf_q4_moe(E->s, &W->moe, x, P->ids, P->w10, T, P->mw, P->out, E_D));
    return true;
}

// tap（drafter；同 eng_core.c 的 encode）：位置 ≥ tap_from 的列，延後的殘差先加上。E->tap_h 的第 0 列是這次 forward 裡
// 第一個序列位置 max(起點, tap_from) 的列（只有單一序列：eng_pf_fwd_ms 開頭檢查過）
static bool tap(eng *E, int T, int pos0, int ji, int which) {
    eng_pf *P = E->pf;
    const int r0 = E->tap_from > pos0 ? E->tap_from - pos0 : 0, nt = T - r0;
    if (nt <= 0) return true;
    const int d0 = pos0 + r0 - (E->tap_from > P->tap0 ? E->tap_from : P->tap0);
    if (d0 + nt > E->tap_hrows) return pfail("tap：%d 列超過暫存的 %d 列", d0 + nt, E->tap_hrows);
    float *th = E->tap_h + (size_t)d0 * E_HCD;
    if (P->hqon) KF(kpf_bf_q2h(E->s, (long)nt * E_HCD, P->hq + (size_t)r0 * E_HCD, P->hs + (size_t)r0 * (E_HCD / 32), th)); // h-i16 → FP32
    else CU(cudaMemcpyAsync(th, P->h + (size_t)r0 * E_HCD, (size_t)nt * E_HCD * 4, cudaMemcpyDeviceToDevice, E->s));
    KO(kops_resid(E->s, nt, th, P->out + (size_t)r0 * E_D, P->inj[ji] + (size_t)r0 * 16));
    const int te = E->tap(E->tap_ctx, E->s, nt, th, E_HCD, which, 0);
    if (te) return pfail("tap（%d）：%d", which, te);
    return true;
}

// 一段裡的一個序列：slot S 從目前的位置起 n 個 token，在這段的列 r0 …；pos 的各組從 pos_h / posv 的 g0 起；
// lg：算最後一列的 logits（E->logits 與 bad_d 的第 k 列，k = 這個序列在這段裡的順序）；
// 段中檢查點（多序列）：前 mid[k] 個 token 之後的狀態寫到 mid_st(m0 + k)
typedef struct {
    eng_slot *S;
    const int32_t *tok;
    int n, r0, g0;
    bool lg;
    int nmid, m0, mid[E_PF_MID];
} pf_sq;

// MTP 的 KV（E->mtp）：各序列的列，完整的殘差流 = P->h + out·js（最後一層延後的殘差，部分和在 inj[ji]）。
// 有序列要 logits（prompt 的最後一段）時延後寫（eng_pf_mtp_flush）：第一個 token 的取樣在 forward 回來之後才排，不必等這段的 MTP KV
// （只有下一步才用到）。延後時 mixer 的殘差寫到複本（hrow），h 保持沒加殘差的樣子
static bool pf_mtp(eng *E, const pf_sq *q, int nq, int ji) {
    if (!E->mtp) return true;
    eng_pf *P = E->pf;
    bool lg = false;
    for (int i = 0; i < nq; i++) lg |= q[i].lg;
    for (int i = 0; i < nq; i++) P->mq[i] = (eng_mseq){q[i].S, lg ? P->tok_h + q[i].r0 : q[i].tok, q[i].r0, q[i].n, q[i].S->pos, P->vin ? P->vb.dev : NULL};
    if (!lg) return E->mtp(E->mtp_ctx, E, P->mq, nq, P->h, P->out, P->inj[ji]);
    P->mpend = true;
    P->mnq = nq;
    P->mji = ji;
    return true;
}
bool eng_pf_mtp_flush(eng *E) {
    eng_pf *P = E->pf;
    if (!P || !P->mpend) return true;
    P->mpend = false;
    return !E->mtp || E->mtp(E->mtp_ctx, E, P->mq, P->mnq, P->h, P->out, P->inj[P->mji]);
}

// vision：這段的圖片列（seq_vis 填；vsg[k] 的 a 是這段的列號）
enum { PF_VSEG = SM_IMG_MAX + E_BMAX };
static eng_vseg vsg[PF_VSEG];
// 有圖片列的 slot：tok_h 的圖片列換成 PLE 用的 token（hist_d、PLE 查表、kops_embed 都讀它；host 的 hist 照樣存虛擬 id），記下圖片段。回傳段數，−1 = 失敗
static int seq_vis(eng *E, const pf_sq *q, int nq) {
    int32_t *th = E->pf->tok_h;
    int nv = 0;
    for (int i = 0; i < nq; i++) {
        if (!q[i].S->nimg) continue;
        const int k0 = nv;
        nv += eng_vsegs(q[i].S, q[i].S->pos, q[i].n, vsg + nv, PF_VSEG - nv);
        for (int k = k0; k < nv; k++) {
            if (!vsg[k].src) { pfail("slot %d 位置 %d 起的圖片列沒有 embedding", q[i].S->id, q[i].S->pos + vsg[k].a); return -1; }
            vsg[k].a += q[i].r0;
            for (int j = 0; j < vsg[k].m; j++) th[vsg[k].a + j] = vsg[k].ple;
        }
    }
    for (int i = 0; i < nq; i++) // 剩下的虛擬 id：圖片表沒涵蓋（engine_cuda.c 檢查過，這裡是最後一道）
        for (int t = 0; t < q[i].n; t++)
            if (th[q[i].r0 + t] < 0) { pfail("slot %d 位置 %d：虛擬 id 不在圖片表裡", q[i].S->id, q[i].S->pos + t); return -1; }
    return nv;
}
// embed：文字列走 kops_embed（每段連續的文字一次）、圖片列直接複製 embedding 到 4 條流（同 HF 的 masked_scatter 再 repeat hc_count）。
// 有 MTP 時圖片列另複製一份到 vb（hook 用）
static bool embed_vis(eng *E, int T, int nv) {
    eng_pf *P = E->pf;
    cudaStream_t s = E->s;
    const int fmt = P->gg ? KOPS_Q8_0 : KOPS_S8_K;
    if (E->mtp && !P->vb.dev && !sm_dbuf_new(E->g, (size_t)P->tmax * E_D * 4, &P->vb)) return pfail("vision 的 MTP 暫存：%s", sm_gpu_error());
    int r = 0;
    for (int k = 0; k <= nv; k++) {
        const int a = k < nv ? vsg[k].a : T;
        if (a > r) KO(kops_embed(s, a - r, fmt, E->embed, P->tok + r, E_HC, P->h + (size_t)r * E_HCD, E_HCD));
        if (k == nv) break;
        const size_t m = (size_t)vsg[k].m;
        for (int c = 0; c < E_HC; c++)
            CU(cudaMemcpy2DAsync(P->h + (size_t)a * E_HCD + (size_t)c * E_D, E_HCD * 4, vsg[k].src, E_D * 4, E_D * 4, m, cudaMemcpyDeviceToDevice, s));
        if (E->mtp) CU(cudaMemcpyAsync((float *)P->vb.dev + (size_t)a * E_D, vsg[k].src, m * E_D * 4, cudaMemcpyDeviceToDevice, s));
        r = a + vsg[k].m;
    }
    return true;
}

// SALMON_PF_MS：這段的序列表（kpf_ms.h）。段中檢查點的 PLE 狀態寫到 mid_st 的同一個位置
static bool ms_build(eng *E, const pf_sq *q, int nq, kpf_ms *m) {
    eng_pf *P = E->pf;
    static_assert((int)KPF_MS_NQ >= (int)E_BMAX && (int)KPF_MS_MID == (int)E_PF_MID, "kpf_ms 的上限");
    kpf_mseq sq[E_BMAX];
    for (int i = 0; i < nq; i++) {
        const eng_slot *S = q[i].S;
        sq[i] = (kpf_mseq){.n = q[i].n, .r0 = q[i].r0, .p0 = S->pos, .nmid = q[i].nmid, .hist = S->hist_d, .plest = S->plest, .kv = S->kvl[0]};
        for (int k = 0; k < q[i].nmid; k++) {
            sq[i].mid[k] = q[i].mid[k];
            sq[i].mst[k] = (float *)((char *)mid_st(P, q[i].m0 + k) + E_S_BYTES + E_CONV_FLOATS * 4);
        }
    }
    KF(kpf_ms_build(E->s, nq, sq, P->tmax, P->ms_h, P->msb.dev, m));
    return true;
}

static bool encode(eng *E, pf_sq *q, int nq, int T) {
    eng_pf *P = E->pf;
    cudaStream_t s = E->s;
    int32_t *th = P->tok_h, *ph = P->pos_h;
    int ng = 0;
    bool vis = false;
    for (int i = 0; i < nq; i++) {
        memcpy(th + q[i].r0, q[i].tok, (size_t)q[i].n * 4);
        q[i].g0 = ng;
        for (int g = 0; g * PF_G < q[i].n; g++) ph[ng++] = q[i].S->pos + g * PF_G;
        vis |= q[i].S->nimg > 0;
    }
    const int nv = vis ? seq_vis(E, q, nq) : 0;
    if (nv < 0) return false;
    P->vin = nv > 0;
    CU(cudaMemcpyAsync(P->tok, th, (size_t)T * 4, cudaMemcpyHostToDevice, s));
    CU(cudaMemcpyAsync(P->posv, ph, (size_t)ng * 4, cudaMemcpyHostToDevice, s));
    for (int i = 0; i < nq; i++)
        CU(cudaMemcpyAsync(q[i].S->hist_d + q[i].S->pos + 2, P->tok + q[i].r0, (size_t)q[i].n * 4, cudaMemcpyDeviceToDevice, s));
    kpf_q4a a, a3;
    const bool ms = P->o_ms && nq > 1 && !vis; // 每個序列自己的步驟改成一次 launch（kpf_ms.h）
    kpf_ms mt;
    if (ms) {
        if (!ms_build(E, q, nq, &mt)) return false;
        KF(kpf_ms_gather(s, &mt, &E->ple, P->ple_e));
        KF(kpf_ms_rope(s, &mt, P->rt));
    }
    // PLE 的查表（每個序列一次 launch，n 個 token；位置 posv[g0] = S->pos）與投影（第 1 層用）
    for (int i = 0; i < nq && !ms; i++) {
        if (P->gg) KO(kops_ple_gather_raw_pf(s, q[i].n, &E->ple, q[i].S->hist_d, P->posv + q[i].g0, P->ple_e + (size_t)q[i].r0 * E_D, NULL)); // GGUF：不旋轉
        else KO(kops_ple_gather_gpu_pf(s, q[i].n, &E->ple, q[i].S->hist_d, P->posv + q[i].g0, P->ple_e + (size_t)q[i].r0 * E_D));
    }
    // GGUF、沒有圖片的序列：rope 的 cos / sin 表（每個序列一次，10 個 attention 層的 prep 與 attention 共用）
    for (int i = 0; i < nq && P->gg && !ms; i++)
        if (!q[i].S->nimg) KO(kops_rope_tab(s, q[i].n, P->posv + q[i].g0, P->rt + (size_t)q[i].r0 * 64));
    if (!act(E, T, P->ple_e, E_D, P->qa, &a) || !gemm(E, &a, &P->ple_key, P->ple_k, E_HCD, KPF_GM_STORE, NULL) ||
        !gemm(E, &a, &P->ple_val, P->ple_v, E_D, KPF_GM_STORE, NULL))
        return false;
    if (nv) { if (!embed_vis(E, T, nv)) return false; }
    else KO(kops_embed(s, T, P->gg ? KOPS_Q8_0 : KOPS_S8_K, E->embed, P->tok, E_HC, P->h, E_HCD));
    P->hqon = P->gg && T >= PF_HQ; // 整次 forward 一種格式（不在段間轉換）
    if (P->hqon) KF(kpf_bf_h2q(s, (long)T * E_HCD, P->h, P->hq, P->hs));
    int ji = 0, li = 0, ai = 0;
    bool pending = false;
    for (int l = 0; l < SM_LAYERS; l++) {
        const eng_lw *W = &E->L[l];
        const pf_lw *L = &P->L[l];
        if (l == 1) { // PLE：先套用延後的殘差
            if (P->hqon) KF(kpf_bf_q2h(s, (long)T * E_HCD, P->hq, P->hs, P->h)); // h-i16：PLE 在 FP32 的 h 上做，做完再轉回
            if (pending) KO(kops_resid(s, T, P->h, P->out, P->inj[ji]));
            pending = false;
            // PLE over T（同 kops_ple，逐位元相同），每個序列用自己的 conv 狀態，在段中檢查點切開（切不切逐位元相同），
            // 切點之後的 conv 狀態寫到 mid_st。cn 的暫存借 qkv（E_QKV = E_HCD，DeltaNet 還沒用到）
            if (ms) KF(kpf_ms_ple(s, &mt, P->h, P->ple_k, P->ple_v, E->ple_nk, E->ple_nq, E->ple_nc, E->ple_cw, P->qkv));
            for (int i = 0; i < nq && !ms; i++) {
                const size_t r = (size_t)q[i].r0;
                for (int k = 0, a0 = 0; k <= q[i].nmid; k++) {
                    const int a1 = k < q[i].nmid ? q[i].mid[k] : q[i].n;
                    if (a1 > a0)
                        KF(kpf_q4_ple(s, a1 - a0, P->h + (r + a0) * E_HCD, P->ple_k + (r + a0) * E_HCD, P->ple_v + (r + a0) * E_D, E->ple_nk,
                                      E->ple_nq, E->ple_nc, E->ple_cw, q[i].S->plest, P->qkv));
                    if (k < q[i].nmid)
                        CU(cudaMemcpyAsync((char *)mid_st(P, q[i].m0 + k) + E_S_BYTES + E_CONV_FLOATS * 4, q[i].S->plest, E_PLEST_FLOATS * 4,
                                           cudaMemcpyDeviceToDevice, s));
                    a0 = a1;
                }
            }
            if (P->hqon) KF(kpf_bf_h2q(s, (long)T * E_HCD, P->h, P->hq, P->hs));
        }
        // DeltaNet 層的 a / b（in_proj_a / b：FP32 CUDA core，與 decode 的 kops_bf16_mv 逐位元相同）跟 x 的量化同一個 kernel
        const bool one = P->gg && l >= PF_ONE_L; // 單片 activation（見 PF_ONE_L）
        if (!hc(E, T, &W->ahc, &L->ahc, pending ? P->out : NULL, P->inj[ji], P->inj[ji ^ 1], W->att ? NULL : W->wa, W->wb, &a, one, NULL)) return false;
        ji ^= 1;
        if (!W->att) {
            if (!gemm(E, &a, &L->qkv, P->qkv, E_QKV, KPF_GM_STORE, NULL) || !gemm(E, &a, &L->z, P->z, E_Z, KPF_GM_STORE, NULL)) return false;
            // DeltaNet：chunk 64 的 WY 形式（kpf_gdn；影響狀態的乘積是 FP16 hi / lo 三次 mma），每個序列從它的第 0 列起；
            // gy 的 FWHT-128 與量化（out_proj 是 S8_K）在 kpf_gdn 裡做完，寫到 qa 的第 r0 … 列
            // 所有序列一次 launch（kpf_gdn：grid = 32 × 序列數，各序列的結果跟分開 launch 逐位元相同）
            kpf_q4_qa_view(P->qa, T, E_Z, &a);
            if (one) a.q2 = NULL;
            kpf_gdn_seq gq[E_BMAX];
            int nmax = 0;
            for (int i = 0; i < nq; i++) {
                const size_t r = (size_t)q[i].r0;
                eng_slot *S = q[i].S;
                kpf_gdn_snap sn = {q[i].nmid, {0}, {0}, {0}}; // 段中檢查點：kpf_gdn 寫那裡的 S / conv 狀態
                for (int k = 0; k < q[i].nmid; k++) {
                    char *m = mid_st(P, q[i].m0 + k);
                    sn.q[k] = q[i].mid[k];
                    sn.S[k] = (void *)(m + (size_t)li * E_VH * 128 * 128 * (E_S_BYTES / E_S_ELEMS)); // 元素大小照 st 的格式
                    sn.conv[k] = (float *)(m + E_S_BYTES) + (size_t)li * 3 * E_QKV;
                }
                gq[i] = (kpf_gdn_seq){q[i].n, P->qkv + r * E_QKV, P->ab + r * 2 * E_VH, P->ab + r * 2 * E_VH + E_VH, P->z + r * E_Z,
                                      S->conv + (size_t)li * 3 * E_QKV, S->S + (size_t)li * E_VH * 128 * 128, P->gy + r * E_Z, sn,
                                      {(int8_t *)a.q1 + r * E_Z, one ? NULL : (int8_t *)a.q2 + r * E_Z, (float *)a.sc + r * (E_Z / 64) * 2},
                                      P->o_nf ? P->nf + i : NULL};
                if (q[i].n > nmax) nmax = q[i].n;
            }
            // SALMON_PF_GDN：分段版的環借用 gy（都有 qo 時 kpf_gdn 不讀不寫 gy）
            const int gf = P->gg ? KPF_GDN_QNR : 0; // GGUF：qo 不 FWHT（out_proj 原始基底）
            if (P->o_gdn >= nq && nq <= 2 && nmax >= PF_GDN_SPT && kpf_gdn_sp_bytes(P->o_gdn) <= (size_t)P->tmax * E_Z * 4)
                KF(kpf_gdn_sp(s, nq, gq, 2 * E_VH, W->conv, W->aneg, W->dtb, W->nrm, gf, P->gy, P->o_gdn));
            else KF(kpf_gdn(s, nq, gq, 2 * E_VH, W->conv, W->aneg, W->dtb, W->nrm, gf));
            if (!gemm(E, &a, &L->out, P->out, E_D, KPF_GM_STORE, NULL)) return false;
            li++;
        } else {
            // GGUF、這段沒有圖片的 slot：qg 存 FP16（KPF_GM_F16；kpf_q8_qsa_fq 讀，= 讀 FP32(qg16) 逐位元相同；
            // q8_test exp-qg 實測 gemm + prep + qsa 每個 T 都快 3–5%）。有圖片時 vision 的 prep 只吃 FP32
            bool qh = P->gg;
            for (int i = 0; i < nq && qh; i++) qh = !q[i].S->nimg;
            if (!gemm(E, &a, &L->q, P->qg, E_QG, qh ? KPF_GM_F16 : KPF_GM_STORE, NULL) ||
                !gemm2(E, &a, &L->k, P->kk, &L->v, P->vv, 512))
                return false;
            if (P->gg) KF(kpf_bf_gemm(s, T, E_D, P->x, E_D, W->idx.p, E_IQK, P->iqk, E_IQK)); // GGUF：indexer BF16 [q 512 | k 128]，吃 FP32 的 x
            else if (!gemm(E, &a, &L->idx, P->iqk, E_IQK, KPF_GM_STORE, NULL)) return false;
            // 每個序列：prep 一次 n 個（位置 posv[g0] …），選取 + attention（kpf_q4_qsa：輸出 FWHT-128 之後直接量化成 o_proj 的 activation，
            // 寫在 qa 的第 r0 … 列）
            if (ms) { // 沒有圖片：qh 一定是 true
                KF(kpf_ms_prep(s, &mt, ai, P->kk, P->vv, P->iqk, W->kn, W->iqn, W->ikn, P->iq, P->rt));
                KF(kpf_ms_qsa(s, &mt, ai, W->qn, P->iq, P->qg, E->smax, P->tmax, P->qsa, P->qa, &a, P->rt, one));
            }
            for (int i = 0; i < nq && !ms; i++) {
                const kops_kv *kv = &q[i].S->kvl[ai];
                const size_t r = (size_t)q[i].r0;
                if (q[i].S->nimg) // vision：rope 位置照 slot 的位置表
                    KO(kops_attn_prep_v(s, q[i].n, P->posv + q[i].g0, q[i].S->vt_d, P->qg + r * E_QG, P->kk + r * 512, P->vv + r * 512, P->iqk + r * E_IQK,
                                        W->qn, W->kn, W->iqn, W->ikn, kv, P->aq + r * E_AY, P->iq + r * 512));
                else if (P->gg) { // GGUF、沒有圖片：q 的 RMSNorm + RoPE 在 attention kernel 裡做（kpf_q8_qsa_fq，與 prep 寫 q 再讀逐位元相同），prep 不寫 q
                    KO(kops_attn_prep_nq(s, q[i].n, P->posv + q[i].g0, P->kk + r * 512, P->vv + r * 512, P->iqk + r * E_IQK, W->kn, W->iqn, W->ikn, kv,
                                         P->iq + r * 512, P->rt + r * 64));
                    const void *qg = qh ? (const void *)((const uint16_t *)P->qg + r * E_QG) : (const void *)(P->qg + r * E_QG);
                    KF(kpf_q8_qsa_fq1(s, q[i].n, q[i].S->pos, W->qn, P->iq + r * 512, qg, qh, kv, E->smax, P->tmax, P->qsa, P->qa, T, q[i].r0, &a, NULL,
                                      P->rt + r * 64, one));
                    continue;
                } else
                    KO(kops_attn_prep(s, q[i].n, P->posv + q[i].g0, P->qg + r * E_QG, P->kk + r * 512, P->vv + r * 512, P->iqk + r * E_IQK, W->qn, W->kn,
                                      W->iqn, W->ikn, kv, P->aq + r * E_AY, P->iq + r * 512));
                if (P->gg) // GGUF：輸出不 FWHT（o_proj 原始基底）
                    KF(kpf_q8_qsa1(s, q[i].n, q[i].S->pos, P->aq + r * E_AY, P->iq + r * 512, P->qg + r * E_QG, kv, E->smax, P->tmax, P->qsa, P->qa, T,
                                   q[i].r0, &a, one));
                else KF(kpf_q4_qsa(s, q[i].n, q[i].S->pos, P->aq + r * E_AY, P->iq + r * 512, P->qg + r * E_QG, kv, E->smax, P->tmax, P->qsa, P->qa, T,
                                   q[i].r0, &a));
            }
            if (!gemm(E, &a, &L->o, P->out, E_D, KPF_GM_STORE, NULL)) return false;
            ai++;
        }
        pending = true;
        kpf_q4a a1 = a; // one：shared gate / up 的單片 activation（routed 仍用兩片的 a）
        if (!hc(E, T, &W->mhc, &L->mhc, P->out, P->inj[ji], P->inj[ji ^ 1], NULL, NULL, &a, one ? 2 : 0, &a1)) return false;
        ji ^= 1;
        // MoE：router（logits 是 BF16 GEMM，吃未旋轉的 x；選取同 kops_router）、shared expert（GEMM；down 乘上 shared gate 寫進 out）、
        // routed（加進 out）
        KF(kpf_q4_router_logits(s, T, E_E + 1, E_D, P->x, L->rt.w, P->rlg, E_E + 1));
        KF(kpf_q4_router_sel(s, T, P->rlg, E_E + 1, P->ids, P->wts, P->w10, P->sgw));
        // GGUF、T ≥ PF_SHGU：gate | up + silu·u + 量化一個 kernel（kpf_q8_shared_gu，與下面三步逐位元相同；暫存借 routed 的 mw，
        // 這時還沒用）。q8_test exp-seg（含 down，對下面的分開做 + 讀完丟 L2，µs）：T 4096 599 / 592 / 583 vs 595 / 582 / 585（不快）、
        // 5120 較慢、5632 788–802 vs 810–821、6144 826–832 vs 854–899、8192 1166 / 1172 vs 1248 / 1300
        // gate / up 有預排複本（kpf_q8pk，gemm() 用）時分開做一直比較快，融合版只在 T > PF_SHGU_PK 用（integ3 exp-seg 兩輪，含 down，
        // 融合 vs 分開＋複本 µs：T 1024 168 / 168 vs 135 / 133、4096 559 / 558 vs 478 / 476、5632 752 / 748 vs 683 / 660、
        // 8192 1102 / 1104 vs 1010 / 1019、12288 1530 / 1529 vs 1457 / 1472、16384 2066 / 2103 vs 2011 / 2017；更大的 T 沒量）
        // 融合版只有兩片：單片的層一律分開做
        if (P->gg && !one && (L->sg.sh ? T > PF_SHGU_PK : T >= PF_SHGU)) KF(kpf_q8_shared_gu(s, &a, L->sg.w, L->su.w, T, E_D, E_FF, P->mw, P->qa2, &a3));
        else {
            const kpf_q4a *ag = one ? &a1 : &a;
            if (!gemm2(E, ag, &L->sg, P->shg, &L->su, P->shu, E_FF)) return false;
            // silu(g)·u → FWHT-128 → 量化（同 kops_silu_mul_fwht + kpf_q4_qa）；GGUF：不 FWHT（shared down 原始基底），
            // shg、shu 之後不再讀：讀完從 L2 丟掉（不寫回 DRAM）
            if (P->gg) KF(kpf_q8_qa_silu_dc1(s, T, E_FF, P->shg, P->shu, E_FF, P->qa2, &a3, one));
            else KF(kpf_q4_qa_silu(s, T, E_FF, P->shg, P->shu, E_FF, P->qa2, &a3));
        }
        if (!gemm(E, &a3, &L->sd, P->out, E_D, KPF_GM_ROWS, P->sgw)) return false;
        if (!moe(E, T, W, &a)) return false;
        if (E->tap && l % 10 == 5 && !tap(E, T, q[0].S->pos, ji, l / 10)) return false; // drafter 的 tap：只有單一序列
    }
    if (P->hqon) KF(kpf_bf_q2h(s, (long)T * E_HCD, P->hq, P->hs, P->h)); // h-i16：MTP、非有限值、mixer 用 FP32 的 h
    if (!pf_mtp(E, q, nq, ji)) return false;
    if (P->o_nf) { // S、conv 在 kpf_gdn 裡檢查過（gq[i].nf）；其餘與位置更新所有序列一次 launch
        static_assert((int)ENG_TAIL_HCD == (int)E_HCD, "eng_nf.h 的常數");
        eng_tailseq ts[E_BMAX];
        for (int i = 0; i < nq; i++) ts[i] = (eng_tailseq){q[i].S->plest, q[i].S->pos_d, P->nf + i, q[i].r0, q[i].n};
        for (int i = 0; i < nq; i += ENG_TAIL_NQ) // 預設的 E_BMAX（72）就是一次
            EK(eng_pf_tail(s, nq - i < ENG_TAIL_NQ ? nq - i : ENG_TAIL_NQ, ts + i, P->h, P->hqon ? P->hs : NULL));
    }
    for (int i = 0; i < nq && !P->o_nf; i++) { // 非有限值：各序列的狀態（S、conv、PLE 的 conv 狀態連續放）與殘差流 h 的那幾列
        EK(eng_nf_scan(s, q[i].S->S, E_S_ELEMS, P->nf + i));                         // S
        EK(eng_nf_scan(s, q[i].S->conv, E_CONV_FLOATS + E_PLEST_FLOATS, P->nf + i)); // conv、PLE 的 conv 狀態
        EK(eng_nf_scan(s, P->h + (size_t)q[i].r0 * E_HCD, (size_t)q[i].n * E_HCD, P->nf + i));
        EK(eng_pos_add(s, q[i].S->pos_d, q[i].n));
    }
    // mixer + lm_head：序列 i 的最後一個 token 的 logits 寫到 E->logits 第 i 列（decode 的工作區）。序列 0 到最後一個要 logits 的序列
    // 都算（中間不要的那幾列算了不用），lm_head 一次讀權重（eng_mixer_lm：同 decode，mixer 走 kops_hcf、lm_head 走 kq_gemm_qx，
    // 每列只跟自己的輸入有關，與一次算幾列無關）
    float *hh[E_BMAX];
    const float *oo[E_BMAX], *ii[E_BMAX];
    int nl = 0;
    for (int i = 0; i < nq; i++) {
        const size_t r = (size_t)q[i].r0 + q[i].n - 1;
        hh[i] = P->h + r * E_HCD, oo[i] = P->out + r * E_D, ii[i] = P->inj[ji] + r * 16;
        if (q[i].lg) nl = i + 1;
    }
    if (P->mpend) // 延後的 MTP KV 還要讀沒加殘差的 h：mixer 的殘差寫到複本（hrow 第 i 列），h 不動
        for (int i = 0; i < nl; i++) {
            CU(cudaMemcpyAsync(P->hrow + (size_t)i * E_HCD, hh[i], E_HCD * 4, cudaMemcpyDeviceToDevice, s));
            hh[i] = P->hrow + (size_t)i * E_HCD;
        }
    if (nl && !eng_mixer_lm(E, nl, hh, oo, ii)) return false;
    for (int i = 0; i < nl; i++)
        if (q[i].lg) EK(eng_nonfinite(s, 1, E->logits + (size_t)i * E_V, E_V, E_V, E->bad_d + i));
    return true;
}

// 一次 eng_pf_fwd_ms 的開頭與結尾。nq 個序列：bad_h[i] = 序列 i 的 logits（有算的話）或狀態 / 殘差流有非有限值；
// lg_rows 不是 NULL 時把那些列的 logits 複製到 lg_h 的同一列
static bool fwd_begin(eng *E, int nq) {
    eng_pf *P = E->pf;
    CU(cudaMemsetAsync(P->nf, 0, (size_t)nq * 4, E->s));
    CU(cudaMemsetAsync(E->bad_d, 0, (size_t)nq * 4, E->s));
    CU(cudaEventRecord(P->ev[0], E->s));
    return true;
}
static bool fwd_end(eng *E, int nq, const bool *lg_rows, bool ok) {
    eng_pf *P = E->pf;
    int32_t *nf = P->tok_h + P->tmax;
    for (int i = 0; ok && lg_rows && i < nq; i++)
        if (lg_rows[i]) ok = cudaMemcpyAsync(E->lg_h + (size_t)i * E_V, E->logits + (size_t)i * E_V, (size_t)E_V * 4, cudaMemcpyDeviceToHost, E->s) == cudaSuccess || pfail("logits");
    if (ok) ok = (cudaMemcpyAsync(E->bad_h, E->bad_d, (size_t)nq * 4, cudaMemcpyDeviceToHost, E->s) == cudaSuccess &&
                  cudaMemcpyAsync(nf, P->nf, (size_t)nq * 4, cudaMemcpyDeviceToHost, E->s) == cudaSuccess) || pfail("bad");
    if (ok) ok = (cudaEventRecord(P->ev[1], E->s) == cudaSuccess && cudaStreamSynchronize(E->s) == cudaSuccess) ||
                 pfail("prefill：%s", cudaGetErrorString(cudaGetLastError()));
    if (!ok) { cudaStreamSynchronize(E->s); cudaGetLastError(); return false; }
    float ms = 0;
    if (cudaEventElapsedTime(&ms, P->ev[0], P->ev[1]) == cudaSuccess) E->last_ms = ms;
    return true;
}
// 序列 i 的 host 端：位置、歷史、exact（EF_PF 時段首在 64 的倍數才維持：GDN 的 chunk 從段首算）、非有限值
static void seq_done(eng *E, eng_slot *S, const int32_t *tok, int pos0, int T, unsigned fl, int i) {
    eng_pf *P = E->pf;
    if (P->tok_h[P->tmax + i]) {
        if (!E->bad_h[i]) fprintf(stderr, "[nan] slot %d prefill（位置 %d + %d）：狀態 / 殘差流有非有限值（logits 還是有限的）\n", S->id, pos0, T);
        E->bad_h[i] = 1;
    }
    for (int t = 0; t < T; t++) S->hist[pos0 + 2 + t] = tok[t];
    S->exact = (fl & EF_PF) && S->exact == pos0 && pos0 % PF_ALIGN == 0 ? pos0 + T : -1;
    S->pos = pos0 + T;
    S->vlen = S->pos;
    S->last = sm_now();
}

bool eng_pf_fwd_ms(eng *E, const eng_pfseq *in, int nq, unsigned fl) {
    eng_pf *P = E->pf;
    if (!P || nq < 1 || nq > E_BMAX) return pfail("多序列 prefill：%d 個序列", nq);
    if (!eng_pf_mtp_flush(E)) return false; // 上一段延後的 MTP KV：這次的 encode 會蓋掉 h / out / inj / tok_h
    if (E->tap && nq > 1) return pfail("多序列 prefill 不支援 drafter 的 tap");
    pf_sq q[E_BMAX];
    bool lg[E_BMAX];
    int T = 0, pos0[E_BMAX], nm = 0;
    for (int i = 0; i < nq; i++) {
        eng_slot *S = in[i].s;
        if (in[i].n < 1) return pfail("多序列 prefill：序列 %d 有 %d 個 token", i, in[i].n);
        if (T + in[i].n > P->tmax) return pfail("多序列 prefill：T = %d（上限 %d）", T + in[i].n, P->tmax);
        if (in[i].nmid < 0 || in[i].nmid > E_PF_MID || nm + in[i].nmid > E_PF_MIDS) return pfail("多序列 prefill：段中檢查點 %d 個", nm + in[i].nmid);
        for (int k = 0; k < in[i].nmid; k++)
            if (in[i].mid[k] < PF_ALIGN || in[i].mid[k] >= in[i].n || in[i].mid[k] % PF_ALIGN || (k && in[i].mid[k] <= in[i].mid[k - 1]))
                return pfail("多序列 prefill：段中檢查點 %d（n = %d）", in[i].mid[k], in[i].n);
        for (int k = 0; k < i; k++) if (q[k].S == S) return pfail("多序列 prefill：slot %d 出現兩次", S->id);
        if (!eng_spec_commit(E, S) || !eng_kv_reserve(E, S, S->pos + in[i].n + 1)) return false;
        q[i] = (pf_sq){S, in[i].tok, in[i].n, T, 0, in[i].lg, in[i].nmid, nm, {0}};
        memcpy(q[i].mid, in[i].mid, sizeof(int) * (size_t)in[i].nmid);
        nm += in[i].nmid;
        lg[i] = in[i].lg && (fl & EF_LOGITS);
        pos0[i] = S->pos;
        T += in[i].n;
    }
    P->tap0 = pos0[0]; // tap_h 的第 0 列 = 第一個序列的起點
    const double t0 = sm_now();
    bool ok = fwd_begin(E, nq);
    if (ok) ok = encode(E, q, nq, T);
    const double t1 = sm_now();
    if (!fwd_end(E, nq, lg, ok)) return false;
    for (int i = 0; i < nq; i++) seq_done(E, q[i].S, q[i].tok, pos0[i], q[i].n, fl, i);
    if (getenv("SALMON_PF_PROF"))
        fprintf(stderr, "[pf] %d 個序列 T %d：GPU %.1f ms，送 kernel %.1f ms，牆鐘 %.1f ms（%.0f tok/s）\n", nq, T, E->last_ms, (t1 - t0) * 1e3,
                (sm_now() - t0) * 1e3, T / (sm_now() - t0));
    return true;
}
