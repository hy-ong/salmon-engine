// CUDA engine：Qwen4 的 MTP drafter（說明見 eng_mtp4.h）。算式對照 Strata q4-lite（MIT）engine/src/q4lite/q4_mtp.cu 的
// Q4Mtp::Impl::body / hc_read / spec_enqueue_wait；kernel 都是自己的（kops、kq、eng_mtp4_k.cu）。
// 與 Strata 不同處：BF16 矩陣 ≤ 8 列直接用 kops_bf16_mv（Strata 載入時轉 fp32）、> 8 列走 kpf 的 tensor core GEMM；
// HC ≤ 8 列走融合的 kops_hc（BF16 權重、兩個 kernel），> 8 列走通用路徑的小 kernel（kops_hc_pre 不寫 rot、kops_hc_act 給 BF16 的 up
// 未旋轉的 silu(t / HC)）配 GEMM。
// GGUF 模型（E->gguf；OpenUncensored 的 mtp-*.gguf sidecar，model_gguf.c 的 blk.40 / nextn.*）：同一個算式、數值原樣進 kernel（M->gg 的分支，
// 官方的函式與呼叫序列不變）：矩陣是原始基底的 Q8_0（kq_gemm / kq_gemm_qx，吃未旋轉 x 的 kq_qx），HC 是 BF16 的 kops_hcb（同時寫 x 與 x 的
// 量化），routed expert 是 Q8 slab（kq_sxmoe_q8_*），embed / lm_head 用主檔的 Q8_0（MTP 檔的 token_embd / output 載入時已比對相同）。
// eh_proj = [fc_embedding | fc_hidden]（欄）在載入時拆成兩塊連續的 [2048][2048]（kq_gemm 的 W 沒有列距；位元組原樣）。
//
// 以下算式改寫自 Strata q4-lite（https://github.com/Niko1221/Strata，engine/src/q4lite/q4_mtp.cu），依 MIT License：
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
#include "eng_mtp4.h"
#include "kpf/kpf.h"
#include "plat.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define fail eng_fail
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return fail("%s:%d %s：%s", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); } while (0)
#define KO(x) do { int e_ = (x); if (e_) return fail("%s:%d %s：%s", __FILE__, __LINE__, #x, kops_err_str(e_)); } while (0)
#define KQ(x) do { int e_ = (x); if (e_) return fail("%s:%d %s：%s", __FILE__, __LINE__, #x, e_ == KQ_ECUDA ? cudaGetErrorString(cudaGetLastError()) : kq_strerror(e_)); } while (0)
#define KF(x) do { int e_ = (x); if (e_) return fail("%s:%d %s：%s", __FILE__, __LINE__, #x, kpf_err_str(e_)); } while (0)
#define EK(x) do { int e_ = (x); if (e_) return fail("%s:%d %s：%s", __FILE__, __LINE__, #x, cudaGetErrorString((cudaError_t)e_)); } while (0)

enum {
    HR = 256,    // hook 一塊最多幾列（> 8 列時矩陣走 tensor core，權重每塊讀一次；≥ E_BMAX：一次 encode 的列一塊做完）
    WR = E_BMAX, // 一輪最多幾個 slot（第一個猜測與連續猜都是每個 slot 一列）
};
_Static_assert((int)HR >= (int)E_BMAX, "eng_mtp4_round 讀的 H2 列號 = encode 的列號（一塊）");

// 一個 slot 的 MTP 狀態
typedef struct {
    kops_kv kv;
    sm_dbuf b;
    unsigned gen; // KV 重新配置過幾次（graph 的 key）
    int last_pos; // H2 第 HR + sid 列（hook 留著的最後一列的 fc_hidden）的位置；-1 = 沒有
} mslot;

// GGUF 的 Q8_0 矩陣 [N][K]（裝置；GGUF 原樣的 34 B 區塊，每列 K / 32 · 34 B）
typedef struct {
    const void *p;
    int N, K;
} w8;

// body 的一段：slot sid 的 n 列（第 r0 列起），位置從 *pos 起連續
typedef struct {
    int sid, r0, n;
    const int32_t *pos;
} bseg;

// hook 的一片：一段在一塊裡的部分（h 的這塊第 a 列起 n 列，位置 pos0 起，token tok[0 … n)）。
// 輸出（寫 KV）m 列：Rm 的第 o0 列起，位置 pos0 − valid 起（valid：位置 pos0 − 1 的列留著，配 tok[0]）
typedef struct {
    int sid; // -1：不寫（slot 不在範圍內，例如 SALMON_VERIFY_REUSE 的 vslot）
    int a, n, pos0, valid, o0, m;
    const int32_t *tok;
    const eng_slot *S; // vision：位置 pos0 … 的圖片列（S->img）
    int hr;            // h 的列號（這片第一個 token）
    const float *ve;   // eng_mseq 的 ve
} mpiece;
// vision：e 的第 a … a + m − 1 列換成圖片的 embedding（src 起連續 m 列；llama.cpp 的 qwen4exp.cpp graph_mtp 對 embd 輸入的 ubatch 也是用 embd）
typedef struct {
    int a, m;
    const float *src;
} mov;
// hook 的一塊：h 的第 c0 列起 m 列（≤ HR），片 [p0, p0 + np)，輸出 O 列。fd 的位移：token [m]、hidx / eidx [O]、各片輸出的起點位置 [np]、
// 留著的列的複製表 [2·nc]；多序列 attention 表（1 列輸出的片）hsq 的 [s0, s0 + ns)
typedef struct {
    int c0, m, O, p0, np;
    int ft, fh, fe, fp, fc, nc, s0, ns;
    int ov0, nov; // vision：e 的覆寫（M->ov 的 [ov0, ov0 + nov)）
    bool msv;     // hsq 的 [s0, s0 + ns) 有 vision 的 slot（attn_prep 走 _ms_v）
} mchunk;

struct eng_mtp4 {
    sm_gpu *g;
    int K, capmax;
    float conf; // eng_mtp4_conf
    // 權重（BF16 / F32，裝置）
    const uint16_t *fc_e, *fc_h, *q, *k, *v, *o, *idx, *sg, *su, *sd;
    const float *norm_e, *norm_h;
    kops_w wr, wsg, qn, kn, iqn, ikn;
    kops_hc_w ahc, mhc, fhc; // mixer（fhc）的 inject = NULL
    kq_sxmoe moe;
    void *dir_d;
    eng_wq lm; // 主模型的 lm_head，只取前 SALMON_MTP_VOCAB 列
    // slot
    int nsl;
    mslot *sl;
    // 工作區（裝置）：hook 用 HR 列、一輪用 WR 列
    sm_dbuf wsb;
    float *e, *en, *e2, *HN, *Rm, *hn, *u, *tr, *trot, *x, *xr, *pd;
    float *H2; // [HR + nsl][HCD]：fc_hidden 的輸出（hook / 連續猜的前 HR 列）；第 HR + sid 列 = slot sid 留著的最後一列
    float *qg, *kk, *vv, *iqk, *aq, *iq, *ay, *out, *rlg, *wts, *w10, *sgw, *shg, *shu, *shh, *shy, *H, *mws, *lg, *inj[2];
    void *qxr; // xr 的量化（kq_qx，WR 列；routed expert 的 gate_up 吃）
    int32_t *ids, *src, *posk, *eids, *jn, *dtok; // dtok [K][WR]：各步的猜測
    void *a16; // kpf 的 tensor core GEMM 的 FP16 activation
    // 一輪的表（pinned → 裝置；每輪結束時已經同步，pinned 可以直接改寫）：rt [r0 × B | p0 × B]，[2·WR …] 是 eng_mtp4_start 的
    // [first, H2 列, 位置]；sq：多序列 attention（B ≥ 2：pos = posk + i、row = i）
    int32_t *rt_d, *rt_h;
    kops_seq *sq_d, *sq_h;
    // hook 的表（pinned fd_h → fd_d，hsq_h → hsq_d）：寫 pinned 之前等上一次的複製（fd_ev；平常早就完成）
    int fdn, pmax, cmax;
    int32_t *fd_d, *fd_h;
    kops_seq *hsq_d, *hsq_h;
    cudaEvent_t fd_ev;
    mpiece *pc;
    mchunk *ch;
    mov *ov; // vision 的覆寫 [pmax + SM_IMG_MAX]
    int ovcap;
    bool sqv; // seq_tab 的表有 vision 的 slot
    mtp4_rep *rep_d, *rep_h; // [WR]
    // graph：單一對話的一輪（B = 1；第 j 列與位置都從裝置讀，與驗證的列數無關），key 是 slot 與 KV 的 gen
    cudaGraphExec_t g1;
    int g1_sid;
    unsigned g1_gen;
    bool g1_vis; // capture 時 slot 有圖（attn_prep 走 _v）
    // 並發的一輪（B ≥ 2；SALMON_GRAPH_MTP）：[B][有沒有 vision 的 slot]。round_enc 的 sq 路徑只用 B、sqv 與固定位址的緩衝區，
    // 各 slot 的 KV、位置、第 j 列都從 graph 外上傳的表（sq_d、rt_d）與裝置上的 jn 讀，所以不分 slot
    cudaGraphExec_t gb[WR + 1][2];
    long long gb_hit, gb_cap;
    double gb_ms; // 擷取 + instantiate 合計
    // GGUF（gg）：Q8_0 矩陣、kq_gemm 的工作區（gws，第一次用前清 0：整塊 wsb 開啟時清 0）、量化好的 activation（kq_qx）：
    // qxg = x（HR 列，kops_hcb 寫）、qay = attention 輸出（WR 列，K = E_AY，kops_attn 寫）、qsh = silu(g)·u（WR 列，K = E_FF）
    bool gg;
    w8 ge, gh, gq, gk, gv, go, gsg, gsu, gsd;
    void *gws, *qxg, *qay, *qsh;
    size_t gws_n;
};

static const void *dv(eng *E, const st_tensor *t) { return t ? sm_wload_dev(&E->w, t) : NULL; }
static const uint16_t *bf(eng *E, const sm_mat *m, bool *ok) {
    if (!m->t || m->fmt != SQ_BF16) { *ok = false; return NULL; }
    const char *p = dv(E, m->t);
    if (!p) { *ok = false; return NULL; }
    return (const uint16_t *)(p + m->off);
}
static void hcb(eng *E, const sm_hyper *H, kops_hc_w *o, bool *ok) {
    o->norm = dv(E, H->norm);
    if (!o->norm) *ok = false;
    o->down = bf(E, &H->down, ok);
    o->up = bf(E, &H->up, ok);
    o->inject = H->inject.t ? bf(E, &H->inject, ok) : NULL;
}

// GGUF 的 Q8_0 矩陣：形狀 [N][K]、每列 K / 32 · 34 B、16 B 對齊（kq_gemm 的 Q8_0 規則：K % 256 == 0）
static w8 q8(eng *E, const sm_mat *m, int N, int K, bool *ok) {
    const char *p = m->t && m->fmt == SQ_Q8_0 ? dv(E, m->t) : NULL;
    if (!p || m->out != N || m->in != K || K % 256 || m->row_bytes != (size_t)K / 32 * 34 || (uintptr_t)(p + m->off) % 16) {
        *ok = false;
        return (w8){0};
    }
    return (w8){p + m->off, N, K};
}

// GGUF 的權重（model_gguf.c 的視圖）。不合時 err 寫原因、回傳 false
static bool bind_gg(eng_mtp4 *M, eng *E, char *err, size_t errlen) {
    const sm_model *m = E->m;
    const sm_layer *L = &m->mtp;
    const sm_attn *A = &L->att;
    const sm_moe *Mo = &L->moe;
    bool ok = true;
    M->ge = q8(E, &m->mtp_fc_emb, E_D, E_D, &ok);
    M->gh = q8(E, &m->mtp_fc_hidden, E_D, E_D, &ok);
    M->gq = q8(E, &A->q, E_QG, E_D, &ok);
    M->gk = q8(E, &A->k, 512, E_D, &ok);
    M->gv = q8(E, &A->v, 512, E_D, &ok);
    M->go = q8(E, &A->o, E_D, E_AY, &ok);
    M->gsg = q8(E, &Mo->sh_gate, E_FF, E_D, &ok);
    M->gsu = q8(E, &Mo->sh_up, E_FF, E_D, &ok);
    M->gsd = q8(E, &Mo->sh_down, E_D, E_FF, &ok);
    if (!ok) { snprintf(err, errlen, "MTP（GGUF）的矩陣不是 Q8_0、形狀不對或沒有 16 位元組對齊"); return false; }
    M->norm_e = dv(E, m->mtp_norm_emb);
    M->norm_h = dv(E, m->mtp_norm_hidden);
    hcb(E, &L->attn_hc, &M->ahc, &ok);
    hcb(E, &L->mlp_hc, &M->mhc, &ok);
    hcb(E, &m->mtp_mixer, &M->fhc, &ok);
    M->idx = bf(E, &A->idx_q, &ok); // indexer [q_proj 512 | k_proj 128]（model_gguf.c 的 attn 放成相鄰，同 Ultra 的 index_qk_proj）
    if (A->idx_k.t != A->idx_q.t || A->idx_k.off != A->idx_q.off + (uint64_t)A->idx_q.out * A->idx_q.row_bytes || A->idx_q.out + A->idx_k.out != E_IQK) ok = false;
    M->qn = (kops_w){dv(E, A->q_norm), KOPS_F32};
    M->kn = (kops_w){dv(E, A->k_norm), KOPS_F32};
    M->iqn = (kops_w){dv(E, A->idx_q_norm), KOPS_F32};
    M->ikn = (kops_w){dv(E, A->idx_k_norm), KOPS_F32};
    M->wr = (kops_w){bf(E, &Mo->router, &ok), KOPS_BF16}; // router、shared_expert_gate：F32 載入時無損窄化成 BF16（model_gguf.c）
    M->wsg = (kops_w){bf(E, &Mo->sh_gate_w, &ok), KOPS_BF16};
    const bool hco = M->ahc.inject && M->mhc.inject && !M->fhc.inject && (uintptr_t)M->ahc.down % 16 == 0 && (uintptr_t)M->ahc.inject % 16 == 0 &&
                     (uintptr_t)M->ahc.up % 16 == 0 && (uintptr_t)M->mhc.down % 16 == 0 && (uintptr_t)M->mhc.inject % 16 == 0 &&
                     (uintptr_t)M->mhc.up % 16 == 0 && (uintptr_t)M->fhc.down % 16 == 0 && (uintptr_t)M->fhc.up % 16 == 0;
    if (!ok || !hco || !M->norm_e || !M->norm_h || !M->qn.p || !M->kn.p || !M->iqn.p || !M->ikn.p || (uintptr_t)M->idx % 16) {
        snprintf(err, errlen, "MTP（GGUF）的 HC / indexer / router / norm 不是 BF16 / F32、不在 GPU 上或沒有對齊");
        return false;
    }
    if (E->embed == NULL || E->lm.t != KQ_Q8_0 || E->lm.K != E_D) { snprintf(err, errlen, "MTP（GGUF）：主模型的 embed / lm_head 不是 Q8_0"); return false; }
    // routed expert 的目錄：Q8 slab（model_gguf.c 的 expert_slabs，MTP 是最後一組 256 個），同 eng_core.c 的 bind_gguf
    kq_sx_ent dir[E_E];
    for (int e = 0; e < E_E; e++) {
        const sm_expert *x = &Mo->ex[e];
        if (x->gu != KQ_SX_Q8_0 || x->dn != KQ_SX_Q8_0 || x->off % 16) { snprintf(err, errlen, "MTP（GGUF）的 expert %d 不是 Q8 slab", e); return false; }
        dir[e] = (kq_sx_ent){(uint16_t)e, KQ_SX_Q8_0, KQ_SX_Q8_0, 0, 0, x->off, x->bytes, x->dn_off, {0, 0}};
    }
    if (!Mo->slab || Mo->sxd) { snprintf(err, errlen, "MTP（GGUF）的 expert slab 不對"); return false; }
    if (cudaMalloc(&M->dir_d, sizeof dir) != cudaSuccess || cudaMemcpy(M->dir_d, dir, sizeof dir, cudaMemcpyHostToDevice) != cudaSuccess) {
        snprintf(err, errlen, "MTP 的 expert 目錄放進 GPU 失敗");
        return false;
    }
    M->moe = (kq_sxmoe){dv(E, Mo->slab), (const kq_sx_ent *)M->dir_d, E_E, E_D, E_FF, E_TOPK, 0};
    return true;
}

int eng_mtp4_k(const eng_mtp4 *M) { return M->K; }
void eng_mtp4_conf(eng_mtp4 *M, float conf) { M->conf = conf; }
int eng_mtp4_vocab(const eng_mtp4 *M) { return M->lm.N; }
const mtp4_rep *eng_mtp4_rep(const eng_mtp4 *M) { return M->rep_h; }
int32_t *eng_mtp4_jn(eng_mtp4 *M) { return M->jn; }
size_t eng_mtp4_bytes(const eng_mtp4 *M) {
    size_t b = M->wsb.size + (size_t)E_E * sizeof(kq_sx_ent);
    for (int i = 0; i < M->nsl; i++) b += M->sl[i].b.size;
    return b;
}
void eng_mtp4_reset(eng_mtp4 *M, int sid) {
    if (sid >= 0 && sid < M->nsl) M->sl[sid].last_pos = -1;
}

void eng_mtp4_close(eng_mtp4 *M) {
    if (!M) return;
    if (M->g1) cudaGraphExecDestroy(M->g1);
    for (int i = 0; i <= WR; i++)
        for (int v = 0; v < 2; v++) if (M->gb[i][v]) cudaGraphExecDestroy(M->gb[i][v]);
    if (M->rep_h) cudaFreeHost(M->rep_h);
    if (M->rt_h) cudaFreeHost(M->rt_h);
    if (M->sq_h) cudaFreeHost(M->sq_h);
    if (M->fd_h) cudaFreeHost(M->fd_h);
    if (M->hsq_h) cudaFreeHost(M->hsq_h);
    if (M->fd_ev) cudaEventDestroy(M->fd_ev);
    if (M->dir_d) cudaFree(M->dir_d);
    for (int i = 0; i < M->nsl; i++) sm_dbuf_free(M->g, &M->sl[i].b);
    free(M->sl);
    free(M->pc);
    free(M->ch);
    free(M->ov);
    sm_dbuf_free(M->g, &M->wsb);
    free(M);
}

// ---------------------------------------------------------------- 每個 slot 的 KV（分頁的排列、一層：cap / 64 頁連續放，頁表 [cap / 64] 在最後）
static size_t mkv_bytes(int cap) { return (size_t)(cap / KOPS_KV_PAGE) * (KOPS_KV_LBYTES + 8); }
static bool mkv_layout(kops_kv *kv, char *p, int cap, cudaStream_t s) {
    const int npt = cap / KOPS_KV_PAGE;
    uint64_t *pt = (uint64_t *)(p + (size_t)npt * KOPS_KV_LBYTES), *h = malloc((size_t)npt * 8);
    if (!h) return false;
    for (int i = 0; i < npt; i++) h[i] = (uint64_t)(uintptr_t)(p + (size_t)i * KOPS_KV_LBYTES);
    const bool ok = cudaMemcpyAsync(pt, h, (size_t)npt * 8, cudaMemcpyHostToDevice, s) == cudaSuccess; // pageable：回傳時已經拷到暫存
    free(h);
    *kv = (kops_kv){pt, 0, cap};
    return ok;
}
// slot sid 的 KV 至少到位置 need（不含；超過上限時取上限，至少要 min）；長大時複製舊的內容（同 eng_kv_reserve 的成長規則；會等 GPU）
static bool mkv_need(eng_mtp4 *M, eng *E, int sid, int need, int min) {
    mslot *L = &M->sl[sid];
    if (need > M->capmax) need = M->capmax;
    if (min > need) return fail("MTP 的 KV：位置 %d 超過上限 %d", min, M->capmax);
    if (need <= L->kv.cap) return true;
    const int c0 = L->kv.cap, step = c0 / 4 > E_KV_ALIGN ? c0 / 4 : E_KV_ALIGN;
    int cap = c0 + step > need ? c0 + step : need;
    cap = (cap + E_KV_ALIGN - 1) / E_KV_ALIGN * E_KV_ALIGN;
    if (cap > M->capmax) cap = M->capmax;
    sm_dbuf nb;
    if (!sm_dbuf_new(E->g, mkv_bytes(cap), &nb)) return fail("MTP 的 KV %d tokens：%s", cap, sm_gpu_error());
    kops_kv n;
    if (!mkv_layout(&n, nb.dev, cap, E->s)) { sm_dbuf_free(E->g, &nb); return fail("MTP 的 KV 頁表"); }
    if (c0) {
        CU(cudaMemcpyAsync(nb.dev, L->b.dev, (size_t)(c0 / KOPS_KV_PAGE) * KOPS_KV_LBYTES, cudaMemcpyDeviceToDevice, E->s)); // 頁連續：前 c0 / 64 頁照搬
        CU(cudaStreamSynchronize(E->s));
        sm_dbuf_free(E->g, &L->b);
    } else CU(cudaMemsetAsync(nb.dev, 0, (size_t)(cap / KOPS_KV_PAGE) * KOPS_KV_LBYTES, E->s));
    L->b = nb;
    L->kv = n;
    L->gen++;
    return true;
}
// slot sid 的 MTP KV 佔的裝置記憶體；ntok 個 token 的對話最多佔多少（mkv_need 一次至少長 1/4：長到 ntok 時，
// 容量最多是 ntok 的 1.25 倍，不超過 capmax）；slot 釋放時一起放掉
size_t eng_mtp4_slot_bytes(const eng_mtp4 *M, int sid) { return sid >= 0 && sid < M->nsl ? M->sl[sid].b.size : 0; }
size_t eng_mtp4_kv_bytes(const eng_mtp4 *M, int ntok) {
    const int64_t c = (int64_t)ntok + (ntok / 4 > E_KV_ALIGN ? ntok / 4 : E_KV_ALIGN);
    return mkv_bytes(c > M->capmax ? M->capmax : (int)((c + E_KV_ALIGN - 1) / E_KV_ALIGN * E_KV_ALIGN));
}
void eng_mtp4_slot_free(eng_mtp4 *M, int sid) {
    if (sid < 0 || sid >= M->nsl) return;
    mslot *L = &M->sl[sid];
    sm_dbuf_free(M->g, &L->b); // cudaFree 會等裝置上的工作做完
    L->kv = (kops_kv){0};
    L->gen++;
    L->last_pos = -1;
}

eng_mtp4 *eng_mtp4_open(eng *E, int K, char *err, size_t errlen) {
    err[0] = 0;
    const sm_model *m = E->m;
    if (!m->has_mtp) return NULL;
    eng_mtp4 *M = calloc(1, sizeof *M);
    M->g = E->g;
    M->K = K < 1 ? 1 : K > MTP4_KMAX ? MTP4_KMAX : K;
    M->gg = E->gguf;
    if (M->gg) {
        if (!bind_gg(M, E, err, errlen)) { eng_mtp4_close(M); return NULL; }
    } else {
        bool ok = true;
        const sm_layer *L = &m->mtp;
        M->fc_e = bf(E, &m->mtp_fc_emb, &ok);
        M->fc_h = bf(E, &m->mtp_fc_hidden, &ok);
        M->norm_e = dv(E, m->mtp_norm_emb);
        M->norm_h = dv(E, m->mtp_norm_hidden);
        hcb(E, &L->attn_hc, &M->ahc, &ok);
        hcb(E, &L->mlp_hc, &M->mhc, &ok);
        hcb(E, &m->mtp_mixer, &M->fhc, &ok);
        const sm_attn *A = &L->att;
        M->q = bf(E, &A->q, &ok);
        M->k = bf(E, &A->k, &ok);
        M->v = bf(E, &A->v, &ok);
        M->o = bf(E, &A->o, &ok);
        M->idx = bf(E, &A->idx_q, &ok); // index_qk_proj [640][2048]：indexer q 512 列 + raw k 128 列相鄰
        if (A->idx_k.t != A->idx_q.t || A->idx_k.off != A->idx_q.off + (uint64_t)A->idx_q.out * A->idx_q.row_bytes) ok = false;
        M->qn = (kops_w){dv(E, A->q_norm), KOPS_F32};
        M->kn = (kops_w){dv(E, A->k_norm), KOPS_F32};
        M->iqn = (kops_w){dv(E, A->idx_q_norm), KOPS_F32};
        M->ikn = (kops_w){dv(E, A->idx_k_norm), KOPS_F32};
        const sm_moe *Mo = &L->moe;
        M->wr = (kops_w){bf(E, &Mo->router, &ok), KOPS_BF16};
        M->wsg = (kops_w){bf(E, &Mo->sh_gate_w, &ok), KOPS_BF16};
        M->sg = bf(E, &Mo->sh_gate, &ok);
        M->su = bf(E, &Mo->sh_up, &ok);
        M->sd = bf(E, &Mo->sh_down, &ok);
        if (!ok || !M->norm_e || !M->norm_h || !M->qn.p || !M->kn.p || !M->iqn.p || !M->ikn.p || M->fhc.inject) {
            snprintf(err, errlen, "MTP 的權重不是 BF16 或不在 GPU 上");
            eng_mtp4_close(M);
            return NULL;
        }
        const sm_strata *sf = m->mtp_file;
        if (!sf || !sf->dir || sf->ndir < E_E || Mo->sxd) { snprintf(err, errlen, "MTP 的 expert 目錄不對"); eng_mtp4_close(M); return NULL; }
        if (cudaMalloc(&M->dir_d, (size_t)E_E * sizeof(kq_sx_ent)) != cudaSuccess ||
            cudaMemcpy(M->dir_d, sf->dir, (size_t)E_E * sizeof(kq_sx_ent), cudaMemcpyHostToDevice) != cudaSuccess) {
            snprintf(err, errlen, "MTP 的 expert 目錄放進 GPU 失敗");
            eng_mtp4_close(M);
            return NULL;
        }
        M->moe = (kq_sxmoe){dv(E, Mo->slab), (const kq_sx_ent *)M->dir_d, E_E, E_D, E_FF, E_TOPK, 0};
    }
    M->lm = E->lm; // draft head：lm_head 的前 SALMON_MTP_VOCAB 列（預設 MTP4_VOCAB，同 Strata）
    M->lm.N = getenv("SALMON_MTP_VOCAB") ? atoi(getenv("SALMON_MTP_VOCAB")) : MTP4_VOCAB;
    if (M->lm.N < 1024 || M->lm.N > E_V) M->lm.N = MTP4_VOCAB;
    M->capmax = (E->max_ctx + E_TMAX + E_KV_ALIGN - 1) / E_KV_ALIGN * E_KV_ALIGN; // 同 eng_core.c 的 kv_cap_max
    M->nsl = E->nslots;
    M->sl = calloc((size_t)M->nsl, sizeof(mslot));
    for (int i = 0; i < M->nsl; i++) M->sl[i].last_pos = -1;
    // hook 一次最多幾列（kpf 一段、或一次 encode）：每塊 ≤ HR 列，片數 ≤ 序列數 + 塊數
    // （沒有 kpf 時（E->pf = NULL，例如還沒接上 prefill 的 GGUF 模型）hook 一次最多一次 encode 的列）
    const int pft = E->pf ? eng_pf_tmax(E) : 0, rmax = pft > E_BMAX ? pft : E_BMAX;
    M->cmax = rmax / HR + 1 + E_BMAX;
    M->pmax = M->cmax + E_BMAX;
    M->fdn = 3 * rmax + 3 * M->pmax;
    M->pc = calloc((size_t)M->pmax, sizeof(mpiece));
    M->ch = calloc((size_t)M->cmax, sizeof(mchunk));
    M->ovcap = M->pmax + SM_IMG_MAX;
    M->ov = calloc((size_t)M->ovcap, sizeof(mov));
    const size_t T = WR, F = HR;
    if (M->gg) { // kq_gemm 的工作區：這裡用到的所有 (N, K, 列數) 取最大（hook 一塊 ≤ HR 列，fc_hidden 每列 4 條流）
        const int sh[][3] = {{E_D, E_D, 4 * HR}, {E_D, E_D, HR}, {1024, E_D, HR}, {E_QG, E_D, WR}, {E_D, E_AY, WR}, {E_D, E_FF, WR}, {M->lm.N, E_D, WR}};
        for (size_t i = 0; i < sizeof sh / sizeof sh[0]; i++) {
            const size_t b = kq_gemm_ws_bytes(KQ_Q8_0, sh[i][0], sh[i][1], sh[i][2]);
            if (!b) { snprintf(err, errlen, "MTP（GGUF）：kq_gemm 不支援 %d × %d × %d", sh[i][0], sh[i][1], sh[i][2]); eng_mtp4_close(M); return NULL; }
            if (b > M->gws_n) M->gws_n = b;
        }
    }
    struct { void **p; size_t n; } a[] = {
        {(void **)&M->e, F * E_D * 4}, {(void **)&M->en, F * E_D * 4}, {(void **)&M->e2, F * E_D * 4},
        {(void **)&M->HN, F * E_HCD * 4}, {(void **)&M->H2, (F + (size_t)M->nsl) * E_HCD * 4}, {(void **)&M->Rm, F * E_HCD * 4},
        {(void **)&M->hn, F * E_HCD * 4}, {(void **)&M->u, F * E_HCD * 4},
        {(void **)&M->tr, F * E_TR * 4}, {(void **)&M->trot, F * E_LR * 4}, {(void **)&M->x, F * E_D * 4}, {(void **)&M->xr, F * E_D * 4},
        {(void **)&M->pd, (size_t)KOPS_NBMAX * E_HC * KOPS_HC_PDS * 4},
        {(void **)&M->qg, T * E_QG * 4}, {(void **)&M->kk, F * 512 * 4}, {(void **)&M->vv, F * 512 * 4}, {(void **)&M->iqk, F * E_IQK * 4},
        {(void **)&M->aq, T * E_AY * 4}, {(void **)&M->iq, T * 512 * 4}, {(void **)&M->ay, T * E_AY * 4}, {(void **)&M->out, T * E_D * 4},
        {(void **)&M->rlg, T * (E_E + 1) * 4}, {(void **)&M->wts, T * (E_TOPK + 1) * 4}, {(void **)&M->w10, T * E_TOPK * 4}, {(void **)&M->sgw, T * 4},
        {(void **)&M->shg, T * E_FF * 4}, {(void **)&M->shu, T * E_FF * 4}, {(void **)&M->shh, T * E_FF * 4}, {(void **)&M->shy, T * E_D * 4},
        {(void **)&M->H, T * E_TOPK * E_FF * 4}, {(void **)&M->mws, T * E_TOPK * E_D * 4}, {(void **)&M->lg, T * (size_t)M->lm.N * 4},
        {&M->qxr, kq_qx_bytes(E_D, (int)T)},
        {(void **)&M->inj[0], F * 16 * 4}, {(void **)&M->inj[1], F * 16 * 4}, {&M->a16, kpf_gemm_act_bytes(KPF_GF_F16, (int)F * E_HC, E_D)},
        {(void **)&M->ids, T * 4}, {(void **)&M->src, T * 4}, {(void **)&M->posk, T * 4}, {(void **)&M->eids, T * E_TOPK * 4},
        {(void **)&M->jn, T * 2 * 4}, {(void **)&M->dtok, (size_t)MTP4_KMAX * T * 4},
        {(void **)&M->rt_d, (2 * T + 4) * 4}, {(void **)&M->sq_d, T * sizeof(kops_seq)},
        {(void **)&M->fd_d, (size_t)M->fdn * 4}, {(void **)&M->hsq_d, (size_t)M->pmax * sizeof(kops_seq)},
        {(void **)&M->rep_d, T * sizeof(mtp4_rep)},
        // GGUF 才配（官方是 0 位元組：上面各塊的位置不變）
        {&M->gws, M->gws_n}, {&M->qxg, M->gg ? kq_qx_bytes(E_D, (int)F) : 0}, {&M->qay, M->gg ? kq_qx_bytes(E_AY, (int)T) : 0},
        {&M->qsh, M->gg ? kq_qx_bytes(E_FF, (int)T) : 0},
    };
    size_t tot = 0;
    for (size_t i = 0; i < sizeof a / sizeof a[0]; i++) tot += (a[i].n + 255) / 256 * 256;
    if (!M->pc || !M->ch || !M->ov || !sm_dbuf_new(E->g, tot, &M->wsb) || cudaMallocHost((void **)&M->rep_h, T * sizeof(mtp4_rep)) != cudaSuccess ||
        cudaMallocHost((void **)&M->rt_h, (2 * T + 4) * 4) != cudaSuccess || cudaMallocHost((void **)&M->sq_h, T * sizeof(kops_seq)) != cudaSuccess ||
        cudaMallocHost((void **)&M->fd_h, (size_t)M->fdn * 4) != cudaSuccess ||
        cudaMallocHost((void **)&M->hsq_h, (size_t)M->pmax * sizeof(kops_seq)) != cudaSuccess ||
        cudaEventCreateWithFlags(&M->fd_ev, cudaEventDisableTiming) != cudaSuccess) {
        snprintf(err, errlen, "MTP 的工作區：%s", sm_gpu_error());
        eng_mtp4_close(M);
        return NULL;
    }
    memset(M->sq_h, 0, T * sizeof(kops_seq));
    memset(M->hsq_h, 0, (size_t)M->pmax * sizeof(kops_seq));
    cudaMemset(M->wsb.dev, 0, tot);
    char *p = M->wsb.dev;
    for (size_t i = 0; i < sizeof a / sizeof a[0]; i++) { *a[i].p = p; p += (a[i].n + 255) / 256 * 256; }
    cudaDeviceSynchronize();
    return M;
}

// ---------------------------------------------------------------- forward
// kops_bf16_mv：所有列一次（每列的算式與列數無關）
static bool bmv(eng *E, int n, int nm, const kops_mv *mm, int K, const float *x) {
    KO(kops_bf16_mv(E->s, n, nm, mm, K, x, K));
    return true;
}
// 同上；tc 且 n > 8 時改走 kpf 的 tensor core GEMM（x 轉 FP16 一次，BF16 權重每個矩陣讀一次；不與 bmv 逐位元相同），n ≤ HR·HC
static bool mmul(eng_mtp4 *M, eng *E, bool tc, int n, int nm, const kops_mv *mm, int K, const float *x) {
    if (!tc || n <= KOPS_NBMAX) return bmv(E, n, nm, mm, K, x);
    kpf_gact a;
    KF(kpf_gemm_act(E->s, KPF_GF_F16, n, K, x, K, M->a16, &a));
    for (int i = 0; i < nm; i++) {
        const kpf_gw w = {mm[i].W, KQ_BF16, mm[i].N, K, KPF_GF_F16, NULL};
        KF(kpf_gemm(E->s, &a, &w, mm[i].y, mm[i].ldy, KPF_GM_STORE, NULL, 0));
    }
    return true;
}

// hyper-connection（BF16、無旋轉）：h [n][HCD]；out 不是 NULL 時先 h += out·js(ii)（寫回）；io：這個 HC 的 inject 部分和
// （NULL = 不要：hook 只寫 KV；mixer 本來就沒有 inject）。結果 x [n][D]；xr = FWHT-128(x)（S8_K 的 routed expert / lm_head 用）只在 want_xr 時算。
// n ≤ 8：融合的 kops_hc（兩個 kernel）；> 8：kops_hc_pre（不寫 rot）→ GEMM → kops_hc_act（未旋轉的 silu(t / HC)）→ GEMM → kops_hc_mix
static bool hc_bf(eng_mtp4 *M, eng *E, int n, const kops_hc_w *w, float *h, const float *out, const float *ii, float *io, bool want_xr) {
    cudaStream_t s = E->s;
    const kops_hc_w hw = {w->norm, w->down, w->up, io ? w->inject : NULL};
    if (n <= KOPS_NBMAX) {
        KO(kops_hc(s, n, &hw, out != NULL, h, out, ii, io, M->x, M->pd));
        if (want_xr) KO(kops_fwht128(s, n, E_D, M->x, M->xr));
        return true;
    }
    KO(kops_hc_pre(s, n, h, out, ii, w->norm, M->hn, NULL));
    kops_mv mm[2] = {{w->down, E_LR, M->tr, E_TR}, {hw.inject, E_HC, M->tr + E_LR, E_TR}};
    if (!mmul(M, E, true, n, hw.inject ? 2 : 1, mm, E_HCD, M->hn)) return false;
    KO(kops_hc_act(s, n, M->tr, E_TR, hw.inject ? M->tr + E_LR : NULL, E_TR, M->trot, io));
    kops_mv mu = {w->up, E_HCD, M->u, E_HCD};
    if (!mmul(M, E, true, n, 1, &mu, E_LR, M->trot)) return false;
    KO(kops_hc_mix(s, n, M->hn, M->u, M->x, want_xr ? M->xr : NULL));
    return true;
}

// kops_attn_prep（k / v / indexer 在 kk、vv、iqk 的第 r 列起）：slot sid 有圖時 rope 位置照它的位置表（kops_attn_prep_v；同主模型）
static bool prep(eng_mtp4 *M, eng *E, int sid, int n, const int32_t *pos, const float *qg, int r, const kops_kv *kv, float *q, float *iq) {
    const eng_slot *S = sid >= 0 && sid < E->nslots ? &E->slots[sid] : NULL;
    if (S && S->nimg)
        KO(kops_attn_prep_v(E->s, n, pos, S->vt_d, qg, M->kk + (size_t)r * 512, M->vv + (size_t)r * 512, M->iqk + (size_t)r * E_IQK, M->qn, M->kn, M->iqn,
                            M->ikn, kv, q, iq));
    else
        KO(kops_attn_prep(E->s, n, pos, qg, M->kk + (size_t)r * 512, M->vv + (size_t)r * 512, M->iqk + (size_t)r * E_IQK, M->qn, M->kn, M->iqn, M->ikn, kv,
                          q, iq));
    return true;
}

// ---------------------------------------------------------------- GGUF 的 forward（M->gg；算式同下面官方的 emb / hid / body / head / feed_chunk）
// 量化好的 activation（kq_qx，容量 cap 列）第 r 列起：讀的 view、寫的 kops_qx
static kq_qx gqv(const void *buf, int K, int cap, int r) {
    kq_qx v = kq_qx_view(buf, K, cap);
    for (int i = 0; i < 3; i++) if (v.q[i]) v.q[i] += (size_t)r * K;
    v.xs += (size_t)r * (K / 64);
    return v;
}
static kops_qx gqo(void *buf, int K, int cap, int r) {
    const kq_qx v = gqv(buf, K, cap, r);
    return (kops_qx){{(int8_t *)v.q[0], (int8_t *)v.q[1], (int8_t *)v.q[2]}, (float *)v.xs};
}
// y [n][ldy] = W·x：x 是 FP32（kq_gemm 先量化成 kq_qx）或量化好的 qx（kq_gemm_qx）；scale 見 kq_gemm
static bool g8(eng_mtp4 *M, eng *E, const w8 *w, int n, const float *x, const kq_qx *qx, float *y, int ldy, const float *scale, unsigned fl) {
    if (qx) KQ(kq_gemm_qx(E->s, w->p, KQ_Q8_0, w->N, w->K, qx, y, ldy, scale, n, M->gws, M->gws_n, fl));
    else KQ(kq_gemm(E->s, w->p, KQ_Q8_0, w->N, w->K, x, w->K, y, ldy, scale, n, M->gws, M->gws_n, fl));
    return true;
}
// HC（BF16，kops_hcb）：h [n][HCD]；out 不是 NULL 時先 h += out·js(ii)（寫回）；io：inject 的部分和（NULL = 不要）。x [n][D] 與 x 的量化
// （qxg 的前 n 列）。kops_hcb 一次 ≤ KOPS_HCB_NBMAX 列，每個 token 的結果與列數無關，所以 hook 的一塊（≤ HR 列）分段做結果相同
static bool hcb_gg(eng_mtp4 *M, eng *E, int n, const kops_hc_w *w, float *h, const float *out, const float *ii, float *io) {
    for (int r = 0; r < n; r += KOPS_HCB_NBMAX) {
        const int m = n - r < KOPS_HCB_NBMAX ? n - r : KOPS_HCB_NBMAX;
        const kops_qx xq = gqo(M->qxg, E_D, HR, r);
        KO(kops_hcb(E->s, m, h + (size_t)r * E_HCD, out ? out + (size_t)r * E_D : NULL, ii ? ii + (size_t)r * E_HC * E_HC : NULL, w->norm, w->down,
                    io ? w->inject : NULL, w->up, io ? io + (size_t)r * E_HC * E_HC : NULL, M->x + (size_t)r * E_D, &xq));
    }
    return true;
}
// vision：e 的圖片列換成 vision embedding（kops_embed 之後、rmsnorm 之前）
static bool ovput(eng_mtp4 *M, eng *E, const mov *ov, int nov) {
    for (int k = 0; k < nov; k++)
        CU(cudaMemcpyAsync(M->e + (size_t)ov[k].a * E_D, ov[k].src, (size_t)ov[k].m * E_D * 4, cudaMemcpyDeviceToDevice, E->s));
    return true;
}
// e2 [T][D] = fc_embedding·rmsnorm(embed(ids))（embed 是主檔的 Q8_0 token_embd；ov：圖片列換成 vision embedding）
static bool emb_gg(eng_mtp4 *M, eng *E, int T, const int32_t *ids, const mov *ov, int nov) {
    KO(kops_embed(E->s, T, KOPS_Q8_0, E->embed, ids, 1, M->e, E_D));
    if (!ovput(M, E, ov, nov)) return false;
    KO(kops_rmsnorm(E->s, T, E_D, M->e, M->en, (kops_w){M->norm_e, KOPS_F32}, 1));
    return g8(M, E, &M->ge, T, M->en, NULL, M->e2, E_D, NULL, 0);
}
// H2 的前 T 列 = fc_hidden·rmsnorm_flat(h + out·js)（每條流一列：T × 4 列）
static bool hid_gg(eng_mtp4 *M, eng *E, int T, const float *h, const float *out, const float *inj) {
    EK(mtp4_hnorm(E->s, T, h, out, inj, M->norm_h, M->HN));
    return g8(M, E, &M->gh, T * E_HC, M->HN, NULL, M->H2, E_D, NULL, 0);
}
// 同 body（參數相同）。最後的殘差（Rm += out·js(inj[0])）留給接著的 head_gg 的 mixer HC 一起做（body 之後一定是 head）
static bool body_gg(eng_mtp4 *M, eng *E, int T, const float *R, const int32_t *hidx, const int32_t *ids, int ns, const bseg *sg, const kops_seq *sq) {
    cudaStream_t s = E->s;
    if (R && !hid_gg(M, E, T, R, NULL, NULL)) return false;
    if (!emb_gg(M, E, T, ids, NULL, 0)) return false;
    EK(mtp4_bcast(s, T, hidx, NULL, M->H2, M->e2, M->Rm));
    // attention：q、[k | v]（一次）吃 x 的量化；indexer（BF16 [q 512 | k 128]）吃 x
    if (!hcb_gg(M, E, T, &M->ahc, M->Rm, NULL, NULL, M->inj[1])) return false;
    const kq_qx xq = gqv(M->qxg, E_D, HR, 0);
    const kq_mv_part kv[2] = {{M->gk.p, KQ_Q8_0, 512, M->kk, 512}, {M->gv.p, KQ_Q8_0, 512, M->vv, 512}};
    if (!g8(M, E, &M->gq, T, NULL, &xq, M->qg, E_QG, NULL, 0)) return false;
    KQ(kq_gemm_qx_multi(s, kv, 2, E_D, &xq, NULL, T, M->gws, M->gws_n, 0));
    const kops_mv im = {M->idx, E_IQK, M->iqk, E_IQK};
    KO(kops_bf16_mv(s, T, 1, &im, E_D, M->x, E_D));
    // attention 的輸出 y 不旋轉、同時量化（o_proj 是原始基底的 Q8_0）
    if (sq) {
        const kops_qx yq = gqo(M->qay, E_AY, WR, 0);
        KO((M->sqv ? kops_attn_prep_ms_v : kops_attn_prep_ms)(s, ns, sq, 0, M->qg, M->kk, M->vv, M->iqk, M->qn, M->kn, M->iqn, M->ikn, M->aq, M->iq));
        KO(kops_qsa_select_ms(s, ns, sq, 0, M->capmax, M->iq, E->score, E->smax, E->sel));
        KO(kops_attn_ms(s, ns, sq, 0, M->capmax, M->aq, E->sel, 0, M->qg, E->part, E->attws_ms, M->ay, 0, &yq));
    } else
        for (int i = 0; i < ns; i++) {
            const bseg *g = &sg[i];
            const kops_kv *kvp = &M->sl[g->sid].kv;
            const int r = g->r0, n = g->n;
            const kops_qx yq = gqo(M->qay, E_AY, WR, r);
            if (!prep(M, E, g->sid, n, g->pos, M->qg + (size_t)r * E_QG, r, kvp, M->aq + (size_t)r * E_AY, M->iq + r * 512)) return false;
            KO(kops_qsa_select(s, n, g->pos, M->iq + r * 512, kvp, E->score, E->smax, E->sel));
            KO(kops_attn(s, n, g->pos, M->aq + (size_t)r * E_AY, kvp, E->sel, 0, M->qg + (size_t)r * E_QG, E->part, E->attws, M->ay + (size_t)r * E_AY, 0, &yq));
        }
    const kq_qx ayq = gqv(M->qay, E_AY, WR, 0);
    if (!g8(M, E, &M->go, T, NULL, &ayq, M->out, E_D, NULL, 0)) return false;
    // MoE：shared expert（gate / up 一次 → silu(g)·u 與它的量化 → down × sigmoid(shared gate) 寫進 out）＋ routed（Q8 slab，加進 out）
    if (!hcb_gg(M, E, T, &M->mhc, M->Rm, M->out, M->inj[1], M->inj[0])) return false;
    KO(kops_router(s, T, M->wr, M->wsg, M->x, M->rlg, M->eids, M->wts, M->w10, M->sgw, NULL));
    const kq_mv_part gu[2] = {{M->gsg.p, KQ_Q8_0, E_FF, M->shg, E_FF}, {M->gsu.p, KQ_Q8_0, E_FF, M->shu, E_FF}};
    KQ(kq_gemm_qx_multi(s, gu, 2, E_D, &xq, NULL, T, M->gws, M->gws_n, 0));
    const kops_qx hq = gqo(M->qsh, E_FF, WR, 0);
    KO(kops_silu_mul_qx(s, T, E_FF, M->shg, M->shu, M->shh, &hq));
    const kq_qx hqv = gqv(M->qsh, E_FF, WR, 0);
    if (!g8(M, E, &M->gsd, T, NULL, &hqv, M->out, E_D, M->sgw, 0)) return false;
    KQ(kq_sxmoe_q8_gate_up(s, &M->moe, &xq, M->eids, M->H, T, 0));
    KQ(kq_sxmoe_q8_down(s, &M->moe, M->H, M->eids, M->w10, M->mws, M->out, E_D, T, KQ_ACC));
    return true;
}
// 同 head：先套用 body_gg 留下的殘差（Rm += out·js(inj[0])，寫回 Rm：下一步的 h），mixer HC → lm_head（主檔 Q8_0 output 的前 lm.N 列）
static bool head_gg(eng_mtp4 *M, eng *E, int B, int k) {
    if (!hcb_gg(M, E, B, &M->fhc, M->Rm, M->out, M->inj[0], NULL)) return false;
    const kq_qx xq = gqv(M->qxg, E_D, HR, 0);
    const w8 lm = {M->lm.p, M->lm.N, E_D};
    if (!g8(M, E, &lm, B, NULL, &xq, M->lg, M->lm.N, NULL, 0)) return false;
    EK(mtp4_head(E->s, B, M->lg, M->lm.N, M->lm.N, M->rep_d, k, M->dtok + (size_t)k * WR));
    return true;
}
// 同 feed_chunk 的 attention 部分（hid / emb / bcast / rows 共用）：attn HC → [k | v]、indexer → 寫 KV
static bool feed_kv_gg(eng_mtp4 *M, eng *E, const mchunk *C) {
    cudaStream_t s = E->s;
    if (!hcb_gg(M, E, C->O, &M->ahc, M->Rm, NULL, NULL, NULL)) return false;
    const kq_qx xq = gqv(M->qxg, E_D, HR, 0);
    const kq_mv_part kv[2] = {{M->gk.p, KQ_Q8_0, 512, M->kk, 512}, {M->gv.p, KQ_Q8_0, 512, M->vv, 512}};
    KQ(kq_gemm_qx_multi(s, kv, 2, E_D, &xq, NULL, C->O, M->gws, M->gws_n, 0));
    const kops_mv im = {M->idx, E_IQK, M->iqk, E_IQK};
    KO(kops_bf16_mv(s, C->O, 1, &im, E_D, M->x, E_D));
    return true;
}

// e2 [T][D] = fc_embedding·rmsnorm(embed(ids))（ov：圖片列換成 vision embedding）
static bool emb(eng_mtp4 *M, eng *E, int T, const int32_t *ids, const mov *ov, int nov) {
    if (M->gg) return emb_gg(M, E, T, ids, ov, nov);
    KO(kops_embed(E->s, T, KOPS_S8_K, E->embed, ids, 1, M->e, E_D));
    if (!ovput(M, E, ov, nov)) return false;
    KO(kops_rmsnorm(E->s, T, E_D, M->e, M->en, (kops_w){M->norm_e, KOPS_F32}, 1));
    kops_mv fe = {M->fc_e, E_D, M->e2, E_D};
    return mmul(M, E, T > KOPS_NBMAX, T, 1, &fe, E_D, M->en);
}
// H2 的前 T 列 = fc_hidden·rmsnorm_flat(h + out·js)（fc_hidden 套在每條流：T × 4 列；out = NULL：h 已經是完整的殘差流）
static bool hid(eng_mtp4 *M, eng *E, int T, const float *h, const float *out, const float *inj) {
    if (M->gg) return hid_gg(M, E, T, h, out, inj);
    EK(mtp4_hnorm(E->s, T, h, out, inj, M->norm_h, M->HN));
    kops_mv fh = {M->fc_h, E_D, M->H2, E_D};
    return mmul(M, E, T > KOPS_NBMAX, T * E_HC, 1, &fh, E_D, M->HN);
}

// T 列（≤ WR）：第 t 列的 fc_hidden 在 H2[hidx[t]]（R 不是 NULL：先算 R 的 T 列 → H2 的前 T 列，hidx = NULL）、token ids[t]（裝置）；
// sg[0 … ns)：各段（slot、列、位置）。結果 Rm [T][HCD]（MTP 這層之後的完整殘差流，mixer 之前，可以就是 R）；KV 寫到各段 slot 的位置。
// sq（裝置的多序列表，NULL = 不用）：每段 1 列時 attention 三步各一個 kernel；否則每段各自算。
// T > 8（並發）時 BF16 矩陣走 tensor core（mmul：權重讀一次）：只影響猜測，驗證決定輸出；≤ 8 列（單一對話）走 kops_bf16_mv
static bool body(eng_mtp4 *M, eng *E, int T, const float *R, const int32_t *hidx, const int32_t *ids, int ns, const bseg *sg, const kops_seq *sq) {
    if (M->gg) return body_gg(M, E, T, R, hidx, ids, ns, sg, sq);
    cudaStream_t s = E->s;
    const bool tc = T > KOPS_NBMAX;
    if (R && !hid(M, E, T, R, NULL, NULL)) return false;
    if (!emb(M, E, T, ids, NULL, 0)) return false;
    EK(mtp4_bcast(s, T, hidx, NULL, M->H2, M->e2, M->Rm));
    // attention
    if (!hc_bf(M, E, T, &M->ahc, M->Rm, NULL, NULL, M->inj[1], false)) return false;
    kops_mv qa[4] = {{M->q, E_QG, M->qg, E_QG}, {M->k, 512, M->kk, 512}, {M->v, 512, M->vv, 512}, {M->idx, E_IQK, M->iqk, E_IQK}};
    if (!mmul(M, E, tc, T, 4, qa, E_D, M->x)) return false;
    if (sq) {
        KO((M->sqv ? kops_attn_prep_ms_v : kops_attn_prep_ms)(s, ns, sq, 0, M->qg, M->kk, M->vv, M->iqk, M->qn, M->kn, M->iqn, M->ikn, M->aq, M->iq));
        KO(kops_qsa_select_ms(s, ns, sq, 0, M->capmax, M->iq, E->score, E->smax, E->sel));
        KO(kops_attn_ms(s, ns, sq, 0, M->capmax, M->aq, E->sel, 0, M->qg, E->part, E->attws_ms, M->ay, 0, NULL));
    } else
        for (int i = 0; i < ns; i++) {
            const bseg *g = &sg[i];
            const kops_kv *kv = &M->sl[g->sid].kv;
            const int r = g->r0, n = g->n;
            if (!prep(M, E, g->sid, n, g->pos, M->qg + (size_t)r * E_QG, r, kv, M->aq + (size_t)r * E_AY, M->iq + r * 512)) return false;
            KO(kops_qsa_select(s, n, g->pos, M->iq + r * 512, kv, E->score, E->smax, E->sel));
            KO(kops_attn(s, n, g->pos, M->aq + (size_t)r * E_AY, kv, E->sel, 0, M->qg + (size_t)r * E_QG, E->part, E->attws, M->ay + (size_t)r * E_AY, 0, NULL));
        }
    kops_mv om = {M->o, E_D, M->out, E_D};
    if (!mmul(M, E, tc, T, 1, &om, E_AY, M->ay)) return false;
    // MoE
    if (!hc_bf(M, E, T, &M->mhc, M->Rm, M->out, M->inj[1], M->inj[0], true)) return false;
    KO(kops_router(s, T, M->wr, M->wsg, M->x, M->rlg, M->eids, M->wts, M->w10, M->sgw, NULL)); // 所有 token 一次（每個 token 各自選）
    kops_mv gu[2] = {{M->sg, E_FF, M->shg, E_FF}, {M->su, E_FF, M->shu, E_FF}};
    if (!mmul(M, E, tc, T, 2, gu, E_D, M->x)) return false;
    KO(kops_silu_mul(s, T * E_FF, M->shg, M->shu, M->shh));
    kops_mv dm = {M->sd, E_D, M->shy, E_D};
    if (!mmul(M, E, tc, T, 1, &dm, E_FF, M->shh)) return false;
    KQ(kq_qact(s, M->xr, E_D, E_D, T, M->qxr, WR, 0));
    const kq_qx qx = kq_qx_view(M->qxr, E_D, WR);
    KQ(kq_sxmoe_gate_up(s, &M->moe, &qx, M->eids, M->H, T, 0));
    KQ(kq_sxmoe_fwht_down(s, &M->moe, M->H, M->eids, M->w10, M->mws, M->out, E_D, T, 0));
    EK(mtp4_shadd(s, T, M->out, M->shy, M->sgw));
    KO(kops_resid(s, T, M->Rm, M->out, M->inj[0]));
    return true;
}

// B 列（Rm 的前 B 列）→ mixer → lm_head 前 lm.N 列 → rep[i].dr[k]、pr[k]、dtok[k][i]
static bool head(eng_mtp4 *M, eng *E, int B, int k) {
    if (M->gg) return head_gg(M, E, B, k);
    if (!hc_bf(M, E, B, &M->fhc, M->Rm, NULL, NULL, NULL, true)) return false;
    KQ(kq_matvec_ex(E->s, M->lm.p, M->lm.t, M->lm.N, M->lm.K, M->xr, E_D, M->lg, M->lm.N, NULL, B, 0));
    EK(mtp4_head(E->s, B, M->lg, M->lm.N, M->lm.N, M->rep_d, k, M->dtok + (size_t)k * WR));
    return true;
}

// 連續猜的第 k 步（k ≥ 1）：上一步的殘差流（Rm）、上一步的猜測 dtok[k − 1]，位置 p0[i] + j_i + k（jn = NULL：j = 0）。sq：多序列表（B ≥ 2）
static bool cstep(eng_mtp4 *M, eng *E, int B, eng_slot *const *sv, const kops_seq *sq, const int32_t *p0, const int32_t *jn, int k) {
    bseg sg[WR];
    for (int i = 0; i < B; i++) sg[i] = (bseg){sv[i]->id, i, 1, M->posk + i};
    EK(mtp4_pos(E->s, B, p0, jn, k, M->posk));
    return body(M, E, B, M->Rm, NULL, M->dtok + (size_t)(k - 1) * WR, B, sg, sq) && head(M, E, B, k);
}

// 多序列表 sq_h[0 … B)：slot sv[i] 的 MTP KV、位置 pos + i、第 i 列；上傳到 sq_d
static const kops_seq *seq_tab(eng_mtp4 *M, eng *E, int B, eng_slot *const *sv, const int32_t *pos) {
    M->sqv = false;
    for (int i = 0; i < B; i++) {
        M->sq_h[i].pos = (int32_t *)(pos + i);
        M->sq_h[i].row = i;
        M->sq_h[i].kv[0] = M->sl[sv[i]->id].kv;
        M->sq_h[i].vt = sv[i]->nimg ? sv[i]->vt_d : NULL; // vision：同主模型的 rope 位置
        M->sqv |= sv[i]->nimg > 0;
    }
    if (cudaMemcpyAsync(M->sq_d, M->sq_h, (size_t)B * sizeof(kops_seq), cudaMemcpyHostToDevice, E->s) != cudaSuccess) {
        fail("MTP：多序列表：%s", cudaGetErrorString(cudaGetLastError()));
        return NULL;
    }
    return M->sq_d;
}

// ---------------------------------------------------------------- hook：主模型每次 forward 之後寫 MTP 的 KV
// 一塊（≤ HR 列）：h 的列 → fc_hidden（H2 的前 m 列）、token → e2；輸出列 Rm = H2[hidx] + e2[eidx]（留著的列配這段的第一個 token、
// 其餘配段內的下一個）；各片最後一列的 fc_hidden 複製到 H2 的第 HR + sid 列留給下一段；attention 的 HC → k / v / indexer → 寫 KV
// （kops_attn_prep 的 q = NULL：只寫 KV；1 列輸出的片一個 kernel 一起寫）
static bool feed_chunk(eng_mtp4 *M, eng *E, const mchunk *C, const float *h, const float *out, const float *inj) {
    cudaStream_t s = E->s;
    const int32_t *fd = M->fd_d;
    if (!hid(M, E, C->m, h + (size_t)C->c0 * E_HCD, out ? out + (size_t)C->c0 * E_D : NULL, inj ? inj + (size_t)C->c0 * E_HC * E_HC : NULL))
        return false;
    if (C->O) {
        if (!emb(M, E, C->m, fd + C->ft, M->ov + C->ov0, C->nov)) return false;
        EK(mtp4_bcast(s, C->O, fd + C->fh, fd + C->fe, M->H2, M->e2, M->Rm));
    }
    if (C->nc) EK(mtp4_rows(s, C->nc, fd + C->fc, M->H2)); // bcast 讀完留著的列之後才蓋
    if (!C->O) return true;
    if (M->gg) {
        if (!feed_kv_gg(M, E, C)) return false;
    } else {
        if (!hc_bf(M, E, C->O, &M->ahc, M->Rm, NULL, NULL, NULL, false)) return false;
        kops_mv kv3[3] = {{M->k, 512, M->kk, 512}, {M->v, 512, M->vv, 512}, {M->idx, E_IQK, M->iqk, E_IQK}};
        if (!mmul(M, E, C->O > KOPS_NBMAX, C->O, 3, kv3, E_D, M->x)) return false;
    }
    if (C->ns)
        KO((C->msv ? kops_attn_prep_ms_v : kops_attn_prep_ms)(s, C->ns, M->hsq_d + C->s0, 0, NULL, M->kk, M->vv, M->iqk, M->qn, M->kn, M->iqn, M->ikn,
                                                              NULL, NULL));
    for (int k = 0; k < C->np; k++) {
        const mpiece *P = &M->pc[C->p0 + k];
        if (P->m < 2) continue;
        if (!prep(M, E, P->sid, P->m, fd + C->fp + k, NULL, P->o0, &M->sl[P->sid].kv, NULL, NULL)) return false;
    }
    return true;
}

bool eng_mtp4_feed(void *ctx, eng *E, const eng_mseq *q, int nq, const float *h, const float *out, const float *inj) {
    eng_mtp4 *M = ctx;
    // KV 的容量：跟著主模型 slot 的容量一起長（主模型 reserve 的時候就配好，hook 裡平常不必等 GPU）
    for (int i = 0; i < nq; i++) {
        const eng_slot *S = q[i].s;
        if (S->id >= 0 && S->id < M->nsl && !mkv_need(M, E, S->id, S->kvcap > q[i].pos + q[i].n + 1 ? S->kvcap : q[i].pos + q[i].n + 1, q[i].pos + q[i].n))
            return false;
    }
    CU(cudaEventSynchronize(M->fd_ev)); // 上一次的 fd_h / hsq_h 已經複製走（平常早就完成）
    // 分塊：一段依序切成片，每塊 ≤ HR 列、h 的列連續；同一個 slot 一塊只有一片（留著的列要在下一片讀之前複製好）
    int nc = 0, np_ = 0;
    mchunk *C = NULL;
    for (int i = 0; i < nq; i++) {
        const eng_slot *S = q[i].s;
        const int sid = S->id >= 0 && S->id < M->nsl ? S->id : -1;
        for (int t = 0; t < q[i].n;) {
            const int r = q[i].r0 + t;
            bool fresh = !C || C->c0 + C->m != r || C->m == HR;
            for (int k = 0; !fresh && sid >= 0 && k < C->np; k++) fresh = M->pc[C->p0 + k].sid == sid;
            if (fresh) {
                if (nc == M->cmax) return fail("MTP 的 hook：超過 %d 塊", M->cmax);
                C = &M->ch[nc++];
                *C = (mchunk){.c0 = r, .p0 = np_};
            }
            if (np_ == M->pmax) return fail("MTP 的 hook：超過 %d 片", M->pmax);
            const int n = q[i].n - t < HR - C->m ? q[i].n - t : HR - C->m;
            mpiece *P = &M->pc[np_++];
            *P = (mpiece){sid, C->m, n, q[i].pos + t, 0, C->O, 0, q[i].tok + t, S, r, q[i].ve};
            if (sid >= 0) {
                mslot *L = &M->sl[sid];
                P->valid = P->pos0 > 0 && L->last_pos == P->pos0 - 1;
                P->m = n - 1 + P->valid;
                L->last_pos = P->pos0 + n - 1;
            }
            C->np++;
            C->O += P->m;
            C->m += n;
            t += n;
        }
    }
    // 表（pinned）：一次複製
    int32_t *fd = M->fd_h;
    int f = 0, ns = 0, no = 0;
    for (int c = 0; c < nc; c++) {
        mchunk *C2 = &M->ch[c];
        C2->ov0 = no;
        C2->msv = false;
        C2->nc = 0;
        for (int k = 0; k < C2->np; k++) C2->nc += M->pc[C2->p0 + k].sid >= 0;
        C2->ft = f;
        C2->fh = C2->ft + C2->m;
        C2->fe = C2->fh + C2->O;
        C2->fp = C2->fe + C2->O;
        C2->fc = C2->fp + C2->np;
        f = C2->fc + 2 * C2->nc;
        if (f > M->fdn) return fail("MTP 的 hook：表 %d 項（上限 %d）", f, M->fdn);
        C2->s0 = ns;
        int ci = 0;
        for (int k = 0; k < C2->np; k++) {
            const mpiece *P = &M->pc[C2->p0 + k];
            memcpy(fd + C2->ft + P->a, P->tok, sizeof(int32_t) * (size_t)P->n);
            if (P->S->nimg) { // vision：圖片列的 token 換成合法的 id（kops_embed 讀），e 再換成 vision embedding（ve，這次 forward 的列）
                eng_vseg sg[SM_IMG_MAX];
                const int nv = eng_vsegs(P->S, P->pos0, P->n, sg, SM_IMG_MAX);
                for (int v = 0; v < nv; v++) {
                    if (!P->ve) return fail("MTP 的 hook：slot %d 位置 %d 的圖片列沒有 embedding", P->S->id, P->pos0 + sg[v].a);
                    if (no == M->ovcap) return fail("MTP 的 hook：圖片段超過 %d", M->ovcap);
                    for (int j = 0; j < sg[v].m; j++) fd[C2->ft + P->a + sg[v].a + j] = SM_IMG_TOKEN;
                    M->ov[no++] = (mov){P->a + sg[v].a, sg[v].m, P->ve + (size_t)(P->hr + sg[v].a) * E_D};
                }
            }
            if (P->sid < 0) continue;
            fd[C2->fp + k] = P->pos0 - P->valid;
            for (int o = 0; o < P->m; o++) {
                fd[C2->fh + P->o0 + o] = P->valid && !o ? HR + P->sid : P->a + o - P->valid;
                fd[C2->fe + P->o0 + o] = P->a + o + 1 - P->valid;
            }
            fd[C2->fc + ci] = P->a + P->n - 1;
            fd[C2->fc + C2->nc + ci++] = HR + P->sid;
            if (P->m == 1) {
                kops_seq *sq = &M->hsq_h[ns++];
                sq->pos = M->fd_d + C2->fp + k;
                sq->row = P->o0;
                sq->kv[0] = M->sl[P->sid].kv;
                sq->vt = P->S->nimg ? P->S->vt_d : NULL;
                C2->msv |= P->S->nimg > 0;
            }
        }
        C2->ns = ns - C2->s0;
        C2->nov = no - C2->ov0;
    }
    CU(cudaMemcpyAsync(M->fd_d, fd, sizeof(int32_t) * (size_t)f, cudaMemcpyHostToDevice, E->s));
    if (ns) CU(cudaMemcpyAsync(M->hsq_d, M->hsq_h, sizeof(kops_seq) * (size_t)ns, cudaMemcpyHostToDevice, E->s));
    CU(cudaEventRecord(M->fd_ev, E->s));
    for (int c = 0; c < nc; c++)
        if (!feed_chunk(M, E, &M->ch[c], h, out, inj)) return false;
    return true;
}

// ---------------------------------------------------------------- 猜測
static bool chain(eng_mtp4 *M, eng *E, int B, eng_slot *const *sv, const kops_seq *sq, const int32_t *p0, const int32_t *jn, int nk) {
    for (int k = 1; k < nk; k++)
        if (!cstep(M, E, B, sv, sq, p0, jn, k)) return false;
    return true;
}

bool eng_mtp4_start(eng_mtp4 *M, eng *E, eng_slot *S, int32_t first, int np, bool *ok) {
    *ok = true;
    const int sid = S->id;
    if (sid < 0 || sid >= M->nsl || np < 1 || M->sl[sid].last_pos != np - 1) return false;
    M->sl[sid].last_pos = -1; // 位置 np − 1 的 KV 這裡寫
    *ok = false;
    if (!mkv_need(M, E, sid, np + M->K + 1, np + M->K)) return false;
    int32_t *h = M->rt_h + 2 * WR, *d = M->rt_d + 2 * WR; // [first, H2 列, 位置]
    h[0] = first;
    h[1] = HR + sid;
    h[2] = np - 1;
    CU(cudaMemcpyAsync(d, h, 3 * 4, cudaMemcpyHostToDevice, E->s));
    const bseg sg = {sid, 0, 1, d + 2};
    eng_slot *sv[1] = {S};
    *ok = body(M, E, 1, NULL, d + 1, d, 1, &sg, NULL) && head(M, E, 1, 0) && chain(M, E, 1, sv, NULL, d + 2, NULL, M->K);
    return *ok;
}

// 驗證過的列 → 各 slot 的第一個猜測（第 j 列的 fc_hidden 配下一個 token，寫位置 p0 + j 的 KV）→ 連續猜到第 nk 個（rt_d 已上傳）
static bool round_enc(eng_mtp4 *M, eng *E, int B, eng_slot *const *sv, const kops_seq *sq, int nk) {
    const int32_t *r0 = M->rt_d, *p0 = M->rt_d + B;
    EK(mtp4_prep(E->s, B, r0, M->jn, p0, M->ids, M->src, M->posk, M->rep_d));
    bseg sg[WR];
    for (int i = 0; i < B; i++) sg[i] = (bseg){sv[i]->id, i, 1, M->posk + i};
    return body(M, E, B, NULL, M->src, M->ids, B, sg, sq) && head(M, E, B, 0) && chain(M, E, B, sv, sq, p0, M->jn, nk);
}

// 單一對話一輪的 graph → *out。conf > 0 時第 k 個連續猜測（k ≥ 1）放進條件節點（巢狀）：前 k 個的機率累乘 ≥ conf 才算，
// 不然下一輪的截短不會驗證它（eng_spec.c：累乘到 pr[k] 才 ≥ conf 的才驗證，pr ≤ 1），沒算的 pr 清 0，截短的結果與全算時相同
static bool capture1(eng_mtp4 *M, eng *E, eng_slot *const *sv, cudaGraph_t *out) {
    const enum cudaStreamCaptureMode md = cudaStreamCaptureModeThreadLocal;
    const int nc = M->conf > 0 ? M->K - 1 : 0; // 條件節點數
    *out = NULL;
    CU(cudaStreamBeginCapture(E->s, md));
    bool ok = round_enc(M, E, 1, sv, NULL, nc ? 1 : M->K);
    cudaError_t ce = cudaSuccess;
    for (int k = 1; ok && k <= nc; k++) { // 目前在抓的 graph（最外層或上一個條件節點的 body）：條件 kernel → 條件節點 → 結束；再抓這個節點的 body
        enum cudaStreamCaptureStatus st;
        cudaGraph_t g = NULL;
        const cudaGraphNode_t *dep = NULL;
        size_t nd = 0;
        cudaGraphConditionalHandle h;
        struct cudaGraphNodeParams p = {.type = cudaGraphNodeTypeConditional};
        cudaGraphNode_t c;
        ok = (ce = cudaStreamGetCaptureInfo(E->s, &st, NULL, &g, NULL, NULL, NULL)) == cudaSuccess &&
             (ce = cudaGraphConditionalHandleCreate(&h, g, 0, 0)) == cudaSuccess &&
             (ce = (cudaError_t)mtp4_cond(E->s, M->rep_d, k, M->conf, h)) == cudaSuccess &&
             (ce = cudaStreamGetCaptureInfo(E->s, &st, NULL, &g, &dep, NULL, &nd)) == cudaSuccess;
        if (ok) {
            p.conditional.handle = h;
            p.conditional.type = cudaGraphCondTypeIf;
            p.conditional.size = 1;
            ok = (ce = cudaGraphAddNode(&c, g, dep, NULL, nd, &p)) == cudaSuccess &&
                 (ce = cudaStreamUpdateCaptureDependencies(E->s, &c, NULL, 1, cudaStreamSetCaptureDependencies)) == cudaSuccess;
        }
        if (!ok) break;
        cudaGraph_t e = NULL;
        if ((ce = cudaStreamEndCapture(E->s, &e)) != cudaSuccess) { ok = false; break; }
        if (k == 1) *out = e; // 之後的是條件節點的 body（屬於節點）
        if ((ce = cudaStreamBeginCaptureToGraph(E->s, p.conditional.phGraph_out[0], NULL, NULL, 0, md)) != cudaSuccess) { ok = false; break; }
        ok = cstep(M, E, 1, sv, NULL, M->rt_d + 1, M->jn, k);
    }
    enum cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(E->s, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
        cudaGraph_t e = NULL;
        const cudaError_t ee = cudaStreamEndCapture(E->s, &e);
        if (!*out) *out = e; // 最外層（條件節點的 body 屬於節點）
        if (ok && ee != cudaSuccess) ok = false, ce = ee;
    }
    if (!ok) {
        if (*out) cudaGraphDestroy(*out);
        *out = NULL;
        cudaGetLastError();
        return ce != cudaSuccess ? fail("MTP capture：%s", cudaGetErrorString(ce)) : false;
    }
    return true;
}

// 並發一輪（B ≥ 2，表已上傳）走 graph：這個 (B, sqv) 第一次用時擷取
static bool round_graph(eng_mtp4 *M, eng *E, int B, eng_slot *const *sv, const kops_seq *sq) {
    cudaGraphExec_t *G = &M->gb[B][M->sqv];
    if (*G) M->gb_hit++;
    else {
        const double t0 = sm_now();
        CU(cudaStreamBeginCapture(E->s, cudaStreamCaptureModeThreadLocal));
        const bool ok = round_enc(M, E, B, sv, sq, M->K);
        cudaGraph_t g = NULL;
        const cudaError_t ce = cudaStreamEndCapture(E->s, &g);
        if (!ok) { if (g) cudaGraphDestroy(g); cudaGetLastError(); return false; }
        if (ce != cudaSuccess) return fail("MTP capture（B = %d）：%s", B, cudaGetErrorString(ce));
        const cudaError_t ie = cudaGraphInstantiate(G, g, 0);
        cudaGraphDestroy(g);
        if (ie != cudaSuccess) { *G = NULL; return fail("MTP graph（B = %d）：%s", B, cudaGetErrorString(ie)); }
        M->gb_cap++;
        M->gb_ms += (sm_now() - t0) * 1e3;
    }
    CU(cudaGraphLaunch(*G, E->s));
    return true;
}
void eng_mtp4_prof(const eng_mtp4 *M) {
    fprintf(stderr, "[graph] 並發猜測：重用 %lld、擷取 %lld（平均 %.2f ms）\n", M->gb_hit, M->gb_cap, M->gb_cap ? M->gb_ms / M->gb_cap : 0.);
}

bool eng_mtp4_round(eng_mtp4 *M, eng *E, int B, eng_slot *const *sv, const mtp4_row *rows) {
    if (B < 1 || B > WR) return fail("MTP：B = %d", B);
    for (int i = 0; i < B; i++) {
        const int sid = sv[i]->id, p0 = sv[i]->pos; // host 的位置 = 這輪第 0 列（驗證不動 pos）
        if (sid < 0 || sid >= M->nsl) return fail("MTP：slot %d", sid);
        if (rows[i].n < 1 || rows[i].n > E_TMAX || rows[i].r0 < 0 || rows[i].r0 + rows[i].n > HR)
            return fail("MTP：slot %d 一輪 %d 列（第 %d 列起）", sid, rows[i].n, rows[i].r0);
        if (!mkv_need(M, E, sid, p0 + rows[i].n + M->K + 1, p0 + rows[i].n + M->K - 1)) return false;
        M->rt_h[i] = rows[i].r0;
        M->rt_h[B + i] = p0;
        M->sl[sid].last_pos = -1; // 位置 p0 + j 的 KV 這輪寫（下一段的起點是 p0 + j + 1，不必再補）
    }
    CU(cudaMemcpyAsync(M->rt_d, M->rt_h, sizeof(int32_t) * 2 * (size_t)B, cudaMemcpyHostToDevice, E->s));
    static int ng = -1, gm = -1;
    if (ng < 0) ng = !(getenv("SALMON_NO_GRAPH") && atoi(getenv("SALMON_NO_GRAPH")));
    if (gm < 0) gm = getenv("SALMON_GRAPH_MTP") && atoi(getenv("SALMON_GRAPH_MTP"));
    if (B > 1) { // 並發：預設直接送 kernel
        const kops_seq *sq = seq_tab(M, E, B, sv, M->posk);
        return sq && (ng && gm ? round_graph(M, E, B, sv, sq) : round_enc(M, E, B, sv, sq, M->K));
    }
    const int sid = sv[0]->id;
    if (!ng) return round_enc(M, E, 1, sv, NULL, M->K);
    const bool vis = sv[0]->nimg > 0;
    if (M->g1 && (M->g1_sid != sid || M->g1_gen != M->sl[sid].gen || M->g1_vis != vis)) { cudaGraphExecDestroy(M->g1); M->g1 = NULL; }
    if (!M->g1) {
        cudaGraph_t g = NULL;
        if (!capture1(M, E, sv, &g)) return false;
        const cudaError_t ie = cudaGraphInstantiate(&M->g1, g, 0);
        cudaGraphDestroy(g);
        if (ie != cudaSuccess) { M->g1 = NULL; return fail("MTP graph：%s", cudaGetErrorString(ie)); }
        M->g1_sid = sid;
        M->g1_gen = M->sl[sid].gen;
        M->g1_vis = vis;
    }
    CU(cudaGraphLaunch(M->g1, E->s));
    return true;
}

bool eng_mtp4_report(eng_mtp4 *M, eng *E, int B) {
    CU(cudaMemcpyAsync(M->rep_h, M->rep_d, (size_t)B * sizeof(mtp4_rep), cudaMemcpyDeviceToHost, E->s));
    return true;
}
