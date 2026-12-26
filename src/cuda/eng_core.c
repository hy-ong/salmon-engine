// CUDA engine 核心：權重綁定、PLE 表（cudaMalloc）、slot、一步 forward 的編碼（kops / kq / eng kernel）與 CUDA Graph 快取。
// 模型是 Strata 官方的 Qwen4-35B-A3B Ultra（.strata）；一步 forward 的順序同 Strata q4-lite 的 Q4Engine::forward（run_layer）：
//   embed（S8_K 查表 + FWHT + 複製 4 條流）→ 40 層 [（第 1 層）殘差 + PLE → attn HC → DeltaNet / QSA → mlp HC →
//   MoE（router、top-8、shared）] → mixer HC → lm_head
// S_K 矩陣吃 FWHT-128 過的輸入（HC 的 xr、GDN / QSA 輸出的 rot、shared 的 silu_mul_fwht、expert 的 down 在 kq_sxmoe_fwht_down 裡做）。
// 殘差更新延後到下一個 HC 一起做（kops_hcf 的 out / inj）。T 個 token 可以分屬不同 slot（並發 decode）或同一個 slot 的連續位置
// （逐段 prefill）：權重大的部分（投影、HC、MoE、lm_head）T 個一起算，狀態相關的（DeltaNet、attention、PLE conv）每個 slot 各自算。
//
// 一步 forward 的順序改寫自 Strata q4-lite 的 Q4Engine::forward（https://github.com/Niko1221/Strata），依 MIT License：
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
#include "dio.h"
#include "plat.h"
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define fail eng_fail
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return fail("%s:%d %s：%s", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); } while (0)
#define KO(x) do { int e_ = (x); if (e_) return fail("%s:%d %s：%s", __FILE__, __LINE__, #x, kops_err_str(e_)); } while (0)
#define KQ(x) do { int e_ = (x); if (e_) return fail("%s:%d %s：%s", __FILE__, __LINE__, #x, e_ == KQ_ECUDA ? cudaGetErrorString(cudaGetLastError()) : kq_strerror(e_)); } while (0)
#define EK(x) do { int e_ = (x); if (e_) return fail("%s:%d %s：%s", __FILE__, __LINE__, #x, cudaGetErrorString((cudaError_t)e_)); } while (0)

// ---------------------------------------------------------------- 權重綁定
static const void *dev(eng *E, const st_tensor *t) {
    if (!t) return NULL;
    return sm_wload_dev(&E->w, t);
}
static const void *mdev(eng *E, const sm_mat *m) {
    const char *p = m->t ? dev(E, m->t) : NULL;
    return p ? p + m->off : NULL;
}
static kops_w kw(eng *E, const st_tensor *t) { return (kops_w){dev(E, t), KOPS_F32}; } // sm_t 一律 F32
static kops_w kbf(eng *E, const sm_mat *m) { return (kops_w){mdev(E, m), KOPS_BF16}; }
static bool wq(eng *E, const sm_mat *m, eng_wq *o, const char *what, int l) {
    if (!m->t || m->fmt < SQ_S1_5 || m->fmt > SQ_S8_K) return fail("第 %d 層 %s 不是 Strata S_K 矩陣（%s）", l, what, sm_sq_name(m->fmt));
    *o = (eng_wq){mdev(E, m), KQ_STRATA + m->fmt, m->out, m->in};
    if (!o->p) return fail("第 %d 層 %s 不在 GPU 上", l, what);
    return true;
}
static bool bfw(const sm_mat *m, const char *what, int l) {
    if (!m->t || m->fmt != SQ_BF16) return fail("第 %d 層 %s 不是 BF16（%s）", l, what, sm_sq_name(m->fmt));
    return true;
}
static bool hcw(eng *E, const sm_hyper *H, eng_hcw *o, int l) {
    memset(o, 0, sizeof *o);
    o->norm = dev(E, H->norm);
    if (!o->norm || !wq(E, &H->down, &o->down, "HC down", l) || !wq(E, &H->up, &o->up, "HC up", l)) return o->norm ? false : fail("第 %d 層 HC norm 不在 GPU 上", l);
    if (H->inject.t && !wq(E, &H->inject, &o->inject, "HC inject", l)) return false;
    if (o->down.t != KQ_S8_K || o->up.t != KQ_S8_K || (o->inject.p && o->inject.t != KQ_S8_K)) // kops_hcf 只吃 S8_K（Strata 官方模型都是）
        return fail("第 %d 層 HC 的 down / up / inject 不是 S8_K", l);
    return true;
}

static bool bind(eng *E) {
    const sm_model *m = E->m;
    if (m->embed.fmt != SQ_S8_K) return fail("embed_tokens 不是 S8_K（%s）", sm_sq_name(m->embed.fmt));
    E->embed = mdev(E, &m->embed);
    // routed expert 的目錄：S3 的複本放進裝置（kq_sxmoe.dir 要裝置記憶體），每層 E_E 筆
    if (!m->ultra->dir || m->ultra->ndir < SM_LAYERS * E_E) return fail("沒有 expert 目錄（S3）");
    if (cudaMalloc(&E->sxdir, (size_t)SM_LAYERS * E_E * sizeof(kq_sx_ent)) != cudaSuccess ||
        cudaMemcpyAsync(E->sxdir, m->ultra->dir, (size_t)SM_LAYERS * E_E * sizeof(kq_sx_ent), cudaMemcpyHostToDevice, E->s) != cudaSuccess)
        return fail("expert 目錄放進 GPU 失敗");
    for (int l = 0; l < SM_LAYERS; l++) {
        const sm_layer *L = &m->layers[l];
        eng_lw *W = &E->L[l];
        if (!hcw(E, &L->attn_hc, &W->ahc, l) || !hcw(E, &L->mlp_hc, &W->mhc, l)) return false;
        if (!W->ahc.inject.p || !W->mhc.inject.p) return fail("第 %d 層 HC 沒有 inject", l);
        W->att = L->full_attn;
        if (L->full_attn) {
            const sm_attn *A = &L->att;
            if (!wq(E, &A->q, &W->q, "q_proj", l) || !wq(E, &A->k, &W->k, "k_proj", l) || !wq(E, &A->v, &W->v, "v_proj", l) || !wq(E, &A->o, &W->o, "o_proj", l) ||
                !wq(E, &A->idx_q, &W->idx, "index_qk_proj", l))
                return false;
            // indexer q 與 raw k 是同一個 tensor 相鄰的列：一個 matvec 出 [q 512 | k 128]
            if (A->idx_k.t != A->idx_q.t || A->idx_k.off != A->idx_q.off + (uint64_t)A->idx_q.out * A->idx_q.row_bytes || A->idx_q.out + A->idx_k.out != E_IQK)
                return fail("第 %d 層 index_qk_proj 的 q / k 不相鄰", l);
            W->idx.N = E_IQK;
            W->qn = kw(E, A->q_norm); W->kn = kw(E, A->k_norm); W->iqn = kw(E, A->idx_q_norm); W->ikn = kw(E, A->idx_k_norm);
        } else {
            const sm_deltanet *N = &L->lin;
            if (!wq(E, &N->qkv, &W->qkv, "in_proj_qkv", l) || !wq(E, &N->z, &W->z, "in_proj_z", l) || !wq(E, &N->out, &W->out, "out_proj", l) ||
                !bfw(&N->a, "in_proj_a", l) || !bfw(&N->b, "in_proj_b", l))
                return false;
            W->wa = mdev(E, &N->a); W->wb = mdev(E, &N->b);
            W->conv = kw(E, N->conv1d); W->dtb = kw(E, N->dt_bias); W->nrm = kw(E, N->norm);
            W->aneg = dev(E, N->A_neg);
        }
        const sm_moe *M = &L->moe;
        if (!bfw(&M->router, "mlp.gate", l) || !bfw(&M->sh_gate_w, "shared_expert_gate", l)) return false;
        W->wr = kbf(E, &M->router);
        W->wsg = kbf(E, &M->sh_gate_w);
        W->moe = (kq_sxmoe){dev(E, M->slab), (const kq_sx_ent *)E->sxdir + (size_t)l * E_E, E_E, E_D, E_FF, E_TOPK, M->sxd ? 1 : 0};
        if (M->sxd && M->sxd != 2 * E_FF) return fail("第 %d 層 expert 的 S_xd 前綴 %u B", l, M->sxd);
        if (!wq(E, &M->sh_gate, &W->sg, "shared gate", l) || !wq(E, &M->sh_up, &W->su, "shared up", l) || !wq(E, &M->sh_down, &W->sd, "shared down", l))
            return false;
        double eb = 0;
        for (int e = 0; e < E_E; e++) eb += M->ex[e].bytes;
        W->moe_bytes_per_expert = eb / E_E;
        if (L->has_ple) {
            const sm_ple *P = &L->ple;
            if (l != 1) return fail("PLE 不在第 1 層");
            if (!wq(E, &P->key, &E->ple_key, "PLE key_proj", l) || !wq(E, &P->value, &E->ple_val, "PLE value_proj", l)) return false;
            E->ple_nk = kw(E, P->norm_key); E->ple_nq = kw(E, P->norm_query); E->ple_nc = kw(E, P->norm_conv); E->ple_cw = kw(E, P->conv1d);
        }
    }
    if (!hcw(E, &m->mixer, &E->mixer, -1)) return false;
    if (!wq(E, &m->lm_head, &E->lm, "lm_head", -1)) return false;
    const sm_ple_tab *pt = &m->ple_tab;
    for (int i = 0; i < 3; i++) E->ple.mult[i] = pt->mult[i];
    for (int i = 0; i < 16; i++) { E->ple.off[i] = pt->head_off[i]; E->ple.size[i] = pt->head_vocab[i]; }
    E->ple.nrows = pt->rows;
    E->ple.eos = m->eos_id;
    E->ple.fmt = KOPS_Q8_0;
    E->ple.dim = pt->dim;
    if (pt->type != KOPS_Q8_0 || kops_ple_rowb(KOPS_Q8_0, pt->dim) != pt->row_bytes) return fail("PLE 表的格式不是 Q8_0 × %d", pt->dim);
    for (int l = 0; l < SM_LAYERS; l++) // 全部的指標都要有
        if (!E->L[l].ahc.norm || !E->L[l].moe.base || !E->L[l].sd.p || !E->L[l].wr.p) return fail("第 %d 層權重不在 GPU 上", l);
    if (!E->lm.p || !E->embed || !E->ple_key.p) return fail("lm_head / embed / PLE 權重不在 GPU 上");
    // S2_E8P 的 codebook（Ultra 沒有用到，MTP 的 expert 才用；照樣上傳）
    if (m->e8p && kq_set_e8p_table(m->e8p->data)) return fail("kq_set_e8p_table 失敗");
    return true;
}

// ---------------------------------------------------------------- GGUF 模型的權重綁定（model_gguf.c 的視圖；數值原樣，不旋轉）
// dense：Q8_0（kq_gemm_qx，吃未旋轉 x 的量化）；HC、indexer：BF16（kops_hcb、kops_bf16_mv）；a / b、router、shared gate：BF16（同 Ultra）；
// routed expert：Q8 slab（kq_sxmoe_q8_*，目錄由 m->layers[l].moe.ex 合成，sxd = 0）
static bool gq8(eng *E, const sm_mat *m, eng_wq *o, const char *what, int l) {
    if (!m->t || m->fmt != SQ_Q8_0) return fail("GGUF 第 %d 層 %s 不是 Q8_0（fmt %d）", l, what, m->fmt);
    *o = (eng_wq){mdev(E, m), KQ_Q8_0, m->out, m->in};
    if (!o->p) return fail("GGUF 第 %d 層 %s 不在 GPU 上", l, what);
    if ((uintptr_t)o->p % 16 || m->in % 256 || m->row_bytes != (size_t)m->in / 32 * 34) return fail("GGUF 第 %d 層 %s 的對齊 / 形狀不合 kq_gemm_qx 的 Q8_0", l, what);
    return true;
}
static bool gbf(eng *E, const sm_mat *m, eng_wq *o, const char *what, int l) {
    if (!m->t || m->fmt != SQ_BF16) return fail("GGUF 第 %d 層 %s 不是 BF16（fmt %d）", l, what, m->fmt);
    *o = (eng_wq){mdev(E, m), KQ_BF16, m->out, m->in};
    if (!o->p) return fail("GGUF 第 %d 層 %s 不在 GPU 上", l, what);
    if ((uintptr_t)o->p % 16) return fail("GGUF 第 %d 層 %s 不是 16 位元組對齊", l, what);
    return true;
}
static bool ghcw(eng *E, const sm_hyper *H, eng_hcw *o, int l) {
    memset(o, 0, sizeof *o);
    o->norm = dev(E, H->norm);
    if (!o->norm) return fail("GGUF 第 %d 層 HC norm 不在 GPU 上", l);
    if (!gbf(E, &H->down, &o->down, "HC down", l) || !gbf(E, &H->up, &o->up, "HC up", l)) return false;
    if (H->inject.t && !gbf(E, &H->inject, &o->inject, "HC inject", l)) return false;
    if (o->down.N != E_LR || o->down.K != E_HCD || o->up.N != E_HCD || o->up.K != E_LR || (o->inject.p && (o->inject.N != E_HC || o->inject.K != E_HCD)))
        return fail("GGUF 第 %d 層 HC 的形狀不對", l);
    return true;
}

static bool bind_gguf(eng *E) {
    const sm_model *m = E->m;
    if (m->embed.fmt != SQ_Q8_0 || m->embed.row_bytes != (size_t)E_D / 32 * 34) return fail("GGUF 的 token_embd 不是 Q8_0 × %d", E_D);
    E->embed = mdev(E, &m->embed);
    // routed expert 的目錄：Q8 slab（model_gguf.c 的 expert_slabs），每層 E_E 筆
    kq_sx_ent *dir = calloc((size_t)SM_LAYERS * E_E, sizeof *dir);
    if (!dir) return fail("calloc（expert 目錄）");
    for (int l = 0; l < SM_LAYERS; l++)
        for (int e = 0; e < E_E; e++) {
            const sm_expert *x = &m->layers[l].moe.ex[e];
            if (x->gu != KQ_SX_Q8_0 || x->dn != KQ_SX_Q8_0 || x->off % 16) { free(dir); return fail("GGUF 第 %d 層 expert %d 不是 Q8 slab", l, e); }
            dir[(size_t)l * E_E + e] = (kq_sx_ent){(uint16_t)e, KQ_SX_Q8_0, KQ_SX_Q8_0, 0, 0, x->off, x->bytes, x->dn_off, {0, 0}};
        }
    const bool dok = cudaMalloc(&E->sxdir, (size_t)SM_LAYERS * E_E * sizeof(kq_sx_ent)) == cudaSuccess &&
                     cudaMemcpy(E->sxdir, dir, (size_t)SM_LAYERS * E_E * sizeof(kq_sx_ent), cudaMemcpyHostToDevice) == cudaSuccess;
    free(dir);
    if (!dok) return fail("expert 目錄放進 GPU 失敗");
    for (int l = 0; l < SM_LAYERS; l++) {
        const sm_layer *L = &m->layers[l];
        eng_lw *W = &E->L[l];
        if (!ghcw(E, &L->attn_hc, &W->ahc, l) || !ghcw(E, &L->mlp_hc, &W->mhc, l)) return false;
        if (!W->ahc.inject.p || !W->mhc.inject.p) return fail("GGUF 第 %d 層 HC 沒有 inject", l);
        W->att = L->full_attn;
        if (L->full_attn) {
            const sm_attn *A = &L->att;
            if (!gq8(E, &A->q, &W->q, "attn_q", l) || !gq8(E, &A->k, &W->k, "attn_k", l) || !gq8(E, &A->v, &W->v, "attn_v", l) ||
                !gq8(E, &A->o, &W->o, "attn_output", l) || !gbf(E, &A->idx_q, &W->idx, "indexer.q_proj", l))
                return false;
            // indexer 的 q_proj [512] 與 k_proj [128] 在裝置映像相鄰（model_gguf.c 的 attn）：kops_bf16_mv 的兩個視圖寫 iqk 的 [q 512 | k 128]
            if (A->idx_k.t != A->idx_q.t || A->idx_k.fmt != SQ_BF16 || A->idx_k.off != A->idx_q.off + (uint64_t)A->idx_q.out * A->idx_q.row_bytes ||
                A->idx_q.out + A->idx_k.out != E_IQK || A->idx_q.in != E_D)
                return fail("GGUF 第 %d 層 indexer 的 q / k 不相鄰", l);
            W->qn = kw(E, A->q_norm); W->kn = kw(E, A->k_norm); W->iqn = kw(E, A->idx_q_norm); W->ikn = kw(E, A->idx_k_norm);
        } else {
            const sm_deltanet *N = &L->lin;
            if (!gq8(E, &N->qkv, &W->qkv, "attn_qkv_gate（qkv）", l) || !gq8(E, &N->z, &W->z, "attn_qkv_gate（z）", l) || !gq8(E, &N->out, &W->out, "ssm_out", l) ||
                !bfw(&N->a, "ssm_beta_alpha（alpha）", l) || !bfw(&N->b, "ssm_beta_alpha（beta）", l))
                return false;
            // a（alpha）與 b（beta）：擺放計畫已排成相鄰的 [a 32 | b 32]（grouped），這裡不再對調
            W->wa = mdev(E, &N->a); W->wb = mdev(E, &N->b);
            if ((uintptr_t)W->wa % 16 || (uintptr_t)W->wb % 16) return fail("GGUF 第 %d 層 a / b 不是 16 位元組對齊", l);
            W->conv = kw(E, N->conv1d); W->dtb = kw(E, N->dt_bias); W->nrm = kw(E, N->norm);
            W->aneg = dev(E, N->A_neg);
        }
        const sm_moe *M = &L->moe;
        if (!bfw(&M->router, "ffn_gate_inp", l) || !bfw(&M->sh_gate_w, "ffn_gate_inp_shexp", l)) return false;
        W->wr = kbf(E, &M->router);
        W->wsg = kbf(E, &M->sh_gate_w);
        if (M->sxd) return fail("GGUF 第 %d 層 expert 有 S_xd 前綴", l);
        W->moe = (kq_sxmoe){dev(E, M->slab), (const kq_sx_ent *)E->sxdir + (size_t)l * E_E, E_E, E_D, E_FF, E_TOPK, 0};
        if (!gq8(E, &M->sh_gate, &W->sg, "ffn_gate_shexp", l) || !gq8(E, &M->sh_up, &W->su, "ffn_up_shexp", l) || !gq8(E, &M->sh_down, &W->sd, "ffn_down_shexp", l))
            return false;
        double eb = 0;
        for (int e = 0; e < E_E; e++) eb += M->ex[e].bytes;
        W->moe_bytes_per_expert = eb / E_E;
        if (L->has_ple) {
            const sm_ple *P = &L->ple;
            if (l != 1) return fail("PLE 不在第 1 層");
            if (!gq8(E, &P->key, &E->ple_key, "ple_key", l) || !gq8(E, &P->value, &E->ple_val, "ple_value", l)) return false;
            E->ple_nk = kw(E, P->norm_key); E->ple_nq = kw(E, P->norm_query); E->ple_nc = kw(E, P->norm_conv); E->ple_cw = kw(E, P->conv1d);
        }
    }
    if (!ghcw(E, &m->mixer, &E->mixer, -1)) return false;
    if (E->mixer.inject.p) return fail("GGUF 的 mixer HC 有 inject");
    if (!gq8(E, &m->lm_head, &E->lm, "output", -1)) return false;
    const sm_ple_tab *pt = &m->ple_tab;
    for (int i = 0; i < 3; i++) E->ple.mult[i] = pt->mult[i];
    for (int i = 0; i < 16; i++) { E->ple.off[i] = pt->head_off[i]; E->ple.size[i] = pt->head_vocab[i]; }
    E->ple.nrows = pt->rows;
    E->ple.eos = m->eos_id;
    E->ple.fmt = KOPS_Q8_0;
    E->ple.dim = pt->dim;
    if (pt->type != KOPS_Q8_0 || kops_ple_rowb(KOPS_Q8_0, pt->dim) != pt->row_bytes) return fail("PLE 表的格式不是 Q8_0 × %d", pt->dim);
    for (int l = 0; l < SM_LAYERS; l++)
        if (!E->L[l].ahc.norm || !E->L[l].moe.base || !E->L[l].sd.p || !E->L[l].wr.p || !E->L[l].wsg.p) return fail("GGUF 第 %d 層權重不在 GPU 上", l);
    if (!E->lm.p || !E->embed || !E->ple_key.p || !E->ple_cw.p) return fail("GGUF 的 output / token_embd / PLE 權重不在 GPU 上");
    return true;
}

// ---------------------------------------------------------------- PLE 表：O_DIRECT 經 pinned 暫存讀進 cudaMalloc
// 表在獨立的 GGUF（Ultra：sm_ple_tab 的 off 4096 對齊）或 GGUF 主檔裡（off 不對齊），整段放進裝置記憶體，GPU 查表
// （kops_ple_gather_gpu / _raw）。以前放 cudaMallocHost：GB10 上 GPU 讀 pinned 記憶體用小頁，表 21.8 GB 的隨機查表幾乎每次 TLB miss
// （4K prefill 的查表 9 ms）；cudaMalloc 用大頁。cudaMalloc 的記憶體 CPU 讀不到：CPU 端不讀這份表（decode 也在 GPU 查表）。
// 讀對齊的超集 [off − off % 4096, off + len)（O_DIRECT），DIO_NT 個執行緒、一塊 DIO_CHUNK，每個執行緒 DIO_NBUF 塊 pinned 暫存輪流：
// 讀下一塊時上一塊在複製到裝置（同 wload.c；第一塊略過前面 off % 4096 個位元組）。載入時多用的記憶體 = PLE_STAGE = 96 MiB，載入完就放掉
typedef struct { dio_fd f; uint64_t off, len, head; uint8_t *dst; _Atomic uint64_t next; _Atomic int fail; _Atomic int cerr; } ple_job;
#define PLE_STAGE ((double)DIO_NT * DIO_NBUF * DIO_CHUNK)
static void *ple_reader(void *arg) {
    ple_job *j = arg;
    uint8_t *buf = NULL;
    cudaStream_t cs = NULL;
    cudaEvent_t ev[DIO_NBUF] = {0};
    cudaError_t ce = cudaMallocHost((void **)&buf, (size_t)DIO_NBUF * DIO_CHUNK);
    if (ce == cudaSuccess) ce = cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking);
    for (int i = 0; i < DIO_NBUF && ce == cudaSuccess; i++) ce = cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming);
    for (int k = 0; ce == cudaSuccess && !atomic_load(&j->fail) && !atomic_load(&j->cerr); k = (k + 1) % DIO_NBUF) {
        const uint64_t c = atomic_fetch_add(&j->next, DIO_CHUNK);
        if (c >= j->len) break;
        uint8_t *b = buf + (size_t)k * DIO_CHUNK;
        if ((ce = cudaEventSynchronize(ev[k])) != cudaSuccess) break; // 這塊暫存上一次的複製做完了才能覆寫（還沒記過的 event 立刻回來）
        const uint64_t n = j->len - c < DIO_CHUNK ? j->len - c : DIO_CHUNK;
        const ssize_t r = dio_rw(&j->f, false, b, (n + DIO_ALIGN - 1) / DIO_ALIGN * DIO_ALIGN, j->off + c); // 最後一塊讀到檔尾為止
        if (r < 0 || (uint64_t)r < n) { atomic_store(&j->fail, r < 0 ? errno : EIO); break; }
        const uint64_t skip = c < j->head ? j->head - c : 0; // 只有第一塊（head < DIO_ALIGN）
        ce = cudaMemcpyAsync(j->dst + (c + skip - j->head), b + skip, n - skip, cudaMemcpyHostToDevice, cs);
        if (ce == cudaSuccess) ce = cudaEventRecord(ev[k], cs);
    }
    if (cs) {
        const cudaError_t e = cudaStreamSynchronize(cs);
        if (ce == cudaSuccess) ce = e;
    }
    if (ce != cudaSuccess) atomic_store(&j->cerr, (int)ce);
    for (int i = 0; i < DIO_NBUF; i++) if (ev[i]) cudaEventDestroy(ev[i]);
    if (cs) cudaStreamDestroy(cs);
    if (buf) cudaFreeHost(buf);
    return NULL;
}
static bool ple_load(eng *E) {
    const sm_ple_tab *pt = &E->m->ple_tab;
    if (!pt->path || !pt->len) return fail("沒有 PLE 表");
    // 讀的範圍 [lo, pt->off + pt->len)，lo 往下對齊到 4096（Ultra 的 off 已對齊：head = 0）。
    // 結尾不是 4096 的倍數時，最後一塊往上對齊著讀（主檔裡表的後面還有資料，或讀到檔尾）
    const uint64_t head = pt->off % 4096, lo = pt->off - head, rlen = head + pt->len;
    const double t0 = sm_now();
    // 記憶體：eng_open 開頭的檢查已經算進表的大小（pleb）；這裡再看一次，表 + 暫存之後系統可用記憶體至少要留 SALMON_GPU_HEADROOM_GB
    // （同 sm_dbuf_new 的規則；表不經 sm_dbuf_new，不算進 SALMON_GPU_MAX_GB 的計數，與以前 pinned 時相同）
    plat_mem pm = {0};
    plat_meminfo(&pm);
    const double hr = getenv("SALMON_GPU_HEADROOM_GB") && *getenv("SALMON_GPU_HEADROOM_GB") ? atof(getenv("SALMON_GPU_HEADROOM_GB")) * 1e9 : SM_GPU_HEADROOM_GB * 1e9,
                 needb = (double)pt->len + PLE_STAGE + hr;
    if (pm.avail && pm.avail < needb)
        return fail("PLE 表 %.1f GB：系統可用記憶體 %.1f GB，不夠表 + 暫存 %.2f GB + 餘裕 %.1f GB", pt->len / 1e9, pm.avail / 1e9,
                    PLE_STAGE / 1e9, hr / 1e9);
    cudaError_t ce = cudaMalloc(&E->ple_dev, pt->len);
    if (ce != cudaSuccess) { E->ple_dev = NULL; return fail("cudaMalloc %.1f GB（PLE 表）失敗：%s", pt->len / 1e9, cudaGetErrorString(ce)); }
    ple_job j = {.off = lo, .len = rlen, .head = head, .dst = E->ple_dev};
    if (!dio_open(&j.f, pt->path, O_RDONLY)) return fail("讀 PLE 表：開不了 %s（%s）", pt->path, strerror(errno));
    pthread_t th[DIO_NT];
    int nt = 0;
    for (; nt < DIO_NT; nt++)
        if (pthread_create(&th[nt], NULL, ple_reader, &j)) break;
    for (int i = 0; i < nt; i++) pthread_join(th[i], NULL);
    const bool direct = dio_direct(&j.f);
    dio_close(&j.f);
    if (!nt) return fail("讀 PLE 表：pthread_create 失敗");
    if (atomic_load(&j.fail)) return fail("讀 PLE 表失敗：%s", strerror(atomic_load(&j.fail)));
    if (atomic_load(&j.cerr)) return fail("PLE 表複製到 GPU 失敗：%s", cudaGetErrorString((cudaError_t)atomic_load(&j.cerr)));
    E->ple.tab = (const uint8_t *)E->ple_dev;
    if (pt->tab) { // 頭尾各 4096 位元組與 mmap 比對
        uint8_t chk[2][4096];
        if (cudaMemcpy(chk[0], E->ple.tab, 4096, cudaMemcpyDeviceToHost) != cudaSuccess ||
            cudaMemcpy(chk[1], E->ple.tab + pt->len - 4096, 4096, cudaMemcpyDeviceToHost) != cudaSuccess)
            return fail("PLE 表比對：cudaMemcpy 失敗");
        if (memcmp(chk[0], pt->tab, 4096) || memcmp(chk[1], pt->tab + pt->len - 4096, 4096)) return fail("PLE 表的內容與 mmap 不符");
    }
    fprintf(stderr, "[engine] PLE 表 %.2f GB 讀進 GPU（%s，cudaMalloc）：%.1f 秒\n", pt->len / 1e9, direct ? "O_DIRECT" : "一般讀", sm_now() - t0);
    return true;
}

// KV 容量的上限（eng_kv_reserve 夾到這裡）：max_ctx + E_TMAX 往上對齊 E_KV_ALIGN，可能比 max_ctx 多到 E_KV_ALIGN
static int kv_cap_max(const eng *E) { return (E->max_ctx + E_TMAX + E_KV_ALIGN - 1) / E_KV_ALIGN * E_KV_ALIGN; }

// ---------------------------------------------------------------- 工作區
// kq_gemm 的工作區大小：所有 dense S8_K 矩陣（一次 launch 的兩個矩陣算 N 合併的形狀）、T = 1 … E_BMAX 列的最大值
static size_t gws_max(size_t b, const eng_wq *w, const eng_wq *w2) {
    for (int T = 1; w->p && T <= E_BMAX; T++) {
        const size_t v = kq_gemm_ws_bytes(w->t, w->N + (w2 ? w2->N : 0), w->K, T);
        b = v > b ? v : b;
    }
    return b;
}
static size_t gws_bytes(const eng *E) {
    size_t b = 0;
    for (int l = 0; l < SM_LAYERS; l++) {
        const eng_lw *L = &E->L[l];
        const eng_wq *w[] = {&L->ahc.down, &L->ahc.up, &L->ahc.inject, &L->mhc.down, &L->mhc.up, &L->mhc.inject, &L->qkv, &L->z, &L->out,
                             &L->q, &L->k, &L->v, &L->o, &L->idx, &L->sd};
        for (size_t i = 0; i < sizeof w / sizeof w[0]; i++) b = gws_max(b, w[i], NULL);
        b = gws_max(b, &L->sg, &L->su);
    }
    const eng_wq *w[] = {&E->mixer.down, &E->mixer.up, &E->lm};
    for (size_t i = 0; i < sizeof w / sizeof w[0]; i++) b = gws_max(b, w[i], NULL);
    return gws_max(b, &E->ple_key, &E->ple_val);
}
static bool ws_alloc(eng *E) {
    const int T = E_BMAX;
    E->gws_n = gws_bytes(E);
    E->smax = kv_cap_max(E) / 4 + 8; // kops_qsa_select 要 smax ≥ KV 容量 / 4（不是 max_ctx / 4）
    struct { void **p; size_t n; } a[] = {
        {(void **)&E->h, (size_t)T * E_HCD * 4}, {(void **)&E->x, (size_t)T * E_D * 4}, {(void **)&E->xr, (size_t)T * E_D * 4},
        {(void **)&E->out, (size_t)T * E_D * 4}, {(void **)&E->inj[0], (size_t)T * 16 * 4}, {(void **)&E->inj[1], (size_t)T * 16 * 4},
        {(void **)&E->qkv, (size_t)T * E_QKV * 4}, {(void **)&E->z, (size_t)T * E_Z * 4}, {(void **)&E->ab, (size_t)T * 2 * E_VH * 4},
        {(void **)&E->cv, (size_t)T * E_QKV * 4}, {(void **)&E->gab, (size_t)T * 2 * E_VH * 4}, {(void **)&E->gy, (size_t)T * E_Z * 4},
        {(void **)&E->qg, (size_t)T * E_QG * 4}, {(void **)&E->kk, (size_t)T * 512 * 4}, {(void **)&E->vv, (size_t)T * 512 * 4},
        {(void **)&E->iqk, (size_t)T * E_IQK * 4}, {(void **)&E->aq, (size_t)T * E_AY * 4}, {(void **)&E->iq, (size_t)T * 512 * 4},
        {(void **)&E->score, (size_t)T * E->smax * 4}, {(void **)&E->part, (size_t)T * KOPS_ATT_NCH * KOPS_QH * KOPS_ATT_PST * 4},
        {(void **)&E->ay, (size_t)T * E_AY * 4}, {(void **)&E->sel, (size_t)T * 512 * 4}, {(void **)&E->rtd, (size_t)T * 128 * 4},
        {(void **)&E->rlg, (size_t)T * (E_E + 1) * 4}, {(void **)&E->wts, (size_t)T * (E_TOPK + 1) * 4}, {(void **)&E->w10, (size_t)T * E_TOPK * 4},
        {(void **)&E->sgw, (size_t)T * 4}, {(void **)&E->H, (size_t)T * E_TOPK * E_FF * 4}, {(void **)&E->shg, (size_t)T * E_FF * 4},
        {(void **)&E->shu, (size_t)T * E_FF * 4}, {(void **)&E->shh, (size_t)T * E_FF * 4}, {(void **)&E->ids, (size_t)T * E_TOPK * 4},
        {(void **)&E->mws, (size_t)T * E_TOPK * E_D * 4},
        {(void **)&E->ple_e, (size_t)T * E_D * 4}, {(void **)&E->ple_k, (size_t)T * E_HCD * 4}, {(void **)&E->ple_v, (size_t)T * E_D * 4},
        {(void **)&E->hs, (size_t)T * E_HCD * 4}, {(void **)&E->logits, (size_t)T * E_V * 4},
        {(void **)&E->tok_d, E_BMAX * 4}, {(void **)&E->bad_d, E_BMAX * 4},
        {(void **)&E->sps_d, E_BMAX * sizeof(kops_samp)}, {(void **)&E->sws, kops_sample_ws_bytes(E_BMAX)},
        {(void **)&E->attws, kops_attn_ws_bytes(E->max_ctx + E_TMAX + E_KV_ALIGN)},
        {(void **)&E->attws_ms, (size_t)E_BMAX * kops_attn_ms_ws_stride(kv_cap_max(E))}, {(void **)&E->sq_d, (size_t)E_BMAX * sizeof(kops_seq)},
        {(void **)&E->vq_d, (size_t)E_BMAX * sizeof(kops_seq)},
        {(void **)&E->spws, kops_spec_ws_bytes()}, {(void **)&E->jn_d, 64}, {(void **)&E->vpos_d, E_BMAX * 4},
        {&E->qxr, kq_qx_bytes(E_D, T)}, {&E->qgy, kq_qx_bytes(E_Z, T)}, {&E->qay, kq_qx_bytes(E_AY, T)}, {&E->qshh, kq_qx_bytes(E_FF, T)},
        {&E->qple, kq_qx_bytes(E_D, T)},
        {&E->gws[0], E->gws_n}, {&E->gws[1], E->gws_n}, // kq_gemm 的工作區要先清 0（下面整塊 memset）
    };
    size_t tot = 0;
    for (size_t i = 0; i < sizeof a / sizeof a[0]; i++) tot += (a[i].n + 255) / 256 * 256;
    if (!sm_dbuf_new(E->g, tot, &E->wsb)) return fail("工作區：%s", sm_gpu_error());
    CU(cudaMemsetAsync(E->wsb.dev, 0, tot, E->s));
    char *p = E->wsb.dev;
    for (size_t i = 0; i < sizeof a / sizeof a[0]; i++) { *a[i].p = p; p += (a[i].n + 255) / 256 * 256; }
    CU(cudaMallocHost((void **)&E->in_tok, E_BMAX * 4));
    CU(cudaMallocHost((void **)&E->lg_h, (size_t)T * E_V * 4));
    CU(cudaMallocHost((void **)&E->bad_h, E_BMAX * 4));
    CU(cudaMallocHost((void **)&E->sps_h, E_BMAX * sizeof(kops_samp)));
    CU(cudaMallocHost((void **)&E->stok_h, E_BMAX * 4));
    CU(cudaMallocHost((void **)&E->jn_h, 64));
    E->ring_cap = E->max_ctx + 64;
    CU(cudaMallocHost((void **)&E->ring, sizeof(eng_ring) + (size_t)E->ring_cap * 4));
    memset(E->ring, 0, sizeof(eng_ring));
    return true;
}

// ---------------------------------------------------------------- slot
size_t eng_slot_bytes(const eng_slot *s) {
    size_t b = eng_kv_bytes(s) + s->st.size + s->small.size + s->spb.size;
    for (int i = 0; i < E_SNAP_MAX; i++) b += s->snapb[i].d.size; // 含備用的（eng_snap_drop 留下的）
    return b;
}

// small 的排列：[0, 256) 位置 / kops_spec / rng、hist_d [max_ctx + 2 + E_TMAX + 64]、vision 的位置表 vt_d [1 + SM_IMG_MAX]（16 位元組對齊）
static size_t vt_off(const eng *E) { return (256 + (size_t)(E->max_ctx + 2 + E_TMAX + 64) * 4 + 15) / 16 * 16; }
bool eng_slot_alloc(eng *E, eng_slot *s) {
    if (s->live) return true;
    if (!sm_dbuf_new(E->g, E_STATE_BYTES, &s->st)) return fail("slot %d 狀態：%s", s->id, sm_gpu_error());
    const size_t sm = vt_off(E) + (size_t)(1 + SM_IMG_MAX) * sizeof(kops_vimg);
    if (!sm_dbuf_new(E->g, sm, &s->small)) { sm_dbuf_free(E->g, &s->st); return fail("slot %d：%s", s->id, sm_gpu_error()); }
    s->S = s->st.dev;
    s->conv = (float *)(s->S + E_S_ELEMS);
    s->plest = s->conv + E_CONV_FLOATS;
    s->pos_d = s->small.dev;
    s->sp = (kops_spec *)((char *)s->small.dev + 16);
    s->lz = (kops_spec *)((char *)s->small.dev + 32);
    s->rng_d = (uint64_t *)((char *)s->small.dev + 64);
    s->hist_d = (int32_t *)((char *)s->small.dev + 256);
    s->vt_d = (kops_vimg *)((char *)s->small.dev + vt_off(E));
    if (!s->hist) s->hist = calloc((size_t)E->max_ctx + 2 + E_TMAX + 64, 4);
    s->live = true;
    s->gen++;
    if (!eng_kv_slot_new(E, s)) { eng_slot_free(E, s); return false; }
    return eng_slot_reset(E, s);
}

void eng_slot_free(eng *E, eng_slot *s) {
    s->nsnap = 0;
    eng_snap_spare_free(E, s);
    eng_kv_slot_del(E, s);
    sm_dbuf_free(E->g, &s->st);
    sm_dbuf_free(E->g, &s->small);
    sm_dbuf_free(E->g, &s->spb);
    s->gdn_pend = s->conv_pend = s->ple_pend = NULL;
    s->spJ = 0;
    s->lzp = false;
    s->live = false;
    s->pos = s->vlen = 0;
    s->gen++;
}

bool eng_slot_reset(eng *E, eng_slot *s) {
    if (!s->live) return eng_slot_alloc(E, s);
    CU(cudaMemsetAsync(s->st.dev, 0, s->st.size, E->s));
    const int32_t init[2] = {E_EOS, E_EOS};
    s->hist[0] = s->hist[1] = E_EOS;
    s->pos = s->vlen = 0;
    s->exact = 0;
    s->bad = false;
    s->spJ = 0;
    s->lzp = false;
    CU(cudaMemsetAsync(s->pos_d, 0, 256, E->s)); // 位置、kops_spec（sp、lz）、rng
    CU(cudaMemcpyAsync(s->hist_d, init, 8, cudaMemcpyHostToDevice, E->s));
    CU(cudaStreamSynchronize(E->s));
    return true;
}

// ---------------------------------------------------------------- 快照（遞迴狀態）
// 新的快照（policy 在 engine_cuda.c）：用一份備用的（第 nsnap 格，eng_snap_drop 留下的）或新配置一份，複製目前的遞迴狀態。
// 快照的 buffer 一份 E_STATE_BYTES（約 66 MB），cudaMalloc 一次約 2.7 ms、期間 GPU 停著（N=64 時每輪 prefill 存十幾份）：丟掉的快照
// 留著 buffer 給下一份用，只有回收記憶體（eng_snap_spare_free：shrink、slot 釋放）時才真的放掉
bool eng_snap_save(eng *E, eng_slot *s, const void *src, int pos) {
    if (!src && !eng_spec_commit(E, s)) return false; // 並發 MTP：上一輪接受的步數還沒寫回
    eng_snap *n = &s->snapb[s->nsnap];
    if (!n->d.dev) {
        if (!sm_dbuf_new(E->g, E_STATE_BYTES, &n->d)) return fail("快照：%s", sm_gpu_error());
        E->snap_bytes += n->d.size;
    }
    CU(cudaMemcpyAsync(n->d.dev, src ? src : s->st.dev, E_STATE_BYTES, cudaMemcpyDeviceToDevice, E->s));
    n->t = sm_now();
    s->snaps[s->nsnap++].pos = pos;
    return true;
}
// 蓋過第 i 份
bool eng_snap_store(eng *E, eng_slot *s, int i, const void *src, int pos) {
    if (!src && !eng_spec_commit(E, s)) return false;
    CU(cudaMemcpyAsync(s->snapb[i].d.dev, src ? src : s->st.dev, E_STATE_BYTES, cudaMemcpyDeviceToDevice, E->s));
    s->snaps[i].pos = pos;
    s->snapb[i].t = sm_now();
    return true;
}
bool eng_snap_restore(eng *E, eng_slot *s, int i) {
    const sm_snap_meta *n = &s->snaps[i];
    if (!eng_spec_drop(E, s)) return false; // 狀態整個換掉
    CU(cudaMemcpyAsync(s->st.dev, s->snapb[i].d.dev, E_STATE_BYTES, cudaMemcpyDeviceToDevice, E->s));
    s->pos = s->vlen = n->pos;
    s->exact = n->exact ? n->pos : -1;
    CU(cudaMemcpyAsync(s->pos_d, &s->pos, 4, cudaMemcpyHostToDevice, E->s));
    if (!eng_hist_upload(E, s, s->pos)) return false;
    s->snapb[i].t = sm_now();
    return true;
}
// 丟掉第 i 份：buffer 移到第 nsnap 格當備用（之後的 eng_snap_save 直接用；第 nsnap 格以後只有 d 有意義）
void eng_snap_drop(eng *E, eng_slot *s, int i) {
    (void)E;
    const sm_dbuf d = s->snapb[i].d;
    memmove(&s->snapb[i], &s->snapb[i + 1], sizeof(eng_snap) * (size_t)(s->nsnap - i - 1));
    sm_snap_rm(&s->meta, i);
    s->snapb[s->nsnap] = (eng_snap){.d = d};
}
// 放掉備用的快照 buffer（第 nsnap 格以後）
void eng_snap_spare_free(eng *E, eng_slot *s) {
    for (int i = s->nsnap; i < E_SNAP_MAX; i++) {
        E->snap_bytes -= s->snapb[i].d.size;
        sm_dbuf_free(E->g, &s->snapb[i].d);
    }
}
bool eng_state_copy(eng *E, eng_slot *d, const eng_slot *src, const void *state, int upto) {
    if (!eng_slot_alloc(E, d) || !eng_kv_share(E, d, src, upto)) return false; // KV 整頁共用（refcount），不滿的一頁複製
    if (!eng_spec_drop(E, d)) return false; // 狀態整個換掉
    CU(cudaMemcpyAsync(d->st.dev, state, E_STATE_BYTES, cudaMemcpyDeviceToDevice, E->s));
    memcpy(d->hist, src->hist, (size_t)(upto + 2) * 4);
    d->pos = d->vlen = upto;
    CU(cudaMemcpyAsync(d->pos_d, &d->pos, 4, cudaMemcpyHostToDevice, E->s));
    if (!eng_hist_upload(E, d, upto)) return false; // d 的圖片表在這之前已換成新 prompt 的（前 upto 列與 src 的相同）
    d->bad = false;
    return true;
}

// ---------------------------------------------------------------- vision：slot 的圖片表
int eng_vsegs(const eng_slot *S, int p0, int n, eng_vseg *seg, int cap) {
    int k = 0;
    for (int i = 0; i < S->nimg && k < cap; i++) {
        const sm_img *g = &S->img[i];
        const int N = g->gh * g->gw, a = g->r0 > p0 ? g->r0 : p0, b = g->r0 + N < p0 + n ? g->r0 + N : p0 + n;
        if (a >= b) continue;
        seg[k++] = (eng_vseg){a - p0, b - a, g->emb ? g->emb + (size_t)(a - g->r0) * E_D : NULL, g->ple ? g->ple : SM_IMG_TOKEN};
    }
    return k;
}
bool eng_img_set(eng *E, eng_slot *S, const sm_img *im, int n) {
    if (n < 0 || n > SM_IMG_MAX) return fail("圖片表：%d 張（上限 %d）", n, SM_IMG_MAX);
    if (!S->img && n) {
        S->img = malloc(sizeof(sm_img) * SM_IMG_MAX);
        S->vt_h = malloc(sizeof(kops_vimg) * (1 + SM_IMG_MAX));
        if (!S->img || !S->vt_h) return fail("圖片表：malloc");
    }
    S->nimg = n;
    if (!n) return true;
    memcpy(S->img, im, sizeof(sm_img) * (size_t)n);
    // rope 起點（HF get_rope_index）：第 i 張圖之前的位置差 Δ = Σ_{j<i} (N_j − max(gh_j, gw_j))，s_i = r0_i − Δ
    int dl = 0;
    S->vt_h[0] = (kops_vimg){n, 0, 0, 0};
    for (int i = 0; i < n; i++) {
        const sm_img *g = &im[i];
        const int N = g->gh * g->gw;
        S->vt_h[1 + i] = (kops_vimg){g->r0, N, g->gw, g->r0 - dl};
        dl += N - (g->gh > g->gw ? g->gh : g->gw);
    }
    CU(cudaMemcpyAsync(S->vt_d, S->vt_h, sizeof(kops_vimg) * (size_t)(n + 1), cudaMemcpyHostToDevice, E->s)); // pageable：回傳時已複製到暫存
    return true;
}
bool eng_hist_upload(eng *E, eng_slot *S, int n) {
    if (!S->nimg) { // 純文字：同以前的一次複製
        CU(cudaMemcpyAsync(S->hist_d, S->hist, (size_t)(n + 2) * 4, cudaMemcpyHostToDevice, E->s));
        CU(cudaStreamSynchronize(E->s));
        return true;
    }
    int32_t *t = malloc(sizeof(int32_t) * (size_t)(n + 2));
    if (!t) return fail("hist：malloc");
    memcpy(t, S->hist, sizeof(int32_t) * (size_t)(n + 2));
    eng_vseg sg[SM_IMG_MAX];
    const int ns = eng_vsegs(S, 0, n, sg, SM_IMG_MAX);
    for (int k = 0; k < ns; k++)
        for (int j = 0; j < sg[k].m; j++) t[2 + sg[k].a + j] = sg[k].ple;
    const cudaError_t c1 = cudaMemcpyAsync(S->hist_d, t, sizeof(int32_t) * (size_t)(n + 2), cudaMemcpyHostToDevice, E->s);
    const cudaError_t c2 = cudaStreamSynchronize(E->s);
    free(t);
    if (c1 != cudaSuccess || c2 != cudaSuccess) return fail("hist：%s", cudaGetErrorString(c1 != cudaSuccess ? c1 : c2));
    return true;
}

// ---------------------------------------------------------------- 一步 forward 的編碼
static inline unsigned qf(const eng *E) { return E->pdl ? KQ_PDL : 0; }
// 除錯（SALMON_SPLIT=hc,bf,rt,kq,moe）：那些 op 每列各算一次（找哪個 op 的結果跟 nb 有關）
static bool split_on(const char *op) {
    static const char *v = (const char *)1;
    if (v == (const char *)1) v = getenv("SALMON_SPLIT");
    return v && strstr(v, op);
}
static void *gws(const eng *E) { return E->gws[E->s2_on]; } // 目前編碼的 stream 的 kq_gemm 工作區
// 量化好的 activation（kq_qx，容量 E_BMAX 列）第 r 列起：讀的 view、寫的 kops_qx
static kq_qx qxv(const void *buf, int K, int r) {
    kq_qx v = kq_qx_view(buf, K, E_BMAX);
    for (int i = 0; i < 3; i++) if (v.q[i]) v.q[i] += (size_t)r * K;
    v.xs += (size_t)r * (K / 64);
    return v;
}
static kops_qx qxo(void *buf, int K, int r) {
    const kq_qx v = qxv(buf, K, r);
    return (kops_qx){{(int8_t *)v.q[0], (int8_t *)v.q[1], (int8_t *)v.q[2]}, (float *)v.xs};
}
// dense 投影。S8_K 且有 qx（producer 量化好的 x）時走 kq_gemm_qx：每列的結果只跟 (N, K) 有關，跟 T、跟同一批還有哪些列無關
// （所以並發、驗證與單獨 decode 的每一列逐位元相同）；依 (T, 形狀) 用 dp4a 或 tensor core，權重只讀一次；工作區依 stream 分開
// （分支可以同時跑）。其他（非 S8_K、沒有 qx）每 KQ_NB_MAX 列一組走 kq_matvec_ex（FP32 的 x）。
// kq_split（SALMON_SPLIT=kq、SALMON_BATCH_SPLIT）：逐列算（除錯）
static bool mv_ex(eng *E, const eng_wq *W, const float *x, int ldx, const kq_qx *qx, float *y, int ldy, const float *scale, int T,
                  unsigned acc) {
    if (!ldx) ldx = W->K;
    if (!ldy) ldy = W->N;
    const int step = E->kq_split ? 1 : T;
    if (qx && (W->t == KQ_S8_K || W->t == KQ_Q8_0)) { // Q8_0：GGUF（同一組 API，數值定義見 kq_gemm_i8.cu 的 Q8 kernel）
        for (int t0 = 0; t0 < T; t0 += step) {
            kq_qx v = *qx;
            for (int i = 0; i < 3; i++) if (v.q[i]) v.q[i] += (size_t)t0 * W->K;
            v.xs += (size_t)t0 * (W->K / 64);
            KQ(kq_gemm_qx(E->s, W->p, W->t, W->N, W->K, &v, y + (size_t)t0 * ldy, ldy, scale ? scale + t0 : NULL, T - t0 < step ? T - t0 : step,
                          gws(E), E->gws_n, acc | qf(E)));
        }
        return true;
    }
    const int g = E->kq_split ? 1 : KQ_NB_MAX;
    for (int t0 = 0; t0 < T; t0 += g)
        KQ(kq_matvec_ex(E->s, W->p, W->t, W->N, W->K, x + (size_t)t0 * ldx, ldx, y + (size_t)t0 * ldy, ldy, scale ? scale + t0 : NULL,
                        T - t0 < g ? T - t0 : g, acc | qf(E)));
    return true;
}
static bool mv(eng *E, const eng_wq *W, const float *x, const kq_qx *qx, float *y, int T) { return mv_ex(E, W, x, 0, qx, y, 0, NULL, T, 0); }
// prefill（eng_pf.c）結尾：n 列各自走 mixer HC（kops_hcf，T = 1：h[k] += out[k]·js(ii[k])；x / xr 寫第 k 列，xr 同時量化進 qxr 第 k 列），
// 再一次 lm_head（mv，T = n：S8_K 走 kq_gemm_qx，權重讀一次），logits 寫到 E->logits 第 0…n − 1 列。
// 同 decode 的 hc(mixer)（kops_hcf 每列的結果與 T 無關）與 lm_head（kq_gemm_qx 每列只跟 (N, K) 有關）：與 decode 是同一個算法
// GGUF：mixer 走 kops_hcb（BF16、沒有 inject；x 與 x 的量化寫第 k 列），lm_head 是 Q8_0（吃未旋轉的 x），同 decode
bool eng_mixer_lm(eng *E, int n, float *const *h, const float *const *out, const float *const *ii) {
    const eng_hcw *M = &E->mixer;
    if (E->gguf) {
        for (int k = 0; k < n; k++) {
            const kops_qx xq = qxo(E->qxr, E_D, k);
            KO(kops_hcb(E->s, 1, h[k], out[k], ii[k], M->norm, M->down.p, NULL, M->up.p, NULL, E->x + (size_t)k * E_D, &xq));
        }
        const kq_qx qx = qxv(E->qxr, E_D, 0);
        return mv(E, &E->lm, E->x, &qx, E->logits, n);
    }
    for (int k = 0; k < n; k++) {
        const kops_qx xq = qxo(E->qxr, E_D, k);
        KO(kops_hcf(E->s, 1, h[k], out[k], ii[k], M->norm, M->down.p, NULL, M->up.p, NULL, E->x + (size_t)k * E_D, E->xr + (size_t)k * E_D, &xq));
    }
    const kq_qx qx = qxv(E->qxr, E_D, 0);
    return mv(E, &E->lm, E->xr, &qx, E->logits, n);
}
// 共用 x 的兩個矩陣（同一個 K）：都是 S8_K 且有 qx 時一次 kq_gemm_qx_multi（每列的結果只跟 (N0 + N1, K) 有關，
// 跟 T 無關）；否則每 KQ_NB_MAX 列一組 kq_matvec_multi（NB = 1 時一次 launch）
static bool mvm(eng *E, const kq_mv_part *pp, int n, int K, const float *x, const kq_qx *qx, int T) {
    bool tc = qx != NULL;
    for (int i = 0; i < n; i++) tc = tc && (pp[i].type == KQ_S8_K || pp[i].type == KQ_Q8_0) && pp[i].type == pp[0].type;
    if (tc) {
        const int step = E->kq_split ? 1 : T;
        for (int t0 = 0; t0 < T; t0 += step) {
            kq_mv_part p1[2];
            kq_qx v = *qx;
            for (int i = 0; i < 3; i++) if (v.q[i]) v.q[i] += (size_t)t0 * K;
            v.xs += (size_t)t0 * (K / 64);
            for (int i = 0; i < n; i++) { p1[i] = pp[i]; p1[i].y += (size_t)t0 * (pp[i].ldy ? pp[i].ldy : pp[i].N); }
            KQ(kq_gemm_qx_multi(E->s, p1, n, K, &v, NULL, T - t0 < step ? T - t0 : step, gws(E), E->gws_n, qf(E)));
        }
        return true;
    }
    const int g = E->kq_split ? 1 : KQ_NB_MAX;
    for (int t0 = 0; t0 < T; t0 += g) {
        const int m = T - t0 < g ? T - t0 : g;
        kq_mv_part p1[KQ_MULTI_MAX];
        for (int i = 0; i < n; i++) { p1[i] = pp[i]; p1[i].y += (size_t)t0 * (pp[i].ldy ? pp[i].ldy : pp[i].N); }
        KQ(kq_matvec_multi(E->s, p1, n, K, x + (size_t)t0 * K, K, m, qf(E)));
    }
    return true;
}
// hyper-connection（Strata 的 hc_norm → fwht → down / inject → hc_down_act → fwht → up → hc_mix）：
// out 不是 NULL 時先套用上一個子層延後的殘差 h += out·js(ii)；ii / io = 上一個 / 這一個 HC 的 inject 部分和（io = NULL：mixer）。
// 輸出 x（未旋轉，BF16 的 router / a / b / shared gate 用）、xr = FWHT-128(x) 與它的量化 qxr（S_K 投影與 expert 用）
static bool hc(eng *E, int T, const eng_hcw *w, const float *out, const float *ii, float *io) {
    // 一律 kops_hcf（權重是 S8_K，見 hcw；T ≤ E_BMAX = KOPS_HCF_NBMAX）：每個 token 的結果與 T 無關，所以單獨、並發、驗證的
    // 每一列逐位元相同；xr 同時量化進 qxr
    const kops_qx xq = qxo(E->qxr, E_D, 0);
    if (E->gguf) { // BF16 權重、沒有 FWHT：x 與 x 的量化（qxr 放的是未旋轉的 x），xr 不寫
        KO(kops_hcb(E->s, T, E->h, out, ii, w->norm, w->down.p, w->inject.p, w->up.p, w->inject.p ? io : NULL, E->x, &xq));
        return true;
    }
    KO(kops_hcf(E->s, T, E->h, out, ii, w->norm, w->down.p, w->inject.p, w->up.p, w->inject.p ? io : NULL, E->x, E->xr, &xq));
    return true;
}
static int bfmv(eng *E, int T, int nm, const kops_mv *mm, int K, const float *x) {
    if (split_on("bf") && T > 1) {
        for (int t = 0; t < T; t++) {
            kops_mv m2[4];
            for (int i = 0; i < nm; i++) { m2[i] = mm[i]; m2[i].y = mm[i].y + (size_t)t * mm[i].ldy; }
            const int r = kops_bf16_mv(E->s, 1, nm, m2, K, x + (size_t)t * K, K);
            if (r) return r;
        }
        return 0;
    }
    return kops_bf16_mv(E->s, T, nm, mm, K, x, K); // 所有 token 一次（每列的算式與 token 數無關）
}
static int router(eng *E, int T, const eng_lw *W) {
    if (split_on("rt") && T > 1) {
        for (int t = 0; t < T; t++) {
            const int r = kops_router(E->s, 1, W->wr, W->wsg, E->x + (size_t)t * E_D, E->rlg + t * (E_E + 1), E->ids + t * E_TOPK, E->wts + t * (E_TOPK + 1),
                                      E->w10 + t * E_TOPK, E->sgw + t, NULL);
            if (r) return r;
        }
        return 0;
    }
    return kops_router(E->s, T, W->wr, W->wsg, E->x, E->rlg, E->ids, E->wts, E->w10, E->sgw, NULL); // 所有 token 一次（每個 token 各自選）
}
static bool join_(eng *E);
// routed expert：gate_up（吃 xr 的量化 qxr）→ down（kq 先做 FWHT-128 與量化）加進 out（shared expert 的 down 已經寫進 out：acc）；
// down 之前先合併第二條 stream。kq_sxmoe 每格的結果只跟這格的輸入有關（跟 T、跟同一批還有哪些列無關）
static bool moe(eng *E, int T, const eng_lw *W, unsigned acc) {
    if (E->gguf) { // Q8 slab：gate_up 吃未旋轉 x 的量化，down 不做 FWHT（kq_sxmoe_q8_*；每格的結果同樣只跟這格的輸入有關）
        if (split_on("moe") && T > 1) {
            if (!join_(E)) return false;
            for (int t = 0; t < T; t++) {
                const kq_qx qx = qxv(E->qxr, E_D, t);
                float *A = E->H + (size_t)t * E_TOPK * E_FF;
                KQ(kq_sxmoe_q8_gate_up(E->s, &W->moe, &qx, E->ids + t * E_TOPK, A, 1, qf(E)));
                KQ(kq_sxmoe_q8_down(E->s, &W->moe, A, E->ids + t * E_TOPK, E->w10 + t * E_TOPK, E->mws, E->out + (size_t)t * E_D, E_D, 1, acc | qf(E)));
            }
            return true;
        }
        const kq_qx qx = qxv(E->qxr, E_D, 0);
        KQ(kq_sxmoe_q8_gate_up(E->s, &W->moe, &qx, E->ids, E->H, T, qf(E)));
        if (!join_(E)) return false;
        KQ(kq_sxmoe_q8_down(E->s, &W->moe, E->H, E->ids, E->w10, E->mws, E->out, E_D, T, acc | qf(E)));
        return true;
    }
    if (split_on("moe") && T > 1) {
        if (!join_(E)) return false;
        for (int t = 0; t < T; t++) {
            const kq_qx qx = qxv(E->qxr, E_D, t);
            float *A = E->H + (size_t)t * E_TOPK * E_FF;
            KQ(kq_sxmoe_gate_up(E->s, &W->moe, &qx, E->ids + t * E_TOPK, A, 1, qf(E)));
            KQ(kq_sxmoe_fwht_down(E->s, &W->moe, A, E->ids + t * E_TOPK, E->w10 + t * E_TOPK, E->mws, E->out + (size_t)t * E_D, E_D, 1, acc | qf(E)));
        }
        return true;
    }
    const kq_qx qx = qxv(E->qxr, E_D, 0);
    KQ(kq_sxmoe_gate_up(E->s, &W->moe, &qx, E->ids, E->H, T, qf(E)));
    if (!join_(E)) return false;
    KQ(kq_sxmoe_fwht_down(E->s, &W->moe, E->H, E->ids, E->w10, E->mws, E->out, E_D, T, acc | qf(E)));
    return true;
}
static bool tcopy(eng *E, void *dst, const void *src, size_t n) {
    CU(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, E->s));
    return true;
}
// trace：h + 延後的殘差（out·js）→ dst
static bool trace_resid(eng *E, const float *inj, float *dst) {
    if (!tcopy(E, E->hs, E->h, E_HCD * 4)) return false;
    KO(kops_resid(E->s, 1, E->hs, E->out, inj));
    return tcopy(E, dst, E->hs, E_HCD * 4);
}

#define ON(b) (E->kb_mask & (b))
// 不推測的 decode 累積幾步才寫回一次 DeltaNet 的 S（SALMON_GDN_LAZY = 1 … KOPS_NBMAX；預設 8；1 = 每步寫回，走原本的 kernel）。
// GB10 實測（greedy、逐位元相同）：4 比 1 快 1.2%（單路）、3.2%（8 個對話）、7.8%（64 個）；8 比 4 再快 0.2%、0.2%、0.9%（32 個 0.6%），待重放緩衝區本來就有 8 步
static int lz_k(void) {
    static int v = 0;
    if (!v) {
        v = getenv("SALMON_GDN_LAZY") ? atoi(getenv("SALMON_GDN_LAZY")) : 8;
        v = v < 1 ? 1 : v > KOPS_NBMAX ? KOPS_NBMAX : v;
    }
    return v;
}
// 這段（n 個 token）累積：1 個 token 的 decode，不是驗證、不是 trace
static bool lz_on(unsigned fl, int n) { return lz_k() > 1 && n == 1 && !(fl & (EF_VERIFY | EF_TRACE)); }
// graph 裡的分支：互不相依的小 matvec 放到第二條 stream 同時跑（capture 時 event 分叉 / 合併）
static bool fork_on(void) { static int v = -1; if (v < 0) v = !getenv("SALMON_NO_FORK"); return v; }
static bool fork_(eng *E) {
    if (!fork_on() || E->s2_on) return true;
    CU(cudaEventRecord(E->evf, E->s));
    CU(cudaStreamWaitEvent(E->s2, E->evf, 0));
    E->s1 = E->s;
    E->s = E->s2;
    E->s2_on = true;
    return true;
}
static bool side_end(eng *E) { // 回到主 stream（分支還沒合併）
    if (!E->s2_on) return true;
    CU(cudaEventRecord(E->evj, E->s2));
    E->s = E->s1;
    E->s2_on = false;
    E->joinp = true;
    return true;
}
static bool join_(eng *E) {
    if (E->s2_on && !side_end(E)) return false;
    if (!E->joinp) return true;
    CU(cudaStreamWaitEvent(E->s, E->evj, 0));
    E->joinp = false;
    return true;
}
// 文字序列的 rope 表每步算一次、各 attention 層共用（kops_rope_dec；與現算逐位元相同）。預設關（每層每個 head 現算），SALMON_ROPE_TAB=1 開
static bool rope_tab_on(void) { static int v = -1; if (v < 0) v = getenv("SALMON_ROPE_TAB") && atoi(getenv("SALMON_ROPE_TAB")); return v; }
static bool encode(eng *E, const eng_seq *q, int nq, unsigned fl, bool from_host) {
    cudaStream_t s = E->s;
    int T = 0;
    for (int i = 0; i < nq; i++) T += q[i].n;
    eng_trace *tr = (fl & EF_TRACE) ? E->trace_d : NULL;
    // 驗證（每段一個 slot，可以多個 slot）：遞迴狀態延後寫回（kops 的 defer）、位置不前進
    const bool vf = fl & EF_VERIFY;
    E->s2_on = E->joinp = false;
    // dense（S8_K 投影與 lm_head）一律 kq_gemm_qx：每列的結果只跟 (N, K) 有關，單獨、並發、驗證的每一列逐位元相同，權重只讀一次。
    // 驗證的 attention 一起算時與逐 token decode 不是逐位元相同（捨入不同，refcmp verify 的門檻是 top-1 相同、KL < 0.01；
    // v1.8.0 的驗證也不是逐位元相同）。HC（kops_hcf）每個 token 的結果與 T 無關、routed MoE（kq_sxmoe）每格只跟這格的輸入
    // 有關，任何 T 都逐位元相同（見 hc、moe）。
    // SALMON_BATCH_SPLIT=1：dense 每列各算（除錯）
    E->kq_split = split_on("kq") || (nq > 1 && getenv("SALMON_BATCH_SPLIT"));
    // 多序列（E->nsq > 0，eng_fwd_async 已把表上傳到 E->sq_d）：每個 slot 1 個 token 的那些序列，狀態相關的 kernel 一次做全部（grid 帶序列維）；
    // 其他序列（一段 prefill）照舊每個 slot 各自算
    // 驗證的多序列（E->nvs > 0，表已上傳：段 E->sq_d、列 E->vq_d）：狀態相關的 kernel 一次做全部 slot，每個 slot 的結果與各自算逐位元相同
    // （同一份本體；kops.h 的 *_vms）
    const int ns = E->nsq, vs = E->nvs;
    // GGUF：同一組 forward（單路、多序列、驗證）換成不旋轉的 producer、BF16 HC、Q8_0 / Q8 slab；每列只跟自己的輸入有關的性質不變
    const bool gg = E->gguf;
    // dense 投影的 x（只有沒有 qx 的退路會讀）：Ultra 是 FWHT 過的 xr，GGUF 是未旋轉的 x（kops_hcb 不寫 xr）
    float *const xin = gg ? E->x : E->xr;
#define PER(i) (!vs && (!ns || q[i].n != 1))
    if (from_host && ON(KB_MISC)) CU(cudaMemcpyAsync(E->tok_d, E->in_tok, (size_t)T * 4, cudaMemcpyHostToDevice, s));
    if (ns && ON(KB_MISC)) EK(eng_hist_put_ms(s, ns, E->sq_d, E->tok_d));
    if (vs && ON(KB_MISC)) EK(eng_vpos_ms(s, vs, E->sq_d, E->vpos_d));
    if (vs && ON(KB_MISC)) EK(eng_hist_put_ms(s, T, E->vq_d, E->tok_d));
    for (int i = 0; ON(KB_MISC) && i < nq; i++) if (PER(i)) EK(eng_hist_put(s, q[i].n, E->tok_d + q[i].r0, q[i].s->hist_d, q[i].s->pos_d));
    // PLE 的查表與投影（不依賴 h，先做；第二條 stream，第 1 層之前合併）。查表的 e 已經 FWHT-128，直接進 S8_K 的 key / value
    if (!fork_(E)) return false;
    const kops_qx eq0 = qxo(E->qple, E_D, 0); // GGUF：查表順便寫 e 的量化（第 sq[i].row 列）
    if (ns && ON(KB_PLE)) KO(gg ? kops_ple_gather_raw_ms(E->s, ns, &E->ple, E->sq_d, E->ple_e, &eq0) : kops_ple_gather_ms(E->s, ns, &E->ple, E->sq_d, E->ple_e));
    if (vs && ON(KB_PLE)) KO(gg ? kops_ple_gather_raw_ms(E->s, T, &E->ple, E->vq_d, E->ple_e, &eq0) : kops_ple_gather_ms(E->s, T, &E->ple, E->vq_d, E->ple_e));
    for (int i = 0; ON(KB_PLE) && i < nq; i++) {
        if (!PER(i)) continue;
        if (gg) { // GGUF：表與 key / value 都是原始基底，查表不旋轉，e 的量化順便寫（不必 kq_qact）
            const kops_qx eq = qxo(E->qple, E_D, q[i].r0);
            KO(kops_ple_gather_raw(E->s, q[i].n, &E->ple, q[i].s->hist_d, q[i].s->pos_d, E->ple_e + (size_t)q[i].r0 * E_D, &eq));
        } else KO(kops_ple_gather_gpu(E->s, q[i].n, &E->ple, q[i].s->hist_d, q[i].s->pos_d, E->ple_e + (size_t)q[i].r0 * E_D));
    }
    {
        kq_mv_part pp[2] = {{E->ple_key.p, E->ple_key.t, E->ple_key.N, E->ple_k, 0}, {E->ple_val.p, E->ple_val.t, E->ple_val.N, E->ple_v, 0}};
        const kq_qx pq = qxv(E->qple, E_D, 0);
        if (ON(KB_PLE) && !gg) KQ(kq_qact(E->s, E->ple_e, E_D, E_D, T, E->qple, E_BMAX, qf(E)));
        if (ON(KB_PLE) && !mvm(E, pp, 2, E_D, E->ple_e, &pq, T)) return false;
    }
    if (!side_end(E)) return false;
    if (ON(KB_EMBED)) KO(kops_embed(s, T, gg ? KOPS_Q8_0 : KOPS_S8_K, E->embed, E->tok_d, E_HC, E->h, E_HCD));
    for (int i = 0; vf && !vs && T > 1 && i < nq; i++) EK(eng_pos_seq(s, E->vpos_d + q[i].r0, q[i].s->pos_d, q[i].n)); // 第 r 列的位置（逐列 attention）
    // rope 表：有圖的（*_v 的 kernel）照舊現算
    const bool rtab = rope_tab_on();
    if (rtab && ON(KB_ATC)) {
        if (ns && !E->msv) KO(kops_rope_dec_ms(s, ns, 0, E->sq_d, E->rtd));
        if (vs && !E->vmsv) KO(kops_rope_dec_ms(s, vs, E->vnmax, E->sq_d, E->rtd));
        for (int i = 0; i < nq; i++) if (PER(i) && !q[i].s->nimg) KO(kops_rope_dec(s, q[i].n, q[i].s->pos_d, E->rtd + (size_t)q[i].r0 * 128));
    }
    int ji = 0; // inj 的目前那份
    bool pending = false; // E->out 是上一個子層的輸出、還沒加進 h（延後到下一個 HC 的 kops_hcf）
    int li = 0, ai = 0;
    const kq_qx qxr = qxv(E->qxr, E_D, 0), qgy = qxv(E->qgy, E_Z, 0), qay = qxv(E->qay, E_AY, 0), qsh = qxv(E->qshh, E_FF, 0);
    for (int l = 0; l < SM_LAYERS; l++) {
        const eng_lw *W = &E->L[l];
        if (l == 1) { // PLE：先套用延後的殘差（Strata：第 1 層開頭、attn HC 之前）
            if (!join_(E)) return false;
            if (pending && ON(KB_PLE)) KO(kops_resid(s, T, E->h, E->out, E->inj[ji]));
            if (ON(KB_PLE)) pending = false;
            if (tr && !tcopy(E, tr->ple_h_in, E->h, E_HCD * 4)) return false;
            if (ns && ON(KB_PLE)) KO(kops_ple_ms(s, ns, E->sq_d, E->h, E->ple_k, E->ple_v, E->ple_nk, E->ple_nq, E->ple_nc, E->ple_cw));
            if (vs && ON(KB_PLE)) KO(kops_ple_vms(s, vs, E->sq_d, E->h, E->ple_k, E->ple_v, E->ple_nk, E->ple_nq, E->ple_nc, E->ple_cw));
            for (int i = 0; ON(KB_PLE) && i < nq; i++) {
                if (!PER(i)) continue;
                const int r = q[i].r0;
                KO(kops_ple(s, q[i].n, E->h + (size_t)r * E_HCD, E->ple_k + (size_t)r * E_HCD, E->ple_v + (size_t)r * E_D, E->ple_nk, E->ple_nq,
                            E->ple_nc, E->ple_cw, q[i].s->plest, vf ? q[i].s->sp : NULL, vf ? q[i].s->ple_pend : NULL, vf));
            }
            if (tr && !tcopy(E, tr->ple_h_out, E->h, E_HCD * 4)) return false;
        }
        if (ON(KB_HC) && !hc(E, T, &W->ahc, pending ? E->out : NULL, E->inj[ji], E->inj[ji ^ 1])) return false;
        ji ^= 1;
        if (tr && !tcopy(E, tr->resid_in[l], E->h, E_HCD * 4)) return false;
        if (!W->att) {
            kops_mv mm[2] = {{W->wa, E_VH, E->ab, 2 * E_VH}, {W->wb, E_VH, E->ab + E_VH, 2 * E_VH}};
            if (ON(KB_DNP)) { // z、a / b 在第二條 stream（與 qkv 同時）；a / b 是 BF16、吃未旋轉的 x
                if (!join_(E) || !fork_(E) || !mv(E, &W->z, xin, &qxr, E->z, T)) return false;
                KO(bfmv(E, T, 2, mm, E_D, E->x));
                if (!side_end(E) || !mv(E, &W->qkv, xin, &qxr, E->qkv, T) || !join_(E)) return false;
            }
            if (ns && ON(KB_DNC)) {
                KO(kops_gdn_in_ms(s, ns, E->sq_d, li, E->qkv, E->ab, E->ab + E_VH, 2 * E_VH, W->conv, W->aneg, W->dtb, E->cv, E->gab));
                const kops_qx yq = qxo(E->qgy, E_Z, 0);
                if (lz_on(fl, 1)) KO(kops_gdn_step_lz_ms(s, ns, E->sq_d, li, E->cv, E->gab, E->z, W->nrm, E->gy, lz_k(), !gg, &yq));
                else KO(kops_gdn_step_ms(s, ns, E->sq_d, li, E->cv, E->gab, E->z, W->nrm, E->gy, !gg, &yq)); // GGUF：rot 0
            }
            if (vs && ON(KB_DNC)) {
                KO(kops_gdn_in_vms(s, vs, E->vnmax, E->sq_d, li, E->qkv, E->ab, E->ab + E_VH, 2 * E_VH, W->conv, W->aneg, W->dtb, E->cv, E->gab));
                const kops_qx yq = qxo(E->qgy, E_Z, 0);
                KO(kops_gdn_step_vms(s, vs, E->vnmax, E->sq_d, li, E->cv, E->gab, E->z, W->nrm, E->gy, !gg, &yq)); // GGUF：rot 0
            }
            for (int i = 0; ON(KB_DNC) && i < nq; i++) {
                if (!PER(i)) continue;
                const int r = q[i].r0, n = q[i].n;
                eng_slot *S = q[i].s;
                KO(kops_gdn_in(s, n, E->qkv + (size_t)r * E_QKV, E->ab + r * 2 * E_VH, E->ab + r * 2 * E_VH + E_VH, 2 * E_VH, W->conv,
                               S->conv + (size_t)li * 3 * E_QKV, W->aneg, W->dtb, E->cv + (size_t)r * E_QKV, E->gab + r * 2 * E_VH, vf ? S->sp : NULL,
                               vf ? S->conv_pend + (size_t)li * 2 * KOPS_CONV_PEND : NULL, vf));
                const kops_qx yq = qxo(E->qgy, E_Z, r);
                if (lz_on(fl, n))
                    KO(kops_gdn_step_lz(s, E->cv + (size_t)r * E_QKV, E->gab + r * 2 * E_VH, S->S + (size_t)li * E_VH * 128 * 128, E->z + (size_t)r * E_Z,
                                        W->nrm, E->gy + (size_t)r * E_Z, S->lz, S->gdn_pend + (size_t)li * 2 * KOPS_GDN_PEND, lz_k(), !gg, &yq));
                else
                    KO(kops_gdn_step(s, n, E->cv + (size_t)r * E_QKV, E->gab + r * 2 * E_VH, S->S + (size_t)li * E_VH * 128 * 128, E->z + (size_t)r * E_Z, W->nrm,
                                     E->gy + (size_t)r * E_Z, vf ? S->sp : NULL, vf ? S->gdn_pend + (size_t)li * 2 * KOPS_GDN_PEND : NULL, vf, !gg, &yq)); // GGUF：rot 0（out_proj 原始基底）
            }
            if (ON(KB_DNO) && !mv(E, &W->out, E->gy, &qgy, E->out, T)) return false;
            li++;
        } else {
            if (ON(KB_ATP)) { // k、v、indexer 在第二條 stream（與 q 同時）
                if (!join_(E) || !fork_(E) || !mv(E, &W->k, xin, &qxr, E->kk, T) || !mv(E, &W->v, xin, &qxr, E->vv, T)) return false;
                if (gg) { // GGUF 的 indexer 是 BF16 [q 512 | k 128]（相鄰）：兩個視圖一次，吃未旋轉的 x
                    const uint16_t *iw = W->idx.p;
                    const kops_mv im[2] = {{iw, 512, E->iqk, E_IQK}, {iw + (size_t)512 * E_D, E_IQK - 512, E->iqk + 512, E_IQK}};
                    KO(bfmv(E, T, 2, im, E_D, E->x));
                } else if (!mv(E, &W->idx, E->xr, &qxr, E->iqk, T)) return false;
                if (!side_end(E) || !mv(E, &W->q, xin, &qxr, E->qg, T) || !join_(E)) return false;
            }
            if (ns && ON(KB_ATC)) {
                const int cm = kv_cap_max(E);
                if (rtab && !E->msv) KO(kops_attn_prep_ms_rt(s, ns, E->sq_d, ai, E->qg, E->kk, E->vv, E->iqk, W->qn, W->kn, W->iqn, W->ikn, E->aq, E->iq, E->rtd));
                else KO((E->msv ? kops_attn_prep_ms_v : kops_attn_prep_ms)(s, ns, E->sq_d, ai, E->qg, E->kk, E->vv, E->iqk, W->qn, W->kn, W->iqn, W->ikn, E->aq,
                                                                       E->iq));
                KO(kops_qsa_select_ms(s, ns, E->sq_d, ai, cm, E->iq, E->score, E->smax, E->sel));
                const kops_qx yq = qxo(E->qay, E_AY, 0);
                KO(kops_attn_ms(s, ns, E->sq_d, ai, cm, E->aq, E->sel, 0, E->qg, E->part, E->attws_ms, E->ay, !gg, &yq)); // GGUF：rot 0
            }
            if (vs && ON(KB_ATC)) { // 驗證：各 slot 的段一起準備，選取與 attention 逐列（每列一項，位置 vpos）
                const int cm = kv_cap_max(E);
                if (rtab && !E->vmsv)
                    KO(kops_attn_prep_vms_rt(s, vs, E->vnmax, E->sq_d, ai, E->qg, E->kk, E->vv, E->iqk, W->qn, W->kn, W->iqn, W->ikn, E->aq, E->iq, E->rtd));
                else KO((E->vmsv ? kops_attn_prep_vms_v : kops_attn_prep_vms)(s, vs, E->vnmax, E->sq_d, ai, E->qg, E->kk, E->vv, E->iqk, W->qn, W->kn, W->iqn,
                                                                          W->ikn, E->aq, E->iq));
                KO(kops_qsa_select_ms(s, T, E->vq_d, ai, cm, E->iq, E->score, E->smax, E->sel));
                const kops_qx yq = qxo(E->qay, E_AY, 0);
                KO(kops_attn_ms(s, T, E->vq_d, ai, cm, E->aq, E->sel, 0, E->qg, E->part, E->attws_ms, E->ay, !gg, &yq)); // GGUF：rot 0
            }
            for (int i = 0; ON(KB_ATC) && i < nq; i++) {
                if (!PER(i)) continue;
                const int r = q[i].r0, n = q[i].n;
                eng_slot *S = q[i].s;
                const kops_kv *kv = &S->kvl[ai];
                if (S->nimg) // vision：rope 位置照 slot 的位置表（官方 kernel 不變）
                    KO(kops_attn_prep_v(s, n, S->pos_d, S->vt_d, E->qg + (size_t)r * E_QG, E->kk + r * 512, E->vv + r * 512, E->iqk + r * E_IQK, W->qn,
                                        W->kn, W->iqn, W->ikn, kv, E->aq + (size_t)r * E_AY, E->iq + r * 512));
                else
                    KO(kops_attn_prep_rt(s, n, S->pos_d, E->qg + (size_t)r * E_QG, E->kk + r * 512, E->vv + r * 512, E->iqk + r * E_IQK, W->qn, W->kn,
                                         W->iqn, W->ikn, kv, E->aq + (size_t)r * E_AY, E->iq + r * 512, rtab ? E->rtd + (size_t)r * 128 : NULL));
                KO(kops_qsa_select(s, n, S->pos_d, E->iq + r * 512, kv, E->score + (size_t)r * E->smax, E->smax, E->sel + r * 512));
                // 驗證逐列算（第 z 列 = 位置 p0 + z 的 decode）：n 列一起算時段數依 MT = ⌈8n / 16⌉ 取（launch_tc 每個 MT 各自的 nch）、
                // 每段的長度依 n 個 token 的區塊聯集，加總順序與逐 token decode 不同，near-tie 處 argmax 會翻轉
                for (int z = 0; z < (vf ? n : 1); z++) {
                    const int rz = vf ? r + z : r;
                    const kops_qx yq = qxo(E->qay, E_AY, rz);
                    KO(kops_attn(s, vf ? 1 : n, vf && T > 1 ? E->vpos_d + rz : S->pos_d, E->aq + (size_t)rz * E_AY, kv, E->sel + rz * 512, 0,
                                 E->qg + (size_t)rz * E_QG, E->part + (size_t)rz * KOPS_ATT_NCH * KOPS_QH * KOPS_ATT_PST, E->attws,
                                 E->ay + (size_t)rz * E_AY, !gg, &yq)); // GGUF：rot 0（o_proj 原始基底）
                }
            }
            if (ON(KB_ATO) && !mv(E, &W->o, E->ay, &qay, E->out, T)) return false;
            ai++;
        }
        pending = true;
        if (tr && !tcopy(E, tr->mixer_out[l], E->out, E_D * 4)) return false;
        if (ON(KB_HC) && !hc(E, T, &W->mhc, E->out, E->inj[ji], E->inj[ji ^ 1])) return false;
        ji ^= 1;
        if (tr && !tcopy(E, tr->resid_mid[l], E->h, E_HCD * 4)) return false;
        // MoE
        if (ON(KB_SH)) { // shared expert 的 gate / up 在第二條 stream（與 router、routed expert 同時），一次 launch
            if (!join_(E) || !fork_(E)) return false;
            kq_mv_part gu[2] = {{W->sg.p, W->sg.t, W->sg.N, E->shg, 0}, {W->su.p, W->su.t, W->su.N, E->shu, 0}};
            if (!mvm(E, gu, 2, W->sg.K, xin, &qxr, T)) return false;
            const kops_qx hq = qxo(E->qshh, E_FF, 0);
            if (gg) KO(kops_silu_mul_qx(E->s, T, E_FF, E->shg, E->shu, E->shh, &hq)); // GGUF：shared down 是原始基底的 Q8_0，不 FWHT
            else KO(kops_silu_mul_fwht(E->s, T, E_FF, E->shg, E->shu, E->shh, &hq)); // shared down 是 S8_K：swiglu 之後 FWHT-128
            if (!side_end(E)) return false;
        }
        if (ON(KB_RT)) KO(router(E, T, W));
        if (ON(KB_SH)) { // shared expert 的 down 也在第二條 stream（等 router 的 sgw），與 routed gate_up 同時；寫進 out，routed down 再加上
            if (!fork_(E) || !mv_ex(E, &W->sd, E->shh, E_FF, &qsh, E->out, E_D, E->sgw, T, 0) || !side_end(E)) return false;
        }
        if (ON(KB_EXP) && !moe(E, T, W, ON(KB_SH) ? KQ_ACC : 0)) return false;
        if (!join_(E)) return false;
        if (E->tap && nq == 1 && l % 10 == 5) { // drafter 的 tap（第 1 階段不會設）：這層完整的殘差（延後的 out·js 先加上）
            if (!tcopy(E, E->hs, E->h, (size_t)T * E_HCD * 4)) return false;
            KO(kops_resid(s, T, E->hs, E->out, E->inj[ji]));
            const int te = E->tap(E->tap_ctx, s, T, E->hs, E_HCD, l / 10, 0);
            if (te) return fail("tap（第 %d 層）：%d", l, te);
        }
        if (tr) {
            if (!tcopy(E, tr->router_logits[l], E->rlg, (E_E + 1) * 4) || !tcopy(E, tr->router_ids[l], E->ids, E_TOPK * 4) ||
                !tcopy(E, tr->router_wts[l], E->wts, (E_TOPK + 1) * 4) || !tcopy(E, tr->moe_out[l], E->out, E_D * 4) ||
                !trace_resid(E, E->inj[ji], tr->resid_out[l]))
                return false;
        }
    }
    if (!join_(E)) return false;
    if (ns && ON(KB_DNC) && lz_on(fl, 1)) KO(kops_gdn_lz_adv_ms(s, ns, E->sq_d, lz_k())); // 累積計數前進（30 層都做完）
    for (int i = 0; ON(KB_DNC) && i < nq; i++) if (PER(i) && lz_on(fl, q[i].n)) KO(kops_gdn_lz_adv(s, q[i].s->lz, lz_k()));
    if (vs) KO(kops_spec_clear_ms(s, vs, E->sq_d)); // 開頭重放過的不再重放（接受判定再設）
    for (int i = 0; vf && !vs && i < nq; i++) KO(kops_spec_clear(s, q[i].s->sp));
    if (ON(KB_HC) && !hc(E, T, &E->mixer, E->out, E->inj[ji], NULL)) return false;
    if (tr && !tcopy(E, tr->final_x, E->x, E_D * 4)) return false;
    if (ns && ON(KB_MISC)) EK(eng_pos_add_ms(s, ns, E->sq_d));
    for (int i = 0; ON(KB_MISC) && !vf && i < nq; i++) if (PER(i)) EK(eng_pos_add(s, q[i].s->pos_d, q[i].n));
#undef PER
    if (ON(KB_LM) && !mv(E, &E->lm, xin, &qxr, E->logits, T)) return false; // lm_head：Ultra 是 S8_K（吃 FWHT-128(x)），GGUF 是 Q8_0（吃 x）
    // 前 nsm 段（第 0 … nsm − 1 列）在裝置上取樣，token 寫到 tok_d（同時檢查非有限值）；其餘的列另外檢查。送出的 forward 只把 token 與 rng 拿回來
    const int nsm = (fl & EF_SAMPLE) ? E->nsamp : 0;
    if (nsm && ON(KB_MISC)) KO(kops_sample(s, nsm, E->logits, E_V, E_V, E->sps_d, E->tok_d, E->bad_d, E->sws));
    if (T > nsm && ON(KB_MISC)) EK(eng_nonfinite(s, T - nsm, E->logits + (size_t)nsm * E_V, E_V, E_V, E->bad_d + nsm));
    if (nsm && from_host && ON(KB_MISC)) {
        CU(cudaMemcpyAsync(E->stok_h, E->tok_d, (size_t)nsm * 4, cudaMemcpyDeviceToHost, s));
        CU(cudaMemcpyAsync(E->sps_h, E->sps_d, (size_t)nsm * sizeof(kops_samp), cudaMemcpyDeviceToHost, s));
    }
    if ((fl & EF_LOGITS) && ON(KB_MISC)) {
        if (fl & EF_LAST) {
            for (int i = nsm; i < nq; i++) {
                const int r = q[i].r0 + q[i].n - 1;
                CU(cudaMemcpyAsync(E->lg_h + (size_t)r * E_V, E->logits + (size_t)r * E_V, E_V * 4, cudaMemcpyDeviceToHost, s));
            }
        } else if (T > nsm) CU(cudaMemcpyAsync(E->lg_h + (size_t)nsm * E_V, E->logits + (size_t)nsm * E_V, (size_t)(T - nsm) * E_V * 4, cudaMemcpyDeviceToHost, s));
    }
    if (ON(KB_MISC)) CU(cudaMemcpyAsync(E->bad_h, E->bad_d, (size_t)T * 4, cudaMemcpyDeviceToHost, s));
    return true;
}

// ---------------------------------------------------------------- graph 快取
enum { GC_MAX = 96 };
typedef struct {
    int nq;
    unsigned fl;
    int ns; // 取樣的段數（EF_SAMPLE 的 E->nsamp；decode 迴圈是 1）
    int nsq; // 多序列的序列數（這些序列的 slot 指標在 E->sq_d 的表裡，key 不含 slot）
    int vT, vn; // 多個 slot 的驗證（SALMON_GRAPH_MIX，見 vms_setup）：總列數、最大的 n；這時 q 全 0
    struct { int sid, n, r0; unsigned gen; } q[E_BMAX];
} gkey;
struct eng_graph {
    gkey key;
    cudaGraphExec_t ex;
    unsigned long long used;
    int nodes;
};

static void mkkey(gkey *k, const eng_seq *q, int nq, unsigned fl, int ns) {
    memset(k, 0, sizeof *k);
    k->nq = nq;
    k->fl = fl & ~(unsigned)EF_NOMTP;
    k->ns = ns;
    for (int i = 0; i < nq; i++) { k->q[i].sid = q[i].s->id; k->q[i].n = q[i].n; k->q[i].r0 = q[i].r0; k->q[i].gen = q[i].s->gen; }
    for (int i = 0; i < nq; i++) if (q[i].s->nimg) k->fl |= 0x400; // vision 的 slot：attn_prep 走 *_v（另一份 graph；純文字的 key 不變）
}
// 多序列的表：nq > 1 時每個 slot 1 個 token 的序列（驗證不用）。表在 E->sq_h，上傳到 E->sq_d（stream 上，接在前一個 forward 之後）
static bool ms_setup(eng *E, const eng_seq *q, int nq, unsigned fl, gkey *k) {
    E->nsq = E->nvs = 0;
    E->msv = false;
    if (nq < 2 || (fl & (EF_VERIFY | EF_TRACE)) || getenv("SALMON_NO_MS")) return true;
    int ns = 0;
    for (int i = 0; i < nq; i++) {
        if (q[i].n != 1) continue;
        const eng_slot *S = q[i].s;
        kops_seq *t = &E->sq_h[ns++];
        memset(t, 0, sizeof *t);
        t->S = S->S; t->conv = S->conv; t->plest = S->plest; t->pos = S->pos_d; t->hist = S->hist_d; t->row = q[i].r0;
        if (lz_on(fl, 1)) { t->sp = S->lz; t->gdn_pend = S->gdn_pend; }
        if (S->nimg) { t->vt = S->vt_d; E->msv = true; }
        memcpy(t->kv, S->kvl, sizeof t->kv);
        if (k) { k->q[i].sid = -1; k->q[i].gen = 0; }
    }
    if (!ns) return true;
    E->nsq = ns;
    if (k) k->nsq = ns;
    CU(cudaMemcpyAsync(E->sq_d, E->sq_h, (size_t)ns * sizeof(kops_seq), cudaMemcpyHostToDevice, E->s));
    return true;
}

// SALMON_GRAPH_MIX=1：有序列超過 1 個 token 的並發 forward（並發 MTP 的驗證）也走 graph（預設直接送 kernel）
static bool graph_mix(void) {
    static int v = -1;
    if (v < 0) v = getenv("SALMON_GRAPH_MIX") && atoi(getenv("SALMON_GRAPH_MIX"));
    return v;
}
// 驗證的多序列的表：≥ 2 個 slot 的驗證（EF_VERIFY）。每個 slot 一段放 sq_h，每列一項放 vq_h；上傳到 sq_d / vq_d（stream 上，接在前一個
// forward 之後）。k：graph 的 key。encode 的 vs 分支只用 (段數, 總列數, vnmax, 有沒有 vision) 與固定位址的緩衝區，各段的 slot、列數、第一列
// 都在表裡（graph 外上傳），所以 key 不含它們（EF_LAST 例外：複製哪幾列 logits 依各段的列數）
static bool vms_setup(eng *E, const eng_seq *q, int nq, unsigned fl, gkey *k) {
    E->nvs = E->vnmax = 0;
    E->vmsv = false;
    if (nq < 2 || !(fl & EF_VERIFY) || (fl & EF_TRACE) || getenv("SALMON_NO_MS") || getenv("SALMON_NO_VMS")) return true;
    int nr = 0;
    for (int i = 0; i < nq; i++) {
        const eng_slot *S = q[i].s;
        const int n = q[i].n;
        kops_seq *t = &E->sq_h[i];
        memset(t, 0, sizeof *t);
        t->S = S->S; t->conv = S->conv; t->plest = S->plest; t->pos = S->pos_d; t->hist = S->hist_d; t->row = q[i].r0; t->n = n;
        t->sp = S->sp; t->gdn_pend = S->gdn_pend; t->conv_pend = S->conv_pend; t->ple_pend = S->ple_pend;
        if (S->nimg) { t->vt = S->vt_d; E->vmsv = true; }
        memcpy(t->kv, S->kvl, sizeof t->kv);
        for (int z = 0; z < n; z++) {
            kops_seq *u = &E->vq_h[nr++];
            memset(u, 0, sizeof *u);
            u->pos = E->vpos_d + q[i].r0 + z; u->hist = S->hist_d; u->row = q[i].r0 + z; u->n = 1;
            memcpy(u->kv, S->kvl, sizeof u->kv);
        }
        if (n > E->vnmax) E->vnmax = n;
    }
    E->nvs = nq;
    if (graph_mix() && !(fl & EF_LAST)) {
        memset(k->q, 0, sizeof k->q);
        k->vT = nr;
        k->vn = E->vnmax;
    }
    CU(cudaMemcpyAsync(E->sq_d, E->sq_h, (size_t)nq * sizeof(kops_seq), cudaMemcpyHostToDevice, E->s));
    CU(cudaMemcpyAsync(E->vq_d, E->vq_h, (size_t)nr * sizeof(kops_seq), cudaMemcpyHostToDevice, E->s));
    return true;
}

static eng_graph *gc_find(eng *E, const gkey *k) {
    for (int i = 0; i < E->ngc; i++)
        if (!memcmp(&E->gc[i].key, k, sizeof *k)) { E->gc[i].used = ++E->clock; E->gst[k->vT > 0].hit++; return &E->gc[i]; }
    return NULL;
}
void eng_graph_prof(const eng *E) {
    static const char *const nm[2] = {"decode 等", "多 slot 驗證"};
    fprintf(stderr, "[graph] 快取 %d / %d 份", E->ngc, GC_MAX);
    for (int i = 0; i < 2; i++)
        fprintf(stderr, "；%s：重用 %lld、擷取 %lld（平均 %.2f ms）、換掉別的 %lld", nm[i], E->gst[i].hit, E->gst[i].cap,
                E->gst[i].cap ? E->gst[i].ms / E->gst[i].cap : 0., E->gst[i].evict);
    fprintf(stderr, "\n");
}
// g（這裡釋放）→ instantiate → 放進快取，滿了換掉最久沒用的。先 instantiate 成功才動快取：失敗時已有的 graph 都不變
// t0：開始擷取的時間（統計）
static eng_graph *gc_put(eng *E, const gkey *k, cudaGraph_t g, double t0, const char *what) {
    size_t nn = 0;
    cudaGraphGetNodes(g, NULL, &nn);
    cudaGraphExec_t ex = NULL;
    const cudaError_t ie = cudaGraphInstantiate(&ex, g, 0);
    cudaGraphDestroy(g);
    if (ie != cudaSuccess) { fail("cudaGraphInstantiate%s：%s", what, cudaGetErrorString(ie)); return NULL; }
    if (!E->gc) E->gc = calloc(GC_MAX, sizeof(eng_graph));
    int o = 0;
    if (E->ngc < GC_MAX) o = E->ngc++;
    else {
        for (int i = 1; i < E->ngc; i++) if (E->gc[i].used < E->gc[o].used) o = i;
        cudaGraphExecDestroy(E->gc[o].ex);
        E->gst[k->vT > 0].evict++;
    }
    E->gst[k->vT > 0].cap++;
    E->gst[k->vT > 0].ms += (sm_now() - t0) * 1e3;
    E->gc[o] = (eng_graph){.key = *k, .ex = ex, .used = ++E->clock, .nodes = (int)nn};
    return &E->gc[o];
}

static bool capture_fwd(eng *E, const eng_seq *q, int nq, unsigned fl, cudaGraph_t *out) {
    CU(cudaStreamBeginCapture(E->s, cudaStreamCaptureModeThreadLocal));
    const bool ok = encode(E, q, nq, fl, true);
    cudaGraph_t g = NULL;
    const cudaError_t ce = cudaStreamEndCapture(E->s, &g);
    if (!ok) { if (g) cudaGraphDestroy(g); cudaGetLastError(); return false; }
    if (ce != cudaSuccess) return fail("cudaStreamEndCapture：%s", cudaGetErrorString(ce));
    *out = g;
    return true;
}

static bool use_graph(void) {
    static int v = -1;
    if (v < 0) v = !(getenv("SALMON_NO_GRAPH") && atoi(getenv("SALMON_NO_GRAPH")));
    return v;
}

// 待重放緩衝區（第一次驗證時配置；指標變了，graph 要重新 capture）
static bool spb_alloc(eng *E, eng_slot *S) {
    if (S->spb.dev) return true;
    const size_t g = (size_t)E_NLIN * 2 * KOPS_GDN_PEND, c = (size_t)E_NLIN * 2 * KOPS_CONV_PEND, p = (size_t)2 * KOPS_PLE_PEND;
    if (!sm_dbuf_new(E->g, (g + c + p) * 4, &S->spb)) return fail("slot %d 待重放緩衝區：%s", S->id, sm_gpu_error());
    S->gdn_pend = S->spb.dev;
    S->conv_pend = S->gdn_pend + g;
    S->ple_pend = S->conv_pend + c;
    S->gen++;
    return true;
}

// decode 累積的步數寫回 S（只送 kernel，不等）
static bool lz_commit(eng *E, eng_slot *S) {
    if (!S->lzp) return true;
    EK(eng_spec_replay_S(E->s, (const int32_t *)S->lz, S->S, S->gdn_pend));
    KO(kops_spec_clear(E->s, S->lz));
    S->lzp = false;
    return true;
}
bool eng_spec_commit(eng *E, eng_slot *S) {
    if (!S->spJ && !S->lzp) return true;
    if (!lz_commit(E, S)) return false;
    if (S->spJ) {
        EK(eng_spec_replay(E->s, (const int32_t *)S->sp, S->S, S->conv, S->plest, S->gdn_pend, S->conv_pend, S->ple_pend));
        KO(kops_spec_clear(E->s, S->sp));
    }
    CU(cudaStreamSynchronize(E->s));
    S->spJ = 0;
    return true;
}
bool eng_spec_drop(eng *E, eng_slot *S) {
    if (S->spJ) { KO(kops_spec_clear(E->s, S->sp)); S->spJ = 0; }
    if (S->lzp) { KO(kops_spec_clear(E->s, S->lz)); S->lzp = false; }
    return true;
}
// 不是驗證的一段送出之前：累積的（lz_on）配好緩衝區、把推測解碼的 spJ 寫回（lz 接著累積）；其他的把兩種都寫回
static bool lz_prep(eng *E, eng_slot *S, int n, unsigned fl) {
    if (!lz_on(fl, n)) return eng_spec_commit(E, S);
    if (!spb_alloc(E, S) || (S->spJ && !eng_spec_commit(E, S))) return false;
    S->lzp = true;
    return true;
}

static bool fwd_main(eng *E, const eng_seq *q, int nq, unsigned fl) {
    int T = 0;
    for (int i = 0; i < nq; i++) {
        if ((fl & EF_VERIFY) && !spb_alloc(E, q[i].s)) return false;
        T += q[i].n;
        if (!((fl & EF_VERIFY) ? lz_commit(E, q[i].s) : lz_prep(E, q[i].s, q[i].n, fl))) return false; // 驗證自己在開頭重放 spJ（lz 的要先寫回）
        if (!eng_kv_reserve(E, q[i].s, q[i].s->pos + q[i].n + 1)) return false;
    }
    if (T < 1 || T > E_BMAX || nq > E_BMAX) return fail("forward：T = %d", T);
    for (int i = 0; i < nq; i++) if (q[i].n < 1 || q[i].n > E_TMAX) return fail("forward：slot %d 一次 %d 個 token", q[i].s->id, q[i].n);
    const int ns = (fl & EF_SAMPLE) ? E->nsamp : 0;
    if ((fl & EF_SAMPLE) && (ns < 1 || ns > nq || (fl & (EF_VERIFY | EF_TRACE)))) return fail("forward：取樣 %d 段", ns);
    for (int i = 0; i < ns; i++) if (q[i].n != 1 || q[i].r0 != i) return fail("forward：取樣的第 %d 段不是第 %d 列的 1 個 token", i, i);
    if ((fl & EF_TRACE) && !E->trace_d) {
        CU(cudaMalloc((void **)&E->trace_d, sizeof(eng_trace)));
    }
    gkey k;
    mkkey(&k, q, nq, fl, ns);
    if (!ms_setup(E, q, nq, fl, &k) || !vms_setup(E, q, nq, fl, &k)) return false;
    // 並發時的 graph（W45）：列數 > SALMON_GRAPH_ROWS（預設不限）或有序列超過 1 個 token（並發 MTP 的驗證；SALMON_GRAPH_MIX=1 時走 graph，
    // key 見 vms_setup）時直接送 kernel
    static int grows = -1;
    if (grows < 0) grows = getenv("SALMON_GRAPH_ROWS") ? atoi(getenv("SALMON_GRAPH_ROWS")) : E_BMAX;
    bool mixq = false;
    for (int i = 0; nq > 1 && i < nq; i++) mixq |= q[i].n > 1;
    if (!use_graph() || (nq > 1 && (T > grows || (mixq && !graph_mix())))) return encode(E, q, nq, fl, true);
    if (E->tap && nq == 1) k.fl |= 0x200;
    eng_graph *G = gc_find(E, &k);
    if (!G) {
        cudaGraph_t g = NULL;
        const double t0 = sm_now();
        if (!capture_fwd(E, q, nq, fl, &g) || !(G = gc_put(E, &k, g, t0, ""))) return false;
    }
    CU(cudaGraphLaunch(G->ex, E->s));
    return true;
}
// MTP 的 KV（E->mtp）：這次 forward 的各段。送在主模型的 forward 之後、同一條 stream（eng_fwd 量的 GPU 時間包含它，host 只等一次）；
// 不在 graph 裡：各段的 slot、位置、能不能接上（eng_mtp4.c 的 last_pos）每次都可能不同
static bool fwd_mtp(eng *E, const eng_seq *q, int nq) {
    if (!E->mtp) return true;
    eng_mseq m[E_BMAX];
    for (int i = 0; i < nq; i++) m[i] = (eng_mseq){q[i].s, E->in_tok + q[i].r0, q[i].r0, q[i].n, q[i].s->pos, NULL}; // decode / 驗證只有文字
    return E->mtp(E->mtp_ctx, E, m, nq, E->h, NULL, NULL);
}
bool eng_fwd_async(eng *E, const eng_seq *q, int nq, unsigned fl) {
    return eng_pf_mtp_flush(E) && fwd_main(E, q, nq, fl) && ((fl & EF_NOMTP) || fwd_mtp(E, q, nq));
}

bool eng_capture(eng *E, const eng_seq *q, int nq, unsigned fl, cudaGraphExec_t *ex) {
    for (int i = 0; i < nq; i++) if (!lz_prep(E, q[i].s, q[i].n, fl) || !eng_kv_reserve(E, q[i].s, q[i].s->pos + q[i].n + 1)) return false;
    if (!ms_setup(E, q, nq, fl, NULL)) return false;
    cudaGraph_t g;
    if (!capture_fwd(E, q, nq, fl, &g)) return false;
    const cudaError_t ie = cudaGraphInstantiate(ex, g, 0);
    cudaGraphDestroy(g);
    if (ie != cudaSuccess) return fail("cudaGraphInstantiate：%s", cudaGetErrorString(ie));
    return true;
}

bool eng_sync(eng *E) {
    CU(cudaStreamSynchronize(E->s));
    return true;
}

bool eng_fwd(eng *E, const eng_seq *q, int nq, unsigned fl) {
    cudaEvent_t a = NULL, b = NULL;
    const bool tm = !getenv("SALMON_NO_TIMING");
    if (tm) { cudaEventCreate(&a); cudaEventCreate(&b); cudaEventRecord(a, E->s); }
    bool ok = eng_fwd_async(E, q, nq, fl);
    if (tm) cudaEventRecord(b, E->s);
    if (ok) ok = eng_sync(E);
    if (tm) {
        float ms = 0;
        if (ok && cudaEventElapsedTime(&ms, a, b) == cudaSuccess) E->last_ms = ms;
        cudaEventDestroy(a);
        cudaEventDestroy(b);
    }
    if (!ok) { cudaGetLastError(); return false; }
    if (fl & EF_VERIFY) { // 位置不動；開頭重放過了
        for (int i = 0; i < nq; i++) { q[i].s->spJ = 0; q[i].s->last = sm_now(); }
        return true;
    }
    int T = 0;
    for (int i = 0; i < nq; i++) T += q[i].n;
    for (int i = 0; i < nq; i++) { // host 這邊的位置與歷史
        eng_slot *S = q[i].s;
        for (int t = 0; t < q[i].n; t++) S->hist[S->pos + 2 + t] = E->in_tok[q[i].r0 + t];
        S->exact = -1; // 與從 0 的 prefill（kpf）逐位元相同的只有 eng_pf_fwd_ms 算的
        S->pos += q[i].n;
        S->vlen = S->pos;
        S->last = sm_now();
    }
    return true;
}

// ---------------------------------------------------------------- 推測解碼的驗證
bool eng_verify(eng *E, eng_slot *S, const int32_t *tok, int nb, unsigned fl) {
    if (nb < 1 || nb > E_TMAX) return fail("驗證：nb = %d", nb);
    memcpy(E->in_tok, tok, sizeof(int32_t) * (size_t)nb);
    eng_seq q = {S, nb, 0};
    return eng_fwd(E, &q, 1, (fl & ~(unsigned)(EF_PF | EF_TRACE | EF_LAST)) | EF_VERIFY);
}

bool eng_verify_accept(eng *E, eng_slot *S, int nb, kops_gen g, int *j, int32_t *next) {
    KO(kops_spec_accept(E->s, nb - 1, E->logits, E_V, E_V, E->tok_d + 1, g, S->rng_d, S->sp, E->jn_d, S->pos_d, S->hist_d, E->spws));
    CU(cudaMemcpyAsync(E->jn_h, E->jn_d, 8, cudaMemcpyDeviceToHost, E->s));
    CU(cudaStreamSynchronize(E->s));
    const int jj = E->jn_h[0];
    for (int t = 0; t <= jj; t++) S->hist[S->pos + 2 + t] = E->in_tok[t];
    S->pos += jj + 1;
    S->vlen = S->pos;
    S->exact = -1;
    S->spJ = jj + 1;
    *j = jj;
    *next = E->jn_h[1];
    return true;
}

// ---------------------------------------------------------------- decode 迴圈（while 條件節點）
static bool capture_loop(eng *E, eng_slot *S, cudaGraph_t *out) {
    cudaGraph_t g;
    CU(cudaGraphCreate(&g, 0));
    cudaGraphConditionalHandle h;
    CU(cudaGraphConditionalHandleCreate(&h, g, 1, cudaGraphCondAssignDefault));
    struct cudaGraphNodeParams np;
    memset(&np, 0, sizeof np);
    np.type = cudaGraphNodeTypeConditional;
    np.conditional.handle = h;
    np.conditional.type = cudaGraphCondTypeWhile;
    np.conditional.size = 1;
    cudaGraphNode_t node;
    CU(cudaGraphAddNode(&node, g, NULL, NULL, 0, &np));
    cudaGraph_t body = np.conditional.phGraph_out[0];
    CU(cudaStreamBeginCaptureToGraph(E->s, body, NULL, NULL, 0, cudaStreamCaptureModeThreadLocal));
    eng_seq q = {S, 1, 0};
    E->nsq = E->nvs = 0;
    E->nsamp = 1;
    bool ok = encode(E, &q, 1, EF_SAMPLE, false); // 取樣（kops_sample）的 token 寫到 tok_d，下一輪接著餵
    if (ok) ok = !eng_loop_ctl(E->s, E->tok_d, E->ring, E->bad_d, h) || fail("loop_ctl");
    cudaGraph_t b2 = NULL;
    const cudaError_t ce = cudaStreamEndCapture(E->s, &b2);
    if (!ok || ce != cudaSuccess) { cudaGraphDestroy(g); cudaGetLastError(); return ok ? fail("capture loop：%s", cudaGetErrorString(ce)) : false; }
    *out = g;
    return true;
}

bool eng_loop_launch(eng *E, eng_slot *S, const kops_samp *sp) {
    if (!lz_prep(E, S, 1, EF_SAMPLE)) return false; // 迴圈本體同 capture_loop 的 encode（EF_SAMPLE、1 個 token）
    if (!eng_kv_reserve(E, S, S->pos + E->ring->max + 2)) return false;
    E->sps_h[0] = *sp;
    CU(cudaMemcpyAsync(E->sps_d, E->sps_h, sizeof(kops_samp), cudaMemcpyHostToDevice, E->s));
    gkey k;
    eng_seq q = {S, 1, 0};
    mkkey(&k, &q, 1, 0, 1);
    k.fl |= 0x100;
    eng_graph *G = gc_find(E, &k);
    if (!G) {
        cudaGraph_t g = NULL;
        const double t0 = sm_now();
        if (!capture_loop(E, S, &g) || !(G = gc_put(E, &k, g, t0, "（loop）"))) return false;
    }
    CU(cudaGraphLaunch(G->ex, E->s));
    return true;
}

// ---------------------------------------------------------------- 開啟
bool eng_open(eng *E, const char *model_dir, int max_ctx, int nslots, char *err, size_t errlen) {
    E->max_ctx = max_ctx;
    E->kb_mask = KB_ALL;
    // PDL 預設開（SALMON_PDL=0 關）。以 PDL launch 的 kernel 在讀前一個 kernel 的輸出之前要先 griddepcontrol.wait，wait 之前不寫全域記憶體。
    // 9a052aa 在 Qwen3.6 的 decode 看到 PDL＋第二條 stream 偶爾不逐位元相同，根因沒找到；那份 encode 與 kernel 在 f845cf9 換成 Qwen4。
    // Qwen4 重測：一般 decode 與 MTP 推測解碼在 PDL 開時每步 logits 每次都相同、也與 PDL 關相同；q4_vs_strata（含 batch == alone）通過
    E->pdl = !(getenv("SALMON_PDL") && !atoi(getenv("SALMON_PDL")));
    kops_set_pdl(E->pdl);
    eng_set_pdl(E->pdl);
    E->g = sm_gpu_open();
    if (!E->g) { snprintf(err, errlen, "GPU：%s", sm_gpu_error()); return false; }
    size_t gf = 0, gt = 0;
    sm_gpu_mem_info(&gf, &gt);
    plat_mem pm = {0};
    plat_meminfo(&pm);
    fprintf(stderr, "[engine] GPU %s（%d SM），MemAvailable %.1f GB，預算 %.0f GB\n", sm_gpu_name(E->g), sm_gpu_sm_count(E->g), pm.avail / 1e9,
            sm_gpu_budget(E->g) / 1e9);
    const double t0 = sm_now();
    E->m = sm_model_open(model_dir, err, errlen);
    if (!E->m) return false;
    E->gguf = E->m->src == SM_SRC_GGUF;
    // 一次算好的記憶體預算：權重（各區域）+ PLE 表（cudaMalloc）+ 工作區 + 8 GB 餘裕，剩下的給 slot（KV、狀態、快照）
    double wb = 0;
    for (int i = 0; i < E->m->st->nfiles; i++) wb += (double)E->m->st->files[i]->size;
    const double pfb = (double)eng_pf_need(E), pleb = (double)E->m->ple_tab.len;
    const double need = wb + pleb + 8e9 + 2e9 + pfb;
    if (pm.avail && pm.avail < need) {
        snprintf(err, errlen, "記憶體不夠：MemAvailable %.1f GB，權重 %.1f GB + PLE 表 %.1f GB + 餘裕 8 GB + 工作區 2 GB + prefill %.1f GB", pm.avail / 1e9,
                 wb / 1e9, pleb / 1e9, pfb / 1e9);
        return false;
    }
    if (!sm_wload_open(E->g, E->m, &E->w, err, errlen)) return false; // Ultra：sm_wload_model；GGUF：sm_wload_plan
    fprintf(stderr, "[engine] 權重載進 GPU：%.2f GB，%.2f 秒（%.1f GB/s）\n", E->w.dev_bytes / 1e9, E->w.secs, E->w.dev_bytes / E->w.secs / 1e9);
    // stream 先建：之後的裝置端初始化（bind 的 expert 目錄、ws_alloc 清 0、prefill 權重複本）都排在 E->s 上。E->s 是 non-blocking，
    // legacy stream 的 cudaMemcpy / cudaMemset 與它沒有先後，第一次 forward 可能在它們做完之前就讀
    if (cudaStreamCreateWithFlags(&E->s, cudaStreamNonBlocking) != cudaSuccess || cudaStreamCreateWithFlags(&E->s2, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&E->evf, cudaEventDisableTiming) != cudaSuccess || cudaEventCreateWithFlags(&E->evj, cudaEventDisableTiming) != cudaSuccess) {
        snprintf(err, errlen, "cudaStreamCreate 失敗");
        return false;
    }
    if (!(E->gguf ? bind_gguf(E) : bind(E)) || !ple_load(E)) { snprintf(err, errlen, "%s", eng_err()); return false; }
    if (!ws_alloc(E) || !eng_kv_open(E)) { snprintf(err, errlen, "%s", eng_err()); return false; }
    if (!eng_pf_open(E)) { snprintf(err, errlen, "%s", eng_err()); return false; }
    E->nslots = nslots;
    E->slots = calloc((size_t)nslots, sizeof(eng_slot));
    for (int i = 0; i < nslots; i++) E->slots[i].id = i;
    plat_meminfo(&pm);
    // slot 的記憶體上限由 serve 決定（SLOT_BUDGET：SALMON_SLOT_MEM_GB 以內，隨系統可用記憶體與 SALMON_MEM_LEVEL_MIN 重算）；engine 不另算
    fprintf(stderr, "[engine] 開好：%.1f 秒；MemAvailable %.1f GB\n", sm_now() - t0, pm.avail / 1e9);
    return true;
}

void eng_close(eng *E) {
    if (!E) return;
    if (E->s) cudaStreamSynchronize(E->s);
    if (getenv("SALMON_PAR_PROF")) eng_graph_prof(E);
    for (int i = 0; i < E->nslots; i++) { eng_slot_free(E, &E->slots[i]); free(E->slots[i].hist); free(E->slots[i].img); free(E->slots[i].vt_h); }
    free(E->slots);
    eng_kv_close(E);
    eng_pf_close(E);
    for (int i = 0; i < E->ngc; i++) cudaGraphExecDestroy(E->gc[i].ex);
    free(E->gc);
    if (E->trace_d) cudaFree(E->trace_d);
    sm_dbuf_free(E->g, &E->wsb);
    if (E->in_tok) cudaFreeHost(E->in_tok);
    if (E->lg_h) cudaFreeHost(E->lg_h);
    if (E->bad_h) cudaFreeHost(E->bad_h);
    if (E->sps_h) cudaFreeHost(E->sps_h);
    if (E->stok_h) cudaFreeHost(E->stok_h);
    if (E->jn_h) cudaFreeHost(E->jn_h);
    if (E->ring) cudaFreeHost(E->ring);
    if (E->ple_dev) cudaFree(E->ple_dev);
    if (E->sxdir) cudaFree(E->sxdir);
    if (E->s) cudaStreamDestroy(E->s);
    sm_wload_free(&E->w);
    sm_model_close(E->m);
    sm_gpu_close(E->g);
}
