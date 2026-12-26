// CUDA engine 內部：模型綁定、slot（每個對話的 GPU 狀態）、一步 forward 的編碼與 CUDA Graph 快取（eng_core.c），
// engine_cuda.c 在上面實作 engine.h 的 API（單一對話、並發、快照、SSD 快取）。
#pragma once
#include <cuda_runtime_api.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "eng.h"
#include "eng_const.h"
#include "eng_err.h"
#include "eng_slots.h"
#include "engine.h"
#include "gpu.h"
#include "kops/kops.h"
#include "kq/kq.h"
#include "model.h"
#include "wload.h"

enum {
    E_D = SM_HIDDEN, E_HC = SM_HC, E_HCD = SM_HCD, E_LR = SM_HC_LOWRANK, E_V = SM_VOCAB,
    E_NLIN = SM_NLIN, E_NATT = SM_NATT,
    E_VH = SM_LIN_VH, E_KH = SM_LIN_KH, E_QKV = SM_LIN_QKV, E_Z = 4096, // DeltaNet：value / key head、conv 的通道（q 2048 | k 2048 | v 4096）、z
    E_QG = 8192, E_AY = 4096, E_IQK = 640,          // QSA：q + gate、attention 輸出（16 × 256）、indexer q（4 × 128）+ raw k（128）
    E_E = SM_EXPERTS, E_TOPK = SM_TOPK, E_FF = SM_MOE_INTER, // MoE
    E_TR = E_LR + E_HC,     // HC 的 down 輸出 t 與 inject 輸出 raw 相鄰（raw = t + E_LR）
    E_TMAX = 8,             // 一個 slot 一次 forward 最多幾個 token（kops 的 NB 上限）
    E_BMAX = SM_BMAX,       // 一次 forward 最多幾列（並發 MTP 的驗證：各 slot 的 [目前 token, 猜測 …] 合計；預設 128；GB10、GGUF 的總吞吐比 72 列：48 個對話 +15%、64 個 +9–11%，≤ 32 個持平；make BMAX=… 可以改小）
    E_EOS = SM_EOS,
    E_KV_ALIGN = SM_KV_ALIGN, // KV 容量的對齊
};
_Static_assert((int)E_BMAX == (int)KQ_SXMOE_NB_MAX && (int)E_BMAX == (int)KOPS_HCF_NBMAX && (int)E_BMAX == (int)KOPS_HCB_NBMAX, "一次 forward 的列數上限");
_Static_assert((int)E_BMAX >= (int)SM_PAR_MAX && E_BMAX <= 128, "E_BMAX：每個對話至少一列；mtp4_prep / mtp4_pos 一次最多 128 個 slot");

// 一個量化矩陣（Strata S_K：t = KQ_STRATA + 格式碼；吃 FWHT-128 過的輸入）。
// GGUF 模型（E->gguf）：t = KQ_Q8_0（原始基底、吃未旋轉的 x）或 KQ_BF16（HC、indexer；kops_hcb / kops_bf16_mv）
typedef struct {
    const void *p;
    int t, N, K;
} eng_wq;

// 一個 hyper-connection（Ultra：kops_hcf，down / up / inject 都是 S8_K；GGUF：kops_hcb，都是 BF16）
typedef struct {
    const float *norm;      // [HCD] F32（1 + hc_norm）
    eng_wq down, up, inject; // inject.p = NULL：沒有（最後的 mixer）
} eng_hcw;

typedef struct {
    eng_hcw ahc, mhc;
    bool att;
    // DeltaNet
    eng_wq qkv, z, out;
    const uint16_t *wa, *wb;
    kops_w conv, dtb, nrm;
    const float *aneg;
    // attention
    eng_wq q, k, v, o;
    eng_wq idx;             // index_qk_proj [640][2048]（indexer q 4 × 128 + raw k 128）
    kops_w qn, kn, iqn, ikn;
    // MoE
    kops_w wr, wsg;         // router [256][2048]、shared_expert_gate [1][2048] BF16（吃未旋轉的 x）
    kq_sxmoe moe;
    eng_wq sg, su, sd;
    double moe_bytes_per_expert;
} eng_lw;

// 遞迴狀態的大小（每個 slot）：DeltaNet S [30][32][128][128]（kops_gdn_st），之後接 conv、PLE conv（FP32）
#define E_S_ELEMS ((size_t)E_NLIN * E_VH * 128 * 128)
#define E_S_BYTES (E_S_ELEMS * sizeof(kops_gdn_st))
#define E_CONV_FLOATS ((size_t)E_NLIN * 3 * E_QKV)
#define E_PLEST_FLOATS ((size_t)9 * E_HCD)
#define E_STATE_BYTES (E_S_BYTES + (E_CONV_FLOATS + E_PLEST_FLOATS) * 4)
// KV：分頁（src/cuda/eng_kv.c；一頁 64 個 token × E_NATT 層，每層 KOPS_KV_LBYTES，排列見 kops.h 的 kops_kv）
typedef struct eng_kvpool eng_kvpool;

typedef struct eng_snap { // 快照的 buffer（metadata 在 eng_slot 的 snaps 同一格）
    sm_dbuf d;          // E_STATE_BYTES
    double t;           // 最近一次用到
} eng_snap;

enum { E_SNAP_MAX = SM_SNAP_MAX };

typedef struct eng_slot {
    SM_SLOT_META;           // id、live、pos、kvlen、exact、tag、快照的 metadata …（eng_slots.h）
    int32_t *pos_d;         // 裝置上的位置（kernel 讀）
    int32_t *hist_d;        // 裝置上的 token 歷史 [max_ctx + 2 + E_TMAX]（hist[0..1] = EOS）
    int32_t *hist;          // host 的 token 歷史（同上）
    int kvcap;              // 已配置頁的 token 數（= 64·npg）
    sm_dbuf st, small;      // 遞迴狀態（S、conv、PLE conv）、pos / hist
    // KV 的頁表（eng_kv.c）：第 i 頁（位置 64i …）的頁號 pg[i]（−1 = 沒有；前 npg 頁連續配置），位址的 pinned 鏡像 pt_h 與裝置的 pt_d
    int32_t *pg;
    uint64_t *pt_h, *pt_d;
    sm_dbuf ptb;
    int npg;
    int kch;                // 正在從哪個 chunk 配頁（−1 = 沒有）
    const eng_kvpool *kvp;
    kops_gdn_st *S;         // DeltaNet 遞迴狀態（st 的開頭）
    float *conv, *plest;
    kops_kv kvl[E_NATT];
    unsigned gen;           // KV 重新配置過幾次（graph 快取的 key）
    // 快照（遞迴狀態；KV 不必複製：位置 ≤ pos 的 KV 不會被改寫）
    eng_snap snapb[E_SNAP_MAX];
    int vlen;               // 狀態有效的 token 數（hist 的前 vlen 個 token 與狀態一致；生成結束時最後一個 token 可能沒餵）
    // 推測解碼的驗證（eng_verify）：sp、rng 在 small 的開頭 256 位元組裡（eng_slot_reset 歸零）
    kops_spec *sp;          // 待重放的步數 J 與這次讀哪一組（kops.h）
    uint64_t *rng_d;        // kops_spec_accept 取樣用的 splitmix64 狀態
    sm_dbuf spb;            // 待重放緩衝區（第一次驗證時配置）：DeltaNet 遞迴、conv 各 E_NLIN 層 × 2 組，PLE conv 2 組
    float *gdn_pend, *conv_pend, *ple_pend;
    // 不推測的 decode 累積幾步才寫回 S（SALMON_GDN_LAZY = k > 1；kops_gdn_step_lz）：lz 是裝置上的累積計數（small 的開頭 256 位元組裡），
    // 用 gdn_pend 的第 0 組。lzp：裝置上可能有還沒寫回的步數（裝置的 J 才是準的）。不會與 spJ 同時有：驗證前先寫回 lz，累積前先寫回 spJ
    kops_spec *lz;
    bool lzp;
    int spJ;                // host：裝置上待重放的步數（0 = 沒有；eng_verify_accept 設、eng_spec_commit / 下一次驗證清掉）
    // vision（圖片輸入；engine.h 的 sm_img）：目前這條 token 序列（hist，列號 = 位置）的圖片表。nimg = 0：純文字，一律走官方 kernel 與 graph。
    // host 的 hist 存虛擬 id（快取的 key），裝置的 hist_d 存 PLE 用的 token（img[i].ple）。vt_h / vt_d：kops_vimg 的位置表（[0].r0 = nimg），
    // vt_d 在 small 裡（slot 配置時就有，graph 裡的指標不變）
    int nimg;
    sm_img *img;            // [SM_IMG_MAX]（第一次用時配置）
    kops_vimg *vt_h, *vt_d; // [1 + SM_IMG_MAX]
} eng_slot;
// vision：slot 的列 [p0, p0 + n) 裡的圖片段（依列號遞增）。a：相對 p0 的列、m：列數、src：第一列的 embedding（NULL = 呼叫端沒給）、ple：PLE 用的 token
typedef struct {
    int a, m;
    const float *src;
    int32_t ple;
} eng_vseg;
int eng_vsegs(const eng_slot *S, int p0, int n, eng_vseg *seg, int cap); // 回傳段數（≤ cap）

// forward 的一段：slot s 的 n 個 token（tokens 在 in_tok[r0 …]）
typedef struct {
    eng_slot *s;
    int n, r0;
} eng_seq;

enum {
    EF_LOGITS = 1,  // 把各列 logits 複製回 host（lg_h）
    EF_TRACE = 2,   // 逐層 trace（只有 T = 1）
    EF_LAST = 4,    // 只複製每段最後一列的 logits
    EF_PF = 8,      // prefill 的一段（eng_pf_fwd_ms；exact 的追蹤：段首在 64 的倍數時與一次 prefill 逐位元相同）
    EF_VERIFY = 16, // 推測解碼的驗證（eng_verify；可以多個 slot，各段是一個 slot 的 [目前 token, 猜測 …]）
    EF_SAMPLE = 32, // 前 E->nsamp 段（各 1 個 token，第 i 段 = 第 i 列）在裝置上取樣（kops_sample，設定 sps_d 由呼叫端先上傳），token 寫到 tok_d
                    // （decode 迴圈接著餵）；送出的 forward 另把 token 複製到 stok_h、設定（rng 前進過）複製回 sps_h。
                    // 這幾列的 logits 不複製（EF_LOGITS 只管其餘的段），非有限值檢查在 kops_sample 裡
    EF_NOMTP = 64,  // 這次 forward 不寫 MTP 的 KV（E->mtp；單路推測解碼暫停時的驗證）
};

// （Qwen4 第 1 階段：推測解碼停用，E->tap 一律 NULL。）第 5、15、25、35、45 層（MoE 殘差更新之後）的完整 HC 殘差 h [nb][HC][D]（列距 ldh）交給 drafter：
// tap = 第幾份（0…4），寫到 drafter 的 tap 列 row0 …（簽名同 kdraft_tap，ctx 是 kdraft *）。回傳 0 = 成功。
// E->tap 不是 NULL 時：一個 slot 的 forward（驗證、decode，nq = 1）送全部 T 列（tap 列 0 … T − 1）；
// kpf prefill 只送位置 ≥ E->tap_from 的列（tap 列 0 起，暫存在 E->tap_h，最多 E->tap_hrows 列）
typedef int (*eng_tap_fn)(void *ctx, cudaStream_t s, int nb, const float *h, int ldh, int tap, int row0);
// MTP 的 KV 的寫入點（eng_mtp4.c 的 eng_mtp4_feed，ctx 是 eng_mtp4 *）：主模型每次 forward 之後（eng_fwd_async（EF_NOMTP 時不寫）、kpf 的 eng_pf_fwd / _ms；
// 要 logits 的段延後到 eng_pf_mtp_flush）。
// 段 i：slot s 從位置 pos 起 n 個 token tok[0 … n)（host），最後的殘差流在 h 的第 r0 列起
// （[T][HC][D]；out 不是 NULL 時 h + out·js(inj) 才是完整的殘差流：kpf 延後的殘差）。只送 kernel；回傳 false = 失敗（eng_err）
struct eng;
typedef struct {
    eng_slot *s;
    const int32_t *tok;
    int r0, n, pos;
    const float *ve; // vision：h 的第 r 列若是圖片位置，它的 embedding 在 ve + r·D（kpf prefill 的暫存；NULL = 這次沒有圖片列）。MTP 在那裡用它代替 token 的 embedding（llama.cpp 的 qwen4exp.cpp graph_mtp 對 embd 輸入的 ubatch 也是用 embd）
} eng_mseq;
typedef bool (*eng_mtp_fn)(void *ctx, struct eng *E, const eng_mseq *q, int nq, const float *h, const float *out, const float *inj);

typedef struct eng_trace { // EF_TRACE 的輸出（裝置端，T = 1）
    float resid_in[SM_LAYERS][E_HCD], resid_mid[SM_LAYERS][E_HCD], resid_out[SM_LAYERS][E_HCD];
    float mixer_out[SM_LAYERS][E_D], moe_out[SM_LAYERS][E_D];
    float router_logits[SM_LAYERS][E_E + 1];
    int32_t router_ids[SM_LAYERS][E_TOPK];
    float router_wts[SM_LAYERS][E_TOPK + 1];
    float ple_h_in[E_HCD], ple_h_out[E_HCD];
    float final_x[E_D];
} eng_trace;

typedef struct eng_graph eng_graph;
typedef struct eng_pf eng_pf; // prefill 的 kpf 工作區與權重描述（src/cuda/eng_pf.c）

// 各段（kbench 用遮罩只編碼一部分，量每段的時間）
enum {
    KB_EMBED = 1, KB_PLE = 2, KB_HC = 4, KB_DNP = 8, KB_DNC = 16, KB_DNO = 32, KB_ATP = 64, KB_ATC = 128, KB_ATO = 256,
    KB_RT = 512, KB_EXP = 1024, KB_SH = 2048, KB_LM = 4096, KB_MISC = 8192, KB_ALL = 16383,
};

typedef struct eng {
    sm_gpu *g;
    sm_model *m;
    sm_wload w;
    // GGUF 模型（m->src == SM_SRC_GGUF；OpenUncensored Q8_0）：encode 在 capture 時依這個分支（Q8_0 dense、BF16 HC kops_hcb、
    // 不旋轉的 producer、PLE 不旋轉查表、Q8 routed expert）；prefill 走 eng_pf.c 的 GGUF 分支（kpf 的 Q8_0 / BF16 kernel）。
    // decode 的單路、多 slot（*_ms）、驗證（含多 slot 的 *_vms）同一組 forward；MTP drafter 是 eng_mtp4.c 的 GGUF 分支
    bool gguf;
    int max_ctx;
    cudaStream_t s, s1, s2;  // s = 目前編碼的 stream（分支時暫時是 s2）
    cudaEvent_t evf, evj;
    bool s2_on, joinp;
    bool pdl;
    // 權重
    eng_lw L[SM_LAYERS];
    eng_hcw mixer;
    eng_wq lm;
    const void *embed;      // embed_tokens S8_K（kops_embed 的 KOPS_S8_K）
    eng_wq ple_key, ple_val; // PLE 的 key_proj [8192][2048]、value_proj [2048][2048]（S8_K）
    kops_w ple_nk, ple_nq, ple_nc, ple_cw;
    kops_ple_tab ple;
    void *ple_dev;          // PLE 表（cudaMalloc；不經 sm_dbuf_new，同以前 pinned 時不算進 SALMON_GPU_MAX_GB 的計數）
    void *sxdir;            // routed expert 的目錄（.strata S3 的複本，裝置；[SM_LAYERS][E_E] 筆 kq_sx_ent）
    // 工作區（裝置）
    sm_dbuf wsb;
    float *h, *x, *xr, *out, *inj[2];
    float *qkv, *z, *ab, *cv, *gab, *gy;
    float *qg, *kk, *vv, *iqk, *aq, *iq, *score, *part, *ay;
    float *rlg, *wts, *w10, *sgw, *H, *shg, *shu, *shh;
    float *mws; // kq_sxmoe_fwht_down 的部分結果 [E_BMAX][E_TOPK][E_D]
    int32_t *ids;
    uint32_t *sel;
    float *ple_e, *ple_k, *ple_v;
    float *hs; // trace 用的暫存
    float *logits;
    int32_t *tok_d, *bad_d;
    void *attws;
    void *attws_ms;         // 多序列 attention 的工作區（每個序列 kops_attn_ms_ws_stride(KV 容量上限)）
    kops_seq *sq_d;         // 多序列 decode 的表 [E_BMAX]（eng_fwd_async 每步從 sq_h 上傳）
    kops_seq sq_h[E_BMAX];
    int nsq;                // 這次 forward 走多序列 kernel 的序列數（0 = 沒有）
    // 驗證的多序列（並發 MTP 的驗證，≥ 2 個 slot）：sq_h / sq_d 放各 slot 的段，vq_h / vq_d 每列一項（逐列的 QSA 選取、attention、
    // token 歷史、PLE 查表；pos 指向 vpos_d 的那列）
    int nvs, vnmax;         // 段數（0 = 不走）、最大的 n
    kops_seq *vq_d;
    kops_seq vq_h[E_BMAX];
    void *gws[2];           // kq_gemm 的工作區（dense S8_K）：主 stream、第二條 stream 各一份（分支同時跑不會互相覆蓋）
    size_t gws_n;
    // 量化好的 activation（kq_qx，容量 E_BMAX 列）：dense S8_K 投影的輸入，由 producer 順便寫（kops_hcf → qxr、kops_gdn_step → qgy、
    // kops_attn → qay、kops_silu_mul_fwht → qshh；PLE 的 e 用 kq_qact → qple）
    void *qxr, *qgy, *qay, *qshh, *qple;
    kops_samp *sps_d;       // 取樣設定 [E_BMAX]（EF_SAMPLE 的第 i 列、decode 迴圈用第 0 個）
    void *sws;              // kops_sample 的工作區（E_BMAX 列）
    int nsamp;              // EF_SAMPLE：前幾段取樣（呼叫端每次 forward 前設）
    int smax;
    float *rtd;             // rope 的 cos / sin 表 [E_BMAX][2][32][2]（kops_rope_dec；SALMON_ROPE_TAB=1 才用）
    eng_trace *trace_d;
    // host（pinned）
    int32_t *in_tok;        // [E_BMAX]
    float *lg_h;            // [E_BMAX][V]
    int32_t *bad_h;         // [E_BMAX]
    kops_samp *sps_h;       // [E_BMAX]（EF_SAMPLE 的設定；forward 之後 rng 是前進過的）
    int32_t *stok_h;        // [E_BMAX]（EF_SAMPLE 抽出的 token）
    eng_ring *ring;         // decode 迴圈的輸出
    int ring_cap;
    // slot
    eng_slot *slots;
    int nslots;
    eng_kvpool *kvp;        // KV 的頁池（eng_kv.c）
    // graph 快取
    eng_graph *gc;
    int ngc;
    unsigned long long clock;
    struct { long long hit, cap, evict; double ms; } gst[2]; // 重用、擷取、因此換掉的次數與擷取 + instantiate 的 ms；[1] = 多個 slot 的驗證，[0] = 其他
    // 統計
    double last_ms;
    unsigned kb_mask;       // 平常 KB_ALL
    bool kq_split;          // 這次編碼的 dense kq 逐列算（除錯）
    size_t snap_bytes;      // 快照合計
    size_t snap_budget;
    eng_pf *pf;             // prefill（kpf）
    // 推測解碼的驗證
    eng_tap_fn tap;         // NULL = 不送 tap（推測解碼的生成期間由 eng_spec.c 設成 kdraft_tap）
    void *tap_ctx;
    int tap_from;           // kpf prefill：位置 ≥ tap_from 的列才送
    float *tap_h;           // kpf prefill 的 tap 暫存 [tap_hrows][E_HCD]
    int tap_hrows;
    eng_mtp_fn mtp;         // MTP 的 KV 的 hook（NULL = 沒有；eng_spec.c 載入 MTP 時設）
    void *mtp_ctx;
    void *spws;             // kops_spec_accept 的工作區
    int32_t *jn_d, *jn_h;   // 接受判定的結果 [j, 下一個 token]（裝置、pinned）
    int32_t *vpos_d;        // 驗證：第 r 列的位置（attention 逐列算）[E_BMAX]
    bool msv, vmsv;         // 這次 forward 的多序列表（sq_d）有 vision 的 slot（attn_prep 走 *_v；graph 的 key 另記）
} eng;

bool eng_open(eng *E, const char *model_dir, int max_ctx, int nslots, char *err, size_t errlen);
void eng_close(eng *E);
// slot 的 GPU 狀態：配置（第一次用到時）、釋放、清空（pos = 0、狀態歸零）
bool eng_slot_alloc(eng *E, eng_slot *s);
void eng_slot_free(eng *E, eng_slot *s);
bool eng_slot_reset(eng *E, eng_slot *s);
size_t eng_slot_bytes(const eng_slot *s);
// ---- 分頁 KV（src/cuda/eng_kv.c）
bool eng_kv_open(eng *E);
void eng_kv_close(eng *E);
bool eng_kv_slot_new(eng *E, eng_slot *s);   // 頁表（eng_slot_alloc）
void eng_kv_slot_del(eng *E, eng_slot *s);   // 放掉全部的頁與頁表
bool eng_kv_reserve(eng *E, eng_slot *s, int need);           // 要寫位置 [pos, need)：頁配好、只屬於 s（共用的先複製）
bool eng_kv_own(eng *E, eng_slot *s, int from, int to);       // 同上，範圍 [from, to)
bool eng_kv_share(eng *E, eng_slot *d, const eng_slot *src, int upto); // d 的 [0, upto) 與 src 共用（整頁 refcount + 1，不滿的一頁複製）
void eng_kv_drop(eng *E, eng_slot *s, int keep);             // 放掉位置 ≥ keep 的頁
void eng_kv_gc(eng *E);                                       // 空的 chunk 放回
size_t eng_kv_bytes(const eng_slot *s);                       // s 佔的 KV（共用的頁由幾個 slot 平分；背景寫檔留住的不算一份）
size_t eng_kv_page_bytes(const eng *E);
void *eng_kv_page(const eng *E, const eng_slot *s, int i);    // 第 i 頁的裝置位址
// 背景寫 SSD 時留住 s 的前 np 頁（refcount + 1：s 放掉或改寫都動不到這一份）：頁號與位址寫到 pgi、addr；寫完用 eng_kv_unhold 還
void eng_kv_hold(eng *E, const eng_slot *s, int np, int32_t *pgi, uint64_t *addr);
void eng_kv_unhold(eng *E, const int32_t *pgi, int np);       // 之後要 eng_kv_gc
size_t eng_kv_held(const eng *E); // 只剩寫入在用的頁（slot 也在用的算 slot 的：eng_kv_bytes）
// 快照：存（狀態 src、位置 pos；src = NULL 是目前狀態）、還原（到快照 i，pos = 快照的位置）
bool eng_snap_save(eng *E, eng_slot *s, const void *src, int pos);
bool eng_snap_store(eng *E, eng_slot *s, int i, const void *src, int pos);
bool eng_snap_restore(eng *E, eng_slot *s, int i);
void eng_snap_drop(eng *E, eng_slot *s, int i);
void eng_snap_spare_free(eng *E, eng_slot *s);
bool eng_state_copy(eng *E, eng_slot *dst, const eng_slot *src, const void *state, int upto); // dst = src 的 KV 前 upto 個 token + 遞迴狀態 state（位置 upto 的快照）

// 一次 forward：q[0..nq) 共 T 個 token（in_tok 已寫好）。fl：EF_*。同步執行完才回傳（lg_h / bad_h 可讀）
bool eng_fwd(eng *E, const eng_seq *q, int nq, unsigned fl);
// 非同步版：送出就回傳（之後 eng_sync）
bool eng_fwd_async(eng *E, const eng_seq *q, int nq, unsigned fl);
bool eng_sync(eng *E);
void eng_graph_prof(const eng *E); // graph 快取的累計印到 stderr（SALMON_PAR_PROF：並發 MTP 每 50 輪與關閉時）
// decode 迴圈：slot s，第一個 token 在 tok_d[0]（已在 hist），每步依 *sp 取樣（kops_sample；rng 在 sps_d[0] 前進），一直生成到停止條件（ring）。
// 送出就回傳
bool eng_loop_launch(eng *E, eng_slot *s, const kops_samp *sp);
// ---- 推測解碼的驗證（同 v1.8.0 vb_encode + sm_engine_spec_accept）
// 驗證：slot S 從目前位置起餵 nb 個 token（tok[0] = 目前的 token、tok[1 …] = 猜測），一個 forward。
// 遞迴狀態（DeltaNet、conv、PLE conv）不寫回，改寫進待重放緩衝區；位置不動（KV 與 hist 寫到 pos … pos + nb − 1，之後會被蓋過）。
// 第 t 列 logits（E->logits；EF_LOGITS 時也複製到 lg_h）與逐 token decode 餵完 tok[0 … t] 之後的 logits 逐位元相同（refcmp verify：
// 800 / 3000 個 token、nb = 2 … 5）：attention 逐列算（eng_core.c 的 encode），其他 op 每列的結果與列數無關。
// 上一輪還沒重放的步數在這次開頭重放並寫回。E->tap 不是 NULL 時另送 tap
bool eng_verify(eng *E, eng_slot *S, const int32_t *tok, int nb, unsigned fl);
// 接受判定（裝置上，kops_spec_accept；draft = 驗證的 tok[1 …]；g.temperature ≤ 0 = greedy），緊接在 eng_verify 之後。
// 結果：*j = 接受幾個猜測、*next = 下一個 token；S->pos += j + 1，待重放 j + 1 步（下一次驗證開頭重放，或 eng_spec_commit）
bool eng_verify_accept(eng *E, eng_slot *S, int nb, kops_gen g, int *j, int32_t *next);
// 把待重放的步數（推測解碼的 spJ、decode 累積的 lz）寫回狀態（狀態與逐 token 跑那幾步逐位元相同）。eng_fwd / decode 迴圈會自己先做；
// 直接讀寫狀態的（eng_pf_fwd_ms、快照、SSD）要先呼叫
bool eng_spec_commit(eng *E, eng_slot *S);
// 待重放的步數作廢（狀態要整個換掉：快照還原、複製別的 slot、SSD 讀回）
bool eng_spec_drop(eng *E, eng_slot *S);
// vision：換掉 slot 的圖片表（n = 0：純文字），算 rope 起點、上傳 vt_d。表已檢查過（engine_cuda.c 的 img_check）
bool eng_img_set(eng *E, eng_slot *S, const sm_img *im, int n);
// host 的 hist 前 n + 2 項（位置 0 … n − 1 + 前面 2 個 EOS）上傳到 hist_d：圖片位置換成 ple（純文字時就是原本的一次複製）。同步執行完才回傳
bool eng_hist_upload(eng *E, eng_slot *S, int n);

// ---- prefill（src/cuda/eng_pf.c）：一段（≤ eng_pf_tmax 個 token）走 kpf 的 tensor-core kernel（eng_pf_fwd_ms），寫的狀態與 decode 相同。
// 同步執行完才回傳；host 的 pos / hist / vlen / exact 同 eng_fwd（EF_PF 時，段首在 64 的倍數才維持 exact：GDN 的 chunk 從段首算）
size_t eng_pf_need(eng *E); // eng_open 的記憶體預算
// 要 logits 的段（prompt 的最後一段）的 MTP KV（E->mtp）延後寫：第一個 token 的取樣排在它前面、不等它。下一次用到 MTP 的狀態
// 或 kpf 的工作區之前寫：eng_pf_fwd_ms / eng_fwd_async 的開頭、不經 forward 就讀寫 MTP 狀態的地方（單路第一輪的猜測、restore 的 reset）
bool eng_pf_mtp_flush(eng *E);
bool eng_pf_open(eng *E);
void eng_pf_close(eng *E);
int eng_pf_tmax(const eng *E);          // 一段最多幾個 token
enum { E_PF_MID = 4, E_PF_MIDS = 12 }; // 單一序列一段最多 E_PF_MID 個段中檢查點；多序列一段合計最多 E_PF_MIDS 個（eng_pf_mid 0 … E_PF_MIDS − 1）
// 多序列：一段 nq 個序列（不同的 slot，各自從目前的位置接著 n 個 token），Σn ≤ eng_pf_tmax、nq ≤ E_BMAX，一次 kpf forward。
// 逐列的部分一起算，每個 slot 的狀態相關部分各自算：每個序列的結果與它單獨一段（nq = 1）逐位元相同。
// lg：序列 i 最後一個 token 的 logits 在 E->logits 第 i 列（EF_LOGITS 時也複製到 lg_h 第 i 列）；bad_h[i] = 序列 i 的 logits / 狀態 / 殘差流有非有限值。
// 段中檢查點：序列 i 的前 mid[k] 個 token（64 的倍數，64…n − 1）之後的遞迴狀態寫到 eng_pf_mid(E, m)（m 依序列、再依 k 往上數，
// 合計 ≤ E_PF_MIDS；排列同 slot 的 st，下一次 eng_pf_fwd_ms 之前有效），不切段（DeltaNet 由 kpf_gdn 順便寫、
// PLE 的 conv 在那一組之後複製），與這個序列在那裡結束時逐位元相同。
typedef struct {
    eng_slot *s;
    const int32_t *tok;
    int n;
    bool lg;
    int nmid, mid[E_PF_MID];
} eng_pfseq;
bool eng_pf_fwd_ms(eng *E, const eng_pfseq *q, int nq, unsigned fl);
// prefill 結尾：n（≤ E_BMAX）列的 mixer HC（h[k] 就地加上 out[k]·js(ii[k])）與 lm_head，logits 寫到 E->logits 第 0…n − 1 列。
// 算法同 decode（eng_core.c）
bool eng_mixer_lm(eng *E, int n, float *const *h, const float *const *out, const float *const *ii);
const void *eng_pf_mid(const eng *E, int k);
int eng_kbench(eng *E, int reps); // 0 = 成功、−1 = 失敗
bool eng_capture(eng *E, const eng_seq *q, int nq, unsigned fl, cudaGraphExec_t *ex); // kbench 用：capture + instantiate（不進快取）
eng *sm_engine_eng(sm_engine *e); // engine_cuda.c：sm_engine 底下的 eng（refcmp 用）
