// qwenark: imported from qwental v1.8.0 (src/model.h, tag v1.8.0 = 7ca8eec). Changes for qwenark are marked "qwenark:".
// qwenark: Qwen4-35B-A3B（Strata 官方的 Ultra .strata）的模型結構與權重對照。
//
// 模型目錄（sm_model_open 的 dir）放這些檔（通常是 symlink）：
//   *Ultra.strata      必要：主模型（trunk + routed expert）
//   *MTP.strata        可選：MTP drafter（一層 QSA decoder）
//   *PLE-Q8_0.gguf     必要：PLE 的 n-gram 表（arch strata-ple）
//   *Vision.strata     可選（qwenark）：vision encoder 的權重（vis_load.h；開檔時只驗證檔頭與白名單，裝置載入由後端另外做）
//   tokenizer/         tokenizer.json 等（model.c 不讀）
// 檔名用後綴比對（例如 Qwen4-35B-A3B-Ultra.strata 或 Ultra.strata 都可以），同一個後綴只能有一個檔。
//
// 權重不複製：S_K / BF16 矩陣與大部分小 tensor 直接指向 .strata 的 S1 區域；routed expert 在 S4 區域，由目錄（sm_expert）定位。
// m->st 的每個 st_file 是一個區域（wload.c 一個區域一塊 cudaMalloc，裝置位址 = 那塊起點 + st_tensor.offset，見 sm_wload_dev）：
//   Ultra S1、Ultra S4、（MTP S1、MTP S4）、以及一塊記憶體區域（載入時前處理過的小 tensor，src_path = NULL）。
//
// 矩陣（sm_mat）：row-major [out][in]，位元組在 t->data + off（裝置上 sm_wload_dev(t) + off）。
//   fmt = SQ_S8_K：Strata superblock（256 權重 262 B），每列 in / 256 個 SB；存的是 W·H（FWHT-128 旋轉）：y = W · FWHT128(x)。
//   fmt = SQ_BF16：沒有旋轉，吃原本的 x（router、shared_expert_gate、GDN in_proj_a / b、MTP 的所有矩陣）。
// 小向量（sm_t）一律 F32；norm 已轉成「直接乘」的形式（kops_rmsnorm / kops_gdn_step / kops_ple 都是 y = x̂ · w）：
//   零中心存法的 norm（hc_norm、q_norm / k_norm、indexer q / k_layernorm、PLE 三個 norm、MTP 所有 norm）載入時轉成 1 + w；
//   linear_attn.norm 原值；A_log 轉成 A_neg = −exp(A_log)。
//
// qwenark: 另一種模型目錄是 GGUF（model_gguf.c，src = SM_SRC_GGUF）：qwen4exp 架構的主檔 *.gguf（例如 OpenUncensored 的
// Qwen4-35B-A3B-Uncensored-Q8_0.gguf）+ 可選的 MTP sidecar（mtp-*.gguf）+ 可選的 mmproj（clip，vision encoder：vis_load.h）。數值原樣（Q8_0 / BF16 / F32，
// 不重新量化、不旋轉），載入時只做無損的擺放（V head 由 tiled 排回 grouped、beta / alpha 對調、expert 打包成 slab、F32 → BF16
// 逐值驗證後窄化）。所有擺放寫在 m->plan（sm_gplan），由 wload.c 的 sm_wload_plan 照著從檔案 O_DIRECT 讀進一塊 cudaMalloc。
// GGUF 模式的矩陣 fmt 是 SQ_Q8_0（吃原本的 x）或 SQ_BF16；裝置映像區域（plan->region）的 data 是 PROT_NONE 的保留位址：
// 只能拿來算裝置位址（sm_wload_dev），CPU 不能讀（要看內容用 sm_gplan_read）。
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "st.h"
#include "strata.h"

enum {
    SM_HIDDEN = 2048,
    SM_LAYERS = 40,
    SM_HC = 4,               // hyper-connection 的流數
    SM_HCD = SM_HC * SM_HIDDEN, // 8192
    SM_HC_LOWRANK = 256,
    SM_VOCAB = 248320,
    SM_EXPERTS = 256,
    SM_TOPK = 8,
    SM_MOE_INTER = 512,
    SM_SHARED_INTER = 512,
    // Gated DeltaNet（30 層，l % 4 != 3）
    SM_LIN_KH = 16, SM_LIN_VH = 32, SM_LIN_DK = 128, SM_LIN_DV = 128, SM_LIN_CONV = 4,
    SM_LIN_QKV = 2 * SM_LIN_KH * SM_LIN_DK + SM_LIN_VH * SM_LIN_DV, // 8192
    // QSA attention（10 層，l % 4 == 3）
    SM_ATT_QH = 16, SM_ATT_KVH = 2, SM_ATT_HD = 256, SM_ROPE_DIM = 64,
    SM_IDX_H = 4, SM_IDX_D = 128, SM_IDX_CR = 4, SM_IDX_BUDGET = 2048,
    // PLE（第 1 層，從 0 數；config 的 ple_layer_ids = [2] 從 1 數）
    SM_PLE_LAYER = 1, SM_PLE_HEADS = 16, SM_PLE_DIM = 128, SM_PLE_CONV = 4,
};

// 一個矩陣（說明見檔頭）
typedef struct {
    const st_tensor *t; // 所在的 tensor（S1 區域）；NULL = 沒有
    uint64_t off;       // 相對 t->data 的位元組起點（index_qk_proj 切成 q / k 兩個視圖時 k 不是 0）
    int fmt;            // SQ_S8_K 或 SQ_BF16
    int out, in;
    size_t row_bytes;   // S8_K：in / 256 × 262；BF16：in × 2
} sm_mat;

// 一個不量化的小 tensor（F32）
typedef const st_tensor *sm_t;

typedef struct {
    sm_t norm;      // hc_norm [8192] F32，1 + w
    sm_mat down;    // input_mix_weight_down [256, 8192]
    sm_mat up;      // input_mix_weight_up [8192, 256]
    sm_mat inject;  // block_inject_weight [4, 8192]（mixer 沒有：t = NULL）
} sm_hyper;

typedef struct {
    sm_mat qkv;     // in_proj_qkv [8192, 2048] S8_K：列 [q 2048 | k 2048 | v 4096]，HF 的 head 順序（V head j 對應 K head j >> 1）
    sm_mat z;       // in_proj_z [4096, 2048] S8_K
    sm_mat a, b;    // in_proj_a / in_proj_b [32, 2048] BF16（無旋轉）
    sm_mat out;     // out_proj [2048, 4096] S8_K
    sm_t conv1d;    // [8192][4] F32（原值）
    sm_t A_neg;     // [32] F32 = −exp(A_log)
    sm_t dt_bias;   // [32] F32（原值）
    sm_t norm;      // [128] F32（原值，不是零中心）
} sm_deltanet;

typedef struct {
    sm_mat q;       // q_proj [8192, 2048]：head h 的列 [h·512, h·512 + 256) 是 query、[h·512 + 256, h·512 + 512) 是 gate
    sm_mat k, v;    // [512, 2048]（2 個 KV head × 256）
    sm_mat o;       // o_proj [2048, 4096]
    sm_mat idx_q;   // index_qk_proj 的列 0–511（4 head × 128）：[512, 2048]
    sm_mat idx_k;   // index_qk_proj 的列 512–639：[128, 2048]（同一個 tensor，off = 512 列）
    sm_t q_norm, k_norm;         // [256] F32，1 + w
    sm_t idx_q_norm, idx_k_norm; // [128] F32，1 + w
} sm_attn;

// routed expert 的 slab（S4 內）：[前綴 fp16 S_xd[512]（只有 Ultra）] → W_gu [1024 列（gate 0–511、up 512–1023）× 2048] → 自 dn_off 起 W_dn [2048 × 512]
// 計算：gu = W_gu · FWHT(x)；a = FWHT128(silu(g)·u / S_xd)；ye = W_dn · a（MTP 沒有 S_xd：當全 1）
typedef struct {
    uint64_t off;     // slab 在 S4 內的位元組位置（16 KiB 對齊）；裝置位址 = sm_wload_dev(moe.slab) + off
    uint32_t bytes;   // slab 位元組（補到 16 KiB）
    uint32_t dn_off;  // W_dn 在 slab 內的起點
    uint8_t gu, dn;   // 格式碼 SQ_*（Ultra：S4_K..S8_K；MTP：gu S2_E8P / S3_K、dn S3_K）
    uint16_t cluster, flags;
} sm_expert;

typedef struct {
    sm_mat router;      // mlp.gate [256, 2048] BF16
    sm_mat sh_gate, sh_up; // shared_expert gate / up [512, 2048]
    sm_mat sh_down;     // shared_expert down [2048, 512]
    sm_mat sh_gate_w;   // shared_expert_gate [1, 2048] BF16
    sm_expert ex[SM_EXPERTS];
    const st_tensor *slab; // 整個 S4（這個 .strata 的），ex[].off 相對它
    uint32_t sxd;       // slab 開頭 S_xd 的位元組（Ultra 1024；MTP 0）= W_gu 在 slab 內的起點
} sm_moe;

typedef struct {
    sm_mat key, value;  // key_proj [8192, 2048]、value_proj [2048, 2048] S8_K（吃 FWHT(ple_emb)）
    sm_t norm_key, norm_query, norm_conv; // [8192] F32，1 + w
    sm_t conv1d;        // [8192][4] F32（原值）
} sm_ple;

typedef struct {
    bool full_attn; // true：QSA attention；false：Gated DeltaNet
    sm_hyper attn_hc, mlp_hc;
    sm_deltanet lin;
    sm_attn att;
    sm_moe moe;
    bool has_ple;
    sm_ple ple;
} sm_layer;

// PLE 的 n-gram 表（獨立 GGUF；不在 m->st 裡，不放進 GPU 區域：引擎自己 O_DIRECT 讀進另一塊裝置記憶體）
typedef struct {
    char *path;
    uint64_t off, len;  // 表在檔案中的位元組範圍（off 4096 對齊，可直接 O_DIRECT）
    int type;           // ggml type（8 = Q8_0）
    int dim;            // 每列的值數（128 = 一個 head）
    uint64_t rows;      // 列數（160003086）
    size_t row_bytes;   // 一列的位元組（Q8_0 dim 128：136）
    int64_t mult[3];    // 雜湊乘數（metadata qwen4exp.ple.layer_multipliers）
    int64_t head_off[16], head_vocab[16]; // head h 的列範圍 [head_off[h], head_off[h] + head_vocab[h])（head 0–7 bigram、8–15 trigram）
    const uint8_t *tab; // mmap（MADV_RANDOM），只給 CPU 抽查
    void *map_base;
    size_t map_len;
} sm_ple_tab;

// qwenark: 權重來源
enum { SM_SRC_ULTRA = 0, SM_SRC_GGUF = 1 };

// qwenark: GGUF 的擺放計畫：裝置映像（一塊 cudaMalloc，大小 dev_bytes）每一段從哪個檔案的哪裡來。
//   COPY：檔案 [off, off + n) → 裝置映像 [dev, dev + n)
//   C2D ：height 列，每列 width 位元組：檔案 off + r·spitch → 裝置映像 dev + r·dpitch（欄區塊的排列、eh_proj 切半）
//   CMP ：不載入，只比對：檔案 [off, off + n) 要與裝置映像 [dev, dev + n)（已由其他段載入）逐位元相同（MTP 與主檔重複的 tensor）
// 檢查旗標 fin：這段是 Q8_0（SM_FIN_Q8：每 34 B 開頭的 fp16 d）/ BF16 / F32 的資料，載入時檢查都是有限值
enum { SM_PL_COPY = 0, SM_PL_C2D = 1, SM_PL_CMP = 2 };
enum { SM_FIN_NONE = 0, SM_FIN_Q8 = 1, SM_FIN_BF16 = 2, SM_FIN_F32 = 3 };
typedef struct {
    uint8_t kind, file, fin; // file：0 = 主檔、1 = MTP
    uint32_t width, height, spitch, dpitch; // C2D
    uint64_t off, n, dev;    // n：COPY / CMP 的位元組（C2D = width × height）
} sm_gpiece;

typedef struct sm_gplan {
    char *path[2];       // 來源檔（主檔、MTP；沒有 MTP 時 NULL）
    uint64_t dev_bytes;  // 裝置映像大小
    sm_gpiece *p;
    int np, cap;
    const st_file *region; // 裝置映像在 m->st 裡的區域
    uint64_t read_bytes, cmp_bytes; // 要從檔案讀的位元組（COPY + C2D）、只比對的位元組（CMP）
} sm_gplan;

// 照計畫從檔案組出裝置映像 [dev, dev + n) 的內容（一般 pread；給抽查與工具用）。fds：兩個來源檔的 fd。全部有來源回傳 true
bool sm_gplan_read(const sm_gplan *pl, const int fds[2], uint64_t dev, void *dst, size_t n);

typedef struct {
    st_model *st;            // 區域（見檔頭）
    sm_strata *ultra, *mtp_file; // 開著的 .strata（mtp_file 可為 NULL）
    char *ultra_path, *mtp_path;
    sm_mat embed;            // embed_tokens [248320, 2048] S8_K（已旋轉：查表 dequant 後做 FWHT128 才是真值）
    sm_mat lm_head;          // [248320, 2048] S8_K（吃 FWHT(x)）
    sm_layer layers[SM_LAYERS];
    sm_hyper mixer;          // hyper_connection_mixer（沒有 inject）
    const st_tensor *e8p;    // sq.e8p_tables U8 [256, 8]（S2_E8P 的 codebook；MTP 的 expert 也用這份）
    int eos_id, bos_id;      // config 的 eos_token_id / bos_token_id（PLE 雜湊用 eos 切斷 n-gram）
    sm_ple_tab ple_tab;
    // MTP（multi-token prediction）：一層 QSA decoder + 輸入投影 + 自己的 mixer，共用 embed 與 lm_head；矩陣全是 BF16（無旋轉）
    bool has_mtp;
    sm_layer mtp;
    sm_mat mtp_fc_emb, mtp_fc_hidden;  // [2048, 2048] BF16
    sm_t mtp_norm_emb, mtp_norm_hidden; // [2048]、[8192] F32，1 + w（hidden 是 4 條流一起正規化）
    sm_hyper mtp_mixer;
    size_t total_bytes;  // 用到的 trunk tensor 合計位元組（不含 expert slab）
    int ntensors_used;
    // qwenark: GGUF 模式（src = SM_SRC_GGUF；Ultra 時這些都是 0 / NULL）
    int src;
    char *gguf_path, *gguf_mtp_path;
    struct sm_gguf *gg, *gg_mtp;
    sm_gplan *plan;
    const st_file *mem;      // 前處理過的小 tensor（記憶體區域）
    int ple_pad_rows;        // PLE 表比雜湊用到的列數多出來的補齊列（GGUF 498 列）
    // qwenark: vision encoder 的權重（Ultra 的 *Vision.strata 或 GGUF 的 mmproj；沒有時 NULL）。兩種來源的裝置映像逐位元相同（vis_load.h）
    struct sm_vis *vis;
} sm_model;

// 開啟模型目錄並把所有權重對應好；任何缺漏或形狀不符都會失敗並寫進 err。
// qwenark: 目錄裡有 qwen4exp 的 GGUF 主檔就走 GGUF 模式（sm_model_open_gguf）；同時有 *Ultra.strata 時報錯
sm_model *sm_model_open(const char *dir, char *err, size_t errlen);
// qwenark: 目錄裡有沒有 qwen4exp 的 GGUF 主檔（1 = 有、0 = 沒有）。打不開或不認得的 GGUF 在這裡不算（Ultra 目錄的行為不變）
int sm_model_gguf_probe(const char *dir);
// qwenark: GGUF 模式（model_gguf.c）：分類目錄裡的 *.gguf、白名單驗證 tensor 集合與 metadata、建出 sm_model 視圖與擺放計畫
sm_model *sm_model_open_gguf(const char *dir, char *err, size_t errlen);
void sm_model_close(sm_model *m);
