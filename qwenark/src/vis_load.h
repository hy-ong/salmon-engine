// qwenark: vision encoder（Qwen4MoeVisionModel，HF model_type qwen4_moe_vision）的權重：開檔、白名單驗證、裝置映像的擺放與載入。
//
// 兩種來源，讀出**逐位元相同**的裝置映像（不轉檔、不重新量化）：
//   Ultra 目錄：*Vision.strata（Strata 的 vision shard：16 KiB 版面、只有 S0 manifest 與 S3；manifest.tensors[] = {name, dtype, shape,
//     offset（相對 S3）, nbytes}；333 個 BF16、HF 原名 model.visual.*）。strata.c 的 qw_strata_open 要求 S1，所以這裡自己解析。
//   GGUF 目錄：mmproj（general.architecture = clip、clip.projector_type = qwen3vl_merger；334 個 tensor）：矩陣 BF16 原樣；
//     norm / bias / 位置表 / patch embed 是 F32 → 逐值檢查「有限、低 16 位元是 0」（= BF16 精確值）之後窄化成 BF16；
//     patch embed 拆成 v.patch_embd.weight（時間幀 0）與 .weight.1（幀 1），各 [1152][3][16][16] → 交錯成 HF 的 [1152][3][2][16][16]。
//
// 裝置映像（canonical）：333 個 tensor 依 HF 名稱的字典序排列、每個起點 256 B 對齊、空隙填 0；全部 BF16，形狀與 HF 相同
// （Linear 的 weight 是 [out][in]）。版面由這裡的程式碼定義，不讀檔案的 offset（官方 Vision.strata 的 S3 剛好是同一個版面：
// 同樣的順序與對齊，只有 27 個 fc1.bias 後面有 96 B 的空隙）。
#pragma once
#include "gpu.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    QV_DEPTH = 27, QV_D = 1152, QV_HEADS = 16, QV_HD = 72, QV_FF = 4304,
    QV_PATCH = 16, QV_TP = 2, QV_MERGE = 2, QV_IN_CH = 3,
    QV_PK = QV_IN_CH * QV_TP * QV_PATCH * QV_PATCH,    // 1536：Conv3d 的一個輸出看的值數（c, t, kh, kw）
    QV_PK1 = QV_IN_CH * QV_PATCH * QV_PATCH,           // 768：一個時間幀
    QV_POS_SIDE = 48, QV_POS_N = QV_POS_SIDE * QV_POS_SIDE, // 2304
    QV_MD = QV_D * QV_MERGE * QV_MERGE,                // 4608：merger 的輸入（2×2 個 patch 拼接）
    QV_OUT = 2048,                                     // merger 輸出 = 主幹 hidden
    QV_NT_ULTRA = 333, QV_NT_GGUF = 334,
    QV_ALIGN = 256,                                    // 裝置映像裡每個 tensor 的起點對齊
};

// 裝置映像裡的一個 tensor：位元組位置（相對映像起點）與大小。BF16
typedef struct {
    uint64_t off, bytes;
} qv_t;

typedef struct {
    qv_t n1w, n1b;     // norm1 LayerNorm [1152]
    qv_t qkv_w, qkv_b; // attn.qkv [3456][1152]、[3456]（列 = [q 1152 | k 1152 | v 1152]，各 16 head × 72）
    qv_t proj_w, proj_b; // attn.proj [1152][1152]、[1152]
    qv_t n2w, n2b;     // norm2
    qv_t fc1_w, fc1_b; // mlp.linear_fc1 [4304][1152]、[4304]
    qv_t fc2_w, fc2_b; // mlp.linear_fc2 [1152][4304]、[1152]
} qv_block;

enum { QV_SRC_STRATA = 1, QV_SRC_GGUF = 2 };
enum { QV_P_COPY = 0, QV_P_NARROW = 1, QV_P_PATCH = 2 };

// 一段搬移：檔案 [off, off + n) → 映像 [dev, …)。COPY：BF16 原樣（n 位元組）；NARROW：F32 → BF16（n = F32 位元組，寫 n / 2）；
// PATCH：幀 t 的 F32 [1152][768] → 映像的 [1152][3][2][256] 的 t 那一半（n = 1152·768·4；t = aux）
typedef struct {
    uint8_t kind, aux;
    uint64_t off, n, dev;
} qv_piece;

typedef struct qw_vis {
    int src;               // QV_SRC_*
    char *path;            // 來源檔
    uint64_t bytes;        // 裝置映像的位元組
    qv_t patch_w, patch_b; // patch_embed.proj [1152][3][2][16][16]、[1152]
    qv_t pos;              // pos_embed [2304][1152]
    qv_block blk[QV_DEPTH];
    qv_t mnw, mnb;         // merger.norm [1152]
    qv_t mfc1_w, mfc1_b;   // merger.linear_fc1 [4608][4608]、[4608]
    qv_t mfc2_w, mfc2_b;   // merger.linear_fc2 [2048][4608]、[2048]
    qv_piece *p;           // 擺放計畫（依檔案位置排序）
    int np;
    uint64_t file_bytes;   // 要從檔案讀的位元組（計畫合計）
    int ntensors;          // 來源檔的 tensor 數（白名單：全部用到）
} qw_vis;

// Ultra：開 *Vision.strata（檔頭、section、manifest 的 vision_config 與 333 個 tensor 的白名單）。不讀 tensor 內容
qw_vis *qw_vis_open_strata(const char *path, char *err, size_t errlen);
// GGUF：mmproj（已由 model_gguf.c 用 qw_gguf_open 開好；這裡核對 metadata 與 334 個 tensor 的白名單）
struct qw_gguf;
qw_vis *qw_vis_open_gguf(const struct qw_gguf *g, char *err, size_t errlen);
void qw_vis_close(qw_vis *v);

// 載入統計
typedef struct {
    double secs, alloc_secs; // 牆鐘合計、其中 cudaMalloc
    double read_secs, conv_secs; // 各執行緒合計：讀檔、（有限值檢查 + 窄化 / 交錯）
    size_t disk_bytes;       // 從磁碟讀的位元組（含 O_DIRECT 對齊多讀的部分）
    int threads, nspans;
    bool direct;
} qv_load_stat;

// 把映像讀進 GPU：一塊 qw_dbuf（大小 v->bytes）。O_DIRECT 讀（QW_LOAD_THREADS 個執行緒，預設 4；每段至多 QW_LOAD_CHUNK_MB，預設 8）進 pinned buffer，
// 每個值檢查有限（BF16 / F32），F32 檢查低 16 位元是 0 後窄化，再 H2D。任何一個值不合格就失敗（不配置剩下的、釋放已配置的）
bool qw_vis_load(qw_gpu *g, const qw_vis *v, qw_dbuf *out, qv_load_stat *st, char *err, size_t errlen);
// 照計畫在 CPU 組出整個映像（一般 pread，同樣的檢查與窄化）；給工具與測試比對裝置內容。dst 要有 v->bytes
bool qw_vis_build_host(const qw_vis *v, void *dst, char *err, size_t errlen);
// tensor 名稱（HF 原名，例如 "model.visual.blocks.3.attn.qkv.weight"）→ 映像裡的位置；不認得回傳 false
bool qw_vis_find(const qw_vis *v, const char *hf_name, qv_t *out);
