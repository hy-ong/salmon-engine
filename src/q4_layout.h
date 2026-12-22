// Qwen4-35B-A3B 的共用定義：模型常數、層型、expert slab 版面、PLE n-gram 表。
// 移植自 qwenark 的 src/model.h（常數與版面文件）；tensor 名稱與權重綁定見 model_qwen4.h / model_qwen4.c / gguf_qwen4.c。
//
// 模型形狀（Ultra .strata 與 OpenUncensored GGUF 相同）：
//   40 層；每層有 hyper-connection（4 條流 × 2048）＋ attention ＋ MoE（256 個 routed expert、top-8）。
//   l % 4 == 3 的 10 層是 QSA attention，其餘 30 層是 Gated DeltaNet。
//   第 1 層（從 0 數）有 PLE（n-gram embedding；config 的 ple_layer_ids = [2] 從 1 數）。
//   hidden 2048、vocab 248320、expert 中間維 512、shared expert 中間維 512。
//
// Expert slab 版面（16 KiB 對齊；Ultra 在 S4、GGUF 在裝置映像的 expert_slabs 段）：
//   [前綴 fp16 S_xd[512]（只有 Ultra；MTP 與 GGUF 沒有前綴，當全 1）] → W_gu [1024 列（gate 0–511、up 512–1023）× 2048]
//   → 自 dn_off 起 W_dn [2048 × 512]。
//   計算：gu = W_gu · FWHT(x)；a = FWHT128(silu(g)·u / S_xd)；ye = W_dn · a。
//   格式碼：Ultra 的 routed expert 是 S4_K..S8_K（gu / dn 與 S3 目錄同一套碼表）；
//   MTP 的 gu 是 S2_E8P 或 S3_K、dn 是 S3_K；GGUF 全部 Q8_0（slab 3,342,336 B = 204 × 16 KiB）。
//
// GGUF 相對 HF 的排回（細節見 gguf_qwen4.c 檔頭）：linear attention 的 V head 由 tiled 排回 grouped
//   tv(j) = (j & 1)·16 + (j >> 1)；attn_qkv_gate / ssm_beta_alpha / hc_*_down_inject 拆分；
//   MTP 的 nextn.eh_proj 按欄切半；indexer 拆成相鄰 [640] 一塊的兩視圖；norm 的 +1 已在 F32 加好；
//   router 逐值驗證後窄化成 BF16。
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

enum {
    Q4_HIDDEN = 2048,
    Q4_LAYERS = 40,
    Q4_HC = 4,                  // hyper-connection 的流數
    Q4_HCD = Q4_HC * Q4_HIDDEN, // 8192
    Q4_HC_LOWRANK = 256,
    Q4_VOCAB = 248320,
    Q4_EXPERTS = 256,
    Q4_TOPK = 8,
    Q4_MOE_INTER = 512,
    Q4_SHARED_INTER = 512,
    // Gated DeltaNet（30 層，l % 4 != 3）
    Q4_LIN_KH = 16, Q4_LIN_VH = 32, Q4_LIN_DK = 128, Q4_LIN_DV = 128, Q4_LIN_CONV = 4,
    Q4_LIN_QKV = 2 * Q4_LIN_KH * Q4_LIN_DK + Q4_LIN_VH * Q4_LIN_DV, // 8192
    // QSA attention（10 層，l % 4 == 3）
    Q4_ATT_QH = 16, Q4_ATT_KVH = 2, Q4_ATT_HD = 256, Q4_ROPE_DIM = 64,
    Q4_IDX_H = 4, Q4_IDX_D = 128, Q4_IDX_CR = 4, Q4_IDX_BUDGET = 2048,
    // PLE（第 1 層，從 0 數；config 的 ple_layer_ids = [2] 從 1 數）
    Q4_PLE_LAYER = 1, Q4_PLE_HEADS = 16, Q4_PLE_DIM = 128, Q4_PLE_CONV = 4,
};

// PLE 的 n-gram 表（Ultra：獨立 GGUF 的 strata-ple；GGUF 模式：主檔的 per_layer_token_embd。
// 不在 m->st、不包成 MTLBuffer：引擎自己讀進另一塊裝置記憶體；tab 是 mmap，只給 CPU 抽查）
typedef struct {
    char *path;
    uint64_t off, len;  // 表在檔案中的位元組範圍（獨立表的 off 4096 對齊，可直接 O_DIRECT）
    int type;           // ggml type（8 = Q8_0）
    int dim;            // 每列的值數（128 = 一個 head）
    uint64_t rows;      // 列數（獨立表 160003086；GGUF 主檔的表 160003584，比雜湊用到的多 498 列補齊）
    size_t row_bytes;   // 一列的位元組（Q8_0 dim 128：136）
    int64_t mult[3];    // 雜湊乘數（metadata *.ple.layer_multipliers）
    int64_t head_off[16], head_vocab[16]; // head h 的列範圍 [head_off[h], head_off[h] + head_vocab[h])（head 0–7 bigram、8–15 trigram）
    const uint8_t *tab; // mmap（MADV_RANDOM），只給 CPU 抽查
    void *map_base;
    size_t map_len;
} q4_ple_tab;