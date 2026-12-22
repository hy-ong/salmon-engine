// kdraft 內部：常數、權重與 buffer 的結構（kdraft.cu、kd_load.cu 共用）
#pragma once
#include "kdraft.h"
#include "../kops/kops.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace kd {
// incoai/Qwen3.8-Flash-Next-DFlash2 的設定（載入時核對打包檔的 cfg）
constexpr int H = KDRAFT_H, HC = KDRAFT_HC, NTAPS = KDRAFT_NTAPS, TAPW = KDRAFT_TAPW;
constexpr int NH = 32, NKV = 8, HD = 128, AG = NH / NKV, QD = NH * HD, KVD = NKV * HD;
constexpr int GS = 16, G = H / GS, INTER = 7680, L_ = 5, RANK = 256;
constexpr int RING = KDRAFT_RING, WIN = KDRAFT_WIN, BS = KDRAFT_BLOCK, ND = KDRAFT_ND, TOPK = KDRAFT_TOPK;
constexpr int ACH = 32, APS = HD + 4;           // attention：每段 key 數、part 每個 query 的 float 數（m、l、空 2 個、o[HD]，16 位元組對齊）
constexpr int TKC = 256, TK1_PL = 16, TK2_PL = 8; // top-K：第一階段段數、每個 lane 的上限
static_assert(AG * BS == 32, "attention：4 個 q head × 8 列 = 32 個 query");
} // namespace kd

// Q4_0 矩陣（tile 版面）
struct kd_q4 {
    const uint4 *w; // [N/16][K/64][32] uint4
    const uint2 *d; // [N/16][K/64][8] uint2（4 個 FP16）
    int N, K;
};
struct kd_layer {
    kd_q4 q, k, v, o, gate, up, down, akp, mkp;
    const float *in_norm, *post_norm, *q_norm, *k_norm, *abase, *mbase; // base：[2 部分][2 tap][H]
};
struct kd_bufs {
    __half *tap;                                        // [tap_rows][TAPW]
    float *x, *xn, *c, *dyn, *of, *m, *ch;              // [8][H]（dyn [8][4G]）
    __half *xh, *q, *k, *v, *qr, *kb, *vb, *o, *gu;
    float *logits, *hp, *cv, *tv, *part;
    int *ci, *ti;
};
struct kdraft_slot {
    kdraft *kd;
    __half *K, *V; // [L][RING][NKV][HD]
    kdraft_state *st;
};
struct kdraft {
    kd_layer layer[kd::L_];
    kd_q4 fc, hp;
    const float *hidden_norm, *norm;
    const uint8_t *pred_cb, *succ_cb; // Q4_0 列（cb_q4）或 BF16
    bool cb_q4;
    const uint8_t *head; // Q6_K tile 版面 [npad/16][K/256][3360]
    const int32_t *vocab;
    int nv, npad, mask, tap_rows, embed_fmt;
    const void *embed;
    float eps, theta, conf;
    kd_bufs b;
    kdraft_slot *slot0, *cur;
    size_t wbytes;
    void *allocs[256];
    int nalloc;
};
