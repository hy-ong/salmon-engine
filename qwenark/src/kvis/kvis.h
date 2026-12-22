// qwenark kvis：vision encoder（Qwen4MoeVisionModel：patch embed → 27 層 ViT block → merger）的 CUDA 實作。
//
// 數值定義（每個 kernel 都照這個，結果只跟這張圖有關：跟同一個 stream 上的其他工作、跟其他圖、跟呼叫次數無關，同一張圖重複編碼逐位元相同）：
//   - 權重：載入的 BF16 原值（vis_load.h 的裝置映像），不轉換。
//   - activation：殘差流 x 是 FP32；GEMM 的輸入是「hi / lo 兩個 BF16 平面」（a ≈ hi + lo，殘差 ≤ 2⁻¹⁸|a|，見 common.cuh），
//     由產生它的 kernel 直接寫成兩個平面（LayerNorm、attention 輸出、fc1 的 GELU 收尾），GEMM 不再轉換。
//   - GEMM：y = Σ_k (hi_k·w_k) + Σ_k (lo_k·w_k)：BF16 tensor core（mma.m16n8k16，FP32 累加），K 由小到大每 16 個一組依序累加；
//     從 k = 0 起每 64 個 K 一段：段內的 hi、lo 乘積 mma 進歸零的暫存，段尾用 FADD（IEEE 就近）加進 FP32 累加器
//     （mma 的 FP32 累加會截斷 running sum，直接累加時 K = 4304 的誤差是 FP32 的 28×）；最後依 HF 的順序加 bias（再加殘差 / 位置表 / 套 GELU）。
//     每個輸出只看自己那列 activation 與那列權重，跟 tile 大小與列數無關（沒有 split-K）。
//   - attention（非因果、16 head × 72）：S = q·kᵀ = qh·kh + qh·kl + ql·kh（三次 mma），softmax 用線上（flash）的寫法，
//     P 拆 hi / lo，P·V 同樣三次 mma；key 依序每 64 個一塊，每塊的 P·V 先進歸零的暫存 t，再 o = fma(o, α, t)。
//   - LayerNorm（eps 1e-6）：FP32，一列兩段（先平均、再平方差的平均），結果寫成 hi / lo。
//   - RoPE：角度 = 位置·inv_freq（FP32，inv_freq = 1 / 10000^(2i/36)），cos / sin 用 sincosf（完整精度），q·cos + rotate_half(q)·sin。
//   - GELU：block 的 fc1 用 tanh 版（gelu_pytorch_tanh），merger 用 erf 版（nn.GELU()），都是完整精度的 tanhf / erff。
//
// 呼叫約定：所有指標都是裝置記憶體；函式只送 kernel（不同步、不配置記憶體），暫存由呼叫端給（kvis_ws_bytes）。回傳 0 = 成功、
// 負值 = 參數錯誤、正值 = cudaError_t。同一份 ws 不能同時給兩個 stream 用。
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CUstream_st *kvis_stream; // = cudaStream_t

enum {
    KVIS_D = 1152, KVIS_HEADS = 16, KVIS_HD = 72, KVIS_FF = 4304, KVIS_DEPTH = 27,
    KVIS_PK1 = 768,  // 一個 patch 的輸入值數（3 × 16 × 16，一個時間幀）
    KVIS_MD = 4608, KVIS_OUT = 2048,
    KVIS_GRID_MAX = 1024, // gh、gw 的上限（patch 數；HF 預設每張圖 ≤ 16384 token = 65536 patch）
    KVIS_NP_MAX = 65536,
};
enum { KVIS_EARG = -1 };

// 權重的裝置指標（BF16，形狀同 HF）：vis_load.h 的映像起點 + qv_t.off（kvis_w_from_vis）
typedef struct {
    const uint16_t *n1w, *n1b, *qkv_w, *qkv_b, *proj_w, *proj_b, *n2w, *n2b, *fc1_w, *fc1_b, *fc2_w, *fc2_b;
} kvis_blk;
typedef struct {
    const uint16_t *patch_w, *patch_b, *pos; // [1152][3][2][16][16]、[1152]、[2304][1152]
    kvis_blk blk[KVIS_DEPTH];
    const uint16_t *mnw, *mnb, *mfc1_w, *mfc1_b, *mfc2_w, *mfc2_b;
} kvis_w;

// 一張圖：gh × gw 個 patch（都是偶數、2 … KVIS_GRID_MAX，gh·gw ≤ KVIS_NP_MAX）。
// pix：FP32 [gh·gw][768]，patch 依 HF 的 merge 區塊順序（區塊列、區塊行、區塊內 2×2 依列），每個 patch 內 (c, kh, kw)
//      = HF pixel_values 的一個時間幀（HF 的兩個時間幀相同，encoder 內兩半權重各乘一次，等於 Conv3d）。
// out：FP32 [gh·gw / 4][2048]（merger 的輸出 = 主幹 hidden 的 embedding，FP32 與主幹的 embedding 列相同）。
size_t kvis_ws_bytes(int gh, int gw);
int kvis_encode(kvis_stream s, const kvis_w *w, const float *pix, int gh, int gw, float *out, void *ws);
// 同上，輸入是 resize 之後的 uint8 RGB（HWC [gh·16][gw·16][3]，= VA 的 vis_image.rgb，裝置記憶體）：
// 每個值 = (u8 − 127.5f) / 127.5f 在 kernel 裡算（FP32 除法，與 pixel_values 逐位元相同），傳輸量是 HF pixel_values（FP32、兩幀）的 1/8
int kvis_encode_rgb(kvis_stream s, const kvis_w *w, const uint8_t *rgb, int gh, int gw, float *out, void *ws);
// 測試用：只跑 patch embed 與前 nblk 個 block（0 … 27），x_out（FP32 [gh·gw][1152]，可 NULL）= 那時的殘差流；nblk = 27 且 out 不是 NULL 時再跑 merger。
// flags：KVIS_F_* 的負對照（測試用；0 = 正常）
enum {
    KVIS_F_NOROPE = 1,     // 不套 RoPE
    KVIS_F_NOPOS = 2,      // 位置表不插值（直接取 48×48 表的前 gh·gw 列的 raster 對應：row·48 + col，超出取 0）
    KVIS_F_MTANH = 4,      // merger 用 tanh 版 GELU
    KVIS_F_HALFPATCH = 8,  // patch embed 只用時間幀 0 的那一半權重
    KVIS_F_SWAPHW = 16,    // RoPE 與位置表的 h / w 對調
};
int kvis_encode_ex(kvis_stream s, const kvis_w *w, const float *pix, int gh, int gw, int nblk, float *x_out, float *out, void *ws, unsigned flags);

// 分段送出（引擎的排程用：一次只送一小段，別的 stream 上的 decode 不會被一整張大圖卡住）。同一條 encoder（kvis_encode_rgb）切成一連串的
// op：一個 kernel 的一段列（GEMM、LayerNorm、RoPE 依 patch 列；attention 依 query 塊，key 仍是全部；merger 依 token 列）。
// 每列的計算與切法無關（kvis.h 開頭的數值定義：沒有跨列的累加），所以結果與 kvis_encode_rgb 逐位元相同。
// kvis_job_run 送出接下來的 op，直到估計的 GPU 時間 ≥ budget_ms（至少一個 op；budget_ms ≤ 0 = 全部）；只送 kernel，不同步。
// 估計用 GB10 上量到的速度（GEMM 70 TFLOPS、attention 81 TFLOPS，以 hi / lo 的 mma 數計），只拿來決定切多大，不影響結果
typedef struct {
    const kvis_w *w;
    const uint8_t *rgb;
    int gh, gw;
    float *out;
    void *ws;
    int stage, row;          // 進度：第幾個 op、op 內做到第幾列
    double est_done, est_all; // 估計的 ms：已送出、整條
} kvis_job;
int kvis_job_init(kvis_job *j, const kvis_w *w, const uint8_t *rgb, int gh, int gw, float *out, void *ws); // 0 / KVIS_EARG
int kvis_job_run(kvis_stream s, kvis_job *j, double budget_ms, int *more); // 0 = 成功（*more：1 = 還有、0 = 全部送完）、< 0 = 參數錯、> 0 = cudaError_t

#ifdef __cplusplus
}
#endif
