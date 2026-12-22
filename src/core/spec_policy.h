// qwenark: imported from qwental v1.8.0 (src/engine.c 的 spec_kmax、sw_policy、sw_cost_on、sw_*，tag v1.8.0 = 7ca8eec). Changes for qwenark are marked "qwenark:".
// DFlash2 視窗（一輪驗證幾個 token）的策略：SALMON_SPEC_POLICY=auto | cost | conf（預設 auto）
// conf：第一個信心 < SALMON_DF_CONF（0.8）的位置截斷（v1.7 以前）。
// cost：每輪選猜測數 nd 讓「期望產出 − λ × 這一輪的成本」最大（renewal reward：長期 token / 時間最大時，
//   一輪多驗證一個值得的條件是多出的期望 token ≥ λ × 多出的成本；只比這一輪自己的 token / 成本，在 λ 高的內容會驗證太長）：
//   E(nd) = 1 + Σ_{k=1..nd} Π_{i<k} q(prob[i])；q = 信心 → 猜中率（P(第 i 個中 | 前面都中)），先驗表是 SC117 在 zh / chat / code
//   五個 prompt（與 bench 的 prompt 分開）沿 greedy 軌跡量的，每個請求再用自己驗證過的位置更新（每格先驗 8 筆）；
//   成本 = 驗證數 w 的相對成本（w = 2 為 1），加每輪固定的 CPU 間隔，照抄省掉猜測 / 補猜時加減；
//   λ = 這個請求到目前的 token / 成本（先驗 3.0，權重 10 個單位 ≈ 6 輪）。
//   λ > SW_LMAX（2.2，SALMON_SW_LMAX）時照 conf：code / json / 改程式碼這類猜中率高的內容，
//   成本策略多半只是把長串截短又在別處加長，輪數與 GPU 時間都沒省；收益在 prose / 中文這類 λ 低、conf 常在第 2、3 個就截斷的內容。
//   上一輪是滿的 7 個全中、conf 這輪也給滿時照用滿的。
// auto：greedy 且驗證逐位元等於 decode 時用 cost，否則 conf（取樣時視窗改變會改變亂數的用法，輸出跟著變）。
// 離線評估：tools/spec_width_sim.py
// qwenark: 成本表（qwental 寫死的 SC117 Metal 實測）改由呼叫端注入（sm_sw_cost），engine 用 GB10 實測表（sm_sw_cost_gb10）；
//   qwental 讀 engine 狀態的部分（gguf_parts、SALMON_LM_TC、exact_on、e->df.block）改成參數。
#pragma once
#include <stdbool.h>
#include <stdint.h>

enum { SM_SPEC_VBMAX = 8 }; // 一輪最多驗證幾個 token（含確定的那個）；qwental 的 VBMAX

// 寬度成本表（相對單位，w = 2 一輪為 1）
typedef struct {
    double c[SM_SPEC_VBMAX + 1]; // c[w]：驗證 w 個 token 的一輪成本（w = 2…8；含猜下一塊）
    double ovh;                  // 每輪固定的 CPU 間隔
    double skip;                 // 照抄省掉猜下一塊時減去
    double lazy;                 // 這輪開頭補猜時加上
} sm_sw_cost;

// qwental 1.8.0 的表：SC117（Metal）實測整輪 GPU 時間（w = 2 一輪 ≈ 15.9 ms）
extern const sm_sw_cost sm_sw_cost_metal;
// qwenark: GB10（DGX Spark）實測（engine 用這份）；量法見 spec_policy.c
extern const sm_sw_cost sm_sw_cost_gb10;

enum { SM_SPEC_CONF = 0, SM_SPEC_COST = 1, SM_SPEC_AUTO = 2 };

// 環境變數（讀一次）
typedef struct {
    int policy;   // SALMON_SPEC_POLICY：auto（預設，空字串也算）/ cost / 其他 = conf
    double lmax;  // SALMON_SW_LMAX（預設 2.2）：λ 高於這個時照 conf
    float dconf;  // SALMON_DF_CONF（預設 0.8）：DFlash2 信心低於這個就截斷
    int kmax;     // SALMON_SPEC_K（預設 6，夾在 2…SM_SPEC_VBMAX）
    bool k_set;   // 有設 SALMON_SPEC_K：DFlash2 的視窗也照 kmax；沒設時 DFlash2 一輪最多驗證 SM_SPEC_VBMAX 個
} sm_spec_cfg;
void sm_spec_cfg_env(sm_spec_cfg *c);

// 這次生成用不用 cost 策略。exact：greedy 驗證逐位元等於 decode
// （qwental：GGUF 是 !SALMON_LM_TC、MLX 是 exact_on(e)；qwenark: 由呼叫端判斷後傳入）
bool sm_sw_cost_on(const sm_spec_cfg *c, bool greedy, bool exact);

// DFlash2 這輪最多給幾個猜測：min(dk − 1, block − 1)，dk = k_set ? kmax : SM_SPEC_VBMAX；block = drafter 的 block 大小
int sm_spec_df_max(const sm_spec_cfg *c, int block);
// conf 規則：第 0 個一定收，之後 prob[nd] ≥ dconf 才收，到 sm_spec_df_max 為止。回傳 nd（猜測用 path[0..nd)）
int sm_spec_conf_nd(const sm_spec_cfg *c, const float *prob, int block);

// 每個請求一份
typedef struct {
    float n[9], a[9]; // 每個信心格的驗證數、猜中數（含先驗）
    double tk, cu;    // λ = tk / cu
    bool full_prev;   // 上一輪滿（SM_SPEC_VBMAX − 1 個）而且全中
    const sm_sw_cost *cost;
    double lmax;
} sm_sw_state;

void sm_sw_init(sm_sw_state *s, const sm_sw_cost *cost, double lmax);
int sm_sw_bin(float p); // 信心 → 格（0…8）
// prob：DFlash2 這輪的信心（至少 maxnd 個）；maxnd：最多幾個（sm_spec_df_max）；conf_nd：conf 這輪給的（sm_spec_conf_nd）。回傳 nd
int sm_sw_pick(const sm_sw_state *s, const float *prob, int maxnd, int conf_nd);
// DFlash2 的一輪驗證完（這輪的猜測來自 DFlash2 且算過 sm_sw_pick）：更新猜中率，到第一個沒中的位置為止。j = 接受數
void sm_sw_note_df(sm_sw_state *s, const float *prob, int nd, int j);
// 每一輪（不論猜測來源）：λ 的累計與 full_prev。skip：這輪省掉猜下一塊；lazy：這輪開頭補猜
void sm_sw_note_round(sm_sw_state *s, int nd, int j, bool skip, bool lazy);
