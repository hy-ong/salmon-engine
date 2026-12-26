// PDL 提早放行（griddepcontrol.launch_dependents）的開關，kq 與 kops 共用。
//   SALMON_PDL_EARLY = 下面位元的和（十進位或 0x…；沒設 = 1023 全開；0 = kq 在 kernel 尾端放行，kops 等 block 結束）。只在 PDL 開著時有作用。
// 放行點一律在自己的 griddepcontrol.wait 之後：wait 過了表示前一個 kernel（以及更早的）都做完、寫的值看得到，所以後繼 kernel 開始時
// 只有放行的這個還在跑。後繼 kernel 在自己的 wait 之前只能讀權重 / 常數；例外：kq_sxmoe.cuh 的 k_sxq_dc 另外讀 ids、kops/gdn.cu 的 k_gdn_step*
// 在 SALMON_GDN_PDL ≥ 1 時另外讀遞迴狀態與待重放的步數（前一個 kernel 都固定、不寫這些，理由見那兩處）。
// 一個 block 只要有一個執行緒執行 launch_dependents 就算放行，所以「讀完輸入才放行」在沒有 __syncthreads 時保證不了什麼；
// 正確性只靠後繼的 wait（等這個 kernel 整個結束），放行點因此直接放在 wait 後面。
#pragma once
#include <stdlib.h>

enum {
    PDLE_ATTN = 1,    // attn_prep（含 _ms / _vms / vision）、rope 表
    PDLE_ROUTER = 2,  // router 的選取（logits 的 matvec 是 PDLE_BF16）
    PDLE_SMALL = 4,   // rmsnorm、silu_mul、fwht、silu_q、embed、resid、moe_combine
    PDLE_BF16 = 8,    // BF16 / F32 matvec（router logits、a / b、indexer）
    PDLE_QSA = 16,    // QSA 的分數、top-k
    PDLE_PLE = 32,    // PLE 查表、gate + conv
    PDLE_HC = 64,     // hyper-connection 的最後一個 kernel（k_hcf_up / upb、k_hcb_up / upb）
    PDLE_QACT = 128,  // activation 量化（k_qact、k_sx_fq、k_sxq_q）
    PDLE_MOE = 256,   // routed expert（k_sx、k_sxq、k_sxq_dc 與合併）
    PDLE_DENSE = 512, // dense GEMM（k_gemm、k_gemt、k_d4 與 Q8_0 版）
};
static inline bool pdl_early(unsigned bit) {
    static const unsigned mask = getenv("SALMON_PDL_EARLY") ? (unsigned)strtoul(getenv("SALMON_PDL_EARLY"), nullptr, 0) : 1023u;
    return mask & bit;
}
