// 兩個後端共用的排程計算（純 CPU、純函式，不碰後端的 engine / slot）：prefill 的檢查點規劃與排段、一起 decode 的成本表。
#pragma once

enum { SM_PF_CKS = 24, SM_PF_PINS = 16 }; // 一個 prompt 最多幾個檢查點、幾個 pin

// 檢查點：np − 2048、np − 512、np − 128、⌊np / cc⌋·cc、persist / snapat，從 s0 起對齊到 cc（分段點的間隔），只留 (start, np) 裡的。
// out[SM_PF_CKS]：升冪、不重複，回傳幾個。persist / snapat 對齊後的位置（不論在不在 (start, np) 裡）：
// persist_a[i] 對應 persist[i]（npersist ≤ SM_PF_PINS）；pin[SM_PF_PINS] = persist 在前、snapat 在後，*npin 個
int sm_pf_plan(int s0, int start, int np, int cc, const int *persist, int npersist, const int *snapat, int nsnapat, int *out, int *persist_a, int *pin,
               int *npin);
// 連續批次的排段：這個 prompt 從 done 起、最多 room 個 token 的一段，回傳段尾（≤ done = 這次排不進）。段尾是 np，或 s0 起 cc 的倍數。
// 段裡的檢查點（ck[nck]，升冪）離段首 cc 的倍數時順便存：離段首的距離寫進 mid，*nmid 個；超過 maxmid 個或不是 cc 的倍數時在那裡切段
int sm_pf_seg(int s0, int done, int np, int room, int cc, const int *ck, int nck, int maxmid, int *mid, int *nmid);

// 一起 decode 的成本表：cost[b] = b 個對話一步的牆鐘 ms（EMA）、n[b] = 跑過幾次（第一次不算：可能含 graph capture / pipeline 建立，≥ 2 才有值）
void sm_cost_note(double *cost, int *n, double wall); // 記一次（cost、n 指到那一格）
// cost[b]（1 ≤ b ≤ max）；沒量過的照兩側最近的量過的格線性內插，只有一側時照比例外插，都沒有 = 0
double sm_cost_at(const double *cost, const int *n, int max, int b);
