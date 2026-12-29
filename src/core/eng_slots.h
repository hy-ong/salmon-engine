// slot（一個對話的狀態）與快照的 host 端 metadata：兩個後端的 slot、sm_engine 都把這裡的欄位嵌在自己的結構裡（不是指標，讀欄位沒有多一層）。
// buffer、KV、裝置端的位址留在後端自己的結構；kernel 不讀這裡的任何東西
#pragma once
#include "eng_const.h"
#include "engine.h"
#include <stdbool.h>
#include <stdint.h>

typedef struct sm_snap_meta {
    int pos;                // 狀態對應的位置（處理完 pos 個 token）
    int tag;                // 存的時候 slot 的請求 id（−1 = 無）
    bool exact;             // 狀態全由 prefill 從 0 算出（可以跨請求用）
    bool pin;               // persist / snapat 的位置（淘汰時最後才丟）
    unsigned long long age;
} sm_snap_meta;

// 欄位用巨集寫一份：同一組欄位既是 sm_slot_meta（共用函式收它的指標），又能直接用 S->pos 讀寫（SM_SLOT_META）
#define SM_SLOT_META_FIELDS                                                                             \
    int id;                                                                                             \
    bool live;               /* 狀態已配置 */                                                           \
    bool bad;                /* NaN / inf：狀態作廢 */                                                  \
    int pos;                 /* 已處理的 token 數（= KV 長度） */                                       \
    int kvlen;               /* 前綴快取用：token 歷史的前 kvlen 個已確定（prompt + 確定餵進去的生成） */ \
    int exact;               /* 狀態到這個位置為止全由 prefill 從 0 算出（−1 = 不是） */                \
    int tag;                 /* 請求 id（−1 = 無） */                                                   \
    bool nf_bad;             /* 因 NaN / inf 丟掉過，之後還沒有新的 prefill（slot 清空、釋放時不變） */ \
    int np0;                 /* 最近一個請求的 prompt 長度（同一個請求接續時不變） */                   \
    int base;                /* 主線的接續點（sm_slot_base）：旁支請求接在後面時不丟這份快照（0 = 沒有） */ \
    int btag;                /* 最近一次呼叫 sm_slot_base 的請求 id */                                  \
    int nsnap;                                                                                          \
    unsigned long long used; /* 最近一次開始 prompt 的順序 */                                           \
    double last;             /* 最近一次用到（秒） */                                                   \
    sm_snap_meta snaps[SM_SNAP_MAX]; /* 第 i 份的 buffer 在後端結構的同一格 */
typedef struct sm_slot_meta { SM_SLOT_META_FIELDS } sm_slot_meta;
#define SM_SLOT_META union { sm_slot_meta meta; struct { SM_SLOT_META_FIELDS }; }

// sm_engine 裡兩個後端相同的 host 端狀態，嵌法同上（SM_HOST）
#define SM_HOST_FIELDS                                                                                  \
    sm_slot_meta **sv;            /* [nslots] 各 slot 的 metadata（指進後端的 slot，開引擎時配置、填好） */ \
    int nslots;                                                                                         \
    int cur;                      /* 單一對話模式的 slot */                                             \
    unsigned long long clk;       /* used、快照的 age 用的計數 */                                       \
    int persist[8], npersist;     /* 接下來的 prompt 要寫 SSD 的位置 */                                 \
    int snapat[SM_PAR_SNAPAT_MAX], npin_at; /* 同上，只存快照的位置 */                                  \
    int xs_n;                     /* 上一次還原從別的 slot 複製了幾個 token */
typedef struct sm_host { SM_HOST_FIELDS } sm_host;
#define SM_HOST union { sm_host host; struct { SM_HOST_FIELDS }; }

// ---------------------------------------------------------------- 快照（只看 metadata；buffer 的複製、配置、釋放由後端做）
bool sm_snap_cross(const sm_snap_meta *n);                   // 跨請求能用（exact、SM_CK 的倍數）
bool sm_snap_cont(const sm_snap_meta *n, int np, int tag);   // 同一個請求的續接：停在 prompt 的最後一個 token 之前
// 一個 slot 最多留幾份：非並發是 SM_SNAP_MAX；並發依在用的 slot 數 nlive（SALMON_PAR_SNAPS 可以指定）
int sm_snap_cap(bool par, int nlive);
// 位置 pos 的狀態要存到第幾份：−1 = 不存、S->nsnap = 新的一份、其他 = 蓋過那一份。cap：sm_snap_cap
int sm_snap_place(const sm_slot_meta *S, int pos, bool exact, bool par, int cap);
// 第 i 份存好了位置 pos 的狀態：寫 metadata。pin[0 … npin) = 這個 prompt 的 persist / snapat 位置
void sm_snap_set(sm_host *h, sm_slot_meta *S, int i, int pos, bool exact, bool par, const int *pin, int npin);
void sm_snap_rm(sm_slot_meta *S, int i);                     // 丟掉第 i 份的 metadata，後面的往前移（buffer 由後端照同樣的順序搬）
int sm_snap_after(const sm_slot_meta *S, int common);        // 編號最大的、位置 > common 的（不能再用，後端一份份丟），−1 = 沒有
int sm_snap_best(const sm_slot_meta *S, int common, int np, int tag); // 位置 ≤ common、這個 prompt 能接的最長的，−1 = 沒有
int sm_snap_keep(const sm_slot_meta *S, int lim);            // 位置 ≤ lim 最長的跨請求快照，−1 = 沒有
int sm_snap_keep_pos(const sm_slot_meta *S, int lim);        // 同上，回傳位置（0 = 沒有）
// 主線：同一個對話的下一輪會接回來的地方。用戶端會在對話後面臨時接一小段旁支（例如 Claude Code 的進度摘要），下一輪在旁支之前就分岔，
// 旁支存的快照都不能用，要靠旁支開始時還原的那一份。每次還原之後呼叫（ext：狀態是從別的 slot 或 SSD 來的）：
//   新 prompt 接在上一個 prompt 後面（用得到它的最後一個檢查點）→ 上一個是主線，接續點 = 這次還原的位置 start
//   在上一個 prompt 裡面就分岔 → 上一個是旁支（或同一段 prompt 重來），接續點不變；接續點也在分岔之後時 = start
//   沒有多出新的檢查點（同一個 prompt 重送）→ 不變
//   同一個請求（S->tag）從自己生成的地方接續（思考到上限插入收尾、讓出後再跑）→ 不變：下一輪可能在這個請求的 prompt 結尾前就分岔
void sm_slot_base(sm_slot_meta *S, int common, int start, int np, bool ext);
// 接續點的快照，−1 = 沒有（沒存，或就是最長的那份）。接續點離 prompt 結尾超過 16384 時（請求從很前面開始算）是結尾前 2048 的檢查點：
// 下一個請求在結尾前一點點分岔時不必從那麼前面重算
int sm_snap_base(const sm_slot_meta *S);
// 接續點 b（sm_snap_base，−1 = 沒有）離最長的那份不超過 2048：釋放 slot 時只寫接續點。每個 SSD 檔都含完整的 KV，兩份的內容幾乎一樣；
// 接得上最長的就接得上接續點，最多多算 2048 個 token
bool sm_snap_near(const sm_slot_meta *S, int b);
enum { SM_SNAP_NEAR = 2048, SM_BASE_FAR = 16384 }; // 上面的兩個距離
// 閒置 slot 縮小時下一份要丟的（−1 = 不用丟了）：先是不能跨請求的，再來只留 keepn（1 … SM_SNAP_MAX）份：最長的幾份，
// 其中一份的位置給主線的接續點（沒有時給最長的 pin）
int sm_snap_shrink(const sm_slot_meta *S, int keepn);

// ---------------------------------------------------------------- slot
// c[i] = slot i 的 token 與 prompt 的共同前綴（後端算；不能用的填 0，例如圖片表不同）
int sm_slots_live(const sm_host *h); // 在用的 slot 數
// 別的 slot 裡能複製的最長快照：位置（0 = 沒有，或比 have 長不到 256），slot 與快照的編號寫到 *bs、*bk
int sm_xs_find(const sm_host *h, const sm_slot_meta *S, const int *c, int np, int have, int *bs, int *bk);
// S 位置 pos 的狀態不必寫 SSD：編號 ≥ from 的別的 slot 裡，第一個與 S 共同前綴 ≥ pos、也留有位置 ≥ pos 的跨請求快照的，−1 = 沒有。
// c[i] = slot i 與 S 的共同前綴
int sm_xs_cover(const sm_host *h, const sm_slot_meta *S, const int *c, int pos, int from);
// 單一對話：共同前綴最長的；太短就用沒配置過的 / 最久沒用的
int sm_slot_pick(const sm_host *h, const int *c, int np);
// 並發：選沒在用的 slot（busy[i] = slot i 正在用；NULL = 都沒有），−1 = 沒有。共同前綴夠長的優先：還有沒配置過的 slot 時
// 只選不會丟掉任何跨請求快照的，或原本的對話保得住接續點的（見下；否則用沒配置過的，前綴由 sm_xs_find 複製），沒有時容許丟掉一些；
// 再來是沒配置過的；最後是會丟掉的狀態 × 近期度最小的
// （age 秒為單位，同分取最久沒用的）。正在用的 slot 順便把 last 記成 now。
// 保得住接續點：新 prompt 在最後一個 prompt 裡面、接續點（sm_snap_base）之後才分岔，接續點離最長的那份 ≤ SM_SNAP_NEAR，而且接用之後不會被換掉：
// 新 prompt 的結尾離它 ≤ SM_BASE_FAR、別的 slot 沒有要整份複製進來的更長前綴、也不會從 SSD 讀回更長的檔（ssd）。原本的對話下一輪最多多算 SM_SNAP_NEAR 個 token。
// 接續點是 pin（system 部分結尾）的不算：共用那段前綴的多半是別的對話。
// c 也要填正在用的 slot（看得到別的 slot 有沒有更長的前綴）
// recip：近期度先取倒數再乘（CUDA）；否則直接除（Metal）。兩種只差最後一位的捨入，各自照原本的
// ssd：已有 have 個 token 時，還原會不會改讀 SSD 上更長的檔（會的話整個 slot 換成那個檔，接續點也沒了：不接用；NULL = 沒有 SSD 快取）
typedef bool (*sm_ssd_fn)(void *ctx, int have);
int sm_par_pick(sm_host *h, const int *c, int np, const bool *busy, double now, double age, bool recip, sm_ssd_fn ssd, void *ctx);
// 記憶體超過預算時先放哪個 slot：重算成本（最長的跨請求快照）× 近期度最小的，−1 = 沒有。正在用的（busy）與 keep（−1 = 沒有）不放
int sm_slot_victim(const sm_host *h, const bool *busy, int keep, double now, double age);

// ---------------------------------------------------------------- 後端提供給 eng_par.c 的（SM_HOST 必須是 struct sm_engine 的第一個成員）
sm_slot_meta *sm_host_slot(sm_engine *e, int sid); // 進並發模式；NULL = 沒有這個 slot
const int32_t *sm_host_toks(sm_engine *e, int sid);  // slot 的 token 歷史（位置 0 起）
void sm_host_snap(sm_engine *e, int sid);           // 目前的狀態存快照
