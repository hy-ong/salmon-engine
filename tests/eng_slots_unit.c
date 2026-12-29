// eng_slots.c（兩個後端共用的 slot / 快照策略）的單元測試；純 CPU。
// 編譯：cc -std=c23 -O2 -Wall -Wextra -D_GNU_SOURCE -Isrc -Isrc/core tests/eng_slots_unit.c src/core/eng_slots.c -o build/eng_slots_unit && build/eng_slots_unit
#include "eng_slots.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

static unsigned long long clk;
static void add(sm_slot_meta *S, int pos, bool exact, bool pin, int tag) { S->snaps[S->nsnap++] = (sm_snap_meta){pos, tag, exact, pin, ++clk}; }

// ---------------------------------------------------------------- 快照
static void test_match(void) {
    const sm_snap_meta x = {.pos = 128, .tag = 7, .exact = true}, odd = {.pos = 130, .tag = 7, .exact = true}, gen = {.pos = 128, .tag = 7};
    CHECK(sm_snap_cross(&x) && !sm_snap_cross(&odd) && !sm_snap_cross(&gen));
    CHECK(sm_snap_cont(&odd, 131, 7) && !sm_snap_cont(&odd, 131, 8) && !sm_snap_cont(&odd, 132, 7));
    const sm_snap_meta none = {.pos = 130, .tag = -1};
    CHECK(!sm_snap_cont(&none, 131, -1)); // 沒有請求 id 的不算續接
}
static void test_cap(void) {
    unsetenv("SALMON_PAR_SNAPS");
    CHECK(sm_snap_cap(false, 6) == 8);
    CHECK(sm_snap_cap(true, 0) == 8 && sm_snap_cap(true, 3) == 8 && sm_snap_cap(true, 4) == 6 && sm_snap_cap(true, 64) == 4);
    setenv("SALMON_PAR_SNAPS", "2", 1);
    CHECK(sm_snap_cap(true, 64) == 2 && sm_snap_cap(false, 64) == 8);
    setenv("SALMON_PAR_SNAPS", "0", 1);
    CHECK(sm_snap_cap(true, 1) == 1);
    setenv("SALMON_PAR_SNAPS", "99", 1);
    CHECK(sm_snap_cap(true, 1) == 8);
    unsetenv("SALMON_PAR_SNAPS");
}
static void test_set(void) {
    sm_host h = {.clk = 6};
    sm_slot_meta S = {.live = true, .tag = 3, .nsnap = 2};
    const int pin[2] = {64, 512};
    sm_snap_set(&h, &S, 0, 512, true, true, pin, 2);
    CHECK(S.snaps[0].pos == 512 && S.snaps[0].exact && S.snaps[0].pin && S.snaps[0].tag == 3 && S.snaps[0].age == 7);
    sm_snap_set(&h, &S, 1, 128, false, false, pin, 2); // 非並發：不記請求 id
    CHECK(S.snaps[1].pos == 128 && !S.snaps[1].exact && !S.snaps[1].pin && S.snaps[1].tag == -1 && S.snaps[1].age == 8);
}
static void test_place(void) {
    sm_slot_meta S = {.live = true};
    CHECK(sm_snap_place(&S, 0, true, true, 4) == -1);
    CHECK(sm_snap_place(&S, 100, true, false, 8) == -1); // 非並發只存跨請求能用的
    CHECK(sm_snap_place(&S, 100, true, true, 4) == 0 && sm_snap_place(&S, 128, true, false, 8) == 0);
    add(&S, 64, true, false, 1);
    add(&S, 128, true, false, 1);
    CHECK(sm_snap_place(&S, 128, true, true, 4) == 1);   // 同位置：蓋過
    CHECK(sm_snap_place(&S, 128, false, true, 4) == -1); // 不拿不能跨請求的蓋掉能跨請求的
    CHECK(sm_snap_place(&S, 200, false, true, 4) == 2);
    add(&S, 200, false, false, 1);
    CHECK(sm_snap_place(&S, 300, false, true, 4) == 2);  // 續接用的只留一份
    CHECK(sm_snap_place(&S, 192, true, true, 4) == 3);
    CHECK(sm_snap_place(&S, 192, true, true, 3) == 2);   // 滿了：先丟續接用的
    S.bad = true;
    CHECK(sm_snap_place(&S, 192, true, true, 4) == -1);
}
static void test_evict(void) {
    sm_slot_meta S = {.live = true};
    add(&S, 4096, true, false, 1); // 最長的不丟
    add(&S, 64, true, true, 1);    // pin
    add(&S, 256, true, false, 1);
    add(&S, 128, true, false, 1);  // 沒 pin 的裡面最短
    CHECK(sm_snap_place(&S, 512, true, true, 4) == 3);
    S.snaps[2].pin = S.snaps[3].pin = true;
    CHECK(sm_snap_place(&S, 512, true, true, 4) == 1); // 全部 pin：忽略 pin，最短的
    S.nsnap = 1;
    CHECK(sm_snap_place(&S, 512, true, true, 1) == 0); // 只能留一份
}
static void test_invalidate(void) {
    sm_slot_meta S = {.live = true, .kvlen = 300};
    add(&S, 64, true, false, 1);
    add(&S, 256, true, false, 1);
    add(&S, 128, true, false, 1);
    add(&S, 299, false, false, 5);
    CHECK(sm_snap_after(&S, 128) == 3);
    sm_snap_rm(&S, 3);
    CHECK(S.nsnap == 3 && S.snaps[3].pos == 0 && sm_snap_after(&S, 128) == 1);
    sm_snap_rm(&S, 1); // 後面的往前移
    CHECK(S.nsnap == 2 && S.snaps[0].pos == 64 && S.snaps[1].pos == 128 && sm_snap_after(&S, 128) == -1);
    while (sm_snap_after(&S, 0) >= 0) sm_snap_rm(&S, sm_snap_after(&S, 0));
    CHECK(S.nsnap == 0);
}
static void test_best(void) {
    sm_slot_meta S = {.live = true, .kvlen = 300};
    CHECK(sm_snap_best(&S, INT_MAX, 400, 5) == -1 && sm_snap_keep(&S, 300) == -1 && sm_snap_keep_pos(&S, 300) == 0);
    add(&S, 64, true, false, 5);
    add(&S, 256, true, false, 5);
    add(&S, 299, false, false, 5);
    CHECK(sm_snap_best(&S, INT_MAX, 300, 5) == 2);  // 同一個請求的續接
    CHECK(sm_snap_best(&S, INT_MAX, 300, 6) == 1);  // 別的請求：只能用跨請求的
    CHECK(sm_snap_best(&S, 200, 300, 5) == 0);      // 共同前綴之後的不能用
    CHECK(sm_snap_best(&S, INT_MAX, 256, 5) == 0);  // 至少留一個 token 要算
    CHECK(sm_snap_keep(&S, 300) == 1 && sm_snap_keep_pos(&S, 255) == 64);
}
static void test_shrink(void) {
    sm_slot_meta S = {.live = true, .kvlen = 5000};
    add(&S, 64, true, true, 1);
    add(&S, 4096, true, false, 1);
    add(&S, 4999, false, false, 1);
    add(&S, 512, true, true, 1);
    add(&S, 2048, true, false, 1);
    add(&S, 5120, true, false, 1);            // 比 kvlen 長：不能用
    const int want[4] = {5, 2, 0, 2};         // 丟到剩最長的 4096 與最長的 pin 512（2048 比 512 長但沒 pin）
    for (int k = 0; k < 4; k++) {
        const int i = sm_snap_shrink(&S, 2);
        CHECK(i == want[k]);
        if (i < 0) return;
        sm_snap_rm(&S, i);
    }
    CHECK(S.nsnap == 2 && S.snaps[0].pos == 4096 && S.snaps[1].pos == 512 && sm_snap_shrink(&S, 2) == -1);
    CHECK(sm_snap_shrink(&S, 0) == 1);        // 至少留 1 份；只留 1 份時不管 pin，留最長的
}

// 主對話 → 接在後面的旁支請求（分岔在 155392）→ 閒置縮小 → 主對話的下一輪：還接得回旁支開始的地方（Spark 上只剩 pin 27520，重算 13 萬個 token）
static void put(sm_host *h, sm_slot_meta *S, int pos, const int *pin) {
    if (S->kvlen < pos) S->kvlen = pos;
    const int at = sm_snap_place(S, pos, true, true, 4);
    if (at < 0) return;
    if (at == S->nsnap) S->nsnap++;
    sm_snap_set(h, S, at, pos, true, true, pin, 2);
}
static void test_mainline(void) {
    sm_host h = {0};
    sm_slot_meta S = {.live = true, .tag = 1};
    const int pin[2] = {14336, 27520}, a[] = {14336, 27520, 152960, 154496, 154880, 155008, 155059}, b[] = {155392, 155520, 155536};
    sm_slot_base(&S, 0, 0, 155059, false);
    for (int i = 0; i < 7; i++) put(&h, &S, a[i], pin);
    CHECK(sm_snap_base(&S) >= 0 && S.snaps[sm_snap_base(&S)].pos == 152960); // 從 0 開始算：prompt 結尾前的檢查點
    S.tag = 2;
    sm_slot_base(&S, 155059, 155008, 155536, false);                     // 旁支
    for (int i = 0; i < 3; i++) put(&h, &S, b[i], pin);
    CHECK(S.base == 155008 && sm_snap_base(&S) >= 0);
    S.tag = 3;
    sm_slot_base(&S, 155536, 155520, 155536, false);                     // 同一個旁支重送：接續點不變
    CHECK(S.base == 155008);
    for (int i; (i = sm_snap_shrink(&S, 2)) >= 0;) sm_snap_rm(&S, i);
    CHECK(S.nsnap == 2 && sm_snap_keep_pos(&S, S.kvlen) == 155520);
    CHECK(sm_snap_near(&S, sm_snap_base(&S)));                           // 差 512：釋放時只寫接續點 155008
    for (int i; (i = sm_snap_after(&S, 155392)) >= 0;) sm_snap_rm(&S, i); // 主對話的下一輪
    CHECK(sm_snap_keep_pos(&S, 155392) == 155008);
    S.tag = 4;
    sm_slot_base(&S, 155392, 155008, 156326, false);
    CHECK(S.base == 155008);
    put(&h, &S, 156288, pin);
    S.tag = 5;
    sm_slot_base(&S, 156326, 156288, 157085, false);                     // 接在主對話後面：接續點前進
    CHECK(S.base == 156288);
    S.tag = 6;
    sm_slot_base(&S, 30000, 27520, 40000, false);                        // 換成別的對話
    CHECK(S.base == 27520);
}
// 請求中途從自己生成的地方接續（思考到上限插入收尾、讓出後再跑）→ 閒置縮小 → 對話壓縮的請求在 prompt 結尾前分岔（344635）：
// 還接得回這個請求開始的地方（Spark 上接續點變成 344640，差 5 個 token 用不上，退到 SSD 的 74624，重算 27 萬個 token）
static void test_continue(void) {
    sm_host h = {0};
    sm_slot_meta S = {.live = true, .tag = 1};
    const int pin[2] = {14336, 27520}, a[] = {342080, 343616, 344000, 344128}, b[] = {344512, 344640}, c[] = {366592, 368128, 368512, 368640};
    sm_slot_base(&S, 0, 0, 344186, false);
    for (int i = 0; i < 4; i++) put(&h, &S, a[i], pin);
    S.tag = 2;
    sm_slot_base(&S, 344365, 344128, 344674, false);                     // 下一個請求
    for (int i = 0; i < 2; i++) put(&h, &S, b[i], pin);
    sm_slot_base(&S, 368666, 344640, 368690, false);                     // 同一個請求接續
    for (int i = 0; i < 4; i++) put(&h, &S, c[i], pin);
    for (int i; (i = sm_snap_shrink(&S, 2)) >= 0;) sm_snap_rm(&S, i);
    CHECK(S.nsnap == 2 && sm_snap_keep_pos(&S, S.kvlen) == 368640);
    CHECK(sm_snap_keep_pos(&S, 344635) == 344128);
    CHECK(sm_snap_base(&S) >= 0 && !sm_snap_near(&S, sm_snap_base(&S)) && !sm_snap_near(&S, -1)); // 差很遠：兩份都寫
    S.tag = 3;
    sm_slot_base(&S, 368897, 368640, 369373, false);                     // 再下一個請求：接續點前進
    CHECK(S.base == 368640);
}
// 從很前面開始算的請求（74624 → 345869）：閒置縮小後，下一個請求在 prompt 結尾前分岔（345830）還接得回結尾前的檢查點，不退回 74624；
// 中途接續過（cont）也一樣
static void test_far_start(void) {
    for (int cont = 0; cont < 2; cont++) {
        sm_host h = {0};
        sm_slot_meta S = {.live = true, .tag = 1};
        const int pin[2] = {14336, 27520}, a[] = {343808, 345344, 345728, 345856}, b[] = {367808, 369344, 369728, 369856};
        put(&h, &S, 74624, pin);
        sm_slot_base(&S, 74624, 74624, 345869, true);
        for (int i = 0; i < 4; i++) put(&h, &S, a[i], pin);
        if (cont) {
            sm_slot_base(&S, 369880, 345856, 369885, false);
            for (int i = 0; i < 4; i++) put(&h, &S, b[i], pin);
        }
        for (int i; (i = sm_snap_shrink(&S, 2)) >= 0;) sm_snap_rm(&S, i);
        CHECK(S.nsnap == 2 && sm_snap_keep_pos(&S, S.kvlen) == (cont ? 369856 : 345856));
        CHECK(sm_snap_keep_pos(&S, 345830) == 343808);
    }
}

// ---------------------------------------------------------------- slot
static sm_slot_meta sl[4];
static sm_slot_meta *svp[4];
static sm_host H;
static void slots(int n) {
    memset(sl, 0, sizeof sl);
    H = (sm_host){.nslots = n, .sv = svp};
    for (int i = 0; i < n; i++) sl[i].id = i, H.sv[i] = &sl[i];
}
static void test_xs(void) {
    slots(4);
    for (int i = 0; i < 3; i++) sl[i].live = true, sl[i].pos = sl[i].kvlen = 2000;
    CHECK(sm_slots_live(&H) == 3);
    add(&sl[0], 1984, true, false, 1); // 自己的不算
    add(&sl[1], 1024, true, false, 1);
    add(&sl[1], 1536, true, false, 1);
    add(&sl[2], 1500, false, false, 1);
    add(&sl[2], 1024, true, false, 1);
    int bs = -1, bk = -1, c[4] = {0, 1600, 1600, 0};
    CHECK(sm_xs_find(&H, &sl[0], c, 1800, 0, &bs, &bk) == 1536 && bs == 1 && bk == 1);
    CHECK(sm_xs_find(&H, &sl[0], c, 1536, 0, &bs, &bk) == 1024 && bs == 1 && bk == 0); // 至少留一個 token；同長取前面的 slot
    CHECK(sm_xs_find(&H, &sl[0], c, 1800, 1280, &bs, &bk) == 1536); // 剛好多 256
    CHECK(sm_xs_find(&H, &sl[0], c, 1800, 1344, &bs, &bk) == 0);
    c[1] = 0; // 不能用（例如圖片表不同）
    CHECK(sm_xs_find(&H, &sl[0], c, 1800, 0, &bs, &bk) == 1024 && bs == 2 && bk == 1);
    sl[2].bad = true;
    CHECK(sm_xs_find(&H, &sl[0], c, 1800, 0, &bs, &bk) == 0);
}
// 釋放時不寫 SSD 的條件：別的 slot 共同前綴夠長、也有位置夠後面的跨請求快照
static void test_xs_cover(void) {
    slots(4);
    for (int i = 0; i < 4; i++) sl[i].live = true, sl[i].pos = sl[i].kvlen = 160000;
    add(&sl[0], 155008, true, false, 1); // 旁支的 slot
    add(&sl[1], 156288, true, false, 1); // 主線：已經走過 155008
    int c[4] = {0, 155392, 0, 0};
    CHECK(sm_xs_cover(&H, &sl[0], c, 155008, 0) == 1 && sm_xs_cover(&H, &sl[0], c, 155008, 2) == -1);
    CHECK(sm_xs_cover(&H, &sl[0], c, 155520, 0) == -1);  // 分岔之後的狀態：要寫
    sl[1].snaps[0].pos = 154880;
    CHECK(sm_xs_cover(&H, &sl[0], c, 155008, 0) == -1);  // 那個 slot 的狀態比較前面
    sl[1].snaps[0].pos = 155008;
    CHECK(sm_xs_cover(&H, &sl[0], c, 155008, 0) == 1);   // 一樣的狀態：留一份就好
    sl[1].snaps[0].exact = false;
    CHECK(sm_xs_cover(&H, &sl[0], c, 155008, 0) == -1);  // 不能跨請求用
    sl[1].snaps[0].exact = true;
    sl[1].bad = true;
    CHECK(sm_xs_cover(&H, &sl[0], c, 155008, 0) == -1);
    sl[1].bad = false, sl[1].live = false;
    CHECK(sm_xs_cover(&H, &sl[0], c, 155008, 0) == -1);  // 已經放掉
    c[0] = 160000;
    CHECK(sm_xs_cover(&H, &sl[0], c, 155008, 0) == -1);  // 自己的不算
}
// 還有空的 slot 時，旁支接用主線的 slot → 閒置縮小 → 主線的下一輪仍從接續點接回；保不住的不接用
static void side(int c0, int start, int np, int tag) { // 後端的 restore 之後做的
    for (int i; (i = sm_snap_after(&sl[0], c0)) >= 0;) sm_snap_rm(&sl[0], i);
    sl[0].kvlen = start;
    sl[0].tag = tag;
    sm_slot_base(&sl[0], c0, start, np, false);
}
static void mainline(int far) { // slot 0：主線，接續點 155008、最長 156288；far：從 74624 開始算，接續點是結尾前的檢查點 154240
    const int pin[2] = {14336, 27520};
    slots(3);
    sl[0].live = true;
    sl[0].tag = 1;
    put(&H, &sl[0], far ? 74624 : 155008, pin);
    sm_slot_base(&sl[0], 155059, far ? 74624 : 155008, 156326, far);
    if (far) put(&H, &sl[0], 154240, pin);
    put(&H, &sl[0], 156160, pin);
    put(&H, &sl[0], 156288, pin);
}
static bool ssd_file(void *ctx, int have) { return *(int *)ctx > have; } // SSD 有 *ctx 個 token 的檔
static void test_side_slot(void) {
    const int pin[2] = {14336, 27520};
    for (int m = 0; m < 4; m++) { // m & 1：起點很遠；m & 2：選 slot 之前已經閒置縮小
        const int bp = m & 1 ? 154240 : 155008;
        mainline(m & 1);
        if (m & 2) for (int i; (i = sm_snap_shrink(&sl[0], 2)) >= 0;) sm_snap_rm(&sl[0], i);
        for (int t = 0; t < 3; t++) { // 連續幾個旁支，都在主線結尾前（156200）分岔
            const int np = 156426 + 64 * t;
            if (m & 1 && t) { // 結尾前的檢查點離第一個旁支的結尾已經超過 2048：下一個用空的 slot
                CHECK(sm_par_pick(&H, (int[3]){156200}, np, NULL, 1000, 900, true, NULL, NULL) == 1);
                break;
            }
            CHECK(sm_par_pick(&H, (int[3]){156200}, np, NULL, 1000, 900, true, NULL, NULL) == 0);
            CHECK(sl[0].base == bp);
            side(156200, sm_snap_keep_pos(&sl[0], 156200), np, 2 + t);
            put(&H, &sl[0], np / 64 * 64, pin);
            for (int i; (i = sm_snap_shrink(&sl[0], 2)) >= 0;) sm_snap_rm(&sl[0], i);
            CHECK(sl[0].nsnap == 2 && sm_snap_keep_pos(&sl[0], 156200) == bp); // 主線的下一輪：多算不到 2048 個
        }
    }
    mainline(0);
    CHECK(sm_par_pick(&H, (int[3]){156326}, 156500, NULL, 1000, 900, true, NULL, NULL) == 0);   // 什麼都不丟：照舊
    CHECK(sm_par_pick(&H, (int[3]){155000}, 156426, NULL, 1000, 900, true, NULL, NULL) == 1);   // 在接續點之前分岔
    CHECK(sm_par_pick(&H, (int[3]){156200}, 175000, NULL, 1000, 900, true, NULL, NULL) == 1);   // 新的部分很長：接續點會換成它的檢查點
    sl[1].live = true, sl[1].pos = sl[1].kvlen = 156480;
    add(&sl[1], 156480, true, false, 9);
    CHECK(sm_par_pick(&H, (int[3]){156200, 156490}, 156500, (bool[3]){false, true}, 1000, 900, true, NULL, NULL) == 2); // 會整份換成 slot 1 的前綴
    mainline(0);
    // SSD 有這個旁支更長的檔（以前走過、釋放時寫的）：讀回會丟掉 slot 的全部快照，接續點也沒了，用空的 slot
    CHECK(sm_par_pick(&H, (int[3]){156200}, 157000, NULL, 1000, 900, true, ssd_file, &(int){156928}) == 1);
    CHECK(sm_par_pick(&H, (int[3]){156200}, 157000, NULL, 1000, 900, true, ssd_file, &(int){155008}) == 0); // 沒有更長的：不會讀
    CHECK(sm_par_pick(&H, (int[3]){156326}, 157000, NULL, 1000, 900, true, ssd_file, &(int){156928}) == 0); // 什麼都不丟：照舊
    mainline(0);
    sl[0].np0 = 156000;
    CHECK(sm_par_pick(&H, (int[3]){156200}, 156426, NULL, 1000, 900, true, NULL, NULL) == 1);   // 接在 prompt 後面：接續點會前進
    mainline(0);
    sl[0].snaps[0].pin = true;
    CHECK(sm_par_pick(&H, (int[3]){156200}, 156426, NULL, 1000, 900, true, NULL, NULL) == 1);   // 只共用 system 部分的別的對話
    mainline(0);
    put(&H, &sl[0], 157120, pin);
    CHECK(sm_par_pick(&H, (int[3]){156200}, 156426, NULL, 1000, 900, true, NULL, NULL) == 1);   // 接續點離最長的超過 2048
}
static void test_slot_pick(void) {
    slots(3);
    CHECK(sm_slot_pick(&H, (int[4]){0}, 100) == 0);
    sl[0].live = sl[1].live = true;
    sl[0].used = 5, sl[1].used = 3;
    CHECK(sm_slot_pick(&H, (int[4]){10, 60}, 100) == 1);      // 共同前綴 ≥ 一半
    CHECK(sm_slot_pick(&H, (int[4]){1024, 1000}, 9000) == 0); // 或 ≥ 1024
    CHECK(sm_slot_pick(&H, (int[4]){10, 40}, 100) == 2);      // 太短：沒配置過的
    sl[2].live = true;
    sl[2].used = 4;
    CHECK(sm_slot_pick(&H, (int[4]){10, 20, 40}, 100) == 1);  // 都配置了：最久沒用的
}
static void test_par_pick(void) {
    for (int r = 0; r < 2; r++) {
        slots(3);
        CHECK(sm_par_pick(&H, (int[4]){0}, 100, NULL, 1000, 900, r, NULL, NULL) == 0);
        CHECK(sm_par_pick(&H, (int[4]){0}, 100, (bool[4]){true, true, true}, 1000, 900, r, NULL, NULL) == -1 && sl[2].last == 1000); // 都在用
        for (int i = 0; i < 2; i++) sl[i].live = true, sl[i].kvlen = sl[i].pos = 40000;
        CHECK(sm_par_pick(&H, (int[4]){600, 700}, 1200, NULL, 1000, 900, r, NULL, NULL) == 1);
        CHECK(sm_par_pick(&H, (int[4]){600, 700}, 1200, (bool[4]){false, true}, 1000, 900, r, NULL, NULL) == 0);
        add(&sl[0], 640, true, false, 1); // 有沒配置過的：接 600 個會丟掉 slot 0 的 640，不蓋
        CHECK(sm_par_pick(&H, (int[4]){600}, 1200, NULL, 1000, 900, r, NULL, NULL) == 2);
        CHECK(sm_par_pick(&H, (int[4]){700}, 1200, NULL, 1000, 900, r, NULL, NULL) == 0); // 快照都在前綴裡：接著用
        CHECK(sm_par_pick(&H, (int[4]){600}, 1200, (bool[4]){false, true, true}, 1000, 900, r, NULL, NULL) == 0); // 沒有空的：容許丟掉一些
        sl[0].nsnap = 0;
        add(&sl[1], 32000, true, false, 1); // 接 700 個會丟掉 32000 個：不選它
        CHECK(sm_par_pick(&H, (int[4]){600, 700}, 1200, NULL, 1000, 900, r, NULL, NULL) == 0);
        add(&sl[1], 640, true, false, 1);
        CHECK(sm_par_pick(&H, (int[4]){0, 700}, 1200, NULL, 1000, 900, r, NULL, NULL) == 2); // 沒配置過的
        sl[2].live = true;
        sl[2].kvlen = 40000;
        add(&sl[2], 16000, true, false, 1);
        add(&sl[0], 19200, true, false, 1);
        sl[0].last = sl[1].last = sl[2].last = 1000;
        CHECK(sm_par_pick(&H, (int[4]){0}, 1200, NULL, 1000, 900, r, NULL, NULL) == 2); // 丟掉的最少
        sl[1].last = -2000;
        CHECK(sm_par_pick(&H, (int[4]){0}, 1200, NULL, 1000, 900, r, NULL, NULL) == 1); // 很久沒用的
        for (int i = 0; i < 3; i++) sl[i].nsnap = 0, sl[i].used = 9 - (unsigned)i;
        CHECK(sm_par_pick(&H, (int[4]){0}, 1200, NULL, 1000, 900, r, NULL, NULL) == 2); // 都沒有可丟的：最久沒用的
    }
}
static void test_victim(void) {
    slots(4);
    for (int i = 0; i < 3; i++) sl[i].live = true, sl[i].kvlen = 9000, sl[i].last = 1000;
    add(&sl[0], 6400, true, false, 1);
    add(&sl[1], 3200, true, false, 1);
    add(&sl[2], 1280, true, false, 1);
    CHECK(sm_slot_victim(&H, NULL, -1, 1000, 900) == 2);
    CHECK(sm_slot_victim(&H, (bool[4]){false, false, true}, -1, 1000, 900) == 1); // 正在用的不放
    CHECK(sm_slot_victim(&H, NULL, 2, 1000, 900) == 1);  // 單一對話目前的不放
    CHECK(sm_slot_victim(&H, (bool[4]){true, true, true}, -1, 1000, 900) == -1);
    sl[0].last = -8000; // 很久沒用：6400 / 11 < 1280
    CHECK(sm_slot_victim(&H, NULL, -1, 1000, 900) == 0);
}

int main(void) {
    test_match();
    test_cap();
    test_set();
    test_place();
    test_evict();
    test_invalidate();
    test_best();
    test_shrink();
    test_mainline();
    test_continue();
    test_far_start();
    test_xs();
    test_xs_cover();
    test_side_slot();
    test_slot_pick();
    test_par_pick();
    test_victim();
    if (fails) { fprintf(stderr, "eng_slots_unit：%d 項失敗\n", fails); return 1; }
    printf("eng_slots_unit OK\n");
    return 0;
}
