// think_loop.c（思考迴圈的偵測與歷史的切點）的單元測試；純 CPU、合成資料。
// 編譯：cc -std=c23 -O2 -Wall -Wextra -D_GNU_SOURCE -Isrc -Isrc/core tests/think_loop_unit.c src/core/{think_loop,eng_slots,sched_calc}.c -o build/think_loop_unit
#include "eng_slots.h"
#include "sched_calc.h"
#include "think_loop.h"
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); fails++; } } while (0)

// 測試用的 tokenizer：一段英數（含前面的一個空白）或一個其他字元是一個 token
enum { MAXT = 60000 };
static char txt[400000];
static int len, ids[MAXT], end[MAXT], nt;
static void put(const char *f, ...) __attribute__((format(printf, 1, 2)));
static void put(const char *f, ...) {
    va_list a;
    va_start(a, f);
    len += vsnprintf(txt + len, sizeof txt - (size_t)len, f, a);
    va_end(a);
}
static bool al(char c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9'); }
static void tokenize(void) {
    nt = 0;
    for (int i = 0; i < len && nt < MAXT;) {
        int k = i + (txt[i] == ' ' && i + 1 < len);
        if (al(txt[k])) while (k < len && al(txt[k])) k++;
        else k++;
        unsigned h = 2166136261u;
        for (int q = i; q < k; q++) h = (h ^ (unsigned char)txt[q]) * 16777619u;
        ids[nt] = (int)(h & 0x7fffffff);
        end[nt++] = i = k;
    }
}
static int fire(int pct) { // 第幾個 token 觸發，0 = 沒有
    sm_loop l = {0};
    int f = 0;
    for (int i = 0; i < nt && !f; i++) if (sm_loop_push(&l, ids[i], pct)) f = i + 1;
    sm_loop_free(&l);
    return f;
}
static size_t keep(void) { return sm_loop_keep(txt, (size_t)len, ids, end, nt); }
static unsigned rs = 1;
static unsigned rnd(void) { return (rs = rs * 1103515245u + 12345u) >> 8; }
static void words(int n) { // 不重複的內容
    for (int i = 0; i < n; i++) put("w%u%s", rnd() % 100000, i % 17 == 16 ? ".\n" : " ");
    put("\n");
}
static void loop(int n) {
    static const char *const s[] = {"Let me run this.", "OK.", "Running it.", "Alright.", "Let me do it now.", "Go."};
    for (int i = 0; i < n; i++) put("%s\n\n", s[i % 6]);
}

// 照定義直接數（O(n²)），與 sm_loop_push 逐 token 比
static void test_same_as_definition(void) {
    static bool rep[4000];
    for (int cas = 0; cas < 4; cas++) {
        const int n = 4000, voc = cas == 0 ? 1 : cas == 1 ? 2 : 50000, per = cas == 2 ? 40 : 700;
        for (int i = 0; i < n; i++) ids[i] = i > 1500 && cas >= 2 ? ids[i - per] : (int)(rnd() % (unsigned)voc);
        for (int i = 0; i < n; i++) {
            int c = 0;
            for (int k = 11; k < i; k++) c += !memcmp(ids + k - 11, ids + i - 11, 12 * sizeof *ids);
            rep[i] = i >= 11 && c >= 3;
        }
        sm_loop l = {0};
        int bad = 0;
        for (int i = 0; i < n; i++) {
            int s = 0;
            for (int k = i < 1023 ? 0 : i - 1023; k <= i; k++) s += rep[k];
            bad += sm_loop_push(&l, ids[i], 80) != (i >= 1023 && s >= 820); // 0.8 × 1024 = 819.2
        }
        CHECK(!bad);
        sm_loop_free(&l);
    }
}

static void test_no_false_alarm(void) {
    len = 0; words(20000); tokenize(); // 一直有新內容的長思考
    CHECK(!fire(SM_LOOP_HIST) && keep() == (size_t)len);
    len = 0; // 長清單：每項格式相同
    for (int i = 0; i < 800; i++) put("%d. Check the file src/mod%u/part%u.c and update the handler for case %u\n", i + 1, rnd() % 90, rnd() % 900, rnd() % 9000);
    tokenize();
    CHECK(!fire(SM_LOOP_HIST) && keep() == (size_t)len);
    len = 0; // 同一段程式碼原樣貼三次
    words(300);
    const int a = len;
    words(500);
    const int b = len;
    for (int i = 0; i < 2; i++) { words(100); put("%.*s", b - a, txt + a); }
    words(300); tokenize();
    CHECK(!fire(SM_LOOP_HIST) && keep() == (size_t)len);
    len = 0; // 十六進位表
    for (int i = 0; i < 400; i++) { put("%08x:", i * 16); for (int k = 0; k < 16; k++) put(" %02x", rnd() & 255); put("\n"); }
    tokenize();
    CHECK(!fire(SM_LOOP_HIST) && keep() == (size_t)len);
    len = 0; // 猶豫但有進展：固定的句子之間都有新內容
    for (int i = 0; i < 500; i++) { put("Wait, let me reconsider. Actually, maybe not.\n"); words(15); }
    tokenize();
    CHECK(!fire(SM_LOOP_HIST) && keep() == (size_t)len);
    len = 0; loop(100); tokenize(); // 太短
    CHECK(nt < 1024 && !fire(SM_LOOP_HIST) && keep() == (size_t)len);
}

static void test_cut(void) {
    len = 0; words(900);
    put("So the command is ready.\n");
    const int a = len;
    loop(3000); tokenize();
    const int f = fire(80);
    CHECK(f > 1024 && f < 3200);
    const size_t k = keep();
    CHECK(k == (size_t)a - 1); // 剛好到迴圈前（結尾的換行不留）
    // 觸發之後的內容不影響切點：停在觸發點、加上收尾句、跑到上限都一樣
    len = end[f - 1];
    put("\n\nI have thought about this long enough; time to give my answer.");
    tokenize();
    CHECK(keep() == k);
    // 剪過的再剪一次不變
    len = (int)k; tokenize();
    CHECK(keep() == k);

    len = 0; loop(3000); tokenize(); // 一開始就在迴圈裡：留第一行，不是空的
    CHECK(keep() == strlen("Let me run this."));
    len = 0; put("\n\n"); loop(3000); tokenize();
    CHECK(keep() == 2 + strlen("Let me run this."));
    len = 0; put("Now I see: "); loop(3000); tokenize(); // 從第一行的中間開始重複：留完整的一行，不是半句
    CHECK(keep() == strlen("Now I see: Let me run this."));
    len = 0; for (int i = 0; i < 6000; i++) put("嗯，"); // 沒有換行、多位元組字元（這裡一個位元組一個 token）
    tokenize();
    const size_t z = keep();
    CHECK(z > 0 && z <= 64 && z % 3 == 0);
}

// 重複很多、但每隔幾行就有新內容的思考：new = 每次插入幾個新的詞
static void mixed(int new) {
    len = 0; words(600);
    for (int i = 0; i < 40; i++) { loop(24); words(new); }
    tokenize();
}
static void test_hist_threshold(void) {
    mixed(29); // 最高比例在 70～77%：自然結束的思考，歷史端不剪
    CHECK(fire(70) && !fire(77) && keep() == (size_t)len);
    mixed(17); // 到 80%：停在觸發點、加上收尾句，歷史端認得出
    const int f = fire(SM_LOOP_LIVE);
    CHECK(f);
    if (!f) return;
    len = end[f - 1];
    put("\n\nI have thought about this long enough; time to give my answer.");
    tokenize();
    CHECK(keep() < (size_t)len);
}

// 剪過之後下一輪從哪裡接：照引擎的順序（restore → 檢查點 → 生成 → 收尾後從 prompt + 已生成重新 prefill）跑一遍快照的 metadata
static void snap(sm_host *h, sm_slot_meta *S, int pos, bool exact, int nlive) {
    const int i = sm_snap_place(S, pos, exact, true, sm_snap_cap(true, nlive));
    if (i < 0) return;
    if (i == S->nsnap) S->nsnap++;
    sm_snap_set(h, S, i, pos, exact, true, NULL, 0);
}
static int turn(sm_host *h, sm_slot_meta *S, int common, int np, int nlive) { // 回傳從哪裡接
    for (int i; (i = sm_snap_after(S, common)) >= 0;) sm_snap_rm(S, i);
    const int b = sm_snap_best(S, common, np, S->tag), start = b < 0 ? 0 : S->snaps[b].pos;
    S->kvlen = start;
    sm_slot_base(S, common, start, np, false);
    int ck[SM_PF_CKS], pa[8], pin[SM_PF_PINS], npin;
    const int n = sm_pf_plan(start, start, np, SM_CK, NULL, 0, NULL, 0, ck, pa, pin, &npin);
    for (int i = 0; i < n; i++) { S->kvlen = ck[i]; snap(h, S, ck[i], true, nlive); }
    S->kvlen = S->pos = np;
    snap(h, S, np, true, nlive);
    return start;
}
static void gen(sm_host *h, sm_slot_meta *S, int n, int nlive) { S->pos = S->kvlen += n; snap(h, S, S->kvlen, false, nlive); }
static void test_resume_after_trim(void) {
    int worst = 0;
    for (int cas = 0; cas < 4000; cas++) {
        sm_slot_meta S = {.live = true};
        sm_slot_meta *sv[1] = {&S};
        sm_host h = {.sv = sv, .nslots = 1};
        const int nlive = 1 + (int)(rnd() % 12);
        int np = 1000 + (int)(rnd() % 60000), common = 0;
        for (int t = 1; t < 8; t++) {
            S.tag = t;
            turn(&h, &S, common, np, nlive);
            const int th = 1100 + (int)(rnd() % 22000), kept = 5 + (int)(rnd() % 1000), ans = 20 + (int)(rnd() % 2000);
            gen(&h, &S, th, nlive);                      // 思考到觸發點
            turn(&h, &S, np + th, np + th + 16, nlive);  // 插入收尾，同一個請求接續
            gen(&h, &S, ans, nlive);
            if (rnd() & 1) for (int i; (i = sm_snap_shrink(&S, 2)) >= 0;) sm_snap_rm(&S, i); // 閒置時縮小
            const int np2 = np + kept + ans + 10 + (int)(rnd() % (rnd() & 1 ? 1500 : 40000)); // 下一輪：思考只剩 kept 個 token
            const int add = np - S.base; // 這一輪的 prompt 新增的部分
            const int start = sm_snap_best(&S, np + kept, np2, t + 1), from = start < 0 ? 0 : S.snaps[start].pos;
            CHECK(np - from <= (add > 16384 ? 4096 : add)); // 最多重算上一輪 prompt 新增的部分，太長時是結尾前的檢查點
            if (np - from > worst) worst = np - from;
            common = np + kept;
            np = np2;
        }
    }
    CHECK(worst <= 16384);
    printf("剪過之後下一輪最多重算上一個 prompt 的 %d 個 token\n", worst);
}

// 同上，加上選 slot（sm_par_pick → xs_copy → restore）：剪過之後的下一輪開新 slot 或接用原 slot 都可以，但不從很前面重算；
// 中間夾旁支（從 prompt 結尾前分岔）時，主線的下一輪也一樣
enum { NS = 6 };
static sm_slot_meta ps[NS];
static sm_host ph;
static int go(const int *c, int np, int tag, int *from) { // 選 slot、還原、算完 prompt；c[i]：slot i 與 prompt 的共同前綴。回傳 slot
    const int s = sm_par_pick(&ph, c, np, NULL, tag, 900, true, NULL, NULL);
    sm_slot_meta *S = &ps[s];
    const int common = S->live ? c[s] : 0;
    S->live = true;
    for (int i; (i = sm_snap_after(S, common)) >= 0;) sm_snap_rm(S, i);
    S->tag = tag;
    const int b = sm_snap_best(S, common, np, tag), have = b < 0 ? 0 : S->snaps[b].pos;
    int bs, bk;
    const int x = sm_xs_find(&ph, S, c, np, have, &bs, &bk), nlive = sm_slots_live(&ph);
    if (x) {
        S->nsnap = 0;
        S->kvlen = x;
        snap(&ph, S, x, true, nlive);
    }
    const int start = x ? x : have;
    S->kvlen = start;
    sm_slot_base(S, common, start, np, x > 0);
    int ck[SM_PF_CKS], pa[8], pin[SM_PF_PINS], npin;
    const int n = sm_pf_plan(start, start, np, SM_CK, NULL, 0, NULL, 0, ck, pa, pin, &npin);
    for (int i = 0; i < n; i++) { S->kvlen = ck[i]; snap(&ph, S, ck[i], true, nlive); }
    S->kvlen = S->pos = np;
    snap(&ph, S, np, true, nlive);
    *from = start;
    return s;
}
static int least(int a, int b) { return a < b ? a : b; }
static void test_pick_after_trim(void) {
    int worst = 0, moved = 0, stay = 0, side = 0;
    for (int cas = 0; cas < 4000; cas++) {
        sm_slot_meta *sv[NS];
        for (int i = 0; i < NS; i++) ps[i] = (sm_slot_meta){0}, sv[i] = &ps[i];
        ph = (sm_host){.sv = sv, .nslots = cas % 4 ? NS : 1 + cas / 4 % 2}; // 有時 slot 不夠：都在用過
        int lim[NS] = {0}; // slot i 與目前主線的共同前綴（不超過主線的長度）
        int np = 20000 + (int)(rnd() % 200000), from, prev = 0, tag = 0, add = np;
        for (int t = 0; t < 5; t++) {
            int s = go(lim, np, ++tag, &from);
            if (t) {
                CHECK(prev - from <= (add > 16384 ? 4096 : add + 2048)); // prev：上一輪的 prompt，add：它新增的部分
                if (prev - from > worst) worst = prev - from;
            }
            add = np - from;
            lim[s] = np;
            const int th = 1100 + (int)(rnd() % 22000), kept = 5 + (int)(rnd() % 1000), ans = 20 + (int)(rnd() % 2000), nlive = sm_slots_live(&ph);
            gen(&ph, &ps[s], th, nlive);
            turn(&ph, &ps[s], np + th, np + th + 16, nlive); // 收尾後同一個請求接續
            gen(&ph, &ps[s], ans, nlive);
            for (int k = (int)(rnd() % 3); k > 0; k--) { // 旁支：主線上一個 prompt 結尾前分岔
                for (int q = 0; q < NS; q++) if (ps[q].live && (rnd() & 1)) for (int i; (i = sm_snap_shrink(&ps[q], 2)) >= 0;) sm_snap_rm(&ps[q], i);
                const int cut = np - 1 - (int)(rnd() % 200);
                int c[NS];
                for (int q = 0; q < NS; q++) c[q] = least(lim[q], cut);
                int f;
                const int v = go(c, cut + 100 + (int)(rnd() % 300), ++tag, &f);
                side += v == s;
                lim[v] = cut;
            }
            for (int q = 0; q < NS; q++) if (ps[q].live) for (int i; (i = sm_snap_shrink(&ps[q], 2)) >= 0;) sm_snap_rm(&ps[q], i);
            if (lim[s] == np) lim[s] = np + kept; // 下一輪：思考只剩 kept 個 token
            const int c = sm_par_pick(&ph, lim, np + kept + ans + 100, NULL, tag, 900, true, NULL, NULL);
            if (c == s) stay++; else moved++;
            prev = np;
            np += kept + ans + 10 + (int)(rnd() % (rnd() & 1 ? 1500 : 40000));
        }
    }
    CHECK(moved && stay);
    printf("選 slot：剪過之後的下一輪換 slot %d 次、留在原 slot %d 次（旁支接用主線的 slot %d 次），最多重算上一個 prompt 的 %d 個 token\n", moved, stay, side, worst);
}

int main(void) {
    test_same_as_definition();
    test_no_false_alarm();
    test_cut();
    test_resume_after_trim();
    test_pick_after_trim();
    test_hist_threshold();
    fprintf(stderr, fails ? "%d FAILED\n" : "all ok\n", fails);
    return fails != 0;
}
