// CUDA engine：分頁的 KV cache（W5）。所有 slot 共用一個頁池；一頁 = 64 個 token × 10 個 attention 層（排列見 kops.h 的 kops_kv，
// K / V 是 FP16）。每個 slot 一份頁表（host 的頁號 pg、pinned 的位址鏡像 pt_h、裝置的 pt_d；kernel 讀 pt_d），頁有 refcount：
//   - 前綴共用（eng_kv_share）：別的 slot 的頁直接掛進來（refcount + 1），不複製
//   - 要寫之前（eng_kv_own / eng_kv_reserve）：沒有頁就配一頁；頁是共用的就先複製一份（copy-on-write）再寫
// 頁表的容量固定（kv_cap_max），頁表位址在 slot 的一生中不變：KV 長大不必重新 capture graph。
// 頁池以 chunk（E_KV_CHUNK 頁）為單位向 sm_dbuf 配置，整個 chunk 都空了才放回（eng_kv_gc）。每個 slot 從自己的 chunk 配頁
// （用完再拿一個全空的）：各 slot 的頁不會交錯在同一個 chunk，slot 放掉時它的 chunk 就能放回（共用出去的頁除外）；
// 全域的空頁堆疊會讓並發 decode 的頁交錯，放掉 slot 之後 chunk 還被別的 slot 佔著，頁池只增不減、佔用比算出來的多。
#include "eng_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define fail eng_fail
#define CU(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) return fail("%s:%d %s：%s", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); } while (0)

enum { E_KV_CHUNK = 8 }; // 一個 chunk 幾頁（512 個 token，約 12 MB；≤ 32：空頁是位元遮罩）
#define CH_ALL ((uint32_t)((1ull << E_KV_CHUNK) - 1))

struct eng_kvpool {
    size_t pb;          // 一頁的位元組（E_NATT × KOPS_KV_LBYTES）
    int npg;            // 頁數（配置著的 chunk 合計）
    uint64_t *addr;     // [ncap·E_KV_CHUNK] 裝置位址（第 c 個 chunk = 頁 c·E_KV_CHUNK …）
    int32_t *ref;       // [ncap·E_KV_CHUNK] refcount（0 = 空）
    int32_t *held;      // [ncap·E_KV_CHUNK] 其中 eng_kv_hold 的
    int nheld;          // held 的合計
    sm_dbuf *ch;        // [ncap] chunk（dev = NULL：放回了）
    uint32_t *chfree;   // [ncap] 空頁（位元 k = 第 k 頁）
    int *chown;         // [ncap] 正在從這個 chunk 配頁的 slot（−1 = 沒有）
    int nch, ncap;
};

static int npt_of(const eng *E) { return (E->max_ctx + E_TMAX + E_KV_ALIGN - 1) / E_KV_ALIGN * E_KV_ALIGN / KOPS_KV_PAGE; } // = kv_cap_max / 64

bool eng_kv_open(eng *E) {
    eng_kvpool *P = calloc(1, sizeof *P);
    if (!P) return fail("KV 頁池");
    P->pb = (size_t)E_NATT * KOPS_KV_LBYTES;
    E->kvp = P;
    return true;
}
void eng_kv_close(eng *E) {
    eng_kvpool *P = E->kvp;
    if (!P) return;
    for (int c = 0; c < P->nch; c++) sm_dbuf_free(E->g, &P->ch[c]);
    free(P->addr); free(P->ref); free(P->held); free(P->ch); free(P->chfree); free(P->chown);
    free(P);
    E->kvp = NULL;
}
size_t eng_kv_page_bytes(const eng *E) { return E->kvp->pb; }

// 加一個 chunk（先用放回過的 chunk 位置）；回傳 chunk 編號，−1 = 失敗
static int grow(eng *E) {
    eng_kvpool *P = E->kvp;
    int c = 0;
    while (c < P->nch && P->ch[c].dev) c++;
    if (c == P->ncap) {
        const int n = P->ncap ? 2 * P->ncap : 64;
        sm_dbuf *ch = realloc(P->ch, sizeof *ch * (size_t)n);
        if (ch) P->ch = ch;
        uint32_t *cf = realloc(P->chfree, sizeof *cf * (size_t)n);
        if (cf) P->chfree = cf;
        int *co = realloc(P->chown, sizeof *co * (size_t)n);
        if (co) P->chown = co;
        uint64_t *ad = realloc(P->addr, sizeof *ad * (size_t)n * E_KV_CHUNK);
        if (ad) P->addr = ad;
        int32_t *rf = realloc(P->ref, sizeof *rf * (size_t)n * E_KV_CHUNK);
        if (rf) P->ref = rf;
        int32_t *hd = realloc(P->held, sizeof *hd * (size_t)n * E_KV_CHUNK);
        if (hd) P->held = hd;
        if (!ch || !cf || !co || !ad || !rf || !hd) { fail("KV 頁池：記憶體不夠"); return -1; }
        P->ncap = n;
    }
    if (c == P->nch) { memset(&P->ch[c], 0, sizeof P->ch[c]); P->nch++; }
    if (!sm_dbuf_new(E->g, P->pb * E_KV_CHUNK, &P->ch[c])) { fail("KV 頁池 +%.0f MB：%s", P->pb * E_KV_CHUNK / 1e6, sm_gpu_error()); return -1; }
    for (int k = 0; k < E_KV_CHUNK; k++) {
        P->addr[c * E_KV_CHUNK + k] = (uint64_t)(uintptr_t)((char *)P->ch[c].dev + (size_t)k * P->pb);
        P->ref[c * E_KV_CHUNK + k] = P->held[c * E_KV_CHUNK + k] = 0;
    }
    P->chfree[c] = CH_ALL;
    P->chown[c] = -1;
    P->npg += E_KV_CHUNK;
    return c;
}
// s 要一頁：從 s 的 chunk 拿（低位的頁先用）；用完了換一個全空、沒有人在用的 chunk（沒有就配一個）
static int pg_get(eng *E, eng_slot *s) {
    eng_kvpool *P = E->kvp;
    int c = s->kch;
    if (c < 0 || !P->chfree[c]) {
        if (c >= 0) P->chown[c] = -1;
        c = -1;
        for (int k = 0; k < P->nch && c < 0; k++) if (P->ch[k].dev && P->chown[k] < 0 && P->chfree[k] == CH_ALL) c = k;
        if (c < 0 && (c = grow(E)) < 0) { s->kch = -1; return -1; }
        P->chown[c] = s->id;
        s->kch = c;
    }
    const int k = __builtin_ctz(P->chfree[c]);
    P->chfree[c] &= ~(1u << k);
    const int i = c * E_KV_CHUNK + k;
    P->ref[i] = 1;
    return i;
}
static void pg_put(eng *E, int i) {
    eng_kvpool *P = E->kvp;
    if (--P->ref[i] > 0) return;
    P->chfree[i / E_KV_CHUNK] |= 1u << (i % E_KV_CHUNK);
}
// 全空、沒有 slot 在用的 chunk 放回（呼叫前用到那些頁的 kernel 都要已經結束）
void eng_kv_gc(eng *E) {
    eng_kvpool *P = E->kvp;
    if (!P) return;
    for (int c = 0; c < P->nch; c++) {
        if (!P->ch[c].dev || P->chown[c] >= 0 || P->chfree[c] != CH_ALL) continue;
        sm_dbuf_free(E->g, &P->ch[c]);
        P->npg -= E_KV_CHUNK;
    }
}

// ---------------------------------------------------------------- slot 的頁表
bool eng_kv_slot_new(eng *E, eng_slot *s) {
    const int npt = npt_of(E);
    if (s->pg) return true;
    s->pg = malloc(sizeof(int32_t) * (size_t)npt);
    if (!s->pg) return fail("slot %d 頁表", s->id);
    for (int i = 0; i < npt; i++) s->pg[i] = -1;
    CU(cudaMallocHost((void **)&s->pt_h, sizeof(uint64_t) * (size_t)npt));
    memset(s->pt_h, 0, sizeof(uint64_t) * (size_t)npt);
    if (!sm_dbuf_new(E->g, sizeof(uint64_t) * (size_t)npt, &s->ptb)) return fail("slot %d 頁表：%s", s->id, sm_gpu_error());
    s->pt_d = s->ptb.dev;
    CU(cudaMemsetAsync(s->pt_d, 0, sizeof(uint64_t) * (size_t)npt, E->s)); // E->s 是 non-blocking：放在 legacy stream 的話與之後的 pt_up 沒有先後
    s->npg = 0;
    s->kvcap = 0;
    s->kch = -1;
    s->kvp = E->kvp;
    for (int a = 0; a < E_NATT; a++) s->kvl[a] = (kops_kv){s->pt_d, a * KOPS_KV_LBYTES, npt * KOPS_KV_PAGE};
    return true;
}
void eng_kv_slot_del(eng *E, eng_slot *s) {
    if (!s->pg) return;
    if (s->npg) cudaStreamSynchronize(E->s);
    for (int i = 0; i < s->npg; i++) if (s->pg[i] >= 0) pg_put(E, s->pg[i]);
    if (s->kch >= 0 && E->kvp->chown[s->kch] == s->id) E->kvp->chown[s->kch] = -1;
    s->kch = -1;
    free(s->pg);
    s->pg = NULL;
    if (s->pt_h) cudaFreeHost(s->pt_h);
    s->pt_h = NULL;
    sm_dbuf_free(E->g, &s->ptb);
    s->pt_d = NULL;
    s->npg = s->kvcap = 0;
    memset(s->kvl, 0, sizeof s->kvl);
    eng_kv_gc(E);
}
// 頁表的 [i0, i1) 上傳到裝置（pinned 鏡像，非同步、照 stream 的順序）
static bool pt_up(eng *E, eng_slot *s, int i0, int i1) {
    if (i1 <= i0) return true;
    for (int i = i0; i < i1; i++) s->pt_h[i] = s->pg[i] >= 0 ? E->kvp->addr[s->pg[i]] : 0;
    CU(cudaMemcpyAsync(s->pt_d + i0, s->pt_h + i0, sizeof(uint64_t) * (size_t)(i1 - i0), cudaMemcpyHostToDevice, E->s));
    return true;
}

// [from, to) 的頁配置好、而且只屬於 s：沒有頁就配一頁；共用的頁（refcount > 1）先複製一份（from 在頁中間時要保留前段；
// 整頁都會重寫時不必複製）。頁表的前 npg 頁一直是連續配置的（中間沒有洞）
bool eng_kv_own(eng *E, eng_slot *s, int from, int to) {
    eng_kvpool *P = E->kvp;
    if (to > npt_of(E) * KOPS_KV_PAGE) return fail("context 超過上限 %d", E->max_ctx);
    if (from < 0) from = 0;
    const int i0 = from / KOPS_KV_PAGE, i1 = (to + KOPS_KV_PAGE - 1) / KOPS_KV_PAGE;
    int lo = i1, hi = i0;
    bool synced = false;
    for (int i = 0; i < i1; i++) {
        if (i < s->npg && (i < i0 || P->ref[s->pg[i]] == 1)) continue;
        const int n = pg_get(E, s);
        if (n < 0) { pt_up(E, s, lo, hi); return false; }
        if (i < s->npg) { // 共用的頁：換成自己的一份
            if (!synced) { CU(cudaStreamSynchronize(E->s)); synced = true; } // 之前送出的 kernel 讀的是舊頁表
            const int o = s->pg[i];
            if (from > i * KOPS_KV_PAGE) CU(cudaMemcpyAsync((void *)(uintptr_t)P->addr[n], (const void *)(uintptr_t)P->addr[o], P->pb, cudaMemcpyDeviceToDevice, E->s));
            pg_put(E, o);
        }
        s->pg[i] = n;
        if (i >= s->npg) s->npg = i + 1;
        if (i < lo) lo = i;
        if (i + 1 > hi) hi = i + 1;
    }
    s->kvcap = s->npg * KOPS_KV_PAGE;
    return pt_up(E, s, lo, hi);
}
// 寫位置 [s->pos, need) 之前：同 eng_kv_own(s->pos, need)
bool eng_kv_reserve(eng *E, eng_slot *s, int need) {
    if (need > E->max_ctx + E_TMAX) return fail("context 超過上限 %d", E->max_ctx);
    if (need <= s->kvcap) { // 常見的情形：頁都有了，只看要寫的那幾頁是不是共用的
        bool sh = false;
        for (int i = s->pos / KOPS_KV_PAGE; i < (need + KOPS_KV_PAGE - 1) / KOPS_KV_PAGE; i++) sh |= E->kvp->ref[s->pg[i]] > 1;
        if (!sh) return true;
    }
    return eng_kv_own(E, s, s->pos, need);
}
// d 的 [0, upto) 改成 src 的同一份：整頁共用（refcount + 1），最後不滿的一頁複製
bool eng_kv_share(eng *E, eng_slot *d, const eng_slot *src, int upto) {
    eng_kvpool *P = E->kvp;
    const int nf = upto / KOPS_KV_PAGE, np = (upto + KOPS_KV_PAGE - 1) / KOPS_KV_PAGE;
    if (np > src->npg) return fail("前綴共用：slot %d 只有 %d 頁（要 %d）", src->id, src->npg, np);
    CU(cudaStreamSynchronize(E->s)); // d 之前送出的 kernel 讀的是舊頁表
    for (int i = 0; i < nf; i++) {
        if (i < d->npg && d->pg[i] == src->pg[i]) continue;
        P->ref[src->pg[i]]++;
        if (i < d->npg) pg_put(E, d->pg[i]);
        d->pg[i] = src->pg[i];
        if (i >= d->npg) d->npg = i + 1;
    }
    if (np > nf) { // 不滿的一頁：自己的一份，複製整頁
        if (nf < d->npg && d->pg[nf] != src->pg[nf] && P->ref[d->pg[nf]] == 1) {
            // 已經是自己的頁：直接蓋
        } else {
            const int n = pg_get(E, d);
            if (n < 0) return false;
            if (nf < d->npg) pg_put(E, d->pg[nf]);
            d->pg[nf] = n;
            if (nf >= d->npg) d->npg = nf + 1;
        }
        CU(cudaMemcpyAsync((void *)(uintptr_t)P->addr[d->pg[nf]], (const void *)(uintptr_t)P->addr[src->pg[nf]], P->pb, cudaMemcpyDeviceToDevice, E->s));
    }
    d->kvcap = d->npg * KOPS_KV_PAGE;
    return pt_up(E, d, 0, np);
}
// 放掉位置 ≥ keep 的頁（keep 往上對齊到頁）
void eng_kv_drop(eng *E, eng_slot *s, int keep) {
    const int k = (keep + KOPS_KV_PAGE - 1) / KOPS_KV_PAGE;
    if (k >= s->npg) return;
    cudaStreamSynchronize(E->s);
    for (int i = k; i < s->npg; i++) { pg_put(E, s->pg[i]); s->pg[i] = -1; }
    const int old = s->npg;
    s->npg = k;
    s->kvcap = k * KOPS_KV_PAGE;
    pt_up(E, s, k, old);
    cudaStreamSynchronize(E->s);
    eng_kv_gc(E);
}
// s 佔的 KV（共用的頁依 refcount 分攤；s 正在用的 chunk 裡還空著的頁也算 s 的）
size_t eng_kv_bytes(const eng_slot *s) {
    double b = 0;
    for (int i = 0; i < s->npg; i++) b += (double)s->kvp->pb / s->kvp->ref[s->pg[i]];
    if (s->pg && s->kch >= 0) b += (double)s->kvp->pb * __builtin_popcount(s->kvp->chfree[s->kch]);
    return (size_t)b + s->ptb.size;
}
// 第 i 頁的裝置位址（SSD 快取逐頁讀寫用；i < s->npg）
void *eng_kv_page(const eng *E, const eng_slot *s, int i) { return (void *)(uintptr_t)E->kvp->addr[s->pg[i]]; }

void eng_kv_hold(eng *E, const eng_slot *s, int np, int32_t *pgi, uint64_t *addr) {
    eng_kvpool *P = E->kvp;
    for (int i = 0; i < np; i++) {
        pgi[i] = s->pg[i];
        addr[i] = P->addr[pgi[i]];
        P->ref[pgi[i]]++;
        P->held[pgi[i]]++;
    }
    P->nheld += np;
}
void eng_kv_unhold(eng *E, const int32_t *pgi, int np) {
    for (int i = 0; i < np; i++) {
        E->kvp->held[pgi[i]]--;
        pg_put(E, pgi[i]);
    }
    E->kvp->nheld -= np;
}
void eng_kv_held(const eng *E, size_t *shared, size_t *excl) {
    const eng_kvpool *P = E->kvp;
    double sh = 0;
    size_t ex = 0;
    for (int c = 0; P->nheld && c < P->nch; c++) {
        if (!P->ch[c].dev) continue;
        for (int i = c * E_KV_CHUNK; i < (c + 1) * E_KV_CHUNK; i++) {
            if (!P->held[i]) continue;
            if (P->held[i] == P->ref[i]) ex += P->pb;
            else sh += (double)P->pb * P->held[i] / P->ref[i];
        }
    }
    *shared = (size_t)sh;
    *excl = ex;
}
