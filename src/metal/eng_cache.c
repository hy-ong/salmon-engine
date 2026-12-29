// 前綴快取：快照、別的 slot、SSD，與 prefill 的分段（單一對話與並發共用）。規則照 CUDA 後端（src/cuda/engine_cuda.c 的 snap_* / dc_* / xs_copy /
// restore / pf_plan / pf_range）。統一記憶體：狀態與 KV 直接用 CPU 指標讀寫。
#include "eng_metal.h"
#include "eng_util.h"
#include "gguf.h"
#include "sched_calc.h"
#include "ssd_index.h"
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <utime.h>

void sm_mc_commons(const sm_engine *e, const int32_t *prompt, int np, const bool *busy, int self, int *c) {
    for (int i = 0; i < e->nslots; i++) {
        const sm_mslot *S = e->slots[i];
        c[i] = !S->live || i == self || (busy && busy[i]) ? 0 : sm_mc_lcp(sm_mslot_toks(S), S->kvlen, prompt, np);
    }
}

// ================================================================ 快照（判定、份數、淘汰、挑選在 src/core/eng_slots.c 的 sm_snap_*）
static void snap_drop(sm_mslot *S, int i) {
    sm_buf_free(&S->snapb[i]);
    S->snaps[i] = S->snaps[--S->nsnap];
    S->snapb[i] = S->snapb[S->nsnap];
    S->snaps[S->nsnap] = (sm_snap_meta){0};
    S->snapb[S->nsnap] = (sm_buf){0};
}
void sm_mc_drop_after(sm_mslot *S, int common) {
    for (int i; (i = sm_snap_after(&S->meta, common)) >= 0;) snap_drop(S, i);
}
// own 不是 NULL：狀態已在 own 裡（取得所有權，成敗都不留給呼叫端）；NULL：複製目前的狀態
static void snap_put(sm_engine *e, sm_mslot *S, sm_buf *own, int pos, bool exact) {
    const int at = sm_snap_place(&S->meta, pos, exact, e->par_on, sm_snap_cap(e->par_on, sm_slots_live(&e->host)));
    if (at < 0) {
        if (own) sm_buf_free(own);
        return;
    }
    if (at == S->nsnap) {
        S->snaps[at] = (sm_snap_meta){0};
        S->snapb[at] = (sm_buf){0};
        if (!own && !sm_buf_new(e->E->g, SM_M_STBYTES, &S->snapb[at])) { fprintf(stderr, "[engine] 快照：配置失敗\n"); return; }
        S->nsnap++;
    }
    if (own) {
        sm_buf_free(&S->snapb[at]);
        S->snapb[at] = *own;
        *own = (sm_buf){0};
    } else memcpy(S->snapb[at].ptr, S->st.ptr, SM_M_STBYTES);
    sm_snap_set(&e->host, &S->meta, at, pos, exact, e->par_on, e->pin, e->npin);
}
void sm_mc_snap(sm_engine *e, sm_mslot *S) { snap_put(e, S, NULL, S->pos, S->exact == S->pos); }
static int snap_best(const sm_mslot *S, int np, int tag) { return sm_snap_best(&S->meta, INT_MAX, np, tag); }
void sm_mc_poison(sm_mslot *S) {
    sm_mc_drop_after(S, 0);
    sm_mslot_reset(S);
    S->kvlen = 0;
    S->nf_bad = true;
    fprintf(stderr, "[engine] slot %d：logits 有 NaN / inf 或 GPU 執行失敗，狀態與快照丟掉\n", S->id);
}

// ================================================================ SSD（<token 雜湊>_<指紋>_<長度>.smc：檔頭、token、遞迴狀態、每層的 K、V、rawk、kblk）
typedef struct { char magic[4]; uint32_t len, fp, pad; uint64_t hash; } smc_hdr;
bool sm_mc_open(sm_engine *e, char *err, size_t errlen) {
    if (sm_dc_gguf_id(e->E->m->gg, e->fp_model, sizeof e->fp_model)) { snprintf(err, errlen, "SSD 快取指紋：讀 GGUF 檔頭失敗"); return false; }
    return true;
}
static uint32_t dc_fp(const sm_engine *e) { // 狀態由模型與 prefill 的算法決定；算法改了要換這個字串
    char s[256];
    snprintf(s, sizeof s, "salmon-metal-1|pf=mm|%s", e->fp_model);
    return sm_dc_fp(s);
}
static void dc_add(sm_engine *e, int k, long long v) { sm_dc_add(e->dcs, k, v); }
static void dc_path(const sm_engine *e, const int32_t *t, int len, char *p, size_t n) {
    sm_dc_path(e->cache_dir, tok_hash(t, len), dc_fp(e), len, ".smc", p, n);
}
static void dc_trim(sm_engine *e) {
    const double lim = dc_lim(SM_M_CACHE_GB);
    char op[1400];
    double osz;
    while (sm_dc_trim1(e->cache_dir, ".smc", false, lim, op, sizeof op, &osz)) { // 讀回時 utime 會更新 mtime
        dc_add(e, SM_DC_DELETED, 1);
        fprintf(stderr, "[ssd] SSD 快取超過 %.0f GB：刪掉 %s\n", lim / 1e9, op);
    }
}
// 第 k 段：0 = K、1 = V、2 = rawk、3 = kblk。len 是 64 的倍數
static char *kv_part(const sm_mslot *S, int l, int k, int len, size_t *n, uint32_t *m) {
    const size_t off[4] = {sm_mkv_K(S->cap), sm_mkv_V(S->cap), sm_mkv_rawk(S->cap), sm_mkv_kblk(S->cap)}, per[4] = {1024, 1024, 256, 64};
    *n = (size_t)len * per[k];
    *m = k == 2 ? 0x7f80u : 0x7c00u;
    return (char *)S->kv[l].ptr + off[k];
}
// 快照 i 寫成檔案；true = SSD 現在有這個檔
static bool dc_write(sm_engine *e, sm_mslot *S, int i, bool ev) {
    const sm_snap_meta *n = &S->snaps[i];
    const int len = n->pos;
    if (!e->cache_dir[0] || len < 256 || !sm_snap_cross(n) || len > S->kvlen) return false;
    const double t0 = sm_now(), fb = (double)SM_M_STBYTES + (double)len * (SM_M_NATT * SM_M_KVTOK + 4);
    const char *why = NULL;
    if (fb > dc_lim(SM_M_CACHE_GB)) why = "檔案超過 SSD 快取上限";
    char path[1400], tmp[1500];
    dc_path(e, sm_mslot_toks(S), len, path, sizeof path);
    if (!why && !access(path, F_OK)) return true;
    snprintf(tmp, sizeof tmp, "%s.tmp", path);
    if (!why) {
        FILE *fo = fopen(tmp, "wb");
        if (!fo) why = "開不了暫存檔";
        else {
            const smc_hdr hd = {{'S', 'M', 'C', '1'}, (uint32_t)len, dc_fp(e), 0, tok_hash(sm_mslot_toks(S), len)};
            if (!finite32(S->snapb[i].ptr, SM_M_STBYTES)) why = "狀態有非有限值";
            else if (fwrite(&hd, sizeof hd, 1, fo) != 1 || fwrite(sm_mslot_toks(S), 4, (size_t)len, fo) != (size_t)len ||
                     fwrite(S->snapb[i].ptr, 1, SM_M_STBYTES, fo) != SM_M_STBYTES) why = "寫檔失敗";
            for (int l = 0; l < SM_M_NATT && !why; l++)
                for (int k = 0; k < 4 && !why; k++) {
                    size_t b;
                    uint32_t m;
                    const char *p = kv_part(S, l, k, len, &b, &m);
                    if (!finite16(p, b, m)) why = "KV 有非有限值";
                    else if (fwrite(p, 1, b, fo) != b) why = "寫檔失敗";
                }
            if (fclose(fo) && !why) why = "寫檔失敗";
            if (!why && rename(tmp, path)) why = "改名失敗";
            if (why) unlink(tmp);
        }
    }
    if (why) {
        dc_add(e, SM_DC_WRITE_FAILED, 1);
        fprintf(stderr, "[ssd] 寫入失敗（%s slot %d）：%d 個 token：%s\n", ev ? "釋放" : "persist", S->id, len, why);
        return false;
    }
    dc_add(e, SM_DC_WRITTEN, 1);
    dc_add(e, SM_DC_WRITE_BYTES, (long long)fb);
    fprintf(stderr, "[ssd] 寫入（%s slot %d）：%d 個 token，%.2f GB，%.0f ms\n", ev ? "釋放" : "persist", S->id, len, fb / 1e9, (sm_now() - t0) * 1e3);
    dc_trim(e);
    return true;
}
// S 第 k 份快照的狀態，別的 slot 有同一段前綴、更後面的（sm_xs_cover）：不寫檔
static bool covered(sm_engine *e, const sm_mslot *S, int k) {
    const int pos = S->snaps[k].pos;
    int c[SM_PAR_MAX];
    sm_mc_commons(e, sm_mslot_toks(S), pos, NULL, S->id, c);
    const int by = e->cache_dir[0] ? sm_xs_cover(&e->host, &S->meta, c, pos, 0) : -1;
    if (by < 0) return false;
    dc_add(e, SM_DC_EVICT_COVERED, 1);
    fprintf(stderr, "[ssd] 不寫（釋放 slot %d）：%d 個 token 的狀態，slot %d 有同一段前綴、更後面的狀態\n", S->id, pos, by);
    return true;
}
bool sm_mc_evict(sm_engine *e, sm_mslot *S) {
    const int k = S->live && !S->bad ? sm_snap_keep(&S->meta, S->kvlen) : -1;
    int b = S->live && !S->bad ? sm_snap_base(&S->meta) : -1; // 主線的接續點：另外寫一個檔；與最長的相近時只寫這個
    if (b >= 0 && S->snaps[b].pos < evict_min()) b = -1;
    const bool near = sm_snap_near(&S->meta, b);
    bool ok = !near && k >= 0 && S->snaps[k].pos >= evict_min() && (covered(e, S, k) || dc_write(e, S, k, true));
    if (b >= 0 && (covered(e, S, b) || dc_write(e, S, b, true)) && near) ok = true;
    if (!ok && e->cache_dir[0] && S->live && S->kvlen > 0) dc_add(e, SM_DC_EVICT_UNSAVED, 1);
    return ok;
}
// 最長的檔（min_len < len ≤ np − 1、64 的倍數）：回傳長度，0 = 沒有
static int dc_find(const sm_engine *e, const int32_t *prompt, int np, int min_len, char *bp, size_t nbp) {
    const int best = sm_dc_find(e->cache_dir, ".smc", dc_fp(e), prompt, np, min_len, bp, nbp);
    return best > 0 ? best : 0;
}
static int dc_load(sm_engine *e, sm_mslot *S, const int32_t *prompt, int np, int have) {
    const double t0 = sm_now();
    char bp[1400] = "";
    const int len = dc_find(e, prompt, np, have, bp, sizeof bp);
    if (!len) { dc_add(e, SM_DC_READ_MISSES, 1); return 0; }
    const char *why = NULL;
    bool dirty = false; // slot 的狀態已經被蓋掉
    smc_hdr hd;
    FILE *fi = fopen(bp, "rb");
    int32_t *tk = malloc((size_t)len * 4);
    if (!fi || !tk) why = "開不了檔";
    else if (fread(&hd, sizeof hd, 1, fi) != 1 || memcmp(hd.magic, "SMC1", 4) || hd.len != (uint32_t)len || hd.fp != dc_fp(e)) why = "檔頭不對";
    else if (fread(tk, 4, (size_t)len, fi) != (size_t)len || memcmp(tk, prompt, (size_t)len * 4)) why = "token 與 prompt 不同";
    else if (!sm_mslot_reserve(e->E, S, len)) why = "配置 KV 失敗";
    else {
        dirty = true;
        if (fread(S->st.ptr, 1, SM_M_STBYTES, fi) != SM_M_STBYTES || !finite32(S->st.ptr, SM_M_STBYTES)) why = "狀態讀取失敗或有非有限值";
        for (int l = 0; l < SM_M_NATT && !why; l++)
            for (int k = 0; k < 4 && !why; k++) {
                size_t b;
                uint32_t m;
                char *p = kv_part(S, l, k, len, &b, &m);
                if (fread(p, 1, b, fi) != b || !finite16(p, b, m)) why = "KV 讀取失敗或有非有限值";
            }
    }
    free(tk);
    if (fi) fclose(fi);
    if (why) {
        dc_add(e, SM_DC_READ_FAILED, 1);
        fprintf(stderr, "[ssd] 讀回失敗（slot %d）：%s：%s\n", S->id, bp, why);
        if (dirty) { sm_mc_drop_after(S, 0); sm_mslot_reset(S); S->kvlen = 0; }
        return 0;
    }
    sm_mc_drop_after(S, 0);
    memcpy(sm_mslot_toks(S), prompt, (size_t)len * 4);
    S->pos = S->kvlen = S->exact = len;
    S->bad = false;
    sm_mc_snap(e, S);
    utime(bp, NULL);
    const double gb = (double)SM_M_STBYTES + (double)len * (SM_M_NATT * SM_M_KVTOK + 4);
    dc_add(e, SM_DC_READ_HITS, 1);
    dc_add(e, SM_DC_READ_TOKENS, len);
    dc_add(e, SM_DC_READ_BYTES, (long long)gb);
    fprintf(stderr, "[ssd] 讀回（slot %d）：%d 個 token（原本已有 %d，prompt %d），%.2f GB，%.0f ms\n", S->id, len, have, np, gb / 1e9, (sm_now() - t0) * 1e3);
    return len;
}

// ================================================================ 還原
// 別的 slot 裡能用的最長快照（位置 > have）
static int xs_find(const sm_engine *e, const sm_mslot *S, const int32_t *prompt, int np, int have, int *bs, int *bk) {
    int c[SM_PAR_MAX];
    sm_mc_commons(e, prompt, np, NULL, S->id, c);
    return sm_xs_find(&e->host, &S->meta, c, np, have, bs, bk);
}
static bool no_reuse(void) { return getenv("SALMON_NO_REUSE") || getenv("SALMON_NO_CACHE"); }
int sm_mc_restore(sm_engine *e, sm_mslot *S, const int32_t *prompt, int np, int tag, bool *cont) {
    *cont = false;
    e->xs_n = 0;
    for (int i = 0; i < np; i++)
        if (prompt[i] < 0 || prompt[i] >= SM_VOCAB) { sm_mfail("位置 %d：token %d 不是文字 token（Metal 後端不支援圖片）", i, prompt[i]); return -1; }
    if (!sm_mslot_alloc(e->E, S)) return -1;
    const int common = S->bad ? 0 : sm_mc_lcp(sm_mslot_toks(S), S->kvlen, prompt, np);
    if (e->cache_dir[0]) { // 超過共同前綴的狀態下面就丟掉：SSD 也沒有時記一筆
        const int k0 = sm_snap_keep_pos(&S->meta, S->kvlen), g = sm_snap_keep_pos(&S->meta, common);
        if (k0 - g >= evict_min()) {
            char path[1400];
            dc_path(e, sm_mslot_toks(S), k0, path, sizeof path);
            if (access(path, F_OK)) {
                dc_add(e, SM_DC_TAKEOVER_LOST, 1);
                fprintf(stderr, "[ssd] slot %d 換 prompt：原本 %d 個 token 的狀態與新 prompt 共同 %d 個，SSD 沒有這個檔\n", S->id, k0, common);
            }
        }
    }
    sm_mc_drop_after(S, common);
    const bool nr = no_reuse();
    int b = nr ? -1 : snap_best(S, np, tag), have = b >= 0 ? S->snaps[b].pos : 0;
    bool ext = false; // 狀態是從別的 slot 或 SSD 來的
    if (!nr && e->par_on) {
        int bs = -1, bk = -1;
        const int x = xs_find(e, S, prompt, np, have, &bs, &bk);
        if (x) {
            sm_mc_drop_after(S, 0);
            if (!sm_mslot_copy_at(e->E, S, e->slots[bs], &e->slots[bs]->snapb[bk], x)) return -1;
            S->exact = x;
            sm_mc_snap(e, S);
            e->xs_n = x;
            ext = true;
            b = snap_best(S, np, tag);
            have = x;
        }
    }
    if (!nr && e->cache_dir[0]) {
        if (have < np / 2) {
            if (dc_load(e, S, prompt, np, have)) { have = S->pos; ext = true; }
            b = snap_best(S, np, tag); // 讀回失敗時快照可能已丟掉
        } else if (have < np - 1 && dc_find(e, prompt, np, have, NULL, 0)) dc_add(e, SM_DC_NOT_READ, 1);
    }
    if (b >= 0) {
        const sm_snap_meta *n = &S->snaps[b];
        *cont = sm_snap_cont(n, np, tag) && !sm_snap_cross(n);
        memcpy(S->st.ptr, S->snapb[b].ptr, SM_M_STBYTES);
        S->pos = S->kvlen = n->pos;
        S->exact = n->exact ? n->pos : -1;
        S->bad = false;
        sm_slot_base(&S->meta, common, S->pos, np, ext);
        return S->pos;
    }
    sm_mslot_reset(S);
    S->kvlen = 0;
    sm_slot_base(&S->meta, common, 0, np, ext);
    return 0;
}
int sm_mc_ssd(sm_engine *e, const int32_t *prompt, int np, int have) { return e->cache_dir[0] && have < np / 2 ? dc_find(e, prompt, np, have, NULL, 0) : 0; }
int sm_mc_have(sm_engine *e, int sid, const int32_t *prompt, int np) {
    if (!e || sid < 0 || sid >= e->nslots || np <= 1 || no_reuse()) return 0;
    const sm_mslot *S = e->slots[sid];
    int have = 0, bs, bk;
    if (S->live && !S->bad) {
        const int b = sm_snap_best(&S->meta, sm_mc_lcp(sm_mslot_toks(S), S->kvlen, prompt, np), np, S->tag);
        if (b >= 0) have = S->snaps[b].pos;
    }
    const int x = xs_find(e, S, prompt, np, have, &bs, &bk);
    if (x) have = x;
    const int f = sm_mc_ssd(e, prompt, np, have);
    return f ? f : have;
}

// ================================================================ prefill 分段
int sm_mc_plan(sm_engine *e, int start, int np, int *out) {
    return sm_pf_plan(start, start, np, SM_M_CK, e->persist, e->npersist, e->snapat, e->npin_at, out, e->persist_a, e->pin, &e->npin);
}
void sm_mc_ck(sm_engine *e, sm_mslot *S, sm_buf *own, int pos, bool exact) {
    if (S->kvlen < pos) S->kvlen = pos;
    snap_put(e, S, own, pos, exact);
    for (int p = 0; p < e->npersist; p++)
        if (e->persist_a[p] == pos)
            for (int k = 0; k < S->nsnap; k++) if (S->snaps[k].pos == pos && sm_snap_cross(&S->snaps[k])) dc_write(e, S, k, false);
}
bool sm_mc_prefill(sm_engine *e, sm_mslot *S, const int32_t *prompt, int end, const int *ck, int nck, bool last_lg, double *gpu_ms) {
    sm_meng *E = e->E;
    int ci = 0;
    while (ci < nck && ck[ci] <= S->pos) ci++;
    while (S->pos < end) {
        const int p0 = S->pos;
        int n = end - p0 < E->tmax ? end - p0 : E->tmax;
        sm_buf mb[SM_M_MIDS] = {0};
        sm_mseq q = {.s = S, .tok = prompt + p0};
        for (int k = ci; k < nck && ck[k] < p0 + n; k++) {
            // 段中檢查點由 GPU 順便存；份數滿了或配置不到就在那裡切段
            if (q.nmid == SM_M_MIDS || !sm_buf_new(E->g, SM_M_STBYTES, &mb[q.nmid])) { n = ck[k] - p0; break; }
            q.mid[q.nmid] = ck[k] - p0;
            q.midst[q.nmid] = &mb[q.nmid];
            q.nmid++;
        }
        q.n = n;
        const bool ex = S->exact == p0;
        const bool ok = sm_meng_fwd(E, &q, 1, SM_MF_PF | (last_lg && p0 + n == end ? SM_MF_LAST : 0));
        if (ok && gpu_ms) *gpu_ms += E->last_ms;
        if (!ok || S->bad) {
            for (int k = 0; k < q.nmid; k++) sm_buf_free(&mb[k]);
            if (S->bad) sm_mc_poison(S);
            return ok ? sm_mfail("prefill 的結果有 NaN / inf") : false;
        }
        for (int k = 0; k < q.nmid; k++) sm_mc_ck(e, S, &mb[k], p0 + q.mid[k], ex);
        ci += q.nmid;
        for (; ci < nck && ck[ci] <= S->pos; ci++)
            if (ck[ci] == S->pos) sm_mc_ck(e, S, NULL, S->pos, S->exact == S->pos);
        if (S->kvlen < S->pos) S->kvlen = S->pos;
    }
    return true;
}
