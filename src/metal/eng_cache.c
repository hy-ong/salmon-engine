// 前綴快取：快照、別的 slot、SSD，與 prefill 的分段（單一對話與並發共用）。規則照 CUDA 後端（src/cuda/engine_cuda.c 的 snap_* / dc_* / xs_copy /
// restore / pf_plan / pf_range）。統一記憶體：狀態與 KV 直接用 CPU 指標讀寫。
#include "eng_metal.h"
#include "gguf.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <utime.h>

static double env_f(const char *k, double d) { const char *v = getenv(k); return v && *v ? atof(v) : d; }
int sm_mc_lcp(const int32_t *a, int na, const int32_t *b, int nb) {
    const int n = na < nb ? na : nb;
    int i = 0;
    while (i < n && a[i] == b[i]) i++;
    return i;
}
bool sm_mc_cross(const sm_snap_meta *n) { return n->pos > 0 && n->exact && n->pos % SM_M_CK == 0; }
static bool sn_cont(const sm_snap_meta *n, int np, int tag) { return tag >= 0 && n->tag == tag && n->pos == np - 1; }
static bool sn_ok(const sm_snap_meta *n, int np, int tag) { return n->pos > 0 && n->pos <= np - 1 && (sm_mc_cross(n) || sn_cont(n, np, tag)); }

// ================================================================ 快照
static int snap_cap(const sm_engine *e) {
    if (!e->par_on) return SM_M_SNAPS;
    const char *v = getenv("SALMON_PAR_SNAPS");
    if (v) { const int c = atoi(v); return c < 1 ? 1 : c > SM_M_SNAPS ? SM_M_SNAPS : c; }
    int used = 0;
    for (int i = 0; i < e->nslots; i++) used += e->slots[i]->live;
    const int c = 24 / (used ? used : 1);
    return c < 4 ? 4 : c > SM_M_SNAPS ? SM_M_SNAPS : c;
}
static bool is_pin(const sm_engine *e, int pos) {
    for (int i = 0; i < e->npin; i++) if (e->pin[i] == pos) return true;
    return false;
}
static void snap_drop(sm_mslot *S, int i) {
    sm_buf_free(&S->snapb[i]);
    S->snaps[i] = S->snaps[--S->nsnap];
    S->snapb[i] = S->snapb[S->nsnap];
    S->snaps[S->nsnap] = (sm_snap_meta){0};
    S->snapb[S->nsnap] = (sm_buf){0};
}
void sm_mc_drop_after(sm_mslot *S, int common) {
    for (int i = S->nsnap - 1; i >= 0; i--) if (S->snaps[i].pos > common) snap_drop(S, i);
}
// own 不是 NULL：狀態已在 own 裡（取得所有權，成敗都不留給呼叫端）；NULL：複製目前的狀態
static void snap_put(sm_engine *e, sm_mslot *S, sm_buf *own, int pos, bool exact) {
    const bool cross = exact && pos % SM_M_CK == 0;
    int at = -1;
    if (pos <= 0 || S->bad || (!e->par_on && !cross)) goto no; // 非並發：只存跨請求能用的
    for (int i = 0; i < S->nsnap; i++)
        if (S->snaps[i].pos == pos) {
            if (sm_mc_cross(&S->snaps[i]) && !cross) goto no;
            at = i;
        }
    if (at < 0 && !cross)
        for (int i = 0; i < S->nsnap; i++) if (!sm_mc_cross(&S->snaps[i])) at = i;
    if (at < 0 && S->nsnap >= snap_cap(e)) { // 滿了：最舊的非 cross；否則最短、不是最長、沒 pin 的（同長取最舊）；再不行就忽略 pin
        int lon = 0;
        for (int i = 1; i < S->nsnap; i++) if (S->snaps[i].pos > S->snaps[lon].pos) lon = i;
        for (int i = 0; i < S->nsnap; i++)
            if (!sm_mc_cross(&S->snaps[i]) && (at < 0 || S->snaps[i].age < S->snaps[at].age)) at = i;
        for (int pass = 0; pass < 2 && at < 0; pass++)
            for (int i = 0; i < S->nsnap; i++) {
                if (i == lon || (!pass && S->snaps[i].pin)) continue;
                if (at < 0 || S->snaps[i].pos < S->snaps[at].pos || (S->snaps[i].pos == S->snaps[at].pos && S->snaps[i].age < S->snaps[at].age)) at = i;
            }
        if (at < 0) at = 0;
    }
    if (at < 0) {
        S->snaps[S->nsnap] = (sm_snap_meta){0};
        S->snapb[S->nsnap] = (sm_buf){0};
        if (!own && !sm_buf_new(e->E->g, SM_M_STBYTES, &S->snapb[S->nsnap])) { fprintf(stderr, "[engine] 快照：配置失敗\n"); return; }
        at = S->nsnap++;
    }
    sm_snap_meta *n = &S->snaps[at];
    if (own) {
        sm_buf_free(&S->snapb[at]);
        S->snapb[at] = *own;
        *own = (sm_buf){0};
    } else memcpy(S->snapb[at].ptr, S->st.ptr, SM_M_STBYTES);
    n->pos = pos;
    n->exact = exact;
    n->pin = is_pin(e, pos);
    n->tag = e->par_on ? S->tag : -1;
    n->age = ++e->clk;
    return;
no:
    if (own) sm_buf_free(own);
}
void sm_mc_snap(sm_engine *e, sm_mslot *S) { snap_put(e, S, NULL, S->pos, S->exact == S->pos); }
static int snap_best(const sm_mslot *S, int np, int tag) {
    int b = -1;
    for (int i = 0; i < S->nsnap; i++)
        if (sn_ok(&S->snaps[i], np, tag) && (b < 0 || S->snaps[i].pos > S->snaps[b].pos)) b = i;
    return b;
}
static int snap_keep(const sm_mslot *S, int lim) { // 位置 ≤ lim 最長的 cross 快照的編號，−1 = 沒有
    int k = -1;
    for (int i = 0; i < S->nsnap; i++)
        if (sm_mc_cross(&S->snaps[i]) && S->snaps[i].pos <= lim && (k < 0 || S->snaps[i].pos > S->snaps[k].pos)) k = i;
    return k;
}
void sm_mc_poison(sm_engine *e, sm_mslot *S) {
    sm_mc_drop_after(S, 0);
    sm_mslot_reset(S);
    S->kvlen = 0;
    if (S->id >= 0 && S->id < 64) e->nf_bad |= 1ull << S->id;
    fprintf(stderr, "[engine] slot %d：logits 有 NaN / inf 或 GPU 執行失敗，狀態與快照丟掉\n", S->id);
}

// ================================================================ SSD（<token 雜湊>_<指紋>_<長度>.smc：檔頭、token、遞迴狀態、每層的 K、V、rawk、kblk）
typedef struct { char magic[4]; uint32_t len, fp, pad; uint64_t hash; } smc_hdr;
static uint64_t tok_hash(const int32_t *t, int n) {
    uint64_t h = 1469598103934665603ull;
    for (int i = 0; i < n; i++) h = (h ^ (uint32_t)t[i]) * 1099511628211ull;
    return h;
}
// 模型身分：主檔大小 + 檔頭（metadata 與 tensor 表）的 FNV-1a（同 CUDA 的 fp_model_gguf）
bool sm_mc_open(sm_engine *e, char *err, size_t errlen) {
    const sm_gguf *g = e->E->m->gg;
    const int fd = open(g->path, O_RDONLY | O_CLOEXEC);
    const size_t C = 1 << 20;
    unsigned char *b = malloc(C);
    uint64_t h = 1469598103934665603ull, done = 0;
    bool ok = fd >= 0 && b;
    while (ok && done < g->data0) {
        const ssize_t r = pread(fd, b, g->data0 - done < C ? (size_t)(g->data0 - done) : C, (off_t)done);
        if (r <= 0) { ok = false; break; }
        for (ssize_t i = 0; i < r; i++) h = (h ^ b[i]) * 1099511628211ull;
        done += (uint64_t)r;
    }
    free(b);
    if (fd >= 0) close(fd);
    if (!ok) { snprintf(err, errlen, "SSD 快取指紋：讀 GGUF 檔頭失敗"); return false; }
    snprintf(e->fp_model, sizeof e->fp_model, "gguf=%llu-%016llx", (unsigned long long)g->fsize, (unsigned long long)h);
    return true;
}
static uint32_t dc_fp(const sm_engine *e) { // 狀態由模型與 prefill 的算法決定；算法改了要換這個字串
    char s[256];
    snprintf(s, sizeof s, "salmon-metal-1|pf=mm|%s", e->fp_model);
    uint64_t h = 1469598103934665603ull;
    for (const char *c = s; *c; c++) h = (h ^ (uint8_t)*c) * 1099511628211ull;
    return (uint32_t)(h ^ (h >> 32)) | 1u;
}
static double dc_lim(void) { return env_f("SALMON_CACHE_GB", 20) * 1e9; }
static double evict_min(void) { return env_f("SALMON_EVICT_PERSIST_MIN", 4096); }
static void dc_add(sm_engine *e, int k, long long v) { __atomic_fetch_add(&e->dcs[k], v, __ATOMIC_RELAXED); }
static void dc_path(const sm_engine *e, const int32_t *t, int len, char *p, size_t n) {
    snprintf(p, n, "%s/%016llx_%08x_%d.smc", e->cache_dir, (unsigned long long)tok_hash(t, len), dc_fp(e), len);
}
static bool is_smc(const char *n) { const size_t l = strlen(n); return l > 4 && !strcmp(n + l - 4, ".smc"); }
static void dc_trim(sm_engine *e) {
    for (;;) {
        DIR *d = opendir(e->cache_dir);
        if (!d) return;
        double tot = 0;
        time_t old = 0;
        char op[1400] = "";
        for (struct dirent *de; (de = readdir(d));) {
            if (!is_smc(de->d_name)) continue;
            char p[1400];
            struct stat sb;
            snprintf(p, sizeof p, "%s/%s", e->cache_dir, de->d_name);
            if (stat(p, &sb)) continue;
            tot += (double)sb.st_size;
            if (!op[0] || sb.st_mtime < old) { old = sb.st_mtime; snprintf(op, sizeof op, "%s", p); } // 讀回時 utime 會更新
        }
        closedir(d);
        if (tot <= dc_lim() || !op[0] || unlink(op)) return;
        dc_add(e, SM_DC_DELETED, 1);
        fprintf(stderr, "[ssd] SSD 快取超過 %.0f GB：刪掉 %s\n", dc_lim() / 1e9, op);
    }
}
static bool finite16(const void *p, size_t n, uint32_t m) { // 每個 16 位元值的指數不是全 1（m：FP16 0x7c00、BF16 0x7f80）
    const uint16_t *w = p;
    uint32_t bad = 0;
    for (size_t i = 0; i < n / 2; i++) bad |= (w[i] & m) == m;
    return !bad;
}
static bool finite32(const void *p, size_t n) {
    const uint32_t *w = p;
    uint32_t bad = 0;
    for (size_t i = 0; i < n / 4; i++) bad |= (w[i] & 0x7f800000u) == 0x7f800000u;
    return !bad;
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
    if (!e->cache_dir[0] || len < 256 || !sm_mc_cross(n) || len > S->kvlen) return false;
    const double t0 = sm_now(), fb = (double)SM_M_STBYTES + (double)len * (SM_M_NATT * SM_M_KVTOK + 4);
    const char *why = NULL;
    if (fb > dc_lim()) why = "檔案超過 SSD 快取上限";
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
bool sm_mc_evict(sm_engine *e, sm_mslot *S) {
    const int k = S->live && !S->bad ? snap_keep(S, S->kvlen) : -1;
    const bool ok = k >= 0 && S->snaps[k].pos >= evict_min() && dc_write(e, S, k, true);
    if (!ok && e->cache_dir[0] && S->live && S->kvlen > 0) dc_add(e, SM_DC_EVICT_UNSAVED, 1);
    return ok;
}
// 最長的檔（min_len < len ≤ np − 1、64 的倍數）：回傳長度，0 = 沒有
static int dc_find(const sm_engine *e, const int32_t *prompt, int np, int min_len, char *bp, size_t nbp) {
    DIR *d = opendir(e->cache_dir);
    if (!d) return 0;
    const uint32_t fp = dc_fp(e);
    int best = 0;
    for (struct dirent *de; (de = readdir(d));) {
        unsigned long long h;
        unsigned f;
        int len;
        if (!is_smc(de->d_name) || sscanf(de->d_name, "%16llx_%8x_%d.smc", &h, &f, &len) != 3) continue;
        if (f != fp || len <= min_len || len <= best || len > np - 1 || len % SM_M_CK || tok_hash(prompt, len) != h) continue;
        best = len;
        if (bp) snprintf(bp, nbp, "%s/%s", e->cache_dir, de->d_name);
    }
    closedir(d);
    return best;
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
    int bl = 0;
    for (int i = 0; i < e->nslots; i++) {
        const sm_mslot *o = e->slots[i];
        if (o == S || !o->live || o->bad) continue;
        const int c = sm_mc_lcp(sm_mslot_toks(o), o->kvlen, prompt, np);
        for (int k = 0; k < o->nsnap; k++) {
            const int p = o->snaps[k].pos;
            if (sm_mc_cross(&o->snaps[k]) && p > have && p <= c && p <= np - 1 && p <= o->pos && p > bl) { bl = p; *bs = i; *bk = k; }
        }
    }
    return bl - have >= 256 ? bl : 0;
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
        const int a = snap_keep(S, S->kvlen), g = snap_keep(S, common), k0 = a < 0 ? 0 : S->snaps[a].pos;
        if (k0 - (g < 0 ? 0 : S->snaps[g].pos) >= evict_min()) {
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
    if (!nr && e->par_on) {
        int bs = -1, bk = -1;
        const int x = xs_find(e, S, prompt, np, have, &bs, &bk);
        if (x) {
            sm_mc_drop_after(S, 0);
            if (!sm_mslot_copy_at(e->E, S, e->slots[bs], &e->slots[bs]->snapb[bk], x)) return -1;
            S->exact = x;
            sm_mc_snap(e, S);
            e->xs_n = x;
            b = snap_best(S, np, tag);
            have = x;
        }
    }
    if (!nr && e->cache_dir[0]) {
        if (have < np / 2) {
            if (dc_load(e, S, prompt, np, have)) have = S->pos;
            b = snap_best(S, np, tag); // 讀回失敗時快照可能已丟掉
        } else if (have < np - 1 && dc_find(e, prompt, np, have, NULL, 0)) dc_add(e, SM_DC_NOT_READ, 1);
    }
    if (b >= 0) {
        const sm_snap_meta *n = &S->snaps[b];
        *cont = sn_cont(n, np, tag) && !sm_mc_cross(n);
        memcpy(S->st.ptr, S->snapb[b].ptr, SM_M_STBYTES);
        S->pos = S->kvlen = n->pos;
        S->exact = n->exact ? n->pos : -1;
        S->bad = false;
        return S->pos;
    }
    sm_mslot_reset(S);
    S->kvlen = 0;
    return 0;
}
int sm_mc_have(sm_engine *e, int sid, const int32_t *prompt, int np) {
    if (!e || sid < 0 || sid >= e->nslots || np <= 1 || no_reuse()) return 0;
    const sm_mslot *S = e->slots[sid];
    int have = 0, bs, bk;
    if (S->live && !S->bad) {
        const int c = sm_mc_lcp(sm_mslot_toks(S), S->kvlen, prompt, np);
        for (int k = 0; k < S->nsnap; k++)
            if (S->snaps[k].pos <= c && sn_ok(&S->snaps[k], np, S->tag) && S->snaps[k].pos > have) have = S->snaps[k].pos;
    }
    const int x = xs_find(e, S, prompt, np, have, &bs, &bk);
    if (x) have = x;
    if (e->cache_dir[0] && have < np / 2) {
        const int f = dc_find(e, prompt, np, have, NULL, 0);
        if (f) have = f;
    }
    return have;
}

// ================================================================ prefill 分段
int sm_mc_plan(sm_engine *e, int start, int np, int *out) {
    int c[24], n = 0, m = 0, prev = -1000000;
    const int back[3] = {2048, 512, 128}, need[3] = {4096, 4096, 512}, CK = SM_M_CK;
    for (int i = 0; i < 3; i++) {
        const int p = np - back[i];
        if (np - start > need[i] && p > start + 64 && p - prev > 32) { c[n++] = p; prev = p; }
    }
    if (np / CK * CK > start && np % CK) c[n++] = np / CK * CK;
    for (int i = 0; i < e->npersist && n < 20; i++) c[n++] = e->persist[i];
    for (int i = 0; i < e->npin_at && n < 24; i++) c[n++] = e->snapat[i];
    for (int i = 0; i < n; i++) {
        const int a = start + (c[i] - start) / CK * CK;
        if (a <= start || a >= np) continue;
        int k = m;
        bool dup = false;
        for (int j = 0; j < m; j++) dup |= out[j] == a;
        if (dup) continue;
        for (; k > 0 && out[k - 1] > a; k--) out[k] = out[k - 1];
        out[k] = a;
        m++;
    }
    e->npin = 0;
    for (int i = 0; i < e->npersist && e->npin < 16; i++) e->pin[e->npin++] = e->persist_a[i] = start + (e->persist[i] - start) / CK * CK;
    for (int i = 0; i < e->npin_at && e->npin < 16; i++) e->pin[e->npin++] = start + (e->snapat[i] - start) / CK * CK;
    return m;
}
void sm_mc_ck(sm_engine *e, sm_mslot *S, sm_buf *own, int pos, bool exact) {
    if (S->kvlen < pos) S->kvlen = pos;
    snap_put(e, S, own, pos, exact);
    for (int p = 0; p < e->npersist; p++)
        if (e->persist_a[p] == pos)
            for (int k = 0; k < S->nsnap; k++) if (S->snaps[k].pos == pos && sm_mc_cross(&S->snaps[k])) dc_write(e, S, k, false);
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
            if (S->bad) sm_mc_poison(e, S);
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
