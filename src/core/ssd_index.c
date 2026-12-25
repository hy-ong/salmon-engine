// SSD 前綴快取的索引與指紋（見 ssd_index.h）
#include "ssd_index.h"
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

void sm_dc_path(const char *dir, uint64_t h, uint32_t fp, int len, const char *ext, char *p, size_t n) {
    snprintf(p, n, "%s/%016llx_%08x_%d%s", dir, (unsigned long long)h, fp, len, ext);
}
static int cmp_pfx(const void *a, const void *b) {
    const sm_pfx *x = a, *y = b;
    return x->len != y->len ? (x->len > y->len) - (x->len < y->len) : (x->id > y->id) - (x->id < y->id);
}
const sm_pfx *sm_pfx_longest(const int32_t *t, sm_pfx *c, int n) {
    if (n > 1) qsort(c, (size_t)n, sizeof *c, cmp_pfx);
    const sm_pfx *best = NULL;
    uint64_t h = tok_hash(t, 0);
    for (int i = 0, k = 0; i < n; i++) {
        for (; k < c[i].len; k++) h = tok_hash1(h, t[k]);
        if (c[i].h == h && (!best || c[i].len > best->len)) best = &c[i];
    }
    return best;
}
static bool has_ext(const char *n, const char *ext) { const size_t l = strlen(n), k = strlen(ext); return l > k && !strcmp(n + l - k, ext); }

int sm_dc_find(const char *dir, const char *ext, uint32_t fp, const int32_t *prompt, int np, int min_len, char *bp, size_t nbp) {
    DIR *d = opendir(dir);
    if (!d) return -1;
    sm_pfx *c = NULL;
    int n = 0, cap = 0;
    for (struct dirent *de; (de = readdir(d));) {
        unsigned long long h;
        unsigned f;
        int len;
        if (!has_ext(de->d_name, ext) || sscanf(de->d_name, "%16llx_%8x_%d", &h, &f, &len) != 3) continue;
        if (f != fp || len <= min_len || len > np - 1 || len % SM_CK) continue;
        if (n == cap) {
            sm_pfx *q = realloc(c, sizeof *c * (size_t)(cap = cap ? 2 * cap : 64));
            if (!q) break;
            c = q;
        }
        c[n] = (sm_pfx){h, len, n};
        n++;
    }
    closedir(d);
    const sm_pfx *b = sm_pfx_longest(prompt, c, n);
    const int best = b ? b->len : 0;
    if (b && bp) sm_dc_path(dir, b->h, fp, best, ext, bp, nbp);
    free(c);
    return best;
}

bool sm_dc_trim1(const char *dir, const char *ext, bool atime, double lim, char *op, size_t nop, double *osz) {
    DIR *d = opendir(dir);
    if (!d) return false;
    double tot = 0;
    time_t old = 0;
    op[0] = 0;
    for (struct dirent *de; (de = readdir(d));) {
        if (!has_ext(de->d_name, ext)) continue;
        char p[1400];
        struct stat sb;
        snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
        if (stat(p, &sb)) continue;
        const time_t t = atime ? sb.st_atime : sb.st_mtime;
        tot += (double)sb.st_size;
        if (!op[0] || t < old) { old = t; *osz = (double)sb.st_size; snprintf(op, nop, "%s", p); }
    }
    closedir(d);
    return tot > lim && op[0] && !unlink(op);
}

int sm_dc_gguf_id(const sm_gguf *g, char *out, size_t n) {
    const int fd = open(g->path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 1;
    const size_t C = 1 << 20;
    unsigned char *b = malloc(C);
    uint64_t h = 1469598103934665603ull, done = 0;
    bool ok = b;
    while (ok && done < g->data0) {
        const ssize_t r = pread(fd, b, g->data0 - done < C ? (size_t)(g->data0 - done) : C, (off_t)done);
        if (r <= 0) { ok = false; break; }
        for (ssize_t i = 0; i < r; i++) h = (h ^ b[i]) * 1099511628211ull;
        done += (uint64_t)r;
    }
    free(b);
    close(fd);
    if (!ok) return 2;
    snprintf(out, n, "gguf=%llu-%016llx", (unsigned long long)g->fsize, (unsigned long long)h);
    return 0;
}
uint32_t sm_dc_fp(const char *s) {
    uint64_t h = 1469598103934665603ull;
    for (const char *c = s; *c; c++) h = (h ^ (uint8_t)*c) * 1099511628211ull;
    return (uint32_t)(h ^ (h >> 32)) | 1u;
}
