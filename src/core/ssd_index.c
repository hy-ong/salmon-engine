// SSD 前綴快取的索引（見 ssd_index.h）
#include "ssd_index.h"
#include <dirent.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

void sm_dc_path(const char *dir, uint64_t h, uint32_t fp, int len, const char *ext, char *p, size_t n) {
    snprintf(p, n, "%s/%016llx_%08x_%d%s", dir, (unsigned long long)h, fp, len, ext);
}
static bool has_ext(const char *n, const char *ext) { const size_t l = strlen(n), k = strlen(ext); return l > k && !strcmp(n + l - k, ext); }

int sm_dc_find(const char *dir, const char *ext, uint32_t fp, const int32_t *prompt, int np, int min_len, char *bp, size_t nbp) {
    DIR *d = opendir(dir);
    if (!d) return -1;
    int best = 0;
    for (struct dirent *de; (de = readdir(d));) {
        unsigned long long h;
        unsigned f;
        int len;
        if (!has_ext(de->d_name, ext) || sscanf(de->d_name, "%16llx_%8x_%d", &h, &f, &len) != 3) continue;
        if (f != fp || len <= min_len || len <= best || len > np - 1 || len % SM_DC_CK || tok_hash(prompt, len) != h) continue;
        best = len;
        if (bp) snprintf(bp, nbp, "%s/%s", dir, de->d_name);
    }
    closedir(d);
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
