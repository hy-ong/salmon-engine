// linux/sysstat.h 與 macos/sysstat.h 相同的部分
#pragma once
#include "plat.h"
#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static pthread_mutex_t sys_mu = PTHREAD_MUTEX_INITIALIZER; // /status 可能同時被多個連線叫

static double sys_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

// 這個程序用的記憶體（plat_rss_bytes：Linux 是 RSS、macOS 是 phys_footprint；bytes，0 = 讀不到）
static unsigned long long sys_proc_bytes(void) {
    const long long r = plat_rss_bytes();
    return r > 0 ? (unsigned long long)r : 0;
}

// dir 裡一般檔案的大小合計（bytes；-1 = 開不了）；最多 30 秒重算一次。呼叫者持有 sys_mu
static long long sys_cache_bytes(const char *dir) {
    static char last_dir[1024];
    static double last_t = -1;
    static long long last_v = -1;
    const double t = sys_now();
    if (last_t >= 0 && t - last_t < 30 && !strcmp(last_dir, dir)) return last_v;
    long long sum = -1;
    const int dfd = open(dir, O_RDONLY | O_DIRECTORY);
    DIR *d = dfd >= 0 ? fdopendir(dfd) : NULL;
    if (d) {
        sum = 0;
        for (struct dirent *de; (de = readdir(d));) {
            struct stat st;
            if (de->d_name[0] == '.' && (!de->d_name[1] || (de->d_name[1] == '.' && !de->d_name[2]))) continue;
            if (!fstatat(dfd, de->d_name, &st, AT_SYMLINK_NOFOLLOW) && S_ISREG(st.st_mode)) sum += st.st_size;
        }
        closedir(d); // 也關掉 dfd
    } else if (dfd >= 0) close(dfd);
    snprintf(last_dir, sizeof last_dir, "%s", dir);
    last_t = t;
    last_v = sum;
    return sum;
}
