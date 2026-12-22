// qwenark: imported from qwental v1.8.0 (tools/sysstat.h, tag v1.8.0 = 7ca8eec). Changes for qwenark are marked "qwenark:".
// 系統即時數字（qwental-serve 的 /status "sys" 物件用；tools/sysstatcheck.c 單獨測）
// qwenark: Linux 版。dashboard 每秒輪詢一次：全部在回 /status 的執行緒上算，每次 < 1 ms（cache 目錄的大小最多 30 秒重算一次），不開執行緒。
//   cpu_pct      整台機器所有核心的忙碌 %（0–100）：/proc/stat 第一列（user + nice + system + irq + softirq + steal）與上次的差；
//                距上次取樣不到 0.5 秒時回上次的值；第一次呼叫和開機以來的 tick 比（= 開機以來的平均，不是亂數）
//   gpu_pct      NVML 的 nvmlDeviceGetUtilizationRates（dlopen；沒有 NVML 時 null）
//   ram_used_gb  MemTotal − MemAvailable（/proc/meminfo）；ram_total_gb = MemTotal（GB10 的 CPU 與 GPU 共用這一池）
//   proc_gb      這個程序的 RSS（/proc/self/statm；cudaMalloc 的記憶體不算在 RSS 裡）
//   disk_free_gb / disk_total_gb  statvfs(dir)（dir 沒有或還沒建時用目前目錄）：free = f_bavail × f_frsize（一般使用者可用的空間）
//   cache_gb     dir 裡一般檔案的大小合計（SSD 快取的 .qwc 都直接放在 dir 下，不往下走）；dir 是 NULL / "" 時 null
//   disk_read_mb / disk_write_mb  整台機器的磁碟讀寫 MiB/s：/proc/diskstats 裡 /sys/block 有的整顆磁碟（不含 loop、ram、zram、
//                dm、md：它們的 I/O 已經算在底下的磁碟裡）讀寫的 sector 數與上次的差；第一次呼叫是 null，距上次不到 0.5 秒時回上次的值
//   cpu_threads  上線的邏輯 CPU 數（sysconf）
//   proc_cpu_pct 這個程序用的 CPU（一個核心 = 100）：/proc/self/stat 的 utime + stime 與上次的差 ÷ 經過的時間；第一次呼叫是 null，
//                距上次不到 0.5 秒時回上次的值（GB10 decode 時 GPU 等待的執行緒佔滿一個核心 = 整台 20 個執行緒的 5%）
//   gpu_name / gpu_temp_c / gpu_power_w / gpu_power_limit_w / gpu_mem_used_gb / gpu_mem_total_gb / gpu_pcie_gen /
//   gpu_pcie_gen_max / gpu_pcie_width / gpu_pcie_width_max / gpu_pcie_rx_mb：NVML（plat_gpu_read；距上次不到 0.5 秒時回上次的值）。
//                GB10 沒有的（功率上限、獨立顯示記憶體、PCIe 流量）是 null
//   gpu_mem_unified  統一記憶體（GB10）：true 時 gpu_mem_used_gb = NVML 列出的所有 GPU 程序用的記憶體合計，gpu_mem_total_gb = MemTotal
//                （GPU 用的就是系統 RAM 這一池）；false 時兩者是 NVML 的顯示記憶體
//   gpu_mem_proc_gb  這個程序用的 GPU 記憶體（NVML 的程序清單）
//   gpu_c2c_links / gpu_c2c_gb_s  NVLink-C2C 上線的 link 數與頻寬合計（GB/s）；沒有 C2C 是 null。GB10 的 GPU 經 C2C 接記憶體，
//                PCIe 欄位是一條 Gen1 x1 的殘留連線，不載 GPU 的資料
// GB 一律 = 1e9 bytes，和 serve.c 既有的 swap_used_gb、slot_mem_gb 一致。
// 讀不到的欄位輸出 null。
#pragma once
#include "plat.h"
#include <dirent.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <time.h>
#include <unistd.h>

static pthread_mutex_t sys_mu = PTHREAD_MUTEX_INITIALIZER; // /status 可能同時被多個連線叫

static double sys_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + ts.tv_nsec * 1e-9;
}

// CPU 忙碌 %（-1 = 讀不到）；呼叫者持有 sys_mu
static double sys_cpu_pct(void) {
    static unsigned long long prev_busy, prev_total;
    static double prev_t = -1, last = -1;
    const double t = sys_now();
    if (prev_t >= 0 && t - prev_t < 0.5) return last;
    FILE *f = fopen("/proc/stat", "r");
    if (!f) return last;
    unsigned long long v[10] = {0};
    const int n = fscanf(f, "cpu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu", &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6], &v[7], &v[8], &v[9]);
    fclose(f);
    if (n < 4) return last;
    // user nice system idle iowait irq softirq steal guest guest_nice（guest 已經算在 user 裡）
    const unsigned long long busy = v[0] + v[1] + v[2] + v[5] + v[6] + v[7], total = busy + v[3] + v[4];
    if (total > prev_total && busy >= prev_busy) { // 第一次 prev = 0：和開機以來比
        double p = 100.0 * (double)(busy - prev_busy) / (double)(total - prev_total);
        last = p < 0 ? 0 : p > 100 ? 100 : p;
    }
    prev_busy = busy;
    prev_total = total;
    prev_t = t;
    return last;
}

// 這個程序的 CPU 用量（一個核心 = 100；-1 = 讀不到或第一次）。呼叫者持有 sys_mu
static double sys_proc_cpu_pct(void) {
    static unsigned long long prev_ticks;
    static double prev_t = -1, last = -1;
    const double t = sys_now();
    if (prev_t >= 0 && t - prev_t < 0.5) return last;
    char b[1024];
    FILE *f = fopen("/proc/self/stat", "r");
    if (!f) return last;
    const size_t n = fread(b, 1, sizeof b - 1, f);
    fclose(f);
    b[n] = 0;
    const char *p = strrchr(b, ')'); // comm 可能有空白與括號：從最後一個 ) 之後算欄位
    unsigned long long ut, stt;
    // ) 之後：state ppid pgrp session tty_nr tpgid flags minflt cminflt majflt cmajflt utime stime
    if (!p || sscanf(p + 1, " %*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %llu %llu", &ut, &stt) != 2) return last;
    const long hz = sysconf(_SC_CLK_TCK);
    const unsigned long long ticks = ut + stt;
    if (prev_t >= 0 && hz > 0 && ticks >= prev_ticks) last = 100.0 * (double)(ticks - prev_ticks) / (double)hz / (t - prev_t);
    prev_ticks = ticks;
    prev_t = t;
    return last;
}

// GPU 使用率 %（-1 = 讀不到）：NVML（plat.c，dlopen）
static double sys_gpu_pct(void) {
    const int u = plat_gpu_util();
    return u < 0 ? -1 : u > 100 ? 100 : (double)u;
}

// 已使用 / 總記憶體（bytes；0 = 讀不到）
static void sys_ram(unsigned long long *used, unsigned long long *total) {
    *used = *total = 0;
    plat_mem m;
    if (!plat_meminfo(&m)) return;
    *total = m.total;
    *used = m.total > m.avail ? m.total - m.avail : 0;
}

// 這個程序的 RSS（bytes；0 = 讀不到）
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

// 磁碟讀寫（MiB/s；-1 = 讀不到或第一次）。呼叫者持有 sys_mu
static void sys_disk_rate(double *rd, double *wr) {
    static unsigned long long prev_r, prev_w;
    static double prev_t = -1, last_r = -1, last_w = -1;
    const double t = sys_now();
    *rd = last_r;
    *wr = last_w;
    if (prev_t >= 0 && t - prev_t < 0.5) return;
    FILE *f = fopen("/proc/diskstats", "r");
    if (!f) return;
    unsigned long long r = 0, w = 0;
    char line[512], name[64], path[128];
    while (fgets(line, sizeof line, f)) {
        unsigned long long v[7];
        if (sscanf(line, "%*u %*u %63s %llu %llu %llu %llu %llu %llu %llu", name, &v[0], &v[1], &v[2], &v[3], &v[4], &v[5], &v[6]) != 8)
            continue;
        if (!strncmp(name, "loop", 4) || !strncmp(name, "ram", 3) || !strncmp(name, "zram", 4) || !strncmp(name, "dm-", 3) ||
            !strncmp(name, "md", 2))
            continue;
        snprintf(path, sizeof path, "/sys/block/%s", name); // 分割區不在 /sys/block 下（只算整顆磁碟，免得重複）
        if (access(path, F_OK)) continue;
        r += v[2]; // 讀的 sector（512 bytes）
        w += v[6]; // 寫的 sector
    }
    fclose(f);
    if (prev_t >= 0 && t > prev_t && r >= prev_r && w >= prev_w) {
        last_r = (double)(r - prev_r) * 512 / 1048576 / (t - prev_t);
        last_w = (double)(w - prev_w) * 512 / 1048576 / (t - prev_t);
    }
    prev_r = r;
    prev_w = w;
    prev_t = t;
    *rd = last_r;
    *wr = last_w;
}

// NVML 的感測值（plat_gpu_read）：距上次不到 0.5 秒時回上次的值。呼叫者持有 sys_mu
static plat_gpu_sensors sys_gpu_sensors(void) {
    static plat_gpu_sensors last;
    static double last_t = -1;
    const double t = sys_now();
    if (last_t < 0 || t - last_t >= 0.5) { plat_gpu_read(&last); last_t = t; }
    return last;
}

// 把 ,"sys":{...} 寫進 buf（cap 至少 1024）；dir = cache 目錄（NULL / "" = 沒有：磁碟看目前目錄，cache_gb 是 null）。回傳寫入長度
static int sys_json(char *buf, size_t cap, const char *dir) {
    const bool has_dir = dir && *dir;
    pthread_mutex_lock(&sys_mu);
    const double cpu = sys_cpu_pct();
    const double pcpu = sys_proc_cpu_pct();
    const long long cb = has_dir ? sys_cache_bytes(dir) : -1;
    double drd, dwr;
    sys_disk_rate(&drd, &dwr);
    const plat_gpu_sensors gs = sys_gpu_sensors();
    pthread_mutex_unlock(&sys_mu);
    const double gpu = sys_gpu_pct();
    unsigned long long ru, rt;
    sys_ram(&ru, &rt);
    const unsigned long long pb = sys_proc_bytes();
    struct statvfs sf;
    const bool disk = (has_dir && !statvfs(dir, &sf) ? true : !statvfs(".", &sf)) && sf.f_frsize; // dir 還沒建：看目前目錄
    char f[24][24];
#define SYS_FMT(i, ok, fmt, v) ((ok) ? snprintf(f[i], sizeof f[i], fmt, v) : snprintf(f[i], sizeof f[i], "null"))
    SYS_FMT(0, cpu >= 0, "%.1f", cpu);
    SYS_FMT(1, gpu >= 0, "%.1f", gpu);
    SYS_FMT(2, ru > 0, "%.2f", ru / 1e9);
    SYS_FMT(3, rt > 0, "%.2f", rt / 1e9);
    SYS_FMT(4, pb > 0, "%.2f", pb / 1e9);
    SYS_FMT(5, disk, "%.1f", disk ? (double)sf.f_bavail * sf.f_frsize / 1e9 : 0.0);
    SYS_FMT(6, disk, "%.1f", disk ? (double)sf.f_blocks * sf.f_frsize / 1e9 : 0.0);
    SYS_FMT(7, cb >= 0, "%.2f", cb / 1e9);
    SYS_FMT(8, drd >= 0, "%.1f", drd);
    SYS_FMT(9, dwr >= 0, "%.1f", dwr);
    SYS_FMT(10, gs.temp_c >= 0, "%.0f", gs.temp_c);
    SYS_FMT(11, gs.power_w >= 0, "%.1f", gs.power_w);
    SYS_FMT(12, gs.power_limit_w > 0, "%.0f", gs.power_limit_w);
    SYS_FMT(13, gs.mem_used >= 0, "%.2f", gs.mem_used / 1e9);
    // 統一記憶體：GPU 用的就是系統 RAM，總量 = MemTotal
    const double gmt = gs.unified ? (double)rt : gs.mem_total;
    SYS_FMT(14, gmt > 0, "%.2f", gmt / 1e9);
    SYS_FMT(15, gs.pcie_gen > 0, "%d", gs.pcie_gen);
    SYS_FMT(16, gs.pcie_gen_max > 0, "%d", gs.pcie_gen_max);
    SYS_FMT(17, gs.pcie_width > 0, "%d", gs.pcie_width);
    SYS_FMT(18, gs.pcie_width_max > 0, "%d", gs.pcie_width_max);
    SYS_FMT(19, gs.pcie_rx_mb >= 0, "%.1f", gs.pcie_rx_mb);
    SYS_FMT(20, pcpu >= 0, "%.1f", pcpu);
    SYS_FMT(21, gs.mem_proc >= 0, "%.2f", gs.mem_proc / 1e9);
    SYS_FMT(22, gs.c2c_links > 0, "%d", gs.c2c_links);
    SYS_FMT(23, gs.c2c_links > 0, "%.1f", gs.c2c_gb_s);
#undef SYS_FMT
    const long thr = sysconf(_SC_NPROCESSORS_ONLN);
    char gn[160] = "null";
    const char *nm = plat_gpu_name();
    if (nm) { // NVML 的名稱只有英數字、空白與 -（不必跳脫；保險起見把 " 與 \\ 換掉）
        int k = snprintf(gn, sizeof gn, "\"%.120s", nm);
        for (int i = 1; i < k; i++) if (gn[i] == '"' || gn[i] == '\\' || (unsigned char)gn[i] < 0x20) gn[i] = ' ';
        snprintf(gn + k, sizeof gn - (size_t)k, "\"");
    }
    const int n = snprintf(buf, cap,
                           ",\"sys\":{\"cpu_pct\":%s,\"gpu_pct\":%s,\"ram_used_gb\":%s,\"ram_total_gb\":%s,\"proc_gb\":%s,"
                           "\"disk_free_gb\":%s,\"disk_total_gb\":%s,\"cache_gb\":%s,\"disk_read_mb\":%s,\"disk_write_mb\":%s,"
                           "\"cpu_threads\":%ld,\"gpu_name\":%s,\"gpu_temp_c\":%s,\"gpu_power_w\":%s,\"gpu_power_limit_w\":%s,"
                           "\"gpu_mem_used_gb\":%s,\"gpu_mem_total_gb\":%s,\"gpu_pcie_gen\":%s,\"gpu_pcie_gen_max\":%s,"
                           "\"gpu_pcie_width\":%s,\"gpu_pcie_width_max\":%s,\"gpu_pcie_rx_mb\":%s,\"proc_cpu_pct\":%s,"
                           "\"gpu_mem_unified\":%s,\"gpu_mem_proc_gb\":%s,\"gpu_c2c_links\":%s,\"gpu_c2c_gb_s\":%s}",
                           f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], f[8], f[9], thr > 0 ? thr : 0, gn, f[10], f[11], f[12], f[13],
                           f[14], f[15], f[16], f[17], f[18], f[19], f[20], gs.unified ? "true" : "false", f[21], f[22], f[23]);
    return n < 0 ? 0 : n >= (int)cap ? (int)cap - 1 : n;
}
