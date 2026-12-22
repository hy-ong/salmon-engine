// 平台層：src/core 與後端只經由這裡用作業系統專屬的功能。實作：linux/plat.c、macos/plat.c、兩邊相同的 plat_posix.c
//   - 時間：sm_now（gpu.h 也宣告）
//   - 記憶體：Linux 讀 /proc/meminfo、/proc/self/statm；macOS 用 sysctl、mach
//   - 定時器：plat_timer_start；signal：plat_sigwait_start（在一般執行緒裡處理，可以做 I/O）
//   - GPU 使用率：Linux 用 NVML（dlopen libnvidia-ml.so.1，沒有時回 -1，編譯不需要 NVML）；macOS 用 IOKit
// 平行迴圈直接用 OpenMP：#pragma omp parallel for（編譯加 -fopenmp；macOS 用 Homebrew 的 libomp）。
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

double sm_now(void); // 單調時鐘（秒）

typedef struct {
    unsigned long long total, avail, free, cached, swap_total, swap_free; // bytes；讀不到是 0
} plat_mem;
// Linux：/proc/meminfo（avail = MemAvailable）。macOS：avail = 總量 × kern.memorystatus_level %、cached = 檔案快取頁、swap = vm.swapusage
bool plat_meminfo(plat_mem *m);
unsigned long long plat_mem_total(void);     // 實體記憶體（bytes；0 = 讀不到）
int plat_mem_level(void);                    // 系統可用記憶體（%，-1 = 讀不到）
double plat_swap_used_gb(void);              // 已用 swap（GB = 1e9；-1 = 讀不到）
long long plat_rss_bytes(void);              // 這個程序用的記憶體（signal handler 裡也能用；-1 = 讀不到）：Linux 是 RSS、macOS 是 phys_footprint
#ifdef __APPLE__
#define PLAT_RSS_NAME "footprint" // plat_rss_bytes 在 log 裡的名稱
#else
#define PLAT_RSS_NAME "RSS"
#endif

// 檔案 [off, off + n)（n = 0：到檔尾）讀完了：不要留在 page cache（只是提示，失敗不管；內容不變）
void plat_drop_cache(int fd, uint64_t off, uint64_t n);
// CPU 有沒有 ARMv8 的 SHA-256 指令（其他架構回傳 false）
bool plat_cpu_sha2(void);

// 定時器：一個背景執行緒，first_s 秒後第一次、之後每 interval_s 秒呼叫 fn(ctx)。執行緒擋掉所有 signal。成功回傳 true
bool plat_timer_start(double first_s, double interval_s, void (*fn)(void *ctx), void *ctx);
// signal：在呼叫的執行緒（應該是 main，在開其他執行緒之前）擋掉 sigs，開一個執行緒 sigwait，收到時呼叫 fn(sig, ctx)。
// 之後建立的執行緒繼承這個 signal mask，所以 sigs 只會送到這個執行緒。成功回傳 true
bool plat_sigwait_start(const int *sigs, int n, void (*fn)(int sig, void *ctx), void *ctx);
// pthread_create，但新執行緒擋掉所有 signal（背景工作用）
bool plat_thread_nosig(void *(*fn)(void *), void *arg);

int plat_gpu_util(void); // GPU 使用率 %（-1 = 讀不到）

#ifdef __linux__ // 以下只有 linux/sysstat.h 用
double plat_mem_pressure(void); // /proc/pressure/memory 的 some avg10（%，-1 = 讀不到）
// NVML（dlopen）：GPU 名稱（NULL = 沒有）
const char *plat_gpu_name(void);
// NVML 的其他感測值（dashboard）：讀不到的欄位是 -1（GB10 沒有功率上限、獨立顯示記憶體）。
// temp_c °C、power_w / power_limit_w 瓦、mem_used / mem_total 位元組、pcie_gen / pcie_width 目前的連線、pcie_gen_max /
// pcie_width_max 最高的連線、pcie_rx_mb 傳到 GPU 的 MiB/s（NVML 取樣約 20 ms，呼叫的執行緒會等這麼久）
// 統一記憶體（GB10：nvmlDeviceGetMemoryInfo 回 Not Supported、addressing mode = ATS）：unified = true，mem_used = NVML 列出的
// 所有 GPU 程序（compute + graphics，同一個 pid 只算一次）用的記憶體合計，mem_total 留 -1（總量就是系統 RAM，由呼叫者用 MemTotal）。
// mem_proc = 這個程序用的 GPU 記憶體（NVML 的程序清單；不在清單裡是 -1）。
// c2c_links / c2c_gb_s：NVLink-C2C 開著時（GB10 的 GPU 經 C2C 接 CPU 與記憶體，PCIe 只是一條 Gen1 x1 的殘留連線）上線的 link 數與
// 它們的頻寬合計（GB/s，NVML 的 MBps / 1000）；沒有 C2C 是 0 / -1。NVML 在 GB10 沒有 C2C 流量計數（GPM 不支援），所以沒有流量。
typedef struct {
    double temp_c, power_w, power_limit_w, mem_used, mem_total, pcie_rx_mb, mem_proc, c2c_gb_s;
    int pcie_gen, pcie_gen_max, pcie_width, pcie_width_max, c2c_links;
    bool unified;
} plat_gpu_sensors;
void plat_gpu_read(plat_gpu_sensors *s);
#endif
