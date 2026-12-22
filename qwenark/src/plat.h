// qwenark: Linux 平台層（取代 qwental 在 macOS 上用的 GCD、sysctl、mach、IOKit）。
//   - 時間：qw_now（gpu.h 也宣告，給 qwental 來的程式碼用）
//   - 記憶體：/proc/meminfo（MemTotal、MemAvailable、swap）、/proc/pressure/memory（PSI）、/proc/self/statm（RSS）
//   - 定時器：plat_timer_start（取代 dispatch_source 的 TIMER）
//   - signal：plat_sigwait_start（取代 dispatch_source 的 SIGNAL：在一般執行緒裡處理，可以做 I/O）
//   - GPU 使用率：NVML（dlopen libnvidia-ml.so.1，沒有時回 -1，編譯不需要 NVML）
// 平行迴圈（取代 dispatch_apply）直接用 OpenMP：#pragma omp parallel for（編譯加 -fopenmp）。
#pragma once
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

double qw_now(void); // 單調時鐘（秒）

typedef struct {
    unsigned long long total, avail, free, cached, swap_total, swap_free; // bytes；讀不到是 0
} plat_mem;
bool plat_meminfo(plat_mem *m);              // /proc/meminfo
unsigned long long plat_mem_total(void);     // MemTotal（bytes；0 = 讀不到）；取代 hw.memsize
int plat_mem_level(void);                    // MemAvailable / MemTotal（%，-1 = 讀不到）；取代 kern.memorystatus_level
double plat_swap_used_gb(void);              // SwapTotal − SwapFree（GB = 1e9；-1 = 讀不到）；取代 vm.swapusage
double plat_mem_pressure(void);              // /proc/pressure/memory 的 some avg10（%，-1 = 讀不到）
long long plat_rss_bytes(void);              // 這個程序的 RSS（/proc/self/statm；只用 open / read：signal handler 裡也能用；-1 = 讀不到）

// 定時器：一個背景執行緒，first_s 秒後第一次、之後每 interval_s 秒呼叫 fn(ctx)。執行緒擋掉所有 signal。成功回傳 true
bool plat_timer_start(double first_s, double interval_s, void (*fn)(void *ctx), void *ctx);
// signal：在呼叫的執行緒（應該是 main，在開其他執行緒之前）擋掉 sigs，開一個執行緒 sigwait，收到時呼叫 fn(sig, ctx)。
// 之後建立的執行緒繼承這個 signal mask，所以 sigs 只會送到這個執行緒。成功回傳 true
bool plat_sigwait_start(const int *sigs, int n, void (*fn)(int sig, void *ctx), void *ctx);
// pthread_create，但新執行緒擋掉所有 signal（背景工作用）
bool plat_thread_nosig(void *(*fn)(void *), void *arg);

// NVML（dlopen）：GPU 使用率 %（-1 = 沒有 NVML / 讀不到）、GPU 名稱（NULL = 沒有）
int plat_gpu_util(void);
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
