// macOS 平台層（說明見 plat.h；執行緒、定時器、signal 在 plat_posix.c）
#include "plat.h"
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

double qw_now(void) {
    static mach_timebase_info_data_t tb;
    if (tb.denom == 0) mach_timebase_info(&tb);
    return (double)mach_absolute_time() * tb.numer / tb.denom * 1e-9;
}

// ---------------------------------------------------------------- 記憶體
unsigned long long plat_mem_total(void) {
    uint64_t v = 0;
    size_t len = sizeof v;
    return sysctlbyname("hw.memsize", &v, &len, NULL, 0) ? 0 : v;
}
int plat_mem_level(void) {
    int lvl = -1;
    size_t len = sizeof lvl;
    return sysctlbyname("kern.memorystatus_level", &lvl, &len, NULL, 0) ? -1 : lvl;
}
static bool swap_usage(struct xsw_usage *u) {
    size_t len = sizeof *u;
    return !sysctlbyname("vm.swapusage", u, &len, NULL, 0);
}
double plat_swap_used_gb(void) {
    struct xsw_usage u;
    return swap_usage(&u) ? (double)u.xsu_used / 1e9 : -1;
}
bool plat_meminfo(plat_mem *m) {
    memset(m, 0, sizeof *m);
    m->total = plat_mem_total();
    const int lvl = plat_mem_level();
    if (lvl > 0) m->avail = m->total / 100 * (unsigned long long)lvl;
    vm_statistics64_data_t vm;
    mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
    vm_size_t pg = 0;
    if (host_page_size(mach_host_self(), &pg) == KERN_SUCCESS &&
        host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &cnt) == KERN_SUCCESS) {
        m->free = (unsigned long long)vm.free_count * pg;
        m->cached = (unsigned long long)vm.external_page_count * pg; // 檔案的頁
    }
    struct xsw_usage u;
    if (swap_usage(&u)) { m->swap_total = u.xsu_total; m->swap_free = u.xsu_avail; }
    return m->total > 0;
}
long long plat_rss_bytes(void) { // phys_footprint（Activity Monitor 的「記憶體」）；mach trap，signal handler 裡也能用
    task_vm_info_data_t vi;
    mach_msg_type_number_t c = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vi, &c) != KERN_SUCCESS) return -1;
    return (long long)vi.phys_footprint;
}

// ---------------------------------------------------------------- 檔案快取、CPU 功能
// macOS 沒有 posix_fadvise；msync(MS_INVALIDATE) 丟掉對應範圍的快取頁（mincore 實測：讀過的頁由 40 變 0）
void plat_drop_cache(int fd, uint64_t off, uint64_t n) {
    if (!n) {
        struct stat st;
        if (fstat(fd, &st) || (uint64_t)st.st_size <= off) return;
        n = (uint64_t)st.st_size - off;
    }
    const uint64_t pg = (uint64_t)getpagesize(), a = off / pg * pg;
    const size_t len = (size_t)(off + n - a);
    void *p = mmap(NULL, len, PROT_READ, MAP_SHARED, fd, (off_t)a);
    if (p == MAP_FAILED) return;
    msync(p, len, MS_INVALIDATE);
    munmap(p, len);
}
bool plat_cpu_sha2(void) {
    int v = 0;
    size_t len = sizeof v;
    return !sysctlbyname("hw.optional.arm.FEAT_SHA256", &v, &len, NULL, 0) && v;
}

// ---------------------------------------------------------------- GPU 使用率
// GPU 使用率 %（-1 = 讀不到）：所有 IOAccelerator 的 "Device Utilization %" 取最大；CF / IO 物件全部釋放
int plat_gpu_util(void) {
    io_iterator_t it = IO_OBJECT_NULL;
    // IOServiceMatching 回傳的 dictionary 由 IOServiceGetMatchingServices 收走（不用 CFRelease）
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOAccelerator"), &it) != KERN_SUCCESS) return -1;
    long long best = -1;
    for (io_object_t svc; (svc = IOIteratorNext(it));) {
        CFTypeRef ps = IORegistryEntryCreateCFProperty(svc, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
        if (ps) {
            if (CFGetTypeID(ps) == CFDictionaryGetTypeID()) {
                const CFTypeRef v = CFDictionaryGetValue((CFDictionaryRef)ps, CFSTR("Device Utilization %")); // get：不擁有
                long long u = 0;
                if (v && CFGetTypeID(v) == CFNumberGetTypeID() && CFNumberGetValue((CFNumberRef)v, kCFNumberLongLongType, &u) && u >= 0)
                    if (u > best) best = u;
            }
            CFRelease(ps);
        }
        IOObjectRelease(svc);
    }
    IOObjectRelease(it);
    return best > 100 ? 100 : (int)best;
}
