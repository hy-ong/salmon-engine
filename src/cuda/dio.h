// O_DIRECT 讀寫的小工具（PLE 表、SSD 快取的 .qwc 共用；權重載入 wload.c 有自己的一份）。
// 執行緒數、區塊大小照 docs/SPARK.md 2.12 的實測：O_DIRECT 8 MiB 一塊，4 個執行緒 12.7 GB/s（8 個只有 10.5），一般讀冷的 1.17 GB/s
#pragma once
#include <errno.h>
#include <fcntl.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/types.h>
#include <unistd.h>

enum { DIO_ALIGN = 4096, DIO_NT = 4, DIO_CHUNK = 8 << 20, DIO_NBUF = 3 }; // 對齊、執行緒數、一塊、讀的每個執行緒幾個 buffer（讀與複製重疊）

typedef struct {
    int d, p;               // O_DIRECT（−1 = 沒有）、一般的 fd
    _Atomic bool nodirect;  // 有一次 O_DIRECT 回 EINVAL（檔案系統不支援）：之後都用一般讀寫
} dio_fd;

// fl：O_RDONLY，或 O_WRONLY | O_CREAT | O_TRUNC。失敗時 errno 是原因
static inline bool dio_open(dio_fd *f, const char *path, int fl) {
    f->d = -1;
    atomic_store(&f->nodirect, false);
    f->p = open(path, fl | O_CLOEXEC, 0644);
    if (f->p < 0) return false;
    f->d = open(path, (fl & O_ACCMODE) | O_DIRECT | O_CLOEXEC);
    return true;
}
// close 的錯誤（寫檔時要看）：0 = 沒有
static inline int dio_close(dio_fd *f) {
    int e = 0;
    if (f->d >= 0 && close(f->d)) e = errno;
    if (f->p >= 0 && close(f->p)) e = errno;
    f->d = f->p = -1;
    return e;
}
static inline bool dio_direct(const dio_fd *f) { return f->d >= 0 && !atomic_load(&f->nodirect); }
// [off, off + n)：off、n、b 都對齊 DIO_ALIGN。讀：回傳讀到的位元組（檔尾提早結束可以）；寫：n。−1 = 失敗（errno）
static inline ssize_t dio_rw(dio_fd *f, bool wr, void *b, size_t n, uint64_t off) {
    size_t got = 0;
    while (got < n) {
        const bool dio = dio_direct(f);
        const int fd = dio ? f->d : f->p;
        const ssize_t r = wr ? pwrite(fd, (char *)b + got, n - got, (off_t)(off + got)) : pread(fd, (char *)b + got, n - got, (off_t)(off + got));
        if (r < 0) {
            if (errno == EINTR) continue;
            if (dio && errno == EINVAL) { atomic_store(&f->nodirect, true); continue; }
            return -1;
        }
        if (r == 0) {
            if (!wr) break;
            errno = EIO;
            return -1;
        }
        got += (size_t)r;
        if (!wr && dio && got % DIO_ALIGN) break; // O_DIRECT 讀到不對齊的長度 = 檔尾
    }
    return (ssize_t)got;
}
