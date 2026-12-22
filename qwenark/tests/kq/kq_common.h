// qwenark kq 測試共用：簡單的 GGUF 目錄索引（只讀 tensor 表）、隨機區塊、CUDA 小工具
#pragma once
#include "kq.h"
#include "kq_cpu.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_runtime.h>
#include <dirent.h>
#include <fcntl.h>
#include <map>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

#define CK(x)                                                                                                                          \
    do {                                                                                                                               \
        cudaError_t e_ = (x);                                                                                                          \
        if (e_ != cudaSuccess) {                                                                                                       \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));                                         \
            exit(2);                                                                                                                   \
        }                                                                                                                              \
    } while (0)
#define KQ(x)                                                                                                                          \
    do {                                                                                                                               \
        int r_ = (x);                                                                                                                  \
        if (r_ != KQ_OK) {                                                                                                             \
            fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, kq_strerror(r_));                                                \
            exit(2);                                                                                                                   \
        }                                                                                                                              \
    } while (0)

// ---------------------------------------------------------------- GGUF
struct GT {
    std::string name, file;
    int type = 0;
    std::vector<uint64_t> dims;
    uint64_t off = 0; // 檔案內的位元組位移
    size_t bytes = 0;
    int K() const { return (int)dims[0]; }
    long rows() const { // 所有維度（除了 dims[0]）相乘
        long r = 1;
        for (size_t i = 1; i < dims.size(); i++) r *= (long)dims[i];
        return r;
    }
};

struct Gguf {
    std::map<std::string, GT> t;
    std::vector<std::string> order;
    bool open_dir(const char *dir) {
        std::vector<std::string> files;
        DIR *d = opendir(dir);
        if (!d) return false;
        while (dirent *e = readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 5 && n[0] != '.' && n.substr(n.size() - 5) == ".gguf") files.push_back(std::string(dir) + "/" + n);
        }
        closedir(d);
        std::sort(files.begin(), files.end());
        for (auto &f : files)
            if (!parse(f)) return false;
        return !t.empty();
    }
    const GT *get(const std::string &n) const {
        auto it = t.find(n);
        return it == t.end() ? nullptr : &it->second;
    }
    // [r0, r0 + n) 列的原始位元組（3D 時列 = expert·dims[1] + 列）
    std::vector<uint8_t> read_rows(const GT &g, long r0, long n) const {
        const size_t rb = kq_row_bytes(g.type, g.K());
        std::vector<uint8_t> v(rb * n);
        int fd = ::open(g.file.c_str(), O_RDONLY);
        if (fd < 0) { perror(g.file.c_str()); exit(2); }
        size_t got = 0;
        while (got < v.size()) {
            ssize_t k = pread(fd, v.data() + got, v.size() - got, (off_t)(g.off + r0 * rb + got));
            if (k <= 0) { perror("pread"); exit(2); }
            got += (size_t)k;
        }
        ::close(fd);
        return v;
    }

  private:
    static bool rd(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n; }
    template <class T> static T rv(FILE *f) {
        T v{};
        rd(f, &v, sizeof v);
        return v;
    }
    static std::string rs(FILE *f) {
        uint64_t n = rv<uint64_t>(f);
        std::string s(n, '\0');
        rd(f, s.data(), n);
        return s;
    }
    static void skip(FILE *f, uint32_t ty, uint64_t *align, const std::string &key) {
        static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (ty == 8) { rs(f); return; }
        if (ty == 9) {
            uint32_t at = rv<uint32_t>(f);
            uint64_t n = rv<uint64_t>(f);
            for (uint64_t i = 0; i < n; i++) skip(f, at, nullptr, "");
            return;
        }
        if (ty == 4 && key == "general.alignment" && align) { *align = rv<uint32_t>(f); return; }
        fseek(f, sz[ty], SEEK_CUR);
    }
    bool parse(const std::string &fn) {
        FILE *f = fopen(fn.c_str(), "rb");
        if (!f) return false;
        char mg[4];
        rd(f, mg, 4);
        if (memcmp(mg, "GGUF", 4)) { fclose(f); return false; }
        rv<uint32_t>(f);
        uint64_t nt = rv<uint64_t>(f), nkv = rv<uint64_t>(f), align = 32;
        for (uint64_t i = 0; i < nkv; i++) {
            std::string k = rs(f);
            skip(f, rv<uint32_t>(f), &align, k);
        }
        std::vector<GT> ts;
        for (uint64_t i = 0; i < nt; i++) {
            GT g;
            g.name = rs(f);
            g.file = fn;
            uint32_t nd = rv<uint32_t>(f);
            for (uint32_t d = 0; d < nd; d++) g.dims.push_back(rv<uint64_t>(f));
            g.type = (int)rv<uint32_t>(f);
            g.off = rv<uint64_t>(f);
            ts.push_back(g);
        }
        uint64_t d0 = ((uint64_t)ftell(f) + align - 1) / align * align;
        fclose(f);
        for (auto &g : ts) {
            g.off += d0;
            g.bytes = kq_row_bytes(g.type, g.K()) * g.rows();
            order.push_back(g.name);
            t[g.name] = g;
        }
        return true;
    }
};

// ---------------------------------------------------------------- 隨機區塊：位元組隨機，f16 欄位（d、dmin、m）換成有限值
static uint16_t rnd_half(std::mt19937 &rng, int emin = 5, int emax = 18) {
    const uint32_t s = rng() & 1, e = emin + rng() % (emax - emin + 1), m = rng() & 1023;
    return (uint16_t)(s << 15 | e << 10 | m);
}
static void fix_block_halves(int type, uint8_t *b, std::mt19937 &rng) {
    auto put = [&](int off) {
        uint16_t h = rnd_half(rng);
        memcpy(b + off, &h, 2);
    };
    switch (type) {
    case KQ_Q8_0: case KQ_IQ4_NL: case KQ_IQ4_XS: case KQ_IQ2_S: case KQ_IQ3_XXS: case KQ_IQ3_S: case KQ_Q2_0: put(0); break;
    case KQ_Q5_1: case KQ_Q4_K: case KQ_Q5_K: put(0); put(2); break;
    case KQ_Q6_K: put(208); break;
    case KQ_S3_K: case KQ_S4_K: case KQ_S5_K: case KQ_S6_K: case KQ_S2_E8P: case KQ_S8_K: put(0); break;
    default: break;
    }
}
// rows 列、每列 K 個值的隨機權重（GGUF 格式）
static std::vector<uint8_t> rnd_weights(int type, long rows, int K, std::mt19937 &rng) {
    const size_t rb = kq_row_bytes(type, K);
    std::vector<uint8_t> v(rb * rows);
    for (auto &c : v) c = (uint8_t)rng();
    if (type == KQ_F32) {
        std::normal_distribution<float> nd(0.f, 0.05f);
        float *p = (float *)v.data();
        for (size_t i = 0; i < v.size() / 4; i++) p[i] = nd(rng);
    } else if (type == KQ_F16 || type == KQ_BF16) {
        uint16_t *p = (uint16_t *)v.data();
        for (size_t i = 0; i < v.size() / 2; i++) {
            if (type == KQ_F16) p[i] = rnd_half(rng, 1, 16);
            else p[i] = (uint16_t)((rng() & 0x8000) | ((100 + rng() % 40) << 7) | (rng() & 127));
        }
    } else {
        const int bb = kq_block_bytes(type);
        for (size_t o = 0; o < v.size(); o += bb) fix_block_halves(type, v.data() + o, rng);
    }
    return v;
}

static const int kAllTypes[] = {KQ_F32, KQ_F16, KQ_BF16, KQ_Q5_1, KQ_Q8_0, KQ_Q4_K, KQ_Q5_K, KQ_Q6_K,
                                KQ_IQ4_NL, KQ_IQ4_XS, KQ_IQ2_S, KQ_IQ3_XXS, KQ_IQ3_S, KQ_Q2_0,
                                KQ_S3_K, KQ_S4_K, KQ_S5_K, KQ_S6_K, KQ_S2_E8P, KQ_S8_K};
static const int kStrataTypes[] = {KQ_S3_K, KQ_S4_K, KQ_S5_K, KQ_S6_K, KQ_S2_E8P, KQ_S8_K};

// S2_E8P 的 256×8 codebook：照 Strata engine（MIT License，Copyright (c) 2026 Niko1221 and the Strata contributors）
// src/q4lite/q4_codec.hpp 的 build_e8p_codebook（.strata 檔的 sq.e8p_tables 跟它相同）
static std::vector<uint8_t> e8p_codebook() {
    std::vector<uint8_t> out(2048);
    int n = 0;
    auto put = [&](const int (&v)[8]) {
        for (int j = 0; j < 8; ++j) out[n * 8 + j] = (uint8_t)v[j];
        ++n;
    };
    { const int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; put(v); }
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[a] = 2; v[b] = 2; put(v); }
    { const int v[8] = {1, 1, 1, 1, 1, 1, 1, 1}; put(v); }
    for (int a = 0; a < 8; ++a) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[a] = 4; put(v); }
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b)
            for (int c = b + 1; c < 8; ++c)
                for (int d = c + 1; d < 8; ++d) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[a] = v[b] = v[c] = v[d] = 2; put(v); }
    for (int a = 0; a < 8; ++a) { int v[8] = {1, 1, 1, 1, 1, 1, 1, 1}; v[a] = 3; put(v); }
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b)
            for (int c = b + 1; c < 8; ++c)
                for (int d = c + 1; d < 8; ++d)
                    for (int e = d + 1; e < 8; ++e)
                        for (int f = e + 1; f < 8; ++f) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[a] = v[b] = v[c] = v[d] = v[e] = v[f] = 2; put(v); }
    for (int a = 0; a < 8; ++a)
        for (int b = a + 1; b < 8; ++b) { int v[8] = {1, 1, 1, 1, 1, 1, 1, 1}; v[a] = 3; v[b] = 3; put(v); }
    for (int p4 = 0; p4 < 8; ++p4) {
        int rem[7], k = 0;
        for (int i = 0; i < 8; ++i)
            if (i != p4) rem[k++] = i;
        for (int i = 0; i < 7; ++i)
            for (int j = i + 1; j < 7; ++j)
                if (((p4 + rem[i] + rem[j]) % 2) == 0) { int v[8] = {0, 0, 0, 0, 0, 0, 0, 0}; v[p4] = 4; v[rem[i]] = 2; v[rem[j]] = 2; put(v); }
    }
    return out;
}
// CPU 與 GPU 都設成內建的 codebook
static void set_e8p() {
    const std::vector<uint8_t> t = e8p_codebook();
    kq_cpu_set_e8p_table(t.data());
    KQ(kq_set_e8p_table(t.data()));
}

// ---------------------------------------------------------------- .strata 檔：檔頭的段表（16 KiB 檔頭，0x20 起 64 B 一筆 <QQ32sIIQ>）
struct StrataFile {
    std::string path;
    uint64_t sec_off[8] = {}, sec_len[8] = {};
    bool open(const char *p) {
        path = p;
        std::vector<uint8_t> h(16384);
        if (!pread_all(h.data(), 0, h.size())) return false;
        if (memcmp(h.data(), "STRATA\0\x01", 8)) return false;
        uint16_t nsec;
        memcpy(&nsec, h.data() + 14, 2);
        for (int i = 0; i < nsec && i < 8; i++) {
            const uint8_t *e = h.data() + 0x20 + 64 * i;
            uint32_t sid;
            memcpy(&sid, e + 48, 4);
            if (sid >= 8) return false;
            memcpy(&sec_off[sid], e, 8);
            memcpy(&sec_len[sid], e + 8, 8);
        }
        return sec_len[3] && sec_len[4];
    }
    bool pread_all(void *dst, uint64_t off, size_t n) const {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        size_t got = 0;
        while (got < n) {
            ssize_t k = pread(fd, (uint8_t *)dst + got, n - got, (off_t)(off + got));
            if (k <= 0) break;
            got += (size_t)k;
        }
        ::close(fd);
        return got == n;
    }
    // 第 layer 層的 256 筆目錄
    std::vector<kq_sx_ent> dir(int layer) const {
        std::vector<kq_sx_ent> d(256);
        if (!pread_all(d.data(), sec_off[3] + (uint64_t)layer * 256 * 32, 256 * 32)) d.clear();
        return d;
    }
    std::vector<uint8_t> slab(const kq_sx_ent &e) const {
        std::vector<uint8_t> v(e.body_bytes);
        if (!pread_all(v.data(), sec_off[4] + e.body_offset, v.size())) v.clear();
        return v;
    }
};

template <class T> static T *dalloc(size_t n) {
    T *p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    return p;
}
template <class T> static T *dup(const std::vector<T> &v) {
    T *p = dalloc<T>(v.size());
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}
template <class T> static std::vector<T> down(const T *p, size_t n) {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

// 串流讀取頻寬（GB/s）：只讀的 kernel 讀 1 GiB，每個 thread 一次發 4 個 16 B 的 streaming load，grid 與每 thread 的寬度各試幾種，取最快
// （當成 GEMV 類 kernel 的位元組下限：下限 µs = 權重位元組 ÷ 這個頻寬）
template <int U> __global__ void k_bw(const uint4 *__restrict__ p, size_t n, unsigned *out) {
    uint32_t acc = 0;
    const size_t step = (size_t)gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i + (U - 1) * step < n; i += U * step) {
        uint4 v[U];
#pragma unroll
        for (int u = 0; u < U; u++) v[u] = __ldcs(p + i + u * step);
#pragma unroll
        for (int u = 0; u < U; u++) acc ^= v[u].x ^ v[u].y ^ v[u].z ^ v[u].w;
    }
    if (acc == 0x12345678u) *out = acc; // 不讓編譯器刪掉讀取
}
static inline double stream_bw_gbs() {
    const size_t bytes = (size_t)1 << 30, n = bytes / 16;
    uint4 *p = dalloc<uint4>(n);
    unsigned *o = dalloc<unsigned>(1);
    CK(cudaMemset(p, 1, bytes));
    int sms = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    double best = 0;
    for (int u : {1, 4})
        for (int bpm : {2, 4, 8, 16})
            for (int r = 0; r < 5; r++) {
                CK(cudaEventRecord(a, 0));
                if (u == 1) k_bw<1><<<sms * bpm, 512>>>(p, n, o);
                else k_bw<4><<<sms * bpm, 512>>>(p, n, o);
                CK(cudaEventRecord(b, 0));
                CK(cudaEventSynchronize(b));
                float ms;
                CK(cudaEventElapsedTime(&ms, a, b));
                best = std::max(best, bytes / (ms * 1e6));
            }
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    cudaFree(p);
    cudaFree(o);
    return best;
}
