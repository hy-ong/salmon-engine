// kpf 的 GGUF 原生路徑（Q8_0 dense GEMM、Q8_0 routed MoE、BF16 GEMM、不旋轉的 producer）：CPU 參考、切段不變性、真實 GGUF 權重、量測。
// 用法：kpf_q8_test [--gguf <主 GGUF 檔>] [--quick] <組…>
//   組：gemm（Q8_0 dense）、moe（Q8_0 routed）、bf16（BF16 GEMM 與 HC）、prod（不旋轉的 producer）、
//       bench-gemm、bench-moe、bench-bf16（量測；同一個 process 交錯量，印中位數）
// 整數路徑對 CPU 逐位元；浮點路徑（BF16）對 float64 量誤差。真實權重依 tensor 表的 offset 唯讀 pread 需要的列，不整檔載入。
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <functional>
#include <map>
#include <memory>
#include <chrono>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>
#include "kpf.h"
#include "kpf_ms.h"

#define CK(x)                                                                                                                          \
    do {                                                                                                                               \
        cudaError_t e_ = (x);                                                                                                          \
        if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(2); }       \
    } while (0)
#define KF(x)                                                                                                                          \
    do {                                                                                                                               \
        int r_ = (x);                                                                                                                  \
        if (r_) { fprintf(stderr, "%s:%d %s: %d (%s)\n", __FILE__, __LINE__, #x, r_, r_ > 0 ? cudaGetErrorString((cudaError_t)r_) : kpf_err_str(r_)); exit(2); } \
    } while (0)

static int g_fail = 0;
#define EXPECT(c, ...)                                                                                                                 \
    do {                                                                                                                               \
        if (!(c)) { g_fail++; printf("  FAIL: " __VA_ARGS__); printf("\n"); }                                                          \
    } while (0)

// ---------------------------------------------------------------- GGUF（只讀 tensor 表；pread 需要的列）
struct GT {
    std::string name;
    int type = 0;
    std::vector<uint64_t> dims;
    uint64_t off = 0;
};
static size_t row_bytes(int type, int K) { return type == 8 ? (size_t)K / 32 * 34 : type == 30 ? (size_t)K * 2 : (size_t)K * 4; }
struct Gguf {
    std::string fn;
    std::map<std::string, GT> t;
    bool open(const char *f) {
        fn = f;
        FILE *fp = fopen(f, "rb");
        if (!fp) return false;
        auto rd = [&](void *p, size_t n) { return fread(p, 1, n, fp) == n; };
        auto u32 = [&]() { uint32_t v = 0; rd(&v, 4); return v; };
        auto u64 = [&]() { uint64_t v = 0; rd(&v, 8); return v; };
        auto str = [&]() { std::string s(u64(), '\0'); rd(s.data(), s.size()); return s; };
        char mg[4];
        if (!rd(mg, 4) || memcmp(mg, "GGUF", 4)) { fclose(fp); return false; }
        u32();
        const uint64_t nt = u64(), nkv = u64();
        uint64_t align = 32;
        static const int sz[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        std::function<void(uint32_t, const std::string &)> skip = [&](uint32_t ty, const std::string &key) {
            if (ty == 8) { str(); return; }
            if (ty == 9) {
                const uint32_t at = u32();
                const uint64_t n = u64();
                for (uint64_t i = 0; i < n; i++) skip(at, "");
                return;
            }
            if (ty == 4 && key == "general.alignment") { align = u32(); return; }
            fseek(fp, sz[ty], SEEK_CUR);
        };
        for (uint64_t i = 0; i < nkv; i++) {
            const std::string k = str();
            skip(u32(), k);
        }
        std::vector<GT> ts;
        for (uint64_t i = 0; i < nt; i++) {
            GT g;
            g.name = str();
            const uint32_t nd = u32();
            for (uint32_t d = 0; d < nd; d++) g.dims.push_back(u64());
            g.type = (int)u32();
            g.off = u64();
            ts.push_back(g);
        }
        const uint64_t d0 = ((uint64_t)ftell(fp) + align - 1) / align * align;
        fclose(fp);
        for (auto &g : ts) {
            g.off += d0;
            t[g.name] = g;
        }
        return true;
    }
    const GT &get(const std::string &n) const {
        auto it = t.find(n);
        if (it == t.end()) { fprintf(stderr, "GGUF 沒有 %s\n", n.c_str()); exit(2); }
        return it->second;
    }
    // 第 r0 … r0 + n − 1 列（3D tensor：列 = expert·dims[1] + 列）
    std::vector<uint8_t> rows(const GT &g, long r0, long n) const {
        const size_t rb = row_bytes(g.type, (int)g.dims[0]);
        std::vector<uint8_t> v(rb * n);
        const int fd = ::open(fn.c_str(), O_RDONLY);
        if (fd < 0) { perror(fn.c_str()); exit(2); }
        size_t got = 0;
        while (got < v.size()) {
            const ssize_t k = pread(fd, v.data() + got, v.size() - got, (off_t)(g.off + r0 * rb + got));
            if (k <= 0) { perror("pread"); exit(2); }
            got += (size_t)k;
        }
        ::close(fd);
        return v;
    }
};

// ---------------------------------------------------------------- 小工具
template <class T> struct DBuf {
    T *p = nullptr;
    size_t n = 0;
    DBuf() = default;
    explicit DBuf(size_t n_) : n(n_) { CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T))); }
    DBuf(const DBuf &) = delete;
    ~DBuf() { if (p) cudaFree(p); }
    void up(const T *h, size_t k) { CK(cudaMemcpy(p, h, k * sizeof(T), cudaMemcpyHostToDevice)); }
    void up(const std::vector<T> &h) { up(h.data(), h.size()); }
    std::vector<T> down(size_t k) const {
        std::vector<T> h(k);
        CK(cudaMemcpy(h.data(), p, k * sizeof(T), cudaMemcpyDeviceToHost));
        return h;
    }
};
static float h2f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
static uint16_t rnd_half(std::mt19937 &rng, int emin, int emax) {
    const uint32_t s = rng() & 1, e = emin + rng() % (emax - emin + 1), m = rng() & 1023;
    return (uint16_t)(s << 15 | e << 10 | m);
}
// rows 列 Q8_0 的隨機權重：d 涵蓋次正規到大值，q 全範圍（含 −128）
static std::vector<uint8_t> rnd_q8(long rows, int K, std::mt19937 &rng) {
    std::vector<uint8_t> v(row_bytes(8, K) * rows);
    for (auto &c : v) c = (uint8_t)rng();
    for (size_t o = 0; o < v.size(); o += 34) {
        const int k = rng() % 16;
        const uint16_t d = k == 0 ? (uint16_t)(rng() & 0x83ff) /* 次正規 */ : k == 1 ? rnd_half(rng, 20, 24) : rnd_half(rng, 3, 14);
        memcpy(&v[o], &d, 2);
    }
    return v;
}
// S8_K 的隨機權重（量測對照用）：262 B superblock = fp16 D + 4 × u8 + 256 × int8
static std::vector<uint8_t> rnd_s8k(long rows, int K, std::mt19937 &rng) {
    std::vector<uint8_t> v((size_t)K / 256 * 262 * rows);
    for (auto &c : v) c = (uint8_t)rng();
    for (size_t o = 0; o < v.size(); o += 262) {
        const uint16_t d = rnd_half(rng, 3, 14);
        memcpy(&v[o], &d, 2);
    }
    return v;
}
// T × K 的 activation：常態、偶爾大值（重尾）、整組 64 個是 0、整列是 0
static std::vector<float> rnd_act(int T, int K, std::mt19937 &rng) {
    std::vector<float> x((size_t)T * K);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int t = 0; t < T; t++) {
        const int kind = rng() % 23;
        for (int k = 0; k < K; k++) {
            float v = nd(rng);
            if (rng() % 97 == 0) v *= 80.f;
            x[(size_t)t * K + k] = kind == 0 ? 0.f : v * (kind == 1 ? 1e-3f : 1.f);
        }
        for (int g = 0; g < K / 64; g++)
            if (rng() % 41 == 0)
                for (int k = 0; k < 64; k++) x[(size_t)t * K + g * 64 + k] = 0.f;
    }
    return x;
}

// kpf_q4_qa 的版面（host 複本）：q1 / q2 [T][K]（每 32 個值重新排列）、sc [T][K/64]（scale, Σ a 的位元）
struct QA {
    int T = 0, K = 0;
    std::vector<int8_t> q1, q2;
    std::vector<float> xs;
    // 原本第 k 個值的兩片（解開每 32 個值的重新排列：原本 8j + i → 4j + i、8j + 4 + i → 16 + 4j + i）
    int a1(int t, int k) const { return q1[(size_t)t * K + perm(k)]; }
    int a2(int t, int k) const { return q2[(size_t)t * K + perm(k)]; }
    static int perm(int k) {
        const int b = k & ~31, o = k & 31, j = o >> 3, i = o & 7;
        return b + (i < 4 ? 4 * j + i : 16 + 4 * j + i - 4);
    }
};
static QA qa_down(const kpf_q4a &a) {
    QA h;
    h.T = a.T, h.K = a.K;
    h.q1.resize((size_t)a.T * a.K);
    h.q2.resize((size_t)a.T * a.K);
    CK(cudaMemcpy(h.q1.data(), a.q1, h.q1.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.q2.data(), a.q2, h.q2.size(), cudaMemcpyDeviceToHost));
    std::vector<float2> sc((size_t)a.T * (a.K / 64));
    CK(cudaMemcpy(sc.data(), a.sc, sc.size() * 8, cudaMemcpyDeviceToHost));
    h.xs.resize(sc.size());
    for (size_t i = 0; i < sc.size(); i++) h.xs[i] = sc[i].x;
    return h;
}
// CPU 參考：qa4 的量化（kpf_q4_qa 同一套式子）。v：一組 64 個值 → 兩片（原本順序）與 scale
static void qa_ref64(const float *v, int8_t *p1, int8_t *p2, float *xs) {
    float am = 0.f;
    for (int i = 0; i < 64; i++) am = fmaxf(am, fabsf(v[i]));
    const float inv = am > 0.f ? 127.f / am : 0.f;
    for (int i = 0; i < 64; i++) {
        const float u = v[i] * inv, r = rintf(u), d = rintf((u - r) * 254.f);
        p1[i] = (int8_t)(int)r;
        p2[i] = (int8_t)(int)d;
    }
    *xs = am / (127.f * 254.f);
}

// ---------------------------------------------------------------- Q8_0 dense 的 CPU 參考（kpf_q4.h 的定義）
static float q8_ref_dot(const QA &a, int t, const uint8_t *wrow) {
    const int K = a.K;
    float acc = 0.f;
    for (int g = 0; g < K / 64; g++) {
        float u = 0.f;
        for (int c = 0; c < 2; c++) {
            const uint8_t *blk = wrow + (size_t)(2 * g + c) * 34;
            uint16_t dh;
            memcpy(&dh, blk, 2);
            const float d = h2f(dh);
            int i1 = 0, i2 = 0;
            for (int o = 0; o < 32; o++) {
                const int k = 64 * g + 32 * c + o, w = (int8_t)blk[2 + o];
                i1 += a.a1(t, k) * w;
                i2 += a.a2(t, k) * w;
            }
            const float v = (float)(254 * i1 + i2);
            u = c ? fmaf(v, d, u) : v * d;
        }
        acc = fmaf(u, a.xs[(size_t)t * (K / 64) + g], acc);
    }
    return acc;
}

// ---------------------------------------------------------------- gemm：Q8_0 dense
static bool same_bits(const float *a, const float *b, size_t n, size_t *bad = nullptr) {
    for (size_t i = 0; i < n; i++)
        if (memcmp(a + i, b + i, 4)) { if (bad) *bad = i; return false; }
    return true;
}
struct Shape { const char *name; int N, K; };

// 一個矩陣（W：N 列 Q8_0 原始位元組）：Tmax 列的 activation，GPU 全部列 vs CPU 抽樣列逐位元；
// 各 T（含小 T / 大 T 分支的邊界）× 各條強制路徑 × 段的起點，與 Tmax 一次做完的同一列逐位元；ACC / ROWS 模式
// kpf_q8pk_gemm2（k 與 v、gate 與 up 一次 launch）：第二個權重 = W 的列轉一格；兩個輸出與各自的 kpf_q8pk_gemm 逐位元相同
static void gemm2_case(const kpf_q4a &a, const std::vector<uint8_t> &W, int N, int K, int Tmax) {
    const size_t rb = row_bytes(8, K);
    std::vector<uint8_t> W2(W.begin(), W.begin() + (long)(rb * N));
    std::rotate(W2.begin(), W2.begin() + (long)rb, W2.end());
    DBuf<uint8_t> d1(rb * N), d2(rb * N), p1(kpf_q8pk_bytes(N, K)), p2(kpf_q8pk_bytes(N, K));
    d1.up(W.data(), rb * N);
    d2.up(W2);
    KF(kpf_q8pk_pack(0, d1.p, N, K, p1.p));
    KF(kpf_q8pk_pack(0, d2.p, N, K, p2.p));
    for (int T : {1, 209, 1024, Tmax}) {
        if (T > Tmax) continue;
        const size_t n = (size_t)T * N;
        DBuf<float> r1(n), r2(n), y1(n), y2(n);
        kpf_q4a s = a;
        s.T = T;
        KF(kpf_q8pk_gemm(0, &s, p1.p, N, r1.p, N, KPF_GM_STORE, nullptr, 0));
        KF(kpf_q8pk_gemm(0, &s, p2.p, N, r2.p, N, KPF_GM_STORE, nullptr, 0));
        CK(cudaMemset(y1.p, 0xff, n * 4));
        CK(cudaMemset(y2.p, 0xff, n * 4));
        KF(kpf_q8pk_gemm2(0, &s, p1.p, p2.p, N, y1.p, y2.p, N));
        CK(cudaDeviceSynchronize());
        EXPECT(same_bits(r1.down(n).data(), y1.down(n).data(), n) && same_bits(r2.down(n).data(), y2.down(n).data(), n),
               "gemm2 N %d K %d T %d %s：與分開做不同", N, K, T, a.q2 ? "兩片" : "單片");
    }
}
static void gemm_case(const char *name, const std::vector<uint8_t> &W, int N, int K, int Tmax, std::mt19937 &rng, bool quick) {
    printf("[gemm] %s N %d K %d Tmax %d\n", name, N, K, Tmax);
    DBuf<uint8_t> dW(W.size());
    dW.up(W);
    const std::vector<float> x = rnd_act(Tmax, K, rng);
    DBuf<float> dx(x.size());
    dx.up(x);
    DBuf<uint8_t> qb(kpf_q4_qa_bytes(Tmax, K));
    kpf_q4a a;
    KF(kpf_q4_qa(0, Tmax, K, dx.p, K, qb.p, &a));
    const QA ha = qa_down(a);
    // activation 的量化本身對 CPU（qa4 的式子）抽查：官方 kernel，這裡只確認 host 版面的解讀
    {
        int bad = 0;
        for (int t = 0; t < Tmax; t += std::max(1, Tmax / 37))
            for (int g = 0; g < K / 64; g++) {
                int8_t p1[64], p2[64];
                float xs;
                qa_ref64(&x[(size_t)t * K + 64 * g], p1, p2, &xs);
                for (int i = 0; i < 64; i++) bad += p1[i] != ha.a1(t, 64 * g + i) || p2[i] != ha.a2(t, 64 * g + i);
                bad += memcmp(&xs, &ha.xs[(size_t)t * (K / 64) + g], 4) != 0;
            }
        EXPECT(bad == 0, "activation 版面解讀 %d 個不同", bad);
    }
    DBuf<float> dy((size_t)Tmax * N), dy2((size_t)Tmax * N);
    kpf_q4_gemm_path(0);
    KF(kpf_q4_gemm(0, &a, dW.p, 8, N, dy.p, N, KPF_GM_STORE, nullptr));
    CK(cudaDeviceSynchronize());
    const std::vector<float> Y = dy.down((size_t)Tmax * N);
    // CPU 抽樣列（全部欄）
    std::vector<int> rows;
    for (int t = 0; t < Tmax; t += std::max(1, Tmax / (quick ? 9 : 41))) rows.push_back(t);
    rows.push_back(Tmax - 1);
    long nbad = 0, nnf = 0;
    std::vector<float> ref((size_t)rows.size() * N);
#pragma omp parallel for collapse(2) schedule(dynamic, 64)
    for (size_t i = 0; i < rows.size(); i++)
        for (int n = 0; n < N; n++) ref[i * N + n] = q8_ref_dot(ha, rows[i], W.data() + (size_t)n * row_bytes(8, K));
    for (size_t i = 0; i < rows.size(); i++)
        for (int n = 0; n < N; n++) {
            const float g = Y[(size_t)rows[i] * N + n];
            if (memcmp(&g, &ref[i * N + n], 4)) {
                if (nbad < 3) printf("  t %d n %d: GPU %.9g CPU %.9g\n", rows[i], n, g, ref[i * N + n]);
                nbad++;
            }
            nnf += !std::isfinite(g);
        }
    EXPECT(nbad == 0, "對 CPU 參考 %ld 個不同（%zu 列 × %d 欄）", nbad, rows.size(), N);
    EXPECT(nnf == 0, "%ld 個非有限值", nnf);
    // 切段 × 路徑：第 r0 列起 T 列，與一次做完逐位元
    std::vector<int> Ts = {1, 2, 8, 16, 32, 33, 48, 49, 64, 128, 129, 209, 2048, 4096};
    if (quick) Ts = {1, 33, 64, 209, 2048};
    long ncmp = 0;
    for (int T : Ts) {
        if (T > Tmax) continue;
        for (int path = 0; path <= 5; path++) {
            if (quick && path && T != 209) continue;
            const int r0 = T == Tmax ? 0 : (int)((T * 7919L + path * 131L) % (Tmax - T + 1));
            kpf_q4a s = a;
            s.q1 += (size_t)r0 * K;
            s.q2 += (size_t)r0 * K;
            s.sc = (const float2 *)a.sc + (size_t)r0 * (K / 64);
            s.T = T;
            kpf_q4_gemm_path(path);
            CK(cudaMemset(dy2.p, 0xff, (size_t)T * N * 4));
            KF(kpf_q4_gemm(0, &s, dW.p, 8, N, dy2.p, N, KPF_GM_STORE, nullptr));
            CK(cudaDeviceSynchronize());
            const std::vector<float> y2 = dy2.down((size_t)T * N);
            size_t bad;
            const bool ok = same_bits(y2.data(), Y.data() + (size_t)r0 * N, (size_t)T * N, &bad);
            EXPECT(ok, "T %d 起點 %d 路徑 %d：第 %zu 個（列 %zu）與一次做完不同 %.9g vs %.9g", T, r0, path, bad, bad / N, y2[bad], Y[(size_t)r0 * N + bad]);
            ncmp++;
        }
    }
    kpf_q4_gemm_path(0);
    // 預排權重複本（kpf_q8pk_*，N 是 128 的倍數時）：各 variant × 切段（同上的 T 與起點）× 一次做完，與 kpf_q4_gemm 逐位元
    long npk = 0;
    if (N % 128 == 0 && K % 128 == 0) {
        DBuf<uint8_t> pk(kpf_q8pk_bytes(N, K));
        KF(kpf_q8pk_pack(0, dW.p, N, K, pk.p));
        std::vector<int> Tp = {Tmax, 1, 33, 127, 128, 129, 209, 2048, 4096};
        if (quick) Tp = {Tmax, 1, 33, 209};
        for (int v : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}) {
            for (int T : Tp) {
                if (T > Tmax) continue;
                const int r0 = T == Tmax ? 0 : (int)((T * 7919L + v * 131L) % (Tmax - T + 1));
                kpf_q4a s = a;
                s.q1 += (size_t)r0 * K;
                s.q2 += (size_t)r0 * K;
                s.sc = (const float2 *)a.sc + (size_t)r0 * (K / 64);
                s.T = T;
                CK(cudaMemset(dy2.p, 0xff, (size_t)T * N * 4));
                KF(kpf_q8pk_gemm(0, &s, pk.p, N, dy2.p, N, KPF_GM_STORE, nullptr, v));
                CK(cudaDeviceSynchronize());
                const std::vector<float> y2 = dy2.down((size_t)T * N);
                size_t bad;
                const bool ok = same_bits(y2.data(), Y.data() + (size_t)r0 * N, (size_t)T * N, &bad);
                EXPECT(ok, "pk v%d T %d 起點 %d：第 %zu 個（列 %zu）不同 %.9g vs %.9g", v, T, r0, bad, bad / N, y2[bad], Y[(size_t)r0 * N + bad]);
                npk++;
            }
            // ACC / ROWS / F16（ldy > N），對 kpf_q4_gemm 同 mode
            const int T = std::min(Tmax, 209), ldy = N + 6;
            std::vector<float> y0((size_t)T * ldy), gr(T);
            for (auto &x0 : y0) x0 = (float)(rng() % 1000) / 7.f;
            for (auto &x0 : gr) x0 = (float)(rng() % 1000) / 333.f;
            DBuf<float> d1(y0.size()), d2(y0.size()), dg(T);
            dg.up(gr);
            kpf_q4a s = a;
            s.T = T;
            for (int mode : {KPF_GM_ACC, KPF_GM_ROWS, KPF_GM_F16}) {
                d1.up(y0);
                d2.up(y0);
                KF(kpf_q4_gemm(0, &s, dW.p, 8, N, d1.p, ldy, mode, dg.p));
                KF(kpf_q8pk_gemm(0, &s, pk.p, N, d2.p, ldy, mode, dg.p, v));
                const std::vector<float> o1 = d1.down(y0.size()), o2 = d2.down(y0.size());
                EXPECT(!memcmp(o1.data(), o2.data(), o1.size() * 4), "pk v%d mode %d 與 kpf_q4_gemm 不同", v, mode);
                npk++;
            }
        }
    }
    if (N % 128 == 0 && K % 128 == 0 && N <= 640) gemm2_case(a, W, N, K, Tmax);
    // ACC / ROWS（ldy > N）
    {
        const int T = std::min(Tmax, 209), ldy = N + 6;
        std::vector<float> y0((size_t)T * ldy), gr(T);
        for (auto &v : y0) v = (float)(rng() % 1000) / 7.f;
        for (auto &v : gr) v = (float)(rng() % 1000) / 333.f;
        DBuf<float> dacc(y0.size()), dg(T);
        dg.up(gr);
        kpf_q4a s = a;
        s.T = T;
        for (int mode : {KPF_GM_ACC, KPF_GM_ROWS}) {
            dacc.up(y0);
            KF(kpf_q4_gemm(0, &s, dW.p, 8, N, dacc.p, ldy, mode, dg.p));
            const std::vector<float> yo = dacc.down(y0.size());
            long bad = 0;
            for (int t = 0; t < T; t++)
                for (int c = 0; c < ldy; c++) {
                    const float base = c < N ? Y[(size_t)t * N + c] : 0.f;
                    const float want = c >= N ? y0[(size_t)t * ldy + c] : mode == KPF_GM_ACC ? y0[(size_t)t * ldy + c] + base : base * gr[t];
                    bad += memcmp(&want, &yo[(size_t)t * ldy + c], 4) != 0;
                }
            EXPECT(bad == 0, "mode %d：%ld 個不同", mode, bad);
        }
    }
    printf("  CPU 抽樣 %zu 列、切段 / 路徑比較 %ld 組、pk 比較 %ld 組\n", rows.size(), ncmp, npk);
}

static void grp_gemm(const Gguf *gg, bool quick) {
    std::mt19937 rng(12345);
    const Shape syn[] = {{"syn-small", 130, 512}, {"syn-2048", 258, 2048}, {"syn-4096", 520, 4096}, {"syn-8192", 66, 8192}, {"syn-pk", 384, 1280}};
    for (const Shape &s : syn) gemm_case(s.name, rnd_q8(s.N, s.K, rng), s.N, s.K, quick ? 1024 : 4096, rng, quick);
    if (!gg) return;
    struct R { const char *t; long r0, n; } reals[] = {
        {"blk.0.attn_qkv_gate.weight", 0, 8192}, {"blk.0.attn_qkv_gate.weight", 8192, 4096}, {"blk.0.ssm_out.weight", 0, 2048},
        {"blk.3.attn_q.weight", 0, 8192},        {"blk.3.attn_k.weight", 0, 512},           {"blk.3.attn_output.weight", 0, 2048},
        {"blk.0.ffn_gate_shexp.weight", 0, 512}, {"blk.0.ffn_down_shexp.weight", 0, 2048},  {"blk.1.ple_key.weight", 0, 8192},
        {"blk.39.ffn_up_shexp.weight", 0, 512},
    };
    for (const R &r : reals) {
        const GT &g = gg->get(r.t);
        if (g.type != 8) { printf("  %s 不是 Q8_0（%d），略過\n", r.t, g.type); continue; }
        char nm[160];
        snprintf(nm, sizeof nm, "%s[%ld:%ld]", r.t, r.r0, r.r0 + r.n);
        gemm_case(nm, gg->rows(g, r.r0, r.n), (int)r.n, (int)g.dims[0], quick ? 512 : 2048, rng, quick);
    }
}

// ---------------------------------------------------------------- bench-gemm：Q8_0 vs S8_K 同形狀，交錯量
static float time_ms(cudaEvent_t a, cudaEvent_t b) {
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms;
}
// 洗 L2：讀一遍（寫會留下髒線，量測時的回寫會吃掉頻寬）
__global__ void k_flush(const uint4 *p, size_t n, uint32_t *o) {
    uint32_t a = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) a ^= p[i].x ^ p[i].w;
    if (a == 0x9e3779b9u) *o = a;
}
static void l2_flush(const DBuf<uint8_t> &f) { k_flush<<<48 * 4, 256>>>((const uint4 *)f.p, f.n / 16, (uint32_t *)f.p); }

static void grp_bench_gemm(bool quick) {
    // 權重是冷的（每次量之前讀一遍 64 MiB 把 L2 洗掉）：prefill 每層的權重只讀一次，L2 留不住（GB10 L2 24 MiB）
    std::mt19937 rng(7);
    const Shape shp[] = {{"qkv", 8192, 2048}, {"z", 4096, 2048}, {"out/o", 2048, 4096}, {"k/v", 512, 2048},
                         {"sh g/u", 512, 2048}, {"sh down", 2048, 512}, {"ple val", 2048, 2048}};
    std::vector<int> Ts = {16, 32, 48, 64, 128, 209, 512, 2048, 4096, 8192};
    if (quick) Ts = {64, 2048};
    const int REP = 9, NP = 6; // 0 = S8_K（官方，自動）、1 = Q8_0 自動、2… = Q8_0 強制路徑 1…5（skq、128×128、128×64、128×32、64×32）
    DBuf<uint8_t> fl(64 << 20);
    CK(cudaMemset(fl.p, 1, fl.n));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    printf("[bench-gemm] µs（%d 次交錯、冷 L2 的中位數）；q8/s8k = S8_K 時間 ÷ Q8_0 自動時間；byte 下限 = 權重位元組 ÷ 273 GB/s；"
           "算力下限 = 2 片 × 2·T·N·K ÷ 249.3 TOPS\n", REP);
    printf("%-8s %5s %5s %5s | %8s %8s | %8s %8s %8s %8s %8s | %7s %7s | %6s\n", "shape", "T", "N", "K", "S8_K", "Q8_0", "p1 skq", "p2 128", "p3 64",
           "p4 32", "p5 6432", "byte↓", "mma↓", "q8/s8k");
    for (const Shape &s : shp) {
        const auto w8 = rnd_q8(s.N, s.K, rng), wk = rnd_s8k(s.N, s.K, rng);
        DBuf<uint8_t> d8(w8.size()), dk(wk.size());
        d8.up(w8);
        dk.up(wk);
        const int Tm = Ts.back();
        const auto x = rnd_act(Tm, s.K, rng);
        DBuf<float> dx(x.size()), dy((size_t)Tm * s.N);
        dx.up(x);
        DBuf<uint8_t> qb(kpf_q4_qa_bytes(Tm, s.K));
        kpf_q4a a;
        KF(kpf_q4_qa(0, Tm, s.K, dx.p, s.K, qb.p, &a));
        for (int T : Ts) {
            kpf_q4a b = a;
            b.T = T;
            std::vector<float> tv[NP + 1];
            auto run = [&](int i) {
                kpf_q4_gemm_path(i >= 2 ? i - 1 : 0);
                KF(kpf_q4_gemm(0, &b, i == 0 ? (const void *)dk.p : (const void *)d8.p, i == 0 ? 208 : 8, s.N, dy.p, s.N, KPF_GM_STORE, nullptr));
            };
            for (int i = 0; i <= NP; i++) run(i);
            for (int r = 0; r < REP; r++)
                for (int i = 0; i <= NP; i++) {
                    l2_flush(fl);
                    CK(cudaEventRecord(e0));
                    run(i);
                    CK(cudaEventRecord(e1));
                    CK(cudaEventSynchronize(e1));
                    tv[i].push_back(time_ms(e0, e1));
                }
            kpf_q4_gemm_path(0);
            auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return 1e3 * v[v.size() / 2]; };
            double m[NP + 1];
            for (int i = 0; i <= NP; i++) m[i] = med(tv[i]);
            const double lb_b = (double)w8.size() / 273e3, lb_c = 2.0 * 2.0 * T * s.N * s.K / 249.3e6;
            printf("%-8s %5d %5d %5d | %8.1f %8.1f | %8.1f %8.1f %8.1f %8.1f %8.1f | %7.1f %7.1f | %5.1f%%\n", s.name, T, s.N, s.K, m[0], m[1], m[2], m[3], m[4], m[5],
                   m[6], lb_b, lb_c, 100.0 * m[0] / m[1]);
        }
    }
}

// ---------------------------------------------------------------- exp-dg：dense Q8_0 的預排權重版（kpf_q8pk_gemm）vs 現行 kpf_q4_gemm
// env：DG_V（variant 清單，預設 "1,2"）、DG_T（T 清單，預設 512,2048,4096,8192）、DG_S（形狀：qkv,z,out）、DG_REP（預設 9）。
// 每個 T：輸出整個與現行逐位元比較（same / DIFF），冷 L2 交錯量 µs 中位數
static std::vector<int> env_list(const char *n, const char *def) {
    std::vector<int> v;
    const char *s = getenv(n);
    std::string t = s ? s : def;
    for (size_t p = 0; p < t.size();) {
        size_t q = t.find(',', p);
        if (q == std::string::npos) q = t.size();
        if (q > p) v.push_back(atoi(t.substr(p, q - p).c_str()));
        p = q + 1;
    }
    return v;
}
static void grp_exp_dg() {
    std::mt19937 rng(7);
    const Shape all[] = {{"qkv", 8192, 2048}, {"z", 4096, 2048}, {"out", 2048, 4096}, {"kv", 512, 2048}, {"shd", 2048, 512}, {"ple", 2048, 2048}};
    const std::vector<int> V = env_list("DG_V", "1,2"), Ts = env_list("DG_T", "512,2048,4096,8192");
    const char *ss = getenv("DG_S");
    const std::string sel = std::string(",") + (ss ? ss : "qkv,z,out") + ",";
    const int REP = getenv("DG_REP") ? atoi(getenv("DG_REP")) : 9;
    DBuf<uint8_t> fl(64 << 20);
    CK(cudaMemset(fl.p, 1, fl.n));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    printf("[exp-dg] µs（%d 次交錯、冷 L2 中位數）；v0 = 現行 kpf_q4_gemm；same = 輸出全部逐位元相同；mma↓ = 2 片 ÷ 124 TMAC/s\n", REP);
    for (const Shape &s : all) {
        if (sel.find(std::string(",") + s.name + ",") == std::string::npos) continue;
        const auto w8 = rnd_q8(s.N, s.K, rng);
        DBuf<uint8_t> d8(w8.size()), pk(kpf_q8pk_bytes(s.N, s.K));
        d8.up(w8);
        KF(kpf_q8pk_pack(0, d8.p, s.N, s.K, pk.p));
        const int Tm = *std::max_element(Ts.begin(), Ts.end());
        const auto x = rnd_act(Tm, s.K, rng);
        DBuf<float> dx(x.size()), dy((size_t)Tm * s.N), dz((size_t)Tm * s.N);
        dx.up(x);
        DBuf<uint8_t> qb(kpf_q4_qa_bytes(Tm, s.K));
        kpf_q4a a;
        KF(kpf_q4_qa(0, Tm, s.K, dx.p, s.K, qb.p, &a));
        for (int T : Ts) {
            kpf_q4a b = a;
            b.T = T;
            const int NV = (int)V.size();
            std::vector<std::vector<float>> tv(NV + 1);
            auto run = [&](int i, float *out) {
                if (i == 0) KF(kpf_q4_gemm(0, &b, d8.p, 8, s.N, out, s.N, KPF_GM_STORE, nullptr));
                else KF(kpf_q8pk_gemm(0, &b, pk.p, s.N, out, s.N, KPF_GM_STORE, nullptr, V[i - 1]));
            };
            run(0, dy.p);
            CK(cudaDeviceSynchronize());
            const std::vector<float> Y = dy.down((size_t)T * s.N);
            std::string chk;
            for (int i = 1; i <= NV; i++) {
                CK(cudaMemset(dz.p, 0xff, (size_t)T * s.N * 4));
                run(i, dz.p);
                CK(cudaDeviceSynchronize());
                const std::vector<float> Z = dz.down((size_t)T * s.N);
                chk += std::string(" v") + std::to_string(V[i - 1]) + (memcmp(Y.data(), Z.data(), Y.size() * 4) ? " DIFF" : " same");
            }
            for (int r = 0; r < REP; r++)
                for (int i = 0; i <= NV; i++) {
                    l2_flush(fl);
                    CK(cudaEventRecord(e0));
                    run(i, i ? dz.p : dy.p);
                    CK(cudaEventRecord(e1));
                    CK(cudaEventSynchronize(e1));
                    tv[i].push_back(time_ms(e0, e1));
                }
            auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return 1e3 * v[v.size() / 2]; };
            printf("%-4s T %5d | v0 %8.1f", s.name, T, med(tv[0]));
            for (int i = 1; i <= NV; i++) printf(" | v%d %8.1f (%+.1f%%)", V[i - 1], med(tv[i]), 100.0 * (med(tv[i]) / med(tv[0]) - 1));
            printf(" | mma↓ %.1f |%s\n", 2.0 * T * s.N * (double)s.K / 124e6, chk.c_str());
        }
    }
}

// ---------------------------------------------------------------- moe：Q8_0 routed expert
// 參考 = 已驗證的 primitive 依定義組合（GPU）：g / u = kpf_q4_gemm（Q8_0）、H = g / (1 + expf(−g))·u（同一個式子的 test kernel）、
// q(H) = kpf_q4_qa、y = kpf_q4_gemm（down，依 expert 收集的列）、合併在 CPU（y 先換成區塊 int16 的值（i16_ref），fmaf，k 由小到大）。
// kpf_q8_moe 的輸出要逐位元相同
constexpr int MD = 2048, MI = 512, MTOPK = 8;
static const size_t RB_D = (size_t)MD / 32 * 34, RB_I = (size_t)MI / 32 * 34, DN_OFF = 2 * (size_t)MI * RB_D, SLAB = DN_OFF + (size_t)MD * RB_I;
__global__ void k_silu_ref(int P, const int32_t *ids, int E, const float *G, const float *U, int ld, float *H) {
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)P * MI) return;
    const int p = (int)(i / MI), j = (int)(i % MI), t = p / MTOPK;
    const int e = ids[p];
    float h = 0.f;
    if (e >= 0 && e < E) {
        const float g = G[((size_t)e * (P / MTOPK) + t) * ld + j], u = U[((size_t)e * (P / MTOPK) + t) * ld + j];
        h = g / (1.0f + expf(-g)) * u;
    }
    H[i] = h;
}
// 列收集：dst 第 i 列 = src 第 idx[i] 列（q1、q2 各 K 位元組、sc K/64 個 float2）
__global__ void k_gather_qa(int n, const int *idx, int K, const int8_t *q1, const int8_t *q2, const float2 *sc, int8_t *d1, int8_t *d2, float2 *dsc) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const size_t s0 = (size_t)idx[r];
    for (int k = threadIdx.x; k < K; k += blockDim.x) {
        d1[(size_t)r * K + k] = q1[s0 * K + k];
        d2[(size_t)r * K + k] = q2[s0 * K + k];
    }
    for (int k = threadIdx.x; k < K / 64; k += blockDim.x) dsc[(size_t)r * (K / 64) + k] = sc[s0 * (K / 64) + k];
}
struct MoeSet {
    int E;
    DBuf<uint8_t> slabs;
    DBuf<kq_sx_ent> dir;
    kq_sxmoe m;
};
static void moe_build(MoeSet &M, const std::vector<std::vector<uint8_t>> &sl) {
    M.E = (int)sl.size();
    new (&M.slabs) DBuf<uint8_t>(SLAB * M.E);
    std::vector<kq_sx_ent> d(M.E);
    for (int e = 0; e < M.E; e++) {
        CK(cudaMemcpy(M.slabs.p + SLAB * e, sl[e].data(), SLAB, cudaMemcpyHostToDevice));
        memset(&d[e], 0, sizeof d[e]);
        d[e].expert_id = (uint16_t)e;
        d[e].gu_code = d[e].dn_code = KQ_SX_Q8_0;
        d[e].body_offset = SLAB * e;
        d[e].body_bytes = (uint32_t)SLAB;
        d[e].dn_offset = (uint32_t)DN_OFF;
    }
    new (&M.dir) DBuf<kq_sx_ent>(M.E);
    M.dir.up(d);
    M.m = kq_sxmoe{M.slabs.p, M.dir.p, M.E, MD, MI, MTOPK, 0};
}
static void rnd_route(int T, int E, std::mt19937 &rng, std::vector<int32_t> &ids, std::vector<float> &w10, bool holes) {
    ids.assign((size_t)T * MTOPK, -1);
    w10.assign((size_t)T * MTOPK, 0.f);
    for (int t = 0; t < T; t++) {
        std::vector<int> pick;
        while ((int)pick.size() < std::min(MTOPK, E)) {
            const int e = rng() % E;
            if (std::find(pick.begin(), pick.end(), e) == pick.end()) pick.push_back(e);
        }
        for (int k = 0; k < (int)pick.size(); k++) {
            ids[(size_t)t * MTOPK + k] = holes && rng() % 29 == 0 ? (rng() & 1 ? -1 : E + 3) : pick[k];
            w10[(size_t)t * MTOPK + k] = (float)(rng() % 10000 + 1) / 20000.f;
        }
    }
}
// y 的區塊 int16（kpf_q4.h 的 kpf_q8_moe 定義）：每 32 個值 amax、inv = 32767 / amax、q = clamp(rint(y·inv))、值 = q·(amax / 32767)
static void i16_ref(std::vector<float> &y) {
    for (size_t b = 0; b < y.size(); b += 32) {
        float am = 0.f;
        for (int j = 0; j < 32; j++) am = fmaxf(am, fabsf(y[b + j]));
        const float inv = am > 0.f ? 32767.f / am : 0.f, sv = am / 32767.f;
        for (int j = 0; j < 32; j++) y[b + j] = fminf(fmaxf(rintf(y[b + j] * inv), -32767.f), 32767.f) * sv;
    }
}
static void moe_case(const char *name, MoeSet &M, int Tmax, std::mt19937 &rng, bool quick) {
    printf("[moe] %s E %d Tmax %d\n", name, M.E, Tmax);
    const int E = M.E;
    std::vector<int32_t> ids;
    std::vector<float> w10;
    rnd_route(Tmax, E, rng, ids, w10, true);
    const auto x = rnd_act(Tmax, MD, rng);
    DBuf<float> dx(x.size());
    dx.up(x);
    DBuf<uint8_t> qb(kpf_q4_qa_bytes(Tmax, MD));
    kpf_q4a a;
    KF(kpf_q4_qa(0, Tmax, MD, dx.p, MD, qb.p, &a));
    DBuf<int32_t> dids(ids.size());
    dids.up(ids);
    DBuf<float> dw(w10.size());
    dw.up(w10);
    std::vector<float> out0((size_t)Tmax * MD);
    for (auto &v : out0) v = (float)((int)(rng() % 2001) - 1000) / 512.f;
    DBuf<float> dout(out0.size());
    DBuf<uint8_t> ws(kpf_q4_moe_ws_bytes(Tmax, &M.m));
    dout.up(out0);
    KF(kpf_q8_moe(0, &M.m, &a, dids.p, dw.p, Tmax, ws.p, dout.p, MD));
    CK(cudaDeviceSynchronize());
    const auto out = dout.down(out0.size());
    // 參考：每個 expert 的 g / u（全部 token）→ H（格子）→ q(H) → 依 expert 收集列做 down → y [P][D] → CPU 合併
    const int P = Tmax * MTOPK;
    DBuf<float> G((size_t)E * Tmax * MI), U((size_t)E * Tmax * MI), H((size_t)P * MI);
    for (int e = 0; e < E; e++) {
        const uint8_t *sl = M.slabs.p + SLAB * e;
        KF(kpf_q4_gemm(0, &a, sl, 8, MI, G.p + (size_t)e * Tmax * MI, MI, KPF_GM_STORE, nullptr));
        KF(kpf_q4_gemm(0, &a, sl + (size_t)MI * RB_D, 8, MI, U.p + (size_t)e * Tmax * MI, MI, KPF_GM_STORE, nullptr));
    }
    k_silu_ref<<<(unsigned)(((long)P * MI + 255) / 256), 256>>>(P, dids.p, E, G.p, U.p, MI, H.p);
    DBuf<uint8_t> hb(kpf_q4_qa_bytes(P, MI));
    kpf_q4a ha;
    KF(kpf_q4_qa(0, P, MI, H.p, MI, hb.p, &ha));
    DBuf<float> Y((size_t)P * MD);
    CK(cudaMemset(Y.p, 0, Y.n * 4));
    {
        DBuf<uint8_t> gb(kpf_q4_qa_bytes(P, MI));
        DBuf<int> didx(P);
        DBuf<float> yt((size_t)P * MD);
        for (int e = 0; e < E; e++) {
            std::vector<int> cells;
            for (int p = 0; p < P; p++) if (ids[p] == e) cells.push_back(p);
            if (cells.empty()) continue;
            const int n = (int)cells.size();
            didx.up(cells);
            kpf_q4a g;
            kpf_q4_qa_view(gb.p, n, MI, &g);
            k_gather_qa<<<n, 128>>>(n, didx.p, MI, ha.q1, ha.q2, (const float2 *)ha.sc, (int8_t *)g.q1, (int8_t *)g.q2, (float2 *)g.sc);
            // kpf_q4_qa_view 的版面以 n 列切；gather 寫的位置同（q1 [n][K]、q2 從 al256(n·K) 起、sc 從 2·al256(n·K) 起）
            KF(kpf_q4_gemm(0, &g, M.slabs.p + SLAB * e + DN_OFF, 8, MD, yt.p, MD, KPF_GM_STORE, nullptr));
            const auto yh = yt.down((size_t)n * MD);
            for (int i = 0; i < n; i++) CK(cudaMemcpy(Y.p + (size_t)cells[i] * MD, yh.data() + (size_t)i * MD, MD * 4, cudaMemcpyHostToDevice));
        }
    }
    auto yh = Y.down((size_t)P * MD);
    i16_ref(yh);
    long bad = 0, nnf = 0;
    for (int t = 0; t < Tmax; t++)
        for (int d = 0; d < MD; d++) {
            float v = 0.f;
            for (int k = 0; k < MTOPK; k++) {
                const int e = ids[(size_t)t * MTOPK + k];
                if (e < 0 || e >= E) continue;
                v = fmaf(w10[(size_t)t * MTOPK + k], yh[((size_t)t * MTOPK + k) * MD + d], v);
            }
            const float want = out0[(size_t)t * MD + d] + v, got = out[(size_t)t * MD + d];
            if (memcmp(&want, &got, 4)) {
                if (bad < 3) printf("  t %d d %d: GPU %.9g 參考 %.9g\n", t, d, got, want);
                bad++;
            }
            nnf += !std::isfinite(got);
        }
    EXPECT(bad == 0, "對組合參考 %ld 個不同", bad);
    EXPECT(nnf == 0, "%ld 個非有限值", nnf);
    // 切段：第 r0 列起 T 列（各自的 out 初值相同），與一次做完逐位元
    std::vector<int> Ts = {1, 8, 64, 209, 2048};
    if (quick) Ts = {1, 209};
    long ncmp = 0;
    for (int T : Ts) {
        if (T > Tmax) continue;
        const int r0 = T == Tmax ? 0 : (int)((T * 7919L) % (Tmax - T + 1));
        kpf_q4a s = a;
        s.q1 += (size_t)r0 * MD;
        s.q2 += (size_t)r0 * MD;
        s.sc = (const float2 *)a.sc + (size_t)r0 * (MD / 64);
        s.T = T;
        DBuf<float> o2((size_t)T * MD);
        o2.up(out0.data() + (size_t)r0 * MD, (size_t)T * MD);
        KF(kpf_q8_moe(0, &M.m, &s, dids.p + (size_t)r0 * MTOPK, dw.p + (size_t)r0 * MTOPK, T, ws.p, o2.p, MD));
        const auto y2 = o2.down((size_t)T * MD);
        size_t b;
        EXPECT(same_bits(y2.data(), out.data() + (size_t)r0 * MD, (size_t)T * MD, &b), "T %d 起點 %d：第 %zu 個不同", T, r0, b);
        ncmp++;
    }
    printf("  切段比較 %ld 組\n", ncmp);
}
static void grp_moe(const Gguf *gg, bool quick) {
    std::mt19937 rng(777);
    {
        MoeSet M;
        std::vector<std::vector<uint8_t>> sl(24);
        for (auto &v : sl) {
            v = rnd_q8(2 * MI, MD, rng);
            const auto dn = rnd_q8(MD, MI, rng);
            v.insert(v.end(), dn.begin(), dn.end());
        }
        moe_build(M, sl);
        moe_case("syn", M, quick ? 512 : 2048, rng, quick);
    }
    if (!gg) return;
    for (int L : {0, 39}) {
        char gn[64], un[64], dn[64];
        snprintf(gn, 64, "blk.%d.ffn_gate_exps.weight", L);
        snprintf(un, 64, "blk.%d.ffn_up_exps.weight", L);
        snprintf(dn, 64, "blk.%d.ffn_down_exps.weight", L);
        const GT &g = gg->get(gn), &u = gg->get(un), &d = gg->get(dn);
        if (g.type != 8 || u.type != 8 || d.type != 8) { printf("  第 %d 層 expert 不是 Q8_0，略過\n", L); continue; }
        const int E = quick ? 32 : 256;
        std::vector<std::vector<uint8_t>> sl(E);
        for (int e = 0; e < E; e++) {
            sl[e] = gg->rows(g, (long)e * MI, MI);
            const auto uu = gg->rows(u, (long)e * MI, MI), dd = gg->rows(d, (long)e * MD, MD);
            sl[e].insert(sl[e].end(), uu.begin(), uu.end());
            sl[e].insert(sl[e].end(), dd.begin(), dd.end());
        }
        MoeSet M;
        moe_build(M, sl);
        char nm[64];
        snprintf(nm, 64, "GGUF 第 %d 層", L);
        moe_case(nm, M, quick ? 256 : 2048, rng, quick);
    }
}

// ---------------------------------------------------------------- bf16：BF16 GEMM 與 GGUF 的 HC
static float bfv(uint16_t u) { const uint32_t v = (uint32_t)u << 16; float f; memcpy(&f, &v, 4); return f; }
static uint16_t bf_rn(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fffu + ((u >> 16) & 1u); return (uint16_t)(u >> 16); }
static std::vector<uint16_t> rnd_bfw(long n, std::mt19937 &rng, float sc) {
    std::vector<uint16_t> w(n);
    std::normal_distribution<float> nd(0.f, sc);
    for (auto &x : w) x = bf_rn(nd(rng));
    return w;
}
static const GT &gget(const Gguf &g, const std::string &n) { return g.t.count(n) ? g.get(n) : g.get(n + ".weight"); }
static std::vector<uint16_t> bf_rows(const Gguf &g, const std::string &name, long r0, long n) {
    const GT &t = gget(g, name);
    if (t.type != 30) { fprintf(stderr, "%s 不是 BF16（%d）\n", name.c_str(), t.type); exit(2); }
    const auto b = g.rows(t, r0, n);
    std::vector<uint16_t> w(b.size() / 2);
    memcpy(w.data(), b.data(), b.size());
    return w;
}
static std::vector<float> f32_rows(const Gguf &g, const std::string &name, long n) {
    const GT &t = gget(g, name);
    if (t.type != 0) { fprintf(stderr, "%s 不是 F32\n", name.c_str()); exit(2); }
    const auto b = g.rows(t, 0, 1);
    std::vector<float> v(n);
    memcpy(v.data(), b.data(), n * 4);
    return v;
}
// 誤差：e = |y − ref| / Σ_k |w_k·x_k|（以這個內積的 L1 正規化；FP32 依序累加的界 ≈ K·2⁻²⁴）
struct Err {
    double mx = 0, sum = 0;
    long n = 0;
    void add(double y, double ref, double l1) {
        if (l1 <= 0) return;
        const double e = fabs(y - ref) / l1;
        mx = std::max(mx, e), sum += e, n++;
    }
    double mean() const { return n ? sum / n : 0; }
};
static bool finite_all(const float *p, size_t n) {
    for (size_t i = 0; i < n; i++)
        if (!std::isfinite(p[i])) return false;
    return true;
}

static void bf_gemm_case(const char *name, const std::vector<uint16_t> &W, int N, int K, int Tmax, std::mt19937 &rng, bool quick) {
    printf("[bf16] %s N %d K %d Tmax %d\n", name, N, K, Tmax);
    const auto x = rnd_act(Tmax, K, rng);
    DBuf<uint16_t> dw(W.size());
    dw.up(W);
    DBuf<float> dx(x.size());
    dx.up(x);
    const int ldy = N + 2;
    DBuf<float> d1((size_t)Tmax * ldy), d2((size_t)Tmax * ldy);
    kpf_bf_path(0);
    KF(kpf_bf_gemm(0, Tmax, K, dx.p, K, dw.p, N, d1.p, ldy));
    CK(cudaDeviceSynchronize());
    const auto y1 = d1.down(d1.n);
    EXPECT(finite_all(y1.data(), y1.size()), "%s：輸出有 NaN / Inf", name);
    // 精度：前 NS 個 token × 全部 N 列，對 float64；同時算替代做法的誤差（CPU 模擬，只看 activation 的表示誤差 / FP32 累加）
    const int NS = std::min(Tmax, quick ? 16 : 48);
    Err eg, ehi, ehl, e32, e8;
    std::vector<double> rg(NS * (size_t)N), rhi(rg.size()), rhl(rg.size()), r32(rg.size()), rr(rg.size()), rl1(rg.size()), r8(rg.size());
    std::vector<float> xq((size_t)NS * K); // 官方 prefill 的 activation 精度（kpf_q4_qa 的兩片 int8）解量化
    for (int t = 0; t < NS; t++)
        for (int g = 0; g < K / 64; g++) {
            int8_t p1[64], p2[64];
            float xs;
            qa_ref64(&x[(size_t)t * K + g * 64], p1, p2, &xs);
            for (int i = 0; i < 64; i++) xq[(size_t)t * K + g * 64 + i] = (float)((254.0 * p1[i] + p2[i]) * xs);
        }
#pragma omp parallel for collapse(2) schedule(dynamic, 16)
    for (int t = 0; t < NS; t++)
        for (int n = 0; n < N; n++) {
            const float *xr = &x[(size_t)t * K];
            const uint16_t *wr = &W[(size_t)n * K];
            double ref = 0, l1 = 0, hi = 0, hl = 0, q8 = 0;
            float f32 = 0.f;
            for (int k = 0; k < K; k++) {
                const double w = bfv(wr[k]);
                const float h = bfv(bf_rn(xr[k])), l = bfv(bf_rn(xr[k] - h));
                ref += w * xr[k], l1 += fabs(w * xr[k]), hi += w * h, hl += w * ((double)h + l), q8 += w * xq[(size_t)t * K + k];
                f32 = fmaf((float)w, xr[k], f32);
            }
            const size_t i = (size_t)t * N + n;
            rr[i] = ref, rl1[i] = l1, rhi[i] = hi, rhl[i] = hl, r32[i] = f32, r8[i] = q8, rg[i] = y1[(size_t)t * ldy + n];
        }
    for (size_t i = 0; i < rr.size(); i++) {
        eg.add(rg[i], rr[i], rl1[i]), ehi.add(rhi[i], rr[i], rl1[i]), ehl.add(rhl[i], rr[i], rl1[i]), e32.add(r32[i], rr[i], rl1[i]), e8.add(r8[i], rr[i], rl1[i]);
    }
    printf("  對 float64 的 |誤差| / Σ|w·x|（max / 平均）：本 kernel（hi/lo 兩次 mma）%.2e / %.2e；只用 hi（一次 mma）%.2e / %.2e；"
           "hi+lo 的表示誤差 %.2e / %.2e；FP32 依序 fmaf（CUDA core）%.2e / %.2e；官方 prefill 的兩片 int8 activation %.2e / %.2e\n",
           eg.mx, eg.mean(), ehi.mx, ehi.mean(), ehl.mx, ehl.mean(), e32.mx, e32.mean(), e8.mx, e8.mean());
    // 門檻：比官方 prefill 的 activation（兩片 int8）準，且 max < 1e-5
    EXPECT(eg.mx < 1e-5 && eg.mx < e8.mx && eg.mean() < e8.mean(), "%s：誤差 %.3e（平均 %.3e）不比兩片 int8 的 %.3e（%.3e）小", name, eg.mx, eg.mean(), e8.mx,
           e8.mean());
    // 切段與路徑：任意起點的段與一次做完逐位元相同，兩種 tile 逐位元相同
    std::vector<int> Ts = {1, 8, 64, 209, 2048, 4096};
    if (quick) Ts = {1, 64, 209};
    int ncmp = 0;
    for (int T : Ts) {
        if (T > Tmax) continue;
        for (int path = 0; path <= 3; path++) {
            const int cuts[] = {0, std::min(T - 1, 64), std::min(T - 1, 7), T / 3};
            for (int c : cuts) {
                kpf_bf_path(path);
                CK(cudaMemset(d2.p, 0xff, d2.n * 4));
                if (c > 0) KF(kpf_bf_gemm(0, c, K, dx.p, K, dw.p, N, d2.p, ldy));
                KF(kpf_bf_gemm(0, T - c, K, dx.p + (size_t)c * K, K, dw.p, N, d2.p + (size_t)c * ldy, ldy));
                CK(cudaDeviceSynchronize());
                const auto y2 = d2.down((size_t)T * ldy);
                bool ok = true;
                for (int t = 0; t < T && ok; t++) ok = same_bits(&y1[(size_t)t * ldy], &y2[(size_t)t * ldy], N);
                EXPECT(ok, "%s：T %d 路徑 %d 切點 %d 與一次做完不同", name, T, path, c);
                ncmp++;
            }
        }
    }
    kpf_bf_path(0);
    printf("  切段 / 路徑比較 %d 組\n", ncmp);
}

// GGUF 的 HC：kpf_bf_hc_pre → down → mid → up。參考 = float64（由 GPU 寫回的 h' 起算），另外量 decode 的 kops_hcb 對同一個參考的誤差；
// h' 與 kops_hcb 的 h' 逐位元相同（同一個逐元素式子）；任意切段逐位元相同
struct HcW {
    std::vector<uint16_t> di, up; // di [260][HCD]（down 256 列 + inject 4 列）、up [HCD][256]
    std::vector<float> norm;      // [HCD]
};
// 另比 x 在 up 收尾量化（kpf_bf_hc_up_q）：x 與不量化的 up 逐位元相同、量化 = kpf_q8_hc_post(x) 逐位元相同
static void hc_case(const char *name, const HcW &w, int Tmax, std::mt19937 &rng, bool quick) {
    constexpr int HC = KOPS_HC, D = KOPS_D, HCD = KOPS_HCD, LR = KOPS_LR;
    printf("[hc] %s Tmax %d\n", name, Tmax);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> h((size_t)Tmax * HCD), out((size_t)Tmax * D), inj((size_t)Tmax * HC * HC);
    for (int t = 0; t < Tmax; t++) {
        const float sc = t % 5 == 0 ? 30.f : t % 7 == 0 ? 1e-2f : 1.f;
        for (int k = 0; k < HCD; k++) h[(size_t)t * HCD + k] = nd(rng) * sc * (1.f + (k / D));
    }
    for (auto &v : out) v = nd(rng);
    for (auto &v : inj) v = nd(rng);
    DBuf<uint16_t> dwd(w.di.size()), dwu(w.up.size());
    dwd.up(w.di);
    dwu.up(w.up);
    DBuf<float> dn(HCD), dh0(h.size()), dout(out.size()), dinj(inj.size());
    dn.up(w.norm);
    dh0.up(h);
    dout.up(out);
    dinj.up(inj);
    const uint16_t *wdown = dwd.p, *winj = dwd.p + (size_t)LR * HCD;
    DBuf<float> dh(h.size()), dr((size_t)Tmax * HC), dio((size_t)Tmax * HC * HC), dx((size_t)Tmax * D);
    DBuf<uint8_t> ws(kpf_bf_hc_ws_bytes(Tmax)), qb(kpf_q4_qa_bytes(Tmax, D)), qb2(kpf_q4_qa_bytes(Tmax, D));
    kpf_q4a qv, qv2;
    kpf_q4_qa_view(qb.p, Tmax, D, &qv);
    auto run = [&](int t0, int T, size_t wsT, bool q = false) {
        float *hp = dh.p + (size_t)t0 * HCD;
        const float *op = dout.p + (size_t)t0 * D, *ip = dinj.p + (size_t)t0 * HC * HC;
        float *rp = dr.p + (size_t)t0 * HC, *iop = dio.p + (size_t)t0 * HC * HC, *xp = dx.p + (size_t)t0 * D;
        KF(kpf_bf_hc_pre(0, T, hp, op, ip, dn.p, winj, rp, iop));
        KF(kpf_bf_hc_down(0, T, hp, rp, dn.p, wdown, ws.p));
        KF(kpf_bf_hc_mid(0, T, ws.p));
        if (q)
            KF(kpf_bf_hc_up_q(0, T, ws.p, dwu.p, hp, rp, dn.p, xp, (int8_t *)qv.q1 + (size_t)t0 * D, (int8_t *)qv.q2 + (size_t)t0 * D,
                              (float2 *)qv.sc + (size_t)t0 * (D / 64)));
        else KF(kpf_bf_hc_up(0, T, ws.p, dwu.p, hp, rp, dn.p, xp));
        (void)wsT;
    };
    auto qa_bytes = [&](const kpf_q4a &v, int T) { // q1、q2、sc 的前 T 列
        std::vector<uint8_t> b((size_t)T * D * 2 + (size_t)T * (D / 64) * 8);
        CK(cudaMemcpy(b.data(), v.q1, (size_t)T * D, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data() + (size_t)T * D, v.q2, (size_t)T * D, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data() + (size_t)T * D * 2, v.sc, (size_t)T * (D / 64) * 8, cudaMemcpyDeviceToHost));
        return b;
    };
    CK(cudaMemcpy(dh.p, dh0.p, h.size() * 4, cudaMemcpyDeviceToDevice));
    run(0, Tmax, Tmax);
    CK(cudaDeviceSynchronize());
    const auto H1 = dh.down(dh.n), R1 = dr.down(dr.n), I1 = dio.down(dio.n), X1 = dx.down(dx.n);
    EXPECT(finite_all(X1.data(), X1.size()) && finite_all(I1.data(), I1.size()), "%s：輸出有 NaN / Inf", name);
    // decode 的 kops_hcb（nb ≤ 72）：h'、x、inj_out
    const int NB = std::min(Tmax, (int)KOPS_HCB_NBMAX);
    DBuf<float> kh((size_t)NB * HCD), kio((size_t)NB * HC * HC), kx((size_t)NB * D);
    CK(cudaMemcpy(kh.p, dh0.p, kh.n * 4, cudaMemcpyDeviceToDevice));
    KF(kops_hcb(0, NB, kh.p, dout.p, dinj.p, dn.p, wdown, winj, dwu.p, kio.p, kx.p, nullptr));
    CK(cudaDeviceSynchronize());
    const auto KH = kh.down(kh.n), KI = kio.down(kio.n), KX = kx.down(kx.n);
    EXPECT(same_bits(H1.data(), KH.data(), KH.size()), "%s：h' 與 kops_hcb 不同", name);
    // float64 參考（由 h' 起算）
    const int NS = std::min(NB, quick ? 8 : 24);
    Err ex, ei, kex, kei, e8x, etr;
    std::vector<double> xr((size_t)NS * D), ir((size_t)NS * 16), xl1(xr.size()), il1(ir.size()), x8((size_t)NS * D), tr((size_t)NS * LR), tl1(tr.size());
    // 對照：官方 prefill 的做法（GEMM 的輸入量化成兩片 int8，kpf_q4_qa 的式子）在同一組權重上的誤差（CPU 模擬，權重原值、float64 累加）
    auto q2 = [](const double *in, int n, double *out) {
        for (int g = 0; g < n / 64; g++) {
            float f[64];
            int8_t p1[64], p2[64];
            float xs;
            for (int i = 0; i < 64; i++) f[i] = (float)in[g * 64 + i];
            qa_ref64(f, p1, p2, &xs);
            for (int i = 0; i < 64; i++) out[g * 64 + i] = (254.0 * p1[i] + p2[i]) * xs;
        }
    };
#pragma omp parallel for schedule(dynamic, 1)
    for (int t = 0; t < NS; t++) {
        const float *hp = &H1[(size_t)t * HCD];
        static thread_local std::vector<double> hq(HCD);
        double r[HC], hn[HCD], v[LR], ivl[HC][HC], il[HC][HC], v8[LR], vq[LR];
        for (int s = 0; s < HC; s++) {
            double ss = 0;
            for (int k = 0; k < D; k++) ss += (double)hp[s * D + k] * hp[s * D + k];
            r[s] = 1.0 / sqrt(ss / D + 1e-6);
            for (int k = 0; k < D; k++) hn[s * D + k] = hp[s * D + k] * r[s] * w.norm[s * D + k];
        }
        q2(hn, HCD, hq.data());
        for (int j = 0; j < LR; j++) {
            double a = 0, l = 0, a8 = 0;
            for (int k = 0; k < HCD; k++) {
                const double wv = bfv(w.di[(size_t)j * HCD + k]);
                a += wv * hn[k], l += fabs(wv * hn[k]), a8 += wv * hq[k];
            }
            tr[(size_t)t * LR + j] = a, tl1[(size_t)t * LR + j] = l;
            const double z = a / HC, z8 = a8 / HC;
            v[j] = z / (1 + exp(-z));
            v8[j] = z8 / (1 + exp(-z8));
        }
        q2(v8, LR, vq);
        for (int s = 0; s < HC; s++)
            for (int q = 0; q < HC; q++) {
                double a = 0, l = 0;
                for (int k = 0; k < D; k++) {
                    const double p = bfv(w.di[(size_t)(LR + q) * HCD + s * D + k]) * hn[s * D + k];
                    a += p, l += fabs(p);
                }
                ivl[s][q] = a, il[s][q] = l;
            }
        for (int i = 0; i < D; i++) {
            double m = 0, l = 0, m8 = 0;
            for (int s = 0; s < HC; s++) {
                double u = 0, u8 = 0;
                for (int j = 0; j < LR; j++) {
                    const double wv = bfv(w.up[(size_t)(s * D + i) * LR + j]);
                    u += wv * v[j], u8 += wv * vq[j];
                }
                const double sg = 1 / (1 + exp(-u));
                m += sg * hn[s * D + i], l += fabs(sg * hn[s * D + i]);
                m8 += hn[s * D + i] / (1 + exp(-u8)); // 兩片 int8 的 hn 只進 GEMM，mix 用原值（同官方 kpf_q4_hc_up）
            }
            xr[(size_t)t * D + i] = m / HC, xl1[(size_t)t * D + i] = l / HC, x8[(size_t)t * D + i] = m8 / HC;
        }
        for (int s = 0; s < HC; s++)
            for (int q = 0; q < HC; q++) ir[t * 16 + s * HC + q] = ivl[s][q], il1[t * 16 + s * HC + q] = il[s][q];
    }
    {
        const auto WS = ws.down(ws.n);
        const float *tp = (const float *)WS.data();
        for (int t = 0; t < NS; t++)
            for (int j = 0; j < LR; j++) {
                float a = tp[(size_t)t * LR + j];
                for (int q = 1; q < HC; q++) a += tp[(size_t)q * Tmax * LR + (size_t)t * LR + j];
                etr.add(a, tr[(size_t)t * LR + j], tl1[(size_t)t * LR + j]);
            }
    }
    for (int t = 0; t < NS; t++) {
        for (int i = 0; i < D; i++) {
            e8x.add(x8[(size_t)t * D + i], xr[(size_t)t * D + i], xl1[(size_t)t * D + i]);
            ex.add(X1[(size_t)t * D + i], xr[(size_t)t * D + i], xl1[(size_t)t * D + i]);
            kex.add(KX[(size_t)t * D + i], xr[(size_t)t * D + i], xl1[(size_t)t * D + i]);
        }
        for (int q = 0; q < HC; q++) { // inject：kops_hcb 寫的是 Σ_s（放在 s = 0 的位置之一）；比較 Σ_s 的總和
            double ref = 0, l = 0, g = 0;
            for (int s = 0; s < HC; s++) ref += ir[t * 16 + s * HC + q], l += il1[t * 16 + s * HC + q], g += I1[(size_t)t * 16 + s * HC + q];
            ei.add(g, ref, l);
            double k = 0;
            for (int s = 0; s < HC; s++) k += KI[(size_t)t * 16 + s * HC + q];
            kei.add(k, ref, l);
        }
    }
    printf("  down 的 t 對 float64（/ Σ|w·hn|）：kpf %.2e / %.2e\n", etr.mx, etr.mean());
    printf("  x 對 float64（|誤差| / Σ|σ·hn|，max / 平均）：kpf %.2e / %.2e；decode kops_hcb %.2e / %.2e；官方做法（兩片 int8 的 GEMM 輸入）%.2e / %.2e\n", ex.mx,
           ex.mean(), kex.mx, kex.mean(), e8x.mx, e8x.mean());
    printf("  inject Σ_s 對 float64：kpf %.2e / %.2e；decode kops_hcb %.2e / %.2e\n", ei.mx, ei.mean(), kei.mx, kei.mean());
    // 門檻：比官方 prefill 的做法（兩片 int8）準
    EXPECT(ex.mx < e8x.mx && ex.mean() < e8x.mean() && ei.mx < 1e-6, "%s：誤差（x %.3e / %.3e、inject %.3e）不比兩片 int8（%.3e / %.3e）小", name, ex.mx,
           ex.mean(), ei.mx, e8x.mx, e8x.mean());
    // 切段：任意切點逐位元相同（h'、r、inj_out、x）
    std::vector<int> cuts = {1, 8, 64, 209, 2048};
    int ncmp = 0;
    for (int c : cuts) {
        if (c >= Tmax || (quick && c > 209)) continue;
        CK(cudaMemcpy(dh.p, dh0.p, h.size() * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemset(dx.p, 0xff, dx.n * 4));
        run(0, c, c);
        run(c, Tmax - c, Tmax - c);
        CK(cudaDeviceSynchronize());
        const auto H2 = dh.down(dh.n), R2 = dr.down(dr.n), I2 = dio.down(dio.n), X2 = dx.down(dx.n);
        EXPECT(same_bits(H1.data(), H2.data(), H1.size()) && same_bits(R1.data(), R2.data(), R1.size()) && same_bits(I1.data(), I2.data(), I1.size()) &&
                   same_bits(X1.data(), X2.data(), X1.size()),
               "%s：切點 %d 與一次做完不同", name, c);
        ncmp++;
    }
    printf("  切段比較 %d 組\n", ncmp);
    // x 在 up 收尾量化：x、h'、r、inject 與不量化的一次做完逐位元相同，量化 = kpf_q8_hc_post(x)；切段的量化與一次做完相同
    CK(cudaMemcpy(dh.p, dh0.p, h.size() * 4, cudaMemcpyDeviceToDevice));
    run(0, Tmax, Tmax, true);
    CK(cudaDeviceSynchronize());
    {
        const auto H3 = dh.down(dh.n), R3 = dr.down(dr.n), I3 = dio.down(dio.n), X3 = dx.down(dx.n);
        EXPECT(same_bits(H1.data(), H3.data(), H1.size()) && same_bits(R1.data(), R3.data(), R1.size()) && same_bits(I1.data(), I3.data(), I1.size()) &&
                   same_bits(X1.data(), X3.data(), X1.size()),
               "%s：up 收尾量化時 h' / r / inject / x 與不量化不同", name);
        KF(kpf_q8_hc_post(0, Tmax, dx.p, nullptr, nullptr, nullptr, qb2.p, &qv2));
        CK(cudaDeviceSynchronize());
        const auto Q1 = qa_bytes(qv, Tmax), Q2 = qa_bytes(qv2, Tmax);
        EXPECT(Q1 == Q2, "%s：up 收尾的量化與 kpf_q8_hc_post(x) 不同", name);
        int nq = 0;
        for (int c : {1, 64, 209}) {
            if (c >= Tmax) continue;
            CK(cudaMemcpy(dh.p, dh0.p, h.size() * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemset(qb.p, 0x5a, qb.n));
            run(0, c, c, true);
            run(c, Tmax - c, Tmax - c, true);
            CK(cudaDeviceSynchronize());
            EXPECT(qa_bytes(qv, Tmax) == Q2, "%s：up 收尾量化切點 %d 與一次做完不同", name, c);
            nq++;
        }
        printf("  up 收尾量化：與 kpf_q8_hc_post 逐位元比較 + 切段 %d 組\n", nq);
        // 單片（kpf_bf_hc_up_q2）：兩片＋單片一次寫、只寫單片；兩片 = 上面，單片 = kpf_q8_qa1(x)；x 不變
        DBuf<uint8_t> qs(kpf_q4_qa_bytes(Tmax, D)), qs2(kpf_q4_qa_bytes(Tmax, D));
        kpf_q4a vs, vs2;
        KF(kpf_q8_qa1(0, Tmax, D, dx.p, D, qs2.p, &vs2));
        kpf_q4_qa_view(qs.p, Tmax, D, &vs);
        auto run2 = [&](bool two) {
            CK(cudaMemcpy(dh.p, dh0.p, h.size() * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemset(qb.p, 0x5a, qb.n));
            CK(cudaMemset(qs.p, 0x5a, qs.n));
            KF(kpf_bf_hc_pre(0, Tmax, dh.p, dout.p, dinj.p, dn.p, winj, dr.p, dio.p));
            KF(kpf_bf_hc_down(0, Tmax, dh.p, dr.p, dn.p, wdown, ws.p));
            KF(kpf_bf_hc_mid(0, Tmax, ws.p));
            KF(kpf_bf_hc_up_q2(0, Tmax, ws.p, dwu.p, dh.p, dr.p, dn.p, dx.p, two ? (int8_t *)qv.q1 : nullptr, two ? (int8_t *)qv.q2 : nullptr,
                               two ? (void *)qv.sc : nullptr, (int8_t *)vs.q1, (void *)vs.sc));
            CK(cudaDeviceSynchronize());
        };
        auto one_bytes = [&](const kpf_q4a &v, int T) {
            std::vector<uint8_t> b((size_t)T * D + (size_t)T * (D / 64) * 8);
            CK(cudaMemcpy(b.data(), v.q1, (size_t)T * D, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(b.data() + (size_t)T * D, v.sc, (size_t)T * (D / 64) * 8, cudaMemcpyDeviceToHost));
            return b;
        };
        const auto S2 = one_bytes(vs2, Tmax);
        run2(true);
        EXPECT(qa_bytes(qv, Tmax) == Q2 && one_bytes(vs, Tmax) == S2 && same_bits(dx.down(dx.n).data(), X1.data(), X1.size()),
               "%s：up_q2（兩片＋單片）與 hc_post(x) / qa1(x) / x 不同", name);
        run2(false);
        EXPECT(one_bytes(vs, Tmax) == S2 && same_bits(dx.down(dx.n).data(), X1.data(), X1.size()), "%s：up_q2（只單片）與 qa1(x) 不同", name);
        // h-i16 路徑（pre_hq → down_hq → mid_hq → up_hq_q2）：x = up_hq；兩片 = hc_post(x)、單片 = qa1(x)
        DBuf<short> hq0((size_t)Tmax * HCD), hq((size_t)Tmax * HCD);
        DBuf<float> hs0((size_t)Tmax * (HCD / 32)), hs((size_t)Tmax * (HCD / 32)), dx2((size_t)Tmax * D);
        KF(kpf_bf_h2q(0, (long)Tmax * HCD, dh0.p, hq0.p, hs0.p));
        auto runq = [&](int mode) { // 0 = up_hq、1 = 兩片＋單片、2 = 只單片
            CK(cudaMemcpy(hq.p, hq0.p, hq.n * 2, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(hs.p, hs0.p, hs.n * 4, cudaMemcpyDeviceToDevice));
            KF(kpf_bf_hc_pre_hq(0, Tmax, hq.p, hs.p, dout.p, dinj.p, dn.p, winj, dr.p, dio.p));
            KF(kpf_bf_hc_down_hq(0, Tmax, hq.p, hs.p, dr.p, dn.p, wdown, ws.p));
            KF(kpf_bf_hc_mid_hq(0, Tmax, ws.p));
            if (mode == 0) KF(kpf_bf_hc_up_hq(0, Tmax, ws.p, dwu.p, hq.p, hs.p, dr.p, dn.p, dx2.p));
            else KF(kpf_bf_hc_up_hq_q2(0, Tmax, ws.p, dwu.p, hq.p, hs.p, dr.p, dn.p, dx.p, mode == 1 ? (int8_t *)qv.q1 : nullptr,
                                       mode == 1 ? (int8_t *)qv.q2 : nullptr, mode == 1 ? (void *)qv.sc : nullptr, (int8_t *)vs.q1, (void *)vs.sc));
            CK(cudaDeviceSynchronize());
        };
        runq(0);
        KF(kpf_q8_hc_post(0, Tmax, dx2.p, nullptr, nullptr, nullptr, qb2.p, &qv2));
        KF(kpf_q8_qa1(0, Tmax, D, dx2.p, D, qs2.p, &vs2));
        CK(cudaDeviceSynchronize());
        const auto Q2h = qa_bytes(qv2, Tmax), S2h = one_bytes(vs2, Tmax);
        const auto X2h = dx2.down(dx2.n);
        CK(cudaMemset(qb.p, 0x5a, qb.n));
        CK(cudaMemset(qs.p, 0x5a, qs.n));
        runq(1);
        EXPECT(qa_bytes(qv, Tmax) == Q2h && one_bytes(vs, Tmax) == S2h && same_bits(dx.down(dx.n).data(), X2h.data(), X2h.size()),
               "%s：up_hq_q2（兩片＋單片）與 hc_post(x) / qa1(x) / x 不同", name);
        CK(cudaMemset(qs.p, 0x5a, qs.n));
        runq(2);
        EXPECT(one_bytes(vs, Tmax) == S2h, "%s：up_hq_q2（只單片）與 qa1(x) 不同", name);
        printf("  單片：up_q2 / up_hq_q2（兩片＋單片、只單片）比過\n");
    }
}

static void grp_bf16(const Gguf *gg, bool quick) {
    std::mt19937 rng(1601);
    const int Tm = quick ? 512 : 4096;
    bf_gemm_case("syn 640×2048", rnd_bfw(640L * 2048, rng, 0.02f), 640, 2048, Tm, rng, quick);
    bf_gemm_case("syn 130×4096", rnd_bfw(130L * 4096, rng, 0.02f), 130, 4096, Tm, rng, quick);
    HcW sw;
    sw.di = rnd_bfw(260L * KOPS_HCD, rng, 0.01f);
    sw.up = rnd_bfw((long)KOPS_HCD * KOPS_LR, rng, 0.05f);
    sw.norm.resize(KOPS_HCD);
    {
        std::normal_distribution<float> nd(1.f, 0.2f);
        for (auto &v : sw.norm) v = nd(rng);
    }
    hc_case("syn", sw, quick ? 256 : 2048, rng, quick);
    if (!gg) return;
    for (int L : {3, 39}) {
        char q[96], k[96];
        snprintf(q, sizeof q, "blk.%d.indexer.q_proj", L);
        snprintf(k, sizeof k, "blk.%d.indexer.k_proj", L);
        if (!gg->t.count(q) && !gg->t.count(std::string(q) + ".weight")) continue;
        auto W = bf_rows(*gg, q, 0, 512);
        const auto Wk = bf_rows(*gg, k, 0, 128);
        W.insert(W.end(), Wk.begin(), Wk.end());
        char nm[96];
        snprintf(nm, sizeof nm, "blk.%d.indexer [q 512 | k 128]", L);
        bf_gemm_case(nm, W, 640, 2048, quick ? 512 : 2048, rng, quick);
    }
    for (const char *p : {"blk.0.hc_attn", "blk.20.hc_ffn"}) {
        HcW w;
        w.di = bf_rows(*gg, std::string(p) + "_down_inject", 0, 260);
        w.up = bf_rows(*gg, std::string(p) + "_up", 0, KOPS_HCD);
        w.norm = f32_rows(*gg, std::string(p) + "_norm", KOPS_HCD);
        hc_case(p, w, quick ? 256 : 2048, rng, quick);
    }
}

// ---------------------------------------------------------------- prod：不旋轉的 producer
__global__ void k_silu_mul(int n, const float *g, const float *u, float *y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { const float x = g[i]; y[i] = __fmul_rn(x / (1.0f + __expf(-x)), u[i]); }
}
// 單片的 host 複本：q1 = q、xs = 每 32 個一個 scale（[T][K/32]，sc 的 float2 攤開）
static QA qa_down_one(const kpf_q4a &a) {
    QA h;
    h.T = a.T, h.K = a.K;
    h.q1.resize((size_t)a.T * a.K);
    CK(cudaMemcpy(h.q1.data(), a.q1, h.q1.size(), cudaMemcpyDeviceToHost));
    h.xs.resize((size_t)a.T * (a.K / 32));
    CK(cudaMemcpy(h.xs.data(), a.sc, h.xs.size() * 4, cudaMemcpyDeviceToHost));
    return h;
}
static bool one_same(const kpf_q4a &a, const kpf_q4a &b) {
    const QA x = qa_down_one(a), y = qa_down_one(b);
    return x.q1 == y.q1 && same_bits(x.xs.data(), y.xs.data(), x.xs.size());
}
static bool qa_same(const kpf_q4a &a, const kpf_q4a &b, int T, int K) {
    const QA x = qa_down(a), y = qa_down(b);
    (void)T, (void)K;
    return x.q1 == y.q1 && x.q2 == y.q2 && same_bits(x.xs.data(), y.xs.data(), x.xs.size());
}
static void fwht128(double *v) {
    for (int len = 1; len < 128; len <<= 1)
        for (int i = 0; i < 128; i += 2 * len)
            for (int j = i; j < i + len; j++) { const double a = v[j], b = v[j + len]; v[j] = a + b, v[j + len] = a - b; }
    for (int i = 0; i < 128; i++) v[i] /= sqrt(128.0);
}
static void prod_post(int T, std::mt19937 &rng) {
    const int D = KOPS_D;
    const auto x = rnd_act(T, D, rng);
    DBuf<float> dx(x.size());
    dx.up(x);
    DBuf<uint8_t> b1(kpf_q4_qa_bytes(T, D)), b2(kpf_q4_qa_bytes(T, D));
    kpf_q4a a1, a2;
    KF(kpf_q4_qa(0, T, D, dx.p, D, b1.p, &a1));
    KF(kpf_q8_hc_post(0, T, dx.p, nullptr, nullptr, nullptr, b2.p, &a2));
    CK(cudaDeviceSynchronize());
    EXPECT(qa_same(a1, a2, T, D), "hc_post_nr T %d：與 kpf_q4_qa(x) 不同", T);
    const auto wa = rnd_bfw(32L * D, rng, 0.02f), wb = rnd_bfw(32L * D, rng, 0.02f);
    DBuf<uint16_t> dwa(wa.size()), dwb(wb.size());
    dwa.up(wa);
    dwb.up(wb);
    DBuf<float> ab1((size_t)T * 64), ab2((size_t)T * 64);
    DBuf<uint8_t> b3(kpf_q4_qa_bytes(T, D));
    kpf_q4a a3;
    KF(kpf_q4_hc_post(0, T, dx.p, dwa.p, dwb.p, ab1.p, b3.p, &a3));
    KF(kpf_q8_hc_post(0, T, dx.p, dwa.p, dwb.p, ab2.p, b2.p, &a2));
    CK(cudaDeviceSynchronize());
    const auto A1 = ab1.down(ab1.n), A2 = ab2.down(ab2.n);
    EXPECT(qa_same(a1, a2, T, D), "hc_post_ab_nr T %d：量化與 kpf_q4_qa(x) 不同", T);
    EXPECT(same_bits(A1.data(), A2.data(), A1.size()), "hc_post_ab_nr T %d：a / b 與官方 kpf_q4_hc_post 不同", T);
    // 單片（kpf_q8_hc_post2）：只單片、兩片＋單片；= kpf_q8_qa1(x)，兩片 = 上面，a / b 不變
    DBuf<uint8_t> b4(kpf_q4_qa_bytes(T, D)), b5(kpf_q4_qa_bytes(T, D));
    kpf_q4a a4, a5;
    KF(kpf_q8_qa1(0, T, D, dx.p, D, b4.p, &a4));
    for (int ab = 0; ab < 2; ab++)
        for (int both = 0; both < 2; both++) {
            CK(cudaMemset(b5.p, 0x5a, b5.n));
            CK(cudaMemset(b2.p, 0x5a, b2.n));
            KF(kpf_q8_hc_post2(0, T, dx.p, ab ? dwa.p : nullptr, ab ? dwb.p : nullptr, ab ? ab2.p : nullptr, both ? b2.p : nullptr, both ? &a2 : nullptr, b5.p, &a5));
            CK(cudaDeviceSynchronize());
            EXPECT(!a5.q2 && one_same(a4, a5), "hc_post2 ab %d both %d T %d：單片與 kpf_q8_qa1(x) 不同", ab, both, T);
            if (both) EXPECT(qa_same(a1, a2, T, D), "hc_post2 ab %d T %d：兩片與 kpf_q4_qa(x) 不同", ab, T);
            if (ab) EXPECT(same_bits(A1.data(), ab2.down(ab2.n).data(), A1.size()), "hc_post2 T %d：a / b 不同", T);
        }
}
static void prod_silu(int T, int K, std::mt19937 &rng) {
    const auto g = rnd_act(T, K, rng), u = rnd_act(T, K, rng);
    DBuf<float> dg(g.size()), du(u.size()), dy(g.size());
    dg.up(g);
    du.up(u);
    k_silu_mul<<<(unsigned)((g.size() + 255) / 256), 256>>>((int)g.size(), dg.p, du.p, dy.p);
    DBuf<uint8_t> b1(kpf_q4_qa_bytes(T, K)), b2(kpf_q4_qa_bytes(T, K));
    kpf_q4a a1, a2;
    KF(kpf_q4_qa(0, T, K, dy.p, K, b1.p, &a1));
    KF(kpf_q8_qa_silu(0, T, K, dg.p, du.p, K, b2.p, &a2));
    CK(cudaDeviceSynchronize());
    EXPECT(qa_same(a1, a2, T, K), "qa_silu_nr T %d K %d：與 silu(g)·u 再 kpf_q4_qa 不同", T, K);
    DBuf<uint8_t> b3(kpf_q4_qa_bytes(T, K)), b4(kpf_q4_qa_bytes(T, K));
    kpf_q4a a3, a4;
    KF(kpf_q8_qa1(0, T, K, dy.p, K, b3.p, &a3));
    KF(kpf_q8_qa_silu_dc1(0, T, K, dg.p, du.p, K, b4.p, &a4, 1));
    CK(cudaDeviceSynchronize());
    EXPECT(!a4.q2 && one_same(a3, a4), "qa_silu_dc1 T %d K %d：單片與 silu(g)·u 再 kpf_q8_qa1 不同", T, K);
}
// DeltaNet：同一組輸入跑 flags 0（官方，qo = FWHT 的量化）與 KPF_GDN_QNR；gy、狀態逐位元相同，QNR 的 qo = kpf_q4_qa(gy)
static void prod_gdn(int T, bool in16, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> qkv((size_t)T * 8192), z((size_t)T * 4096), ab((size_t)T * 32 * 2), cw(8192 * 4), An(32), dtb(32), nw(128), cst(3 * 8192),
        S(32 * 128 * 128);
    for (auto &v : qkv) v = nd(rng) * 0.5f;
    for (auto &v : z) v = nd(rng);
    for (auto &v : ab) v = nd(rng);
    for (auto &v : cw) v = nd(rng) * 0.3f;
    for (auto &v : An) v = -expf(nd(rng) * 0.5f);
    for (auto &v : dtb) v = nd(rng) * 0.5f;
    for (auto &v : nw) v = 1.f + 0.1f * nd(rng);
    for (auto &v : cst) v = nd(rng) * 0.5f;
    for (auto &v : S) v = nd(rng) * 0.05f;
    std::vector<uint16_t> qh(qkv.size()), zh(z.size());
    for (size_t i = 0; i < qkv.size(); i++) qh[i] = __half_as_ushort(__float2half_rn(qkv[i]));
    for (size_t i = 0; i < z.size(); i++) zh[i] = __half_as_ushort(__float2half_rn(z[i]));
    DBuf<float> dq(qkv.size()), dz(z.size()), dab(ab.size()), dcw(cw.size()), dA(32), ddt(32), dnw(128), c0(cst.size()), s0(S.size());
    DBuf<uint16_t> dqh(qh.size()), dzh(zh.size());
    dq.up(qkv), dz.up(z), dab.up(ab), dcw.up(cw), dA.up(An), ddt.up(dtb), dnw.up(nw), c0.up(cst), s0.up(S), dqh.up(qh), dzh.up(zh);
    DBuf<float> c1(cst.size()), s1(S.size()), gy1((size_t)T * 4096), c2(cst.size()), s2(S.size()), gy2((size_t)T * 4096), c3(cst.size()), s3(S.size()),
        gy3((size_t)T * 4096);
    DBuf<uint8_t> q1(kpf_q4_qa_bytes(T, 4096)), q2(kpf_q4_qa_bytes(T, 4096)), q3(kpf_q4_qa_bytes(T, 4096));
    kpf_q4a v1, v2, v3;
    kpf_q4_qa_view(q1.p, T, 4096, &v1);
    kpf_q4_qa_view(q2.p, T, 4096, &v2);
    auto run = [&](int flags, float *c, float *s, float *gy, const kpf_q4a *v) {
        CK(cudaMemcpy(c, c0.p, c0.n * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(s, s0.p, s0.n * 4, cudaMemcpyDeviceToDevice));
        kpf_gdn_seq q = {};
        q.T = T, q.qkv = in16 ? (const void *)dqh.p : (const void *)dq.p, q.a = dab.p, q.b = dab.p + 32, q.z = in16 ? (const void *)dzh.p : (const void *)dz.p;
        q.conv_st = c, q.S = s, q.gy = gy;
        if (v) q.qo = {(int8_t *)v->q1, (int8_t *)v->q2, (void *)v->sc};
        KF(kpf_gdn(0, 1, &q, 64, {dcw.p, KOPS_F32}, dA.p, {ddt.p, KOPS_F32}, {dnw.p, KOPS_F32}, flags));
    };
    const int f16 = in16 ? KPF_GDN_IN16 : 0;
    // 有 qo 時 gy 不讀不寫：官方（gy1）與 QNR 的 gy 參考（gy3）都用 qo = NULL；狀態三次都要相同
    run(f16, c1.p, s1.p, gy1.p, nullptr);
    run(f16 | KPF_GDN_QNR, c2.p, s2.p, gy2.p, &v2);
    run(f16 | KPF_GDN_QNR, c3.p, s3.p, gy3.p, nullptr);
    CK(cudaDeviceSynchronize());
    const auto G1 = gy1.down(gy1.n), G3 = gy3.down(gy3.n), C1 = c1.down(c1.n), C2 = c2.down(c2.n), S1 = s1.down(s1.n), S2 = s2.down(s2.n),
               C3 = c3.down(c3.n), S3 = s3.down(s3.n);
    EXPECT(same_bits(G1.data(), G3.data(), G1.size()) && same_bits(C1.data(), C2.data(), C1.size()) && same_bits(S1.data(), S2.data(), S1.size()) &&
               same_bits(C1.data(), C3.data(), C1.size()) && same_bits(S1.data(), S3.data(), S1.size()),
           "gdn QNR T %d in16 %d：gy / 狀態與官方不同", T, (int)in16);
    EXPECT(finite_all(G3.data(), G3.size()), "gdn QNR T %d：gy 有 NaN / Inf", T);
    KF(kpf_q4_qa(0, T, 4096, gy3.p, 4096, q3.p, &v3));
    CK(cudaDeviceSynchronize());
    EXPECT(qa_same(v2, v3, T, 4096), "gdn QNR T %d in16 %d：qo 與 kpf_q4_qa(gy) 不同", T, (int)in16);
    // 單片的 qo（q2 = NULL）= kpf_q8_qa1(gy)，狀態不變
    DBuf<uint8_t> q4(kpf_q4_qa_bytes(T, 4096)), q5(kpf_q4_qa_bytes(T, 4096));
    kpf_q4a v4, v5;
    kpf_q4_qa_view(q4.p, T, 4096, &v4);
    v4.q2 = nullptr;
    run(f16 | KPF_GDN_QNR, c2.p, s2.p, gy2.p, &v4);
    KF(kpf_q8_qa1(0, T, 4096, gy3.p, 4096, q5.p, &v5));
    CK(cudaDeviceSynchronize());
    EXPECT(one_same(v4, v5) && same_bits(C1.data(), c2.down(c2.n).data(), C1.size()) && same_bits(S1.data(), s2.down(s2.n).data(), S1.size()),
           "gdn QNR T %d in16 %d：單片 qo 與 kpf_q8_qa1(gy) 不同或狀態變了", T, (int)in16);
    if (in16) return;
    // 分段版（kpf_gdn_sp）與 nf：兩個序列（T 與約 T / 3 個 token，第一個有段中檢查點）的 qo、S、conv、檢查點與 kpf_gdn 逐位元相同；
    // 第二輪在第二個序列的 S 放一個 NaN：只有它的 nf 變 1
    const int T2 = std::max(1, T / 3), ns = T > 64 ? 1 : 0;
    struct Out {
        DBuf<float> c, s, mc, ms;
        DBuf<uint8_t> q;
        DBuf<int32_t> nf;
        kpf_q4a v;
        Out(int T, int T2) : c(2 * 3 * 8192), s(2 * 32 * 128 * 128), mc(3 * 8192), ms(32 * 128 * 128), q(kpf_q4_qa_bytes(T + T2, 4096)), nf(2) {
            kpf_q4_qa_view(q.p, T + T2, 4096, &v);
        }
    };
    DBuf<uint8_t> ws(kpf_gdn_sp_bytes(4));
    auto run2 = [&](Out &o, int nq, bool one, bool nan, int B) { // B = 0：kpf_gdn（不帶 nf）；−1：kpf_gdn 帶 nf；> 0：kpf_gdn_sp
        for (DBuf<float> *b : {&o.c, &o.s, &o.mc, &o.ms}) CK(cudaMemset(b->p, 0, b->n * 4));
        CK(cudaMemset(o.q.p, 0, o.q.n));
        CK(cudaMemset(o.nf.p, 0, 8));
        kpf_gdn_seq q[2] = {};
        for (int i = 0; i < nq; i++) {
            float *c = o.c.p + (size_t)i * 3 * 8192, *st = o.s.p + (size_t)i * 32 * 128 * 128;
            CK(cudaMemcpy(c, c0.p, c0.n * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(st, s0.p, s0.n * 4, cudaMemcpyDeviceToDevice));
            const size_t r = i ? T : 0;
            q[i].T = i ? T2 : T, q[i].qkv = dq.p, q[i].a = dab.p, q[i].b = dab.p + 32, q[i].z = dz.p, q[i].conv_st = c, q[i].S = st, q[i].gy = gy2.p;
            q[i].qo = {(int8_t *)o.v.q1 + r * 4096, one ? nullptr : (int8_t *)o.v.q2 + r * 4096, (float *)o.v.sc + r * 128};
            q[i].nf = B ? o.nf.p + i : nullptr;
        }
        if (ns) q[0].sn = {1, {64}, {o.ms.p}, {o.mc.p}};
        if (nan) {
            const float x = NAN;
            CK(cudaMemcpy(q[nq - 1].S + 12345, &x, 4, cudaMemcpyHostToDevice));
        }
        if (B > 0) KF(kpf_gdn_sp(0, nq, q, 64, {dcw.p, KOPS_F32}, dA.p, {ddt.p, KOPS_F32}, {dnw.p, KOPS_F32}, KPF_GDN_QNR, ws.p, B));
        else KF(kpf_gdn(0, nq, q, 64, {dcw.p, KOPS_F32}, dA.p, {ddt.p, KOPS_F32}, {dnw.p, KOPS_F32}, KPF_GDN_QNR));
        CK(cudaDeviceSynchronize());
    };
    for (int nq : {1, 2}) {
        Out ref(T, T2), o(T, T2);
        for (bool one : {false, true}) {
            run2(ref, nq, one, false, 0);
            for (int B : {-1, 1, 3, 4}) {
                if (B == 1 && nq == 2) continue;
                run2(o, nq, one, false, B);
                bool same = ref.q.down(ref.q.n) == o.q.down(o.q.n);
                for (auto m : {&Out::c, &Out::s, &Out::mc, &Out::ms}) same = same && same_bits((ref.*m).down((ref.*m).n).data(), (o.*m).down((o.*m).n).data(), (o.*m).n);
                const auto f = o.nf.down(2);
                EXPECT(same && !f[0] && !f[1], "gdn T %d %d 個序列 B %d 單片 %d：與 kpf_gdn 不同或 nf 誤報（%d %d）", T, nq, B, (int)one, f[0], f[1]);
            }
        }
        for (int B : {-1, 4}) {
            run2(o, nq, true, true, B);
            const auto f = o.nf.down(2);
            EXPECT(f[nq - 1] == 1 && (nq == 1 || !f[0]), "gdn T %d %d 個序列 B %d：S 有 NaN 時 nf = %d %d", T, nq, B, f[0], f[1]);
        }
    }
}
// 單片的 CPU 參考（q4mm.cuh 的 qa4_one）：一組 32 個值 → q（原本順序）與 scale
static void one_ref32(const float *v, int8_t *q, float *s) {
    float am = 0.f;
    for (int i = 0; i < 32; i++) am = fmaxf(am, fabsf(v[i]));
    const float inv = am > 0.f ? 127.f / am : 0.f;
    for (int i = 0; i < 32; i++) q[i] = (int8_t)(int)rintf(v[i] * inv);
    *s = am / 127.f;
}
// QSA：kpf_q8_qsa 的輸出（未旋轉的量化）解量化後做 FWHT-128 ≈ 官方 kpf_q4_qsa（FWHT 後的量化）的解量化（兩邊各自的量化誤差內），
// 並且 8 的倍數切開與一次做完逐位元相同
static void prod_qsa(int T, int P0, std::mt19937 &rng) {
    const int cap = (P0 + T + 63) / 64 * 64, np = cap / 64, smax = cap / 4;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<uint16_t> pg((size_t)np * KOPS_KV_LBYTES / 2);
    for (auto &v : pg) v = __half_as_ushort(__float2half_rn(nd(rng) * 0.5f));
    DBuf<uint16_t> dpg(pg.size());
    dpg.up(pg);
    std::vector<uint64_t> pt(np);
    for (int i = 0; i < np; i++) pt[i] = (uint64_t)(uintptr_t)((uint8_t *)dpg.p + (size_t)i * KOPS_KV_LBYTES);
    DBuf<uint64_t> dpt(np);
    dpt.up(pt);
    const kops_kv kv = {dpt.p, 0, cap};
    std::vector<float> q((size_t)T * 16 * 256), iq((size_t)T * 4 * 128), qg((size_t)T * 8192);
    for (auto &v : q) v = nd(rng) * 0.1f;
    for (auto &v : iq) v = nd(rng);
    for (auto &v : qg) v = nd(rng);
    DBuf<float> dq(q.size()), diq(iq.size()), dqg(qg.size());
    dq.up(q), diq.up(iq), dqg.up(qg);
    DBuf<uint8_t> ws(kpf_q4_qsa_ws_bytes(T, smax)), y1(kpf_q4_qa_bytes(T, 4096)), y2(kpf_q4_qa_bytes(T, 4096)), y3(kpf_q4_qa_bytes(T, 4096));
    kpf_q4a a1, a2, a3;
    KF(kpf_q4_qsa(0, T, P0, dq.p, diq.p, dqg.p, &kv, smax, T, ws.p, y1.p, T, 0, &a1));
    KF(kpf_q8_qsa(0, T, P0, dq.p, diq.p, dqg.p, &kv, smax, T, ws.p, y2.p, T, 0, &a2));
    CK(cudaDeviceSynchronize());
    const QA R = qa_down(a1), N = qa_down(a2);
    double worst = 0;
    bool fin = true;
    for (int t = 0; t < T; t++)
        for (int g = 0; g < 4096 / 128; g++) {
            double vn[128], vr[128], mr = 0;
            for (int i = 0; i < 128; i++) {
                const int k = g * 128 + i;
                vn[i] = (254.0 * N.a1(t, k) + N.a2(t, k)) * N.xs[(size_t)t * 64 + k / 64];
                vr[i] = (254.0 * R.a1(t, k) + R.a2(t, k)) * R.xs[(size_t)t * 64 + k / 64];
                mr = std::max(mr, fabs(vr[i]));
                fin = fin && std::isfinite(vn[i]);
            }
            fwht128(vn);
            for (int i = 0; i < 128; i++) worst = std::max(worst, fabs(vn[i] - vr[i]) / std::max(mr, 1e-30));
        }
    printf("  qsa T %d pos0 %d：FWHT(解量化(不旋轉)) 對 解量化(官方) 的 max |差| / 組內 max = %.2e\n", T, P0, worst);
    EXPECT(fin, "qsa NR：有 NaN / Inf");
    EXPECT(worst < 2e-4, "qsa NR：與官方差 %.3e（應在兩邊的量化誤差內）", worst);
    // 8 的倍數切開
    for (int c : {8, 64, T / 16 * 8}) {
        if (c <= 0 || c >= T) continue;
        CK(cudaMemset(y3.p, 0, y3.n));
        KF(kpf_q8_qsa(0, c, P0, dq.p, diq.p, dqg.p, &kv, smax, T, ws.p, y3.p, T, 0, &a3));
        KF(kpf_q8_qsa(0, T - c, P0 + c, dq.p + (size_t)c * 16 * 256, diq.p + (size_t)c * 4 * 128, dqg.p + (size_t)c * 8192, &kv, smax, T, ws.p, y3.p, T, c, &a3));
        CK(cudaDeviceSynchronize());
        EXPECT(qa_same(a2, a3, T, 4096), "qsa NR T %d：切點 %d 與一次做完不同", T, c);
    }
    // 單片（kpf_q8_qsa1）：kernel 裡的 FP32 值拿不到 → 對兩片的解量化 v 做單片的 CPU 量化比；只容許 v 的兩片誤差（2^-15·amax）
    // 剛好讓 rint 跨過 .5 的值與 scale 的末位差，其他都要相同；並且切開與一次做完逐位元相同
    DBuf<uint8_t> y4(kpf_q4_qa_bytes(T, 4096));
    kpf_q4a a4;
    KF(kpf_q8_qsa1(0, T, P0, dq.p, diq.p, dqg.p, &kv, smax, T, ws.p, y4.p, T, 0, &a4, 1));
    CK(cudaDeviceSynchronize());
    {
        const QA O = qa_down_one(a4);
        long nq = 0, nbad = 0, ns = 0, nsbad = 0;
        for (int t = 0; t < T; t++)
            for (int b = 0; b < 4096 / 32; b++) {
                float v[32];
                for (int i = 0; i < 32; i++) {
                    const int k = 32 * b + i;
                    v[i] = (float)((254.0 * N.a1(t, k) + N.a2(t, k)) * N.xs[(size_t)t * 64 + k / 64]);
                }
                int8_t q[32];
                float sr;
                one_ref32(v, q, &sr);
                const float sg = O.xs[(size_t)t * 128 + b];
                ns++;
                if (fabsf(sg - sr) > 1e-4f * fabsf(sr)) nsbad++;
                const float inv = sr > 0 ? 1.f / sr : 0.f;
                for (int i = 0; i < 32; i++) {
                    const int k = 32 * b + i, qg = O.a1(t, k);
                    nq++;
                    if (qg != q[i]) {
                        const float u = v[i] * inv;
                        if (fabsf(fabsf(u - truncf(u)) - 0.5f) > 1e-2f) nbad++; // 不在 .5 附近卻不同
                    }
                }
            }
        printf("  qsa 單片：%ld 個 q、%ld 組 scale；離 .5 遠卻不同 %ld、scale 差 > 1e-4 %ld\n", nq, ns, nbad, nsbad);
        EXPECT(nbad == 0 && nsbad == 0, "qsa 單片：與兩片解量化的單片量化不同（q %ld、scale %ld）", nbad, nsbad);
    }
    for (int c : {8, 64, T / 16 * 8}) {
        if (c <= 0 || c >= T) continue;
        CK(cudaMemset(y3.p, 0, y3.n));
        KF(kpf_q8_qsa1(0, c, P0, dq.p, diq.p, dqg.p, &kv, smax, T, ws.p, y3.p, T, 0, &a3, 1));
        KF(kpf_q8_qsa1(0, T - c, P0 + c, dq.p + (size_t)c * 16 * 256, diq.p + (size_t)c * 4 * 128, dqg.p + (size_t)c * 8192, &kv, smax, T, ws.p, y3.p, T, c, &a3, 1));
        CK(cudaDeviceSynchronize());
        EXPECT(one_same(a4, a3), "qsa 單片 T %d：切點 %d 與一次做完不同", T, c);
    }
}
// kpf_ms.h：幾個序列（起點、長度不同，跨過 2048 的稀疏界線）一次 launch 與逐序列呼叫逐位元相同（查表、rope、PLE 與檢查點、KV、iq、QSA）
static void prod_ms(std::mt19937 &rng) {
    constexpr int NQ = 5, CAP = 8192, SMAX = CAP / 4;
    const int n[NQ] = {209, 1, 700, 77, 130}, p0[NQ] = {0, 5, 1700, 2046, 6001};
    int r0[NQ], T = 0;
    for (int i = 0; i < NQ; i++) r0[i] = T, T += n[i];
    std::normal_distribution<float> nd(0.f, 1.f);
    auto rnd = [&](size_t k, float sc) {
        std::vector<float> v(k);
        for (auto &x : v) x = nd(rng) * sc;
        return v;
    };
    auto up = [&](DBuf<float> &d, float sc) { d.up(rnd(d.n, sc)); };
    // 每個序列一份 KV（隨機內容），兩份複本
    const int np = CAP / 64;
    const size_t kvb = (size_t)NQ * np * KOPS_KV_LBYTES;
    DBuf<uint16_t> kvA(kvb / 2), kvB(kvb / 2);
    {
        std::vector<uint16_t> v(kvb / 2);
        for (auto &x : v) x = __half_as_ushort(__float2half_rn(nd(rng) * 0.5f));
        kvA.up(v), kvB.up(v);
    }
    DBuf<uint64_t> ptA((size_t)NQ * np), ptB((size_t)NQ * np);
    {
        std::vector<uint64_t> a(ptA.n), b(ptB.n);
        for (size_t i = 0; i < a.size(); i++) a[i] = (uint64_t)(uintptr_t)kvA.p + i * KOPS_KV_LBYTES, b[i] = (uint64_t)(uintptr_t)kvB.p + i * KOPS_KV_LBYTES;
        ptA.up(a), ptB.up(b);
    }
    // token 歷史（混一些 eos）、查表的小表、位置
    DBuf<int32_t> hist((size_t)NQ * (CAP + 2)), pos(NQ);
    {
        std::vector<int32_t> h(hist.n);
        for (auto &x : h) x = rng() % 17 == 0 ? 248044 : (int32_t)(rng() % 248000);
        hist.up(h);
        pos.up(p0, NQ);
    }
    kops_ple_tab tab = {};
    const uint64_t rows = 16 * 1009;
    const std::vector<uint8_t> tv = rnd_q8((long)rows, 128, rng);
    DBuf<uint8_t> dtab(tv.size());
    dtab.up(tv);
    tab.tab = dtab.p, tab.nrows = rows, tab.eos = 248044, tab.fmt = KOPS_Q8_0, tab.dim = 128;
    tab.mult[0] = 1000003, tab.mult[1] = 998244353, tab.mult[2] = 19260817;
    for (int h = 0; h < 16; h++) tab.off[h] = h * 1009, tab.size[h] = 1009;
    DBuf<float> h0((size_t)T * KOPS_HCD), key((size_t)T * KOPS_HCD), val((size_t)T * KOPS_D), w1(KOPS_HCD), cw(KOPS_HCD * 4), st0((size_t)NQ * 9 * KOPS_HCD);
    up(h0, 1.f), up(key, 1.f), up(val, 1.f), up(w1, 1.f), up(cw, 0.3f), up(st0, 0.5f);
    DBuf<float> kk((size_t)T * 512), vv((size_t)T * 512), iqk((size_t)T * 640), kn(256);
    up(kk, 1.f), up(vv, 1.f), up(iqk, 1.f), up(kn, 1.f);
    DBuf<uint16_t> qg((size_t)T * 8192);
    {
        std::vector<uint16_t> v(qg.n);
        for (auto &x : v) x = __half_as_ushort(__float2half_rn(nd(rng)));
        qg.up(v);
    }
    const kops_w W1 = {w1.p, KOPS_F32}, CW = {cw.p, KOPS_F32}, KN = {kn.p, KOPS_F32};
    const int mid[NQ] = {64, 0, 128, 0, 0};
    struct Out {
        DBuf<float> e, rt, h, st, ms, iq, cn;
        DBuf<uint8_t> y;
        Out(int T) : e((size_t)T * KOPS_D), rt((size_t)T * 64), h((size_t)T * KOPS_HCD), st((size_t)NQ * 9 * KOPS_HCD), ms(st.n), iq((size_t)T * 512),
                     cn((size_t)T * KOPS_HCD), y(kpf_q4_qa_bytes(T, 4096)) {}
    } R(T), M(T);
    for (Out *o : {&R, &M}) {
        CK(cudaMemcpy(o->h.p, h0.p, h0.n * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(o->st.p, st0.p, st0.n * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemset(o->ms.p, 0, o->ms.n * 4));
        CK(cudaMemset(o->y.p, 0, o->y.n));
    }
    DBuf<uint8_t> ws(kpf_q4_qsa_ws_bytes(T, SMAX)), mdev(kpf_ms_bytes(T));
    void *mh = nullptr;
    CK(cudaMallocHost(&mh, kpf_ms_bytes(T)));
    kpf_mseq sq[NQ] = {};
    for (int i = 0; i < NQ; i++) {
        const size_t r = (size_t)r0[i];
        const int32_t *hi = hist.p + (size_t)i * (CAP + 2);
        float *st = R.st.p + (size_t)i * 9 * KOPS_HCD;
        const kops_kv kv = {ptA.p + (size_t)i * np, 0, CAP};
        KF(kops_ple_gather_raw_pf(0, n[i], &tab, hi, pos.p + i, R.e.p + r * KOPS_D, nullptr));
        KF(kops_rope_tab(0, n[i], pos.p + i, R.rt.p + r * 64));
        for (int a = 0; a < n[i];) {
            const int b = a < mid[i] ? mid[i] : n[i];
            KF(kpf_q4_ple(0, b - a, R.h.p + (r + a) * KOPS_HCD, key.p + (r + a) * KOPS_HCD, val.p + (r + a) * KOPS_D, W1, W1, W1, CW, st, R.cn.p));
            if (b == mid[i]) CK(cudaMemcpy(R.ms.p + (size_t)i * 9 * KOPS_HCD, st, 9 * KOPS_HCD * 4, cudaMemcpyDeviceToDevice));
            a = b;
        }
        KF(kops_attn_prep_nq(0, n[i], pos.p + i, kk.p + r * 512, vv.p + r * 512, iqk.p + r * 640, KN, KN, KN, &kv, R.iq.p + r * 512, R.rt.p + r * 64));
        sq[i].n = n[i], sq[i].r0 = r0[i], sq[i].p0 = p0[i], sq[i].hist = hi, sq[i].plest = M.st.p + (size_t)i * 9 * KOPS_HCD;
        sq[i].kv = {ptB.p + (size_t)i * np, 0, CAP};
        if (mid[i]) sq[i].nmid = 1, sq[i].mid[0] = mid[i], sq[i].mst[0] = M.ms.p + (size_t)i * 9 * KOPS_HCD;
    }
    kpf_ms m;
    KF(kpf_ms_build(0, NQ, sq, T, mh, mdev.p, &m));
    KF(kpf_ms_gather(0, &m, &tab, M.e.p));
    KF(kpf_ms_rope(0, &m, M.rt.p));
    KF(kpf_ms_ple(0, &m, M.h.p, key.p, val.p, W1, W1, W1, CW, M.cn.p));
    KF(kpf_ms_prep(0, &m, 0, kk.p, vv.p, iqk.p, KN, KN, KN, M.iq.p, M.rt.p));
    CK(cudaDeviceSynchronize());
    auto eq = [](const DBuf<float> &a, const DBuf<float> &b) { return same_bits(a.down(a.n).data(), b.down(b.n).data(), a.n); };
    EXPECT(eq(R.e, M.e), "ms：PLE 查表不同");
    EXPECT(eq(R.rt, M.rt), "ms：rope 表不同");
    EXPECT(eq(R.h, M.h) && eq(R.st, M.st) && eq(R.ms, M.ms), "ms：PLE 的 h / 狀態 / 檢查點不同");
    EXPECT(eq(R.iq, M.iq) && kvA.down(kvA.n) == kvB.down(kvB.n), "ms：prep 的 iq / KV 不同");
    for (int one : {0, 1}) {
        kpf_q4a a1, a2;
        for (int i = 0; i < NQ; i++) {
            const size_t r = (size_t)r0[i];
            const kops_kv kv = {ptA.p + (size_t)i * np, 0, CAP};
            KF(kpf_q8_qsa_fq1(0, n[i], p0[i], KN, R.iq.p + r * 512, qg.p + r * 8192, 1, &kv, SMAX, T, ws.p, R.y.p, T, r0[i], &a1, nullptr, R.rt.p + r * 64, one));
        }
        KF(kpf_ms_qsa(0, &m, 0, KN, M.iq.p, qg.p, SMAX, T, ws.p, M.y.p, &a2, M.rt.p, one));
        CK(cudaDeviceSynchronize());
        EXPECT(one ? one_same(a1, a2) : qa_same(a1, a2, T, 4096), "ms：QSA（單片 %d）不同", one);
    }
    CK(cudaFreeHost(mh));
    printf("[prod] 多序列（kpf_ms）：%d 個序列、T %d 比過\n", NQ, T);
}
static void grp_prod(bool quick) {
    std::mt19937 rng(4242);
    std::vector<int> Ts = {1, 8, 64, 209, 2048};
    if (quick) Ts = {1, 64, 209};
    for (int T : Ts) {
        prod_post(T, rng);
        prod_silu(T, 512, rng);
        prod_silu(T, 2048, rng);
        prod_gdn(T, false, rng);
        prod_gdn(T, true, rng);
    }
    printf("[prod] hc_post / qa_silu / gdn QNR：T %s 都比過\n", quick ? "1 64 209" : "1 8 64 209 2048");
    prod_ms(rng);
    prod_qsa(209, 3000, rng);
    if (!quick) prod_qsa(2048, 5000, rng);
}

// ---------------------------------------------------------------- bench-bf16：BF16 GEMM 與 HC 的量測（冷 L2、交錯、中位數）
template <class F> static double bench_med(int rep, const DBuf<uint8_t> &fl, cudaEvent_t e0, cudaEvent_t e1, F &&f) {
    std::vector<float> v;
    for (int r = 0; r < rep; r++) {
        l2_flush(fl);
        CK(cudaEventRecord(e0));
        f();
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        v.push_back(time_ms(e0, e1));
    }
    std::sort(v.begin(), v.end());
    return 1e3 * v[v.size() / 2];
}
static void grp_bench_bf16(bool quick) {
    constexpr int HC = KOPS_HC, D = KOPS_D, HCD = KOPS_HCD, LR = KOPS_LR;
    std::mt19937 rng(99);
    std::vector<int> Ts = {16, 64, 209, 512, 2048, 4096, 8192};
    if (quick) Ts = {64, 2048};
    const int REP = 9, Tm = Ts.back();
    DBuf<uint8_t> fl(64 << 20);
    CK(cudaMemset(fl.p, 1, fl.n));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    // indexer：N 640、K 2048
    {
        const int N = 640, K = 2048;
        const auto W = rnd_bfw((long)N * K, rng, 0.02f);
        const auto Wk = rnd_s8k(N, K, rng);
        DBuf<uint16_t> dw(W.size());
        dw.up(W);
        DBuf<uint8_t> dk(Wk.size());
        dk.up(Wk);
        const auto x = rnd_act(Tm, K, rng);
        DBuf<float> dx(x.size()), dy((size_t)Tm * N);
        dx.up(x);
        DBuf<uint8_t> qb(kpf_q4_qa_bytes(Tm, K));
        kpf_q4a a;
        KF(kpf_q4_qa(0, Tm, K, dx.p, K, qb.p, &a));
        printf("[bench-bf16] indexer N %d K %d：µs（%d 次、冷 L2 的中位數）；byte↓ = BF16 權重 ÷ 273 GB/s；mma↓ = 2 次 bf16 mma ÷ 124.7 TFLOPS\n", N, K, REP);
        printf("%5s | %9s %9s %9s %9s %9s | %9s %9s | %7s %7s\n", "T", "kpf_bf", "bf 64×64", "bf128×128", "bf 32×32", "bf16_mv", "S8_K gemm", "+qa", "byte↓", "mma↓");
        for (int T : Ts) {
            kpf_q4a b = a;
            b.T = T;
            double m[7];
            for (int i = 0; i < 7; i++) {
                auto f = [&]() {
                    if (i < 4) { kpf_bf_path(i); KF(kpf_bf_gemm(0, T, K, dx.p, K, dw.p, N, dy.p, N)); }
                    else if (i == 4) { kops_mv mv = {dw.p, N, dy.p, N}; KF(kops_bf16_mv(0, T, 1, &mv, K, dx.p, K)); }
                    else if (i == 5) KF(kpf_q4_gemm(0, &b, dk.p, 208, N, dy.p, N, KPF_GM_STORE, nullptr));
                    else { KF(kpf_q4_qa(0, T, K, dx.p, K, qb.p, &b)); KF(kpf_q4_gemm(0, &b, dk.p, 208, N, dy.p, N, KPF_GM_STORE, nullptr)); }
                };
                f();
                m[i] = bench_med(REP, fl, e0, e1, f);
            }
            kpf_bf_path(0);
            printf("%5d | %9.1f %9.1f %9.1f %9.1f %9.1f | %9.1f %9.1f | %7.1f %7.1f\n", T, m[0], m[1], m[2], m[3], m[4], m[5], m[6], (double)N * K * 2 / 273e3,
                   2.0 * 2.0 * T * N * K / 124.7e6);
        }
    }
    // HC：GGUF（pre → down → mid → up）對官方 S8_K（kpf_q4_hc_pre → di gemm → mid → up）
    {
        const auto di = rnd_bfw(260L * HCD, rng, 0.01f), up = rnd_bfw((long)HCD * LR, rng, 0.05f);
        const auto dik = rnd_s8k(260, HCD, rng), upk = rnd_s8k(HCD, LR, rng);
        std::vector<float> nw(HCD, 1.f), h((size_t)Tm * HCD), out((size_t)Tm * D), inj((size_t)Tm * 16);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto &v : h) v = nd(rng);
        for (auto &v : out) v = nd(rng);
        for (auto &v : inj) v = nd(rng);
        DBuf<uint16_t> ddi(di.size()), dup(up.size());
        ddi.up(di), dup.up(up);
        DBuf<uint8_t> ddik(dik.size()), dupk(upk.size());
        ddik.up(dik), dupk.up(upk);
        DBuf<float> dn(HCD), dh(h.size()), dout(out.size()), dinj(inj.size()), dio(inj.size()), dr((size_t)Tm * HC), dx((size_t)Tm * D), dtr((size_t)Tm * 264);
        dn.up(nw), dh.up(h), dout.up(out), dinj.up(inj);
        DBuf<uint8_t> ws(kpf_bf_hc_ws_bytes(Tm)), qa(kpf_q4_qa_bytes(Tm, HCD)), qa2(kpf_q4_qa_bytes(Tm, LR));
        printf("[bench-bf16] HC（一層的 pre + down + mid + up）：µs；官方 = S8_K 的 kpf_q4_hc_*（同形狀）；kops_hcb = decode 的融合版（T ≤ 72）；"
               "act↓ = h 讀 3 次 + 寫 1 次 + out + x 的位元組 ÷ 273 GB/s\n");
        printf("%5s | %8s %8s %8s %8s %8s | %8s %8s | %7s | down 強制 64×64 / 128×128 / 32×32\n", "T", "pre", "down", "mid", "up", "GGUF", "官方", "kops_hcb", "act↓");
        for (int T : Ts) {
            const uint16_t *wd = ddi.p, *wi = ddi.p + (size_t)LR * HCD;
            double m[7];
            for (int i = 0; i < 7; i++) {
                auto f = [&]() {
                    kpf_q4a a, a2;
                    if (i == 0 || i == 4) KF(kpf_bf_hc_pre(0, T, dh.p, dout.p, dinj.p, dn.p, wi, dr.p, dio.p));
                    if (i == 1 || i == 4) KF(kpf_bf_hc_down(0, T, dh.p, dr.p, dn.p, wd, ws.p));
                    if (i == 2 || i == 4) KF(kpf_bf_hc_mid(0, T, ws.p));
                    if (i == 3 || i == 4) KF(kpf_bf_hc_up(0, T, ws.p, dup.p, dh.p, dr.p, dn.p, dx.p));
                    if (i == 5) {
                        KF(kpf_q4_hc_pre(0, T, dh.p, dout.p, dinj.p, dn.p, dr.p, qa.p, &a));
                        KF(kpf_q4_gemm(0, &a, ddik.p, 208, 260, dtr.p, 264, KPF_GM_STORE, nullptr));
                        KF(kpf_q4_hc_mid(0, T, dtr.p, 264, dtr.p + LR, 264, qa2.p, &a2, dio.p));
                        KF(kpf_q4_hc_up(0, &a2, dupk.p, 208, dh.p, dr.p, dn.p, dx.p));
                    }
                    if (i == 6 && T <= KOPS_HCB_NBMAX) KF(kops_hcb(0, T, dh.p, dout.p, dinj.p, dn.p, wd, wi, dup.p, dio.p, dx.p, nullptr));
                };
                f();
                m[i] = bench_med(REP, fl, e0, e1, f);
            }
            double md[3];
            for (int pth = 1; pth <= 3; pth++) {
                auto f = [&]() { kpf_bf_path(pth); KF(kpf_bf_hc_down(0, T, dh.p, dr.p, dn.p, wd, ws.p)); };
                f();
                md[pth - 1] = bench_med(REP, fl, e0, e1, f);
            }
            kpf_bf_path(0);
            const double act = (double)T * (HCD * 4.0 * 4 + D * 4.0 * 2) / 273e3;
            printf("%5d | %8.1f %8.1f %8.1f %8.1f %8.1f | %8.1f %8s | %7.1f | %.1f / %.1f / %.1f\n", T, m[0], m[1], m[2], m[3], m[4], m[5],
                   T <= KOPS_HCB_NBMAX ? std::to_string(m[6]).substr(0, 7).c_str() : "-", act, md[0], md[1], md[2]);
        }
    }
}

// ---------------------------------------------------------------- bench-moe：kpf_q8_moe（GGUF Q8_0 slab）對 kpf_q4_moe（官方 S8_K slab，有 S_xd），E 256
static void grp_bench_moe(bool quick) {
    constexpr int E = 256;
    std::mt19937 rng(31337);
    std::vector<int> Ts = {16, 64, 209, 512, 2048, 4096, 8192};
    if (quick) Ts = {64, 2048};
    const int REP = 7, Tm = Ts.back();
    // S8_K（Ultra）slab：fp16 S_xd[I] | gate I 列 | up I 列 | down D 列（每列 K/256 × 262 B）
    const size_t rbg = (size_t)MD / 256 * 262, rbd = (size_t)MI / 256 * 262, kdn = 2 * MI + 2 * MI * rbg, kslab = (kdn + MD * rbd + 15) / 16 * 16;
    MoeSet Q;
    {
        std::vector<std::vector<uint8_t>> sl(E);
        // 整塊 slab 是連續的 34 B Q8_0 區塊（gate / up / down 的列都由整數個區塊組成）：用 D 欄的列一次產生 SLAB / RB_D = 1536 列
        for (auto &v : sl) v = rnd_q8((long)(SLAB / RB_D), MD, rng);
        moe_build(Q, sl);
    }
    DBuf<uint8_t> ks(kslab * E);
    std::vector<kq_sx_ent> kd(E);
    for (int e = 0; e < E; e++) {
        std::vector<uint8_t> s(kslab, 0);
        for (int i = 0; i < MI; i++) { const uint16_t h = rnd_half(rng, 14, 15); memcpy(&s[2 * i], &h, 2); }
        const auto g = rnd_s8k(2 * MI, MD, rng), d = rnd_s8k(MD, MI, rng);
        memcpy(&s[2 * MI], g.data(), g.size());
        memcpy(&s[kdn], d.data(), d.size());
        CK(cudaMemcpy(ks.p + kslab * e, s.data(), kslab, cudaMemcpyHostToDevice));
        memset(&kd[e], 0, sizeof kd[e]);
        kd[e].expert_id = (uint16_t)e, kd[e].gu_code = kd[e].dn_code = 8, kd[e].body_offset = kslab * e, kd[e].body_bytes = (uint32_t)kslab,
        kd[e].dn_offset = (uint32_t)kdn;
    }
    DBuf<kq_sx_ent> dkd(E);
    dkd.up(kd);
    const kq_sxmoe km = {ks.p, dkd.p, E, MD, MI, MTOPK, 1};
    const auto x = rnd_act(Tm, MD, rng);
    DBuf<float> dx(x.size()), out((size_t)Tm * MD);
    dx.up(x);
    DBuf<uint8_t> qb(kpf_q4_qa_bytes(Tm, MD));
    kpf_q4a a;
    KF(kpf_q4_qa(0, Tm, MD, dx.p, MD, qb.p, &a));
    std::vector<int32_t> ids;
    std::vector<float> w10;
    rnd_route(Tm, E, rng, ids, w10, false);
    DBuf<int32_t> dids(ids.size());
    DBuf<float> dw(w10.size());
    dids.up(ids), dw.up(w10);
    DBuf<uint8_t> ws(std::max(kpf_q4_moe_ws_bytes(Tm, &Q.m), kpf_q4_moe_ws_bytes(Tm, &km)));
    DBuf<uint8_t> fl(64 << 20);
    CK(cudaMemset(fl.p, 1, fl.n));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    printf("[bench-moe] E %d D %d I %d topk %d：µs（%d 次、冷 L2 的中位數）；byte↓ = 用到的 expert 的 slab ÷ 273 GB/s；mma↓ = 2 片 × 2·T·topk·3·I·D ÷ 249.3 TOPS\n", E, MD, MI,
           MTOPK, REP);
    printf("%5s | %9s %9s | %6s | %5s %8s %8s %8s\n", "T", "S8_K", "Q8_0", "q8/s8k", "act E", "byte↓q8", "byte↓s8k", "mma↓");
    for (int T : Ts) {
        kpf_q4a b = a;
        b.T = T;
        std::vector<char> used(E, 0);
        for (int i = 0; i < T * MTOPK; i++) used[ids[i]] = 1;
        int na = 0;
        for (char c : used) na += c;
        double m[2];
        for (int i = 0; i < 2; i++) {
            auto f = [&]() {
                if (i == 0) KF(kpf_q4_moe(0, &km, &b, dids.p, dw.p, T, ws.p, out.p, MD));
                else KF(kpf_q8_moe(0, &Q.m, &b, dids.p, dw.p, T, ws.p, out.p, MD));
            };
            f();
            m[i] = bench_med(REP, fl, e0, e1, f);
        }
        printf("%5d | %9.1f %9.1f | %5.1f%% | %5d %8.1f %8.1f %8.1f\n", T, m[0], m[1], 100.0 * m[0] / m[1], na, (double)na * SLAB / 273e3,
               (double)na * kslab / 273e3, 2.0 * 2.0 * T * MTOPK * 3.0 * MI * MD / 249.3e6);
    }
}

// exp-s6（實驗用）：shared expert 的 gate、up 兩個 GEMM + kpf_q8_qa_silu 對 kpf_q8_shared_gu（一個 kernel）：逐位元比對與冷 L2 時間
static void grp_exp_s6() {
    std::mt19937 rng(4242);
    const int D = MD, I = MI, Tm = 8192, REP = 9;
    const auto wg = rnd_q8(I, D, rng), wu = rnd_q8(I, D, rng);
    DBuf<uint8_t> dg(wg.size()), du(wu.size());
    dg.up(wg), du.up(wu);
    const auto x = rnd_act(Tm, D, rng);
    DBuf<float> dx(x.size()), g((size_t)Tm * I), u((size_t)Tm * I);
    dx.up(x);
    DBuf<uint8_t> qb(kpf_q4_qa_bytes(Tm, D)), r1(kpf_q4_qa_bytes(Tm, I)), r2(kpf_q4_qa_bytes(Tm, I)), ws(kpf_q8_shared_ws_bytes());
    kpf_q4a a;
    KF(kpf_q4_qa(0, Tm, D, dx.p, D, qb.p, &a));
    DBuf<uint8_t> fl(64 << 20);
    CK(cudaMemset(fl.p, 1, fl.n));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    printf("[exp-s6] µs（%d 次、冷 L2 中位數）：old = gate GEMM + up GEMM + qa_silu、new = kpf_q8_shared_gu；same = 輸出（q1、q2、sc）逐位元相同、3 次相同\n", REP);
    for (int T : {1, 16, 64, 209, 512, 2048, 4096, 8192}) {
        kpf_q4a b = a, o1, o2;
        b.T = T;
        auto fo = [&]() {
            KF(kpf_q4_gemm(0, &b, dg.p, 8, I, g.p, I, KPF_GM_STORE, nullptr));
            KF(kpf_q4_gemm(0, &b, du.p, 8, I, u.p, I, KPF_GM_STORE, nullptr));
            KF(kpf_q8_qa_silu(0, T, I, g.p, u.p, I, r1.p, &o1));
        };
        auto fn = [&]() { KF(kpf_q8_shared_gu(0, &b, dg.p, du.p, T, D, I, ws.p, r2.p, &o2)); };
        bool same = true;
        std::vector<uint8_t> h1, h2, h0;
        for (int k = 0; k < 3; k++) {
            CK(cudaMemset(r2.p, 0x5a, r2.n));
            fo(), fn();
            CK(cudaDeviceSynchronize());
            const size_t nb = kpf_q4_qa_bytes(T, I);
            h1.resize(nb), h2.resize(nb);
            CK(cudaMemcpy(h1.data(), r1.p, nb, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h2.data(), r2.p, nb, cudaMemcpyDeviceToHost));
            // 只比有效部分：q1 [T][I]、q2 [T][I]、sc [T][I/64]（各自 256 對齊）
            const size_t o_q2 = (size_t)((const char *)o1.q2 - (const char *)o1.q1), o_sc = (size_t)((const char *)o1.sc - (const char *)o1.q1);
            same &= !memcmp(h1.data(), h2.data(), (size_t)T * I) && !memcmp(h1.data() + o_q2, h2.data() + o_q2, (size_t)T * I) &&
                    !memcmp(h1.data() + o_sc, h2.data() + o_sc, (size_t)T * (I / 64) * 8);
            if (k == 0) h0 = h2;
            else same &= !memcmp(h0.data(), h2.data(), nb);
        }
        const double to = bench_med(REP, fl, e0, e1, fo), tn = bench_med(REP, fl, e0, e1, fn);
        if (!same) g_fail++;
        printf("T %5d | old %8.1f | new %8.1f | %5.1f%% | %s\n", T, to, tn, 100.0 * tn / to, same ? "same" : "DIFF");
    }
}

// 雜湊（exp-* 比對不同 build 的逐位元）
static uint64_t fnv(const void *p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

// exp-mgu（實驗用）：只量 routed gate_up（k_mgu_tg；kpf_q8_moe_part(1) − part(0)），E 256 份各自的 slab（權重從 DRAM），冷 L2 中位數；
// 路由 R = 隨機、X = 平均（token t 取 (8t + k) mod E）。hash = h1/h2/hs（P 列）的 FNV，連 3 次相同才算 same。
// EXPMGU_TS=逗號分隔的 T；EXPMGU_NCU=T,R|X：只跑一次 gate_up（給 ncu）
extern "C" void kpf_q8_moe_part(int p);
extern "C" void *kpf_q8_moe_hq(void *ws, int T, const kq_sxmoe *m, int **lst);
static void grp_exp_mgu() {
    constexpr int E = 256;
    std::mt19937 rng(31337);
    std::vector<int> Ts = {512, 2048, 4096, 8192};
    if (const char *e = getenv("EXPMGU_TS")) {
        Ts.clear();
        for (const char *p = e; *p;) { Ts.push_back(atoi(p)); while (*p && *p != ',') p++; if (*p) p++; }
    }
    const int REP = 7, Tm = 8192;
    MoeSet Q;
    {
        std::vector<std::vector<uint8_t>> sl(E);
        for (auto &v : sl) v = rnd_q8((long)(SLAB / RB_D), MD, rng);
        moe_build(Q, sl);
    }
    // EXPMGU_L=1：目錄指到 6 份 slab（權重留在 L2，量「不受 DRAM 限制」時的主迴圈）
    DBuf<kq_sx_ent> dirL(E);
    if (getenv("EXPMGU_L")) {
        std::vector<kq_sx_ent> dl(E);
        CK(cudaMemcpy(dl.data(), Q.dir.p, E * sizeof(kq_sx_ent), cudaMemcpyDeviceToHost));
        for (int e = 0; e < E; e++) dl[e].body_offset = SLAB * (e % 6);
        dirL.up(dl);
        Q.m.dir = dirL.p;
        printf("[exp-mgu] L：權重 6 份（留在 L2）\n");
    }
    const auto x = rnd_act(Tm, MD, rng);
    DBuf<float> dx(x.size()), out((size_t)Tm * MD);
    dx.up(x);
    DBuf<uint8_t> qb(kpf_q4_qa_bytes(Tm, MD));
    kpf_q4a a;
    KF(kpf_q4_qa(0, Tm, MD, dx.p, MD, qb.p, &a));
    std::vector<int32_t> idR, idX((size_t)Tm * MTOPK);
    std::vector<float> w10;
    rnd_route(Tm, E, rng, idR, w10, false);
    for (int t = 0; t < Tm; t++)
        for (int k = 0; k < MTOPK; k++) idX[(size_t)t * MTOPK + k] = (t * MTOPK + k) % E;
    DBuf<int32_t> dR(idR.size()), dX(idX.size());
    DBuf<float> dw(w10.size());
    dR.up(idR), dX.up(idX), dw.up(w10);
    DBuf<uint8_t> ws(kpf_q4_moe_ws_bytes(Tm, &Q.m));
    if (const char *e = getenv("EXPMGU_NCU")) {
        const int T = atoi(e);
        const bool X = strchr(e, 'X') != nullptr;
        kpf_q4a b = a;
        b.T = T;
        kpf_q8_moe_part(1);
        KF(kpf_q8_moe(0, &Q.m, &b, X ? dX.p : dR.p, dw.p, T, ws.p, out.p, MD));
        CK(cudaDeviceSynchronize());
        kpf_q8_moe_part(3);
        printf("[exp-mgu] ncu T %d %c done\n", T, X ? 'X' : 'R');
        return;
    }
    DBuf<uint8_t> fl(64 << 20);
    CK(cudaMemset(fl.p, 1, fl.n));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    printf("[exp-mgu] µs（%d 次、冷 L2 中位數）；prep = 路由排序（part 0）、mgu = part 1 − prep；hash = h1/h2/hs\n", REP);
    printf("%5s %2s | %8s %8s | %16s %4s\n", "T", "r", "prep", "mgu", "hash", "same");
    for (int T : Ts) {
        kpf_q4a b = a;
        b.T = T;
        for (int r = 0; r < 2; r++) {
            const int32_t *ids = r ? dX.p : dR.p;
            const int P = T * MTOPK;
            uint64_t hh[3];
            for (int k = 0; k < 3; k++) {
                CK(cudaMemset(ws.p, 0, ws.n));
                kpf_q8_moe_part(1);
                KF(kpf_q8_moe(0, &Q.m, &b, ids, dw.p, T, ws.p, out.p, MD));
                CK(cudaDeviceSynchronize());
                int8_t *h1, *h2;
                float2 *hs;
                const kq_sxmoe &m = Q.m;
                int *dl;
                h1 = (int8_t *)kpf_q8_moe_hq(ws.p, T, &m, &dl);
                h2 = h1 + ((size_t)P * MI + 255) / 256 * 256;
                hs = (float2 *)(h2 + ((size_t)P * MI + 255) / 256 * 256);
                std::vector<uint8_t> v1((size_t)P * MI), v2((size_t)P * MI), v3((size_t)P * (MI / 64) * 8);
                CK(cudaMemcpy(v1.data(), h1, v1.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(v2.data(), h2, v2.size(), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(v3.data(), hs, v3.size(), cudaMemcpyDeviceToHost));
                // 格子位置 p 的順序（k_mscatter 的 atomicAdd）每次不同：依 lst 換回原本的格（token·topk + k）順序再雜湊
                std::vector<int> lst(P);
                CK(cudaMemcpy(lst.data(), dl, (size_t)P * 4, cudaMemcpyDeviceToHost));
                std::vector<uint8_t> o1(v1.size()), o2(v2.size()), o3(v3.size());
                for (int p = 0; p < P; p++) {
                    const size_t c = (size_t)lst[p];
                    memcpy(&o1[c * MI], &v1[(size_t)p * MI], MI);
                    memcpy(&o2[c * MI], &v2[(size_t)p * MI], MI);
                    memcpy(&o3[c * (MI / 64) * 8], &v3[(size_t)p * (MI / 64) * 8], (MI / 64) * 8);
                }
                hh[k] = fnv(o3.data(), o3.size(), fnv(o2.data(), o2.size(), fnv(o1.data(), o1.size())));
            }
            double m[2];
            for (int i = 0; i < 2; i++) {
                kpf_q8_moe_part(i);
                auto f = [&]() { KF(kpf_q8_moe(0, &Q.m, &b, ids, dw.p, T, ws.p, out.p, MD)); };
                f();
                m[i] = bench_med(REP, fl, e0, e1, f);
            }
            kpf_q8_moe_part(3);
            printf("%5d %2s | %8.1f %8.1f | %016llx %4s\n", T, r ? "X" : "R", m[0], m[1] - m[0], (unsigned long long)hh[0],
                   hh[0] == hh[1] && hh[1] == hh[2] ? "yes" : "NO");
        }
    }
}

// exp-hc（實驗用）：GGUF 的 HC 整段（每 512 個 token 一段，同 eng_pf 的 PF_HCSUB）＋ post 的時間（冷 L2 中位數 µs）。
// v0 = 現在（pre → down → mid → up，post 全段）；B = x 在 up 收尾量化（kpf_bf_hc_up_q，post 只剩 a / b：kpf_q8_hc_ab）。
// nr = MoE / attention 層的 HC（post 只量化）、ab = DeltaNet 層（post 另算 a / b）。
// 雜湊（h'、r、inject、x、量化、a / b；3 次相同才印）：B 要 = v0。（pre 併進 down 的實驗見 pf10k 的 s3-hc-AB-full.patch）
static void grp_exp_hc() {
    constexpr int HC = KOPS_HC, D = KOPS_D, HCD = KOPS_HCD, LR = KOPS_LR, SUB = 512, REP = 7;
    const int Tm = 8192;
    std::mt19937 rng(9191);
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto di = rnd_bfw(260L * HCD, rng, 0.01f), up = rnd_bfw((long)HCD * LR, rng, 0.05f), wa = rnd_bfw(32L * D, rng, 0.02f),
               wb = rnd_bfw(32L * D, rng, 0.02f);
    std::vector<float> norm(HCD), h((size_t)Tm * HCD), out((size_t)Tm * D), inj((size_t)Tm * HC * HC);
    for (auto &v : norm) v = 1.f + 0.2f * nd(rng);
    for (auto &v : h) v = nd(rng);
    for (auto &v : out) v = nd(rng);
    for (auto &v : inj) v = nd(rng);
    DBuf<uint16_t> ddi(di.size()), dup(up.size()), dwa(wa.size()), dwb(wb.size());
    ddi.up(di), dup.up(up), dwa.up(wa), dwb.up(wb);
    DBuf<float> dn(HCD), dh0(h.size()), dh(h.size()), dout(out.size()), dinj(inj.size()), dr((size_t)Tm * HC), dio((size_t)Tm * HC * HC),
        dx((size_t)Tm * D), dab((size_t)Tm * 64);
    dn.up(norm), dh0.up(h), dout.up(out), dinj.up(inj);
    DBuf<uint8_t> ws(kpf_bf_hc_ws_bytes(SUB)), qb(kpf_q4_qa_bytes(Tm, D)), fl(64 << 20);
    CK(cudaMemset(fl.p, 1, fl.n));
    const uint16_t *wdown = ddi.p, *winj = ddi.p + (size_t)LR * HCD;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    // v：0 v0、1 A、2 B、3 AB；ab：DeltaNet（post 另算 a / b）
    auto seq = [&](int T, int v, bool ab) {
        kpf_q4a qv;
        kpf_q4_qa_view(qb.p, T, D, &qv);
        for (int r0 = 0; r0 < T; r0 += SUB) {
            const int n = T - r0 < SUB ? T - r0 : SUB;
            float *hp = dh.p + (size_t)r0 * HCD, *rp = dr.p + (size_t)r0 * HC, *iop = dio.p + (size_t)r0 * HC * HC, *xp = dx.p + (size_t)r0 * D;
            const float *op = dout.p + (size_t)r0 * D, *ip = dinj.p + (size_t)r0 * HC * HC;
            KF(kpf_bf_hc_pre(0, n, hp, op, ip, dn.p, winj, rp, iop));
            KF(kpf_bf_hc_down(0, n, hp, rp, dn.p, wdown, ws.p));
            KF(kpf_bf_hc_mid(0, n, ws.p));
            if (v & 2)
                KF(kpf_bf_hc_up_q(0, n, ws.p, dup.p, hp, rp, dn.p, xp, (int8_t *)qv.q1 + (size_t)r0 * D, (int8_t *)qv.q2 + (size_t)r0 * D,
                                  (float2 *)qv.sc + (size_t)r0 * (D / 64)));
            else KF(kpf_bf_hc_up(0, n, ws.p, dup.p, hp, rp, dn.p, xp));
        }
        kpf_q4a a;
        if (v & 2) {
            if (ab) KF(kpf_q8_hc_ab(0, T, dx.p, dwa.p, dwb.p, dab.p));
        } else KF(kpf_q8_hc_post(0, T, dx.p, ab ? dwa.p : nullptr, ab ? dwb.p : nullptr, ab ? dab.p : nullptr, qb.p, &a));
    };
    auto hash = [&](int T, bool ab) {
        kpf_q4a qv;
        kpf_q4_qa_view(qb.p, T, D, &qv);
        const auto H = dh.down((size_t)T * HCD), Rr = dr.down((size_t)T * HC), I = dio.down((size_t)T * HC * HC), X = dx.down((size_t)T * D);
        uint64_t k = fnv(H.data(), H.size() * 4);
        k = fnv(Rr.data(), Rr.size() * 4, k), k = fnv(I.data(), I.size() * 4, k), k = fnv(X.data(), X.size() * 4, k);
        std::vector<uint8_t> q((size_t)T * D);
        CK(cudaMemcpy(q.data(), qv.q1, q.size(), cudaMemcpyDeviceToHost));
        k = fnv(q.data(), q.size(), k);
        CK(cudaMemcpy(q.data(), qv.q2, q.size(), cudaMemcpyDeviceToHost));
        k = fnv(q.data(), q.size(), k);
        std::vector<uint8_t> sc((size_t)T * (D / 64) * 8);
        CK(cudaMemcpy(sc.data(), qv.sc, sc.size(), cudaMemcpyDeviceToHost));
        k = fnv(sc.data(), sc.size(), k);
        if (ab) {
            const auto A = dab.down((size_t)T * 64);
            k = fnv(A.data(), A.size() * 4, k);
        }
        return k;
    };
    printf("[exp-hc] µs（%d 次、冷 L2 中位數；每 %d 個 token 一段）；hash：3 次相同才印，B 應 = v0\n", REP, SUB);
    std::vector<int> Ts = {64, 512, 2048, 4096, 8192};
    if (const char *e = getenv("SALMON_EXPHC_T")) { // 只跑這些 T（逗號分隔）
        Ts.clear();
        for (const char *c = e; *c; c = strchr(c, ',') ? strchr(c, ',') + 1 : c + strlen(c)) Ts.push_back(atoi(c));
    }
    for (int T : Ts) {
        for (int ab = 0; ab < 2; ab++) {
            double tm[4];
            uint64_t hs[4];
            bool rep[4] = {true, true, true, true};
            for (int v = 0; v < 4; v += 2) {
                uint64_t h0 = 0;
                rep[v] = true;
                for (int k = 0; k < 3; k++) {
                    CK(cudaMemcpy(dh.p, dh0.p, (size_t)T * HCD * 4, cudaMemcpyDeviceToDevice));
                    CK(cudaMemset(qb.p, 0, qb.n));
                    seq(T, v, ab);
                    CK(cudaDeviceSynchronize());
                    const uint64_t x = hash(T, ab);
                    if (k == 0) h0 = x;
                    else rep[v] = rep[v] && x == h0;
                }
                hs[v] = h0;
                if (!rep[v]) g_fail++;
                auto f = [&]() { seq(T, v, ab); };
                tm[v] = bench_med(REP, fl, e0, e1, f);
            }
            const bool okB = hs[2] == hs[0];
            if (!okB) g_fail++;
            printf("T %5d %s | v0 %8.1f B %8.1f | hash %016llx%s%s\n", T, ab ? "ab" : "nr", tm[0], tm[2], (unsigned long long)hs[0], okB ? "" : " B≠v0",
                   rep[0] && rep[2] ? "" : " NOT-REPEATABLE");
        }
    }
}

// exp-qg（S6d）：attention 的 qg 存 FP16。GEMM（Q8_0 [8192][2048]）KPF_GM_F16 = f16_rn(STORE) 逐位元（各路徑、各 T）；
// kops_rope_tab + kops_attn_prep_nq + kpf_q8_qsa_fq(qg16) = kops_attn_prep(FP32(qg16)) + kpf_q8_qsa(FP32(qg16)) 逐位元（q、iq、KV 頁、輸出量化），重跑 3 次相同；
// 時間（冷 L2 中位數 µs）：gemm、prep、qsa 各自 FP32 → FP16
static void grp_exp_qg() {
    constexpr int N = 8192, K = 2048, QHD = 16 * 256, REP = 7;
    const int Tm = 8192, cap = Tm, np = cap / 64, smax = cap / 4;
    std::mt19937 rng(5150);
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto w8 = rnd_q8(N, K, rng);
    auto x = rnd_act(Tm, K, rng);
    DBuf<uint8_t> dw(w8.size()), qb(kpf_q4_qa_bytes(Tm, K));
    dw.up(w8);
    DBuf<float> dx(x.size());
    kpf_q4a a;
    { // x 乘 2 的冪次，讓 qg 的 max |x| 落在 [64, 128)（合成的權重 × activation 會超過 FP16 的範圍；實際模型的 qg 範圍要在完整模型上量）
        dx.up(x);
        KF(kpf_q4_qa(0, Tm, K, dx.p, K, qb.p, &a));
        DBuf<float> y((size_t)Tm * N);
        KF(kpf_q4_gemm(0, &a, dw.p, 8, N, y.p, N, KPF_GM_STORE, nullptr));
        CK(cudaDeviceSynchronize());
        const auto Y = y.down(y.n);
        float mx = 0;
        for (float v : Y) mx = std::max(mx, fabsf(v));
        int e;
        frexpf(mx, &e); // mx = f·2^e，f ∈ [0.5, 1)
        for (auto &v : x) v = ldexpf(v, 7 - e);
    }
    dx.up(x);
    KF(kpf_q4_qa(0, Tm, K, dx.p, K, qb.p, &a));
    std::vector<float> kin((size_t)Tm * 512), vin((size_t)Tm * 512), iqk((size_t)Tm * 640), nq(256), nk(256), niq(128), nik(128);
    for (auto &v : kin) v = nd(rng);
    for (auto &v : vin) v = nd(rng);
    for (auto &v : iqk) v = nd(rng);
    for (auto *w : {&nq, &nk, &niq, &nik})
        for (auto &v : *w) v = 1.f + 0.1f * nd(rng);
    DBuf<float> dk(kin.size()), dv(vin.size()), diqk(iqk.size()), dnq(256), dnk(256), dniq(128), dnik(128);
    dk.up(kin), dv.up(vin), diqk.up(iqk), dnq.up(nq), dnk.up(nk), dniq.up(niq), dnik.up(nik);
    const kops_w wq = {dnq.p, KOPS_F32}, wk = {dnk.p, KOPS_F32}, wiq = {dniq.p, KOPS_F32}, wik = {dnik.p, KOPS_F32};
    DBuf<float> y32((size_t)Tm * N), qgF((size_t)Tm * N), q1((size_t)Tm * QHD), q2((size_t)Tm * QHD), iq1((size_t)Tm * 512), iq2((size_t)Tm * 512);
    DBuf<uint16_t> y16((size_t)Tm * N);
    DBuf<uint8_t> pg1((size_t)np * KOPS_KV_LBYTES), pg2((size_t)np * KOPS_KV_LBYTES), ws(kpf_q4_qsa_ws_bytes(Tm, smax)), ob1(kpf_q4_qa_bytes(Tm, QHD)),
        ob2(kpf_q4_qa_bytes(Tm, QHD)), fl(64 << 20);
    CK(cudaMemset(fl.p, 1, fl.n));
    std::vector<uint64_t> pt1(np), pt2(np);
    for (int i = 0; i < np; i++)
        pt1[i] = (uint64_t)(uintptr_t)(pg1.p + (size_t)i * KOPS_KV_LBYTES), pt2[i] = (uint64_t)(uintptr_t)(pg2.p + (size_t)i * KOPS_KV_LBYTES);
    DBuf<uint64_t> dpt1(np), dpt2(np);
    dpt1.up(pt1), dpt2.up(pt2);
    const kops_kv kv1 = {dpt1.p, 0, cap}, kv2 = {dpt2.p, 0, cap};
    DBuf<int32_t> dpos(1);
    CK(cudaMemset(dpos.p, 0, 4));
    DBuf<float> rt((size_t)Tm * 64);
    KF(kops_rope_tab(0, Tm, dpos.p, rt.p));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    // 1. GEMM：FP16 = f16_rn(FP32)，各路徑
    int ng = 0;
    for (int T : {1, 8, 33, 64, 209, 2048, 8192})
        for (int path = 0; path <= 5; path++) {
            if (path && T > 2048) continue;
            kpf_q4a b = a;
            b.T = T;
            kpf_q4_gemm_path(path);
            KF(kpf_q4_gemm(0, &b, dw.p, 8, N, y32.p, N, KPF_GM_STORE, nullptr));
            KF(kpf_q4_gemm(0, &b, dw.p, 8, N, (float *)y16.p, N, KPF_GM_F16, nullptr));
            CK(cudaDeviceSynchronize());
            const auto Y = y32.down((size_t)T * N);
            const auto H = y16.down((size_t)T * N);
            long bad = 0;
            for (size_t i = 0; i < Y.size(); i++) bad += __half_as_ushort(__float2half_rn(Y[i])) != H[i];
            EXPECT(bad == 0, "gemm F16 T %d 路徑 %d：%ld 個不同於 f16_rn(STORE)", T, path, bad);
            ng++;
        }
    kpf_q4_gemm_path(0);
    printf("[exp-qg] gemm F16 = f16_rn(STORE)：%d 組（T × 路徑）\n", ng);
    // qgF = FP32(qg16)（T = Tm 的 GEMM 輸出）
    {
        kpf_q4a b = a;
        KF(kpf_q4_gemm(0, &b, dw.p, 8, N, (float *)y16.p, N, KPF_GM_F16, nullptr));
        CK(cudaDeviceSynchronize());
        const auto H = y16.down(y16.n);
        std::vector<float> f(H.size());
        float mx = 0;
        for (size_t i = 0; i < H.size(); i++) f[i] = __half2float(__ushort_as_half(H[i])), mx = std::max(mx, fabsf(f[i]));
        qgF.up(f);
        printf("[exp-qg] 合成 qg 的 max |x| = %.1f\n", mx);
    }
    auto bytes = [](const void *p, size_t n) {
        std::vector<uint8_t> b(n);
        CK(cudaMemcpy(b.data(), p, n, cudaMemcpyDeviceToHost));
        return b;
    };
    printf("[exp-qg] µs（%d 次、冷 L2 中位數）：FP32 → FP16\n", REP);
    for (int T : {64, 512, 2048, 4096, 8192}) {
        kpf_q4a b = a;
        b.T = T;
        // 2–3. prep、qsa：FP16 版 = FP32 版吃 FP32(qg16)；各 3 次
        bool same = true;
        std::vector<uint8_t> r0;
        for (int k = 0; k < 3; k++) {
            CK(cudaMemset(pg1.p, 0, pg1.n));
            CK(cudaMemset(pg2.p, 0, pg2.n));
            KF(kops_attn_prep(0, T, dpos.p, qgF.p, dk.p, dv.p, diqk.p, wq, wk, wiq, wik, &kv1, q1.p, iq1.p));
            KF(kops_attn_prep_nq(0, T, dpos.p, dk.p, dv.p, diqk.p, wk, wiq, wik, &kv2, iq2.p, rt.p));
            kpf_q4a o1, o2;
            KF(kpf_q8_qsa(0, T, 0, q1.p, iq1.p, qgF.p, &kv1, smax, Tm, ws.p, ob1.p, T, 0, &o1));
            KF(kpf_q8_qsa_fq(0, T, 0, wq, iq2.p, y16.p, 1, &kv2, smax, Tm, ws.p, ob2.p, T, 0, &o2, q2.p, rt.p));
            CK(cudaDeviceSynchronize());
            const auto Q1 = bytes(q1.p, (size_t)T * QHD * 4), Q2 = bytes(q2.p, (size_t)T * QHD * 4), I1 = bytes(iq1.p, (size_t)T * 512 * 4),
                       I2 = bytes(iq2.p, (size_t)T * 512 * 4), P1 = bytes(pg1.p, pg1.n), P2 = bytes(pg2.p, pg2.n);
            const size_t on = (size_t)T * QHD * 2 + (size_t)T * (QHD / 64) * 8;
            std::vector<uint8_t> O1 = bytes(o1.q1, (size_t)T * QHD), O2 = bytes(o2.q1, (size_t)T * QHD);
            const auto O1b = bytes(o1.q2, (size_t)T * QHD), O2b = bytes(o2.q2, (size_t)T * QHD), O1c = bytes(o1.sc, (size_t)T * (QHD / 64) * 8),
                       O2c = bytes(o2.sc, (size_t)T * (QHD / 64) * 8);
            (void)on;
            const bool eq = Q1 == Q2 && I1 == I2 && P1 == P2 && O1 == O2 && O1b == O2b && O1c == O2c;
            EXPECT(eq, "T %d：FP16 qg 的 prep / qsa 與 FP32(qg16) 不同（q %d iq %d KV %d 輸出 %d）", T, Q1 == Q2, I1 == I2, P1 == P2, O1 == O2 && O1b == O2b && O1c == O2c);
            std::vector<uint8_t> all = O2;
            all.insert(all.end(), Q2.begin(), Q2.end());
            if (k == 0) r0 = all;
            else same &= all == r0;
        }
        if (!same) g_fail++;
        auto g32 = [&]() { KF(kpf_q4_gemm(0, &b, dw.p, 8, N, y32.p, N, KPF_GM_STORE, nullptr)); };
        auto g16 = [&]() { KF(kpf_q4_gemm(0, &b, dw.p, 8, N, (float *)y16.p, N, KPF_GM_F16, nullptr)); };
        auto p32 = [&]() { KF(kops_attn_prep(0, T, dpos.p, qgF.p, dk.p, dv.p, diqk.p, wq, wk, wiq, wik, &kv1, q1.p, iq1.p)); };
        auto p16 = [&]() { KF(kops_attn_prep_nq(0, T, dpos.p, dk.p, dv.p, diqk.p, wk, wiq, wik, &kv2, iq2.p, rt.p)); };
        kpf_q4a o;
        auto s32 = [&]() { KF(kpf_q8_qsa(0, T, 0, q1.p, iq1.p, qgF.p, &kv1, smax, Tm, ws.p, ob1.p, T, 0, &o)); };
        auto s16 = [&]() { KF(kpf_q8_qsa_fq(0, T, 0, wq, iq2.p, y16.p, 1, &kv2, smax, Tm, ws.p, ob2.p, T, 0, &o, nullptr, rt.p)); };
        const double tg32 = bench_med(REP, fl, e0, e1, g32), tg16 = bench_med(REP, fl, e0, e1, g16), tp32 = bench_med(REP, fl, e0, e1, p32),
                     tp16 = bench_med(REP, fl, e0, e1, p16), ts32 = bench_med(REP, fl, e0, e1, s32), ts16 = bench_med(REP, fl, e0, e1, s16);
        printf("T %5d | gemm %8.1f → %8.1f | prep %7.1f → %7.1f | qsa %8.1f → %8.1f | 合計 %8.1f → %8.1f%s\n", T, tg32, tg16, tp32, tp16, ts32, ts16,
               tg32 + tp32 + ts32, tg16 + tp16 + ts16, same ? "" : " NOT-REPEATABLE");
    }
}

// exp-hq（h-i16）：HC 整段用區塊 int16 的 h（pre_hq → down_hq → mid → up_hq / up_hq_q）對參考逐位元：
// 參考 = FP32 的 kpf_bf_hc_*：起點 h = q2h(h2q(h))；有殘差時 pre 之後 h = q2h(h2q(h))、再用 out = NULL 的 pre 重算 r 與 inject（= 量化後的值）。
// 比 h（只容許 ±0：int16 沒有 −0）、r、inject、x 與 x 的量化；分段 384 / 512 / 一次做完、各 3 次相同；速度：FP32 對 h-i16（同分段、同 up），冷 L2 µs
static void grp_exp_hq() {
    constexpr int HC = KOPS_HC, D = KOPS_D, HCD = KOPS_HCD, LR = KOPS_LR, REP = 7;
    const int Tm = 8192;
    std::mt19937 rng(4243);
    std::normal_distribution<float> nd(0.f, 1.f);
    const auto di = rnd_bfw(260L * HCD, rng, 0.01f), up = rnd_bfw((long)HCD * LR, rng, 0.05f);
    std::vector<float> norm(HCD), h((size_t)Tm * HCD), out((size_t)Tm * D), inj((size_t)Tm * HC * HC);
    for (auto &v : norm) v = 1.f + 0.2f * nd(rng);
    for (size_t i = 0; i < h.size(); i++) h[i] = nd(rng) * ((i % HCD) % 97 == 0 ? 40.f : 1.f); // 帶一些離群通道
    for (auto &v : out) v = nd(rng);
    for (auto &v : inj) v = nd(rng);
    DBuf<uint16_t> ddi(di.size()), dup(up.size());
    ddi.up(di), dup.up(up);
    DBuf<float> dn(HCD), dh0(h.size()), dhd(h.size()), dh(h.size()), dout(out.size()), dinj(inj.size()), dhs0((size_t)Tm * HCD / 32), dhs((size_t)Tm * HCD / 32);
    DBuf<float> dr((size_t)Tm * HC), dio((size_t)Tm * HC * HC), dx((size_t)Tm * D), dr2((size_t)Tm * HC), dio2((size_t)Tm * HC * HC), dx2((size_t)Tm * D),
        hb((size_t)Tm * HCD), tsc((size_t)Tm * HCD / 32);
    DBuf<short> dhq0(h.size()), dhq(h.size()), tq(h.size());
    DBuf<uint8_t> ws(kpf_bf_hc_ws_bytes(Tm)), qa1(kpf_q4_qa_bytes(Tm, D)), qa2(kpf_q4_qa_bytes(Tm, D)), fl(64 << 20);
    dn.up(norm), dh0.up(h), dout.up(out), dinj.up(inj);
    KF(kpf_bf_h2q(0, (long)Tm * HCD, dh0.p, dhq0.p, dhs0.p));
    KF(kpf_bf_q2h(0, (long)Tm * HCD, dhq0.p, dhs0.p, dhd.p)); // 參考的起點 = 還原值
    CK(cudaMemset(fl.p, 1, fl.n));
    const uint16_t *wdown = ddi.p, *winj = ddi.p + (size_t)LR * HCD;
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    // q：h-i16；ref：參考（q = false 且 ref = true）；false/false = 一般的 FP32 路徑（量速度用）
    auto seq = [&](int T, int sub, bool q, bool ref, bool res, bool uq) {
        kpf_q4a a1, a2;
        kpf_q4_qa_view(qa1.p, T, D, &a1);
        kpf_q4_qa_view(qa2.p, T, D, &a2);
        for (int r0 = 0; r0 < T; r0 += sub) {
            const int n = T - r0 < sub ? T - r0 : sub;
            const float *op = res ? dout.p + (size_t)r0 * D : nullptr, *ip = res ? dinj.p + (size_t)r0 * HC * HC : nullptr;
            const size_t qo = (size_t)r0 * D, so = (size_t)r0 * (D / 64) * 8;
            if (q) {
                short *hq = dhq.p + (size_t)r0 * HCD;
                float *hs = dhs.p + (size_t)r0 * HCD / 32, *rp = dr2.p + (size_t)r0 * HC;
                KF(kpf_bf_hc_pre_hq(0, n, hq, hs, op, ip, dn.p, winj, rp, dio2.p + (size_t)r0 * HC * HC));
                KF(kpf_bf_hc_down_hq(0, n, hq, hs, rp, dn.p, wdown, ws.p));
                KF(kpf_bf_hc_mid_hq(0, n, ws.p));
                if (uq) KF(kpf_bf_hc_up_hq_q(0, n, ws.p, dup.p, hq, hs, rp, dn.p, dx2.p + qo, (int8_t *)a2.q1 + qo, (int8_t *)a2.q2 + qo, (char *)a2.sc + so));
                else KF(kpf_bf_hc_up_hq(0, n, ws.p, dup.p, hq, hs, rp, dn.p, dx2.p + qo));
            } else {
                float *hp = dh.p + (size_t)r0 * HCD, *rp = dr.p + (size_t)r0 * HC, *io = dio.p + (size_t)r0 * HC * HC;
                KF(kpf_bf_hc_pre(0, n, hp, op, ip, dn.p, winj, rp, io));
                if (ref && res) {
                    KF(kpf_bf_h2q(0, (long)n * HCD, hp, tq.p, tsc.p));
                    KF(kpf_bf_q2h(0, (long)n * HCD, tq.p, tsc.p, hp));
                    KF(kpf_bf_hc_pre(0, n, hp, nullptr, nullptr, dn.p, winj, rp, io));
                }
                KF(kpf_bf_hc_down(0, n, hp, rp, dn.p, wdown, ws.p));
                KF(kpf_bf_hc_mid(0, n, ws.p));
                if (uq) KF(kpf_bf_hc_up_q(0, n, ws.p, dup.p, hp, rp, dn.p, dx.p + qo, (int8_t *)a1.q1 + qo, (int8_t *)a1.q2 + qo, (char *)a1.sc + so));
                else KF(kpf_bf_hc_up(0, n, ws.p, dup.p, hp, rp, dn.p, dx.p + qo));
            }
        }
    };
    auto reset = [&](int T) {
        CK(cudaMemcpy(dh.p, dhd.p, (size_t)T * HCD * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(dhq.p, dhq0.p, (size_t)T * HCD * 2, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(dhs.p, dhs0.p, (size_t)T * HCD / 32 * 4, cudaMemcpyDeviceToDevice));
    };
    auto qbytes = [&](const DBuf<uint8_t> &b, int T) {
        kpf_q4a a;
        kpf_q4_qa_view(b.p, T, D, &a);
        std::vector<uint8_t> v((size_t)T * D * 2 + (size_t)T * (D / 64) * 8);
        CK(cudaMemcpy(v.data(), a.q1, (size_t)T * D, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(v.data() + (size_t)T * D, a.q2, (size_t)T * D, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(v.data() + (size_t)T * D * 2, a.sc, (size_t)T * (D / 64) * 8, cudaMemcpyDeviceToHost));
        return v;
    };
    printf("[exp-hq] h-i16 對參考逐位元（h 只容許 ±0）；分段 384 / 512 / 一次、各 3 次相同；速度 µs（%d 次、冷 L2 中位數）FP32 → h-i16\n", REP);
    for (int T : {1, 64, 209, 384, 512, 1000, 2048, 4096, 8192})
        for (int res = 1; res >= 0; res--)
            for (int uq = 0; uq < 2; uq++) {
                bool ok = true;
                for (int sub : {384, 512, 768, T}) {
                    uint64_t h0 = 0;
                    for (int k = 0; k < 3; k++) {
                        reset(T);
                        CK(cudaMemset(qa1.p, 0, qa1.n));
                        CK(cudaMemset(qa2.p, 0, qa2.n));
                        seq(T, 512, false, true, res, uq);
                        seq(T, sub, true, false, res, uq);
                        CK(cudaDeviceSynchronize());
                        KF(kpf_bf_q2h(0, (long)T * HCD, dhq.p, dhs.p, hb.p));
                        const auto A = dh.down((size_t)T * HCD), B = hb.down((size_t)T * HCD);
                        bool hok = true;
                        size_t nd = 0;
                        for (size_t i = 0; i < A.size(); i++)
                            if (memcmp(&A[i], &B[i], 4) && !(A[i] == 0.f && B[i] == 0.f)) hok = false, nd++;
                        const auto R1 = dr.down((size_t)T * HC), R2 = dr2.down((size_t)T * HC), I1 = dio.down((size_t)T * HC * HC),
                                   I2 = dio2.down((size_t)T * HC * HC), X1 = dx.down((size_t)T * D), X2 = dx2.down((size_t)T * D);
                        const bool qok = !uq || qbytes(qa1, T) == qbytes(qa2, T);
                        const bool e = hok && same_bits(R1.data(), R2.data(), R1.size()) && same_bits(I1.data(), I2.data(), I1.size()) &&
                                       same_bits(X1.data(), X2.data(), X1.size()) && qok;
                        if (!e && ok) printf("  T %d res %d uq %d sub %d 第 %d 次：h 不同 %zu 個、r %d、inject %d、x %d、量化 %d\n", T, res, uq, sub, k, nd,
                                             same_bits(R1.data(), R2.data(), R1.size()), same_bits(I1.data(), I2.data(), I1.size()),
                                             same_bits(X1.data(), X2.data(), X1.size()), qok);
                        ok = ok && e;
                        std::vector<uint8_t> hq((size_t)T * HCD * 2);
                        CK(cudaMemcpy(hq.data(), dhq.p, hq.size(), cudaMemcpyDeviceToHost));
                        uint64_t hh = fnv(hq.data(), hq.size(), fnv(X2.data(), X2.size() * 4));
                        if (k == 0) h0 = hh;
                        else ok = ok && hh == h0;
                    }
                }
                EXPECT(ok, "exp-hq T %d res %d uq %d：h-i16 與參考不同、隨分段改變或不可重現", T, res, uq);
                if (!res || T < 64) continue;
                const int sub = 768; // 同 eng_pf.c 的 hc()（h-i16）
                double tv[2][2];
                for (int round = 0; round < 2; round++)
                    for (int q = 0; q < 2; q++) {
                        reset(T);
                        auto f = [&]() { seq(T, sub, q, false, true, uq); };
                        tv[round][q] = bench_med(REP, fl, e0, e1, f);
                    }
                printf("T %5d uq %d sub %3d | FP32 %8.1f %8.1f | h-i16 %8.1f %8.1f | %+.1f%% | 逐位元 %s\n", T, uq, sub, tv[0][0], tv[1][0], tv[0][1], tv[1][1],
                       100.0 * ((tv[0][1] + tv[1][1]) / (tv[0][0] + tv[1][0]) - 1), ok ? "是" : "否");
            }
}


// ---------------------------------------------------------------- one：單片 activation 的 Q8_0 dense（kpf_q8_qa1、kpf_q4_gemm、kpf_q8pk_gemm 的 q2 = NULL）
static float q8_ref_dot1(const QA &a, int t, const uint8_t *wrow) { // CPU 參考：每個區塊依 K 的順序 acc = fmaf(fl(Σ q·w)·d, s, acc)
    const int K = a.K;
    float acc = 0.f;
    for (int b = 0; b < K / 32; b++) {
        const uint8_t *blk = wrow + (size_t)b * 34;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = h2f(dh);
        int i1 = 0;
        for (int o = 0; o < 32; o++) i1 += a.a1(t, 32 * b + o) * (int)(int8_t)blk[2 + o];
        const float f = (float)i1 * d;
        acc = fmaf(f, a.xs[(size_t)t * (K / 32) + b], acc);
    }
    return acc;
}
static void one_case(const char *name, const std::vector<uint8_t> &W, int N, int K, int Tmax, std::mt19937 &rng, bool quick) {
    printf("[one] %s N %d K %d Tmax %d\n", name, N, K, Tmax);
    DBuf<uint8_t> dW(W.size());
    dW.up(W);
    const bool pk = N % 128 == 0;
    DBuf<uint8_t> dpk(pk ? kpf_q8pk_bytes(N, K) : 16);
    if (pk) KF(kpf_q8pk_pack(0, dW.p, N, K, dpk.p));
    const std::vector<float> x = rnd_act(Tmax, K, rng);
    DBuf<float> dx(x.size());
    dx.up(x);
    DBuf<uint8_t> qb(kpf_q4_qa_bytes(Tmax, K));
    kpf_q4a a;
    KF(kpf_q8_qa1(0, Tmax, K, dx.p, K, qb.p, &a));
    EXPECT(a.q2 == nullptr, "kpf_q8_qa1 的 q2 應為 NULL");
    const QA ha = qa_down_one(a);
    { // 量化對 CPU（全部列）
        long bad = 0;
        for (int t = 0; t < Tmax; t++)
            for (int b = 0; b < K / 32; b++) {
                int8_t q[32];
                float sr;
                one_ref32(&x[(size_t)t * K + 32 * b], q, &sr);
                for (int i = 0; i < 32; i++) bad += q[i] != ha.a1(t, 32 * b + i);
                bad += memcmp(&sr, &ha.xs[(size_t)t * (K / 32) + b], 4) != 0;
            }
        EXPECT(bad == 0, "kpf_q8_qa1 對 CPU %ld 個不同", bad);
    }
    DBuf<float> dy((size_t)Tmax * N), dy2((size_t)Tmax * N);
    kpf_q4_gemm_path(0);
    KF(kpf_q4_gemm(0, &a, dW.p, 8, N, dy.p, N, KPF_GM_STORE, nullptr));
    CK(cudaDeviceSynchronize());
    const std::vector<float> Y = dy.down((size_t)Tmax * N);
    std::vector<int> rows;
    for (int t = 0; t < Tmax; t += std::max(1, Tmax / (quick ? 9 : 41))) rows.push_back(t);
    rows.push_back(Tmax - 1);
    std::vector<float> ref(rows.size() * (size_t)N);
#pragma omp parallel for collapse(2) schedule(dynamic, 64)
    for (size_t i = 0; i < rows.size(); i++)
        for (int n = 0; n < N; n++) ref[i * N + n] = q8_ref_dot1(ha, rows[i], W.data() + (size_t)n * row_bytes(8, K));
    long nbad = 0, nnf = 0;
    for (size_t i = 0; i < rows.size(); i++)
        for (int n = 0; n < N; n++) {
            const float g = Y[(size_t)rows[i] * N + n];
            if (memcmp(&g, &ref[i * N + n], 4)) {
                if (nbad < 3) printf("  t %d n %d: GPU %.9g CPU %.9g\n", rows[i], n, g, ref[i * N + n]);
                nbad++;
            }
            nnf += !std::isfinite(g);
        }
    EXPECT(nbad == 0, "對 CPU 參考 %ld 個不同（%zu 列 × %d 欄）", nbad, rows.size(), N);
    EXPECT(nnf == 0, "%ld 個非有限值", nnf);
    // 切段 × 路徑（kpf_q4_gemm 強制路徑 0–5、kpf_q8pk 的 variant 0 / 13 / 14）：第 r0 列起 T 列，與一次做完逐位元
    std::vector<int> Ts = {1, 2, 8, 16, 31, 32, 33, 48, 49, 64, 127, 128, 129, 209, 1023, 1024, 2048, 4096};
    if (quick) Ts = {1, 33, 64, 209, 2048};
    long ncmp = 0;
    for (int T : Ts) {
        if (T > Tmax) continue;
        for (int path = 0; path <= 8; path++) {
            if (path >= 6 && !pk) continue;
            const int r0 = T == Tmax ? 0 : (int)((T * 7919L + path * 131L) % (Tmax - T + 1));
            kpf_q4a s = a;
            s.q1 += (size_t)r0 * K;
            s.sc = (const float2 *)a.sc + (size_t)r0 * (K / 64);
            s.T = T;
            CK(cudaMemset(dy2.p, 0xff, (size_t)T * N * 4));
            if (path <= 5) {
                kpf_q4_gemm_path(path);
                KF(kpf_q4_gemm(0, &s, dW.p, 8, N, dy2.p, N, KPF_GM_STORE, nullptr));
            } else KF(kpf_q8pk_gemm(0, &s, dpk.p, N, dy2.p, N, KPF_GM_STORE, nullptr, path == 6 ? 0 : path + 6));
            CK(cudaDeviceSynchronize());
            const std::vector<float> y2 = dy2.down((size_t)T * N);
            size_t bad;
            const bool ok = same_bits(y2.data(), Y.data() + (size_t)r0 * N, (size_t)T * N, &bad);
            EXPECT(ok, "T %d 起點 %d 路徑 %d：第 %zu 個（列 %zu）與一次做完不同 %.9g vs %.9g", T, r0, path, bad, bad / N, y2[bad], Y[(size_t)r0 * N + bad]);
            ncmp++;
        }
    }
    kpf_q4_gemm_path(0);
    if (pk && K % 128 == 0 && N <= 640) gemm2_case(a, W, N, K, Tmax);
    // ACC / ROWS / F16（T 209、Tmax；kpf_q4_gemm 與 kpf_q8pk）：= 由 STORE 的結果在 host 算出（ACC：y + 原值；ROWS：y·g；F16：half_rn(y)）
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> pre((size_t)Tmax * N), gv(Tmax);
    for (auto &v : pre) v = nd(rng);
    for (auto &v : gv) v = nd(rng);
    DBuf<float> dg(Tmax);
    dg.up(gv);
    for (int T : {209, Tmax}) {
        if (T > Tmax) continue;
        for (int k = 0; k < (pk ? 2 : 1); k++)
            for (int mode : {KPF_GM_ACC, KPF_GM_ROWS, KPF_GM_F16}) {
                kpf_q4a s = a;
                s.T = T;
                CK(cudaMemcpy(dy2.p, pre.data(), (size_t)T * N * 4, cudaMemcpyHostToDevice));
                if (k == 0) KF(kpf_q4_gemm(0, &s, dW.p, 8, N, dy2.p, N, mode, dg.p));
                else KF(kpf_q8pk_gemm(0, &s, dpk.p, N, dy2.p, N, mode, dg.p, 0));
                CK(cudaDeviceSynchronize());
                long bad = 0;
                if (mode == KPF_GM_F16) {
                    std::vector<__half> hv((size_t)T * N);
                    CK(cudaMemcpy(hv.data(), dy2.p, hv.size() * 2, cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < hv.size(); i++) bad += __half_as_ushort(hv[i]) != __half_as_ushort(__float2half_rn(Y[i]));
                } else {
                    const std::vector<float> y2 = dy2.down((size_t)T * N);
                    for (size_t i = 0; i < y2.size(); i++) {
                        const float e = mode == KPF_GM_ACC ? Y[i] + pre[i] : Y[i] * gv[i / N];
                        bad += memcmp(&e, &y2[i], 4) != 0;
                    }
                }
                EXPECT(bad == 0, "mode %d T %d %s：%ld 個不同", mode, T, k ? "q8pk" : "q4_gemm", bad);
                ncmp++;
            }
    }
    printf("  CPU %zu 列、切段 × 路徑 × 模式 %ld 組\n", rows.size(), ncmp);
}
static void grp_one(const Gguf *gg, bool quick) {
    std::mt19937 rng(1217);
    const int Tm = quick ? 512 : 4096;
    const Shape shp[] = {{"qkv", 8192, 2048}, {"z", 4096, 2048}, {"out/o", 2048, 4096}, {"k/v sh g/u", 512, 2048}, {"sh down", 2048, 512}, {"odd 260", 260, 1024}};
    for (const Shape &s : shp) one_case(s.name, rnd_q8(s.N, s.K, rng), s.N, s.K, s.name[0] == 'q' && !quick ? 2048 : Tm, rng, quick);
    if (!gg) return;
    struct R { const char *t; long r0, n; } reals[] = {{"blk.12.attn_qkv_gate.weight", 0, 8192}, {"blk.12.ssm_out.weight", 0, 2048}, {"blk.39.attn_output.weight", 0, 2048},
                                                        {"blk.20.ffn_down_shexp.weight", 0, 2048}, {"blk.30.ffn_gate_shexp.weight", 0, 512}};
    for (const R &r : reals) {
        const GT &g = gg->get(r.t);
        if (g.type != 8) continue;
        one_case(r.t, gg->rows(g, r.r0, r.n), (int)r.n, (int)g.dims[0], quick ? 512 : 2048, rng, quick);
    }
}
// one-stress：隨機形狀、T 1…16384、隨機起點；engine 的選法（kpf_q8pk_ok → 複本 variant 0，否則 kpf_q4_gemm 自動），每 5 次改成隨機強制路徑；
// 偶數次另一條 stream 同時跑兩片的 kpf_q4_gemm。輸出在 GPU 上與一次做完的 16384 列逐位元比；每次逾時 20 秒。ST_N = 次數、ST_SEED = 種子
__global__ void k_cmp_bits(const uint32_t *a, const uint32_t *b, long n, unsigned long long *bad) {
    unsigned long long c = 0;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) c += a[i] != b[i];
    if (c) atomicAdd(bad, c);
}

// one-bench：同一個 activation 的兩片（現行）與單片，engine 的選法（kpf_q8pk_ok → 複本 variant 0，否則 kpf_q4_gemm 自動），冷 L2 交錯（9 次中位數 µs）。
// OB_T = T 清單（預設 1,2,4,8,16,24,32,48,64,128,209,512）
static void grp_one_bench() {
    std::mt19937 rng(5);
    const std::vector<int> Ts = env_list("OB_T", "1,2,4,8,16,24,32,48,64,128,209,512");
    const Shape shp[] = {{"qkv/q", 8192, 2048}, {"z", 4096, 2048}, {"out/o", 2048, 4096}, {"k/v/sh g/u", 512, 2048}, {"sh down", 2048, 512}};
    const int REP = 9, Tm = *std::max_element(Ts.begin(), Ts.end());
    DBuf<uint8_t> fl(64 << 20);
    CK(cudaMemset(fl.p, 1, fl.n));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    printf("[one-bench] µs（%d 次交錯、冷 L2 中位數）：兩片 → 單片\n", REP);
    for (const Shape &s : shp) {
        const auto w8 = rnd_q8(s.N, s.K, rng);
        DBuf<uint8_t> d8(w8.size()), pk(kpf_q8pk_bytes(s.N, s.K));
        d8.up(w8);
        KF(kpf_q8pk_pack(0, d8.p, s.N, s.K, pk.p));
        const auto x = rnd_act(Tm, s.K, rng);
        DBuf<float> dx(x.size()), dy((size_t)Tm * s.N);
        dx.up(x);
        DBuf<uint8_t> q2(kpf_q4_qa_bytes(Tm, s.K)), q1(kpf_q4_qa_bytes(Tm, s.K));
        kpf_q4a a2, a1;
        KF(kpf_q4_qa(0, Tm, s.K, dx.p, s.K, q2.p, &a2));
        KF(kpf_q8_qa1(0, Tm, s.K, dx.p, s.K, q1.p, &a1));
        for (int T : Ts) {
            std::vector<float> tv[2];
            auto run = [&](int i) {
                kpf_q4a b = i ? a1 : a2;
                b.T = T;
                if (kpf_q8pk_ok(T, s.N, s.K)) KF(kpf_q8pk_gemm(0, &b, pk.p, s.N, dy.p, s.N, KPF_GM_STORE, nullptr, 0));
                else KF(kpf_q4_gemm(0, &b, d8.p, 8, s.N, dy.p, s.N, KPF_GM_STORE, nullptr));
            };
            run(0), run(1);
            for (int r = 0; r < REP; r++)
                for (int i = 0; i < 2; i++) {
                    const int k = r & 1 ? 1 - i : i;
                    l2_flush(fl);
                    CK(cudaEventRecord(e0));
                    run(k);
                    CK(cudaEventRecord(e1));
                    CK(cudaEventSynchronize(e1));
                    tv[k].push_back(time_ms(e0, e1));
                }
            auto med = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return 1e3 * v[v.size() / 2]; };
            printf("%-10s T %5d %s | %8.1f → %8.1f (%+.1f%%)\n", s.name, T, kpf_q8pk_ok(T, s.N, s.K) ? "pk" : "q4", med(tv[0]), med(tv[1]),
                   100.0 * (med(tv[1]) / med(tv[0]) - 1));
        }
    }
}
static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void grp_one_stress() {
    const int NIT = getenv("ST_N") ? atoi(getenv("ST_N")) : 2500, TM = 16384;
    std::mt19937 rng(getenv("ST_SEED") ? atoi(getenv("ST_SEED")) : 99);
    struct S { const char *n; int N, K; std::unique_ptr<DBuf<uint8_t>> w, pk, qb; std::unique_ptr<DBuf<float>> y; kpf_q4a a; };
    std::vector<S> sh;
    const Shape shp[] = {{"qkv", 8192, 2048}, {"z", 4096, 2048}, {"out", 2048, 4096}, {"kv", 512, 2048}, {"shd", 2048, 512}};
    for (const Shape &p : shp) {
        S s;
        s.n = p.name, s.N = p.N, s.K = p.K;
        const auto W = rnd_q8(p.N, p.K, rng);
        s.w.reset(new DBuf<uint8_t>(W.size()));
        s.w->up(W);
        s.pk.reset(new DBuf<uint8_t>(kpf_q8pk_bytes(p.N, p.K)));
        KF(kpf_q8pk_pack(0, s.w->p, p.N, p.K, s.pk->p));
        const auto x = rnd_act(TM, p.K, rng);
        DBuf<float> dx(x.size());
        dx.up(x);
        s.qb.reset(new DBuf<uint8_t>(kpf_q4_qa_bytes(TM, p.K)));
        KF(kpf_q8_qa1(0, TM, p.K, dx.p, p.K, s.qb->p, &s.a));
        s.y.reset(new DBuf<float>((size_t)TM * p.N));
        kpf_q4_gemm_path(0);
        KF(kpf_q4_gemm(0, &s.a, s.w->p, 8, p.N, s.y->p, p.N, KPF_GM_STORE, nullptr));
        CK(cudaDeviceSynchronize());
        sh.push_back(std::move(s));
    }
    // 共駐：兩片的 activation 與一個 GEMM
    DBuf<float> cx((size_t)4096 * 2048), cy((size_t)4096 * 8192);
    CK(cudaMemset(cx.p, 0, cx.n * 4));
    DBuf<uint8_t> cq(kpf_q4_qa_bytes(4096, 2048));
    kpf_q4a ca;
    KF(kpf_q4_qa(0, 4096, 2048, cx.p, 2048, cq.p, &ca));
    cudaStream_t s2;
    CK(cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking));
    DBuf<float> out((size_t)TM * 8192);
    DBuf<unsigned long long> dbad(1);
    cudaEvent_t ev;
    CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    long ndiff = 0, ntimeout = 0, npk = 0, nq4 = 0;
    std::uniform_real_distribution<double> ld(0.0, log(16384.0));
    for (int it = 0; it < NIT; it++) {
        S &s = sh[rng() % sh.size()];
        const int T = std::min(TM, std::max(1, (int)exp(ld(rng)) + (int)(rng() % 3)));
        const int r0 = (int)(rng() % (TM - T + 1));
        kpf_q4a b = s.a;
        b.q1 += (size_t)r0 * s.K;
        b.sc = (const float2 *)s.a.sc + (size_t)r0 * (s.K / 64);
        b.T = T;
        if (it % 2 == 0) {
            kpf_q4_gemm_path(0);
            KF(kpf_q4_gemm(s2, &ca, sh[0].w->p, 8, 8192, cy.p, 8192, KPF_GM_STORE, nullptr));
        }
        const bool force = it % 5 == 4;
        if (force ? (rng() % 2) : kpf_q8pk_ok(T, s.N, s.K)) {
            KF(kpf_q8pk_gemm(0, &b, s.pk->p, s.N, out.p, s.N, KPF_GM_STORE, nullptr, force ? 13 + (int)(rng() % 2) : 0));
            npk++;
        } else {
            kpf_q4_gemm_path(force ? (int)(rng() % 6) : 0);
            KF(kpf_q4_gemm(0, &b, s.w->p, 8, s.N, out.p, s.N, KPF_GM_STORE, nullptr));
            nq4++;
        }
        CK(cudaEventRecord(ev, 0));
        const double t0 = now_s();
        while (cudaEventQuery(ev) == cudaErrorNotReady) {
            if (now_s() - t0 > 20) { ntimeout++; fprintf(stderr, "逾時：it %d %s T %d r0 %d\n", it, s.n, T, r0); exit(3); }
        }
        CK(cudaMemset(dbad.p, 0, 8));
        k_cmp_bits<<<192, 256>>>((const uint32_t *)out.p, (const uint32_t *)(s.y->p + (size_t)r0 * s.N), (long)T * s.N, dbad.p);
        unsigned long long nb = 0;
        CK(cudaMemcpy(&nb, dbad.p, 8, cudaMemcpyDeviceToHost));
        if (nb) {
            if (ndiff < 5) printf("  不同：it %d %s T %d r0 %d force %d：%llu 個\n", it, s.n, T, r0, (int)force, nb);
            ndiff++;
        }
        CK(cudaStreamSynchronize(s2));
    }
    kpf_q4_gemm_path(0);
    printf("[one-stress] %d 次（複本 %ld、kpf_q4_gemm %ld）：不同 %ld、逾時 %ld\n", NIT, npk, nq4, ndiff, ntimeout);
    EXPECT(ndiff == 0 && ntimeout == 0, "one-stress：不同 %ld、逾時 %ld", ndiff, ntimeout);
    CK(cudaStreamDestroy(s2));
}
int main(int argc, char **argv) {
    const char *ggf = nullptr;
    bool quick = false;
    std::vector<std::string> groups;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gguf") && i + 1 < argc) ggf = argv[++i];
        else if (!strcmp(argv[i], "--quick")) quick = true;
        else groups.push_back(argv[i]);
    }
    Gguf gg;
    if (ggf && !gg.open(ggf)) { fprintf(stderr, "打不開 %s\n", ggf); return 2; }
    const Gguf *gp = ggf ? &gg : nullptr;
    if (groups.empty()) groups = {"gemm"};
    for (const std::string &g : groups) {
        if (g == "gemm") grp_gemm(gp, quick);
        else if (g == "bench-gemm") grp_bench_gemm(quick);
        else if (g == "exp-dg") grp_exp_dg();
        else if (g == "moe") grp_moe(gp, quick);
        else if (g == "bf16") grp_bf16(gp, quick);
        else if (g == "prod") grp_prod(quick);
        else if (g == "bench-bf16") grp_bench_bf16(quick);
        else if (g == "bench-moe") grp_bench_moe(quick);
        else if (g == "exp-s6") grp_exp_s6();
        else if (g == "exp-mgu") grp_exp_mgu();
        else if (g == "exp-hc") grp_exp_hc();
        else if (g == "exp-qg") grp_exp_qg();
        else if (g == "exp-hq") grp_exp_hq();
        else if (g == "one") grp_one(gp, quick);
        else if (g == "one-stress") grp_one_stress();
        else if (g == "one-bench") grp_one_bench();
        else { fprintf(stderr, "不認得的組 %s\n", g.c_str()); return 2; }
    }
    printf(g_fail ? "== FAIL（%d 項）\n" : "== PASS\n", g_fail);
    return g_fail ? 1 : 0;
}
