// kq：S8_K INT8 tensor core GEMM（kq_gemm、kq_matvec 的 NB > 8）的單元測試與量測
//   build/kq_gemm_test [--strata Ultra檔] [--ms 16,32,…] [--no-bench]
//   正確性：對照原本的 matvec（每 8 列一組，FP32）：每列（token）的相對誤差 ‖y − ref‖ / ‖ref‖；lm_head 形狀 [248320, 2048] 的 logits KL
//          （有 --strata 時用真實的 lm_head，否則隨機權重）；另外檢查 kq_matvec_ex（NB > 8）與 kq_gemm 逐位元相同、ldy / scale / KQ_ACC、
//          kq_gemm_qx_multi
//   量測：M = 16 … 2048 時三種形狀的 µs、TFLOPS、權重的有效 GB/s，與「每 8 列一組呼叫 matvec」比較（CUDA Graph 裡連續 launch，權重輪流用多份，量到的是 DRAM）
#include "kq_common.h"
#define _Static_assert static_assert // strata.h 是 C
extern "C" {
#include "strata.h"
}

static float *upload(const std::vector<float> &v) {
    float *d = dalloc<float>(v.size());
    CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
}
static std::vector<float> download(const float *d, size_t n) {
    std::vector<float> v(n);
    CK(cudaMemcpy(v.data(), d, n * 4, cudaMemcpyDeviceToHost));
    return v;
}
static uint8_t *upload_w(const std::vector<uint8_t> &w) {
    uint8_t *d = dalloc<uint8_t>(w.size());
    CK(cudaMemcpy(d, w.data(), w.size(), cudaMemcpyHostToDevice));
    return d;
}

struct WsBuf {
    void *p = nullptr;
    size_t n = 0;
    void *get(size_t need) {
        if (need > n) {
            if (p) cudaFree(p);
            CK(cudaMalloc(&p, need));
            CK(cudaMemset(p, 0, need));
            n = need;
        }
        return p;
    }
} g_ws;

// 參考：原本的 matvec，每 8 列一組
static void ref_mv(cudaStream_t s, const void *W, int N, int K, const float *x, float *y, int M) {
    for (int t = 0; t < M; t += KQ_NB_MAX) KQ(kq_matvec(s, W, KQ_S8_K, N, K, x + (size_t)t * K, y + (size_t)t * N, std::min((int)KQ_NB_MAX, M - t), 0));
}
static void run_gemm(cudaStream_t s, const void *W, int N, int K, const float *x, float *y, int M, unsigned fl = 0, const float *scale = nullptr,
                     int ldy = 0) {
    const size_t need = kq_gemm_ws_bytes(KQ_S8_K, N, K, M);
    KQ(kq_gemm(s, W, KQ_S8_K, N, K, x, 0, y, ldy, scale, M, g_ws.get(need), need, fl));
}

struct Err {
    double mean = 0, max = 0;
};
static Err rel_err(const std::vector<float> &y, const std::vector<float> &r, int N, int M) {
    Err e;
    for (int t = 0; t < M; t++) {
        double d = 0, n = 0;
        for (int i = 0; i < N; i++) {
            const double a = y[(size_t)t * N + i], b = r[(size_t)t * N + i];
            d += (a - b) * (a - b);
            n += b * b;
        }
        const double v = std::sqrt(d / std::max(n, 1e-300));
        e.mean += v / M;
        e.max = std::max(e.max, v);
    }
    return e;
}

static std::vector<float> gauss(size_t n, std::mt19937 &rng, float sd = 1.f) {
    std::normal_distribution<float> nd(0.f, sd);
    std::vector<float> v(n);
    for (auto &x : v) x = nd(rng);
    return v;
}

static int g_fail = 0;

// 一個形狀：每列相對誤差
static void check_shape(cudaStream_t s, int N, int K, const std::vector<int> &ms, std::mt19937 &rng) {
    const std::vector<uint8_t> w = rnd_weights(KQ_S8_K, N, K, rng);
    uint8_t *dW = upload_w(w);
    const int Mmax = *std::max_element(ms.begin(), ms.end());
    float *dx = upload(gauss((size_t)Mmax * K, rng));
    float *dy = dalloc<float>((size_t)Mmax * N), *dr = dalloc<float>((size_t)Mmax * N);
    for (int M : ms) {
        ref_mv(s, dW, N, K, dx, dr, M);
        run_gemm(s, dW, N, K, dx, dy, M);
        CK(cudaStreamSynchronize(s));
        const Err e = rel_err(download(dy, (size_t)M * N), download(dr, (size_t)M * N), N, M);
        const bool bad = !(e.max < 2e-2);
        g_fail += bad;
        printf("  [%6d, %5d] M %5d：每列相對誤差 平均 %.2e 最大 %.2e%s\n", N, K, M, e.mean, e.max, bad ? "  ← 太大" : "");
    }
    cudaFree(dW);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dr);
}

// kq_matvec_ex（NB > 8）與 kq_gemm 逐位元相同；ldy、scale、KQ_ACC；kq_matvec_multi
static void check_api(cudaStream_t s, std::mt19937 &rng) {
    const int N = 1000, K = 2048, M = 37, ldy = 1024;
    uint8_t *dW = upload_w(rnd_weights(KQ_S8_K, N, K, rng)), *dW2 = upload_w(rnd_weights(KQ_S8_K, 512, K, rng));
    float *dx = upload(gauss((size_t)M * K, rng));
    std::vector<float> sc(M), y0((size_t)M * ldy);
    for (int t = 0; t < M; t++) sc[t] = 0.5f + t * 0.01f;
    for (auto &v : y0) v = (float)(rng() % 100) * 0.01f;
    float *dsc = upload(sc), *dy1 = upload(y0), *dy2 = upload(y0), *dz = dalloc<float>((size_t)M * N), *dz2 = dalloc<float>((size_t)M * 512);
    float *dm1 = dalloc<float>((size_t)M * N), *dm2 = dalloc<float>((size_t)M * 512);
    run_gemm(s, dW, N, K, dx, dy1, M, KQ_ACC, dsc, ldy);
    KQ(kq_matvec_ex(s, dW, KQ_S8_K, N, K, dx, 0, dy2, ldy, dsc, M, KQ_ACC));
    run_gemm(s, dW, N, K, dx, dz, M);
    run_gemm(s, dW2, 512, K, dx, dz2, M);
    kq_mv_part pp[2] = {{dW, KQ_S8_K, N, dm1, 0}, {dW2, KQ_S8_K, 512, dm2, 0}};
    KQ(kq_matvec_multi(s, pp, 2, K, dx, K, M, KQ_PDL));
    CK(cudaStreamSynchronize(s));
    const auto a = download(dy1, y0.size()), b = download(dy2, y0.size()), z = download(dz, (size_t)M * N);
    int bad = memcmp(a.data(), b.data(), a.size() * 4) != 0;
    for (int t = 0; t < M; t++)
        for (int i = 0; i < ldy; i++) {
            const float want = i < N ? y0[(size_t)t * ldy + i] + sc[t] * z[(size_t)t * N + i] : y0[(size_t)t * ldy + i];
            if (std::fabs(a[(size_t)t * ldy + i] - want) > 1e-4f * (1 + std::fabs(want))) bad++;
        }
    {
        float *dr = dalloc<float>((size_t)M * N);
        ref_mv(s, dW, N, K, dx, dr, M);
        CK(cudaStreamSynchronize(s));
        bad += !(rel_err(z, download(dr, (size_t)M * N), N, M).max < 2e-2);
        cudaFree(dr);
    }
    bad += memcmp(download(dm1, (size_t)M * N).data(), z.data(), z.size() * 4) != 0;
    bad += memcmp(download(dm2, (size_t)M * 512).data(), download(dz2, (size_t)M * 512).data(), (size_t)M * 512 * 4) != 0;
    printf("  API（kq_matvec_ex NB %d == kq_gemm 逐位元、對 matvec 的誤差、ldy / scale / KQ_ACC、kq_matvec_multi）：%s\n", M, bad ? "錯" : "OK");
    g_fail += bad != 0;
    for (void *p : {(void *)dW, (void *)dW2, (void *)dx, (void *)dsc, (void *)dy1, (void *)dy2, (void *)dz, (void *)dz2, (void *)dm1, (void *)dm2}) cudaFree(p);
}

// kq_gemm_qx_multi（兩個矩陣一次 launch）：跟兩個矩陣接成一個的 kq_gemm_qx 逐位元相同；每列的結果跟 M 無關（M = 1…SM_BMAX，對照 M = SM_BMAX）；
// 對 matvec 的誤差
static void check_qx_multi(cudaStream_t s, int N0, int N1, int K, std::mt19937 &rng) {
    const int MM = SM_BMAX, N = N0 + N1;
    const std::vector<uint8_t> w0 = rnd_weights(KQ_S8_K, N0, K, rng), w1 = rnd_weights(KQ_S8_K, N1, K, rng);
    std::vector<uint8_t> wc(w0);
    wc.insert(wc.end(), w1.begin(), w1.end());
    uint8_t *d0 = upload_w(w0), *d1 = upload_w(w1), *dc = upload_w(wc);
    float *dx = upload(gauss((size_t)MM * K, rng));
    uint8_t *dq = dalloc<uint8_t>(kq_qx_bytes(K, MM));
    KQ(kq_qact(s, dx, K, K, MM, dq, MM, 0));
    const kq_qx qx = kq_qx_view(dq, K, MM);
    float *dy0 = dalloc<float>((size_t)MM * N0), *dy1 = dalloc<float>((size_t)MM * N1), *dyc = dalloc<float>((size_t)MM * N);
    size_t need = 0;
    for (int M = 1; M <= MM; M++) need = std::max(need, kq_gemm_ws_bytes(KQ_S8_K, N, K, M));
    void *ws = g_ws.get(need);
    need = g_ws.n;
    std::vector<float> r0, r1;
    int bad = 0;
    for (int M = MM; M >= 1; M--) {
        CK(cudaMemsetAsync(dy0, 0xff, (size_t)MM * N0 * 4, s));
        CK(cudaMemsetAsync(dy1, 0xff, (size_t)MM * N1 * 4, s));
        CK(cudaMemsetAsync(dyc, 0xff, (size_t)MM * N * 4, s));
        const kq_mv_part pp[2] = {{d0, KQ_S8_K, N0, dy0, 0}, {d1, KQ_S8_K, N1, dy1, 0}};
        KQ(kq_gemm_qx_multi(s, pp, 2, K, &qx, nullptr, M, ws, need, KQ_PDL));
        KQ(kq_gemm_qx(s, dc, KQ_S8_K, N, K, &qx, dyc, 0, nullptr, M, ws, need, KQ_PDL));
        CK(cudaStreamSynchronize(s));
        const auto a0 = download(dy0, (size_t)M * N0), a1 = download(dy1, (size_t)M * N1), c = download(dyc, (size_t)M * N);
        if (M == MM) {
            r0 = a0, r1 = a1;
            float *dr = dalloc<float>((size_t)MM * N);
            ref_mv(s, dc, N, K, dx, dr, MM);
            CK(cudaStreamSynchronize(s));
            bad += !(rel_err(c, download(dr, (size_t)MM * N), N, MM).max < 2e-2);
            cudaFree(dr);
        }
        for (int t = 0; t < M; t++) {
            bad += memcmp(&a0[(size_t)t * N0], &r0[(size_t)t * N0], (size_t)N0 * 4) != 0;
            bad += memcmp(&a1[(size_t)t * N1], &r1[(size_t)t * N1], (size_t)N1 * 4) != 0;
            bad += memcmp(&c[(size_t)t * N], &a0[(size_t)t * N0], (size_t)N0 * 4) != 0;
            bad += memcmp(&c[(size_t)t * N + N0], &a1[(size_t)t * N1], (size_t)N1 * 4) != 0;
        }
    }
    printf("  kq_gemm_qx_multi [%d + %d, %d]（== 接成一個矩陣、M = 1…%d 每列逐位元相同、對 matvec 的誤差）：%s\n", N0, N1, K, MM, bad ? "錯" : "OK");
    g_fail += bad != 0;
    for (void *p : {(void *)d0, (void *)d1, (void *)dc, (void *)dx, (void *)dq, (void *)dy0, (void *)dy1, (void *)dyc}) cudaFree(p);
}

// lm_head 的 logits KL(ref ‖ gemm)
static void check_kl(cudaStream_t s, const uint8_t *dW, int N, int K, const char *what, std::mt19937 &rng) {
    const int M = 64;
    float *dy = dalloc<float>((size_t)M * N), *dr = dalloc<float>((size_t)M * N);
    for (float sd : {1.f, 3.f}) {
        float *dx = upload(gauss((size_t)M * K, rng, sd));
        ref_mv(s, dW, N, K, dx, dr, M);
        run_gemm(s, dW, N, K, dx, dy, M);
        CK(cudaStreamSynchronize(s));
        const auto y = download(dy, (size_t)M * N), r = download(dr, (size_t)M * N);
        double klm = 0, klx = 0, sdl = 0;
        int agree = 0;
        for (int t = 0; t < M; t++) {
            const float *a = &r[(size_t)t * N], *b = &y[(size_t)t * N];
            double ma = -1e300, mb = -1e300, s1 = 0, s2 = 0;
            int ia = 0, ib = 0;
            for (int i = 0; i < N; i++) {
                if (a[i] > ma) ma = a[i], ia = i;
                if (b[i] > mb) mb = b[i], ib = i;
                s1 += a[i];
                s2 += (double)a[i] * a[i];
            }
            sdl += std::sqrt(s2 / N - (s1 / N) * (s1 / N)) / M;
            agree += ia == ib;
            double za = 0, zb = 0;
            for (int i = 0; i < N; i++) za += std::exp(a[i] - ma), zb += std::exp(b[i] - mb);
            const double la = std::log(za) + ma, lb = std::log(zb) + mb;
            double kl = 0;
            for (int i = 0; i < N; i++) {
                const double pa = a[i] - la, pb = b[i] - lb;
                kl += std::exp(pa) * (pa - pb);
            }
            klm += kl / M;
            klx = std::max(klx, kl);
        }
        const auto e = rel_err(y, r, N, M);
        printf("  lm_head %s [%d, %d] M %d、x ~ N(0, %.0f²)：logits 標準差 %.2f；KL 平均 %.2e 最大 %.2e；argmax 相同 %d/%d；每列相對誤差 平均 %.2e 最大 %.2e\n",
               what, N, K, M, sd, sdl, klm, klx, agree, M, e.mean, e.max);
        g_fail += !(klm < 1e-3);
        cudaFree(dx);
    }
    cudaFree(dy);
    cudaFree(dr);
}

// ---------------------------------------------------------------- Q8_0：對 CPU 整數參考逐位元、所有 kernel 路徑之間逐位元、M = 1…SM_BMAX
extern "C" void kq_gemm_force(int path); // kq_gemm_i8.cu（測試用）
extern "C" int kq_gemm_spb(int N, int K);
// 路徑：0 自動、1 k_q8d4（M ≤ 8）、10 + nt k_q8gemm、20 + nt k_q8gemt（nt 0 = 128 × 32 的 tile）
static const int kQ8Paths[] = {0, 1, 11, 12, 14, 15, 10, 21, 22, 24, 25, 20};

// 隨機 Q8_0：int8 隨機，d 的 fp16 指數欄位在 [emin, emax]
static std::vector<uint8_t> rnd_q8(long rows, int K, std::mt19937 &rng, int emin = 5, int emax = 18) {
    std::vector<uint8_t> v = rnd_weights(KQ_Q8_0, rows, K, rng);
    for (size_t o = 0; o < v.size(); o += 34) {
        const uint16_t h = rnd_half(rng, emin, emax);
        memcpy(v.data() + o, &h, 2);
    }
    return v;
}
struct QxHost {
    std::vector<int8_t> q[3];
    std::vector<float> xs;
};
static QxHost qx_host(const kq_qx &qx, int K, int M) {
    QxHost h;
    for (int s = 0; s < (int)KQ_QX_NS; s++) h.q[s] = down(qx.q[s], (size_t)M * K);
    h.xs = download(qx.xs, (size_t)M * K / 64);
    return h;
}
// CPU 參考 y[t][n]（kq_cpu_q8_0_dot），t < M
static std::vector<float> cpu_q8(const uint8_t *w, long N, int K, const QxHost &h, int M) {
    const int spb = kq_gemm_spb((int)N, K);
    const size_t rb = (size_t)K / 32 * 34;
    std::vector<float> y((size_t)M * N);
#pragma omp parallel for schedule(dynamic, 64)
    for (long n = 0; n < N; n++)
        for (int t = 0; t < M; t++)
            y[(size_t)t * N + n] = kq_cpu_q8_0_dot(w + n * rb, K, spb, h.q[0].data() + (size_t)t * K, h.q[1].data() + (size_t)t * K,
                                                   KQ_QX_NS == 3 ? h.q[2].data() + (size_t)t * K : nullptr, h.xs.data() + (size_t)t * K / 64);
    return y;
}
static long nonfinite(const std::vector<float> &v) {
    long n = 0;
    for (float f : v) n += !std::isfinite(f);
    return n;
}

// 一個形狀（N1 > 0：kq_gemm_qx_multi 兩個矩陣 [N0 + N1]）：每條路徑、每個 M，前 M 列跟 CPU 參考逐位元相同
static void check_q8(cudaStream_t s, const char *what, const std::vector<uint8_t> &w, int N0, int N1, int K, const std::vector<int> &ms,
                     const std::vector<int> &paths, std::mt19937 &rng) {
    const int N = N0 + N1, MM = *std::max_element(ms.begin(), ms.end());
    const size_t rb = (size_t)K / 32 * 34;
    const std::vector<uint8_t> w0(w.begin(), w.begin() + rb * N0), w1(w.begin() + rb * N0, w.end());
    uint8_t *d0 = upload_w(w0), *d1 = N1 ? upload_w(w1) : nullptr;
    float *dx = upload(gauss((size_t)MM * K, rng));
    uint8_t *dq = dalloc<uint8_t>(kq_qx_bytes(K, MM));
    KQ(kq_qact(s, dx, K, K, MM, dq, MM, 0));
    const kq_qx qx = kq_qx_view(dq, K, MM);
    CK(cudaStreamSynchronize(s));
    const std::vector<float> ref = cpu_q8(w.data(), N, K, qx_host(qx, K, MM), MM);
    float *dy0 = dalloc<float>((size_t)MM * N0), *dy1 = dalloc<float>((size_t)MM * std::max(N1, 1));
    size_t need = 0; // 工作區的部分和大小跟 tile 有關：每條路徑都算
    for (int path : paths)
        for (int M : ms) {
            kq_gemm_force(path);
            need = std::max(need, kq_gemm_ws_bytes(KQ_Q8_0, N, K, M));
        }
    kq_gemm_force(0);
    void *ws = g_ws.get(need);
    need = g_ws.n;
    long bad = 0, runs = 0;
    std::string badp;
    for (int path : paths) {
        long bp = 0;
        for (int M : ms) {
            if (path == 1 && M > 8) continue;
            kq_gemm_force(path);
            CK(cudaMemsetAsync(dy0, 0xff, (size_t)MM * N0 * 4, s));
            int rc;
            if (N1) {
                CK(cudaMemsetAsync(dy1, 0xff, (size_t)MM * N1 * 4, s));
                const kq_mv_part pp[2] = {{d0, KQ_Q8_0, N0, dy0, 0}, {d1, KQ_Q8_0, N1, dy1, 0}};
                rc = kq_gemm_qx_multi(s, pp, 2, K, &qx, nullptr, M, ws, need, KQ_PDL);
            } else {
                rc = kq_gemm_qx(s, d0, KQ_Q8_0, N0, K, &qx, dy0, 0, nullptr, M, ws, need, KQ_PDL);
            }
            if (rc) {
                fprintf(stderr, "Q8_0 %s 路徑 %d M %d：%s（%s）\n", what, path, M, kq_strerror(rc), cudaGetErrorString(cudaGetLastError()));
                exit(2);
            }
            CK(cudaStreamSynchronize(s));
            kq_gemm_force(0);
            const auto a0 = download(dy0, (size_t)M * N0);
            const auto a1 = N1 ? download(dy1, (size_t)M * N1) : std::vector<float>();
            for (int t = 0; t < M; t++) {
                bp += memcmp(&a0[(size_t)t * N0], &ref[(size_t)t * N], (size_t)N0 * 4) != 0;
                if (N1) bp += memcmp(&a1[(size_t)t * N1], &ref[(size_t)t * N + N0], (size_t)N1 * 4) != 0;
            }
            runs++;
        }
        if (bp) badp += " " + std::to_string(path), bad += bp;
    }
    const long nf = nonfinite(ref);
    char shp[48];
    if (N1) snprintf(shp, sizeof shp, "[%d + %d, %d]", N0, N1, K);
    else snprintf(shp, sizeof shp, "[%d, %d]", N0, K);
    printf("  Q8_0 %-28s %-18s M %d…%d、%zu 條路徑共 %ld 次：對 CPU 整數參考%s%s\n", what, shp, ms.front(), ms.back(),
           paths.size(), runs, bad ? "不同，路徑" : "逐位元相同", badp.c_str());
    if (nf) printf("    參考有 %ld 個非有限值\n", nf);
    g_fail += bad != 0 || nf != 0;
    for (void *p : {(void *)d0, (void *)d1, (void *)dx, (void *)dq, (void *)dy0, (void *)dy1}) cudaFree(p);
}

// kq_gemm（x 是 FP32）== kq_qact + kq_gemm_qx；scale、KQ_ACC、ldy；兩個不同型別的矩陣拒收
static void check_q8_api(cudaStream_t s, std::mt19937 &rng) {
    const int N = 1000, K = 2048, M = 37, ldy = 1024;
    uint8_t *dW = upload_w(rnd_q8(N, K, rng));
    float *dx = upload(gauss((size_t)M * K, rng));
    std::vector<float> sc(M), y0((size_t)M * ldy);
    for (int t = 0; t < M; t++) sc[t] = 0.5f + t * 0.01f;
    for (auto &v : y0) v = (float)(rng() % 100) * 0.01f;
    float *dsc = upload(sc), *dy1 = upload(y0), *dz = dalloc<float>((size_t)M * N), *dz2 = dalloc<float>((size_t)M * N);
    void *ws = g_ws.get(kq_gemm_ws_bytes(KQ_Q8_0, N, K, M));
    KQ(kq_gemm(s, dW, KQ_Q8_0, N, K, dx, 0, dy1, ldy, dsc, M, ws, g_ws.n, KQ_ACC));
    KQ(kq_gemm(s, dW, KQ_Q8_0, N, K, dx, 0, dz, 0, nullptr, M, ws, g_ws.n, 0));
    uint8_t *dq = dalloc<uint8_t>(kq_qx_bytes(K, M));
    KQ(kq_qact(s, dx, K, K, M, dq, M, 0));
    const kq_qx qx = kq_qx_view(dq, K, M);
    KQ(kq_gemm_qx(s, dW, KQ_Q8_0, N, K, &qx, dz2, 0, nullptr, M, ws, g_ws.n, 0));
    CK(cudaStreamSynchronize(s));
    const auto a = download(dy1, y0.size()), z = download(dz, (size_t)M * N), z2 = download(dz2, (size_t)M * N);
    const long b1 = memcmp(z.data(), z2.data(), z.size() * 4) != 0;
    long b2 = 0;
    for (int t = 0; t < M; t++)
        for (int i = 0; i < ldy; i++) {
            volatile float prod = i < N ? z[(size_t)t * N + i] * sc[t] : 0.f; // 先捨入乘積（host 編譯器會把 a + b·c 併成 FMA）
            const float want = i < N ? y0[(size_t)t * ldy + i] + prod : y0[(size_t)t * ldy + i];
            b2 += memcmp(&a[(size_t)t * ldy + i], &want, 4) != 0;
        }
    const kq_mv_part pp[2] = {{dW, KQ_Q8_0, N, dz, 0}, {dW, KQ_S8_K, N, dz2, 0}};
    const long b3 = kq_gemm_qx_multi(s, pp, 2, K, &qx, nullptr, M, ws, g_ws.n, 0) != KQ_ETYPE;
    const long bad = b1 + b2 + b3;
    printf("  Q8_0 API（kq_gemm == kq_qact + kq_gemm_qx、scale / KQ_ACC / ldy 逐位元、混型別拒收）：%s", bad ? "錯" : "OK");
    if (bad) printf("（%ld / %ld / %ld）", b1, b2, b3);
    printf("\n");
    g_fail += bad != 0;
    for (void *p : {(void *)dW, (void *)dx, (void *)dsc, (void *)dy1, (void *)dz, (void *)dz2, (void *)dq}) cudaFree(p);
}

static void run_q8(cudaStream_t s, std::mt19937 &rng, const char *gguf) {
    printf("== Q8_0（activation %d 片）：對 CPU 整數參考逐位元；路徑 = 自動 / k_q8d4 / k_q8gemm NT 1 2 4 5 w / k_q8gemt NT 1 2 4 5 w\n", (int)KQ_QX_NS);
    std::vector<int> mall(SM_BMAX);
    for (int i = 0; i < SM_BMAX; i++) mall[i] = i + 1;
    const std::vector<int> mbig = {1, 2, 8, 9, 33, 64, 72, SM_BMAX};
    const std::vector<int> all(std::begin(kQ8Paths), std::end(kQ8Paths));
    check_q8_api(s, rng);
    struct Sh {
        const char *what;
        int N0, N1, K;
    };
    const Sh shapes[] = {{"qkv_gate", 12288, 0, 2048},          {"attn q", 8192, 0, 2048},          {"ssm_out / attn o", 2048, 0, 4096},
                         {"attn k / v", 512, 0, 2048},          {"shared gate + up", 512, 512, 2048}, {"PLE key + value", 8192, 2048, 2048},
                         {"shared down", 2048, 0, 512},         {"N 不是 tile 的倍數", 1000, 0, 512}, {"N 小、K 大", 77, 0, 8192},
                         {"兩矩陣、N0 不是 tile 的倍數", 300, 500, 2048}};
    for (const Sh &h : shapes) check_q8(s, h.what, rnd_q8((long)h.N0 + h.N1, h.K, rng), h.N0, h.N1, h.K, mall, all, rng);
    check_q8(s, "lm_head（隨機）", rnd_q8(248320, 2048, rng, 8, 12), 248320, 0, 2048, mbig, all, rng);
    if (!gguf) return;
    Gguf gg;
    if (!gg.open_dir(gguf)) { fprintf(stderr, "讀不了 %s\n", gguf); exit(2); }
    printf("== Q8_0 真實權重（%s，依 offset 唯讀切出）\n", gguf);
    struct R {
        const char *a, *b;
    };
    const R rs[] = {{"blk.0.attn_qkv_gate.weight", nullptr},  {"blk.0.ssm_out.weight", nullptr},  {"blk.3.attn_q.weight", nullptr},
                    {"blk.3.attn_k.weight", nullptr},         {"blk.3.attn_v.weight", nullptr},   {"blk.3.attn_output.weight", nullptr},
                    {"blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight"}, {"blk.0.ffn_down_shexp.weight", nullptr},
                    {"blk.1.ple_key.weight", "blk.1.ple_value.weight"}, {"blk.38.attn_qkv_gate.weight", nullptr}, {"output.weight", nullptr}};
    for (const R &r : rs) {
        const GT *a = gg.get(r.a), *b = r.b ? gg.get(r.b) : nullptr;
        if (!a || a->type != KQ_Q8_0 || (r.b && (!b || b->type != KQ_Q8_0))) {
            printf("  （沒有 Q8_0 的 %s，略過）\n", r.a);
            g_fail++;
            continue;
        }
        std::vector<uint8_t> w = gg.read_rows(*a, 0, a->rows());
        int N1 = 0;
        if (b) {
            const std::vector<uint8_t> wb = gg.read_rows(*b, 0, b->rows());
            w.insert(w.end(), wb.begin(), wb.end());
            N1 = (int)b->rows();
        }
        check_q8(s, r.a, w, (int)a->rows(), N1, a->K(), a->rows() > 65536 ? mbig : mall, all, rng);
    }
}

// ---------------------------------------------------------------- 量測
template <class F> static double time_graph(cudaStream_t s, int reps, F fn) {
    for (int i = 0; i < 2; i++) fn(i, s);
    CK(cudaStreamSynchronize(s));
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < reps; i++) fn(i, s);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    float best = 1e30f;
    for (int r = 0; r < 3; r++) {
        CK(cudaEventRecord(a, s));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, ms);
    }
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return best * 1000.0 / reps;
}

static void bench(cudaStream_t s, const std::vector<int> &ms, const uint8_t *lmW, std::mt19937 &rng) {
    const int shapes[][2] = {{8192, 2048}, {2048, 4096}, {248320, 2048}, {256, 8192}};
    const int Mmax = *std::max_element(ms.begin(), ms.end());
    printf("\n== 量測（CUDA Graph 裡連續 launch；GB/s 只算權重；舊 = 每 8 列一組 kq_matvec）\n");
    printf("  %-16s %5s | %9s %7s %7s | %9s %7s | %6s\n", "形狀", "M", "GEMM µs", "TFLOPS", "GB/s", "舊 µs", "GB/s", "加速");
    for (auto &sh : shapes) {
        const int N = sh[0], K = sh[1];
        const size_t bytes = kq_row_bytes(KQ_S8_K, K) * N;
        std::vector<const uint8_t *> pool;
        std::vector<uint8_t *> own;
        if (N == 248320 && lmW) pool.push_back(lmW);
        else {
            const std::vector<uint8_t> w = rnd_weights(KQ_S8_K, N, K, rng);
            for (size_t tot = 0; tot < ((size_t)96 << 20) || own.size() < 2; tot += bytes) own.push_back(upload_w(w));
            for (auto p : own) pool.push_back(p);
        }
        float *dx = upload(gauss((size_t)Mmax * K, rng)), *dy = dalloc<float>((size_t)Mmax * N);
        for (int M : ms) {
            const int reps = std::max(2, std::min(64, (int)(2e9 / ((double)bytes * std::max(1, M / 64)))));
            const size_t need = kq_gemm_ws_bytes(KQ_S8_K, N, K, M);
            void *ws = g_ws.get(need);
            const double tg = time_graph(s, reps, [&](int i, cudaStream_t st) {
                KQ(kq_gemm(st, pool[i % pool.size()], KQ_S8_K, N, K, dx, 0, dy, 0, nullptr, M, ws, need, KQ_PDL));
            });
            const double to = M > 256 && bytes > (200u << 20) ? 0 : time_graph(s, std::max(2, reps / std::max(1, M / 8)), [&](int i, cudaStream_t st) {
                for (int t = 0; t < M; t += KQ_NB_MAX)
                    KQ(kq_matvec(st, pool[i % pool.size()], KQ_S8_K, N, K, dx + (size_t)t * K, dy + (size_t)t * N, std::min((int)KQ_NB_MAX, M - t), KQ_PDL));
            });
            char shp[32];
            snprintf(shp, sizeof shp, "[%d, %d]", N, K);
            if (to > 0)
                printf("  %-16s %5d | %9.1f %7.2f %7.1f | %9.1f %7.1f | %5.2f×\n", shp, M, tg, 2.0 * N * K * M / tg * 1e-6, bytes / tg * 1e-3, to,
                       bytes * ((M + 7) / 8) / to * 1e-3, to / tg);
            else
                printf("  %-16s %5d | %9.1f %7.2f %7.1f | %9s %7s |\n", shp, M, tg, 2.0 * N * K * M / tg * 1e-6, bytes / tg * 1e-3, "-", "-");
        }
        for (auto p : own) cudaFree(p);
        cudaFree(dx);
        cudaFree(dy);
    }
}

int main(int argc, char **argv) {
    const char *strata = nullptr, *gguf = nullptr;
    bool q8_only = false;
    std::vector<int> ms = {16, 32, 64, 128, 192, 512, 2048};
    bool do_bench = true, do_check = true;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--strata") && i + 1 < argc) strata = argv[++i];
        else if (!strcmp(argv[i], "--ms") && i + 1 < argc) {
            ms.clear();
            for (char *p = argv[++i]; *p;) {
                ms.push_back((int)strtol(p, &p, 10));
                if (*p == ',') p++;
            }
        } else if (!strcmp(argv[i], "--gguf") && i + 1 < argc) gguf = argv[++i];
        else if (!strcmp(argv[i], "--q8")) q8_only = true;
        else if (!strcmp(argv[i], "--no-bench")) do_bench = false;
        else if (!strcmp(argv[i], "--bench-only")) do_check = false;
        else { fprintf(stderr, "用法：%s [--strata Ultra檔] [--gguf GGUF目錄] [--q8] [--ms 16,32,…] [--no-bench] [--bench-only]\n", argv[0]); return 2; }
    }
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    std::mt19937 rng(11);
    if (q8_only) { // 只跑 Q8_0 的正確性
        run_q8(s, rng, gguf);
        printf("\n%s\n", g_fail ? "失敗" : "全部通過");
        return g_fail ? 1 : 0;
    }
    printf("== 正確性（對照每 8 列一組的 matvec；activation %d 片）\n", (int)KQ_QX_NS);
    if (do_check) {
    check_api(s, rng);
    check_qx_multi(s, 512, 512, 2048, rng);   // shared expert 的 gate、up
    check_qx_multi(s, 8192, 2048, 2048, rng); // PLE 的 key、value
    check_shape(s, 2048, 2048, {16}, rng);
    check_shape(s, 8192, 2048, {9, 16, 33, 64, 100, 192, 512}, rng);
    check_shape(s, 2048, 4096, {16, 64, 192}, rng);
    check_shape(s, 8192, 256, {24, 130}, rng); // 每列 262 B：列只有 2 B 對齊
    check_shape(s, 1000, 512, {17, 200}, rng); // N 不是 tile 的倍數、每列 524 B
    check_shape(s, 256, 8192, {64}, rng);
    }
    // lm_head
    uint8_t *lmW = nullptr;
    const int VN = 248320, VK = 2048;
    if (strata) {
        char err[256];
        sm_strata *sf = sm_strata_open(strata, err, sizeof err);
        if (!sf) { fprintf(stderr, "%s\n", err); return 2; }
        const sm_strata_tensor *t = sm_strata_find(sf, "lm_head.weight");
        if (!t || t->fmt != 8 || t->shape[0] != VN || t->shape[1] != VK) { fprintf(stderr, "找不到 S8_K 的 lm_head.weight [%d, %d]\n", VN, VK); return 2; }
        std::vector<uint8_t> w(t->bytes);
        if (!sm_strata_pread(sf, sf->sec[1].off + t->off, w.data(), w.size())) { fprintf(stderr, "讀 lm_head 失敗\n"); return 2; }
        lmW = upload_w(w);
        sm_strata_close(sf);
    } else {
        lmW = upload_w(rnd_weights(KQ_S8_K, VN, VK, rng));
    }
    if (do_check) check_kl(s, lmW, VN, VK, strata ? "（真實權重）" : "（隨機權重）", rng);
    if (do_check) run_q8(s, rng, gguf);
    if (do_bench) bench(s, ms, strata ? lmW : nullptr, rng);
    cudaFree(lmW);
    printf("\n%s\n", g_fail ? "失敗" : "全部通過");
    return g_fail ? 1 : 0;
}
