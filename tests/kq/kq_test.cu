// kq 正確性測試
//   build/kq_test                    不用模型：隨機區塊 dequant（逐位元對 CPU）、隨機權重 matvec / MoE（對 FP64）
//   build/kq_test --model DIR        另外跑真實 tensor：dequant 逐位元、matvec 與 MoE 對 FP64
//   build/kq_test --strata 檔 層,…        另外跑 .strata 檔選定層的 expert slab：dequant 逐位元、kq_sxmoe 對 FP64（可重複）
//   build/kq_test --gguf-moe DIR 層       另外跑 GGUF Q8_0 檔該層前 40 個 expert：kq_sxmoe_q8 對 CPU 整數參考逐位元
//   build/kq_test --dump DIR 名稱 列數 輸出檔   CPU 參考解碼前幾列寫成 float32（tests/kq/gguf_check.py 用）
// 每項印一行；任何一項失敗時結束碼 1
#include "kq_common.h"
#include <omp.h>
#include <set>

static int g_fail = 0;
#define CHECK(cond, ...)                                                                                                               \
    do {                                                                                                                               \
        if (!(cond)) {                                                                                                                 \
            g_fail++;                                                                                                                  \
            printf("  FAIL ");                                                                                                         \
            printf(__VA_ARGS__);                                                                                                       \
            printf("\n");                                                                                                              \
        }                                                                                                                              \
    } while (0)

// CPU 解碼 rows 列
static std::vector<float> cpu_dq(int type, const uint8_t *w, long rows, int K) {
    std::vector<float> f((size_t)rows * K);
    const size_t rb = kq_row_bytes(type, K);
#pragma omp parallel for
    for (long r = 0; r < rows; r++)
        if (!kq_cpu_dq_row(type, w + r * rb, f.data() + (size_t)r * K, K)) { fprintf(stderr, "cpu dq %d failed\n", type); exit(2); }
    return f;
}

// GPU dequant 與 CPU 逐位元比對；回傳不同的個數
static long dq_compare(int type, const std::vector<uint8_t> &w, long rows, int K, const char *what) {
    const std::vector<float> ref = cpu_dq(type, w.data(), rows, K);
    uint8_t *dw = dup(w);
    float *dout = dalloc<float>((size_t)rows * K);
    KQ(kq_dequant(nullptr, dw, type, (int)rows, K, dout));
    CK(cudaDeviceSynchronize());
    const std::vector<float> got = down(dout, (size_t)rows * K);
    long bad = 0, first = -1;
    for (size_t i = 0; i < got.size(); i++)
        if (memcmp(&got[i], &ref[i], 4)) {
            if (first < 0) first = (long)i;
            bad++;
        }
    // get_rows：倒序取 3 列
    long bad_gr = 0;
    {
        std::vector<int32_t> ids = {(int32_t)(rows - 1), -1, 0};
        int32_t *dids = dup(ids);
        float *dg = dalloc<float>(3 * (size_t)K);
        KQ(kq_get_rows(nullptr, dw, type, K, dids, 3, dg, K));
        CK(cudaDeviceSynchronize());
        std::vector<float> g = down(dg, 3 * (size_t)K);
        for (int k = 0; k < K; k++) {
            bad_gr += memcmp(&g[k], &ref[(size_t)(rows - 1) * K + k], 4) != 0;
            bad_gr += g[K + k] != 0.f;
            bad_gr += memcmp(&g[2 * K + k], &ref[k], 4) != 0;
        }
        cudaFree(dids);
        cudaFree(dg);
    }
    printf("  dq %-8s %-34s %8ld 值：不同 %ld%s；get_rows 不同 %ld\n", kq_type_name(type), what, (long)got.size(), bad,
           bad ? "" : "（逐位元相同）", bad_gr);
    if (bad) printf("     第一個不同：#%ld GPU %.9g CPU %.9g\n", first, got[first], ref[first]);
    CHECK(bad == 0 && bad_gr == 0, "dq %s %s", kq_type_name(type), what);
    cudaFree(dw);
    cudaFree(dout);
    return bad;
}

// FP64 參考：ref[n][r] = Σ W[r][k]·x[n][k]
static std::vector<double> ref_mv(const std::vector<float> &W, long N, int K, const std::vector<float> &x, int NB) {
    std::vector<double> y((size_t)NB * N);
#pragma omp parallel for
    for (long r = 0; r < N; r++) {
        const float *w = W.data() + (size_t)r * K;
        for (int n = 0; n < NB; n++) {
            const float *xv = x.data() + (size_t)n * K;
            double s = 0;
            for (int k = 0; k < K; k++) s += (double)w[k] * xv[k];
            y[(size_t)n * N + r] = s;
        }
    }
    return y;
}

struct ErrStat {
    double rel_max = 0, ref_max = 0, err_max = 0;
};
static ErrStat err_of(const float *got, const double *ref, size_t n) {
    ErrStat e;
    for (size_t i = 0; i < n; i++) {
        e.ref_max = std::max(e.ref_max, std::fabs(ref[i]));
        e.err_max = std::max(e.err_max, std::fabs((double)got[i] - ref[i]));
    }
    e.rel_max = e.ref_max > 0 ? e.err_max / e.ref_max : e.err_max;
    return e;
}

static std::vector<float> rnd_vec(size_t n, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> v(n);
    for (auto &f : v) f = nd(rng);
    return v;
}

// matvec：NB = 1…8 對 FP64；NB 個一起算 vs 單獨算逐位元相同；KQ_ACC 與 scale
static double mv_check(int type, const std::vector<uint8_t> &w, long N, int K, const char *what, std::mt19937 &rng,
                       const std::vector<int> &nbs) {
    const std::vector<float> Wf = cpu_dq(type, w.data(), N, K);
    uint8_t *dw = dup(w);
    const int NBM = KQ_NB_MAX;
    const std::vector<float> x = rnd_vec((size_t)NBM * K, rng);
    float *dx = dup(x);
    float *dy = dalloc<float>((size_t)NBM * N), *dy1 = dalloc<float>((size_t)NBM * N);
    const std::vector<double> ref = ref_mv(Wf, N, K, x, NBM);
    // 單獨算的結果
    for (int n = 0; n < NBM; n++) KQ(kq_matvec(nullptr, dw, type, (int)N, K, dx + (size_t)n * K, dy1 + (size_t)n * N, 1, 0));
    CK(cudaDeviceSynchronize());
    const std::vector<float> alone = down(dy1, (size_t)NBM * N);
    double worst = 0;
    kq_mv_info inf;
    std::string line;
    for (int NB : nbs) {
        CK(cudaMemset(dy, 0xff, (size_t)NBM * N * 4));
        KQ(kq_matvec(nullptr, dw, type, (int)N, K, dx, dy, NB, 0));
        CK(cudaDeviceSynchronize());
        const std::vector<float> got = down(dy, (size_t)NB * N);
        const ErrStat e = err_of(got.data(), ref.data(), (size_t)NB * N);
        const bool same = !memcmp(got.data(), alone.data(), (size_t)NB * N * 4);
        worst = std::max(worst, e.rel_max);
        char b[96];
        snprintf(b, sizeof b, " NB%d %.1e%s", NB, e.rel_max, same ? "" : "（≠單獨）");
        line += b;
        CHECK(e.rel_max < 2e-5, "mv %s %s NB %d：最大相對誤差 %.2e", kq_type_name(type), what, NB, e.rel_max);
        CHECK(same, "mv %s %s NB %d：與單獨算的結果不同", kq_type_name(type), what, NB);
    }
    // KQ_ACC + scale：y = y0 + s·Wx（NB = 3）
    {
        const int NB = 3;
        std::vector<float> y0 = rnd_vec((size_t)NB * N, rng), sc = {0.5f, -2.f, 0.25f};
        float *dsc = dup(sc);
        CK(cudaMemcpy(dy, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice));
        KQ(kq_matvec_ex(nullptr, dw, type, (int)N, K, dx, K, dy, (int)N, dsc, NB, KQ_ACC));
        CK(cudaDeviceSynchronize());
        const std::vector<float> got = down(dy, (size_t)NB * N);
        long bad = 0;
        for (int n = 0; n < NB; n++)
            for (long r = 0; r < N; r++) {
                const float v = alone[(size_t)n * N + r] * sc[n], want = y0[(size_t)n * N + r] + v;
                bad += memcmp(&got[(size_t)n * N + r], &want, 4) != 0;
            }
        CHECK(bad == 0, "mv %s %s：KQ_ACC + scale 有 %ld 個不符", kq_type_name(type), what, bad);
        line += bad ? " ACC×" : " ACC✓";
        cudaFree(dsc);
    }
    kq_matvec_info(type, (int)N, K, 1, &inf);
    printf("  mv %-8s %-34s %6ld×%-5d lpr %2d wk %d：max|err|/max|ref|%s\n", kq_type_name(type), what, N, K, inf.lpr, inf.wk,
           line.c_str());
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dy);
    cudaFree(dy1);
    return worst;
}

// ---------------------------------------------------------------- MoE
struct MoeHost {
    int tgu, td, E, D, I, topk;
    std::vector<uint8_t> g, u, d; // 全部 expert 的原始位元組（隨機測試）或只放到 GPU（真實測試時 g/u/d 是空的）
};

// 只解碼需要的 expert 列：W[e] 的 rows 列
static std::vector<float> expert_rows(const std::vector<uint8_t> *host, const Gguf *gg, const GT *gt, int type, int e, int rows, int K) {
    const size_t rb = kq_row_bytes(type, K);
    if (host) return cpu_dq(type, host->data() + (size_t)e * rows * rb, rows, K);
    std::vector<uint8_t> raw = gg->read_rows(*gt, (long)e * rows, rows);
    return cpu_dq(type, raw.data(), rows, K);
}

static void moe_check(const char *what, int tgu, int td, int E, int D, int I, int topk, const void *dWg, const void *dWu, const void *dWd,
                      const std::vector<uint8_t> *hg, const std::vector<uint8_t> *hu, const std::vector<uint8_t> *hd, const Gguf *gg,
                      const GT *tg, const GT *tu, const GT *td_, std::mt19937 &rng) {
    const int NB = KQ_NB_MAX;
    // 路由：每個 token 10 個不同的 expert，從 E 裡挑；後面的 token 有一半跟 token 0 重複（測去重）；token 5 的第 3 格無效
    std::vector<int32_t> ids((size_t)NB * topk);
    for (int n = 0; n < NB; n++) {
        std::vector<int> pool(E);
        for (int i = 0; i < E; i++) pool[i] = i;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int k = 0; k < topk; k++) ids[n * topk + k] = pool[k];
        if (n > 0)
            for (int k = 0; k < topk / 2; k++) {
                const int v = ids[k];
                bool dupl = false;
                for (int j = 0; j < topk; j++) dupl |= ids[n * topk + j] == v;
                if (!dupl) ids[n * topk + 2 * k] = v;
            }
    }
    ids[5 * topk + 3] = -1;
    std::vector<float> wts((size_t)NB * topk);
    for (auto &w : wts) w = std::uniform_real_distribution<float>(0.01f, 0.3f)(rng);
    const std::vector<float> x = rnd_vec((size_t)NB * D, rng);
    // FP64 參考
    std::map<int, std::vector<float>> Gf, Uf, Df;
    for (int32_t e : ids) {
        if (e < 0 || Gf.count(e)) continue;
        Gf[e] = expert_rows(hg, gg, tg, tgu, e, I, D);
        Uf[e] = expert_rows(hu, gg, tu, tgu, e, I, D);
        Df[e] = expert_rows(hd, gg, td_, td, e, D, I);
    }
    std::vector<double> Href((size_t)NB * topk * I, 0.0), Oref((size_t)NB * D, 0.0);
    std::vector<float> Hf((size_t)NB * topk * I, 0.f); // 參考的 down 用 GPU 的 H（只比 down 本身）
    for (int n = 0; n < NB; n++)
        for (int k = 0; k < topk; k++) {
            const int e = ids[n * topk + k];
            if (e < 0) continue;
            const float *xv = x.data() + (size_t)n * D;
#pragma omp parallel for
            for (int j = 0; j < I; j++) {
                double gs = 0, us = 0;
                for (int c = 0; c < D; c++) {
                    gs += (double)Gf[e][(size_t)j * D + c] * xv[c];
                    us += (double)Uf[e][(size_t)j * D + c] * xv[c];
                }
                Href[((size_t)n * topk + k) * I + j] = gs / (1.0 + std::exp(-gs)) * us;
            }
        }
    kq_moe m = {dWg, dWu, dWd, tgu, td, E, D, I, topk};
    int32_t *dids = dup(ids);
    float *dw = dup(wts), *dx = dup(x);
    float *dH = dalloc<float>((size_t)NB * topk * I), *dO = dalloc<float>((size_t)NB * D);
    float *dH1 = dalloc<float>((size_t)NB * topk * I), *dO1 = dalloc<float>((size_t)NB * D);
    float *dws = dalloc<float>((size_t)NB * topk * D);
    CK(cudaMemset(dH, 0, (size_t)NB * topk * I * 4));
    CK(cudaMemset(dH1, 0, (size_t)NB * topk * I * 4));
    KQ(kq_moe_gate_up(nullptr, &m, dx, D, dids, dH, NB, 0));
    KQ(kq_moe_down(nullptr, &m, dH, dids, dw, dws, dO, D, NB, 0));
    // 單獨算（NB = 1，每個 token 自己）
    for (int n = 0; n < NB; n++) {
        KQ(kq_moe_gate_up(nullptr, &m, dx + (size_t)n * D, D, dids + n * topk, dH1 + (size_t)n * topk * I, 1, 0));
        KQ(kq_moe_down(nullptr, &m, dH1 + (size_t)n * topk * I, dids + n * topk, dw + n * topk, dws, dO1 + (size_t)n * D, D, 1, 0));
    }
    CK(cudaDeviceSynchronize());
    const std::vector<float> H = down(dH, (size_t)NB * topk * I), H1 = down(dH1, (size_t)NB * topk * I);
    const std::vector<float> O = down(dO, (size_t)NB * D), O1 = down(dO1, (size_t)NB * D);
    // down 的參考用 GPU 的 H
    for (int n = 0; n < NB; n++)
        for (int k = 0; k < topk; k++) {
            const int e = ids[n * topk + k];
            if (e < 0) continue;
            const float *h = H.data() + ((size_t)n * topk + k) * I;
#pragma omp parallel for
            for (int r = 0; r < D; r++) {
                double s = 0;
                for (int c = 0; c < I; c++) s += (double)Df[e][(size_t)r * I + c] * h[c];
                Oref[(size_t)n * D + r] += (double)wts[n * topk + k] * s;
            }
        }
    // 無效格的 H 不比
    std::vector<float> Hc = H;
    for (int n = 0; n < NB; n++)
        for (int k = 0; k < topk; k++)
            if (ids[n * topk + k] < 0)
                for (int j = 0; j < I; j++) Hc[((size_t)n * topk + k) * I + j] = 0.f;
    const ErrStat eh = err_of(Hc.data(), Href.data(), Hc.size()), eo = err_of(O.data(), Oref.data(), O.size());
    const bool sh = !memcmp(H.data(), H1.data(), H.size() * 4), so = !memcmp(O.data(), O1.data(), O.size() * 4);
    std::map<int, int> uniq;
    for (int32_t e : ids)
        if (e >= 0) uniq[e]++;
    printf("  moe %-44s NB %d（%zu 個不同 expert）：gate_up %.1e down %.1e；與單獨算%s\n", what, NB, uniq.size(), eh.rel_max, eo.rel_max,
           sh && so ? "逐位元相同" : "不同");
    CHECK(eh.rel_max < 2e-5 && eo.rel_max < 2e-5, "moe %s 誤差", what);
    CHECK(sh && so, "moe %s 與單獨算不同（H %d O %d）", what, sh, so);
    // KQ_ACC：out 先放 1，再加
    {
        std::vector<float> ones((size_t)NB * D, 1.f);
        CK(cudaMemcpy(dO1, ones.data(), ones.size() * 4, cudaMemcpyHostToDevice));
        KQ(kq_moe_down(nullptr, &m, dH, dids, dw, dws, dO1, D, NB, KQ_ACC));
        CK(cudaDeviceSynchronize());
        const std::vector<float> Oa = down(dO1, (size_t)NB * D);
        long bad = 0;
        for (size_t i = 0; i < Oa.size(); i++) {
            const float want = 1.f + O[i];
            bad += memcmp(&Oa[i], &want, 4) != 0;
        }
        CHECK(bad == 0, "moe %s KQ_ACC 有 %ld 個不符", what, bad);
    }
    cudaFree(dids);
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dH);
    cudaFree(dO);
    cudaFree(dH1);
    cudaFree(dO1);
    cudaFree(dws);
}

// ---------------------------------------------------------------- Strata 的 routed expert（目錄定址）
// buf：host 上的 slab 緩衝區（dir 的 body_offset 相對它）；ids [NB][topk] 只指到 buf 裡有的 expert。
// 對 FP64（同一份 CPU 解碼的權重；down 的參考先對 A 做 FWHT-128）、NB 個一起算 vs 每列單獨算（NB 1）逐位元、KQ_ACC
static void sxmoe_check(const char *what, const std::vector<kq_sx_ent> &dir, const std::vector<uint8_t> &buf, int sxd, int D, int I,
                        int topk, const std::vector<int32_t> &ids, int NB, std::mt19937 &rng) {
    const int E = (int)dir.size();
    std::vector<float> wts((size_t)NB * topk);
    for (auto &w : wts) w = std::uniform_real_distribution<float>(0.01f, 0.3f)(rng);
    const std::vector<float> x = rnd_vec((size_t)NB * D, rng);
    // FP64 參考的 gate_up
    std::map<int, std::vector<float>> GU, DN;
    std::map<int, int> pairs;
    for (int32_t e : ids) {
        if (e < 0 || GU.count(e)) continue;
        const kq_sx_ent &d = dir[e];
        const uint8_t *slab = buf.data() + d.body_offset;
        GU[e] = cpu_dq(KQ_STRATA + d.gu_code, slab + (sxd ? 2 * I : 0), 2L * I, D);
        DN[e] = cpu_dq(KQ_STRATA + d.dn_code, slab + d.dn_offset, D, I);
        pairs[d.gu_code * 10 + d.dn_code]++;
    }
    std::vector<double> Aref((size_t)NB * topk * I, 0.0), Oref((size_t)NB * D, 0.0);
    for (int n = 0; n < NB; n++)
        for (int k = 0; k < topk; k++) {
            const int e = ids[n * topk + k];
            if (e < 0) continue;
            const float *xv = x.data() + (size_t)n * D;
            const uint8_t *slab = buf.data() + dir[e].body_offset;
#pragma omp parallel for
            for (int j = 0; j < I; j++) {
                double gs = 0, us = 0;
                for (int c = 0; c < D; c++) {
                    gs += (double)GU[e][(size_t)j * D + c] * xv[c];
                    us += (double)GU[e][(size_t)(I + j) * D + c] * xv[c];
                }
                double sx = 1.0;
                if (sxd) {
                    _Float16 h;
                    memcpy(&h, slab + 2 * j, 2);
                    sx = (double)(float)h;
                }
                Aref[((size_t)n * topk + k) * I + j] = gs / (1.0 + std::exp(-gs)) * us / sx;
            }
        }
    uint8_t *dbuf = dup(buf);
    kq_sx_ent *ddir = dup(dir);
    const kq_sxmoe m = {dbuf, ddir, E, D, I, topk, sxd};
    int32_t *dids = dup(ids);
    float *dw = dup(wts), *dx = dup(x);
    // x 的量化（kq_qact）：一起算與每列單獨算讀同一份
    uint8_t *dq = dalloc<uint8_t>(kq_qx_bytes(D, NB));
    KQ(kq_qact(nullptr, dx, D, D, NB, dq, NB, 0));
    const kq_qx qx = kq_qx_view(dq, D, NB);
    auto qrow = [&](int n) {
        kq_qx v = qx;
        for (int i = 0; i < 3; i++)
            if (v.q[i]) v.q[i] += (size_t)n * D;
        v.xs += (size_t)n * (D / 64);
        return v;
    };
    const size_t nA = (size_t)NB * topk * I;
    float *dA = dalloc<float>(nA), *dO = dalloc<float>((size_t)NB * D), *dA1 = dalloc<float>(nA), *dO1 = dalloc<float>((size_t)NB * D);
    float *dws = dalloc<float>((size_t)NB * topk * D);
    CK(cudaMemset(dA, 0, nA * 4));
    CK(cudaMemset(dA1, 0, nA * 4));
    KQ(kq_sxmoe_gate_up(nullptr, &m, &qx, dids, dA, NB, 0));
    KQ(kq_sxmoe_fwht_down(nullptr, &m, dA, dids, dw, dws, dO, D, NB, 0));
    for (int n = 0; n < NB; n++) {
        const kq_qx q1 = qrow(n);
        KQ(kq_sxmoe_gate_up(nullptr, &m, &q1, dids + n * topk, dA1 + (size_t)n * topk * I, 1, 0));
        KQ(kq_sxmoe_fwht_down(nullptr, &m, dA1 + (size_t)n * topk * I, dids + n * topk, dw + n * topk, dws, dO1 + (size_t)n * D, D, 1, 0));
    }
    CK(cudaDeviceSynchronize());
    const std::vector<float> A = down(dA, nA), A1 = down(dA1, nA), O = down(dO, (size_t)NB * D), O1 = down(dO1, (size_t)NB * D);
    for (int n = 0; n < NB; n++)
        for (int k = 0; k < topk; k++) {
            const int e = ids[n * topk + k];
            if (e < 0) continue;
            // FWHT-128（正規化 1/√128）
            std::vector<double> a(A.begin() + ((size_t)n * topk + k) * I, A.begin() + ((size_t)n * topk + k + 1) * I);
            for (int b0 = 0; b0 < I; b0 += 128)
                for (int h = 1; h < 128; h <<= 1)
                    for (int i = 0; i < 128; i++)
                        if (!(i & h)) {
                            const double u = a[b0 + i], v = a[b0 + i + h];
                            a[b0 + i] = u + v, a[b0 + i + h] = u - v;
                        }
            for (double &v : a) v /= std::sqrt(128.0);
#pragma omp parallel for
            for (int r = 0; r < D; r++) {
                double sum = 0;
                for (int c = 0; c < I; c++) sum += (double)DN[e][(size_t)r * I + c] * a[c];
                Oref[(size_t)n * D + r] += (double)wts[n * topk + k] * sum;
            }
        }
    std::vector<float> Ac = A;
    for (int n = 0; n < NB; n++)
        for (int k = 0; k < topk; k++)
            if (ids[n * topk + k] < 0)
                for (int j = 0; j < I; j++) Ac[((size_t)n * topk + k) * I + j] = 0.f;
    const ErrStat ea = err_of(Ac.data(), Aref.data(), Ac.size()), eo = err_of(O.data(), Oref.data(), O.size());
    const bool sa = !memcmp(A.data(), A1.data(), nA * 4), so = !memcmp(O.data(), O1.data(), O.size() * 4);
    std::string pl;
    for (auto &p : pairs) {
        char b[32];
        snprintf(b, sizeof b, " (%d,%d)×%d", p.first / 10, p.first % 10, p.second);
        pl += b;
    }
    printf("  sxmoe %-30s NB %d、%zu 個不同 expert%s：gate_up %.1e down %.1e；與單獨算%s\n", what, NB, GU.size(), pl.c_str(),
           ea.rel_max, eo.rel_max, sa && so ? "逐位元相同" : "不同");
    // activation 三片（約 22 位元）時誤差 < 1e-6；兩片（-DKQ_QX_NS_=2，約 15 位元）時大約 3e-5
    const double tol = KQ_QX_NS == 3 ? 2e-5 : 1e-4;
    CHECK(ea.rel_max < tol && eo.rel_max < tol, "sxmoe %s NB %d 誤差", what, NB);
    CHECK(sa && so, "sxmoe %s NB %d 與單獨算不同（A %d O %d）", what, NB, sa, so);
    {
        std::vector<float> ones((size_t)NB * D, 1.f);
        CK(cudaMemcpy(dO1, ones.data(), ones.size() * 4, cudaMemcpyHostToDevice));
        KQ(kq_sxmoe_fwht_down(nullptr, &m, dA, dids, dw, dws, dO1, D, NB, KQ_ACC));
        CK(cudaDeviceSynchronize());
        const std::vector<float> Oa = down(dO1, (size_t)NB * D);
        long bad = 0;
        for (size_t i = 0; i < Oa.size(); i++) {
            const float want = 1.f + O[i];
            bad += memcmp(&Oa[i], &want, 4) != 0;
        }
        CHECK(bad == 0, "sxmoe %s KQ_ACC 有 %ld 個不符", what, bad);
    }
    cudaFree(dbuf);
    cudaFree(ddir);
    cudaFree(dids);
    cudaFree(dw);
    cudaFree(dx);
    cudaFree(dq);
    cudaFree(dA);
    cudaFree(dO);
    cudaFree(dA1);
    cudaFree(dO1);
    cudaFree(dws);
}

// 路由：每個 token topk 個不同的 expert（從 pool 挑）；後面的 token 有一半跟 token 0 重複；token 1 的第 2 格無效
static std::vector<int32_t> sx_route(const std::vector<int> &pool0, int NB, int topk, std::mt19937 &rng) {
    std::vector<int32_t> ids((size_t)NB * topk);
    for (int n = 0; n < NB; n++) {
        std::vector<int> pool = pool0;
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int k = 0; k < topk; k++) ids[n * topk + k] = pool[k];
        if (n > 0)
            for (int k = 0; k < topk / 2; k++) {
                const int v = ids[k];
                bool dupl = false;
                for (int j = 0; j < topk; j++) dupl |= ids[n * topk + j] == v;
                if (!dupl) ids[n * topk + 2 * k] = v;
            }
    }
    if (NB > 1) ids[1 * topk + 2] = -1;
    return ids;
}

// 隨機 slab：E 個 expert，code pair 輪流，16 KiB 對齊、實體順序打亂
static void sxmoe_random(const char *what, const std::vector<std::pair<int, int>> &pairs, int sxd, std::mt19937 &rng) {
    const int E = 24, D = 2048, I = 512, topk = 8;
    std::vector<kq_sx_ent> dir(E);
    std::vector<int> order(E);
    for (int e = 0; e < E; e++) order[e] = e;
    std::shuffle(order.begin(), order.end(), rng);
    uint64_t off = 0;
    std::vector<uint8_t> buf;
    for (int e : order) {
        kq_sx_ent &d = dir[e];
        d = {};
        d.expert_id = (uint16_t)e;
        d.gu_code = (uint8_t)pairs[e % pairs.size()].first;
        d.dn_code = (uint8_t)pairs[e % pairs.size()].second;
        const size_t gub = kq_row_bytes(KQ_STRATA + d.gu_code, D) * 2 * I, dnb = kq_row_bytes(KQ_STRATA + d.dn_code, I) * D;
        d.dn_offset = (uint32_t)((sxd ? 2 * I : 0) + gub);
        d.body_bytes = (uint32_t)((d.dn_offset + dnb + 16383) / 16384 * 16384);
        d.body_offset = off;
        buf.resize(off + d.body_bytes);
        uint8_t *slab = buf.data() + off;
        if (sxd)
            for (int j = 0; j < I; j++) {
                const uint16_t h = rnd_half(rng, 13, 16);
                memcpy(slab + 2 * j, &h, 2);
            }
        std::vector<uint8_t> g = rnd_weights(KQ_STRATA + d.gu_code, 2L * I, D, rng), dn = rnd_weights(KQ_STRATA + d.dn_code, D, I, rng);
        memcpy(slab + (sxd ? 2 * I : 0), g.data(), g.size());
        memcpy(slab + d.dn_offset, dn.data(), dn.size());
        off += d.body_bytes;
    }
    std::vector<int> pool(E);
    for (int e = 0; e < E; e++) pool[e] = e;
    for (int NB : {1, 3, 8, 16, 72, SM_BMAX}) sxmoe_check(what, dir, buf, sxd, D, I, topk, sx_route(pool, NB, topk, rng), NB, rng);
}

// ---------------------------------------------------------------- GGUF Q8_0 的 routed expert（kq_sxmoe_q8_*）：對 CPU 整數參考逐位元
// slab = gate_e | up_e | down_e（GGUF 原位元組，INTERFACES.md）。參考：g、u、down 的每列內積用 kq_cpu_q8_0_dot（整數精確、同樣的 fmaf 順序），
// silu 在 GPU 上用跟 kernel 一樣的式子算（expf 是 device 的實作，CPU 的 expf 不保證逐位元相同），down 的 activation 用 kq_cpu_qx_row
// 量化 GPU 算出的 A。另外：NB 個一起算 vs 每列單獨（NB 1）逐位元、KQ_ACC、無效 id 與非 Q8 code 的 expert 不寫
__global__ void k_ref_silu(const float *g, const float *u, float *A, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float acc = g[i], up = u[i];
        A[i] = acc / (1.0f + expf(-acc)) * up;
    }
}
static const int SQ_D = 2048, SQ_I = 512, SQ_TOPK = 8;
static const size_t SQ_GU = (size_t)SQ_I * SQ_D / 32 * 34, SQ_DN = (size_t)SQ_D * SQ_I / 32 * 34; // 1,114,112 B 各一段
struct Q8Moe {
    std::vector<kq_sx_ent> dir;
    std::vector<uint8_t> buf; // body_offset 相對它
};
// expert e 的 slab：gate、up、down 各一段（GGUF 位元組）
static void q8moe_add(Q8Moe &M, int e, const uint8_t *g, const uint8_t *u, const uint8_t *d, size_t align_pad) {
    kq_sx_ent &x = M.dir[e];
    x = {};
    x.expert_id = (uint16_t)e;
    x.gu_code = x.dn_code = KQ_SX_Q8_0;
    x.dn_offset = (uint32_t)(2 * SQ_GU);
    x.body_bytes = (uint32_t)(2 * SQ_GU + SQ_DN);
    const size_t off = (M.buf.size() + align_pad + 15) / 16 * 16; // 16 B 對齊（故意不 128 B 對齊）
    M.buf.resize(off + x.body_bytes);
    x.body_offset = off;
    memcpy(&M.buf[off], g, SQ_GU);
    memcpy(&M.buf[off + SQ_GU], u, SQ_GU);
    memcpy(&M.buf[off + 2 * SQ_GU], d, SQ_DN);
}
static void sxq_check(const char *what, const Q8Moe &M, const std::vector<int32_t> &ids, int NB, std::mt19937 &rng) {
    const int E = (int)M.dir.size(), D = SQ_D, I = SQ_I, topk = SQ_TOPK, ns = KQ_QX_NS;
    std::vector<float> wts((size_t)NB * topk);
    for (auto &w : wts) w = std::uniform_real_distribution<float>(0.01f, 0.3f)(rng);
    const std::vector<float> x = rnd_vec((size_t)NB * D, rng);
    uint8_t *dbuf = dup(M.buf);
    kq_sx_ent *ddir = dup(M.dir);
    const kq_sxmoe m = {dbuf, ddir, E, D, I, topk, 0};
    int32_t *dids = dup(ids);
    float *dw = dup(wts), *dx = dup(x);
    uint8_t *dq = dalloc<uint8_t>(kq_qx_bytes(D, NB));
    KQ(kq_qact(nullptr, dx, D, D, NB, dq, NB, 0));
    const kq_qx qx = kq_qx_view(dq, D, NB);
    auto qrow = [&](int n) {
        kq_qx v = qx;
        for (int i = 0; i < 3; i++)
            if (v.q[i]) v.q[i] += (size_t)n * D;
        v.xs += (size_t)n * (D / 64);
        return v;
    };
    const size_t nA = (size_t)NB * topk * I;
    float *dA = dalloc<float>(nA), *dO = dalloc<float>((size_t)NB * D), *dA1 = dalloc<float>(nA), *dO1 = dalloc<float>((size_t)NB * D);
    float *dws = dalloc<float>((size_t)NB * topk * D);
    CK(cudaMemset(dA, 0xff, nA * 4)); // 不寫的格子保持 NaN 樣式
    CK(cudaMemset(dA1, 0xff, nA * 4));
    KQ(kq_sxmoe_q8_gate_up(nullptr, &m, &qx, dids, dA, NB, 0));
    KQ(kq_sxmoe_q8_down(nullptr, &m, dA, dids, dw, dws, dO, D, NB, 0));
    for (int n = 0; n < NB; n++) {
        const kq_qx q1 = qrow(n);
        KQ(kq_sxmoe_q8_gate_up(nullptr, &m, &q1, dids + n * topk, dA1 + (size_t)n * topk * I, 1, 0));
        KQ(kq_sxmoe_q8_down(nullptr, &m, dA1 + (size_t)n * topk * I, dids + n * topk, dw + n * topk, dws, dO1 + (size_t)n * D, D, 1, 0));
    }
    CK(cudaDeviceSynchronize());
    const std::vector<float> A = down(dA, nA), A1 = down(dA1, nA), O = down(dO, (size_t)NB * D), O1 = down(dO1, (size_t)NB * D);
    // CPU：x 的量化取 GPU 的（kq_qact 另有逐位元測試），g、u 的內積
    std::vector<int8_t> hq[3];
    for (int s = 0; s < ns; s++) hq[s] = down(qx.q[s], (size_t)NB * D);
    const std::vector<float> hxs = down(qx.xs, (size_t)NB * D / 64);
    auto valid = [&](int e) { return e >= 0 && e < E && M.dir[e].gu_code == KQ_SX_Q8_0 && M.dir[e].dn_code == KQ_SX_Q8_0; };
    std::vector<float> G(nA, 0.f), U(nA, 0.f);
    for (int c = 0; c < NB * topk; c++) {
        const int e = ids[c], n = c / topk;
        if (!valid(e)) continue;
        const uint8_t *slab = M.buf.data() + M.dir[e].body_offset;
#pragma omp parallel for
        for (int j = 0; j < I; j++) {
            const size_t o = (size_t)n * D;
            G[(size_t)c * I + j] = kq_cpu_q8_0_dot(slab + (size_t)j * (D / 32 * 34), D, D / 256, hq[0].data() + o, hq[1].data() + o,
                                                   ns == 3 ? hq[2].data() + o : nullptr, hxs.data() + o / 64);
            U[(size_t)c * I + j] = kq_cpu_q8_0_dot(slab + (size_t)(I + j) * (D / 32 * 34), D, D / 256, hq[0].data() + o, hq[1].data() + o,
                                                   ns == 3 ? hq[2].data() + o : nullptr, hxs.data() + o / 64);
        }
    }
    float *dG = dup(G), *dU = dup(U), *dR = dalloc<float>(nA);
    k_ref_silu<<<(unsigned)((nA + 255) / 256), 256>>>(dG, dU, dR, (int)nA);
    CK(cudaDeviceSynchronize());
    const std::vector<float> Aref = down(dR, nA);
    long bad_a = 0, bad_o = 0, untouched = 0;
    for (int c = 0; c < NB * topk; c++)
        for (int j = 0; j < I; j++) {
            const size_t i = (size_t)c * I + j;
            if (valid(ids[c])) bad_a += memcmp(&A[i], &Aref[i], 4) != 0;
            else untouched += memcmp(&A[i], "\xff\xff\xff\xff", 4) != 0;
        }
    // down 的參考：A（GPU 的，已確認等於參考）每格量化，每列內積，依 k 由小到大 fmaf(w, p, v)
    std::vector<float> Oref((size_t)NB * D, 0.f);
    {
        std::vector<int8_t> aq[3];
        for (int s = 0; s < ns; s++) aq[s].resize((size_t)NB * topk * I);
        std::vector<float> axs((size_t)NB * topk * I / 64);
        for (int c = 0; c < NB * topk; c++)
            if (valid(ids[c]))
                kq_cpu_qx_row(&A[(size_t)c * I], I, ns, &aq[0][(size_t)c * I], &aq[1][(size_t)c * I], ns == 3 ? &aq[2][(size_t)c * I] : nullptr,
                              &axs[(size_t)c * I / 64]);
#pragma omp parallel for
        for (int r = 0; r < NB * D; r++) {
            const int n = r / D, row = r - n * D;
            float v = 0.f;
            for (int k = 0; k < topk; k++) {
                const int c = n * topk + k, e = ids[c];
                if (!valid(e)) continue;
                const uint8_t *dn = M.buf.data() + M.dir[e].body_offset + M.dir[e].dn_offset;
                const float p = kq_cpu_q8_0_dot(dn + (size_t)row * (I / 32 * 34), I, I / 256, &aq[0][(size_t)c * I], &aq[1][(size_t)c * I],
                                                ns == 3 ? &aq[2][(size_t)c * I] : nullptr, &axs[(size_t)c * I / 64]);
                v = fmaf(wts[c], p, v);
            }
            Oref[r] = v;
        }
    }
    for (size_t i = 0; i < O.size(); i++) bad_o += memcmp(&O[i], &Oref[i], 4) != 0;
    const bool sa = !memcmp(A.data(), A1.data(), nA * 4), so = !memcmp(O.data(), O1.data(), O.size() * 4);
    long nf = 0;
    for (float v : O) nf += !std::isfinite(v);
    std::set<int> used;
    for (int e : ids)
        if (valid(e)) used.insert(e);
    printf("  sxmoe_q8 %-26s NB %2d、%zu 個 expert：A %s、out %s（對 CPU 整數參考）；與單獨算%s；未寫格 %s；非有限 %ld\n", what, NB, used.size(),
           bad_a ? "不同" : "逐位元", bad_o ? "不同" : "逐位元", sa && so ? "逐位元相同" : "不同", untouched ? "被改" : "OK", nf);
    CHECK(bad_a == 0 && bad_o == 0, "sxmoe_q8 %s NB %d 對參考：A %ld、out %ld 個不同", what, NB, bad_a, bad_o);
    CHECK(sa && so, "sxmoe_q8 %s NB %d 與單獨算不同（A %d O %d）", what, NB, sa, so);
    CHECK(untouched == 0 && nf == 0, "sxmoe_q8 %s NB %d：未寫格被改 %ld、非有限 %ld", what, NB, untouched, nf);
    {
        std::vector<float> ones((size_t)NB * D, 1.f);
        CK(cudaMemcpy(dO1, ones.data(), ones.size() * 4, cudaMemcpyHostToDevice));
        KQ(kq_sxmoe_q8_down(nullptr, &m, dA, dids, dw, dws, dO1, D, NB, KQ_ACC));
        CK(cudaDeviceSynchronize());
        const std::vector<float> Oa = down(dO1, (size_t)NB * D);
        long bad = 0;
        for (size_t i = 0; i < Oa.size(); i++) {
            const float want = 1.f + O[i];
            bad += memcmp(&Oa[i], &want, 4) != 0;
        }
        CHECK(bad == 0, "sxmoe_q8 %s KQ_ACC 有 %ld 個不符", what, bad);
    }
    for (void *p : {(void *)dbuf, (void *)ddir, (void *)dids, (void *)dw, (void *)dx, (void *)dq, (void *)dA, (void *)dO, (void *)dA1, (void *)dO1,
                    (void *)dws, (void *)dG, (void *)dU, (void *)dR})
        cudaFree(p);
}
static std::vector<uint8_t> rnd_q8w(long rows, int K, std::mt19937 &rng) {
    std::vector<uint8_t> v = rnd_weights(KQ_Q8_0, rows, K, rng);
    for (size_t o = 0; o < v.size(); o += 34) {
        const uint16_t h = rnd_half(rng, 8, 13);
        memcpy(&v[o], &h, 2);
    }
    return v;
}
// 隨機：E = 24 個 Q8_0 expert（slab 16 B 對齊、不 128 B 對齊）+ 一個 code 不是 Q8 的 expert（e = 24，要被跳過）
static void sxq_random(std::mt19937 &rng) {
    const int E = 25;
    Q8Moe M;
    M.dir.resize(E);
    for (int e = 0; e < 24; e++) {
        const std::vector<uint8_t> g = rnd_q8w(SQ_I, SQ_D, rng), u = rnd_q8w(SQ_I, SQ_D, rng), d = rnd_q8w(SQ_D, SQ_I, rng);
        q8moe_add(M, e, g.data(), u.data(), d.data(), 16 * (rng() % 8));
    }
    M.dir[24] = M.dir[0];
    M.dir[24].expert_id = 24, M.dir[24].gu_code = M.dir[24].dn_code = 8;
    std::vector<int> pool(E);
    for (int e = 0; e < E; e++) pool[e] = e;
    for (int NB : {1, 3, 8, 16, 32, 64, 72, SM_BMAX}) sxq_check("隨機（含 1 個非 Q8 code）", M, sx_route(pool, NB, SQ_TOPK, rng), NB, rng);
}
// 真實 GGUF：第 layer 層前 nE 個 expert（ffn_{gate,up,down}_exps 依 offset 唯讀）
static void sxq_gguf(const char *dir, int layer, int nE) {
    Gguf gg;
    if (!gg.open_dir(dir)) { fprintf(stderr, "讀不了 %s\n", dir); exit(2); }
    std::mt19937 rng(99);
    char n[3][96];
    snprintf(n[0], 96, "blk.%d.ffn_gate_exps.weight", layer), snprintf(n[1], 96, "blk.%d.ffn_up_exps.weight", layer);
    snprintf(n[2], 96, "blk.%d.ffn_down_exps.weight", layer);
    const GT *t[3];
    for (int i = 0; i < 3; i++) {
        t[i] = gg.get(n[i]);
        if (!t[i] || t[i]->type != KQ_Q8_0) { fprintf(stderr, "沒有 Q8_0 的 %s\n", n[i]); exit(2); }
    }
    Q8Moe M;
    M.dir.resize(256);
    std::vector<int> pool;
    for (int e = 0; e < nE; e++) {
        const std::vector<uint8_t> g = gg.read_rows(*t[0], (long)e * SQ_I, SQ_I), u = gg.read_rows(*t[1], (long)e * SQ_I, SQ_I),
                                   d = gg.read_rows(*t[2], (long)e * SQ_D, SQ_D);
        q8moe_add(M, e, g.data(), u.data(), d.data(), 0);
        pool.push_back(e);
    }
    printf("== GGUF Q8_0 expert：%s 第 %d 層前 %d 個\n", dir, layer, nE);
    char what[64];
    snprintf(what, sizeof what, "GGUF L%d", layer);
    for (int NB : {1, 8, 32, 72, SM_BMAX}) sxq_check(what, M, sx_route(pool, NB, SQ_TOPK, rng), NB, rng);
}

// ---------------------------------------------------------------- 不用模型
static void run_random() {
    std::mt19937 rng(12345);
    set_e8p();
    printf("== dequant：隨機區塊（f16 欄位為有限值），GPU vs CPU（ggml_dq.c；它沒有的格式用 kq_cpu.c）\n");
    for (int t : kAllTypes) {
        const int K = 2560;
        const long rows = 37;
        dq_compare(t, rnd_weights(t, rows, K, rng), rows, K, "隨機 37×2560");
    }
    printf("== matvec：隨機權重，對 FP64（同一份解碼後的權重）\n");
    for (int t : kAllTypes) {
        const int qb = kq_block_values(t);
        mv_check(t, rnd_weights(t, 1000, 2560, rng), 1000, 2560, "隨機", rng, {1, 2, 3, 4, 5, 8});
        mv_check(t, rnd_weights(t, 77, 10240, rng), 77, 10240, "隨機（N 小、K 大）", rng, {1, 8});
        if (640 % qb == 0) mv_check(t, rnd_weights(t, 300, 640, rng), 300, 640, "隨機 K=640", rng, {1, 7});
        if (320 % qb == 0) mv_check(t, rnd_weights(t, 129, 320, rng), 129, 320, "隨機 K=320", rng, {1, 8});
    }
    printf("== matvec：Strata 型別、Qwen4 形狀（列只有 2 / 4 位元組對齊）\n");
    for (int t : kStrataTypes) {
        mv_check(t, rnd_weights(t, 2048, 512, rng), 2048, 512, "隨機 K=512（shared down）", rng, {1, 2, 3, 4, 8});
        mv_check(t, rnd_weights(t, 8192, 2048, rng), 8192, 2048, "隨機 8192×2048", rng, {1, 8});
        mv_check(t, rnd_weights(t, 1, 2048, rng), 1, 2048, "隨機 N=1", rng, {1, 8});
    }
    printf("== Strata MoE：隨機 slab（E = 24，D = 2048，I = 512，top-8，code pair 混用）\n");
    sxmoe_random("Ultra 型（有 S_xd）", {{8, 8}, {6, 6}, {5, 6}, {4, 5}, {4, 4}}, 1, rng);
    sxmoe_random("MTP 型（沒有 S_xd）", {{7, 3}, {3, 3}, {3, 7}}, 0, rng);
    printf("== GGUF Q8_0 MoE：隨機 slab（E = 25，D = 2048，I = 512，top-8），對 CPU 整數參考逐位元\n");
    sxq_random(rng);
    printf("== MoE：隨機權重（E = 40，D = 2560，I = 640，top-10）\n");
    const int gus[] = {KQ_IQ2_S, KQ_IQ3_XXS, KQ_IQ3_S, KQ_IQ4_XS, KQ_Q4_K}, dns[] = {KQ_IQ4_NL, KQ_Q2_0, KQ_Q8_0};
    const int E = 40, D = 2560, I = 640, topk = 10;
    for (int i = 0; i < 5; i++) {
        const int tgu = gus[i], td = dns[i % 3];
        std::vector<uint8_t> g = rnd_weights(tgu, (long)E * I, D, rng), u = rnd_weights(tgu, (long)E * I, D, rng),
                             d = rnd_weights(td, (long)E * D, I, rng);
        uint8_t *dg = dup(g), *du = dup(u), *dd = dup(d);
        char what[96];
        snprintf(what, sizeof what, "隨機 gate/up %s、down %s", kq_type_name(tgu), kq_type_name(td));
        moe_check(what, tgu, td, E, D, I, topk, dg, du, dd, &g, &u, &d, nullptr, nullptr, nullptr, nullptr, rng);
        cudaFree(dg);
        cudaFree(du);
        cudaFree(dd);
    }
}

// ---------------------------------------------------------------- 真實 tensor
static std::string pattern_of(const std::string &n) { // blk.12.attn_q.weight → blk.N.attn_q.weight
    std::string s = n;
    if (s.rfind("blk.", 0) == 0) {
        size_t e = s.find('.', 4);
        s = "blk.N" + s.substr(e);
    }
    return s;
}

static void run_model(const char *dir) {
    Gguf gg;
    if (!gg.open_dir(dir)) { fprintf(stderr, "讀不了 %s\n", dir); exit(2); }
    std::mt19937 rng(777);
    printf("== dequant：真實 tensor（%s），GPU vs CPU 逐位元\n", dir);
    std::map<int, int> seen;
    for (auto &n : gg.order) {
        const GT &t = gg.t[n];
        if (!kq_type_ok(t.type) || t.K() % 8 || !kq_row_bytes(t.type, t.K())) continue;
        if (n.find("per_layer_token_embd") != std::string::npos && seen[t.type] >= 1) continue;
        if (seen[t.type]++ >= 2) continue;
        long rows = std::min<long>(t.rows(), 512), r0 = 0;
        if (t.dims.size() == 3) r0 = (long)137 * t.dims[1] + 3; // 3D：expert 137
        else if (t.rows() > 4096) r0 = t.rows() - rows;     // 大矩陣取最後幾列
        std::vector<uint8_t> raw = gg.read_rows(t, r0, rows);
        char what[128];
        snprintf(what, sizeof what, "%s[%ld…]", n.c_str(), r0);
        dq_compare(t.type, raw, rows, t.K(), what);
    }
    printf("== matvec：真實 tensor（每種名稱 × 格式取第一個），對 FP64\n");
    std::map<std::string, int> done;
    for (auto &n : gg.order) {
        const GT &t = gg.t[n];
        if (t.dims.size() != 2 || !kq_type_ok(t.type) || t.K() % 8 || t.rows() < 4) continue;
        if (n.find("per_layer_token_embd") != std::string::npos || n == "token_embd.weight") continue;
        const std::string key = pattern_of(n) + "/" + kq_type_name(t.type);
        if (done[key]++) continue;
        std::vector<uint8_t> raw = gg.read_rows(t, 0, t.rows());
        mv_check(t.type, raw, t.rows(), t.K(), n.c_str(), rng, {1, 8});
    }
    printf("== MoE：真實 expert tensor（每種 gate/up × down 組合取第一層），NB 8，對 FP64\n");
    std::map<std::string, int> combo;
    for (int L = 0; L < 64; L++) {
        char b[64];
        snprintf(b, sizeof b, "blk.%d.", L);
        const GT *g = gg.get(std::string(b) + "ffn_gate_exps.weight"), *u = gg.get(std::string(b) + "ffn_up_exps.weight"),
                 *d = gg.get(std::string(b) + "ffn_down_exps.weight");
        if (!g || !u || !d) continue;
        const std::string key = std::string(kq_type_name(g->type)) + "/" + kq_type_name(d->type);
        if (combo[key]++) continue;
        const int E = (int)g->dims[2], I = (int)g->dims[1], D = (int)g->dims[0];
        uint8_t *dg = dalloc<uint8_t>(g->bytes), *du = dalloc<uint8_t>(u->bytes), *dd = dalloc<uint8_t>(d->bytes);
        for (auto pr : {std::make_pair(g, dg), std::make_pair(u, du), std::make_pair(d, dd)}) {
            std::vector<uint8_t> raw = gg.read_rows(*pr.first, 0, pr.first->rows());
            CK(cudaMemcpy(pr.second, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        }
        char what[96];
        snprintf(what, sizeof what, "blk.%d gate/up %s、down %s", L, kq_type_name(g->type), kq_type_name(d->type));
        moe_check(what, g->type, d->type, E, D, I, 10, dg, du, dd, nullptr, nullptr, nullptr, &gg, g, u, d, rng);
        cudaFree(dg);
        cudaFree(du);
        cudaFree(dd);
    }
}

// ---------------------------------------------------------------- 真實的 .strata 檔：選定層的 expert slab
// dequant（gate/up 與 down 的列，GPU vs CPU 逐位元）與 kq_sxmoe（對 FP64、NB 1 / 8 / 72 / SM_BMAX 與每列單獨算逐位元）。只讀選到的 slab
static void run_strata(const char *path, const std::vector<int> &layers) {
    StrataFile sf;
    if (!sf.open(path)) { fprintf(stderr, "讀不了 %s 的 .strata 檔頭\n", path); exit(2); }
    set_e8p();
    std::mt19937 rng(4242);
    const int D = 2048, I = 512, topk = 8;
    printf("== .strata：%s（S3 %llu + %llu、S4 %llu + %llu）\n", path, (unsigned long long)sf.sec_off[3], (unsigned long long)sf.sec_len[3],
           (unsigned long long)sf.sec_off[4], (unsigned long long)sf.sec_len[4]);
    for (int L : layers) {
        std::vector<kq_sx_ent> d0 = sf.dir(L);
        if (d0.empty()) { fprintf(stderr, "讀不了第 %d 層的目錄\n", L); exit(2); }
        const int sxd = d0[0].dn_offset != kq_row_bytes(KQ_STRATA + d0[0].gu_code, D) * 2 * I; // MTP：dn_offset = gu 位元組數
        // 每種 pair 取前 4 個 expert（依 id）
        std::map<int, std::vector<int>> by;
        for (int e = 0; e < 256; e++) {
            CHECK(d0[e].expert_id == e, "第 %d 層目錄第 %d 筆的 expert_id %d", L, e, d0[e].expert_id);
            auto &v = by[d0[e].gu_code * 10 + d0[e].dn_code];
            if (v.size() < 4) v.push_back(e);
        }
        std::vector<int> pool;
        std::vector<kq_sx_ent> dir(256);
        std::vector<uint8_t> buf;
        for (auto &p : by)
            for (int e : p.second) {
                std::vector<uint8_t> sl = sf.slab(d0[e]);
                if (sl.empty()) { fprintf(stderr, "讀不了 slab %d/%d\n", L, e); exit(2); }
                dir[e] = d0[e];
                dir[e].body_offset = buf.size();
                buf.insert(buf.end(), sl.begin(), sl.end());
                pool.push_back(e);
                if (p.second[0] == e) { // 每種 pair 的第一個：dequant 逐位元
                    char what[96];
                    snprintf(what, sizeof what, "L%d e%d gate/up 前 64 列", L, e);
                    const size_t g0 = sxd ? 2 * I : 0, rbg = kq_row_bytes(KQ_STRATA + d0[e].gu_code, D);
                    dq_compare(KQ_STRATA + d0[e].gu_code, std::vector<uint8_t>(sl.begin() + g0, sl.begin() + g0 + 64 * rbg), 64, D, what);
                    snprintf(what, sizeof what, "L%d e%d down 全部 %d 列", L, e, D);
                    const size_t rbd = kq_row_bytes(KQ_STRATA + d0[e].dn_code, I);
                    dq_compare(KQ_STRATA + d0[e].dn_code,
                               std::vector<uint8_t>(sl.begin() + d0[e].dn_offset, sl.begin() + d0[e].dn_offset + D * rbd), D, I, what);
                }
            }
        // 沒讀的 expert：code 0（kernel 跳過），路由也不會選到
        for (int e = 0; e < 256; e++)
            if (std::find(pool.begin(), pool.end(), e) == pool.end()) dir[e] = {};
        char what[64];
        snprintf(what, sizeof what, "L%d（%s）", L, sxd ? "有 S_xd" : "沒有 S_xd");
        for (int NB : {1, 8, 72, SM_BMAX}) sxmoe_check(what, dir, buf, sxd, D, I, topk, sx_route(pool, NB, topk, rng), NB, rng);
    }
}

static int run_dump(const char *dir, const char *name, long rows, const char *out) {
    Gguf gg;
    if (!gg.open_dir(dir)) return 2;
    const GT *t = gg.get(name);
    if (!t) { fprintf(stderr, "沒有 %s\n", name); return 2; }
    rows = std::min(rows, t->rows());
    std::vector<uint8_t> raw = gg.read_rows(*t, 0, rows);
    std::vector<float> f = cpu_dq(t->type, raw.data(), rows, t->K());
    FILE *fo = fopen(out, "wb");
    fwrite(f.data(), 4, f.size(), fo);
    fclose(fo);
    printf("%s %s %ld %d\n", name, kq_type_name(t->type), rows, t->K());
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 6 && !strcmp(argv[1], "--dump")) return run_dump(argv[2], argv[3], atol(argv[4]), argv[5]);
    const char *model = nullptr, *gguf_moe = nullptr;
    int gguf_layer = 0;
    bool skip_random = false;
    std::vector<std::pair<std::string, std::vector<int>>> stratas;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(argv[i], "--strata") && i + 2 < argc) { // --strata 檔 層,層,…
            std::vector<int> ls;
            const std::string f = argv[++i];
            for (char *p = strtok(argv[++i], ","); p; p = strtok(nullptr, ",")) ls.push_back(atoi(p));
            stratas.push_back({f, ls});
        }
        else if (!strcmp(argv[i], "--no-random")) skip_random = true;
        else if (!strcmp(argv[i], "--gguf-moe") && i + 2 < argc) gguf_moe = argv[++i], gguf_layer = atoi(argv[++i]); // --gguf-moe 目錄 層
    }
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, 0));
    printf("kq_test：%s，%d SM\n", pr.name, pr.multiProcessorCount);
    if (!skip_random) run_random();
    if (model) run_model(model);
    for (auto &st : stratas) run_strata(st.first.c_str(), st.second);
    if (gguf_moe) sxq_gguf(gguf_moe, gguf_layer, 40);
    printf(g_fail ? "== 失敗 %d 項\n" : "== 全部通過\n", g_fail);
    return g_fail ? 1 : 0;
}
