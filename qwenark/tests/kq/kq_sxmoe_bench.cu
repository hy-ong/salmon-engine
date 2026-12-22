// kq_sxmoe（Strata routed expert）的量測：.strata 檔一層的 256 個 expert（真實權重）
//   build/kq_sxmoe_bench 檔 層 [NB,…]   gate_up、fwht_down 各自的 µs，用到的 expert 權重 MB、下限（÷ 262 GB/s）與效率。
//   build/kq_sxmoe_bench --gguf 目錄 層 [NB,…]   GGUF Q8_0 的 ffn_{gate,up,down}_exps（kq_sxmoe_q8_*），下限 ÷ 實測串流讀取頻寬
//   每個 NB 16 組隨機路由（每個 token topk 個不同的 expert），每組 10 次取平均，跑 3 輪。另外檢查 NB 個一起算 vs 每列單獨算（NB 1）逐位元
// 正確性（對 FP64）在 kq_test
#include "kq_common.h"
#include <functional>

struct Layer {
    std::vector<kq_sx_ent> dir; // body_offset 相對 dbuf
    uint8_t *dbuf = nullptr;
    kq_sx_ent *ddir = nullptr;
    int E = 0, sxd = 1;
    bool q8 = false; // GGUF Q8_0（kq_sxmoe_q8_*）
    double gu_mb(int e) const { return (q8 ? kq_row_bytes(KQ_Q8_0, 2048) : kq_row_bytes(KQ_STRATA + dir[e].gu_code, 2048)) * 1024.0 / 1e6; }
    double dn_mb(int e) const { return (q8 ? kq_row_bytes(KQ_Q8_0, 512) : kq_row_bytes(KQ_STRATA + dir[e].dn_code, 512)) * 2048.0 / 1e6; }
};
static const int D = 2048, I = 512, topk = 8;
static double g_bw = 262e3; // MB/s：下限用

// GGUF 第 layer 層的 256 個 expert：slab = gate_e | up_e | down_e（GGUF 原位元組，INTERFACES.md），每個 slab 16 KiB 對齊
static Layer gguf_layer(const char *dir, int layer) {
    Gguf gg;
    if (!gg.open_dir(dir)) { fprintf(stderr, "open %s failed\n", dir); exit(2); }
    const GT *t[3];
    const char *nm[3] = {"gate", "up", "down"};
    for (int i = 0; i < 3; i++) {
        char n[96];
        snprintf(n, sizeof n, "blk.%d.ffn_%s_exps.weight", layer, nm[i]);
        t[i] = gg.get(n);
        if (!t[i] || t[i]->type != KQ_Q8_0) { fprintf(stderr, "沒有 Q8_0 的 %s\n", n); exit(2); }
    }
    Layer L;
    L.E = 256, L.sxd = 0, L.q8 = true;
    const size_t gu = (size_t)I * D / 32 * 34, dn = (size_t)D * I / 32 * 34, body = 2 * gu + dn, stride = (body + 16383) / 16384 * 16384;
    L.dir.resize(256);
    L.dbuf = dalloc<uint8_t>(stride * 256);
    for (int e = 0; e < 256; e++) {
        const std::vector<uint8_t> g = gg.read_rows(*t[0], (long)e * I, I), u = gg.read_rows(*t[1], (long)e * I, I), d = gg.read_rows(*t[2], (long)e * D, D);
        uint8_t *o = L.dbuf + stride * e;
        CK(cudaMemcpy(o, g.data(), gu, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(o + gu, u.data(), gu, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(o + 2 * gu, d.data(), dn, cudaMemcpyHostToDevice));
        kq_sx_ent &x = L.dir[e];
        x = {};
        x.expert_id = (uint16_t)e, x.gu_code = x.dn_code = KQ_SX_Q8_0;
        x.dn_offset = (uint32_t)(2 * gu), x.body_bytes = (uint32_t)body, x.body_offset = stride * e;
    }
    L.ddir = dup(L.dir);
    printf("  %s 第 %d 層：256 個 Q8_0 expert，%.1f MB\n", dir, layer, stride * 256 / 1e6);
    return L;
}

// .strata 檔第 layer 層的 256 個 expert（slab 依序搬進一塊 device 記憶體）
static Layer strata_layer(const char *path, int layer) {
    StrataFile f;
    if (!f.open(path)) { fprintf(stderr, "open %s failed\n", path); exit(2); }
    Layer L;
    L.dir = f.dir(layer);
    if (L.dir.empty()) { fprintf(stderr, "dir failed\n"); exit(2); }
    L.E = 256;
    L.sxd = L.dir[0].dn_offset != kq_row_bytes(KQ_STRATA + L.dir[0].gu_code, D) * 2 * I; // MTP：dn_offset = gu 位元組數
    size_t total = 0;
    for (auto &d : L.dir) total += (d.body_bytes + 16383) / 16384 * 16384;
    L.dbuf = dalloc<uint8_t>(total);
    size_t off = 0;
    std::map<int, int> pc;
    for (auto &d : L.dir) {
        std::vector<uint8_t> s = f.slab(d);
        if (s.empty()) { fprintf(stderr, "slab failed\n"); exit(2); }
        CK(cudaMemcpy(L.dbuf + off, s.data(), s.size(), cudaMemcpyHostToDevice));
        d.body_offset = off;
        off += (d.body_bytes + 16383) / 16384 * 16384;
        pc[d.gu_code * 10 + d.dn_code]++;
    }
    L.ddir = dup(L.dir);
    printf("  %s 第 %d 層：%.1f MB，pair", path, layer, total / 1e6);
    for (auto &p : pc) printf(" (%d,%d)×%d", p.first / 10, p.first % 10, p.second);
    printf("\n");
    return L;
}

// 每個 token topk 個不同的 expert
static std::vector<int32_t> route(int E, int NB, std::mt19937 &rng) {
    std::vector<int32_t> ids((size_t)NB * topk);
    std::vector<int> pool(E);
    for (int e = 0; e < E; e++) pool[e] = e;
    for (int n = 0; n < NB; n++) {
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int k = 0; k < topk; k++) ids[n * topk + k] = pool[k];
    }
    return ids;
}

static float time_ms(cudaStream_t s, int M, int reps, const std::function<void(int)> &f) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < M; i++) f(i); // 暖機
    CK(cudaEventRecord(a, s));
    for (int r = 0; r < reps; r++)
        for (int i = 0; i < M; i++) f(i);
    CK(cudaEventRecord(b, s));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms / (M * reps);
}

// 一個 NB 的資料：M 組路由、權重 MB（各組用到的 expert 的平均）與下限
struct Case {
    int NB = 0, M = 16;
    double mb = 0, lb = 0;
    int32_t *ids = nullptr;
    float *wts = nullptr;
};
static Case make_case(const Layer &L, int NB, std::mt19937 &rng) {
    Case c;
    c.NB = NB;
    std::vector<int32_t> ids((size_t)c.M * NB * topk);
    for (int i = 0; i < c.M; i++) {
        std::vector<int32_t> r = route(L.E, NB, rng);
        std::copy(r.begin(), r.end(), ids.begin() + (size_t)i * NB * topk);
        std::vector<char> seen(L.E, 0);
        for (int32_t e : r) seen[e] = 1;
        for (int e = 0; e < L.E; e++)
            if (seen[e]) c.mb += L.gu_mb(e) + L.dn_mb(e);
    }
    c.mb /= c.M;
    c.lb = c.mb / g_bw * 1e6; // µs
    std::vector<float> wts(ids.size());
    for (auto &w : wts) w = std::uniform_real_distribution<float>(0.01f, 0.3f)(rng);
    c.ids = dup(ids);
    c.wts = dup(wts);
    return c;
}

// 量測用的 buffer（NB ≤ KQ_SXMOE_NB_MAX）：x 的量化、A、out、ws
struct Bufs {
    uint8_t *q = nullptr;
    kq_qx qx = {};
    float *A = nullptr, *O = nullptr, *ws = nullptr;
};
static Bufs make_bufs(std::mt19937 &rng) {
    const int NBM = KQ_SXMOE_NB_MAX;
    Bufs b;
    std::normal_distribution<float> nd;
    std::vector<float> x((size_t)NBM * D);
    for (auto &v : x) v = nd(rng);
    float *dx = dup(x);
    b.q = dalloc<uint8_t>(kq_qx_bytes(D, NBM));
    KQ(kq_qact(nullptr, dx, D, D, NBM, b.q, NBM, 0));
    b.qx = kq_qx_view(b.q, D, NBM);
    CK(cudaDeviceSynchronize());
    cudaFree(dx);
    b.A = dalloc<float>((size_t)NBM * topk * I);
    b.O = dalloc<float>((size_t)NBM * D);
    b.ws = dalloc<float>((size_t)NBM * topk * D);
    CK(cudaMemset(b.A, 0, (size_t)NBM * topk * I * 4));
    return b;
}

// gate_up、fwht_down 的 µs
static void time_case(cudaStream_t s, const kq_sxmoe &m, const Bufs &b, const Case &c, float &gu, float &dn, bool q8) {
    const int NB = c.NB, reps = 10;
    if (q8) {
        gu = 1e3f * time_ms(s, c.M, reps, [&](int i) { KQ(kq_sxmoe_q8_gate_up(s, &m, &b.qx, c.ids + (size_t)i * NB * topk, b.A, NB, 0)); });
        dn = 1e3f * time_ms(s, c.M, reps, [&](int i) {
            KQ(kq_sxmoe_q8_down(s, &m, b.A, c.ids + (size_t)i * NB * topk, c.wts + (size_t)i * NB * topk, b.ws, b.O, D, NB, 0));
        });
        return;
    }
    gu = 1e3f * time_ms(s, c.M, reps, [&](int i) { KQ(kq_sxmoe_gate_up(s, &m, &b.qx, c.ids + (size_t)i * NB * topk, b.A, NB, 0)); });
    dn = 1e3f * time_ms(s, c.M, reps, [&](int i) {
        KQ(kq_sxmoe_fwht_down(s, &m, b.A, c.ids + (size_t)i * NB * topk, c.wts + (size_t)i * NB * topk, b.ws, b.O, D, NB, 0));
    });
}

// NB 個一起算 vs 每列單獨（NB 1）：out 逐位元。回傳不同的值的個數
static long per_row_diff(cudaStream_t s, const kq_sxmoe &m, const Bufs &b, const Case &c, bool q8) {
    const int NB = c.NB;
    float *O1 = dalloc<float>((size_t)NB * D), *A1 = dalloc<float>((size_t)NB * topk * I);
    auto gate_up = q8 ? kq_sxmoe_q8_gate_up : kq_sxmoe_gate_up;
    auto down_ = q8 ? kq_sxmoe_q8_down : kq_sxmoe_fwht_down;
    KQ(gate_up(s, &m, &b.qx, c.ids, b.A, NB, 0));
    KQ(down_(s, &m, b.A, c.ids, c.wts, b.ws, b.O, D, NB, 0));
    for (int n = 0; n < NB; n++) {
        kq_qx q1 = b.qx;
        for (int i = 0; i < 3; i++)
            if (q1.q[i]) q1.q[i] += (size_t)n * D;
        q1.xs += (size_t)n * (D / 64);
        float *An = A1 + (size_t)n * topk * I;
        KQ(gate_up(s, &m, &q1, c.ids + n * topk, An, 1, 0));
        KQ(down_(s, &m, An, c.ids + n * topk, c.wts + n * topk, b.ws, O1 + (size_t)n * D, D, 1, 0));
    }
    CK(cudaStreamSynchronize(s));
    const std::vector<float> x = down(b.O, (size_t)NB * D), y = down(O1, (size_t)NB * D);
    long diff = 0;
    for (size_t i = 0; i < x.size(); i++) diff += memcmp(&x[i], &y[i], 4) != 0;
    cudaFree(O1);
    cudaFree(A1);
    return diff;
}

#ifndef KQ_SXMOE_BENCH_NO_MAIN
int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "用法：%s 檔.strata 層 [NB,…]\n", argv[0]);
        return 2;
    }
    std::mt19937 rng(777);
    const bool q8 = !strcmp(argv[1], "--gguf");
    if (q8) {
        if (argc < 4) { fprintf(stderr, "用法：%s --gguf 目錄 層 [NB,…]\n", argv[0]); return 2; }
        argv++, argc--;
        g_bw = stream_bw_gbs() * 1e3;
        printf("  串流讀取頻寬（stream_bw_gbs）：%.1f GB/s\n", g_bw / 1e3);
    }
    Layer L = q8 ? gguf_layer(argv[1], atoi(argv[2])) : strata_layer(argv[1], atoi(argv[2]));
    const kq_sxmoe m = {L.dbuf, L.ddir, L.E, D, I, topk, L.sxd};
    std::vector<int> nbs = {1, 2, 4, 8, 16, 32, 64, 72};
    if (argc > 3) {
        nbs.clear();
        for (char *p = argv[3]; *p;) {
            nbs.push_back((int)strtol(p, &p, 10));
            if (*p == ',') p++;
        }
    }
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    Bufs b = make_bufs(rng);
    int fail = 0;
    printf("  %3s %7s %8s | %4s %8s %8s %8s %7s\n", "NB", "MB", "下限µs", "輪", "gu µs", "dn µs", "合計", "效率");
    for (int NB : nbs) {
        Case c = make_case(L, NB, rng);
        for (int r = 0; r < 3; r++) {
            float gu, dn;
            time_case(s, m, b, c, gu, dn, q8);
            printf("  %3d %7.1f %8.1f | %4d %8.1f %8.1f %8.1f %6.1f%%\n", NB, c.mb, c.lb, r + 1, gu, dn, gu + dn, 100 * c.lb / (gu + dn));
        }
        const long d = per_row_diff(s, m, b, c, q8);
        if (d) printf("  FAIL NB %d 一起算 vs 每列單獨：%ld 個值不同\n", NB, d), fail++;
        cudaFree(c.ids);
        cudaFree(c.wts);
    }
    printf(q8 ? "  （下限 = 用到的 expert 權重 MB ÷ %.1f GB/s；dn 含量化與合併）\n" : "  （下限 = 用到的 expert 權重 MB ÷ %.0f GB/s；dn 含 FWHT + 量化與合併）\n",
           g_bw / 1e3);
    return fail ? 1 : 0;
}
#endif
