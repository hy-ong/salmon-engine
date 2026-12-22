// qwenark kq benchmark：真實 tensor 形狀的 µs 與 GB/s（stream 上一個接一個 launch，以及同樣的序列放進一個 CUDA Graph）
//   build/kq_bench GGUF目錄 [--nb 1,2,4,8] [--only 子字串] [--pdl]
//   build/kq_bench --synthetic [--nb …] [--pdl]   隨機權重、Qwen4 形狀（Strata 型別 vs Q8_0 / Q6_K，與 kq_sxmoe）
//   build/kq_bench --gemm-q8 [--ms …] [--sweep] [--only-n N]   kq_gemm_qx 的 Q8_0 對 S8_K，見 bench_gemm_q8
// dense：每種（名稱、格式）取所有層的同形狀 tensor 放進 GPU，不夠 128 MB 就複製，輪流讀（比 L2 的 24 MB 大，量到的是 DRAM）
// MoE：每種 gate/up × down 組合取第一層，每次 launch 用不同的隨機路由（512 個 expert 取 10），位元組 = 不同 expert 的列數 × 每列位元組
// GB/s 只算權重位元組；% 是對 docs/SPARK.md 量到的 262 GB/s
#include "kq_common.h"

static const double PEAK = 262.0;
static bool g_pdl = false;

struct Timing {
    double us_stream, us_graph;
};

// fn(i, s) 排第 i 次 launch；回傳每次的 µs
template <class F> static Timing time_it(cudaStream_t s, int M, F fn) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < std::min(M, 8); i++) fn(i, s);
    CK(cudaStreamSynchronize(s));
    Timing t{};
    float best = 1e30f;
    for (int rep = 0; rep < 3; rep++) {
        CK(cudaEventRecord(a, s));
        for (int i = 0; i < M; i++) fn(i, s);
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, ms);
    }
    t.us_stream = best * 1000.0 / M;
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < M; i++) fn(i, s);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    best = 1e30f;
    for (int rep = 0; rep < 5; rep++) {
        CK(cudaEventRecord(a, s));
        CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(b, s));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, ms);
    }
    t.us_graph = best * 1000.0 / M;
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return t;
}

static std::string pattern_of(const std::string &n) {
    std::string s = n;
    if (s.rfind("blk.", 0) == 0) s = "blk.N" + s.substr(s.find('.', 4));
    return s;
}

static void row(const char *kind, const char *name, const char *type, const char *shape, int NB, double mb, const Timing &t,
                const char *extra) {
    const double gs = mb * 1e6 / (t.us_stream * 1e3), gg = mb * 1e6 / (t.us_graph * 1e3);
    printf("| %-5s | %-30s | %-8s | %-15s | %d | %8.2f | %8.2f | %6.1f | %4.0f%% | %8.2f | %6.1f | %4.0f%% | %s |\n", kind, name, type,
           shape, NB, mb, t.us_stream, gs, 100 * gs / PEAK, t.us_graph, gg, 100 * gg / PEAK, extra);
    fflush(stdout);
}

static void header() {
    printf("| kind | tensor | type | N×K | NB | MB | stream µs | GB/s | %%262 | graph µs | GB/s | %%262 | config |\n");
    printf("|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
}

static void bench_dense(const Gguf &gg, const std::vector<int> &nbs, const char *only, cudaStream_t s) {
    std::map<std::string, std::vector<const GT *>> groups;
    std::vector<std::string> korder;
    for (auto &n : gg.order) {
        const GT &t = gg.t.at(n);
        if (t.dims.size() != 2 || !kq_type_ok(t.type) || t.K() % 8 || t.rows() < 16) continue;
        if (n.find("per_layer_token_embd") != std::string::npos || n == "token_embd.weight") continue;
        if (only && n.find(only) == std::string::npos) continue;
        const std::string key = pattern_of(n) + "/" + kq_type_name(t.type);
        if (!groups.count(key)) korder.push_back(key);
        groups[key].push_back(&t);
    }
    float *dx = dalloc<float>((size_t)KQ_NB_MAX * 12288), *dy = dalloc<float>((size_t)KQ_NB_MAX * 248320);
    {
        std::mt19937 rng(5);
        std::normal_distribution<float> nd;
        std::vector<float> x((size_t)KQ_NB_MAX * 12288);
        for (auto &v : x) v = nd(rng);
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    }
    for (auto &key : korder) {
        auto &v = groups[key];
        const GT &t0 = *v[0];
        const int N = (int)t0.rows(), K = t0.K();
        const size_t bytes = t0.bytes;
        // 權重池：各層的 tensor，不夠 128 MB 就複製
        std::vector<uint8_t *> pool;
        size_t total = 0;
        for (const GT *t : v) {
            if (total >= (size_t)128 << 20 && pool.size() >= 2) break;
            std::vector<uint8_t> raw = gg.read_rows(*t, 0, t->rows());
            uint8_t *d = dalloc<uint8_t>(bytes);
            CK(cudaMemcpy(d, raw.data(), bytes, cudaMemcpyHostToDevice));
            pool.push_back(d);
            total += bytes;
        }
        const size_t nsrc = pool.size();
        while (total < ((size_t)128 << 20) || pool.size() < 2) {
            uint8_t *d = dalloc<uint8_t>(bytes);
            CK(cudaMemcpy(d, pool[pool.size() % nsrc], bytes, cudaMemcpyDeviceToDevice));
            pool.push_back(d);
            total += bytes;
        }
        const int M = std::max<int>(16, std::min<int>(400, (int)(256e6 / bytes)));
        char shape[32], cfg[96];
        snprintf(shape, sizeof shape, "%d×%d", N, K);
        for (int NB : nbs) {
            kq_mv_info inf;
            KQ(kq_matvec_info(t0.type, N, K, NB, &inf));
            snprintf(cfg, sizeof cfg, "lpr %d wk %d rows/task %d tasks %d smem %d", inf.lpr, inf.wk, inf.rows_per_block, inf.tasks, inf.smem);
            const unsigned fl = g_pdl ? KQ_PDL : 0;
            Timing tm = time_it(s, M, [&](int i, cudaStream_t st) {
                KQ(kq_matvec(st, pool[i % pool.size()], t0.type, N, K, dx, dy, NB, fl));
            });
            row("dense", pattern_of(t0.name).c_str(), kq_type_name(t0.type), shape, NB, bytes / 1e6, tm, cfg);
        }
        for (auto p : pool) cudaFree(p);
    }
    cudaFree(dx);
    cudaFree(dy);
}

static void bench_moe(const Gguf &gg, const std::vector<int> &nbs, cudaStream_t s) {
    std::map<std::string, int> combo;
    for (int L = 0; L < 64; L++) {
        char b[64];
        snprintf(b, sizeof b, "blk.%d.", L);
        const GT *g = gg.get(std::string(b) + "ffn_gate_exps.weight"), *u = gg.get(std::string(b) + "ffn_up_exps.weight"),
                 *d = gg.get(std::string(b) + "ffn_down_exps.weight");
        if (!g || !u || !d) continue;
        const std::string key = std::string(kq_type_name(g->type)) + "/" + kq_type_name(d->type);
        if (combo[key]++) continue;
        const int E = (int)g->dims[2], I = (int)g->dims[1], D = (int)g->dims[0], topk = 10;
        uint8_t *dg = dalloc<uint8_t>(g->bytes), *du = dalloc<uint8_t>(u->bytes), *dd = dalloc<uint8_t>(d->bytes);
        for (auto pr : {std::make_pair(g, dg), std::make_pair(u, du), std::make_pair(d, dd)}) {
            std::vector<uint8_t> raw = gg.read_rows(*pr.first, 0, pr.first->rows());
            CK(cudaMemcpy(pr.second, raw.data(), raw.size(), cudaMemcpyHostToDevice));
        }
        const kq_moe m = {dg, du, dd, g->type, d->type, E, D, I, topk};
        const size_t rbgu = kq_row_bytes(g->type, D), rbd = kq_row_bytes(d->type, I);
        const int M = 64;
        std::mt19937 rng(99 + L);
        std::normal_distribution<float> nd;
        std::vector<float> x((size_t)KQ_NB_MAX * D);
        for (auto &v : x) v = nd(rng);
        float *dx = dup(x), *dH = dalloc<float>((size_t)KQ_NB_MAX * topk * I), *dO = dalloc<float>((size_t)KQ_NB_MAX * D),
              *dws = dalloc<float>((size_t)KQ_NB_MAX * topk * D);
        CK(cudaMemset(dH, 0, (size_t)KQ_NB_MAX * topk * I * 4));
        for (int NB : nbs) {
            std::vector<int32_t> ids((size_t)M * NB * topk);
            std::vector<float> wts(ids.size(), 0.1f);
            double uniq = 0;
            for (int i = 0; i < M; i++) {
                std::vector<int> seen;
                for (int n = 0; n < NB; n++) {
                    std::vector<int> pool(E);
                    for (int e = 0; e < E; e++) pool[e] = e;
                    std::shuffle(pool.begin(), pool.end(), rng);
                    for (int k = 0; k < topk; k++) {
                        ids[((size_t)i * NB + n) * topk + k] = pool[k];
                        if (std::find(seen.begin(), seen.end(), pool[k]) == seen.end()) seen.push_back(pool[k]);
                    }
                }
                uniq += seen.size();
            }
            uniq /= M;
            int32_t *dids = dup(ids);
            float *dw = dup(wts);
            const unsigned fl = g_pdl ? KQ_PDL : 0;
            const double mb_gu = uniq * 2 * I * rbgu / 1e6, mb_d = uniq * D * rbd / 1e6;
            char name[64], shape[32], extra[64];
            snprintf(extra, sizeof extra, "%.1f unique experts", uniq);
            Timing t1 = time_it(s, M, [&](int i, cudaStream_t st) {
                KQ(kq_moe_gate_up(st, &m, dx, D, dids + (size_t)i * NB * topk, dH, NB, fl));
            });
            snprintf(name, sizeof name, "blk.%d.ffn_{gate,up}_exps", L);
            snprintf(shape, sizeof shape, "2×10×%d×%d", I, D);
            row("moe", name, kq_type_name(g->type), shape, NB, mb_gu, t1, extra);
            Timing t2 = time_it(s, M, [&](int i, cudaStream_t st) {
                KQ(kq_moe_down(st, &m, dH, dids + (size_t)i * NB * topk, dw + (size_t)i * NB * topk, dws, dO, D, NB, fl));
            });
            snprintf(name, sizeof name, "blk.%d.ffn_down_exps", L);
            snprintf(shape, sizeof shape, "10×%d×%d", D, I);
            row("moe", name, kq_type_name(d->type), shape, NB, mb_d, t2, extra);
            cudaFree(dids);
            cudaFree(dw);
        }
        cudaFree(dx);
        cudaFree(dH);
        cudaFree(dO);
        cudaFree(dws);
        cudaFree(dg);
        cudaFree(du);
        cudaFree(dd);
    }
}

// --synthetic：不用模型，隨機權重的 Qwen4-35B-A3B 形狀（Strata 型別與同形狀的 Q8_0 / Q6_K 對照），以及 kq_sxmoe（E 256、top-8）
static void bench_synth(const std::vector<int> &nbs, cudaStream_t s) {
    std::mt19937 rng(7);
    set_e8p();
    float *dx = dalloc<float>((size_t)KQ_NB_MAX * 8192), *dy = dalloc<float>((size_t)KQ_NB_MAX * 8192);
    {
        std::normal_distribution<float> nd;
        std::vector<float> x((size_t)KQ_NB_MAX * 8192);
        for (auto &v : x) v = nd(rng);
        CK(cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
    }
    const int shapes[][2] = {{8192, 2048}, {2048, 4096}, {2048, 512}, {512, 2048}};
    const int types[] = {KQ_Q8_0, KQ_S8_K, KQ_Q6_K, KQ_S6_K, KQ_S5_K, KQ_S4_K};
    for (auto &sh : shapes)
        for (int t : types) {
            const int N = sh[0], K = sh[1];
            const size_t bytes = kq_row_bytes(t, K) * N;
            std::vector<uint8_t> w = rnd_weights(t, N, K, rng);
            std::vector<uint8_t *> pool;
            for (size_t total = 0; total < ((size_t)128 << 20) || pool.size() < 2; total += bytes) pool.push_back(dup(w));
            const int M = std::max<int>(16, std::min<int>(400, (int)(256e6 / bytes)));
            char shape[32], cfg[96];
            snprintf(shape, sizeof shape, "%d×%d", N, K);
            for (int NB : nbs) {
                kq_mv_info inf;
                KQ(kq_matvec_info(t, N, K, NB, &inf));
                snprintf(cfg, sizeof cfg, "lpr %d wk %d rows/task %d tasks %d smem %d", inf.lpr, inf.wk, inf.rows_per_block, inf.tasks, inf.smem);
                const unsigned fl = g_pdl ? KQ_PDL : 0;
                Timing tm = time_it(s, M, [&](int i, cudaStream_t st) { KQ(kq_matvec(st, pool[i % pool.size()], t, N, K, dx, dy, NB, fl)); });
                row("dense", "random", kq_type_name(t), shape, NB, bytes / 1e6, tm, cfg);
            }
            for (auto p : pool) cudaFree(p);
        }
    cudaFree(dx);
    cudaFree(dy);
    // kq_sxmoe：Ultra 第 4 層的 pair 比例（(4,5) 88、(6,6) 120、(8,8) 48），每種 pair 一個隨機 slab 複製到各 expert，實體順序打亂
    const int E = 256, D = 2048, I = 512, topk = 8;
    const int pc[3][3] = {{4, 5, 88}, {6, 6, 120}, {8, 8, 48}};
    std::vector<kq_sx_ent> dir(E);
    std::vector<int> code_of(E);
    for (int e = 0, c = 0, left = pc[0][2]; e < E; e++) {
        while (!left) left = pc[++c][2];
        code_of[e] = c;
        left--;
    }
    std::shuffle(code_of.begin(), code_of.end(), rng);
    std::vector<int> order(E);
    for (int e = 0; e < E; e++) order[e] = e;
    std::shuffle(order.begin(), order.end(), rng);
    std::vector<std::vector<uint8_t>> proto(3);
    for (int c = 0; c < 3; c++) {
        const size_t gub = kq_row_bytes(KQ_STRATA + pc[c][0], D) * 2 * I, dnb = kq_row_bytes(KQ_STRATA + pc[c][1], I) * D;
        const size_t body = (2 * I + gub + dnb + 16383) / 16384 * 16384;
        proto[c].assign(body, 0);
        for (int j = 0; j < I; j++) {
            const uint16_t h = 0x3c00; // S_xd = 1
            memcpy(proto[c].data() + 2 * j, &h, 2);
        }
        std::vector<uint8_t> g = rnd_weights(KQ_STRATA + pc[c][0], 2L * I, D, rng), dn = rnd_weights(KQ_STRATA + pc[c][1], D, I, rng);
        memcpy(proto[c].data() + 2 * I, g.data(), g.size());
        memcpy(proto[c].data() + 2 * I + gub, dn.data(), dn.size());
    }
    uint64_t off = 0;
    for (int e : order) {
        const int c = code_of[e];
        dir[e] = {};
        dir[e].expert_id = (uint16_t)e;
        dir[e].gu_code = (uint8_t)pc[c][0];
        dir[e].dn_code = (uint8_t)pc[c][1];
        dir[e].dn_offset = (uint32_t)(2 * I + kq_row_bytes(KQ_STRATA + pc[c][0], D) * 2 * I);
        dir[e].body_bytes = (uint32_t)proto[c].size();
        dir[e].body_offset = off;
        off += proto[c].size();
    }
    uint8_t *dbuf = dalloc<uint8_t>(off);
    for (int e = 0; e < E; e++)
        CK(cudaMemcpy(dbuf + dir[e].body_offset, proto[code_of[e]].data(), proto[code_of[e]].size(), cudaMemcpyHostToDevice));
    kq_sx_ent *ddir = dup(dir);
    const kq_sxmoe m = {dbuf, ddir, E, D, I, topk, 1};
    std::vector<float> x((size_t)KQ_NB_MAX * D);
    std::normal_distribution<float> nd;
    for (auto &v : x) v = nd(rng);
    float *dxm = dup(x), *dA = dalloc<float>((size_t)KQ_NB_MAX * topk * I), *dO = dalloc<float>((size_t)KQ_NB_MAX * D),
          *dws = dalloc<float>((size_t)KQ_NB_MAX * topk * D);
    CK(cudaMemset(dA, 0, (size_t)KQ_NB_MAX * topk * I * 4));
    uint8_t *dq = dalloc<uint8_t>(kq_qx_bytes(D, KQ_NB_MAX)); // x 的量化（gate_up 吃）
    KQ(kq_qact(nullptr, dxm, D, D, KQ_NB_MAX, dq, KQ_NB_MAX, 0));
    const kq_qx qx = kq_qx_view(dq, D, KQ_NB_MAX);
    const int M = 64;
    for (int NB : nbs) {
        std::vector<int32_t> ids((size_t)M * NB * topk);
        std::vector<float> wts(ids.size(), 0.1f);
        double mb_gu = 0, mb_d = 0, uniq = 0;
        for (int i = 0; i < M; i++) {
            std::vector<int> seen;
            for (int n = 0; n < NB; n++) {
                std::vector<int> pool(E);
                for (int e = 0; e < E; e++) pool[e] = e;
                std::shuffle(pool.begin(), pool.end(), rng);
                for (int k = 0; k < topk; k++) {
                    ids[((size_t)i * NB + n) * topk + k] = pool[k];
                    if (std::find(seen.begin(), seen.end(), pool[k]) == seen.end()) seen.push_back(pool[k]);
                }
            }
            for (int e : seen) {
                mb_gu += kq_row_bytes(KQ_STRATA + dir[e].gu_code, D) * 2.0 * I / 1e6;
                mb_d += kq_row_bytes(KQ_STRATA + dir[e].dn_code, I) * (double)D / 1e6;
            }
            uniq += seen.size();
        }
        mb_gu /= M, mb_d /= M, uniq /= M;
        int32_t *dids = dup(ids);
        float *dw = dup(wts);
        const unsigned fl = g_pdl ? KQ_PDL : 0;
        char extra[64];
        snprintf(extra, sizeof extra, "%.1f unique experts", uniq);
        Timing t1 = time_it(s, M, [&](int i, cudaStream_t st) { KQ(kq_sxmoe_gate_up(st, &m, &qx, dids + (size_t)i * NB * topk, dA, NB, fl)); });
        row("sxmoe", "gate_up (S4/S6/S8 mix)", "mix", "2×8×512×2048", NB, mb_gu, t1, extra);
        Timing t2 = time_it(s, M, [&](int i, cudaStream_t st) {
            KQ(kq_sxmoe_fwht_down(st, &m, dA, dids + (size_t)i * NB * topk, dw + (size_t)i * NB * topk, dws, dO, D, NB, fl));
        });
        row("sxmoe", "fwht+down (S5/S6/S8 mix)", "mix", "8×2048×512", NB, mb_d, t2, extra);
        cudaFree(dids);
        cudaFree(dw);
    }
    cudaFree(dxm);
    cudaFree(dq);
    cudaFree(dA);
    cudaFree(dO);
    cudaFree(dws);
    cudaFree(dbuf);
    cudaFree(ddir);
}

// ---------------------------------------------------------------- --gemm-q8：kq_gemm_qx 的 Q8_0 對同形狀 S8_K
//   build/kq_bench --gemm-q8 [--ms 1,2,…] [--sweep] [--only-n N]
//   先量串流讀取頻寬（kq_common.h 的 stream_bw_gbs），下限 = 權重位元組 ÷ 這個頻寬。每個形狀的權重複製到 ≥ 256 MB 輪流讀（DRAM），
//   activation 是已量化的 qx（decode 時由 producer 寫好），CUDA Graph 裡連續 launch、PDL；兩種格式交錯量 KQ_ROUNDS（預設 7）輪，各取最快
//   --sweep：Q8_0 每條路徑（k_q8d4 / k_q8gemm NT 1 2 4 5 w / k_q8gemt 同）都交錯量，印每個 M 最快的路徑（給 kq_gemm_i8.cu 的 SEL8）；
//   KQ_SWEEP_ALL=1 另印每條路徑的 µs
extern "C" void kq_gemm_force(int path);
// 一種格式的權重（一或兩個矩陣），複製 copies 份
struct WPool {
    int type = 0;
    std::vector<uint8_t *> m0, m1;
    double bytes = 0;
};
static WPool make_pool(int type, int N0, int N1, int K, std::mt19937 &rng) {
    WPool P;
    P.type = type;
    const std::vector<uint8_t> w0 = rnd_weights(type, N0, K, rng), w1 = N1 ? rnd_weights(type, N1, K, rng) : std::vector<uint8_t>();
    P.bytes = (double)kq_row_bytes(type, K) * (N0 + N1);
    const int copies = std::max(2, (int)std::ceil((256.0 * (1 << 20)) / P.bytes));
    for (int c = 0; c < copies; c++) {
        P.m0.push_back(dup(w0));
        if (N1) P.m1.push_back(dup(w1));
    }
    return P;
}
static void free_pool(WPool &P) {
    for (auto p : P.m0) cudaFree(p);
    for (auto p : P.m1) cudaFree(p);
}
// 一個 (格式, 路徑, M) 的 CUDA Graph（reps 次 launch，權重輪流用不同份）；run_q8g() 回傳每次 launch 的 µs
struct QG {
    cudaGraphExec_t ge = nullptr;
    int reps = 0;
};
static QG build_q8(cudaStream_t s, const WPool &P, int path, int N0, int N1, int K, int M, const kq_qx &qx, float *y0, float *y1, void *ws, size_t wsn) {
    QG q;
    kq_gemm_force(path);
    q.reps = std::max(8, std::min(256, (int)(2e9 / (P.bytes * std::max(1, M / 16)))));
    auto launch1 = [&](int i, cudaStream_t st) {
        const size_t c = i % P.m0.size();
        if (N1) {
            const kq_mv_part pp[2] = {{P.m0[c], P.type, N0, y0, 0}, {P.m1[c], P.type, N1, y1, 0}};
            KQ(kq_gemm_qx_multi(st, pp, 2, K, &qx, nullptr, M, ws, wsn, KQ_PDL));
        } else {
            KQ(kq_gemm_qx(st, P.m0[c], P.type, N0, K, &qx, y0, 0, nullptr, M, ws, wsn, KQ_PDL));
        }
    };
    for (int i = 0; i < 3; i++) launch1(i, s);
    CK(cudaStreamSynchronize(s));
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < q.reps; i++) launch1(i, s);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&q.ge, g, 0));
    cudaGraphDestroy(g);
    CK(cudaGraphLaunch(q.ge, s));
    CK(cudaStreamSynchronize(s));
    kq_gemm_force(0);
    return q;
}
static double run_q8g(cudaStream_t s, const QG &q) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a, s));
    CK(cudaGraphLaunch(q.ge, s));
    CK(cudaEventRecord(b, s));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return ms * 1000.0 / q.reps;
}
// 幾個設定交錯量 rounds 輪，各取最快
static std::vector<double> ab(cudaStream_t s, const std::vector<QG> &gs, int rounds) {
    std::vector<double> t(gs.size(), 1e30);
    for (int r = 0; r < rounds; r++)
        for (size_t i = 0; i < gs.size(); i++) t[i] = std::min(t[i], run_q8g(s, gs[i]));
    for (const QG &q : gs) cudaGraphExecDestroy(q.ge);
    return t;
}
static void bench_gemm_q8(const std::vector<int> &ms, bool sweep, int only, cudaStream_t s) {
    const double bw = stream_bw_gbs();
    printf("串流讀取頻寬（stream_bw_gbs）：%.1f GB/s；下限 = 權重位元組 ÷ %.1f GB/s\n\n", bw, bw);
    struct Sh {
        const char *what;
        int N0, N1, K;
    };
    const Sh shapes[] = {{"qkv_gate", 12288, 0, 2048},     {"attn q", 8192, 0, 2048},         {"ssm_out / o / eh", 2048, 0, 4096},
                         {"attn k / v", 512, 0, 2048},     {"shared g+u", 512, 512, 2048},    {"PLE k+v", 8192, 2048, 2048},
                         {"shared down", 2048, 0, 512},    {"lm_head", 248320, 0, 2048}};
    const int paths[] = {1, 11, 12, 14, 15, 10, 21, 22, 24, 25, 20};
    const int rounds = getenv("KQ_ROUNDS") ? atoi(getenv("KQ_ROUNDS")) : 7;
    std::mt19937 rng(4242);
    const int MM = *std::max_element(ms.begin(), ms.end());
    for (const Sh &h : shapes) {
        if (only && h.N0 != only) continue;
        const int N = h.N0 + h.N1, K = h.K;
        WPool pools[2] = {make_pool(KQ_Q8_0, h.N0, h.N1, K, rng), make_pool(KQ_S8_K, h.N0, h.N1, K, rng)};
        std::normal_distribution<float> nd;
        std::vector<float> x((size_t)MM * K);
        for (auto &v : x) v = nd(rng);
        float *dx = dup(x);
        uint8_t *dq = dalloc<uint8_t>(kq_qx_bytes(K, MM));
        KQ(kq_qact(s, dx, K, K, MM, dq, MM, 0));
        const kq_qx qx = kq_qx_view(dq, K, MM);
        float *y0 = dalloc<float>((size_t)MM * h.N0), *y1 = dalloc<float>((size_t)MM * std::max(h.N1, 1));
        size_t wsn = 0;
        for (int M : ms) {
            wsn = std::max(wsn, kq_gemm_ws_bytes(KQ_S8_K, N, K, M));
            for (int p : paths) {
                kq_gemm_force(p);
                wsn = std::max(wsn, kq_gemm_ws_bytes(KQ_Q8_0, N, K, M));
            }
        }
        kq_gemm_force(0);
        void *ws = dalloc<uint8_t>(wsn);
        CK(cudaMemset(ws, 0, wsn));
        printf("== %s [%d%s, %d]：Q8_0 %.2f MB、S8_K %.2f MB（下限 Q8_0 %.1f µs）\n", h.what, h.N0, h.N1 ? ("+" + std::to_string(h.N1)).c_str() : "", K,
               pools[0].bytes / 1e6, pools[1].bytes / 1e6, pools[0].bytes / bw * 1e-3);
        printf("  %3s | %9s %6s %5s | %9s %6s | %7s%s\n", "M", "Q8 µs", "GB/s", "%BW", "S8_K µs", "GB/s", "Q8/S8K", sweep ? " | 最快路徑" : "");
        for (int M : ms) {
            std::vector<QG> gs;
            for (int f = 0; f < 2; f++) gs.push_back(build_q8(s, pools[f], 0, h.N0, h.N1, K, M, qx, y0, y1, ws, wsn));
            const std::vector<double> t = ab(s, gs, rounds);
            std::string best;
            if (sweep) {
                std::vector<QG> g2;
                std::vector<int> id;
                for (int p : paths) {
                    if (p == 1 && M > 8) continue;
                    g2.push_back(build_q8(s, pools[0], p, h.N0, h.N1, K, M, qx, y0, y1, ws, wsn));
                    id.push_back(p);
                }
                const std::vector<double> tt = ab(s, g2, rounds);
                double bt = 1e30;
                int bp = 0;
                std::string all;
                for (size_t i = 0; i < id.size(); i++) {
                    char b[32];
                    snprintf(b, sizeof b, " %d:%.1f", id[i], tt[i]);
                    all += b;
                    if (tt[i] < bt) bt = tt[i], bp = id[i];
                }
                char b[64];
                snprintf(b, sizeof b, " | %d %.1f", bp, bt);
                best = b;
                if (getenv("KQ_SWEEP_ALL")) printf("    M %d：%s\n", M, all.c_str());
            }
            printf("  %3d | %9.1f %6.1f %4.0f%% | %9.1f %6.1f | %6.1f%%%s\n", M, t[0], pools[0].bytes / t[0] * 1e-3, 100 * pools[0].bytes / t[0] * 1e-3 / bw,
                   t[1], pools[1].bytes / t[1] * 1e-3, 100 * (pools[0].bytes / t[0]) / (pools[1].bytes / t[1]), best.c_str());
            fflush(stdout);
        }
        for (auto &P : pools) free_pool(P);
        for (void *p : {(void *)dx, (void *)dq, (void *)y0, (void *)y1, ws}) cudaFree(p);
    }
    printf("（Q8/S8K = Q8_0 的 GB/s ÷ S8_K 的 GB/s）\n");
}

int main(int argc, char **argv) {
    const char *dir = nullptr, *only = nullptr;
    std::vector<int> nbs = {1, 2, 4, 8};
    bool dense = true, moe = true, synth = false, gq8 = false, sweep = false;
    int only_n = 0;
    std::vector<int> ms = {1, 2, 4, 8, 16, 32, 64, 72};
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--gemm-q8")) { gq8 = true; continue; }
        if (!strcmp(argv[i], "--sweep")) { sweep = true; continue; }
        if (!strcmp(argv[i], "--only-n") && i + 1 < argc) { only_n = atoi(argv[++i]); continue; }
        if (!strcmp(argv[i], "--ms") && i + 1 < argc) {
            ms.clear();
            for (char *p = strtok(argv[++i], ","); p; p = strtok(nullptr, ",")) ms.push_back(atoi(p));
            continue;
        }
        if (!strcmp(argv[i], "--nb") && i + 1 < argc) {
            nbs.clear();
            for (char *p = strtok(argv[++i], ","); p; p = strtok(nullptr, ",")) nbs.push_back(atoi(p));
        } else if (!strcmp(argv[i], "--only") && i + 1 < argc) only = argv[++i];
        else if (!strcmp(argv[i], "--pdl")) g_pdl = true;
        else if (!strcmp(argv[i], "--moe-only")) dense = false;
        else if (!strcmp(argv[i], "--dense-only")) moe = false;
        else if (!strcmp(argv[i], "--synthetic")) synth = true;
        else dir = argv[i];
    }
    if (gq8) {
        cudaStream_t s;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        bench_gemm_q8(ms, sweep, only_n, s);
        return 0;
    }
    if (synth) {
        cudaStream_t s;
        CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        printf("kq_bench：隨機權重（Qwen4-35B-A3B 形狀）%s；峰值 %.0f GB/s\n\n", g_pdl ? "，PDL" : "", PEAK);
        header();
        bench_synth(nbs, s);
        return 0;
    }
    if (!dir) {
        fprintf(stderr, "用法：%s GGUF目錄 [--nb 1,2,4,8] [--only 子字串] [--pdl] [--moe-only|--dense-only]\n", argv[0]);
        return 2;
    }
    Gguf gg;
    if (!gg.open_dir(dir)) { fprintf(stderr, "讀不了 %s\n", dir); return 2; }
    cudaStream_t s;
    CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    printf("kq_bench：%s%s；峰值 %.0f GB/s\n\n", dir, g_pdl ? "，PDL" : "", PEAK);
    header();
    if (dense) bench_dense(gg, nbs, only, s);
    if (moe && !only) bench_moe(gg, nbs, s);
    return 0;
}
