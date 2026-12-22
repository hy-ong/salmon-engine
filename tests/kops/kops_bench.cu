// kops 的時間量測：每個 op 在一個 CUDA Graph 裡連續 REP 次（權重 / 狀態輪流用好幾份，合計超過 L2，接近 decode 的情況），
// 量 graph 重播的時間，換算成每次 µs。兩欄：一般 graph、graph + PDL（programmatic stream serialization）。
// 另外量 PLE 的 CPU 查表（真實的 GGUF 表：--ple <GGUF 檔> <表的位移> <列數> [格式 30 = BF16（預設）/ 8 = Q8_0]）。
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <fcntl.h>
#include <functional>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <vector>
#include "kops.h"

#define CK(x)                                                                                                         \
    do {                                                                                                              \
        cudaError_t e_ = (x);                                                                                         \
        if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } \
    } while (0)
#define KK(x)                                                                                              \
    do {                                                                                                   \
        int e_ = (x);                                                                                      \
        if (e_) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, kops_err_str(e_)); exit(1); } \
    } while (0)

static cudaStream_t S;
static size_t g_alloc = 0;
static const size_t ALLOC_MAX = (size_t)28 << 30; // 一個程序 ≤ 30 GB

__global__ void k_fill(uint32_t *p, size_t n, uint32_t seed, int kind) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t x = (uint32_t)i * 2654435761u ^ seed;
        x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15;
        const float f = ((x & 0xffff) / 65536.0f - 0.5f) * 0.2f, f2 = ((x >> 16) / 65536.0f - 0.5f) * 0.2f;
        if (kind == 0) p[i] = __float_as_uint(f * 10);                                       // float
        else if (kind == 1) p[i] = (__float_as_uint(f) >> 16) | (__float_as_uint(f2) & 0xffff0000u); // 2 × BF16
        else p[i] = (uint32_t)__half_as_ushort(__float2half(f * 10)) | ((uint32_t)__half_as_ushort(__float2half(f2 * 10)) << 16); // 2 × FP16
    }
}
// kind：0 = float、1 = BF16、2 = FP16、3 = 0
static void *dalloc(size_t bytes, int kind = 0, uint32_t seed = 1) {
    bytes = (bytes + 255) / 256 * 256;
    g_alloc += bytes;
    if (g_alloc > ALLOC_MAX) { fprintf(stderr, "超過 %zu GB\n", ALLOC_MAX >> 30); exit(1); }
    void *p;
    CK(cudaMalloc(&p, bytes));
    if (kind == 3) CK(cudaMemset(p, 0, bytes));
    else k_fill<<<512, 256>>>((uint32_t *)p, bytes / 4, seed * 7919u, kind);
    return p;
}
// 分頁的 KV（一層：頁連續放，頁表另外一塊）；回傳的 cap 是 64 的倍數
static kops_kv kv_alloc(int cap, uint32_t seed, void **base, void **ptb) {
    const int npt = (cap + KOPS_KV_PAGE - 1) / KOPS_KV_PAGE;
    char *p = (char *)dalloc((size_t)npt * KOPS_KV_LBYTES, 2, seed);
    std::vector<uint64_t> h(npt);
    for (int i = 0; i < npt; i++) h[i] = (uint64_t)(uintptr_t)(p + (size_t)i * KOPS_KV_LBYTES);
    uint64_t *pt = (uint64_t *)dalloc((size_t)npt * 8, 3);
    CK(cudaMemcpy(pt, h.data(), (size_t)npt * 8, cudaMemcpyHostToDevice));
    *base = p;
    *ptb = pt;
    return kops_kv{pt, 0, npt * KOPS_KV_PAGE};
}
// 輪流用幾份：合計至少 96 MB（L2 24 MB），最多 maxc 份
static int ncopy(size_t bytes, int maxc = 24) {
    size_t n = ((size_t)96 << 20) / (bytes ? bytes : 1) + 1;
    return (int)(n < 1 ? 1 : n > (size_t)maxc ? maxc : n);
}

static double time_graph(std::function<void(int)> op, int rep) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal));
    for (int r = 0; r < rep; r++) op(r);
    CK(cudaStreamEndCapture(S, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int w = 0; w < 2; w++) CK(cudaGraphLaunch(ge, S));
    const int L = 10;
    CK(cudaEventRecord(a, S));
    for (int i = 0; i < L; i++) CK(cudaGraphLaunch(ge, S));
    CK(cudaEventRecord(b, S));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return ms * 1e3 / (L * rep);
}

struct row { std::string name; int nb; double us[2]; double mb; };
static std::vector<row> rows;
// op(copy)：送一次；bytes：一次大約讀寫多少（算 GB/s 用）
static void bench(const char *name, int nb, size_t bytes, int nc, std::function<void(int)> op) {
    row r{name, nb, {0, 0}, bytes / 1e6};
    const int rep = 48;
    for (int p = 0; p < 2; p++) {
        kops_set_pdl(p == 1);
        r.us[p] = time_graph([&](int i) { op(i % nc); }, rep);
    }
    kops_set_pdl(false);
    rows.push_back(r);
    printf("%-34s nb=%d  %8.2f µs  %8.2f µs (PDL)  %7.1f GB/s\n", name, nb, r.us[0], r.us[1], bytes / (r.us[0] * 1e3));
    fflush(stdout);
}

__global__ void k_done(volatile uint32_t *p, const uint32_t *seq) { *p = *seq; __threadfence_system(); }
static double now_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    CK(cudaStreamCreateWithFlags(&S, cudaStreamNonBlocking));
    const char *only = getenv("KOPS_BENCH_ONLY");
    auto want = [&](const char *n) { return !only || strstr(only, n); };
    const int D = KOPS_D, HCD = KOPS_HCD;
    // 共用的 activation
    float *h = (float *)dalloc((size_t)8 * HCD * 4), *out = (float *)dalloc((size_t)8 * D * 4), *x = (float *)dalloc((size_t)8 * D * 4);
    float *inj0 = (float *)dalloc(8 * 16 * 4), *inj1 = (float *)dalloc(8 * 16 * 4), *pd = (float *)dalloc((size_t)8 * 4 * KOPS_HC_PDS * 4);
    std::vector<int> nbs = {1, 8};

    if (want("embed")) {
        const size_t rb = (size_t)D * 2;
        uint8_t *W = (uint8_t *)dalloc(rb * 4096);
        int32_t *tok = (int32_t *)dalloc(64, 3);
        for (int nb : nbs) bench("embed BF16", nb, nb * (rb + HCD * 4), 1, [&](int) { KK(kops_embed(S, nb, KOPS_BF16, W, tok, 4, h, HCD)); });
    }
    if (want("hc")) {
        const size_t wb = (size_t)2 * KOPS_LR * HCD * 2 + 4 * HCD * 2 + HCD * 4;
        const int nc = ncopy(wb);
        std::vector<kops_hc_w> W(nc), M(nc);
        for (int c = 0; c < nc; c++) {
            W[c].norm = (float *)dalloc(HCD * 4);
            W[c].down = (uint16_t *)dalloc((size_t)KOPS_LR * HCD * 2, 1, c);
            W[c].up = (uint16_t *)dalloc((size_t)KOPS_LR * HCD * 2, 1, c + 100);
            W[c].inject = (uint16_t *)dalloc((size_t)4 * HCD * 2, 1, c + 200);
            M[c] = W[c];
            M[c].inject = nullptr;
        }
        for (int nb : nbs) {
            bench("hc (down + up, inject)", nb, wb + nb * HCD * 8, nc,
                  [&](int c) { KK(kops_hc(S, nb, &W[c], 1, h, out, (c & 1) ? inj1 : inj0, (c & 1) ? inj0 : inj1, x, pd)); });
        }
        bench("hc mixer (no inject)", 1, wb, nc, [&](int c) { KK(kops_hc(S, 1, &M[c], 1, h, out, inj0, inj1, x, pd)); });
        bench("resid", 1, HCD * 8, 1, [&](int) { KK(kops_resid(S, 1, h, out, inj0)); });
    }
    if (want("norm")) {
        float *w = (float *)dalloc(HCD * 4);
        bench("rmsnorm 4×D", 1, HCD * 12, 1, [&](int) { KK(kops_rmsnorm(S, 4, D, h, x, kops_w{w, KOPS_F32}, 4)); });
        bench("silu_mul 512", 1, 512 * 12, 1, [&](int) { KK(kops_silu_mul(S, 512, h, h + 512, x)); });
    }
    if (want("mv")) {
        struct { const char *name; int n0, n1; } sh[3] = {{"bf16_mv ssm_beta+alpha 2×VH", KOPS_LIN_VH, KOPS_LIN_VH}, {"bf16_mv indexer q+k 512+128", 512, 128},
                                                         {"bf16_mv ple key+value HCD+D", KOPS_HCD, KOPS_D}};
        float *y = (float *)dalloc((size_t)8 * 16384 * 4);
        for (auto &s : sh) {
            const size_t wb = (size_t)(s.n0 + s.n1) * D * 2;
            const int nc = ncopy(wb);
            std::vector<uint16_t *> W(nc);
            for (int c = 0; c < nc; c++) W[c] = (uint16_t *)dalloc(wb, 1, c);
            for (int nb : nbs) {
                bench(s.name, nb, wb, nc, [&](int c) {
                    kops_mv m[2] = {{W[c], s.n0, y, s.n0 + s.n1}, {W[c] + (size_t)s.n0 * D, s.n1, y + s.n0, s.n0 + s.n1}};
                    KK(kops_bf16_mv(S, nb, 2, m, D, x, D));
                });
            }
        }
    }
    if (want("gdn")) {
        constexpr int QKV = KOPS_LIN_QKV, VH = KOPS_LIN_VH, LZ = KOPS_LIN_Z;
        const size_t sb = (size_t)VH * 128 * 128 * 4;
        const int nc = 30; // 30 層各自的狀態
        std::vector<float *> St(nc), cst(nc);
        for (int c = 0; c < nc; c++) { St[c] = (float *)dalloc(sb, 3); cst[c] = (float *)dalloc(3 * QKV * 4, 3); }
        float *qkv = (float *)dalloc((size_t)8 * QKV * 4), *ab = (float *)dalloc(8 * 2 * VH * 4), *z = (float *)dalloc((size_t)8 * LZ * 4);
        float *cw = (float *)dalloc(QKV * 16), *An = (float *)dalloc(VH * 4), *dtb = (float *)dalloc(VH * 4), *nw = (float *)dalloc(128 * 4);
        float *cv = (float *)dalloc((size_t)8 * QKV * 4), *gab = (float *)dalloc(8 * 2 * VH * 4), *gy = (float *)dalloc((size_t)8 * LZ * 4);
        CK(cudaMemset(An, 0, VH * 4)); // 衰減 1：狀態不會爆
        for (int nb : nbs) {
            bench("gdn_in (conv + la/β)", nb, QKV * 4 * 8 + nb * QKV * 8, nc,
                  [&](int c) { KK(kops_gdn_in(S, nb, qkv, ab + VH, ab, 2 * VH, kops_w{cw, KOPS_F32}, cst[c], An, kops_w{dtb, KOPS_F32}, cv, gab, nullptr, nullptr, 0)); });
            bench("gdn_step (state + normgate)", nb, 2 * sb, nc,
                  [&](int c) { KK(kops_gdn_step(S, nb, cv, gab, St[c], z, kops_w{nw, KOPS_F32}, gy, nullptr, nullptr, 0, 1, nullptr)); });
            // 推測解碼：驗證（defer，先重放 8 步再寫回）與驗證後第一次 decode（重放 8 步）
            {
                static float *pend = nullptr;
                static kops_spec *sp = nullptr;
                if (!pend) {
                    pend = (float *)dalloc((size_t)2 * KOPS_GDN_PEND * 4, 3);
                    sp = (kops_spec *)dalloc(sizeof(kops_spec), 3);
                    const kops_spec h = {8, 0, {0, 0}};
                    CK(cudaMemcpy(sp, &h, sizeof h, cudaMemcpyHostToDevice));
                }
                bench(nb > 1 ? "gdn_step verify (replay 8 + defer)" : "gdn_step decode after verify (replay 8)", nb, 2 * sb, nc,
                      [&](int c) { KK(kops_gdn_step(S, nb, cv, gab, St[c], z, kops_w{nw, KOPS_F32}, gy, sp, pend, nb > 1, 1, nullptr)); });
            }
        }
    }
    if (want("attn")) {
        const int ctxs[] = {1024, 2048, 8192, 32768, 131072};
        constexpr int QG = 2 * KOPS_QH * KOPS_HDIM, QY = KOPS_QH * KOPS_HDIM;
        float *qg = (float *)dalloc((size_t)8 * QG * 4), *kin = (float *)dalloc(8 * 512 * 4), *vin = (float *)dalloc(8 * 512 * 4);
        float *iqk = (float *)dalloc(8 * 640 * 4), *q = (float *)dalloc((size_t)8 * QY * 4), *iq = (float *)dalloc(8 * 512 * 4);
        float *nrm = (float *)dalloc(256 * 4);
        float *part = (float *)dalloc((size_t)8 * KOPS_ATT_NCH * KOPS_QH * KOPS_ATT_PST * 4), *y = (float *)dalloc((size_t)8 * QY * 4);
        uint32_t *sel = (uint32_t *)dalloc(8 * 512 * 4, 3);
        int32_t *pos = (int32_t *)dalloc(4, 3);
        kops_w wn = {nrm, KOPS_F32};
        for (int ctx : ctxs) {
            const int cap = (ctx + 16 + KOPS_KV_PAGE - 1) / KOPS_KV_PAGE * KOPS_KV_PAGE;
            const size_t kvb = (size_t)cap / KOPS_KV_PAGE * KOPS_KV_LBYTES;
            const int nc = ctx >= 32768 ? 2 : ncopy(kvb, 12);
            std::vector<kops_kv> kv(nc);
            std::vector<void *> kvp(nc), ptp(nc);
            for (int c = 0; c < nc; c++) kv[c] = kv_alloc(cap, c, &kvp[c], &ptp[c]);
            const int smax = cap / 4 + 1;
            float *score = (float *)dalloc((size_t)8 * smax * 4);
            void *aws = dalloc(kops_attn_ws_bytes(cap), 3);
            for (int nb : nbs) {
                const int p0 = ctx - nb; // 最後一個 token 在 ctx − 1
                CK(cudaMemcpy(pos, &p0, 4, cudaMemcpyHostToDevice));
                char nm[96];
                if (ctx == 1024) {
                    snprintf(nm, sizeof nm, "attn_prep");
                    bench(nm, nb, 0, nc, [&](int c) { KK(kops_attn_prep(S, nb, pos, qg, kin, vin, iqk, wn, wn, wn, wn, &kv[c], q, iq)); });
                }
                const bool sp = ctx > KOPS_DENSE_MAX;
                const size_t ntok = sp ? 2048 : ctx;
                if (sp) {
                    snprintf(nm, sizeof nm, "qsa_select ctx=%dK", ctx / 1024);
                    bench(nm, nb, (size_t)(ctx / 4) * 256 + nb * (ctx / 4) * 4, nc,
                          [&](int c) { KK(kops_qsa_select(S, nb, pos, iq, &kv[c], score, smax, sel)); });
                } else if (ctx == 2048) {
                    snprintf(nm, sizeof nm, "qsa_select ctx≤2K (no-op)");
                    bench(nm, nb, 0, nc, [&](int c) { KK(kops_qsa_select(S, nb, pos, iq, &kv[c], score, smax, sel)); });
                }
                if (sp) { // 選一組合法的區塊：先真的跑一次選取
                    KK(kops_qsa_select(S, nb, pos, iq, &kv[0], score, smax, sel));
                    CK(cudaStreamSynchronize(S));
                }
                snprintf(nm, sizeof nm, "attn %s ctx=%dK", sp ? "QSA" : "dense", ctx / 1024);
                bench(nm, nb, ntok * 2 * 256 * 2 * 2 / (sp ? 1 : 1), nc,
                      [&](int c) { KK(kops_attn(S, nb, pos, q, &kv[c], sel, 0, qg, part, aws, y, 1, nullptr)); });
                if (sp && ctx <= 32768) {
                    snprintf(nm, sizeof nm, "attn dense_only ctx=%dK", ctx / 1024);
                    bench(nm, nb, (size_t)ctx * 2 * 256 * 2 * 2, nc, [&](int c) { KK(kops_attn(S, nb, pos, q, &kv[c], sel, 1, qg, part, aws, y, 1, nullptr)); });
                }
            }
            for (int c = 0; c < nc; c++) {
                CK(cudaFree(kvp[c])); CK(cudaFree(ptp[c]));
                g_alloc -= (kvb + 255) / 256 * 256 + ((size_t)cap / KOPS_KV_PAGE * 8 + 255) / 256 * 256;
            }
            CK(cudaFree(score));
            CK(cudaFree(aws));
        }
    }
    if (want("router")) {
        constexpr int E = KOPS_E, K = KOPS_TOPK;
        const size_t wb = (size_t)(E + 1) * D * 4; // F32
        const int nc = ncopy(wb);
        std::vector<float *> W(nc);
        for (int c = 0; c < nc; c++) W[c] = (float *)dalloc(wb, 0, c);
        float *lg = (float *)dalloc(8 * (E + 1) * 4), *wts = (float *)dalloc(8 * (K + 1) * 4);
        int32_t *ids = (int32_t *)dalloc(8 * K * 4);
        kops_moe_sel *ms = (kops_moe_sel *)dalloc(sizeof(kops_moe_sel));
        float *Pe = (float *)dalloc((size_t)8 * K * D * 4), *cmb = (float *)dalloc((size_t)8 * D * 4);
        for (int nb : nbs) bench("moe_combine", nb, (size_t)nb * (K + 1) * D * 4, 1, [&](int) { KK(kops_moe_combine(S, nb, Pe, x, wts, cmb)); });
        for (int nb : nbs)
            bench("router F32 (logits + top-k)", nb, wb, nc, [&](int c) {
                KK(kops_router(S, nb, kops_w{W[c], KOPS_F32}, kops_w{W[c] + (size_t)E * D, KOPS_F32}, x, lg, ids, wts, nullptr, nullptr, nb > 1 ? ms : nullptr));
            });
    }
    if (want("lm")) {
        const size_t lb = (size_t)KOPS_VOCAB * 4;
        float *lg = (float *)dalloc(lb * 8);
        void *ws = dalloc(kops_lm_ws_bytes(8), 3);
        int32_t *am = (int32_t *)dalloc(64), *ti = (int32_t *)dalloc(8 * 64 * 4);
        float *tv = (float *)dalloc(8 * 64 * 4);
        {
            void *sws = dalloc(kops_spec_ws_bytes(), 3);
            kops_spec *sp = (kops_spec *)dalloc(sizeof(kops_spec), 3);
            int32_t *dr = (int32_t *)dalloc(64, 3), *so = (int32_t *)dalloc(64, 3);
            uint64_t *rng = (uint64_t *)dalloc(8, 3);
            bench("spec_accept greedy nd=7", 8, 8 * lb, 1, [&](int) { KK(kops_spec_accept(S, 7, lg, KOPS_VOCAB, KOPS_VOCAB, dr, kops_gen{0, 1, 0}, rng, sp, so, nullptr, nullptr, sws)); });
            bench("spec_accept sample nd=7 top_k=20", 8, 8 * lb, 1, [&](int) { KK(kops_spec_accept(S, 7, lg, KOPS_VOCAB, KOPS_VOCAB, dr, kops_gen{0.8f, 0.95f, 20}, rng, sp, so, nullptr, nullptr, sws)); });
            bench("spec_accept sample nd=7 top_k=256", 8, 8 * lb, 1, [&](int) { KK(kops_spec_accept(S, 7, lg, KOPS_VOCAB, KOPS_VOCAB, dr, kops_gen{0.8f, 0.95f, 0}, rng, sp, so, nullptr, nullptr, sws)); });
        }
        for (int nb : nbs) {
            bench("argmax 248320", nb, nb * lb, 1, [&](int) { KK(kops_argmax(S, nb, lg, KOPS_VOCAB, KOPS_VOCAB, am, ws)); });
            bench("topk k=64 248320", nb, nb * lb, 1, [&](int) { KK(kops_topk(S, nb, lg, KOPS_VOCAB, KOPS_VOCAB, 64, ti, tv, ws)); });
        }
        { // kops_sample（單路 decode 迴圈與並發 decode 共用，含非有限值檢查）：每列讀一次 logits（下限 nb × 0.99 MB ÷ 頻寬）；兩份輪流（72 列合計超過 L2）
            const int NB = 72;
            float *sl = (float *)dalloc(lb * NB * 2);
            void *sws = dalloc(kops_sample_ws_bytes(NB), 3);
            int32_t *so = (int32_t *)dalloc(NB * 8, 3); // token [NB]、非有限值旗標 [NB]
            kops_samp *sp[2];
            for (int c = 0; c < 2; c++) {
                std::vector<kops_samp> h(NB, kops_samp{c ? kops_gen{0.7f, 0.95f, 20} : kops_gen{0, 1, 0}, 1});
                sp[c] = (kops_samp *)dalloc(NB * sizeof(kops_samp), 3);
                CK(cudaMemcpy(sp[c], h.data(), NB * sizeof(kops_samp), cudaMemcpyHostToDevice));
            }
            for (int nb : {1, 8, 16, 32, 64, 72})
                for (int c = 0; c < 2; c++)
                    bench(c ? "sample T=0.7 top_k=20" : "sample greedy", nb, nb * lb, 2,
                          [&](int i) { KK(kops_sample(S, nb, sl + (size_t)i * NB * KOPS_VOCAB, KOPS_VOCAB, KOPS_VOCAB, sp[c], so, so + NB, sws)); });
        }
    }
    if (want("ple")) {
        float *key = (float *)dalloc((size_t)8 * HCD * 4), *val = (float *)dalloc((size_t)8 * D * 4), *nw = (float *)dalloc(HCD * 4);
        float *cw = (float *)dalloc(HCD * 16), *st = (float *)dalloc((size_t)9 * HCD * 4, 3);
        kops_w w = {nw, KOPS_F32};
        for (int nb : nbs)
            bench("ple (norms + gate + conv)", nb, (size_t)HCD * 4 * (9 * 2 + 4 * nb), 1,
                  [&](int) { KK(kops_ple(S, nb, h, key, val, w, w, w, kops_w{cw, KOPS_F32}, st, nullptr, nullptr, 0)); });
        {
            float *pend = (float *)dalloc((size_t)2 * KOPS_PLE_PEND * 4, 3);
            kops_spec *sp = (kops_spec *)dalloc(sizeof(kops_spec), 3);
            const kops_spec hs = {8, 0, {0, 0}};
            CK(cudaMemcpy(sp, &hs, sizeof hs, cudaMemcpyHostToDevice));
            bench("ple verify (replay 8 + defer)", 8, (size_t)HCD * 4 * (9 * 2 + 4 * 8), 1,
                  [&](int) { KK(kops_ple(S, 8, h, key, val, w, w, w, kops_w{cw, KOPS_F32}, st, sp, pend, 1)); });
            // GPU 查表：表在 pinned host 記憶體（256 MB 的假表，列號落在表內）
            const size_t rowb = kops_ple_rowb(KOPS_BF16, KOPS_PLE_DIM);
            const uint64_t nrows = ((size_t)256 << 20) / rowb;
            uint8_t *tab;
            CK(cudaMallocHost(&tab, nrows * rowb));
            memset(tab, 0x11, nrows * rowb);
            kops_ple_tab t = {};
            t.tab = tab; t.nrows = nrows; t.eos = 248044; t.fmt = KOPS_BF16; t.dim = KOPS_PLE_DIM;
            t.mult[0] = 23703573157769LL; t.mult[1] = 20109073645365LL; t.mult[2] = 8052911324071LL;
            for (int i = 0; i < 16; i++) { t.size[i] = (int64_t)(nrows / 16) - 1; t.off[i] = (int64_t)(nrows / 16) * i; }
            int32_t *hist = (int32_t *)dalloc(4096 * 4, 3), *pos = (int32_t *)dalloc(4, 3);
            for (int nb : nbs) bench("ple_gather_gpu (pinned BF16 table)", nb, (size_t)nb * (16 * rowb + D * 4), 1,
                                     [&](int) { KK(kops_ple_gather_gpu(S, nb, &t, hist, pos, key)); });
        }
        uint32_t *flag, *seq = (uint32_t *)dalloc(4, 3);
        CK(cudaMallocHost(&flag, 64));
        *flag = 0x7fffffff; // 永遠滿足：只量 kernel 本身
        bench("ple_wait (flag ready)", 1, 0, 1, [&](int) { KK(kops_ple_wait(S, flag, seq, 1000)); });
    }
    // ---- PLE CPU 查表（真實的表）
    if (argc >= 5 && !strcmp(argv[1], "--ple")) {
        int fd = open(argv[2], O_RDONLY);
        struct stat sb;
        if (fd < 0 || fstat(fd, &sb)) { fprintf(stderr, "開不了 %s\n", argv[2]); return 1; }
        const uint8_t *map = (const uint8_t *)mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
        kops_ple_tab t = {};
        t.tab = map + atoll(argv[3]);
        t.nrows = strtoull(argv[4], nullptr, 10);
        t.eos = 248044;
        t.fmt = argc >= 6 ? atoi(argv[5]) : KOPS_BF16;
        t.dim = KOPS_PLE_DIM;
        const int64_t mult[3] = {23703573157769LL, 20109073645365LL, 8052911324071LL};
        for (int i = 0; i < 3; i++) t.mult[i] = mult[i];
        int64_t acc = 0;
        const int64_t sz[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                                10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339}; // Qwen4 的 head_vocab_sizes
        for (int i = 0; i < 16; i++) { t.size[i] = sz[i]; t.off[i] = acc; acc += sz[i]; }
        uint32_t *flag;
        float *e;
        CK(cudaMallocHost(&flag, 64));
        CK(cudaMallocHost(&e, (size_t)64 * D * 4));
        std::vector<int32_t> tk(4096);
        srand(7);
        for (auto &v : tk) v = rand() % 248320;
        for (int nth : {1, 2, 4, 8}) {
            kops_ple_cpu *c = kops_ple_cpu_new(&t, nth, flag);
            if (!c) { fprintf(stderr, "kops_ple_cpu_new 失敗\n"); return 1; }
            // 同一組 token 兩次：第一次可能缺頁（冷），第二次在 page cache（熱）
            for (int pass = 0; pass < 2; pass++) {
                const int base = 2 + (nth * 97) % 3000, N = 64;
                double t0 = now_s();
                for (int i = 0; i < N; i++) kops_ple_gather(c, tk.data(), base + i, 1, e);
                double sync_us = (now_s() - t0) * 1e6 / N;
                t0 = now_s();
                double lat = 0;
                for (int i = 0; i < N; i++) {
                    const double a = now_s();
                    const uint32_t s = kops_ple_submit(c, tk.data(), base + i, 1, e);
                    while (__atomic_load_n(flag, __ATOMIC_ACQUIRE) != s) {}
                    lat += now_s() - a;
                }
                printf("ple_cpu gather nthreads=%d %s：同步 %.1f µs / token、submit → flag %.1f µs / token\n", nth, pass ? "熱" : "冷?", sync_us,
                       lat * 1e6 / N);
            }
            // 端到端：GPU 先在 graph 裡等（kops_ple_wait），CPU submit → 查表 → flag → GPU 看到 → GPU 寫回 pinned 的 done（CPU 看到為止）
            {
                uint32_t *seq = (uint32_t *)dalloc(4, 3), *done;
                CK(cudaMallocHost(&done, 64));
                *done = 0;
                const uint32_t cur = *flag;
                CK(cudaMemcpy(seq, &cur, 4, cudaMemcpyHostToDevice));
                cudaGraph_t g;
                cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal));
                KK(kops_ple_wait(S, flag, seq, 1000000));
                k_done<<<1, 1, 0, S>>>(done, seq);
                CK(cudaStreamEndCapture(S, &g));
                CK(cudaGraphInstantiate(&ge, g, 0));
                for (int inl = 0; inl < 2; inl++) {
                double lat = 0;
                const int N = 64, base = 2 + (nth * 97) % 3000; // 與上面熱的那輪同一組 token（只量同步的路徑，不量缺頁）
                for (int i = 0; i < N; i++) {
                    CK(cudaGraphLaunch(ge, S));
                    usleep(300);
                    const double a = now_s();
                    uint32_t s2;
                    if (inl) { kops_ple_gather(c, tk.data(), base + i, 1, e); s2 = *flag; }
                    else s2 = kops_ple_submit(c, tk.data(), base + i, 1, e);
                    while (__atomic_load_n(done, __ATOMIC_ACQUIRE) != s2) {}
                    lat += now_s() - a;
                    CK(cudaStreamSynchronize(S));
                }
                printf("ple_cpu nthreads=%d 端到端（%s → GPU 等到 → CPU 看到 GPU 的回寫）%.1f µs / token\n", nth,
                       inl ? "呼叫端 gather" : "submit 背景", lat * 1e6 / N);
                }
                CK(cudaGraphExecDestroy(ge));
                CK(cudaGraphDestroy(g));
            }
            kops_ple_cpu_free(c);
        }
    }
    printf("\n| op | nb | µs (graph) | µs (graph + PDL) | MB / call |\n|---|---|---|---|---|\n");
    for (auto &r : rows) printf("| %s | %d | %.2f | %.2f | %.2f |\n", r.name.c_str(), r.nb, r.us[0], r.us[1], r.mb);
    return 0;
}
