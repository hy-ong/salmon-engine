// kops 的測試執行器：從目錄讀輸入（numpy 寫的 .bin），跑 kernel，把輸出寫回目錄，給 tests/kops/kops_check.py 比對。
// 用法：kops_run <op> <目錄> [參數…]；每個 op 的檔案見下面各段（與 kops_check.py 對應）。
// 所有 kernel 都先在 CUDA Graph 裡 capture 一次再重播（確認可以放進 graph），步驟之間的位置從裝置記憶體讀。
#include <cuda_runtime.h>
#include <fcntl.h>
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

static std::string D;
static void die(const char *m) { fprintf(stderr, "kops_run：%s\n", m); exit(1); }
#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } \
    } while (0)
#define KK(x)                                                                                    \
    do {                                                                                         \
        int e_ = (x);                                                                            \
        if (e_) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, kops_err_str(e_)); exit(1); } \
    } while (0)

static std::vector<char> rdf(const char *name, bool must = true) {
    std::string p = D + "/" + name;
    FILE *f = fopen(p.c_str(), "rb");
    if (!f) { if (must) { fprintf(stderr, "缺 %s\n", p.c_str()); exit(1); } return {}; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> v(n);
    if (n && fread(v.data(), 1, n, f) != (size_t)n) die("讀檔失敗");
    fclose(f);
    return v;
}
static bool has(const char *name) { return access((D + "/" + name).c_str(), F_OK) == 0; }
// 讀檔並上傳到 GPU；pad：多配置幾個位元組（歸零）
template <typename T = void> static T *up(const char *name, size_t *nbytes = nullptr, size_t pad = 0) {
    auto v = rdf(name);
    void *d;
    CK(cudaMalloc(&d, v.size() + pad + 16));
    CK(cudaMemset(d, 0, v.size() + pad + 16));
    CK(cudaMemcpy(d, v.data(), v.size(), cudaMemcpyHostToDevice));
    if (nbytes) *nbytes = v.size();
    return (T *)d;
}
template <typename T = void> static T *dz(size_t n) {
    void *d;
    CK(cudaMalloc(&d, n + 16));
    CK(cudaMemset(d, 0, n + 16));
    return (T *)d;
}
static void dn(const char *name, const void *d, size_t n) {
    std::vector<char> v(n);
    CK(cudaMemcpy(v.data(), d, n, cudaMemcpyDeviceToHost));
    FILE *f = fopen((D + "/" + name).c_str(), "wb");
    if (!f || fwrite(v.data(), 1, n, f) != n) die("寫檔失敗");
    fclose(f);
}
static void dn_append(const char *name, const void *d, size_t n) {
    std::vector<char> v(n);
    CK(cudaMemcpy(v.data(), d, n, cudaMemcpyDeviceToHost));
    FILE *f = fopen((D + "/" + name).c_str(), "ab");
    if (!f || fwrite(v.data(), 1, n, f) != n) die("寫檔失敗");
    fclose(f);
}
// 小權重：檔名 <name>.f32 / .bf16 / .f16 之一
static kops_w upw(const char *name) {
    const char *ext[3] = {".f32", ".bf16", ".f16"};
    const int dt[3] = {KOPS_F32, KOPS_BF16, KOPS_F16};
    for (int i = 0; i < 3; i++) {
        std::string n = std::string(name) + ext[i];
        if (has(n.c_str())) return kops_w{up(n.c_str()), dt[i]};
    }
    fprintf(stderr, "缺權重 %s\n", name);
    exit(1);
}

static cudaStream_t S;
// 把 fn 送的 kernel capture 成 graph 再重播一次
template <class F> static void graph_run(F fn) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal));
    fn();
    CK(cudaStreamEndCapture(S, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    CK(cudaGraphLaunch(ge, S));
    CK(cudaStreamSynchronize(S));
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
}

// ---------------------------------------------------------------- mv：W.bf16 [N][K]、x.f32 [nb][K] → y.f32 [nb][N]
static void op_mv(int nb, int N, int K) {
    auto W = up<uint16_t>("W.bf16");
    auto x = up<float>("x.f32");
    auto y = dz<float>((size_t)nb * N * 4);
    kops_mv m = {W, N, y, N};
    graph_run([&] { KK(kops_bf16_mv(S, nb, 1, &m, K, x, K)); });
    dn("y.f32", y, (size_t)nb * N * 4);
}

// ---------------------------------------------------------------- rmsnorm：x.f32 [rows][dim]、w → y.f32
static void op_rmsnorm(int rows, int dim, int wrows) {
    auto x = up<float>("x.f32");
    kops_w w = upw("w");
    auto y = dz<float>((size_t)rows * dim * 4);
    graph_run([&] { KK(kops_rmsnorm(S, rows, dim, x, y, w, wrows)); });
    dn("y.f32", y, (size_t)rows * dim * 4);
}

// ---------------------------------------------------------------- fwht：x.f32 [rows][n] → y.f32（另一個 buffer）、yi.f32（就地）；
// g.f32 / u.f32 [rows][n] → ys.f32 = FWHT(silu(g)·u)
static void op_fwht(int rows, int n) {
    const size_t nb = (size_t)rows * n * 4;
    auto x = up<float>("x.f32");
    auto y = dz<float>(nb);
    auto xi = up<float>("x.f32");
    auto g = up<float>("g.f32");
    auto u = up<float>("u.f32");
    auto ys = dz<float>(nb);
    graph_run([&] {
        KK(kops_fwht128(S, rows, n, x, y));
        KK(kops_fwht128(S, rows, n, xi, xi));
        KK(kops_silu_mul_fwht(S, rows, n, g, u, ys, NULL));
    });
    dn("y.f32", y, nb);
    dn("yi.f32", xi, nb);
    dn("ys.f32", ys, nb);
}

// ---------------------------------------------------------------- embed：W.raw（只含用到的列）、tok.i32 [nb] → h.f32 [nb][HC·D]
static void op_embed(int nb, int fmt) {
    auto W = up("W.raw");
    auto tok = up<int32_t>("tok.i32");
    auto h = dz<float>((size_t)nb * KOPS_HCD * 4);
    graph_run([&] { KK(kops_embed(S, nb, fmt, W, tok, KOPS_HC, h, KOPS_HCD)); });
    dn("h.f32", h, (size_t)nb * KOPS_HCD * 4);
}

// ---------------------------------------------------------------- hc：h、out、inj、norm.f32、down / up / inject.bf16 → x、h_out、injo
static void op_hc(int nb, int apply) {
    kops_hc_w w;
    w.norm = up<float>("norm.f32");
    w.down = up<uint16_t>("down.bf16");
    w.up = up<uint16_t>("up.bf16");
    w.inject = has("inject.bf16") ? up<uint16_t>("inject.bf16") : nullptr;
    auto h = up<float>("h.f32");
    auto out = up<float>("out.f32");
    auto inj = up<float>("inj.f32");
    auto injo = dz<float>(nb * 16 * 4);
    auto x = dz<float>((size_t)nb * KOPS_D * 4);
    auto pd = dz<float>((size_t)nb * KOPS_HC * KOPS_HC_PDS * 4);
    graph_run([&] { KK(kops_hc(S, nb, &w, apply, h, out, inj, injo, x, pd)); });
    dn("x.f32", x, (size_t)nb * KOPS_D * 4);
    dn("h_out.f32", h, (size_t)nb * KOPS_HCD * 4);
    dn("injo.f32", injo, nb * 16 * 4);
    // resid 單獨測：從原本的 h 起
    auto h2 = up<float>("h.f32");
    graph_run([&] { KK(kops_resid(S, nb, h2, out, inj)); });
    dn("h_resid.f32", h2, (size_t)nb * KOPS_HCD * 4);
}

// ---------------------------------------------------------------- hcmid：t.f32 [nb][ldt]、raw.f32 [nb][ldraw] → trot.f32 [nb][LR]、inj_out.f32 [nb][HC][HC]（inject = 1 時）
static void op_hcmid(int nb, int ldt, int ldraw, int inject) {
    auto t = up<float>("t.f32");
    auto raw = up<float>("raw.f32");
    auto trot = dz<float>((size_t)nb * KOPS_LR * 4);
    auto inj = dz<float>((size_t)nb * KOPS_HC * KOPS_HC * 4);
    CK(cudaMemset(inj, 0xff, (size_t)nb * KOPS_HC * KOPS_HC * 4)); // 確認每一格都有寫
    graph_run([&] { KK(kops_hc_mid(S, nb, t, ldt, inject ? raw : nullptr, ldraw, trot, inject ? inj : nullptr)); });
    dn("trot.f32", trot, (size_t)nb * KOPS_LR * 4);
    if (inject) dn("inj_out.f32", inj, (size_t)nb * KOPS_HC * KOPS_HC * 4);
}
// hcmix：hn.f32、u.f32 [nb][HCD] → x.f32、xr.f32 [nb][D]（另跑一次只要 xr → xr2.f32）
static void op_hcmix(int nb) {
    auto hn = up<float>("hn.f32");
    auto u = up<float>("u.f32");
    auto x = dz<float>((size_t)nb * KOPS_D * 4);
    auto xr = dz<float>((size_t)nb * KOPS_D * 4);
    auto xr2 = dz<float>((size_t)nb * KOPS_D * 4);
    graph_run([&] {
        KK(kops_hc_mix(S, nb, hn, u, x, xr));
        KK(kops_hc_mix(S, nb, hn, u, nullptr, xr2));
    });
    dn("x.f32", x, (size_t)nb * KOPS_D * 4);
    dn("xr.f32", xr, (size_t)nb * KOPS_D * 4);
    dn("xr2.f32", xr2, (size_t)nb * KOPS_D * 4);
}
// hcg：通用路徑整條（matvec 用 kops_bf16_mv 代替 kq：S8_K 權重先解量化再捨入成 BF16）。
// h、out、inj、norm.f32（= 1 + hc_norm）、down.bf16 [LR][HCD]、inject.bf16 [HC][HCD]（inject = 1 時）、up.bf16 [HCD][LR]
// → x、xr、h_out、injo（有 inject 時）。down 與 inject 的輸出寫進同一個 buffer 的相鄰位置（lo [nb][LR + HC]）
static void op_hcg(int nb, int apply, int inject) {
    auto norm = up<float>("norm.f32");
    auto wd = up<uint16_t>("down.bf16");
    auto wi = inject ? up<uint16_t>("inject.bf16") : nullptr;
    auto wu = up<uint16_t>("up.bf16");
    auto h = up<float>("h.f32");
    auto out = up<float>("out.f32");
    auto inj = up<float>("inj.f32");
    constexpr int LDLO = KOPS_LR + KOPS_HC;
    auto hn = dz<float>((size_t)nb * KOPS_HCD * 4);
    auto rot = dz<float>((size_t)nb * KOPS_HCD * 4);
    auto lo = dz<float>((size_t)nb * LDLO * 4);
    auto trot = dz<float>((size_t)nb * KOPS_LR * 4);
    auto u = dz<float>((size_t)nb * KOPS_HCD * 4);
    auto x = dz<float>((size_t)nb * KOPS_D * 4);
    auto xr = dz<float>((size_t)nb * KOPS_D * 4);
    const kops_mv m1[2] = {{wd, KOPS_LR, lo, LDLO}, {wi, KOPS_HC, lo + KOPS_LR, LDLO}}, m2 = {wu, KOPS_HCD, u, KOPS_HCD};
    graph_run([&] {
        KK(kops_hc_pre(S, nb, h, apply ? out : nullptr, inj, norm, hn, rot));
        KK(kops_bf16_mv(S, nb, inject ? 2 : 1, m1, KOPS_HCD, rot, KOPS_HCD));
        KK(kops_hc_mid(S, nb, lo, LDLO, inject ? lo + KOPS_LR : nullptr, LDLO, trot, inject ? inj : nullptr)); // inj 已經被 hc_pre 讀完：就地寫新的
        KK(kops_bf16_mv(S, nb, 1, &m2, KOPS_LR, trot, KOPS_LR));
        KK(kops_hc_mix(S, nb, hn, u, x, xr));
    });
    dn("x.f32", x, (size_t)nb * KOPS_D * 4);
    dn("xr.f32", xr, (size_t)nb * KOPS_D * 4);
    dn("h_out.f32", h, (size_t)nb * KOPS_HCD * 4);
    if (inject) dn("injo.f32", inj, (size_t)nb * KOPS_HC * KOPS_HC * 4);
}

// ---------------------------------------------------------------- gdn：T 個 token，每步 nb 個。qkv [T][QKV]、a / b [T][VH]、z [T][Z]、
// conv_w、A_neg.f32、dt_bias、norm_w → gy [T][Z]（rot = 1：FWHT-128 後的）、S.f32（最後）、conv_st.f32（最後）
constexpr int QKV = KOPS_LIN_QKV, VH = KOPS_LIN_VH, LZ = KOPS_LIN_Z;
constexpr size_t SBYTES = (size_t)VH * KOPS_LIN_DK * KOPS_LIN_DV * 4;
static void op_gdn(int T, int nb, int rot) {
    auto qkv = up<float>("qkv.f32");
    auto a = up<float>("a.f32");
    auto b = up<float>("b.f32");
    auto z = up<float>("z.f32");
    kops_w cw = upw("conv_w"), dtb = upw("dt_bias"), nw = upw("norm_w");
    auto An = up<float>("A_neg.f32");
    auto st = dz<float>(3 * QKV * 4);
    auto Sst = dz<float>(SBYTES);
    auto cv = dz<float>((size_t)nb * QKV * 4);
    auto gab = dz<float>(nb * 2 * VH * 4);
    auto gy = dz<float>((size_t)T * LZ * 4);
    // 一個 graph：nb 個 token 一步；輸入位移由裝置上的計數器決定不了（指標固定），所以每步用不同的指標：每步各 capture 一次
    for (int t0 = 0; t0 < T; t0 += nb) {
        graph_run([&] {
            KK(kops_gdn_in(S, nb, qkv + (size_t)t0 * QKV, a + t0 * VH, b + t0 * VH, VH, cw, st, An, dtb, cv, gab, nullptr, nullptr, 0));
            KK(kops_gdn_step(S, nb, cv, gab, Sst, z + (size_t)t0 * LZ, nw, gy + (size_t)t0 * LZ, nullptr, nullptr, 0, rot, nullptr));
        });
    }
    dn("gy.f32", gy, (size_t)T * LZ * 4);
    dn("S.f32", Sst, SBYTES);
    dn("conv_st.f32", st, 3 * QKV * 4);
}

// ---------------------------------------------------------------- attn：T 個 token（每步 nb 個），qg [T][QG]、k / v [T][512]、iqk [T][640]、
// q_norm、k_norm、iq_norm、ik_norm；check.i32：在哪些步驟（第 j 步 = 位置 j·nb … j·nb + nb − 1）之後做 attention
// → 對每個檢查的步驟附加 y.f32 [nb][QH·256]、sel.u32 [nb][512]、yd.f32（dense_only、FWHT-128 後的）
constexpr int QG = 2 * KOPS_QH * KOPS_HDIM, QY = KOPS_QH * KOPS_HDIM;
static void op_attn(int T, int nb, int cap) {
    auto qg = up<float>("qg.f32");
    auto k = up<float>("k.f32");
    auto v = up<float>("v.f32");
    auto iqk = up<float>("iqk.f32");
    kops_w qn = upw("q_norm"), kn = upw("k_norm"), iqn = upw("iq_norm"), ikn = upw("ik_norm");
    auto chk = rdf("check.i32");
    std::vector<int> want((T + nb - 1) / nb, 0);
    for (size_t i = 0; i < chk.size() / 4; i++) {
        int j = ((int *)chk.data())[i];
        if (j >= 0 && j < (int)want.size()) want[j] = 1;
    }
    // 分頁的 KV（一層）：頁故意倒過來放（測頁表）
    const int npt = (cap + KOPS_KV_PAGE - 1) / KOPS_KV_PAGE;
    auto kvm = dz<char>((size_t)npt * KOPS_KV_LBYTES);
    std::vector<uint64_t> pth(npt);
    for (int i = 0; i < npt; i++) pth[i] = (uint64_t)(uintptr_t)(kvm + (size_t)(npt - 1 - i) * KOPS_KV_LBYTES);
    auto ptd = dz<uint64_t>((size_t)npt * 8);
    CK(cudaMemcpy(ptd, pth.data(), (size_t)npt * 8, cudaMemcpyHostToDevice));
    const kops_kv kv = {ptd, 0, npt * KOPS_KV_PAGE};
    auto pos = dz<int32_t>(4);
    auto q = dz<float>((size_t)nb * QY * 4);
    auto iq = dz<float>((size_t)nb * 512 * 4);
    const int smax = cap / 4 + 1;
    auto score = dz<float>((size_t)nb * smax * 4);
    auto sel = dz<uint32_t>((size_t)nb * 512 * 4);
    auto part = dz<float>((size_t)nb * KOPS_ATT_NCH * KOPS_QH * KOPS_ATT_PST * 4);
    auto y = dz<float>((size_t)nb * QY * 4);
    auto aws = dz<uint8_t>(kops_attn_ws_bytes(cap));
    // 每步同一組指標（輸入先複製到固定的 staging）：一個 graph 重播 T / nb 次
    auto sqg = dz<float>((size_t)nb * QG * 4), sk = dz<float>((size_t)nb * 512 * 4), sv = dz<float>((size_t)nb * 512 * 4),
         siqk = dz<float>((size_t)nb * 640 * 4);
    auto mk = [&](bool att, int dense) {
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal));
        KK(kops_attn_prep(S, nb, pos, sqg, sk, sv, siqk, qn, kn, iqn, ikn, &kv, q, iq));
        if (att) {
            KK(kops_qsa_select(S, nb, pos, iq, &kv, score, smax, sel));
            KK(kops_attn(S, nb, pos, q, &kv, sel, dense, sqg, part, aws, y, 0, nullptr));
        }
        CK(cudaStreamEndCapture(S, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaGraphDestroy(g));
        return ge;
    };
    cudaGraphExec_t gp = mk(false, 0), ga = mk(true, 0);
    remove((D + "/y.f32").c_str());
    remove((D + "/yd.f32").c_str());
    remove((D + "/sel.u32").c_str());
    for (int j = 0; j * nb < T; j++) {
        const int p0 = j * nb;
        CK(cudaMemcpyAsync(pos, &p0, 4, cudaMemcpyHostToDevice, S));
        CK(cudaMemcpyAsync(sqg, qg + (size_t)p0 * QG, (size_t)nb * QG * 4, cudaMemcpyDeviceToDevice, S));
        CK(cudaMemcpyAsync(sk, k + (size_t)p0 * 512, (size_t)nb * 512 * 4, cudaMemcpyDeviceToDevice, S));
        CK(cudaMemcpyAsync(sv, v + (size_t)p0 * 512, (size_t)nb * 512 * 4, cudaMemcpyDeviceToDevice, S));
        CK(cudaMemcpyAsync(siqk, iqk + (size_t)p0 * 640, (size_t)nb * 640 * 4, cudaMemcpyDeviceToDevice, S));
        CK(cudaGraphLaunch(want[j] ? ga : gp, S));
        CK(cudaStreamSynchronize(S));
        if (want[j]) {
            dn_append("y.f32", y, (size_t)nb * QY * 4);
            dn_append("sel.u32", sel, (size_t)nb * 512 * 4);
            // dense_only 版（KV 已經寫好：只跑核心），輸出旋轉（rot = 1）
            graph_run([&] { KK(kops_attn(S, nb, pos, q, &kv, sel, 1, sqg, part, aws, y, 1, nullptr)); });
            dn_append("yd.f32", y, (size_t)nb * QY * 4);
        }
    }
    { // 區塊 key 從頁裡收回來 [T / 4][128]
        std::vector<char> hm((size_t)npt * KOPS_KV_LBYTES);
        CK(cudaMemcpy(hm.data(), kvm, hm.size(), cudaMemcpyDeviceToHost));
        std::vector<uint16_t> kb((size_t)(T / 4) * 128);
        for (int n = 0; n < T / 4; n++) {
            const int pg = n * 4 / KOPS_KV_PAGE;
            memcpy(&kb[(size_t)n * 128], hm.data() + (size_t)(npt - 1 - pg) * KOPS_KV_LBYTES + KOPS_KV_KB + (size_t)(n % (KOPS_KV_PAGE / 4)) * 128 * 2, 128 * 2);
        }
        auto kbd = dz<uint16_t>(kb.size() * 2);
        CK(cudaMemcpy(kbd, kb.data(), kb.size() * 2, cudaMemcpyHostToDevice));
        dn("kblk.f16", kbd, kb.size() * 2);
    }
}

// ---------------------------------------------------------------- router：x.f32 [nb][D]、Wr、Wsg（.f32 或 .bf16）→ logits、ids、wts、sel
static void op_router(int nb) {
    constexpr int E = KOPS_E, K = KOPS_TOPK;
    auto x = up<float>("x.f32");
    kops_w Wr = upw("Wr"), Wsg = upw("Wsg");
    auto lg = dz<float>(nb * (E + 1) * 4);
    auto ids = dz<int32_t>(nb * K * 4);
    auto wts = dz<float>(nb * (K + 1) * 4);
    auto sel = dz<kops_moe_sel>(sizeof(kops_moe_sel));
    graph_run([&] { KK(kops_router(S, nb, Wr, Wsg, x, lg, ids, wts, nullptr, nullptr, sel)); });
    dn("logits.f32", lg, nb * (E + 1) * 4);
    dn("ids.i32", ids, nb * K * 4);
    dn("wts.f32", wts, nb * (K + 1) * 4);
    dn("sel.bin", sel, sizeof(kops_moe_sel));
    // 合併：Pe [nb][TOPK][D]、Psh [nb][D] → cmb [nb][D]（權重用上面算出的 wts）
    auto Pe = up<float>("Pe.f32");
    auto Psh = up<float>("Psh.f32");
    auto cmb = dz<float>((size_t)nb * KOPS_D * 4);
    graph_run([&] { KK(kops_moe_combine(S, nb, Pe, Psh, wts, cmb)); });
    dn("cmb.f32", cmb, (size_t)nb * KOPS_D * 4);
}

// ---------------------------------------------------------------- lm：logits.f32 [nb][n] → am.i32、tk_ids.i32、tk_vals.f32（k 個）
static void op_lm(int nb, int n, int k) {
    auto lg = up<float>("logits.f32");
    auto ws = dz<uint8_t>(kops_lm_ws_bytes(nb));
    auto am = dz<int32_t>(nb * 4);
    auto ti = dz<int32_t>(nb * k * 4);
    auto tv = dz<float>(nb * k * 4);
    for (int rep = 0; rep < 3; rep++) // 計數器要能自己歸零：重播幾次
        graph_run([&] {
            KK(kops_argmax(S, nb, lg, n, n, am, ws));
            KK(kops_topk(S, nb, lg, n, n, k, ti, tv, ws));
        });
    dn("am.i32", am, nb * 4);
    dn("tk_ids.i32", ti, nb * k * 4);
    dn("tk_vals.f32", tv, nb * k * 4);
}

// ---------------------------------------------------------------- ple：T 個 token（每步 nb 個）h [T][HCD]、key [T][HCD]、val [T][D]、nk、nq、nc、conv_w
// → h_out [T][HCD]
static void op_ple(int T, int nb) {
    auto h = up<float>("h.f32");
    auto key = up<float>("key.f32");
    auto val = up<float>("val.f32");
    kops_w nk = upw("nk"), nq = upw("nq"), nc = upw("nc"), cw = upw("conv_w");
    auto st = dz<float>((size_t)9 * KOPS_HCD * 4);
    for (int t0 = 0; t0 < T; t0 += nb)
        graph_run([&] { KK(kops_ple(S, nb, h + (size_t)t0 * KOPS_HCD, key + (size_t)t0 * KOPS_HCD, val + (size_t)t0 * KOPS_D, nk, nq, nc, cw, st, nullptr, nullptr, 0)); });
    dn("h_out.f32", h, (size_t)T * KOPS_HCD * 4);
}

// ---------------------------------------------------------------- plecpu：GGUF 檔（mmap）的表；tk.i32（前面 2 個 EOS）、params.i64 =
// [檔案位移, 列數, eos, mult×3, off×16, size×16, fmt, dim]；file.txt = GGUF 檔路徑 → rows.u64 [n][16]、e.f32 [n][D]（同步；FWHT-128 後的）、
// ea.f32（非同步 + GPU 等待）、eg.f32（GPU 查表）
static double now_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static void op_plecpu(int nthreads) {
    auto fv = rdf("file.txt");
    std::string path(fv.begin(), fv.end());
    while (!path.empty() && (path.back() == '\n' || path.back() == ' ')) path.pop_back();
    auto pv = rdf("params.i64");
    const int64_t *P = (const int64_t *)pv.data();
    auto tkv = rdf("tk.i32");
    const int32_t *tk = (const int32_t *)tkv.data();
    const int ntk = (int)(tkv.size() / 4), n = ntk - 2;
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) die("開 GGUF 失敗");
    struct stat sb;
    fstat(fd, &sb);
    const uint8_t *map = (const uint8_t *)mmap(nullptr, sb.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) die("mmap 失敗");
    kops_ple_tab t;
    t.tab = map + P[0];
    t.nrows = (uint64_t)P[1];
    t.eos = (int32_t)P[2];
    for (int i = 0; i < 3; i++) t.mult[i] = P[3 + i];
    for (int i = 0; i < 16; i++) { t.off[i] = P[6 + i]; t.size[i] = P[22 + i]; }
    t.fmt = (int32_t)P[38];
    t.dim = (int32_t)P[39];
    std::vector<uint64_t> rows((size_t)n * 16);
    for (int i = 0; i < n; i++) kops_ple_rows(&t, tk, 2 + i, &rows[(size_t)i * 16]);
    FILE *f = fopen((D + "/rows.u64").c_str(), "wb");
    fwrite(rows.data(), 8, rows.size(), f);
    fclose(f);
    // pinned：flag 與輸出（GPU 直接讀）
    uint32_t *flag;
    float *e;
    CK(cudaMallocHost(&flag, 64));
    CK(cudaMallocHost(&e, (size_t)n * KOPS_D * 4));
    kops_ple_cpu *c = kops_ple_cpu_new(&t, nthreads, flag);
    if (!c) die("kops_ple_cpu_new 失敗（格式 / dim）");
    const double t0 = now_s();
    kops_ple_gather(c, tk, 2, n, e);
    const double t1 = now_s();
    f = fopen((D + "/e.f32").c_str(), "wb");
    fwrite(e, 4, (size_t)n * KOPS_D, f);
    fclose(f);
    // GPU 查表（表是 mmap：GPU 經 ATS 讀）：每次 nb 個位置（1…8 輪流），與 CPU 逐位元比較由 python 做
    {
        auto dh = dz<int32_t>((size_t)ntk * 4);
        CK(cudaMemcpy(dh, tk, (size_t)ntk * 4, cudaMemcpyHostToDevice));
        auto dpos = dz<int32_t>(4);
        auto ge = dz<float>((size_t)n * KOPS_D * 4);
        for (int p0 = 0, nb = 1; p0 < n; p0 += nb, nb = nb % 8 + 1) {
            const int m = nb < n - p0 ? nb : n - p0;
            CK(cudaMemcpy(dpos, &p0, 4, cudaMemcpyHostToDevice));
            graph_run([&] { KK(kops_ple_gather_gpu(S, m, &t, dh, dpos, ge + (size_t)p0 * KOPS_D)); });
        }
        dn("eg.f32", ge, (size_t)n * KOPS_D * 4);
    }
    // 非同步：GPU 先送 wait + 一個複製，CPU 之後才查表（逐個位置，各自一次 submit / wait）
    auto seq = dz<uint32_t>(4);
    auto dst = dz<float>((size_t)n * KOPS_D * 4);
    memset(e, 0, (size_t)n * KOPS_D * 4);
    cudaGraph_t g;
    cudaGraphExec_t ge;
    { const uint32_t cur = *flag; CK(cudaMemcpy(seq, &cur, 4, cudaMemcpyHostToDevice)); } // 同步查表已經用掉的序號
    // graph：等 flag → 把 pinned 的 e（第 0 列）複製到 dst（每次重播 dst 位移固定，這裡逐步改 dst 不方便：改成 n 個 graph 節點各一列）
    CK(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal));
    KK(kops_ple_wait(S, flag, seq, 2000000));
    CK(cudaMemcpyAsync(dst, e, KOPS_D * 4, cudaMemcpyDefault, S));
    CK(cudaStreamEndCapture(S, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    double lat = 0;
    for (int i = 0; i < n; i++) {
        CK(cudaGraphLaunch(ge, S)); // GPU 先開始等
        usleep(200);
        const double a = now_s();
        kops_ple_submit(c, tk, 2 + i, 1, e);
        CK(cudaStreamSynchronize(S));
        lat += now_s() - a;
        dn_append("ea.f32", dst, KOPS_D * 4);
    }
    uint32_t sq;
    CK(cudaMemcpy(&sq, seq, 4, cudaMemcpyDeviceToHost));
    printf("plecpu：%d 個位置，同步查表 %.1f µs / 位置；非同步 submit → GPU 看到 %.1f µs / 位置；GPU 序號 %u（逾時位元 %u）\n", n,
           (t1 - t0) * 1e6 / n, lat * 1e6 / n, sq & 0x7fffffffu, sq >> 31);
    kops_ple_cpu_free(c);
}


// ---------------------------------------------------------------- 推測解碼的延後寫回：驗證 → 接受 → 驗證 → 接受 → decode，與逐 token 逐位元比較
// 輸入同 gdn（qkv / a / b / z 至少 n1 + n2 + 1 列）。sched：第一輪驗證 n1 個（列 0…）、接受 k1；第二輪 n2 個（列 n1…）、接受 k2；最後 decode 1 個（列 n1 + n2）。
// 參考：逐 token（nb = 1，不用 sp）跑列 0…k1−1、n1…n1+k2−1、n1+n2。輸出 A_*（推測）與 B_*（參考）
static void set_spec(kops_spec *sp, int J) { // 模擬 kops_spec_accept：J = 接受的 token 數、par ^= 1
    kops_spec h;
    CK(cudaMemcpy(&h, sp, sizeof h, cudaMemcpyDeviceToHost));
    h.J = J;
    h.par ^= 1;
    CK(cudaMemcpy(sp, &h, sizeof h, cudaMemcpyHostToDevice));
}
static void op_gdnspec(int n1, int k1, int n2, int k2) {
    auto qkv = up<float>("qkv.f32");
    auto a = up<float>("a.f32");
    auto b = up<float>("b.f32");
    auto z = up<float>("z.f32");
    kops_w cw = upw("conv_w"), dtb = upw("dt_bias"), nw = upw("norm_w");
    auto An = up<float>("A_neg.f32");
    const size_t SB = SBYTES;
    auto cv = dz<float>((size_t)8 * QKV * 4);
    auto gab = dz<float>(8 * 2 * VH * 4);
    auto gy = dz<float>((size_t)8 * LZ * 4);
    auto run = [&](int nb, int row, float *st, float *Sst, const kops_spec *sp, float *pc, float *pg, int defer, const char *out) {
        graph_run([&] {
            KK(kops_gdn_in(S, nb, qkv + (size_t)row * QKV, a + row * VH, b + row * VH, VH, cw, st, An, dtb, cv, gab, sp, pc, defer));
            KK(kops_gdn_step(S, nb, cv, gab, Sst, z + (size_t)row * LZ, nw, gy, sp, pg, defer, 1, nullptr));
        });
        dn_append(out, gy, (size_t)nb * LZ * 4);
    };
    for (const char *f : {"A_gy.f32", "B_gy.f32"}) remove((D + "/" + f).c_str());
    // A：推測
    auto stA = dz<float>(3 * QKV * 4), SA = dz<float>(SB);
    auto pc = dz<float>((size_t)2 * KOPS_CONV_PEND * 4), pg = dz<float>((size_t)2 * KOPS_GDN_PEND * 4);
    auto sp = dz<kops_spec>(sizeof(kops_spec));
    run(n1, 0, stA, SA, sp, pc, pg, 1, "A_gy.f32");
    set_spec(sp, k1);
    run(n2, n1, stA, SA, sp, pc, pg, 1, "A_gy.f32");
    set_spec(sp, k2);
    run(1, n1 + n2, stA, SA, sp, pc, pg, 0, "A_gy.f32");
    dn("A_S.f32", SA, SB);
    dn("A_conv.f32", stA, 3 * QKV * 4);
    // B：逐 token
    auto stB = dz<float>(3 * QKV * 4), SB_ = dz<float>(SB);
    for (int i = 0; i < k1; i++) run(1, i, stB, SB_, nullptr, nullptr, nullptr, 0, "B_gy.f32");
    for (int i = 0; i < k2; i++) run(1, n1 + i, stB, SB_, nullptr, nullptr, nullptr, 0, "B_gy.f32");
    run(1, n1 + n2, stB, SB_, nullptr, nullptr, nullptr, 0, "B_gy.f32");
    dn("B_S.f32", SB_, SB);
    dn("B_conv.f32", stB, 3 * QKV * 4);
}
// PLE 同上：h / key / val 至少 n1 + n2 + 1 列 → A_h / B_h（每次呼叫的 h 輸出依序附加）、A_st / B_st
static void op_plespec(int n1, int k1, int n2, int k2) {
    auto h0 = rdf("h.f32");
    auto key = up<float>("key.f32");
    auto val = up<float>("val.f32");
    kops_w nk = upw("nk"), nq = upw("nq"), nc = upw("nc"), cw = upw("conv_w");
    auto h = dz<float>((size_t)8 * KOPS_HCD * 4);
    auto run = [&](int nb, int row, float *st, const kops_spec *sp, float *pend, int defer, const char *out) {
        CK(cudaMemcpy(h, h0.data() + (size_t)row * KOPS_HCD * 4, (size_t)nb * KOPS_HCD * 4, cudaMemcpyHostToDevice));
        graph_run([&] { KK(kops_ple(S, nb, h, key + (size_t)row * KOPS_HCD, val + (size_t)row * KOPS_D, nk, nq, nc, cw, st, sp, pend, defer)); });
        dn_append(out, h, (size_t)nb * KOPS_HCD * 4);
    };
    for (const char *f : {"A_h.f32", "B_h.f32"}) remove((D + "/" + f).c_str());
    auto stA = dz<float>((size_t)9 * KOPS_HCD * 4), pend = dz<float>((size_t)2 * KOPS_PLE_PEND * 4);
    auto sp = dz<kops_spec>(sizeof(kops_spec));
    run(n1, 0, stA, sp, pend, 1, "A_h.f32");
    set_spec(sp, k1);
    run(n2, n1, stA, sp, pend, 1, "A_h.f32");
    set_spec(sp, k2);
    run(1, n1 + n2, stA, sp, pend, 0, "A_h.f32");
    dn("A_st.f32", stA, (size_t)9 * KOPS_HCD * 4);
    auto stB = dz<float>((size_t)9 * KOPS_HCD * 4);
    for (int i = 0; i < k1; i++) run(1, i, stB, nullptr, nullptr, 0, "B_h.f32");
    for (int i = 0; i < k2; i++) run(1, n1 + i, stB, nullptr, nullptr, 0, "B_h.f32");
    run(1, n1 + n2, stB, nullptr, nullptr, 0, "B_h.f32");
    dn("B_st.f32", stB, (size_t)9 * KOPS_HCD * 4);
}
// 接受判定：logits.f32 [nd + 1][n]、draft.i32 [nd]、gen.f32 = [temperature, top_p, top_k]、rng.u64、pos.i32
// → res.i32 = [j, nx, sp.J, sp.par, pos, hist[pos + 2]]、rng_out.u64
static void op_spec(int nd, int n) {
    auto lg = up<float>("logits.f32");
    auto dr = up<int32_t>("draft.i32");
    auto gv = rdf("gen.f32");
    const float *G = (const float *)gv.data();
    kops_gen g = {G[0], G[1], (int)G[2]};
    auto rng = up<uint64_t>("rng.u64");
    auto pos = up<int32_t>("pos.i32");
    auto hist = dz<int32_t>(4096 * 4);
    auto sp = dz<kops_spec>(sizeof(kops_spec));
    auto out = dz<int32_t>(16);
    auto ws = dz<uint8_t>(kops_spec_ws_bytes());
    graph_run([&] { KK(kops_spec_accept(S, nd, lg, n, n, dr, g, rng, sp, out, pos, hist, ws)); });
    int32_t o[2], p;
    kops_spec hs;
    CK(cudaMemcpy(o, out, 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&hs, sp, sizeof hs, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&p, pos, 4, cudaMemcpyDeviceToHost));
    int32_t hv;
    CK(cudaMemcpy(&hv, hist + p + 2, 4, cudaMemcpyDeviceToHost));
    int32_t res[6] = {o[0], o[1], hs.J, hs.par, p, hv};
    FILE *f = fopen((D + "/res.i32").c_str(), "wb");
    fwrite(res, 4, 6, f);
    fclose(f);
    dn("rng_out.u64", rng, 8);
}

int main(int argc, char **argv) {
    if (argc < 3) die("用法：kops_run <op> <目錄> [參數…]");
    const std::string op = argv[1];
    D = argv[2];
    auto I = [&](int i, int def) { return argc > i ? atoi(argv[i]) : def; };
    CK(cudaStreamCreateWithFlags(&S, cudaStreamNonBlocking));
    if (getenv("KOPS_PDL")) kops_set_pdl(true);
    if (op == "mv") op_mv(I(3, 1), I(4, 512), I(5, KOPS_D));
    else if (op == "rmsnorm") op_rmsnorm(I(3, 4), I(4, KOPS_D), I(5, 4));
    else if (op == "embed") op_embed(I(3, 1), I(4, KOPS_BF16));
    else if (op == "hc") op_hc(I(3, 1), I(4, 1));
    else if (op == "fwht") op_fwht(I(3, 1), I(4, KOPS_D));
    else if (op == "hcmid") op_hcmid(I(3, 1), I(4, KOPS_LR), I(5, KOPS_HC), I(6, 1));
    else if (op == "hcmix") op_hcmix(I(3, 1));
    else if (op == "hcg") op_hcg(I(3, 1), I(4, 1), I(5, 1));
    else if (op == "gdn") op_gdn(I(3, 8), I(4, 1), I(5, 1));
    else if (op == "attn") op_attn(I(3, 16), I(4, 1), I(5, 4096));
    else if (op == "router") op_router(I(3, 1));
    else if (op == "lm") op_lm(I(3, 1), I(4, KOPS_VOCAB), I(5, 64));
    else if (op == "ple") op_ple(I(3, 4), I(4, 1));
    else if (op == "plecpu") op_plecpu(I(3, 4));
    else if (op == "gdnspec") op_gdnspec(I(3, 8), I(4, 3), I(5, 4), I(6, 2));
    else if (op == "plespec") op_plespec(I(3, 8), I(4, 3), I(5, 4), I(6, 2));
    else if (op == "spec") op_spec(I(3, 4), I(4, KOPS_VOCAB));
    else die("不認得的 op");
    CK(cudaDeviceSynchronize());
    return 0;
}
