// qwenark kvis 測試工具：跑單一 kernel 或整條 encoder，輸入輸出都是目錄裡的原始檔（給 tests/kvis/kvis_check.py 用）。
//   kvis_run offs  VISION_STRATA                       印出裝置映像裡各 tensor 的 (off, bytes)（vis_load 的版面）
//   kvis_run gemm  DIR M N K EP APATCH CFG [GH GW PFLAGS]
//        A.f32 [M][K 或 768]、W.bf16 [N][K]、b.bf16 [N]（沒有 = 無 bias）、pos.bf16（EP 4）、Y0.f32（EP 1 的初值）→ Y.f32 或 Hh.bf16 / Hl.bf16
//   kvis_run ln    DIR M                               x.f32、w.bf16、b.bf16 → oh.bf16、ol.bf16
//   kvis_run rope  DIR GH GW FLAGS                     qkv.f32 [Np][3456] → oh.bf16、ol.bf16 [3][16][Np][72]
//   kvis_run attn  DIR NP                              qkv3.f32 [3][16][Np][72] → oh.bf16、ol.bf16 [Np][1152]
//   kvis_run enc   DIR VISION_STRATA IMAGE GH GW NBLK FLAGS
//        IMAGE = strataload --vis-dump 的裝置映像；pix.f32 [Np][768] → x.f32（NBLK 個 block 後的殘差流）、out.f32（NBLK = 27）
//   kvis_run peak                                      bf16 mma 峰值與 DRAM 讀頻寬
//   kvis_run bench VISION_STRATA IMAGE GH GW           各 kernel（各種 tile）與整條 encoder 的時間
//   環境變數：KVIS_REP = n（同一個輸入跑 n 次，每次都跟第一次逐位元比較；KVIS_BUSY = 1 時另一個 stream 同時跑 mma 負載）、KVIS_TIME = n（計時：暖機後跑 n 次，印每次的 ms 與中位數）
#include "../../src/cuda/kvis/kvis_int.h"
#include "../../src/cuda/kvis/common.cuh"
extern "C" {
#include "vis_load.h"
}
#include <algorithm>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <vector>
using namespace kv;

#define CK(x)                                                                                                                                     \
    do {                                                                                                                                          \
        cudaError_t e_ = (x);                                                                                                                     \
        if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(2); }                            \
    } while (0)
#define RC(x)                                                                                                                                     \
    do {                                                                                                                                          \
        int r_ = (x);                                                                                                                             \
        if (r_) { fprintf(stderr, "%s:%d rc=%d\n", __FILE__, __LINE__, r_); exit(2); }                                                             \
    } while (0)

static std::string D;
static std::vector<char> rd(const char *name, size_t want, bool opt = false) {
    std::string p = name[0] == '/' ? std::string(name) : D + "/" + name;
    FILE *f = fopen(p.c_str(), "rb");
    if (!f) {
        if (opt) return {};
        fprintf(stderr, "開不了 %s\n", p.c_str());
        exit(2);
    }
    fseek(f, 0, SEEK_END);
    const size_t n = (size_t)ftell(f);
    fseek(f, 0, SEEK_SET);
    if (want && n != want) { fprintf(stderr, "%s：%zu 位元組，要 %zu\n", p.c_str(), n, want); exit(2); }
    std::vector<char> b(n);
    if (n && fread(b.data(), 1, n, f) != n) exit(2);
    fclose(f);
    return b;
}
static void wr(const char *name, const void *d, size_t n) {
    std::string p = D + "/" + name;
    FILE *f = fopen(p.c_str(), "wb");
    if (!f || fwrite(d, 1, n, f) != n) { fprintf(stderr, "寫不了 %s\n", p.c_str()); exit(2); }
    fclose(f);
}
template <class T> static T *up(const std::vector<char> &h) {
    if (h.empty()) return nullptr;
    void *d;
    CK(cudaMalloc(&d, h.size()));
    CK(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice));
    return (T *)d;
}
template <class T> static T *dalloc(size_t n) {
    void *d;
    CK(cudaMalloc(&d, n));
    CK(cudaMemset(d, 0, n));
    return (T *)d;
}
static void down(const char *name, const void *d, size_t n) {
    std::vector<char> h(n);
    CK(cudaMemcpy(h.data(), d, n, cudaMemcpyDeviceToHost));
    wr(name, h.data(), n);
}

// bf16 mma.m16n8k16 的峰值：每個 warp 8 條獨立的累加鏈
__global__ void k_mmapeak(float *out, int iters) {
    uint32_t a[4] = {threadIdx.x, threadIdx.x * 3u, threadIdx.x * 5u, threadIdx.x * 7u}, b0 = threadIdx.x * 11u, b1 = threadIdx.x * 13u;
    float c[8][4] = {};
    for (int i = 0; i < iters; i++)
#pragma unroll
        for (int j = 0; j < 8; j++) mma16(c[j], a, b0, b1);
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 8; j++) s += c[j][0] + c[j][1] + c[j][2] + c[j][3];
    if (s == 1.2345f) out[threadIdx.x] = s;
}
// 跑 f()：KVIS_REP 次逐位元比較 outs，KVIS_TIME 次計時
struct Out { const void *d; size_t n; };
template <class F> static void run(F f, std::vector<Out> outs, F *reset = nullptr) {
    (void)reset;
    f();
    CK(cudaDeviceSynchronize());
    const int rep = getenv("KVIS_REP") ? atoi(getenv("KVIS_REP")) : 0, tim = getenv("KVIS_TIME") ? atoi(getenv("KVIS_TIME")) : 0;
    if (rep > 1) {
        std::vector<std::vector<char>> ref;
        for (auto &o : outs) {
            ref.emplace_back(o.n);
            CK(cudaMemcpy(ref.back().data(), o.d, o.n, cudaMemcpyDeviceToHost));
        }
        int bad = 0;
        cudaStream_t bs = nullptr; // KVIS_BUSY：另一個 stream 同時跑別的 GPU 工作（結果必須不受影響）
        float *bo = nullptr;
        if (getenv("KVIS_BUSY")) {
            CK(cudaStreamCreateWithFlags(&bs, cudaStreamNonBlocking));
            bo = dalloc<float>(4096 * 4);
        }
        for (int r = 1; r < rep; r++) {
            if (bs) k_mmapeak<<<96, 256, 0, bs>>>(bo, 1 << 16);
            f();
            CK(cudaDeviceSynchronize());
            for (size_t i = 0; i < outs.size(); i++) {
                std::vector<char> h(outs[i].n);
                CK(cudaMemcpy(h.data(), outs[i].d, outs[i].n, cudaMemcpyDeviceToHost));
                if (memcmp(h.data(), ref[i].data(), h.size())) bad++;
            }
        }
        if (bs) {
            CK(cudaStreamSynchronize(bs));
            CK(cudaStreamDestroy(bs));
        }
        printf("重複 %d 次%s：%s\n", rep, bs ? "（另一個 stream 同時跑 mma 負載）" : "", bad ? "有不同" : "逐位元相同");
        if (bad) exit(3);
    }
    if (tim > 0) {
        cudaEvent_t a, b;
        CK(cudaEventCreate(&a));
        CK(cudaEventCreate(&b));
        for (int i = 0; i < 3; i++) f();
        std::vector<float> ms;
        for (int i = 0; i < tim; i++) {
            CK(cudaEventRecord(a));
            f();
            CK(cudaEventRecord(b));
            CK(cudaEventSynchronize(b));
            float t;
            CK(cudaEventElapsedTime(&t, a, b));
            ms.push_back(t);
        }
        std::vector<float> s = ms;
        std::sort(s.begin(), s.end());
        printf("time_ms median %.4f min %.4f max %.4f n %d\n", s[s.size() / 2], s[0], s.back(), tim);
    }
}

// ---- 量測用
__global__ void k_fill(float *x, long n, uint32_t seed, float sc) { // 雜湊亂數，[-sc, sc)
    const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t h = (uint32_t)i * 2654435761u ^ seed;
    h ^= h >> 15, h *= 2246822519u, h ^= h >> 13, h *= 3266489917u, h ^= h >> 16;
    x[i] = ((float)(h >> 8) * (1.0f / 8388608.0f) - 1.0f) * sc;
}
static float *rnd(long n, uint32_t seed, float sc) {
    float *d = dalloc<float>((size_t)n * 4);
    k_fill<<<(unsigned)((n + 255) / 256), 256>>>(d, n, seed, sc);
    CK(cudaGetLastError());
    return d;
}
template <class F> static float tmed(F f, int n) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 2; i++) f();
    std::vector<float> ms;
    for (int i = 0; i < n; i++) {
        CK(cudaEventRecord(a));
        f();
        CK(cudaEventRecord(b));
        CK(cudaEventSynchronize(b));
        float t;
        CK(cudaEventElapsedTime(&t, a, b));
        ms.push_back(t);
    }
    std::sort(ms.begin(), ms.end());
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return ms[ms.size() / 2];
}
__global__ void k_rdbw(const float4 *x, long n, float *out) { // 讀頻寬
    float4 s = {0, 0, 0, 0};
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        const float4 v = __ldcs(x + i);
        s.x += v.x, s.y += v.y, s.z += v.z, s.w += v.w;
    }
    if (s.x + s.y + s.z + s.w == 1.2345f) out[0] = s.x;
}

static void offs_print(const sm_vis *v) {
    auto p = [](const char *n, qv_t t) { printf("%s %llu %llu\n", n, (unsigned long long)t.off, (unsigned long long)t.bytes); };
    p("patch_w", v->patch_w), p("patch_b", v->patch_b), p("pos", v->pos);
    for (int l = 0; l < QV_DEPTH; l++) {
        const qv_block &b = v->blk[l];
        char n[64];
#define PB(f) snprintf(n, sizeof n, "blk%d.%s", l, #f), p(n, b.f)
        PB(n1w), PB(n1b), PB(qkv_w), PB(qkv_b), PB(proj_w), PB(proj_b), PB(n2w), PB(n2b), PB(fc1_w), PB(fc1_b), PB(fc2_w), PB(fc2_b);
#undef PB
    }
    p("mnw", v->mnw), p("mnb", v->mnb), p("mfc1_w", v->mfc1_w), p("mfc1_b", v->mfc1_b), p("mfc2_w", v->mfc2_w), p("mfc2_b", v->mfc2_b);
    printf("bytes %llu\n", (unsigned long long)v->bytes);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "用法見檔頭\n"); return 2; }
    const std::string op = argv[1];
    char err[512];
    if (op == "offs") {
        sm_vis *v = sm_vis_open_strata(argv[2], err, sizeof err);
        if (!v) { fprintf(stderr, "%s\n", err); return 2; }
        offs_print(v);
        sm_vis_close(v);
        return 0;
    }
    if (op == "peak") {
        int nsm;
        CK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, 0));
        float *o = dalloc<float>(4096);
        const int it = 4096;
        for (int wpb : {4, 8, 16}) {
            const float ms = tmed([&]() { k_mmapeak<<<nsm * 4, wpb * 32>>>(o, it); }, 9);
            const double fl = (double)nsm * 4 * wpb * it * 8 * 4096.0;
            printf("mma bf16 m16n8k16：%d SM × 4 CTA × %d warp：%.1f TFLOPS\n", nsm, wpb, fl / ms / 1e9);
        }
        const long n = 1L << 28; // 4 GiB
        float4 *x;
        CK(cudaMalloc(&x, n * 16));
        CK(cudaMemset(x, 0, n * 16));
        const float ms = tmed([&]() { k_rdbw<<<nsm * 16, 512>>>(x, n, o); }, 9);
        printf("DRAM 讀頻寬（4 GiB）：%.1f GB/s\n", n * 16 / ms / 1e6);
        return 0;
    }
    if (op == "bench" && argc >= 6) { // bench VISION_STRATA IMAGE GH GW：各 kernel 與整條 encoder 的中位數時間（KVIS_TIME 次，預設 10）
        sm_vis *v = sm_vis_open_strata(argv[2], err, sizeof err);
        if (!v) { fprintf(stderr, "%s\n", err); return 2; }
        D = ".";
        std::vector<char> img = rd(argv[3], v->bytes);
        const uint8_t *base = up<uint8_t>(img);
        std::vector<char>().swap(img);
        auto P = [&](qv_t t) { return (const uint16_t *)(base + t.off); };
        const int gh = atoi(argv[4]), gw = atoi(argv[5]), Np = gh * gw, n = getenv("KVIS_TIME") ? atoi(getenv("KVIS_TIME")) : 10;
        kvis_w w{};
        w.patch_w = P(v->patch_w), w.patch_b = P(v->patch_b), w.pos = P(v->pos);
        for (int l = 0; l < KVIS_DEPTH; l++) {
            const qv_block &s = v->blk[l];
            kvis_blk &d = w.blk[l];
            d.n1w = P(s.n1w), d.n1b = P(s.n1b), d.qkv_w = P(s.qkv_w), d.qkv_b = P(s.qkv_b), d.proj_w = P(s.proj_w), d.proj_b = P(s.proj_b);
            d.n2w = P(s.n2w), d.n2b = P(s.n2b), d.fc1_w = P(s.fc1_w), d.fc1_b = P(s.fc1_b), d.fc2_w = P(s.fc2_w), d.fc2_b = P(s.fc2_b);
        }
        w.mnw = P(v->mnw), w.mnb = P(v->mnb), w.mfc1_w = P(v->mfc1_w), w.mfc1_b = P(v->mfc1_b), w.mfc2_w = P(v->mfc2_w), w.mfc2_b = P(v->mfc2_b);
        const kvis_blk &k = w.blk[13];
        float *pix = rnd((long)Np * KVIS_PK1, 1, 1.f), *x = rnd((long)Np * KVIS_D, 2, 3.f), *qkv = rnd((long)Np * 3 * KVIS_D, 3, 2.f);
        float *xo = dalloc<float>((size_t)Np * KVIS_D * 4), *out = dalloc<float>((size_t)Np / 4 * KVIS_OUT * 4);
        const size_t big = (size_t)Np * KVIS_FF;
        uint16_t *ah = dalloc<uint16_t>(big * 2), *al = dalloc<uint16_t>(big * 2), *hh = dalloc<uint16_t>(big * 2), *hl = dalloc<uint16_t>(big * 2);
        uint16_t *qh = dalloc<uint16_t>((size_t)Np * 3 * KVIS_D * 2), *ql = dalloc<uint16_t>((size_t)Np * 3 * KVIS_D * 2);
        { float *t = rnd((long)big, 4, 1.f); RC(split_f32(0, t, (long)big, ah, al)); RC(split_f32(0, t, (long)big, hh, hl)); CK(cudaFree(t)); }
        RC(rope_split(0, qkv, gh, gw, qh, ql, 0));
        void *ws = dalloc<uint8_t>(kvis_ws_bytes(gh, gw));
        CK(cudaDeviceSynchronize());
        printf("grid %dx%d Np %d token %d\n", gh, gw, Np, Np / 4);
        auto G = [&](const char *name, int ep, int M, int N, int K, const uint16_t *W, int lda, int apatch, float *Y, uint16_t *Hh, uint16_t *Hl) {
            for (int cfg = 1; cfg <= 3; cfg++) {
                    GemmArgs a{};
                    a.Ah = ah, a.Al = al, a.lda = lda, a.W = W, a.b = nullptr, a.M = M, a.N = N, a.K = K, a.apatch = apatch, a.Y = Y, a.ldy = N, a.Hh = Hh, a.Hl = Hl, a.ldh = N;
                    a.pos = w.pos, a.gh = gh, a.gw = gw;
                    const float ms = tmed([&]() { RC(gemm(0, ep, a, cfg)); }, n);
                    printf("gemm %-5s M %6d N %5d K %5d cfg %d：%9.4f ms  %6.1f TFLOPS（2 mma / 乘積計）\n", name, M, N, K, cfg, ms, 4.0 * M * N * K / ms / 1e9);
                }
        };
        printf("split_f32 pix：%.4f ms\n", tmed([&]() { RC(split_f32(0, pix, (long)Np * KVIS_PK1, ah, al)); }, n));
        G("patch", EP_PATCH, Np, KVIS_D, 2 * KVIS_PK1, w.patch_w, KVIS_PK1, 1, xo, nullptr, nullptr);
        printf("layernorm：%.4f ms\n", tmed([&]() { RC(layernorm_split(0, x, Np, k.n1w, k.n1b, ah, al)); }, n));
        G("qkv", EP_F32, Np, 3 * KVIS_D, KVIS_D, k.qkv_w, KVIS_D, 0, qkv, nullptr, nullptr);
        RC(rope_split(0, qkv, gh, gw, qh, ql, 0));
        printf("rope_split：%.4f ms\n", tmed([&]() { RC(rope_split(0, qkv, gh, gw, qh, ql, 0)); }, n));
        {
            const float ms = tmed([&]() { RC(attention(0, qh, ql, Np, ah, al)); }, std::max(3, n / (Np >= 16384 ? 3 : 1)));
            printf("attention：%9.4f ms  %6.1f TFLOPS（6 mma / 乘積計）\n", ms, 12.0 * Np * Np * KVIS_D / ms / 1e9);
        }
        G("proj", EP_RES, Np, KVIS_D, KVIS_D, k.proj_w, KVIS_D, 0, xo, nullptr, nullptr);
        G("fc1", EP_GELU_T, Np, KVIS_FF, KVIS_D, k.fc1_w, KVIS_D, 0, nullptr, hh, hl);
        G("fc2", EP_RES, Np, KVIS_D, KVIS_FF, k.fc2_w, KVIS_FF, 0, xo, nullptr, nullptr);
        G("mfc1", EP_GELU_E, Np / 4, KVIS_MD, KVIS_MD, w.mfc1_w, KVIS_MD, 0, nullptr, hh, hl);
        G("mfc2", EP_F32, Np / 4, KVIS_OUT, KVIS_MD, w.mfc2_w, KVIS_MD, 0, out, nullptr, nullptr);
        const float me = tmed([&]() { RC(kvis_encode(0, &w, pix, gh, gw, out, ws)); }, std::max(3, n / (Np >= 16384 ? 5 : 1)));
        printf("encode（整條）：%.3f ms\n", me);
        sm_vis_close(v);
        return 0;
    }
    if (argc < 3) { fprintf(stderr, "用法見檔頭\n"); return 2; }
    D = argv[2];
    if (op == "gemm" && argc >= 9) {
        GemmArgs a{};
        a.M = atoi(argv[3]), a.N = atoi(argv[4]), a.K = atoi(argv[5]);
        const int ep = atoi(argv[6]), cfg = atoi(argv[8]);
        a.apatch = atoi(argv[7]);
        const int Kp = a.apatch ? KVIS_PK1 : a.K;
        a.lda = Kp;
        float *A = up<float>(rd("A.f32", (size_t)a.M * Kp * 4));
        uint16_t *ah = dalloc<uint16_t>((size_t)a.M * Kp * 2), *al = dalloc<uint16_t>((size_t)a.M * Kp * 2);
        RC(split_f32(0, A, (long)a.M * Kp, ah, al));
        a.Ah = ah, a.Al = al;
        a.W = up<uint16_t>(rd("W.bf16", (size_t)a.N * a.K * 2));
        a.b = up<uint16_t>(rd("b.bf16", (size_t)a.N * 2, true));
        std::vector<Out> outs;
        float *Y0 = nullptr;
        if (ep == EP_GELU_T || ep == EP_GELU_E) {
            a.Hh = dalloc<uint16_t>((size_t)a.M * a.N * 2), a.Hl = dalloc<uint16_t>((size_t)a.M * a.N * 2), a.ldh = a.N;
            outs = {{a.Hh, (size_t)a.M * a.N * 2}, {a.Hl, (size_t)a.M * a.N * 2}};
        } else {
            a.Y = dalloc<float>((size_t)a.M * a.N * 4), a.ldy = a.N;
            outs = {{a.Y, (size_t)a.M * a.N * 4}};
            if (ep == EP_RES) Y0 = up<float>(rd("Y0.f32", (size_t)a.M * a.N * 4));
        }
        if (ep == EP_PATCH) {
            a.gh = atoi(argv[9]), a.gw = atoi(argv[10]), a.pflags = (unsigned)atoi(argv[11]);
            a.pos = up<uint16_t>(rd("pos.bf16", (size_t)2304 * 1152 * 2));
        }
        auto f = [&]() {
            if (Y0) CK(cudaMemcpyAsync(a.Y, Y0, (size_t)a.M * a.N * 4, cudaMemcpyDeviceToDevice));
            RC(gemm(0, ep, a, cfg));
        };
        run(f, outs);
        if (a.Y) down("Y.f32", a.Y, (size_t)a.M * a.N * 4);
        else down("Hh.bf16", a.Hh, (size_t)a.M * a.N * 2), down("Hl.bf16", a.Hl, (size_t)a.M * a.N * 2);
        return 0;
    }
    if (op == "rgb" && argc >= 5) { // rgb.u8（HWC）與 pix.f32 → 兩條輸入路徑的 hi / lo 平面必須逐位元相同
        const int gh = atoi(argv[3]), gw = atoi(argv[4]), Np = gh * gw;
        const size_t n = (size_t)Np * KVIS_PK1;
        uint8_t *rgb = up<uint8_t>(rd("rgb.u8", n));
        float *pix = up<float>(rd("pix.f32", n * 4));
        uint16_t *h1 = dalloc<uint16_t>(n * 2), *l1 = dalloc<uint16_t>(n * 2), *h2 = dalloc<uint16_t>(n * 2), *l2 = dalloc<uint16_t>(n * 2);
        RC(rgb_split(0, rgb, gh, gw, h1, l1));
        RC(split_f32(0, pix, (long)n, h2, l2));
        std::vector<uint16_t> a(n), b(n), c(n), d(n);
        CK(cudaMemcpy(a.data(), h1, n * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(b.data(), h2, n * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(c.data(), l1, n * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(d.data(), l2, n * 2, cudaMemcpyDeviceToHost));
        const bool same = a == b && c == d;
        printf("rgb 路徑 vs pixel_values 路徑：%s\n", same ? "逐位元相同" : "不同");
        return same ? 0 : 3;
    }
    if (op == "ln" && argc >= 4) {
        const int M = atoi(argv[3]);
        float *x = up<float>(rd("x.f32", (size_t)M * KVIS_D * 4));
        uint16_t *w = up<uint16_t>(rd("w.bf16", KVIS_D * 2)), *b = up<uint16_t>(rd("b.bf16", KVIS_D * 2));
        uint16_t *oh = dalloc<uint16_t>((size_t)M * KVIS_D * 2), *ol = dalloc<uint16_t>((size_t)M * KVIS_D * 2);
        auto f = [&]() { RC(layernorm_split(0, x, M, w, b, oh, ol)); };
        run(f, {{oh, (size_t)M * KVIS_D * 2}, {ol, (size_t)M * KVIS_D * 2}});
        down("oh.bf16", oh, (size_t)M * KVIS_D * 2), down("ol.bf16", ol, (size_t)M * KVIS_D * 2);
        return 0;
    }
    if (op == "rope" && argc >= 6) {
        const int gh = atoi(argv[3]), gw = atoi(argv[4]), Np = gh * gw;
        const unsigned fl = (unsigned)atoi(argv[5]);
        const size_t n = (size_t)Np * 3 * KVIS_D;
        float *q = up<float>(rd("qkv.f32", n * 4));
        uint16_t *oh = dalloc<uint16_t>(n * 2), *ol = dalloc<uint16_t>(n * 2);
        auto f = [&]() { RC(rope_split(0, q, gh, gw, oh, ol, fl)); };
        run(f, {{oh, n * 2}, {ol, n * 2}});
        down("oh.bf16", oh, n * 2), down("ol.bf16", ol, n * 2);
        return 0;
    }
    if (op == "attn" && argc >= 4) {
        const int Np = atoi(argv[3]);
        const size_t n = (size_t)Np * 3 * KVIS_D, no = (size_t)Np * KVIS_D;
        float *q = up<float>(rd("qkv3.f32", n * 4));
        uint16_t *qh = dalloc<uint16_t>(n * 2), *ql = dalloc<uint16_t>(n * 2);
        RC(split_f32(0, q, (long)n, qh, ql));
        uint16_t *oh = dalloc<uint16_t>(no * 2), *ol = dalloc<uint16_t>(no * 2);
        auto f = [&]() { RC(attention(0, qh, ql, Np, oh, ol)); };
        run(f, {{oh, no * 2}, {ol, no * 2}});
        down("oh.bf16", oh, no * 2), down("ol.bf16", ol, no * 2);
        return 0;
    }
    if (op == "enc" && argc >= 9) {
        sm_vis *v = sm_vis_open_strata(argv[3], err, sizeof err);
        if (!v) { fprintf(stderr, "%s\n", err); return 2; }
        const int gh = atoi(argv[5]), gw = atoi(argv[6]), nblk = atoi(argv[7]), Np = gh * gw;
        const unsigned fl = (unsigned)atoi(argv[8]);
        std::vector<char> img = rd(argv[4], v->bytes);
        const uint8_t *base = up<uint8_t>(img);
        auto P = [&](qv_t t) { return (const uint16_t *)(base + t.off); };
        kvis_w w{};
        w.patch_w = P(v->patch_w), w.patch_b = P(v->patch_b), w.pos = P(v->pos);
        for (int l = 0; l < KVIS_DEPTH; l++) {
            const qv_block &s = v->blk[l];
            kvis_blk &d = w.blk[l];
            d.n1w = P(s.n1w), d.n1b = P(s.n1b), d.qkv_w = P(s.qkv_w), d.qkv_b = P(s.qkv_b), d.proj_w = P(s.proj_w), d.proj_b = P(s.proj_b);
            d.n2w = P(s.n2w), d.n2b = P(s.n2b), d.fc1_w = P(s.fc1_w), d.fc1_b = P(s.fc1_b), d.fc2_w = P(s.fc2_w), d.fc2_b = P(s.fc2_b);
        }
        w.mnw = P(v->mnw), w.mnb = P(v->mnb), w.mfc1_w = P(v->mfc1_w), w.mfc1_b = P(v->mfc1_b), w.mfc2_w = P(v->mfc2_w), w.mfc2_b = P(v->mfc2_b);
        float *pix = up<float>(rd("pix.f32", (size_t)Np * KVIS_PK1 * 4));
        const size_t wsb = kvis_ws_bytes(gh, gw);
        if (!wsb) { fprintf(stderr, "網格不合法\n"); return 2; }
        void *ws = dalloc<uint8_t>(wsb);
        float *x = dalloc<float>((size_t)Np * KVIS_D * 4), *out = nblk == KVIS_DEPTH ? dalloc<float>((size_t)Np / 4 * KVIS_OUT * 4) : nullptr;
        printf("ws %.3f GB\n", wsb / 1e9);
        std::vector<Out> outs = {{x, (size_t)Np * KVIS_D * 4}};
        if (out) outs.push_back({out, (size_t)Np / 4 * KVIS_OUT * 4});
        if (getenv("KVIS_ALL")) { // 每一層的殘差流：x_00（patch embed 之後）… x_27
            for (int l = 0; l <= KVIS_DEPTH; l++) {
                RC(kvis_encode_ex(0, &w, pix, gh, gw, l, x, nullptr, ws, fl));
                char n[32];
                snprintf(n, sizeof n, "x_%02d.f32", l);
                down(n, x, (size_t)Np * KVIS_D * 4);
            }
        }
        auto f = [&]() { RC(kvis_encode_ex(0, &w, pix, gh, gw, nblk, x, out, ws, fl)); };
        run(f, outs);
        down("x.f32", x, (size_t)Np * KVIS_D * 4);
        if (out) down("out.f32", out, (size_t)Np / 4 * KVIS_OUT * 4);
        sm_vis_close(v);
        return 0;
    }
    fprintf(stderr, "用法見檔頭\n");
    return 2;
}
