// GGUF（原始基底 Q8_0 / BF16）用的 kops kernel 測試與量測：不旋轉的 producer（GDN、attention 合併、silu·mul、PLE 查表）寫的量化
// activation、BF16 的融合 hyper-connection（kops_hcb）、BF16 matvec 的兩個分開矩陣（indexer、ssm_beta_alpha）。
// 用法：
//   kops_gg test            正確性（合成的亂數資料；每項印 PASS / FAIL，有 FAIL 時結束碼 1）
//   kops_gg bench           時間（GPU 記憶體頻寬、kops_hcb 對「分開的 kernel」、producer 的官方版對不旋轉版）
//   kops_gg real <GGUF> <hc_down_inject 位移> <hc_up 位移> <hc_norm 位移> <idx_q 位移> <idx_k 位移> <beta_alpha 位移> <PLE 表位移> <PLE 列數>
//                           從真實的 GGUF 唯讀切幾個 tensor（pread / mmap，不整檔載入）跑一次：沒有 NaN / Inf、對 float64 參考、batch == alone
// 判準（test）：
//   - 不旋轉的 producer：與官方 rot = 0（不寫 yq）的輸出逐位元相同；量化（kops_qx）與 CPU 照 kq_qact.cuh 的算法由輸出重算的逐位元相同；
//     多序列（_ms / _vms）每一列與單獨呼叫逐位元相同；nb 個 token 一起與逐 token 呼叫逐位元相同
//   - kops_hcb：對 float64 參考的最大相對誤差（FP32 誤差，門檻 1e-5）；任何 nb（1 … SM_BMAX）的第 t 列與 nb = 1 單獨算第 t 個 token 逐位元相同；
//     xq 與 CPU 由 x 重算的逐位元相同
//   - BF16 matvec：indexer（q 512 列 + k 128 列）與 a / b（[beta | alpha] 的兩個視圖）nm = 2，nb 1 … SM_BMAX 與 nb = 1 逐位元相同
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <fcntl.h>
#include <functional>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include "kops.h"
#include "kq/kq.h" // KQ_QX_NS

#define CK(x)                                                                                                         \
    do {                                                                                                              \
        cudaError_t e_ = (x);                                                                                         \
        if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } \
    } while (0)
#define KK(x)                                                                                    \
    do {                                                                                         \
        int e_ = (x);                                                                            \
        if (e_) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, kops_err_str(e_)); exit(1); } \
    } while (0)

enum { D = KOPS_D, HC = KOPS_HC, HCD = KOPS_HCD, LR = KOPS_LR, NR = LR + HC, VH = KOPS_LIN_VH, C = KOPS_LIN_QKV, LZ = KOPS_LIN_Z };
enum { QY = KOPS_QH * KOPS_HDIM, QG = 2 * QY };
static cudaStream_t S;
static int g_fail = 0;
static void result(const char *name, bool ok, const char *fmt = "", ...) {
    char buf[512] = "";
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    printf("%-4s %-58s %s\n", ok ? "PASS" : "FAIL", name, buf);
    if (!ok) g_fail++;
}

// ---------------------------------------------------------------- 亂數、配置
static uint64_t rs = 0x9e3779b97f4a7c15ull;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (uint32_t)(rs >> 16); }
static float frnd() { return (rnd() & 0xffffff) / 16777216.0f * 2 - 1; } // [-1, 1)
static float nrnd() { float s = 0; for (int i = 0; i < 4; i++) s += frnd(); return s * 0.866f; } // 約常態（標準差 1）
static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16); }
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
template <typename T> static T *dnew(size_t n) { T *p; CK(cudaMalloc(&p, n * sizeof(T) + 16)); CK(cudaMemset(p, 0, n * sizeof(T) + 16)); return p; }
template <typename T> static T *dup(const std::vector<T> &v) { T *p = dnew<T>(v.size()); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p; }
template <typename T> static std::vector<T> dget(const T *p, size_t n) { std::vector<T> v(n); CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost)); return v; }
static std::vector<float> vrand(size_t n, float sc) { std::vector<float> v(n); for (auto &x : v) x = frnd() * sc; return v; }
static bool same(const void *a, const void *b, size_t bytes) { return memcmp(a, b, bytes) == 0; }

// ---------------------------------------------------------------- 量化好的 activation（kops_qx）：各段分開配置
struct QX {
    int8_t *q[3] = {nullptr, nullptr, nullptr};
    float *xs = nullptr;
    int K = 0, rows = 0;
    void alloc(int K_, int rows_) {
        K = K_; rows = rows_;
        for (int i = 0; i < 3; i++) q[i] = dnew<int8_t>((size_t)rows * K);
        xs = dnew<float>((size_t)rows * K / 64);
    }
    kops_qx view(int r = 0) const {
        kops_qx o;
        for (int i = 0; i < 3; i++) o.q[i] = q[i] + (size_t)r * K;
        o.xs = xs + (size_t)r * (K / 64);
        return o;
    }
    void clear() {
        for (int i = 0; i < 3; i++) CK(cudaMemset(q[i], 0, (size_t)rows * K));
        CK(cudaMemset(xs, 0, (size_t)rows * K / 64 * 4));
    }
};
// CPU 照 kq_qact.cuh 的 kq_qx_put4 重算：每一步都是 float 的單一捨入運算（volatile 擋住 FMA 合併）
static float vf(float x) { volatile float v = x; return v; }
static void qx_cpu(const float *y, int K, int rows, std::vector<int8_t> q[3], std::vector<float> &xs) {
    for (int i = 0; i < 3; i++) q[i].assign((size_t)rows * K, 0);
    xs.assign((size_t)rows * K / 64, 0);
    const float MG = 12582912.0f;
    for (int r = 0; r < rows; r++)
        for (int g = 0; g < K / 64; g++) {
            const float *v = y + (size_t)r * K + g * 64;
            float am = 0;
            for (int j = 0; j < 64; j++) am = fmaxf(am, fabsf(v[j]));
            const float inv = am > 0.f ? vf(127.f / am) : 0.f;
            for (int j = 0; j < 64; j++) {
                const float u = vf(v[j] * inv), m1 = vf(u + MG), r1 = vf(m1 - MG);
                const float e = vf(vf(u - r1) * 254.f), m2 = vf(e + MG), r2 = vf(m2 - MG);
                const float m3 = vf(vf(vf(e - r2) * 254.f) + MG);
                uint32_t b1, b2, b3;
                memcpy(&b1, &m1, 4); memcpy(&b2, &m2, 4); memcpy(&b3, &m3, 4);
                const size_t o = (size_t)r * K + g * 64 + j;
                q[0][o] = (int8_t)(b1 & 0xff); q[1][o] = (int8_t)(b2 & 0xff); q[2][o] = (int8_t)(b3 & 0xff);
            }
            xs[(size_t)r * (K / 64) + g] = KQ_QX_NS == 3 ? vf(am / (127.f * 254.f * 254.f)) : vf(am / (127.f * 254.f));
        }
}
// GPU 的 qx（rows 列）與 CPU 由 y 重算的比較
static bool qx_check(const QX &qx, int r0, int rows, const float *y_host) {
    std::vector<int8_t> q[3];
    std::vector<float> xs;
    qx_cpu(y_host, qx.K, rows, q, xs);
    for (int i = 0; i < KQ_QX_NS; i++) {
        auto g = dget(qx.q[i] + (size_t)r0 * qx.K, (size_t)rows * qx.K);
        if (!same(g.data(), q[i].data(), g.size())) return false;
    }
    auto gx = dget(qx.xs + (size_t)r0 * (qx.K / 64), (size_t)rows * qx.K / 64);
    return same(gx.data(), xs.data(), gx.size() * 4);
}
static bool qx_same(const QX &a, int ra, const QX &b, int rb, int rows) {
    for (int i = 0; i < KQ_QX_NS; i++) {
        auto x = dget(a.q[i] + (size_t)ra * a.K, (size_t)rows * a.K), y = dget(b.q[i] + (size_t)rb * b.K, (size_t)rows * b.K);
        if (!same(x.data(), y.data(), x.size())) return false;
    }
    auto x = dget(a.xs + (size_t)ra * (a.K / 64), (size_t)rows * a.K / 64), y = dget(b.xs + (size_t)rb * (b.K / 64), (size_t)rows * b.K / 64);
    return same(x.data(), y.data(), x.size() * 4);
}

// ================================================================ GDN：kops_gdn_step / _ms / _vms 的 rot = 0 + yq
static void t_gdn() {
    const int NBM = KOPS_NBMAX, SN = VH * 128 * 128;
    std::vector<float> cvh((size_t)NBM * C), gabh((size_t)NBM * 2 * VH), zh((size_t)NBM * LZ), Sh((size_t)SN), nwh(128);
    for (auto &x : cvh) x = frnd();
    for (int t = 0; t < NBM; t++)
        for (int j = 0; j < VH; j++) { gabh[t * 2 * VH + j] = -(0.01f + 0.99f * (frnd() * 0.5f + 0.5f)); gabh[t * 2 * VH + VH + j] = 0.1f + 0.4f * (frnd() + 1); }
    for (auto &x : zh) x = frnd() * 2;
    for (auto &x : Sh) x = frnd() * 0.1f;
    for (auto &x : nwh) x = 1 + frnd() * 0.1f;
    float *cv = dup(cvh), *gab = dup(gabh), *z = dup(zh), *S0 = dup(Sh), *nw = dup(nwh);
    const kops_w nwk = {nw, KOPS_F32};
    float *S1 = dnew<float>(SN), *S2 = dnew<float>(SN), *gy1 = dnew<float>((size_t)NBM * LZ), *gy2 = dnew<float>((size_t)NBM * LZ);
    QX q2, q3;
    q2.alloc(LZ, NBM);
    q3.alloc(LZ, NBM);
    bool okv = true, okq = true, oks = true;
    for (int nb = 1; nb <= NBM; nb++) {
        CK(cudaMemcpy(S1, S0, SN * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(S2, S0, SN * 4, cudaMemcpyDeviceToDevice));
        KK(kops_gdn_step(S, nb, cv, gab, S1, z, nwk, gy1, nullptr, nullptr, 0, 0, nullptr)); // 官方 rot = 0（不寫 yq）
        const kops_qx yq = q2.view();
        KK(kops_gdn_step(S, nb, cv, gab, S2, z, nwk, gy2, nullptr, nullptr, 0, 0, &yq));
        CK(cudaStreamSynchronize(S));
        auto a = dget(gy1, (size_t)nb * LZ), b = dget(gy2, (size_t)nb * LZ);
        okv &= same(a.data(), b.data(), a.size() * 4) && same(dget(S1, SN).data(), dget(S2, SN).data(), (size_t)SN * 4);
        okq &= qx_check(q2, 0, nb, b.data());
        // nb 個一起 vs 逐 token（新 kernel nb = 1 依序 nb 次）
        CK(cudaMemcpy(S1, S0, SN * 4, cudaMemcpyDeviceToDevice));
        for (int t = 0; t < nb; t++) {
            const kops_qx yt = q3.view(t);
            KK(kops_gdn_step(S, 1, cv + (size_t)t * C, gab + t * 2 * VH, S1, z + (size_t)t * LZ, nwk, gy1 + (size_t)t * LZ, nullptr, nullptr, 0, 0, &yt));
        }
        CK(cudaStreamSynchronize(S));
        oks &= same(dget(gy1, (size_t)nb * LZ).data(), b.data(), (size_t)nb * LZ * 4) && same(dget(S1, SN).data(), dget(S2, SN).data(), (size_t)SN * 4) &&
               qx_same(q2, 0, q3, 0, nb);
    }
    result("gdn_step rot=0+yq: gy、S 與官方 rot=0 逐位元 (nb 1…8)", okv);
    result("gdn_step rot=0+yq: yq 與 CPU 由 gy 重算逐位元 (nb 1…8)", okq);
    result("gdn_step rot=0+yq: nb 個一起 = 逐 token (nb 1…8)", oks);

    // 多序列：ns 個序列各自的狀態，第 i 個序列在第 rowmap[i] 列
    const int ns = 6;
    const int rowmap[ns] = {3, 0, 5, 1, 4, 2};
    std::vector<float *> Sm(ns), Sr(ns);
    std::vector<kops_seq> sqh(ns);
    memset(sqh.data(), 0, sizeof(kops_seq) * ns);
    for (int i = 0; i < ns; i++) {
        Sm[i] = dnew<float>(SN); Sr[i] = dnew<float>(SN);
        std::vector<float> si((size_t)SN);
        for (auto &x : si) x = frnd() * 0.1f;
        CK(cudaMemcpy(Sm[i], si.data(), SN * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(Sr[i], si.data(), SN * 4, cudaMemcpyHostToDevice));
        sqh[i].S = Sm[i]; sqh[i].row = rowmap[i]; sqh[i].n = 1;
    }
    kops_seq *sqd = dnew<kops_seq>(ns);
    CK(cudaMemcpy(sqd, sqh.data(), sizeof(kops_seq) * ns, cudaMemcpyHostToDevice));
    {
        q2.clear(); q3.clear();
        const kops_qx yq = q2.view();
        KK(kops_gdn_step_ms(S, ns, sqd, 0, cv, gab, z, nwk, gy2, 0, &yq));
        for (int i = 0; i < ns; i++) {
            const int r = rowmap[i];
            const kops_qx yt = q3.view(r);
            KK(kops_gdn_step(S, 1, cv + (size_t)r * C, gab + r * 2 * VH, Sr[i], z + (size_t)r * LZ, nwk, gy1 + (size_t)r * LZ, nullptr, nullptr, 0, 0, &yt));
        }
        CK(cudaStreamSynchronize(S));
        bool ok = same(dget(gy1, (size_t)ns * LZ).data(), dget(gy2, (size_t)ns * LZ).data(), (size_t)ns * LZ * 4) && qx_same(q2, 0, q3, 0, ns);
        for (int i = 0; i < ns; i++) ok &= same(dget(Sm[i], SN).data(), dget(Sr[i], SN).data(), (size_t)SN * 4);
        result("gdn_step_ms rot=0+yq: 每列 = 單獨 nb=1 (ns 6，列亂序)", ok);
    }
    // 驗證的多序列：序列 i 有 n_i 個 token（延後寫回、寫待重放緩衝區）
    {
        const int nv = 3, nn[nv] = {3, 1, 4}, rr[nv] = {0, 3, 4}; // 列 0–2、3、4–7
        std::vector<kops_seq> vq(nv);
        memset(vq.data(), 0, sizeof(kops_seq) * nv);
        std::vector<float *> pm(nv), pr(nv), Vm(nv), Vr(nv);
        std::vector<kops_spec *> spm(nv), spr(nv);
        int nmax = 0;
        for (int i = 0; i < nv; i++) {
            nmax = nn[i] > nmax ? nn[i] : nmax;
            Vm[i] = dnew<float>(SN); Vr[i] = dnew<float>(SN);
            std::vector<float> si((size_t)SN);
            for (auto &x : si) x = frnd() * 0.1f;
            CK(cudaMemcpy(Vm[i], si.data(), SN * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(Vr[i], si.data(), SN * 4, cudaMemcpyHostToDevice));
            pm[i] = dnew<float>((size_t)2 * KOPS_GDN_PEND); pr[i] = dnew<float>((size_t)2 * KOPS_GDN_PEND);
            spm[i] = dnew<kops_spec>(1); spr[i] = dnew<kops_spec>(1); // J = 0、par = 0
            vq[i].S = Vm[i]; vq[i].row = rr[i]; vq[i].n = nn[i]; vq[i].sp = spm[i]; vq[i].gdn_pend = pm[i];
        }
        kops_seq *vqd = dnew<kops_seq>(nv);
        CK(cudaMemcpy(vqd, vq.data(), sizeof(kops_seq) * nv, cudaMemcpyHostToDevice));
        q2.clear(); q3.clear();
        CK(cudaMemset(gy1, 0, (size_t)NBM * LZ * 4)); CK(cudaMemset(gy2, 0, (size_t)NBM * LZ * 4));
        const kops_qx yq = q2.view();
        KK(kops_gdn_step_vms(S, nv, nmax, vqd, 0, cv, gab, z, nwk, gy2, 0, &yq));
        for (int i = 0; i < nv; i++) {
            const int r = rr[i];
            const kops_qx yt = q3.view(r);
            KK(kops_gdn_step(S, nn[i], cv + (size_t)r * C, gab + r * 2 * VH, Vr[i], z + (size_t)r * LZ, nwk, gy1 + (size_t)r * LZ, spr[i], pr[i], 1, 0, &yt));
        }
        CK(cudaStreamSynchronize(S));
        bool ok = same(dget(gy1, (size_t)8 * LZ).data(), dget(gy2, (size_t)8 * LZ).data(), (size_t)8 * LZ * 4) && qx_same(q2, 0, q3, 0, 8);
        for (int i = 0; i < nv; i++)
            ok &= same(dget(Vm[i], SN).data(), dget(Vr[i], SN).data(), (size_t)SN * 4) &&
                  same(dget(pm[i], 2 * KOPS_GDN_PEND).data(), dget(pr[i], 2 * KOPS_GDN_PEND).data(), (size_t)2 * KOPS_GDN_PEND * 4);
        result("gdn_step_vms rot=0+yq: 每段 = 單獨 (n 3/1/4，延後寫回)", ok);
        auto y = dget(gy2, (size_t)8 * LZ);
        result("gdn_step_vms rot=0+yq: yq 與 CPU 由 gy 重算逐位元", qx_check(q2, 0, 8, y.data()));
    }
}

// ================================================================ attention：kops_attn / _ms 的 rot = 0 + yq
struct KV1 {
    kops_kv kv;
    char *mem;
};
static KV1 kv_new(int cap) {
    const int npt = cap / KOPS_KV_PAGE;
    KV1 r;
    r.mem = dnew<char>((size_t)npt * KOPS_KV_LBYTES);
    std::vector<uint16_t> fill((size_t)npt * KOPS_KV_LBYTES / 2);
    for (auto &x : fill) x = __half_as_ushort(__float2half(frnd()));
    CK(cudaMemcpy(r.mem, fill.data(), fill.size() * 2, cudaMemcpyHostToDevice));
    std::vector<uint64_t> pt(npt);
    for (int i = 0; i < npt; i++) pt[i] = (uint64_t)(uintptr_t)(r.mem + (size_t)(npt - 1 - i) * KOPS_KV_LBYTES);
    uint64_t *ptd = dup(pt);
    r.kv = {ptd, 0, cap};
    return r;
}
static void t_attn() {
    const int cap = 4096, NBM = KOPS_NBMAX;
    const int npos = 2, P[npos] = {300, 3000}; // dense、稀疏（> 2048）
    KV1 kv = kv_new(cap);
    std::vector<float> qh((size_t)NBM * QY), qgh((size_t)NBM * QG), iqh((size_t)NBM * 512);
    for (auto &x : qh) x = frnd();
    for (auto &x : qgh) x = frnd() * 2;
    for (auto &x : iqh) x = frnd();
    float *q = dup(qh), *qg = dup(qgh), *iq = dup(iqh);
    const int smax = cap / 4 + 8;
    float *score = dnew<float>((size_t)NBM * smax), *part = dnew<float>((size_t)NBM * KOPS_ATT_NCH * KOPS_QH * KOPS_ATT_PST);
    uint32_t *sel = dnew<uint32_t>((size_t)NBM * 512);
    void *ws = dnew<char>(kops_attn_ws_bytes(cap));
    float *y1 = dnew<float>((size_t)NBM * QY), *y2 = dnew<float>((size_t)NBM * QY);
    int32_t *pos = dnew<int32_t>(1);
    QX qa, qb;
    qa.alloc(QY, NBM);
    qb.alloc(QY, NBM);
    bool okv = true, okq = true;
    for (int pi = 0; pi < npos; pi++)
        for (int nb = 1; nb <= NBM; nb++) {
            CK(cudaMemcpy(pos, &P[pi], 4, cudaMemcpyHostToDevice));
            KK(kops_qsa_select(S, nb, pos, iq, &kv.kv, score, smax, sel));
            KK(kops_attn(S, nb, pos, q, &kv.kv, sel, 0, qg, part, ws, y1, 0, nullptr));
            const kops_qx yq = qa.view();
            KK(kops_attn(S, nb, pos, q, &kv.kv, sel, 0, qg, part, ws, y2, 0, &yq));
            CK(cudaStreamSynchronize(S));
            auto a = dget(y1, (size_t)nb * QY), b = dget(y2, (size_t)nb * QY);
            okv &= same(a.data(), b.data(), a.size() * 4);
            okq &= qx_check(qa, 0, nb, b.data());
        }
    result("attn rot=0+yq: y 與官方 rot=0 逐位元 (位置 300/3000，nb 1…8)", okv);
    result("attn rot=0+yq: yq 與 CPU 由 y 重算逐位元", okq);
    // 多序列：各自的 KV、位置；序列 i 在第 rowmap[i] 列
    const int ns = 5, rowmap[ns] = {2, 4, 0, 3, 1}, ps[ns] = {100, 2500, 700, 3500, 2049};
    std::vector<KV1> kvs;
    std::vector<kops_seq> sqh(ns);
    memset(sqh.data(), 0, sizeof(kops_seq) * ns);
    std::vector<int32_t *> pd(ns);
    for (int i = 0; i < ns; i++) {
        kvs.push_back(kv_new(cap));
        pd[i] = dup(std::vector<int32_t>{ps[i]});
        sqh[i].pos = pd[i]; sqh[i].row = rowmap[i]; sqh[i].n = 1; sqh[i].kv[0] = kvs[i].kv;
    }
    kops_seq *sqd = dnew<kops_seq>(ns);
    CK(cudaMemcpy(sqd, sqh.data(), sizeof(kops_seq) * ns, cudaMemcpyHostToDevice));
    void *wsm = dnew<char>(kops_attn_ms_ws_stride(cap) * ns);
    qa.clear(); qb.clear();
    KK(kops_qsa_select_ms(S, ns, sqd, 0, cap, iq, score, smax, sel));
    const kops_qx yq = qa.view();
    KK(kops_attn_ms(S, ns, sqd, 0, cap, q, sel, 0, qg, part, wsm, y2, 0, &yq));
    CK(cudaStreamSynchronize(S));
    auto ym = dget(y2, (size_t)ns * QY);
    for (int i = 0; i < ns; i++) {
        const int r = rowmap[i];
        const kops_qx yt = qb.view(r);
        KK(kops_attn(S, 1, pd[i], q + (size_t)r * QY, &kvs[i].kv, sel + r * 512, 0, qg + (size_t)r * QG, part, ws, y1 + (size_t)r * QY, 0, &yt));
    }
    CK(cudaStreamSynchronize(S));
    result("attn_ms rot=0+yq: 每列 = 單獨 nb=1 (ns 5，含稀疏)", same(dget(y1, (size_t)ns * QY).data(), ym.data(), (size_t)ns * QY * 4) && qx_same(qa, 0, qb, 0, ns));
    result("attn_ms rot=0+yq: yq 與 CPU 由 y 重算逐位元", qx_check(qa, 0, ns, ym.data()));
}

// ================================================================ silu·mul（不旋轉）+ yq
static void t_silu() {
    const int rows = 9, n = 512;
    auto gh = vrand((size_t)rows * n, 6), uh = vrand((size_t)rows * n, 3);
    float *g = dup(gh), *u = dup(uh), *y1 = dnew<float>((size_t)rows * n), *y2 = dnew<float>((size_t)rows * n);
    QX qq;
    qq.alloc(n, rows);
    KK(kops_silu_mul(S, rows * n, g, u, y1));
    const kops_qx yq = qq.view();
    KK(kops_silu_mul_qx(S, rows, n, g, u, y2, &yq));
    CK(cudaStreamSynchronize(S));
    auto a = dget(y1, (size_t)rows * n), b = dget(y2, (size_t)rows * n);
    double mx = 0, ma = 0;
    for (size_t i = 0; i < b.size(); i++) {
        const double r = gh[i] / (1 + exp(-(double)gh[i])) * uh[i];
        mx = fmax(mx, fabs(b[i] - r)); ma = fmax(ma, fabs(r));
    }
    result("silu_mul_qx: y 與 kops_silu_mul 逐位元", same(a.data(), b.data(), a.size() * 4));
    result("silu_mul_qx: y 對 float64", mx / ma < 1e-6, "max|err| / max|ref| = %.2e（__expf）", mx / ma);
    result("silu_mul_qx: yq 與 CPU 由 y 重算逐位元", qx_check(qq, 0, rows, b.data()));
}

// ================================================================ PLE 不旋轉查表（合成 Q8_0 表）
static void ple_check(const kops_ple_tab &tab, const char *tag, int ntok) {
    // token 歷史（前兩個 EOS），一部分放 EOS 測切斷
    std::vector<int32_t> hist(ntok + 2);
    hist[0] = hist[1] = tab.eos;
    for (int i = 0; i < ntok; i++) hist[i + 2] = (rnd() % 7 == 0) ? tab.eos : (int32_t)(rnd() % 248320);
    // CPU（不旋轉）
    kops_ple_cpu *c = kops_ple_cpu_new_raw(&tab, 1, nullptr);
    if (!c) { result("ple raw: cpu_new_raw", false); return; }
    std::vector<float> ec((size_t)ntok * D);
    kops_ple_gather(c, hist.data(), 2, ntok, ec.data());
    kops_ple_cpu_free(c);
    // CPU 對直接解量化（fp16 d·int8，一次捨入）
    bool okc = true;
    for (int p = 0; p < ntok && okc; p++) {
        uint64_t rows[16];
        kops_ple_rows(&tab, hist.data(), p + 2, rows);
        for (int h = 0; h < 16; h++) {
            const uint8_t *r = tab.tab + rows[h] * 136;
            for (int k = 0; k < 4; k++) {
                uint16_t dh;
                memcpy(&dh, r + k * 34, 2);
                const float d = __half2float(__ushort_as_half(dh));
                for (int j = 0; j < 32; j++) okc &= ec[(size_t)p * D + h * 128 + k * 32 + j] == vf(d * (float)(int8_t)r[k * 34 + 2 + j]);
            }
        }
    }
    int32_t *hd = dup(hist), *pos = dnew<int32_t>(1);
    float *eg = dnew<float>((size_t)ntok * D);
    QX qe;
    qe.alloc(D, ntok);
    for (int p0 = 0; p0 < ntok;) { // nb 1…8 輪流
        const int nb = 1 + (p0 % 8) < ntok - p0 ? 1 + (p0 % 8) : ntok - p0;
        CK(cudaMemcpy(pos, &p0, 4, cudaMemcpyHostToDevice));
        const kops_qx eq = qe.view(p0);
        KK(kops_ple_gather_raw(S, nb, &tab, hd, pos, eg + (size_t)p0 * D, &eq));
        CK(cudaStreamSynchronize(S));
        p0 += nb;
    }
    auto e = dget(eg, (size_t)ntok * D);
    char nm[160];
    snprintf(nm, sizeof nm, "ple raw %s: CPU = fp16 d·int8 (%d 個位置)", tag, ntok);
    result(nm, okc);
    snprintf(nm, sizeof nm, "ple raw %s: GPU = CPU 逐位元 (nb 1…8)", tag);
    result(nm, same(e.data(), ec.data(), e.size() * 4));
    snprintf(nm, sizeof nm, "ple raw %s: eq 與 CPU 由 e 重算逐位元", tag);
    result(nm, qx_check(qe, 0, ntok, e.data()));
    // 多序列：序列 i 的位置 i（各自的歷史 = 同一份），寫第 ntok-1-i 列
    const int ns = ntok < 16 ? ntok : 16;
    std::vector<kops_seq> sqh(ns);
    memset(sqh.data(), 0, sizeof(kops_seq) * ns);
    std::vector<int32_t> ph(ns);
    for (int i = 0; i < ns; i++) ph[i] = i;
    int32_t *pd = dup(ph);
    for (int i = 0; i < ns; i++) { sqh[i].pos = pd + i; sqh[i].hist = hd; sqh[i].row = ns - 1 - i; }
    kops_seq *sqd = dup(sqh);
    float *em = dnew<float>((size_t)ns * D);
    QX qm;
    qm.alloc(D, ns);
    const kops_qx eq = qm.view();
    KK(kops_ple_gather_raw_ms(S, ns, &tab, sqd, em, &eq));
    CK(cudaStreamSynchronize(S));
    auto m = dget(em, (size_t)ns * D);
    bool okm = true;
    for (int i = 0; i < ns; i++) okm &= same(&m[(size_t)(ns - 1 - i) * D], &ec[(size_t)i * D], D * 4) && qx_same(qm, ns - 1 - i, qe, i, 1);
    snprintf(nm, sizeof nm, "ple raw_ms %s: 每列 = 單獨 (ns %d，列反序)", tag, ns);
    result(nm, okm);
}
static void t_ple() {
    // 合成表：16 個 head 的大小（質數）、Q8_0 每列 136 位元組，表的起點故意不對齊（GGUF 的表 % 4096 = 3136）
    static const int64_t SZ[16] = {1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097};
    kops_ple_tab t = {};
    int64_t off = 0;
    for (int h = 0; h < 16; h++) { t.off[h] = off; t.size[h] = SZ[h]; off += SZ[h]; }
    t.nrows = (uint64_t)off;
    t.mult[0] = 23703573157769; t.mult[1] = 20109073645365; t.mult[2] = 8052911324071;
    t.eos = 248044; t.fmt = KOPS_Q8_0; t.dim = 128;
    uint8_t *buf;
    CK(cudaMallocHost(&buf, t.nrows * 136 + 4096));
    uint8_t *tab = buf + 3136 % 64 + 8; // 不對齊（8 的倍數，同 GGUF）
    for (uint64_t r = 0; r < t.nrows; r++)
        for (int k = 0; k < 4; k++) {
            uint8_t *b = tab + r * 136 + k * 34;
            const uint16_t dh = __half_as_ushort(__float2half(0.02f * (0.5f + (rnd() & 255) / 256.0f)));
            memcpy(b, &dh, 2);
            for (int j = 0; j < 32; j++) b[2 + j] = (uint8_t)(int8_t)((int)(rnd() % 255) - 127);
        }
    t.tab = tab;
    ple_check(t, "合成 Q8_0", 40);
    CK(cudaFreeHost(buf));
}

// ================================================================ BF16 hyper-connection（kops_hcb）
struct HCW {
    uint16_t *di, *up; // down_inject [NR][HCD]、up [HCD][LR]
    float *norm;
    std::vector<uint16_t> hdi, hup;
    std::vector<float> hnorm;
};
static HCW hcw_rand(float sd, float su) {
    HCW w;
    w.hdi.resize((size_t)NR * HCD);
    w.hup.resize((size_t)HCD * LR);
    w.hnorm.resize(HCD);
    for (auto &x : w.hdi) x = f2bf(nrnd() * sd);
    for (auto &x : w.hup) x = f2bf(nrnd() * su);
    for (auto &x : w.hnorm) x = 1 + frnd() * 0.2f;
    w.di = dup(w.hdi); w.up = dup(w.hup); w.norm = dup(w.hnorm);
    return w;
}
// float64 參考：一個 token。h [HCD]（就地寫 h'）、out [D]、inj [HC·HC]（NULL = 不套殘差）→ x [D]、io [HC·HC]（inject 時）
static void hc_ref(const HCW &w, bool inject, double *h, const float *out, const float *inj, double *x, double *io) {
    if (out) {
        for (int s = 0; s < HC; s++) {
            double t = 0;
            for (int k = 0; k < HC; k++) t += inj[k * HC + s];
            const double js = 2 / (1 + exp(-t / HC));
            for (int i = 0; i < D; i++) h[s * D + i] += out[i] * js;
        }
    }
    std::vector<double> hn(HCD), d(LR);
    for (int s = 0; s < HC; s++) {
        double ss = 0;
        for (int i = 0; i < D; i++) ss += h[s * D + i] * h[s * D + i];
        const double r = 1 / sqrt(ss / D + 1e-6);
        for (int i = 0; i < D; i++) hn[s * D + i] = h[s * D + i] * r * w.hnorm[s * D + i];
    }
    for (int r = 0; r < NR; r++) {
        if (r >= LR && !inject) break;
        double a = 0;
        const uint16_t *wr = &w.hdi[(size_t)r * HCD];
        for (int c = 0; c < HCD; c++) a += (double)bf2f(wr[c]) * hn[c];
        if (r < LR) d[r] = a / HC / (1 + exp(-a / HC));
        else io[r - LR] = a;
    }
    if (inject) for (int q = HC; q < HC * HC; q++) io[q] = 0;
    for (int i = 0; i < D; i++) {
        double m = 0;
        for (int s = 0; s < HC; s++) {
            double u = 0;
            const uint16_t *wr = &w.hup[(size_t)(s * D + i) * LR];
            for (int k = 0; k < LR; k++) u += (double)bf2f(wr[k]) * d[k];
            m += hn[s * D + i] / (1 + exp(-u));
        }
        x[i] = m / HC;
    }
}
static double relerr(const float *g, const double *r, size_t n) {
    double mx = 0, ma = 0;
    for (size_t i = 0; i < n; i++) { mx = fmax(mx, fabs(g[i] - r[i])); ma = fmax(ma, fabs(r[i])); }
    return ma > 0 ? mx / ma : mx;
}
static bool finite_all(const float *v, size_t n) { for (size_t i = 0; i < n; i++) if (!isfinite(v[i])) return false; return true; }
// kops_hcb 的完整檢查（tag：合成 / 真實權重）
static void hcb_check(const HCW &w, const char *tag, float hsc, float osc) {
    const int NB = KOPS_HCB_NBMAX;
    auto hh = vrand((size_t)NB * HCD, hsc), oh = vrand((size_t)NB * D, osc), ih = vrand((size_t)NB * HC * HC, 1.5f);
    float *h0 = dup(hh), *out = dup(oh), *inj = dup(ih), *h = dnew<float>((size_t)NB * HCD), *x = dnew<float>((size_t)NB * D), *io = dnew<float>((size_t)NB * 16);
    float *ha = dnew<float>((size_t)NB * HCD), *xa = dnew<float>((size_t)NB * D), *ioa = dnew<float>((size_t)NB * 16);
    QX qx, qa;
    qx.alloc(D, NB);
    qa.alloc(D, NB);
    char nm[200];
    for (int mode = 0; mode < 3; mode++) { // 0：有殘差 + inject；1：沒有殘差 + inject；2：有殘差、mixer（沒有 inject）
        const bool apply = mode != 1, inject = mode != 2;
        const char *mn = mode == 0 ? "殘差+inject" : mode == 1 ? "無殘差+inject" : "殘差+mixer";
        const uint16_t *di = w.di, *ij = inject ? w.di + (size_t)LR * HCD : nullptr;
        // 單獨：第 t 個 token nb = 1
        CK(cudaMemcpy(ha, h0, (size_t)NB * HCD * 4, cudaMemcpyDeviceToDevice));
        CK(cudaMemset(ioa, 0, NB * 64));
        for (int t = 0; t < NB; t++) {
            const kops_qx q1 = qa.view(t);
            KK(kops_hcb(S, 1, ha + (size_t)t * HCD, apply ? out + (size_t)t * D : nullptr, inj + t * 16, w.norm, di, ij, w.up, ij ? ioa + t * 16 : nullptr,
                        xa + (size_t)t * D, &q1));
        }
        CK(cudaStreamSynchronize(S));
        auto xah = dget(xa, (size_t)NB * D), hah = dget(ha, (size_t)NB * HCD), ioah = dget(ioa, (size_t)NB * 16);
        // 參考（每 9 個 token 抽一個）
        double ex = 0, eh = 0, ei = 0;
        for (int t = 0; t < NB; t += 9) {
            std::vector<double> hr(hh.begin() + (size_t)t * HCD, hh.begin() + (size_t)(t + 1) * HCD), xr(D), ir(16, 0);
            hc_ref(w, inject, hr.data(), apply ? &oh[(size_t)t * D] : nullptr, &ih[t * 16], xr.data(), ir.data());
            ex = fmax(ex, relerr(&xah[(size_t)t * D], xr.data(), D));
            eh = fmax(eh, relerr(&hah[(size_t)t * HCD], hr.data(), HCD));
            if (inject) ei = fmax(ei, relerr(&ioah[t * 16], ir.data(), 16));
        }
        snprintf(nm, sizeof nm, "hcb %s %s: 對 float64 (x / h' / inj_out)", tag, mn);
        result(nm, ex < 1e-5 && eh < 1e-6 && ei < 1e-5 && finite_all(xah.data(), xah.size()), "%.2e / %.2e / %.2e", ex, eh, ei);
        snprintf(nm, sizeof nm, "hcb %s %s: xq 與 CPU 由 x 重算逐位元 (全部列)", tag, mn);
        result(nm, qx_check(qa, 0, NB, xah.data()));
        // batch：nb = 1 … NB，第 t 列 = 單獨
        int bad = 0, first = 0;
        for (int nb = 1; nb <= NB; nb++) {
            CK(cudaMemcpy(h, h0, (size_t)nb * HCD * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemset(io, 0, NB * 64));
            qx.clear();
            const kops_qx qv = qx.view();
            KK(kops_hcb(S, nb, h, apply ? out : nullptr, inj, w.norm, di, ij, w.up, ij ? io : nullptr, x, &qv));
            CK(cudaStreamSynchronize(S));
            const bool ok = same(dget(x, (size_t)nb * D).data(), xah.data(), (size_t)nb * D * 4) &&
                            same(dget(h, (size_t)nb * HCD).data(), hah.data(), (size_t)nb * HCD * 4) &&
                            (!inject || same(dget(io, (size_t)nb * 16).data(), ioah.data(), (size_t)nb * 64)) && qx_same(qx, 0, qa, 0, nb);
            if (!ok && !bad++) first = nb;
        }
        snprintf(nm, sizeof nm, "hcb %s %s: nb 1…SM_BMAX 每列 = nb=1 單獨 (x、h'、inj_out、xq)", tag, mn);
        result(nm, bad == 0, bad ? "%d 個 nb 不同，第一個 nb=%d" : "", bad, first);
    }
}
static void t_hcb() {
    HCW w = hcw_rand(0.02f, 0.05f);
    hcb_check(w, "合成", 1.0f, 0.5f);
}

// ================================================================ BF16 matvec 的兩個分開矩陣（GGUF 的 indexer q / k、ssm_beta_alpha 的兩個視圖）
static void mv2_check(const char *tag, const uint16_t *W0, int N0, const uint16_t *W1, int N1, const std::vector<uint16_t> &h0, const std::vector<uint16_t> &h1,
                      int ldy, int y1off) {
    const int NB = SM_BMAX;
    auto xh = vrand((size_t)NB * D, 1);
    float *xd = dup(xh), *y = dnew<float>((size_t)NB * ldy), *ya = dnew<float>((size_t)NB * ldy);
    for (int t = 0; t < NB; t++) {
        kops_mv m[2] = {{W0, N0, ya + (size_t)t * ldy, ldy}, {W1, N1, ya + (size_t)t * ldy + y1off, ldy}};
        KK(kops_bf16_mv(S, 1, 2, m, D, xd + (size_t)t * D, D));
    }
    CK(cudaStreamSynchronize(S));
    auto yah = dget(ya, (size_t)NB * ldy);
    int bad = 0;
    for (int nb = 2; nb <= NB; nb++) {
        CK(cudaMemset(y, 0, (size_t)NB * ldy * 4));
        kops_mv m[2] = {{W0, N0, y, ldy}, {W1, N1, y + y1off, ldy}};
        KK(kops_bf16_mv(S, nb, 2, m, D, xd, D));
        CK(cudaStreamSynchronize(S));
        bad += !same(dget(y, (size_t)nb * ldy).data(), yah.data(), (size_t)nb * ldy * 4);
    }
    double e = 0, ma = 0;
    for (int t = 0; t < NB; t += 7)
        for (int n = 0; n < N0 + N1; n++) {
            const uint16_t *wr = n < N0 ? &h0[(size_t)n * D] : &h1[(size_t)(n - N0) * D];
            double r = 0;
            for (int k = 0; k < D; k++) r += (double)bf2f(wr[k]) * xh[(size_t)t * D + k];
            const float g = yah[(size_t)t * ldy + (n < N0 ? n : y1off + n - N0)];
            e = fmax(e, fabs(g - r)); ma = fmax(ma, fabs(r));
        }
    char nm[160];
    snprintf(nm, sizeof nm, "bf16_mv nm=2 %s: nb 2…SM_BMAX = nb=1；對 float64", tag);
    result(nm, bad == 0 && e / ma < 1e-5 && finite_all(yah.data(), yah.size()), "%d 個 nb 不同；max|err| / max|ref| = %.2e", bad, e / ma);
}
static void t_mv2() {
    std::vector<uint16_t> q((size_t)512 * D), k((size_t)128 * D), ba((size_t)64 * D);
    for (auto &v : q) v = f2bf(nrnd() * 0.02f);
    for (auto &v : k) v = f2bf(nrnd() * 0.02f);
    for (auto &v : ba) v = f2bf(nrnd() * 0.02f);
    uint16_t *qd = dup(q), *kd = dup(k), *bad = dup(ba);
    mv2_check("indexer q[512]+k[128] → iqk[640]", qd, 512, kd, 128, q, k, 640, 512);
    // GGUF ssm_beta_alpha = [beta 32 | alpha 32]：a = 第 32 列起、b = 第 0 列起（零複製的兩個視圖），寫進引擎的 ab [a | b]
    std::vector<uint16_t> ah(ba.begin() + (size_t)32 * D, ba.end()), bh(ba.begin(), ba.begin() + (size_t)32 * D);
    mv2_check("beta_alpha 視圖 → ab[a 32 | b 32]", bad + (size_t)32 * D, 32, bad, 32, ah, bh, 64, 32);
}

// ================================================================ 量測
// 讀頻寬：每個執行緒每輪 U 個 uint4（同時在途）
template <int U>
__global__ void k_bw(const uint4 *p, size_t n, uint32_t *sink) {
    uint32_t a = 0;
    const size_t T = (size_t)gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += T * U) {
        uint4 v[U];
#pragma unroll
        for (int k = 0; k < U; k++) v[k] = i + k * T < n ? __ldcs(p + i + k * T) : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int k = 0; k < U; k++) a ^= v[k].x ^ v[k].y ^ v[k].z ^ v[k].w;
    }
    if (a == 0x12345678u) sink[0] = a;
}
static float graph_us(int reps, int iters, const std::function<void(int)> &fn) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(S, cudaStreamCaptureModeThreadLocal));
    for (int r = 0; r < reps; r++) fn(r);
    CK(cudaStreamEndCapture(S, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    for (int i = 0; i < 3; i++) CK(cudaGraphLaunch(ge, S));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, S));
    for (int i = 0; i < iters; i++) CK(cudaGraphLaunch(ge, S));
    CK(cudaEventRecord(e1, S));
    CK(cudaEventSynchronize(e1));
    float ms;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    return ms * 1000 / iters / reps;
}
static double bw_measure() {
    const size_t bytes = (size_t)2 << 30;
    uint4 *p = dnew<uint4>(bytes / 16);
    uint32_t *sink = dnew<uint32_t>(1);
    int sms;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    double best = 0;
    for (int u : {1, 4})
    for (int bpm : {4, 8, 16})
        for (int rep = 0; rep < 3; rep++) {
            cudaEvent_t e0, e1;
            CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            CK(cudaEventRecord(e0, S));
            if (u == 1) k_bw<1><<<sms * bpm, 256, 0, S>>>(p, bytes / 16, sink);
            else k_bw<4><<<sms * bpm, 256, 0, S>>>(p, bytes / 16, sink);
            CK(cudaEventRecord(e1, S));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            const double gbs = bytes / (ms * 1e-3) / 1e9;
            printf("  bw：每輪 %d 個 uint4、%d blocks/SM 第 %d 次 %.1f GB/s\n", u, bpm, rep, gbs);
            if (gbs > best) best = gbs;
        }
    CK(cudaFree(p)); CK(cudaFree(sink));
    return best;
}
static void bench() {
    printf("== GPU 記憶體頻寬（讀 2 GiB，ld.global.cs）\n");
    const double bw = bw_measure();
    printf("  最佳 %.1f GB/s\n", bw);
    const double hcb_bytes = ((double)NR * HCD + (double)HCD * LR) * 2;
    printf("== kops_hcb（BF16 HC，每次讀權重 %.3f MB，下限 = %.2f µs @ %.1f GB/s；權重 24 份輪流、graph 重播，A/B 交替 2 輪）\n", hcb_bytes / 1e6,
           hcb_bytes / (bw * 1e9) * 1e6, bw);
    const int NW = 24, NB = KOPS_HCB_NBMAX;
    std::vector<uint16_t *> di(NW), up(NW);
    for (int i = 0; i < NW; i++) {
        std::vector<uint16_t> a((size_t)NR * HCD), b((size_t)HCD * LR);
        for (auto &x : a) x = f2bf(nrnd() * 0.02f);
        for (auto &x : b) x = f2bf(nrnd() * 0.05f);
        di[i] = dup(a); up[i] = dup(b);
    }
    std::vector<float> nh(HCD);
    for (auto &x : nh) x = 1 + frnd() * 0.2f;
    float *norm = dup(nh), *h = dup(vrand((size_t)NB * HCD, 1)), *out = dup(vrand((size_t)NB * D, 0.01f)), *inj = dup(vrand((size_t)NB * 16, 1));
    float *x = dnew<float>((size_t)NB * D), *io = dnew<float>((size_t)NB * 16);
    float *hn = dnew<float>((size_t)NB * HCD), *tt = dnew<float>((size_t)NB * NR), *act = dnew<float>((size_t)NB * LR), *u = dnew<float>((size_t)NB * HCD);
    QX qx;
    qx.alloc(D, NB);
    const kops_qx qv = qx.view();
    auto fused = [&](int nb) {
        return graph_us(NW, 20, [&](int r) { KK(kops_hcb(S, nb, h, out, inj, norm, di[r], di[r] + (size_t)LR * HCD, up[r], io, x, &qv)); });
    };
    auto split = [&](int nb) { // 分開的 kernel：hc_pre（不旋轉）→ bf16_mv(down_inject 260 列) → hc_act → bf16_mv(up) → hc_mix（不含 x 的量化）
        return graph_us(NW, 20, [&](int r) {
            KK(kops_hc_pre(S, nb, h, out, inj, norm, hn, nullptr));
            kops_mv md = {di[r], NR, tt, NR};
            KK(kops_bf16_mv(S, nb, 1, &md, HCD, hn, HCD));
            KK(kops_hc_act(S, nb, tt, NR, tt + LR, NR, act, io));
            kops_mv mu = {up[r], HCD, u, HCD};
            KK(kops_bf16_mv(S, nb, 1, &mu, LR, act, LR));
            KK(kops_hc_mix(S, nb, hn, u, x, nullptr));
        });
    };
    for (int pdl = 0; pdl < 2; pdl++) {
        kops_set_pdl(pdl);
        printf("  PDL %s\n  %4s %22s %22s %10s\n", pdl ? "開" : "關", "nb", "融合 kops_hcb µs", "分開 µs", "融合 GB/s");
        for (int nb : {1, 2, 3, 4, 5, 8, 16, 32, 64, 72, SM_BMAX}) {
            float f[2], sp[2];
            for (int k = 0; k < 2; k++) { f[k] = fused(nb); sp[k] = split(nb); }
            printf("  %4d %10.2f / %-10.2f %10.2f / %-10.2f %10.1f\n", nb, f[0], f[1], sp[0], sp[1], hcb_bytes / (fminf(f[0], f[1]) * 1e-6) / 1e9);
        }
    }
    printf("== producer：官方（rot = 1 + yq）對不旋轉（rot = 0 + yq），µs / 次（PDL 開）\n");
    kops_set_pdl(true);
    { // GDN：狀態 24 份輪流（每份 2 MB）
        const int SN = VH * 128 * 128;
        std::vector<float *> Sv(NW);
        for (int i = 0; i < NW; i++) Sv[i] = dup(vrand(SN, 0.1f));
        float *cv = dup(vrand((size_t)8 * C, 1)), *z = dup(vrand((size_t)8 * LZ, 1)), *gy = dnew<float>((size_t)8 * LZ);
        std::vector<float> gabh(8 * 64);
        for (int i = 0; i < 8 * 64; i++) gabh[i] = (i % 64) < 32 ? -0.05f : 0.5f;
        float *gab = dup(gabh), *nwv = dup(std::vector<float>(128, 1.0f));
        const kops_w nwk = {nwv, KOPS_F32};
        QX q;
        q.alloc(LZ, 8);
        const kops_qx yq = q.view();
        for (int nb : {1, 4, 8}) {
            float a[2], b[2];
            for (int k = 0; k < 2; k++) {
                a[k] = graph_us(NW, 20, [&](int r) { KK(kops_gdn_step(S, nb, cv, gab, Sv[r], z, nwk, gy, nullptr, nullptr, 0, 1, &yq)); });
                b[k] = graph_us(NW, 20, [&](int r) { KK(kops_gdn_step(S, nb, cv, gab, Sv[r], z, nwk, gy, nullptr, nullptr, 0, 0, &yq)); });
            }
            printf("  gdn_step nb=%d：官方 %.2f / %.2f，不旋轉 %.2f / %.2f（狀態讀寫 %.1f MB，下限 %.2f µs）\n", nb, a[0], a[1], b[0], b[1], 2.0 * SN * 4 / 1e6,
                   2.0 * SN * 4 / (bw * 1e9) * 1e6);
        }
    }
    { // shared expert 的 silu·mul（rows × 512）
        float *g = dup(vrand((size_t)SM_BMAX * 512, 3)), *uu = dup(vrand((size_t)SM_BMAX * 512, 3)), *y = dnew<float>((size_t)SM_BMAX * 512);
        QX q;
        q.alloc(512, SM_BMAX);
        const kops_qx yq = q.view();
        for (int rows : {1, 8, 72, SM_BMAX}) {
            float a[2], b[2];
            for (int k = 0; k < 2; k++) {
                a[k] = graph_us(NW, 20, [&](int) { KK(kops_silu_mul_fwht(S, rows, 512, g, uu, y, &yq)); });
                b[k] = graph_us(NW, 20, [&](int) { KK(kops_silu_mul_qx(S, rows, 512, g, uu, y, &yq)); });
            }
            printf("  silu_mul rows=%d：官方 fwht %.2f / %.2f，不旋轉 %.2f / %.2f\n", rows, a[0], a[1], b[0], b[1]);
        }
    }
    { // attention（nb 1，位置 3000）：合併換 kernel，整體時間
        const int cap = 4096;
        KV1 kv = kv_new(cap);
        float *q = dup(vrand((size_t)8 * QY, 1)), *qg = dup(vrand((size_t)8 * QG, 1)), *iq = dup(vrand((size_t)8 * 512, 1));
        const int smax = cap / 4 + 8;
        float *score = dnew<float>((size_t)8 * smax), *part = dnew<float>((size_t)8 * KOPS_ATT_NCH * KOPS_QH * KOPS_ATT_PST), *y = dnew<float>((size_t)8 * QY);
        uint32_t *sel = dnew<uint32_t>((size_t)8 * 512);
        void *ws = dnew<char>(kops_attn_ws_bytes(cap));
        int32_t *pos = dup(std::vector<int32_t>{3000});
        KK(kops_qsa_select(S, 1, pos, iq, &kv.kv, score, smax, sel));
        QX qq;
        qq.alloc(QY, 8);
        const kops_qx yq = qq.view();
        for (int nb : {1, 8}) {
            float a[2], b[2];
            for (int k = 0; k < 2; k++) {
                a[k] = graph_us(8, 20, [&](int) { KK(kops_attn(S, nb, pos, q, &kv.kv, sel, 0, qg, part, ws, y, 1, &yq)); });
                b[k] = graph_us(8, 20, [&](int) { KK(kops_attn(S, nb, pos, q, &kv.kv, sel, 0, qg, part, ws, y, 0, &yq)); });
            }
            printf("  attn nb=%d 位置 3000：官方 %.2f / %.2f，不旋轉 %.2f / %.2f\n", nb, a[0], a[1], b[0], b[1]);
        }
    }
}

static void hcprof(int nb) {
    const int NW = 24;
    std::vector<uint16_t *> di(NW), up(NW);
    for (int i = 0; i < NW; i++) {
        std::vector<uint16_t> a((size_t)NR * HCD), b((size_t)HCD * LR);
        for (auto &x : a) x = f2bf(nrnd() * 0.02f);
        for (auto &x : b) x = f2bf(nrnd() * 0.05f);
        di[i] = dup(a); up[i] = dup(b);
    }
    float *norm = dup(std::vector<float>(HCD, 1.0f)), *h = dup(vrand((size_t)nb * HCD, 1)), *out = dup(vrand((size_t)nb * D, 0.01f));
    float *inj = dup(vrand((size_t)nb * 16, 1)), *x = dnew<float>((size_t)nb * D), *io = dnew<float>((size_t)nb * 16);
    QX qx;
    qx.alloc(D, nb);
    const kops_qx qv = qx.view();
    printf("hcprof nb=%d：%.2f µs / 次\n", nb, graph_us(NW, 20, [&](int r) { KK(kops_hcb(S, nb, h, out, inj, norm, di[r], di[r] + (size_t)LR * HCD, up[r], io, x, &qv)); }));
}

// ================================================================ 真實 GGUF 的 tensor（唯讀切片）
static std::vector<uint8_t> pread_all(int fd, uint64_t off, size_t n) {
    std::vector<uint8_t> v(n);
    size_t got = 0;
    while (got < n) {
        const ssize_t r = pread(fd, v.data() + got, n - got, (off_t)(off + got));
        if (r <= 0) { fprintf(stderr, "pread 失敗\n"); exit(1); }
        got += (size_t)r;
    }
    return v;
}
template <typename T> static std::vector<T> as(const std::vector<uint8_t> &b) { std::vector<T> v(b.size() / sizeof(T)); memcpy(v.data(), b.data(), b.size()); return v; }
static void real(int argc, char **argv) {
    if (argc < 11) { fprintf(stderr, "用法見檔頭\n"); exit(2); }
    const char *path = argv[2];
    auto U = [&](int i) { return strtoull(argv[i], nullptr, 10); };
    const int fd = open(path, O_RDONLY);
    if (fd < 0) { perror(path); exit(1); }
    HCW w;
    w.hdi = as<uint16_t>(pread_all(fd, U(3), (size_t)NR * HCD * 2));
    w.hup = as<uint16_t>(pread_all(fd, U(4), (size_t)HCD * LR * 2));
    w.hnorm = as<float>(pread_all(fd, U(5), (size_t)HCD * 4));
    w.di = dup(w.hdi); w.up = dup(w.hup); w.norm = dup(w.hnorm);
    double nmin = 1e30, nmax = -1e30;
    for (float v : w.hnorm) { nmin = fmin(nmin, v); nmax = fmax(nmax, v); }
    printf("真實 hc_norm 範圍 [%.4f, %.4f]（已含 +1）\n", nmin, nmax);
    hcb_check(w, "真實", 1.0f, 0.5f);
    auto q = as<uint16_t>(pread_all(fd, U(6), (size_t)512 * D * 2)), k = as<uint16_t>(pread_all(fd, U(7), (size_t)128 * D * 2));
    auto ba = as<uint16_t>(pread_all(fd, U(8), (size_t)64 * D * 2));
    uint16_t *qd = dup(q), *kd = dup(k), *bad = dup(ba);
    mv2_check("真實 indexer", qd, 512, kd, 128, q, k, 640, 512);
    std::vector<uint16_t> ah(ba.begin() + (size_t)32 * D, ba.end()), bh(ba.begin(), ba.begin() + (size_t)32 * D);
    mv2_check("真實 beta_alpha 視圖", bad + (size_t)32 * D, 32, bad, 32, ah, bh, 64, 32);
    // PLE 表：mmap 整個檔（只有用到的列會讀進來），GPU 經 ATS 讀
    struct stat st;
    fstat(fd, &st);
    uint8_t *m = (uint8_t *)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    if (m == MAP_FAILED) { perror("mmap"); exit(1); }
    kops_ple_tab t = {};
    static const int64_t SZ[16] = {10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
                                   10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339};
    int64_t off = 0;
    for (int h = 0; h < 16; h++) { t.off[h] = off; t.size[h] = SZ[h]; off += SZ[h]; }
    t.mult[0] = 23703573157769; t.mult[1] = 20109073645365; t.mult[2] = 8052911324071;
    t.eos = 248044; t.fmt = KOPS_Q8_0; t.dim = 128;
    t.nrows = U(10);
    t.tab = m + U(9);
    printf("真實 PLE 表：位移 %llu（%% 4096 = %llu），%llu 列，Σ size = %lld\n", (unsigned long long)U(9), (unsigned long long)(U(9) % 4096),
           (unsigned long long)t.nrows, (long long)off);
    ple_check(t, "真實 Q8_0", 64);
    { // 查出的值都是有限值
        std::vector<int32_t> hist(66);
        hist[0] = hist[1] = 248044;
        for (int i = 0; i < 64; i++) hist[i + 2] = (int32_t)(rnd() % 248320);
        kops_ple_cpu *c = kops_ple_cpu_new_raw(&t, 1, nullptr);
        std::vector<float> e((size_t)64 * D);
        kops_ple_gather(c, hist.data(), 2, 64, e.data());
        kops_ple_cpu_free(c);
        result("ple raw 真實：64 個位置的 e 都是有限值", finite_all(e.data(), e.size()));
    }
    munmap(m, st.st_size);
    close(fd);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "用法：kops_gg test | bench | real …\n"); return 2; }
    CK(cudaStreamCreate(&S)); // 一般（blocking）stream：測試裡同步的 cudaMemcpy / cudaMemset（legacy stream）與它依序執行
    if (!strcmp(argv[1], "test")) {
        for (int pdl = 0; pdl < 2; pdl++) {
            kops_set_pdl(pdl);
            printf("---- PDL %s\n", pdl ? "開" : "關");
            t_gdn();
            t_attn();
            t_silu();
            t_ple();
            t_hcb();
            t_mv2();
        }
    } else if (!strcmp(argv[1], "bench")) {
        bench();
    } else if (!strcmp(argv[1], "hcprof") && argc > 2) { // nsys 用：kops_hcb nb = argv[2]，權重 24 份輪流、graph 重播 20 次
        hcprof(atoi(argv[2]));
    } else if (!strcmp(argv[1], "real")) {
        kops_set_pdl(true);
        real(argc, argv);
    } else {
        fprintf(stderr, "未知的命令 %s\n", argv[1]);
        return 2;
    }
    printf("%s（%d 項 FAIL）\n", g_fail ? "有 FAIL" : "全部 PASS", g_fail);
    return g_fail ? 1 : 0;
}
