// Qwen4 kernel（src/metal/kernels/q4_*.metal）的正確性檢查：亂數小張量，GPU 對 CPU 參考（FP64，式子同 qwenark 的 kops / kq）。
//   build/q4test <dense|hc|gdn|ple|moe|attn|mm>
// 每一級的參考都用上一級 GPU 的輸出當輸入。誤差 = max|gpu − ref| / rms(ref)；「逐位元」= 一次 n 個 token 與一次一個的結果相同
#include "../src/metal/gpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char SRC[] = {
#embed "../src/metal/kernels/q4_base.metal"
    ,
#embed "../src/metal/kernels/q4_dense.metal"
    ,
#embed "../src/metal/kernels/q4_hc.metal"
    ,
#embed "../src/metal/kernels/q4_gdn.metal"
    ,
#embed "../src/metal/kernels/q4_ple.metal"
    ,
#embed "../src/metal/kernels/q4_moe.metal"
    ,
#embed "../src/metal/kernels/q4_attn.metal"
    ,
#embed "../src/metal/kernels/q4_mm.metal"
};
#define EPS 1e-6
typedef unsigned u32;
typedef struct { u32 N, K, ldx, ldy, flags; } mv_args;
typedef struct { u32 T, N, K, ldy, flags, pad; uint64_t stride; } mm_args;
static sm_gpu *G;
static int fails;

static uint64_t rs = 88172645463325252ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs * 2685821657736338717ull; }
static double uni(void) { return (double)(rnd() >> 11) / 9007199254740992.0; }
static float gau(double s) { return (float)(s * sqrt(-2 * log(1 - uni())) * cos(6.283185307179586 * uni())); }
static double sig(double x) { return 1 / (1 + exp(-x)); }
static double silu(double x) { return x * sig(x); }

static sm_buf mk(size_t n) {
    sm_buf b;
    if (!sm_buf_new(G, n, &b)) { fprintf(stderr, "配置 %zu 位元組失敗\n", n); exit(1); }
    memset(b.ptr, 0, n);
    return b;
}
static sm_buf mkf(size_t n, double s) {
    sm_buf b = mk(n * 4);
    for (size_t i = 0; i < n; i++) ((float *)b.ptr)[i] = gau(s);
    return b;
}
static sm_buf mknorm(size_t n) { // norm 權重：1 附近
    sm_buf b = mk(n * 4);
    for (size_t i = 0; i < n; i++) ((float *)b.ptr)[i] = 1 + gau(0.2);
    return b;
}
static sm_buf mkq8(size_t rows, u32 K, double s) {
    sm_buf b = mk(rows * (K / 32) * 34);
    uint8_t *p = b.ptr;
    for (size_t i = 0; i < rows * (K / 32); i++, p += 34) {
        const _Float16 d = (_Float16)(s / 60 * (0.5 + uni()));
        memcpy(p, &d, 2);
        for (int j = 0; j < 32; j++) p[2 + j] = (uint8_t)(int8_t)((int)(rnd() % 255) - 127);
    }
    return b;
}
static uint16_t f2bf(float f) { // 四捨六入五成雙
    uint32_t u;
    memcpy(&u, &f, 4);
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1)) >> 16);
}
static double bf(const void *p, size_t i) {
    const uint32_t u = (uint32_t)((const uint16_t *)p)[i] << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
static sm_buf mkbf(size_t n, double s) {
    sm_buf b = mk(n * 2);
    for (size_t i = 0; i < n; i++) ((uint16_t *)b.ptr)[i] = f2bf(gau(s));
    return b;
}
static double q8(const void *w, u32 K, size_t row, u32 k) {
    const uint8_t *b = (const uint8_t *)w + row * (K / 32 * 34) + k / 32 * 34;
    _Float16 d;
    memcpy(&d, b, 2);
    return (double)d * (int8_t)b[2 + k % 32];
}
#define FP(b) ((float *)(b).ptr)
#define HP(b) ((_Float16 *)(b).ptr)

static sm_batch *B;
static void K_(const char *name) {
    sm_kernel *k = sm_kernel_get(G, name);
    if (!k) { fprintf(stderr, "沒有 kernel %s\n", name); exit(1); }
    sm_batch_kernel(B, k);
}
// 依序綁 buffer 0 … n−1（NULL：跳過）
#define RUN(name, gx, gy, gz, tx, setb, ...)                                                    \
    do {                                                                                        \
        const sm_buf *bs[] = {__VA_ARGS__};                                                     \
        B = sm_batch_begin(G, false);                                                           \
        K_(name);                                                                               \
        for (unsigned i = 0; i < sizeof bs / sizeof *bs; i++)                                   \
            if (bs[i]) sm_batch_buf(B, i, bs[i], 0);                                            \
        setb;                                                                                   \
        sm_batch_dispatch(B, gx, gy, gz, tx, 1, 1);                                             \
        if (sm_batch_end(B) < 0) { printf("%-16s GPU 執行失敗\n", name); fails++; exit(1); }     \
    } while (0)
#define BY(i, v) sm_batch_bytes(B, i, &(v), sizeof(v))

static void cmp(const char *name, const float *y, const double *r, size_t n, double tol) {
    double mx = 0, ss = 0;
    int bad = 0;
    for (size_t i = 0; i < n; i++) {
        const double e = fabs((double)y[i] - r[i]);
        if (!(e < 1e30)) bad = 1;
        if (e > mx) mx = e;
        ss += r[i] * r[i];
    }
    const double rel = mx / sqrt(ss / (double)n);
    const int ok = !bad && rel <= tol && ss > 0;
    printf("%-34s n=%-8zu 誤差 %.2e（容許 %.0e） %s\n", name, n, rel, tol, ok ? "通過" : "失敗");
    fails += !ok;
}
static void same(const char *name, int ok) {
    printf("%-34s %s\n", name, ok ? "通過" : "失敗");
    fails += !ok;
}
static double *D_(size_t n) { return calloc(n, sizeof(double)); }

// ---------------------------------------------------------------- dense
static void one_mv(const char *label, const char *kn, u32 N, u32 K, u32 flags, int isbf) {
    const u32 T = 3, per = K == 512 ? 64 : 32;
    sm_buf W = isbf ? mkbf((size_t)N * K, 0.02) : mkq8(N, K, 0.02), x = mkf(T * K, 1), y = mkf(T * N, 0.5), y1 = mk(T * N * 4), sc = mkf(T, 1);
    double *r = D_(T * N);
    for (u32 t = 0; t < T; t++)
        for (u32 n = 0; n < N; n++) {
            double s = 0;
            for (u32 k = 0; k < K; k++) s += (isbf ? bf(W.ptr, (size_t)n * K + k) : q8(W.ptr, K, n, k)) * FP(x)[t * K + k];
            if (flags & 2) s *= FP(sc)[t];
            r[t * N + n] = s + (flags & 1 ? FP(y)[t * N + n] : 0);
        }
    memcpy(y1.ptr, y.ptr, y.size < y1.size ? y.size : y1.size);
    mv_args a = {N, K, K, N, flags};
    RUN(kn, (N + per - 1) / per, T, 1, 256, BY(3, a), &W, &x, &y, NULL, &sc);
    cmp(label, FP(y), r, T * N, 2e-5);
    B = sm_batch_begin(G, false); // 只算第 2 個 token
    K_(kn);
    sm_batch_buf(B, 0, &W, 0); sm_batch_buf(B, 1, &x, 2 * K * 4); sm_batch_buf(B, 2, &y1, 2 * N * 4); BY(3, a); sm_batch_buf(B, 4, &sc, 8);
    sm_batch_dispatch(B, (N + per - 1) / per, 1, 1, 256, 1, 1);
    sm_batch_end(B);
    same("  逐位元（單獨一個 token）", !memcmp(FP(y) + 2 * N, FP(y1) + 2 * N, N * 4));
    free(r);
}
static void t_dense(void) {
    one_mv("q4_q8_mv 1024x2048", "q4_q8_mv", 1024, 2048, 0, 0);
    one_mv("q4_q8_mv 50x2048 累加+scale", "q4_q8_mv", 50, 2048, 3, 0);
    one_mv("q4_q8_mv 64x4096", "q4_q8_mv", 64, 4096, 0, 0);
    one_mv("q4_q8_mv512 2048x512 scale", "q4_q8_mv512", 2048, 512, 2, 0);
    one_mv("q4_bf_mv 257x2048", "q4_bf_mv", 257, 2048, 0, 1);
    const u32 T = 3;
    sm_buf g = mkf(T * 512, 2), u = mkf(T * 512, 1), y = mk(T * 2048);
    double *r = D_(T * 8192);
    for (u32 i = 0; i < T * 512; i++) r[i] = silu(FP(g)[i]) * FP(u)[i];
    RUN("q4_silu_mul", T * 4, 1, 1, 32, , &g, &u, &y);
    cmp("q4_silu_mul", FP(y), r, T * 512, 2e-6);
    sm_buf W = mkq8(100, 2048, 1), tok = mk(16), h = mk(T * 32768);
    const int tk[3] = {99, 0, 37};
    memcpy(tok.ptr, tk, 12);
    for (u32 i = 0; i < T * 8192; i++) r[i] = q8(W.ptr, 2048, (size_t)tk[i / 8192], i % 2048);
    RUN("q4_embed", 1, T, 1, 64, , &W, &tok, &h);
    cmp("q4_embed", FP(h), r, T * 8192, 1e-6);
    sm_buf out = mkf(T * 2048, 1), raw = mkf(T * 4, 4);
    for (u32 i = 0; i < T * 8192; i++) r[i] = FP(h)[i] + (double)FP(out)[i / 8192 * 2048 + i % 2048] * 2 * sig(FP(raw)[i / 2048] / 4);
    RUN("q4_resid", 4, 4, T, 128, , &h, &out, &raw);
    cmp("q4_resid", FP(h), r, T * 8192, 2e-6);
    sm_buf bad = mk(16);
    const u32 ld4 = 512;
    FP(out)[2048 + 77] = NAN;
    FP(out)[4096 + 2047] = -INFINITY;
    RUN("q4_nonfinite", 16, T, 1, 32, BY(2, ld4), &out, &bad);
    same("q4_nonfinite（列 1 NaN、列 2 -inf）", ((u32 *)bad.ptr)[0] == 0 && ((u32 *)bad.ptr)[1] == 1 && ((u32 *)bad.ptr)[2] == 1);
}

// ---------------------------------------------------------------- hyper-connection
static sm_buf mm_pad(u32 rows, u32 K) { return mk((size_t)((rows + 63) / 64 * 64 + 64) * K * 2); }
static void t_hc(void) {
    const u32 T = 3;
    sm_buf h = mkf(T * 8192, 3), h2 = mk(T * 32768), out = mkf(T * 2048, 1), raw = mkf(T * 4, 4), nm = mknorm(8192), Wdi = mkbf(260 * 8192, 0.02),
           Wu = mkbf(8192 * 256, 0.1), part = mk(T * 1040 * 4), rstd = mk(T * 16), ro = mk(T * 16), x = mk(T * 8192);
    memcpy(h2.ptr, h.ptr, T * 32768);
    double *hr = D_(T * 8192), *hn = D_(T * 8192), *tr = D_(T * 260), *rr = D_(T * 4), *xr = D_(T * 2048);
    for (u32 t = 0; t < T; t++) {
        for (u32 s = 0; s < 4; s++) {
            double ss = 0;
            for (u32 i = 0; i < 2048; i++) {
                const u32 o = t * 8192 + s * 2048 + i;
                hr[o] = FP(h)[o] + (double)FP(out)[t * 2048 + i] * 2 * sig(FP(raw)[t * 4 + s] / 4);
                ss += hr[o] * hr[o];
            }
            for (u32 i = 0; i < 2048; i++) hn[t * 8192 + s * 2048 + i] = hr[t * 8192 + s * 2048 + i] / sqrt(ss / 2048 + EPS) * FP(nm)[s * 2048 + i];
        }
        for (u32 r = 0; r < 260; r++)
            for (u32 i = 0; i < 8192; i++) tr[t * 260 + r] += bf(Wdi.ptr, r * 8192 + i) * hn[t * 8192 + i];
        for (u32 s = 0; s < 4; s++) rr[t * 4 + s] = tr[t * 260 + 256 + s];
        for (u32 i = 0; i < 8192; i++) {
            double u = 0;
            for (u32 k = 0; k < 256; k++) u += bf(Wu.ptr, i * 256 + k) * silu(tr[t * 260 + k] / 4);
            xr[t * 2048 + i % 2048] += sig(u) * hn[t * 8192 + i] / 4;
        }
    }
    const u32 a[2] = {1, 1};
    RUN("q4_hc_down", 33, 4, T, 256, BY(7, a), &h, &out, &raw, &nm, &Wdi, &part, &rstd);
    RUN("q4_hc_up", 128, T, 1, 256, BY(7, a), &h, &out, &raw, &nm, &Wu, &part, &rstd, NULL, &ro, &x);
    cmp("q4_hc_down+up：h（殘差）", FP(h), hr, T * 8192, 2e-6);
    cmp("q4_hc_down+up：inject", FP(ro), rr, T * 4, 2e-5);
    cmp("q4_hc_down+up：x", FP(x), xr, T * 2048, 2e-5);
    // prefill 版：同一組輸入
    sm_buf hnb = mm_pad(T, 8192), d = mm_pad(T, 256), trb = mk(T * 260 * 4), ub = mk(T * 32768), ro2 = mk(T * 16), x2 = mk(T * 8192);
    RUN("q4_hc_pre", 4, T, 1, 256, BY(5, a), &h2, &out, &raw, &nm, &hnb);
    mm_args m1 = {T, 260, 8192, 260, 0, 0, 0}, m2 = {T, 8192, 256, 8192, 0, 0, 0};
    const u32 ldt = 260;
    RUN("q4_mm_bf", 5, 1, 1, 128, BY(3, m1), &hnb, &Wdi, &trb, NULL, &rstd, &rstd);
    RUN("q4_hc_mid", 65, T, 1, 4, BY(3, ldt), &trb, &d, &ro2);
    RUN("q4_mm_bf", 128, 1, 1, 128, BY(3, m2), &d, &Wu, &ub, NULL, &rstd, &rstd);
    RUN("q4_hc_mix", 16, T, 1, 32, , &hnb, &ub, &x2);
    cmp("prefill HC：h（殘差）", FP(h2), hr, T * 8192, 2e-6);
    cmp("prefill HC：inject", FP(ro2), rr, T * 4, 3e-3);
    cmp("prefill HC：x", FP(x2), xr, T * 2048, 3e-3);
}

// ---------------------------------------------------------------- DeltaNet
static void t_gdn(void) {
    const u32 T = 3, one = 1;
    sm_buf qkv = mkf(T * 8192, 1), cw = mkf(8192 * 4, 0.5), st = mkf(3 * 8192, 1), st1 = mk(3 * 32768), cv = mk(T * 32768), cv1 = mk(T * 32768);
    memcpy(st1.ptr, st.ptr, 3 * 32768);
    double *r = D_(T * 8192);
    for (u32 g = 0; g < 8192; g++)
        for (u32 t = 0; t < T; t++) {
            double s = 0;
            for (u32 j = 0; j < 4; j++) s += (double)FP(cw)[g * 4 + j] * (t + j < 3 ? FP(st)[(t + j) * 8192 + g] : FP(qkv)[(t + j - 3) * 8192 + g]);
            r[t * 8192 + g] = silu(s);
        }
    RUN("q4_gdn_conv", 64, 1, 1, 128, BY(4, T), &qkv, &cw, &st, &cv);
    cmp("q4_gdn_conv", FP(cv), r, T * 8192, 2e-6);
    sm_buf ab = mkf(T * 64, 5), an = mk(128), dt = mkf(32, 2), gab = mk(T * 256);
    for (u32 j = 0; j < 32; j++) FP(an)[j] = -(float)exp(gau(1) - 2);
    FP(ab)[0] = 30; FP(ab)[1] = -25; FP(ab)[2] = -FP(dt)[2]; // softplus 的三段
    double *gr = D_(T * 64);
    double relmax = 0;
    for (u32 t = 0; t < T; t++)
        for (u32 j = 0; j < 32; j++) {
            const double xa = FP(ab)[t * 64 + j] + FP(dt)[j];
            gr[t * 64 + j] = FP(an)[j] * (xa > 20 ? xa : log1p(exp(xa)));
            gr[t * 64 + 32 + j] = sig(FP(ab)[t * 64 + 32 + j]);
        }
    RUN("q4_gdn_gate", 1, T, 1, 32, , &ab, &an, &dt, &gab);
    cmp("q4_gdn_gate", FP(gab), gr, T * 64, 2e-6);
    for (u32 i = 0; i < T * 64; i++) relmax = fmax(relmax, fabs(FP(gab)[i] / gr[i] - 1));
    printf("  逐元素相對誤差最大 %.2e\n", relmax);
    same("q4_gdn_gate 逐元素相對誤差 < 1e-5", relmax < 1e-5);
    sm_buf S = mkf(32 * 16384, 0.1), S1 = mk(32 * 65536), o = mk(T * 16384), o1 = mk(T * 16384), z = mkf(T * 4096, 1), nw = mknorm(128), gy = mk(T * 16384);
    memcpy(S1.ptr, S.ptr, 32 * 65536);
    double *Sr = D_(32 * 16384), *or = D_(T * 4096), *yr = D_(T * 4096);
    for (u32 i = 0; i < 32 * 16384; i++) Sr[i] = FP(S)[i];
    for (u32 t = 0; t < T; t++)
        for (u32 h = 0; h < 32; h++) {
            const float *c = FP(cv) + t * 8192, *q = c + (h / 2) * 128, *k = c + 2048 + (h / 2) * 128, *v = c + 4096 + h * 128;
            double sq = 0, sk = 0, so = 0;
            for (u32 i = 0; i < 128; i++) { sq += (double)q[i] * q[i]; sk += (double)k[i] * k[i]; }
            const double rq = 1 / sqrt(sq + EPS) / sqrt(128), rk = 1 / sqrt(sk + EPS), g = exp(FP(gab)[t * 64 + h]), be = FP(gab)[t * 64 + 32 + h];
            double *s = Sr + h * 16384, *oo = or + t * 4096 + h * 128;
            for (u32 j = 0; j < 128; j++) {
                double m = 0;
                for (u32 i = 0; i < 128; i++) { s[i * 128 + j] *= g; m += s[i * 128 + j] * k[i] * rk; }
                const double dl = be * (v[j] - m);
                for (u32 i = 0; i < 128; i++) { s[i * 128 + j] += k[i] * rk * dl; oo[j] += s[i * 128 + j] * q[i] * rq; }
                so += oo[j] * oo[j];
            }
            for (u32 j = 0; j < 128; j++) yr[t * 4096 + h * 128 + j] = oo[j] / sqrt(so / 128 + EPS) * FP(nw)[j] * sig(FP(z)[t * 4096 + h * 128 + j]);
        }
    RUN("q4_gdn_step", 32, 4, 1, 256, BY(4, T), &cv, &gab, &S, &o);
    cmp("q4_gdn_step：o", FP(o), or, T * 4096, 1e-5);
    cmp("q4_gdn_step：狀態 S", FP(S), Sr, 32 * 16384, 1e-5);
    RUN("q4_gdn_out", 4, T, 1, 256, , &o, &z, &nw, &gy);
    cmp("q4_gdn_out", FP(gy), yr, T * 4096, 2e-5);
    for (u32 t = 0; t < T; t++) { // 一次一個 token
        B = sm_batch_begin(G, false);
        K_("q4_gdn_conv");
        sm_batch_buf(B, 0, &qkv, t * 32768); sm_batch_buf(B, 1, &cw, 0); sm_batch_buf(B, 2, &st1, 0); sm_batch_buf(B, 3, &cv1, t * 32768); BY(4, one);
        sm_batch_dispatch(B, 64, 1, 1, 128, 1, 1);
        K_("q4_gdn_step");
        sm_batch_buf(B, 0, &cv1, t * 32768); sm_batch_buf(B, 1, &gab, t * 256); sm_batch_buf(B, 2, &S1, 0); sm_batch_buf(B, 3, &o1, t * 16384); BY(4, one);
        sm_batch_dispatch(B, 32, 4, 1, 256, 1, 1);
        sm_batch_end(B);
    }
    same("  逐位元（3 個一次 = 一次 1 個）", !memcmp(cv.ptr, cv1.ptr, T * 32768) && !memcmp(st.ptr, st1.ptr, 3 * 32768) &&
                                                   !memcmp(S.ptr, S1.ptr, 32 * 65536) && !memcmp(o.ptr, o1.ptr, T * 16384));
}

// ---------------------------------------------------------------- PLE
static void t_ple(void) {
    const u32 T = 5;
    struct { uint64_t mult[3], off[16], size[16], nrows; int eos; u32 pos; } a = {.mult = {0x9e3779b97f4a7c15ull, 0xbf58476d1ce4e5b9ull, 0x94d049bb133111ebull}, .eos = 7, .pos = 1};
    uint64_t n = 0;
    for (u32 h = 0; h < 16; h++) { a.size[h] = 101 + 2 * h; a.off[h] = n; n += a.size[h]; }
    a.nrows = n;
    sm_buf tab = mkq8(n, 128, 1), hist = mk(64), e = mk(T * 8192);
    const int hv[8] = {7, 7, 248000, 12345, 7, 99, 100, 101}; // 兩個 EOS、位置 0…5（位置 2 是 EOS：之後的 n-gram 要切斷）
    memcpy(hist.ptr, hv, 32);
    double *r = D_(T * 2048);
    for (u32 t = 0; t < T; t++)
        for (u32 h = 0; h < 16; h++) {
            const int *p = hv + a.pos + t + 2;
            const int64_t t0 = p[0], t1 = p[-1], t2 = p[-2], s1 = t1 != a.eos ? t1 : a.eos, s2 = t1 != a.eos && t2 != a.eos ? t2 : a.eos;
            uint64_t m = (uint64_t)t0 * a.mult[0] ^ (uint64_t)s1 * a.mult[1];
            if (h >= 8) m ^= (uint64_t)s2 * a.mult[2];
            for (u32 j = 0; j < 128; j++) r[t * 2048 + h * 128 + j] = q8(tab.ptr, 128, m % a.size[h] + a.off[h], j);
        }
    RUN("q4_ple_gather", 1, T, 1, 64, BY(3, a), &tab, &hist, &e);
    cmp("q4_ple_gather", FP(e), r, T * 2048, 1e-6);
    sm_buf h = mkf(T * 8192, 2), key = mkf(T * 8192, 1), val = mkf(T * 2048, 1), nk = mknorm(8192), nq = mknorm(8192), nc = mknorm(8192), cn = mk(T * 32768),
           cw = mkf(8192 * 4, 0.5), st = mkf(9 * 8192, 1);
    double *hr = D_(T * 8192), *cr = D_(T * 8192);
    for (u32 t = 0; t < T; t++)
        for (u32 s = 0; s < 4; s++) {
            const u32 o = t * 8192 + s * 2048;
            double sk = 0, sq = 0, g = 0, sv = 0;
            for (u32 i = 0; i < 2048; i++) { sk += pow(FP(key)[o + i], 2); sq += pow(FP(h)[o + i], 2); }
            const double rk = 1 / sqrt(sk / 2048 + EPS), rq = 1 / sqrt(sq / 2048 + EPS);
            for (u32 i = 0; i < 2048; i++) g += FP(key)[o + i] * rk * FP(nk)[s * 2048 + i] * FP(h)[o + i] * rq * FP(nq)[s * 2048 + i];
            g /= sqrt(2048);
            g = sqrt(fmax(fabs(g), 1e-6)) * (g > 0 ? 1 : g < 0 ? -1 : 0);
            for (u32 i = 0; i < 2048; i++) sv += pow(sig(g) * FP(val)[t * 2048 + i], 2);
            for (u32 i = 0; i < 2048; i++) {
                const double gt = sig(g) * FP(val)[t * 2048 + i];
                hr[o + i] = FP(h)[o + i] + gt;
                cr[o + i] = gt / sqrt(sv / 2048 + EPS) * FP(nc)[s * 2048 + i];
            }
        }
    RUN("q4_ple_gate", 4, T, 1, 256, , &h, &key, &val, &nk, &nq, &nc, &cn);
    cmp("q4_ple_gate：h", FP(h), hr, T * 8192, 1e-5);
    cmp("q4_ple_gate：cn", FP(cn), cr, T * 8192, 1e-5);
    double *sr = D_(9 * 8192);
    for (u32 c = 0; c < 8192; c++) {
        double f[9 + 5];
        for (u32 q = 0; q < 9; q++) f[q] = FP(st)[q * 8192 + c];
        for (u32 t = 0; t < T; t++) f[9 + t] = FP(cn)[t * 8192 + c];
        for (u32 t = 0; t < T; t++) {
            double s = 0;
            for (u32 j = 0; j < 4; j++) s += FP(cw)[c * 4 + j] * f[t + 3 * j];
            hr[t * 8192 + c] = FP(h)[t * 8192 + c] + silu(s);
        }
        for (u32 q = 0; q < 9; q++) sr[q * 8192 + c] = f[T + q];
    }
    RUN("q4_ple_conv", 64, 1, 1, 128, BY(4, T), &h, &cn, &cw, &st);
    cmp("q4_ple_conv：h", FP(h), hr, T * 8192, 2e-6);
    cmp("q4_ple_conv：狀態", FP(st), sr, 9 * 8192, 0);
}

// ---------------------------------------------------------------- MoE（12 個 expert 的合成權重；qwenark 的 slab 佈局）
static void moe_ref(const sm_buf *W, uint64_t slab, const float *x, u32 e, double *A, double *P) {
    const uint8_t *w = (const uint8_t *)W->ptr + e * slab;
    for (u32 j = 0; j < 512; j++) {
        double g = 0, u = 0;
        for (u32 k = 0; k < 2048; k++) { g += q8(w, 2048, j, k) * x[k]; u += q8(w, 2048, 512 + j, k) * x[k]; }
        A[j] = silu(g) * u;
    }
    for (u32 i = 0; i < 2048; i++) {
        P[i] = 0;
        for (u32 k = 0; k < 512; k++) P[i] += q8(w + 1024 * 2176, 512, i, k) * A[k];
    }
}
static void t_moe(void) {
    const u32 T = 100, NE = 12, P = T * 8; // T > 64：一個 expert 會超過 64 列，要切成兩塊
    const uint64_t slab = 1024 * 2176 + 2048 * 544;
    sm_buf W = mk(NE * slab), lg = mkf(T * 257, 1), ids = mk(P * 4), w8 = mk(P * 4), sg = mk(T * 4), x = mkf(T * 2048, 1), A = mk(P * 2048), Pb = mk(P * 8192),
           out = mkf(T * 2048, 0.1), out2 = mk(T * 8192);
    memcpy(out2.ptr, out.ptr, T * 8192);
    for (u32 e = 0; e < NE; e++) {
        sm_buf a = mkq8(1024, 2048, 0.02), b = mkq8(2048, 512, 0.05);
        memcpy((char *)W.ptr + e * slab, a.ptr, 1024 * 2176);
        memcpy((char *)W.ptr + e * slab + 1024 * 2176, b.ptr, 2048 * 544);
        sm_buf_free(&a); sm_buf_free(&b);
    }
    for (u32 t = 2; t < T; t++) for (u32 e = 0; e < NE; e++) FP(lg)[t * 257 + e] += 20; // 第 0、1 列測全部 256 個，其餘落在有權重的 12 個
    FP(lg)[257 + 200] = FP(lg)[257 + 31] = FP(lg)[257 + 32] = FP(lg)[257 + 3] = 9; // 同值：編號小的先
    RUN("q4_router_sel", T, 1, 1, 32, , &lg, &ids, &w8, &sg);
    int ok = 1;
    double *wr = D_(P), *sr = D_(T);
    for (u32 t = 0; t < T; t++) {
        char used[256] = {0};
        double s = 0, m = 0;
        for (u32 k = 0; k < 8; k++) {
            u32 b = 256;
            for (u32 e = 0; e < 256; e++) if (!used[e] && (b == 256 || FP(lg)[t * 257 + e] > FP(lg)[t * 257 + b])) b = e;
            used[b] = 1;
            ok &= ((u32 *)ids.ptr)[t * 8 + k] == b;
            if (!k) m = FP(lg)[t * 257 + b];
            s += wr[t * 8 + k] = exp(FP(lg)[t * 257 + b] - m);
        }
        for (u32 k = 0; k < 8; k++) wr[t * 8 + k] /= s;
        sr[t] = sig(FP(lg)[t * 257 + 256]);
    }
    same("q4_router_sel：top-8 編號與順序", ok);
    cmp("q4_router_sel：權重", FP(w8), wr, P, 2e-6);
    cmp("q4_router_sel：shared gate", FP(sg), sr, T, 1e-6);
    for (u32 i = 0; i < 16; i++) ((u32 *)ids.ptr)[i] = i % 8 + i / 8 * 3; // 前兩列換成有權重的 expert
    double *Ar = D_(P * 512), *Pr = D_(P * 2048), *orf = D_(T * 2048);
    for (u32 p = 0; p < P; p++) moe_ref(&W, slab, FP(x) + p / 8 * 2048, ((u32 *)ids.ptr)[p], Ar + p * 512, Pr + p * 2048);
    for (u32 t = 0; t < T; t++)
        for (u32 i = 0; i < 2048; i++) {
            orf[t * 2048 + i] = FP(out)[t * 2048 + i];
            for (u32 k = 0; k < 8; k++) orf[t * 2048 + i] += FP(w8)[t * 8 + k] * Pr[(t * 8 + k) * 2048 + i];
        }
    // decode 路徑，2 個 token
    B = sm_batch_begin(G, false);
    K_("q4_moe_gu");
    sm_batch_buf(B, 0, &W, 0); sm_batch_buf(B, 1, &W, 512 * 2176); sm_batch_buf(B, 2, &x, 0); sm_batch_buf(B, 3, &ids, 0); sm_batch_buf(B, 4, &A, 0); BY(5, slab);
    sm_batch_dispatch(B, 32, 16, 1, 256, 1, 1);
    K_("q4_moe_dn");
    sm_batch_buf(B, 0, &W, 1024 * 2176); sm_batch_buf(B, 1, &A, 0); sm_batch_buf(B, 2, &ids, 0); sm_batch_buf(B, 3, &Pb, 0); BY(4, slab);
    sm_batch_dispatch(B, 32, 16, 1, 256, 1, 1);
    K_("q4_moe_cmb");
    sm_batch_buf(B, 0, &Pb, 0); sm_batch_buf(B, 1, &w8, 0); sm_batch_buf(B, 2, &out, 0);
    sm_batch_dispatch(B, 16, 2, 1, 32, 1, 1);
    sm_batch_end(B);
    cmp("q4_moe_gu", FP(A), Ar, 16 * 512, 2e-5);
    cmp("q4_moe_dn", FP(Pb), Pr, 16 * 2048, 2e-5);
    cmp("q4_moe_cmb", FP(out), orf, 2 * 2048, 2e-5);
    // prefill 路徑：分組 → 每個 expert 一次 GEMM
    const u32 nt = P / 64 + 256, K1 = 2048, K2 = 512;
    sm_buf ord = mk(P * 4), rank = mk(P * 4), tl = mk(nt * 16), X = mm_pad(T, 2048), sx = mk(T * 4), Xg = mm_pad(P, 2048), sxg = mk(P * 4), Ag = mk(P * 2048),
           Ah = mm_pad(P, 512), sa = mk(P * 4), Pg = mk(P * 8192);
    RUN("q4_moe_sort", 1, 1, 1, 256, BY(4, P), &ids, &ord, &rank, &tl);
    const u32 *od = ord.ptr, *rk = rank.ptr, (*tt)[4] = tl.ptr;
    u32 row = 0, okk = 1, nz = 0;
    for (u32 i = 0; i < nt; i++) {
        if (tt[i][1] == tt[i][2]) continue;
        nz++;
        okk &= tt[i][1] == row && tt[i][2] > row && tt[i][2] - row <= 64;
        for (; row < tt[i][2] && row < P; row++) okk &= od[row] < P && ((u32 *)ids.ptr)[od[row]] == tt[i][0] && rk[od[row]] == row;
    }
    printf("  %u 列分成 %u 塊\n", P, nz);
    same("q4_moe_sort", okk && row == P);
    RUN("q4_mm_in", T, 1, 1, 256, BY(4, K1), &x, &x, &X, &sx);
    RUN("q4_moe_gather", 16, P, 1, 32, , &X, &sx, &ord, &Xg, &sxg);
    mm_args m1 = {P, 512, 2048, 512, 0, 0, slab}, m2 = {P, 2048, 512, 2048, 0, 0, slab};
    B = sm_batch_begin(G, false);
    K_("q4_moe_mm_gu");
    sm_batch_buf(B, 0, &Xg, 0); sm_batch_buf(B, 1, &W, 0); sm_batch_buf(B, 2, &W, 512 * 2176); sm_batch_buf(B, 3, &Ag, 0); BY(4, m1); sm_batch_buf(B, 5, &sxg, 0); sm_batch_buf(B, 6, &tl, 0);
    sm_batch_dispatch(B, 8, nt, 1, 128, 1, 1);
    sm_batch_end(B);
    RUN("q4_mm_in", P, 1, 1, 256, BY(4, K2), &Ag, &Ag, &Ah, &sa);
    B = sm_batch_begin(G, false);
    K_("q4_moe_mm_dn");
    sm_batch_buf(B, 0, &Ah, 0); sm_batch_buf(B, 1, &W, 1024 * 2176); sm_batch_buf(B, 3, &Pg, 0); BY(4, m2); sm_batch_buf(B, 5, &sa, 0); sm_batch_buf(B, 6, &tl, 0);
    sm_batch_dispatch(B, 32, nt, 1, 128, 1, 1);
    sm_batch_end(B);
    RUN("q4_moe_scatter", 16, T, 1, 32, , &Pg, &w8, &out2, &rank);
    double *Agr = D_(P * 512);
    for (u32 p = 0; p < P; p++) memcpy(Agr + p * 512, Ar + od[p] * 512, 512 * 8);
    cmp("q4_moe_mm_gu", FP(Ag), Agr, P * 512, 1e-2);
    cmp("prefill MoE：out", FP(out2), orf, T * 2048, 1e-2);
}

// ---------------------------------------------------------------- attention
static void rope(double *v, u32 pos) {
    for (u32 d = 0; d < 32; d++) {
        const double f = pos * pow(1e7, -(double)(2 * d) / 64), c = cos(f), s = sin(f), a = v[d], b = v[d + 32];
        v[d] = a * c - b * s;
        v[d + 32] = b * c + a * s;
    }
}
static void nrope(const double *x, u32 n, const float *w, u32 pos, double *o) {
    double s = 0;
    for (u32 i = 0; i < n; i++) s += x[i] * x[i];
    for (u32 i = 0; i < n; i++) o[i] = x[i] / sqrt(s / n + EPS) * w[i];
    rope(o, pos);
}
static void attn_at(u32 pos, u32 T, int dup) {
    printf("-- 位置 %u 起 %u 個 token\n", pos, T);
    const u32 cap = (pos + T + 63) / 64 * 64;
    sm_buf qg = mkf(T * 8192, 1), kin = mkf(T * 512, 1), vin = mkf(T * 512, 1), iqk = mkf(T * 640, 1), qn = mknorm(256), kn = mknorm(256), iqn = mknorm(128),
           ikn = mknorm(128), K = mk(cap * 1024), V = mk(cap * 1024), rk = mk(cap * 256), kb = mk(cap / 4 * 256), q = mk(T * 16384), iq = mk(T * 2048);
    for (u32 i = 0; i < pos * 512; i++) { HP(K)[i] = (_Float16)gau(1); HP(V)[i] = (_Float16)gau(1); }
    for (u32 i = 0; i < pos * 128; i++) ((uint16_t *)rk.ptr)[i] = f2bf(gau(1));
    for (u32 n = 0; n < pos / 4; n++)
        for (u32 i = 0; i < 128; i++) HP(kb)[n * 128 + i] = dup && n >= 100 ? HP(kb)[(n - 100) * 128 + i] : (_Float16)gau(1); // 週期 100：第 512 名附近一堆同分
    const u32 a[2] = {pos, cap / 4};
    B = sm_batch_begin(G, false);
    K_("q4_attn_prep");
    const sm_buf *bs[] = {&qg, &kin, &vin, &iqk, &qn, &kn, &iqn, &ikn, &K, &V, &rk, &kb, &q, &iq};
    for (u32 i = 0; i < 14; i++) sm_batch_buf(B, i, bs[i], 0);
    BY(14, a);
    sm_batch_dispatch(B, 23, T, 1, 256, 1, 1);
    sm_batch_end(B);
    double *qr = D_(T * 4096), *kr = D_(T * 512), *ir = D_(T * 512), tmp[256];
    float *kg = malloc(T * 2048), kbg[128 * 8];
    double kbr[128 * 8];
    u32 nkb = 0;
    int okv = 1;
    for (u32 t = 0; t < T; t++) {
        for (u32 h = 0; h < 16; h++) { for (u32 i = 0; i < 256; i++) tmp[i] = FP(qg)[t * 8192 + h * 512 + i]; nrope(tmp, 256, FP(qn), pos + t, qr + t * 4096 + h * 256); }
        for (u32 h = 0; h < 2; h++) { for (u32 i = 0; i < 256; i++) tmp[i] = FP(kin)[t * 512 + h * 256 + i]; nrope(tmp, 256, FP(kn), pos + t, kr + t * 512 + h * 256); }
        for (u32 h = 0; h < 4; h++) { for (u32 i = 0; i < 128; i++) tmp[i] = FP(iqk)[t * 640 + h * 128 + i]; nrope(tmp, 128, FP(iqn), pos + t, ir + t * 512 + h * 128); }
        for (u32 i = 0; i < 512; i++) { kg[t * 512 + i] = (float)HP(K)[(pos + t) * 512 + i]; okv &= HP(V)[(pos + t) * 512 + i] == (_Float16)FP(vin)[t * 512 + i]; }
        for (u32 i = 0; i < 128; i++) okv &= ((uint16_t *)rk.ptr)[(pos + t) * 128 + i] == f2bf(FP(iqk)[t * 640 + 512 + i]);
        if ((pos + t + 1) % 4 == 0) {
            const u32 p4 = pos + t - 3;
            for (u32 i = 0; i < 128; i++) {
                double m = 0;
                for (u32 p = p4; p < p4 + 4; p++) m += bf(rk.ptr, p * 128 + i);
                const uint16_t mb = f2bf((float)(m / 4));
                tmp[i] = bf(&mb, 0);
                kbg[nkb * 128 + i] = (float)HP(kb)[p4 / 4 * 128 + i];
            }
            nrope(tmp, 128, FP(ikn), p4, kbr + nkb++ * 128);
        }
    }
    cmp("q4_attn_prep：q", FP(q), qr, T * 4096, 1e-5);
    cmp("q4_attn_prep：K（FP16）", kg, kr, T * 512, 5e-3);
    cmp("q4_attn_prep：indexer q", FP(iq), ir, T * 512, 1e-5);
    same("q4_attn_prep：V、raw k 逐位元", okv);
    if (nkb) cmp("q4_attn_prep：區塊 key（FP16）", kbg, kbr, nkb * 128, 5e-3);
    sm_buf sc = mk(T * a[1] * 4), sel = mk(T * 2048), part = mk((size_t)T * 256 * 260 * 4), y = mk(T * 16384);
    const u32 last = pos + T;
    if (last > 2048) {
        RUN("q4_qsa_score", (last / 4 + 7) / 8, T, 1, 256, BY(3, a), &iq, &kb, &sc);
        RUN("q4_qsa_topk", T, 1, 1, 512, BY(2, a), &sc, &sel);
        int oks = 1;
        for (u32 t = 0; t < T; t++) {
            const u32 L = pos + t + 1, n = L / 4;
            if (L <= 2048) continue;
            double *r = D_(n);
            const float *s = FP(sc) + t * a[1];
            for (u32 b = 0; b < n; b++)
                for (u32 h = 0; h < 4; h++) {
                    double d = 0;
                    for (u32 i = 0; i < 128; i++) d += (double)FP(iq)[t * 512 + h * 128 + i] * HP(kb)[b * 128 + i];
                    r[b] += fmax(d, 0) / sqrt(128);
                }
            cmp("q4_qsa_score", s, r, n, 1e-5);
            u32 o = 0; // 名次 = 比它大的 + 同分而位置在前的
            for (u32 b = 0; b < n; b++) {
                u32 rank = 0;
                for (u32 c = 0; c < n; c++) rank += s[c] > s[b] || (s[c] == s[b] && c < b);
                if (rank < 512) oks &= ((u32 *)sel.ptr)[t * 512 + o++] == b;
            }
            free(r);
        }
        same("q4_qsa_topk：512 個區塊與順序", oks);
    }
    RUN("q4_attn", 16, 2, T, 256, BY(5, a), &q, &K, &V, &sel, &part);
    RUN("q4_attn_merge", 2, T, 1, 256, , &part, &qg, &y);
    double *yr = D_(T * 4096);
    for (u32 t = 0; t < T; t++) {
        const u32 L = pos + t + 1;
        char *ok = malloc(L);
        for (u32 k = 0; k < L; k++) ok[k] = L <= 2048 || k >= L / 4 * 4;
        if (L > 2048) for (u32 i = 0; i < 512; i++) memset(ok + ((u32 *)sel.ptr)[t * 512 + i] * 4, 1, 4);
        double *s = D_(L);
        for (u32 h = 0; h < 16; h++) {
            double m = -1e300, l = 0;
            for (u32 k = 0; k < L; k++) {
                if (!ok[k]) continue;
                s[k] = 0;
                for (u32 i = 0; i < 256; i++) s[k] += (double)FP(q)[t * 4096 + h * 256 + i] * HP(K)[(k * 2 + h / 8) * 256 + i] / 16;
                m = fmax(m, s[k]);
            }
            double *o = yr + t * 4096 + h * 256;
            for (u32 k = 0; k < L; k++) {
                if (!ok[k]) continue;
                const double p = exp(s[k] - m);
                l += p;
                for (u32 i = 0; i < 256; i++) o[i] += p * HP(V)[(k * 2 + h / 8) * 256 + i];
            }
            for (u32 i = 0; i < 256; i++) o[i] = o[i] / l * sig(FP(qg)[t * 8192 + h * 512 + 256 + i]);
        }
        free(s); free(ok);
    }
    cmp("q4_attn + q4_attn_merge", FP(y), yr, T * 4096, 2e-5);
}
static void t_attn(void) {
    attn_at(0, 1, 0);       // 第一個 token：15 段是空的
    attn_at(5, 4, 0);       // 批次中湊滿一個區塊（5、6、7 | 8）
    attn_at(2046, 4, 0);    // dense → 稀疏的交界
    attn_at(3001, 3, 1);    // 稀疏、區塊數 > 512、大量同分
}

// ---------------------------------------------------------------- GEMM
static void one_mm(const char *label, const char *kn, u32 T, u32 N, u32 K, u32 flags, int isbf) {
    sm_buf W = isbf ? mkbf((size_t)N * K, 0.02) : mkq8(N, K, 0.02), x = mkf(T * K, 5), X = mm_pad(T, K), sx = mk(T * 4), y = mkf(T * N, 0.5), sc = mkf(T, 1);
    double *r = D_(T * N);
    for (u32 t = 0; t < T; t++)
        for (u32 n = 0; n < N; n++) {
            double s = 0;
            for (u32 k = 0; k < K; k++) s += (isbf ? bf(W.ptr, (size_t)n * K + k) : q8(W.ptr, K, n, k)) * FP(x)[t * K + k];
            r[t * N + n] = s * (flags & 2 ? FP(sc)[t] : 1) + (flags & 1 ? FP(y)[t * N + n] : 0);
        }
    RUN("q4_mm_in", T, 1, 1, 256, BY(4, K), &x, &x, &X, &sx);
    mm_args a = {T, N, K, N, flags | 4, 0, 0};
    RUN(kn, (N + 63) / 64, (T + 63) / 64, 1, 128, BY(3, a), &X, &W, &y, NULL, &sx, &sc);
    cmp(label, FP(y), r, T * N, 5e-3);
    free(r);
}
static void t_mm(void) {
    one_mm("q4_mm_q8 T=3 64x512", "q4_mm_q8", 3, 64, 512, 0, 0); // 最小的先跑
    one_mm("q4_mm_q8 T=70 320x2048", "q4_mm_q8", 70, 320, 2048, 0, 0);
    one_mm("q4_mm_q8 T=70 128x512 累加+scale", "q4_mm_q8", 70, 128, 512, 3, 0);
    one_mm("q4_mm_bf T=70 257x2048", "q4_mm_bf", 70, 257, 2048, 0, 1);
}

int main(int argc, char **argv) {
    static const struct { const char *n; void (*f)(void); } T[] = {{"dense", t_dense}, {"hc", t_hc}, {"gdn", t_gdn}, {"ple", t_ple}, {"moe", t_moe}, {"attn", t_attn}, {"mm", t_mm}};
    G = sm_gpu_open();
    if (!G) return 1;
    static char err[16384];
    if (!sm_gpu_compile(G, SRC, sizeof SRC, err, sizeof err)) { fprintf(stderr, "編譯失敗：%s\n", err); return 1; }
    for (unsigned i = 0; i < sizeof T / sizeof *T; i++)
        if (argc == 2 && !strcmp(argv[1], T[i].n)) {
            printf("== %s（%s）\n", T[i].n, sm_gpu_name(G));
            T[i].f();
            printf("%s：%d 項失敗\n", T[i].n, fails);
            return fails != 0;
        }
    fprintf(stderr, "用法：%s <dense|hc|gdn|ple|moe|attn|mm>\n", argv[0]);
    return 2;
}
