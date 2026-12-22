// qwenark kvis：整條 encoder（patch embed → 27 個 block → merger）的排程與暫存配置（數值定義見 kvis.h）。
//
// 暫存（Np = gh·gw，位元組）：
//   x    FP32 [Np][1152]                        Np·4608   殘差流
//   a    hi / lo [Np][1152]（patch 時 [Np][768]） Np·4608   LayerNorm / attention 的輸出、patch 的輸入；merger 時看成 [Np/4][4608]
//   big  以下三者輪流用（不同時存在）：         Np·27648
//        qkv FP32 [Np][3456] + q / k / v 的 hi / lo [3][16][Np][72]（RoPE 之後）
//        fc1 的 GELU 輸出 hi / lo [Np][4304]
//        merger fc1 的 GELU 輸出 hi / lo [Np/4][4608]
#include "kvis_int.h"

namespace kv {
static size_t al256(size_t b) { return (b + 255) & ~(size_t)255; }
struct Ws {
    float *x, *qkv;
    uint16_t *ah, *al, *qh, *ql, *hh, *hl;
};
static Ws carve(void *ws, int Np) {
    uint8_t *p = (uint8_t *)ws;
    Ws w;
    const size_t n = (size_t)Np;
    w.x = (float *)p, p += al256(n * KVIS_D * 4);
    w.ah = (uint16_t *)p, p += al256(n * KVIS_D * 2);
    w.al = (uint16_t *)p, p += al256(n * KVIS_D * 2);
    uint8_t *big = p;
    w.qkv = (float *)big;
    w.qh = (uint16_t *)(big + al256(n * 3 * KVIS_D * 4));
    w.ql = (uint16_t *)((uint8_t *)w.qh + al256(n * 3 * KVIS_D * 2));
    w.hh = (uint16_t *)big;
    w.hl = (uint16_t *)(big + al256(n * KVIS_MD * 2)); // fc1（4304 寬）與 merger fc1（Np/4 × 4608）都放得下
    return w;
}
static size_t ws_bytes(int Np) {
    const size_t n = (size_t)Np;
    return al256(n * KVIS_D * 4) + 2 * al256(n * KVIS_D * 2) + al256(n * 3 * KVIS_D * 4) + 2 * al256(n * 3 * KVIS_D * 2);
}
} // namespace kv

using namespace kv;

static bool grid_ok(int gh, int gw) {
    return gh >= 2 && gw >= 2 && gh % 2 == 0 && gw % 2 == 0 && gh <= KVIS_GRID_MAX && gw <= KVIS_GRID_MAX && (long)gh * gw <= KVIS_NP_MAX;
}

extern "C" size_t kvis_ws_bytes(int gh, int gw) { return grid_ok(gh, gw) ? ws_bytes(gh * gw) : 0; }

#define KV_TRY(x)                                                                                                                                 \
    do {                                                                                                                                          \
        const int rc_ = (x);                                                                                                                      \
        if (rc_) return rc_;                                                                                                                      \
    } while (0)

static int encode(kvis_stream st, const kvis_w *w, const float *pix, const uint8_t *rgb, int gh, int gw, int nblk, float *x_out, float *out, void *ws,
                  unsigned flags) {
    if (!w || !(pix || rgb) || !ws || !grid_ok(gh, gw) || nblk < 0 || nblk > KVIS_DEPTH || (out && nblk != KVIS_DEPTH) || ((uintptr_t)ws & 255)) return KVIS_EARG;
    cudaStream_t s = (cudaStream_t)st;
    const int Np = gh * gw, D = KVIS_D;
    const Ws b = carve(ws, Np);

    // ---- patch embed：x = Conv3d(pix) + bias + 位置表插值
    if (rgb) KV_TRY(rgb_split(s, rgb, gh, gw, b.ah, b.al));
    else KV_TRY(split_f32(s, pix, (long)Np * KVIS_PK1, b.ah, b.al));
    {
        GemmArgs a{};
        a.Ah = b.ah, a.Al = b.al, a.lda = KVIS_PK1, a.W = w->patch_w, a.b = w->patch_b, a.M = Np, a.N = D, a.K = 2 * KVIS_PK1;
        a.apatch = (flags & KVIS_F_HALFPATCH) ? 2 : 1;
        a.Y = b.x, a.ldy = D, a.pos = w->pos, a.gh = gh, a.gw = gw, a.pflags = flags & (KVIS_F_NOPOS | KVIS_F_SWAPHW);
        KV_TRY(gemm(s, EP_PATCH, a));
    }
    // ---- block
    for (int l = 0; l < nblk; l++) {
        const kvis_blk &k = w->blk[l];
        KV_TRY(layernorm_split(s, b.x, Np, k.n1w, k.n1b, b.ah, b.al));
        {
            GemmArgs a{};
            a.Ah = b.ah, a.Al = b.al, a.lda = D, a.W = k.qkv_w, a.b = k.qkv_b, a.M = Np, a.N = 3 * D, a.K = D, a.Y = b.qkv, a.ldy = 3 * D;
            KV_TRY(gemm(s, EP_F32, a));
        }
        KV_TRY(rope_split(s, b.qkv, gh, gw, b.qh, b.ql, flags & (KVIS_F_NOROPE | KVIS_F_SWAPHW)));
        KV_TRY(attention(s, b.qh, b.ql, Np, b.ah, b.al));
        {
            GemmArgs a{};
            a.Ah = b.ah, a.Al = b.al, a.lda = D, a.W = k.proj_w, a.b = k.proj_b, a.M = Np, a.N = D, a.K = D, a.Y = b.x, a.ldy = D;
            KV_TRY(gemm(s, EP_RES, a));
        }
        KV_TRY(layernorm_split(s, b.x, Np, k.n2w, k.n2b, b.ah, b.al));
        {
            GemmArgs a{};
            a.Ah = b.ah, a.Al = b.al, a.lda = D, a.W = k.fc1_w, a.b = k.fc1_b, a.M = Np, a.N = KVIS_FF, a.K = D;
            a.Hh = b.hh, a.Hl = b.hl, a.ldh = KVIS_FF;
            KV_TRY(gemm(s, EP_GELU_T, a));
        }
        {
            GemmArgs a{};
            a.Ah = b.hh, a.Al = b.hl, a.lda = KVIS_FF, a.W = k.fc2_w, a.b = k.fc2_b, a.M = Np, a.N = D, a.K = KVIS_FF, a.Y = b.x, a.ldy = D;
            KV_TRY(gemm(s, EP_RES, a));
        }
    }
    if (x_out) KV_TRY((int)cudaMemcpyAsync(x_out, b.x, (size_t)Np * D * 4, cudaMemcpyDeviceToDevice, s));
    if (!out) return 0;
    // ---- merger：LN → 每 4 個 patch 併成 4608 → fc1 → GELU（erf）→ fc2
    KV_TRY(layernorm_split(s, b.x, Np, w->mnw, w->mnb, b.ah, b.al));
    {
        GemmArgs a{};
        a.Ah = b.ah, a.Al = b.al, a.lda = KVIS_MD, a.W = w->mfc1_w, a.b = w->mfc1_b, a.M = Np / 4, a.N = KVIS_MD, a.K = KVIS_MD;
        a.Hh = b.hh, a.Hl = b.hl, a.ldh = KVIS_MD;
        KV_TRY(gemm(s, (flags & KVIS_F_MTANH) ? EP_GELU_T : EP_GELU_E, a));
    }
    {
        GemmArgs a{};
        a.Ah = b.hh, a.Al = b.hl, a.lda = KVIS_MD, a.W = w->mfc2_w, a.b = w->mfc2_b, a.M = Np / 4, a.N = KVIS_OUT, a.K = KVIS_MD, a.Y = out, a.ldy = KVIS_OUT;
        KV_TRY(gemm(s, EP_F32, a));
    }
    return 0;
}

extern "C" int kvis_encode_ex(kvis_stream s, const kvis_w *w, const float *pix, int gh, int gw, int nblk, float *x_out, float *out, void *ws, unsigned flags) {
    if (!pix) return KVIS_EARG;
    return encode(s, w, pix, nullptr, gh, gw, nblk, x_out, out, ws, flags);
}
extern "C" int kvis_encode(kvis_stream s, const kvis_w *w, const float *pix, int gh, int gw, float *out, void *ws) {
    if (!out || !pix) return KVIS_EARG;
    return encode(s, w, pix, nullptr, gh, gw, KVIS_DEPTH, nullptr, out, ws, 0);
}
extern "C" int kvis_encode_rgb(kvis_stream s, const kvis_w *w, const uint8_t *rgb, int gh, int gw, float *out, void *ws) {
    if (!out || !rgb) return KVIS_EARG;
    return encode(s, w, nullptr, rgb, gh, gw, KVIS_DEPTH, nullptr, out, ws, 0);
}

// ---------------------------------------------------------------- 分段送出（kvis_job）
// op 的順序：0 rgb → patch、1 patch GEMM、每層 8 個（LN1、qkv、RoPE、attention、proj、LN2、fc1、fc2）、merger 3 個（LN、fc1、fc2）
enum { J_RGB = 0, J_PATCH = 1, J_L0 = 2, J_PER = 8, J_MLN = J_L0 + J_PER * KVIS_DEPTH, J_MFC1, J_MFC2, J_END };
// 一個 op：總列數、一次至少幾列（GEMM 的 tile、LN 一個 block 8 列）、每列估計的 ms
static void job_op(const kvis_job *j, int st, int &rows, int &gran, double &ms) {
    const int Np = j->gh * j->gw;
    const double G = 4.0 / 70e9; // GEMM：hi / lo 兩次 mma，4·N·K 個 flop / 列；70 TFLOPS
    auto gm = [&](int r, int N, int K) { rows = r, gran = 128, ms = G * N * K; };
    if (st == J_RGB) { rows = 1, gran = 1, ms = 1e-5 * Np; return; }
    if (st == J_PATCH) return gm(Np, KVIS_D, 2 * KVIS_PK1);
    if (st >= J_MLN) {
        if (st == J_MLN) { rows = Np, gran = 8, ms = 4.1e-5; return; }
        if (st == J_MFC1) return gm(Np / 4, KVIS_MD, KVIS_MD);
        return gm(Np / 4, KVIS_OUT, KVIS_MD);
    }
    switch ((st - J_L0) % J_PER) {
    case 0: case 5: rows = Np, gran = 8, ms = 4.1e-5; return;
    case 1: return gm(Np, 3 * KVIS_D, KVIS_D);
    case 2: rows = Np, gran = 8, ms = 1.6e-4; return;
    case 3: rows = (Np + ATTN_QT - 1) / ATTN_QT, gran = attention_wave_qt(), ms = 12.0 * ATTN_QT * KVIS_HD * KVIS_HEADS / 81e9 * Np; return;
    case 4: return gm(Np, KVIS_D, KVIS_D);
    case 6: return gm(Np, KVIS_FF, KVIS_D);
    default: return gm(Np, KVIS_D, KVIS_FF);
    }
}

// op st 的列 [r, r + n)
static int job_launch(cudaStream_t s, const kvis_job *j, int st, int r, int n) {
    const int Np = j->gh * j->gw, D = KVIS_D;
    const Ws b = carve(j->ws, Np);
    const kvis_w *w = j->w;
    if (st == J_RGB) return rgb_split(s, j->rgb, j->gh, j->gw, b.ah, b.al);
    if (st == J_PATCH) {
        GemmArgs a{};
        a.Ah = b.ah + (size_t)r * KVIS_PK1, a.Al = b.al + (size_t)r * KVIS_PK1, a.lda = KVIS_PK1, a.W = w->patch_w, a.b = w->patch_b, a.M = n, a.N = D,
        a.K = 2 * KVIS_PK1, a.apatch = 1;
        a.Y = b.x + (size_t)r * D, a.ldy = D, a.pos = w->pos, a.gh = j->gh, a.gw = j->gw, a.m0 = r;
        return gemm(s, EP_PATCH, a);
    }
    if (st == J_MLN) return layernorm_split(s, b.x + (size_t)r * D, n, w->mnw, w->mnb, b.ah + (size_t)r * D, b.al + (size_t)r * D);
    if (st == J_MFC1) {
        GemmArgs a{};
        a.Ah = b.ah + (size_t)r * KVIS_MD, a.Al = b.al + (size_t)r * KVIS_MD, a.lda = KVIS_MD, a.W = w->mfc1_w, a.b = w->mfc1_b, a.M = n, a.N = KVIS_MD,
        a.K = KVIS_MD;
        a.Hh = b.hh + (size_t)r * KVIS_MD, a.Hl = b.hl + (size_t)r * KVIS_MD, a.ldh = KVIS_MD;
        return gemm(s, EP_GELU_E, a);
    }
    if (st == J_MFC2) {
        GemmArgs a{};
        a.Ah = b.hh + (size_t)r * KVIS_MD, a.Al = b.hl + (size_t)r * KVIS_MD, a.lda = KVIS_MD, a.W = w->mfc2_w, a.b = w->mfc2_b, a.M = n, a.N = KVIS_OUT,
        a.K = KVIS_MD, a.Y = j->out + (size_t)r * KVIS_OUT, a.ldy = KVIS_OUT;
        return gemm(s, EP_F32, a);
    }
    const kvis_blk &k = w->blk[(st - J_L0) / J_PER];
    GemmArgs a{};
    switch ((st - J_L0) % J_PER) {
    case 0: return layernorm_split(s, b.x + (size_t)r * D, n, k.n1w, k.n1b, b.ah + (size_t)r * D, b.al + (size_t)r * D);
    case 1:
        a.Ah = b.ah + (size_t)r * D, a.Al = b.al + (size_t)r * D, a.lda = D, a.W = k.qkv_w, a.b = k.qkv_b, a.M = n, a.N = 3 * D, a.K = D;
        a.Y = b.qkv + (size_t)r * 3 * D, a.ldy = 3 * D;
        return gemm(s, EP_F32, a);
    case 2: return rope_split_rows(s, b.qkv, j->gh, j->gw, r, n, b.qh, b.ql, 0);
    case 3: return attention_rows(s, b.qh, b.ql, Np, r, n, b.ah, b.al);
    case 4:
        a.Ah = b.ah + (size_t)r * D, a.Al = b.al + (size_t)r * D, a.lda = D, a.W = k.proj_w, a.b = k.proj_b, a.M = n, a.N = D, a.K = D;
        a.Y = b.x + (size_t)r * D, a.ldy = D;
        return gemm(s, EP_RES, a);
    case 5: return layernorm_split(s, b.x + (size_t)r * D, n, k.n2w, k.n2b, b.ah + (size_t)r * D, b.al + (size_t)r * D);
    case 6:
        a.Ah = b.ah + (size_t)r * D, a.Al = b.al + (size_t)r * D, a.lda = D, a.W = k.fc1_w, a.b = k.fc1_b, a.M = n, a.N = KVIS_FF, a.K = D;
        a.Hh = b.hh + (size_t)r * KVIS_FF, a.Hl = b.hl + (size_t)r * KVIS_FF, a.ldh = KVIS_FF;
        return gemm(s, EP_GELU_T, a);
    default:
        a.Ah = b.hh + (size_t)r * KVIS_FF, a.Al = b.hl + (size_t)r * KVIS_FF, a.lda = KVIS_FF, a.W = k.fc2_w, a.b = k.fc2_b, a.M = n, a.N = D, a.K = KVIS_FF;
        a.Y = b.x + (size_t)r * D, a.ldy = D;
        return gemm(s, EP_RES, a);
    }
}

extern "C" int kvis_job_init(kvis_job *j, const kvis_w *w, const uint8_t *rgb, int gh, int gw, float *out, void *ws) {
    if (!j || !w || !rgb || !out || !ws || !grid_ok(gh, gw) || ((uintptr_t)ws & 255)) return KVIS_EARG;
    *j = kvis_job{};
    j->w = w, j->rgb = rgb, j->gh = gh, j->gw = gw, j->out = out, j->ws = ws;
    for (int st = 0; st < J_END; st++) {
        int rows, gran;
        double ms;
        job_op(j, st, rows, gran, ms);
        j->est_all += rows * ms;
    }
    return 0;
}

extern "C" int kvis_job_run(kvis_stream st, kvis_job *j, double budget_ms, int *more) {
    if (!j || !j->w || !more) return KVIS_EARG;
    cudaStream_t s = (cudaStream_t)st;
    double used = 0;
    while (j->stage < J_END) {
        int rows, gran;
        double ms;
        job_op(j, j->stage, rows, gran, ms);
        int n = rows - j->row;
        if (budget_ms > 0) {
            const double left = budget_ms - used;
            int want = left > 0 ? (int)(left / ms) : 0;
            want = (want + gran - 1) / gran * gran;
            if (want < gran) want = gran;
            if (want < n) n = want;
        }
        KV_TRY(job_launch(s, j, j->stage, j->row, n));
        used += n * ms;
        j->est_done += n * ms;
        j->row += n;
        if (j->row >= rows) j->stage++, j->row = 0;
        if (budget_ms > 0 && used >= budget_ms) break;
    }
    *more = j->stage < J_END;
    return 0;
}
