// qwenark kq：CPU 參考解碼（見 kq_cpu.h）。Q5_1 / IQ2_S / IQ3_XXS / IQ3_S 照 ggml-quants.c 的 dequantize_row_*；
// Q2_0（type 42）照 qwental tools/moe_ref.py 與 kernels/moe_iq.metal：64 值 / 18 B，值 = d·(q − 1)
#include "kq_cpu.h"
#include "ggml_dq.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

#define KQ_TAB static const
#include "kq_tables.h"

static float h2f(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    _Float16 v;
    memcpy(&v, &h, 2);
    return (float)v;
}

static void dq_q5_1(const uint8_t *b, float *y) { // 24 B：d、m、qh[4]、qs[16]
    const float d = h2f(b), m = h2f(b + 2);
    uint32_t qh;
    memcpy(&qh, b + 4, 4);
    const uint8_t *qs = b + 8;
    for (int j = 0; j < 16; j++) {
        const uint8_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
        const uint8_t xh_1 = ((qh >> (j + 12))) & 0x10;
        const int32_t x0 = (qs[j] & 0x0F) | xh_0;
        const int32_t x1 = (qs[j] >> 4) | xh_1;
        y[j] = x0 * d + m;
        y[j + 16] = x1 * d + m;
    }
}

static void dq_iq2_s(const uint8_t *b, float *y) { // 82 B：d、qs[64]（前 32 = grid 低 8 位元、後 32 = 正負號）、qh[8]、scales[8]
    const float d = h2f(b);
    const uint8_t *qs = b + 2, *qh = b + 66, *scales = b + 74;
    const uint8_t *signs = qs + 32;
    float db[2];
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        db[0] = d * (0.5f + (scales[ib32] & 0xf)) * 0.25f;
        db[1] = d * (0.5f + (scales[ib32] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const float dl = db[l / 2];
            const uint8_t *grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8 - 2 * l) & 0x300)));
            for (int j = 0; j < 8; ++j) y[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
            y += 8;
        }
        qs += 4;
        signs += 4;
    }
}

static void dq_iq3_xxs(const uint8_t *b, float *y) { // 98 B：d、qs[64]、scales_and_signs[32]
    const float d = h2f(b);
    const uint8_t *qs = b + 2, *scales_and_signs = b + 66;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
        uint32_t aux32;
        memcpy(&aux32, scales_and_signs + 4 * ib32, 4);
        const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
            const uint8_t *grid1 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 0]);
            const uint8_t *grid2 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 1]);
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
    }
}

static void dq_iq3_s(const uint8_t *b, float *y) { // 110 B：d、qs[64]、qh[8]、signs[32]、scales[4]
    const float d = h2f(b);
    const uint8_t *qs = b + 2, *qh = b + 66, *signs = b + 74, *scales = b + 106;
    for (int ib32 = 0; ib32 < 8; ib32 += 2) {
        const float db1 = d * (1 + 2 * (scales[ib32 / 2] & 0xf));
        const float db2 = d * (1 + 2 * (scales[ib32 / 2] >> 4));
        for (int l = 0; l < 4; ++l) {
            const uint8_t *grid1 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
            const uint8_t *grid2 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db1 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db1 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qs += 8;
        signs += 4;
        for (int l = 0; l < 4; ++l) {
            const uint8_t *grid1 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
            const uint8_t *grid2 = (const uint8_t *)(iq3s_grid + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = db2 * grid1[j] * (signs[l] & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                y[j + 4] = db2 * grid2[j] * (signs[l] & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            y += 8;
        }
        qh += 2;
        qs += 8;
        signs += 4;
    }
}

static void dq_q2_0(const uint8_t *b, float *y) { // 18 B：d、qs[16]；第 v 個值 = d·(((qs[v/4] >> 2(v%4)) & 3) − 1)
    const float d = h2f(b);
    for (int v = 0; v < 64; v++) y[v] = d * (float)((int)((b[2 + v / 4] >> (2 * (v % 4))) & 3) - 1);
}

// ---- Strata S_K：照 Strata engine（MIT License，Copyright (c) 2026 Niko1221 and the Strata contributors）src/q4lite/q4_moe_cpu.cpp 的 sb_decode_raw 與 decode_row：
// fp16 D、u8 u[4]、payload pl = b + 6；w[i] = ((float)q[i] − half)·eff[i >> 6]，eff[g] = D·(u[g] / 255.0f)
static uint8_t s_e8p[2048];

void kq_cpu_set_e8p_table(const uint8_t *tab) { memcpy(s_e8p, tab, sizeof s_e8p); }

static int s_bytes(int code) { return code == 3 ? 102 : code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : code == 7 ? 70 : code == 8 ? 262 : 0; }

static void dq_strata(int code, const uint8_t *blk, float *w) {
    const float D = h2f(blk);
    float eff[4];
    for (int g = 0; g < 4; ++g) eff[g] = D * ((float)blk[2 + g] / 255.0f);
    const uint8_t *pl = blk + 6;
    const float half = code == 3 ? 3.5f : code == 4 ? 7.5f : code == 5 ? 15.5f : code == 6 ? 31.5f : 0.0f;
    int32_t q[256];
    switch (code) {
    case 3:
        for (int i = 0; i < 256; ++i) q[i] = ((pl[i >> 2] >> (2 * (i & 3))) & 3) | (((pl[64 + (i >> 3)] >> (i & 7)) & 1) << 2);
        break;
    case 4:
        for (int i = 0; i < 256; ++i) q[i] = (i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15);
        break;
    case 5:
        for (int i = 0; i < 256; ++i) q[i] = ((i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15)) | (((pl[128 + (i >> 3)] >> (i & 7)) & 1) << 4);
        break;
    case 6:
        for (int i = 0; i < 256; ++i) q[i] = ((i & 1) ? (pl[i >> 1] >> 4) : (pl[i >> 1] & 15)) | (((pl[128 + (i >> 2)] >> (2 * (i & 3))) & 3) << 4);
        break;
    case 7:
        for (int l = 0; l < 32; ++l) {
            const int idx = pl[2 * l], sg = pl[2 * l + 1];
            for (int j = 0; j < 8; ++j) {
                const int m = s_e8p[idx * 8 + j];
                q[8 * l + j] = ((sg >> j) & 1) ? -m : m;
            }
        }
        break;
    default: // 8
        for (int i = 0; i < 256; ++i) q[i] = (int8_t)pl[i];
        break;
    }
    for (int i = 0; i < 256; ++i) w[i] = ((float)q[i] - half) * eff[i >> 6];
}

bool kq_cpu_dq_row_own(int type, const void *src, float *dst, int K) {
    const uint8_t *s = src;
    if (type >= 203 && type <= 208) {
        const int code = type - 200, bb = s_bytes(code);
        if (K % 256) return false;
        for (int i = 0; i < K / 256; i++) dq_strata(code, s + (size_t)bb * i, dst + 256 * i);
        return true;
    }
    switch (type) {
    case 7: if (K % 32) return false; for (int i = 0; i < K / 32; i++) dq_q5_1(s + 24 * i, dst + 32 * i); return true;
    case 22: if (K % 256) return false; for (int i = 0; i < K / 256; i++) dq_iq2_s(s + 82 * i, dst + 256 * i); return true;
    case 18: if (K % 256) return false; for (int i = 0; i < K / 256; i++) dq_iq3_xxs(s + 98 * i, dst + 256 * i); return true;
    case 21: if (K % 256) return false; for (int i = 0; i < K / 256; i++) dq_iq3_s(s + 110 * i, dst + 256 * i); return true;
    case 42: if (K % 64) return false; for (int i = 0; i < K / 64; i++) dq_q2_0(s + 18 * i, dst + 64 * i); return true;
    default: return false;
    }
}

bool kq_cpu_dq_row(int type, const void *src, float *dst, int K) {
    if (sm_ggml_dq_ok(type)) {
        int qb = (type == 0 || type == 1 || type == 30) ? 1 : (type == 8 || type == 20) ? 32 : 256;
        if (K % qb) return false;
        return sm_ggml_dq_row(type, src, dst, K);
    }
    return kq_cpu_dq_row_own(type, src, dst, K);
}

// ---- Q8_0 整數參考（kq_gemm 的 Q8_0 與 kq_sxmoe_q8 的數值定義；GPU 逐位元相同）
// 第 g 個 64 值組的 xs、q 三片（q3 = NULL 時兩片）。一個區塊：ia = s1·254 + s2、ib = s3（int32），
// gsum = 三片 fmaf((float)ia, 254, (float)ib)、兩片 (float)ia；每份 acc = fmaf(gsum, d·xs, acc)，各份依序相加
float kq_cpu_q8_0_dot(const void *wrow, int K, int spb, const int8_t *q1, const int8_t *q2, const int8_t *q3, const float *xs) {
    const uint8_t *w = wrow;
    const int nsb = K / 256;
    float tot = 0.f;
    for (int p0 = 0; p0 < nsb; p0 += spb) {
        const int p1 = p0 + spb < nsb ? p0 + spb : nsb;
        float acc = 0.f;
        for (int b = p0 * 8; b < p1 * 8; b++) {
            const uint8_t *blk = w + (size_t)b * 34;
            const float d = h2f(blk);
            int32_t s1 = 0, s2 = 0, s3 = 0;
            for (int i = 0; i < 32; i++) {
                const int32_t wq = (int8_t)blk[2 + i];
                const size_t k = (size_t)b * 32 + i;
                s1 += wq * q1[k], s2 += wq * q2[k];
                if (q3) s3 += wq * q3[k];
            }
            const int32_t ia = s1 * 254 + s2;
            const float g = q3 ? fmaf((float)ia, 254.f, (float)s3) : (float)ia;
            const float sc = d * xs[b / 2];
            acc = fmaf(g, sc, acc);
        }
        tot = p0 == 0 ? acc : tot + acc;
    }
    return tot;
}

// kq_qact.cuh 的 kq_qx_put4（一列 K 個值；ns 片 = 2 或 3，ns = 2 時 q3 不寫）
void kq_cpu_qx_row(const float *x, int K, int ns, int8_t *q1, int8_t *q2, int8_t *q3, float *xs) {
    const float MG = 12582912.0f;
    for (int g = 0; g < K / 64; g++) {
        float am = 0.f;
        for (int i = 0; i < 64; i++) am = fmaxf(am, fabsf(x[64 * g + i]));
        const float inv = am > 0.f ? 127.f / am : 0.f;
        for (int i = 0; i < 64; i++) {
            const int k = 64 * g + i;
            const float u = x[k] * inv, m1 = u + MG, r1 = m1 - MG;
            const float e = (u - r1) * 254.f, m2 = e + MG, r2 = m2 - MG;
            const float m3 = (e - r2) * 254.f + MG;
            uint32_t b1, b2, b3;
            memcpy(&b1, &m1, 4), memcpy(&b2, &m2, 4), memcpy(&b3, &m3, 4);
            q1[k] = (int8_t)(b1 & 255u), q2[k] = (int8_t)(b2 & 255u);
            if (ns == 3) q3[k] = (int8_t)(b3 & 255u);
        }
        xs[g] = ns == 3 ? am / (127.f * 254.f * 254.f) : am / (127.f * 254.f);
    }
}
