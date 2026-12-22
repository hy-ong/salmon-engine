// qwenark: engine 裡與後端無關的純 CPU 函式，從 qwental v1.8.0 的 src/engine.c 原樣搬過來
// （取樣 rng / make_dist / dist_draw / argmax、sm_engine_sample、sm_engine_spec_accept、sm_engine_par_clip）。
// 取樣規則必須和 qwental 相同：同一組 logits 與 seed 抽出同一個 token。
#include "engine.h"
#include <math.h>
#include <stdint.h>

// ---------------------------------------------------------------- 取樣
static uint64_t rng_next(uint64_t *x) { // splitmix64
    uint64_t z = (*x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}
static double rng_unif(uint64_t *x) { return (double)(rng_next(x) >> 11) * (1.0 / 9007199254740992.0); }

enum { DIST_MAX = 256 };
_Static_assert(SM_VOCAB % 64 == 0, "argmax_cpu、make_dist 以 16、64 個一塊掃");
typedef struct { int n; int32_t id[DIST_MAX]; float p[DIST_MAX]; } dist;

// 候選分佈：前 k 個（k ≤ 256）→ softmax(logit / T) → top-p 截斷 → 重新正規化
static void make_dist(const float *lg, const sm_gen *g, dist *d) {
    const int k = g->top_k > 0 && g->top_k < DIST_MAX ? g->top_k : DIST_MAX;
    int n = 0;
    for (int v0 = 0; v0 < SM_VOCAB; v0 += 64) { // 插入排序維持前 k 大（大多數 logit 一比就跳過）
        if (n == k) { // 整塊 64 個都 ≤ 目前第 k 名：逐一看也全部會跳過（NaN 不算 ≤，照逐一的走）。這個檢查編譯器會向量化
            const float t = lg[d->id[n - 1]];
            int g = 0;
            for (int q = 0; q < 64; q++) g |= !(lg[v0 + q] <= t);
            if (!g) continue;
        }
        for (int v = v0; v < v0 + 64; v++) {
            const float x = lg[v];
            if (n == k && x <= lg[d->id[n - 1]]) continue;
            int i = n < k ? n++ : n - 1;
            while (i > 0 && lg[d->id[i - 1]] < x) { d->id[i] = d->id[i - 1]; i--; }
            d->id[i] = v;
        }
    }
    const float T = g->temperature, mx = lg[d->id[0]];
    double sum = 0;
    for (int i = 0; i < n; i++) { d->p[i] = expf((lg[d->id[i]] - mx) / T); sum += d->p[i]; }
    double c = 0;
    int keep = n;
    for (int i = 0; i < n; i++) {
        d->p[i] = (float)(d->p[i] / sum);
        c += d->p[i];
        if (g->top_p > 0 && g->top_p < 1 && c >= g->top_p) { keep = i + 1; break; }
    }
    double s2 = 0;
    for (int i = 0; i < keep; i++) s2 += d->p[i];
    for (int i = 0; i < keep; i++) d->p[i] = (float)(d->p[i] / s2);
    d->n = keep;
}

static float dist_p(const dist *d, int32_t x) {
    for (int i = 0; i < d->n; i++) if (d->id[i] == x) return d->p[i];
    return 0;
}

// 抽一個；exclude ≥ 0 時排除該 token（推測取樣拒絕後的重抽，等同 (p − q)+ 正規化，q 是猜測的 one-hot）
static int32_t dist_draw(const dist *d, uint64_t *rng, int32_t exclude) {
    double tot = 0;
    for (int i = 0; i < d->n; i++) if (d->id[i] != exclude) tot += d->p[i];
    if (tot <= 0) return d->id[0];
    double u = rng_unif(rng) * tot;
    for (int i = 0; i < d->n; i++) {
        if (d->id[i] == exclude) continue;
        u -= d->p[i];
        if (u <= 0) return d->id[i];
    }
    for (int i = d->n - 1; i >= 0; i--) if (d->id[i] != exclude) return d->id[i];
    return d->id[0];
}

// 結果與「從 0 掃起、比目前最大的大才換」逐位元相同：同值取編號小的；NaN 不會被選（lg[0] 是 NaN 時是 0）。
// 一個一個比的版本每個元素都等上一次比較的結果（248320 個約 0.7 ms）；這裡先 16 路分開求最大值，
// 再以 16 個一塊找第一個等於最大值的位置，兩趟都能向量化
static int32_t argmax_cpu(const float *lg) {
    if (!(lg[0] == lg[0])) return 0;
    float m[16];
    for (int q = 0; q < 16; q++) m[q] = lg[0];
    for (int v = 0; v < SM_VOCAB; v += 16)
        for (int q = 0; q < 16; q++) m[q] = lg[v + q] > m[q] ? lg[v + q] : m[q];
    float mx = m[0];
    for (int q = 1; q < 16; q++) mx = m[q] > mx ? m[q] : mx;
    int v = 0;
    for (; v < SM_VOCAB; v += 16) {
        int hit = 0;
        for (int q = 0; q < 16; q++) hit |= lg[v + q] == mx;
        if (hit) break;
    }
    while (lg[v] != mx) v++;
    return v;
}

// 段尾停在第一個交接點：pts 裡的位置照 s0 起算對齊到 cc（GDN 分塊）的倍數 a，start < a < end 的最小的 a 當新的段尾
// （a 是合法的分段點：與一次算完逐位元相同）。a − start < cc 不會發生（start 也是從 s0 起算的分段點）
int sm_engine_par_clip(int s0, int start, int end, const int *pts, int n, int cc) {
    int out = end;
    for (int k = 0; k < n; k++) {
        if (pts[k] <= s0) continue;
        const int a = s0 + (pts[k] - s0) / cc * cc;
        if (a > start && a < out) out = a;
    }
    return out;
}

// 推測解碼的接受判定（同 sm_engine_generate_ex）：lg 是 nd + 1 列 logits（第 t 列 = 餵了第 t 個 token 之後），dr 是 nd 個猜測。
// 回傳接受幾個（j），*nx = 下一個 token。greedy：argmax 比對；取樣：依機率接受、拒絕時從 (p − q)+ 重抽（rng 會前進）
int sm_engine_spec_accept(const float *lg, const int32_t *dr, int nd, const sm_gen *g, unsigned long long *rng, int32_t *nx) {
    int j = 0;
    if (g->temperature <= 0) {
        while (j < nd && argmax_cpu(lg + (size_t)j * SM_VOCAB) == dr[j]) j++;
        *nx = argmax_cpu(lg + (size_t)j * SM_VOCAB);
        return j;
    }
    uint64_t r = *rng;
    dist d;
    for (;;) {
        make_dist(lg + (size_t)j * SM_VOCAB, g, &d);
        if (j == nd) { *nx = dist_draw(&d, &r, -1); break; }
        if (rng_unif(&r) < dist_p(&d, dr[j])) { j++; continue; }
        *nx = dist_draw(&d, &r, dr[j]);
        break;
    }
    *rng = r;
    return j;
}

// 取樣（與 sm_engine_generate_ex 相同的規則）：temperature ≤ 0 → argmax；否則前 k 個 → softmax(logit / T) → top-p
int32_t sm_engine_sample(const float *lg, const sm_gen *g, unsigned long long *rng) {
    if (g->temperature <= 0) return argmax_cpu(lg);
    dist d;
    make_dist(lg, g, &d);
    uint64_t r = *rng;
    const int32_t t = dist_draw(&d, &r, -1);
    *rng = r;
    return t;
}

