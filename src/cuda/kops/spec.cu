// kops：推測解碼的接受判定（同 qwental src/engine.c 的 sm_engine_spec_accept、make_dist、dist_p、dist_draw、rng_next）。
// greedy：kops_argmax 每列，再逐一比對；取樣：kops_topk 每列（前 top_k 個，同值取編號小的 = make_dist 的插入排序），
// 之後照 CPU 的順序做（dist.cuh，同 kops_sample；結果同 CPU 的順序，常見情況用整數算）。
#include "dist.cuh"

namespace kops {

struct spec_ws {
    int32_t am[KOPS_NBMAX];
    int32_t ids[KOPS_NBMAX * DMAX]; // [nd + 1][k]（kops_topk 的排列）
    float vals[KOPS_NBMAX * DMAX];
};
static size_t lm_off() { return (sizeof(spec_ws) + 255) / 256 * 256; }

__device__ void finish(int nd, int j, int32_t nx, kops_spec *sp, int32_t *out, int32_t *pos, int32_t *hist) {
    out[0] = j;
    out[1] = nx;
    sp->J = j + 1;
    sp->par ^= 1;
    if (pos) {
        const int np = *pos + j + 1;
        *pos = np;
        if (hist) hist[np + 2] = nx;
    }
}

__global__ void k_accept_greedy(int nd, const spec_ws *w, const int32_t *dr, kops_spec *sp, int32_t *out, int32_t *pos, int32_t *hist) {
    gdep_wait();
    int j = 0;
    while (j < nd && w->am[j] == dr[j]) j++;
    finish(nd, j, w->am[j], sp, out, pos, hist);
}

// 一列一列：make_dist → 不是最後一列就依機率接受猜測（rng_unif < p(猜測)，下一列），拒絕或最後一列就 dist_draw（拒絕時排除猜測）。
// W = 32：k ≤ 32，只用 warp 0
template <int W>
__device__ void accept_rows(int nd, int k, kops_gen g, const spec_ws *w, const int32_t *dr, uint64_t &r, int &j, int32_t &nx, float *p,
                            dist_smem &Y) {
    const int i = threadIdx.x;
    for (j = 0;; j++) {
        const int32_t *ids = w->ids + (size_t)j * k;
        float pv;
        const int n = make_dist<W>(w->vals + (size_t)j * k, k, g.temperature, g.top_p, p, pv, Y);
        if (j == nd) {
            nx = dist_draw<W>(ids, p, pv, n, r, -1, Y);
            return;
        }
        const int32_t d = dr[j];
        int ph = 0;
        const float pd = __uint_as_float((uint32_t)dall<W, 1>(ph, dred{(i < n && ids[i] == d) ? (unsigned long long)__float_as_uint(pv) : 0ull, 0, DBIG, DNEG, 0}, Y).s);
        // rng_unif < pd：R·2^-53 < m·2^(e − 23) ⟺ R < m·2^(e + 30)
        const unsigned long long R = rng_next(r) >> 11;
        bool acc;
        if (pd >= 0.0f && pd <= 1.0f) {
            uint32_t m;
            int e;
            fdec(pd, m, e);
            const int t = -(e + 30);
            if (t <= 0) acc = R < ((unsigned long long)m << -t);
            else if (t >= 24) acc = R == 0 && m > 0;
            else acc = R < (((unsigned long long)m + (1ull << t) - 1) >> t);
        } else acc = (double)R * (1.0 / 9007199254740992.0) < (double)pd;
        dsync<W>(); // 之後的歸約用同一組
        if (!acc) {
            nx = dist_draw<W>(ids, p, pv, n, r, d, Y);
            return;
        }
    }
}

__global__ void __launch_bounds__(SP_T) k_accept_sample(int nd, int k, kops_gen g, const spec_ws *w, const int32_t *dr, uint64_t *rngp,
                                                        kops_spec *sp, int32_t *out, int32_t *pos, int32_t *hist) {
    gdep_wait();
    __shared__ float p[DMAX];
    __shared__ dist_smem Y;
    uint64_t r = *rngp;
    int j;
    int32_t nx;
    if (k <= 32) {
        if (threadIdx.x >= 32) return;
        accept_rows<32>(nd, k, g, w, dr, r, j, nx, p, Y);
    } else accept_rows<SP_T>(nd, k, g, w, dr, r, j, nx, p, Y);
    if (threadIdx.x == 0) {
        *rngp = r;
        finish(nd, j, nx, sp, out, pos, hist);
    }
}

} // namespace kops

using namespace kops;

extern "C" size_t kops_spec_ws_bytes(void) { return lm_off() + kops_lm_ws_bytes(KOPS_NBMAX); }

extern "C" int kops_spec_accept(kops_stream s, int nd, const float *logits, int n, int ld, const int32_t *draft, kops_gen g, uint64_t *rng,
                                kops_spec *sp, int32_t *out, int32_t *pos, int32_t *hist, void *wsv) {
    if (nd < 0 || nd + 1 > KOPS_NBMAX) return (int)cudaErrorInvalidValue;
    spec_ws *w = (spec_ws *)wsv;
    void *lws = (uint8_t *)wsv + lm_off();
    if (g.temperature <= 0) {
        int e = kops_argmax(s, nd + 1, logits, n, ld, w->am, lws);
        if (e) return e;
        return launch(s, dim3(1), dim3(1), 0, k_accept_greedy, nd, (const spec_ws *)w, draft, sp, out, pos, hist);
    }
    const int k = dist_k(g.top_k);
    int e = kops_topk(s, nd + 1, logits, n, ld, k, w->ids, w->vals, lws);
    if (e) return e;
    return launch(s, dim3(1), dim3(SP_T), 0, k_accept_sample, nd, k, g, (const spec_ws *)w, draft, rng, sp, out, pos, hist);
}
