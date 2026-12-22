// qwenark: CUDA 後端的冒煙測試（不用模型）：裝置、cudaMalloc、pinned、stream、event 計時、kernel 依名稱啟動、PDL、CUDA Graph。
// 用法：build/gpu_smoke；全部通過回傳 0
#include "gpu.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
#define CHECK(c, ...)                                                                                       \
    do {                                                                                                    \
        if (!(c)) { fails++; fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); } \
    } while (0)

int main(void) {
    sm_gpu *g = sm_gpu_open();
    if (!g) { fprintf(stderr, "sm_gpu_open：%s\n", sm_gpu_error()); return 1; }
    size_t gf, gt;
    sm_gpu_mem_info(&gf, &gt);
    printf("GPU %s，%d SM，cudaMemGetInfo free %.1f / %.1f GB\n", sm_gpu_name(g), sm_gpu_sm_count(g), gf / 1e9, gt / 1e9);

    // ---- 架構與歸約（k_probe）
    enum { N = 1 << 20 };
    sm_stream *s = sm_stream_new(g);
    sm_dbuf dx, dy, du, dp;
    CHECK(sm_dbuf_new(g, N * 4, &dx) && sm_dbuf_new(g, N * 4, &dy) && sm_dbuf_new(g, N * 4, &du) && sm_dbuf_new(g, 16, &dp), "dbuf：%s", sm_gpu_error());
    CHECK(sm_gpu_allocated(g) == 3 * N * 4 + 16, "allocated = %zu", sm_gpu_allocated(g));
    unsigned *hu = sm_host_alloc(g, N * 4);
    float *hx = sm_host_alloc(g, N * 4), *hy = sm_host_alloc(g, N * 4);
    CHECK(hu && hx && hy, "host_alloc：%s", sm_gpu_error());
    unsigned long long want = 0;
    for (unsigned i = 0; i < N; i++) { hu[i] = i * 2654435761u >> 20; want += hu[i]; hx[i] = (float)(i % 1000) * 0.5f; hy[i] = 1.0f; }
    sm_memcpy_h2d(s, du.dev, hu, N * 4);
    const sm_kernel *kp = sm_kernel_get(g, "probe");
    CHECK(kp != NULL, "沒有 probe");
    CHECK(sm_kernel_get(g, "no_such_kernel") == NULL, "不存在的 kernel 應該回 NULL");
    void *dpp = dp.dev, *dup = du.dev;
    unsigned n = N;
    void *pa[] = {&dpp, &dup, &n};
    const unsigned g1[3] = {1, 1, 1}, b256[3] = {256, 1, 1};
    CHECK(sm_kernel_launch(s, kp, g1, b256, 0, pa, false), "launch probe：%s", sm_gpu_error());
    unsigned out[2] = {0};
    sm_memcpy_d2h(s, out, dp.dev, 8);
    CHECK(sm_stream_sync(s), "sync：%s", sm_gpu_error());
    printf("kernel 編譯架構 __CUDA_ARCH__ = %u；歸約 %u（應為 %u）\n", out[0], out[1], (unsigned)want);
    CHECK(out[0] == 1210, "__CUDA_ARCH__ = %u（應為 1210，sm_121a）", out[0]);
    CHECK(out[1] == (unsigned)want, "歸約錯");

    // ---- saxpy + event 計時（y = 2x + y，跑 R 次）
    sm_memcpy_h2d(s, dx.dev, hx, N * 4);
    sm_memcpy_h2d(s, dy.dev, hy, N * 4);
    const sm_kernel *ks = sm_kernel_get(g, "saxpy");
    void *yp = dy.dev, *xp = dx.dev;
    float a = 2.0f;
    void *sa[] = {&yp, &xp, &a, &n};
    const unsigned gs[3] = {(N + 255) / 256, 1, 1};
    sm_event *e0 = sm_event_new(true), *e1 = sm_event_new(true);
    enum { R = 100 };
    sm_event_record(e0, s);
    for (int r = 0; r < R; r++) CHECK(sm_kernel_launch(s, ks, gs, b256, 0, sa, r > 0), "launch saxpy：%s", sm_gpu_error());
    sm_event_record(e1, s);
    sm_memcpy_d2h(s, hy, dy.dev, N * 4);
    CHECK(sm_stream_sync(s), "sync：%s", sm_gpu_error());
    const double ms = sm_event_ms(e0, e1);
    int bad = 0;
    for (unsigned i = 0; i < N; i++) if (fabsf(hy[i] - (1.0f + R * 2.0f * hx[i])) > 1e-3f * (1.0f + R * 2.0f * hx[i])) bad++;
    printf("saxpy × %d（PDL）：%.3f ms，%.1f µs / 次，%.0f GB/s；錯 %d 個\n", R, ms, ms * 1e3 / R, 12.0 * N * R / (ms * 1e-3) / 1e9, bad);
    CHECK(bad == 0, "saxpy 結果錯 %d 個", bad);
    CHECK(ms > 0, "event 計時失敗");

    // ---- CUDA Graph：capture 1000 個空 kernel（有 / 沒有 PDL），比較 stream 與 graph 的每個 kernel 成本
    const sm_kernel *ke = sm_kernel_get(g, "empty");
    const unsigned g48[3] = {48, 1, 1};
    enum { NK = 1000 };
    double t_stream = 0, t_graph[2] = {0};
    sm_event_record(e0, s);
    for (int i = 0; i < NK; i++) sm_kernel_launch(s, ke, g48, b256, 0, NULL, false);
    sm_event_record(e1, s);
    sm_stream_sync(s);
    t_stream = sm_event_ms(e0, e1);
    for (int pdl = 0; pdl < 2; pdl++) {
        sm_graph *gr = NULL;
        CHECK(sm_graph_begin(s), "graph_begin：%s", sm_gpu_error());
        for (int i = 0; i < NK; i++) sm_kernel_launch(s, ke, g48, b256, 0, NULL, pdl && i > 0);
        CHECK(sm_graph_end(s, &gr), "graph_end：%s", sm_gpu_error());
        CHECK(gr && sm_graph_nodes(gr) == NK, "graph nodes = %d", sm_graph_nodes(gr));
        sm_graph_launch(gr, s); // 暖身
        sm_stream_sync(s);
        sm_event_record(e0, s);
        for (int r = 0; r < 5; r++) sm_graph_launch(gr, s);
        sm_event_record(e1, s);
        CHECK(sm_stream_sync(s), "graph launch：%s", sm_gpu_error());
        t_graph[pdl] = sm_event_ms(e0, e1) / 5;
        // 同樣拓樸再 capture 一次：cudaGraphExecUpdate 應該成功沿用
        sm_graph *same = gr;
        CHECK(sm_graph_begin(s), "graph_begin 2");
        for (int i = 0; i < NK; i++) sm_kernel_launch(s, ke, g48, b256, 0, NULL, pdl && i > 0);
        CHECK(sm_graph_end(s, &gr) && gr == same, "graph update 沒有沿用 exec");
        sm_graph_free(gr);
    }
    printf("%d 個空 kernel（48×256）：stream %.2f µs / 個，graph %.2f µs / 個，graph + PDL %.2f µs / 個\n", NK, t_stream * 1e3 / NK, t_graph[0] * 1e3 / NK,
           t_graph[1] * 1e3 / NK);
    CHECK(t_graph[0] > 0 && t_graph[1] > 0, "graph 計時失敗");

    // ---- 預算：超過 SALMON_GPU_MAX_GB 的配置要被拒絕（不真的配置）
    sm_dbuf big;
    CHECK(!sm_dbuf_new(g, sm_gpu_budget(g) + 1, &big), "超過預算的配置應該失敗");
    printf("超過預算的配置被拒絕：%s\n", sm_gpu_error());

    sm_event_free(e0);
    sm_event_free(e1);
    sm_host_free(g, hu); sm_host_free(g, hx); sm_host_free(g, hy);
    sm_dbuf_free(g, &dx); sm_dbuf_free(g, &dy); sm_dbuf_free(g, &du); sm_dbuf_free(g, &dp);
    CHECK(sm_gpu_allocated(g) == 0, "釋放後 allocated = %zu", sm_gpu_allocated(g));
    sm_stream_free(s);
    sm_gpu_close(g);
    printf(fails ? "%d 個失敗\n" : "全部通過\n", fails);
    return fails != 0;
}
