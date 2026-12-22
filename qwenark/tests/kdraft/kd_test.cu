// kdraft 測試：用 qwental 產生的黃金資料（tests/kdraft/gen_golden.sh）
//   - taps 檔：每個位置 [pos, token, 5 × 2560 float]（qwental 主模型的 tap，prompt + greedy 生成）
//   - dfdump：qwental（Metal）DFlash2 每塊的 path[7]、prob[7]、前 16 名的值 [7][16] 與 draft vocab index [7][16]
// 依 qwental qw_engine_df_test 的做法：從 prompt 結尾起每個位置 s 猜一塊（anchor = toks[s]，上下文每次最多 8 列補到 s − 1），
// 比對 path / 前 16 名、算平均猜中數（path 與實際 greedy 序列從頭連續相同的個數），並計時。
// 用法：kd_test --pack P --vocab V --gguf DIR --taps F --npr N [--ref DUMP] [--dump DIR --dump-s S] [--bench N]
#include "kdraft/kdraft.h"
#include "kops/kops.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <dirent.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <algorithm>

#define CK(x) do { cudaError_t e_ = (cudaError_t)(x); if (e_) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

// ---------------------------------------------------------------- 最小的 GGUF tensor 查表
struct gtensor { std::string name; uint32_t type; uint64_t off; std::vector<uint64_t> dims; const uint8_t *data; };
struct gfile { const uint8_t *p = nullptr; size_t n = 0, pos = 0; uint64_t data0 = 0; std::vector<gtensor> t; };
static uint64_t rd(gfile &g, int n) { uint64_t v = 0; memcpy(&v, g.p + g.pos, n); g.pos += n; return v; }
static std::string rs(gfile &g) { const uint64_t n = rd(g, 8); std::string s((const char *)g.p + g.pos, n); g.pos += n; return s; }
static void skipv(gfile &g, uint32_t ty) {
    static const int sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    if (ty == 8) { rs(g); return; }
    if (ty == 9) { const uint32_t et = (uint32_t)rd(g, 4); const uint64_t n = rd(g, 8); for (uint64_t i = 0; i < n; i++) skipv(g, et); return; }
    g.pos += sz[ty];
}
static bool gopen(const char *path, gfile &g) {
    const int fd = open(path, O_RDONLY);
    if (fd < 0) return false;
    struct stat st;
    fstat(fd, &st);
    g.n = (size_t)st.st_size;
    g.p = (const uint8_t *)mmap(nullptr, g.n, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (g.p == MAP_FAILED || memcmp(g.p, "GGUF", 4)) return false;
    g.pos = 4;
    rd(g, 4);
    const uint64_t nt = rd(g, 8), nkv = rd(g, 8);
    uint64_t align = 32;
    for (uint64_t i = 0; i < nkv; i++) {
        const std::string k = rs(g);
        const uint32_t ty = (uint32_t)rd(g, 4);
        if (k == "general.alignment" && ty == 4) align = rd(g, 4);
        else skipv(g, ty);
    }
    for (uint64_t i = 0; i < nt; i++) {
        gtensor t;
        t.name = rs(g);
        const uint32_t nd = (uint32_t)rd(g, 4);
        for (uint32_t d = 0; d < nd; d++) t.dims.push_back(rd(g, 8));
        t.type = (uint32_t)rd(g, 4);
        t.off = rd(g, 8);
        g.t.push_back(t);
    }
    g.data0 = (g.pos + align - 1) / align * align;
    for (auto &t : g.t) t.data = g.p + g.data0 + t.off;
    return true;
}
static const gtensor *gfind(std::vector<gfile> &fs, const char *name) {
    for (auto &f : fs)
        for (auto &t : f.t)
            if (t.name == name) return &t;
    return nullptr;
}

static void wfile(const std::string &path, const void *p, size_t n) {
    FILE *f = fopen(path.c_str(), "wb");
    if (f) { fwrite(p, 1, n, f); fclose(f); }
}

int main(int argc, char **argv) {
    const char *pack = nullptr, *vocab = nullptr, *gdir = nullptr, *taps = nullptr, *ref = nullptr, *dumpdir = nullptr;
    int npr = -1, dump_s = -1, bench = 0, maxblk = 1 << 30;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--pack") pack = argv[i + 1];
        else if (a == "--vocab") vocab = argv[i + 1];
        else if (a == "--gguf") gdir = argv[i + 1];
        else if (a == "--taps") taps = argv[i + 1];
        else if (a == "--npr") npr = atoi(argv[i + 1]);
        else if (a == "--ref") ref = argv[i + 1];
        else if (a == "--dump") dumpdir = argv[i + 1];
        else if (a == "--dump-s") dump_s = atoi(argv[i + 1]);
        else if (a == "--bench") bench = atoi(argv[i + 1]);
        else if (a == "--max") maxblk = atoi(argv[i + 1]);
    }
    if (!pack || !vocab || !gdir) {
        fprintf(stderr, "用法：%s --pack P --vocab V --gguf DIR [--taps F --npr N] [--ref DUMP] [--dump DIR --dump-s S] [--bench N] [--max N]\n", argv[0]);
        return 2;
    }
    // GGUF：lm_head（Q6_K，留在 mmap）、token_embd（複製到裝置）
    std::vector<gfile> gf;
    {
        DIR *d = opendir(gdir);
        std::vector<std::string> names;
        for (struct dirent *e; d && (e = readdir(d));)
            if (strstr(e->d_name, ".gguf")) names.push_back(std::string(gdir) + "/" + e->d_name);
        if (d) closedir(d);
        std::sort(names.begin(), names.end());
        for (auto &n : names) { gfile g; if (!gopen(n.c_str(), g)) { fprintf(stderr, "GGUF %s 讀不了\n", n.c_str()); return 1; } gf.push_back(std::move(g)); }
    }
    const gtensor *lm = gfind(gf, "output.weight"), *em = gfind(gf, "token_embd.weight");
    if (!lm || !em) { fprintf(stderr, "GGUF 缺 output.weight / token_embd.weight\n"); return 1; }
    const int embfmt = em->type == 23 ? KOPS_IQ4_XS : em->type == 8 ? KOPS_Q8_0 : em->type == 30 ? KOPS_BF16 : -1;
    const size_t embrow = em->type == 23 ? 2560 / 256 * 136 : em->type == 8 ? 2560 / 32 * 34 : 5120;
    void *demb = nullptr;
    CK(cudaMalloc(&demb, embrow * em->dims[1]));
    CK(cudaMemcpy(demb, em->data, embrow * em->dims[1], cudaMemcpyHostToDevice));
    kdraft_cfg cfg = {pack, vocab, lm->data, (int)lm->type, (int)lm->dims[1], demb, embfmt, 64, 0.8f};
    char err[512];
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    kdraft *kd = kdraft_new(&cfg, err, sizeof err);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    if (!kd) { fprintf(stderr, "%s\n", err); return 1; }
    float ms;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    printf("kdraft 載入：權重 %.1f MB，%.0f ms\n", kdraft_weight_bytes(kd) / 1e6, ms);
    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    kdraft_state *dst = kdraft_dstate(kd);
    kdraft_debug dbg;
    kdraft_get_debug(kd, &dbg);

    // ---------------------------------------------------------------- 黃金資料
    std::vector<float> feats;
    std::vector<int32_t> toks;
    int n = 0;
    if (taps) {
        FILE *f = fopen(taps, "rb");
        if (!f) { fprintf(stderr, "開不了 %s\n", taps); return 1; }
        const size_t rec = 8 + 4 * KDRAFT_TAPW;
        fseek(f, 0, SEEK_END);
        n = (int)(ftell(f) / rec);
        fseek(f, 0, SEEK_SET);
        feats.resize((size_t)n * KDRAFT_TAPW);
        toks.resize(n);
        for (int i = 0; i < n; i++) {
            int32_t hd[2];
            if (fread(hd, 4, 2, f) != 2 || fread(&feats[(size_t)i * KDRAFT_TAPW], 4, KDRAFT_TAPW, f) != KDRAFT_TAPW) { n = i; break; }
            toks[i] = hd[1];
        }
        fclose(f);
    }
    std::vector<uint8_t> rdump;
    if (ref) {
        FILE *f = fopen(ref, "rb");
        if (f) { fseek(f, 0, SEEK_END); rdump.resize(ftell(f)); fseek(f, 0, SEEK_SET); if (fread(rdump.data(), 1, rdump.size(), f) != rdump.size()) rdump.clear(); fclose(f); }
    }
    const size_t drec = 7 * 4 * 2 + 7 * 16 * 4 * 2;
    std::vector<std::vector<int32_t>> offp; // 逐塊（乾淨上下文）猜的 path，依 s
    if (taps && npr > 0) {
        uint16_t *dtap = kdraft_tap_buf(kd);
        std::vector<__half> hrow((size_t)8 * KDRAFT_TAPW);
        int done = 0, blk = 0;
        long acc = 0, racc = 0, pos_same = 0, pos_tot = 0, set_same = 0, ord_same = 0, path_eq = 0;
        double dmax = 0, dsum = 0, pdmax = 0, tdraft = 0, tctx = 0;
        int nctx = 0;
        long hist[8] = {0};
        offp.assign((size_t)n, {});
        for (int s = npr; s + KDRAFT_BLOCK < n && blk < maxblk; s++, blk++) {
            while (done < s) {
                const int r = s - done < 8 ? s - done : 8;
                for (int i = 0; i < r; i++)
                    for (int j = 0; j < KDRAFT_TAPW; j++) hrow[(size_t)i * KDRAFT_TAPW + j] = __float2half_rn(feats[(size_t)(done + i) * KDRAFT_TAPW + j]);
                CK(cudaMemcpyAsync(dtap, hrow.data(), (size_t)r * KDRAFT_TAPW * 2, cudaMemcpyHostToDevice, st));
                CK(cudaEventRecord(e0, st));
                CK(kdraft_ctx(kd, st, 0, r, nullptr, done));
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                CK(cudaEventElapsedTime(&ms, e0, e1));
                if (r == 8) { tctx += ms; nctx++; }
                done += r;
            }
            CK(kdraft_set(kd, st, s, toks[s], 0));
            CK(cudaEventRecord(e0, st));
            CK(kdraft_draft(kd, st));
            CK(cudaEventRecord(e1, st));
            kdraft_state hs;
            CK(cudaMemcpyAsync(&hs, dst, sizeof hs, cudaMemcpyDeviceToHost, st));
            float tv[7 * 16];
            int32_t ti[7 * 16];
            CK(cudaMemcpyAsync(tv, dbg.topv, sizeof tv, cudaMemcpyDeviceToHost, st));
            CK(cudaMemcpyAsync(ti, dbg.topi, sizeof ti, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaEventElapsedTime(&ms, e0, e1));
            if (blk >= 3) tdraft += ms;
            int k = 0;
            while (k < 7 && hs.path[k] == toks[s + 1 + k]) k++;
            acc += k;
            hist[k]++;
            offp[s].assign(hs.path, hs.path + 7);
            if (s == dump_s && dumpdir) {
                mkdir(dumpdir, 0755);
                std::vector<float> lg((size_t)7 * dbg.ldl), hp(7 * 256), x(8 * 2560);
                std::vector<__half> xh(8 * 2560);
                CK(cudaMemcpy(lg.data(), dbg.logits, lg.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(hp.data(), dbg.hp, hp.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(x.data(), dbg.x, x.size() * 4, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(xh.data(), dbg.xh, xh.size() * 2, cudaMemcpyDeviceToHost));
                std::vector<float> lgv((size_t)7 * dbg.nv);
                for (int r = 0; r < 7; r++) memcpy(&lgv[(size_t)r * dbg.nv], &lg[(size_t)r * dbg.ldl], (size_t)dbg.nv * 4);
                const std::string D = dumpdir;
                wfile(D + "/logits.bin", lgv.data(), lgv.size() * 4);
                wfile(D + "/hp.bin", hp.data(), hp.size() * 4);
                wfile(D + "/x.bin", x.data(), x.size() * 4);
                wfile(D + "/xh.bin", xh.data(), xh.size() * 2);
                wfile(D + "/topv.bin", tv, sizeof tv);
                wfile(D + "/topi.bin", ti, sizeof ti);
                wfile(D + "/path.bin", hs.path, sizeof hs.path);
                wfile(D + "/prob.bin", hs.prob, sizeof hs.prob);
                printf("dump：s = %d → %s\n", s, dumpdir);
            }
            if (!rdump.empty() && (size_t)(blk + 1) * drec <= rdump.size()) {
                const uint8_t *R = rdump.data() + (size_t)blk * drec;
                const int32_t *rp = (const int32_t *)R;
                const float *rpr = (const float *)(R + 28), *rtv = (const float *)(R + 56);
                const int32_t *rti = (const int32_t *)(R + 56 + 7 * 16 * 4);
                int kr = 0;
                while (kr < 7 && rp[kr] == toks[s + 1 + kr]) kr++;
                racc += kr;
                bool eq = true;
                for (int i = 0; i < 7; i++) {
                    pos_tot++;
                    pos_same += hs.path[i] == rp[i];
                    eq = eq && hs.path[i] == rp[i];
                    if (hs.path[i] == rp[i]) pdmax = fmax(pdmax, fabs(hs.prob[i] - rpr[i]));
                    std::vector<int> a(ti + 16 * i, ti + 16 * i + 16), b(rti + 16 * i, rti + 16 * i + 16);
                    ord_same += a == b;
                    std::sort(a.begin(), a.end());
                    std::sort(b.begin(), b.end());
                    set_same += a == b;
                    for (int j = 0; j < 16; j++) {
                        const double d = fabs(tv[16 * i + j] - rtv[16 * i + j]);
                        dmax = fmax(dmax, d);
                        dsum += d;
                    }
                }
                path_eq += eq;
            }
        }
        printf("%d 塊：平均猜中 %.3f 個（最多 7）；分布", blk, (double)acc / blk);
        for (int k = 0; k <= 7; k++) printf(" %d:%ld", k, hist[k]);
        printf("\n每塊 draft GPU %.1f µs（逐塊、含 launch）；ctx 8 列 %.1f µs\n", 1e3 * tdraft / (blk > 3 ? blk - 3 : 1), nctx ? 1e3 * tctx / nctx : 0.0);
        if (!rdump.empty())
            printf("對照 qwental：qwental 平均猜中 %.3f；path 整塊相同 %ld / %d、逐位置 %.2f%%；前 16 名集合相同 %.2f%%、順序也相同 %.2f%%；"
                   "前 16 名值 |Δ| 最大 %.4f 平均 %.5f；prob |Δ| 最大 %.5f\n",
                   (double)racc / blk, path_eq, blk, 100.0 * pos_same / pos_tot, 100.0 * set_same / pos_tot, 100.0 * ord_same / pos_tot, dmax,
                   dsum / (pos_tot * 16.0), pdmax);
    }
    // ---------------------------------------------------------------- 推測解碼的迴圈（裝置端 accept）：主模型 = 黃金 greedy 序列
    // 每輪：驗證 anchor + 7 個猜測（res[i] = toks[s + 1 + i]）、tap 列 0…7 = 位置 s…s + 7 → ctx(位置 = state.s) → accept → draft。
    // 新的 slot（環狀 KV 從頭來）；每輪的 path 要和上面逐塊（乾淨上下文）在同一個 s 猜的相同（多寫的位置 ≥ s' 不影響）
    if (taps && npr > 0) {
        kdraft_slot *sl = kdraft_slot_new(kd);
        kdraft_use(kd, sl);
        kdraft_state *ds = kdraft_dstate(kd);
        uint16_t *dtap = kdraft_tap_buf(kd);
        std::vector<__half> hrow((size_t)8 * KDRAFT_TAPW);
        auto put = [&](int p0, int r) {
            for (int i = 0; i < r; i++)
                for (int j = 0; j < KDRAFT_TAPW; j++) hrow[(size_t)i * KDRAFT_TAPW + j] = __float2half_rn(feats[(size_t)(p0 + i) * KDRAFT_TAPW + j]);
            CK(cudaMemcpyAsync(dtap, hrow.data(), (size_t)r * KDRAFT_TAPW * 2, cudaMemcpyHostToDevice, st));
        };
        for (int p0 = 0; p0 < npr; p0 += 8) { const int r = npr - p0 < 8 ? npr - p0 : 8; put(p0, r); CK(kdraft_ctx(kd, st, 0, r, nullptr, p0)); }
        CK(kdraft_set(kd, st, npr, toks[npr], 0));
        CK(kdraft_draft(kd, st));
        int32_t *dres, *djn;
        CK(cudaMalloc(&dres, 8 * 4));
        CK(cudaMalloc(&djn, 8));
        kdraft_state hs;
        CK(cudaMemcpyAsync(&hs, ds, sizeof hs, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
        int s = npr, rounds = 0, adv = 0, bad = 0, cmp = 0;
        int32_t prev[7];
        memcpy(prev, hs.path, sizeof prev);
        double tr = 0;
        while (s + 16 < n) {
            CK(cudaMemcpyAsync(dres, &toks[s + 1], 8 * 4, cudaMemcpyHostToDevice, st));
            put(s, 8);
            CK(cudaEventRecord(e0, st));
            CK(kdraft_ctx(kd, st, 0, 8, &ds->s, 0));
            if (rounds & 1) { // 奇數輪：接受判定在 CPU（模擬 kops_spec_accept 的 out[2]），走 kdraft_commit
                int jj = 0;
                while (jj < 7 && toks[s + 1 + jj] == prev[jj]) jj++;
                const int32_t jn[2] = {jj, toks[s + 1 + jj]};
                CK(cudaMemcpyAsync(djn, jn, 8, cudaMemcpyHostToDevice, st));
                CK(kdraft_commit(kd, st, djn));
            } else
                CK(kdraft_accept(kd, st, 7, dres));
            CK(kdraft_draft(kd, st));
            CK(cudaEventRecord(e1, st));
            CK(cudaMemcpyAsync(&hs, ds, sizeof hs, cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaEventElapsedTime(&ms, e0, e1));
            tr += ms;
            int j = 0;
            while (j < 7 && toks[s + 1 + j] == prev[j]) j++;
            if (hs.nacc != j || hs.s != s + j + 1 || hs.next != toks[s + j + 1]) { bad++; if (bad < 5) fprintf(stderr, "accept 不符：s %d j %d / %d、s' %d\n", s, j, hs.nacc, hs.s); }
            s = hs.s;
            memcpy(prev, hs.path, sizeof prev);
            rounds++;
            adv += hs.nacc + 1;
            if ((size_t)s < offp.size() && !offp[s].empty()) { cmp++; bad += memcmp(offp[s].data(), hs.path, 28) != 0; }
            bad += hs.vtok[0] != hs.next || memcmp(hs.vtok + 1, hs.path, 28) != 0;
        }
        printf("推測迴圈：%d 輪前進 %d 個 token（每輪 %.2f 個 = 接受 %.2f + 1），accept / path 不符 %d（比對 %d 輪），每輪 ctx 8 + accept + draft %.1f µs\n",
               rounds, adv, (double)adv / rounds, (double)adv / rounds - 1, bad, cmp, 1e3 * tr / rounds);
        CK(cudaFree(dres));
        CK(cudaFree(djn));
        kdraft_use(kd, kdraft_default_slot(kd));
        kdraft_slot_free(sl);
        if (bad) return 1;
    }
    // ---------------------------------------------------------------- 一輪的成本（CUDA Graph：ctx 8 列 + accept + draft）
    if (bench > 0) {
        int32_t *dres;
        CK(cudaMalloc(&dres, 8 * 4));
        CK(cudaMemset(dres, 0, 8 * 4)); // res = 0（token 0）：多半一個都不中，每輪前進 1
        CK(kdraft_set(kd, st, 1000, 100, 0));
        CK(cudaStreamSynchronize(st));
        struct { const char *nm; int what; } cases[] = {{"draft", 0}, {"ctx 8 列", 1}, {"ctx 8 + accept + draft（一輪）", 2}};
        for (auto &c : cases) {
            cudaGraph_t g;
            cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            if (c.what == 0) CK(kdraft_draft(kd, st));
            else if (c.what == 1) CK(kdraft_ctx(kd, st, 0, 8, &dst->s, 0));
            else if (c.what == 2) { CK(kdraft_ctx(kd, st, 0, 8, &dst->s, 0)); CK(kdraft_accept(kd, st, 7, dres)); CK(kdraft_draft(kd, st)); }
            CK(cudaStreamEndCapture(st, &g));
            CK(cudaGraphInstantiate(&ge, g, 0));
            for (int i = 0; i < 5; i++) CK(cudaGraphLaunch(ge, st));
            CK(cudaEventRecord(e0, st));
            for (int i = 0; i < bench; i++) CK(cudaGraphLaunch(ge, st));
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&ms, e0, e1));
            printf("graph %-34s %8.1f µs / 次\n", c.nm, 1e3 * ms / bench);
            cudaGraphExecDestroy(ge);
            cudaGraphDestroy(g);
        }
        CK(cudaFree(dres));
    }
    kdraft_free(kd);
    cudaFree(demb);
    return 0;
}
