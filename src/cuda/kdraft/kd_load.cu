// kdraft 的載入：DF2P 打包檔（Strata tools/dflash2_pack.py；qwental src/dflash.c 讀的同一個檔）→ 裝置記憶體的 tile 版面。
//   版面（16 列一個 tile，值與位元組數不變，見 kdraft.cu 開頭）：
//   Q4_0  tile (T, bp)：lane l = (g = l/4, t = l%4) 的 uint4 = 列 16T+g、16T+g+8 × 區塊 2bp、2bp+1 的第 4t…4t+3 個 nibble 位元組；
//         uint2 = 這 4 個 (列, 區塊) 的 FP16 d（列 g 區塊 0、列 g+8 區塊 0、列 g 區塊 1、列 g+8 區塊 1）
//   Q6_K  tile (T, 超區塊)：3360 位元組 = nibble 面 2048（uint4 [4][32 lane]：子區塊 s 一個 32 位元字 = 列 g 16 位元 | 列 g+8 16 位元，
//         16 位元 = v0 | v2<<4 | v1<<8 | v3<<12，v_j = 子區塊 s 第 4t + j 個 q 的低 4 位）、高 2 位元面 1024（uint4 [2][32]：
//         每個子區塊 16 位元 = 列 g 一個位元組 | 列 g+8，位元組 = v2h | v3h<<2 | v0h<<4 | v1h<<6）、scale 256（[16 列][16 子區塊] int8）、
//         d 32（[16 列] FP16）
#include "kd_impl.cuh"
#include <algorithm>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <thread>
#include <vector>

using namespace kd;

namespace {

struct ent {
    std::string name, dtype;
    int rows, cols;
    uint64_t off, bytes;
};

template <typename F>
void par_for(int n, F f) {
    int nt = (int)std::thread::hardware_concurrency();
    if (nt < 1) nt = 1;
    if (nt > 16) nt = 16;
    std::vector<std::thread> th;
    for (int k = 0; k < nt; k++)
        th.emplace_back([&, k] {
            for (int i = k; i < n; i += nt) f(i);
        });
    for (auto &t : th) t.join();
}

void repack_q4(const uint8_t *src, int N, int K, uint8_t *dw, uint8_t *dd) {
    const int KP = K / 64;
    const size_t rb = (size_t)(K / 32) * 18;
    par_for(N / 16, [&](int T) {
        for (int bp = 0; bp < KP; bp++) {
            for (int lane = 0; lane < 32; lane++) {
                const int g = lane >> 2, t = lane & 3;
                uint8_t *o = dw + (((size_t)T * KP + bp) * 32 + lane) * 16;
                const int rr[4] = {g, g + 8, g, g + 8}, bb[4] = {0, 0, 1, 1};
                for (int i = 0; i < 4; i++) memcpy(o + 4 * i, src + (size_t)(16 * T + rr[i]) * rb + (size_t)(2 * bp + bb[i]) * 18 + 2 + 4 * t, 4);
            }
            for (int g = 0; g < 8; g++) {
                uint8_t *o = dd + (((size_t)T * KP + bp) * 8 + g) * 8;
                const int rr[4] = {g, g + 8, g, g + 8}, bb[4] = {0, 0, 1, 1};
                for (int i = 0; i < 4; i++) memcpy(o + 2 * i, src + (size_t)(16 * T + rr[i]) * rb + (size_t)(2 * bp + bb[i]) * 18, 2);
            }
        }
    });
}

// Q6_K 一個超區塊（210 位元組）→ q[256]（0…63）
void q6_decode(const uint8_t *b, uint8_t q[256]) {
    for (int n = 0; n < 2; n++) {
        const uint8_t *ql = b + 64 * n, *qh = b + 128 + 32 * n;
        for (int l = 0; l < 32; l++) {
            q[128 * n + l] = (ql[l] & 15) | (((qh[l] >> 0) & 3) << 4);
            q[128 * n + l + 32] = (ql[l + 32] & 15) | (((qh[l] >> 2) & 3) << 4);
            q[128 * n + l + 64] = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
            q[128 * n + l + 96] = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
        }
    }
}

// rows[i]：第 i 列的 Q6_K 原始位元組（NULL = 補零）；npad 列（16 的倍數）
void repack_q6(const std::vector<const uint8_t *> &rows, int K, uint8_t *dst) {
    const int KS = K / 256, npad = (int)rows.size();
    par_for(npad / 16, [&](int T) {
        uint8_t q[16][256];
        for (int sb = 0; sb < KS; sb++) {
            uint8_t *o = dst + ((size_t)T * KS + sb) * 3360;
            memset(o, 0, 3360);
            for (int r = 0; r < 16; r++) {
                const uint8_t *src = rows[16 * T + r];
                if (!src) { memset(q[r], 32, 256); continue; } // q − 32 = 0、d = 0
                const uint8_t *b = src + (size_t)sb * 210;
                q6_decode(b, q[r]);
                memcpy(o + 3072 + 16 * r, b + 192, 16);
                memcpy(o + 3328 + 2 * r, b + 208, 2);
            }
            for (int lane = 0; lane < 32; lane++) {
                const int g = lane >> 2, t = lane & 3;
                for (int s = 0; s < 16; s++) {
                    uint16_t ch[2];
                    uint8_t hb[2];
                    for (int h = 0; h < 2; h++) {
                        const uint8_t *v = &q[g + 8 * h][16 * s + 4 * t];
                        ch[h] = (uint16_t)((v[0] & 15) | ((v[2] & 15) << 4) | ((v[1] & 15) << 8) | ((v[3] & 15) << 12));
                        hb[h] = (uint8_t)((v[2] >> 4) | ((v[3] >> 4) << 2) | ((v[0] >> 4) << 4) | ((v[1] >> 4) << 6));
                    }
                    // nibble 面：uint4 i = s / 4、字 s % 4
                    uint8_t *pn = o + ((size_t)(s / 4) * 32 + lane) * 16 + 4 * (s % 4);
                    memcpy(pn, &ch[0], 2);
                    memcpy(pn + 2, &ch[1], 2);
                    // 高位元面：uint4 i = s / 8、位元組 2·(s % 8)
                    uint8_t *ph = o + 2048 + ((size_t)(s / 8) * 32 + lane) * 16 + 2 * (s % 8);
                    ph[0] = hb[0];
                    ph[1] = hb[1];
                }
            }
        }
    });
}

bool dup(kdraft *kd, const void *src, size_t n, const void **out, char *err, size_t errlen) {
    void *p = nullptr;
    cudaError_t e = cudaMalloc(&p, n ? n : 16);
    if (e == cudaSuccess && n) e = cudaMemcpy(p, src, n, cudaMemcpyHostToDevice);
    if (e != cudaSuccess || kd->nalloc >= 256) {
        snprintf(err, errlen, "kdraft：cudaMalloc / cudaMemcpy %zu 位元組失敗：%s", n, cudaGetErrorString(e));
        if (p) cudaFree(p);
        return false;
    }
    kd->allocs[kd->nalloc++] = p;
    kd->wbytes += n;
    *out = p;
    return true;
}
template <typename T>
bool alloc(kdraft *kd, T **out, size_t n, char *err, size_t errlen) {
    void *p = nullptr;
    cudaError_t e = cudaMalloc(&p, n * sizeof(T));
    if (e == cudaSuccess) e = cudaMemset(p, 0, n * sizeof(T));
    if (e != cudaSuccess || kd->nalloc >= 256) {
        snprintf(err, errlen, "kdraft：cudaMalloc %zu 位元組失敗：%s", n * sizeof(T), cudaGetErrorString(e));
        if (p) cudaFree(p);
        return false;
    }
    kd->allocs[kd->nalloc++] = p;
    *out = (T *)p;
    return true;
}

} // namespace

extern "C" void kdraft_free(kdraft *kd) {
    if (!kd) return;
    for (int i = 0; i < kd->nalloc; i++) cudaFree(kd->allocs[i]);
    if (kd->slot0) kdraft_slot_free(kd->slot0);
    delete kd;
}

extern "C" kdraft_slot *kdraft_slot_new(kdraft *kd) {
    kdraft_slot *sl = new kdraft_slot{};
    sl->kd = kd;
    const size_t kv = (size_t)L_ * RING * KVD;
    if (cudaMalloc(&sl->K, kv * 2) || cudaMalloc(&sl->V, kv * 2) || cudaMalloc(&sl->st, sizeof(kdraft_state))) {
        kdraft_slot_free(sl);
        return nullptr;
    }
    cudaMemset(sl->K, 0, kv * 2);
    cudaMemset(sl->V, 0, kv * 2);
    kdraft_state st = {};
    for (int i = 0; i < BS; i++) st.ids[i] = kd->mask;
    cudaMemcpy(sl->st, &st, sizeof st, cudaMemcpyHostToDevice);
    return sl;
}
extern "C" void kdraft_slot_free(kdraft_slot *sl) {
    if (!sl) return;
    if (sl->K) cudaFree(sl->K);
    if (sl->V) cudaFree(sl->V);
    if (sl->st) cudaFree(sl->st);
    delete sl;
}

extern "C" kdraft *kdraft_new(const kdraft_cfg *cfg, char *err, size_t errlen) {
    FILE *f = fopen(cfg->pack, "rb");
    if (!f) { snprintf(err, errlen, "kdraft：開不了 %s", cfg->pack); return nullptr; }
    fseek(f, 0, SEEK_END);
    const long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> raw((size_t)fsize);
    const bool rok = fread(raw.data(), 1, raw.size(), f) == raw.size();
    fclose(f);
    uint32_t ilen = 0;
    if (!rok || fsize < 12 || memcmp(raw.data(), "DF2P", 4)) { snprintf(err, errlen, "kdraft：%s 不是 DF2P 檔", cfg->pack); return nullptr; }
    memcpy(&ilen, raw.data() + 8, 4);
    const uint64_t base = 12 + (uint64_t)ilen;
    std::string idx((const char *)raw.data() + 12, ilen);
    std::vector<ent> ents;
    int Hc = 0, Lc = 0, NHc = 0, NKVc = 0, HDc = 0, IC = 0, WINc = 0, BLK = 0, GSc = 0, RK = 0, TK = 0, ntap = 0, taps[8] = {0};
    float eps = 1e-6f, theta = 10000.0f;
    int mask = -1;
    size_t p0 = 0;
    while (p0 < idx.size()) {
        size_t p1 = idx.find('\n', p0);
        if (p1 == std::string::npos) p1 = idx.size();
        const std::string line = idx.substr(p0, p1 - p0);
        p0 = p1 + 1;
        char k[128], v[256], dt[16];
        int rows, cols;
        unsigned long long off, nb;
        if (sscanf(line.c_str(), "cfg %127s %255s", k, v) == 2) {
            const std::string K = k;
            if (K == "hidden") Hc = atoi(v);
            else if (K == "layers") Lc = atoi(v);
            else if (K == "heads") NHc = atoi(v);
            else if (K == "kv_heads") NKVc = atoi(v);
            else if (K == "head_dim") HDc = atoi(v);
            else if (K == "inter") IC = atoi(v);
            else if (K == "window") WINc = atoi(v);
            else if (K == "rope_theta") theta = (float)atof(v);
            else if (K == "eps") eps = (float)atof(v);
            else if (K == "block") BLK = atoi(v);
            else if (K == "conv_group") GSc = atoi(v);
            else if (K == "mask_token") mask = atoi(v);
            else if (K == "rank") RK = atoi(v);
            else if (K == "top_k") TK = atoi(v);
            else if (K == "taps")
                for (char *p = v; *p && ntap < 8;) { taps[ntap++] = (int)strtol(p, &p, 10); if (*p == ',') p++; }
        } else if (sscanf(line.c_str(), "t %127s %15s %d %d %llu %llu", k, dt, &rows, &cols, &off, &nb) == 6)
            ents.push_back({k, dt, rows, cols, off, nb});
    }
    const int tapl[5] = {5, 15, 25, 35, 45};
    if (Hc != H || Lc != L_ || NHc != NH || NKVc != NKV || HDc != HD || IC != INTER || WINc != WIN || BLK != BS || GSc != GS || RK != RANK ||
        TK != TOPK || ntap != NTAPS || memcmp(taps, tapl, sizeof tapl) || mask < 0) {
        snprintf(err, errlen, "kdraft：打包檔的設定不符（hidden %d、layers %d、heads %d/%d、window %d、block %d、rank %d、top_k %d、taps %d）",
                 Hc, Lc, NHc, NKVc, WINc, BLK, RK, TK, ntap);
        return nullptr;
    }
    if (cfg->lm_type != 14) { snprintf(err, errlen, "kdraft：lm_head 的 ggml type %d 不支援（只支援 Q6_K）", cfg->lm_type); return nullptr; }
    // draft vocab
    FILE *vf = fopen(cfg->vocab, "rb");
    if (!vf) { snprintf(err, errlen, "kdraft：開不了 %s", cfg->vocab); return nullptr; }
    fseek(vf, 0, SEEK_END);
    const int nv = (int)(ftell(vf) / 4);
    fseek(vf, 0, SEEK_SET);
    std::vector<int32_t> vids((size_t)nv);
    const bool vok = fread(vids.data(), 4, (size_t)nv, vf) == (size_t)nv;
    fclose(vf);
    if (!vok || nv <= TOPK) { snprintf(err, errlen, "kdraft：%s 讀取失敗", cfg->vocab); return nullptr; }
    for (int i = 0; i < nv; i++)
        if (vids[i] < 0 || vids[i] >= cfg->lm_rows) { snprintf(err, errlen, "kdraft：draft vocab 第 %d 個 token %d 超出 lm_head", i, vids[i]); return nullptr; }
    if ((nv + TKC - 1) / TKC > 32 * TK1_PL) { snprintf(err, errlen, "kdraft：draft vocab 太大（%d）", nv); return nullptr; }

    kdraft *kd = new kdraft{};
    kd->mask = mask;
    kd->eps = eps;
    kd->theta = theta;
    kd->conf = cfg->conf > 0 ? cfg->conf : 0.8f;
    kd->nv = nv;
    kd->npad = (nv + 15) / 16 * 16;
    kd->tap_rows = cfg->tap_rows < BS ? BS : cfg->tap_rows;
    kd->embed = cfg->embed;
    kd->embed_fmt = cfg->embed_fmt;
    int nfound = 0;
    for (const ent &E : ents) {
        const uint8_t *src = raw.data() + base + E.off;
        if (base + E.off + E.bytes > raw.size()) { snprintf(err, errlen, "kdraft：%s 超出檔尾", E.name.c_str()); kdraft_free(kd); return nullptr; }
        kd_q4 *Q = nullptr;
        const float **V = nullptr;
        int l = -1;
        char sub[128] = "";
        if (sscanf(E.name.c_str(), "layers.%d.%127s", &l, sub) == 2 && l >= 0 && l < L_) {
            kd_layer *Ly = &kd->layer[l];
            const std::string S = sub;
            if (S == "self_attn.q_proj.weight") Q = &Ly->q;
            else if (S == "self_attn.k_proj.weight") Q = &Ly->k;
            else if (S == "self_attn.v_proj.weight") Q = &Ly->v;
            else if (S == "self_attn.o_proj.weight") Q = &Ly->o;
            else if (S == "mlp.gate_proj.weight") Q = &Ly->gate;
            else if (S == "mlp.up_proj.weight") Q = &Ly->up;
            else if (S == "mlp.down_proj.weight") Q = &Ly->down;
            else if (S == "attention_conv.kernel_projection.weight") Q = &Ly->akp;
            else if (S == "mlp_conv.kernel_projection.weight") Q = &Ly->mkp;
            else if (S == "input_layernorm.weight") V = &Ly->in_norm;
            else if (S == "post_attention_layernorm.weight") V = &Ly->post_norm;
            else if (S == "self_attn.q_norm.weight") V = &Ly->q_norm;
            else if (S == "self_attn.k_norm.weight") V = &Ly->k_norm;
            else if (S == "attention_conv.base_kernel") V = &Ly->abase;
            else if (S == "mlp_conv.base_kernel") V = &Ly->mbase;
        } else if (E.name == "fc.weight") Q = &kd->fc;
        else if (E.name == "candidate_selector.hidden_projection.weight") Q = &kd->hp;
        else if (E.name == "hidden_norm.weight") V = &kd->hidden_norm;
        else if (E.name == "norm.weight") V = &kd->norm;
        else if (E.name == "candidate_selector.predecessor_codebook" || E.name == "candidate_selector.successor_codebook") {
            const uint8_t **cb = E.name[19] == 'p' ? &kd->pred_cb : &kd->succ_cb;
            if (E.cols != RANK || (E.dtype != "q4_0" && E.dtype != "bf16")) { snprintf(err, errlen, "kdraft：%s 的格式 %s", E.name.c_str(), E.dtype.c_str()); kdraft_free(kd); return nullptr; }
            kd->cb_q4 = E.dtype == "q4_0";
            if (!dup(kd, src, E.bytes, (const void **)cb, err, errlen)) { kdraft_free(kd); return nullptr; }
            nfound++;
            continue;
        }
        if (Q) {
            if (E.dtype != "q4_0" || E.rows % 16 || E.cols % 64 || E.bytes != (uint64_t)E.rows * (E.cols / 32) * 18) {
                snprintf(err, errlen, "kdraft：%s 不是可用的 Q4_0 矩陣（%s，%d × %d）", E.name.c_str(), E.dtype.c_str(), E.rows, E.cols);
                kdraft_free(kd);
                return nullptr;
            }
            std::vector<uint8_t> w((size_t)E.rows * E.cols / 2), d((size_t)E.rows * (E.cols / 32) * 2);
            repack_q4(src, E.rows, E.cols, w.data(), d.data());
            Q->N = E.rows;
            Q->K = E.cols;
            if (!dup(kd, w.data(), w.size(), (const void **)&Q->w, err, errlen) || !dup(kd, d.data(), d.size(), (const void **)&Q->d, err, errlen)) {
                kdraft_free(kd);
                return nullptr;
            }
            nfound++;
        } else if (V) {
            if (E.dtype != "f32") { snprintf(err, errlen, "kdraft：%s 不是 f32", E.name.c_str()); kdraft_free(kd); return nullptr; }
            if (!dup(kd, src, E.bytes, (const void **)V, err, errlen)) { kdraft_free(kd); return nullptr; }
            nfound++;
        }
    }
    if (nfound != 2 + 2 + 2 + L_ * 15) { snprintf(err, errlen, "kdraft：打包檔缺 tensor（找到 %d 個）", nfound); kdraft_free(kd); return nullptr; }
    // draft head：主模型 lm_head 的 draft vocab 列（Q6_K）→ tile 版面
    {
        const size_t rb = (size_t)H / 256 * 210;
        std::vector<const uint8_t *> rows((size_t)kd->npad, nullptr);
        for (int i = 0; i < nv; i++) rows[i] = (const uint8_t *)cfg->lm_head + (size_t)vids[i] * rb;
        std::vector<uint8_t> hw((size_t)kd->npad * rb);
        repack_q6(rows, H, hw.data());
        if (!dup(kd, hw.data(), hw.size(), (const void **)&kd->head, err, errlen) ||
            !dup(kd, vids.data(), vids.size() * 4, (const void **)&kd->vocab, err, errlen)) {
            kdraft_free(kd);
            return nullptr;
        }
    }
    // 工作 buffer
    kd_bufs &B = kd->b;
    const size_t R = BS;
    const int nch = (WIN + BS + ACH - 1) / ACH;
    if (!alloc(kd, &B.tap, (size_t)kd->tap_rows * TAPW, err, errlen) || !alloc(kd, &B.x, R * H, err, errlen) ||
        !alloc(kd, &B.xn, R * H, err, errlen) || !alloc(kd, &B.c, R * H, err, errlen) || !alloc(kd, &B.dyn, R * 4 * G, err, errlen) ||
        !alloc(kd, &B.of, R * H, err, errlen) || !alloc(kd, &B.m, R * H, err, errlen) || !alloc(kd, &B.ch, R * H, err, errlen) ||
        !alloc(kd, &B.xh, R * H, err, errlen) || !alloc(kd, &B.q, R * QD, err, errlen) || !alloc(kd, &B.k, R * KVD, err, errlen) ||
        !alloc(kd, &B.v, R * KVD, err, errlen) || !alloc(kd, &B.qr, R * QD, err, errlen) || !alloc(kd, &B.kb, R * KVD, err, errlen) ||
        !alloc(kd, &B.vb, R * KVD, err, errlen) || !alloc(kd, &B.o, R * QD, err, errlen) || !alloc(kd, &B.gu, R * INTER, err, errlen) ||
        !alloc(kd, &B.logits, (size_t)ND * kd->npad, err, errlen) || !alloc(kd, &B.hp, (size_t)ND * RANK, err, errlen) ||
        !alloc(kd, &B.cv, (size_t)ND * TKC * TOPK, err, errlen) || !alloc(kd, &B.ci, (size_t)ND * TKC * TOPK, err, errlen) ||
        !alloc(kd, &B.tv, (size_t)ND * TOPK, err, errlen) || !alloc(kd, &B.ti, (size_t)ND * TOPK, err, errlen) ||
        !alloc(kd, &B.part, (size_t)NKV * nch * 32 * APS, err, errlen)) {
        kdraft_free(kd);
        return nullptr;
    }
    kd->slot0 = kdraft_slot_new(kd);
    if (!kd->slot0) { snprintf(err, errlen, "kdraft：配置環狀 KV 失敗"); kdraft_free(kd); return nullptr; }
    kd->cur = kd->slot0;
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) { snprintf(err, errlen, "kdraft：%s", cudaGetErrorString(e)); kdraft_free(kd); return nullptr; }
    return kd;
}
