#!/usr/bin/env python3
# qwenark: GGUF 模式（src/core/model_gguf.c）的權重層級交叉檢查：sm_model 視圖（引擎實際會吃的位元組）對 Strata 官方 Ultra。
#
# 輸入是 build/strataload 的傾印（不在這裡重寫對照，而是檢查 C 端真的做出來的視圖與擺放計畫）：
#   build/strataload --no-check --views V --plan P --mem M models/ou-gguf
#   --views：每個欄位（名稱用 Ultra 的 tensor 名稱）在裝置映像 / 記憶體區域的位置、格式、形狀；X 行是 expert 目錄
#   --plan ：裝置映像每一段來自哪個檔案的哪裡（COPY / C2D；CMP 不載入）
#   --mem  ：記憶體區域的原始位元組（窄化後的 router、排回的 conv1d / ssm_a / dt_bias、ple_conv1d）
# 視圖的值：照計畫從 GGUF 檔組出位元組再解碼（Q8_0：d·q；BF16；F32）。Ultra 的值還原成原始基底：S_K 矩陣 = FWHT-128(解碼的列)，
# expert 的 down 再除以 S_xd（slab 開頭的 fp16[512]）；MTP 的矩陣是 BF16（沒有旋轉），MTP 的 expert 沒有 S_xd。
#
# 判準：
#   1. 未修改的矩陣（Ultra 是 S8_K / BF16）：每列 cos ≥ 0.999（範數 < 中位數 × 1e-2 的列另報），抽樣的列在整個矩陣裡最佳匹配就是
#      同一列（100%）；expert 另外檢查「同一列在 256 個 expert 裡最像的是同一個 expert」（100%）。Ultra 的低位元格式（S6_K 以下）
#      本身的量化誤差使 cos 低於 0.999，改看身分與「rel 不超過同格式中位數的 1.5 倍」，並列出依格式碼的分布。
#   2. OpenUncensored 修改的 78 個寫入者（edit.safetensors：W' = W − s·B·Bᵀ·W，作用在輸出維度 = 列）：整個 tensor 的 cos ≥ 0.98，
#      對「Ultra 套同一個 edit」每列 cos ≥ 0.999，‖BᵀG‖ / ‖BᵀU‖ ≈ |1 − s| = 0.5；未修改的寫入者用最近一個修改層的 B，比例 ≈ 1。
#   3. 負對照：不排回 V head（qkv 的 v 列、z、ssm_out 的欄、conv1d 的 v 通道、ssm_a、dt_bias）、不對調 beta / alpha。
#   4. 逐位元：norm（converter 的 +1 規則，見 onep）、conv1d、dt_bias、ple_conv1d、BF16 的 router / shared_expert_gate / a / b / HC；
#      ssm_a 對 −exp(A_log) 量 ulp 差（numpy 與 torch 的 exp 可差 1 ulp）。
#   5. --hfref DIR（hf_ref_fetch.py 抓的 OpenUncensored HF 權重：MTP 全部 + 主模型的小 tensor）：向量照 converter 規則逐位元、
#      矩陣每列 cos ≥ 0.999 / BF16 逐位元。MTP 以 HF 為準（OU 改過 MTP，Ultra 的 MTP 是 Qwen 原版）；Ultra 的 q_norm / k_norm 等
#      部分向量不是 HF 原值（Strata 改過），有 HF 參考時以 HF 為準，Ultra 那邊只報。
#   6. --bf16 DIR：OpenUncensored 的 BF16 原檔片段（L10 out_proj / shared down / experts.down、L11 o_proj）直接對 GGUF 視圖比。
# 用法（Spark）：tests/gguf/gguf_vs_ultra.py --views V --plan P --mem M --ultra U.strata [--ultra-mtp M.strata] --edit edit.safetensors
#               [--hfref DIR] [--bf16 DIR] [--jobs 16] [--out 報表]
import os
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse, bisect, json, struct, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np

HID, EXP, INTER, VH = 2048, 256, 512, 32
P = 'model.language_model.layers.'

# ---------------------------------------------------------------- Strata（Ultra）讀取與解碼
SB = 256
SB_BYTES = {2: 70, 3: 102, 4: 134, 5: 166, 6: 198, 7: 70, 8: 262}
HALF = {2: 1.5, 3: 3.5, 4: 7.5, 5: 15.5, 6: 31.5, 8: 0.0}
CODE = {'S2_K': 2, 'S3_K': 3, 'S4_K': 4, 'S5_K': 5, 'S6_K': 6, 'S2_E8P': 7, 'S8_K': 8, 'F32': 32, 'F16': 33, 'BF16': 34, 'U8': 35}
DIR_DT = np.dtype([('eid', '<u2'), ('gu', 'u1'), ('dn', 'u1'), ('cl', '<u2'), ('fl', '<u2'), ('off', '<u8'), ('bytes', '<u4'), ('dnoff', '<u4'),
                   ('aux0', '<u4'), ('aux1', '<u4')])


class Strata:
    def __init__(self, path):
        import zstandard
        self.path = path
        self.mm = np.memmap(path, np.uint8, 'r')
        hdr = bytes(self.mm[:16384])
        assert hdr[:8] == b'STRATA\0\x01', path
        self.sec = [struct.unpack_from('<QQ', hdr, 0x20 + 64 * i) for i in range(6)]
        o, n = self.sec[0]
        self.man = json.loads(zstandard.ZstdDecompressor().decompressobj().decompress(bytes(self.mm[o:o + n])))
        o, n = self.sec[3]
        self.dir = np.frombuffer(bytes(self.mm[o:o + n]), DIR_DT)
        self.trunk = {t['name']: t for t in self.man['trunk_tensors']}
        self.e8p = None
        if 'sq.e8p_tables' in self.trunk: self.e8p = self.raw('sq.e8p_tables').reshape(256, 8).astype(np.float32)

    def raw(self, name):
        t = self.trunk[name]
        o = self.sec[1][0] + t['offset']
        return np.asarray(self.mm[o:o + t['bytes']])

    def fmt(self, name): return CODE[self.trunk[name]['format']]
    def shape(self, name): return self.trunk[name]['shape']


def decode_sk(code, raw, e8p=None):
    """S_K 位元組 → float32 [n, 256]（與 kq_cpu.c 的 dq_strata 相同的浮點運算）。"""
    b = np.asarray(raw, np.uint8).reshape(-1, SB_BYTES[code])
    n = b.shape[0]
    D = np.ascontiguousarray(b[:, :2]).view(np.float16).astype(np.float32)
    eff = D * (b[:, 2:6].astype(np.float32) / np.float32(255.0))  # [n, 4]
    pl = b[:, 6:]
    if code == 8: q = pl.view(np.int8).astype(np.float32)
    elif code == 7:
        idx = pl[:, 0::2].astype(np.int64)  # [n, 32]
        sg = pl[:, 1::2]
        mag = e8p[idx]  # [n, 32, 8]
        neg = (sg[:, :, None] >> np.arange(8, dtype=np.uint8)) & 1
        q = np.where(neg == 1, -mag, mag).reshape(n, SB)
        return (q.reshape(n, 4, 64) * eff[:, :, None]).reshape(n, SB)
    else:
        if code in (2, 3):
            lo = ((pl[:, :64, None] >> (2 * np.arange(4, dtype=np.uint8))) & 3).reshape(n, SB).astype(np.int32)
            if code == 3: lo |= (((pl[:, 64:96, None] >> np.arange(8, dtype=np.uint8)) & 1).reshape(n, SB).astype(np.int32) << 2)
        else:
            lo = np.empty((n, SB), np.int32)
            lo[:, 0::2] = pl[:, :128] & 15
            lo[:, 1::2] = pl[:, :128] >> 4
            if code == 5: lo |= (((pl[:, 128:160, None] >> np.arange(8, dtype=np.uint8)) & 1).reshape(n, SB).astype(np.int32) << 4)
            if code == 6: lo |= (((pl[:, 128:192, None] >> (2 * np.arange(4, dtype=np.uint8))) & 3).reshape(n, SB).astype(np.int32) << 4)
        q = lo.astype(np.float32) - np.float32(HALF[code])
    return (q.reshape(n, 4, 64) * eff[:, :, None]).reshape(n, SB)


def hadamard128():
    h = np.array([[1.0]])
    while h.shape[0] < 128: h = np.block([[h, h], [h, -h]])
    return (h / np.sqrt(128.0)).astype(np.float32)


H128 = hadamard128()  # Sylvester 順序，與 fwht128 的 butterfly 同一個矩陣


def fwht(x):
    sh = x.shape
    return (x.reshape(-1, 128) @ H128).reshape(sh)


# ---------------------------------------------------------------- GGUF
BLK = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34)}
GSZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def gguf_tensors(path):
    """{名稱: (絕對 offset, ne, ggml type, bytes)}（獨立於 C 的讀取器）。"""
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'
        ver, nt, nkv = struct.unpack('<IQQ', f.read(20))
        align = 32
        for _ in range(nkv):
            key = f.read(struct.unpack('<Q', f.read(8))[0]).decode()
            t, = struct.unpack('<I', f.read(4))
            if t == 8: f.seek(struct.unpack('<Q', f.read(8))[0], 1)
            elif t == 9:
                at, n = struct.unpack('<IQ', f.read(12))
                if at == 8:
                    for _ in range(n): f.seek(struct.unpack('<Q', f.read(8))[0], 1)
                else: f.seek(n * GSZ[at], 1)
            else:
                v = f.read(GSZ[t])
                if key == 'general.alignment': align = struct.unpack('<I', v)[0]
        ts = {}
        for _ in range(nt):
            name = f.read(struct.unpack('<Q', f.read(8))[0]).decode()
            nd, = struct.unpack('<I', f.read(4))
            ne = struct.unpack('<%dQ' % nd, f.read(8 * nd))
            typ, off = struct.unpack('<IQ', f.read(12))
            ts[name] = [off, ne, typ]
        data0 = (f.tell() + align - 1) // align * align
    for v in ts.values():
        qb, bb = BLK[v[2]]
        rows = int(np.prod(v[1][1:])) if len(v[1]) > 1 else 1
        v[0] += data0
        v.append(rows * (v[1][0] // qb) * bb)
    return ts


def dec_q8(raw, K):
    b = np.asarray(raw, np.uint8).reshape(-1, K // 32, 34)
    d = np.ascontiguousarray(b[:, :, :2]).view(np.float16).astype(np.float32)
    return (d * b[:, :, 2:].view(np.int8).astype(np.float32)).reshape(-1, K)


def dec_bf16(raw):
    return (np.asarray(raw).view('<u2').astype(np.uint32) << 16).view(np.float32)


def dec_fmt(fmt, raw, K):
    if fmt == 'Q8_0': return dec_q8(raw, K)
    if fmt == 'BF16': return dec_bf16(raw).reshape(-1, K)
    return np.asarray(raw).view('<f4').reshape(-1, K)


# ---------------------------------------------------------------- 全域（fork 給 worker）
G = {}


def load_plan(path):
    cp, c2 = [], []
    for line in open(path):
        f = line.split()
        if f[0] == 'P': cp.append((int(f[4]), int(f[3]), int(f[2]), int(f[1])))  # dev, n, off, file
        elif f[0] == 'Q': c2.append(tuple(int(x) for x in f[1:]))  # file off width height spitch dev dpitch
        elif f[0] == 'D': G['dev_bytes'] = int(f[1])
    cp.sort()
    G['cp'] = cp
    G['cp_dev'] = [c[0] for c in cp]
    G['c2'] = c2


def dev_read(a, n):
    """照計畫組出裝置映像 [a, a + n)。"""
    out = np.zeros(n, np.uint8)
    have = np.zeros(n, bool)
    cp, cd = G['cp'], G['cp_dev']
    i = max(bisect.bisect_right(cd, a) - 1, 0)
    while i < len(cp) and cp[i][0] < a + n:
        dev, m, off, fi = cp[i]
        lo, hi = max(dev, a), min(dev + m, a + n)
        if lo < hi:
            out[lo - a:hi - a] = G['mm'][fi][off + lo - dev:off + hi - dev]
            have[lo - a:hi - a] = True
        i += 1
    for fi, off, w, h, sp, dev, dp in G['c2']:
        if dev >= a + n or dev + (h - 1) * dp + w <= a: continue
        assert dev >= a and dev + (h - 1) * dp + w <= a + n, 'C2D 段只支援整段落在讀取範圍內'
        src = np.lib.stride_tricks.as_strided(G['mm'][fi][off:], shape=(h, w), strides=(sp, 1))
        dst = np.lib.stride_tricks.as_strided(out[dev - a:], shape=(h, w), strides=(dp, 1))
        dst[:] = src
        hv = np.lib.stride_tricks.as_strided(have[dev - a:], shape=(h, w), strides=(dp, 1))
        hv[:] = True
    assert have.all(), f'裝置映像 [{a}, {a + n}) 有位元組沒有來源'
    return out


def view_rows(v, r0=0, nr=None):
    """視圖 v 的第 r0 … r0 + nr 列（float32 [nr, in]）。"""
    nr = v['out'] if nr is None else nr
    a = v['off'] + r0 * v['rb']
    raw = dev_read(a, nr * v['rb']) if v['reg'] == 0 else G['mem'][a:a + nr * v['rb']]
    return dec_fmt(v['fmt'], raw, v['in'])


def view_bytes(v):
    n = v['out'] * v['rb']
    return dev_read(v['off'], n) if v['reg'] == 0 else np.asarray(G['mem'][v['off']:v['off'] + n])


def ultra_of(name):
    return G['um'] if name.startswith('mtp.') else G['u']


def ultra_mat(name, r0=0, nr=None):
    """Ultra 矩陣的原始基底（S_K：FWHT；BF16 原值）。index_qk_proj 的 #q / #k 是列 0–511 / 512–639。"""
    base, sub = (name.split('#') + [None])[:2]
    U = ultra_of(name)
    code, shape = U.fmt(base), U.shape(base)
    raw = U.raw(base)
    K = shape[-1]
    if sub == 'q': r0, nr = 0, 512
    elif sub == 'k': r0, nr = 512, 128
    nr = shape[0] - r0 if nr is None else nr
    if code == 34: return dec_bf16(raw).reshape(shape[0], K)[r0:r0 + nr]
    rb = K // SB * SB_BYTES[code]
    w = decode_sk(code, raw[r0 * rb:(r0 + nr) * rb], U.e8p).reshape(nr, K)
    return fwht(w)


def ultra_vec(name):
    U = ultra_of(name)
    raw = U.raw(name)
    code = U.fmt(name)
    return dec_bf16(raw) if code == 34 else np.asarray(raw).view('<f4')


def hf(name):
    """--hfref 的 tensor（float32，形狀照 safetensors），沒有就 None。"""
    d = G.get('hfref')
    if not d or not os.path.exists(os.path.join(d, name + '.raw')): return None
    meta = json.load(open(os.path.join(d, name + '.json')))
    raw = np.fromfile(os.path.join(d, name + '.raw'), np.uint8)
    x = dec_bf16(raw) if meta['dtype'] == 'BF16' else raw.view('<f4') if meta['dtype'] == 'F32' else None
    assert x is not None, meta
    return x.reshape(meta['shape'])


def onep(name):
    """converter 加 1 的規則（llama.cpp 59b7165）：conversion/qwen.py:478 名稱以 norm.weight 結尾的加 1（linear_attn.norm 除外），
    比對的是改名後的名稱：MTP 的 pre_fc_norm_embedding / hidden 先改名成 enorm / hnorm（qwen.py filter_tensors）所以也加 1；
    conversion/qwen4exp.py:208 另外對 ple.norm_key / norm_query / norm_conv 與 indexer 的 q / k_layernorm 加 1。"""
    if name.endswith(('.ple.norm_key.weight', '.ple.norm_query.weight', '.ple.norm_conv.weight', 'mtp.pre_fc_norm_embedding.weight',
                      'mtp.pre_fc_norm_hidden.weight')): return True
    return name.endswith('norm.weight') and not name.endswith('linear_attn.norm.weight')


def rowcos(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        c = (a * b).sum(1) / (na * nb)
    c[(na == 0) & (nb == 0)] = 1.0
    return c


def relerr(g, u): return float(np.linalg.norm((g - u).astype(np.float64)) / max(np.linalg.norm(u.astype(np.float64)), 1e-30))


def bestmatch(U, Gfull, idx):
    """抽樣列 idx：Ultra 的列在 G 的所有列裡 cos 最大的是不是同一列。回傳通過比例。"""
    q = U[idx].astype(np.float32)
    q /= np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-30)
    best = np.full(len(idx), -2.0); arg = np.full(len(idx), -1)
    for c0 in range(0, Gfull.shape[0], 16384):
        g = Gfull[c0:c0 + 16384].astype(np.float32)
        g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-30)
        s = q @ g.T
        m = s.argmax(1)
        v = s[np.arange(len(idx)), m]
        upd = v > best
        best[upd] = v[upd]; arg[upd] = m[upd] + c0
    return float((arg == idx).mean())


# ---------------------------------------------------------------- edit（OpenUncensored）
def read_edit(path):
    with open(path, 'rb') as f:
        n, = struct.unpack('<Q', f.read(8))
        h = json.loads(f.read(n))
        raw = f.read()
    out = {}
    for k, v in h.items():
        if not k.endswith('.B'): continue
        a, b = v['data_offsets']
        B = np.frombuffer(raw[a:b], '<f4').reshape(v['shape']).astype(np.float64)
        sa, sb = h[k[:-2] + '.s']['data_offsets']
        out[k[:-2]] = (B, float(np.frombuffer(raw[sa:sb], '<f4')[0]))
    return out


WRITERS = ('linear_attn.out_proj.weight', 'self_attn.o_proj.weight', 'mlp.shared_expert.down_proj.weight', 'mlp.experts.down_proj')


def nearest_B(layer, kind):
    """未修改層的寫入者：同類型、層號最近的修改層的 B（只用來量 ‖BᵀG‖/‖BᵀU‖ ≈ 1）。"""
    best = None
    for k in G['edit']:
        if not k.endswith(kind) or not k.startswith(P): continue
        l = int(k[len(P):].split('.')[0])
        if best is None or abs(l - layer) < abs(best[0] - layer): best = (l, k)
    return G['edit'][best[1]][0] if best else None


def bratio(B, g, u):
    return float(np.linalg.norm(B.T @ g.astype(np.float64)) / np.linalg.norm(B.T @ u.astype(np.float64)))


def edited(u, B, s):
    u = u.astype(np.float64)
    return (u - s * (B @ (B.T @ u))).astype(np.float32)


def layer_of(name):
    return int(name[len(P):].split('.')[0]) if name.startswith(P) else (40 if name.startswith('mtp.') else -1)


# ---------------------------------------------------------------- 工作
def job_vec(v):
    name = v['name']
    g = view_bytes(v).view('<f4')
    r = {'name': name, 'kind': 'vec'}
    if name.endswith('.A_neg'):
        a = ultra_vec(name[:-len('A_neg')] + 'A_log').astype(np.float32)
        u = -np.exp(a)
        h = hf(name[:-len('A_neg')] + 'A_log')
        if h is not None:
            r['ultra_eq_hf'] = bool((a.view('<u4') == h.astype(np.float32).ravel().view('<u4')).all())
        gi, ui = g.view('<i4').astype(np.int64), u.view('<i4').astype(np.int64)
        r.update(bitwise=bool((g.view('<u4') == u.view('<u4')).all()), max_ulp=int(np.abs(gi - ui).max()), rel=relerr(g, u))
        raw = G['gg'][name_to_gguf(name, 'ssm_a')]
        graw = np.asarray(G['mm'][0][raw[0]:raw[0] + 128]).view('<f4')
        r['neg_raw_rel'] = relerr(graw, u)  # 負對照：不排回 grouped
        return r
    u = ultra_vec(name)
    if onep(name): u = (np.float32(1.0) + u.astype(np.float32)).astype(np.float32)
    u = u.astype(np.float32).ravel()
    r.update(bitwise=bool(g.shape == u.shape and (g.view('<u4') == u.view('<u4')).all()), rel=relerr(g, u) if g.shape == u.shape else float('nan'))
    h = hf(name)
    if h is not None:  # GGUF 的直接來源：OpenUncensored 的 HF 權重，照 converter 的規則轉
        h = h.astype(np.float32).ravel()
        if onep(name): h = np.float32(1.0) + h
        r['hf_bitwise'] = bool((g.view('<u4') == h.view('<u4')).all())
        hu = hf(name)
        r['ultra_eq_hf'] = bool((ultra_vec(name).astype(np.float32).ravel().view('<u4') == hu.astype(np.float32).ravel().view('<u4')).all())
    if name.endswith(('linear_attn.conv1d.weight', 'linear_attn.dt_bias')):  # 負對照：GGUF 原樣（tiled）
        key = 'ssm_conv1d.weight' if 'conv1d' in name else 'ssm_dt.bias'
        t = G['gg'][name_to_gguf(name, key)]
        graw = np.asarray(G['mm'][0][t[0]:t[0] + t[3]]).view('<f4')
        r['neg_raw_bitwise'] = bool((graw.view('<u4') == u.view('<u4')).all())
        r['neg_raw_rel'] = relerr(graw, u)
    return r


def name_to_gguf(name, key):
    return 'blk.%d.%s' % (layer_of(name), key)


def job_mat(v):
    name = v['name']
    r = {'name': name, 'kind': 'mat', 'fmt': v['fmt'], 'rows': v['out'], 'cols': v['in']}
    base = name.split('#')[0]
    U = ultra_of(name)
    r['ucode'] = U.trunk[base]['format']
    big = v['out'] > 20000
    cs, rels, uns = [], [], []
    nu = nbad = 0
    # 分塊（embed / lm_head 248320 列）
    step = 16384 if big else v['out']
    for r0 in range(0, v['out'], step):
        nr = min(step, v['out'] - r0)
        g = view_rows(v, r0, nr)
        u = ultra_mat(name, r0, nr)
        c = rowcos(g, u)
        cs.append(c)
        uns.append(np.linalg.norm(u.astype(np.float64), axis=1))
        g64, u64 = g.astype(np.float64), u.astype(np.float64)
        rels.append((float(((g64 - u64) ** 2).sum()), float((u64 ** 2).sum()), float((g64 * u64).sum()), float((g64 ** 2).sum())))
    c = np.concatenate(cs)
    un = np.concatenate(uns)
    r['cos_min'], r['cos_mean'] = float(c.min()), float(c.mean())
    # 範數 < 中位數 × 1e-2 的列（embed 裡沒用到的 token：實測 embed 的列範數 / 中位數，最小 1.5e-4、萬分位 6.8e-4、千分位 0.134，
    # 中間是斷層）：兩邊的量化誤差相對於這種列就很大，cos 沒有意義，另外報
    tiny = un < 1e-2 * np.median(un)
    r['n_tiny'] = int(tiny.sum())
    r['cos_min_nz'] = float(c[~tiny].min())
    r['cos_min_tiny'] = float(c[tiny].min()) if tiny.any() else None
    r['rel'] = float(np.sqrt(sum(x[0] for x in rels) / sum(x[1] for x in rels)))
    r['cos_tensor'] = float(sum(x[2] for x in rels) / np.sqrt(sum(x[1] for x in rels) * sum(x[3] for x in rels)))
    r['n_below_0999'] = int((c < 0.999).sum())
    rng = np.random.default_rng(abs(hash(name)) % (1 << 32))
    idx = np.unique(np.concatenate([[0, v['out'] - 1], rng.integers(0, v['out'], 254)])) if v['out'] > 256 else np.arange(v['out'])
    if big:
        Uq = ultra_mat(name)  # 抽樣列（只解 idx 那些列太麻煩：整個解，再取列）
        Gf = view_rows(v)
        r['best'] = bestmatch(Uq, Gf, idx)
        del Uq, Gf
    else:
        Gf = view_rows(v)
        Uf = ultra_mat(name)
        r['best'] = bestmatch(Uf, Gf, idx)
        if U.fmt(base) == 34 and v['fmt'] == 'BF16' and '#' not in name:
            r['bitwise'] = bool((view_bytes(v).view('<u2') == np.asarray(U.raw(base)).view('<u2')).all())
        # 修改 / 未修改的寫入者
        if name in G['edit']:
            B, s = G['edit'][name]
            ue = edited(Uf, B, s)
            ce = rowcos(Gf, ue)
            r.update(modified=True, cos_edit_min=float(ce.min()), cos_edit_mean=float(ce.mean()), rel_edit=relerr(Gf, ue), bratio=bratio(B, Gf, Uf))
        elif name.endswith(WRITERS[:3]) and Gf.shape[0] == HID:
            B = nearest_B(layer_of(name), name.split('.', 4)[-1])
            if B is not None: r['bratio_unmod'] = bratio(B, Gf, Uf)
        h = None if '#' in name else hf(name)
        if '#' in name and hf(name.split('#')[0]) is not None:  # HF 是合併的 index_qk_proj [640]：#q = 列 0–511、#k = 列 512–639
            h = hf(name.split('#')[0])
            h = h[:512] if name.endswith('#q') else h[512:640]
        if h is not None:
            h = h.reshape(Gf.shape)
            ch = rowcos(Gf, h)
            r.update(hf_cos_min=float(ch.min()), hf_rel=relerr(Gf, h), ultra_hf_rel=relerr(Uf, h))
            if v['fmt'] == 'BF16': r['hf_bitwise'] = bool((Gf.view('<u4') == h.astype(np.float32).view('<u4')).all())
        # 負對照
        neg = negative(name, Uf, Gf)
        if neg: r['neg'] = neg
    return r


def negative(name, Uf, Gf):
    """不排回 / 不對調時的對照（GGUF 原樣的位元組）。"""
    l = layer_of(name)
    mm = G['mm'][0]
    if name.endswith('linear_attn.in_proj_qkv.weight'):
        t = G['gg']['blk.%d.attn_qkv_gate.weight' % l]
        raw = dec_q8(mm[t[0]:t[0] + 8192 * 2176], 2048)
        return {'v_rows_cos_raw': float(rowcos(raw[4096:], Uf[4096:]).mean()), 'v_rows_cos_mapped': float(rowcos(Gf[4096:], Uf[4096:]).mean())}
    if name.endswith('linear_attn.in_proj_z.weight'):
        t = G['gg']['blk.%d.attn_qkv_gate.weight' % l]
        raw = dec_q8(mm[t[0] + 8192 * 2176:t[0] + 12288 * 2176], 2048)
        return {'z_cos_raw': float(rowcos(raw, Uf).mean())}
    if name.endswith(('linear_attn.in_proj_a.weight', 'linear_attn.in_proj_b.weight')):
        t = G['gg']['blk.%d.ssm_beta_alpha.weight' % l]
        ba = dec_bf16(mm[t[0]:t[0] + t[3]]).reshape(64, 2048)
        is_a = name.endswith('in_proj_a.weight')
        own, other = (ba[32:], ba[:32]) if is_a else (ba[:32], ba[32:])  # 對調後屬於自己的半邊（tiled）、另一半
        tvi = np.array([(j & 1) * 16 + (j >> 1) for j in range(32)])
        return {'swap_no_reorder_cos': float(rowcos(own, Uf).mean()), 'no_swap_reorder_cos': float(rowcos(other[tvi], Uf).mean()),
                'no_swap_no_reorder_cos': float(rowcos(other, Uf).mean()), 'mapped_bitwise': bool((Gf.view('<u4') == Uf.view('<u4')).all())}
    if name.endswith('linear_attn.out_proj.weight'):
        t = G['gg']['blk.%d.ssm_out.weight' % l]
        raw = dec_q8(mm[t[0]:t[0] + t[3]], 4096)
        return {'cols_cos_raw': float(rowcos(raw, Uf).mean())}
    return None


def job_experts(layer):
    """一層 256 個 expert：每列 cos（gate|up 1024 列、down 2048 列），expert 身分（同一列在 256 個 expert 裡最像誰），修改 / B 比例。"""
    X = G['X'][layer]
    mtp = layer == 40
    U = G['um'] if mtp else G['u']
    s4 = U.sec[4][0]
    dirl = U.dir[(0 if mtp else layer) * EXP:(0 if mtp else layer) * EXP + EXP]
    ekey = 'mtp.layers.0.mlp.experts.down_proj' if mtp else P + '%d.mlp.experts.down_proj' % layer
    ed = G['edit'].get(ekey)
    Bn = None if ed else (None if mtp else nearest_B(layer, 'mlp.experts.down_proj'))
    out = {'layer': layer, 'gu': [], 'dn': [], 'codes': {}, 'bratio': [], 'cos_edit_dn_min': 1.0, 'rel_dn': [], 'rel_gu': []}
    rows_probe = [0, 100, 511, 700, 1023]
    probe_u = {r: [] for r in rows_probe}; probe_g = {r: [] for r in rows_probe}
    dprobe = [0, 1000, 2047]
    dprobe_u = {r: [] for r in dprobe}; dprobe_g = {r: [] for r in dprobe}
    for e in range(EXP):
        d = dirl[e]
        assert int(d['eid']) == e
        so, nb, dno, gfmt, dfmt = X[e]
        gb = dev_read(so, nb)
        Ggu = dec_q8(gb[:dno], HID)  # [1024, 2048]
        Gdn = dec_q8(gb[dno:dno + HID * 544], INTER)  # [2048, 512]
        base = s4 + int(d['off'])
        gc, dc = int(d['gu']), int(d['dn'])
        out['codes'][(gc, dc)] = out['codes'].get((gc, dc), 0) + 1
        dn_off = int(d['dnoff'])
        pre = dn_off - 1024 * HID // SB * SB_BYTES[gc]
        sxd = np.asarray(U.mm[base:base + 1024]).view('<f2').astype(np.float32) if pre == 1024 else None
        Ugu = fwht(decode_sk(gc, U.mm[base + pre:base + pre + 1024 * HID // SB * SB_BYTES[gc]], U.e8p).reshape(1024, HID))
        Udn = fwht(decode_sk(dc, U.mm[base + dn_off:base + dn_off + HID * INTER // SB * SB_BYTES[dc]], U.e8p).reshape(HID, INTER))
        if sxd is not None: Udn = Udn / sxd[None, :]
        cg, cd = rowcos(Ggu, Ugu), rowcos(Gdn, Udn)
        out['gu'].append((gc, float(cg.min()), float(cg.mean())))
        out['dn'].append((dc, float(cd.min()), float(cd.mean())))
        out['rel_gu'].append((gc, relerr(Ggu, Ugu)))
        out['rel_dn'].append((dc, relerr(Gdn, Udn)))
        if ed:
            B, s = ed
            ce = rowcos(Gdn, edited(Udn, B, s))
            out['cos_edit_dn_min'] = min(out['cos_edit_dn_min'], float(ce.min()))
            out.setdefault('edit_dn', []).append((dc, float(ce.min())))
            out['bratio'].append(bratio(B, Gdn, Udn))
        elif Bn is not None: out['bratio'].append(bratio(Bn, Gdn, Udn))
        for r in rows_probe: probe_u[r].append(Ugu[r]); probe_g[r].append(Ggu[r])
        for r in dprobe: dprobe_u[r].append(Udn[r]); dprobe_g[r].append(Gdn[r])
    ok = tot = 0
    for pu, pg in ((probe_u, probe_g), (dprobe_u, dprobe_g)):
        for r in pu:
            u = np.array(pu[r]); g = np.array(pg[r])
            u /= np.linalg.norm(u, axis=1, keepdims=True); g /= np.linalg.norm(g, axis=1, keepdims=True)
            ok += int((np.argmax(u @ g.T, axis=1) == np.arange(EXP)).sum()); tot += EXP
    out['identity'] = ok / tot
    out['modified'] = bool(ed)
    if mtp and hf('mtp.layers.0.mlp.experts.down_proj') is not None:
        hgu, hdn = hf('mtp.layers.0.mlp.experts.gate_up_proj'), hf('mtp.layers.0.mlp.experts.down_proj')  # [256, 1024, 2048]、[256, 2048, 512]
        mn, rels = 1.0, []
        for e in range(EXP):
            so, nb, dno = X[e][:3]
            gb = dev_read(so, nb)
            Ggu, Gdn = dec_q8(gb[:dno], HID), dec_q8(gb[dno:dno + HID * 544], INTER)
            mn = min(mn, float(rowcos(Ggu, hgu[e]).min()), float(rowcos(Gdn, hdn[e]).min()))
            rels.append(max(relerr(Ggu, hgu[e]), relerr(Gdn, hdn[e])))
        out['hf_cos_min'], out['hf_rel_max'] = mn, max(rels)
    return out


def job_bf16ref(name):
    """OpenUncensored 的 BF16 原檔片段 vs GGUF 視圖。"""
    d = G['bf16']
    meta = json.load(open(os.path.join(d, name + '.json')))
    ref = dec_bf16(np.fromfile(os.path.join(d, name + '.bf16'), dtype='<u2').view(np.uint8)).reshape(meta['shape'])
    if name.endswith('mlp.experts.down_proj'):
        l = layer_of(name)
        cs = []
        for e in range(EXP):
            so, nb, dno = G['X'][l][e][:3]
            g = dec_q8(dev_read(so + dno, HID * 544), INTER)
            cs.append(rowcos(g, ref[e]))
        c = np.concatenate(cs)
    else:
        c = rowcos(view_rows(G['V'][name]), ref)
    return {'name': name, 'cos_min': float(c.min()), 'cos_mean': float(c.mean())}


def run(fn, items, jobs):
    with ProcessPoolExecutor(jobs) as ex:
        return list(ex.map(fn, items, chunksize=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--views', required=True)
    ap.add_argument('--plan', required=True)
    ap.add_argument('--mem', required=True)
    ap.add_argument('--ultra', required=True)
    ap.add_argument('--ultra-mtp')
    ap.add_argument('--edit', required=True)
    ap.add_argument('--bf16')
    ap.add_argument('--hfref', help='hf_ref_fetch.py 抓的 OpenUncensored 參考（MTP 全部與主模型的小 tensor）')
    ap.add_argument('--jobs', type=int, default=16)
    ap.add_argument('--out')
    ap.add_argument('--only', help='只跑名稱含這個字的（除錯用）')
    a = ap.parse_args()
    t0 = time.time()
    files, V, X = {}, {}, {}
    for line in open(a.views):
        f = line.split()
        if f[0] == 'F': files[int(f[1])] = f[2]
        elif f[0] == 'V':
            if f[2] == '-': V[f[1]] = None; continue
            V[f[1]] = {'name': f[1], 'reg': int(f[2]), 'off': int(f[3]), 'fmt': f[4], 'out': int(f[5]), 'in': int(f[6]), 'rb': int(f[7])}
        elif f[0] == 'X': X.setdefault(int(f[1]), {})[int(f[2])] = (int(f[3]), int(f[4]), int(f[5]), f[6], f[7])
    G['V'], G['X'] = V, X
    G['mm'] = {k: np.memmap(p, np.uint8, 'r') for k, p in files.items()}
    G['gg'] = gguf_tensors(files[0])
    G['mem'] = np.fromfile(a.mem, np.uint8)
    load_plan(a.plan)
    G['u'] = Strata(a.ultra)
    G['um'] = Strata(a.ultra_mtp) if a.ultra_mtp else None
    G['edit'] = read_edit(a.edit)
    G['bf16'] = a.bf16
    G['hfref'] = a.hfref
    if G['um'] is not None and G['um'].e8p is None: G['um'].e8p = G['u'].e8p  # MTP 的 S2_E8P 用 Ultra 的 codebook
    missing = [k for k, v in V.items() if v is None]
    vecs = [v for k, v in V.items() if v and v['out'] == 1 and v['fmt'] == 'F32']
    mats = [v for k, v in V.items() if v and not (v['out'] == 1 and v['fmt'] == 'F32')]
    if not G['um']:
        vecs = [v for v in vecs if not v['name'].startswith('mtp.')]
        mats = [v for v in mats if not v['name'].startswith('mtp.')]
    if a.only:
        vecs = [v for v in vecs if a.only in v['name']]
        mats = [v for v in mats if a.only in v['name']]
    print(f'視圖 {len(V)} 個（矩陣 {len(mats)}、向量 {len(vecs)}、沒有 {len(missing)}）；expert 層 {len(X)}；edit {len(G["edit"])} 個', flush=True)
    rv = run(job_vec, vecs, a.jobs)
    print(f'向量完成 {time.time() - t0:.0f} 秒', flush=True)
    mats.sort(key=lambda v: -v['out'] * v['in'])
    rm = run(job_mat, mats, a.jobs)
    print(f'矩陣完成 {time.time() - t0:.0f} 秒', flush=True)
    layers = sorted(l for l in X if (l < 40 or G['um'] is not None))
    if a.only: layers = [] if 'experts' not in a.only else layers
    rx = run(job_experts, layers, min(a.jobs, len(layers) or 1)) if layers else []
    print(f'expert 完成 {time.time() - t0:.0f} 秒', flush=True)
    rb = []
    if a.bf16:
        names = sorted(f[:-5] for f in os.listdir(a.bf16) if f.endswith('.json'))
        rb = run(job_bf16ref, names, a.jobs)
    for path in files.values():  # 讀過的 GGUF 頁從 page cache 丟掉（59 GB 不留在記憶體裡）
        fd = os.open(path, os.O_RDONLY)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        os.close(fd)
    report(a, rv, rm, rx, rb, missing, time.time() - t0)


def report(a, rv, rm, rx, rb, missing, secs):
    out = open(a.out, 'w') if a.out else sys.stdout
    def p(*x): print(*x, file=out)
    fail = []
    p(f'# gguf_vs_ultra（{secs:.0f} 秒）')
    if missing: fail.append(f'視圖缺 {missing}')
    # ---- 向量
    p('\n## 向量（逐位元）')
    nb = sum(r['bitwise'] for r in rv)
    p(f'逐位元相同 {nb} / {len(rv)}')
    for r in rv:
        tag = '' if r['bitwise'] else '  ✗'
        extra = ''
        if 'max_ulp' in r: extra = f" max_ulp {r['max_ulp']} rel {r['rel']:.2e}；負對照（不排回）rel {r['neg_raw_rel']:.3f}"
        elif 'neg_raw_rel' in r: extra = f" 負對照（不排回）逐位元 {r['neg_raw_bitwise']} rel {r['neg_raw_rel']:.3f}"
        if 'hf_bitwise' in r: extra += f"；對 OU HF（converter 規則）逐位元 {r['hf_bitwise']}、Ultra 原值 == HF {r['ultra_eq_hf']}"
        elif 'ultra_eq_hf' in r: extra += f"；Ultra 的 A_log == HF {r['ultra_eq_hf']}"
        if not r['bitwise'] or extra: p(f"  {r['name']}：對 Ultra 逐位元 {r['bitwise']}{extra}")
    nh = [r for r in rv if 'hf_bitwise' in r]
    p(f"有 HF 參考的向量 {len(nh)} 個：對 HF 逐位元 {sum(r['hf_bitwise'] for r in nh)} 個；其中 Ultra 原值 ≠ HF（Strata 改過的）"
      f"{sum(not r['ultra_eq_hf'] for r in nh)} 個：{[r['name'] for r in nh if not r['ultra_eq_hf']]}")
    for r in rv:
        if 'hf_bitwise' in r:
            if not r['hf_bitwise']: fail.append('向量對 OU HF 不逐位元相同：' + r['name'])
            if not r['bitwise'] and r['ultra_eq_hf']: fail.append('向量對 Ultra 不逐位元相同（Ultra == HF）：' + r['name'])
        elif not r['bitwise'] and 'max_ulp' not in r: fail.append('向量不逐位元相同：' + r['name'])
        if 'max_ulp' in r and r['max_ulp'] > 1: fail.append(f"A_neg 差超過 1 ulp：{r['name']} {r['max_ulp']}")
        if 'neg_raw_rel' in r and r.get('neg_raw_bitwise', False): fail.append('負對照沒有判別力：' + r['name'])
    # ---- 矩陣
    p('\n## 矩陣（每列 cos、整體相對誤差、抽樣列的最佳匹配）')
    p('| 名稱 | GGUF | Ultra | 列 | cos min | cos mean | rel | <0.999 列數 | 最佳匹配 | 備註 |\n|---|---|---|---|---|---|---|---|---|---|')
    for r in sorted(rm, key=lambda r: (layer_of(r['name']), r['name'])):
        note = []
        if r.get('modified'): note.append(f"修改：tensor cos {r['cos_tensor']:.5f}；對 edit 後 cos min {r['cos_edit_min']:.5f} rel {r['rel_edit']:.4f}、‖BᵀG‖/‖BᵀU‖ {r['bratio']:.3f}")
        if 'bratio_unmod' in r: note.append(f"未修改 B 比例 {r['bratio_unmod']:.3f}")
        if r.get('bitwise') is not None: note.append(f"BF16 對 Ultra 逐位元 {r['bitwise']}")
        if r['n_tiny']: note.append(f"範數 < 中位數×1e-2 的列 {r['n_tiny']} 列（cos min {r['cos_min_tiny']:.4f}），其餘列 cos min {r['cos_min_nz']:.5f}")
        if 'hf_cos_min' in r: note.append(f"對 OU HF：cos min {r['hf_cos_min']:.5f} rel {r['hf_rel']:.4f}" + (f" BF16 逐位元 {r['hf_bitwise']}" if 'hf_bitwise' in r else '') + f"；Ultra 對 HF rel {r['ultra_hf_rel']:.4f}")
        if 'neg' in r: note.append('負對照 ' + ' '.join(f'{k} {v:.4f}' if isinstance(v, float) else f'{k} {v}' for k, v in r['neg'].items()))
        p(f"| {r['name']} | {r['fmt']} | {r['ucode']} | {r['rows']} | {r['cos_min']:.5f} | {r['cos_mean']:.6f} | {r['rel']:.4f} | {r['n_below_0999']} | {r['best']:.3f} | {'；'.join(note)} |")
        # 未修改：每列 cos ≥ 0.999。修改的寫入者：edit 作用在輸出維度（= 列），B 分量大的列本來就會被改很多，所以每列 cos 不設門檻，
        # 判準是「整個 tensor 的 cos ≥ 0.98」加上「對 Ultra 套同一個 edit 後每列 cos ≥ 0.999」與 B 比例 ≈ 0.5
        use_hf = 'hf_cos_min' in r and r['name'].startswith('mtp.')  # MTP：OU 改過，Ultra 的 MTP 是 Qwen 原版 → 以 HF 為準
        if 'hf_cos_min' in r:
            if r['hf_cos_min'] < 0.999: fail.append(f"{r['name']} 對 OU HF cos min {r['hf_cos_min']:.5f}")
            if r.get('hf_bitwise') is False: fail.append(f"{r['name']} BF16 對 OU HF 不逐位元相同")
        if use_hf: pass
        elif r.get('modified'):
            if r['cos_tensor'] < 0.98: fail.append(f"{r['name']} 修改的 tensor cos {r['cos_tensor']:.5f} < 0.98")
            if r['cos_edit_min'] < 0.999 and r['ucode'] in ('S8_K', 'BF16'): fail.append(f"{r['name']} 對 edit 後 cos min {r['cos_edit_min']:.5f} < 0.999")
        elif r['cos_min_nz'] < 0.999 and r['ucode'] in ('S8_K', 'BF16'): fail.append(f"{r['name']} cos min {r['cos_min_nz']:.5f} < 0.999")
        if r['best'] < 1.0: fail.append(f"{r['name']} 最佳匹配 {r['best']:.3f}")
        if r.get('bitwise') is False and not use_hf: fail.append(f"{r['name']} BF16 不逐位元相同")
        if r.get('modified') and not (0.45 < r['bratio'] < 0.55): fail.append(f"{r['name']} 修改的 B 比例 {r['bratio']:.3f}")
        if 'bratio_unmod' in r and not (0.95 < r['bratio_unmod'] < 1.05): fail.append(f"{r['name']} 未修改的 B 比例 {r['bratio_unmod']:.3f}")
        n = r.get('neg', {})
        # a / b 是同一個 head 的兩個投影，彼此有相關（實測平均 cos 約 0.3），負對照門檻放 0.5；決定性的檢查是 mapped_bitwise
        for k, lim in (('v_rows_cos_raw', 0.2), ('z_cos_raw', 0.2), ('cols_cos_raw', 0.2), ('swap_no_reorder_cos', 0.5), ('no_swap_reorder_cos', 0.5),
                       ('no_swap_no_reorder_cos', 0.5)):
            if k in n and abs(n[k]) > lim: fail.append(f"{r['name']} 負對照 {k} = {n[k]:.3f}（沒有判別力）")
        if 'mapped_bitwise' in n and not n['mapped_bitwise']: fail.append(f"{r['name']} a / b 對調排回後不逐位元相同")
    # ---- 依 Ultra 格式碼的誤差分布（判斷「超出量化誤差」）
    p('\n## 依（GGUF 格式, Ultra 格式）的相對誤差分布（未修改 / 修改）')
    groups = {}
    for r in rm: groups.setdefault((r['fmt'], r['ucode'], bool(r.get('modified'))), []).append(r['rel'])
    for k, v in sorted(groups.items()):
        v = np.array(v); p(f'  {k}: {len(v)} 個，rel 中位數 {np.median(v):.4f}、最大 {v.max():.4f}')
    for r in rm:
        g = np.median(groups[(r['fmt'], r['ucode'], False)]) if (r['fmt'], r['ucode'], False) in groups else None
        if g and not r.get('modified') and r['rel'] > 2 * g: fail.append(f"{r['name']} rel {r['rel']:.4f} > 2 × 同格式中位數 {g:.4f}（超出量化誤差？）")
    # ---- expert
    p('\n## routed expert（每層 256 個）')
    p('| 層 | (gu, dn) 格式 | gu cos min | dn cos min | dn cos mean | expert 身分 | 修改 | dn 對 edit 後 cos min | ‖BᵀG‖/‖BᵀU‖ |\n|---|---|---|---|---|---|---|---|---|')
    code_rel = {}
    for r in rx:
        for c, v in r['rel_gu']: code_rel.setdefault(('gu', c), []).append(v)
        for c, v in r['rel_dn']: code_rel.setdefault(('dn', c, r['modified']), []).append(v)
        gmin = min(x[1] for x in r['gu']); dmin = min(x[1] for x in r['dn']); dmean = np.mean([x[2] for x in r['dn']])
        br = f"{min(r['bratio']):.3f}–{max(r['bratio']):.3f}" if r['bratio'] else '-'
        codes = ' '.join(f'{k}:{v}' for k, v in sorted(r['codes'].items()))
        p(f"| {r['layer']} | {codes} | {gmin:.4f} | {dmin:.4f} | {dmean:.5f} | {r['identity']:.3f} | {r['modified']} | {r['cos_edit_dn_min'] if r['modified'] else '-'} | {br} |")
        if r['identity'] < 1.0: fail.append(f"expert 層 {r['layer']} 身分 {r['identity']:.3f}")
        if 'hf_cos_min' in r:
            p(f"|   | MTP expert 對 OU HF（BF16）：每列 cos min {r['hf_cos_min']:.5f}、rel 最大 {r['hf_rel_max']:.4f} | | | | | | | |")
            if r['hf_cos_min'] < 0.999: fail.append(f"MTP expert 對 OU HF cos min {r['hf_cos_min']:.5f}")
        if r['bratio']:
            lo, hi = (0.45, 0.55) if r['modified'] else (0.95, 1.05)
            if not all(lo < b < hi for b in r['bratio']): fail.append(f"expert 層 {r['layer']} B 比例超出 ({lo}, {hi})")
    p('\n依格式碼的 expert 相對誤差（Ultra 的量化誤差）：')
    for k, v in sorted(code_rel.items(), key=str):
        v = np.array(v); p(f'  {k}: {len(v)} 個，rel 中位數 {np.median(v):.4f}、最大 {v.max():.4f}；對應 cos ≈ {1 - np.median(v) ** 2 / 2:.5f}')
    # cos 門檻只對 Ultra 是 S8_K 的 expert：未修改每列 ≥ 0.999；修改的 down 對「Ultra 套同一個 edit」每列 ≥ 0.999。
    # S6_K 以下的 Ultra 量化誤差本身就讓 cos 低於 0.999（上面依格式碼的分布），這些改看「身分 100%」與「rel 不超過同格式未修改層的 1.5 倍」
    worst = {}
    for r in rx:
        for c, mn, _ in r['gu']:
            if c == 8 and mn < 0.999: fail.append(f"expert 層 {r['layer']} gu（S8）cos min {mn:.4f}")
        if r['modified']:
            for c, mn in r.get('edit_dn', []):
                worst[('edit_dn', c)] = min(worst.get(('edit_dn', c), 1), mn)
                if c == 8 and mn < 0.999: fail.append(f"expert 層 {r['layer']} dn（S8）對 edit 後 cos min {mn:.4f}")
        else:
            for c, mn, _ in r['dn']:
                worst[('dn', c)] = min(worst.get(('dn', c), 1), mn)
                if c == 8 and mn < 0.999: fail.append(f"expert 層 {r['layer']} dn（S8）cos min {mn:.4f}")
        for c, mn, _ in r['gu']: worst[('gu', c)] = min(worst.get(('gu', c), 1), mn)
    p('每列 cos 的最小值（依格式碼；edit_dn = 修改層的 down 對 Ultra 套 edit 後）：')
    for k, v in sorted(worst.items(), key=str): p(f'  {k}: {v:.5f}')
    for r in rx:
        for c, v in r['rel_gu']:
            ref = np.median(code_rel[('gu', c)])
            if v > 1.5 * ref: fail.append(f"expert 層 {r['layer']} gu（{c}）rel {v:.4f} > 1.5 × 中位數 {ref:.4f}")
        if not r['modified']:
            for c, v in r['rel_dn']:
                ref = np.median(code_rel[('dn', c, False)])
                if v > 1.5 * ref: fail.append(f"expert 層 {r['layer']} dn（{c}）rel {v:.4f} > 1.5 × 中位數 {ref:.4f}")
    if rb:
        p('\n## OpenUncensored BF16 原檔片段 vs GGUF 視圖')
        for r in rb:
            p(f"  {r['name']}：cos min {r['cos_min']:.6f} mean {r['cos_mean']:.7f}")
            if r['cos_min'] < 0.999: fail.append(f"BF16 參考 {r['name']} cos min {r['cos_min']:.5f}")
    p('\n## 結果：' + ('PASS' if not fail else 'FAIL'))
    for f_ in fail: p('  ✗ ' + f_)
    if out is not sys.stdout: out.close(); print(open(a.out).read().split('## 結果')[-1])
    sys.exit(1 if fail else 0)


if __name__ == '__main__':
    main()
