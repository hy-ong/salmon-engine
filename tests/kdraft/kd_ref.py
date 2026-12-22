# kdraft 的 numpy 參考（FP32，權重先解量化）：對照 kd_test --dump 寫出的一塊（logits、hp、final norm、前 16 名、path）。
# 算法同 qwental tools/dflash2_ref.py（Strata tools/dflash2/dflash2_ref.py，MIT），另外：
#   - embedding 用主模型 GGUF 的 token_embd（IQ4_XS），draft head 用 GGUF output.weight（Q6_K）的 draft vocab 列
#   - tap 先捨入成 FP16（GPU 版的 tap 列是 FP16）
# 用法：python3 -I tests/kdraft/kd_ref.py <pack> <draft_vocab.bin> <GGUF 目錄> <taps 檔> <s> <kd_test 的 dump 目錄>
import json, os, struct, sys
import numpy as np


def bf16(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


class Pack:
    def __init__(self, path):
        raw = np.memmap(path, dtype=np.uint8, mode="r")
        magic, ver, ilen = struct.unpack("<4sII", raw[:12].tobytes())
        assert magic == b"DF2P", magic
        self.base = 12 + ilen
        self.cfg, self.t = {}, {}
        for line in raw[12:12 + ilen].tobytes().decode().splitlines():
            p = line.split()
            if not p: continue
            if p[0] == "cfg": self.cfg[p[1]] = p[2]
            elif p[0] == "t": self.t[p[1]] = (p[2], int(p[3]), int(p[4]), int(p[5]), int(p[6]))
        self.raw = raw

    def get(self, name):
        dt, rows, cols, off, nb = self.t[name]
        b = self.raw[self.base + off:self.base + off + nb]
        if dt == "f32": return np.frombuffer(b, np.float32).reshape(rows, cols).copy()
        if dt == "bf16": return bf16(np.frombuffer(b, np.uint16).reshape(rows, cols))
        if dt == "q4_0":
            blk = np.frombuffer(b, np.uint8).reshape(rows, cols // 32, 18)
            d = blk[..., :2].copy().view(np.float16).astype(np.float32)
            q = blk[..., 2:]
            v = np.concatenate([q & 15, q >> 4], axis=-1).astype(np.float32) - 8
            return (v * d).reshape(rows, cols)
        raise ValueError(dt)


# ---------------------------------------------------------------- GGUF（只讀 tensor 表）
def gguf_tensors(path):
    f = open(path, "rb")
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    assert f.read(4) == b"GGUF"
    f.read(4)
    nt, nkv = struct.unpack("<QQ", f.read(16))
    rs = lambda: f.read(struct.unpack("<Q", f.read(8))[0]).decode()
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    align = 32

    def skip(ty):
        if ty == 8: rs()
        elif ty == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            for _ in range(n): skip(et)
        else: f.read(sz[ty])
    for _ in range(nkv):
        k = rs()
        ty = struct.unpack("<I", f.read(4))[0]
        if k == "general.alignment" and ty == 4: align = struct.unpack("<I", f.read(4))[0]
        else: skip(ty)
    out = {}
    for _ in range(nt):
        name = rs()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack("<%dQ" % nd, f.read(8 * nd))
        ty, off = struct.unpack("<IQ", f.read(12))
        out[name] = (ty, dims, off)
    d0 = (f.tell() + align - 1) // align * align
    return {k: (ty, dims, mm, d0 + off) for k, (ty, dims, off) in out.items()}


KV_IQ4 = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)


def iq4xs_rows(t, ids):
    ty, dims, mm, off = t
    assert ty == 23
    rb = dims[0] // 256 * 136
    blk = np.stack([np.asarray(mm[off + i * rb: off + (i + 1) * rb]) for i in ids]).reshape(len(ids), -1, 136)
    d = blk[..., 0:2].copy().view(np.float16).astype(np.float32)[..., 0]
    sh = blk[..., 2:4].copy().view(np.uint16)[..., 0].astype(np.int32)
    sl = blk[..., 4:8].astype(np.int32)
    qs = blk[..., 8:]
    out = np.zeros((len(ids), blk.shape[1], 256), np.float32)
    for ib in range(8):
        ls = ((sl[..., ib // 2] >> (4 * (ib % 2))) & 15) | (((sh >> (2 * ib)) & 3) << 4)
        dl = d * (ls - 32)
        q = qs[..., 16 * ib:16 * ib + 16]
        out[..., 32 * ib:32 * ib + 16] = dl[..., None] * KV_IQ4[q & 15]
        out[..., 32 * ib + 16:32 * ib + 32] = dl[..., None] * KV_IQ4[q >> 4]
    return out.reshape(len(ids), -1)


def q6k_rows(t, ids):
    ty, dims, mm, off = t
    assert ty == 14
    K = dims[0]
    rb = K // 256 * 210
    whole = np.frombuffer(mm, np.uint8, count=dims[1] * rb, offset=off).reshape(dims[1], K // 256, 210)
    blk = whole[ids]
    ql, qh, sc = blk[..., :128].astype(np.int32), blk[..., 128:192].astype(np.int32), blk[..., 192:208].view(np.int8).astype(np.float32)
    d = blk[..., 208:210].copy().view(np.float16).astype(np.float32)[..., 0]
    q = np.zeros(blk.shape[:2] + (256,), np.int32)
    for n in range(2):
        l, h = ql[..., 64 * n:64 * n + 64], qh[..., 32 * n:32 * n + 32]
        q[..., 128 * n + 0:128 * n + 32] = (l[..., :32] & 15) | (((h >> 0) & 3) << 4)
        q[..., 128 * n + 32:128 * n + 64] = (l[..., 32:] & 15) | (((h >> 2) & 3) << 4)
        q[..., 128 * n + 64:128 * n + 96] = (l[..., :32] >> 4) | (((h >> 4) & 3) << 4)
        q[..., 128 * n + 96:128 * n + 128] = (l[..., 32:] >> 4) | (((h >> 6) & 3) << 4)
    v = (q - 32).astype(np.float32).reshape(blk.shape[0], K // 256, 16, 16) * (d[..., None, None] * sc[..., :, None])
    return v.reshape(len(ids), K)


def rms(x, w, eps):
    return x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * w


def rot_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], -1)


def q4_cb_rows(raw, rows, R=256):
    blk = raw[rows].reshape(len(rows), R // 32, 18)
    d = blk[..., :2].copy().view(np.float16).astype(np.float32)
    q = blk[..., 2:]
    return ((np.concatenate([q & 15, q >> 4], -1).astype(np.float32) - 8) * d).reshape(len(rows), R)


def main():
    packp, vocabp, gdir, tapsp, s, dd = sys.argv[1:7]
    s = int(s)
    pk = Pack(packp)
    c = pk.cfg
    H, L, NH, NKV, HD = int(c["hidden"]), int(c["layers"]), int(c["heads"]), int(c["kv_heads"]), int(c["head_dim"])
    win, eps, gs, mask, topk, B = int(c["window"]), float(c["eps"]), int(c["conv_group"]), int(c["mask_token"]), int(c["top_k"]), int(c["block"])
    inv = 1.0 / np.float32(float(c["rope_theta"])) ** (np.arange(0, HD, 2, dtype=np.float32) / HD)
    w = {n: pk.get(n) for n in pk.t if not n.startswith("candidate_selector.") or n.endswith("weight")}
    for n in list(w):
        if w[n].shape[1] == 1: w[n] = w[n][:, 0]
    G = H // gs
    gts = {}
    for fn in sorted(os.listdir(gdir)):
        if fn.endswith(".gguf"): gts.update(gguf_tensors(os.path.join(gdir, fn)))
    vocab = np.fromfile(vocabp, np.int32)
    raw = np.fromfile(tapsp, np.uint8)
    rec = 8 + 4 * 5 * H
    n = raw.size // rec
    r = raw[:n * rec].reshape(n, rec)
    toks = r[:, 4:8].copy().view(np.int32)[:, 0]
    feats = r[:, 8:].copy().view(np.float32).reshape(n, 5 * H).astype(np.float16).astype(np.float32)

    def cs(pos):
        f = pos[:, None].astype(np.float32) * inv[None]
        e = np.concatenate([f, f], -1)
        return np.cos(e), np.sin(e)
    lo = max(0, s - win + 1)
    hctx = rms(feats[lo:s] @ w["fc.weight"].T, w["hidden_norm.weight"], eps)
    cos, sin = cs(np.arange(lo, s))
    Kc, Vc = [], []
    for l in range(L):
        p = "layers.%d.self_attn." % l
        k = rms((hctx @ w[p + "k_proj.weight"].T).reshape(-1, NKV, HD), w[p + "k_norm.weight"], eps)
        Kc.append(k * cos[:, None] + rot_half(k) * sin[:, None])
        Vc.append((hctx @ w[p + "v_proj.weight"].T).reshape(-1, NKV, HD))

    def conv(x, dyn, base):
        blk = x.reshape(B, G, gs)
        out = np.zeros_like(blk)
        for o in range(2):
            vals = blk if o == 0 else np.concatenate([np.zeros((o, G, gs), np.float32), blk[:-o]], 0)
            out += base[o].reshape(1, G, gs) * vals + dyn[:, o, :, None] * vals
        return out.reshape(B, H)
    ids = [int(toks[s])] + [mask] * (B - 1)
    h = iq4xs_rows(gts["token_embd.weight"], ids)
    pos = np.arange(s, s + B)
    cos, sin = cs(pos)
    for l in range(L):
        p = "layers.%d." % l
        res = h
        x = rms(h, w[p + "input_layernorm.weight"], eps)
        dyn = (x @ w[p + "attention_conv.kernel_projection.weight"].T).reshape(B, 2, 2, G)
        bk = w[p + "attention_conv.base_kernel"].reshape(2, 2, H)
        x = conv(x, dyn[:, 0], bk[0])
        q = rms((x @ w[p + "self_attn.q_proj.weight"].T).reshape(B, NH, HD), w[p + "self_attn.q_norm.weight"], eps)
        kn = rms((x @ w[p + "self_attn.k_proj.weight"].T).reshape(B, NKV, HD), w[p + "self_attn.k_norm.weight"], eps)
        vn = (x @ w[p + "self_attn.v_proj.weight"].T).reshape(B, NKV, HD)
        q = q * cos[:, None] + rot_half(q) * sin[:, None]
        kn = kn * cos[:, None] + rot_half(kn) * sin[:, None]
        K = np.concatenate([Kc[l], kn], 0)
        V = np.concatenate([Vc[l], vn], 0)
        kpos = np.concatenate([np.arange(lo, s), pos])
        vis = np.abs(pos[:, None] - kpos[None]) < win
        rep = NH // NKV
        Kx, Vx = np.repeat(K, rep, 1), np.repeat(V, rep, 1)
        sc = np.einsum("bhd,khd->hbk", q, Kx) / np.sqrt(HD)
        sc = np.where(vis[None], sc, -np.inf)
        sc = np.exp(sc - sc.max(-1, keepdims=True))
        att = sc / sc.sum(-1, keepdims=True)
        o = np.einsum("hbk,khd->bhd", att, Vx).reshape(B, NH * HD) @ w[p + "self_attn.o_proj.weight"].T
        h = res + conv(o, dyn[:, 1], bk[1])
        res = h
        x = rms(h, w[p + "post_attention_layernorm.weight"], eps)
        dyn = (x @ w[p + "mlp_conv.kernel_projection.weight"].T).reshape(B, 2, 2, G)
        bk = w[p + "mlp_conv.base_kernel"].reshape(2, 2, H)
        x = conv(x, dyn[:, 0], bk[0])
        g = x @ w[p + "mlp.gate_proj.weight"].T
        m = (g / (1 + np.exp(-g)) * (x @ w[p + "mlp.up_proj.weight"].T)) @ w[p + "mlp.down_proj.weight"].T
        h = res + conv(m, dyn[:, 1], bk[1])
    xn = rms(h, w["norm.weight"], eps)
    out = xn[1:]
    print("draft head：解量化 %d 列 Q6_K …" % len(vocab), flush=True)
    head = q6k_rows(gts["output.weight"], vocab)
    logits = out @ head.T
    hp = out @ w["candidate_selector.hidden_projection.weight"].T
    # 前 16 名（值大的先、同值 index 小的先）與 selector
    cand = np.argsort(-logits, -1, kind="stable")[:, :topk]
    unary = np.take_along_axis(logits, cand, -1)
    dtA, ra, ca, oa, nba = pk.t["candidate_selector.predecessor_codebook"]
    dtB, rb_, cb, ob, nbb = pk.t["candidate_selector.successor_codebook"]
    rawA = np.asarray(pk.raw[pk.base + oa:pk.base + oa + nba]).reshape(ra, -1)
    rawB = np.asarray(pk.raw[pk.base + ob:pk.base + ob + nbb]).reshape(rb_, -1)
    if dtA == "q4_0": cbA, cbB = (lambda r: q4_cb_rows(rawA, r)), (lambda r: q4_cb_rows(rawB, r))
    else: cbA, cbB = (lambda r: bf16(rawA.view(np.uint16)[r])), (lambda r: bf16(rawB.view(np.uint16)[r]))
    pred, path, prob = ids[0], [], []
    for i in range(B - 1):
        tk = vocab[cand[i]]
        sc = unary[i] + cbB(tk) @ (cbA([pred])[0] * hp[i])
        j = int(np.argmax(sc))
        pred = int(tk[j])
        path.append(pred)
        prob.append(float(1.0 / np.exp(sc - sc[j]).sum()))
    # 對照 CUDA
    nv = len(vocab)
    gl = np.fromfile(dd + "/logits.bin", np.float32).reshape(B - 1, nv)
    ghp = np.fromfile(dd + "/hp.bin", np.float32).reshape(B - 1, -1)
    gxh = np.fromfile(dd + "/xh.bin", np.float16).astype(np.float32).reshape(B, H)
    gti = np.fromfile(dd + "/topi.bin", np.int32).reshape(B - 1, topk)
    gp = np.fromfile(dd + "/path.bin", np.int32)
    gpr = np.fromfile(dd + "/prob.bin", np.float32)

    def rel(a, b): return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-30))
    print("s = %d（anchor %d），上下文 %d 個位置" % (s, ids[0], s - lo))
    print("final norm  最大相對誤差 %.2e" % rel(gxh, xn))
    print("hp          最大相對誤差 %.2e" % rel(ghp, hp))
    print("logits      最大絕對誤差 %.4f（logit 範圍 %.1f…%.1f）、最大相對 %.2e" % (np.abs(gl - logits).max(), logits.min(), logits.max(), rel(gl, logits)))
    same = sum(set(gti[i].tolist()) == set(cand[i].tolist()) for i in range(B - 1))
    print("前 16 名集合相同 %d / %d 列；top-1 相同 %d / %d" % (same, B - 1, int((gti[:, 0] == cand[:, 0]).sum()), B - 1))
    print("path  CUDA %s\n      ref  %s\nprob  CUDA %s\n      ref  %s" % (gp.tolist(), path, np.round(gpr, 4).tolist(), np.round(prob, 4).tolist()))
    ok = rel(gl, logits) < 2e-2 and same >= B - 2 and gp.tolist() == path
    print("kd_ref：%s" % ("OK" if ok else "不符"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
