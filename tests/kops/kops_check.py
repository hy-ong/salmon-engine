# kops 的 numpy 參考測試（float64）：用 Strata 官方 Qwen4-35B-A3B（Ultra .strata）的 tensor 名稱、形狀、型別與慣例產生合成權重
# （值是固定種子的亂數），跑 kops_run，與參考比對，印出每個 op 的誤差表。
# Strata 的慣例：S_K 矩陣存的是 W·H（H = 每 128 一塊的正規化 Walsh–Hadamard），S_K matvec 的輸入先做 FWHT-128；零中心的 norm 用 1 + w；
# GDN 的 head 是 HF 順序（value head h → key head h >> 1）；PLE 查表後做 FWHT-128。FWHT 的參考 fwht() 照 Strata 的 CPU fwht128
# （engine/src/q4lite/q4_moe_cpu.cpp，MIT）的蝶形順序用 float32 算，與 kops 逐位元比較。
# 其餘參考的算式改寫自 qwental tools/hc_ref.py、dn_ref.py、moe_ref.py、gguf_ple_ref.py 與 Strata engine 的 q4_glue.cu / q4_gdn.cu。
# 用法：python -I tests/kops/kops_check.py --run build/kops_run --dir build/kops_test [--ple <Qwen4-35B-A3B-PLE-Q8_0.gguf>] [op …]
#       --ple：另用真實的 PLE 表抽查雜湊與查表（只讀用到的列）
# （GPU 的部分要在 flock 底下跑；Makefile 的 kops-test / kops-test-synth 會加）
import argparse, json, os, subprocess, sys, time, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggidx import GG, S8_K

ap = argparse.ArgumentParser()
ap.add_argument('--run', required=True)
ap.add_argument('--ple')
ap.add_argument('--dir', required=True)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('ops', nargs='*')
A = ap.parse_args()
rng = np.random.default_rng(A.seed)
D, HC, HCD, LR = 2048, 4, 8192, 256
KH, VH, DK = 16, 32, 128
QKV, LZ = 2 * KH * DK + VH * DK, VH * DK # 8192、4096
QH, KVH, HD = 16, 2, 256
E, TOPK, NBMAX = 256, 8, 8
PDIM = 128
EPS = 1e-6
P = 'model.language_model.'
L = lambda l: P + 'layers.%d.' % l

# ---------------------------------------------------------------- FWHT-128（Strata 的 CPU fwht128：跨度 1、2 … 64，(a, b) → (a + b, a − b)，最後 × 1/√128）
def fwht(x, dt=np.float32):
    """沿最後一軸每 128 一塊；dt = float32：與 kops / Strata 逐位元相同的算法；float64：參考用"""
    sh = np.shape(x)
    v = np.array(x, dt).reshape(-1, 128)
    h = 1
    while h < 128:
        v = v.reshape(-1, 128 // (2 * h), 2, h)
        a, c = v[:, :, 0, :].copy(), v[:, :, 1, :].copy()
        v[:, :, 0, :] = a + c
        v[:, :, 1, :] = a - c
        v = v.reshape(-1, 128)
        h *= 2
    return (v * dt(0.08838834764831845)).reshape(sh)
def fw(x): return fwht(x, np.float64)

# ---------------------------------------------------------------- 合成權重（Strata 的 tensor 名稱、形狀、型別；值是固定種子的亂數）
def to_bf16_bits(a): # float → BF16 位元（round-to-nearest-even）
    u = np.asarray(a, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16)
def q8_0_bytes(n, rr, scale): # n 個值（n % 32 == 0）的 Q8_0：每塊 d（f16）+ 32 個 int8
    nb = n // 32
    d = (scale * rr.uniform(0.5, 1.5, nb) / 127).astype(np.float16)
    q = rr.integers(-127, 128, (nb, 32)).astype(np.int8)
    b = np.empty((nb, 34), np.uint8)
    b[:, :2] = d.view(np.uint8).reshape(nb, 2)
    b[:, 2:] = q.view(np.uint8)
    return b.reshape(-1)
def s8k_bytes(n, rr, scale): # n 個值（n % 256 == 0）的 S8_K：每塊 D（f16）+ 4 個 u8 子 scale + 256 個 int8
    nb = n // 256
    d = (scale * rr.uniform(0.5, 1.5, nb) / 127).astype(np.float16)
    b = np.empty((nb, 262), np.uint8)
    b[:, :2] = d.view(np.uint8).reshape(nb, 2)
    b[:, 2:6] = rr.integers(128, 256, (nb, 4))
    b[:, 6:] = rr.integers(-127, 128, (nb, 256)).astype(np.int8).view(np.uint8)
    return b.reshape(-1)
class SynthGG(GG):
    PLE_SIZES = [1009, 1013, 1019, 1021, 1031, 1033, 1039, 1049, 1051, 1061, 1063, 1069, 1087, 1091, 1093, 1097]
    def __init__(self, d):
        self.dir = os.path.join(d, 'synth_strata'); os.makedirs(self.dir, exist_ok=True)
        ARCH = 'qwen4exp'
        offs = list(np.cumsum([0] + self.PLE_SIZES[:-1]))
        nrows = int(sum(self.PLE_SIZES))
        self.kv = {'general.architecture': ARCH, ARCH + '.ple.layer_multipliers': [23703573157769, 20109073645365, 8052911324071],
                   ARCH + '.ple.head_offsets': [int(x) for x in offs], ARCH + '.ple.head_vocab_sizes': self.PLE_SIZES}
        F32, BF16, Q8 = 0, 30, 8
        # 維度是 GGUF 的順序（最內層在前）：Strata 的 [N, K] 寫成 [K, N]。種類：w = 亂數 × 比例、zc = 零中心的 norm（用 1 + w）、
        # norm = 原值的 norm（1 附近）
        spec = {P + 'embed_tokens.weight': ([D, 4096], S8_K, 'w', 1.0), # 合成的詞表只有 4096 列
                P + 'hyper_connection_mixer.hc_norm.weight': ([HCD], F32, 'zc', 0),
                P + 'hyper_connection_mixer.input_mix_weight_down.weight': ([HCD, LR], S8_K, 'w', 0.02),
                P + 'hyper_connection_mixer.input_mix_weight_up.weight': ([LR, HCD], S8_K, 'w', 0.05),
                L(0) + 'mlp.gate.weight': ([D, E], BF16, 'w', 0.05), L(0) + 'mlp.shared_expert_gate.weight': ([D, 1], BF16, 'w', 0.05),
                L(0) + 'linear_attn.conv1d.weight': ([4, 1, QKV], F32, 'w', 0.3), L(0) + 'linear_attn.dt_bias': ([VH], F32, 'w', 0.5),
                L(0) + 'linear_attn.norm.weight': ([DK], F32, 'norm', 0), L(0) + 'linear_attn.A_log': ([VH], F32, 'w', 0.5),
                L(1) + 'ple.key_proj.weight': ([D, HCD], S8_K, 'w', 0.02), L(1) + 'ple.value_proj.weight': ([D, D], S8_K, 'w', 0.02),
                L(1) + 'ple.conv1d.weight': ([4, 1, HCD], F32, 'w', 0.3),
                L(3) + 'self_attn.q_norm.weight': ([HD], F32, 'zc', 0), L(3) + 'self_attn.k_norm.weight': ([HD], F32, 'zc', 0),
                L(3) + 'self_attn.indexer.q_layernorm.weight': ([128], F32, 'zc', 0),
                L(3) + 'self_attn.indexer.k_layernorm.weight': ([128], F32, 'zc', 0),
                'per_layer_token_embd.weight': ([PDIM, nrows], BF16, 'w', 0.5),
                'synth.per_layer_token_embd_q8.weight': ([PDIM, nrows], Q8, 'w', 0.5)}
        for n in ('key', 'query', 'conv'): spec[L(1) + 'ple.norm_%s.weight' % n] = ([HCD], F32, 'zc', 0)
        for k in ('attn', 'mlp'):
            pre = L(5) + '%s_hyper_connection.' % k
            spec[pre + 'hc_norm.weight'] = ([HCD], F32, 'zc', 0)
            spec[pre + 'input_mix_weight_down.weight'] = ([HCD, LR], S8_K, 'w', 0.02)
            spec[pre + 'input_mix_weight_up.weight'] = ([LR, HCD], S8_K, 'w', 0.05)
            spec[pre + 'block_inject_weight.weight'] = ([HCD, HC], S8_K, 'w', 0.02)
        self.spec = spec
        self.t = {name: (os.path.join(self.dir, name), tuple(dims), t, 0) for name, (dims, t, _, _) in spec.items()}
    def _make(self, name):
        fn = self.t[name][0]
        if os.path.exists(fn): return
        dims, t, kind, sc = self.spec[name]
        n = int(np.prod(dims))
        rr = np.random.default_rng(zlib.crc32(name.encode()))
        if t == 8: b = q8_0_bytes(n, rr, sc)
        elif t == S8_K: b = s8k_bytes(n, rr, sc)
        else:
            v = rr.standard_normal(n)
            v = {'w': v * sc, 'norm': 1 + 0.1 * v, 'zc': 0.1 * v}[kind]
            b = (np.asarray(v, np.float32) if t == 0 else to_bf16_bits(v)).view(np.uint8)
        b.tofile(fn + '.tmp'); os.replace(fn + '.tmp', fn)
    def info(self, name): self._make(name); return self.t[name]
    def raw(self, name, r0=0, n=None): self._make(name); return GG.raw(self, name, r0, n)
    def rows(self, name, r0=0, n=None): self._make(name); return GG.rows(self, name, r0, n)

g = SynthGG(A.dir)
RES = []
OK = True

def sig(v): return 1 / (1 + np.exp(-v))
def silu(v): return v * sig(v)
def bf16r(a): # float → BF16 捨入（round-to-nearest-even）→ float64
    u = np.asarray(a, np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7fff + ((u >> 16) & 1)) & 0xffff0000).astype(np.uint32)
    return u.view(np.float32).astype(np.float64)
def h16(a): return np.asarray(a, np.float64).astype(np.float16).astype(np.float64)

def tdir(name):
    d = os.path.join(A.dir, name)
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d): os.remove(os.path.join(d, f))
    return d
def wr(d, name, a, dt=np.float32): np.ascontiguousarray(a, dtype=dt).tofile(os.path.join(d, name))
def wraw(d, name, b): np.asarray(b, np.uint8).tofile(os.path.join(d, name))
def rd(d, name, dt=np.float32): return np.fromfile(os.path.join(d, name), dt)
def run(op, d, *args):
    t = time.time()
    r = subprocess.run([A.run, op, d] + [str(x) for x in args], capture_output=True, text=True)
    if r.returncode: print(r.stdout, r.stderr); raise SystemExit('kops_run %s 失敗' % op)
    if r.stdout.strip(): print('   ', r.stdout.strip())
    return time.time() - t
def wsmall(d, name, gname):
    """小權重：GGUF 的型別原樣（F32 / BF16 / F16）寫成 name.f32 / .bf16 / .f16；回傳 float64"""
    raw, _ = g.raw(gname)
    t = g.info(gname)[2]
    ext = {0: '.f32', 30: '.bf16', 1: '.f16'}[t]
    wraw(d, name + ext, raw)
    return g.full(gname).reshape(-1)
def wnorm1(d, name, gname):
    """零中心的 norm（F32）：載入端的做法，寫成 F32 的 1 + w（FP32 算）到 name.f32；回傳 float64"""
    assert g.info(gname)[2] == 0, gname
    w1 = (np.float32(1) + g.full(gname).reshape(-1).astype(np.float32)).astype(np.float32)
    wr(d, name + '.f32', w1)
    return w1.astype(np.float64)
def wbf(d, name, gname):
    assert g.info(gname)[2] == 30, gname
    raw, _ = g.raw(gname)
    wraw(d, name + '.bf16', raw)
    return g.full(gname)
def wq2bf(d, name, gname):
    """量化的權重（S8_K、Q8_0 等）解量化後捨入成 BF16 寫出（給 kops_bf16_mv 代替 kq 的 matvec）；回傳捨入後的 float64"""
    W = g.full(gname)
    b = to_bf16_bits(W)
    wraw(d, name + '.bf16', b.view(np.uint8))
    return (b.astype(np.uint32) << 16).view(np.float32).astype(np.float64)
def report(op, case, got, ref, tol, note=''):
    global OK
    got = np.asarray(got, np.float64); ref = np.asarray(ref, np.float64)
    a = float(np.abs(got - ref).max()); m = float(np.abs(ref).max()) or 1.0
    rms = float(np.sqrt(((got - ref) ** 2).mean() / max((ref ** 2).mean(), 1e-300)))
    bad = not (a / m <= tol) # NaN 也算錯
    OK &= not bad
    RES.append(dict(op=op, case=case, max_abs=a, max_rel=a / m, rms_rel=rms, note=note, ok=not bad))
    print('  %-10s %-26s max|Δ| %.3e  max|Δ|/max|ref| %.3e  rms %.3e  %s%s' % (op, case, a, a / m, rms, note, '  ← 超出 %.0e' % tol if bad else ''))
def bitsame(a, b): return a.shape == b.shape and np.array_equal(np.asarray(a, np.float32).view(np.uint32), np.asarray(b, np.float32).view(np.uint32))
def check(op, case, cond, note):
    global OK
    OK &= bool(cond)
    RES.append(dict(op=op, case=case, max_abs=0, max_rel=0, rms_rel=0, note=note, ok=bool(cond)))
    print('  %-10s %-26s %s%s' % (op, case, note, '' if cond else '  ← 不符'))

# ---------------------------------------------------------------- bf16 matvec（PLE key：8192 × 2048，S8_K 解量化後捨入成 BF16）
def t_mv():
    for nb in (1, 4):
        d = tdir('mv%d' % nb)
        W = wq2bf(d, 'W', L(1) + 'ple.key_proj.weight')
        x = rng.standard_normal((nb, D))
        wr(d, 'x.f32', x)
        run('mv', d, nb, W.shape[0], W.shape[1])
        report('bf16_mv', '%d×%d nb=%d' % (W.shape[0], W.shape[1], nb), rd(d, 'y.f32').reshape(nb, -1), x.astype(np.float32).astype(np.float64) @ W.T, 1e-5)

def t_rmsnorm():
    d = tdir('rmsnorm')
    w = wnorm1(d, 'w', L(1) + 'ple.norm_key.weight')
    x = rng.standard_normal((8, D)) * 3
    wr(d, 'x.f32', x)
    run('rmsnorm', d, 8, D, 4)
    x = x.astype(np.float32).astype(np.float64)
    ref = x / np.sqrt((x * x).mean(1, keepdims=True) + EPS) * w.reshape(4, D)[np.arange(8) % 4]
    report('rmsnorm', '8×%d (wrows 4)' % D, rd(d, 'y.f32').reshape(8, -1), ref, 1e-6)

# FWHT-128：獨立 kernel（另一個 buffer、就地）與 numpy（Strata 的算法，float32）逐位元比較；silu_mul_fwht 對 float64
def t_fwht():
    for rows, n in ((1, D), (3, HCD), (8, 512), (5, LR), (2, 4096)):
        d = tdir('fwht')
        x = (rng.standard_normal((rows, n)) * 3).astype(np.float32)
        gg = rng.standard_normal((rows, n)).astype(np.float32); uu = rng.standard_normal((rows, n)).astype(np.float32)
        wr(d, 'x.f32', x); wr(d, 'g.f32', gg); wr(d, 'u.f32', uu)
        run('fwht', d, rows, n)
        ref = fwht(x)
        y, yi = rd(d, 'y.f32').reshape(rows, n), rd(d, 'yi.f32').reshape(rows, n)
        check('fwht128', '%d×%d' % (rows, n), bitsame(y, ref) and bitsame(yi, ref),
              '與 numpy（Strata 的蝶形順序）逐位元相同（另一個 buffer、就地）；不同 %d / %d 個' % (int((y != ref).sum()), int((yi != ref).sum())))
        report('fwht128', '%d×%d 對 float64' % (rows, n), y, fw(x), 1e-6)
        report('silu_mul_fwht', '%d×%d' % (rows, n), rd(d, 'ys.f32').reshape(rows, n), fw(silu(gg.astype(np.float64)) * uu), 1e-6)
    x = rng.standard_normal((4, 256))
    report('fwht128', 'numpy 自反 H·H = I', fw(fw(x)), x, 1e-12)

def t_embed():
    d = tdir('embed')
    name = P + 'embed_tokens.weight'
    nv = g.info(name)[1][1]
    toks = [t % nv for t in (0, 1, 151643, 248043, 248319, 12345, 99999, 200000)]
    rows = [g.raw(name, t, 1)[0] for t in toks]
    wraw(d, 'W.raw', np.concatenate(rows))
    wr(d, 'tok.i32', np.arange(len(toks)), np.int32)
    ft = g.info(name)[2]
    run('embed', d, len(toks), ft)
    got = rd(d, 'h.f32').reshape(len(toks), 4, D)
    ref = fwht(np.stack([g.rows(name, t, 1)[0] for t in toks]).astype(np.float32)) # Strata：表在旋轉域，查表後 FWHT-128 才是真值
    bad = int((got != ref[:, None, :]).sum())
    check('embed', 'S8_K 8 tokens × 4 copies', bad == 0, '解量化 + FWHT-128 與 numpy 逐位元比較：不同 %d 個' % bad)

# ---------------------------------------------------------------- hyper-connection
def hc_ref(h, out, inj, w, Wd, Wu, Wi, apply):
    T = h.shape[0]
    h1 = h.copy()
    if apply:
        js = 2 * sig(inj.sum(1) / HC) # [T][q]
        h1 = h + out[:, None, :] * js[:, :, None]
    r = 1 / np.sqrt((h1 ** 2).mean(2) + EPS)
    y = (h1 * r[:, :, None]).reshape(T, HCD) * w
    dd = y @ Wd.T
    u = silu(dd / HC) @ Wu.T
    x = (sig(u) * y).reshape(T, HC, D).mean(1)
    injp = None if Wi is None else np.einsum('tsi,qsi->tsq', y.reshape(T, HC, D), Wi.reshape(HC, HC, D))
    return x, h1, injp
# kops_hc（BF16 權重、沒有 FWHT；Strata 檔不用，仍是函式庫的一部分）：權重用 Strata 名稱的 S8_K 解量化再捨入成 BF16，norm 傳 1 + w
def t_hc():
    for pre, layer in ((L(5) + 'attn_hyper_connection.', 5), (L(5) + 'mlp_hyper_connection.', 5), (P + 'hyper_connection_mixer.', -1)):
        for nb, apply in ((1, 1), (1, 0), (4, 1), (8, 1)):
            if layer < 0 and nb > 1: continue
            d = tdir('hc')
            w = wnorm1(d, 'norm', pre + 'hc_norm.weight')
            Wd = wq2bf(d, 'down', pre + 'input_mix_weight_down.weight'); Wu = wq2bf(d, 'up', pre + 'input_mix_weight_up.weight')
            Wi = None if layer < 0 else wq2bf(d, 'inject', pre + 'block_inject_weight.weight')
            sc = np.array([0.5, 1, 2, 4])[None, :, None]
            h = rng.standard_normal((nb, HC, D)) * sc * 3
            out = rng.standard_normal((nb, D)) * 2
            inj = rng.standard_normal((nb, HC, HC))
            wr(d, 'h.f32', h); wr(d, 'out.f32', out); wr(d, 'inj.f32', inj)
            run('hc', d, nb, apply)
            f = lambda a: a.astype(np.float32).astype(np.float64)
            x, h1, injp = hc_ref(f(h), f(out), f(inj), w, Wd, Wu, Wi, apply)
            tag = '%s nb=%d apply=%d' % ('mixer' if layer < 0 else pre.split('.')[-2][:4], nb, apply)
            report('hc', tag + ' x', rd(d, 'x.f32').reshape(nb, D), x, 1e-5)
            report('hc', tag + ' h', rd(d, 'h_out.f32').reshape(nb, HC, D) if apply else f(h), h1, 1e-6)
            if Wi is not None: report('hc', tag + ' inj', rd(d, 'injo.f32').reshape(nb, HC, HC), injp, 1e-5)
            if apply and layer == 5 and 'attn' in pre:
                report('resid', 'nb=%d' % nb, rd(d, 'h_resid.f32').reshape(nb, HC, D), h1, 1e-6)

# 通用路徑的小 kernel：hc_mid（FWHT(silu(t / HC))、inject 寫成部分和的版面）、hc_mix（σ(u)·hn 對流平均、xr = FWHT(x)）
def t_hcmid():
    for nb, ldt, ldraw, inj in ((1, LR, HC, 1), (8, LR + HC + 4, 7, 1), (3, LR, HC, 0)):
        d = tdir('hcmid')
        t = rng.standard_normal((nb, ldt)) * 3; raw = rng.standard_normal((nb, ldraw)) * 3
        wr(d, 't.f32', t); wr(d, 'raw.f32', raw)
        run('hcmid', d, nb, ldt, ldraw, inj)
        t = t.astype(np.float32).astype(np.float64)
        report('hc_mid', 'trot nb=%d ldt=%d' % (nb, ldt), rd(d, 'trot.f32').reshape(nb, LR), fw(silu(t[:, :LR] / HC)), 1e-6)
        if inj:
            ref = np.zeros((nb, HC, HC)); ref[:, 0, :] = raw[:, :HC]
            got = rd(d, 'inj_out.f32').reshape(nb, HC, HC)
            check('hc_mid', 'inj nb=%d' % nb, np.array_equal(got, ref.astype(np.float32)), '[t][0][q] = raw[q]、其餘 0（逐位元）')
def t_hcmix():
    for nb in (1, 5):
        d = tdir('hcmix')
        hn = rng.standard_normal((nb, HCD)) * 2; uu = rng.standard_normal((nb, HCD)) * 3
        wr(d, 'hn.f32', hn); wr(d, 'u.f32', uu)
        run('hcmix', d, nb)
        f = lambda a: a.astype(np.float32).astype(np.float64)
        ref = (sig(f(uu)) * f(hn)).reshape(nb, HC, D).mean(1)
        x, xr = rd(d, 'x.f32').reshape(nb, D), rd(d, 'xr.f32').reshape(nb, D)
        report('hc_mix', 'x nb=%d' % nb, x, ref, 1e-6)
        report('hc_mix', 'xr nb=%d' % nb, xr, fw(ref), 1e-6)
        check('hc_mix', 'xr = FWHT(x) nb=%d' % nb, bitsame(xr, fwht(x)) and bitsame(rd(d, 'xr2.f32').reshape(nb, D), xr),
              '融合的 FWHT 與獨立的 FWHT 逐位元相同（x = NULL 時也相同）')
# 通用路徑整條（kops_hc_pre → matvec（down、inject 寫進相鄰位置）→ hc_mid → matvec → hc_mix；matvec 用 kops_bf16_mv 代替 kq），
# 參考照 Strata engine 的 hc_norm（1 + w）→ fwht128 → down → silu(t / hc) → fwht128 → up → hc_mix、inject 的 raw、
# 下一次的殘差 h += y·2σ(raw / hc)（hc_inject）
def t_hcg():
    for pre, inject in ((L(5) + 'attn_hyper_connection.', 1), (L(5) + 'mlp_hyper_connection.', 1), (P + 'hyper_connection_mixer.', 0)):
        for nb, apply in ((1, 1), (1, 0), (4, 1), (8, 1)):
            d = tdir('hcg')
            w = wnorm1(d, 'norm', pre + 'hc_norm.weight')
            Wd = wq2bf(d, 'down', pre + 'input_mix_weight_down.weight'); Wu = wq2bf(d, 'up', pre + 'input_mix_weight_up.weight')
            if inject: Wi = wq2bf(d, 'inject', pre + 'block_inject_weight.weight')
            sc = np.array([0.5, 1, 2, 4])[None, :, None]
            h = rng.standard_normal((nb, HC, D)) * sc * 3
            out = rng.standard_normal((nb, D)) * 2
            inj = rng.standard_normal((nb, HC, HC))
            wr(d, 'h.f32', h); wr(d, 'out.f32', out); wr(d, 'inj.f32', inj)
            run('hcg', d, nb, apply, inject)
            f = lambda a: a.astype(np.float32).astype(np.float64)
            h, out, inj = f(h), f(out), f(inj)
            h1 = h + out[:, None, :] * (2 * sig(inj.sum(1) / HC))[:, :, None] if apply else h
            hn = (h1 / np.sqrt((h1 ** 2).mean(2, keepdims=True) + EPS)).reshape(nb, HCD) * w
            rot = fw(hn)
            t = rot @ Wd.T
            u = fw(silu(t / HC)) @ Wu.T
            x = (hn * sig(u)).reshape(nb, HC, D).mean(1)
            tag = '%s nb=%d apply=%d' % ('mixer' if not inject else pre.split('.')[-2][:4], nb, apply)
            report('hc_gen', tag + ' x', rd(d, 'x.f32').reshape(nb, D), x, 1e-5)
            report('hc_gen', tag + ' xr', rd(d, 'xr.f32').reshape(nb, D), fw(x), 1e-5)
            report('hc_gen', tag + ' h', rd(d, 'h_out.f32').reshape(nb, HC, D), h1, 1e-6)
            if inject:
                raw = rot @ Wi.T
                got = rd(d, 'injo.f32').reshape(nb, HC, HC)
                report('hc_gen', tag + ' inject', got[:, 0, :], raw, 1e-5)
                # 下一次 kops_resid / kops_hc_pre 用的 js 與 Strata 的 2σ(raw / hc) 相同
                report('hc_gen', tag + ' js', 2 * sig(got.sum(1).astype(np.float64) / HC), 2 * sig(raw / HC), 1e-6)

# ---------------------------------------------------------------- DeltaNet
def gdn_w(d):
    p = L(0) + 'linear_attn.'
    conv = wsmall(d, 'conv_w', p + 'conv1d.weight').reshape(QKV, 4)
    dt = wsmall(d, 'dt_bias', p + 'dt_bias')
    nw = wsmall(d, 'norm_w', p + 'norm.weight') # linear_attn.norm 用原值
    An = -np.exp(g.full(p + 'A_log').reshape(VH).astype(np.float32)) # A_neg = −exp(A_log)
    wr(d, 'A_neg.f32', An)
    return conv, dt, nw, An.astype(np.float64)
def t_gdn():
    T = 16
    for nb, rot in ((1, 0), (1, 1), (4, 1), (8, 1)):
        d = tdir('gdn')
        conv, dt, nw, An = gdn_w(d)
        qkv = rng.standard_normal((T, QKV)); a = rng.standard_normal((T, VH)); b = rng.standard_normal((T, VH))
        z = rng.standard_normal((T, LZ))
        for n, v in (('qkv', qkv), ('a', a), ('b', b), ('z', z)): wr(d, n + '.f32', v)
        run('gdn', d, T, nb, rot)
        f = lambda v: v.astype(np.float32).astype(np.float64)
        qkv, a, b, z = f(qkv), f(a), f(b), f(z)
        pad = np.concatenate([np.zeros((3, QKV)), qkv])
        cv = silu(sum(conv[:, j] * pad[j:j + T] for j in range(4)))
        q = cv[:, :KH * DK].reshape(T, KH, DK); k = cv[:, KH * DK:2 * KH * DK].reshape(T, KH, DK); v = cv[:, 2 * KH * DK:].reshape(T, VH, DK)
        q = q / np.sqrt((q * q).sum(-1, keepdims=True) + EPS) / np.sqrt(128) # Strata：L2 正規化（eps 加在平方和上）
        k = k / np.sqrt((k * k).sum(-1, keepdims=True) + EPS)
        xa = a + dt
        la = An * np.where(xa > 20, xa, np.log1p(np.exp(np.minimum(xa, 20))))
        be = sig(b)
        kh = np.arange(VH) // (VH // KH) # HF 順序：value head h → key head h >> 1
        S = np.zeros((VH, DK, DK))
        o = np.zeros((T, VH, DK))
        for t in range(T):
            kk = k[t, kh]; qq = q[t, kh]
            S *= np.exp(la[t])[:, None, None]
            mem = np.einsum('hkd,hk->hd', S, kk)
            dl = be[t][:, None] * (v[t] - mem)
            S += kk[:, :, None] * dl[:, None, :]
            o[t] = np.einsum('hkd,hk->hd', S, qq)
        gy = (o / np.sqrt((o * o).mean(-1, keepdims=True) + EPS) * nw * sig(z.reshape(T, VH, DK))).reshape(T, LZ)
        report('gdn', 'gy%s T=%d nb=%d' % (' (FWHT)' if rot else '', T, nb), rd(d, 'gy.f32').reshape(T, LZ), fw(gy) if rot else gy, 1e-4)
        report('gdn', 'state T=%d nb=%d' % (T, nb), rd(d, 'S.f32').reshape(VH, DK, DK), S, 1e-5)
        report('gdn', 'conv_st nb=%d' % nb, rd(d, 'conv_st.f32').reshape(3, QKV), qkv[-3:], 0)

# ---------------------------------------------------------------- attention
TH = 1e7
def rope(x, pos): # x [..., ≥64]：前 64 維 rotate_half
    x = x.copy()
    dd = np.arange(32)
    ang = pos * TH ** (-2.0 * dd / 64)
    c, s = np.cos(ang), np.sin(ang)
    a, b = x[..., :32].copy(), x[..., 32:64].copy()
    x[..., :32] = a * c - b * s
    x[..., 32:64] = b * c + a * s
    return x
def rms(x, w): return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w
def t_attn():
    p = L(3) + 'self_attn.'
    for T, nb, checks in ((3000, 1, [0, 1, 2, 3, 4, 7, 100, 1000, 2046, 2047, 2048, 2049, 2050, 2051, 2500, 2999]),
                          (2104, 4, [0, 1, 255, 511, 512, 513, 525]),
                          (2128, 8, [0, 3, 127, 255, 256, 257, 265]),
                          (2107, 7, [0, 100, 291, 292, 293, 300])):
        d = tdir('attn')
        qn = wnorm1(d, 'q_norm', p + 'q_norm.weight'); kn = wnorm1(d, 'k_norm', p + 'k_norm.weight')
        iqn = wnorm1(d, 'iq_norm', p + 'indexer.q_layernorm.weight'); ikn = wnorm1(d, 'ik_norm', p + 'indexer.k_layernorm.weight')
        # 讓 indexer 分數有結構：區塊 key 偏向少數方向（隨機資料的分數幾乎一樣，選取沒有意義）
        qg = rng.standard_normal((T, 2 * QH * HD)); kk = rng.standard_normal((T, 512)); vv = rng.standard_normal((T, 512))
        iqk = rng.standard_normal((T, 640))
        iqk[:, 512:] += 2 * rng.standard_normal((1, 128)) * (rng.random((T, 1)) < 0.3)
        f = lambda v: v.astype(np.float32).astype(np.float64)
        for n, v in (('qg', qg), ('k', kk), ('v', vv), ('iqk', iqk)): wr(d, n + '.f32', v)
        wr(d, 'check.i32', np.array(checks), np.int32)
        cap = 4096
        run('attn', d, T, nb, cap)
        qg, kk, vv, iqk = f(qg), f(kk), f(vv), f(iqk)
        pos = np.arange(T)
        Kc = h16(np.stack([rope(rms(kk[:, h * 256:(h + 1) * 256], kn), pos[:, None]) for h in range(2)], 1)) # [T][2][256]
        Vc = h16(vv.reshape(T, 2, 256))
        rawk = bf16r(iqk[:, 512:])
        nblk = T // 4
        m = bf16r(rawk[:nblk * 4].reshape(nblk, 4, 128).sum(1) / 4)
        kb = h16(rope(rms(m, ikn), (np.arange(nblk) * 4)[:, None]))
        got_kb = rd(d, 'kblk.f16', np.float16).astype(np.float64).reshape(-1, 128)[:nblk]
        report('attn_prep', 'kblk T=%d nb=%d' % (T, nb), got_kb, kb, 2e-3, '（FP16 儲存：1 ulp ≈ 1e-3）')
        Y = rd(d, 'y.f32').reshape(len(checks), nb, QH, HD); YD = rd(d, 'yd.f32').reshape(len(checks), nb, QH, HD)
        SEL = rd(d, 'sel.u32', np.uint32).reshape(len(checks), nb, 512)
        ey, eyd, nsel_bad, nsparse, sd = [], [], 0, 0, []
        for ci, j in enumerate(checks):
            for t in range(nb):
                P = j * nb + t
                q = np.stack([rope(rms(qg[P, h * 512:h * 512 + 256], qn), P) for h in range(QH)])
                q = h16(q / 16) * 16 # kernel 的 Q 是 FP16（× 1/16；同 qwental 的 q 也是 half）
                gate = np.stack([qg[P, h * 512 + 256:h * 512 + 512] for h in range(QH)])
                GQA = QH // KVH
                def att(toks):
                    o = np.zeros((QH, HD))
                    for h in range(QH):
                        s = Kc[toks, h // GQA] @ q[h] / 16
                        e = np.exp(s - s.max()); o[h] = (e / e.sum()) @ Vc[toks, h // GQA]
                    return o * sig(gate)
                dense = att(np.arange(P + 1))
                eyd.append((YD[ci, t], fw(dense))) # dense_only 的輸出是 rot = 1（FWHT-128）
                if P + 1 > 2048:
                    nsparse += 1
                    nv = (P + 1) // 4
                    iq = np.stack([rope(rms(iqk[P, h * 128:(h + 1) * 128], iqn), P) for h in range(4)])
                    sc = np.maximum(kb[:nv] @ iq.T, 0).sum(1) / np.sqrt(128)
                    order = np.argsort(-sc, kind='stable')[:512]
                    gsel = SEL[ci, t]
                    diff = len(set(order.tolist()) ^ set(gsel.tolist())) // 2
                    if diff:
                        thr = np.sort(sc)[::-1][511]
                        gap = np.abs(sc[list(set(order.tolist()) ^ set(gsel.tolist()))] - thr).max()
                        if gap > 1e-4 * abs(thr): nsel_bad += diff
                    if not np.all(np.diff(gsel.astype(np.int64)) > 0): nsel_bad += 1000
                    toks = np.concatenate([(gsel[:, None] * 4 + np.arange(4)).reshape(-1), np.arange(nv * 4, P + 1)])
                    ey.append((Y[ci, t], att(toks)))
                    if nv > 512: sd.append(np.abs(Y[ci, t] - YD[ci, t]).max() / np.abs(dense).max())
                else:
                    ey.append((Y[ci, t], dense))
        G = lambda l: (np.stack([a for a, b in l]), np.stack([b for a, b in l]))
        report('attn', 'QSA T=%d nb=%d (%d sparse)' % (T, nb, nsparse), *G(ey), 1e-3, '（參考用 FP16 的 Q / K / V）')
        report('attn', 'dense_only+FWHT T=%d nb=%d' % (T, nb), *G(eyd), 1e-3)
        if sd: print('    （真的有選取的 %d 個位置：稀疏與 dense 的輸出相差 max|Δ|/max %.3g … %.3g，確認走的是稀疏路徑）' % (len(sd), min(sd), max(sd)))
        if nsparse: check('qsa_select', 'top-512 T=%d nb=%d' % (T, nb), nsel_bad == 0,
                          '%d 個稀疏位置：選取與 float64 參考相同（只差在與門檻相差 < 1e-4 的同分附近）、依位置排序' % nsparse)

# ---------------------------------------------------------------- router
def t_router():
    p = L(0) + 'mlp.'
    for nb in (1, 8):
        d = tdir('router')
        # Strata：mlp.gate BF16 [256][2048]、shared_expert_gate BF16 [1][2048]，x 未旋轉
        Wr = wsmall(d, 'Wr', p + 'gate.weight').reshape(E, D); wsg = wsmall(d, 'Wsg', p + 'shared_expert_gate.weight').reshape(D)
        x = rng.standard_normal((nb, D))
        wr(d, 'x.f32', x)
        Pe = rng.standard_normal((nb, TOPK, D)); Psh = rng.standard_normal((nb, D))
        wr(d, 'Pe.f32', Pe); wr(d, 'Psh.f32', Psh)
        run('router', d, nb)
        x = x.astype(np.float32).astype(np.float64)
        lg = x @ Wr.T; sg = x @ wsg
        glg = rd(d, 'logits.f32').reshape(nb, E + 1)
        report('router', 'logits nb=%d' % nb, glg[:, :E], lg, 1e-5)
        report('router', 'shared gate logit nb=%d' % nb, glg[:, E], sg, 1e-5)
        ids = rd(d, 'ids.i32', np.int32).reshape(nb, TOPK); wts = rd(d, 'wts.f32').reshape(nb, TOPK + 1)
        rw, bad = [], 0
        for t in range(nb):
            o = np.argsort(-lg[t], kind='stable')[:TOPK]
            gap = np.min(np.abs(np.diff(np.sort(lg[t])[::-1][:TOPK + 1])))
            if not np.array_equal(o, ids[t]) and gap > 1e-4: bad += 1
            e = np.exp(lg[t][ids[t]] - lg[t][ids[t]].max()); rw.append(np.concatenate([e / e.sum(), [sig(sg[t])]]))
        check('router', 'top-%d ids nb=%d' % (TOPK, nb), bad == 0, '與參考的前 %d 名（依名次）相同：不同 %d 個 token' % (TOPK, bad))
        report('router', 'weights nb=%d' % nb, wts, np.stack(rw), 1e-5)
        f32 = lambda v: v.astype(np.float32).astype(np.float64)
        wg = wts.astype(np.float64)
        cref = np.einsum('tk,tki->ti', wg[:, :TOPK], f32(Pe)) + wg[:, TOPK:TOPK + 1] * f32(Psh)
        report('moe_combine', 'nb=%d' % nb, rd(d, 'cmb.f32').reshape(nb, D), cref, 1e-6)
        # 去重表（kops_moe_sel：U、ue[GU]、mask[GU]、slot[GU][NBMAX]）
        GU = NBMAX * TOPK
        raw = np.fromfile(os.path.join(d, 'sel.bin'), np.uint8)
        U = raw[:4].view(np.uint32)[0]; ue = raw[4:4 + 4 * GU].view(np.uint32); mask = raw[4 + 4 * GU:4 + 8 * GU].view(np.uint32)
        slot = raw[4 + 8 * GU:4 + 8 * GU + GU * NBMAX].reshape(GU, NBMAX)
        okd = True
        seen = []
        for t in range(nb):
            for k in range(TOPK):
                e = ids[t, k]
                if e not in seen: seen.append(e)
                u = seen.index(e)
                okd &= ue[u] == e and (mask[u] >> t) & 1 == 1 and slot[u, t] == k
        okd &= U == len(seen)
        check('router', 'dedup table nb=%d' % nb, okd, 'U = %d（參考 %d）' % (U, len(seen)))

# ---------------------------------------------------------------- lm_head 後處理
def t_lm():
  for k in (64, 256):
      nb, n = 3, 248320
      d = tdir('lm')
      lg = (rng.standard_normal((nb, n)) * 3).astype(np.float32)
      lg[1, 777] = lg[1, 12345] = lg[1].max() + 1 # 同值：取編號小的
      lg[2, :] = np.round(lg[2, :] * 4) / 4      # 很多同值
      wr(d, 'logits.f32', lg)
      run('lm', d, nb, n, k)
      am = rd(d, 'am.i32', np.int32); ti = rd(d, 'tk_ids.i32', np.int32).reshape(nb, k); tv = rd(d, 'tk_vals.f32').reshape(nb, k)
      ra = [int(np.argmax(lg[t])) for t in range(nb)]
      check('argmax', 'nb=%d n=%d' % (nb, n), list(am) == ra, 'GPU %s 參考 %s' % (list(am), ra))
      rt = [np.argsort(-lg[t], kind='stable')[:k] for t in range(nb)]
      okt = all(np.array_equal(rt[t], ti[t]) and np.array_equal(lg[t][rt[t]], tv[t]) for t in range(nb))
      check('topk', 'k=%d nb=%d (含同值)' % (k, nb), okt, '編號與值逐一相同（同值取編號小的）')

# ---------------------------------------------------------------- PLE（GPU 部分）
def t_ple():
    p = L(1) + 'ple.'
    T = 14
    for nb in (1, 4):
        d = tdir('ple')
        nk = wnorm1(d, 'nk', p + 'norm_key.weight'); nq = wnorm1(d, 'nq', p + 'norm_query.weight')
        nc = wnorm1(d, 'nc', p + 'norm_conv.weight'); cw = wsmall(d, 'conv_w', p + 'conv1d.weight').reshape(HCD, 4)
        h = rng.standard_normal((T, HCD)) * 2; key = rng.standard_normal((T, HCD)); val = rng.standard_normal((T, D)) * 0.1
        for n, v in (('h', h), ('key', key), ('val', val)): wr(d, n + '.f32', v)
        T2 = T // nb * nb
        run('ple', d, T2, nb)
        f = lambda v: v.astype(np.float32).astype(np.float64)
        h, key, val = f(h), f(key), f(val)
        cns, ref = [], []
        for t in range(T2):
            hh = h[t].reshape(HC, D)
            gg = (rms(key[t].reshape(HC, D), nk.reshape(HC, D)) * rms(hh, nq.reshape(HC, D))).sum(-1) / np.sqrt(D)
            gg = np.sqrt(np.maximum(np.abs(gg), 1e-6)) * np.sign(gg)
            gated = sig(gg)[:, None] * val[t][None, :]
            cn = rms(gated, nc.reshape(HC, D)).reshape(-1)
            cns.append(cn)
            past = lambda kk: cns[t - kk] if t - kk >= 0 else np.zeros_like(cn)
            o = cw[:, 0] * past(9) + cw[:, 1] * past(6) + cw[:, 2] * past(3) + cw[:, 3] * cn
            ref.append(h[t] + gated.reshape(-1) + silu(o))
        got = rd(d, 'h_out.f32').reshape(-1, HCD)[:T2]
        report('ple', 'GPU gate+conv T=%d nb=%d' % (T2, nb), got - h[:T2], np.stack(ref) - h[:T2], 1e-5, '（比較 h 的增量）')

# ---------------------------------------------------------------- PLE（CPU 查表）+ key / value 投影 + GPU：整段對 float64
def t_plecpu():
    for name in ('per_layer_token_embd.weight', 'synth.per_layer_token_embd_q8.weight'): plecpu1(g, name)
    if A.ple:
        gp = GG(A.ple)
        ple_meta(gp)
        plecpu1(gp, 'per_layer_token_embd.weight', real=True)
# Strata 的 PleHash::init（q4_ple.cpp）由 config 推導的雜湊參數（seed 1234、ngram_vocab_size_base 1e7、vocab 248320、PLE 層序 0）
def strata_ple_params(nheads=16, base=10000000, vocab=248320, seed=1234):
    G, M1, M2, K = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, (1 << 64) - 1
    def sm(v):
        v = (v + G) & K; v = ((v ^ (v >> 30)) * M1) & K; v = ((v ^ (v >> 27)) * M2) & K
        return v ^ (v >> 31)
    hb = max(1, ((1 << 63) - 1) // vocab // 2)
    mult = [2 * (sm((seed + G * (i + 1)) & K) % hb) + 1 for i in range(3)]
    def isp(v):
        if v < 2 or v % 2 == 0: return v == 2
        d = 3
        while d * d <= v:
            if v % d == 0: return False
            d += 2
        return True
    size, p = [], base - 1
    for h in range(nheads):
        p += 1
        while not isp(p): p += 1
        size.append(p)
    return mult, size, [int(x) for x in np.cumsum([0] + size[:-1])]
def ple_meta(gp):
    ARCH = 'qwen4exp'
    mult, size, offs = strata_ple_params()
    ok = (list(gp.kv[ARCH + '.ple.layer_multipliers']) == mult and list(gp.kv[ARCH + '.ple.head_vocab_sizes']) == size and
          list(gp.kv[ARCH + '.ple.head_offsets']) == offs and gp.info('per_layer_token_embd.weight')[1] == (PDIM, sum(size)))
    check('ple_meta', 'PLE GGUF metadata', ok, 'multipliers / head_vocab_sizes / head_offsets / 列數與 Strata PleHash::init 的推導相同')
def plecpu1(gg, name, real=False):
    fn, dims, t, off = gg.info(name)
    assert dims[0] == PDIM and t in (30, 8), (dims, t)
    ARCH = 'qwen4exp'
    mult = gg.kv[ARCH + '.ple.layer_multipliers']; offs = gg.kv[ARCH + '.ple.head_offsets']; size = gg.kv[ARCH + '.ple.head_vocab_sizes']
    EOS = 248044 # config 的 eos_token_id（PLE GGUF 沒有這個 metadata）
    d = tdir('plecpu')
    n = 24
    tok = rng.integers(0, 248320, n)
    tok[5] = EOS; tok[11] = EOS; tok[12] = EOS
    tk = np.concatenate([[EOS, EOS], tok]).astype(np.int32)
    wr(d, 'tk.i32', tk, np.int32)
    with open(os.path.join(d, 'file.txt'), 'w') as fo: fo.write(fn)
    wr(d, 'params.i64', np.array([off, dims[1], EOS] + list(mult) + list(offs) + list(size) + [t, PDIM], np.int64), np.int64)
    run('plecpu', d, 4)
    M = (1 << 64) - 1
    rows = rd(d, 'rows.u64', np.uint64).reshape(n, 16); e = rd(d, 'e.f32').reshape(n, D); ea = rd(d, 'ea.f32').reshape(n, D)
    badr = 0
    Ee = np.zeros((n, D), np.float32)
    for i in range(n):
        # Strata PleHash::rows：sh[s] = 位置 p − s 的 token，若 p − s … p − 1 之間有 EOS 就當成 EOS；mixed 是 uint64，模數無號
        p = i + 2
        sh = []
        for s_ in range(3):
            okc = all(int(tk[q]) != EOS for q in range(p - s_, p))
            sh.append(int(tk[p - s_]) if okc else EOS)
        for h in range(16):
            gi = 2 if h < 8 else 3
            mixed = 0
            for j in range(gi): mixed ^= (sh[j] * mult[j]) & M
            r = mixed % size[h] + offs[h]
            badr += int(rows[i, h]) != r
            Ee[i, h * PDIM:(h + 1) * PDIM] = fwht(gg.rows(name, r, 1)[0].astype(np.float32))
    badv = int((e != Ee).sum()); bada = int((ea != Ee).sum())
    eg = rd(d, 'eg.f32').reshape(n, D)
    tag = '%s type %d' % ('真實表' if real else '合成表', t)
    check('ple_gpu', 'GPU gather %s %d tokens (nb 1…8)' % (tag, n), np.array_equal(eg.view(np.uint32), e.view(np.uint32)),
          'GPU 查表與 CPU 查表逐位元比較：不同 %d 個' % int((eg.view(np.uint32) != e.view(np.uint32)).sum()))
    check('ple_cpu', 'hash+gather+FWHT %s %d tokens' % (tag, n), badr == 0 and badv == 0 and bada == 0,
          '列號不符 %d、值不同 %d（同步）/ %d（非同步 + GPU 等待）；與 numpy 解量化 + FWHT-128 逐位元比較' % (badr, badv, bada))
    if real: return
    # value 投影（S8_K 解量化後捨入成 BF16）用 CPU 查表的 e（已經在旋轉域）
    d2 = tdir('mv_ple')
    W = wq2bf(d2, 'W', L(1) + 'ple.value_proj.weight')
    wr(d2, 'x.f32', e[:4])
    run('mv', d2, 4, W.shape[0], W.shape[1])
    report('bf16_mv', 'ple value_proj %d×%d on e' % W.shape, rd(d2, 'y.f32').reshape(4, -1), Ee[:4].astype(np.float64) @ W.T, 1e-5)


# ---------------------------------------------------------------- 推測解碼的延後寫回：與逐 token 逐位元相同
SCHED = [(8, 1, 4, 1), (8, 3, 4, 2), (8, 8, 8, 8), (5, 5, 3, 1), (2, 1, 1, 1), (8, 7, 6, 4)]
def t_gdnspec():
    d = tdir('gdnspec')
    gdn_w(d)
    T = 17
    for n, w in (('qkv', QKV), ('a', VH), ('b', VH), ('z', LZ)): wr(d, n + '.f32', rng.standard_normal((T, w)))
    for n1, k1, n2, k2 in SCHED:
        run('gdnspec', d, n1, k1, n2, k2)
        Ag = rd(d, 'A_gy.f32').reshape(-1, LZ); Bg = rd(d, 'B_gy.f32').reshape(-1, LZ)
        acc = np.concatenate([Ag[:k1], Ag[n1:n1 + k2], Ag[n1 + n2:]]) # 推測那邊被接受的 token 的輸出
        ok = bitsame(acc, Bg) and bitsame(rd(d, 'A_S.f32'), rd(d, 'B_S.f32')) and bitsame(rd(d, 'A_conv.f32'), rd(d, 'B_conv.f32'))
        check('gdn_spec', 'verify %d→accept %d, %d→%d, decode' % (n1, k1, n2, k2), ok,
              '接受的輸出、S、conv 狀態與逐 token 逐位元相同' if ok else 'gy 差 %.3g、S 差 %.3g' % (
                  np.abs(acc - Bg).max(), np.abs(rd(d, 'A_S.f32') - rd(d, 'B_S.f32')).max()))
def t_plespec():
    p = L(1) + 'ple.'
    d = tdir('plespec')
    wnorm1(d, 'nk', p + 'norm_key.weight'); wnorm1(d, 'nq', p + 'norm_query.weight')
    wnorm1(d, 'nc', p + 'norm_conv.weight'); wsmall(d, 'conv_w', p + 'conv1d.weight')
    T = 17
    wr(d, 'h.f32', rng.standard_normal((T, HCD)) * 2); wr(d, 'key.f32', rng.standard_normal((T, HCD))); wr(d, 'val.f32', rng.standard_normal((T, D)) * 0.1)
    for n1, k1, n2, k2 in SCHED:
        run('plespec', d, n1, k1, n2, k2)
        Ah = rd(d, 'A_h.f32').reshape(-1, HCD); Bh = rd(d, 'B_h.f32').reshape(-1, HCD)
        acc = np.concatenate([Ah[:k1], Ah[n1:n1 + k2], Ah[n1 + n2:]])
        ok = bitsame(acc, Bh) and bitsame(rd(d, 'A_st.f32'), rd(d, 'B_st.f32'))
        check('ple_spec', 'verify %d→accept %d, %d→%d, decode' % (n1, k1, n2, k2), ok,
              '接受的 h、conv 狀態與逐 token 逐位元相同' if ok else 'h 差 %.3g' % np.abs(acc - Bh).max())
# 接受判定：CPU 的演算法（qwental qw_engine_spec_accept）照抄成 python
def rng_next(x):
    M = (1 << 64) - 1
    x = (x + 0x9e3779b97f4a7c15) & M
    z = x
    z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & M
    z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & M
    return x, z ^ (z >> 31)
def rng_unif(x):
    x, z = rng_next(x)
    return x, (z >> 11) * (1.0 / 9007199254740992.0)
def cpu_accept(lg, dr, T, top_p, top_k, r):
    nd = len(dr)
    am = [int(np.argmax(l)) for l in lg]
    if T <= 0:
        j = 0
        while j < nd and am[j] == dr[j]: j += 1
        return j, am[j], r
    k = top_k if 0 < top_k < 256 else 256
    def dist(l):
        ids = np.argsort(-l, kind='stable')[:k]
        mx = l[ids[0]]
        p = np.exp(((l[ids] - mx) / np.float32(T)).astype(np.float32)).astype(np.float32)
        s = float(np.sum(p.astype(np.float64)))
        p = (p.astype(np.float64) / s).astype(np.float32)
        keep = len(p); c = 0.0
        for i in range(len(p)):
            c += float(p[i])
            if 0 < top_p < 1 and c >= top_p: keep = i + 1; break
        s2 = float(np.sum(p[:keep].astype(np.float64)))
        return ids[:keep], (p[:keep].astype(np.float64) / s2).astype(np.float32)
    def draw(ids, p, r, ex):
        tot = sum(float(q) for i, q in zip(ids, p) if i != ex)
        if tot <= 0: return int(ids[0]), r
        r, u = rng_unif(r); u *= tot
        for i, q in zip(ids, p):
            if i == ex: continue
            u -= float(q)
            if u <= 0: return int(i), r
        for i in ids[::-1]:
            if i != ex: return int(i), r
        return int(ids[0]), r
    j = 0
    while True:
        ids, p = dist(lg[j])
        if j == nd: nx, r = draw(ids, p, r, -1); break
        pd = float(p[list(ids).index(dr[j])]) if dr[j] in ids else 0.0
        r, u = rng_unif(r)
        if u < pd: j += 1; continue
        nx, r = draw(ids, p, r, dr[j]); break
    return j, nx, r
def t_spec():
    n = 248320
    cases = [(4, 0.0, 1.0, 0, 0), (4, 0.0, 1.0, 0, 2), (7, 0.0, 1.0, 0, 7), (4, 0.8, 0.95, 20, 0), (6, 1.0, 1.0, 0, 0),
             (3, 0.6, 0.9, 256, 0), (7, 1.0, 0.95, 50, 0)]
    for ci, (nd, T, tp, tk, nmatch) in enumerate(cases):
        d = tdir('spec')
        lg = (rng.standard_normal((nd + 1, n)) * 2).astype(np.float32)
        hot = rng.integers(0, n, (nd + 1, 3))
        for t in range(nd + 1): lg[t, hot[t]] += np.float32([16, 15.6, 15.2]) # 幾個高機率的候選（取樣時接受率不太低）
        am = [int(np.argmax(l)) for l in lg]
        dr = [am[t] if t < nmatch or (T > 0 and rng.random() < 0.6) else int(hot[t, 1]) for t in range(nd)]
        r0 = int(rng.integers(0, 1 << 62))
        wr(d, 'logits.f32', lg); wr(d, 'draft.i32', np.array(dr), np.int32); wr(d, 'gen.f32', np.array([T, tp, tk], np.float32))
        wr(d, 'rng.u64', np.array([r0], np.uint64), np.uint64); wr(d, 'pos.i32', np.array([100], np.int32), np.int32)
        run('spec', d, nd, n)
        res = rd(d, 'res.i32', np.int32); ro = int(rd(d, 'rng_out.u64', np.uint64)[0])
        j, nx, r1 = cpu_accept(lg, dr, T, tp, tk, r0)
        ok = res[0] == j and res[1] == nx and res[2] == j + 1 and res[3] == 1 and res[4] == 100 + j + 1 and res[5] == nx and (T <= 0 or ro == r1)
        check('spec_accept', 'nd=%d T=%g top_p=%g top_k=%d' % (nd, T, tp, tk), ok,
              'GPU j=%d nx=%d、CPU 演算法 j=%d nx=%d；J / par / pos / hist / rng 也相同' % (res[0], res[1], j, nx) if ok else
              'GPU %s rng %x、CPU j=%d nx=%d rng %x' % (list(res), ro, j, nx, r1))

TESTS = dict(mv=t_mv, rmsnorm=t_rmsnorm, fwht=t_fwht, embed=t_embed, hc=t_hc, hcmid=t_hcmid, hcmix=t_hcmix, hcg=t_hcg, gdn=t_gdn, attn=t_attn, router=t_router, lm=t_lm, ple=t_ple, plecpu=t_plecpu, gdnspec=t_gdnspec, plespec=t_plespec, spec=t_spec)
for name in (A.ops or list(TESTS)):
    print('==', name)
    TESTS[name]()
with open(os.path.join(A.dir, 'results.json'), 'w') as f: json.dump(RES, f, indent=1)
print('全部通過' if OK else '有不通過的項目')
sys.exit(0 if OK else 1)
