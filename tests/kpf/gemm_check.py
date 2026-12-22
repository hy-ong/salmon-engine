# kpf GEMM 的 numpy 參考測試（float64）：GGUF 的真實權重，activation 用 golden trace 的殘差（K = 2560）或重尾合成值，
# 跑 gemm_run，與 X·Wᵀ（float64，W = GG.rows 的精確解碼）比對，印出誤差表。
# 用法：python -I tests/kpf/gemm_check.py --run build/kpf_gemm_run --gguf <gguf 目錄> --refs <refs 目錄> --dir <暫存> [組…]
#   組：types（每個型別、奇數 T / N，F16）、modes（累加、列距、gate+up）、lp（低精度格式的正確性）、prec（精度研究表）
# GPU 的部分用 flock 跑（--lock），numpy 不佔鎖。
import argparse, json, os, subprocess, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'kops'))
from ggidx import GG

ap = argparse.ArgumentParser()
ap.add_argument('--run', required=True)
ap.add_argument('--gguf', required=True)
ap.add_argument('--refs', default='')
ap.add_argument('--dir', required=True)
ap.add_argument('--lock', default=os.path.expanduser('~/salmon-engine-gpu.lock'))
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--json', default='')
ap.add_argument('groups', nargs='*')
A = ap.parse_args()
g = GG(A.gguf)
rng = np.random.default_rng(A.seed)
FMT = {'f16': 0, 'i8': 1, 'e4m3': 2, 'nvf4': 3, 'mxf4': 4, 'f16s': 5} # f16s：F16 + FP16 影子
RES = []
OK = True

def tdir(name):
    d = os.path.join(A.dir, name)
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d): os.remove(os.path.join(d, f))
    return d
def wr(d, name, a, dt=np.float32): np.ascontiguousarray(a, dtype=dt).tofile(os.path.join(d, name))
def rd(d, name, dt=np.float32): return np.fromfile(os.path.join(d, name), dt)
def run(*args):
    cmd = ['flock', A.lock, 'timeout', '600', A.run] + [str(x) for x in args]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode: print(r.stdout, r.stderr); raise SystemExit('gemm_run %s 失敗' % args[0])

def report(grp, case, got, ref, tol_max, tol_rms):
    global OK
    got = np.asarray(got, np.float64); ref = np.asarray(ref, np.float64)
    a = float(np.abs(got - ref).max()); m = float(np.abs(ref).max()) or 1.0
    rms = float(np.sqrt(((got - ref) ** 2).mean() / max((ref ** 2).mean(), 1e-300)))
    bad = not (a / m <= tol_max and rms <= tol_rms)
    OK &= not bad
    RES.append(dict(grp=grp, case=case, max_abs=a, max_rel=a / m, rms_rel=rms, ok=not bad))
    print('  %-6s %-46s max|Δ| %.3e  max|Δ|/max|ref| %.3e  rms %.3e%s' % (grp, case, a, a / m, rms, '' if not bad else '  ← 超出'))
    return rms

# ---------------------------------------------------------------- activation
_REAL = None
def real_rows():
    """golden trace 的 HC 殘差（3 個位置 × 48 層 × 4 流），每層用 hc_attn_norm 做 RMSNorm（10240）後切成 4 列 2560"""
    global _REAL
    if _REAL is None:
        rows = []
        for pos in ('pos0', 'pos27', 'pos28'):
            h = np.fromfile(os.path.join(A.refs, 'p1_zh/trace', pos, 'resid_in.bin'), np.float32).reshape(48, 4 * 2560).astype(np.float64)
            for l in range(48):
                w = g.rows('blk.%d.hc_attn_norm.weight' % l).reshape(-1)
                v = h[l] / np.sqrt((h[l] ** 2).mean() + 1e-6) * w
                rows.append(v.reshape(4, 2560))
        _REAL = np.concatenate(rows, 0)
    return _REAL
def synth(T, K):
    """重尾合成：每通道 log-normal 尺度、1% 的離群通道 ×(10…30)、t 分布（df 4）"""
    c = np.exp(rng.normal(0, 0.5, K))
    o = rng.choice(K, max(1, K // 100), replace=False); c[o] *= rng.uniform(10, 30, o.size)
    x = rng.standard_t(4, (T, K)) * c
    return x / np.sqrt((x ** 2).mean())
def act(T, K, kind):
    if kind == 'real' and K == 2560 and A.refs:
        R = real_rows()
        idx = rng.integers(0, R.shape[0], T)
        x = R[idx] * (1 + 0.05 * rng.standard_normal((T, K))) # 重複取列時加一點擾動
    else: x = synth(T, K)
    return x.astype(np.float32).astype(np.float64)


# ---------------------------------------------------------------- 低精度的 numpy 模擬（與 gemm_prep.cu 的 qrow 同一套算法，FP32 運算）
def f32(a): return np.asarray(a, np.float32)
def e4m3(v):
    """FP32 → e4m3（就近偶數、飽和 448）→ float64"""
    v = np.asarray(v, np.float64); a = np.minimum(np.abs(v), 448.0)
    e = np.floor(np.log2(np.maximum(a, 2.0 ** -20))); e = np.maximum(e, -6)
    st = 2.0 ** (e - 3)
    return np.sign(v) * np.minimum(np.round(a / st) * st, 448.0)
E2 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
def e2m1(v):
    a = np.abs(v)
    m = np.select([a < .25, a < .75, a < 1.25, a < 1.75, a < 2.5, a < 3.5, a < 5.0], [0, 1, 2, 3, 4, 5, 6], 7)
    return np.sign(v) * E2[m]
def emu(x, fmt):
    """每列量化後的值（float64），與 kernel 的表示相同"""
    x = f32(x); R, K = x.shape
    amax = np.abs(x).max(1, keepdims=True)
    if fmt == 'f16': return np.clip(x, -65504, 65504).astype(np.float16).astype(np.float64)
    if fmt in ('i8', 'e4m3'):
        sc = np.where(amax > 0, amax / f32(127 if fmt == 'i8' else 448), f32(1)).astype(np.float32)
        inv = (f32(1) / sc).astype(np.float32); v = (x * inv).astype(np.float32)
        q = np.clip(np.rint(v), -127, 127) if fmt == 'i8' else e4m3(v)
        return q * sc.astype(np.float64)
    if fmt == 'nvf4':
        gs = np.where(amax > 0, amax / f32(6 * 448), f32(1)).astype(np.float32)
        b = x.reshape(R, K // 16, 16); bm = np.abs(b).max(2, keepdims=True)
        sq = (e4m3((bm / f32(6)).astype(np.float32) / gs[:, :, None]).astype(np.float32) * gs[:, :, None]).astype(np.float32)
        inv = np.where(sq > 0, f32(1) / np.where(sq > 0, sq, 1), 0).astype(np.float32)
        return (e2m1((b * inv).astype(np.float32)) * sq).reshape(R, K)
    if fmt == 'mxf4':
        b = x.reshape(R, K // 32, 32).astype(np.float64); bm = np.abs(b).max(2, keepdims=True)
        e = np.where(bm > 0, np.ceil(np.log2(np.where(bm > 0, bm, 1) / 6)), 0)
        e = np.where((bm > 0) & (6 * 2.0 ** (e - 1) >= bm), e - 1, e); e = np.clip(e, -126, 127)
        return (e2m1(b * 2.0 ** -e) * 2.0 ** e).reshape(R, K)

def wraw(name, n):
    raw, rb = g.raw(name, 0, n)
    return raw, g.info(name)[2], g.info(name)[1][0]

# ---------------------------------------------------------------- 單一 GEMM
WCACHE = {}
def wfull(name, n):
    k = (name, n)
    if k not in WCACHE: WCACHE[k] = g.rows(name, 0, n)
    return WCACHE[k]
def gemm_case(grp, name, N, T, fmt='f16', mode=0, ldy=None, kind='real', tol=(5e-3, 2e-3), raw=None, W=None, emu_check=True):
    if raw is None: raw, typ, K = wraw(name, N)
    else: raw, typ, K = raw
    if W is None: W = wfull(name, N)
    ldy = ldy or N
    d = tdir('g')
    x = act(T, K, kind)
    wr(d, 'x.f32', x); raw.tofile(os.path.join(d, 'W.raw'))
    ref = x @ W.T
    y0 = None
    if mode == 1:
        y0 = rng.standard_normal((T, ldy)).astype(np.float32); wr(d, 'y0.f32', y0)
        ref = ref + y0[:, :N]
    run('gemm', d, FMT[fmt], typ, N, K, T, mode, ldy)
    y = rd(d, 'y.f32').reshape(T, ldy)
    if fmt not in ('f16', 'f16s') and emu_check:
        em = emu(x, fmt) @ emu(W, fmt).T + (y0[:, :N] if mode == 1 else 0)
        report(grp + '/emu', '%s %s N=%d T=%d（kernel vs numpy 模擬）' % (name.replace('.weight', ''), fmt, N, T), y[:, :N], em, 2e-3, 1e-4)
    if mode == 1 and ldy > N: # 列距之外的欄位不能動
        check_pad = np.array_equal(y[:, N:], y0[:, N:])
        if not check_pad: print('    ← 列距外的值被改了'); global OK; OK = False
    return report(grp, '%s %s N=%d K=%d T=%d%s' % (name.replace('.weight', ''), fmt, N, K, T, ' mode=%d ldy=%d' % (mode, ldy) if mode or ldy != N else ''),
                  y[:, :N], ref, *tol)

# ---------------------------------------------------------------- 組
TYPES = [ # (張量, 測試用的 N)
    ('blk.0.attn_qkv.weight', 10240),      # Q6_K
    ('blk.0.attn_gate.weight', 6144),      # Q4_K
    ('blk.1.attn_qkv.weight', 2048),       # Q5_K
    ('blk.0.ssm_out.weight', 2560),        # Q8_0（K = 6144）
    ('blk.3.attn_q.weight', 4096),         # IQ4_XS
    ('blk.0.ffn_down_shexp.weight', 2560), # Q8_0（K = 640）
    ('blk.0.ssm_alpha.weight', 48),        # BF16 N = 48
    ('blk.3.indexer.k_proj.weight', 128),  # BF16 N = 128
    ('blk.0.hc_attn_down.weight', 320),    # BF16 K = 10240 N = 320
    ('blk.0.hc_attn_up.weight', 2048),     # BF16 K = 320
    ('blk.1.ple_value.weight', 2560),      # BF16
    ('blk.0.ffn_gate_exps.weight', 640),   # IQ3_XXS（第 0 個 expert）
    ('blk.0.ffn_down_exps.weight', 2560),  # IQ4_NL（K = 640）
    ('blk.1.ffn_gate_exps.weight', 640),   # IQ2_S
    ('blk.1.ffn_down_exps.weight', 2560),  # Q2_0（K = 640）
    ('blk.17.ffn_gate_exps.weight', 640),  # IQ3_S
    ('output.weight', 1000),               # Q6_K lm_head（前 1000 列）
]
def router_raw():
    a, _ = g.raw('blk.0.ffn_gate_inp.weight'); b, _ = g.raw('blk.0.ffn_gate_inp_shexp.weight')
    W = np.concatenate([g.rows('blk.0.ffn_gate_inp.weight'), g.rows('blk.0.ffn_gate_inp_shexp.weight')], 0)
    return (np.concatenate([a, b]), 30, 2560), W

def g_types():
    print('== 型別 × T（F16 基準；tol max 5e-3 rms 2e-3：FP16 的 X 與權重捨入 ≈ 2⁻¹¹）')
    seen = set()
    for name, N in TYPES:
        if name not in g.t: continue
        typ = g.info(name)[2]
        Ts = (1, 7, 100, 513) if (typ, name) not in seen else (100,)
        seen.add((typ, name))
        for T in Ts: gemm_case('types', name, N, T)
    raw, W = router_raw()
    for T in (1, 100, 513): gemm_case('types', 'router(gate_inp+shexp)', 513, T, raw=raw, W=W)

def g_modes():
    print('== 模式（累加、列距、gate+up）')
    gemm_case('modes', 'blk.0.attn_gate.weight', 640, 100, mode=1, ldy=1000)
    gemm_case('modes', 'blk.0.ssm_alpha.weight', 48, 7, mode=1, ldy=53)
    gemm_case('modes', 'blk.0.attn_qkv.weight', 1024, 513, mode=0, ldy=1027)
    for fmt in ('f16', 'f16s', 'i8', 'e4m3', 'nvf4', 'mxf4'):
        for T in (7, 513):
            d = tdir('gu')
            rg, tg, K = wraw('blk.0.ffn_gate_shexp.weight', 640); ru, tu, _ = wraw('blk.0.ffn_up_shexp.weight', 640)
            x = act(T, K, 'real')
            wr(d, 'x.f32', x); rg.tofile(os.path.join(d, 'Wg.raw')); ru.tofile(os.path.join(d, 'Wu.raw'))
            G = x @ wfull('blk.0.ffn_gate_shexp.weight', 640).T; U = x @ wfull('blk.0.ffn_up_shexp.weight', 640).T
            ref = G / (1 + np.exp(-G)) * U
            run('gateup', d, FMT[fmt], tg, tu, 640, K, T)
            tol = TOL[fmt]
            report('modes', 'gateup shexp(blk.0) %s T=%d' % (fmt, T), rd(d, 'H.f32').reshape(T, 640), ref, tol[0] * 2, tol[1] * 2)

TOL = {'f16': (5e-3, 2e-3), 'f16s': (5e-3, 2e-3), 'i8': (0.3, 0.15), 'e4m3': (0.3, 0.15), 'nvf4': (0.5, 0.3), 'mxf4': (0.5, 0.3)}
def g_lp():
    print('== 低精度格式（影子在 GPU 上轉；tol 是健全性上限，精度數字見 prec）')
    for fmt in ('f16s', 'i8', 'e4m3', 'nvf4', 'mxf4'):
        for name, N, T in (('blk.0.attn_qkv.weight', 1024, 1), ('blk.0.attn_qkv.weight', 1000, 513), ('blk.0.ssm_out.weight', 2560, 100),
                           ('blk.3.attn_q.weight', 1024, 7), ('blk.0.ffn_down_shexp.weight', 2560, 100), ('blk.0.ssm_alpha.weight', 48, 100),
                           ('blk.0.hc_attn_down.weight', 320, 100)):
            gemm_case('lp', name, N, T, fmt=fmt, tol=TOL[fmt])
        raw, W = router_raw()
        gemm_case('lp', 'router(gate_inp+shexp)', 513, 100, fmt=fmt, raw=raw, W=W, tol=TOL[fmt])

PREC = [ # 精度研究：實際形狀（N 全部；lm_head 取前 8192 列）
    ('blk.0.attn_qkv.weight', None), ('blk.0.attn_gate.weight', None), ('blk.1.attn_qkv.weight', None), ('blk.0.ssm_out.weight', None),
    ('blk.3.attn_q.weight', None), ('blk.3.attn_k.weight', None), ('blk.3.attn_output.weight', None), ('blk.3.indexer.q_proj.weight', None),
    ('blk.0.ffn_gate_shexp.weight', None), ('blk.0.ffn_up_shexp.weight', None), ('blk.0.ffn_down_shexp.weight', None),
    ('blk.1.ple_key.weight', None), ('blk.0.hc_attn_down.weight', None), ('output.weight', 8192),
]
def g_prec():
    print('== 精度研究：rel-RMS(Y) vs float64（T = 256；real = golden trace 殘差 + RMSNorm，synth = 重尾合成）')
    rows = []
    for name, N in PREC:
        dims = g.info(name)[1]; N = N or dims[1]; K = dims[0]
        for kind in ('real', 'synth'):
            if kind == 'real' and K != 2560: continue
            r = {'name': name, 'type': g.info(name)[2], 'K': K, 'N': N, 'kind': kind}
            for fmt in FMT:
                if fmt == 'f16s' or (fmt in ('nvf4', 'mxf4') and K % 128): r[fmt] = None; continue
                r[fmt] = gemm_case('prec', name, N, 256, fmt=fmt, kind=kind, tol=(1, 1), emu_check=False)
            # 只量化 activation、權重保持 GGUF 精確值（＝「現場把 GGUF 整數子區塊餵給 s8 / e4m3 mma」的誤差下限），numpy 算
            x = act(256, K, kind); W = wfull(name, N); ref = x @ W.T
            for f in ('i8', 'e4m3'):
                y = emu(x, f) @ W.T
                r[f + '_a'] = float(np.sqrt(((y - ref) ** 2).mean() / (ref ** 2).mean()))
            rows.append(r)
    cols = list(FMT) + ['i8_a', 'e4m3_a']
    print('\n  %-34s %4s %6s %7s %5s | %s' % ('tensor', 'type', 'K', 'N', 'act', ' '.join('%9s' % c for c in cols)))
    for r in rows:
        print('  %-34s %4d %6d %7d %5s | %s' % (r['name'].replace('.weight', ''), r['type'], r['K'], r['N'], r['kind'],
              ' '.join('%9.2e' % r[f] if r[f] is not None else '%9s' % '-' for f in cols)))
    return rows


BENCH = [ # (名稱, 張量)：量測用的實際形狀
    ('qkv_q6k', 'blk.0.attn_qkv.weight'), ('qkv_q5k', 'blk.1.attn_qkv.weight'), ('z_q4k', 'blk.0.attn_gate.weight'),
    ('z_q6k', 'blk.1.attn_gate.weight'), ('ssm_out_q8', 'blk.0.ssm_out.weight'), ('attn_q_iq4xs', 'blk.3.attn_q.weight'),
    ('attn_k_q6k', 'blk.3.attn_k.weight'), ('attn_out_q8', 'blk.3.attn_output.weight'), ('idx_q_bf16', 'blk.3.indexer.q_proj.weight'),
    ('idx_k_bf16', 'blk.3.indexer.k_proj.weight'), ('sh_gate_q4k', 'blk.0.ffn_gate_shexp.weight'), ('sh_up_iq4xs', 'blk.0.ffn_up_shexp.weight'),
    ('sh_down_q8', 'blk.0.ffn_down_shexp.weight'), ('ple_key_bf16', 'blk.1.ple_key.weight'), ('ple_val_bf16', 'blk.1.ple_value.weight'),
    ('alpha_bf16', 'blk.0.ssm_alpha.weight'), ('hc_down_bf16', 'blk.0.hc_attn_down.weight'), ('lm_head_q6k', 'output.weight'),
]
def g_benchprep():
    """量測用：原始權重檔與 spec（給 gemm_bench）"""
    d = A.dir; os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, 'spec.txt'), 'w') as f:
        for nm, t in BENCH:
            raw, _ = g.raw(t); fn = os.path.join(d, nm + '.raw'); raw.tofile(fn)
            dims = g.info(t)[1]
            f.write('%s %d %d %d %s\n' % (nm, g.info(t)[2], dims[1], dims[0], os.path.abspath(fn)))
        raw, _ = router_raw(); fn = os.path.join(d, 'router_bf16.raw'); raw[0].tofile(fn)
        f.write('router_bf16 30 513 2560 %s\n' % os.path.abspath(fn))
    print('spec →', os.path.join(d, 'spec.txt'))

def shadow_table():
    """全部 dense 權重（48 層 + lm_head）的影子大小（GB），每種格式"""
    vb = {'i8': 1.0, 'e4m3': 1.0, 'nvf4': 0.5 + 1 / 16, 'mxf4': 0.5 + 1 / 32}
    cats = {}
    for nm, (fn, dims, t, off) in g.t.items():
        if len(dims) != 2 or not nm.endswith('.weight'): continue
        if any(x in nm for x in ('_exps', 'token_embd', 'inject', 'hc_')): continue
        c = 'lm_head' if nm == 'output.weight' else 'dense'
        K, N = dims
        e = cats.setdefault(c, {'n': 0, 'params': 0, 'gguf': 0})
        e['n'] += 1; e['params'] += K * N
        from ggidx import BLK
        qb, bb = BLK[t]; e['gguf'] += N * (K // qb * bb)
    hc = sum(int(np.prod(d[1])) for n_, d in g.t.items() if 'hc_' in n_ and n_.endswith(('_down.weight', '_up.weight')))
    print('== 影子權重大小（GB）：每列 scale 4 B 另計（可忽略）')
    for c, e in cats.items():
        print('  %-8s %4d 個矩陣  %.3f G 參數  GGUF %.2f GB | ' % (c, e['n'], e['params'] / 1e9, e['gguf'] / 1e9) +
              '  '.join('%s %.2f' % (f, e['params'] * v / 1e9) for f, v in vb.items()) + '  | FP16 %.2f' % (e['params'] * 2 / 1e9))
    print('  （hc_* mix BF16 另有 %.3f G 參數，未計入）' % (hc / 1e9))

PREC_ROWS = None
for grp in A.groups or ['types', 'modes', 'lp']:
    t0 = time.time()
    if grp == 'prec': PREC_ROWS = g_prec()
    elif grp == 'shadow': shadow_table()
    else: globals()['g_' + grp]()
    print('   (%s：%.0f s)' % (grp, time.time() - t0))
if A.json:
    json.dump(dict(res=RES, prec=PREC_ROWS), open(A.json, 'w'), indent=1)
print('全部通過' if OK else '有失敗')
sys.exit(0 if OK else 1)
