#!/usr/bin/env python3
"""kvis：vision encoder 的正確性檢查（需要 numpy；GPU 部分用 build/kvis_run）。

  kernels  合成資料，每個 kernel 兩項：
           實作：對「數值定義」（kvis.h：hi / lo 輸入、三項乘積、線上 softmax 的分塊）在 float64 的模擬，誤差 ≤ 10 × numpy float32 的誤差 → PASS
           精度：對真正數學的 float64 參考（列出與 numpy float32 的比；這一項的門檻在整條路線：hf）
  hf       整條 encoder 對 VA 的 HF float64 傾印（~/salmon-engine-va/ref/<img>/）：每層（有 block*_f64 的圖）與 merger 輸出；
           同一張圖重複編碼逐位元相同；負對照（patch 順序打亂、h/w 對調、不套 RoPE、位置表不插值、merger 用 tanh GELU、只用一半 patch 權重）必須失敗

  python3 tests/kvis/kvis_check.py kernels --run build/kvis_run --dir TMP
  python3 tests/kvis/kvis_check.py hf --run build/kvis_run --dir TMP --vis models/qwen4-ultra/Qwen4-35B-A3B-Vision.strata --img IMAGE --ref ~/salmon-engine-va/ref
判定（相對 L2）：kernels 的實作項 ≤ 10 × numpy float32 對 float64；hf ≤ 10 × HF float32 對 HF float64；負對照的誤差要 > 10 × 門檻。
"""
import argparse, json, math, os, subprocess, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["kernels", "hf"])
ap.add_argument("--run", required=True)
ap.add_argument("--dir", required=True)
ap.add_argument("--vis")
ap.add_argument("--img")
ap.add_argument("--ref")
ap.add_argument("--only", default="")
args = ap.parse_args()
os.makedirs(args.dir, exist_ok=True)
D = args.dir
FAIL = []


def bf16(x):  # float → BF16 位元（RN-even）
    u = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


def f_bf16(b):
    return (b.astype(np.uint32) << 16).view(np.float32)


def put(name, a):
    a.tofile(os.path.join(D, name))


def get(name, dt, shape):
    return np.fromfile(os.path.join(D, name), dtype=dt).reshape(shape)


def hilo(nh, nl, shape):
    return f_bf16(get(nh, np.uint16, shape)).astype(np.float64) + f_bf16(get(nl, np.uint16, shape)).astype(np.float64)


def run(*a, env=None):
    e = dict(os.environ)
    if env:
        e.update(env)
    r = subprocess.run([args.run] + [str(x) for x in a], capture_output=True, text=True, env=e)
    if r.returncode:
        print(r.stdout, r.stderr)
        raise SystemExit(f"kvis_run {a[0]} 失敗 rc={r.returncode}")
    return r.stdout


def rel(a, ref):
    a, ref = np.asarray(a, np.float64), np.asarray(ref, np.float64)
    return float(np.linalg.norm(a - ref) / max(np.linalg.norm(ref), 1e-300))


def cos(a, ref):
    a, ref = np.asarray(a, np.float64).ravel(), np.asarray(ref, np.float64).ravel()
    return float(a @ ref / (np.linalg.norm(a) * np.linalg.norm(ref)))


def hl(x):  # FP32 值 → hi + lo（kvis 的 activation 表示），float64
    x32 = np.asarray(x, np.float32)
    h = f_bf16(bf16(x32))
    return h.astype(np.float64) + f_bf16(bf16((x32 - h).astype(np.float32))).astype(np.float64)


def judge2(name, got, emu, true64, b32d, b32, hlout=False):
    """實作：got 對「定義」的 float64 模擬 emu ≤ 10 × 基準；基準 = numpy float32 照同樣的輸入（hi + lo 之後的值）算的結果對 emu 的誤差，
    輸出是 hi / lo 兩個平面時（hlout）基準也經過同樣的 hi / lo（FP32 值差一點就會讓 lo 的捨入跳一格 2⁻¹⁷，兩邊同樣對待）。
    精度：got 對真正數學的 float64（true64），與 numpy float32（b32，原始輸入）對 true64 的比，只列出"""
    eb = rel(hl(b32d) if hlout else b32d, emu)
    e32 = rel(b32, true64)
    ei, ea = rel(got, emu), rel(got, true64)
    ok = ei <= 10 * eb
    print(f"  {'PASS' if ok else 'FAIL'} {name}: 實作 {ei:.2e}（fp32 基準 {eb:.2e}，比 {ei / eb:.2f}）｜精度 {ea:.2e}（numpy fp32 {e32:.2e}，比 {ea / e32:.1f}）cos {cos(got, true64):.12f}")
    if not ok:
        FAIL.append(name)


def judge(name, got, ref, base, k=10.0):
    e, eb = rel(got, ref), rel(base, ref)
    mx = float(np.max(np.abs(np.asarray(got, np.float64) - ref)))
    ok = e <= k * eb
    print(f"  {'PASS' if ok else 'FAIL'} {name}: rel_l2 {e:.3e}（fp32 基準 {eb:.3e}，比 {e / eb:.2f}）max_abs {mx:.3e} cos {cos(got, ref):.12f}")
    if not ok:
        FAIL.append(name)
    return e


erf = np.vectorize(math.erf)


def gelu_t64(x):
    return 0.5 * x * (1 + np.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x ** 3)))


def gelu_e64(x):
    return 0.5 * x * (1 + erf(x / math.sqrt(2)))


def gelu_t32(x):
    x = x.astype(np.float32)
    return (np.float32(0.5) * x * (np.float32(1) + np.tanh(np.float32(0.7978845608028654) * (x + np.float32(0.044715) * x * x * x)))).astype(np.float32)


def gelu_e32(x):
    x = x.astype(np.float32)
    return (np.float32(0.5) * x * (np.float32(1) + erf(x / np.float32(math.sqrt(2))).astype(np.float32))).astype(np.float32)


def patch_rc(Np, gh, gw):
    m = np.arange(Np)
    b, q, bw = m >> 2, m & 3, gw >> 1
    return (b // bw) * 2 + (q >> 1), (b % bw) * 2 + (q & 1)


def pos_interp64(pos, gh, gw):  # HF get_vision_interpolation_indices_and_weights（float64 版）
    S = 48
    r, c = patch_rc(gh * gw, gh, gw)
    sh = r * (S - 1) / max(gh - 1, 1)
    sw = c * (S - 1) / max(gw - 1, 1)
    fh, fw = np.floor(sh), np.floor(sw)
    out = np.zeros((gh * gw, pos.shape[1]))
    for i in range(2):
        for j in range(2):
            th = np.clip(fh + i, 0, S - 1).astype(int)
            tw = np.clip(fw + j, 0, S - 1).astype(int)
            w = np.clip(1 - np.abs(sh - fh - i), 0, None) * np.clip(1 - np.abs(sw - fw - j), 0, None)
            out += pos[th * S + tw] * w[:, None]
    return out


def pos_interp32(pos, gh, gw):
    S = 48
    r, c = patch_rc(gh * gw, gh, gw)
    sh = (r * (S - 1)).astype(np.float32) / np.float32(max(gh - 1, 1))
    sw = (c * (S - 1)).astype(np.float32) / np.float32(max(gw - 1, 1))
    fh, fw = np.floor(sh), np.floor(sw)
    out = np.zeros((gh * gw, pos.shape[1]), np.float32)
    for i in range(2):
        for j in range(2):
            th = np.clip(fh + i, 0, S - 1).astype(int)
            tw = np.clip(fw + j, 0, S - 1).astype(int)
            w = (np.clip(np.float32(1) - np.abs(sh - fh - np.float32(i)), 0, None) * np.clip(np.float32(1) - np.abs(sw - fw - np.float32(j)), 0, None)).astype(np.float32)
            out += pos[th * S + tw].astype(np.float32) * w[:, None]
    return out


# ------------------------------------------------------------------ kernels
def t_gemm(rng, name, M, N, K, ep, apatch=0, cfg=0, gh=0, gw=0, ascale=1.0):
    Kp = 768 if apatch else K
    A = (rng.standard_normal((M, Kp)) * ascale).astype(np.float32)
    Wb = bf16(rng.standard_normal((N, K)) * (1 / math.sqrt(K)))
    bb = bf16(rng.standard_normal(N) * 0.1)
    put("A.f32", A), put("W.bf16", Wb), put("b.bf16", bb)
    W = f_bf16(Wb).astype(np.float64)
    b = f_bf16(bb).astype(np.float64)
    dup = lambda X: X if not apatch else np.concatenate([X.reshape(M, 3, 1, 256)] * 2, axis=2).reshape(M, 1536)
    Ak = dup(A)
    y64 = Ak.astype(np.float64) @ W.T + b
    ye = dup(hl(A)) @ W.T + b  # 定義：A 用 hi + lo
    y32 = (Ak @ f_bf16(Wb).T + f_bf16(bb)).astype(np.float32)
    y32d = (dup(hl(A).astype(np.float32)) @ f_bf16(Wb).T + f_bf16(bb)).astype(np.float32)
    extra = []
    if ep == 1:
        Y0 = rng.standard_normal((M, N)).astype(np.float32)
        put("Y0.f32", Y0)
        y64 = y64 + Y0
        ye = ye + Y0
        y32 = (y32 + Y0).astype(np.float32)
        y32d = (y32d + Y0).astype(np.float32)
    if ep == 4:
        posb = bf16(rng.standard_normal((2304, N)) * 0.5)
        put("pos.bf16", posb)
        pos = f_bf16(posb)
        y64 = y64 + pos_interp64(pos.astype(np.float64), gh, gw)
        ye = ye + pos_interp64(pos.astype(np.float64), gh, gw)
        y32 = (y32 + pos_interp32(pos, gh, gw)).astype(np.float32)
        y32d = (y32d + pos_interp32(pos, gh, gw)).astype(np.float32)
        extra = [gh, gw, 0]
    run("gemm", D, M, N, K, ep, apatch, cfg, *extra)
    if ep in (2, 3):
        g64, g32 = (gelu_t64, gelu_t32) if ep == 2 else (gelu_e64, gelu_e32)
        got = hilo("Hh.bf16", "Hl.bf16", (M, N))
        judge2(name, got, hl(g64(ye)), g64(y64), g32(y32d), g32(y32), hlout=True)
    else:
        judge2(name, get("Y.f32", np.float32, (M, N)), ye, y64, y32d, y32)


def t_ln(rng, M):
    x = (rng.standard_normal((M, 1152)) * rng.uniform(0.5, 20, (M, 1)) + rng.uniform(-5, 5, (M, 1))).astype(np.float32)
    x[:, 7] += 300  # 殘差流常見的大值維度
    wb, bb = bf16(rng.standard_normal(1152)), bf16(rng.standard_normal(1152) * 0.1)
    put("x.f32", x), put("w.bf16", wb), put("b.bf16", bb)
    run("ln", D, M)
    w, b = f_bf16(wb).astype(np.float64), f_bf16(bb).astype(np.float64)
    x64 = x.astype(np.float64)
    mu = x64.mean(1, keepdims=True)
    y64 = (x64 - mu) / np.sqrt(((x64 - mu) ** 2).mean(1, keepdims=True) + 1e-6) * w + b
    mu32 = x.mean(1, keepdims=True, dtype=np.float32)
    v32 = ((x - mu32) ** 2).mean(1, keepdims=True, dtype=np.float32)
    y32 = ((x - mu32) / np.sqrt(v32 + np.float32(1e-6)) * f_bf16(wb) + f_bf16(bb)).astype(np.float32)
    judge2(f"layernorm M={M}", hilo("oh.bf16", "ol.bf16", (M, 1152)), hl(y64), y64, y32, y32, hlout=True)


def rope_ref(qkv, gh, gw, dt, emu=False):
    Np = gh * gw
    r, c = patch_rc(Np, gh, gw)
    if emu:  # 定義：角度 = FP32 的 pos·inv_freq（inv_freq 捨入成 FP32），cos / sin 與旋轉在 float64
        inv = (1.0 / 10000 ** ((np.arange(0, 36, 2, dtype=np.float32) / np.float32(36)).astype(np.float64))).astype(np.float32)
        th = np.concatenate([r[:, None].astype(np.float32) * inv[None, :], c[:, None].astype(np.float32) * inv[None, :]], 1).astype(np.float64)
        th = np.concatenate([th, th], 1)
        cs, sn = np.cos(th), np.sin(th)
        dt = np.float64
    elif dt == np.float64:
        inv = 1.0 / 10000 ** (np.arange(0, 36, 2) / 36)
    else:
        inv = (1.0 / 10000 ** (np.arange(0, 36, 2, dtype=np.float32) / np.float32(36))).astype(np.float32)
    if not emu:
        th = np.concatenate([r[:, None].astype(dt) * inv[None, :].astype(dt), c[:, None].astype(dt) * inv[None, :].astype(dt)], 1)  # [Np][36]
        th = np.concatenate([th, th], 1).astype(dt)
        cs, sn = np.cos(th).astype(dt), np.sin(th).astype(dt)
    x = qkv.astype(dt).reshape(Np, 3, 16, 72)
    out = x.copy()
    for p in range(2):
        v = x[:, p]
        rot = np.concatenate([-v[..., 36:], v[..., :36]], -1)
        out[:, p] = v * cs[:, None, :] + rot * sn[:, None, :]
    return out.transpose(1, 2, 0, 3)  # [3][16][Np][72]


def t_rope(rng, gh, gw):
    Np = gh * gw
    qkv = (rng.standard_normal((Np, 3456)) * 2).astype(np.float32)
    put("qkv.f32", qkv)
    run("rope", D, gh, gw, 0)
    judge2(f"rope {gh}x{gw}", hilo("oh.bf16", "ol.bf16", (3, 16, Np, 72)), hl(rope_ref(qkv, gh, gw, np.float64, emu=True)), rope_ref(qkv, gh, gw, np.float64),
           rope_ref(qkv, gh, gw, np.float32), rope_ref(qkv, gh, gw, np.float32), hlout=True)


def attn_ref(qkv3, dt):
    q, k, v = (qkv3[i].astype(dt) for i in range(3))
    s = np.einsum("hqd,hkd->hqk", q, k) * dt(1 / math.sqrt(72))
    s = s - s.max(-1, keepdims=True)
    p = np.exp(s)
    p = p / p.sum(-1, keepdims=True)
    o = np.einsum("hqk,hkd->hqd", p.astype(dt), v)
    return o.transpose(1, 0, 2).reshape(qkv3.shape[2], 1152)


def attn_emu(qkv3):  # 定義：hi / lo 三項乘積、每 64 個 key 一塊的線上 softmax（exp2）、P 拆 hi / lo 後三項乘積
    Np = qkv3.shape[2]
    sp = lambda x: (f_bf16(bf16(x)).astype(np.float64), f_bf16(bf16((np.asarray(x, np.float32) - f_bf16(bf16(x))).astype(np.float32))).astype(np.float64))
    (qh, ql), (kh, kl), (vh, vl) = (sp(qkv3[i]) for i in range(3))
    csc = float(np.float32(1.4426950408889634 / 8.48528137423857))
    m = np.full((16, Np, 1), -np.inf)
    l = np.zeros((16, Np, 1))
    o = np.zeros((16, Np, 72))
    for k0 in range(0, Np, 64):
        sl = slice(k0, min(k0 + 64, Np))
        t = (np.einsum("hqd,hkd->hqk", qh, kh[:, sl]) + np.einsum("hqd,hkd->hqk", qh, kl[:, sl]) + np.einsum("hqd,hkd->hqk", ql, kh[:, sl])) * csc
        mn = np.maximum(m, t.max(-1, keepdims=True))
        a = np.exp2(m - mn)
        p = np.exp2(t - mn)
        l = l * a + p.sum(-1, keepdims=True)
        ph, pl = sp(p.astype(np.float32))
        o = o * a + np.einsum("hqk,hkd->hqd", ph, vh[:, sl]) + np.einsum("hqk,hkd->hqd", ph, vl[:, sl]) + np.einsum("hqk,hkd->hqd", pl, vh[:, sl])
        m = mn
    return hl((o / l).transpose(1, 0, 2).reshape(Np, 1152))


def t_attn(rng, Np, qscale=1.0):
    qkv3 = rng.standard_normal((3, 16, Np, 72)).astype(np.float32)
    qkv3[0] *= qscale
    qkv3[1] *= qscale
    put("qkv3.f32", qkv3)
    run("attn", D, Np)
    judge2(f"attention Np={Np} qscale={qscale}", hilo("oh.bf16", "ol.bf16", (Np, 1152)), attn_emu(qkv3), attn_ref(qkv3, np.float64),
           attn_ref(hl(qkv3).astype(np.float32), np.float32), attn_ref(qkv3, np.float32), hlout=True)


def kernels():
    rng = np.random.default_rng(1234)
    print("== GEMM（各種收尾、邊界形狀）")
    t_gemm(rng, "qkv  M=200 N=3456 K=1152 EP_F32", 200, 3456, 1152, 0)
    t_gemm(rng, "proj M=200 N=1152 K=1152 EP_RES", 200, 1152, 1152, 1)
    t_gemm(rng, "fc1  M=200 N=4304 K=1152 GELU tanh", 200, 4304, 1152, 2, ascale=2.0)
    t_gemm(rng, "fc2  M=200 N=1152 K=4304 EP_RES（K 尾 16）", 200, 1152, 4304, 1)
    t_gemm(rng, "mfc1 M=50 N=4608 K=4608 GELU erf", 50, 4608, 4608, 3, ascale=2.0)
    t_gemm(rng, "mfc2 M=50 N=2048 K=4608 EP_F32", 50, 2048, 4608, 0)
    t_gemm(rng, "patch 12x18 EP_PATCH", 216, 1152, 1536, 4, apatch=1, gh=12, gw=18)
    for cfg in (1, 2, 3):
        t_gemm(rng, f"fc2 M=300 cfg={cfg}", 300, 1152, 4304, 1, cfg=cfg)
    print("== GEMM：結果與 tile 設定 / 列數無關（同一列逐位元相同）")
    A = rng.standard_normal((300, 4304)).astype(np.float32)
    put("A.f32", A), put("W.bf16", bf16(rng.standard_normal((1152, 4304)) * 0.015)), put("b.bf16", bf16(rng.standard_normal(1152) * 0.1))
    outs = []
    for cfg in (1, 2, 3):
        run("gemm", D, 300, 1152, 4304, 0, 0, cfg)
        outs.append(get("Y.f32", np.float32, (300, 1152)).copy())
    put("A.f32", A[:37].copy())
    run("gemm", D, 37, 1152, 4304, 0, 0, 0)
    sub = get("Y.f32", np.float32, (37, 1152))
    same = all(np.array_equal(outs[0], o) for o in outs[1:]) and np.array_equal(outs[0][:37], sub)
    print(f"  {'PASS' if same else 'FAIL'} cfg 1/2/3 與 M=37 的前 37 列逐位元相同")
    if not same:
        FAIL.append("gemm 與 tile 無關")
    print("== LayerNorm")
    t_ln(rng, 333)
    print("== RoPE + 重排")
    t_rope(rng, 12, 18)
    t_rope(rng, 64, 2)
    print("== attention")
    t_attn(rng, 200)
    t_attn(rng, 1000)
    t_attn(rng, 1000, qscale=3.0)
    t_attn(rng, 4096)


# ------------------------------------------------------------------ hf
def hf():
    refroot = os.path.expanduser(args.ref)
    imgs = sorted(d for d in os.listdir(refroot) if os.path.isfile(os.path.join(refroot, d, "merger_f64")))
    if args.only:
        imgs = [i for i in imgs if i in args.only.split(",")]
    tol = {}
    for name in imgs:
        rd = os.path.join(refroot, name)
        meta = json.load(open(os.path.join(rd, "meta.json")))
        _, GH, GW = meta["grid_thw"]
        Np = GH * GW
        pv = np.fromfile(os.path.join(rd, "pixel_values_f32"), np.float32).reshape(Np, 3, 2, 256)
        if not np.array_equal(pv[:, :, 0], pv[:, :, 1]):
            raise SystemExit(f"{name}：兩個時間幀不同")
        pix = np.ascontiguousarray(pv[:, :, 0]).reshape(Np, 768)
        put("pix.f32", pix)
        ru = os.path.join(rd, "resized_u8")
        if os.path.isfile(ru):  # uint8 RGB 輸入路徑（kvis_encode_rgb）的 patch 平面 = pixel_values 路徑的
            np.ascontiguousarray(np.fromfile(ru, np.uint8).reshape(3, GH * 16, GW * 16).transpose(1, 2, 0)).tofile(os.path.join(D, "rgb.u8"))
            r = subprocess.run([args.run, "rgb", D, str(GH), str(GW)], capture_output=True, text=True)
            print(f"  {'PASS' if r.returncode == 0 else 'FAIL'} {r.stdout.strip()}")
            if r.returncode:
                FAIL.append(name + " rgb 路徑")
        layers = os.path.isfile(os.path.join(rd, "block26_f64"))
        out = run("enc", D, args.vis, args.img, GH, GW, 27, 0, env={"KVIS_REP": "3", **({"KVIS_ALL": "1"} if layers else {})})
        rep = "逐位元相同" in out
        ref_out = get("out.f32", np.float32, (Np // 4, 2048)).copy()
        out2 = run("enc", D, args.vis, args.img, GH, GW, 27, 0, env={"KVIS_REP": "3", "KVIS_BUSY": "1"})
        rep = rep and "逐位元相同" in out2 and np.array_equal(get("out.f32", np.float32, (Np // 4, 2048)), ref_out)  # 另一個程序、另一個 stream 同時忙
        ld = lambda f, sh: np.fromfile(os.path.join(rd, f), np.float32 if f.endswith("f32") else np.float64).reshape(sh)
        m64, m32 = ld("merger_f64", (Np // 4, 2048)), ld("merger_f32", (Np // 4, 2048))
        got = get("out.f32", np.float32, (Np // 4, 2048))
        print(f"== {name}（{GH}x{GW} patch，{Np // 4} token）重複 3 次、另一個程序再 3 次（同時有別的 stream 在跑）：{'逐位元相同' if rep else '不同'}")
        if not rep:
            FAIL.append(name + " 重複")
        if layers:
            for l in range(28):
                f = "embed" if l == 0 else f"block{l - 1:02d}"
                g = get(f"x_{l:02d}.f32", np.float32, (Np, 1152))
                r64, r32 = ld(f + "_f64", (Np, 1152)), ld(f + "_f32", (Np, 1152))
                e, eb = rel(g, r64), rel(r32, r64)
                if l in (0, 1, 2, 13, 26, 27) or e > 10 * eb:
                    print(f"  {f:8s} rel_l2 {e:.3e}（HF f32 {eb:.3e}，比 {e / eb:.2f}）cos {cos(g, r64):.12f}")
                if e > 10 * eb:
                    FAIL.append(f"{name} {f}")
        tol[name] = 10 * rel(m32, m64)
        judge("merger 輸出", got, m64, m32)
    # 負對照：在一張非正方形的圖上，每一種錯誤都要讓 merger 輸出的誤差 > 10 × 門檻
    neg = [i for i in imgs if i.startswith("exact_320x224")] or imgs[:1]
    for name in neg:
        rd = os.path.join(refroot, name)
        meta = json.load(open(os.path.join(rd, "meta.json")))
        _, GH, GW = meta["grid_thw"]
        Np = GH * GW
        pv = np.fromfile(os.path.join(rd, "pixel_values_f32"), np.float32).reshape(Np, 3, 2, 256)
        pix = np.ascontiguousarray(pv[:, :, 0]).reshape(Np, 768)
        m64 = np.fromfile(os.path.join(rd, "merger_f64"), np.float64).reshape(Np // 4, 2048)
        t = tol[name]
        print(f"== 負對照（{name}，門檻 rel_l2 {t:.3e}，要 > {10 * t:.3e}）")
        cases = [("patch 順序打亂", 0, np.random.default_rng(7).permutation(Np)), ("h / w 對調", 16, None), ("不套 RoPE", 1, None),
                 ("位置表不插值", 2, None), ("merger 用 tanh GELU", 4, None), ("只用一半 patch 權重", 8, None)]
        for cname, fl, perm in cases:
            put("pix.f32", pix[perm] if perm is not None else pix)
            run("enc", D, args.vis, args.img, GH, GW, 27, fl)
            got = get("out.f32", np.float32, (Np // 4, 2048))
            e = rel(got, m64)
            ok = e > 10 * t
            print(f"  {'PASS（失敗了）' if ok else 'FAIL（沒被抓到）'} {cname}: rel_l2 {e:.3e}")
            if not ok:
                FAIL.append("負對照 " + cname)
            if fl == 4 and os.path.isfile(os.path.join(rd, "merger_tanh_f64")):
                mt = np.fromfile(os.path.join(rd, "merger_tanh_f64"), np.float64).reshape(Np // 4, 2048)
                print(f"    （對照 HF tanh 版 float64：rel_l2 {rel(got, mt):.3e} → 旗標確實換成 tanh）")


kernels() if args.what == "kernels" else hf()
print("全部 PASS" if not FAIL else "FAIL：" + "；".join(FAIL))
sys.exit(1 if FAIL else 0)
