# kq 的 CPU 參考解碼（kq_cpu.c + ggml_dq.c）對照 gguf 套件（llama.cpp 的 Python 實作）：每種格式取第一個 tensor 的前 64 列
# Q2_0（type 42）gguf 套件沒有：照 qwental tools/moe_ref.py 的公式。
# 用法：python3 tests/kq/gguf_check.py GGUF目錄 build/kq_test
import glob, os, struct, subprocess, sys, tempfile
import numpy as np
from gguf import quants, GGMLQuantizationType as Q

BLK = {0: (1, 4), 1: (1, 2), 7: (32, 24), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 18: (256, 98), 20: (32, 18),
       21: (256, 110), 22: (256, 82), 23: (256, 136), 30: (1, 2), 42: (64, 18)}
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

def rd(f, fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))
def rstr(f): n, = rd(f, 'Q'); return f.read(n).decode('utf-8', 'replace')
def val(f, t):
    if t == 8: return rstr(f)
    if t == 9:
        at, n = rd(f, 'IQ'); return [val(f, at) for _ in range(n)]
    f.read(SZ[t])

def index(d):
    idx, order = {}, []
    for fn in sorted(glob.glob(d + '/*.gguf')):
        with open(fn, 'rb') as f:
            f.read(4); _, nt, nkv = rd(f, 'IQQ')
            for _ in range(nkv): rstr(f); t, = rd(f, 'I'); val(f, t)
            ts = []
            for _ in range(nt):
                name = rstr(f); nd, = rd(f, 'I'); dims = rd(f, 'Q' * nd); t, = rd(f, 'I'); off, = rd(f, 'Q'); ts.append((name, dims, t, off))
            d0 = (f.tell() + 31) // 32 * 32
        for name, dims, t, off in ts:
            idx[name] = (fn, d0 + off, t, dims)
            order.append(name)
    return idx, order

def ref_rows(raw, t, n, K):
    if t == 30: return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(n, K)
    if t == 1: return raw.view(np.float16).astype(np.float32).reshape(n, K)
    if t == 0: return raw.view(np.float32).reshape(n, K)
    if t == 42:
        b = raw.reshape(n, -1, 18)
        d = b[:, :, :2].copy().view(np.float16).astype(np.float32)
        q = b[:, :, 2:]
        v = np.stack([(q >> (2 * k)) & 3 for k in range(4)], -1).reshape(n, -1, 64).astype(np.float32) - 1
        return (v * d).reshape(n, K)
    return quants.dequantize(raw, Q(t)).reshape(n, K).astype(np.float32)

def main():
    gdir, kqt = sys.argv[1], sys.argv[2]
    idx, order = index(gdir)
    seen, bad = set(), 0
    for name in order:
        fn, off, t, dims = idx[name]
        if t in seen or t not in BLK or dims[0] % 8 or 'per_layer_token_embd' in name: continue
        seen.add(t)
        K = dims[0]
        qb, bb = BLK[t]
        rows = int(min(64, np.prod(dims[1:])))
        raw = np.fromfile(fn, dtype=np.uint8, count=rows * (K // qb) * bb, offset=off)
        ref = ref_rows(raw, t, rows, K)
        with tempfile.TemporaryDirectory() as td:
            out = os.path.join(td, 'y.bin')
            r = subprocess.run([kqt, '--dump', gdir, name, str(rows), out], capture_output=True, text=True)
            if r.returncode: print(r.stderr); sys.exit(1)
            got = np.fromfile(out, dtype=np.float32).reshape(rows, K)
        same = int(np.sum(got.view(np.uint32) == ref.view(np.uint32)))
        err = float(np.max(np.abs(got.astype(np.float64) - ref)))
        scale = float(np.max(np.abs(ref)))
        ok = err <= 1e-6 * max(scale, 1e-30)
        bad += not ok
        print(f'  {name:40s} type {t:2d} {rows}×{K}：逐位元相同 {same}/{got.size}，最大差 {err:.3g}（最大值 {scale:.3g}）{"" if ok else "  ← 不符"}')
    print('== gguf 套件交叉檢查：' + ('全部相符' if not bad else f'{bad} 個不符'))
    sys.exit(1 if bad else 0)

main()
