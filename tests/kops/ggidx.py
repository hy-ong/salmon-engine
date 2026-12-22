# GGUF 張量索引（不依賴 gguf.GGUFReader：模型含自訂的 Q2_0 = type 42）；改寫自 qwental tools/*_ref.py 的讀法。
# 另外認得 Strata 的 S8_K（type 208，同 kops.h 的 KOPS_S8_K；kops_check.py 的合成權重用）
import glob, os, struct
import numpy as np

def _rd(f, fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))
def _rstr(f): n, = _rd(f, 'Q'); return f.read(n).decode('utf-8', 'replace')
_FMT = {0: 'B', 1: 'b', 2: 'H', 3: 'h', 4: 'I', 5: 'i', 6: 'f', 7: '?', 10: 'Q', 11: 'q', 12: 'd'}
def _val(f, t):
    if t == 8: return _rstr(f)
    if t == 9:
        at, n = _rd(f, 'IQ'); return [_val(f, at) for _ in range(n)]
    return _rd(f, _FMT[t])[0]
# ggml type → (每塊值數, 每塊位元組)
BLK = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176), 14: (256, 210), 18: (256, 98),
       20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136), 42: (64, 18), 208: (256, 262)}
S8_K = 208
def s8k_rows(raw, n, K):
    """S8_K（Strata）：256 值一塊 = fp16 D、4 個 u8 子 scale u、256 個 int8 q；值 = q·(D·(u / 255))，FP32（同 Strata 的 q4_codec.hpp）"""
    b = raw.reshape(-1, 262)
    D = b[:, :2].copy().view(np.float16).astype(np.float32)
    eff = D * (b[:, 2:6].astype(np.float32) / np.float32(255))
    q = b[:, 6:].copy().view(np.int8).astype(np.float32).reshape(-1, 4, 64)
    return (q * eff[:, :, None]).reshape(n, K).astype(np.float64)

class GG:
    def __init__(self, gdir):
        """gdir：GGUF 目錄（裡面所有 *.gguf）或一個 GGUF 檔"""
        self.kv, self.t = {}, {}
        for fn in ([gdir] if os.path.isfile(gdir) else sorted(glob.glob(os.path.join(gdir, '*.gguf')))):
            with open(fn, 'rb') as f:
                f.read(4); ver, nt, nkv = _rd(f, 'IQQ')
                for _ in range(nkv):
                    k = _rstr(f); t, = _rd(f, 'I'); self.kv[k] = _val(f, t)
                lst = []
                for _ in range(nt):
                    name = _rstr(f); nd, = _rd(f, 'I'); dims = _rd(f, 'Q' * nd); t, = _rd(f, 'I'); off, = _rd(f, 'Q')
                    lst.append((name, dims, t, off))
                al = int(self.kv.get('general.alignment', 32))
                d0 = (f.tell() + al - 1) // al * al
            for name, dims, t, off in lst: self.t[name] = (fn, dims, t, d0 + off)
    def info(self, name): return self.t[name]
    def raw(self, name, r0=0, n=None):
        """原始位元組（第 r0 列起 n 列；列 = dims[0] 個值）"""
        fn, dims, t, off = self.t[name]
        qb, bb = BLK[t]; rb = dims[0] // qb * bb
        nrow = int(np.prod(dims[1:])) if len(dims) > 1 else 1
        if n is None: n = nrow - r0
        return np.fromfile(fn, dtype=np.uint8, count=n * rb, offset=off + r0 * rb), rb
    def rows(self, name, r0=0, n=None):
        """解碼成 float64 [n, dims[0]]"""
        fn, dims, t, off = self.t[name]
        raw, rb = self.raw(name, r0, n)
        n = raw.size // rb; K = dims[0]
        if t == 0: return raw.view(np.float32).astype(np.float64).reshape(n, K)
        if t == 1: return raw.view(np.float16).astype(np.float64).reshape(n, K)
        if t == 30: return (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).astype(np.float64).reshape(n, K)
        if t == S8_K: return s8k_rows(raw, n, K)
        if t == 8: # Q8_0（不依賴 gguf 套件）
            b = raw.reshape(-1, 34)
            return (b[:, :2].copy().view(np.float16).astype(np.float32) * b[:, 2:].copy().view(np.int8).astype(np.float32)).reshape(n, K).astype(np.float64)
        if t == 42:
            b = raw.reshape(n, -1, 18)
            d = b[:, :, :2].copy().view(np.float16).astype(np.float64)
            q = b[:, :, 2:]
            v = np.stack([(q >> (2 * k)) & 3 for k in range(4)], -1).reshape(n, -1, 64).astype(np.float64) - 1
            return (v * d).reshape(n, K)
        from gguf import quants, GGMLQuantizationType as Q
        return quants.dequantize(raw, Q(t)).reshape(n, K).astype(np.float64)
    def full(self, name):
        dims = self.t[name][1]
        return self.rows(name).reshape(dims[::-1])
