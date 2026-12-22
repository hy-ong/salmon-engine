#!/usr/bin/env python3
# vision 權重白名單的負對照：從真的 mmproj / Vision.strata 的檔頭做出「壞檔」（資料區是 sparse 的 0，只在需要的地方寫值）。
# 用法：mkbad.py <mmproj.gguf> <Vision.strata> <輸出目錄>
#   每個案例一個檔：gguf_<案例>.gguf、strata_<案例>.strata；tests/kvis/vis_load.sh 逐一放進模型目錄，確認 salmon-engine 拒絕
#   （開檔時拒絕：白名單 / metadata；載入時拒絕：值的檢查，檔名帶 _load）。另外做一份「好」的 sparse 檔（gguf_ok、strata_ok）當正對照。
import json, os, struct, subprocess, sys

def rd_gguf(path):
    f = open(path, 'rb')
    assert f.read(4) == b'GGUF'
    ver, nt, nkv = struct.unpack('<IQQ', f.read(20))
    def rstr():
        n, = struct.unpack('<Q', f.read(8)); return f.read(n)
    SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    def skip(t):
        if t == 8: rstr(); return
        if t == 9:
            at, n = struct.unpack('<IQ', f.read(12))
            for _ in range(n): skip(at)
            return
        f.read(SZ[t])
    kvs = []
    for _ in range(nkv):
        k = rstr(); p0 = f.tell(); t, = struct.unpack('<I', f.read(4)); skip(t); p1 = f.tell()
        f.seek(p0); raw = f.read(p1 - p0); kvs.append([k.decode(), raw])
    ts = []
    for _ in range(nt):
        n = rstr().decode(); nd, = struct.unpack('<I', f.read(4)); ne = list(struct.unpack('<' + 'Q' * nd, f.read(8 * nd)))
        ty, off = struct.unpack('<IQ', f.read(12)); ts.append([n, ne, ty, off])
    return ver, kvs, ts

TSZ = {0: (1, 4), 1: (1, 2), 30: (1, 2)}  # ggml type → (每塊值數, 每塊位元組)
def tbytes(ne, ty):
    n = 1
    for x in ne: n *= x
    return n * TSZ[ty][1]

def wr_gguf(path, ver, kvs, ts, pokes=()):
    def wstr(s): s = s.encode(); return struct.pack('<Q', len(s)) + s
    h = b'GGUF' + struct.pack('<IQQ', ver, len(ts), len(kvs))
    for k, raw in kvs: h += wstr(k) + raw
    for n, ne, ty, off in ts: h += wstr(n) + struct.pack('<I', len(ne)) + struct.pack('<' + 'Q' * len(ne), *ne) + struct.pack('<IQ', ty, off)
    h += b'\0' * ((32 - len(h) % 32) % 32)
    end = max(off + tbytes(ne, ty) for n, ne, ty, off in ts)
    with open(path, 'wb') as f:
        f.write(h)
        f.truncate(len(h) + end)
        for name, idx, raw in pokes:  # tensor name 的第 idx 個值寫 raw（位元組）
            t = [x for x in ts if x[0] == name][0]
            f.seek(len(h) + t[3] + idx * len(raw)); f.write(raw)

def kv_int_raw(t, v):  # 純量整數的 raw（型別碼 + 值）
    fm = {4: '<I', 5: '<i', 10: '<Q', 11: '<q'}[t]
    return struct.pack('<I', t) + struct.pack(fm, v)

def gguf_cases(src, out):
    ver, kvs, ts = rd_gguf(src)
    def save(tag, kvs_=None, ts_=None, pokes=()):
        wr_gguf(os.path.join(out, f'gguf_{tag}.gguf'), ver, kvs if kvs_ is None else kvs_, ts if ts_ is None else ts_, pokes)
    import copy
    save('ok')
    t2 = copy.deepcopy(ts); end = max(o + tbytes(ne, ty) for n, ne, ty, o in t2); t2.append(['v.extra.weight', [4], 0, (end + 31) // 32 * 32]); save('extra', ts_=t2)
    save('missing', ts_=[t for t in ts if t[0] != 'mm.2.bias'])
    t2 = copy.deepcopy(ts); [t.__setitem__(1, t[1][::-1]) for t in t2 if t[0] == 'v.blk.3.ffn_up.weight']; save('shape', ts_=t2)
    t2 = copy.deepcopy(ts); [t.__setitem__(2, 1) for t in t2 if t[0] == 'v.blk.0.attn_qkv.weight']; save('type', ts_=t2)
    t2 = copy.deepcopy(ts); [t.__setitem__(0, 'v.blk.27.ln1.weight') for t in t2 if t[0] == 'v.blk.26.ln1.weight']; save('rename', ts_=t2)
    k2 = copy.deepcopy(kvs)
    for kv in k2:
        if kv[0] == 'clip.vision.block_count': t, = struct.unpack('<I', kv[1][:4]); kv[1] = kv_int_raw(t, 26)
    save('meta_depth', kvs_=k2)
    k2 = [kv for kv in copy.deepcopy(kvs) if kv[0] != 'clip.projector_type']; save('meta_noproj', kvs_=k2)
    save('nonbf16_load', pokes=[('v.blk.5.ln1.weight', 7, struct.pack('<f', 1.0000001))])
    save('nan_load', pokes=[('v.blk.9.ffn_down.weight', 1234, struct.pack('<H', 0x7fc0))])
    save('patchinf_load', pokes=[('v.patch_embd.weight.1', 99, struct.pack('<I', 0x7f800000))])

def strata_cases(src, out):
    f = open(src, 'rb'); hdr = bytearray(f.read(16384))
    secs = [list(struct.unpack_from('<QQ32sII', hdr, 0x20 + 64 * i)) for i in range(6)]
    f.seek(secs[0][0]); man = json.loads(subprocess.run(['zstd', '-dc'], input=f.read(secs[0][1]), capture_output=True, check=True).stdout)
    s3off, s3len = secs[3][0], secs[3][1]
    def save(tag, m, pokes=(), hmod=None):
        z = subprocess.run(['zstd', '-q', '-19', '-c'], input=json.dumps(m).encode(), capture_output=True, check=True).stdout
        h = bytearray(hdr)
        moff = s3off + s3len  # manifest 接在 S3 之後（16 KiB 對齊）
        moff = (moff + 16383) // 16384 * 16384
        struct.pack_into('<QQ', h, 0x20, moff, len(z))
        if hmod: hmod(h)
        with open(os.path.join(out, f'strata_{tag}.strata'), 'wb') as g:
            g.write(h); g.truncate(moff); g.seek(moff); g.write(z)
            for name, idx, raw in pokes:
                t = [x for x in m['tensors'] if x['name'] == name][0]
                g.seek(s3off + t['offset'] + idx * len(raw)); g.write(raw)
    import copy
    save('ok', man)
    m = copy.deepcopy(man); m['tensors'] = [t for t in m['tensors'] if t['name'] != 'model.visual.merger.norm.bias']; m['num_tensors'] = 332; save('missing', m)
    m = copy.deepcopy(man); m['tensors'].append(dict(m['tensors'][0], name='model.visual.extra.bias')); m['num_tensors'] = 334; save('extra', m)
    m = copy.deepcopy(man); [t.__setitem__('shape', [1152, 4304]) for t in m['tensors'] if t['name'] == 'model.visual.blocks.4.mlp.linear_fc1.weight']; save('shape', m)
    m = copy.deepcopy(man); [t.__setitem__('dtype', 'F16') for t in m['tensors'] if t['name'] == 'model.visual.pos_embed.weight']; save('dtype', m)
    m = copy.deepcopy(man); m['vision_config']['depth'] = 26; save('cfg_depth', m)
    m = copy.deepcopy(man); m['vision_config']['hidden_act'] = 'gelu'; save('cfg_act', m)
    m = copy.deepcopy(man); m['vision_config']['deepstack_visual_indexes'] = [8]; save('cfg_deepstack', m)
    m = copy.deepcopy(man); [t.__setitem__('offset', s3len) for t in m['tensors'] if t['name'] == 'model.visual.pos_embed.weight']; save('offset', m)
    save('s1', man, hmod=lambda h: struct.pack_into('<QQ', h, 0x20 + 64, 16384, 16384))
    save('inf_load', man, pokes=[('model.visual.blocks.20.attn.qkv.weight', 777, struct.pack('<H', 0xff80))])

if __name__ == '__main__':
    os.makedirs(sys.argv[3], exist_ok=True)
    gguf_cases(sys.argv[1], sys.argv[3])
    strata_cases(sys.argv[2], sys.argv[3])
