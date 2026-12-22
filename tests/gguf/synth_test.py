#!/usr/bin/env python3
# qwenark: GGUF 模式的白名單 / metadata 檢查（src/core/model_gguf.c）用合成的「只有標頭」GGUF 測：
#   以真的主檔、MTP 檔的檔頭（metadata 與 tensor 表）為底，資料區是稀疏檔（ftruncate 到原大小，不佔磁碟），每個案例改一個地方，
#   build/strataload --no-check 必須失敗且錯誤訊息含預期的字；原樣（正對照）與多一個 mmproj 必須成功。
# 用法（Spark，repo 根目錄）：tests/gguf/synth_test.py [--build build] [--model models/ou-gguf] [--out build/gguf_synth]
import argparse, os, shutil, struct, subprocess, sys

ap = argparse.ArgumentParser()
ap.add_argument('--build', default='build')
ap.add_argument('--model', default='models/ou-gguf')
ap.add_argument('--out', default=None)
a = ap.parse_args()
OUT = a.out or os.path.join(a.build, 'gguf_synth')

# ---- GGUF 檔頭的讀寫（metadata 保留原始位元組，改到的才重新編碼）
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
BLK = {0: (1, 4), 1: (1, 2), 30: (1, 2), 8: (32, 34)}


def rd_str(f):
    n, = struct.unpack('<Q', f.read(8))
    return f.read(n)


def read_header(path):
    with open(path, 'rb') as f:
        assert f.read(4) == b'GGUF'
        ver, nt, nkv = struct.unpack('<IQQ', f.read(20))
        kv = []
        for _ in range(nkv):
            key = rd_str(f).decode()
            t, = struct.unpack('<I', f.read(4))
            start = f.tell()
            if t == 8: f.seek(struct.unpack('<Q', f.read(8))[0], 1)
            elif t == 9:
                at, n = struct.unpack('<IQ', f.read(12))
                if at == 8:
                    for _ in range(n): f.seek(struct.unpack('<Q', f.read(8))[0], 1)
                else: f.seek(n * SZ[at], 1)
            else: f.seek(SZ[t], 1)
            end = f.tell()
            f.seek(start)
            kv.append([key, t, f.read(end - start)])
        ts = []
        for _ in range(nt):
            name = rd_str(f).decode()
            nd, = struct.unpack('<I', f.read(4))
            ne = list(struct.unpack('<%dQ' % nd, f.read(8 * nd)))
            typ, off = struct.unpack('<IQ', f.read(12))
            ts.append([name, ne, typ, off])
        size = os.path.getsize(path)
    return ver, kv, ts, size


def enc_str(s):
    b = s.encode() if isinstance(s, str) else s
    return struct.pack('<Q', len(b)) + b


def tbytes(ne, typ):
    qb, bb = BLK[typ]
    rows = 1
    for d in ne[1:]: rows *= d
    return rows * (ne[0] // qb) * bb


def write(path, ver, kv, ts, size=None, relayout=False, align=32):
    """寫檔頭；relayout：依序重排 offset（改了型別 / 形狀時）。size：資料區之後的檔案大小（稀疏）。"""
    hdr = bytearray(b'GGUF' + struct.pack('<IQQ', ver, len(ts), len(kv)))
    for key, t, raw in kv: hdr += enc_str(key) + struct.pack('<I', t) + raw
    if relayout:
        off = 0
        for t in ts:
            t[3] = off
            off = (off + tbytes(t[1], t[2]) + align - 1) // align * align
    for name, ne, typ, off in ts: hdr += enc_str(name) + struct.pack('<I', len(ne)) + struct.pack('<%dQ' % len(ne), *ne) + struct.pack('<IQ', typ, off)
    data0 = (len(hdr) + align - 1) // align * align
    end = max(off + tbytes(ne, typ) for name, ne, typ, off in ts) + data0
    with open(path, 'wb') as f:
        f.write(hdr)
        f.truncate(size if size is not None else end)
    return data0


def poke(path, ts, name, raw, data0):
    """在稀疏的資料區寫幾個位元組（tensor name 的開頭）。"""
    t = next(t for t in ts if t[0] == name)
    with open(path, 'r+b') as f:
        f.seek(data0 + t[3])
        f.write(raw)


def setkv(kv, key, t, raw):
    for e in kv:
        if e[0] == key: e[1], e[2] = t, raw; return
    kv.append([key, t, raw])


def delkv(kv, key): kv[:] = [e for e in kv if e[0] != key]


def u32(v): return 4, struct.pack('<I', v)
def f32(v): return 6, struct.pack('<f', v)
def sstr(v): return 8, enc_str(v)
def arr_i32(vs): return 9, struct.pack('<IQ', 5, len(vs)) + struct.pack('<%di' % len(vs), *vs)
def arr_bool(vs): return 9, struct.pack('<IQ', 7, len(vs)) + bytes(int(v) for v in vs)


main_p = [os.path.join(a.model, f) for f in os.listdir(a.model) if f.endswith('.gguf') and not f.startswith(('mtp-', 'mmproj-'))][0]
mtp_p = [os.path.join(a.model, f) for f in os.listdir(a.model) if f.startswith('mtp-') and f.endswith('.gguf')][0]
MV, MKV, MTS, MSZ = read_header(main_p)
TV, TKV, TTS, TSZ = read_header(mtp_p)
SL = os.path.abspath(os.path.join(a.build, 'strataload'))
shutil.rmtree(OUT, ignore_errors=True)
os.makedirs(OUT)
import copy
cases = []  # (名稱, 預期失敗訊息含的字（None = 要成功）, 產生函式(dir))


def case(name, want):
    def deco(fn): cases.append((name, want, fn)); return fn
    return deco


main_data0 = None


def base(d, kv=None, ts=None, mkv=None, mts=None, relayout=False, mtp=True, msize=None):
    global main_data0
    main_data0 = write(os.path.join(d, 'Qwen4-35B-A3B-Uncensored-Q8_0.gguf'), MV, kv if kv is not None else copy.deepcopy(MKV),
          ts if ts is not None else copy.deepcopy(MTS), None if relayout else (msize or MSZ), relayout)
    if mtp: write(os.path.join(d, 'mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf'), TV, mkv if mkv is not None else copy.deepcopy(TKV),
                  mts if mts is not None else copy.deepcopy(TTS), TSZ)


@case('正對照：原樣（主檔 + MTP）', None)
def _(d): base(d)


@case('正對照：只有主檔（沒有 MTP）', None)
def _(d): base(d, mtp=False)


@case('正對照：多一個 mmproj（clip，略過）', None)
def _(d):
    base(d)
    write(os.path.join(d, 'mmproj-x.gguf'), 3, [['general.architecture', *sstr('clip')]], [['v.x', [32], 0, 0]])


@case('缺 tensor（blk.5.ssm_out）', '找不到 tensor blk.5.ssm_out.weight')
def _(d):
    ts = [t for t in copy.deepcopy(MTS) if t[0] != 'blk.5.ssm_out.weight']
    base(d, ts=ts)


@case('多一個 tensor', '多出 qwenark 不認得的 tensor blk.0.extra.weight')
def _(d):
    ts = copy.deepcopy(MTS)
    last = max(ts, key=lambda t: t[3])
    ts.append(['blk.0.extra.weight', [32], 0, (last[3] + tbytes(last[1], last[2]) + 31) // 32 * 32])
    base(d, ts=ts, msize=MSZ + 4096)


@case('型別錯（blk.3.attn_q 由 Q8_0 改成 F16）', 'blk.3.attn_q.weight 預期 Q8_0')
def _(d):
    ts = copy.deepcopy(MTS)
    for t in ts:
        if t[0] == 'blk.3.attn_q.weight': t[2] = 1
    base(d, ts=ts, relayout=True)


@case('形狀錯（blk.0.hc_attn_up 的兩維對調）', 'blk.0.hc_attn_up.weight 預期 BF16 [256, 8192]')
def _(d):
    ts = copy.deepcopy(MTS)
    for t in ts:
        if t[0] == 'blk.0.hc_attn_up.weight': t[1] = [8192, 256]
    base(d, ts=ts, relayout=True)


@case('形狀錯（expert 數 255）', 'blk.7.ffn_up_exps.weight 預期 Q8_0 [2048, 512, 256]')
def _(d):
    ts = copy.deepcopy(MTS)
    for t in ts:
        if t[0] == 'blk.7.ffn_up_exps.weight': t[1] = [2048, 512, 255]
    base(d, ts=ts, relayout=True)


@case('router 的值不是 BF16 精確值（不能無損窄化）', '不是有限的 BF16 精確值')
def _(d):
    base(d)
    p = os.path.join(d, 'Qwen4-35B-A3B-Uncensored-Q8_0.gguf')
    poke(p, MTS, 'blk.2.ffn_gate_inp.weight', struct.pack('<I', 0x3f800001), main_data0)


@case('ssm_a 有 NaN', 'blk.6.ssm_a 有非有限值')
def _(d):
    base(d)
    p = os.path.join(d, 'Qwen4-35B-A3B-Uncensored-Q8_0.gguf')
    poke(p, MTS, 'blk.6.ssm_a', struct.pack('<I', 0x7fc00000), main_data0)


@case('metadata 錯（embedding_length 4096）', 'qwen4exp.embedding_length = 4096')
def _(d):
    kv = copy.deepcopy(MKV); setkv(kv, 'qwen4exp.embedding_length', *u32(4096)); base(d, kv=kv)


@case('metadata 錯（rope.freq_base 1e6）', 'qwen4exp.rope.freq_base')
def _(d):
    kv = copy.deepcopy(MKV); setkv(kv, 'qwen4exp.rope.freq_base', *f32(1e6)); base(d, kv=kv)


@case('metadata 錯（recurrent_layers 第 3 層改成 linear）', 'qwen4exp.attention.recurrent_layers[3]')
def _(d):
    kv = copy.deepcopy(MKV); setkv(kv, 'qwen4exp.attention.recurrent_layers', *arr_bool([True] * 40)); base(d, kv=kv)


@case('metadata 錯（rope.dimension_sections）', 'qwen4exp.rope.dimension_sections[2]')
def _(d):
    kv = copy.deepcopy(MKV); setkv(kv, 'qwen4exp.rope.dimension_sections', *arr_i32([11, 11, 11, 0])); base(d, kv=kv)


@case('metadata 缺（ple.eos_token_id）', 'qwen4exp.ple.eos_token_id')
def _(d):
    kv = copy.deepcopy(MKV); delkv(kv, 'qwen4exp.ple.eos_token_id'); base(d, kv=kv)


@case('metadata 錯（PLE head_offsets 不連續）', 'head_offsets[5]')
def _(d):
    kv = copy.deepcopy(MKV)
    ho = [0, 10000019, 20000098, 30000201, 40000322, 50000462, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173,
          140002444, 150002747]
    setkv(kv, 'qwen4exp.ple.head_offsets', 9, struct.pack('<IQ', 11, 16) + struct.pack('<16q', *ho)); base(d, kv=kv)


@case('metadata 錯（MTP 的 block_count 40）', 'qwen4exp.block_count = 40')
def _(d):
    kv = copy.deepcopy(TKV); setkv(kv, 'qwen4exp.block_count', *u32(40)); base(d, mkv=kv)


@case('MTP 缺 tensor（nextn.hnorm）', 'blk.40.nextn.hnorm.weight')
def _(d):
    base(d, mts=[t for t in copy.deepcopy(TTS) if t[0] != 'blk.40.nextn.hnorm.weight'])


@case('tensor 名稱重複', 'tensor 名稱 blk.0.ssm_a 重複')
def _(d):
    ts = copy.deepcopy(MTS)
    t = next(t for t in ts if t[0] == 'blk.0.ssm_a')
    last = max(ts, key=lambda t: t[3])
    ts.append([t[0], t[1], t[2], (last[3] + tbytes(last[1], last[2]) + 31) // 32 * 32])
    base(d, ts=ts, msize=MSZ + 4096)


@case('tensor 重疊', '重疊')
def _(d):
    ts = copy.deepcopy(MTS)
    a_ = next(t for t in ts if t[0] == 'blk.0.ssm_dt.bias')
    b_ = next(t for t in ts if t[0] == 'blk.0.ssm_a')
    a_[3] = b_[3] + 32
    base(d, ts=ts)


@case('offset 沒對齊', '沒有對齊')
def _(d):
    ts = copy.deepcopy(MTS)
    next(t for t in ts if t[0] == 'blk.0.ssm_a')[3] += 4
    base(d, ts=ts)


@case('檔案被截斷', '超出檔案範圍')
def _(d): base(d, msize=MSZ - 1)


@case('兩個主檔', '不只一個 GGUF 主檔')
def _(d):
    base(d)
    os.link(os.path.join(d, 'Qwen4-35B-A3B-Uncensored-Q8_0.gguf'), os.path.join(d, 'copy-Q8_0.gguf'))


@case('同時有 Ultra.strata', '同時有 Ultra')
def _(d):
    base(d)
    open(os.path.join(d, 'Qwen4-35B-A3B-Ultra.strata'), 'wb').close()


@case('不認得的 GGUF（architecture llama）', '不認得的 GGUF')
def _(d):
    base(d)
    write(os.path.join(d, 'other.gguf'), 3, [['general.architecture', *sstr('llama')]], [['x', [32], 0, 0]])


@case('architecture 錯（主檔改成 qwen35）', '不認得的 GGUF（architecture qwen35）')
def _(d):
    kv = copy.deepcopy(MKV); setkv(kv, 'general.architecture', *sstr('qwen35')); base(d, kv=kv)


fail = 0
for i, (name, want, fn) in enumerate(cases):
    d = os.path.join(OUT, '%02d' % i)
    os.makedirs(d)
    fn(d)
    r = subprocess.run([SL, '--no-check', d], capture_output=True, text=True)
    msg = (r.stderr + r.stdout).strip().splitlines()
    first = next((l for l in msg if '失敗' in l), msg[0] if msg else '')
    if want is None: ok = r.returncode == 0
    else: ok = r.returncode != 0 and want in r.stderr
    print(('PASS' if ok else 'FAIL'), '%02d' % i, name, '｜', 'rc=%d' % r.returncode, (first if want is not None or not ok else ''))
    fail += not ok
    if want is not None and not ok: print('   預期含：', want)
shutil.rmtree(OUT, ignore_errors=True)
print('== %s（%d 個案例，%d 個失敗）' % ('PASS' if not fail else 'FAIL', len(cases), fail))
sys.exit(1 if fail else 0)
