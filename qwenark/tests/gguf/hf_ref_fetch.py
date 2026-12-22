#!/usr/bin/env python3
# qwenark: 從 Hugging Face 用 HTTP range 抓 safetensors 的部分 tensor，當 gguf_vs_ultra.py --hfref 的參考（GGUF 的直接來源）。
# 抓：所有 mtp.*（MTP 由 OpenUncensored 修改過，Ultra 的 MTP 是 Qwen 原版，不能當參考），以及主模型裡 ≤ --max-bytes 的 tensor（norm、
#     A_log、dt_bias、conv1d、router、in_proj_a/b、HC 等；Ultra 的 q_norm / k_norm / 最後的 hc_norm 不是原值）。
# 每個 tensor 存成 <out>/<name>.raw 與 <name>.json（dtype、shape）。用法：tests/gguf/hf_ref_fetch.py REPO OUT [--max-bytes N]
import argparse, json, os, struct, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument('repo')
ap.add_argument('out')
ap.add_argument('--max-bytes', type=int, default=4 << 20)
a = ap.parse_args()
base = f'https://huggingface.co/{a.repo}/resolve/main/'


def rng(url, lo, hi):
    r = urllib.request.Request(url, headers={'Range': f'bytes={lo}-{hi}', 'User-Agent': 'python-urllib'})
    with urllib.request.urlopen(r) as resp: return resp.read()


idx = json.loads(urllib.request.urlopen(urllib.request.Request(base + 'model.safetensors.index.json', headers={'User-Agent': 'python-urllib'})).read())
shards = sorted(set(idx['weight_map'].values()))
os.makedirs(a.out, exist_ok=True)
tot = 0
for sh in shards:
    url = base + sh
    n = struct.unpack('<Q', rng(url, 0, 7))[0]
    h = json.loads(rng(url, 8, 8 + n - 1))
    for name, v in h.items():
        if name == '__metadata__': continue
        lo, hi = v['data_offsets']
        if not (name.startswith('mtp.') or (name.startswith('model.language_model.') and hi - lo <= a.max_bytes)): continue
        p = os.path.join(a.out, name + '.raw')
        if os.path.exists(p) and os.path.getsize(p) == hi - lo: continue
        data = bytearray()
        for s in range(lo, hi, 64 << 20): data += rng(url, 8 + n + s, 8 + n + min(hi, s + (64 << 20)) - 1)
        assert len(data) == hi - lo
        open(p + '.tmp', 'wb').write(data)
        os.replace(p + '.tmp', p)
        json.dump({'dtype': v['dtype'], 'shape': v['shape']}, open(os.path.join(a.out, name + '.json'), 'w'))
        tot += hi - lo
print(f'{a.repo}: 抓了 {tot / 1e6:.1f} MB → {a.out}')
