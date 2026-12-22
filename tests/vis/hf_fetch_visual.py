#!/usr/bin/env python3
"""Fetch only the vision-tower tensors (model.visual.*) of an HF safetensors
checkpoint with HTTP Range requests and write them into one local safetensors
file.  Nothing else of the 100+ GB checkpoint is downloaded.

usage: hf_fetch_visual.py <repo> <revision> <out.safetensors>
  e.g. hf_fetch_visual.py Qwen/Qwen4-35B-A3B c93e56b88723044caa5fb44d752795e41f7a0cc8 visual.safetensors
"""
import json, struct, sys, urllib.request

repo, rev, out = sys.argv[1:4]
base = f"https://huggingface.co/{repo}/resolve/{rev}/"


def get(name, start=None, end=None):
    req = urllib.request.Request(base + name, headers={"User-Agent": "python-urllib"})
    if start is not None:
        req.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(req, timeout=600) as r:
        data = r.read()
    if start is not None and len(data) != end - start + 1:
        raise SystemExit(f"short read {name} {start}-{end}: {len(data)}")
    return data


idx = json.loads(get("model.safetensors.index.json"))["weight_map"]
want = sorted(k for k in idx if k.startswith("model.visual."))
shards = sorted(set(idx[k] for k in want))
tensors = {}  # name -> (dtype, shape, bytes)
for sh in shards:
    n = struct.unpack("<Q", get(sh, 0, 7))[0]
    hdr = json.loads(get(sh, 8, 8 + n - 1))
    names = [k for k in want if idx[k] == sh]
    # fetch contiguous runs to save requests
    items = sorted(((hdr[k]["data_offsets"][0], hdr[k]["data_offsets"][1], k) for k in names))
    runs, cur = [], None
    for s, e, k in items:
        if cur and s == cur[1]:
            cur[1] = e; cur[2].append((s, e, k))
        else:
            cur = [s, e, [(s, e, k)]]; runs.append(cur)
    for rs, re_, ks in runs:
        blob = get(sh, 8 + n + rs, 8 + n + re_ - 1)
        for s, e, k in ks:
            tensors[k] = (hdr[k]["dtype"], hdr[k]["shape"], blob[s - rs:e - rs])
    print(f"{sh}: {len(names)} tensors, {len(runs)} range requests", flush=True)

assert sorted(tensors) == want
meta, off = {}, 0
for k in want:
    dt, shp, b = tensors[k]
    meta[k] = {"dtype": dt, "shape": shp, "data_offsets": [off, off + len(b)]}
    off += len(b)
meta["__metadata__"] = {"source": f"{repo}@{rev}", "format": "pt"}
h = json.dumps(meta, separators=(",", ":")).encode()
h += b" " * ((8 - len(h) % 8) % 8)
with open(out, "wb") as f:
    f.write(struct.pack("<Q", len(h))); f.write(h)
    for k in want:
        f.write(tensors[k][2])
print(f"wrote {out}: {len(want)} tensors, {off} data bytes")
