#!/usr/bin/env python3
"""Compare the vision-tower weights of three sources value by value:
  HF  : local safetensors with the model.visual.* tensors (hf_fetch_visual.py)
  ST  : Qwen4-35B-A3B-Vision.strata (S0 manifest + S3 raw BF16)
  MM  : mmproj-*.gguf (llama.cpp clip; BF16 matrices, F32 norms/biases/patch/pos)
Read-only; prints a summary to stdout.  Exit 1 on any mismatch.

usage: cmp_vis_weights.py <visual.safetensors> <Vision.strata> <mmproj.gguf> <gguf-py dir>
"""
import json, struct, sys
import numpy as np

hf_path, st_path, mm_path, ggufpy = sys.argv[1:5]
sys.path.insert(0, ggufpy)
import gguf  # noqa: E402
import zstandard  # noqa: E402

def bf16_bits(a_f32):
    """exact f32 -> bf16 bits; returns (bits, lossless?)"""
    u = np.ascontiguousarray(a_f32, dtype=np.float32).view(np.uint32)
    return (u >> 16).astype(np.uint16), bool(np.all((u & 0xFFFF) == 0))

# ---- HF
with open(hf_path, "rb") as f:
    n = struct.unpack("<Q", f.read(8))[0]; hh = json.loads(f.read(n)); base = 8 + n
    hf = {}
    for k, v in hh.items():
        if k == "__metadata__": continue
        assert v["dtype"] == "BF16", (k, v["dtype"])
        s, e = v["data_offsets"]; f.seek(base + s)
        hf[k] = np.frombuffer(f.read(e - s), dtype=np.uint16).reshape(v["shape"])
print(f"HF: {len(hf)} tensors, {sum(a.nbytes for a in hf.values())} B")

# ---- Strata
with open(st_path, "rb") as f:
    h = f.read(16384); assert h[:8] == b"STRATA\x00\x01"
    secs = {}
    for i in range(struct.unpack_from("<H", h, 0x0E)[0]):
        o, l = struct.unpack_from("<QQ", h, 0x20 + 64 * i); sid = struct.unpack_from("<I", h, 0x20 + 64 * i + 48)[0]
        secs[sid] = (o, l)
    f.seek(secs[0][0]); man = json.loads(zstandard.ZstdDecompressor().decompressobj().decompress(f.read(secs[0][1])))
    s3 = secs[3][0]; st = {}
    for t in man["tensors"]:
        assert t["dtype"] == "BF16"
        f.seek(s3 + t["offset"]); st[t["name"]] = np.frombuffer(f.read(t["nbytes"]), dtype=np.uint16).reshape(t["shape"])
print(f"ST: {len(st)} tensors, source_model={man['source_model']}")

bad = 0
if sorted(st) != sorted(hf):
    print("name set differs:", sorted(set(st) ^ set(hf))); bad += 1
for k in sorted(hf):
    if k in st and not (st[k].shape == hf[k].shape and np.array_equal(st[k], hf[k])):
        print("ST != HF:", k, st[k].shape, hf[k].shape); bad += 1
print(f"HF vs ST: {len(hf)} tensors compared, mismatches={bad}")

# ---- mmproj
r = gguf.GGUFReader(mm_path)
mm = {t.name: t for t in r.tensors}
P = "model.visual."
def hfname(g):
    m = {"v.patch_embd.bias": P + "patch_embed.proj.bias",
         "v.position_embd.weight": P + "pos_embed.weight",
         "v.post_ln.weight": P + "merger.norm.weight", "v.post_ln.bias": P + "merger.norm.bias",
         "mm.0.weight": P + "merger.linear_fc1.weight", "mm.0.bias": P + "merger.linear_fc1.bias",
         "mm.2.weight": P + "merger.linear_fc2.weight", "mm.2.bias": P + "merger.linear_fc2.bias"}
    if g in m: return m[g]
    if g.startswith("v.blk."):
        _, _, i, rest = g.split(".", 3)
        sub = {"attn_qkv": "attn.qkv", "attn_out": "attn.proj", "ffn_up": "mlp.linear_fc1",
               "ffn_down": "mlp.linear_fc2", "ln1": "norm1", "ln2": "norm2"}
        a, b = rest.rsplit(".", 1)
        return f"{P}blocks.{i}.{sub[a]}.{b}"
    return None

bad2, lossy, seen = 0, [], set()
for g, t in mm.items():
    data = np.asarray(t.data)
    if g in ("v.patch_embd.weight", "v.patch_embd.weight.1"):
        k = P + "patch_embed.proj.weight"; ti = 0 if g.endswith("weight") else 1
        ref = hf[k][:, :, ti, :, :]  # [1152,3,16,16]
    else:
        k = hfname(g)
        if k is None or k not in hf:
            print("unmapped mmproj tensor:", g); bad2 += 1; continue
        ref = hf[k]
    seen.add(k)
    if t.tensor_type == gguf.GGMLQuantizationType.BF16:
        bits = data.view(np.uint16).reshape(ref.shape); ok_l = True
    elif t.tensor_type == gguf.GGMLQuantizationType.F32:
        bits, ok_l = bf16_bits(data.reshape(ref.shape))
        if not ok_l: lossy.append(g)
    else:
        print("unexpected type", g, t.tensor_type); bad2 += 1; continue
    if not np.array_equal(bits, ref):
        print("MM != HF:", g, "->", k); bad2 += 1
missing = sorted(set(hf) - seen)
print(f"HF vs MM: {len(mm)} mmproj tensors compared, mismatches={bad2}, "
      f"F32 not exactly bf16={lossy}, HF tensors without mmproj counterpart={missing}")
sys.exit(1 if (bad or bad2 or missing or lossy) else 0)
