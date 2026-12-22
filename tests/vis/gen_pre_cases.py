#!/usr/bin/env python3
"""Expected values for tests/vis/pre_test.c, computed with HF transformers 5.27.1 /
torch 2.10.0 / torchvision 0.25.0 on aarch64 CPU (DGX Spark).

usage: gen_pre_cases.py <hf dir> <ref dir (hf_ref.py output)> <outdir = tests/vis>
writes:
  smart_resize_cases.txt  h w min_pixels max_pixels -> oh ow  (or "aspect" when HF raises)
  resize_cases.txt        sw sh dw dh seed h64(torch resize of the splitmix64 noise image)
  pre_expected.txt        per test image: name status src_w src_h w h tokens h64(resized HWC) h64(pixel_values f32)
"""
import json, math, os, sys
import numpy as np
import torch
import torchvision.transforms.v2.functional as tvF
from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

hf_dir, ref_dir, out = sys.argv[1:4]
M64 = (1 << 64) - 1


def h64(b: bytes) -> int:
    """Order-dependent 64-bit hash, vectorizable: sum_i mix(word_i + (i+1)*K) mod 2^64 over
    little-endian 8-byte words (tail zero-padded), then mixed with the byte length.
    Same function in pre_test.c (h64)."""
    pad = (-len(b)) % 8
    w = np.frombuffer(b + b"\0" * pad, dtype="<u8")
    i = np.arange(1, len(w) + 1, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = w + i * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
        return (int(z.sum(dtype=np.uint64)) ^ len(b)) & M64


def splitmix_img(seed, n):
    i = np.arange(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = (np.uint64(seed) * np.uint64(0x100000001) + i) + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(56)).astype(np.uint8)


# ---- smart_resize cases (factor 32)
F = 32
D_MIN, D_MAX = 65536, 16777216
cases = []
edge = [1, 2, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 80, 96, 112, 144, 176, 255, 256, 257, 300, 333, 512,
        513, 1000, 1023, 1024, 1025, 2048, 3000, 4096, 4097, 5000, 8000, 10000, 16384, 20000]
for h in edge:
    for w in edge:
        cases.append((h, w, D_MIN, D_MAX))
rng = np.random.default_rng(7)
for _ in range(3000):
    h = int(rng.integers(1, 30000)); w = int(rng.integers(1, 30000))
    cases.append((h, w, D_MIN, D_MAX))
for mt in (64, 100, 256, 1000, 1024, 4096):  # per-image token caps (max_pixels = tokens*1024)
    for _ in range(300):
        h = int(rng.integers(1, 12000)); w = int(rng.integers(1, 12000))
        cases.append((h, w, D_MIN if mt >= 64 else mt * 1024, mt * 1024))
cases += [(1, 200, D_MIN, D_MAX), (1, 201, D_MIN, D_MAX), (200, 1, D_MIN, D_MAX), (10, 2000, D_MIN, D_MAX),
          (10, 2001, D_MIN, D_MAX), (7, 1400, D_MIN, D_MAX), (3, 601, D_MIN, D_MAX)]
with open(os.path.join(out, "smart_resize_cases.txt"), "w") as f:
    f.write("# h w min_pixels max_pixels oh ow | aspect   (HF smart_resize, factor 32)\n")
    for h, w, mn, mx in cases:
        try:
            oh, ow = smart_resize(h, w, factor=F, min_pixels=mn, max_pixels=mx)
            f.write(f"{h} {w} {mn} {mx} {oh} {ow}\n")
        except ValueError:
            f.write(f"{h} {w} {mn} {mx} aspect\n")
print("smart_resize cases:", len(cases))

# ---- resize cases: noise image (splitmix64), torch uint8 bicubic antialias on CPU (the HF call)
pairs = [(12, 9, 320, 224), (77, 51, 320, 224), (640, 96, 672, 128), (90, 500, 128, 608), (1000, 8, 2880, 32),
         (800, 600, 800, 608), (1024, 768, 1024, 768), (5000, 4000, 4576, 3648), (61, 45, 320, 224),
         (256, 256, 256, 256), (320, 224, 320, 224), (1000, 1000, 992, 992), (1000, 1000, 1024, 1024),
         (1, 1, 32, 32), (3, 2, 64, 32), (4000, 3000, 160, 128), (1920, 1080, 1920, 1088), (1080, 1920, 1088, 1920),
         (2000, 1500, 960, 704), (333, 777, 320, 768)]
for _ in range(220):
    sw = int(rng.integers(1, 1500)); sh = int(rng.integers(1, 1500))
    dw = int(rng.integers(1, 60)) * 32; dh = int(rng.integers(1, 60)) * 32
    pairs.append((sw, sh, dw, dh))
with open(os.path.join(out, "resize_cases.txt"), "w") as f:
    f.write("# sw sh dw dh seed h64   (torch 2.10 CPU tvF.resize uint8 BICUBIC antialias=True; image = splitmix64 noise HWC)\n")
    for k, (sw, sh, dw, dh) in enumerate(pairs):
        seed = 1000 + k
        img = splitmix_img(seed, sw * sh * 3).reshape(sh, sw, 3)
        t = torch.from_numpy(img).permute(2, 0, 1).contiguous()
        r = tvF.resize(t, [dh, dw], interpolation=tvF.InterpolationMode.BICUBIC, antialias=True)
        hwc = r.permute(1, 2, 0).contiguous().numpy().tobytes()
        f.write(f"{sw} {sh} {dw} {dh} {seed} {h64(hwc):016x}\n")
print("resize cases:", len(pairs))

# ---- per-image expectations from the HF reference dumps
with open(os.path.join(out, "pre_expected.txt"), "w") as f:
    f.write("# name status src_w src_h w h tokens h64(HF resized, HWC) h64(HF pixel_values f32)\n")
    f.write("# status: ok | 16bit | format | aspect | decode   (HF behaviour; salmon-engine rejects 16-bit PNG and non-JPEG/PNG)\n")
    for name in sorted(os.listdir(ref_dir)):
        mp = os.path.join(ref_dir, name, "meta.json")
        if not os.path.isfile(mp):
            continue
        m = json.load(open(mp))
        if "hf_error" in m:
            e = m["hf_error"]
            st = "aspect" if "aspect ratio" in e else "decode" if e.startswith("RuntimeError") else "hferror"
            f.write(f"{name} {st} - - - - - - -\n")
            continue
        if m["decoded"]["dtype"] != "uint8":
            f.write(f"{name} 16bit - - - - - - -\n")
            continue
        if not (name.lower().endswith((".png", ".jpg", ".jpeg"))):
            f.write(f"{name} format - - - - - - -\n")
            continue
        h, w = m["resized"]["h"], m["resized"]["w"]
        r = np.fromfile(os.path.join(ref_dir, name, "resized_u8"), dtype=np.uint8).reshape(3, h, w)
        pv = np.fromfile(os.path.join(ref_dir, name, "pixel_values_f32"), dtype=np.float32)
        f.write(f"{name} ok {m['decoded']['W']} {m['decoded']['H']} {w} {h} {m['n_image_tokens']} "
                f"{h64(r.transpose(1, 2, 0).tobytes()):016x} {h64(pv.tobytes()):016x}\n")
print("done")
