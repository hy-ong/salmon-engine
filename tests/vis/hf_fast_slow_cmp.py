#!/usr/bin/env python3
"""HF's two Qwen2-VL image processors on the same decoded RGB (the HF dump's rgb_u8):
  torchvision backend  Qwen2VLImageProcessor     (what preprocessor_config.json's "Qwen2VLImageProcessorFast" loads
                                                  in transformers 5.x; the reference salmon-engine matches)
  PIL backend          Qwen2VLImageProcessorPil  (the old "slow" processor; use_fast=False / backend="pil")
Prints per image whether grid and pixel_values are identical and, if not, splits the difference into resized
pixels that differ (Pillow vs torch bicubic) and float rounding of the normalization on equal pixels.

usage: hf_fast_slow_cmp.py --hf <dir> --ref <ref dir>
"""
import argparse, json, os
import numpy as np
import torch
from transformers import AutoImageProcessor
from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil

ap = argparse.ArgumentParser()
ap.add_argument("--hf", required=True)
ap.add_argument("--ref", required=True)
a = ap.parse_args()
fast = AutoImageProcessor.from_pretrained(a.hf)
slow = Qwen2VLImageProcessorPil.from_pretrained(a.hf)
print("default:", type(fast).__name__, type(fast).__mro__[1].__name__, "| slow:", type(slow).__name__)
assert AutoImageProcessor.from_pretrained(a.hf, use_fast=False).__class__ is Qwen2VLImageProcessorPil
n_same = n = 0
for name in sorted(os.listdir(a.ref)):
    mp = os.path.join(a.ref, name, "meta.json")
    if not os.path.isfile(mp):
        continue
    m = json.load(open(mp))
    if "hf_error" in m or m.get("decoded", {}).get("dtype") != "uint8" or "resized" not in m:
        continue
    rgb = np.fromfile(os.path.join(a.ref, name, "rgb_u8"), dtype=np.uint8).reshape(m["decoded"]["H"], m["decoded"]["W"], 3)
    of = fast(images=torch.from_numpy(rgb).permute(2, 0, 1).contiguous(), return_tensors="pt")
    os_ = slow(images=rgb, return_tensors="pt")
    ref_pv = np.fromfile(os.path.join(a.ref, name, "pixel_values_f32"), dtype=np.float32).reshape(-1, 1536)
    pf, ps = of["pixel_values"].numpy(), os_["pixel_values"].numpy()
    assert np.array_equal(pf, ref_pv), name  # the torchvision path reproduces the dump
    same_grid = torch.equal(of["image_grid_thw"], os_["image_grid_thw"])
    same = same_grid and pf.shape == ps.shape and np.array_equal(pf, ps)
    n += 1
    n_same += same
    if same:
        print(f"{name:24s} identical")
        continue
    if not same_grid:
        print(f"{name:24s} grid differs {of['image_grid_thw'].tolist()} vs {os_['image_grid_thw'].tolist()}")
        continue
    d = np.abs(pf.astype(np.float64) - ps)
    # values are (u8 - 127.5) / 127.5: split the gap into resized-pixel differences (resize) and float rounding (normalize)
    uf, us = np.rint(pf.astype(np.float64) * 127.5 + 127.5), np.rint(ps.astype(np.float64) * 127.5 + 127.5)
    du = np.abs(uf - us)
    same_px = du == 0
    norm = d[same_px].max() if same_px.any() else 0.0
    print(f"{name:24s} resized pixels differ {np.mean(du > 0) * 100:6.3f}% (max {int(du.max())} LSB); "
          f"normalize rounding on equal pixels max {norm:.2e} ({np.mean(d[same_px] > 0) * 100:.1f}% of them)")
print(f"{n_same}/{n} images identical")
