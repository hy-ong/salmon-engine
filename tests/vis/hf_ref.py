#!/usr/bin/env python3
"""HF transformers reference dumps for salmon-engine vision (V0).

The reference is the HF path a chat request takes:
  Qwen4VLProcessor.apply_chat_template(return_dict=True)
    -> image_processor.fetch_images (torchvision decode_image, mode RGB, EXIF applied)
    -> Qwen2VLImageProcessor (torchvision backend): smart_resize, tvF.resize(uint8,
       BICUBIC, antialias=True), fused rescale+normalize, patchify
  Qwen4MoeVisionModel (vision tower + merger), Qwen4MoeModel.get_rope_index.

usage:
  hf_ref.py --hf <dir with config/preprocessor/tokenizer + visual.safetensors>
            --img <dir> --out <dir> [--device cpu|cuda] [--only a.png,b.jpg]
            [--layers a.png,...] [--f64 a.png,...] [--skip-tower]

Output per image <out>/<image name>/ (all little-endian, row-major):
  meta.json            sizes, grid, token count, file list (dtype/shape/sha256)
  rgb_u8               [H,W,3] uint8, decoded RGB after EXIF (what the resize sees)
  resized_u8           [3,h,w] uint8, after the bicubic resize (CHW, as torch has it)
  pixel_values_f32     [Np,1536] float32 (Np = gh*gw patches, merge-block order)
  patch_embed_f32      [Np,1152] fp32 tower: Conv3d output (before pos embed)
  embed_f32            [Np,1152] fp32 tower: patch_embed + interpolated pos embed (input of block 0)
  block{00..26}_f32    [Np,1152] fp32 tower: output of each block       (only --layers images)
  merger_norm_f32      [Np,1152] merger LayerNorm output                  (only --layers images)
  merger_fc1_f32       [Np/4,4608] merger fc1 output (before GELU)        (only --layers images)
  merger_f32           [Np/4,2048] fp32 tower: merger output (= image embeddings for the LM)
  merger_f64           [Np/4,2048] same in float64 (only --f64 images; per-layer f64 too if also in --layers)
  merger_bf16          [Np/4,2048] bf16 bits (uint16) of the HF-native bf16 run (pixel_values cast to bf16)
  merger_tanh_f64      [Np/4,2048] float64 with the merger GELU replaced by tanh-GELU (llama.cpp's choice)
Float32 runs use torch.backends.*.allow_tf32 = False (CPU has no TF32 anyway).
"""
import argparse, functools, hashlib, json, os, sys, time, types
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--hf", required=True)
ap.add_argument("--img", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cpu")
ap.add_argument("--only", default="")
ap.add_argument("--layers", default="")
ap.add_argument("--f64", default="")
ap.add_argument("--skip-tower", action="store_true")
args = ap.parse_args()

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
torch.set_grad_enabled(False)

from transformers import AutoConfig, AutoModel, AutoProcessor  # noqa: E402
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeModel  # noqa: E402
from safetensors.torch import load_file  # noqa: E402

proc = AutoProcessor.from_pretrained(args.hf, trust_remote_code=True)
ip = proc.image_processor
cfg = AutoConfig.from_pretrained(args.hf)
dev = torch.device(args.device)
only = [s for s in args.only.split(",") if s]
layers = set(s for s in args.layers.split(",") if s)
f64set = set(s for s in args.f64.split(",") if s)

PROMPT = "Describe this image."


def wr(d, name, arr, meta):
    a = np.ascontiguousarray(arr)
    p = os.path.join(d, name)
    a.tofile(p)
    meta["files"][name] = {"dtype": str(a.dtype), "shape": list(a.shape),
                           "sha256": hashlib.sha256(a.tobytes()).hexdigest()}


def rope_index(input_ids, mm_tt, grid):
    obj = types.SimpleNamespace(config=cfg)
    obj.get_vision_position_ids = functools.partial(Qwen4MoeModel.get_vision_position_ids, obj)
    pos, delta = Qwen4MoeModel.get_rope_index(obj, input_ids, mm_tt, image_grid_thw=grid)
    return pos[:, 0, :], int(delta[0, 0])


towers = {}


def tower(dtype):
    if dtype in towers:
        return towers[dtype]
    sd = load_file(os.path.join(args.hf, "visual.safetensors"))
    sd = {k[len("model.visual."):]: v for k, v in sd.items()}
    m = AutoModel.from_config(cfg.vision_config, attn_implementation="sdpa")
    m.load_state_dict(sd, strict=True)
    m = m.to(device=dev, dtype=dtype).eval()
    towers[dtype] = m
    return m


def run_tower(m, pv, grid, dtype, capture):
    caps = {}
    hooks = []
    if capture:
        hooks.append(m.patch_embed.register_forward_hook(lambda mod, i, o: caps.__setitem__("patch_embed", o)))
        hooks.append(m.blocks[0].register_forward_pre_hook(lambda mod, a, kw: caps.__setitem__("embed", a[0]), with_kwargs=True))
        for li, b in enumerate(m.blocks):
            hooks.append(b.register_forward_hook(functools.partial(lambda li, mod, i, o: caps.__setitem__(f"block{li:02d}", o), li)))
        hooks.append(m.merger.norm.register_forward_hook(lambda mod, i, o: caps.__setitem__("merger_norm", o)))
        hooks.append(m.merger.linear_fc1.register_forward_hook(lambda mod, i, o: caps.__setitem__("merger_fc1", o)))
    out = m(pv.to(device=dev, dtype=dtype), grid_thw=grid.to(dev))
    for h in hooks:
        h.remove()
    caps["merger"] = out.pooler_output
    return caps


def tanh_merger(m, last_hidden):
    mg = m.merger
    x = mg.norm(last_hidden).view(-1, mg.hidden_size)
    return mg.linear_fc2(torch.nn.functional.gelu(mg.linear_fc1(x), approximate="tanh"))


names = sorted(f for f in os.listdir(args.img) if (not only or f in only))
summary = {}
for name in names:
    path = os.path.join(args.img, name)
    d = os.path.join(args.out, name)
    os.makedirs(d, exist_ok=True)
    meta = {"image": name, "files": {}}
    t0 = time.time()
    try:
        rgb = ip.fetch_images(path)  # [3,H,W] (uint8, or uint16 for 16-bit PNG)
        meta["decoded"] = {"dtype": str(rgb.dtype).replace("torch.", ""), "H": int(rgb.shape[1]), "W": int(rgb.shape[2])}
        msgs = [{"role": "user", "content": [{"type": "image", "path": path}, {"type": "text", "text": PROMPT}]}]
        o = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, add_generation_prompt=True, return_tensors="pt")
    except Exception as e:  # HF rejects this image
        meta["hf_error"] = f"{type(e).__name__}: {e}"
        json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
        summary[name] = meta["hf_error"][:100]
        print(f"{name}: HF error {meta['hf_error'][:120]}", flush=True)
        continue
    # standalone processor on the decoded tensor must equal the chat path
    o2 = ip(images=rgb, return_tensors="pt")
    assert torch.equal(o2["pixel_values"], o["pixel_values"]) and torch.equal(o2["image_grid_thw"], o["image_grid_thw"])
    grid = o["image_grid_thw"]
    gt, gh, gw = [int(v) for v in grid[0]]
    rh, rw = gh * 16, gw * 16
    # do the resize step exactly as _preprocess does (SizeDict from the processor's merged kwargs)
    from transformers.image_utils import SizeDict
    sz = SizeDict(**(ip.size if isinstance(ip.size, dict) else ip.size.__dict__))
    resized = ip.resize(images=rgb[None], size=sz, resample=ip.resample, factor=32)[0]
    assert tuple(resized.shape[-2:]) == (rh, rw), (resized.shape, rh, rw)
    pv = o["pixel_values"]
    if rgb.dtype == torch.uint8:
        wr(d, "rgb_u8", rgb.permute(1, 2, 0).numpy(), meta)
        wr(d, "resized_u8", resized.numpy(), meta)
    wr(d, "pixel_values_f32", pv.numpy(), meta)
    ids = o["input_ids"][0]
    pos, delta = rope_index(o["input_ids"], o["mm_token_type_ids"], grid)
    n_img = int((ids == cfg.image_token_id).sum())
    meta.update({
        "resized": {"h": rh, "w": rw}, "grid_thw": [gt, gh, gw], "n_patches": gt * gh * gw,
        "n_image_tokens": n_img, "prompt_text": proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "image", "path": path}, {"type": "text", "text": PROMPT}]}],
            tokenize=False, add_generation_prompt=True),
        "input_ids": ids.tolist(), "mm_token_type_ids": o["mm_token_type_ids"][0].tolist(),
        "rope_pos_thw": pos.tolist(), "rope_delta": delta,
    })
    assert n_img == gh * gw // 4
    if not args.skip_tower:
        cap = name in layers
        c32 = run_tower(tower(torch.float32), pv, grid, torch.float32, cap)
        for k, v in c32.items():
            wr(d, f"{k}_f32", v.float().cpu().numpy(), meta)
        cb = run_tower(tower(torch.bfloat16), pv, grid, torch.bfloat16, False)
        wr(d, "merger_bf16", cb["merger"].cpu().view(torch.int16).numpy().view(np.uint16), meta)
        if name in f64set:
            c64 = run_tower(tower(torch.float64), pv, grid, torch.float64, cap)
            for k, v in c64.items():
                if k == "merger" or cap:
                    wr(d, f"{k}_f64", v.cpu().numpy(), meta)
            m64 = tower(torch.float64)
            last = c64["block26"] if cap else None
            if last is None:
                # re-run once capturing only the last block for the tanh comparison
                hk = {}
                h = m64.blocks[-1].register_forward_hook(lambda mod, i, o_: hk.__setitem__("x", o_))
                m64(pv.to(device=dev, dtype=torch.float64), grid_thw=grid.to(dev))
                h.remove(); last = hk["x"]
            wr(d, "merger_tanh_f64", tanh_merger(m64, last).cpu().numpy(), meta)
            ref = c64["merger"].cpu().double()
            def st(x):
                e = (x.cpu().double() - ref).abs()
                return {"max_abs": float(e.max()), "mean_abs": float(e.mean()),
                        "rel_l2": float(torch.linalg.vector_norm(x.cpu().double() - ref) / torch.linalg.vector_norm(ref))}
            meta["merger_err_vs_f64"] = {
                "f32": st(c32["merger"]), "bf16": st(cb["merger"].float()),
                "tanh_gelu_f64": st(torch.from_numpy(np.fromfile(os.path.join(d, "merger_tanh_f64"), dtype=np.float64)).view_as(ref)),
                "ref_abs_mean": float(ref.abs().mean()), "ref_abs_max": float(ref.abs().max())}
    meta["seconds"] = round(time.time() - t0, 2)
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    summary[name] = {"decoded": meta["decoded"], "resized": meta["resized"], "grid": meta["grid_thw"],
                     "tokens": n_img, "err": meta.get("merger_err_vs_f64")}
    print(f"{name}: {meta['decoded']} -> {rh}x{rw} grid {gh}x{gw} tokens {n_img} ({meta['seconds']} s)"
          + (f" err {json.dumps(meta['merger_err_vs_f64'])}" if "merger_err_vs_f64" in meta else ""), flush=True)
json.dump(summary, open(os.path.join(args.out, f"summary_{args.device}.json"), "w"), indent=1)
