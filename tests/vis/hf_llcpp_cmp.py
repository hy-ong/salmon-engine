#!/usr/bin/env python3
"""Side evidence: compare llama.cpp mtmd image embeddings (llcpp_mtmd_dump.cpp) with the HF reference
(hf_ref.py) and split the difference into llama.cpp's known departures from HF, one at a time:

  decoder  stb_image instead of libjpeg-turbo (JPEG only; PNG decodes are identical)
  exif     llama.cpp ignores the EXIF orientation (grids then differ, not comparable)
  resize   Pillow-style bicubic (22-bit weights) instead of torch's uint8 antialias bicubic (int16 weights)
  gelu     merger GELU tanh instead of erf
  numeric  what is left: ggml graph with BF16 weights vs HF fp32

Every tower run here is HF's own vision tower in fp32 on CPU; only the input pixels / merger GELU change.

usage: hf_llcpp_cmp.py --hf <dir> --ref <ref dir> --emb <llcpp emb dir> --src <salmon-engine repo> [--only a,b] [--device cuda]
"""
import argparse, atexit, ctypes, json, os, shutil, subprocess, tempfile
import numpy as np
import torch
from PIL import Image
from transformers import AutoConfig, AutoModel
from safetensors.torch import load_file

ap = argparse.ArgumentParser()
for k in ("hf", "ref", "emb", "src"):
    ap.add_argument("--" + k, required=True)
ap.add_argument("--only", default="")
ap.add_argument("--device", default="cpu")
a = ap.parse_args()
torch.set_grad_enabled(False)

# stb_image decode exactly as llama.cpp does (3 channels, no EXIF)
tmp = tempfile.mkdtemp(prefix="va-stb-")
atexit.register(shutil.rmtree, tmp, True)
helper = os.path.join(tmp, "stbdec.c")
open(helper, "w").write('#include <string.h>\n#define STB_IMAGE_IMPLEMENTATION\n#define STBI_NO_STDIO\n'
                        '#include "third_party/stb_image.h"\n'
                        'int stbdec(const unsigned char *b, int n, int *w, int *h, unsigned char *out, int cap) {\n'
                        '  int c; unsigned char *p = stbi_load_from_memory(b, n, w, h, &c, 3); if (!p) return -1;\n'
                        '  if (*w * *h * 3 > cap) { stbi_image_free(p); return -2; }\n'
                        '  memcpy(out, p, (size_t)*w * *h * 3); stbi_image_free(p); return 0; }\n')
so = os.path.join(tmp, "stbdec.so")
subprocess.check_call(["gcc", "-O2", "-fPIC", "-shared", "-w", "-I" + os.path.join(a.src, "src"), helper, "-o", so, "-lm"])
lib = ctypes.CDLL(so)


def stb_decode(path):
    b = open(path, "rb").read()
    cap = 1 << 27
    out = ctypes.create_string_buffer(cap)
    w, h = ctypes.c_int(), ctypes.c_int()
    rc = lib.stbdec(b, len(b), ctypes.byref(w), ctypes.byref(h), out, cap)
    assert rc == 0, (path, rc)
    return np.frombuffer(out.raw[:w.value * h.value * 3], dtype=np.uint8).reshape(h.value, w.value, 3)


cfg = AutoConfig.from_pretrained(a.hf)
m = AutoModel.from_config(cfg.vision_config, attn_implementation="sdpa")
m.load_state_dict({k[len("model.visual."):]: v for k, v in load_file(os.path.join(a.hf, "visual.safetensors")).items()})
m = m.float().eval().to(a.device)
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False


def patchify(chw_u8, gh, gw):
    x = (torch.from_numpy(chw_u8.astype(np.float32)) - 127.5) / 127.5
    x = x.unsqueeze(0).repeat(2, 1, 1, 1)  # t, c, h, w
    x = x.view(1, 2, 3, gh // 2, 2, 16, gw // 2, 2, 16)
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return x.reshape(gh * gw, 1536)


def tower(chw_u8, grid, gelu):
    gh, gw = grid[1], grid[2]
    pv = patchify(chw_u8, gh, gw)
    if gelu == "erf":
        return m(pv.to(a.device), grid_thw=torch.tensor([grid]).to(a.device)).pooler_output.double().cpu()
    caps = {}
    hk = m.blocks[-1].register_forward_hook(lambda mod, i, o: caps.__setitem__("last", o))
    m(pv.to(a.device), grid_thw=torch.tensor([grid]).to(a.device))
    hk.remove()
    mg = m.merger
    x = mg.norm(caps["last"]).view(-1, mg.hidden_size)
    return mg.linear_fc2(torch.nn.functional.gelu(mg.linear_fc1(x), approximate="tanh")).double().cpu()


def resize(hwc, w, h, how):
    if how == "pillow":
        return np.asarray(Image.fromarray(hwc).resize((w, h), Image.BICUBIC)).transpose(2, 0, 1).copy()
    import torchvision.transforms.v2.functional as tvF
    t = torch.from_numpy(hwc).permute(2, 0, 1).contiguous()
    return tvF.resize(t, [h, w], interpolation=tvF.InterpolationMode.BICUBIC, antialias=True).numpy()


def st(x, r):
    return {"max_abs": float((x - r).abs().max()), "mean_abs": float((x - r).abs().mean()),
            "rel_l2": float(torch.linalg.vector_norm(x - r) / torch.linalg.vector_norm(r))}


only = set(filter(None, a.only.split(",")))
img_dir = os.path.join(a.src, "tests", "vis", "img")
out = {}
for f in sorted(os.listdir(a.emb)):
    if not f.endswith(".emb_f32"):
        continue
    name = f[:-len(".emb_f32")]
    if (only and name not in only) or not os.path.exists(os.path.join(a.ref, name, "merger_f32")):
        continue
    meta = json.load(open(os.path.join(a.ref, name, "meta.json")))
    grid = meta["grid_thw"]
    h, w = meta["resized"]["h"], meta["resized"]["w"]
    ll = torch.from_numpy(np.fromfile(os.path.join(a.emb, f), dtype=np.float32)).double()
    n_tok = grid[1] * grid[2] // 4
    rec = {"hf_tokens": n_tok, "llcpp_tokens": ll.numel() // 2048}
    if ll.numel() != n_tok * 2048:
        rec["note"] = "token count differs (EXIF orientation ignored by llama.cpp or different grid); not compared"
        out[name] = rec
        print(name, json.dumps(rec), flush=True)
        continue
    ll = ll.view(n_tok, 2048)
    ref = torch.from_numpy(np.fromfile(os.path.join(a.ref, name, "merger_f32"), dtype=np.float32)).double().view(n_tok, 2048)
    hf_rgb = np.fromfile(os.path.join(a.ref, name, "rgb_u8"), dtype=np.uint8).reshape(meta["decoded"]["H"], meta["decoded"]["W"], 3)
    stb_rgb = stb_decode(os.path.join(img_dir, name)) if name.lower().endswith(".jpg") else hf_rgb
    if stb_rgb.shape != hf_rgb.shape:
        rec["note"] = "stb decode shape differs from HF (EXIF)"
        out[name] = rec
        print(name, json.dumps(rec), flush=True)
        continue
    rec["llcpp_vs_hf"] = st(ll, ref)
    t_pil = resize(hf_rgb, w, h, "pillow")
    t_torch = np.fromfile(os.path.join(a.ref, name, "resized_u8"), dtype=np.uint8).reshape(3, h, w)
    pv_ref = torch.from_numpy(np.fromfile(os.path.join(a.ref, name, "pixel_values_f32"), dtype=np.float32)).view(-1, 1536)
    assert torch.equal(patchify(t_torch, grid[1], grid[2]), pv_ref), name  # this script's patchify == HF's
    rec["resize_pixels_differ_frac"] = float((t_pil != t_torch).mean())
    rec["resize_pixels_max_lsb"] = int(np.abs(t_pil.astype(int) - t_torch.astype(int)).max())
    rec["only_resize"] = st(tower(t_pil, grid, "erf"), ref)
    if meta.get("merger_err_vs_f64", {}).get("tanh_gelu_f64"):
        rec["only_gelu"] = meta["merger_err_vs_f64"]["tanh_gelu_f64"]
    if stb_rgb is not hf_rgb:
        rec["only_decoder"] = st(tower(resize(stb_rgb, w, h, "torch"), grid, "erf"), ref)
    emu = tower(resize(stb_rgb, w, h, "pillow"), grid, "tanh")  # every llama.cpp departure, HF fp32 numerics
    rec["all_departures_fp32"] = st(emu, ref)
    rec["numeric_llcpp_vs_emulation"] = st(ll, emu)
    rec["hf_bf16_native"] = meta.get("merger_err_vs_f64", {}).get("bf16")
    out[name] = rec
    print(name, json.dumps(rec), flush=True)
json.dump(out, open(os.path.join(a.emb, "llcpp_cmp.json"), "w"), indent=1)
