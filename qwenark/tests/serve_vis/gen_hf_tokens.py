#!/usr/bin/env python3
"""tests/serve_vis/hf_tokens.txt：這個目錄的測試圖在 HF Qwen4VLProcessor 的 token 數 N（image_grid_thw 乘積 / 4，
每張圖預設上限 16384）。e2e.py 用來檢查 serve 的 usage / count_tokens（每張圖 N + 2）。
用法（VA 的 venv，tests/vis/README.md）：venv/bin/python tests/serve_vis/gen_hf_tokens.py HF_DIR"""
import os
import sys

from PIL import Image
from transformers import AutoProcessor

d = os.path.dirname(os.path.abspath(__file__))
ip = AutoProcessor.from_pretrained(sys.argv[1], trust_remote_code=True).image_processor
with open(os.path.join(d, "hf_tokens.txt"), "w") as f:
    f.write("# 圖  N（HF Qwen4VLProcessor：image_grid_thw 乘積 / 4；gen_hf_tokens.py）\n")
    for name in sorted(os.listdir(d)):
        if name.endswith((".png", ".jpg")):
            g = ip(images=[os.path.join(d, name)], return_tensors="pt")["image_grid_thw"][0].tolist()
            f.write(f"{name} {g[0] * g[1] * g[2] // 4}\n")
print(open(os.path.join(d, "hf_tokens.txt")).read())
