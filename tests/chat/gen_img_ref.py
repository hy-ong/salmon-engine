#!/usr/bin/env python3
"""帶圖的 Qwen4 chat 黃金檔：tests/chat/q4/img_*.json → *.hfids 與 *.n。

*.hfids：HF processor（Qwen4VLProcessor，processing_qwen4.py）apply_chat_template(tokenize=True, return_dict=True)
         的 input_ids（每個 <|image_pad|> 已展開成 N 個 248056），逗號分隔。
*.n    ：每張圖的 token 數 N（= image_grid_thw 的乘積 / 4），照「請求裡出現的順序」（salmon-engine chat.c 的圖片編號：
         訊息順序、區塊順序；tool 結果重排之前），逗號分隔。HF 照重排之後的順序展開，chattest 用 salmon-engine 的展開比對 .hfids。
（*.txt 與 *.ids（一張圖一個 248056）由 gen_golden.py 產生。）

用法（Spark，VA 的 venv：transformers 5.27.1）：
  venv/bin/python tests/chat/gen_img_ref.py HF_DIR
  HF_DIR：Qwen/Qwen4-35B-A3B 的 config.json、preprocessor_config.json、processor_config.json、processing_qwen4.py、
          tokenization_qwen4.py、encoding_qwen4.py、tokenizer_config.json、tiktoken.model（tests/vis/README.md）
"""

import os
import sys

from transformers import AutoProcessor

here = os.path.dirname(os.path.abspath(__file__))


def images_in_request_order(messages):
    out = []
    for m in messages:
        c = m.get("content")
        if not isinstance(c, list):
            continue
        for part in c:
            if isinstance(part, dict) and part.get("type") == "image_url":
                out.append(part["image_url"]["url"])
    return out


def main():
    import json

    proc = AutoProcessor.from_pretrained(sys.argv[1], trust_remote_code=True)
    ip = proc.image_processor
    d = os.path.join(here, "q4")
    for name in sorted(f for f in os.listdir(d) if f.startswith("img_") and f.endswith(".json") and not f.endswith(".anthropic.json")):
        body = json.load(open(os.path.join(d, name), encoding="utf-8"))
        kw = dict(add_generation_prompt=True, tokenize=True, return_dict=True)
        if body.get("reasoning_effort"):
            kw["reasoning_effort"] = body["reasoning_effort"]
        out = proc.apply_chat_template(body["messages"], tools=body.get("tools"), **kw)
        ids = [int(x) for x in out["input_ids"][0]]
        ns = []
        for url in images_in_request_order(body["messages"]):
            g = ip(images=[url], return_tensors="pt")["image_grid_thw"][0].tolist()
            ns.append(g[0] * g[1] * g[2] // 4)
        npad = sum(1 for x in ids if x == proc.image_token_id)
        assert npad == sum(ns), (name, npad, ns)
        base = os.path.join(d, name[:-5])
        with open(base + ".hfids", "w") as f:
            f.write(",".join(map(str, ids)) + "\n")
        with open(base + ".n", "w") as f:
            f.write(",".join(map(str, ns)) + "\n")
        print(f"{name}: {len(ids)} tokens, images {ns}")


if __name__ == "__main__":
    main()
