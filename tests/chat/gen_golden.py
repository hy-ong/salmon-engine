#!/usr/bin/env python3
"""Qwen4 chat 協定的黃金檔：tests/chat/q4/*.json（OpenAI Chat Completions 的 request body）→
tests/chat/q4/*.txt（官方 render_string）與 *.ids（官方逐 segment tokenize 的 token id，逗號分隔）。

以官方 encoding_qwen4.py（Qwen4ChatEncoder）為準：messages、tools 原樣傳入，add_generation_prompt=True，
reasoning_effort 取 body 的 reasoning_effort（沒有 = None，即預設 high）。tokenizer 同 tests/tok/gen_ref.py。
chattest 拿 salmon-engine 的 chat_from_openai + chat_render 排同一個 body：拿掉標記後要等於 .txt；給 GGUF 時 encode 要逐 id 等於 .ids。

用法：python3 tests/chat/gen_golden.py ENCODING_QWEN4_DIR TIKTOKEN_MODEL TOKENIZER_CONFIG_JSON
  ENCODING_QWEN4_DIR  放 encoding_qwen4.py 的目錄（https://huggingface.co/Qwen/Qwen4-35B-A3B）
"""

import json
import os
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "tok"))
sys.path.insert(0, sys.argv[1])
from encoding_qwen4 import Qwen4ChatEncoder  # noqa: E402
from gen_ref import Qwen4Tok  # noqa: E402


def main():
    enc = Qwen4ChatEncoder(Qwen4Tok(sys.argv[2], sys.argv[3]))
    d = os.path.join(here, "q4")
    # *.anthropic.json 是同一段對話的 Anthropic 寫法（chattest 比對到同一個 .txt），不另外產生
    for name in sorted(f for f in os.listdir(d) if f.endswith(".json") and not f.endswith(".anthropic.json")):
        body = json.load(open(os.path.join(d, name), encoding="utf-8"))
        kw = dict(add_generation_prompt=True, reasoning_effort=body.get("reasoning_effort"))
        segs = enc.encode(body["messages"], body.get("tools"), **kw)
        text = "".join(s.text for s in segs)
        ids = enc.to_tokens(segs)
        base = os.path.join(d, name[:-5])
        with open(base + ".txt", "w", encoding="utf-8", newline="") as f:
            f.write(text)
        with open(base + ".ids", "w") as f:
            f.write(",".join(map(str, ids)) + "\n")
        print(f"{name}: {len(segs)} segments, {len(ids)} tokens")


if __name__ == "__main__":
    main()
