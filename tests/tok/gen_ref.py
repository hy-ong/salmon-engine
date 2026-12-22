#!/usr/bin/env python3
"""Qwen4 tokenizer 的黃金檔：tests/tok/corpus/* → tests/tok/ref/*.ids（逗號分隔的 token id，同 tokcheck 的輸出）。

用官方的 tiktoken tokenizer（tokenization_qwen4.py 的做法：tiktoken.model + 同一個 pretokenize regex + 特殊 token），
整個檔案以 allowed_special="all" 編碼（tokcheck 也認得特殊 token）。只需要 tiktoken，不用 transformers。

用法：python3 tests/tok/gen_ref.py TIKTOKEN_MODEL TOKENIZER_CONFIG_JSON
  TIKTOKEN_MODEL         https://huggingface.co/Qwen/Qwen4-35B-A3B 的 tiktoken.model
  TOKENIZER_CONFIG_JSON  同一個 repo 的 tokenizer_config.json（added_tokens_decoder）
"""

import json
import os
import sys

import tiktoken
from tiktoken.load import load_tiktoken_bpe

# tokenization_qwen4.Qwen4Tokenizer.pat_str
PAT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


class Qwen4Tok:
    """tokenization_qwen4.Qwen4Tokenizer 的 tokenize_segment / decode（encoding_qwen4.TokenizerProtocol）"""

    def __init__(self, model_path, config_path):
        ranks = load_tiktoken_bpe(model_path)
        known = {int(k): v["content"] for k, v in json.load(open(config_path))["added_tokens_decoder"].items()}
        first = len(ranks)
        specials = {known.get(i, f"<|reserved_token_{i}|>"): i for i in range(first, first + 276)}
        self.model = tiktoken.Encoding(name="qwen4", pat_str=PAT, mergeable_ranks=ranks, special_tokens=specials)
        assert self.model.n_vocab == 248320, self.model.n_vocab

    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return self.model.encode(text, allowed_special="all")
        return self.model.encode(text, disallowed_special=())

    def decode(self, ids, **kw):
        return self.model.decode([ids] if isinstance(ids, int) else list(ids))


def main():
    tok = Qwen4Tok(sys.argv[1], sys.argv[2])
    here = os.path.dirname(os.path.abspath(__file__))
    for name in sorted(os.listdir(os.path.join(here, "corpus"))):
        text = open(os.path.join(here, "corpus", name), "rb").read().decode("utf-8")
        ids = tok.tokenize_segment(text, allow_special=True)
        assert tok.decode(ids) == text
        with open(os.path.join(here, "ref", name + ".ids"), "w") as f:
            f.write(",".join(map(str, ids)) + "\n")
        print(f"{name}: {len(ids)} tokens")


if __name__ == "__main__":
    main()
