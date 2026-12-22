#!/usr/bin/env python3
"""Tiny loader for the qwental golden reference data (see tests/ref/README.md).

    from load import Refs
    r = Refs("refs")                                   # dir holding index.json and the .bin files
    lg = r.get("logits", prompt="p1_zh", mode="dec")   # numpy array [8, 248320] float32
    h = r.get("resid_out", prompt="p1_zh", mode="dec", position=28)   # [48, 4, 2560]
    r.find(name="router_ids")                          # matching index entries

Uses numpy when available; otherwise returns (array.array, shape).
Text entries (dtype "text") are returned as parsed by their "format": "ids" -> list of token ids, "spec_dump" ->
(rounds, np, generated ids), "spec_stats" -> list of [stats] lines.
CLI: python3 tests/ref/load.py [refs dir]   lists the tensors and checks file sizes (and the format of text entries).
"""
import array
import json
import os
import sys

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None

_CODES = {"float32": "f", "float64": "d", "int32": "i", "uint32": "I", "float16": None}


class Refs:
    def __init__(self, root):
        self.root = root
        with open(os.path.join(root, "index.json")) as f:
            self.meta = json.load(f)
        self.tensors = self.meta["tensors"]

    def find(self, **kw):
        return [t for t in self.tensors if all(t.get(k) == v for k, v in kw.items())]

    def entry(self, name, **kw):
        hits = self.find(name=name, **kw)
        if len(hits) != 1:
            raise KeyError(f"{name} {kw}: {len(hits)} matches")
        return hits[0]

    def load(self, ent):
        path = os.path.join(self.root, ent["file"])
        if ent["dtype"] == "text":
            return load_text(path, ent["format"])
        if np is not None:
            return np.fromfile(path, dtype=np.dtype(ent["dtype"]).newbyteorder("<")).reshape(ent["shape"])
        a = array.array(_CODES[ent["dtype"]])
        with open(path, "rb") as f:
            a.frombytes(f.read())
        if sys.byteorder != "little":
            a.byteswap()
        return a, ent["shape"]

    def get(self, name, **kw):
        return self.load(self.entry(name, **kw))

    def prompt_ids(self, prompt):
        return self.meta["prompts"][prompt]["ids"]


SPEC_R_FIELDS = 23  # "R" + ns src nd j df_have + path×7 + prob×7 + gpu_ms skip wall_ms


def load_text(path, fmt):
    with open(path, encoding="utf-8", errors="strict") as f:
        txt = f.read()
    if fmt == "ids":
        return [int(x) for x in txt.strip().split(",")]
    if fmt == "spec_dump":
        rounds, s = [], None
        for line in txt.splitlines():
            f = line.split()
            if f and f[0] == "R" and len(f) == SPEC_R_FIELDS:
                rounds.append([float(x) if "." in x else int(x) for x in f[1:]])
            elif f and f[0] == "S" and s is None:
                s = [int(x) for x in f[1:]]
            else:
                raise ValueError(f"{path}: bad line {line!r}")
        if s is None:
            raise ValueError(f"{path}: no S line")
        return rounds, s[0], s[1:]
    if fmt == "spec_stats":
        lines = [l for l in txt.splitlines() if l.startswith("[stats]")]
        if not lines:
            raise ValueError(f"{path}: no [stats] lines")
        return lines
    raise ValueError(f"{path}: unknown format {fmt}")


def check_text(r, t):
    """Parse a text entry and check it against its index entry."""
    try:
        v = r.load(t)
    except (ValueError, UnicodeDecodeError) as e:
        return str(e)
    if t["format"] == "ids" and len(v) != t["shape"][0]:
        return f"{len(v)} ids, index says {t['shape'][0]}"
    if t["format"] == "spec_dump":
        rounds, np_, _ = v
        if len(rounds) != t["shape"][0]:
            return f"{len(rounds)} rounds, index says {t['shape'][0]}"
        n = r.meta["spec"][t["prompt"]]["n"]
        if np_ != n:
            return f"S line says {np_} prompt tokens, index says {n}"
    return None


def main(root):
    r = Refs(root)
    bad = 0
    for t in r.tensors:
        size = os.path.getsize(os.path.join(root, t["file"]))
        ok = size == t["bytes"]
        err = check_text(r, t) if ok and t["dtype"] == "text" else None
        ok = ok and err is None
        bad += not ok
        if err:
            print("   ", err)
        print(f"{'ok ' if ok else 'BAD'} {t['name']:15s} {t.get('prompt', ''):8s} {str(t.get('mode', '')):6s} "
              f"pos={str(t.get('position', '')):10s} {t.get('format', t['dtype']):10s} {t.get('shape', '')} {t['file']}")
    print("ppl:", json.dumps(r.meta["ppl"]))
    for k in ("long", "share_idle"):
        if r.meta.get(k):
            print(f"{k}:", json.dumps(r.meta[k]))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "refs"))
