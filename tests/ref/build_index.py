#!/usr/bin/env python3
"""Turn the raw qwental/refdump output in refs/ into flat little-endian files plus index.json.

Usage: python3 tests/ref/build_index.py <refs dir>
Needs numpy (e.g. `uv run --with numpy python3 tests/ref/build_index.py refs`).

Input (written by tests/ref/gen_refs.sh):
  <refs>/<prompt>/{dec,pf}/logits.bin, gen.ids          greedy decode, 8 steps
  <refs>/<prompt>/dec/prompt_logits.bin                  logits after every prompt token (decode path)
  <refs>/p1_zh/dec_trace/pos<P>.{trace,ref,layers}.bin   per-layer trace (decode path)
  <refs>/p1_zh/pf_dump/pfpos<P>.layers.bin               per-layer residual (prefill path)
  <refs>/ppl/q300_{pf150,dec}.logits.bin                 QW_PPL_DUMP logits
  <refs>/long/<d>_<L>.ids, <d>_<L>.{def,int8}.logits.bin  long-context QW_PPL_DUMP logits (last 64 positions)
  <refs>/spec/<p>.{auto,conf}.{dump,stats,out}            DFlash2 QW_SPEC_DUMP / QW_SPEC_STATS / run output
  <refs>/share_idle/{def,int8}/result.json                bench/share_idle.py result
Output:
  <refs>/<prompt>/trace/pos<P>/*.bin  flat tensors (see README.md)
  <refs>/ppl/*.nll.bin                per-token NLL, float64
  <refs>/long/*.nll.bin               per-token NLL of the long-context runs, float64
  <refs>/index.json                   every tensor: name, file, shape, dtype, prompt, mode, step, position, layer
"""
import json
import os
import re
import sys

import numpy as np

V = 248320
NL, HC, D, E, TOPK = 48, 4, 2560, 512, 10
TR_REC = HC * D * 4 + D * 2
PROMPTS = ["p1_zh", "p2_en", "p3_code"]
LONG_DOMAINS = {"code": "ninfer-ppl-1m-v1 ninfer-00 (C++/CUDA)", "en": "ninfer-ppl-1m-v1 pg19-00 (English book)",
                "zh": "ninfer-ppl-1m-v1 zhwiki-00 (Chinese Wikipedia)"}
LONG_LENS = [8192, 32768, 48128]
LONG_TAIL = 64  # decoded positions at the end of each long run (QW_PPL_PF = L - 64)
SPEC_PROMPTS = ["p1_zh", "p2_en", "p3_code", "long_code"]
SPEC_POLICIES = ["auto", "conf"]
SPEC_R_FIELDS = 23  # "R" + ns src nd j df_have + path×7 + prob×7 + gpu_ms skip wall_ms


def nll_rows(lg, toks, first):
    """NLL (float64) of toks[first + r + 1] given row r of lg."""
    out = []
    for r in range(lg.shape[0]):
        L = lg[r].astype(np.float64)
        mx = L.max()
        out.append(np.log(np.exp(L - mx).sum()) + mx - L[toks[first + r + 1]])
    return np.array(out)


def parse_spec_dump(path):
    """QW_SPEC_DUMP file -> (rounds: list of R-line fields, np, generated ids). Raises on a malformed file."""
    rounds, s_line = [], None
    for line in open(path):
        f = line.split()
        if not f:
            continue
        if f[0] == "R":
            assert len(f) == SPEC_R_FIELDS, (path, line)
            rounds.append(f[1:])
        elif f[0] == "S":
            assert s_line is None, (path, "two S lines")
            s_line = f[1:]
        else:
            raise AssertionError((path, line))
    assert s_line is not None, (path, "no S line")
    return rounds, int(s_line[0]), [int(x) for x in s_line[1:]]


def parse_spec_stats(path):
    """[stats] lines of QW_SPEC_STATS (stderr) -> dict."""
    st = {"lines": [l.rstrip("\n") for l in open(path, errors="replace") if l.startswith("[stats]")]}
    for l in st["lines"]:
        m = re.match(r"\[stats\] (\d+) 輪、生成 (\d+)、每輪平均 ([\d.]+)", l)
        if m:
            st.update(rounds=int(m[1]), gen=int(m[2]), tokens_per_round=float(m[3]))
        m = re.match(r"\[stats\] (DFlash2|後綴)：(\d+) 輪，平均猜 ([\d.]+)、接受 ([\d.]+)；接受數分布 (.*)", l)
        if m:
            st["dflash2" if m[1] == "DFlash2" else "suffix"] = {
                "rounds": int(m[2]), "mean_drafted": float(m[3]), "mean_accepted": float(m[4]),
                "accepted_hist": {int(k): int(v) for k, v in (x.split(":") for x in m[5].split())}}
    assert "rounds" in st, (path, "no [stats] summary line")
    return st
HERE = os.path.dirname(os.path.abspath(__file__))


def ids(path):
    return [int(x) for x in open(path).read().strip().split(",") if x]


def main(refs):
    index = []

    def add(name, rel, arr_or_shape, dtype, **meta):
        shape = list(arr_or_shape.shape) if hasattr(arr_or_shape, "shape") else list(arr_or_shape)
        path = os.path.join(refs, rel)
        nbytes = os.path.getsize(path)
        assert nbytes == int(np.prod(shape)) * np.dtype(dtype).itemsize, (rel, shape, dtype, nbytes)
        ent = {"name": name, "file": rel, "shape": shape, "dtype": dtype, "bytes": nbytes}
        ent.update({k: v for k, v in meta.items()})
        index.append(ent)

    def save(rel, arr, name, **meta):
        path = os.path.join(refs, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        arr = np.ascontiguousarray(arr)
        arr.astype(arr.dtype.newbyteorder("<")).tofile(path)
        add(name, rel, arr, arr.dtype.name, **meta)

    prompts = {}
    for p in PROMPTS:
        pid = ids(os.path.join(HERE, "prompts", p + ".ids"))
        prompts[p] = {"ids": pid, "n": len(pid)}
        for mode in ("dec", "pf"):
            d = os.path.join(refs, p, mode)
            gen = ids(os.path.join(d, "gen.ids"))
            prompts[p]["gen_" + mode] = gen
            add("logits", f"{p}/{mode}/logits.bin", (8, V), "float32", prompt=p, mode=mode, step="0..7",
                position=f"{len(pid) - 1}..{len(pid) + 6}",
                note="row k = logits that pick generated token k (row 0 = after the last prompt token)")
        add("prompt_logits", f"{p}/dec/prompt_logits.bin", (len(pid), V), "float32", prompt=p, mode="dec",
            position=f"0..{len(pid) - 1}", note="row i = logits after feeding prompt token i (decode path)")

    # per-layer trace, prompt 1, decode path
    p = "p1_zh"
    n = prompts[p]["n"]
    tdir = os.path.join(refs, p, "dec_trace")
    for f in sorted(os.listdir(tdir)):
        if not f.endswith(".trace.bin"):
            continue
        pos = int(f[3:].split(".")[0])
        what = "prefill position (prompt token fed one at a time)" if pos < n else f"decode step {pos - n + 1} (generated token {pos - n} fed)"
        meta = dict(prompt=p, mode="dec", position=pos, step=pos - n + 1 if pos >= n else None, kind=what)
        raw = np.fromfile(os.path.join(tdir, f), np.uint8).reshape(NL, 2, TR_REC)
        th = raw[:, :, : HC * D * 4].copy().view("<f4").reshape(NL, 2, HC, D)
        to = raw[:, :, HC * D * 4 :].copy().view("<f2").reshape(NL, 2, D).astype(np.float32)
        lay = np.fromfile(os.path.join(tdir, f"pos{pos}.layers.bin"), "<f4").reshape(NL, HC, D)
        ref = np.fromfile(os.path.join(tdir, f"pos{pos}.ref.bin"), "<u4")
        o = 0
        rlog = ref[o : o + NL * 513].view("<f4").reshape(NL, 513); o += NL * 513
        sel = ref[o : o + NL * 332].reshape(NL, 332); o += NL * 332
        blk = {}
        for k in ("ple_h_in", "ple_h_out", "ple_gated", "h_premix", "final_h"):
            blk[k] = ref[o : o + HC * D].view("<f4").reshape(HC, D); o += HC * D
        x = ref[o : o + D // 2].copy().view("<f2").astype(np.float32); o += D // 2
        assert o == ref.size
        assert (sel[:, 0] == TOPK).all()
        tid = sel[:, 1 : 1 + TOPK].astype(np.int32)
        w = sel[:, 321:332].copy().view("<f4")
        top = np.stack([np.argsort(-rlog[l, :E], kind="stable")[:TOPK] for l in range(NL)])
        assert (top == tid).all(), "router top-k from logits != engine selection"
        assert np.array_equal(blk["ple_h_in"], lay[0]) and np.array_equal(blk["ple_h_out"], th[1, 0])
        assert np.array_equal(blk["final_h"], lay[NL - 1])
        out = f"{p}/trace/pos{pos}"
        L = "0..47"
        save(f"{out}/resid_in.bin", th[:, 0], "resid_in", layer=L, **meta,
             note="HC residual entering the layer's mixer (after PLE on layer 1) [layer][stream][dim]")
        save(f"{out}/resid_mid.bin", th[:, 1], "resid_mid", layer=L, **meta,
             note="HC residual after the attention/DeltaNet residual update, before MoE")
        save(f"{out}/resid_out.bin", lay, "resid_out", layer=L, **meta, note="HC residual after the layer (after the MoE residual update)")
        save(f"{out}/mixer_out.bin", to[:, 0], "mixer_out", layer=L, **meta,
             note="attention (l%4==3) or DeltaNet output (o_proj result), FP16 in qwental, widened to FP32")
        save(f"{out}/moe_out.bin", to[:, 1], "moe_out", layer=L, **meta, note="MoE output (routed + shared), FP16 in qwental, widened to FP32")
        save(f"{out}/router_logits.bin", rlog, "router_logits", layer=L, **meta, note="[layer][512 experts + shared-expert gate logit]")
        save(f"{out}/router_ids.bin", tid, "router_ids", layer=L, **meta, note="top-10 expert ids in rank order (ties -> lower id)")
        save(f"{out}/router_weights.bin", w[:, :TOPK], "router_weights", layer=L, **meta, note="softmax over the top-10 logits, rank order")
        save(f"{out}/shared_gate.bin", w[:, TOPK], "shared_gate", layer=L, **meta, note="sigmoid(shared-expert gate logit)")
        save(f"{out}/ple_h_in.bin", blk["ple_h_in"], "ple_h_in", layer=1, **meta, note="HC residual before PLE (= resid_out[0])")
        save(f"{out}/ple_h_out.bin", blk["ple_h_out"], "ple_h_out", layer=1, **meta, note="HC residual after PLE (= resid_in[1])")
        save(f"{out}/ple_gated.bin", blk["ple_gated"], "ple_gated", layer=1, **meta, note="PLE gated value before the conv tail")
        save(f"{out}/final_h.bin", blk["final_h"], "final_h", layer=None, **meta, note="final HC residual (= resid_out[47])")
        save(f"{out}/final_x.bin", x, "final_x", layer=None, **meta,
             note="final hidden state = lm_head input (mixer hyper-connection output), FP16 in qwental, widened to FP32")

    # prefill-path residuals for comparison
    pdir = os.path.join(refs, p, "pf_dump")
    for f in sorted(os.listdir(pdir)):
        if f.startswith("pfpos") and f.endswith(".layers.bin"):
            pos = int(f[5:].split(".")[0])
            add("resid_out", f"{p}/pf_dump/{f}", (NL, HC, D), "float32", prompt=p, mode="pf", position=pos, layer="0..47",
                note="HC residual after each layer, batched prefill path (not bitwise equal to decode)")

    # PPL
    q = ids(os.path.join(HERE, "prompts", "q300.ids"))
    ppl = {}
    for tag, first, start in (("pf150", 149, 149), ("dec", 0, 32)):
        lg = np.fromfile(os.path.join(refs, "ppl", f"q300_{tag}.logits.bin"), "<f4").reshape(-1, V)
        add("ppl_logits", f"ppl/q300_{tag}.logits.bin", lg, "float32", prompt="q300", mode=tag,
            position=f"{first}..{first + lg.shape[0] - 1}", note="QW_PPL_DUMP: row r = logits after token first+r")
        nll = []
        for r in range(lg.shape[0]):
            i = first + r
            if i < start or i + 1 >= len(q):
                continue
            L = lg[r].astype(np.float64)
            mx = L.max()
            nll.append(np.log(np.exp(L - mx).sum()) + mx - L[q[i + 1]])
        nll = np.array(nll)
        save(f"ppl/q300_{tag}.nll.bin", nll, "ppl_nll", prompt="q300", mode=tag, position=f"{start}..{len(q) - 2}",
             note="per-token NLL (float64) of token i+1 given logits at i")
        ppl[tag] = {"tokens": int(nll.size), "mean_nll": float(nll.mean()), "ppl": float(np.exp(nll.mean())), "scored_from": start}

    def add_text(name, rel, fmt, **meta):
        path = os.path.join(refs, rel)
        ent = {"name": name, "file": rel, "format": fmt, "dtype": "text", "bytes": os.path.getsize(path)}
        ent.update(meta)
        index.append(ent)

    # long-context logits (raw text, batched prefill of L - 64 tokens, then 64 decode steps)
    long = {}
    for d in LONG_DOMAINS:
        for n in LONG_LENS:
            tag = f"{d}_{n}"
            if not os.path.exists(os.path.join(refs, "long", f"{tag}.def.logits.bin")):
                continue
            toks = ids(os.path.join(refs, "long", f"{tag}.ids"))
            assert len(toks) == n, (tag, len(toks))
            add_text("long_ids", f"long/{tag}.ids", "ids", shape=[n], prompt=tag,
                     note=f"first {n} tokens of {LONG_DOMAINS[d]}, GGUF tokenizer, no chat template, comma-separated")
            first = n - LONG_TAIL - 1
            ent = {"n": n, "source": LONG_DOMAINS[d], "prefill": n - LONG_TAIL, "rows": f"{first}..{n - 2}"}
            lgs = {}
            for cfg in ("def", "int8"):
                lg = np.fromfile(os.path.join(refs, "long", f"{tag}.{cfg}.logits.bin"), "<f4").reshape(-1, V)
                assert lg.shape[0] == LONG_TAIL, (tag, cfg, lg.shape)
                lgs[cfg] = lg
                settings = "QW_INT8=1 (= serve --int8)" if cfg == "int8" else "default"
                add("long_logits", f"long/{tag}.{cfg}.logits.bin", lg, "float32", prompt=tag, mode=cfg,
                    position=f"{first}..{n - 2}",
                    note=f"QW_PPL=1 QW_PPL_PF={n - LONG_TAIL} QW_PPL_DUMP, {settings}: row 0 = logits after the batched prefill "
                         f"of tokens 0..{first}, row r = after decoding token {first}+r")
                nll = nll_rows(lg, toks, first)
                save(f"long/{tag}.{cfg}.nll.bin", nll, "long_nll", prompt=tag, mode=cfg, position=f"{first + 1}..{n - 1}",
                     note="per-token NLL (float64) of token first+r+1 given row r")
                ent[cfg] = {"tokens": int(nll.size), "mean_nll": float(nll.mean()), "ppl": float(np.exp(nll.mean())),
                            "argmax_row0": int(lg[0].argmax())}
            a, b = lgs["def"].astype(np.float64), lgs["int8"].astype(np.float64)
            pa = np.exp(a - a.max(1, keepdims=True)); pa /= pa.sum(1, keepdims=True)
            lb = b - b.max(1, keepdims=True); lb -= np.log(np.exp(lb).sum(1, keepdims=True))
            kl = (pa * (np.log(np.maximum(pa, 1e-300)) - lb)).sum(1)
            ent["def_vs_int8"] = {"top1_agree": float((a.argmax(1) == b.argmax(1)).mean()), "kl_mean": float(kl.mean()),
                                  "kl_max": float(kl.max()), "max_abs_logit_diff": float(np.abs(a - b).max())}
            long[tag] = ent

    # DFlash2 speculative decode dumps
    spec = {}
    for p in SPEC_PROMPTS:
        pid_path = os.path.join(refs, "spec", "long_code.ids") if p == "long_code" else os.path.join(HERE, "prompts", p + ".ids")
        if not os.path.exists(os.path.join(refs, "spec", f"{p}.auto.dump")):
            continue
        pid = ids(pid_path)
        if p == "long_code":
            add_text("spec_ids", "spec/long_code.ids", "ids", shape=[len(pid)], prompt=p,
                     note="32K-token chat prompt (long_code.request.json rendered like chat_render, thinking off)")
        spec[p] = {"n": len(pid)}
        gens = {}
        for pol in SPEC_POLICIES:
            rounds, np_, gen = parse_spec_dump(os.path.join(refs, "spec", f"{p}.{pol}.dump"))
            assert np_ == len(pid), (p, pol, np_, len(pid))
            st = parse_spec_stats(os.path.join(refs, "spec", f"{p}.{pol}.stats"))
            assert len(rounds) == st["rounds"], (p, pol, len(rounds), st["rounds"])
            gens[pol] = gen
            add_text("spec_dump", f"spec/{p}.{pol}.dump", "spec_dump", shape=[len(rounds)], prompt=p, mode=pol,
                     note="QW_SPEC_DUMP: per round 'R ns src nd j df_have path×7 prob×7 gpu_ms skip wall_ms', then 'S np generated ids…'")
            add_text("spec_stats", f"spec/{p}.{pol}.stats", "spec_stats", prompt=p, mode=pol, note="stderr of the run, QW_SPEC_STATS [stats] lines")
            st.update(gen_ids=len(gen), accepted=int(sum(int(r[3]) for r in rounds)))
            spec[p][pol] = st
        assert gens["auto"] == gens["conf"], (p, "greedy output differs between window policies")
        spec[p]["gen"] = gens["auto"]

    # bench/share_idle.py
    share = {}
    for v in ("def", "int8"):
        rp = os.path.join(refs, "share_idle", v, "result.json")
        if os.path.exists(rp):
            r = json.load(open(rp))
            share[v] = {k: r.get(k) for k in ("shared_body", "shared_prefix", "shared_aligned", "ok")}
            share[v]["late_cache_read"] = (r.get("late") or {}).get("cache_read_input_tokens")
            share[v]["expected_min_reuse"] = r["shared_aligned"] - 64 if "shared_aligned" in r else None

    msha = {}
    mp = os.path.join(refs, "long", "MODEL_SHA256")
    if os.path.exists(mp):
        for line in open(mp):
            h, f = line.split(None, 1)
            msha[os.path.basename(f.strip())] = h

    meta = {
        "source": "qwental 1.8.0 (5dcbf15) + tests/ref/qwental-trace.patch, Apple M5 Max, Metal",
        "source_long_spec": "qwental 1.8.0 unpatched build/wt-18/build/run (5dcbf15, same tree as tag v1.8.0 7ca8eec except Formula/)",
        "model": "SC117 Qwen3.8-Flash-Next-GSQ-RCO-abliterated IQ3_S GGUF (QW_GGUF_PARTS=all)",
        "model_sha256": msha,
        "prompts": prompts,
        "ppl": ppl,
        "long": long,
        "spec": spec,
        "share_idle": share,
        "tensors": index,
    }
    json.dump(meta, open(os.path.join(refs, "index.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(ppl))
    for t, e in long.items():
        print(t, f"def ppl {e['def']['ppl']:.4f}", f"int8 ppl {e['int8']['ppl']:.4f}", json.dumps(e["def_vs_int8"]))
    for p, e in spec.items():
        print(p, {pol: (e[pol]["rounds"], e[pol]["gen"], e[pol]["tokens_per_round"]) for pol in SPEC_POLICIES})
    if share:
        print("share_idle", json.dumps(share))
    print(len(index), "tensors")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "refs")
