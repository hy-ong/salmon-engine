#!/usr/bin/env python3
"""Collect RESULT lines from results/<config>/<run>.txt into markdown tables.

usage: aggregate.py <results-dir> [config ...] > summary.md
Columns are <config>/<run-suffix> (e.g. 580.178/13.0); rows are
bench | params | metric; cells are "median (min-max)".
"""
import glob
import os
import sys
from collections import OrderedDict, defaultdict

root = sys.argv[1]
cfgs = sys.argv[2:] or sorted(os.listdir(root))
rows = OrderedDict()
cols = []
for cfg in cfgs:
    for path in sorted(glob.glob(os.path.join(root, cfg, "*.txt"))):
        run = os.path.basename(path)[:-4]
        for line in open(path, errors="replace"):
            if not line.startswith("RESULT\t"):
                continue
            f = line.rstrip("\n").split("\t")
            if len(f) < 9:
                continue
            _, bench, params, metric, med, mn, mx, unit, n = f[:9]
            # fold the toolkit suffix into the column, the run name into the row
            base, _, tk = run.partition(".")
            col = f"{cfg}/{tk or '-'}"
            if col not in cols:
                cols.append(col)
            key = (bench, base, params, metric, unit)
            rows.setdefault(key, {})[col] = (float(med), float(mn), float(mx))


def cell(v):
    if v is None:
        return ""
    med, mn, mx = v
    if mn == mx:
        return f"{med:.4g}"
    return f"{med:.4g} ({mn:.4g}-{mx:.4g})"


by_bench = defaultdict(list)
for k, v in rows.items():
    by_bench[k[0]].append((k, v))
for bench, items in by_bench.items():
    used = [c for c in cols if any(c in v for _, v in items)]
    print(f"\n### {bench}\n")
    print("| run | params | metric | unit | " + " | ".join(used) + " |")
    print("|" + "---|" * (4 + len(used)))
    for (b, run, params, metric, unit), v in items:
        print(f"| {run} | {params} | {metric} | {unit} | " +
              " | ".join(cell(v.get(c)) for c in used) + " |")
