#!/bin/bash
# Regenerate the qwental golden reference data on the Mac (see tests/ref/README.md).
# Usage: tests/ref/gen_refs.sh <qwental repo> <refs out dir> [stage …]
#   stages: m1 (the M1 refs: prompts, greedy logits, trace, q300 PPL), long (8K/32K/47K logits, default and INT8),
#   spec (DFlash2 QW_SPEC_DUMP / QW_SPEC_STATS), share (bench/share_idle.py); default: all four. index.json is rebuilt at the end.
# Needs: qwental worktree build/wt-18 at v1.8.0 (5dcbf15), the SC117 IQ3_S GGUF in <qwental>/models/sc117-gguf,
#   models/dflash2 (DFlash2 pack), uv (for numpy), and for `long` the ninfer perplexity corpus (NINFER_PPL, see README).
# Every model run takes the qwental GPU lock and a timeout, one at a time.
set -euo pipefail
Q=$(cd "$1" && pwd)
mkdir -p "$2"
R=$(cd "$2" && pwd)
shift 2
STAGES=${*:-m1 long spec share}
HERE=$(cd "$(dirname "$0")" && pwd)
P=$HERE/prompts
SRC=$Q/build/refdump-src
W=$Q/build/wt-18
NINFER_PPL=${NINFER_PPL:-$HOME/Documents/github/ninfer/eval/corpora/perplexity-1m}
has() { [[ " $STAGES " == *" $1 "* ]]; }

if pgrep -fl qwental-serve >/dev/null; then echo "qwental-serve is running; stop here (do not share the GPU with it)" >&2; exit 1; fi

export QW_GGUF=models/sc117-gguf QW_GGUF_PARTS=all
run() { lockf build/gpu.lock timeout "${T:-600}" env "$@" 2>&1 | tail -1; }
(cd "$W" && make build/run)

if has m1; then
# 1. Scratch copy of v1.8.0 with the trace patch (never committed to qwental)
if [ ! -x "$SRC/build/refdump" ]; then
  rm -rf "$SRC" && mkdir -p "$SRC"
  git -C "$Q/build/wt-18" archive 5dcbf15 | tar -xf - -C "$SRC"
  (cd "$SRC" && patch -p1 < "$HERE/qwental-trace.patch" && make build/run build/refdump)
fi
RD=$SRC/build/refdump
cd "$Q"

# 2. Prompts → token ids (Anthropic request, chat_render as in qwental-serve; thinking off)
for p in p1_zh p2_en p3_code; do "$RD" tok models/sc117-gguf "$P/$p.request.json" "$P/$p"; done

# 3. Greedy 8 tokens: token-by-token decode (dec) and batched prefill + decode (pf)
for p in p1_zh p2_en p3_code; do
  mkdir -p "$R/$p/dec" "$R/$p/pf"
  run REF_ALL_LOGITS=1 "$RD" run "$P/$p.ids" 8 "$R/$p/dec"
  run REF_PF=1 "$RD" run "$P/$p.ids" 8 "$R/$p/pf"
done

# 4. Prompt 1 per-layer trace (decode path): position 0, last prompt token, first generated token
n=$(tr ',' '\n' < "$P/p1_zh.ids" | grep -c .)
mkdir -p "$R/p1_zh/dec_trace" "$R/p1_zh/pf_dump"
run QW_TRACE=1 REF_DUMP=1 REF_TRACE_POS=0,$((n - 1)),$n "$RD" run "$P/p1_zh.ids" 8 "$R/p1_zh/dec_trace"
cmp "$R/p1_zh/dec/logits.bin" "$R/p1_zh/dec_trace/logits.bin" && echo "trace run: logits bitwise equal to the clean run"
run REF_PF=1 REF_PF_DUMP=0,$((n - 1)) "$RD" run "$P/p1_zh.ids" 8 "$R/p1_zh/pf_dump"
cmp "$R/p1_zh/pf/logits.bin" "$R/p1_zh/pf_dump/logits.bin" && echo "prefill dump run: logits bitwise equal to the clean run"

# 5. PPL on q300 with the unpatched v1.8.0 build/run: the regression setting (QW_PPL_PF=150) and pure decode
mkdir -p "$R/ppl"
run QW_PPL=1 QW_PPL_PF=150 QW_PPL_DUMP="$R/ppl/q300_pf150.logits.bin" build/wt-18/build/run @"$P/q300.ids" 0
run QW_PPL=1 QW_PPL_DUMP="$R/ppl/q300_dec.logits.bin" build/wt-18/build/run @"$P/q300.ids" 0

fi

cd "$Q"
TOKC=$R/long/bin/tokcheck
if has long || has spec; then
  mkdir -p "$R/long/bin" "$R/long/src" "$R/spec"
  (cd "$W" && clang -std=c23 -O2 -Isrc tools/tokcheck.c src/tok.c build/gpu_metal.o -o "$TOKC" -framework Metal -framework Foundation -framework IOKit)
fi

# 7. Long-context logits: raw text (no chat template), first L tokens of one ninfer-ppl-1m-v1 stream per domain.
#    The first L−64 tokens go through one batched prefill, the last 64 through qw_engine_step; QW_PPL_DUMP writes
#    the 64 rows of logits (positions L−65 … L−2). Default settings and QW_INT8=1 (= serve --int8, INT8 prefill only).
if has long; then
  [ -s "$R/long/MODEL_SHA256" ] || (cd models && shasum -a 256 sc117-gguf/*.gguf dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack \
    dflash2/draft_vocab.bin > "$R/long/MODEL_SHA256")
  cp "$NINFER_PPL/data/ninfer/00.txt" "$R/long/src/code.txt"
  cp "$NINFER_PPL/data/pg19/00.txt" "$R/long/src/en.txt"
  cp "$NINFER_PPL/data/zhwiki/00.txt" "$R/long/src/zh.txt"
  for d in code en zh; do
    QW_TOK_GGUF=models/sc117-gguf "$TOKC" "$R/long/src/$d.txt" > "$R/long/src/$d.all.ids"
    for L in 8192 32768 48128; do
      cut -d, -f1-$L "$R/long/src/$d.all.ids" > "$R/long/${d}_$L.ids"
      T=1200 run QW_PPL=1 QW_PPL_PF=$((L - 64)) QW_PPL_DUMP="$R/long/${d}_$L.def.logits.bin" "$W/build/run" @"$R/long/${d}_$L.ids" 0 | tee "$R/long/${d}_$L.def.txt"
      T=1200 run QW_INT8=1 QW_PPL=1 QW_PPL_PF=$((L - 64)) QW_PPL_DUMP="$R/long/${d}_$L.int8.logits.bin" "$W/build/run" @"$R/long/${d}_$L.ids" 0 | tee "$R/long/${d}_$L.int8.txt"
    done
  done
  (cd "$R/long" && shasum -a 256 src/*.txt ./*.ids > SHA256SUMS)
fi

# 8. DFlash2 speculative decode (greedy, temperature 0, thinking off): the three M1 prompts plus a 32K-token chat prompt
#    (long_code: the first 112000 bytes of the code stream cut at a newline, plus a question; rendered like chat_render).
#    QW_SPEC_DUMP: one "R ns src nd j df_have path×7 prob×7 gpu_ms skip wall_ms" line per round and a final "S np gen…" line.
#    QW_SPEC_STATS: the [stats] lines on stderr. Default window policy (auto = cost for greedy GGUF) and QW_SPEC_POLICY=conf.
if has spec; then
  python3 - "$R/spec" <<'PY'
import json, os, sys
S = sys.argv[1]
s = open(os.path.join(S, "../long/src/code.txt"), encoding="utf-8").read().encode()[:112000]
doc = s[: s.rfind(b"\n")].decode()
q = "\n\nThe text above is a set of C++/CUDA source files. Explain what these files do, file by file, and point out how they fit together."
req = {"model": "qwental", "max_tokens": 512, "messages": [{"role": "user", "content": doc + q}]}
json.dump(req, open(os.path.join(S, "long_code.request.json"), "w"), ensure_ascii=False, indent=1)
open(os.path.join(S, "long_code.prompt.txt"), "w", encoding="utf-8", newline="").write(
    "<|im_start|>user\n" + doc + q + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
PY
  QW_TOK_GGUF=models/sc117-gguf "$TOKC" "$R/spec/long_code.prompt.txt" > "$R/spec/long_code.ids"
  for p in p1_zh p2_en p3_code long_code; do
    ids=$P/$p.ids; [ "$p" = long_code ] && ids=$R/spec/long_code.ids
    for pol in auto conf; do
      rm -f "$R/spec/$p.$pol.dump"
      lockf build/gpu.lock timeout 1200 env QW_GEN=1 QW_TEMP=0 QW_SPEC_POLICY=$pol QW_SPEC_STATS=1 QW_SPEC_DUMP="$R/spec/$p.$pol.dump" \
        "$W/build/run" @"$ids" 512 > "$R/spec/$p.$pol.out" 2> "$R/spec/$p.$pol.stats"
      grep '^\[stats\]' "$R/spec/$p.$pol.stats" || true
    done
  done
fi

# 9. bench/share_idle.py (v1.8.0 serve, fixed deterministic input): reuse after the idle shrink, default and --int8.
#    Expected: cache_read_input_tokens of the late request ≥ (shared prefix rounded down to 64) − 64.
if has share; then
  # serve built from wt-18 into refs (wt-18's own build/qwental-serve may predate the release commit); the script's
  # own lock is wt-18/build/gpu.lock, so the whole run also holds the main qwental lock
  mkdir -p "$R/share_idle/bin"
  (cd "$W" && clang -std=c23 -O2 -Isrc tools/serve.c src/{chat,engine,model,st,tok,json,requant,dflash,gguf,ggml_dq}.c build/gpu_metal.o \
    -o "$R/share_idle/bin/qwental-serve" -framework Metal -framework Foundation -framework IOKit)
  for v in def int8; do
    a=(); [ $v = int8 ] && a=(--int8)
    rm -rf "$R/share_idle/$v"
    lockf build/gpu.lock timeout 1800 python3 "$W/bench/share_idle.py" --serve "$R/share_idle/bin/qwental-serve" \
      --model "$Q/models/sc117-gguf" ${a[@]+"${a[@]}"} --out "$R/share_idle/$v" 2>&1 | tee "$R/share_idle/$v.txt" || true
    rm -rf "$R/share_idle/$v/cache"  # the run's SSD cache (~0.56 GB); result.json and server.log stay
  done
fi

# 6. Flat tensors + index.json
uv run -q --with numpy python3 "$HERE/build_index.py" "$R"
cp "$R/index.json" "$HERE/index.json"
mkdir -p "$HERE/expected" && cp "$R"/ppl/*.nll.bin "$HERE/expected/"
