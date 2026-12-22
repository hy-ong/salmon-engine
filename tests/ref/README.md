# Golden reference data from qwental 1.8.0 (milestone M1)

Reference tensors for checking salmon-engine's CUDA decode path against qwental on the Mac.

- Engine: qwental **v1.8.0** (`5dcbf15`, worktree `qwental/build/wt-18`), Metal on an Apple M5 Max, plus the
  dump-only patch in `qwental-trace.patch` (described below).
- Model: SC117 `Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S` GGUF, two shards (sha256 `40f369ec…`, `316b46f3…`), the
  same file as on the Spark. Settings: `QW_GGUF=models/sc117-gguf QW_GGUF_PARTS=all`, everything else at its default
  (no `QW_INT8`; `serve --gguf` uses the same settings).
- Greedy argmax on the CPU: the first maximum wins, so ties go to the lower id.

The large files are in `refs/` at the repo root, which is gitignored (on both the Mac and the Spark; on the Spark that
is `~/salmon-engine/refs/`). This directory holds only the scripts, the token ids and the index.

| file | what |
|---|---|
| `prompts/*.request.json` | the three requests (Anthropic Messages body) |
| `prompts/*.ids`, `prompts/*.prompt.txt` | token ids (comma-separated) and the rendered prompt text |
| `prompts/q300.ids` | the 300-token PPL text, the same file as qwental's regression (`build/q300_ids.txt`) |
| `index.json` | copy of `refs/index.json`: every tensor with name, file, shape, dtype, prompt, mode, step, position and layer, plus the prompt ids, generated ids and PPL |
| `expected/q300_*.nll.bin` | per-token NLL (float64) for the two PPL modes |
| `load.py` | loader (numpy if present, `array` fallback); `python3 tests/ref/load.py refs` lists the tensors, checks their sizes and parses the text entries (ids, spec dumps, stats) |
| `gen_refs.sh` | regenerates everything on the Mac (GPU lock, timeout, one run at a time); stages `m1 long spec share`, default all |
| `build_index.py` | splits the raw dumps into flat tensors, computes the NLL and spec / share summaries, writes `index.json` |
| `qwental-trace.patch` | the local qwental patch (never committed to qwental) |

## Prompts

Each prompt is one user message, rendered by qwental's `chat_from_anthropic` and `chat_render` exactly as
`qwental-serve` renders it. Thinking is off, which is the Anthropic-API default when the request doesn't ask for it. The
generation prompt is `<|im_start|>assistant\n<think>\n\n</think>\n\n`, so the model answers directly.

| prompt | text | tokens | greedy 8 tokens |
|---|---|---|---|
| `p1_zh` | 請用三句話介紹台灣的夜市文化，並推薦一道必吃的小吃。 | 28 | `100568,117788,95761,99994,103731,5205,105626,99699` |
| `p2_en` | Explain in two sentences why the sky is blue during the day but red at sunset. | 30 | `15542,279,1834,11,37728,33060,264,22602` |
| `p3_code` | Write a Python function `fib(n)` that returns the n-th Fibonacci number iteratively. | 30 | `71093,12305,198,727,15336,1393,1590,198` |

The PLE n-gram hash also reads the token history, and qwental starts that history with two EOS tokens (`248044`) before
token 0 (`hist[0..1]`). salmon-engine has to do the same to match.

## Two ways to decode: `dec` and `pf`

- **`dec`** (the M1 reference): every prompt token goes through `qw_engine_step`, qwental's single-token decode path,
  one at a time. There is no prefill. The generated tokens go through the same path.
- **`pf`**: the prompt goes through one batched `qw_engine_prefill`, and the generated tokens go through `qw_engine_step`.

The two are **not bitwise equal**. For the 8 decode steps, the largest logit difference is 0.04–0.72 and the largest KL
is 1.6e-6 (code), 1.5e-3 (zh) and 1.2e-2 (en). The greedy tokens are the same for all three prompts. On prompt 1, the
residual after layer 0 differs by 5e-5 at the last prompt position and by 8e-4 at position 0, and after layer 47 by 0.026
and 0.016. So compare salmon-engine M1 against `dec`. `pf` is there only to show how much a different kernel path moves the
numbers.

The dump hooks are pure copies. The trace run's logits are bitwise equal to the clean run's, the prefill-dump run's
logits are bitwise equal to the clean prefill run's, and the patched build without `QW_TRACE` gives bitwise the same
logits as the unpatched v1.8.0 `build/run` (checked through `QW_PPL_DUMP` on prompt 1 plus its 8 generated tokens).

## Tensors (`refs/`, little-endian, C order)

Logits for all three prompts:

| name | file | shape | notes |
|---|---|---|---|
| `logits` | `<p>/{dec,pf}/logits.bin` | [8, 248320] f32 | row k is the distribution that picks generated token k. Row 0 comes after the last prompt token (position n−1), row k after feeding generated token k−1 (position n−1+k) |
| `prompt_logits` | `<p>/dec/prompt_logits.bin` | [n, 248320] f32 | row i comes after feeding prompt token i (decode path) |
| (raw) | `<p>/{dec,pf}/gen.ids` | text | the 8 greedy ids |

Per-layer trace, prompt 1, decode path, in `p1_zh/trace/pos<P>/`. P = 0 is the first prompt token, P = 27 the last
prompt token (its logits pick generated token 0), and P = 28 the first decode step (generated token 0 fed).

| name | shape | meaning |
|---|---|---|
| `resid_in` | [48, 4, 2560] f32 | HC residual entering layer l. For layer 1 this is after PLE |
| `resid_mid` | [48, 4, 2560] f32 | after the attention or DeltaNet residual update, before MoE |
| `resid_out` | [48, 4, 2560] f32 | **hyper-connection residual after layer l** (after the MoE update) |
| `mixer_out` | [48, 2560] f32 | attention output (layers with l % 4 == 3) or DeltaNet output, the sublayer result before the residual update. FP16 in qwental, widened exactly |
| `moe_out` | [48, 2560] f32 | MoE output, routed plus shared expert (FP16 in qwental, widened) |
| `router_logits` | [48, 513] f32 | 512 expert logits plus the shared-expert gate logit |
| `router_ids` | [48, 10] int32 | top-10 experts in rank order |
| `router_weights` | [48, 10] f32 | softmax over the top-10 logits, rank order |
| `shared_gate` | [48] f32 | sigmoid(gate logit) on the shared expert |
| `ple_h_in` / `ple_h_out` | [4, 2560] f32 | residual before and after PLE. PLE runs only on layer 1 (0-based), before its mixer |
| `ple_gated` | [4, 2560] f32 | PLE's gated value (the input to the conv tail) |
| `final_h` | [4, 2560] f32 | final HC residual (equals `resid_out[47]`) |
| `final_x` | [2560] f32 | final hidden state: the mixer hyper-connection output that goes into lm_head (FP16 in qwental, widened) |

The residual update in qwental is `h[s][i] += out[i] * 2*sigmoid(Σ_t inj[t][s] / 4)`, where `out` is `mixer_out` or
`moe_out` (`kernels/engine.metal`, `k_resid`). `build_index.py` checks these identities: `resid_in[l+1] == resid_out[l]`
for l ≠ 0, `ple_h_in == resid_out[0]`, `ple_h_out == resid_in[1]`, `final_h == resid_out[47]`, and router ids equal the
stable top-10 of `router_logits`.

For comparison, `p1_zh/pf_dump/pfpos{0,27}.layers.bin` holds `resid_out` for the prefill path, [48, 4, 2560] f32.

## PPL (q300)

These runs use the unpatched v1.8.0 `build/run`. NLL is computed in float64 the same way as `tools/run.c`.

| mode | settings | scored tokens | mean NLL | PPL |
|---|---|---|---|---|
| `pf150` | `QW_PPL=1 QW_PPL_PF=150` (qwental's regression setting: prefill 150, then decode) | 150 (positions 149..298) | 0.21693 | **1.2423** |
| `dec` | `QW_PPL=1` (all decode, scored from position 32) | 267 (positions 32..298) | 0.27820 | **1.3207** |

`ppl/q300_{pf150,dec}.logits.bin` holds the `QW_PPL_DUMP` logits, [150 or 299, 248320] f32. Row r is the logits after
token `first + r`, with first = 149 or 0. `ppl/q300_*.nll.bin` and `expected/q300_*.nll.bin` hold the per-token NLL
(float64). qwental's own regression runs this on the ISTA-DASLab IQ3_S file. These numbers are for SC117.

## Sizes

About 613 MB in all:

- p1_zh: 100 MB, of which the raw trace in `dec_trace/` is 27 MB and the flat trace in `trace/` is 21 MB.
- p2_en and p3_code: 44 MB each.
- PPL logits: 425 MB.

## The qwental patch (`qwental-trace.patch`)

v1.8.0 already has `QW_TRACE`, which records h and the sublayer output at two points per layer, and the per-layer
residual dump (`dump_layers`). It has no hook for router selections, the PLE block or the final hidden state, and no
tool that writes per-step logits. The patch adds them. It lives in `qwental/build/refdump-src`, a gitignored
`git archive` of 5dcbf15, and it isn't committed to qwental.

- `kernels/engine.metal`: `k_copyu`, a bit-exact uint copy, so it doesn't depend on fast-math float copies.
- `src/engine.c` and `src/engine.h`: a `refx` buffer and `qw_engine_ref_buf()`. When `QW_TRACE` is set, `encode_step`
  copies, for every layer, `rlog` (router logits) and `ggsel` (the GGUF MoE selection) after MoE. It copies h before and
  after PLE and the PLE `gated` buffer, and h before and after the final mixer hyper-connection along with `x`. These are
  GPU copies inside the same command buffer. Arithmetic is untouched.
- `tools/refdump.c` with the `build/refdump` make target: `tok` renders the request and tokenizes it with the GGUF
  tokenizer, and `run` does greedy decode in `dec` or `pf` mode and writes logits, the trace at chosen positions and
  prefill residual dumps (`REF_PF`, `REF_ALL_LOGITS`, `REF_TRACE_POS`, `REF_DUMP`, `REF_PF_DUMP`).

To apply it: `git -C qwental/build/wt-18 archive 5dcbf15 | tar -xf - -C DIR && cd DIR && patch -p1 < qwental-trace.patch && make build/refdump`.

## Long context, INT8 and speculative decode (stages `long`, `spec`, `share`)

These use the **unpatched** v1.8.0 binaries: `qwental/build/wt-18/build/run` (worktree at `5dcbf15`; tag `v1.8.0` is
`7ca8eec`, whose tree differs from `5dcbf15` only in `Formula/qwental.rb`, and `main` adds only another Formula bump).
Same model and settings as above (`QW_GGUF=models/sc117-gguf QW_GGUF_PARTS=all`). Full sha256 (also in
`refs/long/MODEL_SHA256` and `index.json` `model_sha256`):

| file | sha256 |
|---|---|
| `sc117-gguf/…IQ3_S-00001-of-00002.gguf` (55 063 448 064 B) | `40f369eca301ec6ea318dbb671b3132c26a2f0b89aa5458a7051b33215ee296c` |
| `sc117-gguf/…IQ3_S-00002-of-00002.gguf` (28 800 138 432 B) | `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113` |
| `dflash2/qwen3.8-flash-next-dflash2.q4_0-selq4.pack` (the DFlash2 drafter qwental loads) | `4a42b98220ea7880664002c8edda1563aecbae754b762a2e2f31b2b91ee93ecd` |
| `dflash2/draft_vocab.bin` | `b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91` |

### Long-context logits (`refs/long/`)

Text: stream `00` of three domains of the public `ninfer-ppl-1m-v1` corpus (github.com/Neroued/ninfer,
`eval/corpora/perplexity-1m`, commit `77c2e5e`; `NINFER_PPL` points at it): `code` = `data/ninfer/00.txt` (C++/CUDA),
`en` = `data/pg19/00.txt` (PG-19 book), `zh` = `data/zhwiki/00.txt` (Chinese Wikipedia). Copies are in `refs/long/src/`,
sha256 in `refs/long/SHA256SUMS`. Each is tokenized as raw text (no chat template, no BOS) with the GGUF tokenizer
(`tools/tokcheck.c` with `QW_TOK_GGUF`, round-trip checked), about 65K tokens each, and cut to the first L = 8192, 32768
and 48128 (47K) tokens, so the shorter prompts are prefixes of the longer ones.

Each run is `QW_PPL=1 QW_PPL_PF=L-64 QW_PPL_DUMP=… build/run @<d>_<L>.ids 0`: tokens 0..L−65 go through one batched
`qw_engine_prefill`, then tokens L−64..L−2 through `qw_engine_step`. The dump has 64 rows: row 0 is the prefill's last
logits (position L−65), row r the logits after decoding token L−65+r. `def` uses the default settings, `int8` adds
`QW_INT8=1` (what `qwental-serve --int8` sets: INT8 prefill for routed experts and GGUF dense projections; decode is
unchanged, so the int8 rows differ only through the prefilled KV / state). Two default runs of `code_8192` were bitwise
equal.

| entry | file | shape |
|---|---|---|
| `long_ids` | `long/<d>_<L>.ids` | L ids, text |
| `long_logits` | `long/<d>_<L>.{def,int8}.logits.bin` | [64, 248320] f32 (63.6 MB) |
| `long_nll` | `long/<d>_<L>.{def,int8}.nll.bin` | [64] f64, NLL of token L−64+r given row r |

| prompt | PPL def | PPL int8 | def vs int8: top-1 agree / mean KL / max KL |
|---|---|---|---|
| code_8192 | 1.6050 | 1.5476 | 96.9% / 0.0088 / 0.082 |
| code_32768 | 1.0914 | 1.0727 | 98.4% / 0.0041 / 0.096 |
| code_48128 | 1.3035 | 1.2979 | 98.4% / 0.0082 / 0.320 |
| en_8192 | 10.010 | 10.090 | 95.3% / 0.0076 / 0.086 |
| en_32768 | 8.315 | 8.496 | 95.3% / 0.0099 / 0.056 |
| en_48128 | 3.7294 | 3.7023 | 93.8% / 0.0095 / 0.116 |
| zh_8192 | 10.038 | 10.392 | 93.8% / 0.0087 / 0.029 |
| zh_32768 | 11.868 | 12.237 | 92.2% / 0.0140 / 0.145 |
| zh_48128 | 1.1380 | 1.1234 | 100% / 0.0010 / 0.036 |

PPL over only 64 tokens is noisy; compare salmon-engine per row (logits, top-1, KL) against the matching config. 18 files,
1.1 GB.

### DFlash2 speculative decode (`refs/spec/`)

`QW_GEN=1 QW_TEMP=0 QW_SPEC_STATS=1 QW_SPEC_DUMP=<p>.<policy>.dump build/run @<ids> 512` (greedy, thinking off, the
selq4 DFlash2 drafter from `models/dflash2`). Prompts: the three M1 prompts and `long_code`, a 32 376-token chat prompt
(the first 112 000 bytes of `long/src/code.txt` cut at a newline plus a question, `long_code.request.json`, rendered
exactly like `chat_render`, `long_code.prompt.txt` / `long_code.ids`). Each prompt runs with the default window policy
(`auto`, which is `cost` for greedy GGUF) and with `QW_SPEC_POLICY=conf` (the v1.7 confidence cut, what
`tools/spec_width_sim.py` expects). The greedy output is the same under both policies (checked by `build_index.py`) and
its first 8 tokens equal the M1 `dec` tokens.

- `<p>.<policy>.dump`: one line per round `R ns src nd j df_have path×7 prob×7 gpu_ms skip wall_ms` (`src` 0 = DFlash2,
  1 = suffix; `nd` drafted, `j` accepted), then `S np <generated ids>`. `gpu_ms` / `wall_ms` are timings and vary run to
  run; the rest is deterministic.
- `<p>.<policy>.stats`: stderr with the `[stats]` lines; `<p>.<policy>.out`: stdout (text and the summary line).
- index entries `spec_dump` (shape = number of rounds), `spec_stats`, `spec_ids` (long_code); `index.json` `spec` holds
  the parsed stats and the generated ids.

| prompt | gen | auto: rounds, tok/round, DFlash2 mean accepted | conf: rounds, tok/round, DFlash2 mean accepted |
|---|---|---|---|
| p1_zh | 93 (EOS) | 69, 1.35, 0.36 | 70, 1.33, 0.34 |
| p2_en | 66 (EOS) | 29, 2.28, 1.32 | 29, 2.28, 1.32 |
| p3_code | 196 (EOS) | 32, 6.12, 5.40 | 32, 6.12, 5.40 |
| long_code | 512 (length) | 193, 2.65, 1.63 | 199, 2.57, 1.57 |

### `bench/share_idle.py` (`refs/share_idle/`)

v1.8.0 `qwental-serve` (compiled from wt-18 into `refs/share_idle/bin/`), the script's default fixed input (temperature 0,
deterministic filler text): 3 subagents sharing tools + system + a document (15 039 tokens, coalesced shared prefix
14 976), idle shrink after `QW_SHRINK_IDLE=5`, an unrelated request, then a 4th subagent with the same prefix. The
script's expectation is `cache_read_input_tokens ≥ 14 976 − 64 = 14 912` (the 1.7.4 CHANGELOG reports 14 976).

| run | coalesced prefix | 4th subagent reuse | expected ≥ | script verdict |
|---|---|---|---|---|
| default | 14 976 | **6 784** | 14 912 | fail |
| `--int8` | 14 976 | **6 784** | 14 912 | fail |

So on this Mac, v1.8.0 itself reuses 6 784 tokens here (the number the CHANGELOG gives for 1.7.3), the same with and
without `--int8`. Treat 6 784 as qwental 1.8.0's observed value, not the script's expected value. `result.json` and
`server.log` are kept, the SSD cache is deleted. `index.json` `share_idle` holds both.

### Sizes of the new data

`refs/long/` 1.1 GB (18 logits files of 63.6 MB plus ids, NLL and the corpus copies), `refs/spec/` 0.6 MB,
`refs/share_idle/` 2 MB.
