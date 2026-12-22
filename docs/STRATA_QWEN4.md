# Strata on DGX Spark GB10: Qwen4-35B-A3B, official `strata launch` defaults (2026-12-08, seed q4cmp20261208)

## Versions and files

- Strata Terminal/Control **0.1.76** (`strata --version`: `strata 0.2.28 (build 0.1.76)`, COMMIT 7f7dda380ce3), installed with the official
  `curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh` (release v0.2.28, 2026-12-05).
- Qwen4 engine: shape component **strata-q4-lite 0.1.76** `linux-aarch64-cuda-cuda13` (`strata-q4-lite --version` = 0.1.76; BUILD.json archs 121, CUDA 13.0),
  downloaded by `strata launch` itself from the signed feed; this is the newest aarch64 q4-lite asset on the v0.2.28 release.
  The general engine was updated with `strata update --yes` 0.1.69 -> **0.1.73** (newest on the feed; not used by Qwen4). 0.1.69 was not used.
- Machine: DGX Spark GB10, 121.6 GB unified memory, driver 580.178.04, kernel 7.0.0-1025-nvidia. Nobody logged in; GPU idle before each run; all GPU work under `flock ~/qwenark/build/gpu.lock`.
- Model files (all from the official `strata-engine/Qwen4-35B-A3B-Strata` repo via `strata launch`; sha256 matches the downloader's `.done` markers):

| file | bytes | sha256 |
|---|---:|---|
| Qwen4-35B-A3B-Ultra.strata | 28,078,309,376 | 63c6473c4e561457590e9b209ad6b0366011a60fdec12f6d74781e2bb2205438 |
| Qwen4-35B-A3B-PLE-Q8_0.gguf | 21,760,423,792 | d40e5a44c5859d1a9c215c219feb1108d212898f8f3b74565703e3147d7bbf56 |
| Qwen4-35B-A3B-MTP.strata (official sidecar) | 375,226,368 | 33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248 (current file, replaced by Control 0.1.77, see the concurrency sweep). The 0.1.76 runs below used the previous file, a88c15d27b271bb379ff03755c49bea761d5c17ec55ddb0b3ef36e1a3eebcbc2 |
| Qwen4-35B-A3B-Vision.strata | 893,190,144 | 950cf1924f70cc7022d77a8608e2530441c877c4668095571392ded39f2005b0 (from .done marker) |

  Files live in `~/strata-data/models/qwen4-35b-a3b/`. The non-official `~/strata-data/mtp/rt` and `~/models/openuncensored-qwen4-35b-a3b/` were not used.

## Configurations

`strata launch --family qwen4-35b-a3b` without `--model` falls back to the global recommendation (Qwen3.8-Flash-Next IQ3_S), so the build was named.
The name comes from Control's own rule: `qwen4_fit.recommend(121.6, 121.6, unified=True, backend="cuda")` = **{build: Ultra, ple: Q8}** (also for ctx 128K / 256K),
i.e. the build the Models list marks as recommended for this pool. Nothing else was given; PLE, context, KV, MTP, parallel and vision are Control's choices.

| label | command | engine command line written by Control (from the engine log) |
|---|---|---|
| A-default | `strata launch --family qwen4-35b-a3b --model Ultra --no-tui --yes --access local --port 8191 --no-api-key` | `strata-q4-lite --serve --model …Ultra.strata --ple-gguf …PLE-Q8_0.gguf --max-ctx 131072 --kv int8 --vision …Vision.strata --mtp …MTP.strata --spec 2 --parallel 16` |
| A-mtpoff | same + `--mtp off` (the official Qwen4 switch; `--drafting` does not apply to Qwen4) | same without `--mtp … --spec 2` |

Control's choices: build Ultra, PLE Q8_0 (locked in RAM, 20.3 GiB), context 128K (131072), KV int8, MTP `auto` -> the engine loaded it (`--spec 2`),
`--parallel 16`, effort/thinking `high` in the run config, vision on (see Notes). Engine notes at start: "prefill chunk 1024 -> 256 (--parallel 16 with the drafter
decodes slower on this tier with a bigger chunk)" and "VRAM reserve 1000 -> 5759 MiB for the MTP drafter"; all 10240 experts in GPU memory (23.27 GiB), trunk 2.77 GiB,
mixers state arena 25.2 GiB for 16 slots.

## Results: bench.py (OpenAI `/v1/chat/completions`, streaming, temperature 0, thinking off per request)

| metric | A-default (MTP auto=on) | A-mtpoff |
|---|---:|---:|
| short code: TTFT (s) | 0.631 (n=3) | 0.369 (n=3) |
| short code: decode (tok/s) | **88.0** | 54.0 |
| short code: generated tokens | 256 | 256 |
| short code: total (s) | 3.53 | 5.10 |
| short prose: TTFT (s) | 0.615 (n=3) | 0.360 (n=3) |
| short prose: decode (tok/s) | **68.4** | 53.0 |
| short prose: generated tokens | 256 | 256 |
| short prose: total (s) | 4.34 | 5.17 |
| short prompt tokens (server usage) | code 610-611 / prose 591-592 | same |
| long 4K: prompt tokens | 4106 | 4106 |
| long 16K: prompt tokens | 16374 | 16374 |
| long 32K: prompt tokens | 33417 | 33417 |
| long 4K: TTFT (s) | 3.98 (n=2) | 2.29 (n=2) |
| long 16K: TTFT (s) | 15.78 (n=2) | 8.96 (n=2) |
| long 32K: TTFT (s) | 32.43 (n=1) | 18.44 (n=1) |
| long 4K: prefill (tok/s) | 1031.6 | **1790.5** |
| long 16K: prefill (tok/s) | 1037.6 | **1826.6** |
| long 32K: prefill (tok/s) | 1030.6 | **1812.6** |
| long 4K: decode (tok/s) | 77.0 | 52.8 |
| long 16K: decode (tok/s) | 72.8 | 52.3 |
| long 32K: decode (tok/s) | 80.4 | 52.6 |
| prefix 16K turn 1: TTFT (s) | 15.79 (n=2) | 8.97 (n=2) |
| prefix 16K turn 2: TTFT (s) | 0.175 (n=2) | 0.178 (n=2) |
| prefix 16K turn 2: cached tokens (usage) | 16501 | 16501 |
| concurrent x4: total gen (tok/s) | 76.8 (n=3) | 83.2 (n=3) |
| concurrent x4: per-request decode (tok/s) | 23.1 | 23.4 |
| concurrent x4: slowest TTFT (s) | 3.23 (n=3) | 1.97 (n=3) |
| concurrent x4: wall (s) | 13.33 | 12.31 |

Medians over successful runs (0 errors). prefill = prompt tokens / TTFT; decode = (generated - 1) / (last token - first token), generated = server `usage.completion_tokens`.
short and concurrent: 3 runs; long 4K/16K and prefix: 2 runs; long 32K: 1 run. Every request carries a nonce, so only prefix turn 2 can hit the cache.

## Results: vs_server.py (Anthropic `/v1/messages`, streaming, `thinking: disabled`, 2 passes)

`~/qwenark/bench/vs_server.py` run unchanged from its own folder (`ONLY=prose,code,edit,long8k,long32k MODEL=qwen4-35b-a3b-ultra python3 vs_server.py URL LABEL 2`).
Values: pass0 / pass1. in = `input_tokens` the server reports in message_start.

| case | in | out | A-default TTFT (s) | A-default prefill | A-default decode | A-mtpoff TTFT (s) | A-mtpoff prefill | A-mtpoff decode |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| prose | 57 | 400 | 0.20 / 0.18 | 287 / 310 | **66.3 / 60.7** | 0.20 / 0.18 | 283 / 314 | 53.3 / 53.8 |
| code | 73 | 400 | 0.13 / 0.13 | 546 / 555 | **86.4 / 83.7** | 0.13 / 0.13 | 555 / 547 | 54.2 / 54.6 |
| edit | 423 | 329 | 0.42 / 0.42 | 996 / 1001 | **95.3 / 96.2** | 0.29 / 0.29 | 1482 / 1481 | 54.2 / 54.6 |
| long8k | 10241 | 200 | 9.96 / 9.95 | 1028 / 1029 | 74.6 / 79.9 | 5.61 / 5.63 | **1826 / 1820** | 53.8 / 52.7 |
| long32k | 44267 | 200 | 43.03 / 43.02 | 1029 / 1029 | 70.1 / 70.1 | 24.56 / 24.56 | **1803 / 1803** | 52.9 / 51.8 |

## Memory, load time, MTP acceptance

| | A-default | A-mtpoff |
|---|---:|---:|
| load time, `strata launch` call to `/health` loaded (s) | 12.9 | 12.2 |
| system memory used before -> peak (free -m, MiB) | 3,019 -> 80,645 | 3,125 -> 80,520 |
| lowest MemAvailable during the run (MiB) | 43,962 | 44,087 |
| peak GPU process memory, nvidia-smi per-process (MiB) | 54,686 | 54,473 |
| MTP acceptance | not reported (see Notes) | - |

## Notes

- **Deviations from the official defaults: none in the server.** Only `--no-tui --yes --access local --port 8191 --no-api-key` (non-interactive start) were added;
  `--model Ultra` names the build Control's own rule picks for this pool. A-mtpoff adds the official `--mtp off`. No hand-written config, engine flag or environment variable.
- **Vision.** The first start (right after the download) ran without `--vision`; every later start of the same command line, including both measured runs, got
  `--vision Qwen4-35B-A3B-Vision.strata` from Control (choices `vision: on`), so the engine kept 1137 MiB free for the picture reader. `/health` still said `images: false`.
  No `--vision off` was passed, so the measured runs are the official default.
- **Thinking.** The server kept the official effort `high`. bench.py's `chat_template_kwargs.enable_thinking=false` works on Qwen4: `reasoning_tokens` 0, no `reasoning_content`
  in any of the 60 records (without it the same question returned 48 reasoning tokens). vs_server.py's `thinking: {"type": "disabled"}` also works: only `text_delta` events
  (394 of them for a 400-token answer, probe.jsonl). Decode figures therefore count answer tokens only.
- **Token counts.** The corpora were calibrated with the Qwen3.8 tokenizer; the server reported 4106 / 16374 / 33417 prompt tokens for the 4K / 16K / 32K cases
  (Qwen3.8-Flash-Next on 2026-12-02: 4094 / 16362 / 33404) and 610 / 591 for the short ones, so the same text gives about the same count.
- **MTP costs prompt speed.** With the drafter the engine cuts the prefill chunk 1024 -> 256 at `--parallel 16` (its own start note), and prefill drops from ~1,810 to
  ~1,030 tok/s (TTFT x1.75 at 4K-44K). MTP raises single-stream decode +63% (code 88.0 vs 54.0), +29% (prose 68.4 vs 53.0), +38-53% on long prompts,
  but 4-way concurrent total is lower with MTP (76.8 vs 83.2 tok/s).
- **MTP acceptance** is not available: the engine log and the server log print no draft statistics, and the server's non-streaming `timings.draft_n` /
  `draft_n_accepted` were 0 on every request in both configs, although MTP was clearly active (decode 87-89 tok/s with it vs 54-55 without, probe.jsonl).
- **Load time** is a warm start (the files were in the page cache; nothing was dropped). It covers Control's checks plus the engine load; the engine itself reports
  `load 3.3 s` for trunk + experts. The very first start right after the download took about 6 s from engine start to ready (06:14:00 -> 06:14:06 UTC).
- **Memory**: the GB10 reports no total GPU memory; the per-process figure is what nvidia-smi gives for the engine process. System used memory includes
  the PLE table locked in RAM (20.3 GiB) and the page cache is not counted in "used".
- Setting B (ISTA-DASLab GSQ-RCO IQ3_S) was cancelled by the user; nothing of it was measured. (Found while preparing it: Control 0.1.76 pins ISTA's revision
  59927ab (IQ3_S sha256 8f6eca99…), while the repo's `main` (44ffdcf) has a different IQ3_S file of the same size (sha256 4177fa74…) after ISTA's 2026-12-07
  "Update MTP weights" commit.)
- bench.py, corpus_code.txt, corpus_prose.txt and summarize.py are byte-identical copies of `~/engine-compare/` (bench.py sha256 87262b81…); nothing was changed.
  vs_server.py was run from `~/qwenark/bench/` unchanged (sha256 9e9b1e0d…). probe.py (new) only reads `timings` and the Anthropic delta types.
- Raw data: `results.jsonl` (bench.py), `probe.jsonl`, `logs/<label>.*` (launch, bench, vs_server, thinking check, memory samples `mem.tsv`: epoch, used MiB, available MiB,
  GPU process MiB), engine log `~/.local/state/strata/launch/ultra-128k.engine.log`, run config `~/.local/state/strata/launch/ultra-128k.json`.
  Driver scripts: `run_cfg.sh`, `all.sh`, `probe_all.sh`.

## Concurrency sweep (並發掃描), official defaults, N = 1-64 (2026-12-08)

Measured after updating to the release that came out the same day, so the versions differ from the sections above.

- **Strata 0.2.29** (`strata --version`: `strata 0.2.29 (build 0.1.77)`), Terminal/Control **0.1.77**, installed with the official
  `curl -fsSL https://github.com/Niko1221/Strata/releases/latest/download/install.sh -o install.sh && sh install.sh` (release v0.2.29, 2026-12-08T06:29Z;
  install.sh sha256 d67f9fb2…; checksum and signature ok).
- Qwen4 engine **strata-q4-lite 0.1.77** `linux-aarch64-cuda-cuda13`, downloaded and test-started by `strata launch` itself (629 MB, "updated from 0.1.76 to 0.1.77").
- **MTP sidecar replaced by Control**: v0.2.29 ships Qwen's 2026-12-07 MTP update for Ultra; the launch rewrote `Qwen4-35B-A3B-MTP.strata` (same 375,226,368 bytes,
  sha256 **33251c4b0d37c7f1daae070c85d27636310a097a7353f5595f6e9114a4632248** instead of a88c15d2…). Ultra.strata, PLE-Q8_0.gguf and Vision.strata are unchanged (same sha256 as above).
- Launch (unchanged): `strata launch --family qwen4-35b-a3b --model Ultra --no-tui --yes --access local --port 8191 --no-api-key`; stop: `strata launch --stop`.
  Engine command line written by Control: `strata-q4-lite --serve --model …Ultra.strata --ple-gguf …PLE-Q8_0.gguf --max-ctx 131072 --kv int8
  --vision …Vision.strata --mtp …MTP.strata --spec 2 --parallel 16` (same flags as 0.1.76; same start notes: prefill chunk 1024 -> 256, VRAM reserve 5759 MiB for the drafter).
- Client: bench.py unchanged (sha256 87262b81…), `--cases concurrent --concurrency N --repeats 1 --seed q4conc20261208-n<N>-r<R>`, one invocation per round,
  so every round starts with bench.py's own warmup request. bench.py already takes `--concurrency`, so no bench_conc.py copy was needed.
  Workload per request = bench.py's concurrent case: ~512-token slice of corpus_code.txt (offset 2000·(i+1) tokens) behind a per-request nonce
  `sha256(seed/conc/run/i)` at the start of the prompt, question Q_CODE, 256 generated, streaming, temperature 0, `enable_thinking=false`.
  The seed differs per N and round, so no two requests in the sweep share a prefix (server-reported cached tokens = 0 in every request; prompt 447-724 tokens).
  All N requests are released together by a barrier.
- Server parallelism is Control's `--parallel 16`; at N = 32 and 64 the extra requests queue in the server (measured as is).

| N | total tok/s | per-req decode median (tok/s) | per-req decode min (tok/s) | TTFT median (s) | TTFT p90 (s) | TTFT max (s) | wall (s) | failed / timed out | peak system used (MiB) | peak GPU proc (MiB) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 72.0 | 87.8 | 87.8 | 0.65 | 0.65 | 0.65 | 3.56 | 0 | 80,263 | 54,685 |
| 2 | 50.0 | 28.6 | 26.8 | 1.25 | 1.74 | 1.86 | 10.25 | 0 | 80,226 | 54,685 |
| 4 | 77.2 | 23.2 | 20.7 | 2.18 | 3.00 | 3.20 | 13.27 | 0 | 80,506 | 54,685 |
| 8 | 77.4 | 11.3 | 10.3 | 3.62 | 5.69 | 6.23 | 26.46 | 0 | 80,356 | 54,685 |
| 16 | 91.0 | 6.9 | 6.3 | 6.71 | 11.93 | 13.32 | 45.02 | 0 | 80,026 | 54,685 |
| 32 | 93.0 | 6.2 | 6.0 | 27.40 | 53.47 | 56.34 | 88.11 | 0 | 80,066 | 54,685 |
| 64 | 93.7 | 6.0 | 6.0 | 70.77 | 137.28 | 143.11 | 174.91 | 0 | 80,129 | 54,693 |

Each value is the median of 2 rounds (each round's own median / min / p90 / max first). total tok/s = all generated tokens (server `usage.completion_tokens`,
256 for every request) / wall, wall = from starting the N request threads to the last response finishing. Per-request decode = (generated - 1) / (last token - first token);
TTFT = request sent to first content token, so at N > 16 it includes the time a request waits for a free slot. p90 is linear interpolation. Peak memory is the
maximum over both rounds of the 1 s samples (system used from `free -m`; per-process GPU memory from nvidia-smi). 0 failures, 0 timeouts, no reasoning text in any request.

Notes:
- **Total throughput plateaus at ~91-94 tok/s from N = 16.** N = 4 and 8 give the same ~77 tok/s, N = 16 adds +18%, and N = 32/64 only queue:
  each extra wave of 16 adds ~44 s of wall time and TTFT grows linearly (p90 137 s at N = 64), while per-request decode stays at ~6 tok/s.
- **N = 2 is slower in total than N = 1** (50.0 vs 72.0 tok/s, both rounds: 49.0 / 51.0): with two streams each one drops from 88 to ~28 tok/s. Reproducible, not a load effect (load 1.4).
- N = 1 matches the single-stream figure of the earlier 0.1.76 run (decode 87.8 vs 88.0 short code; TTFT 0.65 vs 0.63 s), and N = 4 matches the earlier concurrent x4
  (77.2 vs 76.8 tok/s total, 23.2 vs 23.1 per request), so the 0.1.77 engine with the new MTP file gives the same numbers on this workload.
- Memory does not grow with N: Control reserves the state arena for all 16 slots at start. Lowest MemAvailable during the sweep 44,101 MiB.
- Load (1-min `uptime`) at the start of each round, rounds 1 / 2: N=1 1.47 / 1.43, N=2 1.39 / 1.33, N=4 1.28 / 1.38, N=8 1.55 / 1.27, N=16 1.25 / 1.10,
  N=32 1.00 / 1.36, N=64 1.34 / 1.32 (never above 8, no waiting). Nobody logged in, no other GPU process; everything ran under `flock ~/qwenark/build/gpu.lock`.
- The launch took 66.8 s from the call to `/health` loaded, but that includes the 629 MB engine download, its test start and the MTP file refresh; it is not a load-time figure.
- **Deviations: none in the server** (same command as A-default; no `--mtp`, parallel, config or environment changes). No other configuration was measured.
- Raw data: `results.jsonl` (label `C-default`, seeds `q4conc20261208-n<N>-r<R>`), `logs/C-default.*` (run.log with round begin/end epochs and load, bench.log,
  launch.log, mem.tsv, health/status json). Driver `conc.sh`, summary `conc_summary.py` (prints this table), installer copy `upd0229/install.sh`.

## salmon-engine at ec5850f (2026-12-11), same client and seeds

salmon-engine (its CUDA backend, then a separate project named qwenark) at development commit **ec5850f** (pre-0.1.0 history, not part of this repository), measured on the same Spark on 2026-12-11 (11:10-11:22 UTC). Tree = `git archive ec5850f` (all 350 files md5-identical to the commit),
built with `make -j6`. It reads the same official files from the table above: Ultra.strata and PLE-Q8_0.gguf (same sha256) and the **updated** MTP.strata
(sha256 33251c4b…2248, the file of the concurrency sweep; Strata's A-default single-stream runs used the previous a88c15d2… file). bench.py, the corpora and vs_server.py
(sha256 9e9b1e0d…) are byte-identical to the ones used above. The Strata columns are the figures above, not re-run. All GPU work under the shared GPU lock;
no other GPU process during the runs; nobody logged in.

### Single stream: bench.py (seed q4cmp20261208, the run_cfg.sh commands)

Server with its defaults: `salmon-serve --model models/qwen4-ultra --port 18590` (then named `qwenark-serve`; 16 concurrent requests, ctx 131072, SSD prefix cache in an emptied `cache/`).
`--cases short,concurrent,long,prefix --long-lens 4096,16384`, then `--cases long --long-lens 32768 --long-repeats 1 --no-warmup`; 0 errors, no reasoning text
(`enable_thinking=false` works: 17*23 -> content only, 12 tokens; without it `reasoning_content`, 51 tokens).

| metric | salmon-engine ec5850f | Strata A-default (MTP on) |
|---|---:|---:|
| short code: TTFT (s) | **0.259** (n=3) | 0.631 |
| short code: decode (tok/s) | **115.9** (runs 114.4 / 115.9 / 116.1) | 88.0 |
| short code: total (s) | **2.46** | 3.53 |
| short prose: TTFT (s) | **0.256** (n=3) | 0.615 |
| short prose: decode (tok/s) | **82.2** (runs 82.2 / 80.9 / 84.1) | 68.4 |
| short prose: total (s) | **3.36** | 4.34 |
| short prompt tokens (server usage) | code 610-611 / prose 591-594 | code 610-611 / prose 591-592 |
| long 4K / 16K / 32K: prompt tokens | 4106 / 16374 / 33417 | same |
| long 4K: TTFT (s) / prefill (tok/s) | **1.09 / 3752.5** (n=2) | 3.98 / 1031.6 |
| long 16K: TTFT (s) / prefill (tok/s) | **4.36 / 3755.2** (n=2) | 15.78 / 1037.6 |
| long 32K: TTFT (s) / prefill (tok/s) | **9.14 / 3656.6** (n=1) | 32.43 / 1030.6 |
| long 4K / 16K / 32K: decode (tok/s) | **88.7 / 91.3 / 93.1** | 77.0 / 72.8 / 80.4 |
| prefix 16K turn 1: TTFT (s) | **4.37** (n=2) | 15.79 |
| prefix 16K turn 2: TTFT (s) / cached tokens | **0.174** / 16320 | 0.175 / 16501 |
| concurrent x4: total gen (tok/s) | **191.2** (n=3) | 76.8 |
| concurrent x4: per-request decode (tok/s) | **55.4** | 23.1 |
| concurrent x4: slowest TTFT (s) / wall (s) | **0.79 / 5.36** | 3.23 / 13.33 |

Single-stream decode vs Strata A-default: code +31.7% (115.9 vs 88.0), prose +20.2% (82.2 vs 68.4), long 4K / 16K / 32K +15.2% / +25.4% / +15.8%.
salmon-engine keeps MTP on and its prefill fast at the same time (prefill 3.6x Strata A-default at 4K; also above A-mtpoff's 1790.5 / 1826.6 / 1812.6 tok/s).

### vs_server.py (Anthropic `/v1/messages`), same command (`ONLY=prose,code,edit,long8k,long32k … vs_server.py URL LABEL 2`), pass0 / pass1

| case | in | out | salmon-engine TTFT (s) | salmon-engine prefill | salmon-engine decode | Strata A-default decode |
|---|---:|---:|---:|---:|---:|---:|
| prose | 57 | 400 | 0.13 / 0.13 | 426 / 449 | **70.7 / 70.4** | 66.3 / 60.7 |
| code | 73 | 400 | 0.13 / 0.13 | 561 / 553 | **110.0 / 109.3** | 86.4 / 83.7 |
| edit | 423 | 328 | 0.21 / 0.22 | 2004 / 1961 | **132.1 / 132.2** | 95.3 / 96.2 |
| long8k | 10300 | 200 | 2.97 / 2.95 | 3467 / 3497 | 85.1 / 88.4 | not comparable |
| long32k | 45269 | 200 | 12.55 / 12.55 | 3607 / 3607 | 84.6 / 89.9 | not comparable |

long8k and long32k are not compared: vs_server.py builds them from the engine source files of the tree it runs in, so the ec5850f tree gives a different prompt
(10300 / 45269 input tokens) than the `~/qwenark` tree used for Strata on 2026-12-08 (10241 / 44267). prose, code and edit are fixed texts (same input token counts).

### Concurrency sweep vs Strata C-default (bench.py `--cases concurrent --concurrency N --repeats 1 --seed q4conc20261208-n<N>-r<R>`)

Server: `salmon-serve --model models/qwen4-ultra --port 18590 --parallel 64 --cache-dir "" --stats-file ""`, one fresh server per round, R = 1-5, N = 1, 8, 16, 32, 64
(N = 2 and 4 not measured). All requests succeeded (N of N), 256 tokens each, cached tokens 0.

| N | salmon-engine total tok/s (median of 5) | Strata total tok/s (median of 2) | salmon-engine / Strata | salmon-engine per-req decode | Strata per-req decode | salmon-engine TTFT median (s) | Strata TTFT median (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | **96.1** | 72.0 | 1.33x | **106.4** | 87.8 | **0.27** | 0.65 |
| 8 | **240.6** | 77.4 | 3.11x | **36.3** | 11.3 | **1.18** | 3.62 |
| 16 | **311.0** | 91.0 | 3.42x | **24.0** | 6.9 | **1.83** | 6.71 |
| 32 | **366.5** | 93.0 | 3.94x | **14.5** | 6.2 | **3.01** | 27.40 |
| 64 | **354.4** | 93.7 | 3.78x | **6.4** | 6.0 | **5.60** | 70.77 |

Correctness of the measured build: `tests/q4_vs_strata.sh` defaults + `Q4_NB="16 32 64"` + `Q4_NB_MTP="16 32 64"`: 14 PASS, 0 FAIL.
