# qwenark plan

qwenark is the CUDA counterpart of [qwental](https://github.com/hy-ong/qwental): a hand-written engine and Anthropic-compatible server on one DGX Spark (GB10, sm_121a), aimed at serving Claude Code locally. It reuses qwental's backend-agnostic C and replaces the Metal backend and kernels with CUDA.

## Scope

- Model: only Strata's official Qwen4-35B-A3B files (`Ultra.strata`, `PLE-Q8_0.gguf`, `MTP.strata`). Qwen3.8-Flash-Next and the GGUF / DFlash2 path were dropped.
- Machine: one DGX Spark GB10. Hardware facts behind the design are in [SPARK.md](SPARK.md).
- Targets:
  - single-stream decode faster than Strata (official defaults, MTP on);
  - total throughput under 1-64 concurrent requests higher than inferd (official defaults).
- Competitor and qwenark measurements: [STRATA_QWEN4.md](STRATA_QWEN4.md), [INFERD_QWEN4.md](INFERD_QWEN4.md). This file carries no numbers.

## Correctness

- **Against Strata:** `tests/q4_vs_strata.sh` (`make q4-verify`). Up to Strata's first EOS:
  - greedy equal, or Strata's top-2 gap < 0.05 at the first difference;
  - teacher-forced KL(strata‖qwenark) mean < 0.01.
- **Concurrent vs alone:**
  - ≤ 8 conversations: bit-identical to running alone.
  - \> 8 conversations: distribution-equivalent (KL mean < 0.01, top-2 gap < 0.05 at the first difference).
  - Each conversation gets its own prompt from `tests/par_prompts.sh`, and every one must pass.
  - Since the single int8 definitions for dense, routed MoE and HC (941f19e, 1d09deb, fd4ade2), nb 16 / 32 / 64 are bit-identical as well, plain and with concurrent MTP.
- **Cache:** SSD cache read-back must be bit-identical to computing from scratch (part 4 of `q4_vs_strata.sh`).
- **Prefill:** prefill (kpf) is not required to be bit-identical to decode.

## Done

From the development `git log` (the commit ids below are from the pre-0.1.0 history, which is not part of this repository):

- **Model and decode**
  - `.strata` reader and Qwen4 model binding (0f2ef6a).
  - Decode following Strata q4-lite's forward order (f845cf9, 0f9e0ed).
  - Tokenizer from `tokenizer.json` (9f516c3).
  - Qwen4 chat protocol (b9dbc11).
- **MTP**
  - Speculative decoding with the official `MTP.strata` (7f37509), up to 3 drafts cut by confidence (5ac6ff1).
  - Fallback to plain decode when MTP does not pay off (2e9d575).
- **Prefill**
  - Batched prefill on tensor cores (1355d84) and the kpf INT8 GEMM / grouped MoE / fused HC path (1c06481, a276355, 0fe5e80).
  - Up to 8192 tokens per kpf forward (c283376).
  - The old decode-path prefill was removed (6ed8fe4).
  - Faster small-T router and dense GEMM, bit-identical (c4d62d0); prefix 16K turn-2 TTFT 0.174 -> 0.169 s.
- **Concurrency**
  - Up to 64 slots in one forward (e7731ca).
  - Continuous batching of prefill and decode (9545d77); waiting prompts prefilled together (e7fc939).
  - Paged KV with shared prefix pages (3dd2efe).
  - Concurrent MTP (e679903, be6639d, fd1fb0a); its depth is picked by throughput (517546c), and a round runs plain decode when MTP does not pay (83cfde0).
- **Serving**
  - SSD cache fixes on the engine stream (a7f85e3, 8f60425).
  - Snapshot buffer reuse (4e0849c).
  - Strata-style monitor dashboard with per-slot status: `GET /dashboard`, `GET /status` (e29a5c0).
- **Verification:** `tests/q4_vs_strata.sh` (9132a50), with a different prompt per conversation for `Q4_NB` (9813d1f) and `Q4_NB_MTP` (2e4b34c).

## Decided not to do

- decode 列直接走 kpf
- 合併 forward
- prefill 改 NS3
- 放大 ramp 分段
- GDN state 降精度 (FP32 restored in d2ee8f3)

## Measuring

- Serve concurrency is measured with `qwenark-serve --parallel 64`. The default `--parallel` is 16, which caps N = 32 / 64.
- Competitors run with their official defaults only. The workload and scripts are the ones described in STRATA_QWEN4.md and INFERD_QWEN4.md.

## Working rules

- Built and tested only on the Spark (CUDA 13.0 at `/usr/local/cuda-13.0`).
- The Spark is shared. Before GPU runs, check `nvidia-smi`, `who` and `docker ps`. Run one model-loading job at a time under `flock` on `~/qwenark/build/gpu.lock` (Makefile `GPU_LOCK`).
- Model files live in `models/` (gitignored).
