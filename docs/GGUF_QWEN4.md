# Native loading of the OpenUncensored Qwen4-35B-A3B Q8_0 GGUF

salmon-engine runs the Q8_0 GGUF of [OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF) directly from the downloaded files: `--model <dir>` with the GGUF in it is all it takes. No second weight file is written and nothing is re-quantized. This file records the format facts the loader depends on, how the result was verified, and where the time goes. The commit ids are from the development history of `feat/qwen4`.

## Files and what is loaded

| file | size (bytes) | loaded |
|---|---:|---|
| `Qwen4-35B-A3B-Uncensored-Q8_0.gguf` | 59,402,710,592 | yes: 882 tensors (device image 38.47 GB) + the PLE table (21.76 GB, loaded separately into GPU memory) |
| `mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf` | 2,018,664,608 | optional MTP drafter (32 tensors; its copies of `token_embd` and `output` are not loaded, the main file's are used) |
| `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf` | 902,822,528 | recognized (`general.architecture = clip`): the vision encoder for image input, same values as the official `Vision.strata` ([VISION_QWEN4.md](VISION_QWEN4.md)) |

- The files are classified by metadata, not by name (`src/core/model_gguf.c`, `classify`): `qwen4exp` with `block_count = 40`, `nextn_predict_layers = 0` and `per_layer_token_embd` is the main file; `qwen4exp` with `blk.40.nextn.*` is the MTP sidecar; `clip` is the mmproj. Any other GGUF, a second main file, or `*Ultra.strata` in the same directory is an error.
- Whitelist: every tensor's name, ggml type and shape must match (main 882, MTP 32, each used exactly once), and the `qwen4exp.*` metadata constants are checked one by one. Only the Q8_0 files pass; the card's Q6_K and Q4_K_M files (and the BF16 / Q4_K_M MTP sidecars) are rejected with the first mismatching tensor in the message.
- Per the model card, the files were converted from the BF16 weights with llama.cpp at commit `59b7165` (main model with `--no-mtp`, plus `--mmproj` and `--mtp` sidecars) and quantized with `hc_*`, `ssm_alpha` / `ssm_beta` and `ple_conv1d` kept in BF16 and the n-gram (PLE) table at Q8_0. The card's own evaluation used llama.cpp release b12973.
- The tokenizer comes from the main file's `tokenizer.ggml.*` metadata. Against Strata's `tokenizer/tokenizer.json`: vocab 248,077 / 248,077, merges, every token's bytes, the 33 special tokens and their ids, and the encoding of the `tests/tok/corpus` files are identical (`build/tokcheck --cmp`, df393d0, and a special-token check in this round). The only metadata difference: 6 tokens (`<|fim_*|>`, `<|repo_name|>`, `<|file_sep|>`) are `special=false` in tokenizer.json and token_type 3 in the GGUF; salmon-engine treats both as special tokens either way (`src/core/tok.c` registers every `added_tokens` entry and every type 3 / 4 token), so encoding and decoding do not differ. The chat template is salmon-engine's `src/core/chat.c` for both models; the jinja template in the GGUF is not used.
- Stop tokens: `<|im_end|>` = 248046 and `<|endoftext|>` = 248044 in both tokenizers. The GGUF metadata's `eos_token_id` is 248046; Qwen's `generation_config` lists [248046, 248044]. The server stops on both, for both models.

## Format facts (GGUF vs the HF weights and the engine)

Source: llama.cpp `conversion/qwen4exp.py`, `conversion/qwen.py`, `src/models/qwen4exp.cpp`; every item below was checked on the file itself (`tests/gguf/gguf_vs_ultra.py`, 3a033dd), with negative controls.

- **Linear-attention V heads are reordered.** `_LinearAttentionVReorderBase` turns HF's grouped order `[G0_v0, G0_v1, G1_v0, …]` into tiled order `[G0_v0, G1_v0, …, G0_v1, …]`: grouped head j sits at `tv(j) = (j & 1)·16 + (j >> 1)`. Affected: the v rows of qkv, the z (gate) rows, the beta / alpha rows, `ssm_a`, `ssm_dt.bias`, the v channels of `ssm_conv1d`, and the **columns** of `ssm_out`. The engine needs "V head j belongs to K head j >> 1", so the loader moves them back to grouped order in blocks of 128 rows / 128 columns (4 Q8_0 blocks): bit-exact moves. Negative controls (no reorder): v rows best match 0.062, z 0.07-0.11, `ssm_out` columns 0.05-0.08.
- **Merged tensors** (`torch.cat(dim=0)`, row order = argument order): `attn_qkv_gate` = [qkv 8192 | z 4096]; `ssm_beta_alpha` = **[beta 32 | alpha 32]** (the engine's `a` is alpha, `b` is beta: swapped once at load; not swapping fails at 0.01-0.47); `hc_*_down_inject` = [down 256 | inject 4], which is already the engine's adjacent layout. The MTP `nextn.eh_proj` = cat([fc_embedding | fc_hidden], dim=1) (columns): split at load into two contiguous halves of 2176 B per row each (same bytes; swapping the halves gives KL 7-16).
- **Indexer** is split into `indexer.q_proj` [512] and `indexer.k_proj` [128], both BF16; the device image places them adjacent as one [640] block.
- **Norms already carry the +1** (added in FP32): the 154 F32 tensors that are not exact BF16 values are exactly the 154 norms plus `ssm_a`. `ssm_a` is already −exp(A_log); `ssm_norm` is the raw value. GGUF norm = 1 + OpenUncensored HF value, bit-exact. Ultra's `q_norm` / `k_norm` in 10 layers and the final `hc_norm` are not the HF values (Strata changed them), so these norms differ between the two models by design.
- **Router** (`ffn_gate_inp`) and `ffn_gate_inp_shexp` are F32 whose values are all exact BF16; the loader checks that the low 16 bits of every value are 0 and then narrows to BF16 (the format Ultra uses). `ssm_conv1d` and `ssm_dt.bias` are exact BF16 as well; `ple_conv1d` is BF16 [8192][4].
- **PLE table** lives in the main file (`per_layer_token_embd`, Q8_0, offset 559,770,688, not 4 KiB aligned: % 4096 = 3136), 160,003,584 rows (498 more than the hash uses). Its bytes differ from Strata's `PLE-Q8_0.gguf` (of 2004 sampled rows 764 equal, 1240 not), so only the GGUF's own table is used. It is read with O_DIRECT (through small pinned staging buffers) into GPU memory (cudaMalloc), like Ultra's; GB10 maps cudaMalloc memory with large pages, so the random lookups do not miss the TLB the way pinned host memory did.
- **Dense matrices** are Q8_0 in the original basis (no FWHT; Ultra stores W·H in S8_K). HC and indexer stay BF16. Routed experts are Q8_0 with no per-expert smooth scale; the loader packs each expert's gate+up and down into one 3,342,336 B slab (204 × 16 KiB).
- **Prefill activations of the dense Q8_0 GEMMs** are two int8 slices (about 15 bits per value, a scale per 64 values), except for layers 11-39, where the inputs of qkv / z (q / k / v), out (o), and the shared expert's gate / up and down are one int8 slice with a scale per 32 values (`PF_ONE_L` in `src/cuda/eng_pf.c`; one mma per product instead of two). Layers 0-10, the PLE projection and the routed experts keep two slices: the error comes almost entirely from the first ten layers. Teacher-forced KL against the two-slice prefill over 132 independent prompts: mean 0.0042, median 2.1e-3, p95 0.0133 (the y-in-BF16 control: 0.0075). Decode is unchanged. The SSD cache fingerprint is `pf=q8tc5`; files written by older builds are not read.
- **The model math is the same** as the engine's (Strata q4-lite order): HC, Gated DeltaNet with the sigmoid gate, the per-head [q | gate] layout of q_proj, the PLE hash and conv, MoE softmax top-8 normalization (llama.cpp `qwen4exp.cpp`, graph and `graph_mtp`).
- The load plan for the main file has 36,846 pieces (35,882 copies, 962 strided copies, 2 compares); 38.468 GB are read and 1.081 GB compared (`build/strataload models/ou-gguf`, 2035487 / e0ff04c).

## OpenUncensored's changes, as measured

- Matrix by matrix against Ultra (`tests/gguf/gguf_vs_ultra.py`, best-match per sampled row): all 677 matrices match 100 %, expert identity matches in all 41 layers (40 + MTP).
- OpenUncensored's edit is W' = W − s·B·Bᵀ·W on the output dimension (s = 0.5) of 78 writers in layers 8-33: 52 dense ones (attention / linear-attention output projections and shared-expert down projections) and the routed-expert down projections of 26 layers. In the GGUF they show ‖BᵀW'‖ / ‖BᵀW‖ = 0.498-0.503 (= |1 − s|); against Ultra with the same edit applied, the dense rows have cosine ≥ 0.99987 and the routed down rows ≥ 0.9971. Unmodified writers give a ratio of ≈ 1. Apart from these writers and the norms Strata changed in Ultra (see above), the trunk differs only by quantization.
- **The MTP layer in the GGUF is not Ultra's MTP.** GGUF MTP tensors are bit-exact (BF16) or Q8_0-close (cos ≥ 0.9999) to the OpenUncensored HF MTP, and every one of them differs from the official `Qwen4-35B-A3B-MTP.strata` (relative difference 0.05-0.72 per tensor). The model card says the MTP head is not changed by the uncensoring edit. Strata's official MTP file is Qwen's 2026-12-07 MTP update (docs/STRATA_QWEN4.md); the OpenUncensored HF MTP was not compared against Qwen's own pre-update MTP here, so whether the difference comes from that update or from OpenUncensored is not established. Either way the GGUF's MTP is used with the GGUF's trunk, and the draft logits match a float64 reference on the GGUF weights (below).

## Verification

Each stage was checked bit-exactly against an independent reference where one exists, and against llama.cpp (an independent implementation reading the same GGUF) and against Ultra's behaviour under the same method where it does not. Official Ultra output was re-checked after every commit: `tests/q4_vs_strata.sh` judgement lines identical to the baseline, the 24 logits and 8 generation sha256 of the baseline unchanged, and SASS of every official kernel symbol identical.

| what | method | result | commit |
|---|---|---|---|
| mapping | `gguf_vs_ultra.py` + 26 synthetic GGUFs (`tests/gguf/synth_test.py`: 3 positive, 23 negative: missing / extra tensor, type, shape, non-BF16 router, NaN `ssm_a`, 6 metadata cases, 2 MTP cases, duplicate name, overlap, misalignment, truncation, two main files, Ultra next to GGUF, unknown GGUF, wrong arch) | all PASS | 2035487, 3a033dd |
| load | `strataload --load --verify`: device image read back and compared | 8 of 8 identical | e0ff04c |
| decode kernels | `kq_gemm_test --q8`, `kq_test`, `kops_gg test / real`: Q8_0 dense, routed MoE, BF16 HC against CPU integer / float64 references, on synthetic and real GGUF tensors | bit-exact; nb 1-72 each bit-exact to nb 1 | 792ad28, 553d06d |
| prefill kernels | `kpf_q8_test`: Q8_0 GEMM (T 1-4096, 6 forced paths, split vs one pass), MoE (layers 0 and 39, E256) | bit-exact | 42be49f |
| single-path decode | vs llama.cpp on the same token ids (64 teacher-forced rows): KL(llama-gpu‖salmon-engine) vs llama.cpp's own CPU / GPU noise | en / code 64 of 64 greedy equal; mean KL .0255 / .0172 vs noise .0406 / .0193 | bd4a879 |
| prefill | prefill + decode vs token-by-token decode, the same measurement on Ultra as the baseline | same order as Ultra (body of the distribution); a few near-tie rows jump higher (see Known limitations) | a91e635 |
| prefill vs llama.cpp | L2600 / L4100 prompts, KL(llama-gpu‖prefill path) .0088 / .0075; llama CPU vs GPU noise .0064 | within llama.cpp's own noise | a91e635 |
| SSD cache | read-back vs from scratch; cache fingerprint includes the model identity (Ultra's files are never read by the GGUF model and vice versa; Ultra's fingerprint unchanged) | bit-exact; `tests/gguf_cache_fp.sh` PASS | bd4a879, a91e635 |
| MTP drafter | `mtp_dump` vs `tests/gguf/mtp_ref.py` float64 on the GGUF weights | logits max\|Δ\|/max 3.7e-5-3.5e-4, KL ≤ 5.9e-7, top-1 12 of 12 | c890e69 |
| speculative = greedy | single path with MTP vs without: same text | 24 of 24 | c890e69, 1872cf5 |
| batch == alone | `tests/gguf_verify.sh` part 1: plain concurrent decode, logits hash per step | nb 2 / 4 / 8 bit-exact; nb 16 / 32 / 64 bit-exact too | 1872cf5 |
| concurrent MTP | `tests/gguf_verify.sh` part 2: tokens, KL, and the logits hash of every verified row against running alone; prompts differ per conversation, plus a mix of short and long prompts (each verify packs sequences with different numbers of accepted drafts) | nb 2 / 4 / 8 / 16 / 32 / 64 and the nb 4 mix: every conversation's 64 rows bit-exact | 1872cf5 + a046bca (run.c LG lines, see below) |
| server | `tests/serve_e2e.sh` with `--model` pointing at the GGUF directory | 23 ok / 0 FAILED with MTP and with `SALMON_NO_MTP=1`; Ultra 23 ok / 0 FAILED | a046bca |
| server stop conditions | requests that end by themselves (OpenAI, streaming and not, and Anthropic) | `finish_reason` stop / `stop_reason` end_turn, `max_tokens` → length, no special-token text in the output; replies identical to the previous server build for both models | a046bca |

The row-hash check of concurrent MTP prints "LG" lines from `src/core/run.c` (`SALMON_PARM` with `SALMON_PAR_KL`: the row returned by `sm_engine_par_mtp_logits` hashed against the alone run at that step). That `run.c` change was made in the test tree only; `tests/gguf_verify.sh` says so and falls back to the token / KL check when the lines are missing.

## Performance

**The two models have different weights and quantization (Q8_0 / BF16 against Ultra's mixed quantization). The numbers below compare the same engine running two different files; they are not a comparison of quality or of engines.**

### Server (bench.py)

Measured on 2026-12-13 with the tree at 1872cf5 + a046bca (serve change only), the same Spark, `bench.py` byte-identical to the one in [STRATA_QWEN4.md](STRATA_QWEN4.md) (sha256 87262b81…) and the same seeds and workloads. Server: `salmon-serve --model <dir> --port 18731 --parallel 64`; GGUF and Ultra alternate in the same session (A/B). Every server held the shared GPU lock for its whole life, so no other GPU job ran during a measurement (another line's jobs ran between them; 1-minute load at the start of each measurement 1.13-2.38).

**Concurrency sweep** (`--cases concurrent --concurrency N --repeats 1 --seed q4conc20261208-n<N>-r<R>`, `--cache-dir "" --stats-file ""`): one fresh server per model and round, N = 1, 2, 4, 8, 16, 32, 64 in order, rounds R = 1-4 in the order GGUF, Ultra / Ultra, GGUF / GGUF, Ultra / Ultra, GGUF. All requests succeeded, 256 generated tokens each, 0 cached tokens, no reasoning text. Each cell: per-round value (median / min / p90 / max over the requests), then the median of the 4 rounds.

| N | GGUF total tok/s (R1 / R2 / R3 / R4) | Ultra total tok/s (R1 / R2 / R3 / R4) | GGUF / Ultra | per-req decode median GGUF / Ultra | per-req decode min GGUF / Ultra | TTFT median (s) GGUF / Ultra | TTFT p90 (s) GGUF / Ultra | TTFT max (s) GGUF / Ultra |
|---:|---|---|---:|---|---|---|---|---|
| 1 | **80.3** (81.3 / 84.1 / 79.3 / 79.3) | **97.8** (95.8 / 97.7 / 100.6 / 97.9) | 0.82 | 88.2 / 108.3 | 88.2 / 108.3 | 0.29 / 0.26 | 0.29 / 0.26 | 0.29 / 0.26 |
| 2 | **107.9** (105.2 / 109.5 / 110.3 / 106.4) | **134.4** (135.1 / 140.3 / 133.8 / 133.7) | 0.80 | 60.0 / 76.8 | 59.4 / 75.4 | 0.44 / 0.41 | 0.44 / 0.41 | 0.44 / 0.41 |
| 4 | **149.1** (156.4 / 149.9 / 148.3 / 147.7) | **183.0** (184.1 / 189.1 / 182.0 / 176.3) | 0.81 | 43.4 / 54.4 | 40.8 / 51.1 | 0.62 / 0.59 | 0.79 / 0.74 | 0.86 / 0.81 |
| 8 | **199.8** (197.8 / 200.4 / 202.6 / 199.2) | **240.9** (239.6 / 245.6 / 236.3 / 242.1) | 0.83 | 29.3 / 36.3 | 26.8 / 33.3 | 1.24 / 1.18 | 1.61 / 1.52 | 1.61 / 1.52 |
| 16 | **256.6** (256.6 / 256.8 / 256.6 / 254.4) | **310.4** (316.2 / 312.8 / 307.9 / 307.1) | 0.83 | 19.2 / 23.6 | 17.2 / 21.0 | 1.91 / 1.82 | 3.16 / 2.99 | 3.16 / 2.99 |
| 32 | **319.4** (250.7 / 320.2 / 320.0 / 318.9) | **367.9** (368.0 / 367.7 / 367.1 / 368.2) | 0.87 | 12.0 / 14.5 | 10.3 / 12.2 | 3.11 / 2.97 | 5.43 / 5.14 | 6.07 / 5.72 |
| 64 | **319.1** (229.8 / 320.2 / 319.7 / 318.5) | **355.8** (355.3 / 354.9 / 356.5 / 356.3) | 0.90 | 5.7 / 6.4 | 5.2 / 5.8 | 5.84 / 5.54 | 11.06 / 10.37 | 12.43 / 11.63 |

- The Ultra column reproduces the earlier salmon-engine figures on the same workload (ec5850f: N = 1 / 32 / 64 at 96.1 / 366.5 / 354.4 tok/s).
- GGUF round 1 at N = 32 and 64 is lower than the other three rounds (250.7 and 229.8 vs ≈ 320). In that round the scheduler switched the 32 conversations between concurrent MTP and batched decode three times (server log), in the other rounds at most once; why it did so in that round was not investigated. The medians are not affected.
- The GGUF / Ultra ratio is 0.80-0.83 up to N = 16, below the plain decode step ratio without MTP (Ultra / GGUF ms = 0.88 at nb 1, 0.85-0.87 at nb 2-32 in the per-step table below), and 0.87-0.90 at N = 32 and 64. The extra gap at small N is presumably MTP (the two models use different MTP weights, see above, and so may accept a different share of drafts); acceptance per model was not measured in this sweep.
- TTFT at N ≥ 16 is longer for the GGUF; at N = 32 the server's own "prefill 計算" per request was 590-1574 ms for the GGUF against 516-577 ms for Ultra (round 1, ≈ 600-token prompts packed into one prefill). The GGUF prefill of many short prompts in one forward is slower than Ultra's; not investigated further here.

**Memory** (1 s samples of `free -m`, nvidia-smi per-process memory and the server's `slot_mem_gb`, MemTotal 124,608 MiB):

| | GGUF | Ultra |
|---|---:|---:|
| weights on the GPU / PLE table | 38.52 / 21.76 GB | 28.29 / 21.76 GB |
| system used, N = 1 / N = 64 (peak) | 69,809 / 89,135 MiB | 59,988 / 79,368 MiB |
| GPU process, N = 1 / N = 64 (peak) | 44,334 / 62,766 MiB | 34,546 / 53,224 MiB |
| slot memory at N = 64 (peak) | 20.32 GB | 20.32 GB |
| engine slot budget (`SALMON_SLOT_GB` default = MemAvailable after load − 8 GB; printed only, never used, removed 2026-12-15) | 53.6-53.8 GB | 63.8-63.9 GB |
| server slot limit (`SLOT_BUDGET`) | 45 GB | 107 GB (56 GB since the fix below) |

- The engine's slot budget was only printed at startup; no code read it. The server's `SLOT_BUDGET` is the only slot limit, so the engine value and `SALMON_SLOT_GB` were removed (2026-12-15). With this workload 64 slots use 20.3 GB for both models and the GGUF peak leaves 35 GB free. Filling 64 slots to the budget with long contexts was not tested.
- The server's limit is "MemTotal − weight files − 24 GB". For the GGUF the weight files are the main file + the MTP sidecar (61.4 GB) → 45 GB. For Ultra the formula used to count `*.safetensors` in the model directory (the v1.8.0 rule for MLX directories), of which there are none, so the limit was 107 GB, more than the free memory. It now counts the files the engine opened, `*Ultra.strata` + `*MTP.strata` + `*PLE-Q8_0.gguf` → 56 GB on the same Spark; the GGUF limit and all replies are unchanged (same replies bit for bit before and after for both models, `tests/serve_e2e.sh` 24 ok for both).

**Single stream** (`--cases short,long,prefix --long-lens 4096,16384`, then `--cases long --long-lens 32768 --long-repeats 1 --no-warmup`, seed q4cmp20261208; fresh server with an emptied SSD cache directory; 2 sessions per model in the order GGUF, Ultra, Ultra, GGUF; medians over all runs, n = runs):

| metric | GGUF | Ultra |
|---|---:|---:|
| short code: TTFT (s) / prefill (tok/s) / decode (tok/s), n = 6 | 0.283 / 2159 / **91.9** (91.6-92.3) | 0.256 / 2381 / **117.8** (116.5-118.4) |
| short prose: TTFT / prefill / decode, n = 6 | 0.277 / 2134 / **76.7** (76.3-77.2) | 0.252 / 2349 / **84.0** (82.5-86.2) |
| long 4K (4106-4107 tokens): TTFT / prefill / decode, n = 4 | 1.103 / 3725 / 82.5 | 1.087 / 3779 / 89.4 |
| long 16K (16374-16375): TTFT / prefill / decode, n = 4 | 4.407 / 3716 / 77.6 | 4.289 / 3818 / 92.0 |
| long 32K (33417): TTFT / prefill / decode, n = 2 | 9.231 / 3620 / 74.9 | 9.024 / 3703 / 93.7 |
| prefix 16K turn 1: TTFT, n = 4 | 4.407 | 4.296 |
| prefix 16K turn 2 (16320 cached of 16530): TTFT, n = 4 | 0.198 | 0.172 |

Load (server start to listening, including the warm-up; 6 sessions each): GGUF 16.1-16.5 s (engine open 14.0-14.3 s: weights 4.69-4.81 s at ≈ 8.2 GB/s, PLE table 8.9-9.1 s), Ultra 14.4-14.6 s (engine open 12.5-12.6 s: weights 3.31-3.39 s, PLE 8.9-9.0 s).

The prefill and TTFT figures belong to the build at 1872cf5: the GGUF prefill numeric path is still being examined and may change.

### Where the decode time goes (single path, no MTP)

- Bytes read per token, from the tensor shapes (bd4a879): DeltaNet 30 × 35.91 MB = 1077 MB, QSA 10 × 31.59 = 316, HC 81 × 8.45 = 684.4, shared experts 133.7, routers 41.9, routed experts 8 × 3.342 × 40 = 1069.5, PLE projections 22.3, lm_head 540.3: 3.885 GB of weights, plus 2 × 62.9 MB of DeltaNet state, ≈ 4.01 GB. At 255 GB/s, the sustained weight-streaming figure of [SPARK.md](SPARK.md) for the current (post-OTA) host, that is a floor of 15.7 ms per token (15.2 ms for the weights alone). An earlier version of this page used 238.5 GB/s, which is the pre-OTA level.
- Measured: 17.88-18.27 ms per token (zh_long, 256 tokens, 3 runs), Ultra 15.65-15.90 ms in the same period (bd4a879); 18.38-18.41 vs 15.97-15.99 ms after the prefill and batch work (1872cf5). The GGUF path is 14-16 % (bd4a879) and 17 % (1872cf5) above its byte floor; the gap to Ultra comes from the file: Q8_0 experts (34 B per 32 values) and BF16 HC carry more bytes than Ultra's mixed quantization. The design estimate before any code was ≈ 67 tok/s for the GGUF against ≈ 81 tok/s for Ultra without MTP.
- Kernel time summed over 128 steps (nsys, eager, inflated by the tracing; only the ratios matter), GGUF vs Ultra (1872cf5): dense 1567 vs 1517 ms, routed MoE 686 vs 551 ms, HC 624 vs 320 ms, lm_head 284 vs 284 ms.
- Per kernel, nb 1 (ncu, cache flushed, 1872cf5): lm_head 2291 µs (byte floor 2265 µs at 238.5 GB/s, 99 %); routed experts gate+up 101.2 µs + down 46.8 µs (`kq_sxmoe_bench`: gate+up ≈ 96 % of its floor, the remaining gap is in down + combine); HC 24.0 + 24.0 µs per HC (81 per token).
- HC is the part with room left: the BF16 HC is latency-bound, not bandwidth-bound (ncu: occupancy 33 %, L2 hit 99.9 %, stalls on shared-memory stores / loads and weight loads; every block does only 4 rounds). Variants tried and not kept (cp.async pipeline, 3 blocks/SM, broadcast layout, 4 tokens per thread group): all within noise or slower. An FP32 CUDA-core HC has an instruction floor of ≈ 40-47 µs at nb 72; a large further cut needs tensor cores (BF16 hi/lo), which changes the numbers and would have to change nb 1 too.
- MTP: one draft step 1.1175 ms (byte floor 1.004 ms, 90 %); a K = 4 round 4.44 ms (c890e69). Verify rounds cost 1.20 / 1.42 / 1.56 × a plain step for 1 / 2 / 3 drafts, the same ratios the speculative-depth policy was tuned with for Ultra (1.22 / 1.44 / 1.56), so the policy constants were not retuned.

### Concurrent decode (GPU time per step, no CPU, 64 tokens, `SALMON_PAR_NOREF`, 1872cf5)

| nb | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GGUF (ms) | 18.09 | 23.26 | 32.88 | 48.26 | 74.05 | 113.20 | 166.66 |
| Ultra (ms) | 15.90 | 20.07 | 28.37 | 41.79 | 63.03 | 96.15 | - |

### Concurrent MTP cost model and rows per round (2026-12-26)

`par_cost` / `par_plain` (`src/cuda/eng_spec.c`) decide how many drafts a concurrent round verifies and when it does not speculate at all. The coefficients are picked by model. `PAR_GGUF` was fitted on this file with 128 rows per round (57 points, mean GPU time per round): mean error 1.7 %, max 5.4 %; the plain step within 1.2 %. The Ultra values used before were 8.9 % too low on average. In the server the two sets give the same throughput at every N within the noise (N = 2-64, 4-5 rounds).

Rows per round: 128 by default (`SM_BMAX`, `make BMAX=<64-128>`; `SALMON_PAR_ROWS` lowers it at run time). Total throughput against 72 rows (server, same prompts, alternating rounds; all replies identical):

| N | 256 tokens per request (3-5 rounds) | 768 tokens per request (2 rounds) |
|---:|---|---|
| 2-16 | within ±1.1 % | - |
| 32 | 313.6 → 313.7 | 367.3 → 373.3 (+1.6 %) |
| 48 | - | 359.6 → 414.6 (+15.3 %) |
| 64 | 337.7 → 367.5 (+8.8 %) | 386.6 → 429.9 (+11.2 %) |

Switching between concurrent MTP and batched decode: with 72 rows and about 48-64 conversations there is little room for drafts (B = 48: a round is stuck at 72 tokens, 384-409 tok/s against 386-407 for batched decode), so the two are about even and the scheduler may change sides. With 128 rows MTP is ahead (467-502 against 402) and no N changed sides in any run. The three switches at N = 32 of the 2026-12-13 sweep did not come back in 16 runs of the 72-row build, so the cause of that slow round is still unknown.

To refit (GPU otherwise idle, `P=$(MODEL=models/ou-gguf tests/par_prompts.sh /tmp/pp $B)`, B different prompts):

1. Speculating rounds. For B = 2, 4, 8, 16, 24, 32, 48, 64 and d = 0, 1, 2, 3:
   `SALMON_MODEL=models/ou-gguf SALMON_SLOTS=64 SALMON_PAR=$P SALMON_PARM=1 SALMON_PAR_NOREF=1 SALMON_PAR_PROF=1 SALMON_PAR_FIX=$d build/run @/tmp/pp/p00.ids 128`.
   `SALMON_PAR_FIX` verifies d drafts per conversation, up to `SALMON_PAR_ROWS` rows, and never skips a round. On exit stderr has one `[cost] B … R … n … ms … min …` line per (conversations, rows). Use `ms` for n ≥ 5 (`min` fits worse: 2.2 %). Finished conversations leave the round, so one run also gives points at smaller B.
2. Plain steps: the same without `SALMON_PARM`, `SALMON_PAR_FIX`; one GPU time per B.
3. Least squares for `c0 + cb·B + ce·U(B + rx·(R − B)) + cr·R` with U(x) = E·(1 − (1 − 16/E)^x), E = the number of experts (`E_E`), scanning rx over 0.2 … 1.0; and `p0 + pb·B + pe·U(B)` for the plain steps. Weight by 1/ms (relative error).
4. Accept only if the fit is within about 2 % on average **and** the server is not slower at any N: for Ultra, a refit that matched the data better lost 1.7 % at B = 64.

### Prefill and TTFT (`src/core/run.c`, GPU only)

| prompt | GGUF prefill (tok/s) | Ultra prefill (tok/s) | GGUF TTFT cold / RAM hit / SSD hit (ms) | Ultra TTFT cold / RAM hit / SSD hit (ms) |
|---|---:|---:|---|---|
| 4171 tokens | 3639 / 3850 | 4032 / 4036 | 1294-1309 / 201-202 / 230-232 | 1260-1272 / 173-174 / 201-202 |
| 16588 tokens | 3556 / 3824 | 3983 / 3972 | 4605-4654 / 198-200 / 263-264 | 4522-4562 / 174 / 239-240 |
| 33102 tokens | 3761 / 3763 | 3841 / 3870 | - | - |

Two alternating runs each (GGUF and Ultra interleaved). Prefill tok/s: `SALMON_PREFILL=1 SALMON_PF_REP=3` at a91e635; TTFT: `SALMON_TTFT` at 1872cf5 ("RAM hit" resumes from a snapshot near the end of the prompt, "SSD hit" from the SSD file). The prefill numeric path may still change (see Known limitations).

## Known limitations

- Image input: with the mmproj file in the directory; without it, requests with images get HTTP 400 ([VISION_QWEN4.md](VISION_QWEN4.md)).
- Only the Q8_0 main file and the Q8_0 MTP sidecar load.
- Memory: the GGUF model holds 38.52 GB of device weights plus the 21.76 GB PLE table (60.3 GB together; Ultra 28.29 + 21.76 = 50.1 GB). The tests load it only with MemAvailable ≥ 85 GB (72 GB for Ultra).
