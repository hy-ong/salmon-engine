# salmon-engine

A hand-written C23 engine and Anthropic-compatible server for Qwen4-35B-A3B, with two backends:

- **CUDA** (`src/cuda`): for one NVIDIA DGX Spark (GB10, `sm_121a`, aarch64 Linux). Works; everything below describes it.
- **Metal** (`src/metal`): for Apple silicon. Works for text: `salmon-serve` runs a qwen4exp GGUF (see [GGUF model](#gguf-model-openuncensored-qwen4-35b-a3b-q8_0)), with concurrent requests. Strata's Ultra files are not supported, MTP files are not used and images get HTTP 400. Building on macOS needs Homebrew `zstd`, `jpeg-turbo` and `libomp`.

The backend is picked from the operating system (`BACKEND=metal|cuda` overrides it).

salmon-engine is the merge of qwental (Metal, this repository up to 1.8.0) and qwenark (CUDA). The merged version is not released yet; releases stay on the 0.x numbering that `--version` reports.

The last release, 1.8.0, is qwental: the Qwen3.8-Flash-Next engine for Apple silicon (tag `v1.8.0`).

It runs Strata's official Qwen4-35B-A3B files: `Qwen4-35B-A3B-Ultra.strata`, `Qwen4-35B-A3B-PLE-Q8_0.gguf` and `Qwen4-35B-A3B-MTP.strata` (sizes and sha256 in [docs/STRATA_QWEN4.md](docs/STRATA_QWEN4.md)), and the OpenUncensored Qwen4-35B-A3B Q8_0 GGUF (see [GGUF model](#gguf-model-openuncensored-qwen4-35b-a3b-q8_0)).

[docs/STRATA_QWEN4.md](docs/STRATA_QWEN4.md) has the measurements against Strata on the same Ultra files; [docs/PLAN.md](docs/PLAN.md) has the status and the decisions; [docs/SPARK.md](docs/SPARK.md) has the GB10 measurements behind the design.

## What works

- Decode of Qwen4-35B-A3B from the Strata Ultra artifact, following the forward order of Strata q4-lite: hyper-connections, Gated DeltaNet and QSA layers, routed and shared experts, PLE, lm_head.
- Prefill on tensor cores (`src/cuda/kpf`), several waiting prompts in one forward.
- MTP speculative decoding with the official `MTP.strata` drafter, for one request and for concurrent requests.
- Concurrent decode of up to 64 conversations in one forward, with continuous batching of prefill and decode; paged KV with prefix pages shared between slots; prefix cache with state snapshots and an SSD tier.
- `salmon-serve`: Anthropic `/v1/messages` (streaming, tool use), `/v1/messages/count_tokens`, OpenAI `/v1/chat/completions`, `/v1/models`, `/health`, and a monitor dashboard after Strata's web Monitor (`GET /` and `GET /dashboard`, data from `GET /status`; page in `src/core/dashboard.html`).
- Image input (JPEG, PNG) with the model's own vision encoder on the GPU, in both model directories (see [Vision](#vision)).

## Vision

Images are read when the model directory has the vision weights: `Qwen4-35B-A3B-Vision.strata` in the official directory, `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf` in the GGUF directory. Both files hold the same weights (checked value for value against the HF release), and the preprocessing, the encoder and the image positions follow HF transformers; the checks are in [docs/VISION_QWEN4.md](docs/VISION_QWEN4.md). Without a vision file the server runs text as before and answers requests with images with HTTP 400; `/v1/models` lists `input_modalities` and `/status` has a `vision` object.

Images are sent inline as base64:

```
# Anthropic
{"role": "user", "content": [
  {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo..."}},
  {"type": "text", "text": "What is in this picture?"}]}

# OpenAI (also "input_image" with "image_url": "data:...")
{"role": "user", "content": [
  {"type": "text", "text": "What is in this picture?"},
  {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,/9j/4AAQ..."}}]}
```

- Formats: JPEG and PNG, decoded like HF (EXIF orientation applied). Other formats (WebP, GIF, ...) and 16-bit PNG get HTTP 415; a damaged file, an aspect ratio above 200 or more source pixels than `--image-max-pixels` get HTTP 400; an image larger than `--image-max-mb` gets HTTP 413.
- Not supported (HTTP 400 with the reason): image URLs (http/https; the server does not fetch), `file_id` / files API, video.
- Several images per request (up to 1024), anywhere in user, system, assistant or tool-result content; text and image requests run concurrently.
- Tokens: an image of H x W pixels after HF's `smart_resize` (sides rounded to multiples of 32) costs N = (H / 32) x (W / 32) tokens plus 2 (`<|vision_start|>`, `<|vision_end|>`). N is between 64 and the per-image limit; larger images are scaled down as HF does, not rejected. These tokens count in `usage` (`prompt_tokens`, `input_tokens`), in `/v1/messages/count_tokens` and against the context limit.
- Caching: an image's embedding is kept by its SHA-256 (LRU, 1 GB), so the same image is not encoded again; the next turn of a conversation reuses the prefix cache like text does (from the last 64-token snapshot of the shared prefix), image tokens included.
- Options: `--image-max-tokens N` (per-image token limit, 64-16384, default 4096; HF's own limit is 16384), `--image-max-mb N` (bytes per image after base64 decoding, default 20), `--image-max-pixels N` (source pixels, default 89,478,485), `--max-body-mb N` (request body, inline images included, default 256).
- The encoder runs on its own CUDA stream in slices of about 8 ms, so other conversations keep decoding while an image is encoded (more slowly: with a 4096-token image being encoded, one-stream decode went from 16.4 to 33.6 ms per token).
- Time per image on the Spark, alone (0a4b4a0): preprocessing (decode, resize, SHA-256) 0.5 / 2 / 8 / 32 / 123 ms and encoder 13 / 40 / 209 / 1743 / 21740 ms for 64 / 256 / 1024 / 4096 / 16384 tokens; the first image also loads the 0.89 GB of weights (about 0.2 s). Large images are dominated by attention over all patches, which is why the default limit is 4096 tokens (a 2048 x 2048 image is not scaled down; a 4032 x 3024 photo becomes 2336 x 1760, 4015 tokens). The image's prompt tokens then cost the same as text tokens in prefill.

## Correctness

- Against Strata: `make q4-verify` (`tests/q4_vs_strata.sh`) runs the same prompts through salmon-engine and `strata-q4-lite` on the same Ultra artifact. Pass = greedy output equal (or Strata's top-2 gap < 0.05 at the first difference) and teacher-forced KL mean < 0.01, up to the first EOS.
- Concurrent vs alone: up to 8 conversations must be bit-identical to running alone; above 8, distribution-equivalent (KL mean < 0.01, same threshold). Checked with a different prompt per conversation (`tests/par_prompts.sh`). nb 16 / 32 / 64, plain and with concurrent MTP, are currently bit-identical too.

## Build and test (on the Spark)

The CUDA backend is built and tested only on the Spark, with CUDA 13.0 at `/usr/local/cuda-13.0`. GPU jobs take `flock` on the shared lock (`GPU_LOCK`, default `~/salmon-engine-gpu.lock`).

```
make -j16                 # all binaries in build/
make test                 # no model needed: chattest, chat golden files, serve_sched_unit, diagcheck, sysstatcheck, gpu_smoke, nfcheck, spec unit tests
make test-model           # needs MODEL (default models/qwen4-ultra): tokenizer, chattest with the tokenizer, strataload mapping check
make q4-verify            # against official Strata and batch == alone; Q4_NB="16 32 64" / Q4_NB_MTP="16 32 64" add larger batches
make load-bench           # load the weights into GPU memory and time it
build/salmon-serve --model models/qwen4-ultra --port 8080
```

Up to 12 requests run at once; more wait in the queue. Finished conversations stay in KV slots so the next turn continues from there: on CUDA as many as fit in memory, on Metal 12 (`--slots N`). `build/salmon-serve --help` lists the options.

The model directory (`models/`, gitignored) holds `*Ultra.strata`, `*PLE-Q8_0.gguf`, an optional `*MTP.strata`, an optional `*Vision.strata` (image input), and the `tokenizer/` directory.

## GGUF model (OpenUncensored Qwen4-35B-A3B Q8_0)

salmon-engine also runs the Q8_0 GGUF of [OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF](https://huggingface.co/OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF) natively: point `--model` at the directory with the downloaded files. The weights are used as they are in the file (Q8_0, BF16, F32); no other weight file is written and nothing is re-quantized. Format facts, verification and the performance breakdown are in [docs/GGUF_QWEN4.md](docs/GGUF_QWEN4.md).

```
models/ou-gguf/
  Qwen4-35B-A3B-Uncensored-Q8_0.gguf        # required (59.4 GB, includes the PLE table)
  mtp-Qwen4-35B-A3B-Uncensored-Q8_0.gguf    # optional: MTP speculative decoding
  mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf # optional: image input (see Vision)
build/salmon-serve --model models/ou-gguf --port 8080
```

- The directory kind is detected from the GGUF metadata; the official directory works exactly as before. Do not put `*Ultra.strata` and the GGUF in the same directory.
- Supported: everything listed under "What works" (prefill, MTP for one and for concurrent requests, concurrent decode up to 64, prefix / SSD cache, the server API). The tokenizer is read from the GGUF and is identical to the official `tokenizer.json`; the chat template is the same as for the official model. `/v1/models` and `/status` report `Qwen4-35B-A3B-Uncensored-Q8_0`, profile `gguf`.
- Image input works with the mmproj file in the directory (see [Vision](#vision)).
- Not supported: the card's Q6_K and Q4_K_M files and the BF16 / Q4_K_M MTP files (the tensor whitelist accepts only the Q8_0 main file and the Q8_0 MTP file).
- The files were made with llama.cpp at commit `59b7165` (model card); salmon-engine reads them directly and needs no llama.cpp.
- Memory: 38.5 GB of weights on the GPU plus the 21.8 GB PLE table (also in GPU memory, loaded separately); load it with at least 85 GB available.
- Consistency measured so far: kernels bit-exact against CPU references; concurrent decode and concurrent MTP bit-exact to running alone (nb 2-64); MTP output equal to no MTP; SSD cache read-back bit-exact; single-path decode against llama.cpp within llama.cpp's own CPU/GPU noise. Details and known limitations in [docs/GGUF_QWEN4.md](docs/GGUF_QWEN4.md).

**The GGUF and the official Ultra files have different weights and quantization (Q8_0 / BF16 against Ultra's mixed quantization). The table compares the same engine running the two files; it is not a comparison of quality or of engines.**

Concurrency sweep, bench.py `--cases concurrent --concurrency N --repeats 1 --seed q4conc20261208-n<N>-r<R>`, `salmon-serve --parallel 64 --cache-dir "" --stats-file ""`, MTP on, one fresh server per model and round running N = 1-64, rounds R = 1-4 alternating GGUF / Ultra in the same session (2026-12-13, 1872cf5 + a046bca). Medians of 4 rounds; all requests succeeded, 256 tokens each, 0 cached tokens.

| N | GGUF total tok/s | Ultra total tok/s | GGUF / Ultra | GGUF per-req decode | Ultra per-req decode | GGUF TTFT median (s) | Ultra TTFT median (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 80.3 | 97.8 | 0.82 | 88.2 | 108.3 | 0.29 | 0.26 |
| 2 | 107.9 | 134.4 | 0.80 | 60.0 | 76.8 | 0.44 | 0.41 |
| 4 | 149.1 | 183.0 | 0.81 | 43.4 | 54.4 | 0.62 | 0.59 |
| 8 | 199.8 | 240.9 | 0.83 | 29.3 | 36.3 | 1.24 | 1.18 |
| 16 | 256.6 | 310.4 | 0.83 | 19.2 | 23.6 | 1.91 | 1.82 |
| 32 | 319.4 | 367.9 | 0.87 | 12.0 | 14.5 | 3.11 | 2.97 |
| 64 | 319.1 | 355.8 | 0.90 | 5.7 | 6.4 | 5.84 | 5.54 |

Single stream, bench.py `--cases short,long,prefix --long-lens 4096,16384` then `--cases long --long-lens 32768 --long-repeats 1 --no-warmup` (seed q4cmp20261208), same server flags with an emptied SSD cache directory, 2 sessions per model alternating (short: 6 runs, long 4K / 16K and prefix: 4, long 32K: 2; medians). Load = server start to listening, 6 sessions each.

| metric | GGUF | Ultra |
|---|---:|---:|
| short code: TTFT (s) / decode (tok/s) | 0.283 / 91.9 | 0.256 / 117.8 |
| short prose: TTFT (s) / decode (tok/s) | 0.277 / 76.7 | 0.252 / 84.0 |
| long 4K: TTFT (s) / prefill (tok/s) / decode (tok/s) | 1.10 / 3725 / 82.5 | 1.09 / 3779 / 89.4 |
| long 16K: TTFT (s) / prefill (tok/s) / decode (tok/s) | 4.41 / 3716 / 77.6 | 4.29 / 3818 / 92.0 |
| long 32K: TTFT (s) / prefill (tok/s) / decode (tok/s) | 9.23 / 3620 / 74.9 | 9.02 / 3703 / 93.7 |
| prefix 16K turn 2 (16320 cached): TTFT (s) | 0.198 | 0.172 |
| load + warm-up to listening (s) | 16.1-16.5 | 14.4-14.6 |
| weights on the GPU + PLE table (GB) | 38.52 + 21.76 | 28.29 + 21.76 |
| peak system memory used at N = 64 (of 124.6 GB) | 89.1 GB | 79.4 GB |

The prefill numbers are from the build at 1872cf5; the GGUF prefill numerics are still being checked (see [docs/GGUF_QWEN4.md](docs/GGUF_QWEN4.md)).

## Claude Code

`salmon-serve` can run as an always-on systemd service and serve Claude Code. Templates are in `deploy/`: `salmon-serve.service` (replace `@USER@` and `@DIR@`), `salmon-serve.env.example` (model, address, port, context, cache directory and size, memory limits) and `prestart.sh`, which waits until the listen address exists and enough memory is free before the model loads. Build a committed revision into its own directory (`git archive`), point `@DIR@/current` at it, and restart the service to switch.

Thinking that falls into a loop is closed early and the model answers. In the history, a looping thinking block is cut back to the part before the loop, so that the next turn does not copy it (`SALMON_NO_LOOP_TRIM=1` sends the history unchanged). Counters are in `/status` under `think_loop`.

Memory on the Spark: while it runs, the service keeps no memory back for other users, only enough not to be killed by earlyoom (the numbers are in `salmon-serve.env.example`). `SALMON_SLOT_MEM_GB` is the upper limit of the KV slots; the actual budget (`/status` `slot_budget_gb`) follows the available memory and recovers without a restart. Idle slots are written to the SSD cache and freed before a new conversation is loaded. A request is admitted when every running conversation can still finish, not only when all of them fit at `prompt + max_tokens` at once; if they do grow that far, some pause until another finishes. Otherwise it waits (`queue_reason` `memory`), gets `529` when the current budget is too small even with nothing else running, and `400` only when it is over `SALMON_SLOT_MEM_GB`.

On SIGTERM (`systemctl stop` / `restart`) running and queued requests get `529`, and every slot is written to the SSD cache, the largest first, so conversations continue from there after the restart. The 45 s include files still being written in the background; slots that cannot be written in that time are dropped; the process ends within `TimeoutStopSec=60`. A second SIGTERM ends it at once. The Metal backend exits directly, as before.

The server has no API key. Listen only on a private address (for example the Tailscale one); `--host` binds one IPv4 address. The example env uses port 80, so the dashboard opens at `http://<host>/`; the unit grants `CAP_NET_BIND_SERVICE` for that.

The dashboard's top card shows the all-time usage (`/status` `lifetime`, kept in `stats.json`) and what it would cost at OpenRouter's qwen/qwen4-35b-a3b prices (constants in `src/core/dashboard.html`, dated).

Point Claude Code at it with environment variables, for example from a small launcher script:

```
ANTHROPIC_BASE_URL=http://<host>                # add :<port> when SALMON_PORT is not 80
ANTHROPIC_AUTH_TOKEN=any                       # not checked
ANTHROPIC_MODEL=qwen4-35b-a3b                  # any non-Claude name: the server echoes it, and a Claude name makes the model call itself that model
ANTHROPIC_DEFAULT_OPUS_MODEL=qwen4-35b-a3b     # same for _SONNET_, _HAIKU_ and _FABLE_: subagents with model: opus / sonnet / haiku / fable,
CLAUDE_CODE_SUBAGENT_MODEL=qwen4-35b-a3b       # background requests and the auto-mode classifier then use the same name
CLAUDE_CODE_AUTO_MODE_MODEL=qwen4-35b-a3b
CLAUDE_CODE_MAX_CONTEXT_TOKENS=1048576         # Qwen4's native window (server: --ctx 1048576)
CLAUDE_CODE_MAX_OUTPUT_TOKENS=32000
CLAUDE_STREAM_IDLE_TIMEOUT_MS=1800000          # see below
API_TIMEOUT_MS=1800000
CLAUDE_CODE_RETRY_WATCHDOG=1                   # keep retrying 529s (see below)
CLAUDE_CODE_RETRY_WATCHDOG_MAX_WAIT_MS=1800000
```

A busy server can keep a request in its queue or in chunked prefill for minutes before the first output token. Claude Code
aborts a non-streaming request after 5 minutes without a byte (the server cannot send keep-alives in a non-streaming
response), and a streaming one after about 5 minutes of `ping`s plus `CLAUDE_STREAM_IDLE_TIMEOUT_MS`; after a failed
streaming attempt it retries without streaming, so the same request is then cut at 300 s again and again.
`CLAUDE_STREAM_IDLE_TIMEOUT_MS=1800000` (the maximum) raises those limits to 30 minutes, and `API_TIMEOUT_MS` has to be at
least as high.

When the queued prefill would take longer than `SALMON_MAX_WAIT_S` the server answers `529` with `retry-after`, and it
admits a rejected prompt for sure once it has been retried for 2 × `SALMON_MAX_WAIT_S`. Claude Code by default stops at the
third `529` and shows an API error; `CLAUDE_CODE_RETRY_WATCHDOG=1` keeps it retrying (here for up to 30 minutes).

and start it as `claude --autocompact 400k`: Claude Code compacts a native 1M Claude model near 400K by default (`auto`), but a model name it does not know only at the full window. Pass `--autocompact 1m` to use the whole window.

Do not set `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC`: it also turns off feature-flag fetching, and then auto mode has no local classifier to fall back on and refuses every action it has to check.

What Claude Code sends and how the server handles it (checked with Claude Code 2.1.346 through a logging proxy):

- `POST /v1/messages?beta=true`, streaming, with the `anthropic-beta` values it sends to any model (`claude-code-20250219`, `interleaved-thinking`, `context-management`, `advanced-tool-use`, `effort`, ...); headers are not needed by the server.
- System prompt as blocks with `cache_control`; mid-conversation `role: system` messages; the billing header line is pinned so the prefix cache holds. `cache_control` is not needed: every request reuses the longest cached prefix, and `usage` reports it as `cache_read_input_tokens`.
- Tools as `{name, description, input_schema}`, MCP tools with `defer_loading` and `tool_reference` blocks from ToolSearch; `tool_result` with text or images; images in user messages.
- `thinking: {"type": "adaptive"}` plus `output_config.effort`. Thinking is on only when `thinking` is there (enabled / adaptive); with thinking switched off Claude Code sends only the effort, and the model answers without thinking. `display: "omitted"` is ignored (thinking is streamed).
- `context_management` is ignored (nothing is cleared on the server); auto-compact keeps the context inside the window. `/v1/messages/count_tokens` is answered with the real token count; `/context` shows the window set by `CLAUDE_CODE_MAX_CONTEXT_TOKENS`.
- Server-side tools are not run: a request with `web_search_*`, `web_fetch_*`, `code_execution_*` or `tool_search_tool_*` tools gets HTTP 400, so Claude Code's WebSearch fails with that error instead of returning text the model made up. WebFetch works (Claude Code fetches the page itself and asks the model to read it).
- Auto mode: Claude Code first asks for a server-side safety check, which this server does not do; it then falls back to its own classifier requests, which run on the model like any other request.

## Layout

| path | what |
|---|---|
| `src/core` | backend-independent code: model binding (`model.c`, `model_gguf.c`), file readers (`strata.c`, `gguf.c`, `st.c`), tokenizer, chat template, JSON, speculation policy, image preprocessing, the engine API (`engine.h`), the HTTP server (`serve.c`, `dashboard.html`) and the engine runner (`run.c`) |
| `src/plat` | platform layer behind `plat.h`: `linux/`, `macos/` (memory, process and system statistics), and the parts both share (`plat_posix.c`, `diag.h`) |
| `src/cuda` | CUDA engine: `engine_cuda.c` (slots, prefix cache, SSD cache), `eng_core.c`, `eng_pf.c`, `eng_kv.c` (decode, prefill, KV), `qwc_io.c` (SSD cache file I/O), `eng_spec.c`, `eng_mtp4.c` (MTP), `eng_vis.c`, `vis_dev.c` (vision), `gpu_cuda.cu`, `wload.c` (backend, O_DIRECT weight loader) |
| `src/cuda/kops`, `kq`, `kpf`, `kvis` | decode ops, quantized matvec / GEMM / MoE kernels, prefill kernels, vision kernels |
| `src/metal` | Metal backend (`gpu_metal.m`), `engine_metal.c` (the engine API), `kernels/` |
| `mk/` | `cuda.mk`, `metal.mk` and the CUDA kernel libraries |
| `tools/`, `tests/`, `bench/` | model checks and unit-test programs; tests; benches (`bench/spark` GB10, `bench/metal` Apple silicon) |

Files that come from 1.8.0 start with a provenance line (`from v1.8.0 (path, tag ...)`); where a comment compares with `v1.8.0`, it means the Metal engine of that tag, whose C prefix was `qw_` and whose environment variables were `QW_*`. The code comments are in Chinese.

## License

MIT (see `LICENSE`). The `.strata` reader, the MTP forward and the dashboard follow Strata (MIT); the notices are in the files.
