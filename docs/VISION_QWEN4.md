# Image input for Qwen4-35B-A3B

salmon-engine reads images (JPEG, PNG) in both model directories with the model's own vision encoder, running natively on the GPU. This page lists the facts behind the implementation and how each part was checked against Hugging Face transformers (the reference). How to use it is in the README ([Vision](../README.md#vision)). No speed comparison with other engines is made here.

Reference used throughout: HF `Qwen/Qwen4-35B-A3B` at revision c93e56b88723044caa5fb44d752795e41f7a0cc8, transformers 5.27.1 (`qwen4_moe`), torch 2.10.0+cu130, torchvision 0.25.0+cu130, on the Spark (`tests/vis/README.md`).

## Architecture (from the HF config and modeling code)

- Vision tower: ViT with 27 blocks, hidden 1152, 16 heads (head dim 72), FFN 4304 with `gelu_pytorch_tanh`, patch 16, temporal patch 2 (a still image is fed as two equal frames), spatial merge 2, learned 48 x 48 position table interpolated bilinearly (`align_corners=True`) to the patch grid, 2D axial rotary embedding (theta 10000, 18 frequencies per axis), no deepstack.
- Merger: LayerNorm(1152) on each patch, 2 x 2 neighbouring patches concatenated to 4608, fc1 4608 -> 4608, `nn.GELU()` (erf), fc2 4608 -> 2048. One image token per 2 x 2 patches.
- Resolution: HF `smart_resize` with factor 32, `shortest_edge` 65536 and `longest_edge` 16777216 pixels, i.e. 64 to 16384 tokens per image; bicubic resize with antialiasing on uint8; mean = std = 0.5.
- Chat protocol: the official `encoding_qwen4.py` (HF `processing_qwen4.py` uses it and refuses Jinja templates). An image part becomes `<|vision_start|><|image_pad|><|vision_end|>` (ids 248053, 248056, 248054); the processor expands each `<|image_pad|>` to the image's N tokens. There is no "Picture N:" prefix. Images are numbered in the rendered order (tool results reordered by `tool_call_id` first).
- Text backbone: interleaved M-RoPE (`mrope_section` [11, 11, 10]); see [Positions](#positions-in-the-text-model).

## Weights: one device image from both directories

| directory | file | content |
|---|---|---|
| official | `Qwen4-35B-A3B-Vision.strata` (893,190,144 B) | 333 BF16 tensors under HF names |
| GGUF | `mmproj-Qwen4-35B-A3B-Uncensored-BF16.gguf` (902,822,528 B) | 334 tensors (`clip`, `qwen3vl_merger`): matrices BF16, norms / biases / position table / patch embedding F32, the Conv3d patch embedding split into `.weight` and `.weight.1` |

- The 333 vision tensors of the HF safetensors (fetched by range requests, `tests/vis/hf_fetch_visual.py`), the Vision.strata tensors and the mmproj tensors are equal value for value: Vision.strata 333 / 333 bit-identical to HF; every mmproj F32 tensor converts to BF16 without loss and equals HF, and `v.patch_embd.weight` / `.weight.1` equal HF `patch_embed[:, :, 0]` / `[:, :, 1]` (`tests/vis/cmp_vis_weights.py`, 4e8a14d).
- `src/core/vis_load.c` (layout) and `src/cuda/vis_dev.c` (load into the GPU) read either file into the same device image (HF names in lexical order, each tensor 256-byte aligned, gaps zero, all BF16; 893,145,088 B, equal to the first 893,145,088 B of the Vision.strata S3 section). Loaded from both directories the images have the same sha256 (`024a5539b1ec13ff…`) and each equals the image a CPU program builds from the plan (`tests/kvis/vis_load.sh`; 11 damaged GGUF and 11 damaged Strata files rejected as expected; 2456812).
- Loading is lazy: opening the model only checks the vision file's header; the 0.89 GB are read at the first image (about 0.2 s) and taken out of the KV budget. A directory without a vision file serves text as before and answers image requests with HTTP 400.

## Preprocessing: bit-identical to HF

`src/core/vis_pre.c` (4e8a14d, 1db2a82) decodes, orients, resizes, normalizes and patchifies on the CPU.

- Decoding follows HF's path (`torchvision.io.decode_image(mode=RGB, apply_exif_orientation=True)`): JPEG through libjpeg-turbo with torchvision's settings (ISLOW IDCT, fancy upsampling, CMYK conversion, APP1 orientation), PNG through `stb_image` (alpha dropped like `convert("RGB")`, eXIf orientation applied). 16-bit PNG is rejected (HF's own pixel values are broken for it: maximum 513), as is an aspect ratio above 200 (HF raises).
- Checked: `smart_resize` 6,251 size pairs with 0 differences; the uint8 antialiased bicubic resize on 240 noise images with 0 differences; decoded RGB, resized pixels and `pixel_values` of the 26 usable test images (14 JPEG, 12 PNG: alpha, LA, palette with tRNS, interlaced, EXIF orientations 2-8, CMYK, progressive, 4:2:0 / 4:4:4) bit-identical to HF, with libjpeg-turbo 2.1.5 and 3.1.2 and with SIMD on and off (`tests/vis/pre_test.c`, 1db2a82). Truncated files, fake headers, bad CRCs, the pixel limit and 2,400 bit-flip fuzz cases fail cleanly (ASan + UBSan).
- `pixel_values = (u8 - 127.5f) / 127.5f` in FP32, a true division (multiplying by the reciprocal does not give the same bits).

## Encoder: CUDA, compared with HF in float64

`src/cuda/kvis/` (5079630): BF16 tensor-core GEMMs with FP32 accumulation, flash-style non-causal attention, LayerNorm, 2D rope, erf GELU in the merger. The GEMM accumulates each 64-wide K step in a zeroed register and then adds it to the running sum in IEEE round-to-nearest (accumulating directly in the MMA truncates toward zero and the error grows with K).

- Per kernel, against a float64 emulation of the same definition: error between 0.38x and 1.26x that of an FP32 NumPy implementation (`tests/kvis/kvis_check.py kernels`).
- Whole tower, merger output against HF in float64 on 25 test images: relative L2 1.9e-5 to 1.3e-4, which is 1.17x to 7.42x the error of HF's own FP32 run (worst: `exif5_24x16.jpg`). Each image encoded 3 times, and with another process running MMA work on the GPU at the same time: bit-identical.
- Negative controls (the check must fail, threshold 10 x the pass limit): patches shuffled (0.99), h and w swapped (0.90), no rope (0.99), position table not interpolated (0.73), tanh GELU in the merger (7.7e-3), half of the patch weights (0.60). All caught.

## Positions in the text model

`src/eng_*.c`, `src/cuda/kops/attn.cu` (9859700). Image tokens enter the backbone as embedding rows; the token id at those positions is a virtual id derived from the image's SHA-256, so the prefix cache and the SSD cache keep working by comparing ids.

- Rope position and KV row are separate: text advances by 1 per token; an image starting at rope position s gives its k-th token (t, h, w) = (s, s + k / gw, s + k % gw), and the text after it continues at s + max(gh, gw). Frequency pair d uses h when d % 3 == 1, w when d % 3 == 2 and d < 30, t otherwise. With t = h = w this is the old 1D rope bit for bit.
- QSA indexer block keys are rotated to the position of the block's first member; PLE uses `<|image_pad|>` (248056) at image positions, also as n-gram context; MTP uses the image embedding row at image positions (affects only the acceptance rate; output with and without MTP is identical).
- Checked against HF `get_rope_index` / `get_vision_position_ids`: 11 cases (up to 2,660 rows, images at the start, middle and end, two aspect ratios) with 0 differences in positions and frequency assignment (`tests/vc_hfpos.py`, c01399c).
- An image made of 1 x 1 "images" whose embedding is the token's own embedding gives logits bit-identical to plain text at every step (Ultra, up to 300 images).
- Concurrency and caching with images: 8 conversations mixed with text, sequential vs batched vs MTP, bit-identical at every step; nb 16 / 32 / 64 bit-identical; prefix cache, SSD cache and chunked prefill (64 / 512) bit-identical to recomputing; a different image with the same text, or a forced 31-bit id collision, gets no cache hit. Both directories (`src/core/run_vis.h`, c01399c).
- Text only: the 24 logits and 8 generation references unchanged, SASS of all existing kernels identical, `q4_vs_strata`, `gguf_verify` and `serve_e2e` pass, and prefill / decode speed within noise.
- Negative controls on a 2,660-row case: 1D rope (KL 2.20), block keys rotated by row (2.98e-2), no position shift after the image (1.42), PLE with the wrong token (0.22).

## llama.cpp (background only)

llama.cpp's `mtmd` (build b12973) differs from HF in four places, so it was used only as a cross-check, never as the reference:

1. The merger uses tanh GELU instead of erf.
2. Without `--image-min-tokens 64 --image-max-tokens 16384` it limits images to 8-4096 tokens (the mmproj has no min / max pixel keys).
3. Its resize is not torchvision's antialiased bicubic.
4. It does not apply EXIF orientation.

With the token limits matched, its merger output differs from HF by 1.5e-2 to 9.6e-2 relative L2 on ordinary images (HF's own BF16 run: 2.8e-2 to 1.1e-1), and by about 0.8-0.98 on EXIF-rotated images (`tests/vis/hf_llcpp_cmp.py`, 8853265). Its image positions agree with HF and with salmon-engine (s -> s + max(gh, gw)); its single-token logits are too noisy for a decisive comparison (text-only KL to salmon-engine 0.17).

## Server

`src/core/chat.c`, `src/core/tok.c`, `src/core/serve.c`.

- Accepted: OpenAI `image_url` with a `data:image/...;base64,` URL (string or object), Responses-style `input_image`, Anthropic `image` with `source.type: "base64"`; in user, system, assistant and tool-result content. Not accepted (HTTP 400 with the reason): http(s) URLs (fetching is off; there is no HTTP client), `file_id`, Anthropic `url` / `file` sources, video.
- The prompt is the official rendering with each image expanded to `<|vision_start|>`, N image tokens, `<|vision_end|>`. For three requests (1, 5 and 2 images, the last two inside tool results) the token ids equal those of the HF processor (`apply_chat_template(tokenize=True)`) after expansion, and N equals HF's `image_grid_thw` (`tests/chat/q4/img_*`, `make test-model`; d85d669).
- Each image counts N + 2 tokens in `usage` (`prompt_tokens` / `input_tokens`), in `/v1/messages/count_tokens` (computed from the image header, without decoding pixels) and in the context limit.
- The engine (0a4b4a0) runs the encoder on its own stream in slices of about 8 ms, one image after another. At most two slices are queued, except before a prefill forward, when about as many as that forward will take are queued because nothing polls until it returns; the server submits images on the engine thread and admits the request once its images are ready, so other conversations keep decoding; a conversation running alone also advances the encoder at every token and between prefill segments, and yields once the images are ready. Slicing gives bit-identical embeddings (26 images). Embeddings are shared by SHA-256 and kept in an LRU cache (`SALMON_VIS_CACHE_MB`, default 1024); cache and workspace count toward the engine's memory budget.
- With images, Ultra and GGUF give the right answer on 14 of 14 questions about synthetic images (colors, shapes, digits, directions, EXIF-rotated photos; `tests/vd_qa.py`, a55d990); llama.cpp with matched token limits gets 12 of 14 (both misses are EXIF-rotated images). Embeddings from the engine path equal the encoder run on HF's `pixel_values` bit for bit, and are bit-identical between the two directories (`tests/vd_hf.py`).
- `tests/serve_vis/e2e.py` (run as item 11 of `tests/serve_e2e.sh`): single and multiple images, images between text, both APIs, streaming and not, `usage` = `count_tokens` = text + N + 2 per image with N from HF, a repeated turn served from the prefix cache with the same answer and no new encoding, every error status, text and image requests at the same time (text answers identical to running alone), an image sent during a long text generation answered before that generation ends. Without vision weights: HTTP 400 and text-only `/v1/models`.

## Known limitations

- JPEG and PNG only (WebP, GIF, BMP, HEIC: HTTP 415). No 16-bit PNG.
- No image URLs, no files API, no video.
- At most 1024 images per request; each image at most `--image-max-tokens` tokens (default 4096, up to HF's 16384; larger images are scaled down as HF does), `--image-max-pixels` source pixels (default 89,478,485) and `--image-max-mb` bytes.
- Large images are slow to encode because attention over all patches dominates: 1.74 s at 4096 tokens, 21.7 s at 16384 (0a4b4a0), and other conversations decode about half as fast meanwhile.
- The prefix cache resumes from 64-token snapshots, as for text: the next turn recomputes the part of the prompt after the last snapshot, which can include the end of an image (its embedding is reused, not re-encoded).
