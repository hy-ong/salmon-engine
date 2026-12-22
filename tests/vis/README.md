# tests/vis：vision 的參考資料與前處理檢查

正確性以 HF transformers 為準（`Qwen/Qwen4-35B-A3B` rev `c93e56b88723044caa5fb44d752795e41f7a0cc8`，
transformers 5.27.1、torch 2.10.0、torchvision 0.25.0，aarch64 CPU）。

| 檔案 | 用途 |
|---|---|
| `img/` | 固定測試圖（`gen_test_images.py` 生成，合成圖、無版權與個資）。不同長寬比與大小、小於一個 merge 區塊、超過 16384 token、灰階、RGBA、LA、調色盤 tRNS、Adam7、EXIF 方向 2–8（JPEG 與 PNG eXIf）、CMYK、漸層、文字截圖風格；要拒絕的：16-bit PNG、長寬比 201、WebP、資料不完整的 JPEG（HF 也報錯） |
| `pre_test.c` | `src/core/vis_pre.c` 對 HF 的檢查（`make build/pre_test`；`make test` 會跑）。JPEG 要連 libjpeg-turbo（系統的 `libjpeg.so.8`，見 `src/third_party/README.md`） |
| `smart_resize_cases.txt`、`resize_cases.txt`、`pre_expected.txt` | `gen_pre_cases.py` 用 HF / torch 算出的期望值 |
| `hf_fetch_visual.py` | 用 HTTP Range 只抓 checkpoint 裡的 `model.visual.*`（333 個 tensor，893 MB），不抓整個 checkpoint |
| `cmp_vis_weights.py` | HF 原檔、`Qwen4-35B-A3B-Vision.strata`、OU 的 `mmproj-*-BF16.gguf` 三者的 vision 權重逐值比對 |
| `hf_ref.py` | HF 參考傾印（前處理、vision tower 每層、merger、`get_rope_index`）；格式見檔頭 |
| `hf_fast_slow_cmp.py` | HF 的兩個 image processor（torchvision 後端 vs PIL 後端）在同一份 RGB 上的差異 |
| `llcpp_mtmd_dump.cpp`、`hf_llcpp_cmp.py` | llama.cpp mtmd 旁證：傾印它的 image embedding，並把它與 HF 的差距逐項拆開（解碼器、EXIF、resize、GELU、數值） |

## 指令（Spark，`~/salmon-engine-va`）

```sh
python3 -m venv --system-site-packages venv && venv/bin/pip install transformers==5.27.1   # torch/torchvision 用系統（~/.local）的
python3 tests/vis/hf_fetch_visual.py Qwen/Qwen4-35B-A3B c93e56b88723044caa5fb44d752795e41f7a0cc8 hf/visual.safetensors
python3 tests/vis/cmp_vis_weights.py hf/visual.safetensors <Vision.strata> <mmproj.gguf> ~/salmon-engine-ref/llama.cpp/gguf-py
venv/bin/python tests/vis/hf_ref.py --hf hf --img tests/vis/img --out ref [--skip-tower] [--layers a,b] [--f64 a,b] [--device cuda]
venv/bin/python tests/vis/gen_pre_cases.py hf ref tests/vis
./build/pre_test tests/vis [ref]        # 給 ref 時另外比對解碼（＋EXIF 方向）後的 RGB 與 HF 的 rgb_u8
```
`hf/` 需要 HF 上的 `config.json`、`preprocessor_config.json`、`processor_config.json`、`processing_qwen4.py`、
`tokenization_qwen4.py`、`encoding_qwen4.py`、`tokenizer_config.json`、`tiktoken.model`（同一個 revision）。

## pre_test 的結果（2026-12-14）

- smart_resize：6251 組（邊界、五成雙、長寬比 200/201、token 上限）全部與 HF 相同。
- bicubic resize：240 組雜訊圖與 torch 2.10 CPU 的 uint8 antialias bicubic 逐位元相同。
- 26 張可用的測試圖（JPEG 14 張：baseline、progressive、4:2:0／4:4:4、灰階、CMYK、EXIF 方向 2–8、奇數大小、5000x4000；
  PNG 12 張）：解碼後的 RGB、resize 後的 RGB、pixel_values 全部與 HF 逐位元相同；要拒絕的 5 張回傳的錯誤與 HF 一致。
- JPEG 改用 libjpeg-turbo 之前用的是 stb_image：解碼差 1–4 LSB（2–9% 的像素），傳到 merger 輸出（HF tower fp32，rel_l2）
  0.008–0.108，24x16 放大的小圖 0.10–0.24，和 HF 自己用 bf16 跑的誤差（0.03–0.13）同級或更大，所以換掉。
- libjpeg-turbo 2.1.5／3.1.2、SIMD 開／關、系統的 `libjpeg.so.8` 都逐位元相同（表見 `src/third_party/README.md`）；
  ASan＋UBSan（我們的程式，以及用 sanitizer 建的 libjpeg-turbo 3.1.2）跑完整 pre_test（含 2400 次位元翻轉）沒有任何報錯。
- JPEG 解碼時間（Spark，5000x4000）：libjpeg-turbo 28.5–29.2 ms，stb_image 62.1–62.6 ms；1024x768：1.8 ms 對 3.7 ms。

## HF 的 fast 與 slow processor（`hf_fast_slow_cmp.py`）

`preprocessor_config.json` 寫的是 `"image_processor_type": "Qwen2VLImageProcessorFast"`；transformers 5.27 把 `…Fast`
當成舊名，載入 torchvision 後端的 `Qwen2VLImageProcessor`（`AutoProcessor` 預設也是它，`hf_ref.py` 的傾印就是它的輸出）。
所以以 torchvision 後端為準，salmon-engine 對齊的就是它。PIL 後端（`Qwen2VLImageProcessorPil`，`use_fast=False`／`backend="pil"`）
在同一份 RGB 上跟它不一樣，27 張圖沒有一張逐位元相同：
- resize：Pillow 的 bicubic（22-bit 權重）對 torch 的 uint8 antialias（int16 權重），0–1% 的 resize 後像素差 1–2 LSB；
- normalize：PIL 後端分兩步算（`_preprocess` 先 `rescale` 再 `normalize`，不是融合的一步），像素相同時 float 誤差最大
  5.9e-8（約 1 LSB 的 13 萬分之一）。
