#!/bin/bash
# DFlash2 drafter：在 Spark 上直接下載公開權重並打包成 v1.8.0 / Strata 的 DF2P selq4 格式（kdraft 載入時再重排成 CUDA tile）。
#   incoai/Qwen3.8-Flash-Next-DFlash2（apache-2.0，rev a22a1744）的 model.safetensors + config.json
#   → Strata（MIT，github.com/Niko1221/Strata）tools/dflash2_pack.py --q4_0-selector → qwen3.8-flash-next-dflash2.q4_0-selq4.pack
#   draft_vocab.bin（106299 個 token id）來自 Strata 的 terminal/data/draft_vocab.bin
# 用法：tools/kdraft/dflash2_fetch.sh <輸出目錄（例如 ~/salmon-engine/models/dflash2-incoai）> <python（有 numpy）> <工作目錄（Strata 稀疏 clone）>
set -euo pipefail
OUT=$1 PY=$2 WORK=$3
REV=a22a1744e85c17364dcc54a6a420af7135d4c7f6
HERE=$(cd "$(dirname "$0")" && pwd)
HFGET=${HFGET:-$HOME/salmon-engine/tools-dl/hfget.py}
mkdir -p "$OUT" "$WORK"
cd "$OUT"
[ -f config.json ] || curl -sfL -o config.json "https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/resolve/$REV/config.json"
[ -f model.safetensors ] || "$PY" -I "$HFGET" incoai/Qwen3.8-Flash-Next-DFlash2 model.safetensors model.safetensors   # sha256 = LFS oid
if [ ! -d "$WORK/strata" ]; then
  git clone -q --depth 1 --filter=blob:none --sparse https://github.com/Niko1221/Strata.git "$WORK/strata"
  git -C "$WORK/strata" sparse-checkout set --no-cone /terminal/tools/dflash2_pack.py /terminal/data/draft_vocab.bin /LICENSE
fi
cp "$WORK/strata/terminal/data/draft_vocab.bin" draft_vocab.bin
"$PY" -I "$WORK/strata/terminal/tools/dflash2_pack.py" model.safetensors config.json qwen3.8-flash-next-dflash2.q4_0-selq4.pack --q4_0-selector
echo "Strata $(git -C "$WORK/strata" rev-parse --short HEAD)" > SOURCE
sha256sum model.safetensors config.json draft_vocab.bin qwen3.8-flash-next-dflash2.q4_0-selq4.pack | tee SHA256SUMS
