#!/bin/bash
# DFlash2 黃金資料（Mac，qwental v1.8.0 的 build/wt-18/build/run）：
#   1. QW_TAPS：prompt 逐 token decode + greedy 生成 NGEN 個，每個位置寫 [pos, token, 5 × 2560 float]（主模型 tap 層 4 條流的平均）
#   2. QW_DF_TEST + QW_DF_DUMP：qwental 的 DFlash2（Metal）從 prompt 結尾起每個位置猜一塊，寫 path / prob / 前 16 名的值與 id，印平均猜中數
# 用法：tests/kdraft/gen_golden.sh <qwental repo> <輸出目錄> [NGEN]
set -euo pipefail
Q=$(cd "$1" && pwd)
mkdir -p "$2"
R=$(cd "$2" && pwd)
NGEN=${3:-256}
HERE=$(cd "$(dirname "$0")" && pwd)
P=$HERE/../ref/prompts
RUN=$Q/build/wt-18/build/run
if pgrep -fl qwental-serve >/dev/null; then echo "qwental-serve is running; stop" >&2; exit 1; fi
cd "$Q"
export QW_GGUF=models/sc117-gguf QW_GGUF_PARTS=all
for p in p1_zh p2_en p3_code; do
  lockf build/gpu.lock timeout 600 env QW_TAPS="$R/$p.taps" "$RUN" @"$P/$p.ids" "$NGEN" 2>&1 | tail -1
  lockf build/gpu.lock timeout 600 env QW_DF_TEST="$R/$p.taps" QW_DF_DUMP="$R/$p.dfdump" "$RUN" @"$P/$p.ids" 0 2>&1 | tail -1 | tee "$R/$p.dftest.txt"
done
shasum -a 256 "$R"/* > "$R/SHA256SUMS"
