#!/usr/bin/env bash
# SSD 快取的指紋含模型身分：Ultra 寫的快取檔，GGUF 模型不能讀；Ultra 的指紋與以前相同（既有的快取檔繼續命中）。
# 用法（Spark）：BUILD=build ULTRA=models/qwen4-ultra GGUF=models/ou-gguf GPU_RUN="$HOME/salmon-engine-gpu/gpu_run.sh lo <包名>" bash tests/gguf_cache_fp.sh
#   1. Ultra：SALMON_SSD_RT 在 prompt 中段寫 SSD 快取檔（同 tests/q4_vs_strata.sh 第 4 部分；讀回也要逐位元）
#   2. 檔名的指紋 == 以前的公式 FNV-1a("qwenark-cuda-1|<SALMON_GGUF>|<SALMON_GGUF_PARTS>|pf=tc")（官方字串不變）
#   3. Ultra 再開（SALMON_GEN，同一個 prompt、同一個快取目錄）：要讀到 SSD 檔（正對照：這個測試會命中）
#   4. GGUF 開（同上）：指紋不同，不讀任何 SSD 檔，生成照常完成
set -u
BUILD=${BUILD:-build}
ULTRA=${ULTRA:-models/qwen4-ultra}
GGUF=${GGUF:-models/ou-gguf}
GPU_RUN=${GPU_RUN:-}
T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL: $*"; exit 1; }
mem() { for _ in $(seq 0 10 600); do a=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo); [ "$a" -ge "$1" ] && return 0; sleep 10; done; fail "MemAvailable ${a} GB < $1 GB"; }
for f in tests/chat/q4/*.ids; do tr -d '\n' < "$f"; printf ,; done | sed 's/,$//' > "$T/p.ids"
C=$T/cache
mkdir -p "$C"

mem 72
$GPU_RUN env SALMON_MODEL="$ULTRA" SALMON_SSD_RT="$C" SALMON_NO_EVICT_PERSIST=1 "$BUILD/run" "@$T/p.ids" 1 > "$T/1.log" 2>&1 || { tail -5 "$T/1.log"; fail "Ultra 寫 SSD 快取"; }
grep -q '^SSD 快取讀回：PASS' "$T/1.log" || fail "Ultra 的 SSD 讀回不是 PASS"
n1=$(ls "$C"/*.qwc 2>/dev/null | wc -l)
[ "$n1" -gt 0 ] || fail "Ultra 沒有寫出快取檔"
fu=$(ls "$C"/*.qwc | sed 's|.*/[0-9a-f]*_\([0-9a-f]*\)_.*|\1|' | sort -u)
old=$(python3 -c '
import os
s = "qwenark-cuda-1|%s|%s|pf=tc" % (os.environ.get("SALMON_GGUF", ""), os.environ.get("SALMON_GGUF_PARTS", ""))
h = 1469598103934665603
for c in s.encode(): h = ((h ^ c) * 1099511628211) & (2**64 - 1)
print("%08x" % (((h ^ (h >> 32)) & 0xffffffff) | 1))')
echo "Ultra 寫了 $n1 個檔，指紋 $fu；以前的公式 $old"
[ "$fu" = "$old" ] || fail "Ultra 的指紋變了"

mem 72
$GPU_RUN env SALMON_MODEL="$ULTRA" SALMON_GEN=1 SALMON_TEMP=0 SALMON_NO_SPEC=1 SALMON_CACHE_DIR="$C" SALMON_CACHE_DBG=1 "$BUILD/run" "@$T/p.ids" 4 > "$T/3.log" 2>&1 || { tail -5 "$T/3.log"; fail "Ultra 重開"; }
grep -q '^\[cache\] 讀 SSD' "$T/3.log" || fail "正對照：Ultra 重開沒有讀到 SSD 檔"
echo "正對照：Ultra $(grep '^\[cache\] 讀 SSD' "$T/3.log")"

mem 85
$GPU_RUN env SALMON_MODEL="$GGUF" SALMON_GEN=1 SALMON_TEMP=0 SALMON_NO_SPEC=1 SALMON_CACHE_DIR="$C" SALMON_CACHE_DBG=1 "$BUILD/run" "@$T/p.ids" 4 > "$T/4.log" 2>&1 || { tail -5 "$T/4.log"; fail "GGUF 開"; }
fg=$(sed -n 's/^\[cache\] 找 SSD 檔：指紋 \([0-9a-f]*\)$/\1/p' "$T/4.log" | head -1)
[ -n "$fg" ] || fail "GGUF 沒有找 SSD 檔（restore 沒走到 dc_load）"
[ "$fg" != "$fu" ] || fail "GGUF 的指紋與 Ultra 相同"
grep -q '^\[cache\] 讀 SSD' "$T/4.log" && fail "GGUF 讀到了 Ultra 的 SSD 檔"
grep -q '^結束原因 [01]；' "$T/4.log" || { tail -5 "$T/4.log"; fail "GGUF 的生成沒有完成"; }
echo "GGUF：指紋 $fg，沒有讀 SSD 檔（miss）；$(grep '^結束原因' "$T/4.log")"
echo "PASS"
