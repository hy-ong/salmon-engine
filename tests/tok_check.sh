#!/bin/sh
# GGUF tokenizer 測試。tests/tok/ref/*.ids 是官方 Qwen4 tiktoken tokenizer 對 tests/tok/corpus/ 每個檔案編出的 token id
# （tests/tok/gen_ref.py 產生）；這裡用 salmon-engine 的 tokcheck 讀 Qwen4 GGUF（或 tokenizer.json）的 tokenizer 重編一次，id 要完全相同、解碼要還原原文、多個執行緒同時編碼的結果要相同。
# 用法：sh tests/tok_check.sh build/tokcheck models/qwen4-iq3s
set -u
BIN=${1:-build/tokcheck}
GGUF=${2:-models/qwen4-iq3s}
dir=$(dirname "$0")/tok
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fail=0 n=0
for f in "$dir"/corpus/*; do
    name=$(basename "$f")
    n=$((n + 1))
    SALMON_TOK_GGUF="$GGUF" "$BIN" "$f" > "$tmp/ids" 2> "$tmp/err"
    if cmp -s "$tmp/ids" "$dir/ref/$name.ids" && grep -q '解碼還原：相同；.*同時編碼：相同' "$tmp/err"; then
        echo "ok   ${name}：$(sed 's/.*→ //' "$tmp/err")"
    else
        echo "FAIL $name"
        cat "$tmp/err"
        fail=$((fail + 1))
    fi
done
echo "tokenizer: $((n - fail))/$n 與官方 Qwen4 tokenizer 相同"
[ "$fail" -eq 0 ]
