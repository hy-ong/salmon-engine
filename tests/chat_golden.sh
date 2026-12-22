#!/bin/sh
# qwenark: chat 排版的回歸測試。tests/chat/golden/ 是 Qwen4 協定版的 build/chatcheck 對 tests/chat/*.json 排出來的 prompt（.txt）
# 與 stderr 的 thinking / effort 行（.meta）；*.unasked.* 是 CHAT_THINK_UNASKED=1 的版本。
# （協定本身對官方 encoding_qwen4.py 的比對在 tests/chat/q4，由 build/chattest 檢查）
# anthropic_*.json 用 Anthropic 格式（-a），其他用 OpenAI 格式。
# 用法：sh tests/chat_golden.sh build/chatcheck
set -u
CC_BIN=${1:-build/chatcheck}
dir=$(dirname "$0")/chat
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
fail=0 n=0
for f in "$dir"/*.json; do
    name=$(basename "$f" .json)
    case $name in anthropic_*) fl=-a ;; *) fl= ;; esac
    for v in "" .unasked; do
        if [ -n "$v" ]; then CHAT_THINK_UNASKED=1 "$CC_BIN" "$f" $fl > "$tmp/out" 2> "$tmp/meta"
        else "$CC_BIN" "$f" $fl > "$tmp/out" 2> "$tmp/meta"; fi
        n=$((n + 1))
        if cmp -s "$tmp/out" "$dir/golden/$name$v.txt" && cmp -s "$tmp/meta" "$dir/golden/$name$v.meta"; then
            echo "ok   $name$v"
        else
            echo "FAIL $name$v"
            diff "$dir/golden/$name$v.txt" "$tmp/out" | head -20
            diff "$dir/golden/$name$v.meta" "$tmp/meta"
            fail=$((fail + 1))
        fi
    done
done
echo "chat golden: $((n - fail))/$n 相同"
[ "$fail" -eq 0 ]
