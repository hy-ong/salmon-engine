#!/bin/bash
# GGUF（OpenUncensored Qwen4 Q8_0）模型的並發 decode、驗證 forward 與 SSD 快取的一致性。在 Spark 上、repo 根目錄執行：
#   MODEL=models/ou-gguf tests/gguf_verify.sh
# 判準（同 tests/q4_vs_strata.sh 的第 3、4 部分，prompt 同那支：短中文、英文、程式、長中文；chat template、不思考）：
#   1. batch == alone（build/run 的 SALMON_PAR）：nb 2 同 prompt、nb 4 同 prompt、nb 4 不同 prompt、nb 8 不同 prompt（tests/par_prompts.sh），
#      每步 logits 都要與單獨跑逐位元相同；GV_NB（預設 "16 32 64"）的 nb 每個對話各用一個不同的 prompt：先看是否逐位元相同，
#      不是的話判 KL(單獨‖並發) 平均 < 0.01 與第一個不同 token 處單獨的 top-2 差 < 0.05（只算到單獨跑在各 slot 的第一個 EOS，
#      含預測 EOS 那步；全長照印不判定）
#   2. 驗證 forward 與 MTP：單路 SALMON_GEN（greedy，MTP 推測解碼預設開）與 SALMON_NO_SPEC=1 的輸出文字要相同（4 個 prompt × 64 個 token）；
#      並發 MTP（SALMON_PARM，驗證走 *_vms 的多序列驗證）：nb 2 / 4 / 8（各對話不同 prompt；另加 nb 4 混合長短 prompt：zh en code zh_long，
#      各對話每輪接受的猜測數不同，同一次驗證裡各序列的列數混在一起）每步 logits 與單獨逐位元相同：KL 0、沒有不同的步，
#      而且 build/run 印 LG 行時（每列 logits 的雜湊與單獨跑那步比），64 列都比過、沒有不同的列；
#      GV_NB 的 nb 判準同 1 的 nb > 8，另外照實印出有幾個對話 64 列 logits 都逐位元相同（不判定）
#   3. SSD 快取讀回（build/run 的 SALMON_SSD_RT；prompt = tests/chat/q4 的 token id 接兩次，約 3.2K 個 token）：6 輪的最後 logits 都與從頭算逐位元相同
# 環境變數：
#   BUILD=build  MODEL=models/ou-gguf  TOK=$MODEL（tokenizer：GGUF 主檔的 metadata）
#   GV_LOCK=$HOME/qwenark/build/gpu.lock（整支腳本只拿一次；held = 呼叫端已持有）
#   GV_RUN="…/gpu_run.sh lo <包名>"（設了就每個 GPU 工作各自經過它排隊，不拿整支的鎖；共用機器上持鎖時間有上限時用）
#   GV_NB="16 32 64"  GV_PARTS="1 2 3"
#   GV_MEM=85（載模型前 MemAvailable 的下限，GB；GGUF 權重 37.6 GB + PLE 表 21.8 GB）  GV_PY=python3
set -u
BUILD=${BUILD:-build}
MODEL=${MODEL:-models/ou-gguf}
TOK=${TOK:-$MODEL}
GV_LOCK=${GV_LOCK:-$HOME/qwenark/build/gpu.lock}
GV_RUN=${GV_RUN:-}
GV_NB=${GV_NB-16 32 64}
GV_PARTS=${GV_PARTS:-1 2 3}
GV_MEM=${GV_MEM:-85}
here=$(cd "$(dirname "$0")" && pwd)
ls "$MODEL"/*.gguf > /dev/null 2>&1 || { echo "MODEL=$MODEL 裡沒有 *.gguf"; exit 2; }
ls "$MODEL"/*-Ultra.strata > /dev/null 2>&1 && { echo "MODEL=$MODEL 是 Ultra 目錄（這支測 GGUF；Ultra 用 tests/q4_vs_strata.sh）"; exit 2; }
for b in run chatcheck tokcheck; do [ -x "$BUILD/$b" ] || { echo "沒有 $BUILD/$b（先 make）"; exit 2; }; done
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'trap - INT TERM HUP; pkill -TERM -P $$; exit 130' INT TERM HUP
t0=$(date +%s)
bg() { "$@" & wait $!; }
# GPU 工作（呼叫前已持有鎖）：MemAvailable 夠才載模型（GB10 OOM 會卡死整台）
gpu() {
    local w avail
    for w in $(seq 0 5 120); do
        avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
        [ "$avail" -ge "$GV_MEM" ] && break
        [ "$w" -lt 120 ] || { echo "MemAvailable ${avail} GB < ${GV_MEM} GB（等了 120 秒），不載模型"; return 3; }
        bg sleep 5
    done
    bg $GV_RUN "$@"
}
on() { case " $GV_PARTS " in *" $1 "*) return 0 ;; esac; return 1; }

names="zh en code zh_long"
printf '%s' '{"messages":[{"role":"user","content":"1+1 等於多少？"}],"reasoning_effort":"none"}' > "$tmp/zh.json"
printf '%s' '{"messages":[{"role":"user","content":"Explain in two sentences why the sky is blue."}],"reasoning_effort":"none"}' > "$tmp/en.json"
printf '%s' '{"messages":[{"role":"user","content":"Write a Python function that returns the n-th Fibonacci number iteratively."}],"reasoning_effort":"none"}' > "$tmp/code.json"
printf '%s' '{"messages":[{"role":"user","content":"請用繁體中文詳細解釋 TCP 三次握手的過程與原因。"}],"reasoning_effort":"none"}' > "$tmp/zh_long.json"
for n in $names; do
    "$BUILD/chatcheck" "$tmp/$n.json" -m > "$tmp/$n.txt" 2>/dev/null || { echo "chatcheck 失敗：$n"; exit 2; }
    SALMON_TOK_GGUF="$TOK" "$BUILD/tokcheck" "$tmp/$n.txt" > "$tmp/$n.ids" 2>/dev/null || { echo "tokcheck 失敗：$n"; exit 2; }
done
BUILD="$BUILD" MODEL="$TOK" "$here/par_prompts.sh" "$tmp/pp" 64 > /dev/null || { echo "par_prompts.sh 失敗"; exit 2; }

if [ -z "$GV_RUN" ] && [ "$GV_LOCK" != held ]; then
    exec 9>"$GV_LOCK"
    tl=$(date +%s)
    bg flock 9 || { echo "拿不到 $GV_LOCK"; exit 2; }
    echo "== 拿到 GPU 鎖 $GV_LOCK（等了 $(( $(date +%s) - tl )) 秒）"
fi
fail=0
export SALMON_MODEL="$MODEL"

# ---- 1. batch == alone
par() { # par 名稱 nb prompt…
    local label=$1 nb=$2; shift 2
    local files=() i=0
    while [ $i -lt "$nb" ]; do for p in "$@"; do [ $i -lt "$nb" ] && files+=("$tmp/$p.ids") && i=$((i + 1)); done; done
    local lst; lst=$(IFS=,; echo "${files[*]}")
    local log=$tmp/par_$label.log kl= mtp=
    [ "$nb" -gt 8 ] && kl=1
    case $label in *_mtp) mtp=1 kl=1 ;; esac
    if ! gpu env SALMON_SLOTS=$((nb > 8 ? nb : 8)) SALMON_PAR="$lst" ${kl:+SALMON_PAR_KL=1} ${mtp:+SALMON_PARM=1} "$BUILD/run" "@$tmp/$1.ids" 64 > "$log" 2>&1; then
        echo "FAIL batch $label: build/run 失敗"; tail -5 "$log"; fail=1; return
    fi
    local speed; speed=$(grep -o '總共 [0-9.]* tok/s\|[0-9.]* tok/s（含 CPU）' "$log" | head -1)
    local ok; ok=$(grep -c '每步 logits 都與單獨跑逐位元相同 ✓' "$log")
    if [ -z "$kl" ]; then
        if [ "$ok" -eq "$nb" ]; then echo "PASS batch $label: $nb 個對話每步 logits 與單獨逐位元相同（$speed）"
        else echo "FAIL batch $label: 只有 $ok / $nb 個對話逐位元相同"; grep '✗' "$log"; fail=1; fi
        return
    fi
    [ -z "$mtp" ] && { [ "$ok" -eq "$nb" ] && echo "     batch $label: $nb 個對話每步 logits 與單獨逐位元相同" || echo "     batch $label: $ok / $nb 個對話逐位元相同（其餘判 KL）"; }
    local strict=0; [ "$nb" -le 8 ] && strict=1 # 並發 MTP 的 nb ≤ 8：要逐位元（KL 0、沒有不同的步；有 LG 行時每列 logits 雜湊相同）
    awk -v label="$label" -v nb="$nb" -v speed="$speed" -v strict=$strict -v mtp="$mtp" -v N=64 '
        # LG 對話 i rows R bad B（build/run 的 SALMON_PARM + SALMON_PAR_KL：比過雜湊的列數、第一個 logits 不同的步）
        /^LG 對話/ { lg++; if ($5 + 0 == N && $7 + 0 < 0) lgok++; else if (strict) { bad++; print "  對話 " $3 "：logits 比了 " $5 " / " N " 列，第一個不同的步 " $7 } }
        /^KL 對話/ { n++; m = $7 + 0; x = $9 + 0; d = $11 + 0; g = $13 + 0; E = $15 + 0; cm = $19 + 0; cx = $21 + 0
                     s += m; if (x > mx) mx = x; cs += cm; if (cx > cmx) cmx = cx
                     if ((strict && (x > 0 || d >= 0)) || cm >= 0.01 || (d >= 0 && d < E && g >= 0.05)) { bad++; print "  對話 " $3 "：到 EOS 的 " E " 步 KL mean " cm " max " cx "；第一個不同 " d " top-2 差 " g } }
        END { st = (n == nb && !bad) ? "PASS" : "FAIL"
              lgs = !mtp ? "" : lg ? sprintf("；logits 逐位元 %d / %d 個對話（每個 %d 列）", lgok, nb, N) : "；（build/run 沒有 LG 行：沒有比 logits 雜湊）"
              printf "%s batch %s: %d / %d 個對話合格；到 EOS 為止 KL mean %.5f max %.5f｜全長 KL mean %.5f max %.5f%s（%s）\n", st, label, n - bad, nb,
                     n ? cs / n : 0, cmx, n ? s / n : 0, mx, lgs, speed
              exit st != "PASS" }' "$log" || fail=1
}
if on 1; then
    echo "== 1. batch == alone"
    par nb2_same 2 zh
    par nb4_same 4 en
    par nb4_mixed 4 zh en code zh_long
    par nb8_mixed 8 $(seq -f 'pp/p%02g' 0 7)
    for nb in $GV_NB; do par "nb${nb}_mixed" "$nb" $(seq -f 'pp/p%02g' 0 $((nb - 1))); done
fi

# ---- 2. 驗證 forward 與 MTP
if on 2; then
    echo "== 2. 驗證 forward 與 MTP"
    for n in $names; do
        gpu env SALMON_GEN=1 SALMON_TEMP=0 "$BUILD/run" "@$tmp/$n.ids" 64 > "$tmp/$n.spec.log" 2>&1
        gpu env SALMON_GEN=1 SALMON_TEMP=0 SALMON_NO_SPEC=1 "$BUILD/run" "@$tmp/$n.ids" 64 > "$tmp/$n.nospec.log" 2>&1
        for k in spec nospec; do sed -n '/^----$/,/^----$/p' "$tmp/$n.$k.log" > "$tmp/$n.$k.txt"; done
        sp=$(grep -o '生成 [0-9]* 個 token [0-9]* ms（[0-9.]* tok/s）' "$tmp/$n.spec.log"); ns=$(grep -o '生成 [0-9]* 個 token [0-9]* ms（[0-9.]* tok/s）' "$tmp/$n.nospec.log")
        if [ -s "$tmp/$n.spec.txt" ] && cmp -s "$tmp/$n.spec.txt" "$tmp/$n.nospec.txt"; then echo "PASS mtp $n: 開 MTP 與不開的輸出相同（MTP $sp｜不開 $ns）"
        else echo "FAIL mtp $n: 開 MTP 與不開的輸出不同或沒有輸出"; tail -3 "$tmp/$n.spec.log"; fail=1; fi
    done
    par nb4_mixed_mtp 4 zh en code zh_long
    for nb in 2 4 8 $GV_NB; do par "nb${nb}_mtp" "$nb" $(seq -f 'pp/p%02g' 0 $((nb - 1))); done
fi

# ---- 3. SSD 快取讀回 == 從頭算
if on 3; then
    echo "== 3. SSD 快取讀回"
    for k in 1 2; do for f in "$here"/chat/q4/*.ids; do tr -d '\n' < "$f"; printf ,; done; done > "$tmp/ssd.ids"
    mkdir -p "$tmp/ssd"
    if gpu env SALMON_SSD_RT="$tmp/ssd" "$BUILD/run" "@$tmp/ssd.ids" 1 > "$tmp/ssd.log" 2>&1; then
        echo "PASS SSD 快取讀回：$(grep -c '^SSD 第' "$tmp/ssd.log") 輪的最後 logits 都與從頭算逐位元相同"
    else
        echo "FAIL SSD 快取讀回"; grep -a '^SSD\|失敗\|太短' "$tmp/ssd.log" || tail -5 "$tmp/ssd.log"; fail=1
    fi
fi

echo "== $( [ $fail -eq 0 ] && echo PASS || echo FAIL )（$(( $(date +%s) - t0 )) 秒）"
exit $fail
