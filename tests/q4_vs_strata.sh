#!/bin/bash
# salmon-engine Qwen4 與官方 Strata（strata-q4-lite，同一個 Qwen4-35B-A3B Ultra .strata）的正確性比對。在 Spark 上、repo 根目錄執行：
#   tests/q4_vs_strata.sh            （或 make q4-verify）
# 四個 prompt（短中文、英文、程式、長中文（64 個 token 內不會結束）；chat template、不思考）：
#   1. greedy 64 個 token 與 Strata 比；不同時印第一個不同處兩邊的 top-2 差
#   2. teacher-forced（prompt + Strata 的 64 個 token）：KL(strata‖salmon-engine)，在 Strata 每步的前 256 個 logits 上，印平均與最大
#      門檻只算到 Strata greedy 的第一個 EOS（含預測 EOS 的那一列；EOS 之後的分布很平，比了沒有意義，全 64 列照印不判定）：
#      範圍內 greedy 全同（或第一個不同處 Strata 的 top-2 差 < 0.05），且範圍內 KL 平均 < 0.01
#   3. batch == alone（build/run 的 SALMON_PAR）：nb=2 同 prompt、nb=4 同 prompt、nb=4 不同 prompt，每步 logits 要逐位元相同；
#      Q4_NB 另加的 nb 每個對話各用一個不同的 prompt（tests/par_prompts.sh），
#      nb > 8 時改判 KL(單獨‖並發) 平均 < 0.01 與第一個不同 token 處單獨的 top-2 差 < 0.05
#      （同樣只算到單獨跑在各 slot 的第一個 EOS，含預測 EOS 那步；全長照印不判定）
#      Q4_NB_MTP 的 nb 改走並發 MTP（SALMON_PARM；產生每個 token 的驗證列與單獨跑那步比），prompt 同 Q4_NB（各用一個不同的），判定同 nb > 8
#   4. SSD 快取讀回（build/run 的 SALMON_SSD_RT；prompt = tests/chat/q4 的 token id 接兩次，約 3.2K 個 token）：在 6 個位置寫 SSD、
#      放掉 slot 再從 SSD 讀回接著算，最後的 logits 都要與從頭算逐位元相同
# Strata 的結果快取在 Q4_REF（每個 prompt 一個目錄，鍵 = prompt 的 token id 與 Strata 執行檔、模型檔），只算一次。
# 環境變數：
#   BUILD=build                       salmon-engine 的建置目錄（run、chatcheck、tokcheck）
#   MODEL=models/qwen4-ultra          模型目錄（Qwen4-35B-A3B-Ultra.strata、-PLE-Q8_0.gguf、tokenizer/）
#   STRATA_BIN=…/strata-q4-lite       官方 Strata 執行檔
#   Q4_REF=~/salmon-engine-q4ref            Strata 結果快取目錄
#   Q4_LOCK=$HOME/salmon-engine-gpu.lock   整支腳本的 GPU 部分只拿一次這個 flock（排隊時不會每步重排）；
#                                     Q4_LOCK=held：呼叫端已經持有 gpu.lock（例如 flock …/gpu.lock make q4-verify Q4_LOCK=held）
#   Q4_NB="16 32"                     另加的 batch 大小（預設不加；最大 64）
#   Q4_NB_MTP="16 32 64"              另加的並發 MTP batch 大小（預設不加；最大 64）
#   Q4_BATCH=0                        不跑 batch == alone
#   Q4_PY=python3                     有 numpy 的 python（Spark 上 numpy 在 user site，不能加 -I）
set -u
BUILD=${BUILD:-build}
MODEL=${MODEL:-models/qwen4-ultra}
STRATA_BIN=${STRATA_BIN:-$HOME/.local/share/strata/components/shapes/q4_lite/engine/0.1.77-linux-aarch64-cuda-cuda13/strata-q4-lite}
Q4_REF=${Q4_REF:-$HOME/salmon-engine-q4ref}
Q4_LOCK=${Q4_LOCK:-$HOME/salmon-engine-gpu.lock}
Q4_NB=${Q4_NB:-}
Q4_NB_MTP=${Q4_NB_MTP:-}
Q4_BATCH=${Q4_BATCH:-1}
Q4_PY=${Q4_PY:-python3}
here=$(cd "$(dirname "$0")" && pwd)
W=$(ls "$MODEL"/*-Ultra.strata 2>/dev/null | head -1)
PLE=$(ls "$MODEL"/*-PLE-Q8_0.gguf 2>/dev/null | head -1)
[ -n "$W" ] && [ -n "$PLE" ] || { echo "MODEL=$MODEL 裡找不到 *-Ultra.strata / *-PLE-Q8_0.gguf"; exit 2; }
for b in run chatcheck tokcheck; do [ -x "$BUILD/$b" ] || { echo "沒有 $BUILD/$b（先 make）"; exit 2; }; done
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# 中途被砍（Ctrl-C、kill、ssh 斷線）：子程序（等鎖的 flock、build/run、Strata）一起結束，不留下拿到鎖後才跑的孤兒
trap 'trap - INT TERM HUP; pkill -TERM -P $$; exit 130' INT TERM HUP
t0=$(date +%s)

# 長的子程序都放背景再 wait：bash 在前景子程序結束前不會處理訊號，wait 則會立刻被訊號打斷
bg() { "$@" & wait $!; }

# GPU 工作（呼叫前已持有鎖）：確認沒有別的 Strata 在跑、MemAvailable 夠（GB10 OOM 會卡死整台），再執行
gpu() {
    while pgrep -f strata-q4 >/dev/null; do echo "  （等別的 strata-q4 結束）"; bg sleep 10; done
    local w avail
    for w in $(seq 0 5 120); do # 上一個載模型的程序剛結束時記憶體要幾秒才放回來：最多等 120 秒
        avail=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
        [ "$avail" -ge 70 ] && break
        [ "$w" -lt 120 ] || { echo "MemAvailable ${avail} GB < 70 GB（等了 120 秒），不載模型"; return 3; }
        bg sleep 5
    done
    bg "$@"
}

# ---- prompt → token id（chat template、reasoning_effort none）
names="zh en code zh_long"
printf '%s' '{"messages":[{"role":"user","content":"1+1 等於多少？"}],"reasoning_effort":"none"}' > "$tmp/zh.json"
printf '%s' '{"messages":[{"role":"user","content":"Explain in two sentences why the sky is blue."}],"reasoning_effort":"none"}' > "$tmp/en.json"
printf '%s' '{"messages":[{"role":"user","content":"Write a Python function that returns the n-th Fibonacci number iteratively."}],"reasoning_effort":"none"}' > "$tmp/code.json"
printf '%s' '{"messages":[{"role":"user","content":"請用繁體中文詳細解釋 TCP 三次握手的過程與原因。"}],"reasoning_effort":"none"}' > "$tmp/zh_long.json"
for n in $names; do
    "$BUILD/chatcheck" "$tmp/$n.json" -m > "$tmp/$n.txt" || { echo "chatcheck 失敗：$n"; exit 2; }
    SALMON_TOK_GGUF="$MODEL" "$BUILD/tokcheck" "$tmp/$n.txt" > "$tmp/$n.ids" 2>/dev/null || { echo "tokcheck 失敗：$n"; exit 2; }
done
if [ "$Q4_BATCH" != 0 ] && [ -n "$Q4_NB$Q4_NB_MTP" ]; then
    BUILD="$BUILD" MODEL="$MODEL" "$here/par_prompts.sh" "$tmp/pp" 64 > /dev/null || { echo "par_prompts.sh 失敗"; exit 2; }
fi

# ---- 以下都要 GPU：只拿一次鎖（fd 9 開到腳本結束；不需要 GPU 的只剩幾秒的 numpy 比對）
if [ "$Q4_LOCK" != held ]; then
    exec 9>"$Q4_LOCK"
    tl=$(date +%s)
    bg flock 9 || { echo "拿不到 $Q4_LOCK"; exit 2; }
    echo "== 拿到 GPU 鎖 $Q4_LOCK（等了 $(( $(date +%s) - tl )) 秒）"
fi

# ---- Strata 參考（快取）：每個 prompt 一個目錄，鍵 = prompt 的 id + Strata 執行檔 + 模型檔的路徑與大小；新 prompt 才跑 Strata
meta=$(for f in "$STRATA_BIN" "$W" "$PLE"; do echo "$(stat -Lc %s "$f") $f"; done | sed "s|$MODEL/||") # 模型檔只取檔名（MODEL 寫法不同也同一個鍵）
for n in $names; do
    R=$Q4_REF/$n-$( { cat "$tmp/$n.ids"; echo "$meta"; } | sha256sum | cut -c1-16)
    if [ ! -f "$R/done" ]; then
        echo "== Strata 參考 $n（$R，第一次要算）"
        [ -x "$STRATA_BIN" ] || { echo "沒有 $STRATA_BIN"; exit 2; }
        mkdir -p "$R/out" # Strata 不會自己建 --out 目錄（寫不了也不報錯）
        cp "$tmp/$n.ids" "$R/$n.ids"
        gpu timeout 900 "$STRATA_BIN" --model "$W" --ple-gguf "$PLE" --ids "$(cat "$tmp/$n.ids")" --gen 64 > "$R/$n.strata.log" 2>&1 \
            || { echo "Strata --ids 失敗：$n"; tail -5 "$R/$n.strata.log"; exit 2; }
        "$Q4_PY" "$here/q4_cmp.py" jobs "$R" "$n" || exit 2
        gpu timeout 900 "$STRATA_BIN" --model "$W" --ple-gguf "$PLE" --jobs "$R/jobs.jsonl" --out "$R/out" > "$R/jobs.log" 2>&1 \
            || { echo "Strata --jobs 失敗：$n"; tail -5 "$R/jobs.log"; exit 2; }
        [ -s "$R/out/$n.tf.bin" ] || { echo "Strata 沒寫出 $R/out/$n.tf.bin"; exit 2; }
        touch "$R/done"
    fi
    cp "$R/$n.ids" "$R/$n.strata.log" "$R/$n.full.ids" "$tmp/"
    ln -s "$R/out/$n.tf.bin" "$tmp/$n.tf.bin"
done

# ---- greedy 64、teacher-forced logits
fail=0
export SALMON_MODEL="$MODEL"
echo "== Strata 對照（greedy 64 個 token、teacher-forced KL）"
for n in $names; do
    gpu "$BUILD/run" "@$tmp/$n.ids" 64 > "$tmp/$n.run.log" 2>&1 || { echo "FAIL $n: build/run 失敗"; tail -5 "$tmp/$n.run.log"; fail=1; continue; }
    gpu env SALMON_PPL=1 SALMON_PPL_DUMP="$tmp/$n.ppl.lg" "$BUILD/run" "@$tmp/$n.full.ids" 1 > "$tmp/$n.ppl.log" 2>&1 \
        || { echo "FAIL $n: build/run SALMON_PPL 失敗"; tail -5 "$tmp/$n.ppl.log"; fail=1; continue; }
    "$Q4_PY" "$here/q4_cmp.py" cmp "$tmp" "$n" || fail=1
    rm -f "$tmp/$n.ppl.lg"
done

# ---- batch == alone
par() { # par 名稱 nb prompt… ：SALMON_PAR 一起跑 nb 個對話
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
    if [ -z "$kl" ]; then
        local ok; ok=$(grep -c '每步 logits 都與單獨跑逐位元相同 ✓' "$log")
        if [ "$ok" -eq "$nb" ]; then echo "PASS batch $label: $nb 個對話每步 logits 與單獨逐位元相同（$speed）"
        else echo "FAIL batch $label: 只有 $ok / $nb 個對話逐位元相同"; grep '✗' "$log"; fail=1; fi
    else
        awk -v label="$label" -v nb="$nb" -v speed="$speed" '
            /^KL 對話/ { n++; m = $7 + 0; x = $9 + 0; d = $11 + 0; g = $13 + 0; E = $15 + 0; cm = $19 + 0; cx = $21 + 0
                         s += m; if (x > mx) mx = x; cs += cm; if (cx > cmx) cmx = cx
                         # 判定只到單獨跑的第一個 EOS（含預測 EOS 那步）
                         if (cm >= 0.01 || (d >= 0 && d < E && g >= 0.05)) { bad++; print "  對話 " $3 "：到 EOS 的 " E " 步 KL mean " cm " max " cx "；第一個不同 " d " top-2 差 " g } }
            END { st = (n == nb && !bad) ? "PASS" : "FAIL"
                  printf "%s batch %s: %d / %d 個對話合格；到 EOS 為止 KL mean %.5f max %.5f｜全長 KL mean %.5f max %.5f（%s）\n", st, label, n - bad, nb,
                         n ? cs / n : 0, cmx, n ? s / n : 0, mx, speed
                  exit st != "PASS" }' "$log" || fail=1
    fi
}
if [ "$Q4_BATCH" != 0 ]; then
    echo "== batch == alone"
    par nb2_same 2 zh
    par nb4_same 4 en
    par nb4_mixed 4 zh en code zh_long
    for nb in $Q4_NB; do par "nb${nb}_mixed" "$nb" $(seq -f 'pp/p%02g' 0 $((nb - 1))); done
    for nb in $Q4_NB_MTP; do par "nb${nb}_mtp" "$nb" $(seq -f 'pp/p%02g' 0 $((nb - 1))); done
fi

# ---- SSD 快取讀回 == 從頭算
echo "== SSD 快取讀回"
for k in 1 2; do for f in "$here"/chat/q4/*.ids; do tr -d '\n' < "$f"; printf ,; done; done > "$tmp/ssd.ids"
mkdir -p "$tmp/ssd"
if gpu env SALMON_SSD_RT="$tmp/ssd" "$BUILD/run" "@$tmp/ssd.ids" 1 > "$tmp/ssd.log" 2>&1; then
    echo "PASS SSD 快取讀回：$(grep -c '^SSD 第' "$tmp/ssd.log") 輪的最後 logits 都與從頭算逐位元相同"
else
    echo "FAIL SSD 快取讀回"; grep -a '^SSD\|失敗\|太短' "$tmp/ssd.log" || tail -5 "$tmp/ssd.log"; fail=1
fi

echo "== $( [ $fail -eq 0 ] && echo PASS || echo FAIL )（$(( $(date +%s) - t0 )) 秒）"
exit $fail
