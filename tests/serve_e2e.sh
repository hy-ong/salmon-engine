#!/bin/bash
# qwenark-serve 的端到端檢查（從 qwental 的 tests/serve_e2e.sh 移植；DGX Spark、Linux aarch64）。需要 curl、python3（只用標準函式庫）。
#
# 兩種用法：
#   1. 用已經在跑的 server（不載入模型）：
#        SALMON_URL=http://127.0.0.1:8081 tests/serve_e2e.sh      或   tests/serve_e2e.sh --url http://127.0.0.1:8081
#        tests/serve_e2e.sh 8081                               （舊用法：127.0.0.1 上的 port）
#   2. 沒給 URL：自己開一個 build/qwenark-serve --model models/qwen4-ultra（隨機的空 port、暫存的 cache 目錄），
#      用 flock $HOME/qwenark/build/gpu.lock 包住（同一時間只載入一個模型），等 /health，結束時（trap）停掉。
#
# 環境變數：
#   SALMON_URL            已經在跑的 server（設了就不自己開）
#   SALMON_MODEL_DIR      自己開時的模型目錄（--model；官方 Ultra 或 GGUF 目錄都可以；預設 models/qwen4-ultra；worktree 沒有 models/ 時用主 checkout 的）。
#                     舊名 SALMON_GGUF_DIR 照舊可用
#   SALMON_SERVE          server 執行檔（預設 build/qwenark-serve）
#   SALMON_SERVE_ARGS     自己開時另外加的參數（例如 "--int8"）
#   SALMON_GPU_LOCK       GPU 鎖檔（預設 $HOME/qwenark/build/gpu.lock）
#   SALMON_LOAD_TIMEOUT   等 server 起來的秒數（含等鎖；預設 900）
#   SALMON_E2E_LONG=0     跳過約 60K token 的長 prompt 項目（5 keepalive、6 取消）
#   SALMON_E2E_CONC=N     第 9 項同時送幾個（預設 20，> --parallel 的 16）
#   SALMON_E2E_VISION=0   跳過第 11 項（圖片；細項在 tests/serve_vis/e2e.py）
# 每一項印 ok / FAIL / skip；最後印 FAIL 數，有 FAIL 時 exit 1。
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
URL=${SALMON_URL:-}
while [ $# -gt 0 ]; do
    case $1 in
        --url) URL=$2; shift 2 ;;
        --url=*) URL=${1#--url=}; shift ;;
        [0-9]*) URL=http://127.0.0.1:$1; shift ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
done

T=$(mktemp -d)
SRV_PID=
cleanup() {
    # 先停 server 那一組（flock 收到 SIGTERM 不會轉給 server，所以要整組送），再停其他背景的 curl
    if [ -n "$SRV_PID" ] && kill -0 -- "-$SRV_PID" 2>/dev/null; then
        echo "stopping server (pgid $SRV_PID)"
        kill -TERM -- "-$SRV_PID" 2>/dev/null
        for _ in $(seq 60); do kill -0 -- "-$SRV_PID" 2>/dev/null || break; sleep 1; done
        kill -KILL -- "-$SRV_PID" 2>/dev/null
    fi
    jobs -p | xargs -r kill 2>/dev/null
    rm -rf "$T"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

if [ -z "$URL" ]; then
    SERVE=${SALMON_SERVE:-$ROOT/build/qwenark-serve}
    [ -x "$SERVE" ] || { echo "no $SERVE (run make first), or set SALMON_URL to a running server"; exit 1; }
    GGUF=${SALMON_MODEL_DIR:-${SALMON_GGUF_DIR:-models/qwen4-ultra}}
    case $GGUF in /*) ;; *)
        if [ -d "$ROOT/$GGUF" ]; then GGUF=$ROOT/$GGUF
        else # worktree 裡沒有 models/：用主 checkout 的
            common=$(git -C "$ROOT" rev-parse --git-common-dir 2>/dev/null)
            case $common in /*) ;; *) common=$ROOT/$common ;; esac
            GGUF=$(cd "$(dirname "$common")" 2>/dev/null && pwd)/$GGUF
        fi ;;
    esac
    [ -d "$GGUF" ] || { echo "model dir $GGUF not found (set SALMON_MODEL_DIR)"; exit 1; }
    LOCK=${SALMON_GPU_LOCK:-$HOME/qwenark/build/gpu.lock}
    command -v flock >/dev/null || { echo "flock not found (util-linux)"; exit 1; }
    PORT=$(python3 -c 'import socket;s=socket.socket();s.bind(("127.0.0.1",0));print(s.getsockname()[1])')
    URL=http://127.0.0.1:$PORT
    mkdir -p "$T/cache"
    echo "starting: flock $LOCK $SERVE --model $GGUF --port $PORT --cache-dir $T/cache --stats-file '' ${SALMON_SERVE_ARGS:-}"
    echo "server log: $ROOT/build/serve_e2e.log"
    mkdir -p "$ROOT/build"
    # setsid：server 自成一個 process group（flock 與它 fork 出來的 server 一起），結束時整組停掉
    # shellcheck disable=SC2086
    setsid flock "$LOCK" "$SERVE" --model "$GGUF" --port "$PORT" --cache-dir "$T/cache" --stats-file "" ${SALMON_SERVE_ARGS:-} \
        >"$ROOT/build/serve_e2e.log" 2>&1 &
    SRV_PID=$!
    t0=$(date +%s)
    until curl -sf "$URL/health" >/dev/null 2>&1; do
        kill -0 -- "-$SRV_PID" 2>/dev/null || { echo "server exited; tail of log:"; tail -20 "$ROOT/build/serve_e2e.log"; exit 1; }
        [ $(($(date +%s) - t0)) -gt "${SALMON_LOAD_TIMEOUT:-900}" ] && { echo "server not up after ${SALMON_LOAD_TIMEOUT:-900} s"; exit 1; }
        sleep 1
    done
    echo "server up ($(($(date +%s) - t0)) s)"
fi
U=${URL%/}
HP=$(python3 -c 'import sys,urllib.parse as u;p=u.urlsplit(sys.argv[1]);print(p.hostname or "127.0.0.1",p.port or 80)' "$U")
HOST=${HP% *}
PORT=${HP#* }

fails=0
ok() { echo "ok   $1"; }
bad() { echo "FAIL $1"; fails=$((fails + 1)); }
skip() { echo "skip $1"; }
check() { if eval "$2"; then ok "$1"; else bad "$1"; fi; }
msg() { # msg <file> <json body>：串流請求，輸出存檔
    curl -sN "$U/v1/messages?beta=true" -H 'content-type: application/json' -d "$2" >"$1"
}
status() { curl -s "$U/status"; }
field() { python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }

curl -sf "$U/health" >/dev/null || { echo "server not running at $U"; exit 1; }
echo "testing $U"

# 1. 基本串流：message_start / message_delta（usage 同 Strata）/ message_stop；模型名稱照抄
msg "$T/1" '{"model":"claude-haiku-5-5","max_tokens":64,"stream":true,"messages":[{"role":"user","content":"Say hi"}]}'
check "stream has message_start" "grep -q '^event: message_start' $T/1"
check "model name echoed" "grep -q '\"model\":\"claude-haiku-5-5\"' $T/1"
check "message_delta usage has cache fields and input_tokens 1" \
    "grep '^data: {\"type\":\"message_delta\"' $T/1 | grep -q '\"input_tokens\":1,\"cache_creation_input_tokens\":[0-9]*,\"cache_read_input_tokens\":[0-9]*'"
check "stream ends with message_stop" "grep -q '^event: message_stop' $T/1"
# 同一個 prompt 再一次：cache_read 應該 > 0
# （短 prompt 沒有可重用的快照點，所以用約 3K token 的 prompt 送兩次）
python3 -c "import json;print(json.dumps({'model':'m','max_tokens':16,'stream':True,'messages':[{'role':'user','content':' '.join(f'item{i}' for i in range(800))+' Say hi.'}]}))" >"$T/mid.json"
curl -sN "$U/v1/messages" -H 'content-type: application/json' --data-binary @"$T/mid.json" >/dev/null
curl -sN "$U/v1/messages" -H 'content-type: application/json' --data-binary @"$T/mid.json" >"$T/1b"
check "repeat request reads the prefix cache" "grep '^data: {\"type\":\"message_delta\"' $T/1b | grep -qv '\"cache_read_input_tokens\":0,'"

# 2. 非串流：usage 與 content
curl -s "$U/v1/messages" -H 'content-type: application/json' \
    -d '{"model":"m","max_tokens":64,"messages":[{"role":"user","content":"Say hi"}]}' >"$T/2"
check "non-stream usage" "grep -q '\"usage\":{\"input_tokens\":1,\"cache_creation_input_tokens\"' $T/2"

# 3. stop_sequences：只比對回答文字，命中時不含停止字串、stop_reason = stop_sequence、stop_sequence 有跳脫
msg "$T/3" '{"model":"m","max_tokens":400,"stream":true,"thinking":{"type":"disabled"},"stop_sequences":["7\""],"messages":[{"role":"user","content":"Write the numbers 1 to 10, each followed by a double quote character, like 1\" 2\" 3\""}]}'
sse_py='import json,sys
ev=[json.loads(l[6:]) for l in open(sys.argv[1]) if l.startswith("data: {")]
d=[e for e in ev if e.get("type")=="message_delta"][0]["delta"]
text="".join(e["delta"].get("text","") for e in ev if e.get("type")=="content_block_delta")
ok=d["stop_reason"]=="stop_sequence" and d["stop_sequence"]=="7\"" and "7\"" not in text
sys.exit(0 if ok else 1)'
check "stop_sequence: reason, escaped value, not in text" "python3 -c '$sse_py' $T/3"

# 4. 錯誤格式：404 not_found_error、/v1/v1 別名、413、count_tokens
check "404 type" "curl -s $U/nope | grep -q not_found_error"
check "/v1/v1/messages alias" "curl -s $U/v1/v1/messages/count_tokens -H 'content-type: application/json' -d '{\"model\":\"m\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}' | grep -q input_tokens"
check "413 request_too_large" "python3 -c \"import socket;s=socket.create_connection(('$HOST',$PORT));s.sendall(b'POST /v1/messages HTTP/1.1\\r\\nContent-Length: 999999999999\\r\\n\\r\\n');print(s.recv(4096).decode())\" | grep -q 'HTTP/1.1 413.*' "
check "prompt too long wording" "python3 -c \"import json;print(json.dumps({'model':'m','max_tokens':10,'messages':[{'role':'user','content':'hello '*400000}]}))\" | curl -s $U/v1/messages -H 'content-type: application/json' --data-binary @- | grep -q 'prompt is too long: [0-9]* tokens > [0-9]* maximum'"
check "dashboard served" "curl -s $U/dashboard | grep -qi '<html'"
check "/v1/models lists a model" "curl -s $U/v1/models | python3 -c 'import json,sys; d=json.load(sys.stdin); sys.exit(0 if d.get(\"data\") else 1)'"

if [ "${SALMON_E2E_LONG:-1}" != 0 ]; then
    # 5. keepalive：長 prompt（約 60K token）prefill 期間每 10 秒有 ping。
    #    Spark 的 prefill 若在 10 秒內做完就沒有 ping 可看：那時記 skip，不算 FAIL
    python3 -c "import json;print(json.dumps({'model':'m','max_tokens':16,'stream':True,'messages':[{'role':'user','content':' '.join(f'word{i}' for i in range(12000))+' Summarize in one word.'}]}))" >"$T/long.json"
    t0=$(date +%s)
    curl -sN "$U/v1/messages" -H 'content-type: application/json' --data-binary @"$T/long.json" >"$T/5"
    dt=$(($(date +%s) - t0))
    if grep -q '^event: ping' "$T/5"; then ok "ping during long prefill (${dt} s)"
    elif [ "$dt" -lt 11 ]; then skip "ping during long prefill: request took only ${dt} s (< 10 s keepalive interval)"
    else bad "ping during long prefill (${dt} s, no ping)"; fi

    # 6. 取消：長 prompt 開始後 3 秒斷線 → /status 的 cancelled + 1、之後沒有進行中的對話
    c0=$(status | field 'd.get("cancelled",0)')
    python3 -c "import json;print(json.dumps({'model':'m','max_tokens':2000,'stream':True,'messages':[{'role':'user','content':' '.join(f'other{i}' for i in range(12000))+' Summarize.'}]}))" >"$T/long2.json"
    curl -sN --max-time 3 "$U/v1/messages" -H 'content-type: application/json' --data-binary @"$T/long2.json" >/dev/null 2>&1
    for _ in $(seq 20); do sleep 0.5; [ "$(status | field 'len(d.get("active",[]))')" = 0 ] && break; done
    c1=$(status | field 'd.get("cancelled",0)')
    check "disconnect cancels the request (cancelled $c0 -> $c1)" "[ $c1 -gt $c0 ]"
    check "no active conversation after cancel" "[ \"\$(status | field 'len(d.get(\"active\",[]))')\" = 0 ]"
    # 重試同一個 prompt：應該從取消時的位置接續（log 的「重用」接近取消前算到的地方；看 server 的 log）
else
    skip "5/6 long-prompt keepalive and cancel (SALMON_E2E_LONG=0)"
fi

# 7. 卡住的用戶端（Ctrl-Z）不影響別人：A 被 SIGSTOP，B 照常完成
curl -sN "$U/v1/messages" -H 'content-type: application/json' \
    -d '{"model":"m","max_tokens":4000,"stream":true,"messages":[{"role":"user","content":"Write a very long story about a lighthouse."}]}' >/dev/null &
A=$!
sleep 2
kill -STOP $A
t0=$(date +%s)
msg "$T/7" '{"model":"m","max_tokens":200,"stream":true,"messages":[{"role":"user","content":"Count to 20."}]}'
t1=$(date +%s)
kill -CONT $A 2>/dev/null; kill $A 2>/dev/null
check "other request finishes while one client is stopped ($((t1 - t0)) s)" "grep -q message_stop $T/7 && [ $((t1 - t0)) -lt 60 ]"

# 8. answer room：max_tokens 1024、會想很久的題目 → 還是有 text 區塊（server log 有 [think]）
msg "$T/8" '{"model":"m","max_tokens":1024,"stream":true,"thinking":{"type":"adaptive"},"output_config":{"effort":"high"},"messages":[{"role":"user","content":"Prove carefully that there are infinitely many primes of the form 4k+3, considering every edge case, then state the result in one sentence."}]}'
check "answer room leaves a text block" "grep -q '\"type\":\"text_delta\"' $T/8"

# 9. 並發：20 個同時（> 16）都要完成；排隊的有 ping 或直接完成
NC=${SALMON_E2E_CONC:-20}
pids=()
for i in $(seq "$NC"); do msg "$T/9.$i" "{\"model\":\"m\",\"max_tokens\":64,\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"Say the number $i\"}]}" & pids+=($!); done
wait "${pids[@]}" # 只等這些 curl（不是 wait 全部：自己開的 server 也是背景 job）
n=$(grep -l message_stop "$T"/9.* | wc -l | tr -d ' ')
check "$NC concurrent requests all complete ($n/$NC)" "[ $n = $NC ]"

# 10. 工具呼叫（像 Claude Code 的一輪）：tools 有 get_weather 與 Read；
#     非串流 → tool_use 區塊、input 是合法 JSON 物件、stop_reason tool_use；
#     串流 → content_block_start(tool_use)、input_json_delta 串起來是合法 JSON、message_delta stop_reason tool_use；
#     再送 tool_result → 回文字答案（end_turn，且用到結果裡的數字）
cat >"$T/tool.py" <<'PY'
import json, sys
TOOLS = [
    {"name": "get_weather", "description": "Get the current weather for a city.",
     "input_schema": {"type": "object", "properties": {"location": {"type": "string", "description": "City name, e.g. Taipei"},
                                                        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
                      "required": ["location"]}},
    {"name": "Read", "description": "Reads a file from the local filesystem.",
     "input_schema": {"type": "object", "properties": {"file_path": {"type": "string", "description": "The absolute path to the file to read"}},
                      "required": ["file_path"]}},
]
SYSTEM = "You are a helpful assistant with tools. When a tool can answer the question, call it instead of guessing."
USER = "What's the weather in Taipei right now? Use the get_weather tool."
RESULT = "Taipei: 24 degrees celsius, light rain, humidity 82%."


def req(stream):
    return {"model": "claude-sonnet-5", "max_tokens": 512, "temperature": 0, "thinking": {"type": "disabled"}, "stream": stream,
            "system": SYSTEM, "tools": TOOLS, "messages": [{"role": "user", "content": USER}]}


def fail(why):
    print("   " + why, file=sys.stderr)
    sys.exit(1)


def good_input(inp):
    if not isinstance(inp, dict): fail(f"input is not an object: {inp!r}")
    if not isinstance(inp.get("location"), str) or "taipei" not in inp["location"].lower(): fail(f"bad location: {inp!r}")


cmd = sys.argv[1]
if cmd == "req": print(json.dumps(req(sys.argv[2] == "1")))
elif cmd == "nonstream":  # tool.py nonstream <resp>
    d = json.load(open(sys.argv[2]))
    if d.get("stop_reason") != "tool_use": fail(f"stop_reason {d.get('stop_reason')!r}: {json.dumps(d)[:400]}")
    tu = [b for b in d.get("content", []) if b.get("type") == "tool_use"]
    if not tu: fail("no tool_use block")
    b = tu[0]
    if b.get("name") != "get_weather" or not isinstance(b.get("id"), str) or not b["id"]: fail(f"bad block {b!r}")
    good_input(b.get("input"))
elif cmd == "stream":  # tool.py stream <sse>
    ev = [json.loads(l[6:]) for l in open(sys.argv[2]) if l.startswith("data: {")]
    starts = {e["index"]: e["content_block"] for e in ev if e.get("type") == "content_block_start"}
    tus = [i for i, cb in starts.items() if cb.get("type") == "tool_use"]
    if not tus: fail("no content_block_start of type tool_use")
    i = tus[0]
    if starts[i].get("name") != "get_weather" or not starts[i].get("id"): fail(f"bad tool_use start {starts[i]!r}")
    parts = [e["delta"]["partial_json"] for e in ev if e.get("type") == "content_block_delta" and e.get("index") == i
             and e["delta"].get("type") == "input_json_delta"]
    if not parts: fail("no input_json_delta events")
    try: inp = json.loads("".join(parts))
    except ValueError as x: fail(f"partial_json does not join into JSON ({x}): {''.join(parts)!r}")
    good_input(inp)
    if not any(e.get("type") == "content_block_stop" and e.get("index") == i for e in ev): fail("tool_use block not stopped")
    md = [e for e in ev if e.get("type") == "message_delta"]
    if not md or md[-1]["delta"].get("stop_reason") != "tool_use": fail(f"message_delta stop_reason {md[-1]['delta'] if md else None!r}")
    if not any(e.get("type") == "message_stop" for e in ev): fail("no message_stop")
elif cmd == "followup":  # tool.py followup <first resp>：把 assistant 的 content 原樣接上，再加 tool_result
    d = json.load(open(sys.argv[2]))
    tu = [b for b in d["content"] if b.get("type") == "tool_use"][0]
    b = req(False)
    b["messages"] += [{"role": "assistant", "content": d["content"]},
                      {"role": "user", "content": [{"type": "tool_result", "tool_use_id": tu["id"], "content": RESULT}]}]
    print(json.dumps(b))
elif cmd == "answer":  # tool.py answer <resp> [strict]
    d = json.load(open(sys.argv[2]))
    text = "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text")
    if d.get("stop_reason") != "end_turn" or not text.strip(): fail(f"stop_reason {d.get('stop_reason')!r}, text {text[:200]!r}")
    if len(sys.argv) > 3 and "24" not in text: fail(f"answer does not use the tool result: {text[:300]!r}")
PY
python3 "$T/tool.py" req 0 | curl -s "$U/v1/messages" -H 'content-type: application/json' --data-binary @- >"$T/10a"
check "tool use (non-stream): tool_use block, JSON input, stop_reason tool_use" "python3 '$T/tool.py' nonstream '$T/10a'"
python3 "$T/tool.py" req 1 | curl -sN "$U/v1/messages?beta=true" -H 'content-type: application/json' --data-binary @- >"$T/10b"
check "tool use (stream): content_block_start tool_use, input_json_delta JSON, stop_reason tool_use" "python3 '$T/tool.py' stream '$T/10b'"
if python3 "$T/tool.py" nonstream "$T/10a" 2>/dev/null; then
    python3 "$T/tool.py" followup "$T/10a" | curl -s "$U/v1/messages" -H 'content-type: application/json' --data-binary @- >"$T/10c"
    check "tool_result follow-up returns a text answer (end_turn)" "python3 '$T/tool.py' answer '$T/10c'"
    check "answer uses the tool result (mentions 24)" "python3 '$T/tool.py' answer '$T/10c' strict"
else
    skip "tool_result follow-up (first tool call failed)"
fi

# 11. 圖片（qwenark：tests/serve_vis/e2e.py）：模型目錄有 vision 權重時測單圖、多圖、圖文交錯、兩種 API、串流／非串流、token 數、
#     多輪對話的快取、錯誤輸入的狀態碼、純文字與帶圖並發；沒有時測帶圖請求回 400。SALMON_E2E_VISION=0 跳過
if [ "${SALMON_E2E_VISION:-1}" != 0 ]; then
    if python3 "$ROOT/tests/serve_vis/e2e.py" "$U" >"$T/11" 2>&1; then vrc=0; else vrc=1; fi
    sed 's/^/     /' "$T/11"
    check "images ($(grep -c '^ok' "$T/11") ok, $(grep -c '^FAIL' "$T/11") FAIL in tests/serve_vis/e2e.py)" "[ $vrc = 0 ]"
else
    skip "11 images (SALMON_E2E_VISION=0)"
fi

status | python3 -m json.tool | head -40

echo "$fails FAILED"
exit $((fails != 0))
