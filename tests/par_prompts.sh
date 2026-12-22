#!/bin/bash
# build/run 的 SALMON_PAR 用的 prompt：64 個彼此不同的問題（中文、英文、程式交錯；chat template、不思考），
# 寫成 目錄/p00.ids … 目錄/pNN.ids，印出逗號分隔的清單（可直接當 SALMON_PAR）。
# 量並發要每個對話各用不同的 prompt：同一個 prompt 的幾份每步 token 都一樣，MoE 每層用到的 expert 少很多，
# 每步 GPU 時間會低估（nb=64 用 4 個 prompt 各 16 份時 routed MoE 每步 22 ms，serve 的 64 個不同請求是 73 ms）。
# 用法：tests/par_prompts.sh 目錄 [個數，預設 64，最多 64]
#   例：SALMON_SLOTS=64 SALMON_PAR=$(tests/par_prompts.sh /tmp/pp 64) build/run @/tmp/pp/p00.ids 64
# 環境變數：BUILD=build（chatcheck、tokcheck）、MODEL=models/qwen4-ultra（tokenizer）
set -eu
BUILD=${BUILD:-build}
MODEL=${MODEL:-models/qwen4-ultra}
out=$1 n=${2:-64}
mkdir -p "$out"
i=0 lst=
while [ "$i" -lt "$n" ] && IFS= read -r q; do
    f=$out/p$(printf %02d "$i")
    printf '{"messages":[{"role":"user","content":"%s"}],"reasoning_effort":"none"}' "$q" > "$f.json"
    "$BUILD/chatcheck" "$f.json" -m > "$f.txt" 2>/dev/null
    SALMON_TOK_GGUF="$MODEL" "$BUILD/tokcheck" "$f.txt" > "$f.ids" 2>/dev/null
    lst=$lst${lst:+,}$f.ids
    i=$((i + 1))
done <<'EOF'
請說明光合作用的主要步驟，以及葉綠體在其中扮演的角色。
Explain how a refrigerator keeps food cold, step by step.
Write a Python function that checks whether a string is a palindrome, ignoring case and punctuation.
台灣的四季氣候有什麼特色？請分北中南東簡單比較。
What were the main causes of the French Revolution? Answer in a short paragraph.
Implement a binary search in C that returns the index of a target in a sorted int array, or -1 if it is missing.
請解釋什麼是複利，並舉一個存款十年的例子。
Describe the water cycle and why it matters for agriculture.
Write a JavaScript function that debounces another function with a given delay.
為什麼飛機能在空中飛行？請用白話解釋升力的原理。
Give me five tips for writing a clear technical design document.
用 Python 寫一個函式，把巢狀的 list 攤平成一維 list。
請比較咖啡與茶對身體的影響，各列出三點。
Why do cats purr? Summarize what scientists currently think.
Write a SQL query that returns the top three customers by total order amount from tables customers and orders.
請寫一段約兩百字的短文，描述秋天傍晚的街道。
Compare renewable and nonrenewable energy sources with two examples each.
Implement a stack-based evaluator for postfix arithmetic expressions in Python.
請說明區塊鏈的基本運作方式，以及它和一般資料庫的差別。
Write the opening of a short story about a lighthouse keeper who finds a message in a bottle.
Write a Rust function that counts how often each word appears in a text and returns a HashMap.
如何準備一場十分鐘的工作簡報？請給出具體步驟。
How does a credit score work, and what can someone do to improve it?
Write a bash script that finds the ten largest files under a directory.
請解釋地震規模與震度的差別。
Explain the difference between weather and climate to a ten-year-old.
用 C 語言寫一個反轉單向鏈結串列的函式，並說明時間複雜度。
請介紹三種常見的排序演算法，並比較它們的時間複雜度。
What should I consider when choosing a laptop for software development?
Implement an LRU cache class in Python with get and put in O(1) time.
為什麼月亮會有圓缺變化？請說明原因。
Summarize the plot of Romeo and Juliet in about one hundred words.
Write a Go program that reads lines from standard input and prints them in reverse order.
請給一位剛開始學跑步的人一份四週的訓練計畫。
Explain how vaccines are tested before they are approved.
Explain and implement merge sort in Java.
請說明疫苗如何讓人體產生免疫力。
What is the difference between a virus and a bacterium?
Write a Python script that downloads a web page and prints every link target it contains.
請比較電動車與汽油車在使用成本上的差異。
Describe three strategies for managing stress at work.
Implement a TypeScript function that deep-merges two plain objects.
請解釋什麼是通貨膨脹，以及央行通常如何因應。
How do noise-cancelling headphones work?
用 JavaScript 寫一個函式，判斷兩個字串是否互為變位詞（anagram）。
請用簡單的方式說明相對論中的時間膨脹。
Explain what inflation is and how interest rates affect it.
Write a C++ class for a 2D vector with addition, dot product and length.
請列出在家種植香草植物的注意事項。
Give a beginner-friendly explanation of how the internet routes packets.
Write a Python generator that yields prime numbers indefinitely.
請解釋 HTTP 與 HTTPS 的差別，以及憑證的作用。
What are the pros and cons of working remotely?
Implement a thread-safe counter in Java and explain why it is safe.
請說明睡眠不足對記憶力的影響，並給出改善建議。
Explain why the ocean is salty.
Write a regular expression that matches dates in the format YYYY-MM-DD and explain each part.
請比較從台北到高雄搭高鐵與搭客運的優缺點。
Describe how a bill becomes a law in the United States.
Write a Python function that returns the n-th Fibonacci number using memoization.
請解釋作業系統中行程與執行緒的差別。
What are black holes, and how do astronomers detect them?
用 Python 寫一個簡單的命令列待辦清單程式，可以新增、列出、刪除項目。
請寫一首關於海邊的五言絕句，並解釋它的意境。
EOF
[ "$i" -eq "$n" ] || { echo "最多 $i 個 prompt" >&2; exit 2; }
echo "$lst"
