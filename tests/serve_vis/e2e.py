#!/usr/bin/env python3
"""salmon-serve 的圖片端到端檢查（tests/serve_e2e.sh 第 11 項呼叫；只用標準函式庫）。

用法：python3 tests/serve_vis/e2e.py URL
  /status 的 vision.available = true：單圖、多圖、圖文交錯、兩種 API、串流／非串流、count_tokens、多輪對話的快取、
    各種錯誤輸入的狀態碼與訊息、純文字與帶圖請求並發、長的純文字生成途中送圖。
  false（模型目錄沒有 vision 權重）：帶圖的請求回 400 與說明、/v1/models 只有 text。
問題都能客觀判斷（圖中的數字、顏色、形狀、方向）；temperature 0、不思考。每項印 ok / FAIL，最後一行是 FAIL 數（exit 1 = 有 FAIL）。
"""

import base64
import json
import os
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib

U = sys.argv[1].rstrip("/")
HERE = os.path.dirname(os.path.abspath(__file__))
IMG = os.path.join(HERE, "..", "vis", "img")
fails = 0


def check(name, cond, detail=""):
    global fails
    print(("ok   " if cond else "FAIL ") + name + ("" if cond or not detail else f"\n     {detail}"))
    fails += 0 if cond else 1


def b64(path):
    return base64.b64encode(open(path, "rb").read()).decode()


def mime(path):
    return {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp"}.get(path.rsplit(".", 1)[-1], "application/octet-stream")


def anth_img(path, data=None):
    return {"type": "image", "source": {"type": "base64", "media_type": mime(path), "data": data if data is not None else b64(path)}}


def oai_img(path, data=None):
    return {"type": "image_url", "image_url": {"url": f"data:{mime(path)};base64,{data if data is not None else b64(path)}"}}


def V(name):
    return os.path.join(HERE, name)


def post(path, body, timeout=600):
    """回傳 (HTTP 狀態, 文字)"""
    req = urllib.request.Request(U + path, data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def get(path):
    with urllib.request.urlopen(U + path, timeout=60) as r:
        return json.loads(r.read().decode())


def anth(content, stream=False, max_tokens=48, msgs=None):
    """Anthropic /v1/messages → (狀態, 回答文字, usage, 原始)"""
    body = {"model": "m", "max_tokens": max_tokens, "temperature": 0, "stream": stream, "thinking": {"type": "disabled"},
            "messages": msgs if msgs is not None else [{"role": "user", "content": content}]}
    st, txt = post("/v1/messages", body)
    if st != 200:
        return st, txt, None, txt
    if stream:
        ev = [json.loads(l[6:]) for l in txt.splitlines() if l.startswith("data: {")]
        text = "".join(e["delta"].get("text", "") for e in ev if e.get("type") == "content_block_delta")
        md = [e for e in ev if e.get("type") == "message_delta"]
        return st, text, md[-1]["usage"] if md else None, txt
    d = json.loads(txt)
    return st, "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text"), d.get("usage"), txt


def oai(content, stream=False, max_tokens=48, msgs=None):
    """OpenAI /v1/chat/completions → (狀態, 回答文字, usage, 原始)"""
    body = {"model": "m", "max_tokens": max_tokens, "temperature": 0, "stream": stream, "reasoning_effort": "none",
            "messages": msgs if msgs is not None else [{"role": "user", "content": content}]}
    st, txt = post("/v1/chat/completions", body)
    if st != 200:
        return st, txt, None, txt
    if stream:
        ch = [json.loads(l[6:]) for l in txt.splitlines() if l.startswith("data: {")]
        text = "".join((c["choices"][0]["delta"].get("content") or "") for c in ch if c.get("choices"))
        us = [c["usage"] for c in ch if c.get("usage")]
        return st, text, us[-1] if us else None, txt
    d = json.loads(txt)
    return st, d["choices"][0]["message"].get("content") or "", d.get("usage"), txt


def n_anth(u):  # Anthropic usage → prompt 的 token 數（input_tokens 1 + 寫入 + 讀取）
    return u["input_tokens"] + u["cache_creation_input_tokens"] + u["cache_read_input_tokens"]


def count(content=None, msgs=None):
    st, txt = post("/v1/messages/count_tokens", {"model": "m", "messages": msgs if msgs is not None else [{"role": "user", "content": content}]})
    return json.loads(txt)["input_tokens"] if st == 200 else (st, txt)


def err_case(name, api, content, code, want):
    st, txt, _, _ = (anth if api == "a" else oai)(content)
    ok = st == code and want in txt
    check(f"{name} → {code}", ok, f"got {st}: {txt[:300]}")


def has(text, *words):
    t = text.lower()
    return any(w in t for w in words)


st = get("/status")
vis = st.get("vision", {})
models = get("/v1/models")
mods = models["data"][0].get("input_modalities", [])
T = lambda s: {"type": "text", "text": s}  # noqa: E731

if not vis.get("available"):
    print("vision: not available on this model directory")
    check("/v1/models: text only", mods == ["text"], f"{mods}")
    err_case("image request without vision weights (Anthropic)", "a", [anth_img(V("red_square.png")), T("Color?")], 400, "vision")
    err_case("image request without vision weights (OpenAI)", "o", [T("Color?"), oai_img(V("red_square.png"))], 400, "vision")
    r = count([anth_img(V("red_square.png")), T("Color?")])
    check("count_tokens with an image → 400", isinstance(r, tuple) and r[0] == 400, f"{r}")
    st2, text, _, _ = anth("Reply with the single word: hello")
    check("text request still works", st2 == 200 and text.strip() != "", text)
    print(f"{fails} FAILED")
    sys.exit(1 if fails else 0)

print(f"vision: available, image_max_tokens {vis.get('image_max_tokens')}")
check("/v1/models: text and image", mods == ["text", "image"], f"{mods}")

# ---- 單圖：兩種 API、串流／非串流
st1, t1, u1, raw = oai([oai_img(V("red_square.png")), T("What color is the square? Answer with one word.")])
check("OpenAI non-stream: square color is red", st1 == 200 and has(t1, "red"), f"{st1} {t1!r} {raw[:300]}")
st1, t1, u1s, raw = oai([oai_img(V("red_square.png")), T("What color is the square? Answer with one word.")], stream=True)
check("OpenAI stream: square color is red, usage sent", st1 == 200 and has(t1, "red") and u1s and u1s["prompt_tokens"] == u1["prompt_tokens"],
      f"{st1} {t1!r} {u1s} {raw[-300:]}")
st2, t2, u2, raw = anth([anth_img(V("number_7392.png")), T("What number is written in the image? Reply with the digits only.")], stream=True)
check("Anthropic stream: reads the number 7392", st2 == 200 and "7392" in t2, f"{st2} {t2!r} {raw[:300]}")
st3, t3, u3, raw = anth([T("Which direction does the arrow point: left, right, up or down? Answer with one word."), anth_img(V("arrow_left.png"))])
check("Anthropic non-stream: arrow points left", st3 == 200 and has(t3, "left"), f"{st3} {t3!r} {raw[:300]}")
st4, t4, _, raw = oai([oai_img(V("blue_circle.jpg")), T("What shape is shown and what color is it? Answer like: color shape.")])
check("JPEG: blue circle", st4 == 200 and has(t4, "blue") and has(t4, "circle", "round", "disc", "dot"), f"{st4} {t4!r} {raw[:300]}")

# ---- token 數：每張圖 N + 2（count_tokens = /v1/messages 的 usage；少了這張圖剛好少 N + 2，N 與 HF processor 相同）
HF_N = {}  # HF Qwen4VLProcessor 的 image_grid_thw 乘積 / 4（tests/serve_vis/hf_tokens.txt，gen_hf_tokens.py）
for line in open(V("hf_tokens.txt")):
    if line.strip() and not line.startswith("#"):
        k, v = line.split()
        HF_N[k] = int(v)
content = [anth_img(V("number_7392.png")), T("What number is written in the image? Reply with the digits only.")]
c_img = count(content)
c_txt = count([T("What number is written in the image? Reply with the digits only.")])
check(f"count_tokens equals usage ({c_img})", c_img == n_anth(u2), f"count {c_img}, usage {u2}")
check(f"image costs N + 2 tokens with N from HF (N = {HF_N['number_7392.png']})", isinstance(c_img, int) and c_img - c_txt == HF_N["number_7392.png"] + 2,
      f"{c_img} - {c_txt}")

# ---- 多圖、圖文交錯
st5, t5, u5, raw = oai([T("Image A:"), oai_img(V("red_square.png")), T("Image B:"), oai_img(V("blue_circle.jpg")),
                        T("Which image shows a circle? Answer with the letter A or B only.")], stream=True)
check("two images interleaved with text: circle is in B", st5 == 200 and t5.strip().upper().startswith("B"), f"{st5} {t5!r} {raw[-300:]}")
st6, t6, u6, raw = anth([anth_img(V("blue_circle.jpg")), T("is the first picture and"), anth_img(V("red_square.png")),
                         T("is the second. What color is the shape in the second picture? One word.")])
check("two images (Anthropic): second is red", st6 == 200 and has(t6, "red"), f"{st6} {t6!r}")
want = HF_N["red_square.png"] + HF_N["blue_circle.jpg"] + 4
c6 = count([anth_img(V("blue_circle.jpg")), T("is the first picture and"), anth_img(V("red_square.png")),
            T("is the second. What color is the shape in the second picture? One word.")])
c6t = count([T("is the first picture and"), T("is the second. What color is the shape in the second picture? One word.")])
check(f"two images cost N1 + N2 + 4 tokens ({want})", c6 - c6t == want and c6 == n_anth(u6), f"{c6} - {c6t}, usage {u6}")

# ---- 多輪對話：第二輪命中第一輪的前綴快取（含圖片），回答與沒命中時相同
q1 = [T("Multi-turn test."), anth_img(V("number_7392.png")), T("Remember this number. What is it? Digits only.")]  # 圖前面的文字：不與前面的請求共用到圖


def turn2(a1):
    return [{"role": "user", "content": q1}, {"role": "assistant", "content": a1},
            {"role": "user", "content": "Add 8 to that number. Reply with the digits only."}]


# 先沒命中地跑一次第二輪（只有圖之前的 system 部分可能命中），記下回答
sC, tC, uC, raw = anth(None, msgs=turn2("7392"))
check("multi-turn (cold): answer 7400", sC == 200 and "7400" in tC, f"{sC} {tC!r} {raw[:300]}")
r0 = count([T("Multi-turn test."), T("x")])  # 圖片之前的 prompt 長度的上限估計（system、user 標頭、開頭的文字）
check("multi-turn (cold): no cache hit past the image", uC and uC["cache_read_input_tokens"] < r0 + HF_N["number_7392.png"], f"{uC}")
# 同一個第二輪再送一次：整段命中（含圖片），回答逐字相同
sH, tH, uH, raw = anth(None, msgs=turn2("7392"))
check(f"multi-turn (hot): cache read {uH and uH['cache_read_input_tokens']} of {uH and n_anth(uH)} tokens covers the image",
      sH == 200 and uH["cache_read_input_tokens"] > r0 + HF_N["number_7392.png"] + 2, f"{uH}")
check("multi-turn (hot): same answer as without the cache", sH == 200 and tH == tC, f"cold {tC!r} hot {tH!r}")
# 真正的兩輪（另一張圖）：第一輪 → 第二輪接著問。前綴快取從 64 個 token 對齊的快照接續（純文字也一樣：共同前綴 n 時重用 (n − 1) / 64 · 64），
# 所以第一輪在圖後面多放一段文字，讓第一輪 prompt 的最後一個快照落在圖片之後：第二輪至少重用到那裡（含整張圖），圖片的 prefill 不重算
LONG = ("Look carefully at the picture above. It was drawn for a short test of a vision model: a single flat shape in one color on a plain "
        "light background, with nothing else in the frame. Take your time, then answer the question that follows in as few words as possible. ")
q1b = [anth_img(V("blue_circle.jpg")), T(LONG + "What color is the shape? One word.")]
img_end = count([anth_img(V("blue_circle.jpg"))])  # system、user 標頭、圖片、結尾：≥ 圖片最後一個 token 的位置 + 1
s1, a1, ua, raw = anth(q1b)
n1 = n_anth(ua) if ua else 0
want = (n1 - 1) // 64 * 64
s2b, a2, ub, raw2 = anth(None, msgs=[{"role": "user", "content": q1b}, {"role": "assistant", "content": a1},
                                     {"role": "user", "content": "And what shape is it? One word."}])
check(f"two turns: second turn reuses the first turn's prompt up to its last 64-token snapshot ({ub and ub['cache_read_input_tokens']} ≥ {want} ≥ image end {img_end})",
      s1 == 200 and s2b == 200 and want >= img_end and ub["cache_read_input_tokens"] >= want and has(a2, "circle", "round"), f"{ua} {ub} {a1!r} {a2!r}")
vs = get("/status")["vision"]
if "encoded" in vs:  # 引擎實際在 GPU 上編碼的張數：第二輪（同一張圖）不該再編碼
    e0 = vs["encoded"]
    anth(None, msgs=[{"role": "user", "content": q1b}, {"role": "assistant", "content": a1},
                     {"role": "user", "content": "And what shape is it? One word."}])
    e1 = get("/status")["vision"]["encoded"]
    check(f"repeated turn does not re-encode the image (encoded {e0} -> {e1})", e1 == e0)

# ---- 錯誤輸入：狀態碼與訊息（兩種 API）
err_case("WebP (Anthropic)", "a", [anth_img(os.path.join(IMG, "unsupported_32x32.webp")), T("x")], 415, "declared image/webp")
err_case("WebP (OpenAI)", "o", [oai_img(os.path.join(IMG, "unsupported_32x32.webp")), T("x")], 415, "image 1")
err_case("not an image (OpenAI)", "o", [oai_img(V("red_square.png"), base64.b64encode(b"hello world, not an image").decode())], 415, "image 1")
err_case("16-bit PNG", "a", [anth_img(os.path.join(IMG, "rgb16_50x40.png"))], 415, "image 1")
err_case("truncated JPEG", "a", [T("x"), anth_img(os.path.join(IMG, "truncated_170x130.jpg"))], 400, "image 1")
err_case("aspect ratio > 200", "o", [oai_img(os.path.join(IMG, "strip_2010x10.png"))], 400, "image 1")
err_case("second image is bad (numbering)", "a", [anth_img(V("red_square.png")), anth_img(V("red_square.png"), "")], 400, "image 2: empty image data")
err_case("invalid base64", "a", [anth_img(V("red_square.png"), "iVBOR$w0K")], 400, "invalid base64")
err_case("base64 bad padding", "o", [oai_img(V("red_square.png"), "iVBORw0")], 400, "invalid base64")
err_case("http URL (OpenAI)", "o", [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}], 400, "fetching images is disabled")
err_case("url source (Anthropic)", "a", [{"type": "image", "source": {"type": "url", "url": "https://example.com/a.png"}}], 400,
         "fetching images is disabled")
err_case("video", "o", [{"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}], 400, "video input is not supported")
err_case("image too large (> --image-max-mb 20)", "a", [anth_img(V("x.png"), base64.b64encode(b"\0" * (20 * 1048576 + 3)).decode())], 413, "too large")
st7, txt7 = post("/v1/messages", {"model": "m", "max_tokens": 8, "stream": True, "messages": [{"role": "user", "content": [
    anth_img(os.path.join(IMG, "unsupported_32x32.webp"))]}]})
check("stream request with a bad image → HTTP 415 before streaming", st7 == 415 and "invalid_request_error" in txt7, f"{st7} {txt7[:200]}")
r = count([anth_img(os.path.join(IMG, "unsupported_32x32.webp"))])
check("count_tokens with a bad image → 415", isinstance(r, tuple) and r[0] == 415, f"{r}")

# ---- 純文字與帶圖請求並發：都完成；文字的回答與單獨跑相同（greedy），圖的回答正確
text_q = "List the first five prime numbers separated by commas."
_, solo, _, _ = anth(text_q, max_tokens=40)
res = {}


def run(key, fn):
    res[key] = fn()


ths = [threading.Thread(target=run, args=(f"t{i}", lambda: anth(text_q, max_tokens=40))) for i in range(4)]
ths += [threading.Thread(target=run, args=(f"i{i}", lambda: oai([oai_img(V("number_7392.png")), T("What number is written? Digits only.")])))
        for i in range(2)]
ths += [threading.Thread(target=run, args=(f"j{i}", lambda: anth([anth_img(V("arrow_left.png")), T("Arrow direction: left, right, up or down? One word.")],
                                                                    stream=True))) for i in range(2)]
for t in ths:
    t.start()
for t in ths:
    t.join()
txt_ok = all(res[f"t{i}"][0] == 200 and res[f"t{i}"][1] == solo for i in range(4))
img_ok = all(res[f"i{i}"][0] == 200 and "7392" in res[f"i{i}"][1] for i in range(2)) and all(
    res[f"j{i}"][0] == 200 and has(res[f"j{i}"][1], "left") for i in range(2))
check("concurrent text + image requests: text answers equal the solo run", txt_ok, f"solo {solo!r} got {[res[f't{i}'][1] for i in range(4)]}")
check("concurrent text + image requests: image answers correct", img_ok, f"{[(k, v[0], v[1][:40]) for k, v in res.items() if k[0] != 't']}")

# ---- 只有一個長的純文字生成在單獨跑時送圖：圖要在途中編完、先回答（以前要等文字整個生成完）
def noise_png(w, h):  # 每次都不同（embedding 快取不會命中），1024 個 token：要分很多段編碼
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    rows = b"".join(b"\0" + os.urandom(w * 3) for _ in range(h))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(rows, 1)) + chunk(b"IEND", b"")


started = threading.Event()
long_res = {}


def long_text():
    body = {"model": "m", "max_tokens": 3000, "temperature": 0, "stream": True, "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": "Count from 1 to 2000, one number per line, without skipping any."}]}
    req = urllib.request.Request(U + "/v1/messages", data=json.dumps(body).encode(), headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for line in r:
                if b"content_block_delta" in line:
                    started.set()
                elif line.startswith(b"data: ") and b'"message_delta"' in line:
                    long_res["usage"] = json.loads(line[6:])["usage"]
    finally:
        long_res["end"] = time.monotonic()
        started.set()


th = threading.Thread(target=long_text)
th.start()
started.wait()
t_send = time.monotonic()
s8, t8, _, raw = anth([anth_img("noise.png", base64.b64encode(noise_png(1024, 1024)).decode()), T("Is this a photo of a cat? Answer yes or no.")], max_tokens=8)
t_img = time.monotonic()
th.join()
check(f"image sent during a long solo generation is answered before it ends (image {t_img - t_send:.1f} s, text ran {long_res['end'] - t_send:.1f} s longer)",
      s8 == 200 and long_res.get("usage", {}).get("output_tokens", 0) >= 1000 and t_img < long_res["end"], f"{s8} {raw[:200]} {long_res}")
st = get("/status")
check(f"/status counts images ({st['vision']['images']} images, {st['vision']['image_tokens']} tokens)", st["vision"]["images"] > 0)

print(f"{fails} FAILED")
sys.exit(1 if fails else 0)
