#!/usr/bin/env python3
"""vision 端到端問答（引擎完整路徑：圖檔 bytes → build/run SALMON_VIS 的 img:）：合成圖 + 能客觀判對錯的題目。

  mk    HF OUT          產生 <OUT>/img/*.png|jpg、<OUT>/ids/<題>.ids（HF processor，enable_thinking=False，<|image_pad|> 連續段縮成一個）、
                        <OUT>/qa.cases（build/run 的案例）、<OUT>/llcpp/<題>.txt（llama.cpp 的 prompt：每張圖換成 <__media__>）、
                        <OUT>/qa.json（題目、預期、HF 的 input_ids 長度）
  judge OUT LOG [名稱]  讀 build/run（SALMON_VIS_TEST=alone、SALMON_VIS_TOK=1）的輸出 LOG，依 qa.json 判對錯；SALMON_VIS_OUT 的 <題>.ids 對 HF input_ids
                        （名稱：表頭用，例如 Ultra / GGUF / llama.cpp）
  jll   OUT DIR         llama.cpp（vc_llcpp_logits，<DIR>/<題>.gen）的生成解碼（HF tokenizer）後判對錯
"""
import json, os, re, sys

QA = []  # (題, [圖], 問題, 預期的正規式（任一個符合 = 對；全部轉小寫比）, 反面的正規式（符合 = 錯）)


def mk(hf, out):
    from PIL import Image, ImageDraw, ImageFont
    import numpy as np
    from transformers import AutoProcessor

    os.makedirs(os.path.join(out, "img"), exist_ok=True)
    os.makedirs(os.path.join(out, "ids"), exist_ok=True)
    os.makedirs(os.path.join(out, "llcpp"), exist_ok=True)
    F = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
    P = lambda n: os.path.join(out, "img", n)

    def canvas(w, h, c="white"):
        im = Image.new("RGB", (w, h), c)
        return im, ImageDraw.Draw(im)

    # 文字
    im, d = canvas(640, 240)
    d.text((40, 70), "ZEBRA 7391", fill="black", font=ImageFont.truetype(F, 80))
    im.save(P("text.png"))
    QA.append(("text", ["text.png"], "What text is written in the image? Answer with the text only.", [r"zebra\s*7391"], []))
    # 大圖的小字（token 多）
    im, d = canvas(2400, 1600)
    f = ImageFont.truetype(F, 40)
    for i, w in enumerate(["APPLE", "RIVER", "MOUNTAIN", "CANDLE", "PLANET", "GARDEN"]):
        d.text((100 + (i % 2) * 1200, 200 + (i // 2) * 450), f"{i + 1}. {w}", fill="black", font=f)
    im.save(P("words_big.png"))
    QA.append(("words_big", ["words_big.png"], "The image lists six numbered words. What is word number 5? Answer with the word only.", [r"planet"], []))
    # 顏色
    im, d = canvas(400, 300)
    d.rectangle((120, 70, 280, 230), fill=(220, 20, 20))
    im.save(P("color_red.png"))
    QA.append(("color", ["color_red.png"], "What color is the square? Answer with one word.", [r"\bred\b"], [r"\b(blue|green|yellow)\b"]))
    # 數量
    im, d = canvas(600, 400)
    for x, y in [(80, 80), (250, 60), (450, 120), (150, 280), (380, 300)]:
        d.ellipse((x - 40, y - 40, x + 40, y + 40), fill=(30, 60, 220))
    im.save(P("count5.png"))
    QA.append(("count", ["count5.png"], "How many blue circles are in the image? Answer with a number.", [r"\b5\b", r"\bfive\b"], [r"\b[0-46-9]\b"]))
    # 漸層方向（左暗右亮；另一張上亮下暗）
    a = np.tile(np.linspace(0, 255, 512)[None, :, None], (256, 1, 3)).astype(np.uint8)
    Image.fromarray(a).save(P("grad_lr.png"))
    QA.append(("grad_lr", ["grad_lr.png"], "This is a grayscale gradient. Which side is white: left or right? Answer with one word.", [r"\bright\b"], [r"\bleft\b"]))
    b = np.tile(np.linspace(255, 0, 512)[:, None, None], (1, 256, 3)).astype(np.uint8)
    Image.fromarray(b).save(P("grad_tb.png"))
    QA.append(("grad_tb", ["grad_tb.png"], "This is a grayscale gradient. Which edge is white: top or bottom? Answer with one word.", [r"\btop\b"], [r"\bbottom\b"]))
    # 左右（寬圖，兩個方向各一題，避免猜中）
    for nm, (cl, cr) in {"lr1": ("red", "blue"), "lr2": ("blue", "red")}.items():
        im, d = canvas(800, 300)
        rgb = {"red": (220, 20, 20), "blue": (30, 60, 220)}
        d.ellipse((60, 60, 240, 240), fill=rgb[cl])
        d.rectangle((560, 60, 740, 240), fill=rgb[cr])
        im.save(P(f"{nm}.png"))
        QA.append((nm, [f"{nm}.png"], "What color is the shape on the LEFT side of the image? Answer with one word.", [rf"\b{cl}\b"], [rf"\b{cr}\b"]))
    # 上下（高圖）
    for nm, (ct, cb) in {"tb1": ("green", "yellow"), "tb2": ("yellow", "green")}.items():
        im, d = canvas(300, 800)
        rgb = {"green": (20, 170, 40), "yellow": (240, 210, 0)}
        d.rectangle((60, 60, 240, 240), fill=rgb[ct])
        d.ellipse((60, 560, 240, 740), fill=rgb[cb])
        im.save(P(f"{nm}.png"))
        QA.append((nm, [f"{nm}.png"], "What color is the shape at the TOP of the image? Answer with one word.", [rf"\b{ct}\b"], [rf"\b{cb}\b"]))
    # 多圖差異：第一張 3 顆、第二張 7 顆
    for nm, n in (("dots3.png", 3), ("dots7.png", 7)):
        im, d = canvas(500, 300)
        for i in range(n):
            x, y = 50 + (i % 4) * 120, 70 + (i // 4) * 140
            d.ellipse((x - 30, y - 30, x + 30, y + 30), fill="black")
        im.save(P(nm))
    QA.append(("multi_count", ["dots3.png", "dots7.png"], "Which image has more black dots, the first or the second? Answer with one word.", [r"\bsecond\b"], [r"\bfirst\b"]))
    QA.append(("multi_color", ["color_red.png", "count5.png"], "What color are the shapes in the second image? Answer with one word.", [r"\bblue\b"], [r"\bred\b"]))
    # EXIF：存檔的像素轉了 90°，Orientation 6 表示要順時針轉 90° 才正（正的內容：上方紅條、中間 UP）
    up, d = canvas(400, 300)
    d.rectangle((0, 0, 400, 60), fill=(220, 20, 20))
    d.text((140, 120), "UP", fill="black", font=ImageFont.truetype(F, 90))
    raw = up.transpose(Image.Transpose.ROTATE_90)  # 逆時針 90°；Orientation 6（順時針 90°）轉回來
    ex = Image.Exif()
    ex[0x0112] = 6
    raw.save(P("exif6.jpg"), quality=95, exif=ex.tobytes())
    QA.append(("exif_bar", ["exif6.jpg"], "Where is the red bar in the image: top, bottom, left, or right? Answer with one word.", [r"\btop\b"], [r"\b(left|right|bottom)\b"]))
    QA.append(("exif_text", ["exif6.jpg"], "Is the text in this image upright, rotated, or upside down? Answer with one word.", [r"\bupright\b"], [r"\b(rotated|upside)\b"]))

    proc = AutoProcessor.from_pretrained(hf, trust_remote_code=True)
    meta, cases = {}, []
    for name, imgs, q, ok, bad in QA:
        msgs = [{"role": "user", "content": [{"type": "image", "path": P(i)} for i in imgs] + [{"type": "text", "text": q}]}]
        o = proc.apply_chat_template(msgs, tokenize=True, return_dict=True, add_generation_prompt=True, enable_thinking=False)
        ids = o["input_ids"]
        ids = ids[0] if isinstance(ids[0], list) else ids
        ids = [int(t) for t in ids]
        col = []
        for t in ids:
            if not (t == 248056 and col and col[-1] == 248056):
                col.append(t)
        open(os.path.join(out, "ids", name + ".ids"), "w").write(",".join(map(str, col)) + "\n")
        cases.append(f"{name} {os.path.join(out, 'ids', name + '.ids')} " + " ".join(f"img:{P(i)}" for i in imgs))
        txt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        open(os.path.join(out, "llcpp", name + ".txt"), "w").write(txt.replace("<|vision_start|><|image_pad|><|vision_end|>", "<__media__>"))
        meta[name] = {"images": imgs, "q": q, "ok": ok, "bad": bad, "hf_ids": ids}
    open(os.path.join(out, "qa.cases"), "w").write("\n".join(cases) + "\n")
    json.dump(meta, open(os.path.join(out, "qa.json"), "w"))
    print(f"{len(QA)} 題 → {out}")


def verdict(m, ans):  # 只看第一個 <|im_end|> 之前（greedy 固定步數，之後的不算）
    a = ans.split("<|im_end|>")[0].lower()
    good = any(re.search(r, a) for r in m["ok"])
    bad = any(re.search(r, a) for r in m["bad"])
    return "對" if good and not bad else "錯"


def judge(out, log, label):
    meta = json.load(open(os.path.join(out, "qa.json")))
    txt = open(log, encoding="utf-8", errors="replace").read()
    # run_vis alone：每個案例一行「alone <名稱> …」接著「  text：…」
    ans = {}
    cur = None
    for line in txt.splitlines():
        mm = re.match(r"alone ([^：\s]+)", line)
        if mm:
            cur = mm.group(1)
        elif line.startswith("  text：") and cur:
            ans[cur] = line[len("  text："):]
            cur = None
    od = os.environ.get("SALMON_VIS_OUT")
    nok = 0
    print(f"| 題 | {label} 回答 | 判定 | ids 對 HF |")
    print("|---|---|---|---|")
    for n, m in meta.items():
        a = ans.get(n, "（沒有輸出）")
        v = verdict(m, a)
        nok += v == "對"
        idm = "—"
        if od and os.path.isfile(os.path.join(od, n + ".ids")):
            ours = [int(x) for x in open(os.path.join(od, n + ".ids")).read().strip().split(",")]
            idm = "相同" if ours == m["hf_ids"] else f"不同（{len(ours)} vs {len(m['hf_ids'])}）"
        print(f"| {n} | {a.split('<|im_end|>')[0].strip()[:80]!r} | {v} | {idm} |")
    print(f"{label}：{nok}/{len(meta)} 對")


def jll(out, d):
    from transformers import AutoTokenizer

    tk = AutoTokenizer.from_pretrained(os.environ.get("HF", os.path.expanduser("~/salmon-engine-va/hf")), trust_remote_code=True)
    meta = json.load(open(os.path.join(out, "qa.json")))
    nok = 0
    print("| 題 | llama.cpp 回答 | 判定 |")
    print("|---|---|---|")
    for n, m in meta.items():
        p = os.path.join(d, n + ".gen")
        a = tk.decode([int(x) for x in open(p).read().strip().split(",")], skip_special_tokens=False) if os.path.isfile(p) else "（沒有輸出）"
        v = verdict(m, a)
        nok += v == "對"
        print(f"| {n} | {a.split('<|im_end|>')[0].strip()[:80]!r} | {v} |")
    print(f"llama.cpp：{nok}/{len(meta)} 對")


if __name__ == "__main__":
    c = sys.argv[1]
    if c == "mk":
        mk(sys.argv[2], sys.argv[3])
    elif c == "judge":
        judge(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else "salmon-engine")
    elif c == "jll":
        jll(sys.argv[2], sys.argv[3])
