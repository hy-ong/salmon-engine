#!/usr/bin/env python3
"""serve 圖片端到端測試（tests/serve_e2e.sh 第 11 項）用的合成圖：答案能客觀判斷（顏色、數字、方向）。
用法：python3 tests/serve_vis/gen_images.py（需要 Pillow ≥ 10.1；輸出到這個目錄）"""
import os

from PIL import Image, ImageDraw, ImageFont

d = os.path.dirname(os.path.abspath(__file__))


def shape(color, kind, path, size=(320, 240), **kw):
    im = Image.new("RGB", size, "white")
    g = ImageDraw.Draw(im)
    box = (size[0] // 2 - 80, size[1] // 2 - 80, size[0] // 2 + 80, size[1] // 2 + 80)
    (g.ellipse if kind == "circle" else g.rectangle)(box, fill=color)
    im.save(os.path.join(d, path), **kw)


shape((220, 20, 20), "square", "red_square.png")
shape((20, 40, 220), "circle", "blue_circle.jpg", quality=92)
# 數字：大字黑色
im = Image.new("RGB", (480, 200), "white")
ImageDraw.Draw(im).text((40, 30), "7392", fill="black", font=ImageFont.load_default(size=130))
im.save(os.path.join(d, "number_7392.png"))
# 箭頭：指向左邊
im = Image.new("RGB", (400, 240), "white")
g = ImageDraw.Draw(im)
g.rectangle((150, 100, 360, 140), fill="black")
g.polygon([(40, 120), (160, 40), (160, 200)], fill="black")
im.save(os.path.join(d, "arrow_left.png"))
for f in sorted(os.listdir(d)):
    if not f.endswith(".py"):
        print(f, os.path.getsize(os.path.join(d, f)))
