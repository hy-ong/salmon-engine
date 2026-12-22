#!/usr/bin/env python3
"""Generate the fixed vision test images (synthetic, deterministic, no
copyrighted or personal content) into tests/vis/img/.

usage: gen_test_images.py <outdir>
Needs numpy + Pillow (with JPEG/WebP).  The committed files are the
reference; rerunning on another Pillow/libjpeg version may change JPEG bytes.
"""
import io, os, sys
import numpy as np
from PIL import Image, ImageDraw

out = sys.argv[1]
os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(20261214)


def grad(h, w, seed=0):
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    r = 255 * x / max(w - 1, 1)
    g = 255 * y / max(h - 1, 1)
    b = 127.5 + 127.5 * np.sin((x + 2 * y) / 9.0 + seed)
    return np.clip(np.stack([r, g, b], -1).round(), 0, 255).astype(np.uint8)


def save(img, name, **kw):
    p = os.path.join(out, name)
    img.save(p, **kw)
    return p


# 1) smaller than one 32x32 merge block (upscaled by min_pixels)
save(Image.fromarray(grad(9, 12)), "tiny_12x9.png")
# 2) not a multiple of 32, JPEG 4:2:0 (default)
save(Image.fromarray(grad(51, 77, 1)), "odd_77x51_420.jpg", quality=90)
# 3) wide gradient PNG (aspect 6.7)
save(Image.fromarray(grad(96, 640, 2)), "wide_640x96.png", optimize=True)
# 4) tall JPEG 4:4:4
save(Image.fromarray(grad(500, 90, 3)), "tall_90x500_444.jpg", quality=92, subsampling=0)
# 5) grayscale PNG / JPEG
g = (grad(150, 200, 4).astype(np.uint16).sum(-1) // 3).astype(np.uint8)
save(Image.fromarray(g, "L"), "gray_200x150.png", optimize=True)
g2 = (grad(321, 123, 5)[..., 0] // 2 + grad(321, 123, 5)[..., 2] // 2).astype(np.uint8)
save(Image.fromarray(g2, "L"), "gray_123x321.jpg", quality=88)
# 6) RGBA with varying alpha (fully transparent, half, opaque regions)
a = grad(100, 150, 6)
alpha = np.zeros((100, 150), np.uint8)
alpha[:, 50:100] = np.linspace(0, 255, 50).astype(np.uint8)[None, :]
alpha[:, 100:] = 255
save(Image.fromarray(np.dstack([a, alpha]), "RGBA"), "rgba_150x100.png", optimize=True)
# 7) gray + alpha
la = np.dstack([g[:100, :150], alpha])
save(Image.fromarray(la, "LA"), "la_150x100.png", optimize=True)
# 8) palette with tRNS transparency
pal = Image.fromarray(grad(64, 80, 7)).convert("P", palette=Image.ADAPTIVE, colors=16)
pal.info["transparency"] = 3
save(pal, "palette_trns_80x64.png", transparency=3)
# 9) text-screenshot-like high-frequency image (glyph-like rectangles, no fonts)
t = Image.new("RGB", (800, 600), (250, 250, 250))
d = ImageDraw.Draw(t)
for line in range(30):
    y0 = 12 + line * 19
    x = 10
    while x < 780:
        wlen = int(rng.integers(2, 9))
        for _ in range(wlen):
            cw = int(rng.integers(4, 9))
            hh = int(rng.integers(6, 13))
            col = (20, 20, 20) if line % 7 else (30, 80, 200)
            d.rectangle([x, y0 + 12 - hh, x + cw - 2, y0 + 12], fill=col)
            if rng.random() < 0.3:
                d.line([x, y0 + 6, x + cw - 2, y0 + 6], fill=(250, 250, 250))
            x += cw
        x += 6
save(t, "text_800x600.png", optimize=True)
# 10) exactly the min size (256x256 = 65536 px): no resize at all
save(Image.fromarray(grad(256, 256, 8)), "exact_256x256.png", optimize=True)
# 11) exact multiple of 32 above min (no resize): 320x224
save(Image.fromarray(grad(224, 320, 9)), "exact_320x224.png", optimize=True)
# 12) large JPEG above max_pixels (5000x4000 = 20 Mpx > 16.7 Mpx): downscale branch
yy, xx = np.mgrid[0:4000, 0:5000].astype(np.float64)
big = np.stack([255 * xx / 4999, 255 * yy / 3999, 127.5 + 127.5 * np.sin((xx + yy) / 400.0)], -1)
save(Image.fromarray(big.round().astype(np.uint8)), "big_5000x4000.jpg", quality=75)
# 13) medium photo-like JPEG with noise (1024x768)
m = grad(768, 1024, 11).astype(np.int16) + rng.integers(-12, 13, (768, 1024, 3))
save(Image.fromarray(np.clip(m, 0, 255).astype(np.uint8)), "noise_1024x768.jpg", quality=85)
# 14) EXIF orientation 6 (rotate 90 CW on display)
e = Image.fromarray(grad(60, 100, 12))
ex = Image.Exif(); ex[0x0112] = 6
save(e, "exif6_100x60.jpg", quality=90, exif=ex.tobytes())
# 14b) every other EXIF orientation (2..8) on a small asymmetric JPEG, and a PNG with an eXIf chunk
for ori in (2, 3, 4, 5, 7, 8):
    ex = Image.Exif(); ex[0x0112] = ori
    save(Image.fromarray(grad(16, 24, 20 + ori)), f"exif{ori}_24x16.jpg", quality=95, exif=ex.tobytes())
ex = Image.Exif(); ex[0x0112] = 8
save(Image.fromarray(grad(20, 36, 30)), "exif8_36x20.png", exif=ex.tobytes())
# 15) CMYK JPEG
c = Image.fromarray(grad(70, 90, 13)).convert("CMYK")
save(c, "cmyk_90x70.jpg", quality=90)
# 16) 16-bit RGB PNG and 16-bit grayscale PNG (to decide accept/reject)
r16 = (grad(40, 50, 14).astype(np.uint16) * 257 + rng.integers(0, 256, (40, 50, 3)).astype(np.uint16))
buf = io.BytesIO()
# Pillow cannot write 16-bit RGB; write with a tiny manual PNG encoder
import struct, zlib
def png16(arr, path, color_type):
    h, w = arr.shape[:2]
    raw = b"".join(b"\x00" + arr[yy].astype(">u2").tobytes() for yy in range(h))
    def chunk(t, dta): return struct.pack(">I", len(dta)) + t + dta + struct.pack(">I", zlib.crc32(t + dta) & 0xffffffff)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, color_type, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
png16(r16, os.path.join(out, "rgb16_50x40.png"), 2)
png16(r16[..., 0], os.path.join(out, "gray16_50x40.png"), 0)
# 17) progressive JPEG and interlaced (Adam7) PNG
save(Image.fromarray(grad(130, 170, 15)), "progressive_170x130.jpg", quality=90, progressive=True)
il = Image.fromarray(grad(45, 61, 16))
save(il, "interlaced_61x45.png", interlace=1) if False else None
# Pillow does not write Adam7; emit an interlaced PNG manually (8-bit RGB)
def png_adam7(arr, path):
    h, w = arr.shape[:2]
    passes = [(0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2)]
    raw = b""
    for x0, y0, dx, dy in passes:
        sub = arr[y0::dy, x0::dx]
        if sub.shape[0] == 0 or sub.shape[1] == 0: continue
        raw += b"".join(b"\x00" + sub[yy].tobytes() for yy in range(sub.shape[0]))
    def chunk(t, dta): return struct.pack(">I", len(dta)) + t + dta + struct.pack(">I", zlib.crc32(t + dta) & 0xffffffff)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 1))
                + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
png_adam7(grad(45, 61, 16), os.path.join(out, "interlaced_61x45.png"))
# 18) extreme aspect ratio within 200:1 (1000x8) and beyond 200:1 (2010x10 -> HF raises)
save(Image.fromarray(grad(8, 1000, 17)), "strip_1000x8.png", optimize=True)
save(Image.fromarray(grad(10, 2010, 18)), "strip_2010x10.png", optimize=True)
# 19) WebP (unsupported in v1: must be rejected)
save(Image.fromarray(grad(32, 32, 19)), "unsupported_32x32.webp", quality=80)
# 20) truncated JPEG (first 60% of the progressive file): libjpeg-turbo only warns and pads, torchvision / HF decode it
with open(os.path.join(out, "progressive_170x130.jpg"), "rb") as f:
    pj = f.read()
with open(os.path.join(out, "truncated_170x130.jpg"), "wb") as f:
    f.write(pj[:len(pj) * 6 // 10])
for f in sorted(os.listdir(out)):
    print(f"{os.path.getsize(os.path.join(out, f)):9d} {f}")
print("total", sum(os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)))
