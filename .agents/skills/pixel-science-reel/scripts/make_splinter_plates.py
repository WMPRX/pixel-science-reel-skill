"""Procedurally paint the splinter base plates (native 270x480 16-bit pixel art).

macro_clean.png : dark blueprint grid + fingertip (pad side, fingerprint ridges)
micro_clean.png : the standard cross-section plate, tinted/ridged like thick fingertip skin
Usage: python make_splinter_plates.py <frames_dir> <source_micro_plate.png>
"""
import sys
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np

W, H = 270, 480


def macro(path):
    img = Image.new("RGB", (W, H), (8, 12, 34))
    d = ImageDraw.Draw(img)
    for x in range(0, W, 18):
        d.line([(x, 0), (x, H)], fill=(18, 32, 74))
    for y in range(0, H, 18):
        d.line([(0, y), (W, y)], fill=(18, 32, 74))
    for x in range(0, W, 90):
        d.line([(x, 0), (x, H)], fill=(30, 52, 110))
    for y in range(0, H, 90):
        d.line([(0, y), (W, y)], fill=(30, 52, 110))

    cx, tip_y, rw = 135, 120, 58
    outline, base, shade, hi, ridge = (74, 38, 28), (240, 184, 140), (212, 144, 104), (255, 218, 178), (222, 156, 116)

    def finger(off, color, shrink=0):
        r = rw - shrink
        d.ellipse([cx - r + off, tip_y - 0, cx + r + off, tip_y + 2 * r], fill=color)
        d.rectangle([cx - r + off, tip_y + r, cx + r + off, H], fill=color)

    finger(0, outline)
    finger(0, shade, 3)
    # lit body (offset left) for 3-step shading
    r = rw - 8
    d.ellipse([cx - r - 3, tip_y + 4, cx + r - 6, tip_y + 2 * r + 4], fill=base)
    d.rectangle([cx - r - 3, tip_y + r + 4, cx + r - 6, H], fill=base)
    r2 = rw - 26
    d.ellipse([cx - r2 - 14, tip_y + 14, cx - 10, tip_y + 2 * r2 - 30], fill=hi)
    # fingerprint ridges (concentric arcs around the pad centre)
    pcx, pcy = cx - 4, 250
    for k in range(3, 11):
        rx, ry = 6 * k, 8 * k
        d.arc([pcx - rx, pcy - ry, pcx + rx, pcy + ry], 200, 340, fill=ridge)
        d.arc([pcx - rx, pcy - ry, pcx + rx, pcy + ry], 20, 160, fill=ridge)
    # finger joint creases
    for y in (372, 380, 440):
        d.line([(cx - rw + 12, y), (cx + rw - 12, y)], fill=ridge, width=1)
        d.line([(cx - rw + 16, y + 1), (cx + rw - 18, y + 1)], fill=shade, width=1)
    # soft pixel speckles for pores
    rng = np.random.default_rng(7)
    for _ in range(90):
        x, y = int(rng.integers(cx - 40, cx + 40)), int(rng.integers(150, 360))
        if img.getpixel((x, y)) in (base, hi):
            img.putpixel((x, y), shade)
    img.save(path)


def micro(src, path):
    im = Image.open(src).convert("RGB").resize((W, H), Image.Resampling.NEAREST)
    a = np.array(im).astype(np.int16)
    epi = slice(143, 168)  # thicker, warmer horny layer under the epidermis line
    a[epi, :, 0] = np.clip(a[epi, :, 0] + 6, 0, 255)
    a[epi, :, 1] = np.clip(a[epi, :, 1] - 8, 0, 255)
    out = Image.fromarray(a.astype(np.uint8))
    # fingerprint ridge notches on the surface line
    px = out.load()
    for x in range(0, W, 6):
        for y in range(140, 146):
            if px[x, y][0] > 60 and px[x, y] != (0, 0, 0):
                px[x, y] = (max(0, px[x, y][0] - 40), max(0, px[x, y][1] - 30), max(0, px[x, y][2] - 25))
    out.save(path)


if __name__ == "__main__":
    fd = Path(sys.argv[1]); fd.mkdir(parents=True, exist_ok=True)
    macro(fd / "macro_clean.png")
    micro(sys.argv[2], fd / "micro_clean.png")
