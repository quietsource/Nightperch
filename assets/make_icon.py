"""Generates the Nightperch app icon (a bird on a perch against a dithered moon, on a dark squircle). Run with PYTHONPATH=.tools/pylib."""
import math, sys
from PIL import Image, ImageDraw, ImageFilter
S = 1024
BAYER = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]

def lerp(a, b, t): return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))

# The mark, in coordinates from -1 to 1. src/art.rs draws the same shapes.
MOON_V, MOON_R = -0.05, 0.84

def inside(u, v, pts):
    hit = False
    for k in range(len(pts)):
        (x1, y1), (x2, y2) = pts[k], pts[k - 1]
        if (y1 > v) != (y2 > v) and u < (x2 - x1) * (v - y1) / (y2 - y1) + x1: hit = not hit
    return hit

def perch(u, v): return abs(v - 0.50) < 0.045 and abs(u) < 0.96

def bird(u, v):
    c, s = math.cos(math.radians(-32)), math.sin(math.radians(-32))
    du, dv = u + 0.04, v - 0.15
    body = ((du * c + dv * s) / 0.39) ** 2 + ((-du * s + dv * c) / 0.24) ** 2 < 1
    head = math.hypot(u - 0.23, v + 0.13) < 0.18
    beak = inside(u, v, [(0.34, -0.25), (0.66, -0.09), (0.36, -0.02)])
    tail = inside(u, v, [(-0.18, 0.10), (-0.66, 0.70), (-0.50, 0.74), (-0.02, 0.34)])
    legs = 0.33 < v < 0.50 and (-0.01 < u < 0.06 or 0.13 < u < 0.20)
    return body or head or beak or tail or legs

def eye(u, v): return math.hypot(u - 0.27, v + 0.16) < 0.04

def master():
    img = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    # squircle background with a soft vertical gradient
    bg = Image.new("RGBA", (S, S))
    px = bg.load()
    top, bot = (27, 32, 44), (11, 13, 18)
    for y in range(S):
        c = lerp(top, bot, y / S)
        for x in range(S): px[x, y] = (*c, 255)
    mask = Image.new("L", (S, S), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, S - 1, S - 1], radius=int(S * 0.225), fill=255)
    img.paste(bg, (0, 0), mask)
    # faint inner border for depth
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([3, 3, S - 4, S - 4], radius=int(S * 0.222), outline=(255, 255, 255, 26), width=3)

    N = 56
    cell = S * 0.80 / N
    ox = oy = (S - N * cell) / 2
    glow = Image.new("RGBA", (S, S), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    dots = []
    for j in range(N):
        for i in range(N):
            u, v = (i + 0.5) / N * 2 - 1, (j + 0.5) / N * 2 - 1
            r = math.hypot(u, v - MOON_V) / MOON_R
            if eye(u, v): val, kind = 1.0, "eye"
            elif bird(u, v): continue
            elif perch(u, v):
                if r < 1: continue
                val, kind = 0.62, "perch"
            elif r < 1:
                z = math.sqrt(max(0.0, 1 - r * r))
                light = max(0.0, (-0.45 * u - 0.5 * (v - MOON_V)) / MOON_R + 0.72 * z)
                val, kind = 0.62 + 0.38 * light, "moon"
            else: continue
            if val <= (BAYER[j % 4][i % 4] + 0.5) / 16 * 0.92: continue
            size = cell * (0.58 + 0.36 * min(1.0, val))
            col = lerp((96, 116, 168), (232, 240, 255), min(1.0, val))
            x0, y0 = ox + (i + 0.5) * cell - size / 2, oy + (j + 0.5) * cell - size / 2
            dots.append((x0, y0, size, col, kind))
    for x0, y0, size, col, kind in dots:
        if kind == "moon": gd.rectangle([x0 - 4, y0 - 4, x0 + size + 4, y0 + size + 4], fill=(*col, 30))
    glow = glow.filter(ImageFilter.GaussianBlur(S * 0.012))
    img = Image.alpha_composite(img, glow)
    d = ImageDraw.Draw(img)
    for x0, y0, size, col, kind in dots:
        d.rectangle([x0, y0, x0 + size, y0 + size], fill=(*col, 255))
    # clip everything to the squircle
    out = Image.new("RGBA", (S, S), (0, 0, 0, 0)); out.paste(img, (0, 0), mask)
    return out

m = master()
m.resize((512, 512), Image.LANCZOS).save("assets/nightperch.png")
m.resize((256, 256), Image.LANCZOS).save("assets/nightperch-256.png")
sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
m.save("assets/nightperch.ico", sizes=sizes)
print("icon written")
