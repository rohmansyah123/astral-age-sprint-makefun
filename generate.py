#!/usr/bin/env python3
"""Astral Age Sprint — procedural generator for the pilot video.

Builds video.mp4 (1080x1920, 60 s, H.264 + AAC) entirely from code:
procedural nebula skies, chrome geometry, glowing sigils and a hooded
traveller silhouette drawn with PIL/numpy, motion via ffmpeg zoompan,
and an original synth-pad soundtrack synthesised with numpy.

No network, no API keys, no borrowed footage/art/music. Run:
    python3 generate.py
Requires: python3 + PIL + numpy + ffmpeg/ffprobe on PATH.
Outputs video.mp4 and audio.wav next to this script.
"""
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

W, H = 1080, 1920
FPS = 30
SHOT_LEN = 7.5            # seconds per shot
N_SHOTS = 8
DURATION = SHOT_LEN * N_SHOTS   # 60 s
HERE = os.path.dirname(os.path.abspath(__file__))
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


# ---------------------------------------------------------------- helpers
def lerp(a, b, t):
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


def vgrad(w, h, top, bottom):
    """Vertical gradient image."""
    top = np.array(top, dtype=np.float32)
    bottom = np.array(bottom, dtype=np.float32)
    t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    arr = top[None, None, :] * (1 - t) + bottom[None, None, :] * t
    arr = np.repeat(np.repeat(arr, w, axis=1), 1, axis=2)
    return Image.fromarray(arr.astype(np.uint8), "RGB")


def screen(base, layer):
    """Screen-blend an RGB/RGBA layer over base."""
    base = base.convert("RGB")
    if layer.mode == "RGBA":
        alpha = np.asarray(layer.split()[3], dtype=np.float32) / 255.0
        lay = np.asarray(layer.convert("RGB"), dtype=np.float32)
    else:
        alpha = np.ones((layer.height, layer.width), dtype=np.float32)
        lay = np.asarray(layer.convert("RGB"), dtype=np.float32)
    b = np.asarray(base, dtype=np.float32)
    out = 255 - (255 - b) * (255 - lay) / 255.0
    out = b * (1 - alpha[..., None]) + out * alpha[..., None]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def add_stars(img, rng, n=420, ymax=None):
    """Scatter stars, a few with a cross sparkle, on an RGB image."""
    ymax = ymax or img.height
    layer = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for _ in range(n):
        x = rng.uniform(0, img.width)
        y = rng.uniform(0, ymax)
        r = rng.choice([1, 1, 1, 2, 2, 3])
        b = int(rng.uniform(140, 255))
        tint = rng.choice([(255, 255, 255), (200, 220, 255),
                           (255, 220, 240), (255, 240, 200)])
        col = (tint[0], tint[1], tint[2], b)
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)
        if r >= 3 and rng.random() < 0.5:  # sparkle cross
            ln = r * 4
            d.line([x - ln, y, x + ln, y], fill=col, width=1)
            d.line([x, y - ln, x, y + ln], fill=col, width=1)
    glow = layer.filter(ImageFilter.GaussianBlur(1.2))
    img.paste(Image.alpha_composite(layer, glow), (0, 0), Image.alpha_composite(layer, glow))
    return img


def nebula_layer(w, h, rng, colors, scale=26, blur=90):
    """Soft cloudy nebula layer: low-res random blobs, upscaled + blurred."""
    sw, sh = max(4, w // scale), max(4, h // scale)
    blobs = rng.random((sh, sw))
    base = Image.fromarray((blobs * 255).astype(np.uint8), "L")
    base = base.resize((w, h), Image.BICUBIC).filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(base, dtype=np.float32) / 255.0
    # map brightness through a 3-stop palette
    c0 = np.array(colors[0], dtype=np.float32)
    c1 = np.array(colors[1], dtype=np.float32)
    c2 = np.array(colors[2], dtype=np.float32)
    t = np.clip(arr * 2, 0, 1)[..., None]
    low = c0[None, None, :] * (1 - t) + c1[None, None, :] * t
    t2 = np.clip(arr * 2 - 1, 0, 1)[..., None]
    out = low * (1 - t2) + c2[None, None, :] * t2
    alpha = (np.clip(arr * 1.6 - 0.08, 0, 1) * 255).astype(np.uint8)
    img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")
    img.putalpha(Image.fromarray(alpha, "L"))
    return img


def nebula_sky(seed, top, bottom, palettes, n_stars=420):
    """Full nebula sky: gradient + 2-3 cloudy layers + stars."""
    rng = np.random.default_rng(seed)
    img = vgrad(W, H, top, bottom)
    for pal in palettes:
        layer = nebula_layer(W, H, rng, pal)
        img = screen(img, layer)
    img = add_stars(img, rng, n=n_stars)
    return img


def sigil_layer(size, color=(140, 240, 255), ring=(255, 180, 240), seed=7):
    """Glowing circular sigil: rings, radial ticks, star polygon, glyphs."""
    rng = np.random.default_rng(seed)
    lay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    c = size // 2
    r_out = size // 2 - 6
    r_mid = int(size * 0.36)
    r_in = int(size * 0.22)
    d.ellipse([c - r_out, c - r_out, c + r_out, c + r_out],
              outline=color + (255,), width=max(3, size // 90))
    d.ellipse([c - r_mid, c - r_mid, c + r_mid, c + r_mid],
              outline=ring + (230,), width=max(2, size // 130))
    d.ellipse([c - r_in, c - r_in, c + r_in, c + r_in],
              outline=color + (200,), width=max(2, size // 130))
    # radial ticks
    for k in range(24):
        a = 2 * math.pi * k / 24
        r1 = r_mid + 4
        r2 = r_out - 4 if k % 2 == 0 else r_mid + int(size * 0.05)
        d.line([c + r1 * math.cos(a), c + r1 * math.sin(a),
                c + r2 * math.cos(a), c + r2 * math.sin(a)],
               fill=color + (220,), width=max(2, size // 160))
    # 8-point star
    pts = []
    for k in range(16):
        a = math.pi * k / 8 - math.pi / 2
        r = r_in if k % 2 == 0 else int(r_in * 0.45)
        pts.append((c + r * math.cos(a), c + r * math.sin(a)))
    d.polygon(pts, outline=(255, 255, 255, 235), width=max(2, size // 140))
    # small glyph diamonds on the outer ring
    for k in range(8):
        a = 2 * math.pi * k / 8 + math.pi / 8
        gx, gy = c + int((r_out + r_mid) / 2 * math.cos(a)), c + int((r_out + r_mid) / 2 * math.sin(a))
        s = size // 55
        d.polygon([(gx, gy - s), (gx + s, gy), (gx, gy + s), (gx - s, gy)],
                  outline=ring + (220,), width=2)
    # centre orb
    d.ellipse([c - r_in // 3, c - r_in // 3, c + r_in // 3, c + r_in // 3],
              fill=(255, 255, 255, 230))
    glow = lay.filter(ImageFilter.GaussianBlur(size // 28))
    return Image.alpha_composite(glow, lay)


def glow_paste(img, layer, xy):
    """Paste an RGBA layer with its own glow baked in."""
    img.paste(layer, xy, layer)
    return img


def traveller_layer(h, rim=(120, 235, 255), cloak=(16, 12, 38), seed=3):
    """Hooded traveller silhouette, ~h px tall, on a transparent layer.

    Cloak flares to the hem, hood with a dark face void, one hand holding
    a small glowing orb, staff optional. Returns RGBA layer sized
    (int(h*0.62), h).
    """
    w = int(h * 0.62)
    lay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    cx = w // 2
    shoulder_y = int(h * 0.20)
    hem_y = h - 4
    sh_w = int(w * 0.30)
    hem_w = int(w * 0.48)
    # cloak body with a slightly wavy hem
    pts = [(cx - sh_w, shoulder_y), (cx + sh_w, shoulder_y),
           (cx + hem_w, hem_y - 14), (cx + int(hem_w * 0.6), hem_y),
           (cx, hem_y - 6), (cx - int(hem_w * 0.6), hem_y),
           (cx - hem_w, hem_y - 14)]
    d.polygon(pts, fill=cloak + (255,))
    # hood: rounded triangle / pointed dome
    hood_r = int(w * 0.21)
    hood_cy = int(h * 0.115)
    d.polygon([(cx - hood_r, hood_cy + hood_r),
               (cx, hood_cy - int(hood_r * 1.25)),
               (cx + hood_r, hood_cy + hood_r)], fill=cloak + (255,))
    d.ellipse([cx - hood_r, hood_cy - hood_r, cx + hood_r, hood_cy + hood_r],
              fill=cloak + (255,))
    # face void: darker opening with two faint star-eyes
    face_r = int(hood_r * 0.62)
    d.ellipse([cx - face_r, hood_cy - int(face_r * 0.7),
               cx + face_r, hood_cy + int(face_r * 0.9)], fill=(2, 2, 10, 255))
    eye_y = hood_cy - int(face_r * 0.1)
    for ex in (-int(face_r * 0.38), int(face_r * 0.38)):
        d.ellipse([cx + ex - 3, eye_y - 3, cx + ex + 3, eye_y + 3],
                  fill=(190, 240, 255, 255))
    # raised arm holding a glowing orb (right side)
    arm_x = cx + int(w * 0.30)
    arm_y = int(h * 0.42)
    d.line([cx + sh_w - 6, shoulder_y + int(h * 0.10), arm_x, arm_y],
           fill=cloak + (255,), width=int(w * 0.09))
    orb_r = int(w * 0.075)
    d.ellipse([arm_x - orb_r, arm_y - orb_r, arm_x + orb_r, arm_y + orb_r],
              fill=(255, 255, 255, 255))
    # rim light on the cloak's left edge (cyan) and right edge (magenta)
    d.line([cx - sh_w, shoulder_y, cx - hem_w, hem_y - 14],
           fill=rim + (235,), width=max(4, w // 30))
    d.line([cx + sh_w, shoulder_y, cx + hem_w, hem_y - 14],
           fill=(255, 140, 220, 200), width=max(3, w // 40))
    d.arc([cx - hood_r - 2, hood_cy - hood_r - 2, cx + 2, hood_cy + hood_r + 2],
          start=110, end=250, fill=rim + (235,), width=max(4, w // 30))
    # orb glow
    glow = Image.new("RGBA", lay.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gr = orb_r * 4
    gd.ellipse([arm_x - gr, arm_y - gr, arm_x + gr, arm_y + gr],
               fill=(150, 230, 255, 90))
    glow = glow.filter(ImageFilter.GaussianBlur(gr // 2))
    return Image.alpha_composite(glow, lay)


def chrome_gradient_mask(size, bands=((235, 245, 255), (120, 130, 160),
                                      (255, 255, 255), (70, 80, 120),
                                      (200, 220, 255), (150, 160, 190))):
    """Vertical metallic gradient image the size of a mask."""
    h = size[1]
    arr = np.zeros((h, size[0], 3), dtype=np.uint8)
    stops = np.linspace(0, 1, len(bands))
    ys = np.linspace(0, 1, h)
    for x in range(3):
        vals = np.interp(ys, stops, [b[x] for b in bands])
        arr[:, :, x] = np.repeat(vals[:, None], size[0], axis=1).astype(np.uint8)
    return Image.fromarray(arr, "RGB")


def chrome_shape(img, mask, tint=(255, 120, 220)):
    """Fill a mask with chrome gradient + nebula tint at the base."""
    grad = chrome_gradient_mask(mask.size)
    chrome = Image.new("RGB", mask.size, (0, 0, 0))
    chrome.paste(grad, (0, 0), mask)
    # tint wash at the bottom
    wash = Image.new("RGBA", mask.size, (0, 0, 0, 0))
    wd = ImageDraw.Draw(wash)
    wd.rectangle([0, mask.size[1] * 0.55, mask.size[0], mask.size[1]],
                 fill=tint + (70,))
    wash = wash.filter(ImageFilter.GaussianBlur(60))
    chrome = Image.alpha_composite(chrome.convert("RGBA"), wash)
    # bright edge highlight
    edge = mask.filter(ImageFilter.MaxFilter(3))
    edge_arr = np.asarray(edge, dtype=np.float32)
    mask_arr = np.asarray(mask, dtype=np.float32)
    hl = np.clip(edge_arr - mask_arr, 0, 255)[..., None]
    base_arr = np.asarray(chrome.convert("RGB"), dtype=np.float32)
    out = np.clip(base_arr + hl * 0.9, 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB")


def pyramid_mask(w, h):
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    d.polygon([(w // 2, 0), (w, h), (0, h)], fill=255)
    return m


def sphere_mask(w, h):
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    d.ellipse([0, 0, w, h], fill=255)
    return m


def grid_floor(img, y0, color=(255, 80, 200), color2=(60, 220, 255)):
    """80s synthwave perspective grid on the lower part of the image."""
    lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    cx = W // 2
    # verticals converging to the horizon centre
    for k in range(-14, 15):
        x_bot = cx + k * 130
        x_top = cx + k * 14
        d.line([x_top, y0, x_bot, H], fill=color + (170,), width=3)
    # horizontals, exponentially spaced
    y = y0
    step = 26
    i = 0
    while y < H:
        a = 200 if i % 2 == 0 else 130
        d.line([0, y, W, y], fill=(color2 if i % 3 == 0 else color) + (a,), width=3)
        step = int(step * 1.28)
        y += step
        i += 1
    glow = lay.filter(ImageFilter.GaussianBlur(4))
    out = Image.alpha_composite(img.convert("RGBA"), glow)
    out = Image.alpha_composite(out, lay)
    return out.convert("RGB")


def draw_text(img, text, cx, y, size, fill=(255, 255, 255), tracking=14,
              font_path=FONT_BOLD, glow_color=None):
    """Centred letterspaced title text, optional glow."""
    font = ImageFont.truetype(font_path, size)
    widths = [font.getbbox(ch)[2] for ch in text]
    total = sum(widths) + tracking * (len(text) - 1)
    x = cx - total // 2
    if glow_color:
        lay = Image.new("RGBA", img.size, (0, 0, 0, 0))
        ld = ImageDraw.Draw(lay)
        xx = x
        for ch, wd in zip(text, widths):
            ld.text((xx, y), ch, font=font, fill=glow_color + (255,))
            xx += wd + tracking
        lay = lay.filter(ImageFilter.GaussianBlur(10))
        img = Image.alpha_composite(img.convert("RGBA"), lay).convert("RGB")
    d = ImageDraw.Draw(img)
    xx = x
    for ch, wd in zip(text, widths):
        d.text((xx, y), ch, font=font, fill=fill)
        xx += wd + tracking
    return img


def draw_subtitle(img, text, cx, y, size=44, fill=(220, 235, 255)):
    font = ImageFont.truetype(FONT_REG, size)
    bbox = font.getbbox(text)
    d = ImageDraw.Draw(img)
    d.text((cx - (bbox[2] - bbox[0]) // 2, y), text, font=font, fill=fill)
    return img


# ---------------------------------------------------------------- shots
def shot1():
    """Opening: traveller on a chrome ridge under a huge sigil, title."""
    img = nebula_sky(11, (8, 4, 40), (40, 8, 70),
                     [((0, 0, 0), (90, 20, 130), (255, 90, 190)),
                      ((0, 0, 0), (10, 60, 110), (60, 220, 255))], n_stars=520)
    # distant chrome ridge
    rng = np.random.default_rng(5)
    ridge = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    rd = ImageDraw.Draw(ridge)
    pts = [(0, H)]
    x = 0
    y = 1560
    while x < W:
        pts.append((x, y))
        x += rng.integers(90, 220)
        y = int(np.clip(y + rng.integers(-90, 90), 1420, 1680))
    pts += [(W, 1620), (W, H)]
    rd.polygon(pts, fill=(24, 18, 52, 255))
    img = Image.alpha_composite(img.convert("RGBA"), ridge).convert("RGB")
    img = grid_floor(img, 1620, color=(255, 80, 200))
    # huge sigil in the sky (below the subtitle so the text stays clear)
    sig = sigil_layer(760, color=(140, 240, 255), ring=(255, 170, 240), seed=11)
    img.paste(sig, (W // 2 - 380, 380), sig)
    # traveller, large, centre-left on the ridge
    tr = traveller_layer(760, rim=(120, 235, 255))
    img.paste(tr, (W // 2 - 235, 1010), tr)
    img = draw_text(img, "ASTRAL AGE", W // 2, 150, 118,
                    fill=(255, 255, 255), glow_color=(140, 220, 255))
    img = draw_subtitle(img, "a one-minute pilot  ·  episode one", W // 2, 300)
    return img


def shot2():
    """Nebula close-up: swirling magenta/teal clouds, chrome pyramid."""
    img = nebula_sky(23, (30, 4, 60), (6, 10, 46),
                     [((0, 0, 0), (140, 30, 120), (255, 110, 190)),
                      ((0, 0, 0), (10, 90, 120), (90, 240, 255)),
                      ((0, 0, 0), (120, 90, 10), (255, 200, 90))],
                     n_stars=620)
    # chrome pyramid floating centre, larger so it reads at still size
    pw, ph = 700, 780
    mask = pyramid_mask(pw, ph)
    pyr = chrome_shape(img, mask, tint=(255, 120, 220))
    img.paste(pyr, (W // 2 - pw // 2, 500), mask)
    # facet line
    d = ImageDraw.Draw(img)
    d.line([W // 2, 500, W // 2, 1280], fill=(255, 255, 255, 255), width=4)
    # small sigil orbiting above
    sig = sigil_layer(340, color=(255, 190, 240), ring=(140, 240, 255), seed=23)
    img.paste(sig, (W - 370, 190), sig)
    img = draw_subtitle(img, "where the sky learned to dream", W // 2, 1650)
    return img


def shot3():
    """Chrome sphere reflecting the nebula, sigil ring orbiting it."""
    img = nebula_sky(37, (10, 6, 52), (60, 10, 70),
                     [((0, 0, 0), (120, 30, 140), (255, 90, 200)),
                      ((0, 0, 0), (20, 70, 120), (80, 230, 255))],
                     n_stars=480)
    img = grid_floor(img, 1500, color=(80, 220, 255), color2=(255, 90, 200))
    # big chrome sphere
    sw = 780
    mask = sphere_mask(sw, sw)
    sph = chrome_shape(img, mask, tint=(90, 220, 255))
    img.paste(sph, (W // 2 - sw // 2, 620), mask)
    # specular highlight
    hl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    hd = ImageDraw.Draw(hl)
    hd.ellipse([W // 2 - 260, 660, W // 2 - 60, 860], fill=(255, 255, 255, 200))
    hl = hl.filter(ImageFilter.GaussianBlur(40))
    img = Image.alpha_composite(img.convert("RGBA"), hl).convert("RGB")
    # orbiting sigil ring tilted (ellipse outline)
    d = ImageDraw.Draw(img)
    d.ellipse([120, 880, 960, 1180], outline=(255, 190, 240, 255), width=8)
    d.ellipse([150, 905, 930, 1155], outline=(140, 240, 255, 200), width=4)
    img = draw_subtitle(img, "the chrome remembers every star", W // 2, 1650)
    return img


def shot4():
    """Crystal cluster: traveller reaches toward a glowing crystal."""
    img = nebula_sky(41, (6, 14, 44), (30, 6, 60),
                     [((0, 0, 0), (60, 20, 130), (180, 110, 255)),
                      ((0, 0, 0), (10, 80, 90), (70, 230, 220))],
                     n_stars=500)
    # crystal cluster: tall faceted shards
    rng = np.random.default_rng(9)
    base_y = 1560
    for cx, cw, ch, hue in [(300, 220, 620, (190, 130, 255)),
                            (540, 300, 900, (140, 230, 255)),
                            (800, 200, 540, (255, 150, 220))]:
        pts = [(cx - cw // 2, base_y), (cx - cw // 4, base_y - ch),
               (cx + cw // 6, base_y - ch - 120), (cx + cw // 2, base_y)]
        lay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        ld = ImageDraw.Draw(lay)
        ld.polygon(pts, fill=hue + (255,))
        lay = lay.filter(ImageFilter.GaussianBlur(1))
        img = Image.alpha_composite(img.convert("RGBA"), lay).convert("RGB")
        # facet highlight
        d = ImageDraw.Draw(img)
        d.line([(cx - cw // 4, base_y - ch), (cx + cw // 6, base_y - ch - 120)],
               fill=(255, 255, 255, 220), width=5)
        d.line([(cx - cw // 4, base_y - ch), (cx - cw // 8, base_y)],
               fill=(255, 255, 255, 160), width=3)
    # glow at crystal tips
    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([380, 380, 700, 700], fill=(150, 220, 255, 110))
    glow = glow.filter(ImageFilter.GaussianBlur(90))
    img = Image.alpha_composite(img.convert("RGBA"), glow).convert("RGB")
    # traveller, clearly in front of the pink crystal, centre-right
    tr = traveller_layer(500, rim=(190, 140, 255))
    img.paste(tr, (690, 1060), tr)
    img = draw_subtitle(img, "the crystals sing in colours", W // 2, 1700)
    return img


def shot5():
    """Sigil portal: traveller walks through concentric glowing rings."""
    img = nebula_sky(53, (4, 6, 44), (50, 8, 60),
                     [((0, 0, 0), (110, 30, 130), (255, 100, 200)),
                      ((0, 0, 0), (20, 60, 110), (70, 220, 255))],
                     n_stars=560)
    img = grid_floor(img, 1560, color=(255, 80, 200))
    # portal: three nested sigils, centre of frame
    for size, y, col in [(980, 380, (140, 240, 255)),
                         (700, 520, (255, 170, 240)),
                         (440, 650, (255, 255, 255))]:
        sig = sigil_layer(size, color=col, ring=(255, 200, 240), seed=53)
        img.paste(sig, (W // 2 - size // 2, y), sig)
    # traveller silhouetted inside the portal, back view, mid-walk
    tr = traveller_layer(560, rim=(255, 200, 240), cloak=(10, 8, 30))
    img.paste(tr, (W // 2 - 174, 980), tr)
    img = draw_subtitle(img, "step through  ·  the age begins", W // 2, 1720)
    return img


def shot6():
    """Chrome monolith on a neon grid horizon under a starfield."""
    img = nebula_sky(67, (6, 4, 40), (8, 16, 60),
                     [((0, 0, 0), (100, 25, 120), (255, 95, 190)),
                      ((0, 0, 0), (10, 70, 100), (60, 210, 255))],
                     n_stars=650)
    img = grid_floor(img, 1420, color=(255, 80, 200), color2=(60, 220, 255))
    # monolith: tall chrome slab
    mw, mh = 340, 980
    mask = Image.new("L", (mw, mh), 255)
    mono = chrome_shape(img, mask, tint=(255, 120, 220))
    img.paste(mono, (W // 2 - mw // 2, 560), mask)
    d = ImageDraw.Draw(img)
    d.line([W // 2 - mw // 2 + 8, 560, W // 2 - mw // 2 + 8, 1540],
           fill=(255, 255, 255, 255), width=5)
    d.line([W // 2 + mw // 2 - 8, 560, W // 2 + mw // 2 - 8, 1540],
           fill=(255, 170, 240, 220), width=4)
    # floating sigil above the monolith
    sig = sigil_layer(340, color=(140, 240, 255), ring=(255, 170, 240), seed=67)
    img.paste(sig, (W // 2 - 170, 180), sig)
    # two small chrome spheres flanking
    for cx in (200, 880):
        m = sphere_mask(150, 150)
        sph = chrome_shape(img, m, tint=(90, 220, 255))
        img.paste(sph, (cx - 75, 1330), m)
    img = draw_subtitle(img, "the monolith hums with old light", W // 2, 1700)
    return img


def shot7():
    """Traveller on a floating chrome platform at nebula sunset."""
    img = nebula_sky(71, (50, 10, 60), (10, 30, 70),
                     [((0, 0, 0), (150, 40, 90), (255, 140, 120)),
                      ((0, 0, 0), (60, 20, 120), (200, 120, 255)),
                      ((0, 0, 0), (20, 90, 110), (90, 240, 255))],
                     n_stars=540)
    # low sun: glowing disc on the horizon, half sunk behind the platform
    sun = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    sd = ImageDraw.Draw(sun)
    sd.ellipse([W // 2 - 220, 1180, W // 2 + 220, 1620], fill=(255, 190, 140, 255))
    sd.ellipse([W // 2 - 120, 1280, W // 2 + 120, 1520], fill=(255, 240, 210, 255))
    sun = sun.filter(ImageFilter.GaussianBlur(28))
    img = Image.alpha_composite(img.convert("RGBA"), sun).convert("RGB")
    # floating chrome platform (ellipse disc with a metallic gradient)
    plat_mask = Image.new("L", (800, 200), 0)
    pd = ImageDraw.Draw(plat_mask)
    pd.ellipse([0, 0, 800, 200], fill=255)
    plat = chrome_shape(img, plat_mask, tint=(255, 180, 140))
    img.paste(plat, (140, 1420), plat_mask)
    d = ImageDraw.Draw(img)
    d.ellipse([140, 1420, 940, 1620], outline=(255, 255, 255, 220), width=4)
    # constellation lines above
    rng = np.random.default_rng(71)
    pts = [(rng.uniform(150, 930), rng.uniform(250, 800)) for _ in range(7)]
    d = ImageDraw.Draw(img)
    for a, b in zip(pts, pts[1:]):
        d.line([a, b], fill=(180, 230, 255, 220), width=3)
    for p in pts:
        d.ellipse([p[0] - 7, p[1] - 7, p[0] + 7, p[1] + 7],
                  fill=(255, 255, 255, 255))
    # traveller standing on the platform, back to viewer
    tr = traveller_layer(600, rim=(255, 200, 160))
    img.paste(tr, (W // 2 - 186, 860), tr)
    img = draw_subtitle(img, "every star is a door", W // 2, 1720)
    return img


def shot8():
    """Finale: traveller returns, facing the great sigil — title card."""
    img = nebula_sky(83, (8, 4, 44), (44, 8, 66),
                     [((0, 0, 0), (100, 25, 135), (255, 100, 200)),
                      ((0, 0, 0), (15, 65, 115), (70, 230, 255))],
                     n_stars=560)
    img = grid_floor(img, 1620, color=(255, 80, 200))
    # the great sigil, biggest in the video
    sig = sigil_layer(900, color=(150, 240, 255), ring=(255, 175, 240), seed=83)
    img.paste(sig, (W // 2 - 450, 330), sig)
    # traveller, large, centre, facing the sigil
    tr = traveller_layer(780, rim=(150, 240, 255))
    img.paste(tr, (W // 2 - 242, 990), tr)
    img = draw_text(img, "ASTRAL AGE", W // 2, 130, 112,
                    fill=(255, 255, 255), glow_color=(150, 230, 255))
    img = draw_subtitle(img, "the traveller remembers  ·  episode one", W // 2, 262)
    return img


SHOTS = [shot1, shot2, shot3, shot4, shot5, shot6, shot7, shot8]


# ---------------------------------------------------------------- audio
def synth_pad(path, duration=DURATION, sr=44100):
    """Original 80s New Age synth pad: slow chord washes + sparkle arp.

    Chord progression (15 s each): Am9 - Fmaj7 - Cmaj9 - Em7.
    Pad = detuned sine stacks with slow attack/release; sparkle = soft
    pentatonic sine notes with a simple feedback echo. No samples.
    """
    t = np.arange(int(sr * duration), dtype=np.float32) / sr
    out = np.zeros_like(t)
    # chord roots as MIDI-ish frequencies (Hz)
    chords = [
        [110.00, 164.81, 196.00, 246.94, 293.66],   # A2 E3 G3 B3 D4 (Am9)
        [87.31, 174.61, 220.00, 261.63, 329.63],   # F2 F3 A3 C4 E4 (Fmaj7)
        [130.81, 196.00, 246.94, 293.66, 369.99],  # C3 G3 B3 D4 F#4 (Cmaj9)
        [82.41, 164.81, 207.65, 246.94, 311.13],   # E2 E3 G#3 B3 D#4 (Em7)
    ]
    seg = duration / len(chords)
    for ci, chord in enumerate(chords):
        start = int(ci * seg * sr)
        end = int(min((ci + 1) * seg, duration) * sr)
        tt = t[start:end]
        # slow attack (3 s) and release (3 s) envelope
        env = np.ones_like(tt)
        a = int(3 * sr)
        r = int(3 * sr)
        env[:a] = np.linspace(0, 1, a) ** 2
        env[-r:] = np.linspace(1, 0, r) ** 2
        # gentle swell LFO
        env *= 0.85 + 0.15 * np.sin(2 * np.pi * 0.07 * tt + ci)
        sig = np.zeros_like(tt)
        for f in chord:
            for det in (-1.5, 0.0, 1.5):  # detuned trio per note
                sig += np.sin(2 * np.pi * (f + det * 0.4) * tt)
            sig += 0.35 * np.sin(2 * np.pi * f * 2 * tt)  # soft octave
        sig /= (len(chord) * 3.4)
        out[start:end] += sig * env * 0.5
    # sparkle arpeggio: quiet pentatonic sines, one note every ~0.9 s
    scale = [440.00, 523.25, 587.33, 659.25, 783.99, 880.00, 1046.50]
    rng = np.random.default_rng(2026)
    note_len = int(1.6 * sr)
    for ni in range(int(duration / 0.9)):
        f = scale[rng.integers(0, len(scale))] * rng.choice([1.0, 1.0, 2.0])
        s0 = int(ni * 0.9 * sr)
        s1 = min(s0 + note_len, len(t))
        tt = t[s0:s1]
        env = np.exp(-3.0 * (tt - tt[0]) / 1.6)
        out[s0:s1] += 0.10 * np.sin(2 * np.pi * f * tt) * env
        # echo repeat 0.45 s later, quieter
        e0 = s0 + int(0.45 * sr)
        e1 = min(e0 + note_len, len(t))
        if e1 > e0:
            te = t[e0:e1]
            out[e0:e1] += 0.045 * np.sin(2 * np.pi * f * te) * np.exp(-3.0 * (te - te[0]) / 1.6)
    # soft sub bass following the roots
    roots = [55.00, 43.65, 65.41, 41.20]
    for ci, f in enumerate(roots):
        start = int(ci * seg * sr)
        end = int(min((ci + 1) * seg, duration) * sr)
        tt = t[start:end]
        out[start:end] += 0.16 * np.sin(2 * np.pi * f * tt)
    # fade in/out the whole mix, normalise, write stereo WAV
    fade = int(1.5 * sr)
    out[:fade] *= np.linspace(0, 1, fade)
    out[-fade:] *= np.linspace(1, 0, fade)
    peak = np.max(np.abs(out))
    out = out / peak * 0.85
    stereo = np.stack([out, out], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return path


# ---------------------------------------------------------------- assembly
def run(cmd, **kw):
    print("+", " ".join(cmd))
    subprocess.run(cmd, check=True, **kw)


def build_video():
    os.makedirs(HERE, exist_ok=True)
    stills = []
    for i, fn in enumerate(SHOTS):
        img = fn()
        p = os.path.join(HERE, f"shot-{i}.png")
        img.save(p)
        stills.append(p)
        print(f"shot {i}: {p}")
    # audio
    wav = os.path.join(HERE, "audio.wav")
    synth_pad(wav)
    print("audio:", wav, os.path.getsize(wav), "bytes")
    # per-shot clips: slow zoompan Ken Burns
    clips = []
    frames = int(SHOT_LEN * FPS)
    for i, p in enumerate(stills):
        c = os.path.join(HERE, f"clip-{i}.mp4")
        run(["ffmpeg", "-v", "error", "-y", "-loop", "1", "-i", p,
             "-vf", f"zoompan=z='1+0.10*on/{frames}':x='iw/2-(iw/zoom/2)':"
                    f"y='ih/2-(ih/zoom/2)':d={frames}:s={W}x{H}:fps={FPS}",
             "-t", str(SHOT_LEN), "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-preset", "medium", c])
        clips.append(c)
    # concat + audio
    lst = os.path.join(HERE, "concat.txt")
    with open(lst, "w") as f:
        for c in clips:
            f.write(f"file '{c}'\n")
    out = os.path.join(HERE, "video.mp4")
    run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0",
         "-i", lst, "-i", wav,
         "-map", "0:v", "-map", "1:a",
         "-c:v", "libx264", "-crf", "26", "-preset", "slow",
         "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
         "-shortest", "-movflags", "+faststart", out])
    print("video:", out, os.path.getsize(out), "bytes")
    return out


def main():
    build_video()


if __name__ == "__main__":
    main()
