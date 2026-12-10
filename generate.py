#!/usr/bin/env python3
"""Astral Age Sprint — pilot video generator.

Renders a 60 s vertical (1080x1920) 80s New Age space-magic-fantasy video
entirely from code: numpy/PIL-drawn nebulae, chrome geometry, glowing sigils
and a hooded traveller, plus a synthesized synth-pad soundtrack.
Frames are rendered one at a time and streamed to ffmpeg (low memory).

Usage:
    python3 generate.py            # render video.mp4 + audio.wav
    python3 generate.py --stills   # write 8 sample frames to /tmp/stills/
"""
import math
import os
import subprocess
import sys
import wave

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter

W, H = 1080, 1920
FPS = 12
DUR = 60.0
NFRAMES = int(FPS * DUR)
SHOTS = 8
SHOT_LEN = DUR / SHOTS          # 7.5 s per shot
SR = 44100
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "video.mp4")
AUDIO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "audio.wav")

# ---------------------------------------------------------------- helpers

def lerp(a, b, t):
    return a + (b - a) * t


def lerp3(c1, c2, t):
    return tuple(lerp(a, b, t) for a, b in zip(c1, c2))


def smooth_field(rng, scales=((13, 24, 0.55), (27, 48, 0.30), (54, 96, 0.15))):
    """Smooth pseudo-noise field in [0, 1], shape (H, W) float32."""
    acc = np.zeros((H, W), dtype=np.float32)
    for sw, sh, wt in scales:
        small = (rng.random((sh, sw)) * 255).astype(np.uint8)
        big = np.asarray(
            Image.fromarray(small).resize((W, H), Image.BICUBIC), dtype=np.float32
        ) / 255.0
        acc += wt * big
    acc /= acc.max()
    return acc


def blob_field(rng, blobs):
    """Soft gaussian blobs on a low-res grid, upscaled to (H, W)."""
    sw, sh = 135, 240
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    acc = np.zeros((sh, sw), dtype=np.float32)
    for (bx, by, r, amp) in blobs:
        acc += amp * np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2 * r * r))
    acc /= max(acc.max(), 1e-6)
    return np.asarray(
        Image.fromarray((acc * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC),
        dtype=np.float32,
    ) / 255.0


def nebula(seed, stops, layers, blobs):
    """Airbrushed nebula background.

    stops: [(pos, (r,g,b)), ...] vertical gradient.
    layers: [(tint_rgb, weight), ...] smooth-field colour washes.
    blobs: [(x, y, r, amp), ...] in low-res grid coords (135x240).
    Returns uint8 (H, W, 3).
    """
    rng = np.random.default_rng(seed)
    ys = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    base = np.zeros((H, W, 3), dtype=np.float32)
    for i in range(len(stops) - 1):
        p0, c0 = stops[i]
        p1, c1 = stops[i + 1]
        m = (ys >= p0) & (ys <= p1)
        t = np.clip((ys - p0) / max(p1 - p0, 1e-6), 0, 1)
        col = np.array(lerp3(c0, c1, 0.0), dtype=np.float32)
        for ch in range(3):
            base[..., ch] = np.where(
                m, lerp(c0[ch], c1[ch], t), base[..., ch]
            )
    img = base
    for tint, weight in layers:
        f = smooth_field(rng)
        img = img + weight * f[..., None] * np.array(tint, dtype=np.float32)[None, None, :]
    if blobs:
        bf = blob_field(rng, blobs)
        img = img + 0.30 * bf[..., None] * np.array((255, 170, 220), dtype=np.float32)[None, None, :]
    return np.clip(img, 0, 255).astype(np.uint8)


def radial_glow(size, color, power=2.0):
    """Soft round glow sprite, RGBA PIL image."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size / 2.0
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (size / 2.0)
    a = np.clip(1.0 - r, 0, 1) ** power
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[..., 0], arr[..., 1], arr[..., 2] = color
    arr[..., 3] = (a * 255).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


def planet_sprite(size, c_top, c_bot, band_col, ring_col):
    """Ringed planet sprite, RGBA PIL image (disc + tilted ring)."""
    s = size
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float32)
    cx = cy = s / 2.0
    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (s / 2.0)
    disc = (r <= 1.0).astype(np.float32)
    # vertical gradient + horizontal bands + terminator shadow
    gy = np.clip((yy / s), 0, 1)
    bands = 0.5 + 0.5 * np.sin(gy * 28.0 + 1.3 * np.sin(gy * 9.0))
    shade = np.clip(1.0 - 0.55 * np.clip((xx - cx) / (s / 2.0), 0, 1), 0, 1)
    col = np.zeros((s, s, 3), dtype=np.float32)
    for ch in range(3):
        g = lerp(c_top[ch], c_bot[ch], gy)
        col[..., ch] = g * (0.82 + 0.18 * bands) * shade
    img = Image.fromarray(np.clip(col, 0, 255).astype(np.uint8), "RGB").convert("RGBA")
    alpha = Image.fromarray((disc * 255).astype(np.uint8), "L")
    img.putalpha(alpha)
    # ring on a bigger canvas, tilted
    big = Image.new("RGBA", (int(s * 1.9), int(s * 1.9)), (0, 0, 0, 0))
    bd = ImageDraw.Draw(big)
    ox = (big.width - s) // 2
    oy = (big.height - s) // 2
    bd.ellipse([ox - s * 0.28, oy + s * 0.28, ox + s * 1.28, oy + s * 0.72],
               outline=ring_col + (255,), width=max(5, s // 36))
    bd.ellipse([ox - s * 0.20, oy + s * 0.33, ox + s * 1.20, oy + s * 0.67],
               outline=ring_col + (170,), width=max(3, s // 60))
    big = big.rotate(-18, resample=Image.BICUBIC, center=(big.width // 2, big.height // 2))
    out = Image.new("RGBA", big.size, (0, 0, 0, 0))
    out.alpha_composite(big)
    out.alpha_composite(img, (ox, oy))
    return out


def galaxy_sprite(size, seed):
    """Spiral galaxy disc, RGBA PIL image."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cx = cy = size / 2.0
    dx, dy = xx - cx, yy - cy
    r = np.sqrt(dx * dx + dy * dy) / (size / 2.0)
    th = np.arctan2(dy, dx)
    arms = 0.5 + 0.5 * np.sin(2.0 * th + 5.0 * r + 0.8 * np.sin(3.0 * th))
    core = np.exp(-(r ** 2) / 0.08)
    bright = np.clip(core * 0.9 + arms * np.exp(-r * 2.2) * 0.65, 0, 1)
    bright *= (r <= 1.0)
    # violet edge -> white core
    col = np.zeros((size, size, 3), dtype=np.float32)
    col[..., 0] = lerp(150, 255, bright)
    col[..., 1] = lerp(90, 240, bright)
    col[..., 2] = lerp(255, 255, bright)
    # sprinkle stars
    stars = (rng.random((size, size)) > 0.997).astype(np.float32) * (r <= 1.0)
    col += stars[..., None] * 120.0
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[..., :3] = np.clip(col, 0, 255).astype(np.uint8)
    arr[..., 3] = (np.clip(bright, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(arr, "RGBA")


CHROME_STOPS = [
    (0.00, (24, 32, 64)),
    (0.30, (150, 175, 220)),
    (0.48, (255, 255, 255)),
    (0.62, (120, 145, 200)),
    (0.80, (70, 90, 140)),
    (1.00, (16, 20, 44)),
]


def chrome_color(g):
    """Metallic gradient colour for gradient position g in [0,1]."""
    for i in range(len(CHROME_STOPS) - 1):
        p0, c0 = CHROME_STOPS[i]
        p1, c1 = CHROME_STOPS[i + 1]
        if g <= p1:
            return lerp3(c0, c1, (g - p0) / max(p1 - p0, 1e-6))
    return CHROME_STOPS[-1][1]


def chrome_poly(f, pts, axis="x"):
    """Paint a polygon on float frame f with a metallic gradient."""
    mask_img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask_img).polygon(pts, fill=255)
    mask = np.asarray(mask_img) > 0
    if axis == "x":
        g = np.tile(np.linspace(0, 1, W, dtype=np.float32)[None, :], (H, 1))
    else:
        g = np.tile(np.linspace(0, 1, H, dtype=np.float32)[:, None], (1, W))
    lut = np.array([chrome_color(v) for v in np.linspace(0, 1, 256)], dtype=np.float32)
    idx = np.clip((g * 255).astype(np.int32), 0, 255)
    grad = lut[idx]
    f[mask] = grad[mask]
    return mask


def draw_sigil(d, cx, cy, r, rot, col, width=5):
    """Glowing rune circle: rings, radial ticks, rune dashes, inner star."""
    d.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=width)
    d.ellipse([cx - r * 0.74, cy - r * 0.74, cx + r * 0.74, cy + r * 0.74],
              outline=col, width=max(2, width - 2))
    d.ellipse([cx - r * 0.45, cy - r * 0.45, cx + r * 0.45, cy + r * 0.45],
              outline=col, width=max(2, width - 3))
    for k in range(12):
        a = math.radians(rot + k * 30)
        x0, y0 = cx + math.cos(a) * r * 0.80, cy + math.sin(a) * r * 0.80
        x1, y1 = cx + math.cos(a) * r * 0.97, cy + math.sin(a) * r * 0.97
        d.line([x0, y0, x1, y1], fill=col, width=max(2, width - 2))
    for k in range(8):
        a = math.radians(rot * 1.7 + k * 45 + 12)
        x0, y0 = cx + math.cos(a) * r * 0.58, cy + math.sin(a) * r * 0.58
        x1, y1 = cx + math.cos(a + 0.22) * r * 0.58, cy + math.sin(a + 0.22) * r * 0.58
        d.line([x0, y0, x1, y1], fill=col, width=max(2, width - 2))
    pts = []
    for k in range(10):
        rr = r * 0.42 if k % 2 == 0 else r * 0.18
        a = math.radians(rot - 90 + k * 36)
        pts.append((cx + math.cos(a) * rr, cy + math.sin(a) * rr))
    d.polygon(pts, outline=col)


def draw_traveller(d, cx, ground_y, s, rim, pose="down", staff=True, glow_fill=None):
    """Hooded traveller silhouette, back to camera. s = height in px.

    glow_fill: when given, draw the whole silhouette in that colour (for the
    blurred glow layer) and skip rim light and staff.
    """
    body_col = glow_fill if glow_fill is not None else (8, 8, 20, 255)
    hw = s * 0.30                      # half width at hem
    sh_y = ground_y - s                # shoulder line
    head_r = s * 0.085
    hood_cy = ground_y - s * 0.93
    # cloak body
    body = [
        (cx - s * 0.13, sh_y),
        (cx + s * 0.13, sh_y),
        (cx + hw * 0.92, ground_y - s * 0.06),
        (cx + hw, ground_y),
        (cx - hw, ground_y),
        (cx - hw * 0.92, ground_y - s * 0.06),
    ]
    d.polygon(body, fill=body_col)
    # hood: circle + pointed tip
    d.ellipse([cx - head_r, hood_cy - head_r, cx + head_r, hood_cy + head_r],
              fill=body_col)
    d.polygon([(cx - head_r * 0.95, hood_cy - head_r * 0.2),
               (cx + head_r * 0.95, hood_cy - head_r * 0.2),
               (cx + head_r * 0.15, hood_cy - head_r * 2.1)],
              fill=body_col)
    if glow_fill is not None:
        return
    # rim light on the cloak edge facing the sky
    d.line([(cx - s * 0.13, sh_y), (cx - hw * 0.92, ground_y - s * 0.06),
            (cx - hw, ground_y)], fill=rim + (220,), width=4)
    d.arc([cx - head_r, hood_cy - head_r, cx + head_r, hood_cy + head_r],
          start=200, end=340, fill=rim + (220,), width=4)
    if pose == "raise":
        # right arm raised, holding a small orb
        d.line([(cx + s * 0.10, sh_y + s * 0.06),
                (cx + s * 0.34, sh_y - s * 0.22)], fill=(8, 8, 20, 255), width=int(s * 0.05))
        d.ellipse([cx + s * 0.34 - s * 0.045, sh_y - s * 0.22 - s * 0.045,
                   cx + s * 0.34 + s * 0.045, sh_y - s * 0.22 + s * 0.045],
                  fill=(255, 240, 200, 255))
    elif pose == "both":
        for sgn in (-1, 1):
            d.line([(cx + sgn * s * 0.10, sh_y + s * 0.06),
                    (cx + sgn * s * 0.38, sh_y - s * 0.30)],
                   fill=(8, 8, 20, 255), width=int(s * 0.05))
    if staff:
        sx = cx - s * 0.24
        d.line([(sx, ground_y), (sx, ground_y - s * 1.02)], fill=(30, 26, 48, 255),
               width=max(4, int(s * 0.02)))
        d.ellipse([sx - s * 0.035, ground_y - s * 1.09, sx + s * 0.035,
                   ground_y - s * 1.02], fill=(190, 240, 255, 255))


# vignette mask (float32 (H, W, 1))
_yy, _xx = np.mgrid[0:H, 0:W].astype(np.float32)
_dx = (_xx - W / 2) / (W / 2)
_dy = (_yy - H / 2) / (H / 2)
_dist = np.sqrt(_dx ** 2 + _dy ** 2)
VIG = (1.0 - 0.32 * np.clip((_dist - 0.55) / 0.75, 0, 1) ** 2).astype(np.float32)[..., None]
del _yy, _xx, _dx, _dy, _dist

# ---------------------------------------------------------------- shot state
# Each shot lazily builds: background (uint8), stars, wisp field, sprites.
_STATE = {}


def get_state(shot):
    if shot in _STATE:
        return _STATE[shot]
    rng = np.random.default_rng(1000 + shot)
    st = {}
    if shot == 0:      # ridge under a ringed planet, violet/magenta
        st["bg"] = nebula(
            11,
            [(0.0, (10, 12, 46)), (0.45, (58, 30, 92)), (0.75, (150, 60, 110)),
             (1.0, (40, 16, 54))],
            [((255, 120, 200), 0.55), ((120, 90, 255), 0.35)],
            [(40, 60, 26, 1.0), (95, 40, 20, 0.8), (70, 110, 30, 0.7)],
        )
        st["planet"] = planet_sprite(460, (255, 170, 140), (190, 80, 120),
                                     (255, 200, 160), (255, 210, 190))
        st["wisp_col"] = (255, 140, 200)
    elif shot == 1:    # sigil ignites, teal/indigo
        st["bg"] = nebula(
            22,
            [(0.0, (4, 26, 44)), (0.5, (24, 40, 96)), (0.8, (90, 50, 130)),
             (1.0, (30, 14, 50))],
            [((80, 220, 255), 0.5), ((200, 110, 255), 0.35)],
            [(60, 50, 24, 1.0), (100, 90, 28, 0.8)],
        )
        st["wisp_col"] = (120, 220, 255)
    elif shot == 2:    # crystal spires, magenta/teal
        st["bg"] = nebula(
            33,
            [(0.0, (40, 10, 60)), (0.45, (90, 30, 100)), (0.7, (20, 80, 100)),
             (1.0, (16, 20, 48))],
            [((255, 90, 190), 0.5), ((60, 220, 230), 0.45)],
            [(50, 45, 26, 1.0), (105, 70, 22, 0.9), (75, 120, 26, 0.6)],
        )
        st["wisp_col"] = (90, 230, 230)
    elif shot == 3:    # stargate, deep violet
        st["bg"] = nebula(
            44,
            [(0.0, (8, 8, 40)), (0.5, (40, 20, 90)), (0.8, (120, 50, 140)),
             (1.0, (26, 12, 46))],
            [((160, 110, 255), 0.5), ((90, 200, 255), 0.3)],
            [(70, 60, 28, 1.0), (100, 130, 24, 0.7)],
        )
        st["galaxy"] = galaxy_sprite(620, 7)
        st["wisp_col"] = (170, 130, 255)
    elif shot == 4:    # light tunnel, violet/cyan
        st["bg"] = nebula(
            55,
            [(0.0, (12, 6, 44)), (0.5, (50, 24, 110)), (1.0, (10, 30, 60))],
            [((190, 100, 255), 0.55), ((80, 220, 255), 0.4)],
            [(70, 100, 30, 1.0)],
        )
        st["wisp_col"] = (150, 200, 255)
    elif shot == 5:    # floating isles, dusk pink/indigo
        st["bg"] = nebula(
            66,
            [(0.0, (30, 20, 70)), (0.45, (140, 70, 130)), (0.7, (60, 60, 120)),
             (1.0, (20, 26, 60))],
            [((255, 150, 200), 0.5), ((120, 200, 255), 0.35)],
            [(45, 55, 26, 1.0), (100, 45, 22, 0.9), (80, 120, 30, 0.7)],
        )
        st["wisp_col"] = (255, 170, 210)
    elif shot == 6:    # star mandala, gold/violet
        st["bg"] = nebula(
            77,
            [(0.0, (20, 14, 54)), (0.5, (80, 40, 110)), (0.8, (150, 90, 60)),
             (1.0, (36, 20, 52))],
            [((255, 200, 120), 0.5), ((180, 120, 255), 0.35)],
            [(70, 50, 26, 1.0), (100, 110, 24, 0.8)],
        )
        st["wisp_col"] = (255, 200, 130)
    else:              # the return, dawn rose/gold
        st["bg"] = nebula(
            88,
            [(0.0, (16, 16, 52)), (0.45, (90, 40, 100)), (0.72, (220, 110, 90)),
             (1.0, (50, 22, 56))],
            [((255, 150, 120), 0.55), ((255, 210, 150), 0.4)],
            [(60, 55, 26, 1.0), (100, 80, 24, 0.8), (80, 130, 28, 0.6)],
        )
        st["planet"] = planet_sprite(300, (255, 190, 150), (200, 100, 130),
                                     (255, 210, 170), (255, 220, 200))
        st["wisp_col"] = (255, 180, 130)
    # stars: positions, magnitude, twinkle phase/freq, tint
    n = 520
    st["sx"] = rng.integers(0, W, n)
    st["sy"] = rng.integers(0, int(H * 0.72), n)
    st["smag"] = rng.uniform(0.25, 1.0, n).astype(np.float32)
    st["sph"] = rng.uniform(0, 2 * math.pi, n).astype(np.float32)
    st["sfr"] = rng.uniform(0.15, 0.9, n).astype(np.float32)
    st["scol"] = rng.choice(
        [np.array((255, 255, 255), np.float32),
         np.array((170, 230, 255), np.float32),
         np.array((255, 200, 230), np.float32)], n)
    st["wisp"] = smooth_field(np.random.default_rng(500 + shot),
                              scales=((18, 32, 0.7), (36, 64, 0.3)))
    _STATE[shot] = st
    return st


def add_stars(f, st, t):
    b = st["smag"] * (0.62 + 0.38 * np.sin(2 * math.pi * st["sfr"] * t + st["sph"]))
    cols = st["scol"] * b[:, None] * 200.0
    np.add.at(f, (st["sy"], st["sx"]), cols)
    big = st["smag"] > 0.92
    if big.any():
        np.add.at(f, (np.clip(st["sy"][big] + 1, 0, H - 1), st["sx"][big]),
                  cols[big] * 0.5)
        np.add.at(f, (st["sy"][big], np.clip(st["sx"][big] + 1, 0, W - 1)),
                  cols[big] * 0.5)


def add_wisp(f, st, t):
    shift = int(t * 26)
    w = np.roll(st["wisp"], shift, axis=1)
    wimg = Image.fromarray((w * 255).astype(np.uint8)).resize((W, H), Image.BICUBIC)
    warr = np.asarray(wimg, dtype=np.float32) / 255.0
    tint = np.array(st["wisp_col"], dtype=np.float32)
    f += (warr * 0.14)[..., None] * tint[None, None, :]


def ridge(f, y_top, y_bot, col=(10, 10, 26)):
    """Dark chrome-edged ridge across the lower frame."""
    pts = [(0, H), (0, y_top + 60), (W * 0.25, y_top - 30), (W * 0.55, y_top + 20),
           (W * 0.8, y_top - 50), (W, y_top + 40), (W, H)]
    mask_img = Image.new("L", (W, H), 0)
    ImageDraw.Draw(mask_img).polygon(pts, fill=255)
    mask = np.asarray(mask_img) > 0
    f[mask] = np.array(col, dtype=np.float32)
    return pts[1:-1]  # top edge, for the chrome rim line


def glow_dot(gl, cx, cy, r, col, alpha=255):
    gl.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col + (alpha,))


# ---------------------------------------------------------------- shots
# Shot functions receive (state, float frame f, crisp RGBA overlay image,
# glow RGBA overlay image). They draw with ImageDraw on the overlays and
# may paint chrome directly onto f. _T is the global time in seconds.

_T = 0.0


def shot0(st, f, ov_img, gl_img):
    # Ridge + ringed planet + traveller, opening grabber.
    ov, gl = ImageDraw.Draw(ov_img), ImageDraw.Draw(gl_img)
    edge = ridge(f, 1560, H)
    pl = st["planet"]
    bob = int(6 * math.sin(2 * math.pi * 0.08 * _T))
    ov_img.alpha_composite(pl, (186, 140 + bob))
    glow_dot(gl, 623, 577 + bob, 260, (255, 150, 180), 70)
    glow_dot(gl, 623, 577 + bob, 150, (255, 200, 170), 90)
    ov.line(edge, fill=(200, 220, 255, 200), width=4)
    trav_x = W // 2
    draw_traveller(ov, trav_x, 1690, 470, (255, 150, 200), pose="down", staff=True)
    draw_traveller(gl, trav_x, 1690, 470, (255, 150, 200), pose="down", staff=False,
                   glow_fill=(255, 150, 200, 160))


def shot1(st, f, ov_img, gl_img):
    # Traveller raises hand; a sigil ignites above.
    ov, gl = ImageDraw.Draw(ov_img), ImageDraw.Draw(gl_img)
    edge = ridge(f, 1620, H)
    cx, cy = W // 2, 640
    grow = min(1.0, _T / SHOT_LEN * 2.2)
    r = int(lerp(60, 300, grow))
    a = int(lerp(40, 235, grow))
    glow_dot(gl, cx, cy, int(r * 1.15), (90, 220, 255), 80)
    draw_sigil(gl, cx, cy, r, _T * 14, (90, 220, 255, a), width=10)
    draw_sigil(ov, cx, cy, r, _T * 14, (170, 240, 255, a), width=6)
    ov.line(edge, fill=(150, 220, 255, 180), width=4)
    trav_x = W // 2
    draw_traveller(ov, trav_x, 1740, 440, (120, 220, 255), pose="raise", staff=False)
    draw_traveller(gl, trav_x, 1740, 440, (120, 220, 255), pose="raise", staff=False,
                   glow_fill=(120, 220, 255, 160))
    glow_dot(gl, trav_x + 150, 1740 - 440 - 96, 60, (255, 240, 200), 200)


def shot2(st, f, ov_img, gl_img):
    # Chrome crystal spires under a magenta/teal sky.
    ov, gl = ImageDraw.Draw(ov_img), ImageDraw.Draw(gl_img)
    ridge(f, 1680, H)
    for (bx, bw, bh) in [(300, 260, 760), (560, 340, 980), (830, 240, 640)]:
        sway = int(4 * math.sin(2 * math.pi * 0.11 * _T + bx))
        pts = [(bx - bw // 2 + sway, 1680), (bx + bw // 2 + sway, 1680),
               (bx + sway, 1680 - bh)]
        chrome_poly(f, pts, axis="x")
        ov.line([pts[0], pts[2], pts[1]], fill=(230, 245, 255, 220), width=4)
        glow_dot(gl, bx + sway, 1680 - bh, 70, (120, 240, 255), 150)
    for k, (ox, oy, oc) in enumerate([(220, 700, (255, 160, 220)),
                                      (880, 560, (140, 240, 255)),
                                      (700, 900, (255, 220, 150))]):
        bob = int(14 * math.sin(2 * math.pi * 0.16 * _T + k * 2.1))
        glow_dot(gl, ox, oy + bob, 60, oc, 110)
        ov.ellipse([ox - 16, oy + bob - 16, ox + 16, oy + bob + 16],
                   fill=(255, 255, 255, 255))


def shot3(st, f, ov_img, gl_img):
    # Stargate: chrome ring, swirling galaxy inside, traveller approaching.
    ov, gl = ImageDraw.Draw(ov_img), ImageDraw.Draw(gl_img)
    ridge(f, 1660, H)
    cx, cy = W // 2, 780
    R = 330
    gal = st["galaxy"].rotate(_T * 22, resample=Image.BICUBIC)
    disc = Image.new("L", (W, H), 0)
    ImageDraw.Draw(disc).ellipse([cx - R, cy - R, cx + R, cy + R], fill=255)
    gal_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gal_img.paste(gal.resize((2 * R, 2 * R), Image.BICUBIC), (cx - R, cy - R))
    gal_img.putalpha(ImageChops.multiply(gal_img.split()[3], disc))
    ov_img.alpha_composite(gal_img)
    # chrome ring annulus via mask
    ring = Image.new("L", (W, H), 0)
    rd = ImageDraw.Draw(ring)
    rd.ellipse([cx - R - 26, cy - R - 26, cx + R + 26, cy + R + 26], fill=255)
    rd.ellipse([cx - R + 10, cy - R + 10, cx + R - 10, cy + R - 10], fill=0)
    rmask = np.asarray(ring) > 0
    g = np.tile(np.linspace(0, 1, W, dtype=np.float32)[None, :], (H, 1))
    lut = np.array([chrome_color(v) for v in np.linspace(0, 1, 256)], dtype=np.float32)
    grad = lut[np.clip((g * 255).astype(np.int32), 0, 255)]
    f[rmask] = grad[rmask]
    # crisp ring outlines so the annulus survives the glow wash
    ov.ellipse([cx - R - 26, cy - R - 26, cx + R + 26, cy + R + 26],
               outline=(220, 235, 255, 230), width=5)
    ov.ellipse([cx - R + 10, cy - R + 10, cx + R - 10, cy + R - 10],
               outline=(200, 220, 255, 200), width=4)
    glow_dot(gl, cx, cy, R + 25, (150, 200, 255), 60)
    # glowing path to the gate
    ov.polygon([(W // 2 - 60, 1660), (W // 2 + 60, 1660),
                (W // 2 + 20, cy + R), (W // 2 - 20, cy + R)],
               fill=(140, 220, 255, 45))
    draw_traveller(ov, W // 2, 1560, 300, (150, 210, 255), pose="down", staff=True)
    draw_traveller(gl, W // 2, 1560, 300, (150, 210, 255), pose="down", staff=False,
                   glow_fill=(150, 210, 255, 160))

def shot4(st, f, ov_img, gl_img):
    # Light tunnel: streaking stars, chrome shards, pulsing core.
    ov, gl = ImageDraw.Draw(ov_img), ImageDraw.Draw(gl_img)
    cx, cy = W // 2, H // 2 - 120
    pulse = 0.8 + 0.2 * math.sin(2 * math.pi * 0.25 * _T)
    glow_dot(gl, cx, cy, int(300 * pulse), (200, 160, 255), 90)
    glow_dot(gl, cx, cy, int(130 * pulse), (255, 255, 255), 110)
    rng = np.random.default_rng(42)
    angles = rng.uniform(0, 2 * math.pi, 110)
    speeds = rng.uniform(0.05, 0.22, 110)
    offs = rng.uniform(0, 1, 110)
    for a, sp, off in zip(angles, speeds, offs):
        r0 = ((off + _T * sp) % 1.0)
        r1 = min(1.0, r0 + 0.06 + 0.25 * r0)
        x0, y0 = cx + math.cos(a) * r0 * 900, cy + math.sin(a) * r0 * 900
        x1, y1 = cx + math.cos(a) * r1 * 900, cy + math.sin(a) * r1 * 900
        bright = int(60 + 195 * r0)
        gl.line([x0, y0, x1, y1], fill=(190, 200, 255, bright), width=6)
        if r0 > 0.55:
            ov.line([x0, y0, x1, y1], fill=(255, 255, 255, 220), width=2)
    # chrome shards drifting outward
    for k in range(7):
        a = k * (2 * math.pi / 7) + _T * 0.12
        rr = 260 + 130 * ((k * 0.37 + _T * 0.05) % 1.0)
        sx, sy = cx + math.cos(a) * rr, cy + math.sin(a) * rr * 1.4
        sz = 46 + 26 * math.sin(_T + k)
        pts = [(sx, sy - sz), (sx + sz * 0.7, sy), (sx, sy + sz),
               (sx - sz * 0.7, sy)]
        chrome_poly(f, pts, axis="x")
        ov.line(pts + [pts[0]], fill=(235, 245, 255, 200), width=3)


def shot5(st, f, ov_img, gl_img):
    # Floating chrome isles over a sea of clouds, aurora ribbons.
    ov, gl = ImageDraw.Draw(ov_img), ImageDraw.Draw(gl_img)
    # aurora ribbons: tall sine waves, thin and translucent
    for band, (col, base_y, amp, ph) in enumerate([
            ((80, 255, 190), 420, 150, 0.0),
            ((90, 200, 255), 560, 190, 1.4),
            ((255, 140, 220), 700, 130, 2.6)]):
        pts = []
        for x in range(0, W + 40, 40):
            y = base_y + amp * math.sin(x / 260.0 + ph + _T * 0.25)
            pts.append((x, y))
        pts += [(W, pts[-1][1] + 45), (0, pts[0][1] + 45)]
        ov.polygon(pts, fill=col + (26,))
        glow_dot(gl, W // 2, base_y, 260, col, 40)
    # cloud sea at the bottom
    cloud = np.asarray(Image.fromarray(
        (np.clip(st["wisp"] * 1.4, 0, 1) * 255).astype(np.uint8)
    ).resize((W, H), Image.BICUBIC), dtype=np.float32) / 255.0
    band = np.clip((np.arange(H)[:, None] - 1500) / 420.0, 0, 1)
    f += (cloud * band * 0.5)[..., None] * np.array((255, 190, 210), dtype=np.float32)[None, None, :]
    # isles
    for (ix, iy, iw, ih, ph) in [(300, 1080, 420, 120, 0.0),
                                 (760, 900, 330, 95, 1.3),
                                 (560, 1330, 500, 140, 2.4)]:
        bob = int(10 * math.sin(2 * math.pi * 0.14 * _T + ph))
        # island body: top ellipse + inverted cone
        ov.ellipse([ix - iw // 2, iy - ih // 2 + bob, ix + iw // 2, iy + ih // 2 + bob],
                   fill=(14, 14, 34, 255))
        ov.polygon([(ix - iw // 2, iy + bob), (ix + iw // 2, iy + bob),
                    (ix, iy + 260 + bob)], fill=(10, 10, 26, 255))
        ov.arc([ix - iw // 2, iy - ih // 2 + bob, ix + iw // 2, iy + ih // 2 + bob],
               start=180, end=360, fill=(150, 220, 255, 220), width=4)
        # crystal on top
        cpts = [(ix - 34, iy - ih // 2 + bob), (ix + 34, iy - ih // 2 + bob),
                (ix, iy - ih // 2 - 150 + bob)]
        chrome_poly(f, cpts, axis="y")
        ov.line(cpts + [cpts[0]], fill=(235, 245, 255, 200), width=3)
        glow_dot(gl, ix, iy - ih // 2 - 150 + bob, 60, (140, 240, 255), 160)
    # small traveller on the nearest isle
    draw_traveller(ov, 560, 1330 - 70 + int(10 * math.sin(2 * math.pi * 0.14 * _T + 2.4)),
                   150, (255, 170, 220), pose="down", staff=True)


def shot6(st, f, ov_img, gl_img):
    # The star mandala: traveller, arms raised, before a giant sigil.
    ov, gl = ImageDraw.Draw(ov_img), ImageDraw.Draw(gl_img)
    edge = ridge(f, 1700, H)
    cx, cy = W // 2, 720
    pulse = 0.85 + 0.15 * math.sin(2 * math.pi * 0.3 * _T)
    for (rr, col, a) in [(300, (255, 210, 130), 200), (220, (255, 170, 90), 170),
                         (150, (255, 240, 200), 190)]:
        glow_dot(gl, cx, cy, int(rr * pulse), col, a)
    # petals: 12 rotated ellipses
    for k in range(12):
        a = math.radians(k * 30 + _T * 8)
        px, py = cx + math.cos(a) * 240, cy + math.sin(a) * 240
        ex, ey = math.cos(a), math.sin(a)
        pts = []
        for s in np.linspace(-1, 1, 9):
            qx, qy = px + ex * s * 90, py + ey * s * 90
            wdt = 26 * math.sqrt(max(0.0, 1 - s * s))
            nx, ny = -ey * wdt, ex * wdt
            pts.append((qx + nx, qy + ny))
        for s in np.linspace(1, -1, 9):
            qx, qy = px + ex * s * 90, py + ey * s * 90
            wdt = 26 * math.sqrt(max(0.0, 1 - s * s))
            nx, ny = -ey * wdt, ex * wdt
            pts.append((qx - nx, qy - ny))
        ov.polygon(pts, outline=(255, 215, 140, 200))
    draw_sigil(gl, cx, cy, 300, _T * 10, (255, 200, 120, 200), width=12)
    draw_sigil(ov, cx, cy, 300, _T * 10, (255, 230, 170, 235), width=5)
    # light beams from mandala to the traveller
    ov.polygon([(cx - 60, cy + 260), (cx + 60, cy + 260),
                (W // 2 + 90, 1700), (W // 2 - 90, 1700)], fill=(255, 210, 130, 40))
    ov.line(edge, fill=(255, 220, 170, 180), width=4)
    draw_traveller(ov, W // 2, 1760, 430, (255, 210, 140), pose="both", staff=False)
    draw_traveller(gl, W // 2, 1760, 430, (255, 210, 140), pose="both", staff=False,
                   glow_fill=(255, 210, 140, 160))


def shot7(st, f, ov_img, gl_img):
    # The return: same ridge, traveller holding a newborn star, dawn breaks.
    ov, gl = ImageDraw.Draw(ov_img), ImageDraw.Draw(gl_img)
    edge = ridge(f, 1560, H)
    pl = st["planet"]
    bob = int(5 * math.sin(2 * math.pi * 0.08 * _T))
    ov_img.alpha_composite(pl, (500, 120 + bob))
    # dawn glow on the horizon (kept tight so the ridge stays readable)
    glow_dot(gl, W // 2, 1560, 260, (255, 190, 120), 55)
    glow_dot(gl, W // 2, 1560, 170, (255, 230, 170), 70)
    ov.line(edge, fill=(255, 220, 180, 200), width=4)
    trav_x = W // 2
    draw_traveller(ov, trav_x, 1700, 520, (255, 190, 140), pose="raise", staff=True)
    draw_traveller(gl, trav_x, 1700, 520, (255, 190, 140), pose="raise", staff=False,
                   glow_fill=(255, 190, 140, 160))
    # the newborn star in the raised hand
    sx, sy = trav_x + 177, 1700 - 520 - 114
    pulse = 0.85 + 0.15 * math.sin(2 * math.pi * 0.4 * _T)
    glow_dot(gl, sx, sy, int(150 * pulse), (255, 240, 200), 200)
    glow_dot(gl, sx, sy, int(70 * pulse), (255, 255, 255), 220)
    for k in range(8):
        a = math.radians(k * 45 + _T * 20)
        ov.line([(sx + math.cos(a) * 34, sy + math.sin(a) * 34),
                 (sx + math.cos(a) * 92, sy + math.sin(a) * 92)],
                fill=(255, 245, 210, 220), width=4)
    ov.ellipse([sx - 26, sy - 26, sx + 26, sy + 26], fill=(255, 252, 240, 255))


SHOTS_FN = [shot0, shot1, shot2, shot3, shot4, shot5, shot6, shot7]


# ---------------------------------------------------------------- frame assembly

def render_frame(shot, t_global):
    global _T
    _T = t_global
    st = get_state(shot)
    f = st["bg"].astype(np.float32)
    add_stars(f, st, t_global)
    add_wisp(f, st, t_global)
    ov_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gl_img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    SHOTS_FN[shot](st, f, ov_img, gl_img)   # paints chrome onto f too
    img = Image.fromarray(np.clip(f, 0, 255).astype(np.uint8), "RGB")
    # soft glow pass: downscale, blur, upscale, screen-blend
    glow = gl_img.convert("RGB").resize((W // 2, H // 2), Image.BICUBIC)
    glow = glow.filter(ImageFilter.GaussianBlur(9)).resize((W, H), Image.BICUBIC)
    img = ImageChops.screen(img, glow)
    img = Image.alpha_composite(img.convert("RGBA"), ov_img).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) * VIG
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


# ---------------------------------------------------------------- audio

def _sine(t, freq):
    return np.sin(2 * np.pi * freq * t)


def make_audio():
    """Original synth-pad soundtrack: slow chords, pentatonic shimmer,
    low drone and soft chimes. Written as 16-bit stereo WAV."""
    t = np.arange(int(SR * DUR), dtype=np.float32) / SR
    mix = np.zeros_like(t)
    chords = [
        [110.00, 164.81, 196.00, 246.94, 261.63],   # Am9
        [87.31, 130.81, 164.81, 220.00],            # Fmaj7
        [130.81, 196.00, 246.94, 329.63],           # Cmaj7
        [98.00, 146.83, 220.00, 246.94],            # Gadd9
    ]
    for ci, freqs in enumerate(chords):
        start = ci * 15.0
        seg = np.clip((t - start) / 15.0, 0, 1)
        env = np.minimum(np.clip((t - start) / 2.5, 0, 1),
                         np.clip((start + 15.0 - t) / 3.0, 0, 1))
        env = np.where((t >= start) & (t < start + 15.0), env, 0.0)
        voice = np.zeros_like(t)
        for fi, fr in enumerate(freqs):
            voice += _sine(t, fr) * 0.20
            voice += _sine(t, fr * 2.0) * 0.05
            voice += _sine(t, fr * 1.003) * 0.12
            voice += _sine(t, fr * 3.0) * 0.03
            voice *= 1.0  # keep per-note gains even
        trem = 0.86 + 0.14 * _sine(t, 0.09 + 0.02 * ci)
        mix += voice * env * trem
    # low drone
    mix += _sine(t, 55.0) * 0.10 + _sine(t, 110.0) * 0.05
    # pentatonic shimmer arpeggio, one note every 1.5 s
    penta = [440.00, 523.25, 587.33, 659.25, 783.99, 880.00,
             783.99, 659.25, 587.33, 523.25]
    for ni, fr in enumerate(penta * 4):
        t0 = 2.0 + ni * 1.5
        if t0 >= DUR - 1:
            break
        dt = np.clip(t - t0, 0, None)
        note = (_sine(t, fr) * 0.16 + _sine(t, fr * 2.0) * 0.05) \
            * np.exp(-dt / 1.4) * (t >= t0)
        mix += note
    # soft chimes at each shot boundary
    for b in range(1, SHOTS):
        t0 = b * SHOT_LEN
        dt = np.clip(t - t0, 0, None)
        mix += _sine(t, 1318.51) * 0.10 * np.exp(-dt / 2.5) * (t >= t0)
        mix += _sine(t, 1975.53) * 0.05 * np.exp(-dt / 2.0) * (t >= t0)
    # master fades
    mix *= np.clip(t / 2.0, 0, 1) * np.clip((DUR - t) / 5.0, 0, 1)
    mix /= max(np.abs(mix).max(), 1e-6)
    mix *= 0.85
    # gentle stereo width: right channel detuned a hair, delayed 5 ms
    left = mix
    right = np.roll(mix, int(0.005 * SR)) * 0.98
    stereo = np.stack([left, right], axis=1)
    pcm = (np.clip(stereo, -1, 1) * 32767).astype(np.int16)
    with wave.open(AUDIO, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    print("wrote", AUDIO, os.path.getsize(AUDIO), "bytes", flush=True)


# ---------------------------------------------------------------- main

def main():
    make_audio()
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-framerate", str(FPS), "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{W}x{H}", "-i", "pipe:0",
        "-i", AUDIO,
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p", "-r", "24",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart", "-t", str(int(DUR)),
        OUT,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    import time
    t_start = time.time()
    for fi in range(NFRAMES):
        tg = fi / FPS
        shot = min(SHOTS - 1, int(tg / SHOT_LEN))
        img = render_frame(shot, tg)
        proc.stdin.write(img.tobytes())
        if fi % 120 == 0:
            el = time.time() - t_start
            print(f"frame {fi}/{NFRAMES} ({fi / FPS:.1f}s) "
                  f"elapsed {el:.0f}s eta {el / max(fi, 1) * (NFRAMES - fi):.0f}s",
                  flush=True)
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"ffmpeg failed with exit code {rc}")
    print("wrote", OUT, os.path.getsize(OUT), "bytes", flush=True)


def stills_mode():
    """Save the 8 sheet sampling frames as PNGs for a visual check."""
    outdir = "/tmp/stills"
    os.makedirs(outdir, exist_ok=True)
    d = DUR  # sample the planned 60 s timeline (video.mp4 not rendered yet)
    for i in range(8):
        tg = (i + 0.5) * d / 8
        shot = min(SHOTS - 1, int(tg / SHOT_LEN))
        img = render_frame(shot, tg)
        p = os.path.join(outdir, f"still-{i}.png")
        img.save(p)
        print("wrote", p, f"t={tg:.2f}s shot={shot}", flush=True)


if __name__ == "__main__":
    if "--stills" in sys.argv:
        stills_mode()
    else:
        main()
