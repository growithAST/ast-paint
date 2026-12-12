#!/usr/bin/env python3
"""AST Paint: hand-painted 2.5D films (marker lines + watercolour washes on paper) from a film file.

Needs only Python 3.8+, numpy and Pillow. Uses ffmpeg / PyAV / OpenCV when they exist, never installs anything.
Runs in phone / laptop chat apps (Claude, Gemini, Colab) and coding agents (Claude Code, Gemini CLI, Antigravity).

    python paint.py env                          what this computer / sandbox can do + the quality tier
    python paint.py kinds                        every built-in thing you can paint, with its options
    python paint.py brush film.json              brush.jpg: test strokes + washes with the film's brush
    python paint.py cast  film.json              cast.jpg: every item painted once, numbered (check the look)
    python paint.py check film.json              is the film file valid and lively enough?
    python paint.py board film.json              storyboard.jpg: real frames across the film
    python paint.py still film.json --t 2.5      one frame
    python paint.py render film.json [--tier lite|phone|std|top] [--out film.mp4] [--budget 25] [--workers 4]
    python paint.py demo [--tier lite]           render the bundled jungle example (self test)

A render that is cut off (sandbox time limit) resumes: run the SAME command again.

The painting follows ideas from p5.brush by Alejandro Campos Uribe (MIT, github.com/acamposuribe/p5.brush):
the "marker" brush fields (weight on a 600 px canvas, scatter, opacity, spacing, noise, pressure [start, end],
markerTip) and the watercolour fill (layered, deformed polygons with a darker rim and paper grain). This file is a
new pure-Python implementation of those ideas, MIT licensed like p5.brush; see LICENSE.md.
"""
import glob
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import wave

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
FONTS = os.path.join(HERE, "fonts")
F_BOLD = os.path.join(FONTS, "Poppins-Bold.ttf")
SR = 48000
VERSION = "1.0"
try:                                   # the painted-picture cache is keyed on this file, so code changes repaint
    CODE_SIG = hashlib.md5(open(os.path.abspath(__file__), "rb").read()).hexdigest()[:8]
except Exception:
    CODE_SIG = VERSION

# quality tiers (short side, fps). env picks one; the user can override.
TIERS = {
    "lite":  {"S": 540, "fps": 24, "variants": 2},
    "phone": {"S": 720, "fps": 30, "variants": 2},
    "std":   {"S": 1080, "fps": 30, "variants": 3},
    "top":   {"S": 1080, "fps": 60, "variants": 3},
}
# the default brush: the Brush Maker marker the skill was built with (HD01, 2026-12-12)
DEFAULT_BRUSH = {"type": "marker", "weight": 16, "scatter": 1, "opacity": 1.77, "spacing": 0.106, "noise": 1,
                 "pressure": [0.98, 0.9], "rotate": "none", "markerTip": True}
PAPERS = {"warm": (246, 238, 220), "white": (250, 248, 243), "grey": (232, 230, 226), "kraft": (214, 190, 150),
          "night": (40, 44, 62)}


# =============================================================================================== environment
_FF = None


def has_module(name):
    try:
        __import__(name)
        return True
    except Exception:
        return False


def find_ffmpeg():
    """ffmpeg on PATH or inside imageio-ffmpeg. PAINT_NO_FFMPEG=1 pretends there is none (tests)."""
    global _FF
    if _FF is not None:
        return _FF or None
    _FF = ""
    if os.environ.get("PAINT_NO_FFMPEG"):
        return None
    cands = [os.environ.get("PAINT_FFMPEG"), shutil.which("ffmpeg")]
    try:
        import imageio_ffmpeg
        cands.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    for c in cands:
        if not c:
            continue
        try:
            if subprocess.run([c, "-hide_banner", "-version"], capture_output=True, timeout=20).returncode == 0:
                _FF = c
                return c
        except Exception:
            continue
    return None


def ffmpeg_has(ff, enc):
    try:
        r = subprocess.run([ff, "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=20)
        return any(l.split()[1:2] == [enc] for l in r.stdout.splitlines() if len(l.split()) > 1)
    except Exception:
        return False


def pick_encoder():
    forced = os.environ.get("PAINT_ENCODER")
    if forced:
        return forced
    if find_ffmpeg():
        return "ffmpeg"
    if has_module("av") and not os.environ.get("PAINT_NO_AV"):
        return "pyav"
    if has_module("cv2") and not os.environ.get("PAINT_NO_CV2"):
        return "cv2"
    return "avi"


# =============================================================================================== audio
def _stereo(x):
    x = np.asarray(x, np.float32)
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[1] == 1:
        x = np.repeat(x, 2, 1)
    return np.ascontiguousarray(x[:, :2])


def _resample(x, sr_in, sr_out=SR):
    if sr_in == sr_out or len(x) == 0:
        return x
    n = int(round(len(x) * sr_out / sr_in))
    ti, to = np.arange(len(x)) / sr_in, np.arange(n) / sr_out
    return np.stack([np.interp(to, ti, x[:, c]) for c in range(x.shape[1])], 1).astype(np.float32)


def read_wav(path):
    with open(path, "rb") as f:
        d = f.read()
    if d[:4] != b"RIFF" or d[8:12] != b"WAVE":
        raise ValueError("not a WAV file")
    pos, fmt, data = 12, None, None
    while pos + 8 <= len(d):
        tag, size = d[pos:pos + 4], struct.unpack("<I", d[pos + 4:pos + 8])[0]
        body = d[pos + 8:pos + 8 + size]
        if tag == b"fmt ":
            fmt = struct.unpack("<HHIIHH", body[:16])
            if fmt[0] == 0xFFFE and len(body) >= 26:
                fmt = (struct.unpack("<H", body[24:26])[0],) + fmt[1:]
        elif tag == b"data":
            data = body
        pos += 8 + size + (size % 2)
    if fmt is None or data is None:
        raise ValueError("WAV without fmt/data")
    code, ch, sr, _, _, bits = fmt
    if code == 3 and bits == 32:
        x = np.frombuffer(data[:len(data) // 4 * 4], "<f4").astype(np.float32)
    elif bits == 16:
        x = np.frombuffer(data[:len(data) // 2 * 2], "<i2").astype(np.float32) / 32768
    elif bits == 24:
        b = np.frombuffer(data[:len(data) // 3 * 3], np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        x = np.where(v >= 1 << 23, v - (1 << 24), v).astype(np.float32) / (1 << 23)
    elif bits == 32:
        x = np.frombuffer(data[:len(data) // 4 * 4], "<i4").astype(np.float32) / 2147483648
    elif bits == 8:
        x = (np.frombuffer(data, np.uint8).astype(np.float32) - 128) / 128
    else:
        raise ValueError(f"WAV with {bits}-bit samples is not supported")
    x = x[:len(x) // ch * ch].reshape(-1, ch)
    return _resample(_stereo(x), sr)


def read_audio(path):
    """Any audio file -> float32 (N, 2) at 48 kHz. WAV always works; other formats need ffmpeg / PyAV / soundfile."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"sound file not found: {path}")
    try:
        return read_wav(path)
    except Exception:
        pass
    ff = find_ffmpeg()
    if ff:
        r = subprocess.run([ff, "-v", "error", "-i", path, "-vn", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-"],
                           capture_output=True)
        if r.returncode == 0 and r.stdout:
            return np.frombuffer(r.stdout, "<f4").reshape(-1, 2).copy()
    if has_module("av"):
        import av
        c = av.open(path)
        rs = av.AudioResampler(format="fltp", layout="stereo", rate=SR)
        ch = []
        for fr in c.decode(audio=0):
            out = rs.resample(fr)
            for o in (out if isinstance(out, list) else [out]):
                if o is not None:
                    ch.append(o.to_ndarray())
        c.close()
        if ch:
            return np.concatenate(ch, 1).T.astype(np.float32).copy()
    if has_module("soundfile"):
        import soundfile as sf
        x, sr = sf.read(path, dtype="float32", always_2d=True)
        return _resample(_stereo(x), sr)
    raise RuntimeError(f"Cannot open '{os.path.basename(path)}' here (no ffmpeg / PyAV / soundfile). "
                       "Send it as a .wav file, or run:  pip install imageio-ffmpeg")


def write_wav(path, x, sr=SR):
    d = (np.clip(_stereo(x), -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(d.tobytes())


def rms_db(x):
    return 20 * math.log10(float(np.sqrt(np.mean(np.square(x)))) + 1e-9) if len(x) else -120.0


def env_follow(mono, hop=480):
    n = len(mono) // hop
    if n == 0:
        return np.zeros(len(mono), np.float32)
    e = np.sqrt(np.mean(np.square(mono[:n * hop].reshape(n, hop)), 1))
    e = np.convolve(e, np.ones(15) / 15, mode="same")
    return np.interp(np.arange(len(mono)), np.arange(n) * hop + hop / 2, e).astype(np.float32)


# =============================================================================================== small maths
def hexcol(c, default=(80, 80, 80)):
    if c is None:
        return default
    if isinstance(c, (list, tuple)):
        return tuple(int(v) for v in c[:3])
    c = str(c).strip()
    named = {"red": "#c8352e", "green": "#4f9a3c", "dark green": "#2f6b34", "leaf": "#5aa53f", "blue": "#3c78b5",
             "sky": "#9fd3e0", "yellow": "#f2c230", "orange": "#e67e2e", "brown": "#7a4d2b", "white": "#f7f4ec",
             "black": "#262626", "grey": "#8a8a8a", "gray": "#8a8a8a", "pink": "#e889a4", "purple": "#7b5aa6",
             "sand": "#d9b77e", "mud": "#7b5434", "water": "#5aa9c9", "snow": "#f4f6f8", "skin": "#e8b48d"}
    c = named.get(c.lower(), c)
    if c.startswith("#") and len(c) in (4, 7):
        if len(c) == 4:
            c = "#" + "".join(ch * 2 for ch in c[1:])
        return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5))
    return default


def shade(c, k):
    """k < 0 darker, k > 0 lighter"""
    c = np.array(c, float)
    return tuple(int(v) for v in (c * (1 + k) if k < 0 else c + (255 - c) * k).clip(0, 255))


def mix(a, b, k):
    return tuple(int(a[i] + (b[i] - a[i]) * k) for i in range(3))


def smooth(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


EASES = {"linear": lambda x: x, "inout": smooth, "in": lambda x: x * x, "out": lambda x: 1 - (1 - x) ** 2,
         "hold": lambda x: 0.0}


def lerp_keys(keys, t, fields, defaults):
    """keys: [{"t":..., field: value, "ease": ...}] sorted by t. Missing fields carry over from the key before."""
    if not keys:
        return dict(defaults)
    filled, cur = [], dict(defaults)
    for k in keys:
        cur = dict(cur)
        for f in fields:
            if f in k:
                cur[f] = k[f]
        filled.append((float(k.get("t", 0)), cur, k.get("ease", "inout")))
    if t <= filled[0][0]:
        return dict(filled[0][1])
    for (ta, a, _), (tb, b, e) in zip(filled, filled[1:]):
        if t <= tb:
            u = EASES.get(e, smooth)((t - ta) / max(1e-6, tb - ta))
            return {f: (a[f] + (b[f] - a[f]) * u if isinstance(a[f], (int, float)) and isinstance(b[f], (int, float))
                        else a[f]) for f in fields}
    return dict(filled[-1][1])


def value_noise(w, h, cell, rng, octaves=3):
    """smooth noise 0..1, shape (h, w), from upscaled random grids (fast, Pillow only)"""
    out = np.zeros((h, w), np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        c = max(1.0, cell / (2 ** o))
        gw, gh = max(2, int(w / c) + 2), max(2, int(h / c) + 2)
        g = Image.fromarray((rng.random((gh, gw)) * 255).astype(np.uint8))
        out += np.asarray(g.resize((w, h), Image.BICUBIC), np.float32) / 255 * amp
        tot += amp
        amp *= 0.5
    return out / tot


# =============================================================================================== the brush
class Brush:
    """Reads Brush Maker's brush.add({...}) fields. weight is on a 600 px canvas (p5.brush scaleBrushes(3) + 600 px
    design canvas), so on a sprite the width is weight * px_per_600."""

    def __init__(self, spec=None):
        p = dict(DEFAULT_BRUSH)
        p.update(spec or {})
        self.p = p
        pr = p.get("pressure", [1, 1])
        if isinstance(pr, dict):
            pr = pr.get("min_max", [1, 1])
        self.pressure = (float(pr[0]), float(pr[1])) if isinstance(pr, (list, tuple)) and len(pr) >= 2 else (1.0, 1.0)
        self.weight = float(p.get("weight", 16))
        self.scatter = float(p.get("scatter", 1))
        self.spacing = max(0.03, float(p.get("spacing", 0.1)))
        self.noise = float(p.get("noise", 1))
        op = float(p.get("opacity", 1.77))
        # p5.brush stacks many low-alpha dots per step; on paper a marker reads as ~85-95 % cover
        self.cover = float(np.clip(0.62 + 0.18 * math.log1p(max(op, 0.0)), 0.45, 0.96))
        self.tip = bool(p.get("markerTip", True))


# =============================================================================================== a painting sheet
class Sheet:
    """RGBA painting surface in float. Unit coords: x right (0 = centre), y up (0 = bottom), 1 unit = sheet height."""

    def __init__(self, aspect, px_h, rng, brush, pad=0.06):
        self.h = max(8, int(round(px_h)))
        self.pad = int(self.h * pad) + 2
        self.w = max(8, int(round(px_h * aspect)))
        self.W, self.H = self.w + 2 * self.pad, self.h + 2 * self.pad
        self.rgb = np.zeros((self.H, self.W, 3), np.float32)
        self.a = np.zeros((self.H, self.W), np.float32)
        self.rng = rng
        self.brush = brush
        self.u600 = self.h / 600.0 * 2.2         # sprite px per "600-canvas px" (sprite ~ 1/2.2 of a 600 canvas)
        self.grain = value_noise(self.W, self.H, max(3, self.h / 90), rng, 2)
        self.mottle = value_noise(self.W, self.H, max(6, self.h / 7), rng, 2)      # pigment pooling in washes

    def P(self, x, y):
        return (self.W / 2 + x * self.h, self.pad + (1 - y) * self.h)

    def pts(self, ps):
        return [self.P(x, y) for x, y in ps]

    def over(self, col, alpha):
        """paint colour col with per-pixel alpha (H, W) over what is there"""
        a = np.clip(alpha, 0, 1)
        c = np.array(col, np.float32)
        na = a + self.a * (1 - a)
        safe = np.maximum(na, 1e-6)[..., None]
        self.rgb = (c * a[..., None] + self.rgb * (self.a * (1 - a))[..., None]) / safe
        self.a = na

    def _mask(self, polys, blur=0.0):
        m = Image.new("L", (self.W, self.H), 0)
        d = ImageDraw.Draw(m)
        for p in polys:
            if len(p) >= 3:
                d.polygon([(float(x), float(y)) for x, y in p], fill=255)
        if blur > 0.3:
            m = m.filter(ImageFilter.GaussianBlur(blur))
        return np.asarray(m, np.float32) / 255

    def _deform(self, p, amt):
        """midpoint subdivision + smooth random push along the normal (p5.brush-style bleed)"""
        p = np.array(p, float)
        for _ in range(2):
            q = np.roll(p, -1, 0)
            mid = (p + q) / 2
            p = np.stack([p, mid], 1).reshape(-1, 2)
        n = len(p)
        nb = np.roll(p, -1, 0) - np.roll(p, 1, 0)
        nrm = np.stack([nb[:, 1], -nb[:, 0]], 1)
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-6)
        r = self.rng.normal(0, 1, n)
        r = np.convolve(np.concatenate([r[-3:], r, r[:3]]), np.ones(5) / 5, mode="same")[3:-3]
        return p + nrm * (r * amt)[:, None]

    def wash(self, ps, col, op=0.85, bleed=0.12, rim=0.45, grain=0.35, layers=5, light=None):
        """watercolour fill: stacked deformed layers, darker rim, paper grain. ps in unit coords."""
        pp = np.array(self.pts(ps))
        size = max(8.0, float(np.ptp(pp[:, 0]) + np.ptp(pp[:, 1])) / 2)
        acc = np.zeros((self.H, self.W), np.float32)
        per = min(0.95, op * 1.9 / layers)
        for i in range(layers):
            m = self._mask([self._deform(pp, bleed * size * 0.09 * (0.6 + i * 0.25))], blur=max(0.6, size * 0.004))
            acc = 1 - (1 - acc) * (1 - m * per)
        if rim > 0:
            soft = np.asarray(Image.fromarray((acc * 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(max(1.0, size * 0.025))), np.float32) / 255
            edge = np.clip(acc - soft, 0, 1)
            acc = np.clip(acc + edge * rim * 1.6, 0, 1)
        else:
            edge = None
        if grain > 0:
            acc *= (1 - grain * 0.55 * self.grain) * (0.68 + 0.42 * self.mottle)
        col = np.array(col, np.float32)
        if light is not None:            # light from one side: a lighter, a darker half
            yy, xx = np.mgrid[0:self.H, 0:self.W]
            cx, cy = pp[:, 0].mean(), pp[:, 1].mean()
            k = np.clip(((xx - cx) * light[0] + (yy - cy) * light[1]) / size, -1, 1)
            tint = np.where(k[..., None] > 0, col + (255 - col) * (k[..., None] * 0.22), col * (1 + k[..., None] * 0.22))
            self._over_rgb(tint, acc)
        else:
            self.over(col, acc)
        if edge is not None:
            self.over(tuple(col * 0.72), edge * rim * 0.9 * (1 - 0.4 * self.grain))

    def _over_rgb(self, rgb, alpha):
        a = np.clip(alpha, 0, 1)
        na = a + self.a * (1 - a)
        safe = np.maximum(na, 1e-6)[..., None]
        self.rgb = (rgb * a[..., None] + self.rgb * (self.a * (1 - a))[..., None]) / safe
        self.a = na

    def flat(self, ps, col, op=1.0):
        """an opaque cover (hides what is behind), softly anti-aliased"""
        self.over(col, self._mask([self.pts(ps)], blur=0.6) * op)

    def line(self, ps, col, w=1.0, op=1.0, curve=True, taper=None):
        """marker stroke along unit points, w = width multiplier on the brush weight"""
        b = self.brush
        pp = np.array(self.pts(ps), float)
        if curve and len(pp) >= 3:
            pp = catmull(pp, 8)
        seg = np.linalg.norm(np.diff(pp, axis=0), axis=1)
        L = float(seg.sum())
        if L < 1:
            return
        w0 = max(1.0, b.weight * self.u600 * 0.32 * w)
        step = max(0.7, b.spacing * w0)
        n = max(2, int(L / step))
        cum = np.concatenate([[0], np.cumsum(seg)])
        s = np.linspace(0, L, n)
        xs, ys = np.interp(s, cum, pp[:, 0]), np.interp(s, cum, pp[:, 1])
        u = s / L
        p0, p1 = taper if taper else b.pressure
        wid = w0 * (p0 + (p1 - p0) * u) * (0.92 + 0.16 * np.sin(u * 7 + self.rng.random() * 6))
        jit = self.rng.normal(0, b.scatter * w0 * 0.05, (n, 2))
        m = Image.new("L", (self.W, self.H), 0)
        d = ImageDraw.Draw(m)
        for x, y, r, (jx, jy) in zip(xs, ys, wid / 2, jit):
            d.ellipse((x + jx - r, y + jy - r, x + jx + r, y + jy + r), fill=255)
        if b.tip:
            for x, y, r in ((xs[0], ys[0], wid[0] * 0.62), (xs[-1], ys[-1], wid[-1] * 0.62)):
                d.ellipse((x - r, y - r, x + r, y + r), fill=255)
        mk = np.asarray(m.filter(ImageFilter.GaussianBlur(max(0.4, w0 * 0.06))), np.float32) / 255
        tex = 1 - b.noise * 0.22 * self.grain - 0.1 * b.noise * (self.rng.random((self.H, self.W)) > 0.93)
        self.over(col, mk * b.cover * op * tex)

    def dab(self, x, y, r, col, op=0.8):
        self.wash(ellipse(x, y, r, r * (0.75 + 0.3 * self.rng.random()), 10, self.rng), col, op, bleed=0.18,
                  rim=0.35, layers=3)

    def image(self):
        rgb = np.clip(self.rgb, 0, 255).astype(np.uint8)
        a = (np.clip(self.a, 0, 1) * 255).astype(np.uint8)
        return Image.fromarray(np.dstack([rgb, a]), "RGBA")


def catmull(p, k):
    p = np.asarray(p, float)
    P = np.vstack([p[0], p, p[-1]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, k, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (-p0 + 3 * p1 - 3 * p2 + p3) * t3))
    out.append(P[-2])
    return np.array(out)


def ellipse(cx, cy, rx, ry, n=16, rng=None, wob=0.06, rot=0.0):
    out = []
    for i in range(n):
        a = 2 * math.pi * i / n
        k = 1 + (rng.normal(0, wob) if rng is not None else 0)
        x, y = math.cos(a) * rx * k, math.sin(a) * ry * k
        out.append((cx + x * math.cos(rot) - y * math.sin(rot), cy + x * math.sin(rot) + y * math.cos(rot)))
    return out


# =============================================================================================== the props
# every painter: f(sh, rng, item) draws in unit coords (height 1, bottom-centre origin). ASPECT = width / height.
KINDS = {}


def kind(name, aspect, about, opts=""):
    def deco(f):
        KINDS[name] = {"f": f, "aspect": aspect, "about": about, "opts": opts}
        return f
    return deco


def C(it, key="color", default="#4f9a3c"):
    return hexcol(it.get(key), hexcol(default))


@kind("tree", 0.85, "leafy tree, round canopy", "color, trunk")
def p_tree(sh, rng, it):
    g, tr = C(it), C(it, "trunk", "#6b4528")
    sh.wash([(-0.05, 0), (0.05, 0), (0.035, 0.55), (-0.035, 0.55)], tr, 0.9, bleed=0.05, rim=0.3)
    sh.line([(0, 0.02), (0.0, 0.5)], shade(tr, -0.35), 0.8)
    for a in (-1, 1):
        sh.line([(0, 0.42), (0.1 * a, 0.56), (0.18 * a, 0.66)], shade(tr, -0.2), 0.55)
    blobs = [(0, 0.72, 0.36, 0.26), (-0.2, 0.62, 0.22, 0.17), (0.21, 0.63, 0.22, 0.17), (0.02, 0.88, 0.24, 0.13)]
    for i, (x, y, rx, ry) in enumerate(blobs):
        sh.wash(ellipse(x, y, rx, ry, 18, rng, 0.08), shade(g, -0.12 + 0.1 * i % 0.3), 0.9, bleed=0.15,
                light=(0.5, -0.8))
    for _ in range(7):
        x, y = rng.uniform(-0.3, 0.3), rng.uniform(0.55, 0.92)
        sh.dab(x, y, 0.05, shade(g, rng.uniform(-0.3, 0.15)), 0.6)
    a0 = rng.uniform(-0.3, 0.0)
    sh.line([(a0 - 0.05, 0.8), (a0 + 0.1, 0.95), (a0 + 0.3, 0.97)], shade(g, -0.45), 0.4, 0.6)


@kind("pine", 0.5, "pine / fir tree", "color, trunk, snow")
def p_pine(sh, rng, it):
    g, tr = C(it, default="#2f6b44"), C(it, "trunk", "#5d3d24")
    sh.wash([(-0.035, 0), (0.035, 0), (0.025, 0.3), (-0.025, 0.3)], tr, 0.9, bleed=0.04)
    for i in range(4):
        y0, w = 0.15 + i * 0.2, 0.24 - i * 0.045
        sh.wash([(-w, y0), (w, y0), (0.0, y0 + 0.34)], shade(g, -0.05 * i), 0.9, bleed=0.08, light=(0.6, -0.6))
        if it.get("snow"):
            sh.wash([(-w * 0.5, y0 + 0.17), (w * 0.5, y0 + 0.17), (0, y0 + 0.34)], (244, 246, 248), 0.9, bleed=0.05)
    sh.line([(0, 0.08), (0, 0.98)], shade(g, -0.45), 0.4)


@kind("palm", 0.9, "palm tree", "color, trunk")
def p_palm(sh, rng, it):
    g, tr = C(it, default="#4f9a3c"), C(it, "trunk", "#8a6a44")
    tp = [(0, 0), (0.05, 0.3), (0.14, 0.62), (0.2, 0.8)]
    sh.line(tp, tr, 2.6)
    for k in range(6):
        sh.line([(0.02 + k * 0.03, 0.15 + k * 0.11), (0.08 + k * 0.035, 0.17 + k * 0.11)], shade(tr, -0.3), 0.5, curve=False)
    for a in np.linspace(-2.7, 0.4, 7):
        L = rng.uniform(0.3, 0.42)
        e = (0.2 + math.cos(a) * L, 0.82 + math.sin(a) * L * 0.55 + 0.08)
        m = (0.2 + math.cos(a) * L * 0.5, 0.82 + math.sin(a) * L * 0.25 + 0.13)
        sh.line([(0.2, 0.82), m, e], shade(g, rng.uniform(-0.25, 0.1)), 1.5, taper=(1.0, 0.2))
    sh.dab(0.2, 0.8, 0.04, (110, 80, 40), 0.9)


@kind("bush", 1.6, "round bush / shrub", "color, berries")
def p_bush(sh, rng, it):
    g = C(it, default="#5c9a3a")
    for i in range(5):
        x = -0.45 + i * 0.22 + rng.uniform(-0.04, 0.04)
        r = rng.uniform(0.25, 0.36)
        sh.wash(ellipse(x, r * 0.85, r, r * 0.85, 16, rng), shade(g, rng.uniform(-0.18, 0.12)), 0.9, bleed=0.15,
                light=(0.4, -0.8))
    sh.line([(-0.72, 0.12), (-0.55, 0.5), (-0.2, 0.68), (0.2, 0.66), (0.55, 0.5), (0.72, 0.12)], shade(g, -0.45), 0.4, 0.6)
    if it.get("berries"):
        for _ in range(9):
            sh.dab(rng.uniform(-0.5, 0.5), rng.uniform(0.2, 0.55), 0.03, hexcol(it["berries"], (200, 40, 50)), 0.9)


@kind("fern", 1.4, "fern / big jungle leaves (good for the near foreground)", "color")
def p_fern(sh, rng, it):
    g = C(it, default="#3f8f3a")
    for a in np.linspace(0.35, math.pi - 0.35, 7):
        L = rng.uniform(0.75, 1.0)
        tip = (math.cos(a) * L * 0.75, math.sin(a) * L)
        mid = (tip[0] * 0.5, tip[1] * 0.62)
        col = shade(g, rng.uniform(-0.25, 0.12))
        n = np.array([-(tip[1]), tip[0]])
        n = n / (np.linalg.norm(n) + 1e-6) * 0.09
        leaf = [(0, 0), (mid[0] + n[0], mid[1] + n[1]), tip, (mid[0] - n[0], mid[1] - n[1])]
        sh.wash(leaf, col, 0.9, bleed=0.08, rim=0.5)
        sh.line([(0, 0), mid, tip], shade(col, -0.35), 0.35, taper=(1, 0.2))


@kind("grass", 1.2, "grass tuft", "color")
def p_grass(sh, rng, it):
    g = C(it, default="#6aa845")
    for _ in range(14):
        x = rng.uniform(-0.5, 0.5)
        h = rng.uniform(0.5, 1.0)
        sh.line([(x, 0), (x + rng.uniform(-0.1, 0.1), h * 0.5), (x + rng.uniform(-0.25, 0.25), h)],
                shade(g, rng.uniform(-0.3, 0.15)), 0.5, taper=(1, 0.15))


@kind("flower", 0.6, "flower on a stem", "color")
def p_flower(sh, rng, it):
    c = C(it, default="#e8607a")
    sh.line([(0, 0), (0.02, 0.4), (0, 0.72)], (80, 140, 60), 0.5)
    sh.wash([(0, 0.3), (0.2, 0.42), (0.02, 0.38)], (90, 150, 60), 0.9, bleed=0.05)
    for k in range(6):
        a = k * math.pi / 3
        sh.wash(ellipse(math.cos(a) * 0.13, 0.8 + math.sin(a) * 0.13, 0.1, 0.07, 10, rng, rot=a), c, 0.9, bleed=0.1)
    sh.dab(0, 0.8, 0.06, (245, 200, 60), 0.95)


@kind("rock", 1.4, "rock / boulder", "color")
def p_rock(sh, rng, it):
    c = C(it, default="#8d8a82")
    ps = [(-0.6, 0), (-0.55, 0.4), (-0.2, 0.75), (0.25, 0.7), (0.55, 0.35), (0.62, 0)]
    sh.wash(ps, c, 0.95, bleed=0.08, light=(-0.6, -0.7))
    sh.line(ps, shade(c, -0.45), 0.5)
    sh.line([(-0.1, 0.55), (0.05, 0.3), (0.2, 0.25)], shade(c, -0.35), 0.35)


@kind("hill", 4.0, "low rolling hill (background)", "color")
def p_hill(sh, rng, it):
    c = C(it, default="#7fae6a")
    xs = np.linspace(-2.0, 2.0, 14)
    top = [(x, 0.5 + 0.45 * math.cos(x / 2.0 * math.pi / 2) ** 2 + rng.uniform(-0.04, 0.04)) for x in xs]
    sh.wash([(-2.0, 0)] + top + [(2.0, 0)], c, 0.92, bleed=0.05, rim=0.3, light=(0.3, -0.9))
    for _ in range(6):
        sh.dab(rng.uniform(-1.6, 1.6), rng.uniform(0.15, 0.6), 0.08, shade(c, -0.15), 0.4)


@kind("mountain", 2.4, "mountain with optional snow cap (far background)", "color, snow")
def p_mountain(sh, rng, it):
    c = C(it, default="#8496a8")
    peak = rng.uniform(-0.25, 0.25)
    ps = [(-1.2, 0), (-0.6, 0.45), (peak, 1.0), (0.55, 0.5), (1.2, 0)]
    sh.wash(ps, c, 0.95, bleed=0.04, rim=0.35, light=(-0.7, -0.4))
    sh.wash([(peak, 1.0), (0.55, 0.5), (1.2, 0), (peak + 0.1, 0)], shade(c, -0.18), 0.55, bleed=0.04)
    if it.get("snow", True):
        sh.wash([(peak - 0.2, 0.78), (peak, 1.0), (peak + 0.18, 0.8), (peak + 0.05, 0.74)], (246, 248, 250), 0.95, bleed=0.04)


@kind("cloud", 2.2, "soft cloud (sky)", "color")
def p_cloud(sh, rng, it):
    c = C(it, default="#fbfbf8")
    for x, y, r in ((-0.55, 0.3, 0.28), (-0.15, 0.48, 0.38), (0.3, 0.42, 0.32), (0.65, 0.28, 0.24)):
        sh.wash(ellipse(x, y, r * 1.2, r, 14, rng), c, 0.85, bleed=0.12, rim=0.2, light=(0.2, -0.9))
    sh.wash([(-0.85, 0.08), (0.9, 0.08), (0.8, 0.22), (-0.8, 0.22)], shade(c, -0.12), 0.35, bleed=0.1, rim=0.1)


@kind("sun", 1.0, "sun with a soft glow (put it far: z 500)", "color")
def p_sun(sh, rng, it):
    c = C(it, default="#fff2b0")
    for k, op in ((0.5, 0.12), (0.38, 0.2), (0.26, 0.4)):
        sh.wash(ellipse(0, 0.5, k, k, 24, rng, 0.02), c, op, bleed=0.04, rim=0.0, grain=0.1)
    sh.wash(ellipse(0, 0.5, 0.16, 0.16, 24, rng, 0.01), shade(c, 0.4), 0.95, bleed=0.02, rim=0.1)


@kind("house", 1.2, "small house with a roof", "color, roof")
def p_house(sh, rng, it):
    w, r = C(it, default="#e9d7b0"), C(it, "roof", "#b5452f")
    sh.wash([(-0.45, 0), (0.45, 0), (0.45, 0.55), (-0.45, 0.55)], w, 0.95, bleed=0.04, light=(-0.7, -0.3))
    sh.wash([(-0.55, 0.52), (0.55, 0.52), (0, 0.95)], r, 0.95, bleed=0.04, light=(-0.7, -0.5))
    sh.wash([(-0.1, 0), (0.1, 0), (0.1, 0.3), (-0.1, 0.3)], (120, 80, 50), 0.95, bleed=0.03)
    for x in (-0.3, 0.3):
        sh.wash([(x - 0.08, 0.28), (x + 0.08, 0.28), (x + 0.08, 0.42), (x - 0.08, 0.42)], (120, 170, 200), 0.9, bleed=0.03)
    sh.line([(-0.45, 0), (-0.45, 0.55), (0.45, 0.55), (0.45, 0)], (70, 55, 45), 0.45, curve=False)
    sh.line([(-0.55, 0.52), (0, 0.95), (0.55, 0.52)], (70, 45, 35), 0.45, curve=False)


@kind("hut", 1.2, "straw hut", "color, roof")
def p_hut(sh, rng, it):
    w, r = C(it, default="#c79a62"), C(it, "roof", "#d8b56a")
    sh.wash([(-0.4, 0), (0.4, 0), (0.4, 0.45), (-0.4, 0.45)], w, 0.95, bleed=0.04, light=(-0.7, -0.3))
    sh.wash([(-0.6, 0.4), (0.6, 0.4), (0, 0.98)], r, 0.95, bleed=0.06, light=(-0.6, -0.6))
    for k in range(9):
        x = -0.5 + k * 0.125
        sh.line([(x, 0.42), (x * 0.3, 0.9)], shade(r, -0.3), 0.3, curve=False)
    sh.wash([(-0.1, 0), (0.1, 0), (0.1, 0.28), (-0.1, 0.28)], (60, 40, 25), 0.95, bleed=0.03)


def _wheel(sh, rng, x, y, r):
    sh.wash(ellipse(x, y, r, r, 16, rng, 0.02), (40, 36, 34), 0.98, bleed=0.02, rim=0.2)
    sh.wash(ellipse(x, y, r * 0.45, r * 0.45, 12, rng, 0.02), (150, 150, 145), 0.95, bleed=0.02)


@kind("jeep", 1.8, "open jeep, side view facing right (view: front for the front)", "color, view")
def p_jeep(sh, rng, it):
    c = C(it, default="#c8352e")
    ink = (50, 30, 28)
    if it.get("view") == "front":
        sh.wash([(-0.5, 0.18), (0.5, 0.18), (0.48, 0.62), (-0.48, 0.62)], c, 0.97, bleed=0.03, light=(-0.6, -0.5))
        sh.wash([(-0.4, 0.62), (0.4, 0.62), (0.36, 0.9), (-0.36, 0.9)], (150, 200, 220), 0.7, bleed=0.03)
        sh.line([(-0.4, 0.62), (-0.36, 0.92), (0.36, 0.92), (0.4, 0.62)], ink, 0.5, curve=False)
        for x in (-0.3, 0.3):
            sh.wash(ellipse(x, 0.4, 0.09, 0.09, 12, rng, 0.02), (255, 244, 200), 0.98, bleed=0.02)
        for k in range(5):
            sh.line([(-0.12 + k * 0.06, 0.3), (-0.12 + k * 0.06, 0.5)], shade(c, -0.45), 0.35, curve=False)
        for x in (-0.42, 0.42):
            sh.wash([(x - 0.09, 0), (x + 0.09, 0), (x + 0.09, 0.22), (x - 0.09, 0.22)], (40, 36, 34), 0.98, bleed=0.02)
        sh.line([(-0.5, 0.18), (-0.48, 0.62), (0.48, 0.62), (0.5, 0.18), (-0.5, 0.18)], ink, 0.5, curve=False)
        return
    body = [(-0.85, 0.18), (0.85, 0.18), (0.88, 0.42), (0.45, 0.46), (0.3, 0.6), (-0.85, 0.6)]
    sh.wash(body, c, 0.97, bleed=0.03, light=(-0.6, -0.6))
    sh.wash([(-0.85, 0.18), (0.85, 0.18), (0.85, 0.27), (-0.85, 0.27)], shade(c, -0.3), 0.8, bleed=0.03)
    sh.line(body + [body[0]], ink, 0.5, curve=False)
    sh.line([(0.28, 0.6), (0.18, 0.92)], ink, 0.5, curve=False)                 # windscreen frame
    sh.wash([(0.22, 0.62), (0.27, 0.62), (0.18, 0.88), (0.14, 0.88)], (160, 205, 225), 0.8, bleed=0.02)
    sh.line([(-0.62, 0.6), (-0.6, 0.95), (0.05, 0.95), (0.08, 0.6)], ink, 0.45, curve=False)   # roll bar
    sh.wash(ellipse(0.83, 0.37, 0.05, 0.05, 10, rng, 0.02), (255, 244, 200), 0.98, bleed=0.02)
    for x in (-0.52, 0.55):
        _wheel(sh, rng, x, 0.17, 0.17)


@kind("boat", 2.0, "small wooden boat, side view", "color")
def p_boat(sh, rng, it):
    c = C(it, default="#9a6a3c")
    sh.wash([(-0.95, 0.4), (0.95, 0.4), (0.7, 0.05), (-0.7, 0.05)], c, 0.97, bleed=0.03, light=(-0.6, -0.6))
    sh.line([(-0.95, 0.4), (0.95, 0.4), (0.7, 0.05), (-0.7, 0.05), (-0.95, 0.4)], (60, 40, 30), 0.5, curve=False)
    sh.line([(-0.85, 0.28), (0.85, 0.28)], shade(c, -0.35), 0.3, curve=False)
    if it.get("sail", True):
        sh.line([(0, 0.4), (0, 1.0)], (70, 50, 40), 0.5, curve=False)
        sh.wash([(0.03, 0.95), (0.03, 0.48), (0.6, 0.48)], (245, 240, 228), 0.95, bleed=0.04)


@kind("bird", 1.8, "flying bird (two wing shapes alternate = flapping)", "color")
def p_bird(sh, rng, it):
    c = C(it, default="#3a3a40")
    up = it.get("_variant", 0) % 2 == 0
    yw = 0.85 if up else 0.15
    sh.line([(-0.85, yw), (-0.35, 0.6 if up else 0.35), (0, 0.45)], c, 1.0, taper=(0.4, 1))
    sh.line([(0, 0.45), (0.35, 0.6 if up else 0.35), (0.85, yw)], c, 1.0, taper=(1, 0.4))
    sh.wash(ellipse(0, 0.45, 0.12, 0.07, 10, rng), c, 0.95, bleed=0.03)


def _face(sh, rng, x, y, s, skin, look=(0.0, 0.0), grin=True):
    for ex in (-0.28, 0.28):
        sh.wash(ellipse(x + ex * s, y + 0.1 * s, 0.24 * s, 0.27 * s, 14, rng, 0.02), (255, 255, 252), 0.98, bleed=0.02, rim=0.15)
        sh.wash(ellipse(x + ex * s + look[0] * s * 0.08, y + 0.08 * s + look[1] * s * 0.08, 0.11 * s, 0.13 * s, 12, rng, 0.02),
                (35, 28, 26), 0.98, bleed=0.02)
        sh.dab(x + ex * s + 0.04 * s, y + 0.15 * s, 0.035 * s, (255, 255, 255), 0.95)
    if grin:
        sh.wash([(x - 0.3 * s, y - 0.25 * s), (x + 0.3 * s, y - 0.25 * s), (x + 0.18 * s, y - 0.47 * s),
                 (x - 0.18 * s, y - 0.47 * s)], (150, 40, 50), 0.95, bleed=0.03)
        sh.wash([(x - 0.14 * s, y - 0.4 * s), (x + 0.14 * s, y - 0.4 * s), (x, y - 0.47 * s)], (235, 110, 120), 0.9, bleed=0.03)
    else:
        sh.line([(x - 0.18 * s, y - 0.32 * s), (x, y - 0.38 * s), (x + 0.18 * s, y - 0.32 * s)], (60, 30, 30), 0.35)


@kind("monkey", 0.9, "cartoon monkey (pose: hang | sit | run)", "color, pose")
def p_monkey(sh, rng, it):
    fur, skin = C(it, default="#7a4d2b"), hexcol(it.get("skin"), (232, 196, 160))
    ink = shade(fur, -0.5)
    pose = it.get("pose", "sit")
    hy = 0.66
    if pose == "hang":                                   # arms up holding something above the head
        for s in (-1, 1):
            sh.line([(0.12 * s, 0.55), (0.2 * s, 0.82), (0.08 * s, 0.99)], fur, 1.6)
    else:
        for s in (-1, 1):
            sh.line([(0.14 * s, 0.5), (0.3 * s, 0.38), (0.33 * s, 0.22 if pose == "sit" else 0.5)], fur, 1.5)
    for s in (-1, 1):                                    # legs
        end = (0.25 * s, 0.03) if pose != "hang" else (0.15 * s, 0.02)
        sh.line([(0.08 * s, 0.25), (0.22 * s, 0.14), end], fur, 1.6)
    sh.line([(-0.1, 0.22), (-0.32, 0.18), (-0.42, 0.34), (-0.36, 0.46)], fur, 0.8, taper=(1, 0.5))    # tail
    sh.wash(ellipse(0, 0.36, 0.2, 0.17, 14, rng), fur, 0.97, bleed=0.04, light=(-0.6, -0.6))
    sh.wash(ellipse(0, 0.34, 0.11, 0.1, 12, rng), skin, 0.9, bleed=0.04)
    for s in (-1, 1):
        sh.wash(ellipse(0.24 * s, hy + 0.04, 0.08, 0.08, 10, rng), fur, 0.97, bleed=0.03)
        sh.wash(ellipse(0.24 * s, hy + 0.04, 0.045, 0.045, 10, rng), skin, 0.9, bleed=0.03)
    sh.wash(ellipse(0, hy, 0.21, 0.19, 16, rng), fur, 0.97, bleed=0.04, light=(-0.6, -0.6))
    sh.wash(ellipse(0, hy - 0.03, 0.15, 0.13, 14, rng), skin, 0.95, bleed=0.03)
    _face(sh, rng, 0, hy - 0.01, 0.17, skin, look=tuple(it.get("look", (0.3, 0))))
    sh.line(ellipse(0, hy, 0.21, 0.19, 14, rng, 0.03) + [ellipse(0, hy, 0.21, 0.19, 14, rng, 0.03)[0]], ink, 0.3)


@kind("person", 0.45, "simple ball-head person (pose: stand | wave | walk)", "color (shirt), skin, hair, pose")
def p_person(sh, rng, it):
    shirt, skin = C(it, default="#3c78b5"), hexcol(it.get("skin"), (232, 180, 140))
    hair, ink = hexcol(it.get("hair"), (50, 35, 30)), (45, 35, 32)
    pose = it.get("pose", "stand")
    walk = pose == "walk"
    sh.line([(-0.06, 0.38), (-0.12 if walk else -0.07, 0.02)], (60, 60, 80), 1.4)
    sh.line([(0.06, 0.38), (0.12 if walk else 0.07, 0.02)], (60, 60, 80), 1.4)
    sh.wash([(-0.15, 0.36), (0.15, 0.36), (0.13, 0.7), (-0.13, 0.7)], shirt, 0.97, bleed=0.03, light=(-0.6, -0.5))
    sh.line([(-0.13, 0.66), (-0.22, 0.5), (-0.2, 0.38)], skin, 1.0)
    if pose == "wave":
        sh.line([(0.13, 0.66), (0.25, 0.8), (0.24, 0.95)], skin, 1.0)
    else:
        sh.line([(0.13, 0.66), (0.22, 0.5), (0.2, 0.38)], skin, 1.0)
    sh.wash(ellipse(0, 0.83, 0.15, 0.15, 16, rng, 0.02), skin, 0.98, bleed=0.03, light=(-0.6, -0.6))
    sh.wash(ellipse(0, 0.93, 0.15, 0.07, 12, rng), hair, 0.95, bleed=0.03)
    _face(sh, rng, 0, 0.81, 0.11, skin, grin=it.get("grin", True))


@kind("branch", 3.0, "tree branch with leaves sticking out sideways (y = its height above ground)", "color, trunk")
def p_branch(sh, rng, it):
    g, tr = C(it, default="#4f9a3c"), C(it, "trunk", "#6b4528")
    sh.wash([(-1.5, 0.3), (1.45, 0.5), (1.45, 0.62), (-1.5, 0.62)], tr, 0.95, bleed=0.04, light=(0, -0.9))
    sh.line([(-1.5, 0.58), (0, 0.6), (1.45, 0.58)], shade(tr, -0.4), 0.5)
    for x in np.linspace(-0.9, 1.4, 6):
        y = 0.55 + rng.uniform(0.1, 0.35)
        leaf = ellipse(x, y, 0.22, 0.1, 10, rng, 0.05, rot=rng.uniform(-0.6, 0.6))
        sh.wash(leaf, shade(g, rng.uniform(-0.2, 0.1)), 0.92, bleed=0.08)


@kind("image", 1.0, "YOUR OWN picture (PNG with a transparent background looks best), painted edge", "file")
def p_image(sh, rng, it):
    pass   # handled in paint_item


def paint_item(it, px_h, variant, brush, base):
    """paint one item once at px_h pixels tall -> RGBA (bottom-centre anchor at (W/2, H - pad))"""
    k = KINDS[it["kind"]]
    seed = int(it.get("seed", 0)) * 1009 + variant * 7919 + 17
    rng = np.random.default_rng(seed)
    if it["kind"] == "image":
        im = Image.open(os.path.join(base, it["file"])).convert("RGBA")
        asp = im.width / im.height
        sh = Sheet(asp, px_h, rng, brush)
        im = im.resize((sh.w, sh.h), Image.LANCZOS)
        arr = np.asarray(im, np.float32)
        sh.rgb[sh.pad:sh.pad + sh.h, sh.pad:sh.pad + sh.w] = arr[..., :3]
        sh.a[sh.pad:sh.pad + sh.h, sh.pad:sh.pad + sh.w] = arr[..., 3] / 255
        if arr[..., 3].min() > 250:          # an opaque photo: soft painted edge
            m = sh._mask([sh._deform(np.array([(sh.pad, sh.pad), (sh.pad + sh.w, sh.pad), (sh.pad + sh.w, sh.pad + sh.h),
                                               (sh.pad, sh.pad + sh.h)], float), sh.h * 0.012)], blur=1.0)
            sh.a *= m
        sh.rgb *= (1 - 0.12 * sh.grain[..., None])
        return sh.image(), sh.pad
    it = dict(it, _variant=variant)
    sh = Sheet(k["aspect"] * float(it.get("stretch", 1.0)), px_h, rng, brush)
    k["f"](sh, rng, it)
    return sh.image(), sh.pad


# =============================================================================================== the film
class Film:
    def __init__(self, data, base, tier="phone", S=None, fps=None, quiet=True):
        self.d = data
        self.base = base
        q = TIERS[tier]
        self.tier = tier
        S = S or q["S"]
        self.fps = int(fps or data.get("fps_override") or q["fps"])
        fmt = data.get("format", "16:9")
        self.W, self.H = (int(S * 16 / 9) // 2 * 2, S) if fmt == "16:9" else ((S, int(S * 16 / 9) // 2 * 2) if fmt == "9:16" else (S, S))
        self.dur = float(data.get("duration", 8))
        self.N = int(round(self.dur * self.fps))
        self.brush = Brush(data.get("brush"))
        self.F = self.H * float(data.get("lens", 1.1))           # focal length in px (bigger = more zoomed)
        self.horizon = float(data.get("horizon", 0.5))
        self.variants = int(data.get("variants", q["variants"]))
        self.boil = float(data.get("boil", 8))                   # line-boil rate (changes per second), 0 = off
        sky = data.get("sky", {})
        self.sky_top = hexcol(sky.get("top"), (150, 205, 222))
        self.sky_bot = hexcol(sky.get("bottom"), (238, 234, 210))
        self.haze = hexcol(sky.get("haze"), mix(self.sky_bot, self.sky_top, 0.25))
        self.fog = sky.get("fog", [25, 140, 0.65])                # start z, full z, max mix
        gr = data.get("ground", {})
        self.ground_far = hexcol(gr.get("far"), (150, 186, 110))
        self.ground_near = hexcol(gr.get("near"), (98, 150, 70))
        self.paper = hexcol(data.get("paper"), PAPERS.get(str(data.get("paper", "warm")), PAPERS["warm"]))
        self.items = self._expand(data.get("items", []), data.get("scatter", []))
        self.strips = data.get("strips", [])
        self.ropes = data.get("ropes", [])
        self.parts = data.get("particles", [])
        self.texts = data.get("text", [])
        self.cam_keys = sorted(data.get("camera", [{"t": 0}]), key=lambda k: k.get("t", 0))
        self.cache_dir = os.path.join(base, ".paint_cache")
        self._sprites = {}
        self._bg = None
        self._grain = None
        self._strip_tex = {}
        self.quiet = quiet

    # ------------------------------------------------------------------ items
    def _expand(self, items, scat):
        out = [dict(it) for it in items]
        for n, it in enumerate(out):
            it.setdefault("seed", n + 1)
            it.setdefault("id", f"i{n + 1}")
        for si, s in enumerate(scat if isinstance(scat, list) else [scat]):
            rng = np.random.default_rng(int(s.get("seed", 100 + si)))
            xr, zr, sr = s.get("x", [-20, 20]), s.get("z", [10, 60]), s.get("size", [3, 6])
            avoid = s.get("avoid_x")
            k = 0
            tries = 0
            while k < int(s.get("n", 10)) and tries < 5000:
                tries += 1
                x, z = rng.uniform(*xr), rng.uniform(*zr)
                if avoid and avoid[0] < x < avoid[1]:
                    continue
                it = {kk: v for kk, v in s.items() if kk not in ("n", "x", "y", "z", "size", "seed", "avoid_x", "colors")}
                if s.get("y"):
                    it["y"] = round(rng.uniform(*s["y"]), 2)
                it.update({"x": round(x, 2), "z": round(z, 2), "size": round(rng.uniform(*sr), 2),
                           "seed": int(rng.integers(1, 10 ** 6)), "id": f"s{si}_{k}", "flip": bool(rng.random() < 0.5)})
                if s.get("colors"):
                    it["color"] = s["colors"][int(rng.integers(0, len(s["colors"])))]
                out.append(it)
                k += 1
        return out

    def item_at(self, it, t):
        x, y, z = float(it.get("x", 0)), float(it.get("y", 0)), float(it.get("z", 20))
        if it.get("path"):
            p = lerp_keys(sorted(it["path"], key=lambda k: k.get("t", 0)), t, ["x", "y", "z"], {"x": x, "y": y, "z": z})
            x, y, z = p["x"], p["y"], p["z"]
        rot, dy, sx = 0.0, 0.0, 1.0
        act = it.get("act")
        sp = float(it.get("speed", 1.0))
        if act == "pendulum":                      # hangs from "anchor" [x, y, z] on a vine of "length"
            ax, ay, az = it["anchor"]
            L = float(it.get("length", 3))
            th = math.radians(float(it.get("amp", 30))) * math.sin(t * sp * 2.2 + float(it.get("phase", 0)))
            x, z = ax + L * math.sin(th), az
            y = ay - L * math.cos(th) - float(it.get("size", 1))
            rot = math.degrees(th)
        elif act == "swing":
            rot = float(it.get("amp", 28)) * math.sin(t * sp * 2.2 + it.get("seed", 0))
        elif act == "bob":
            dy = float(it.get("amp", 0.15)) * math.sin(t * sp * 3.0 + it.get("seed", 0))
        elif act == "bounce":
            dy = float(it.get("amp", 0.12)) * abs(math.sin(t * sp * 9.0))
        elif act == "sway":
            rot = float(it.get("amp", 4)) * math.sin(t * sp * 1.6 + it.get("seed", 0) * 0.7)
        elif act == "spin":
            rot = (t * sp * 90) % 360
        if it.get("appear") is not None:
            a = float(it["appear"])
            k = smooth((t - a) / 0.35)
            sx *= k
        return x, y + dy, z, rot, sx

    # ------------------------------------------------------------------ camera
    def cam(self, t):
        c = lerp_keys(self.cam_keys, t, ["x", "y", "z", "tilt", "zoom", "roll"],
                      {"x": 0.0, "y": 1.6, "z": 0.0, "tilt": 0.0, "zoom": 1.0, "roll": 0.0})
        sh = float(self.d.get("shake", 0))
        if sh:
            c["x"] += sh * 0.04 * math.sin(t * 23.1)
            c["y"] += sh * 0.05 * math.sin(t * 31.7 + 1)
        return c

    def proj(self, c, x, y, z):
        dz = z - c["z"]
        if dz < 0.3:
            return None
        F = self.F * c["zoom"]
        hy = self.H * (self.horizon + c["tilt"])
        return (self.W / 2 + (x - c["x"]) * F / dz, hy - (y - c["y"]) * F / dz, F / dz)

    # ------------------------------------------------------------------ cached pictures
    def _grain_img(self):
        if self._grain is None:
            rng = np.random.default_rng(7)
            g = value_noise(self.W, self.H, self.H / 6, rng, 4) * 0.6 + value_noise(self.W, self.H, max(2.5, self.H / 300), rng, 1) * 0.25
            fib = Image.fromarray((rng.random((self.H // 3 + 1, self.W // 3 + 1)) * 255).astype(np.uint8)).resize(
                (self.W, self.H), Image.BICUBIC).filter(ImageFilter.GaussianBlur(0.6))
            g = g * 0.8 + np.asarray(fib, np.float32) / 255 * 0.2
            self._grain = (1 - 0.06 * (g - g.mean()) / (g.std() + 1e-6) * 0.5).clip(0.8, 1.1).astype(np.float32)
        return self._grain

    def background(self, c):
        """sky + ground painted once at a larger size, then shifted with the horizon"""
        if self._bg is None:
            W, H = self.W, self.H * 2
            rng = np.random.default_rng(3)
            sh = Sheet(W / H, H, rng, self.brush, pad=0.0)
            hy = H // 2
            yy = np.arange(sh.H)[:, None].astype(np.float32)
            k = np.clip(yy / hy, 0, 1)
            sky = np.array(self.sky_top) * (1 - k[..., None]) + np.array(self.sky_bot) * k[..., None]
            gk = np.clip((yy - hy) / (H - hy), 0, 1) ** 0.6
            gnd = np.array(self.ground_far) * (1 - gk[..., None]) + np.array(self.ground_near) * gk[..., None]
            img = np.where(yy[..., None] < hy, np.broadcast_to(sky, (sh.H, 1, 3)), np.broadcast_to(gnd, (sh.H, 1, 3)))
            img = np.broadcast_to(img, (sh.H, sh.W, 3)).astype(np.float32).copy()
            n = value_noise(sh.W, sh.H, H / 10, rng, 3)
            img *= (0.93 + 0.12 * n)[..., None]
            for i in range(10):                                   # brushy streaks in the sky and on the ground
                y0 = rng.uniform(0.15, 0.95) * hy if i < 5 else hy + rng.uniform(0.05, 0.9) * (H - hy)
                xs = np.linspace(-0.2 * W, 1.2 * W, 6)
                band = [(x, y0 + rng.uniform(-H * 0.01, H * 0.01)) for x in xs]
                th = H * rng.uniform(0.01, 0.025)
                poly = band + [(x, y + th) for x, y in band[::-1]]
                m = sh._mask([poly], blur=H * 0.006)
                tint = np.array(self.sky_top if i < 5 else self.ground_near) * (0.94 if i % 2 else 1.04)
                img = img * (1 - 0.25 * m[..., None]) + tint * 0.25 * m[..., None]
            self._bg = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
        return self._bg

    def sprite(self, it, px_h, variant):
        """cached painted picture of an item. Painted at a size step so resizes stay sharp."""
        # painted at half-octave size steps (16, 23, 32, 45, 64 ...), so a growing item is repainted only a few times
        P = int(min(2 ** (math.ceil(math.log2(max(16.0, px_h)) * 2) / 2), self.H * 1.6))
        key = (it["id"], P, variant)
        if key in self._sprites:
            return self._sprites[key]
        spec = {k: v for k, v in it.items() if k not in ("path", "act", "speed", "amp", "appear", "flip", "blur")}
        h = hashlib.md5((json.dumps(spec, sort_keys=True, default=str) + json.dumps(self.brush.p, sort_keys=True)
                         + f"|{P}|{variant}|{CODE_SIG}").encode()).hexdigest()[:16]
        fn = os.path.join(self.cache_dir, h + ".png")
        im, pad = None, None
        if os.path.exists(fn):
            try:
                im = Image.open(fn)
                im.load()
                pad = int(im.info.get("pad", "0"))
            except Exception:
                im = None
        if im is None:
            im, pad = paint_item(it, P, variant, self.brush, self.base)
            try:
                os.makedirs(self.cache_dir, exist_ok=True)
                from PIL import PngImagePlugin
                info = PngImagePlugin.PngInfo()
                info.add_text("pad", str(pad))
                im.save(fn, pnginfo=info)
            except Exception:
                pass
        if it.get("flip"):
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        self._sprites[key] = (im, pad, P)
        return self._sprites[key]

    def strip_tex(self, s):
        k = json.dumps(s, sort_keys=True)
        if k not in self._strip_tex:
            rng = np.random.default_rng(int(s.get("seed", 5)))
            col = hexcol(s.get("color"), (125, 88, 56) if s.get("kind", "road") == "road" else (90, 160, 200))
            n = value_noise(self.W, self.H, self.H / 14, rng, 3)
            st = value_noise(self.W, self.H, self.H / 60, rng, 2)
            arr = np.array(col, np.float32)[None, None] * (0.85 + 0.25 * n[..., None]) * (0.95 + 0.08 * st[..., None])
            self._strip_tex[k] = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        return self._strip_tex[k]

    # ------------------------------------------------------------------ one frame
    def frame(self, f):
        t = f / self.fps
        c = self.cam(t)
        W, H = self.W, self.H
        hy = int(round(H * (self.horizon + c["tilt"])))
        bg = self.background(c)
        canvas = Image.new("RGB", (W, H))
        canvas.paste(bg.crop((0, H - hy, W, 2 * H - hy)), (0, 0))
        # ground strips (road, river): projected per frame, filled with a painted texture
        for s in self.strips:
            self._draw_strip(canvas, s, c, t)
        vb = int(t * self.boil) if self.boil > 0 else 0
        # depth sort: far first
        draws = []
        for it in self.items:
            if t < float(it.get("from", -1e9)) or t > float(it.get("until", 1e9)):
                continue
            x, y, z, rot, sx = self.item_at(it, t)
            pr = self.proj(c, x, y, z)
            if pr is None or sx <= 0.01:
                continue
            px, py, k = pr
            h = float(it.get("size", 3)) * k
            if h < 3 or h > H * 6:
                continue
            asp = KINDS[it["kind"]]["aspect"] * float(it.get("stretch", 1.0))
            if px + h * asp < -W * 0.2 or px - h * asp > W * 1.2 or py - h > H * 1.2 or py < -H * 0.2:
                continue
            draws.append((z - c["z"], it, px, py, h, rot, sx))
        draws.sort(key=lambda d: -d[0] - (1000 if self.items_far(d[1]) else 0))
        fog0, fog1, fogm = self.fog
        near = canvas
        fg_layer = None
        for dz, it, px, py, h, rot, sx in draws:
            v = (vb + int(it.get("seed", 0))) % self.variants if (self.variants > 1 and it.get("boil", True)) else 0
            im, pad, P = self.sprite(it, h, v)
            sc = h / P
            nw, nh = max(1, int(im.width * sc * sx)), max(1, int(im.height * sc))
            spr = im.resize((nw, nh), Image.BILINEAR)
            top = it.get("pivot") == "top"
            pvx, pvy = nw / 2, (pad * sc if top else nh - pad * sc)          # pivot inside the sprite
            scx, scy = px, (py - h if top else py)                            # pivot on screen
            if rot:
                D = int(2 * max(nw, nh)) + 4
                sq = Image.new("RGBA", (D, D))
                sq.paste(spr, (int(D / 2 - pvx), int(D / 2 - pvy)))
                spr = sq.rotate(rot, resample=Image.BILINEAR)
                pvx = pvy = D / 2
            fk = 0.0 if it.get("sky") else fogm * smooth((dz - fog0) / max(1e-6, fog1 - fog0))
            if fk > 0.01:
                a = np.asarray(spr, np.float32)
                a[..., :3] = a[..., :3] * (1 - fk) + np.array(self.haze, np.float32) * fk
                spr = Image.fromarray(a.astype(np.uint8), "RGBA")
            blur = it.get("blur")
            if blur is None and dz < float(self.d.get("focus_near", 0)):
                blur = (float(self.d["focus_near"]) - dz) / float(self.d["focus_near"]) * 0.012 * H
            if blur and blur > 0.6:
                spr = spr.filter(ImageFilter.GaussianBlur(float(blur)))
            ox, oy = int(round(scx - pvx)), int(round(scy - pvy))
            canvas.paste(spr, (ox, oy), spr)
        for r in self.ropes:
            if float(r.get("from_t", -1e9)) <= t <= float(r.get("until", 1e9)):
                self._draw_rope(canvas, r, c, t)
        for p in self.parts:
            self._draw_particles(canvas, p, c, t)
        c2 = self.cam(t + 1.0 / self.fps)
        p0, p1 = self.proj(c, c["x"], c["y"], c["z"] + 12), self.proj(c2, c["x"], c["y"], c["z"] + 12)
        if p0 and p1:
            spd = abs(p1[0] - p0[0])                           # screen px per frame at mid depth
            if spd > self.W * 0.012:
                k = min(16, int(spd / (self.W * 0.006)))
                canvas = canvas.resize((max(8, self.W // k), self.H), Image.BILINEAR).resize((self.W, self.H), Image.BILINEAR)
        arr = np.asarray(canvas, np.float32) * self._grain_img()[..., None]
        out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        if c.get("roll"):
            out = out.rotate(c["roll"], resample=Image.BILINEAR, expand=False, fillcolor=self.paper)
        for tx in self.texts:
            self._draw_text(out, tx, t)
        vig = float(self.d.get("vignette", 0.18))
        if vig > 0:
            out = Image.fromarray((np.asarray(out, np.float32) * self._vig(vig)[..., None]).astype(np.uint8))
        return out

    def items_far(self, it):
        return bool(it.get("sky"))

    _vg = None

    def _vig(self, k):
        if self._vg is None:
            yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
            r = np.sqrt(((xx - self.W / 2) / (self.W / 2)) ** 2 + ((yy - self.H / 2) / (self.H / 2)) ** 2) / 1.414
            self._vg = (1 - k * smooth_arr(r)).astype(np.float32)
        return self._vg

    def _draw_strip(self, canvas, s, c, t):
        """a flat band on the ground (road / river) along a centre line [[x, z, width], ...] in world units"""
        P = np.array(s.get("path", [[0, 0, 4], [0, 200, 4]]), float)
        seg = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        u = np.linspace(0, cum[-1], 140)
        xs, zs, ws = (np.interp(u, cum, P[:, i]) for i in range(3))
        tx, tz = np.gradient(xs), np.gradient(zs)
        nl = np.maximum(np.hypot(tx, tz), 1e-6)
        nx, nz = -tz / nl, tx / nl
        Lp, Rp, keep = [], [], []
        for i in range(len(u)):
            a = self.proj(c, xs[i] + nx[i] * ws[i] / 2, 0, zs[i] + nz[i] * ws[i] / 2)
            b = self.proj(c, xs[i] - nx[i] * ws[i] / 2, 0, zs[i] - nz[i] * ws[i] / 2)
            if a and b:
                Lp.append(a[:2])
                Rp.append(b[:2])
                keep.append(i)
        if len(Lp) < 2:
            return
        m = Image.new("L", canvas.size, 0)
        ImageDraw.Draw(m).polygon(Lp + Rp[::-1], fill=255)
        m = m.filter(ImageFilter.GaussianBlur(max(0.8, self.H * 0.0025)))
        canvas.paste(self.strip_tex(s), (0, 0), m)
        d = ImageDraw.Draw(canvas)
        if s.get("kind", "road") == "road":                     # wheel ruts
            col = shade(hexcol(s.get("color"), (125, 88, 56)), -0.3)
            for off in (-0.22, 0.22):
                pts = []
                for i in keep:
                    p = self.proj(c, xs[i] + nx[i] * ws[i] * off, 0, zs[i] + nz[i] * ws[i] * off)
                    if p:
                        pts.append((p[0], p[1], p[2]))
                for (x0, y0, k0), (x1, y1, _) in zip(pts, pts[1:]):
                    d.line([(x0, y0), (x1, y1)], fill=col, width=max(1, int(k0 * 0.12)))
        else:                                                    # water: drifting light streaks
            rng = np.random.default_rng(int(t * 6))
            for _ in range(18):
                i = int(rng.integers(0, len(u)))
                o = rng.uniform(-0.35, 0.35) * ws[i]
                p = self.proj(c, xs[i] + nx[i] * o, 0, zs[i] + nz[i] * o)
                if p:
                    L2 = p[2] * 0.6
                    d.line([(p[0] - L2, p[1]), (p[0] + L2, p[1])], fill=(225, 240, 246), width=max(1, int(p[2] * 0.05)))

    def _anchor(self, ref, t, c):
        if isinstance(ref, str):
            it = next((i for i in self.items if i["id"] == ref), None)
            if it is None:
                return None
            x, y, z, rot, _ = self.item_at(it, t)
            sz = float(it.get("size", 3))
            if it.get("pivot") == "top":
                return (x, y + sz * 0.98 * math.cos(math.radians(rot)), z), sz, rot
            return (x, y + sz * 0.5, z), sz, rot
        return (tuple(ref), 1.0, 0.0)

    def _draw_rope(self, canvas, r, c, t):
        """a vine / rope / string between a fixed point and an item (the item swings from its top)"""
        a = self.proj(c, *r["from"])
        it = next((i for i in self.items if i["id"] == r.get("to")), None)
        if a is None or it is None:
            return
        x, y, z, rot, _ = self.item_at(it, t)
        pr = self.proj(c, x, y, z)
        if pr is None:
            return
        h = float(it.get("size", 3)) * pr[2]
        b = (pr[0], pr[1] - h * 0.97)           # the item's top = its pivot when it swings
        col = hexcol(r.get("color"), (90, 70, 40))
        d = ImageDraw.Draw(canvas)
        w = max(1, int(float(r.get("width", 0.06)) * pr[2]))
        mid = ((a[0] + b[0]) / 2 + w, (a[1] + b[1]) / 2)
        pts = catmull(np.array([a[:2], mid, b]), 6)
        d.line([tuple(p) for p in pts], fill=col, width=w, joint="curve")

    def _draw_particles(self, canvas, p, c, t):
        """bursts of painted blobs from an item: mud, water splash, dust, leaves"""
        t0, t1 = float(p.get("t0", 0)), float(p.get("t1", self.dur))
        if t < t0:
            return
        it = next((i for i in self.items if i["id"] == p.get("from")), None)
        rate, life = float(p.get("rate", 12)), float(p.get("life", 0.8))
        col = hexcol(p.get("color"), (110, 76, 46))
        g = float(p.get("gravity", 9.0))
        rng = np.random.default_rng(int(p.get("seed", 9)))
        n = int((t1 - t0) * rate)
        births = np.sort(rng.uniform(t0, t1, n))
        v = rng.normal(0, 1, (n, 3)) * np.array(p.get("spread", [1.5, 1.0, 1.0])) + np.array(p.get("vel", [0, 3.0, 0]))
        offs = rng.uniform(-1, 1, (n, 3)) * np.array(p.get("area", [0.8, 0.1, 0.5]))
        sizes = rng.uniform(0.08, 0.2, n) * float(p.get("size", 1.0))
        d = ImageDraw.Draw(canvas, "RGBA")
        for i in range(n):
            age = t - births[i]
            if age < 0 or age > life:
                continue
            if it is not None:
                ox, oy, oz, _, _ = self.item_at(it, births[i])
            else:
                ox, oy, oz = p.get("at", [0, 0, 20])
            x = ox + offs[i, 0] + v[i, 0] * age
            y = max(0.0, oy + offs[i, 1] + v[i, 1] * age - 0.5 * g * age * age)
            z = oz + offs[i, 2] + v[i, 2] * age
            pr = self.proj(c, x, y, z)
            if pr is None:
                continue
            r = sizes[i] * pr[2] * (1 - 0.4 * age / life)
            if r < 0.6:
                continue
            al = int(230 * (1 - (age / life) ** 2))
            cc = shade(col, (i % 5 - 2) * 0.06)
            d.ellipse((pr[0] - r * 1.2, pr[1] - r, pr[0] + r * 1.2, pr[1] + r), fill=cc + (al,))

    def _draw_text(self, out, tx, t):
        a, du = float(tx.get("t", 0)), float(tx.get("d", 2))
        if not (a <= t <= a + du):
            return
        k = min(smooth((t - a) / 0.25), smooth((a + du - t) / 0.25))
        size = int(self.H * float(tx.get("size", 0.08)))
        f = ImageFont.truetype(F_BOLD, size) if os.path.exists(F_BOLD) else ImageFont.load_default()
        d = ImageDraw.Draw(out, "RGBA")
        s = str(tx.get("text", ""))
        bw = d.textbbox((0, 0), s, font=f)
        tw, th = bw[2] - bw[0], bw[3] - bw[1]
        pos = tx.get("pos", "bottom")
        y = {"top": self.H * 0.08, "center": self.H / 2 - th / 2, "bottom": self.H * 0.86 - th}.get(pos, self.H * 0.86 - th)
        x = self.W / 2 - tw / 2
        col = hexcol(tx.get("color"), (255, 255, 255))
        d.text((x + size * 0.05, y + size * 0.06), s, font=f, fill=(30, 25, 20, int(150 * k)))
        d.text((x, y), s, font=f, fill=col + (int(255 * k),))

    # ------------------------------------------------------------------ sound
    def sound(self):
        n = int((self.dur + 0.05) * SR)
        mix_ = np.zeros((n, 2), np.float32)
        voice = None
        if self.d.get("voice"):
            v = read_audio(os.path.join(self.base, self.d["voice"]))[:n]
            v = v * (10 ** ((-16 - rms_db(v)) / 20))
            voice = np.zeros((n, 2), np.float32)
            voice[:len(v)] = v
            mix_ += voice
        m = self.d.get("music")
        if m and m != "none":
            mu = read_audio(os.path.join(self.base, m))
            off = int(float(self.d.get("music_start", 0)) * SR)
            mu = mu[off:off + n]
            if len(mu):
                mu = mu * (10 ** ((float(self.d.get("music_db", -24 if voice is not None else -16)) - rms_db(mu)) / 20))
                if voice is not None:
                    e = env_follow(voice.mean(1))
                    gain = 1 - 0.6 * np.clip(e / (e.max() + 1e-6) * 3, 0, 1)
                    mu = mu * gain[:len(mu), None]
                fo = int(min(1.5, self.dur * 0.15) * SR)
                mu[-fo:] *= np.linspace(1, 0, min(fo, len(mu)))[:, None]
                mix_[:len(mu)] += mu
        for s in self.d.get("sfx", []):
            x = read_audio(os.path.join(self.base, s["file"]))
            a = int(float(s.get("from", 0)) * SR)
            x = x[a:a + int(float(s.get("len", 3)) * SR)]
            x = x * (10 ** ((float(s.get("db", -20)) - rms_db(x)) / 20))
            fo = min(len(x), int(0.15 * SR))
            if fo:
                x[-fo:] *= np.linspace(1, 0, fo)[:, None]
            st = int(float(s["t"]) * SR)
            e = min(n, st + len(x))
            if st < n:
                mix_[st:e] += x[:e - st]
        pk = float(np.abs(mix_).max()) if len(mix_) else 0
        if pk > 0.89:
            mix_ *= 0.89 / pk
        return mix_


def smooth_arr(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# =============================================================================================== writers
class FFmpegWriter:
    def __init__(self, path, W, H, fps, crf=19, preset="veryfast"):
        ff = find_ffmpeg()
        enc = "libx264" if ffmpeg_has(ff, "libx264") else ("libopenh264" if ffmpeg_has(ff, "libopenh264") else "mpeg4")
        args = [ff, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(fps),
                "-i", "-", "-c:v", enc]
        if enc == "libx264":
            args += ["-preset", preset, "-crf", str(crf), "-g", str(fps * 2)]
        elif enc == "libopenh264":
            args += ["-b:v", "6M"]
        else:
            args += ["-q:v", "3"]
        args += ["-pix_fmt", "yuv420p", path]
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE)

    def write(self, frame):
        self.p.stdin.write(frame.tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait() != 0:
            raise RuntimeError("ffmpeg failed while encoding")


class PyAVWriter:
    def __init__(self, path, W, H, fps, audio=None):
        import av
        self.av = av
        self.c = av.open(path, "w")
        try:
            self.vs = self.c.add_stream("libx264", rate=fps)
            self.vs.options = {"crf": "19", "preset": "veryfast"}
        except Exception:
            self.vs = self.c.add_stream("h264", rate=fps)
        self.vs.width, self.vs.height, self.vs.pix_fmt = W, H, "yuv420p"
        self.audio, self.as_ = audio, None
        if audio is not None:
            self.as_ = self.c.add_stream("aac", rate=SR)
            try:
                self.as_.layout = "stereo"
            except Exception:
                pass

    def write(self, frame):
        for p in self.vs.encode(self.av.VideoFrame.from_ndarray(np.asarray(frame), format="rgb24")):
            self.c.mux(p)

    def close(self):
        for p in self.vs.encode():
            self.c.mux(p)
        if self.as_ is not None:
            x = np.ascontiguousarray(self.audio.T.astype(np.float32))
            for i in range(0, x.shape[1], 1024):
                af = self.av.AudioFrame.from_ndarray(np.ascontiguousarray(x[:, i:i + 1024]), format="fltp", layout="stereo")
                af.sample_rate = SR
                for p in self.as_.encode(af):
                    self.c.mux(p)
            for p in self.as_.encode():
                self.c.mux(p)
        self.c.close()


class CV2Writer:
    def __init__(self, path, W, H, fps):
        import cv2
        self.w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        if not self.w.isOpened():
            raise RuntimeError("OpenCV could not open the video file")

    def write(self, frame):
        self.w.write(np.asarray(frame)[..., ::-1].copy())

    def close(self):
        self.w.release()


class AVIWriter:
    """pure-Python Motion-JPEG AVI with PCM sound: always works, plays in VLC and most Android players"""

    def __init__(self, path, W, H, fps, audio=None):
        self.path, self.W, self.H, self.fps, self.audio = path, W, H, fps, audio
        self.frames = []
        self.f = open(path + ".movi.tmp", "wb")

    def add_jpeg(self, d):
        if len(d) % 2:
            d += b"\0"
        self.frames.append(len(d))
        self.f.write(d)

    def write(self, frame):
        b = io.BytesIO()
        frame.save(b, "JPEG", quality=82)
        self.add_jpeg(b.getvalue())

    def close(self):
        self.f.close()
        W, H, fps, nf = self.W, self.H, self.fps, len(self.frames)
        aud = (np.clip(self.audio, -1, 1) * 32767).astype("<i2").tobytes() if self.audio is not None else None
        maxf = max(self.frames) if self.frames else 0
        chunk = lambda tag, data: tag + struct.pack("<I", len(data)) + data + (b"\0" if len(data) % 2 else b"")
        lst = lambda tag, data: b"LIST" + struct.pack("<I", len(data) + 4) + tag + data
        ns = 2 if aud else 1
        avih = struct.pack("<IIIIIIIIIIIIII", int(1e6 / fps), maxf * fps, 0, 0x10 | 0x100, nf, 0, ns, maxf, W, H, 0, 0, 0, 0)
        strh_v = b"vids" + b"MJPG" + struct.pack("<IHHIIIIIIIIhhhh", 0, 0, 0, 0, 1, fps, 0, nf, maxf, 0xFFFFFFFF, 0, 0, 0, W, H)
        strf_v = struct.pack("<IiiHHIIiiII", 40, W, H, 1, 24, struct.unpack("<I", b"MJPG")[0], W * H * 3, 0, 0, 0, 0)
        hdrl = chunk(b"avih", avih) + lst(b"strl", chunk(b"strh", strh_v) + chunk(b"strf", strf_v))
        ba = 4
        if aud:
            strh_a = b"auds" + b"\0\0\0\0" + struct.pack("<IHHIIIIIIIIhhhh", 0, 0, 0, 0, 1, SR, 0, len(aud) // ba,
                                                         SR * ba, 0xFFFFFFFF, ba, 0, 0, 0, 0)
            strf_a = struct.pack("<HHIIHH", 1, 2, SR, SR * ba, ba, 16)
            hdrl += lst(b"strl", chunk(b"strh", strh_a) + chunk(b"strf", strf_a))
        hdrl = lst(b"hdrl", hdrl)
        per = int(SR / fps) * ba if aud else 0
        plan, apos = [], 0
        for n in self.frames:
            if aud and apos < len(aud):
                k = min(per, len(aud) - apos)
                plan.append((b"01wb", apos, k))
                apos += k
            plan.append((b"00dc", None, n))
        if aud and apos < len(aud):
            plan.append((b"01wb", apos, len(aud) - apos))
        movi = 4 + sum(8 + k + (k % 2) for _, _, k in plan)
        idx1 = 16 * len(plan)
        src = open(self.path + ".movi.tmp", "rb")
        with open(self.path, "wb") as f:
            f.write(b"RIFF" + struct.pack("<I", 4 + len(hdrl) + 8 + movi + 8 + idx1) + b"AVI " + hdrl)
            f.write(b"LIST" + struct.pack("<I", movi) + b"movi")
            idx, off = [], 4
            for tag, a, k in plan:
                d = aud[a:a + k] if tag == b"01wb" else src.read(k)
                f.write(tag + struct.pack("<I", k) + d + (b"\0" if k % 2 else b""))
                idx.append(tag + struct.pack("<III", 0x10, off, k))
                off += 8 + k + (k % 2)
            f.write(b"idx1" + struct.pack("<I", idx1) + b"".join(idx))
        src.close()
        os.remove(self.path + ".movi.tmp")


# =============================================================================================== file checks
def load(path):
    data = json.load(open(path, encoding="utf-8"))
    return data, os.path.dirname(os.path.abspath(path))


def check(data, base):
    errs, notes = [], []
    if data.get("format", "16:9") not in ("16:9", "9:16", "1:1"):
        errs.append("format must be 16:9, 9:16 or 1:1")
    dur = float(data.get("duration", 0) or 0)
    if not 1 <= dur <= 180:
        errs.append("duration must be 1-180 seconds")
    ids = set()
    for i, it in enumerate(data.get("items", [])):
        k = it.get("kind")
        if k not in KINDS:
            errs.append(f"item {i + 1}: unknown kind '{k}' (run: python paint.py kinds)")
        if k == "image" and not os.path.exists(os.path.join(base, str(it.get("file", "")))):
            errs.append(f"item {i + 1}: picture file '{it.get('file')}' not found next to the film file")
        if it.get("id"):
            if it["id"] in ids:
                errs.append(f"item {i + 1}: id '{it['id']}' used twice")
            ids.add(it["id"])
        if float(it.get("z", 20)) <= 0:
            errs.append(f"item {i + 1}: z must be > 0 (in front of the start camera)")
    for s in (data.get("scatter") or []):
        if s.get("kind") not in KINDS:
            errs.append(f"scatter: unknown kind '{s.get('kind')}'")
    for r in data.get("ropes", []):
        if r.get("to") not in ids:
            errs.append(f"rope to '{r.get('to')}': no item has that id")
    for p in data.get("particles", []):
        if p.get("from") and p["from"] not in ids:
            errs.append(f"particles from '{p['from']}': no item has that id")
    for key in ("voice", "music"):
        v = data.get(key)
        if v and v != "none" and not os.path.exists(os.path.join(base, v)):
            errs.append(f"{key} file '{v}' not found next to the film file")
    cams = sorted(data.get("camera", []), key=lambda k: k.get("t", 0))
    if not cams:
        notes.append("no camera keys: the camera will not move (add at least 2 keys for a living shot)")
    else:
        gaps = [b.get("t", 0) - a.get("t", 0) for a, b in zip(cams, cams[1:])]
        if cams[-1].get("t", 0) < dur - 0.5:
            notes.append(f"the camera stops at {cams[-1].get('t', 0)} s but the film is {dur} s")
        if gaps and max(gaps) > 4:
            notes.append(f"a camera move lasts {max(gaps):.1f} s; something should change every ~2 s "
                         "(add a key, an act, a path or particles)")
    movers = [it for it in data.get("items", []) if it.get("path") or it.get("act")]
    if not movers and not data.get("particles"):
        notes.append("nothing moves except the camera: add a path / act (swing, bob, bounce, sway) to a character")
    return errs, notes


# =============================================================================================== commands
def cmd_env():
    import platform
    import PIL
    print("AST Paint", VERSION)
    print(f"python   {platform.python_version()}  numpy {np.__version__}  Pillow {PIL.__version__}  cores {os.cpu_count()}")
    ff = find_ffmpeg()
    print(f"ffmpeg   {'YES ' + ff if ff else 'no'}")
    for m in ("av", "cv2", "imageio_ffmpeg"):
        print(f"{m:<8} {'yes' if has_module(m) else 'no'}")
    node = shutil.which("node") or shutil.which("npx")
    chrome = any(os.path.exists(p) for p in ("/Applications/Google Chrome.app", "/usr/bin/google-chrome",
                                             "/usr/bin/chromium", "C:/Program Files/Google/Chrome/Application/chrome.exe"))
    print(f"browser engine (p5.brush laptop path): node {'yes' if node else 'no'}, chrome {'yes' if chrome else 'no'}")
    enc = pick_encoder()
    print(f"video writer: {enc}" + {"ffmpeg": "  (MP4 with sound: best)", "pyav": "  (MP4 with sound)",
                                    "cv2": "  (MP4 WITHOUT sound; sound saved as a .wav next to it)",
                                    "avi": "  (.avi with sound; convert to MP4 in a free editor)"}[enc])
    try:
        data = json.load(open(os.path.join(HERE, "examples", "jungle_chase.json")))
        import tempfile
        tmp = tempfile.mkdtemp()
        film = Film(data, tmp, tier="phone")
        t0 = time.time()
        for f in range(0, film.N, max(1, film.N // 24)):        # paints every picture once (kept on disk)
            film.frame(f)
        first = time.time() - t0
        t1 = time.time()
        for f in range(int(3 * film.fps), int(3 * film.fps) + 8):
            film.frame(f)
        fs = 8 / (time.time() - t1)
        shutil.rmtree(tmp, ignore_errors=True)
        print(f"speed: {fs:.1f} frames/s at 720p once painted (painting the example's pictures took {first:.0f}s, once)")
        cores = os.cpu_count() or 1
        mins = {}
        for k, q in TIERS.items():
            cost = (q["S"] / 720) ** 2
            par = max(1, min(cores - 1, 8)) if enc == "ffmpeg" else 1
            mins[k] = (30 * q["fps"] * cost / fs) / (par * 0.6 if par > 1 else 1) / 60 + first * (q["S"] / 720) ** 2 * q["variants"] / 2 / 60
            mins[k] *= 1.0 if enc == "ffmpeg" else 1.25                   # jpg parts + joining without ffmpeg
            print(f"  tier {k:<5} {q['S']}p @ {q['fps']} fps: ~{mins[k]:.1f} min for a 30 s film"
                  + (f" (with --workers {par})" if par > 1 else ""))
        rec = "lite"
        for k in ("top", "std", "phone"):
            if mins[k] <= 10:
                rec = k
                break
        if not ff and rec == "top":
            rec = "std"
        print(f"RECOMMENDED TIER: {rec}" + ("  (use --budget 25 and run again until DONE)" if cores <= 2 else ""))
    except Exception as e:
        print("speed test failed:", type(e).__name__, e)
    print("writable here:", os.access(".", os.W_OK))


def cmd_kinds():
    print("Built-in things to paint (item 'kind'). Sizes are in metres-ish world units (a person ~1.8, a tree 5-9).")
    for k, v in KINDS.items():
        print(f"  {k:<9} {v['about']}" + (f"   [options: {v['opts']}]" if v["opts"] else ""))


def cmd_brush(data, base, out):
    """swatch sheet: the film's brush as lines, a wash, a dab, plus three items"""
    br = Brush(data.get("brush"))
    rng = np.random.default_rng(1)
    sh = Sheet(2.4, 420, rng, br, pad=0.04)
    sh.wash([(-1.1, 0.1), (-0.4, 0.1), (-0.45, 0.5), (-1.05, 0.55)], (90, 160, 80), 0.9, bleed=0.15)
    sh.wash(ellipse(-0.1, 0.35, 0.22, 0.2, 16, rng), (230, 120, 50), 0.9, bleed=0.2)
    for i, w in enumerate((0.5, 1.0, 1.6)):
        sh.line([(0.3, 0.15 + i * 0.3), (0.6, 0.25 + i * 0.3), (1.1, 0.12 + i * 0.3)], (40, 34, 30), w)
    sh.line([(-1.1, 0.75), (-0.6, 0.92), (-0.1, 0.72), (0.2, 0.9)], (200, 50, 45), 1.0)
    paper = Image.new("RGB", (sh.W, sh.H), hexcol(data.get("paper"), PAPERS["warm"]))
    im = sh.image()
    paper.paste(im, (0, 0), im)
    row = [paper]
    for kd in ("tree", "monkey", "jeep"):
        it = {"kind": kd, "seed": 3}
        im2, _ = paint_item(it, 300, 0, br, base)
        bgp = Image.new("RGB", im2.size, hexcol(data.get("paper"), PAPERS["warm"]))
        bgp.paste(im2, (0, 0), im2)
        row.append(bgp)
    W = sum(r.width for r in row) + 10 * (len(row) + 1)
    H = max(r.height for r in row) + 20
    sheet = Image.new("RGB", (W, H), (30, 28, 34))
    x = 10
    for r in row:
        sheet.paste(r, (x, 10))
        x += r.width + 10
    sheet.save(out, quality=88)
    print(f"BRUSH {out}  weight {br.weight}, spacing {br.spacing}, scatter {br.scatter}, pressure {br.pressure}, "
          f"cover {br.cover:.2f}")


def cmd_cast(data, base, out, film_tier="lite"):
    film = Film(data, base, tier=film_tier)
    seen, cells = set(), []
    for it in film.items:
        sig = (it["kind"], it.get("color"), it.get("pose"), it.get("view"), it.get("file"))
        if it["id"].startswith("s") and sig in seen:
            continue
        seen.add(sig)
        im, pad, _ = film.sprite(it, 180, 0)
        cells.append((it["id"], it["kind"], im))
    cols = 6
    cw = max(c[2].width for c in cells) + 12
    ch = 214
    rows = -(-len(cells) // cols)
    sheet = Image.new("RGB", (cols * cw + 10, rows * (ch + 26) + 10), (30, 28, 34))
    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(F_BOLD, 14) if os.path.exists(F_BOLD) else ImageFont.load_default()
    for n, (iid, kd, im) in enumerate(cells):
        x, y = 10 + (n % cols) * cw, 10 + (n // cols) * (ch + 26)
        bg = Image.new("RGB", (cw - 10, ch), film.paper)
        sc = min((cw - 14) / im.width, (ch - 4) / im.height)
        im2 = im.resize((max(1, int(im.width * sc)), max(1, int(im.height * sc))), Image.BILINEAR)
        bg.paste(im2, ((bg.width - im2.width) // 2, bg.height - im2.height), im2)
        sheet.paste(bg, (x, y + 22))
        d.text((x, y + 2), f"{n + 1}. {iid} ({kd})", font=f, fill=(255, 221, 0))
    sheet.save(out, quality=86)
    print(f"CAST {out}: {len(cells)} different things painted (scattered copies shown once)")


def storyboard(data, base, out, n=8, S=270):
    film = Film(data, base, tier="lite", S=S, fps=24)
    ts = [film.dur * (i + 0.5) / n for i in range(n)]
    frames = [(t, film.frame(int(t * film.fps))) for t in ts]
    cols = 4
    tw, th = film.W, film.H
    lab = 24
    rows = -(-len(frames) // cols)
    sheet = Image.new("RGB", (cols * (tw + 8) + 8, rows * (th + lab + 8) + 8), (24, 22, 30))
    d = ImageDraw.Draw(sheet)
    f = ImageFont.truetype(F_BOLD, 14) if os.path.exists(F_BOLD) else ImageFont.load_default()
    for k, (t, im) in enumerate(frames):
        x, y = 8 + (k % cols) * (tw + 8), 8 + (k // cols) * (th + lab + 8)
        sheet.paste(im, (x, y + lab))
        d.text((x, y + 4), f"{t:.1f} s", font=f, fill=(255, 221, 0))
    sheet.save(out, quality=85)
    print(f"STORYBOARD {out}  ({len(frames)} frames)")


_WF = {}


def _worker_init(path, tier, S, fps):
    data, base = load(path)
    _WF["film"] = Film(data, base, tier=tier, S=S, fps=fps)


def _worker_part(args):
    i, a, b, path = args
    film = _WF["film"]
    tmp = path + ".tmp.mp4"
    w = FFmpegWriter(tmp, film.W, film.H, film.fps)
    for f in range(a, b):
        w.write(film.frame(f))
    w.close()
    os.replace(tmp, path)
    return i


def render(path, out=None, tier="phone", S=None, fps=None, budget=None, part_len=2.0, keep=False, workers=1):
    t_start = time.time()
    data, base = load(path)
    errs, _ = check(data, base)
    if errs:
        raise SystemExit("FILM FILE HAS PROBLEMS:\n- " + "\n- ".join(errs))
    film = Film(data, base, tier=tier, S=S, fps=fps)
    title = re.sub(r"[^A-Za-z0-9_-]+", "_", str(data.get("title", "film"))).strip("_")[:40] or "film"
    out = out or os.path.join(base, title + ".mp4")
    enc = pick_encoder()
    W, H, fps, N = film.W, film.H, film.fps, film.N
    pf = max(1, int(round(part_len * fps)))
    ranges = [(a, min(N, a + pf)) for a in range(0, N, pf)]
    sig = hashlib.md5((json.dumps(data, sort_keys=True) + f"|{W}|{fps}|{N}|{enc}|{tier}|{VERSION}").encode()).hexdigest()[:10]
    pdir = os.path.join(os.path.dirname(os.path.abspath(out)), f".parts_{os.path.splitext(os.path.basename(out))[0]}")
    if os.path.exists(os.path.join(pdir, "SIG")) and open(os.path.join(pdir, "SIG")).read() != sig:
        shutil.rmtree(pdir)
    os.makedirs(pdir, exist_ok=True)
    open(os.path.join(pdir, "SIG"), "w").write(sig)
    mode = "mp4" if enc == "ffmpeg" else "jpg"
    paths = [os.path.join(pdir, f"part_{i:04d}" + (".mp4" if mode == "mp4" else "")) for i in range(len(ranges))]
    todo = [i for i in range(len(ranges)) if not os.path.exists(paths[i])]
    print(f"Render '{data.get('title', 'film')}': tier {tier}, {W}x{H} @ {fps} fps, {N / fps:.1f} s, {N} frames, "
          f"writer={enc}, {len(ranges)} parts ({len(ranges) - len(todo)} done before)", flush=True)
    if workers > 1 and mode == "mp4" and todo and budget is None:
        import multiprocessing as mp
        ctx = mp.get_context("fork" if sys.platform.startswith("linux") else "spawn")
        film.frame(0)          # paint the pictures once (saved in .paint_cache) so workers only load them
        with ctx.Pool(workers, initializer=_worker_init, initargs=(os.path.abspath(path), tier, S, fps)) as pool:
            for k, i in enumerate(pool.imap_unordered(_worker_part, [(i, *ranges[i], paths[i]) for i in todo])):
                print(f"  part {k + 1}/{len(todo)} ({time.time() - t_start:.0f}s)", flush=True)
        todo = []
    for k, i in enumerate(todo):
        if budget is not None and k > 0:
            per = (time.time() - t_start) / k
            if time.time() - t_start + per > budget:
                done = len(ranges) - len(todo) + k
                print(f"PARTIAL: {done}/{len(ranges)} parts done. Run the SAME command again to continue "
                      f"(finished parts and painted pictures are kept).", flush=True)
                return None
        a, b = ranges[i]
        tmp = paths[i] + ".tmp"
        if mode == "mp4":
            w = FFmpegWriter(tmp + ".mp4", W, H, fps)
            for f in range(a, b):
                w.write(film.frame(f))
            w.close()
            os.replace(tmp + ".mp4", paths[i])
        else:
            os.makedirs(tmp, exist_ok=True)
            for f in range(a, b):
                film.frame(f).save(os.path.join(tmp, f"{f:06d}.jpg"), quality=80 if enc == "avi" else 92)
            os.replace(tmp, paths[i])
        print(f"  part {i + 1}/{len(ranges)} ({time.time() - t_start:.0f}s)", flush=True)
        if budget is not None and time.time() - t_start > budget and k + 1 < len(todo):
            print(f"PARTIAL: {len(ranges) - len(todo) + k + 1}/{len(ranges)} parts done. Run the SAME command again.",
                  flush=True)
            return None
    if budget is not None and todo and time.time() - t_start > budget * 0.5:
        print("PARTIAL: all picture parts are done. Run the SAME command again to join them into the video.", flush=True)
        return None
    audio = film.sound()
    has_sound = bool(data.get("voice") or (data.get("music") and data.get("music") != "none") or data.get("sfx"))
    wav = os.path.join(pdir, "mix.wav")
    write_wav(wav, audio)
    if mode == "mp4":
        ff = find_ffmpeg()
        lst = os.path.join(pdir, "list.txt")
        with open(lst, "w") as f:
            for p in paths:
                f.write(f"file '{os.path.abspath(p)}'\n")
        cmd = [ff, "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", lst]
        if has_sound:
            cmd += ["-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k"]
        else:
            cmd += ["-c:v", "copy"]
        cmd += ["-t", f"{film.dur:.3f}", "-movflags", "+faststart", out]
        subprocess.run(cmd, check=True)
    else:
        frames = sorted(glob.glob(os.path.join(pdir, "part_*", "*.jpg")))
        if enc == "pyav":
            w = PyAVWriter(out, W, H, fps, audio if has_sound else None)
            for f in frames:
                w.write(Image.open(f).convert("RGB"))
            w.close()
        elif enc == "cv2":
            w = CV2Writer(out, W, H, fps)
            for f in frames:
                w.write(Image.open(f).convert("RGB"))
            w.close()
            if has_sound:
                keep_wav = os.path.splitext(out)[0] + "_sound.wav"
                shutil.copy(wav, keep_wav)
                print(f"NOTE: this sandbox writes video WITHOUT sound (OpenCV). The sound is in {keep_wav}. "
                      "Join them in a free app (CapCut, InShot, VN), or render where ffmpeg exists.")
        else:
            if out.lower().endswith(".mp4"):
                out = out[:-4] + ".avi"
            w = AVIWriter(out, W, H, fps, audio if has_sound else None)
            for f in frames:
                with open(f, "rb") as fh:
                    w.add_jpeg(fh.read())
            w.close()
            print("NOTE: no ffmpeg / PyAV / OpenCV here, so the video is a Motion-JPEG .avi. It plays in VLC and most "
                  "Android players; open it in a free editor (CapCut / VN) and export MP4.")
    if not keep:
        shutil.rmtree(pdir, ignore_errors=True)
    print(f"DONE {out}  ({os.path.getsize(out) / 1e6:.1f} MB, {time.time() - t_start:.0f} s)", flush=True)
    return out


def parse(argv):
    opts, pos, i = {}, [], 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--"):
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                opts[a[2:]] = argv[i + 1]
                i += 2
            else:
                opts[a[2:]] = True
                i += 1
        else:
            pos.append(a)
            i += 1
    return opts, pos


def main(argv):
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    cmd = argv[0]
    opts, pos = parse(argv[1:])
    tier = str(opts.get("tier", "phone"))
    if tier not in TIERS:
        print(f"unknown tier '{tier}': use one of {', '.join(TIERS)}")
        return 2
    S = int(opts["size"]) if "size" in opts else None
    fps = int(opts["fps"]) if "fps" in opts else None
    if cmd == "env":
        cmd_env()
    elif cmd == "kinds":
        cmd_kinds()
    elif cmd == "check":
        data, base = load(pos[0])
        errs, notes = check(data, base)
        if errs:
            print("FILM FILE HAS PROBLEMS (fix these):")
            for e in errs:
                print("-", e)
            return 1
        film = Film(data, base, tier="lite")
        print(f"OK: {film.dur:.1f} s, {len(film.items)} things ({len(data.get('items', []))} placed + scattered), "
              f"{len(film.cam_keys)} camera keys, format {data.get('format', '16:9')}.")
        for n in notes:
            print("note:", n)
    elif cmd == "brush":
        data, base = load(pos[0]) if pos else ({}, os.getcwd())
        cmd_brush(data, base, opts.get("out", "brush.jpg"))
    elif cmd == "cast":
        data, base = load(pos[0])
        cmd_cast(data, base, opts.get("out", os.path.join(base, "cast.jpg")))
    elif cmd == "board":
        data, base = load(pos[0])
        storyboard(data, base, opts.get("out", os.path.splitext(pos[0])[0] + "_storyboard.jpg"),
                   int(opts.get("frames", 8)), int(opts.get("size", 270)))
    elif cmd == "still":
        data, base = load(pos[0])
        film = Film(data, base, tier=tier, S=S, fps=fps)
        t = float(opts.get("t", 1.0))
        o = opts.get("out", "still.jpg")
        film.frame(int(t * film.fps)).save(o, quality=90)
        print("STILL", o)
    elif cmd in ("render", "demo"):
        budget = float(opts["budget"]) if "budget" in opts else None
        workers = int(opts.get("workers", 1))
        if cmd == "demo":
            src = os.path.join(HERE, "examples", "jungle_chase.json")
            d = json.load(open(src, encoding="utf-8"))
            path = os.path.join(os.getcwd(), "jungle_chase.json")
            json.dump(d, open(path, "w", encoding="utf-8"), indent=1)
            out = opts.get("out", "demo.mp4")
        else:
            path, out = pos[0], opts.get("out")
        r = render(path, out, tier, S, fps, budget, keep=bool(opts.get("keep")), workers=workers)
        if r is None:
            return 3
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
