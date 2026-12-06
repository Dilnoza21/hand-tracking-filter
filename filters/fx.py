"""Eye-catching animated effects in the style of popular Instagram / TikTok / Snapchat filters.

All original implementations with OpenCV + NumPy (no downloaded presets or models).
Every heavy layer (flare, light leaks, rainbow, glow) is computed at low resolution and upscaled.
"""
import math
import time

import cv2
import numpy as np

from .base import Filter, gradient_lut, gray_of, register
from .popular import Beauty, Cinematic, Vintage, _bgr_lut, _sat_lut, _saturate, _soft_glow


def _small_grid(w, h, div):
    sw, sh = max(4, w // div), max(4, h // div)
    yy, xx = np.mgrid[0:sh, 0:sw].astype(np.float32)
    return sw, sh, xx, yy


def _up(layer, w, h):
    return cv2.resize(layer, (w, h), interpolation=cv2.INTER_LINEAR)


def _to_u8(layer):
    return np.clip(layer, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- SPARKLE (glam / glitter)
@register
class Sparkle(Filter):
    name = "SPARKLE"
    description = "Glam: smooth glowing skin plus twinkling star sparkles on the highlights."
    MAX_SPARKS = 45

    def __init__(self):
        self.beauty = Beauty()
        self.rng = np.random.default_rng()
        self.sparks = []  # [x, y, birth, life, size] in FRAME coordinates

    def on_enter(self):
        self.sparks = []

    def apply(self, roi, ctx):
        out = self.beauty.apply(roi, ctx)
        h, w = roi.shape[:2]
        x0, y0 = ctx.offset
        t = ctx.t

        # spawn new sparkles on the brightest spots
        q = 4
        g = cv2.resize(gray_of(roi), (max(4, w // q), max(4, h // q)), interpolation=cv2.INTER_AREA)
        thr = max(170.0, float(np.percentile(g, 96)))
        ys, xs = np.nonzero(g >= thr)
        if len(xs) and len(self.sparks) < self.MAX_SPARKS:
            for k in self.rng.choice(len(xs), size=min(3, len(xs)), replace=False):
                self.sparks.append([x0 + xs[k] * q + q // 2, y0 + ys[k] * q + q // 2, t,
                                    self.rng.uniform(0.4, 0.9), self.rng.uniform(12, 26)])
        if ctx.mask is not None and len(self.sparks) < self.MAX_SPARKS:      # plus some anywhere inside
            my, mx = np.nonzero(ctx.mask[::q, ::q])
            if len(mx):
                for k in self.rng.choice(len(mx), size=min(2, len(mx)), replace=False):
                    self.sparks.append([x0 + mx[k] * q, y0 + my[k] * q, t,
                                        self.rng.uniform(0.4, 0.9), self.rng.uniform(10, 20)])
        self.sparks = [s for s in self.sparks if t - s[2] < s[3]]

        # soft darker halo under each star so it stays visible on white backgrounds
        shade = np.zeros((h, w), np.uint8)
        for x, y, birth, life, size in self.sparks:
            s = size * math.sin(math.pi * (t - birth) / life)
            if s >= 1:
                cv2.circle(shade, (int(x - x0), int(y - y0)), int(s * 0.7), 70, -1)
        shade = cv2.GaussianBlur(shade, (0, 0), 4)
        out = cv2.subtract(out, cv2.merge([shade, shade, shade]))

        layer = np.zeros_like(out)
        for x, y, birth, life, size in self.sparks:
            lx, ly = int(x - x0), int(y - y0)
            if not (0 <= lx < w and 0 <= ly < h):
                continue
            s = size * math.sin(math.pi * (t - birth) / life)
            if s < 1:
                continue
            a, d = int(s), int(s * 0.45)
            col = (220, 245, 255)                                     # warm white
            cv2.line(layer, (lx - a, ly), (lx + a, ly), col, 2, cv2.LINE_AA)
            cv2.line(layer, (lx, ly - a), (lx, ly + a), col, 2, cv2.LINE_AA)
            cv2.line(layer, (lx - d, ly - d), (lx + d, ly + d), col, 1, cv2.LINE_AA)
            cv2.line(layer, (lx - d, ly + d), (lx + d, ly - d), col, 1, cv2.LINE_AA)
            cv2.circle(layer, (lx, ly), max(1, int(s * 0.18)), col, -1, cv2.LINE_AA)
        small = cv2.resize(layer, (max(4, w // 2), max(4, h // 2)), interpolation=cv2.INTER_AREA)
        glow = _up(cv2.GaussianBlur(small, (0, 0), 1.5), w, h)
        out = cv2.add(out, layer)
        return cv2.addWeighted(out, 1.0, glow, 2.0, 0)


# ---------------------------------------------------------------- GOLDEN_HOUR (sun flare)
@register
class GoldenHour(Filter):
    name = "GOLDEN_HOUR"
    description = "Warm sunset grade with a drifting sun flare and lens orbs."
    SAT = _sat_lut(1.15)
    LUT = _bgr_lut([(0, 0), (128, 100), (255, 205)],
                   [(0, 8), (128, 132), (255, 240)],
                   [(0, 18), (128, 152), (255, 255)])

    def apply(self, roi, ctx):
        h, w = roi.shape[:2]
        out = cv2.LUT(_saturate(roi, self.SAT), self.LUT)
        out = _soft_glow(out, 0.3)

        sw, sh, xx, yy = _small_grid(w, h, 4)
        t = ctx.t
        sx = sw * (0.82 + 0.08 * math.sin(t * 0.5))
        sy = sh * (0.12 + 0.06 * math.cos(t * 0.37))
        norm = float(max(sw, sh)) ** 2
        f = np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / norm * 3.5)
        flare = f[..., None] * np.array([70, 170, 255], np.float32) * 0.55
        # lens orbs along the line from the sun through the centre
        cx, cy = sw / 2, sh / 2
        for pos, r, col in ((0.6, 0.05, (60, 200, 255)), (1.25, 0.03, (120, 255, 180)),
                            (1.6, 0.09, (255, 150, 90)), (1.9, 0.05, (90, 120, 255))):
            ox, oy = sx + (cx - sx) * pos, sy + (cy - sy) * pos
            cv2.circle(flare, (int(ox), int(oy)), max(2, int(r * max(sw, sh))),
                       tuple(c * 0.35 for c in col), -1, cv2.LINE_AA)
        flare = cv2.GaussianBlur(flare, (0, 0), 1.5)
        return cv2.add(out, _to_u8(_up(flare, w, h)))


# ---------------------------------------------------------------- NEON_DREAM (aesthetic)
@register
class NeonDream(Filter):
    name = "NEON_DREAM"
    description = "Dreamy pink / purple / blue aesthetic with a strong glow that slowly shifts colour."
    LUT_A = gradient_lut([(0, (70, 10, 25)), (90, (200, 40, 200)), (180, (190, 150, 255)), (255, (250, 235, 255))])
    LUT_B = gradient_lut([(0, (90, 15, 30)), (90, (240, 70, 120)), (180, (255, 210, 130)), (255, (255, 250, 235))])

    def apply(self, roi, ctx):
        m = 0.5 + 0.5 * math.sin(ctx.t * 0.8)
        lut = (self.LUT_A * (1 - m) + self.LUT_B * m).astype(np.uint8)
        tone = lut[gray_of(roi)]
        out = cv2.addWeighted(tone, 0.8, roi, 0.25, 0)
        return _soft_glow(out, 0.55)


# ---------------------------------------------------------------- CINEMATIC+ (bars + anamorphic streaks)
@register
class Movie(Filter):
    name = "MOVIE"
    description = "Teal & orange movie grade, black cinema bars and blue anamorphic light streaks."

    def __init__(self):
        self.grade = Cinematic()

    def apply(self, roi, ctx):
        h, w = roi.shape[:2]
        out = self.grade.apply(roi, ctx)
        sw, sh = max(8, w // 4), max(4, h // 4)
        g = cv2.resize(gray_of(roi), (sw, sh), interpolation=cv2.INTER_AREA)
        bright = cv2.threshold(g, 235, 255, cv2.THRESH_BINARY)[1]
        streak = cv2.blur(bright, (max(3, sw // 2) | 1, 1)).astype(np.float32)
        streak = cv2.GaussianBlur(streak, (0, 0), 1)
        layer = cv2.merge([streak * 1.6, streak * 0.9, streak * 0.25])
        out = cv2.add(out, _to_u8(_up(layer, w, h)))
        bar = int(h * 0.1)
        out[:bar] = 0
        out[h - bar:] = 0
        return out


# ---------------------------------------------------------------- DISPOSABLE (light leaks + date)
@register
class Disposable(Filter):
    name = "DISPOSABLE"
    description = "Disposable-camera film: faded warm colours, moving light leaks, orange date stamp."

    def __init__(self):
        self.base = Vintage()

    def apply(self, roi, ctx):
        h, w = roi.shape[:2]
        out = self.base.apply(roi, ctx)
        t = ctx.t
        sw, sh, xx, yy = _small_grid(w, h, 8)
        leak = np.zeros((sh, sw, 3), np.float32)
        blobs = (
            (0.05 + 0.15 * math.sin(t * 0.3), 0.25, 0.45, (40, 120, 255), 0.75 + 0.25 * math.sin(t * 1.1)),
            (0.98, 0.7 + 0.2 * math.sin(t * 0.45 + 1), 0.35, (80, 50, 255), 0.6 + 0.3 * math.sin(t * 0.8 + 2)),
            (0.5 + 0.4 * math.sin(t * 0.2), -0.1, 0.3, (60, 180, 255), 0.4),
        )
        for bx, by, r, col, k in blobs:
            d2 = ((xx - bx * sw) ** 2 + (yy - by * sh) ** 2) / (r * max(sw, sh)) ** 2
            leak += np.exp(-d2)[..., None] * np.array(col, np.float32) * k
        out = cv2.add(out, _to_u8(_up(leak, w, h)))

        stamp = time.strftime("'%y %m %d")
        scale = max(0.4, h / 520)
        (tw, th), _ = cv2.getTextSize(stamp, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
        org = (w - tw - int(w * 0.06), h - int(h * 0.08))
        cv2.putText(out, stamp, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 70, 200), 5, cv2.LINE_AA)
        cv2.putText(out, stamp, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (60, 170, 255), 2, cv2.LINE_AA)
        return out


# ---------------------------------------------------------------- PRISM (rainbow + chromatic split)
@register
class Prism(Filter):
    name = "PRISM"
    description = "Rainbow prism: pulsing colour-split edges and a rainbow light sweep."

    def apply(self, roi, ctx):
        h, w = roi.shape[:2]
        t = ctx.t
        c = (w / 2, h / 2)
        amt = 0.012 + 0.008 * math.sin(t * 2.0)
        b, g, r = cv2.split(roi)
        r = cv2.warpAffine(r, cv2.getRotationMatrix2D(c, 0, 1 + amt), (w, h), borderMode=cv2.BORDER_REFLECT)
        b = cv2.warpAffine(b, cv2.getRotationMatrix2D(c, 0, 1 - amt), (w, h), borderMode=cv2.BORDER_REFLECT)
        out = cv2.merge([b, g, r])

        sw, sh, xx, yy = _small_grid(w, h, 8)
        u = (xx + yy) / float(sw + sh)
        pos = (t * 0.18) % 1.6 - 0.3
        band = np.exp(-((u - pos) ** 2) / 0.02)
        hsv = cv2.merge([((u * 270 + t * 40) % 180).astype(np.uint8),
                         np.full((sh, sw), 230, np.uint8),
                         (band * 150).astype(np.uint8)])
        rainbow = _up(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), w, h)
        out = cv2.add(out, rainbow)
        return _soft_glow(out, 0.25)
