"""Stylisation filters: pixel art, manga, neon sketch, anime, watercolour."""
import math

import cv2
import numpy as np

import config
from .base import Filter, ModelHook, global_cols, gray_of, register


@register
class PixelAvatar(Filter):
    name = "PIXEL_AVATAR"
    description = "8-bit pixels with a 64-colour palette. Grid is anchored to the frame so it doesn't swim."
    BLOCK = 10
    PALETTE = (np.arange(256) // 64 * 85).astype(np.uint8)   # 4 levels per channel

    def apply(self, roi, ctx):
        b = self.BLOCK
        H, W = ctx.frame.shape[:2]
        x0, y0 = ctx.offset
        h, w = roi.shape[:2]
        gx0, gy0 = (x0 // b) * b, (y0 // b) * b                 # snap to the global grid
        gx1, gy1 = min(W, x0 + w), min(H, y0 + h)
        region = ctx.frame[gy0:gy1, gx0:gx1]
        cw, ch = -(-region.shape[1] // b), -(-region.shape[0] // b)
        small = cv2.resize(region, (cw, ch), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hsv[..., 1] = cv2.add(hsv[..., 1], 50)
        small = cv2.LUT(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), self.PALETTE)
        big = cv2.resize(small, (cw * b, ch * b), interpolation=cv2.INTER_NEAREST)
        return big[y0 - gy0:y0 - gy0 + h, x0 - gx0:x0 - gx0 + w]


def _screentone(shape, cell=6):
    """Full-frame clustered-dot threshold map rotated 45 degrees (like printed manga tone)."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float32)
    u, v = (xx + yy) / math.sqrt(2), (xx - yy) / math.sqrt(2)
    du, dv = (u % cell) - cell / 2, (v % cell) - cell / 2
    d = np.sqrt(du * du + dv * dv) / (cell / 2 * math.sqrt(2))
    return np.clip(255 - d * 255, 0, 255).astype(np.uint8)


@register
class Manga(Filter):
    name = "MANGA"
    description = "Ink lines + halftone screentone, black & white."

    def __init__(self):
        self._tone = None

    def apply(self, roi, ctx):
        if self._tone is None or self._tone.shape != ctx.frame.shape[:2]:
            self._tone = _screentone(ctx.frame.shape[:2])
        g = cv2.equalizeHist(gray_of(roi))
        thr = ctx.local(self._tone)
        tone = np.where(g > thr, 255, 0).astype(np.uint8)
        tone[g > 200] = 255
        tone[g < 40] = 0
        ink = cv2.adaptiveThreshold(cv2.medianBlur(g, 5), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                    cv2.THRESH_BINARY, 9, 6)
        out = cv2.bitwise_and(tone, ink)
        out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        out[out[..., 0] == 255] = (235, 245, 250)                # warm paper white
        return out


@register
class NeonSketch(Filter):
    name = "NEON_SKETCH"
    description = "Glowing rainbow edges on black. Edges are EMA'd in frame space to stop Canny flicker."

    def __init__(self):
        self.acc = None

    def on_enter(self):
        self.acc = None

    def apply(self, roi, ctx):
        H, W = ctx.frame.shape[:2]
        if self.acc is None or self.acc.shape != (H, W):
            self.acc = np.zeros((H, W), np.float32)
        g = cv2.GaussianBlur(gray_of(roi), (5, 5), 0)
        edges = cv2.dilate(cv2.Canny(g, 40, 110), np.ones((2, 2), np.uint8)).astype(np.float32)
        x0, y0 = ctx.offset
        h, w = edges.shape
        acc = self.acc[y0:y0 + h, x0:x0 + w]
        acc *= 0.45
        acc += 0.55 * edges
        e = acc.astype(np.uint8)
        glow = cv2.GaussianBlur(e, (0, 0), 4)
        v = cv2.max(e, cv2.convertScaleAbs(glow, alpha=2.2))
        hue = ((global_cols(ctx, w) * 0.35 + ctx.t * 40) % 180).astype(np.uint8)
        hsv = cv2.merge([np.broadcast_to(hue, (h, w)).copy(),
                         cv2.subtract(np.full_like(v, 255), e // 2), v])
        neon = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        return cv2.addWeighted(neon, 1.0, roi, 0.12, 0)


@register
class Anime(Filter):
    name = "ANIME"
    scale = 0.5
    description = ("Cartoon: bilateral smoothing + soft value bands + ink edges. "
                   f"Drop an AnimeGANv2 .onnx at {config.ANIME_ONNX_PATH} + pip install onnxruntime to upgrade.")

    def __init__(self):
        self.model = ModelHook(config.ANIME_ONNX_PATH)
        v = np.arange(256, dtype=np.float32)
        self.v_lut = (np.round(v / 255 * 5) / 5 * 235 + 20).astype(np.uint8)      # 6 value bands
        self.s_lut = np.clip(v * 1.35, 0, 255).astype(np.uint8)

    def apply(self, roi, ctx):
        if self.model.available:
            return self._onnx(roi)
        c = cv2.bilateralFilter(roi, 7, 60, 7)
        c = cv2.bilateralFilter(c, 7, 60, 7)
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        hsv[..., 1] = cv2.LUT(hsv[..., 1], self.s_lut)
        hsv[..., 2] = cv2.LUT(hsv[..., 2], self.v_lut)
        c = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        edges = cv2.adaptiveThreshold(cv2.medianBlur(gray_of(roi), 5), 255,
                                      cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 9, 4)
        return cv2.bitwise_and(c, c, mask=edges)

    def _onnx(self, roi):
        """AnimeGANv2-style model: RGB in [-1, 1], H/W multiples of 32. Check YOUR export's layout."""
        h, w = roi.shape[:2]
        s = config.ANIME_ONNX_MAX_SIDE / max(h, w)
        mh, mw = max(32, int(h * s) // 32 * 32), max(32, int(w * s) // 32 * 32)
        x = cv2.cvtColor(cv2.resize(roi, (mw, mh)), cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1
        x = x.transpose(2, 0, 1)[None] if self.model.nchw else x[None]
        y = self.model.run(x)[0]
        if y.shape[0] == 3:
            y = y.transpose(1, 2, 0)
        y = ((y + 1) * 127.5).clip(0, 255).astype(np.uint8)
        return cv2.resize(cv2.cvtColor(y, cv2.COLOR_RGB2BGR), (w, h))


@register
class Watercolor(Filter):
    name = "WATERCOLOR"
    scale = 0.5
    description = "Soft pigment washes, darkened edges, paper grain (frame-anchored)."

    def __init__(self):
        self._paper = None

    def apply(self, roi, ctx):
        if self._paper is None or self._paper.shape != ctx.frame.shape[:2]:
            rng = np.random.default_rng(7)
            n = rng.normal(0, 1, ctx.frame.shape[:2]).astype(np.float32)
            n = cv2.GaussianBlur(n, (0, 0), 1.2) + 0.5 * cv2.GaussianBlur(n, (0, 0), 6)
            self._paper = (0.93 + 0.07 * n / (np.abs(n).max() + 1e-6)).astype(np.float32)
        c = cv2.medianBlur(roi, 7)
        c = cv2.bilateralFilter(c, 7, 50, 7)
        c = cv2.addWeighted(c, 0.82, np.full_like(c, 255), 0.18, 0)           # pale, transparent pigment
        g = gray_of(c)
        lap = cv2.convertScaleAbs(cv2.Laplacian(cv2.GaussianBlur(g, (5, 5), 0), cv2.CV_16S, ksize=3))
        darken = 1.0 - cv2.GaussianBlur(lap, (0, 0), 1.5).astype(np.float32) / 255 * 1.6
        paper = ctx.local(self._paper, c.shape)
        f = np.clip(darken * paper, 0.4, 1.05)[..., None]
        return np.clip(c.astype(np.float32) * f, 0, 255).astype(np.uint8)
