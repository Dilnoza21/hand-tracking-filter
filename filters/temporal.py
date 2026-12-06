"""Animated filters (use ctx.t / ctx.idx): hologram, glitch, VHS."""
import math

import cv2
import numpy as np

from .base import Filter, global_rows, gray_of, register


@register
class Hologram(Filter):
    name = "HOLOGRAM"
    description = "Cyan translucent projection: moving scanlines, flicker, band jitter, edge glow."

    def __init__(self):
        self.rng = np.random.default_rng()

    def apply(self, roi, ctx):
        g8 = gray_of(roi)
        g = cv2.equalizeHist(g8).astype(np.float32)
        holo = cv2.merge([g, g * 0.9, g * 0.25])
        edges = cv2.GaussianBlur(cv2.Canny(g8, 60, 140), (0, 0), 1.5).astype(np.float32)
        holo += cv2.merge([edges, edges, edges * 0.6])
        rows = (global_rows(ctx, holo.shape[0]) + int(ctx.t * 60)) % 6 < 2
        holo[rows] *= 0.45
        holo *= 0.85 + 0.15 * math.sin(ctx.t * 23) * math.sin(ctx.t * 7)
        out = cv2.addWeighted(np.clip(holo, 0, 255).astype(np.uint8), 0.8, roi, 0.2, 0)
        if self.rng.random() < 0.15:                                    # occasional band jitter
            h = out.shape[0]
            y = int(self.rng.integers(0, max(1, h - 8)))
            bh = int(self.rng.integers(3, max(4, h // 8)))
            out[y:y + bh] = np.roll(out[y:y + bh], int(self.rng.integers(-12, 12)), axis=1)
        return out


@register
class Glitch(Filter):
    name = "GLITCH"
    description = "RGB split always; block displacement + inverted slices in short bursts."
    PERIOD, BURST = 1.1, 0.22

    def __init__(self):
        self.rng = np.random.default_rng()

    def apply(self, roi, ctx):
        rng = self.rng
        burst = (ctx.t % self.PERIOD) < self.BURST
        dx = int(rng.integers(6, 16)) if burst else 3
        b, g, r = cv2.split(roi)
        out = cv2.merge([np.roll(b, -dx, axis=1), g, np.roll(r, dx, axis=1)])
        if burst:
            h, w = out.shape[:2]
            for _ in range(int(rng.integers(3, 8))):
                y = int(rng.integers(0, max(1, h - 4)))
                bh = int(rng.integers(2, max(3, h // 10)))
                out[y:y + bh] = np.roll(out[y:y + bh], int(rng.integers(-w // 6, w // 6 + 1)), axis=1)
            if rng.random() < 0.5:
                y, n = int(rng.integers(0, max(1, h - 4))), int(rng.integers(2, 10))
                out[y:y + n] = 255 - out[y:y + n]
        return out


@register
class RetroVHS(Filter):
    name = "RETRO_VHS"
    description = "Chroma bleed, noise, scanlines, rolling tracking band, PLAY overlay."

    def __init__(self):
        self.rng = np.random.default_rng()

    def apply(self, roi, ctx):
        h, w = roi.shape[:2]
        ycc = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        y, cr, cb = cv2.split(ycc)
        cw = max(4, w // 4)
        cr = cv2.resize(cv2.resize(cr, (cw, h)), (w, h))                 # horizontal chroma smear
        cb = cv2.resize(cv2.resize(cb, (cw, h)), (w, h))
        cr = np.roll(cr, 4, axis=1)
        cr = cv2.addWeighted(cr, 0.8, np.full_like(cr, 128), 0.2, 0)     # slight desaturation
        cb = cv2.addWeighted(cb, 0.8, np.full_like(cb, 128), 0.2, 0)
        noise = self.rng.normal(0, 9, (h, w)).astype(np.float32)
        y = np.clip(y.astype(np.float32) * 0.92 + 12 + noise, 0, 255).astype(np.uint8)
        out = cv2.cvtColor(cv2.merge([y, cr, cb]), cv2.COLOR_YCrCb2BGR)

        gr = global_rows(ctx, h)
        out[gr % 2 == 0] = (out[gr % 2 == 0] * 0.82).astype(np.uint8)
        H = ctx.frame.shape[0]
        band = (ctx.idx * 4) % (H + 120) - 60                             # tracking band in frame space
        sel = (gr >= band) & (gr < band + 16)
        if sel.any():
            out[sel] = np.roll(out[sel], 8, axis=1)
            out[sel] = cv2.add(out[sel], 40)
        if (ctx.idx // 15) % 2 == 0:
            cv2.putText(out, "PLAY", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (240, 240, 240), 2, cv2.LINE_AA)
        secs = int(ctx.t)
        cv2.putText(out, f"SP {secs // 3600:02d}:{secs // 60 % 60:02d}:{secs % 60:02d}", (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
        return out
