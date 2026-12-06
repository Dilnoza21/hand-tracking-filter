"""Colour-mapping filters: cheap, instant, very readable inside a portal."""
import cv2
import numpy as np

from .base import Filter, global_rows, gradient_lut, gray_of, register


@register
class NoneFilter(Filter):
    name = "NONE"
    description = "Passthrough: the 'home' slot, shows the bare portal."

    def apply(self, roi, ctx):
        return roi


@register
class Thermal(Filter):
    name = "THERMAL"
    description = "Fake thermal camera. Range is normalised on the WHOLE frame (EMA) so it never flickers."

    def __init__(self):
        self.lo, self.hi = 30.0, 220.0

    def apply(self, roi, ctx):
        small = cv2.resize(gray_of(ctx.frame), (80, 60), interpolation=cv2.INTER_AREA)
        lo, hi = np.percentile(small, (2, 98))
        self.lo += 0.1 * (lo - self.lo)
        self.hi += 0.1 * (hi - self.hi)
        span = max(self.hi - self.lo, 20.0)
        lut = np.clip((np.arange(256) - self.lo) * 255.0 / span, 0, 255).astype(np.uint8)
        g = cv2.LUT(cv2.GaussianBlur(gray_of(roi), (5, 5), 0), lut)
        return cv2.applyColorMap(g, cv2.COLORMAP_INFERNO)


@register
class DualTone(Filter):
    name = "DUAL_TONE"
    description = "Two-colour duotone (deep violet -> peach)."
    LUT = gradient_lut([(0, (60, 10, 40)), (255, (170, 220, 255))])

    def apply(self, roi, ctx):
        return self.LUT[gray_of(roi)]


@register
class Cyberpunk(Filter):
    name = "CYBERPUNK"
    description = "Teal shadows / magenta highlights, bloom and faint scanlines."
    TONE = gradient_lut([(0, (60, 30, 0)), (90, (160, 140, 0)), (170, (200, 40, 220)), (255, (255, 200, 255))])

    def apply(self, roi, ctx):
        g = gray_of(roi)
        out = cv2.addWeighted(roi, 0.45, self.TONE[g], 0.75, -10)
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
        hsv[..., 1] = cv2.add(hsv[..., 1], 40)
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        bright = cv2.bitwise_and(out, out, mask=cv2.threshold(g, 190, 255, cv2.THRESH_BINARY)[1])
        h, w = out.shape[:2]
        small = cv2.resize(bright, (max(4, w // 4), max(4, h // 4)), interpolation=cv2.INTER_AREA)
        bloom = cv2.resize(cv2.GaussianBlur(small, (0, 0), 2), (w, h), interpolation=cv2.INTER_LINEAR)
        out = cv2.addWeighted(out, 1.0, bloom, 0.8, 0)
        rows = global_rows(ctx, out.shape[0]) % 3 == 0          # frame-anchored scanlines
        out[rows] = (out[rows] * 0.75).astype(np.uint8)
        return out
