"""Popular filters: photo looks (NOIR, VINTAGE), art (PENCIL, CARTOON), magic (MAGNIFY, KALEIDOSCOPE)."""
import math

import cv2
import numpy as np

from .base import Filter, gray_of, register


# ---------------------------------------------------------------- shared helpers
_VIG_BASE = None


def vignette(shape, strength=0.45):
    """Radial darkening centred on the portal: 1 in the middle -> (1 - strength) in the corners.

    Built once at 256x256 and resized per frame (cheap) because the ROI size changes constantly.
    """
    global _VIG_BASE
    if _VIG_BASE is None:
        y, x = np.ogrid[0:256, 0:256]
        d = ((x - 127.5) / 128) ** 2 + ((y - 127.5) / 128) ** 2
        _VIG_BASE = np.clip(d / 2, 0, 1).astype(np.float32)
    h, w = shape[:2]
    return 1.0 - strength * cv2.resize(_VIG_BASE, (w, h))


class _Grain:
    """Pre-made noise texture; a random window of it per frame = moving film grain for free."""

    def __init__(self, size=(1024, 1024), sigma=1.0):
        rng = np.random.default_rng(3)
        n = rng.normal(0, 1, size).astype(np.float32)
        self.tex = cv2.GaussianBlur(n, (0, 0), sigma) * (1.0 / 0.4)
        self.rng = np.random.default_rng()

    def sample(self, shape):
        h, w = shape[:2]
        th, tw = self.tex.shape
        if h > th or w > tw:
            return cv2.resize(self.tex, (w, h))
        y = int(self.rng.integers(0, th - h + 1))
        x = int(self.rng.integers(0, tw - w + 1))
        return self.tex[y:y + h, x:x + w]


def curve_lut(points):
    """[(in, out), ...] -> 256 uint8 tone curve."""
    xs, ys = zip(*points)
    return np.clip(np.interp(np.arange(256), xs, ys), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- photo looks
@register
class Noir(Filter):
    name = "NOIR"
    description = "Old black & white movie: contrast, grain, flicker, scratches, dust and gate jitter."
    CURVE = curve_lut([(0, 0), (40, 20), (128, 128), (210, 235), (255, 255)])   # S-curve

    def __init__(self):
        self.grain = _Grain()
        self.rng = np.random.default_rng()

    def apply(self, roi, ctx):
        rng = self.rng
        g = cv2.LUT(gray_of(roi), self.CURVE).astype(np.float32)
        flicker = rng.uniform(0.9, 1.05)
        g = g * (vignette(g.shape, 0.6) * flicker) + self.grain.sample(g.shape) * 7
        g = np.clip(g, 0, 255).astype(np.uint8)
        h, w = g.shape
        if rng.random() < 0.08:                                     # projector gate jitter
            g = np.roll(g, int(rng.integers(-3, 4)), axis=0)
        for _ in range(int(rng.integers(0, 3))):                    # vertical scratches
            x = int(rng.integers(0, w))
            cv2.line(g, (x, 0), (x + int(rng.integers(-4, 5)), h), int(rng.integers(170, 240)), 1, cv2.LINE_AA)
        for _ in range(int(rng.integers(0, 7))):                    # dust specks
            c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            cv2.circle(g, c, int(rng.integers(1, 3)), 15 if rng.random() < 0.6 else 235, -1, cv2.LINE_AA)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


@register
class Vintage(Filter):
    name = "VINTAGE"
    description = "Warm faded film: lifted blacks, creamy highlights, softer colours, vignette, grain."
    LUT = np.dstack([
        curve_lut([(0, 45), (128, 115), (255, 205)]),   # B: faded, pulled down
        curve_lut([(0, 30), (128, 135), (255, 235)]),   # G
        curve_lut([(0, 25), (128, 150), (255, 250)]),   # R: warm
    ]).reshape(256, 1, 3)

    def __init__(self):
        self.grain = _Grain(sigma=0.8)

    def apply(self, roi, ctx):
        h, s, v = cv2.split(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV))
        s = cv2.convertScaleAbs(s, alpha=0.75)                               # gentle desaturation
        shade = vignette(v.shape, 0.4)
        v = cv2.multiply(v, shade, dtype=cv2.CV_8U)                          # vignette + grain on V only
        v = cv2.add(v, self.grain.sample(v.shape) * 5, dtype=cv2.CV_8U)
        return cv2.LUT(cv2.cvtColor(cv2.merge([h, s, v]), cv2.COLOR_HSV2BGR), self.LUT)


def _sat_lut(gain):
    return np.clip(np.arange(256) * gain, 0, 255).astype(np.uint8)


def _bgr_lut(b, g, r):
    return np.dstack([curve_lut(b), curve_lut(g), curve_lut(r)]).reshape(256, 1, 3)


def _saturate(img, lut):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[..., 1] = cv2.LUT(hsv[..., 1], lut)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def _soft_glow(img, amount):
    """Dreamy glow: blur at quarter resolution (cheap), add back on top."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (max(4, w // 4), max(4, h // 4)), interpolation=cv2.INTER_AREA)
    glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 3), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.addWeighted(img, 1.0, glow, amount, -amount * 40)


@register
class Vivid(Filter):
    name = "VIVID"
    description = "Bright, punchy, saturated colours with a crisp cool tint (the classic social-feed look)."
    SAT = _sat_lut(1.18)
    LUT = _bgr_lut([(0, 10), (64, 62), (192, 212), (255, 255)],
                   [(0, 0), (64, 57), (192, 208), (255, 255)],
                   [(0, 0), (64, 54), (192, 200), (255, 245)])

    def apply(self, roi, ctx):
        return cv2.LUT(_saturate(roi, self.SAT), self.LUT)


@register
class Cinematic(Filter):
    name = "CINEMATIC"
    description = "Movie 'teal & orange' grade: teal shadows, warm skin and highlights, filmic contrast."
    CURVE = curve_lut([(0, 5), (50, 28), (128, 128), (205, 228), (255, 248)])
    SAT = _sat_lut(1.05)

    def apply(self, roi, ctx):
        # two tinted versions, blended by brightness: dark areas -> teal, bright areas -> orange
        teal = cv2.subtract(cv2.add(roi, (28, 12, 0, 0)), (0, 0, 22, 0))
        orange = cv2.subtract(cv2.add(roi, (0, 4, 26, 0)), (28, 0, 0, 0))
        w = gray_of(roi).astype(np.float32) * (1 / 255)
        out = cv2.blendLinear(orange, teal, w, 1.0 - w)
        return _saturate(cv2.LUT(out, self.CURVE), self.SAT)


@register
class Beauty(Filter):
    name = "BEAUTY"
    description = "Soft smooth skin, brighter and slightly warm, with a gentle glow."
    LUT = _bgr_lut([(0, 8), (128, 138), (255, 250)],
                   [(0, 10), (128, 145), (255, 255)],
                   [(0, 14), (128, 152), (255, 255)])

    def apply(self, roi, ctx):
        h, w = roi.shape[:2]
        small = cv2.resize(roi, (max(8, w // 3), max(8, h // 3)), interpolation=cv2.INTER_AREA)
        smooth = cv2.resize(cv2.bilateralFilter(small, 7, 45, 7), (w, h), interpolation=cv2.INTER_LINEAR)
        out = cv2.addWeighted(roi, 0.35, smooth, 0.65, 0)         # keep some real detail
        return _soft_glow(cv2.LUT(out, self.LUT), 0.18)


# ---------------------------------------------------------------- art
def _dodge_sketch(gray, sigma):
    """Classic pencil sketch: colour-dodge the image with its blurred negative."""
    blur = cv2.GaussianBlur(255 - gray, (0, 0), sigma)
    return cv2.divide(gray, 255 - blur, scale=256)


@register
class Pencil(Filter):
    name = "PENCIL"
    description = "Graphite pencil sketch on warm paper."
    DARKEN = curve_lut([(0, 0), (180, 120), (240, 225), (255, 255)])         # deeper strokes

    def apply(self, roi, ctx):
        g = gray_of(roi)
        s = cv2.LUT(_dodge_sketch(g, 6), self.DARKEN)
        out = cv2.cvtColor(s, cv2.COLOR_GRAY2BGR).astype(np.float32)
        out *= np.array([0.93, 0.97, 1.0], np.float32)                       # paper tint
        return out.astype(np.uint8)


@register
class Cartoon(Filter):
    name = "CARTOON"
    description = "Smooth flat colours with clean dark outlines."

    def __init__(self):
        v = np.arange(256, dtype=np.float32)
        self.v_lut = (np.round(v / 255 * 8) / 8 * 215 + 40).astype(np.uint8)   # 9 soft value bands
        self.s_lut = np.clip(v * 1.15, 0, 255).astype(np.uint8)

    def apply(self, roi, ctx):
        h, w = roi.shape[:2]
        # colours: smoothed at half resolution (fast), then upscaled
        c = cv2.resize(roi, (max(8, w // 2), max(8, h // 2)), interpolation=cv2.INTER_AREA)
        for _ in range(2):
            c = cv2.bilateralFilter(c, 5, 50, 5)
        hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
        hsv[..., 1] = cv2.LUT(hsv[..., 1], self.s_lut)
        hsv[..., 2] = cv2.LUT(cv2.medianBlur(hsv[..., 2], 5), self.v_lut)
        c = cv2.resize(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR), (w, h), interpolation=cv2.INTER_LINEAR)
        # outlines: full resolution so they stay thin and crisp
        g = cv2.medianBlur(gray_of(roi), 5)
        lines = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 9, 7)
        lines = cv2.morphologyEx(lines, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))   # drop specks
        alpha = cv2.GaussianBlur(lines, (3, 3), 0).astype(np.float32) * (0.85 / 255)
        ink = np.full_like(c, 30)
        return cv2.blendLinear(ink, c, alpha, 1.0 - alpha)


# ---------------------------------------------------------------- magic
def _portal_center(ctx):
    x0, y0 = ctx.offset
    h, w = ctx.roi_hw
    return x0 + w / 2, y0 + h / 2


@register
class Magnify(Filter):
    name = "MAGNIFY"
    description = "Zoom lens: everything inside the frame is shown 2x larger."
    ZOOM = 2.0

    def apply(self, roi, ctx):
        h, w = roi.shape[:2]
        H, W = ctx.frame.shape[:2]
        cx, cy = _portal_center(ctx)
        sw, sh = w / self.ZOOM, h / self.ZOOM
        sx0 = int(np.clip(cx - sw / 2, 0, W - sw))
        sy0 = int(np.clip(cy - sh / 2, 0, H - sh))
        src = ctx.frame[sy0:sy0 + int(sh), sx0:sx0 + int(sw)]
        out = cv2.resize(src, (w, h), interpolation=cv2.INTER_CUBIC)
        blur = cv2.GaussianBlur(out, (0, 0), 1.5)
        return cv2.addWeighted(out, 1.4, blur, -0.4, 0)                        # light sharpen


@register
class Kaleidoscope(Filter):
    name = "KALEIDOSCOPE"
    description = "6-way mirrored kaleidoscope that slowly rotates."
    SEGMENTS = 6

    def apply(self, roi, ctx):
        # The mirrored map is continuous, so compute it at half resolution and upscale the MAP
        # (not the image): output stays full resolution, trig cost drops 4x.
        h, w = roi.shape[:2]
        sh, sw = max(2, h // 2), max(2, w // 2)
        cx, cy = _portal_center(ctx)
        x0, y0 = ctx.offset
        y, x = np.mgrid[0:sh, 0:sw].astype(np.float32)
        dx = x * (w / sw) + x0 - cx
        dy = y * (h / sh) + y0 - cy
        r = np.sqrt(dx * dx + dy * dy)
        wedge = 2 * math.pi / self.SEGMENTS
        a = (np.arctan2(dy, dx) + ctx.t * 0.4) % wedge
        a = np.where(a > wedge / 2, wedge - a, a)                              # mirror inside wedge
        map_x = cv2.resize((cx + r * np.cos(a)).astype(np.float32), (w, h))
        map_y = cv2.resize((cy + r * np.sin(a)).astype(np.float32), (w, h))
        return cv2.remap(ctx.frame, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
