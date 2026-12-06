"""INVISIBILITY: the portal shows the background *behind* whatever is inside it.

BackgroundPlate is updated EVERY frame by the app (not only while this filter is active), but
only where nothing interesting is: outside the portal, outside the hands, and outside the
person (when segmentation is enabled). So the plate heals itself over time.

Honest limits: the camera must not move, and auto-exposure/white-balance shifts make the plate
mismatch. Without segmentation, a person sitting still slowly gets learned into the plate;
press `b` in the app, step out of frame, and a clean plate is captured after a countdown.
"""
import cv2
import numpy as np

from .base import Filter, register


class BackgroundPlate:
    def __init__(self, fast_alpha=0.25, slow_alpha=0.02, fast_frames=30):
        self.plate = None
        self.fast_alpha, self.slow_alpha, self.fast_frames = fast_alpha, slow_alpha, fast_frames
        self._n = 0

    def reset(self):
        self.plate, self._n = None, 0

    def capture(self, frame):
        """Hard reset to this exact frame (used after the 'b' countdown)."""
        self.plate = frame.astype(np.float32)
        self._n = self.fast_frames

    def update(self, frame, portal_poly=None, hands=None, person_mask=None):
        if self.plate is None or self.plate.shape != frame.shape:
            self.plate = frame.astype(np.float32)
            self._n = 0
            return
        keep = np.full(frame.shape[:2], 255, np.uint8)
        if portal_poly is not None:
            cv2.fillPoly(keep, [portal_poly], 0)
        for pts in (hands or {}).values():
            cv2.fillPoly(keep, [cv2.convexHull(pts.astype(np.int32))], 0)
        if person_mask is not None:
            keep[person_mask > 0.3] = 0
        keep = cv2.erode(keep, np.ones((25, 25), np.uint8))           # generous margin around exclusions
        alpha = self.fast_alpha if self._n < self.fast_frames else self.slow_alpha
        cv2.accumulateWeighted(frame, self.plate, alpha, mask=keep)
        self._n += 1


@register
class Invisibility(Filter):
    name = "INVISIBILITY"
    description = "See-through window onto the learned background plate, with a faint heat-haze shimmer."

    def apply(self, roi, ctx):
        if ctx.bg_plate is None:
            return roi
        bg = ctx.local(ctx.bg_plate).astype(np.uint8)
        if bg.shape[:2] != roi.shape[:2]:
            return roi
        h, w = bg.shape[:2]
        x0, y0 = ctx.offset
        xs = np.arange(w, dtype=np.float32) + x0
        ys = np.arange(h, dtype=np.float32) + y0
        map_x = (xs[None, :] + 1.5 * np.sin(ys[:, None] * 0.09 + ctx.t * 5) - x0).astype(np.float32)
        map_y = np.broadcast_to((ys - y0)[:, None], (h, w)).astype(np.float32)
        return cv2.remap(bg, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
