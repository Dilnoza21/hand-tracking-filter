"""Portal polygon from hand landmarks + ROI-only filter compositing."""
import time
from dataclasses import replace

import cv2
import numpy as np

THUMB_TIP, INDEX_TIP = 4, 8


class PointSmoother:
    """EMA per hand label on the raw 21 landmarks (BEFORE any sorting, so vertices never get mixed up)."""

    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self._prev = {}

    def update(self, hands):
        """hands: {label: (21,2) float32} -> smoothed copy. Labels that disappear are forgotten."""
        out = {}
        for label, pts in hands.items():
            prev = self._prev.get(label)
            out[label] = pts.copy() if prev is None else prev + self.alpha * (pts - prev)
        self._prev = out
        return {k: v.copy() for k, v in out.items()}


def sort_angular(pts):
    """Order points by atan2 around the centroid. Non-self-intersecting only for star-shaped sets."""
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    return pts[np.argsort(ang)]


def build_polygon(hands, frame_shape, two_hand_ids=(4, 8), one_hand_scale=1.15,
                  min_area_frac=0.015, mode="hull"):
    """hands: {label: (21,2) float32}. Returns int32 (N,1,2) polygon or None.

    2+ hands -> corners from landmarks `two_hand_ids` of the two first hands (camera-frame gesture).
    1 hand   -> circle between thumb tip and index tip.
    Degenerate (too small) -> None.
    """
    H, W = frame_shape[:2]
    hand_pts = list(hands.values())[:2]
    if len(hand_pts) >= 2:
        pts = np.concatenate([p[list(two_hand_ids)] for p in hand_pts]).astype(np.float32)
        poly = cv2.convexHull(pts) if mode == "hull" else sort_angular(pts).reshape(-1, 1, 2)
    elif len(hand_pts) == 1:
        p = hand_pts[0]
        a, b = p[THUMB_TIP], p[INDEX_TIP]
        center = (a + b) / 2
        r = 0.5 * float(np.linalg.norm(a - b)) * one_hand_scale
        if r < 4:
            return None
        poly = cv2.ellipse2Poly((int(center[0]), int(center[1])), (int(r), int(r)), 0, 0, 360, 10)
        poly = poly.reshape(-1, 1, 2)
    else:
        return None

    poly = np.round(poly).astype(np.int32)
    poly[..., 0] = np.clip(poly[..., 0], 0, W - 1)
    poly[..., 1] = np.clip(poly[..., 1], 0, H - 1)
    if abs(cv2.contourArea(poly)) < min_area_frac * W * H:
        return None
    return poly


class Portal:
    """Holds the current polygon: freezes it during a pinch, keeps it briefly through dropouts."""

    def __init__(self, hold_s=0.15, **build_kwargs):
        self.hold_s = hold_s
        self.build_kwargs = build_kwargs
        self.poly = None
        self._t_good = 0.0

    def update(self, hands, frame_shape, frozen=False, now=None):
        now = time.perf_counter() if now is None else now
        if frozen and self.poly is not None:
            return self.poly
        poly = build_polygon(hands, frame_shape, **self.build_kwargs)
        if poly is not None:
            self.poly, self._t_good = poly, now
        elif self.poly is not None and now - self._t_good > self.hold_s:
            self.poly = None
        return self.poly


def roi_bounds(poly, frame_shape, pad):
    """Bounding box of the polygon, padded and clamped to the frame. None if too small."""
    H, W = frame_shape[:2]
    x, y, w, h = cv2.boundingRect(poly)
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(W, x + w + pad), min(H, y + h + pad)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    return x0, y0, x1, y1


def apply_portal(frame, poly, filt, base_ctx, pad=8, feather=9):
    """Run `filt` on the polygon's ROI only and composite it back into `frame` in place.

    Returns the filter's time in milliseconds (0 if nothing was done).
    """
    b = roi_bounds(poly, frame.shape, pad)
    if b is None:
        return 0.0
    x0, y0, x1, y1 = b
    roi = frame[y0:y1, x0:x1]                       # view: writing it writes the frame
    mask = np.zeros(roi.shape[:2], np.uint8)
    cv2.fillPoly(mask, [poly - np.array([x0, y0], np.int32)], 255, cv2.LINE_AA)

    ctx = replace(base_ctx, offset=(x0, y0), mask=mask, roi_hw=roi.shape[:2])
    t0 = time.perf_counter()
    out = filt.process(roi.copy(), ctx)
    ms = (time.perf_counter() - t0) * 1000

    if feather > 0:
        k = feather | 1
        alpha = cv2.GaussianBlur(mask, (k, k), 0).astype(np.float32) * (1 / 255)
        roi[:] = cv2.blendLinear(out, roi, alpha, 1.0 - alpha)
    else:
        cv2.copyTo(out, mask, roi)
    return ms


def draw_rim(frame, poly, color=(0, 0, 0), thickness=2):
    """Plain thin outline around the portal (thickness 0 = none)."""
    if thickness > 0:
        cv2.polylines(frame, [poly], True, color, thickness, cv2.LINE_AA)
