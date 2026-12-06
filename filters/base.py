"""Filter contract, per-frame context, registry and optional ONNX model hook.

Contract: Filter.apply(roi_bgr uint8 HxWx3, ctx) -> uint8 HxWx3 of the SAME shape.
The main loop only ever calls Filter.process(); it never knows which filter is active.
"""
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np


@dataclass
class FrameContext:
    frame: np.ndarray                 # full mirrored frame, BEFORE compositing (treat as read-only)
    t: float = 0.0                    # seconds since start (for animated filters)
    idx: int = 0                      # frame counter
    offset: tuple = (0, 0)            # (x0, y0) of the ROI in frame coordinates
    mask: np.ndarray | None = None    # ROI-local uint8 portal mask (full-res ROI size)
    roi_hw: tuple = (0, 0)            # full-res ROI (h, w)
    scale: float = 1.0                # < 1 when the filter is running on a downscaled ROI
    portal_poly: np.ndarray | None = None
    hands: dict = field(default_factory=dict)        # {label: (21,2) float32}
    # ---- hooks (None unless enabled)
    person_mask: np.ndarray | None = None  # full-frame float32 0..1 from segmentation
    bg_plate: np.ndarray | None = None     # full-frame float32 background plate (INVISIBILITY)

    def local(self, full, shape=None, interp=cv2.INTER_LINEAR):
        """Crop a full-frame array to this ROI; resize to `shape` (h, w) if the filter runs scaled."""
        x0, y0 = self.offset
        h, w = self.roi_hw
        crop = full[y0:y0 + h, x0:x0 + w]
        if shape is not None and crop.shape[:2] != tuple(shape[:2]):
            crop = cv2.resize(crop, (shape[1], shape[0]), interpolation=interp)
        return crop


class Filter:
    name = "BASE"
    scale = 1.0          # set < 1 for expensive filters: processed small, upscaled back
    description = ""

    def on_enter(self):
        """Called when the filter becomes active: reset per-activation state here."""

    def on_exit(self):
        """Called when switching away."""

    def apply(self, roi, ctx):
        raise NotImplementedError

    def process(self, roi, ctx):
        """Handles optional downscaling and enforces the output contract."""
        h, w = roi.shape[:2]
        if self.scale < 1.0:
            sw, sh = max(8, int(w * self.scale)), max(8, int(h * self.scale))
            small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
            out = self.apply(small, replace(ctx, scale=self.scale))
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            out = self.apply(roi, ctx)
        if out.dtype != np.uint8:
            out = np.clip(out, 0, 255).astype(np.uint8)
        if out.ndim == 2:
            out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
        if out.shape[:2] != (h, w):
            out = cv2.resize(out, (w, h))
        return out


REGISTRY: dict[str, type[Filter]] = {}


def register(cls):
    if cls.name in REGISTRY:
        raise ValueError(f"duplicate filter name {cls.name}")
    REGISTRY[cls.name] = cls
    return cls


# ---------------------------------------------------------------- helpers shared by filters
def gray_of(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def gradient_lut(stops):
    """stops: [(pos 0..255, (b,g,r)), ...] -> (256,3) uint8 colour ramp for `lut[gray]` indexing."""
    xs = np.array([s[0] for s in stops], np.float32)
    cols = np.array([s[1] for s in stops], np.float32)
    v = np.arange(256, dtype=np.float32)
    return np.stack([np.interp(v, xs, cols[:, c]) for c in range(3)], axis=1).astype(np.uint8)


def global_rows(ctx, n_rows):
    """Absolute frame row index for each ROI row (handles downscaled filters). Anchors patterns."""
    y0 = ctx.offset[1]
    return (y0 + np.arange(n_rows) / ctx.scale).astype(np.int32)


def global_cols(ctx, n_cols):
    x0 = ctx.offset[0]
    return (x0 + np.arange(n_cols) / ctx.scale).astype(np.int32)


# ---------------------------------------------------------------- optional model hook
class ModelHook:
    """Lazily loads an .onnx model if the file exists AND onnxruntime is installed.

    `available` is False otherwise, so filters fall back to their OpenCV path.
        pip install onnxruntime        (or onnxruntime-directml for GPU on Windows)
    """

    def __init__(self, path):
        self.path = Path(path)
        self.session = None
        self.input_name = None
        self.input_shape = None
        self._tried = False

    @property
    def available(self):
        if not self._tried:
            self._tried = True
            if self.path.is_file():
                try:
                    import onnxruntime as ort
                    self.session = ort.InferenceSession(str(self.path), providers=ort.get_available_providers())
                    inp = self.session.get_inputs()[0]
                    self.input_name, self.input_shape = inp.name, inp.shape
                    print(f"[ModelHook] loaded {self.path} input={self.input_shape}")
                except Exception as e:  # missing onnxruntime, bad model, ...
                    print(f"[ModelHook] {self.path}: falling back to OpenCV ({e})")
                    self.session = None
        return self.session is not None

    @property
    def nchw(self):
        s = self.input_shape or []
        return len(s) == 4 and s[1] == 3

    def run(self, blob):
        return self.session.run(None, {self.input_name: blob})[0]
