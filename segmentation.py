"""Optional person-segmentation hook (MediaPipe selfie segmentation ships with mediapipe 0.10.21,
no download needed). Produces a full-frame float32 mask 0..1 -> FrameContext.person_mask.

Swap this class for any other model (ONNX, etc.) as long as `mask(frame_bgr)` returns the same.
"""
import cv2
import mediapipe as mp


class SelfieSegmenter:
    def __init__(self, model_selection=1):
        self._seg = mp.solutions.selfie_segmentation.SelfieSegmentation(model_selection=model_selection)

    def mask(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        res = self._seg.process(rgb)
        return res.segmentation_mask

    def close(self):
        self._seg.close()
