"""Hand tracking helper built on MediaPipe Hands (legacy `mp.solutions` API).

Backward compatible with the original version:
    detector = handDetector()
    img = detector.findHands(img)            # draw=True still draws the skeleton
    lmList = detector.findPosition(img)      # [[id, cx, cy], ...] or [] -- never crashes

New, additive helpers:
    detector.findAllHands(img)  -> [{'label', 'score', 'lm' (21x2 float32 pixels)}], keyed by handedness
    detector.drawHands(img)     -> draw the skeleton later (e.g. AFTER a filter has been applied)
    handDetector.handScale(lm)  -> wrist->middle-MCP distance, used to normalise pinch distance
    FPSCounter, window_closed(name)

MediaPipe pinned at 0.10.21 (see requirements.txt): `mp.solutions` is the legacy API.
"""
import time

import cv2
import mediapipe as mp
import numpy as np

THUMB_TIP, INDEX_TIP = 4, 8
WRIST, MIDDLE_MCP = 0, 9


class FPSCounter:
    """Smoothed FPS using perf_counter. Returns 0 until the second frame; never divides by zero."""

    def __init__(self, alpha=0.1):
        self.alpha = alpha
        self.fps = 0.0
        self._prev = None

    def tick(self):
        now = time.perf_counter()
        if self._prev is not None:
            dt = now - self._prev
            if dt > 0:
                inst = 1.0 / dt
                self.fps = inst if self.fps == 0 else (1 - self.alpha) * self.fps + self.alpha * inst
        self._prev = now
        return self.fps


def window_closed(name):
    """True once the user clicked the window's X button (or the window no longer exists).

    Must be called after at least one cv2.imshow(name, ...) + cv2.waitKey(...).
    """
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) < 1
    except cv2.error:
        return True


class handDetector():
    def __init__(self, mode=False, maxHands=2, modelComplexity=1, detectionCon=0.5, trackCon=0.5):
        self.mode = mode
        self.maxHands = maxHands
        self.modelComplexity = modelComplexity
        self.detectionCon = detectionCon
        self.trackCon = trackCon

        self.mpHands = mp.solutions.hands
        # Keyword args: positional order is not a stable contract across MediaPipe versions.
        self.hands = self.mpHands.Hands(
            static_image_mode=mode,
            max_num_hands=maxHands,
            model_complexity=modelComplexity,
            min_detection_confidence=detectionCon,
            min_tracking_confidence=trackCon,
        )
        self.mpDraw = mp.solutions.drawing_utils
        self.results = None  # findPosition before findHands no longer raises AttributeError

    # ------------------------------------------------------------------ original API
    def findHands(self, img, draw=True):
        imgRGB = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        imgRGB.flags.writeable = False  # lets MediaPipe skip a copy
        self.results = self.hands.process(imgRGB)
        if draw:
            self.drawHands(img)
        return img

    def findPosition(self, img, handNo=0, draw=True):
        """[[id, cx, cy], ...] for hand `handNo`, or [] if that hand is not visible.

        Note: hand order is NOT stable between frames; prefer findAllHands() and the labels.
        """
        hands = self._landmarks()
        if handNo < 0 or handNo >= len(hands):
            return []
        h, w = img.shape[:2]
        lmList = []
        for id, lm in enumerate(hands[handNo].landmark):
            cx = min(max(int(lm.x * w), 0), w - 1)  # clamp: MediaPipe can return <0 or >1
            cy = min(max(int(lm.y * h), 0), h - 1)
            lmList.append([id, cx, cy])
            if draw:
                cv2.circle(img, (cx, cy), 15, (255, 0, 255), cv2.FILLED)
        return lmList

    # ------------------------------------------------------------------ new API
    def findAllHands(self, img):
        """All visible hands as dicts: {'label': 'Left'|'Right', 'score': float, 'lm': (21,2) float32}.

        Labels assume a mirrored (cv2.flip(frame, 1)) selfie image, which is what MediaPipe expects.
        If MediaPipe reports the same label twice, the second hand gets the other label so dict
        keys stay unique.
        """
        hands = self._landmarks()
        if not hands:
            return []
        h, w = img.shape[:2]
        handedness = self.results.multi_handedness or []
        out, used = [], set()
        for i, handLms in enumerate(hands):
            pts = np.array([[lm.x * w, lm.y * h] for lm in handLms.landmark], dtype=np.float32)
            pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, h - 1)
            label, score = f"Hand{i}", 0.0
            if i < len(handedness):
                cls = handedness[i].classification[0]
                label, score = cls.label, float(cls.score)
            if label in used:
                other = {"Left": "Right", "Right": "Left"}.get(label, f"Hand{i}")
                label = other if other not in used else f"Hand{i}"
            used.add(label)
            out.append({"label": label, "score": score, "lm": pts})
        return out

    def drawHands(self, img):
        for handLms in self._landmarks():
            self.mpDraw.draw_landmarks(img, handLms, self.mpHands.HAND_CONNECTIONS)
        return img

    @staticmethod
    def handScale(lm):
        """Wrist -> middle-finger MCP distance in pixels: a size reference independent of camera distance."""
        lm = np.asarray(lm, dtype=np.float32)
        return float(np.linalg.norm(lm[MIDDLE_MCP] - lm[WRIST])) + 1e-6

    @staticmethod
    def pinchRatio(lm):
        """dist(thumb tip, index tip) / handScale -- scale-invariant pinch measure."""
        lm = np.asarray(lm, dtype=np.float32)
        return float(np.linalg.norm(lm[THUMB_TIP] - lm[INDEX_TIP])) / handDetector.handScale(lm)

    def close(self):
        self.hands.close()

    def _landmarks(self):
        if self.results is None or not self.results.multi_hand_landmarks:
            return []
        return self.results.multi_hand_landmarks


def main():
    win = "Image"
    cap = cv2.VideoCapture(0)
    detector = handDetector()
    fps = FPSCounter()
    cv2.namedWindow(win)
    try:
        while True:
            success, img = cap.read()
            if not success or img is None:
                print("Failed to grab frame from camera.")
                break
            img = cv2.flip(img, 1)
            img = detector.findHands(img)
            lmList = detector.findPosition(img)
            if len(lmList) != 0:
                print(lmList[8])

            cv2.putText(img, str(int(fps.tick())), (10, 70), cv2.FONT_HERSHEY_DUPLEX, 3, (255, 0, 255), 2)
            cv2.imshow(win, img)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27) or window_closed(win):  # q, Esc, or the window's X button
                break
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
