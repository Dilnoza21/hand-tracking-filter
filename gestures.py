"""Debounced pinch switch with hysteresis.

Per hand label:
    OPEN --ratio<pinch for N frames--> PINCHED --ratio>release for N frames--> OPEN (+1 advance)
    PINCHED --missing > lost_frames--> LOST --seen open for N frames--> OPEN (no advance)

Holding a pinch never advances more than once; jitter between the two thresholds changes
nothing; a tracking dropout mid-pinch cannot double-fire; a global refractory period keeps
two hands releasing together from advancing twice.
"""
import time

OPEN, PINCHED, LOST = "OPEN", "PINCHED", "LOST"


class _HandState:
    __slots__ = ("state", "counter", "missing")

    def __init__(self):
        self.state, self.counter, self.missing = OPEN, 0, 0


class PinchSwitch:
    def __init__(self, pinch=0.25, release=0.40, confirm=2, lost_frames=8, refractory=0.25):
        if release <= pinch:
            raise ValueError("release threshold must be wider (larger) than pinch threshold")
        self.pinch, self.release = pinch, release
        self.confirm, self.lost_frames, self.refractory = confirm, lost_frames, refractory
        self._hands = {}
        self._last_fire = float("-inf")

    def update(self, ratios, now=None):
        """ratios: {hand_label: pinch_ratio} for hands visible this frame. Returns True to advance."""
        now = time.perf_counter() if now is None else now
        fired = False
        for label in set(self._hands) | set(ratios):
            h = self._hands.setdefault(label, _HandState())
            r = ratios.get(label)

            if r is None:  # hand not visible this frame
                if h.state == PINCHED:
                    h.missing += 1
                    if h.missing > self.lost_frames:
                        h.state, h.counter = LOST, 0
                else:
                    h.counter = 0
                continue
            h.missing = 0

            if h.state == OPEN:
                h.counter = h.counter + 1 if r < self.pinch else 0
                if h.counter >= self.confirm:
                    h.state, h.counter = PINCHED, 0
            elif h.state == PINCHED:
                h.counter = h.counter + 1 if r > self.release else 0
                if h.counter >= self.confirm:
                    h.state, h.counter = OPEN, 0
                    if now - self._last_fire >= self.refractory:
                        fired, self._last_fire = True, now
            else:  # LOST: re-arm only after seeing a clearly open hand
                h.counter = h.counter + 1 if r > self.release else 0
                if h.counter >= self.confirm:
                    h.state, h.counter = OPEN, 0
        return fired

    def state(self, label):
        h = self._hands.get(label)
        return h.state if h else OPEN

    @property
    def any_pinched(self):
        return any(h.state == PINCHED for h in self._hands.values())

    def progress(self, ratio):
        """0..1 visual 'how close to a pinch' for HUD rings (1 = at pinch threshold)."""
        p = (self.release - ratio) / (self.release - self.pinch)
        return max(0.0, min(1.0, p))
