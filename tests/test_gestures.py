import pytest

from gestures import LOST, OPEN, PINCHED, PinchSwitch


def run(sw, seq, label="Right", dt=1 / 30, t0=0.0):
    """seq: ratios (None = hand missing). Returns number of advances."""
    fires, t = 0, t0
    for r in seq:
        fires += sw.update({} if r is None else {label: r}, now=t)
        t += dt
    return fires


def test_single_pinch_release_advances_once():
    sw = PinchSwitch()
    assert run(sw, [1.0] * 5 + [0.1] * 5 + [1.0] * 5) == 1


def test_holding_pinch_never_skips():
    sw = PinchSwitch()
    assert run(sw, [1.0] * 3 + [0.1] * 300) == 0      # fires on release only
    assert run(sw, [1.0] * 5, t0=20) == 1


def test_jitter_between_thresholds_does_nothing():
    sw = PinchSwitch()
    assert run(sw, [1.0, 0.1] + [0.30, 0.35, 0.28, 0.38] * 20) == 0
    sw2 = PinchSwitch()
    assert run(sw2, [0.1] * 5 + [0.30, 0.35, 0.28, 0.38] * 20) == 0
    assert sw2.state("Right") == PINCHED


def test_single_frame_spikes_are_ignored():
    sw = PinchSwitch(confirm=2)
    assert run(sw, [1.0, 0.1, 1.0, 0.1, 1.0, 0.1, 1.0]) == 0


def test_dropout_while_pinched_cannot_double_fire():
    sw = PinchSwitch(lost_frames=8)
    assert run(sw, [0.1] * 5 + [None] * 20 + [0.1] * 10) == 0
    assert sw.state("Right") == LOST
    assert run(sw, [1.0] * 5, t0=10) == 0                # re-arms without firing
    assert sw.state("Right") == OPEN
    assert run(sw, [0.1] * 5 + [1.0] * 5, t0=20) == 1


def test_short_dropout_keeps_pinch():
    sw = PinchSwitch(lost_frames=8)
    assert run(sw, [0.1] * 5 + [None] * 3 + [0.1] * 3 + [1.0] * 5) == 1


def test_two_hands_releasing_together_fire_once():
    sw = PinchSwitch()
    t, fires = 0.0, 0
    for _ in range(5):
        fires += sw.update({"Left": 0.1, "Right": 0.1}, now=t); t += 1 / 30
    for _ in range(5):
        fires += sw.update({"Left": 1.0, "Right": 1.0}, now=t); t += 1 / 30
    assert fires == 1


def test_ten_cycles_ten_advances():
    sw = PinchSwitch()
    assert run(sw, ([1.0] * 10 + [0.1] * 10) * 10 + [1.0] * 10) == 10


def test_invalid_thresholds():
    with pytest.raises(ValueError):
        PinchSwitch(pinch=0.4, release=0.3)
