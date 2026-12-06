import numpy as np
import pytest

from filters import ORDER, REGISTRY, FrameContext, build_filters
from portal import Portal, apply_portal, build_polygon, roi_bounds

W, H = 640, 480


def hand(tx, ty, ix, iy, wrist=(0, 0)):
    pts = np.zeros((21, 2), np.float32)
    pts[0] = wrist
    pts[9] = (wrist[0], wrist[1] + 80)
    pts[4] = (tx, ty)
    pts[8] = (ix, iy)
    pts[3] = (tx, ty)
    pts[7] = (ix, iy)
    return pts


def test_two_hand_polygon_is_valid():
    hands = {"Left": hand(100, 300, 100, 100), "Right": hand(500, 100, 500, 300)}
    poly = build_polygon(hands, (H, W, 3))
    assert poly is not None and poly.dtype == np.int32 and len(poly) == 4


def test_one_hand_circle_and_degenerate():
    assert build_polygon({"Right": hand(200, 200, 400, 200)}, (H, W, 3)) is not None
    assert build_polygon({"Right": hand(200, 200, 205, 200)}, (H, W, 3)) is None   # pinched
    assert build_polygon({}, (H, W, 3)) is None


def test_out_of_frame_points_are_clamped():
    hands = {"Left": hand(-200, 900, -50, -300), "Right": hand(900, -100, 1200, 700)}
    poly = build_polygon(hands, (H, W, 3))
    assert poly[..., 0].min() >= 0 and poly[..., 0].max() < W
    assert poly[..., 1].min() >= 0 and poly[..., 1].max() < H
    x0, y0, x1, y1 = roi_bounds(poly, (H, W, 3), pad=8)
    assert 0 <= x0 < x1 <= W and 0 <= y0 < y1 <= H


def test_portal_freeze_and_hold():
    p = Portal(hold_s=0.15)
    hands = {"Left": hand(100, 300, 100, 100), "Right": hand(500, 100, 500, 300)}
    first = p.update(hands, (H, W, 3), now=0.0)
    assert p.update({}, (H, W, 3), frozen=True, now=5.0) is first
    assert p.update({}, (H, W, 3), now=0.1) is first          # within hold window
    assert p.update({}, (H, W, 3), now=1.0) is None


def test_order_names_exist():
    assert all(n in REGISTRY for n in ORDER)
    with pytest.raises(ValueError):
        build_filters(["NOPE"])


@pytest.mark.parametrize("name", sorted(REGISTRY))
@pytest.mark.parametrize("corner", ["center", "topleft", "bottomright", "tiny"])
def test_every_filter_keeps_contract(name, corner):
    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (H, W, 3), dtype=np.uint8)
    pts = {
        "center": [[200, 150], [440, 150], [440, 330], [200, 330]],
        "topleft": [[0, 0], [150, 0], [150, 120], [0, 120]],
        "bottomright": [[500, 380], [639, 380], [639, 479], [500, 479]],
        "tiny": [[300, 200], [330, 200], [330, 225], [300, 225]],
    }[corner]
    poly = np.array(pts, np.int32).reshape(-1, 1, 2)
    f = REGISTRY[name]()
    f.on_enter()
    for k in range(3):
        work = frame.copy()
        ctx = FrameContext(frame=work, t=k * 0.4, idx=k, portal_poly=poly,
                           bg_plate=frame.astype(np.float32))
        apply_portal(work, poly, f, ctx)
        assert work.shape == frame.shape and work.dtype == np.uint8
