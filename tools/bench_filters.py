"""Offline per-filter timing + contract check (no camera needed).

    python tools/bench_filters.py                 # synthetic test frame
    python tools/bench_filters.py --image me.jpg  # your own frame
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from filters import ORDER, FrameContext, build_filters  # noqa: E402
from portal import apply_portal  # noqa: E402


def synthetic_frame(w=1280, h=720):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.dstack([xx / w * 255, yy / h * 255, (1 - xx / w) * 200]).astype(np.uint8)
    cv2.circle(img, (w // 2, h // 2), 90, (40, 180, 240), -1)
    cv2.rectangle(img, (60, 60), (200, 220), (250, 250, 250), -1)
    cv2.putText(img, "PORTAL", (240, 420), cv2.FONT_HERSHEY_DUPLEX, 2, (20, 20, 20), 3)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--runs", type=int, default=20)
    args = ap.parse_args()
    frame = cv2.imread(args.image) if args.image else synthetic_frame()
    if frame is None:
        sys.exit(f"could not read {args.image}")
    H, W = frame.shape[:2]
    sizes = [200, 400, 600]
    print(f"frame {W}x{H}; ms per call (mean of {args.runs})")
    print(f"{'filter':<14}" + "".join(f"{s:>9}px" for s in sizes))
    for f in build_filters(ORDER):
        f.on_enter()
        row = []
        for s in sizes:
            cx, cy = W // 2, H // 2
            poly = np.array([[cx - s // 2, cy - s // 2], [cx + s // 2, cy - s // 3],
                             [cx + s // 2, cy + s // 2], [cx - s // 3, cy + s // 2]], np.int32).reshape(-1, 1, 2)
            times = []
            for k in range(args.runs + 2):
                work = frame.copy()
                ctx = FrameContext(frame=work, t=k / 30, idx=k, portal_poly=poly,
                                   bg_plate=frame.astype(np.float32))
                t0 = time.perf_counter()
                apply_portal(work, poly, f, ctx, feather=0)
                if k >= 2:
                    times.append((time.perf_counter() - t0) * 1000)
                assert work.shape == frame.shape and work.dtype == np.uint8
            row.append(np.mean(times))
        flag = "  <- consider scale<1" if row[-1] > 15 else ""
        print(f"{f.name:<14}" + "".join(f"{m:>11.1f}" for m in row) + flag)


if __name__ == "__main__":
    main()
