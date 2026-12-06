"""Hand-framed portal filter switcher.

    python portal_app.py                     # webcam
    python portal_app.py --source clip.mp4   # replay a recorded clip (repeatable testing)
    python portal_app.py --list              # print the filter cycle

Gesture: frame a region with both hands (thumbs + index fingers) or one hand (thumb-index circle).
Pinch thumb tip (4) to index tip (8) and RELEASE -> next filter.

Quit: click the window's X button, or press q / Esc (in fullscreen there is no X: use q / Esc).
Dev keys: f fullscreen on/off, n/p next/prev, 0 home, h landmark lights on/off, b clean background (3 s countdown),
          s segmentation on/off, r record raw clip to recordings/.
"""
import argparse
import time
import traceback
from pathlib import Path

import cv2
import numpy as np

import config as cfg
from filters import ORDER, BackgroundPlate, FrameContext, build_filters
from gestures import PINCHED, PinchSwitch
from hand_tracking_module import INDEX_TIP, THUMB_TIP, FPSCounter, handDetector, window_closed
from portal import Portal, PointSmoother, apply_portal, draw_rim

FONT = cv2.FONT_HERSHEY_DUPLEX


def enable_dpi_awareness():
    """Without this, Windows display scaling (e.g. 150%) stretches the OpenCV window -> blurry pixels."""
    try:
        import ctypes
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass  # not Windows


def open_source(source):
    if source.isdigit():
        idx = int(source)
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)          # DSHOW opens much faster on Windows
        if not cap.isOpened():
            cap = cv2.VideoCapture(idx)
        if cfg.CAMERA_FOURCC:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*cfg.CAMERA_FOURCC))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg.FRAME_W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg.FRAME_H)
        return cap, False
    cap = cv2.VideoCapture(source)
    return cap, True


def fit_to_window(img, win):
    """Scale the frame ourselves (smooth interpolation, aspect kept, black bars) to the window's
    real pixel size, so OpenCV/Windows never do their own blocky stretching."""
    h, w = img.shape[:2]
    try:
        _, _, tw, th = cv2.getWindowImageRect(win)
    except cv2.error:
        tw, th = w, h
    if tw <= 0 or th <= 0 or (tw, th) == (w, h):
        return img
    s = min(tw / w, th / h)
    nw, nh = max(1, round(w * s)), max(1, round(h * s))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    if (nw, nh) == (tw, th):
        return resized
    canvas = np.zeros((th, tw, 3), np.uint8)
    y0, x0 = (th - nh) // 2, (tw - nw) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def put_text(img, text, org, scale, color, thick=1):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thick, cv2.LINE_AA)


def text_center(img, text, y, scale, color, thick):
    (tw, _), _ = cv2.getTextSize(text, FONT, scale, thick)
    put_text(img, text, ((img.shape[1] - tw) // 2, y), scale, color, thick)


def draw_hud(img, filters, i, fps, ms, error, extra):
    """Drawn on the final display image, so text is crisp at any window size."""
    s = img.shape[0] / 1080
    th = max(1, round(1.5 * s))
    put_text(img, f"{filters[i].name}  {i + 1}/{len(filters)}", (round(24 * s), round(44 * s)),
             0.75 * s, (255, 255, 255), th)
    status = f"{fps:3.0f} FPS  {ms:4.1f} ms" + (f"  {extra}" if extra else "")
    put_text(img, status, (round(24 * s), img.shape[0] - round(20 * s)), 0.5 * s, (200, 200, 200), max(1, th - 1))
    if error:
        put_text(img, f"filter error: {error}"[:80], (round(24 * s), round(80 * s)), 0.5 * s, (60, 60, 255),
                 max(1, th - 1))


def draw_lights(img, hands, poly, show_dots):
    """White glowing landmark dots + white portal edge. The halo is drawn at 1/4 resolution,
    blurred, upscaled and added (cheap), then crisp cores are drawn on top."""
    h, w = img.shape[:2]
    q = 4
    white = cfg.LANDMARK_COLOR
    if cfg.GLOW_STRENGTH > 0 and (show_dots or poly is not None):
        halo = np.zeros((h // q, w // q, 3), np.uint8)
        if show_dots:
            for pts in hands.values():
                for x, y in pts:
                    cv2.circle(halo, (int(x / q), int(y / q)), 2, white, -1, cv2.LINE_AA)
        if poly is not None and cfg.RIM_THICKNESS > 0:
            dim = tuple(int(c * 0.35) for c in cfg.RIM_COLOR)          # edge glow subtler than the dots
            cv2.polylines(halo, [poly // q], True, dim, 1, cv2.LINE_AA)
        halo = cv2.GaussianBlur(halo, (0, 0), 1.3)
        halo = cv2.resize(halo, (w, h), interpolation=cv2.INTER_LINEAR)
        cv2.add(img, cv2.convertScaleAbs(halo, alpha=cfg.GLOW_STRENGTH), dst=img)
    if poly is not None:
        draw_rim(img, poly, cfg.RIM_COLOR, cfg.RIM_THICKNESS)
    if show_dots:
        for pts in hands.values():
            for x, y in pts:
                cv2.circle(img, (int(x), int(y)), cfg.LANDMARK_RADIUS, white, -1, cv2.LINE_AA)


def draw_pinch_rings(img, hands, ratios, switch):
    for label, pts in hands.items():
        r = ratios.get(label)
        if r is None:
            continue
        c = tuple(int(v) for v in (pts[THUMB_TIP] + pts[INDEX_TIP]) / 2)
        rad = cfg.PINCH_DOT_RADIUS
        if switch.state(label) == PINCHED:
            cv2.circle(img, c, rad, cfg.PINCH_DOT_COLOR, -1, cv2.LINE_AA)
        else:
            p = switch.progress(r)
            if p > 0:
                cv2.ellipse(img, c, (rad + 3, rad + 3), -90, 0, int(360 * p), cfg.PINCH_DOT_COLOR, 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=str(cfg.CAMERA_INDEX), help="camera index or video file")
    ap.add_argument("--list", action="store_true", help="print the filter cycle and exit")
    args = ap.parse_args()

    filters = build_filters(ORDER)
    if args.list:
        for k, f in enumerate(filters):
            print(f"{k:2d}  {f.name:<14} {f.description}")
        return

    enable_dpi_awareness()
    cap, is_file = open_source(args.source)
    if not cap.isOpened():
        print(f"Could not open source {args.source!r} (camera busy in another app?)")
        return

    detector = handDetector(maxHands=cfg.MAX_HANDS, modelComplexity=cfg.MODEL_COMPLEXITY,
                            detectionCon=cfg.DETECTION_CON, trackCon=cfg.TRACK_CON)
    switch = PinchSwitch(cfg.PINCH_RATIO, cfg.RELEASE_RATIO, cfg.CONFIRM_FRAMES,
                         cfg.LOST_FRAMES, cfg.REFRACTORY_S)
    smoother = PointSmoother(cfg.SMOOTH_ALPHA)
    portal = Portal(hold_s=cfg.HOLD_LAST_S, two_hand_ids=cfg.TWO_HAND_IDS,
                    one_hand_scale=cfg.ONE_HAND_SCALE, min_area_frac=cfg.MIN_AREA_FRAC,
                    mode=cfg.POLYGON_MODE)
    bg = BackgroundPlate()
    segmenter = None
    use_seg = cfg.USE_SEGMENTATION
    fps = FPSCounter()

    idx = 0
    filters[idx].on_enter()
    show_dots = cfg.SHOW_LANDMARKS
    ms_avg = 0.0
    error, broken = None, set()
    bg_capture_at = None
    writer = None
    read_fails = 0
    t_start = time.perf_counter()
    frame_idx = 0

    def switch_to(new_idx):
        nonlocal idx, error
        filters[idx].on_exit()
        idx = new_idx % len(filters)
        filters[idx].on_enter()
        error = None
        print(f"-> {filters[idx].name}")

    fullscreen = cfg.FULLSCREEN

    def apply_window_mode():
        mode = cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(cfg.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, mode)

    # WINDOW_NORMAL = resizable / maximizable; fullscreen toggled with f
    cv2.namedWindow(cfg.WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(cfg.WINDOW_NAME, cfg.FRAME_W, cfg.FRAME_H)
    apply_window_mode()
    try:
        while True:
            ok, raw = cap.read()
            if not ok or raw is None:
                if is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)        # loop the clip
                    continue
                read_fails += 1
                if read_fails > 30:
                    print("Camera stopped delivering frames.")
                    break
                cv2.waitKey(10)
                continue
            read_fails = 0
            if writer is not None:
                writer.write(raw)                                # record raw, un-mirrored
            frame = cv2.flip(raw, 1) if cfg.MIRROR else raw
            now = time.perf_counter()
            t = now - t_start

            # ---- tracking (draw=False: nothing may be drawn before the filter runs)
            detector.findHands(frame, draw=False)
            raw_hands = {h["label"]: h["lm"] for h in detector.findAllHands(frame)}
            ratios = {lab: handDetector.pinchRatio(p) for lab, p in raw_hands.items()}
            hands = smoother.update(raw_hands)

            # ---- gesture
            if switch.update(ratios, now):
                switch_to(idx + 1)
            frozen = switch.any_pinched or any(r < cfg.RELEASE_RATIO for r in ratios.values())

            # ---- optional segmentation + background plate (always learning)
            person_mask = None
            if use_seg:
                if segmenter is None:
                    from segmentation import SelfieSegmenter
                    segmenter = SelfieSegmenter()
                person_mask = segmenter.mask(frame)
            poly = portal.update(hands, frame.shape, frozen=frozen, now=now)
            if bg_capture_at is not None and now >= bg_capture_at:
                bg.capture(frame)
                bg_capture_at = None
                print("background plate captured")
            else:
                bg.update(frame, poly, raw_hands, person_mask)

            # ---- portal filter (ROI only)
            filt = filters[idx]
            ms = 0.0
            if poly is not None and filt.name not in broken:
                ctx = FrameContext(frame=frame, t=t, idx=frame_idx, portal_poly=poly, hands=hands,
                                   person_mask=person_mask, bg_plate=bg.plate)
                try:
                    ms = apply_portal(frame, poly, filt, ctx, cfg.ROI_PAD, cfg.FEATHER)
                except Exception as e:                       # keep the demo alive, report once
                    traceback.print_exc()
                    broken.add(filt.name)
                    error = f"{filt.name}: {e}"
            ms_avg = ms if ms_avg == 0 else 0.9 * ms_avg + 0.1 * ms

            # ---- overlays (always last): glowing white edge + landmark lights, then red pinch dot
            draw_lights(frame, hands, poly, show_dots)
            draw_pinch_rings(frame, hands, ratios, switch)
            extra = []
            if writer is not None:
                extra.append("REC")
            if use_seg:
                extra.append("SEG")
            disp = fit_to_window(frame, cfg.WINDOW_NAME)
            if bg_capture_at is not None:
                s = disp.shape[0] / 1080
                text_center(disp, f"step out of frame: {bg_capture_at - now:.1f}s", disp.shape[0] // 2,
                            1.2 * s, (60, 200, 255), max(1, round(2 * s)))
            draw_hud(disp, filters, idx, fps.tick(), ms_avg, error, " ".join(extra))

            cv2.imshow(cfg.WINDOW_NAME, disp)
            key = cv2.waitKey(1) & 0xFF
            # Close on q / Esc / the window's X button.
            if key in (ord("q"), 27) or window_closed(cfg.WINDOW_NAME):
                break
            if key == ord("n"):
                switch_to(idx + 1)
            elif key == ord("p"):
                switch_to(idx - 1)
            elif key == ord("0"):
                switch_to(0)
            elif key == ord("h"):
                show_dots = not show_dots
            elif key == ord("f"):
                fullscreen = not fullscreen
                apply_window_mode()
            elif key == ord("b"):
                bg_capture_at = now + 3.0
            elif key == ord("s"):
                use_seg = not use_seg
            elif key == ord("r"):
                if writer is None:
                    Path("recordings").mkdir(exist_ok=True)
                    path = f"recordings/clip_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
                    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30,
                                             (raw.shape[1], raw.shape[0]))
                    print(f"recording -> {path}")
                else:
                    writer.release()
                    writer = None
                    print("recording stopped")
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        detector.close()
        if segmenter is not None:
            segmenter.close()
        cv2.destroyAllWindows()
        cv2.waitKey(1)          # lets the window actually disappear on Windows


if __name__ == "__main__":
    main()
