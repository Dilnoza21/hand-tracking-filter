# Hand Tracking Filter Portal

Make a frame with your hands in front of a webcam, and everything inside it gets a live camera filter. Pinch your thumb and index finger together, then let go, to move to the next filter.

Built with **Python**, **OpenCV** and **MediaPipe Hands**.

---

## Features

- **Hand-framed portal**: frame an area with **two hands** (thumbs and index fingers make the corners), or make a **circle with one hand** between your thumb and index finger.
- **Pinch to switch**: pinch and release to go to the next filter. The pinch detection waits a couple of frames before it reacts and uses separate pinch/release thresholds, so it doesn't flicker or skip filters.
- **28 filters** including Sparkle, Noir, Golden Hour, Prism, Movie, Neon Dream, Disposable, Thermal, Cartoon, Pencil, Pixel Avatar, Manga, Hologram, Glitch, Retro VHS, Kaleidoscope, Invisibility and more.
- **Fast**: filters only run on the area inside the portal, not the whole frame.
- **Glowing hand landmarks** and a glowing portal edge.
- **Extras**: record clips, replay a recorded video instead of the webcam, optional person segmentation, and an optional AnimeGANv2 ONNX model for the Anime filter.

## Requirements

- Python **3.9 – 3.12** (MediaPipe 0.10.21 does not support newer versions)
- A webcam

## Installation

```bash
git clone https://github.com/Dilnoza21/hand-tracking-filter.git
cd hand-tracking-filter

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
# for running tests too:
pip install -r requirements-dev.txt
```

> **Note:** install only `opencv-contrib-python` (it's already in `requirements.txt`). Don't also install `opencv-python`, because the two packages conflict.

## Usage

```bash
python portal_app.py                     # use the webcam
python portal_app.py --source clip.mp4   # replay a recorded video (loops)
python portal_app.py --list              # print the filter cycle and exit
```

### Gestures

| Gesture | Action |
|---|---|
| Two hands: thumbs + index fingers frame a shape | Filter is applied inside that shape |
| One hand: thumb and index finger form a circle | Filter is applied inside the circle |
| Pinch thumb tip to index tip, then **release** | Next filter |

### Keyboard shortcuts

| Key | Action |
|---|---|
| `q` / `Esc` | Quit |
| `f` | Toggle fullscreen |
| `n` / `p` | Next / previous filter |
| `0` | Jump to the first filter |
| `h` | Show / hide hand landmark lights |
| `b` | Capture a clean background (3 s countdown, step out of frame), used by the Invisibility filter |
| `s` | Toggle person segmentation |
| `r` | Start / stop recording a raw clip to `recordings/` |

## Filters

The default cycle (set in `filters/__init__.py` → `ORDER`):

| Filter | Look |
|---|---|
| `SPARKLE` | Glam: smooth glowing skin plus twinkling star sparkles |
| `NOIR` | Old black & white movie: grain, flicker, scratches, dust |
| `GOLDEN_HOUR` | Warm sunset grade with a drifting sun flare |
| `PRISM` | Rainbow sweep and colour-split edges |
| `MOVIE` | Teal & orange, cinema bars, anamorphic streaks |
| `NEON_DREAM` | Pink / purple / blue glow aesthetic |
| `DISPOSABLE` | Disposable camera: light leaks and a date stamp |

Other filters you can add to `ORDER`:
`NONE`, `VIVID`, `BEAUTY`, `CINEMATIC`, `VINTAGE`, `CARTOON`, `PENCIL`, `MAGNIFY`, `KALEIDOSCOPE`, `THERMAL`, `NEON_SKETCH`, `PIXEL_AVATAR`, `MANGA`, `HOLOGRAM`, `CYBERPUNK`, `DUAL_TONE`, `GLITCH`, `RETRO_VHS`, `ANIME`, `WATERCOLOR`, `INVISIBILITY`.

### Adding your own filter

1. Subclass `Filter` in any module inside `filters/` and decorate it with `@register`.
2. Implement `apply(self, roi, ctx)`. It gets a BGR `uint8` image and must return one with the same shape.
3. Add its `name` to `ORDER` in `filters/__init__.py`.

```python
import cv2
from .base import Filter, register

@register
class Blur(Filter):
    name = "BLUR"
    description = "Simple gaussian blur."

    def apply(self, roi, ctx):
        return cv2.GaussianBlur(roi, (0, 0), 8)
```

For slow filters, set `scale = 0.5` (or lower). The filter then runs on a smaller image and the result is scaled back up.

## Configuration

All settings are in [`config.py`](config.py): camera index and resolution, mirroring, fullscreen, hand-tracking confidence, pinch thresholds, portal smoothing and shape, glow and colours, and optional segmentation.

## Project structure

```
├── portal_app.py            # main app
├── config.py                # all settings
├── hand_tracking_module.py  # MediaPipe Hands wrapper (handDetector, FPSCounter)
├── gestures.py              # pinch detection (PinchSwitch)
├── portal.py                # portal shape + applying filters inside it
├── segmentation.py          # optional MediaPipe selfie segmentation
├── filters/                 # filter registry and all filters
│   ├── base.py              # Filter base class, FrameContext, ONNX ModelHook
│   ├── color.py  fx.py  popular.py  stylize.py  temporal.py  invisibility.py
├── examples/
│   └── hand_tracking_min.py # minimal MediaPipe hand tracking example
├── tools/bench_filters.py   # measures how long each filter takes (no camera needed)
├── tests/                   # pytest tests
├── requirements.txt         # packages needed to run the app
└── requirements-dev.txt     # adds pytest for running tests
```

## Tests and benchmarks

```bash
pytest                                        # run the tests
python tools/bench_filters.py                 # time each filter on a generated test frame
python tools/bench_filters.py --image me.jpg  # time each filter on your own image
```

## Optional: real AnimeGANv2

Put an AnimeGANv2 ONNX model at `models/animeganv2.onnx` and run `pip install onnxruntime`. The `ANIME` filter then uses the model. Without it, the filter uses a plain OpenCV cartoon effect.

## Troubleshooting

- **"Could not open source"**: another app is using the camera, or `CAMERA_INDEX` in `config.py` is wrong.
- **Low FPS**: lower `FRAME_W` / `FRAME_H`, set `MODEL_COMPLEXITY = 0`, or turn segmentation off.
- **Blurry window on Windows**: the app already handles display scaling (DPI awareness). If it still looks blurry, try toggling fullscreen with `f`.
