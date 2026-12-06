"""All tunables in one place. Reorder/trim filters in filters/__init__.py -> ORDER."""

# ---- camera / window
CAMERA_INDEX = 0
FRAME_W, FRAME_H = 1280, 720      # your camera is 16:9 (max 1920x1080 @30fps); 1920x1080 = sharper but slower
CAMERA_FOURCC = "MJPG"            # needed for HD at 30 fps on most USB webcams
MIRROR = True                     # selfie view; also makes MediaPipe handedness labels correct
WINDOW_NAME = "Filter Portal"
FULLSCREEN = True                 # start fullscreen; press f to toggle (window is also resizable)

# ---- hand tracking
MAX_HANDS = 2
MODEL_COMPLEXITY = 1              # 0 = faster, slightly jumpier landmarks
DETECTION_CON = 0.6
TRACK_CON = 0.5

# ---- pinch switch (ratio = dist(4,8) / dist(0,9); scale-invariant)
PINCH_RATIO = 0.25                # enter PINCHED below this
RELEASE_RATIO = 0.40              # leave PINCHED above this (hysteresis gap = no flicker)
CONFIRM_FRAMES = 2                # consecutive frames required for each transition
LOST_FRAMES = 8                   # hand missing this long while pinched -> LOST (needs open hand to re-arm)
REFRACTORY_S = 0.25               # minimum time between two advances (also blocks 2-hand double fire)

# ---- portal
SMOOTH_ALPHA = 0.5                # EMA weight of the newest landmark position (1 = no smoothing)
TWO_HAND_IDS = (4, 8)             # corners per hand; try (4, 3, 8, 7) for a rounder portal
ONE_HAND_SCALE = 1.15             # one-hand circle radius = 0.5 * dist(4,8) * this
MIN_AREA_FRAC = 0.015             # polygons smaller than this fraction of the frame are rejected
HOLD_LAST_S = 0.15                # keep last good polygon this long when the hands drop out
POLYGON_MODE = "hull"             # "hull" (always valid) or "angular" (atan2 sort, allows concave)
ROI_PAD = 8                       # extra pixels of context for blur/edge kernels
FEATHER = 0                       # mask edge softness in px (0 = hard edge, fastest; the black rim hides it)
RIM_COLOR = (255, 255, 255)       # BGR portal outline (white)
RIM_THICKNESS = 2                 # 0 = no outline at all

# ---- glowing hand landmark lights (press h to toggle)
SHOW_LANDMARKS = True
LANDMARK_COLOR = (255, 255, 255)  # BGR white
LANDMARK_RADIUS = 3               # crisp core of each light
GLOW_STRENGTH = 1.8               # halo brightness around dots and portal edge (0 = no glow)
PINCH_DOT_COLOR = (0, 0, 255)     # BGR red
PINCH_DOT_RADIUS = 6

# ---- optional extras
USE_SEGMENTATION = False          # MediaPipe selfie segmentation -> ctx.person_mask (costs FPS)
ANIME_ONNX_PATH = "models/animeganv2.onnx"   # used automatically if file + onnxruntime exist
ANIME_ONNX_MAX_SIDE = 384
