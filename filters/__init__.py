"""Filter registry. THE place to reorder or trim the pinch cycle: edit ORDER.

Ordering rules used here:
  * slot 0 = NONE, a calm 'home' state every full cycle passes through
  * neighbours belong to different visual families so every pinch is obviously a change
  * cheap + striking first, expensive (ANIME, WATERCOLOR) late, INVISIBILITY last
Fewer modes = less overshooting. 6-8 is the sweet spot for live use; comment lines out freely.

Adding a filter: subclass Filter in any module below, decorate with @register, add its name here.
"""
from .base import REGISTRY, Filter, FrameContext, ModelHook, register  # noqa: F401
from . import color, stylize, temporal, invisibility, popular, fx  # noqa: F401  (imports run @register)
from .invisibility import BackgroundPlate  # noqa: F401

ORDER = [
    "SPARKLE",       # glam skin + twinkling star sparkles
    "NOIR",          # old B&W movie: flicker, scratches, dust
    "GOLDEN_HOUR",   # warm sunset + drifting lens flare
    "PRISM",         # rainbow sweep + colour-split edges
    "MOVIE",         # teal & orange, cinema bars, anamorphic streaks
    "NEON_DREAM",    # pink/purple/blue glow aesthetic
    "DISPOSABLE",    # disposable camera: light leaks + date stamp
]

# Other effects, still available -- paste any name into ORDER to bring it back:
# "VIVID", "BEAUTY", "CINEMATIC", "VINTAGE", "CARTOON", "PENCIL", "MAGNIFY", "KALEIDOSCOPE", "NONE", "THERMAL", "NEON_SKETCH", "PIXEL_AVATAR", "MANGA", "HOLOGRAM", "CYBERPUNK",
# "DUAL_TONE", "GLITCH", "RETRO_VHS", "ANIME", "WATERCOLOR", "INVISIBILITY"


def build_filters(order=None):
    order = ORDER if order is None else order
    unknown = [n for n in order if n not in REGISTRY]
    if unknown:
        raise ValueError(f"Unknown filter(s) in ORDER: {unknown}. Available: {sorted(REGISTRY)}")
    if not order:
        raise ValueError("ORDER is empty")
    return [REGISTRY[n]() for n in order]
