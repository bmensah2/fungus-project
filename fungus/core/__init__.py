"""The logic behind the programs - no windows, no PyTorch.

Fixes compared with the old fungus_area_measure.py:
  * CLAHE runs on the WHOLE image, so the result no longer depends on how big the selection is.
  * Fixed exposure by default (no per-photo auto-brightness), so one threshold means the same on every photo.
  * The dish scale is stored as the dish diameter in pixels; the dish diameter in mm is a setting, so changing
    it (e.g. 90 -> 86 mm inner diameter) rescales every result without calibrating again.
  * A warning when the selection clips the colony.
  * One CSV row per image (measuring an image again replaces its row) and the selection is recorded.

``from fungus import core`` gives everything of the modules below under one name (core.load_image, core.DishScales ...).
"""
from fungus.core.images import *  # noqa: F401,F403
from fungus.core.segmentation import *  # noqa: F401,F403
from fungus.core.report import *  # noqa: F401,F403
from fungus.core.calibration import *  # noqa: F401,F403
from fungus.core.metrics import *  # noqa: F401,F403
from fungus.core.storage import *  # noqa: F401,F403
from fungus.core.dishes import *  # noqa: F401,F403
