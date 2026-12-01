"""SAM 2.1 (Segment Anything) for the Fungus Area Measure outline tool."""
from __future__ import annotations

import importlib.util
import os
import threading

import cv2
import numpy as np

from fungus import core
from fungus.utils.paths import project_dir


CONFIG = "configs/sam2.1/sam2.1_hiera_s.yaml"                 # SAM 2.1 Small
CHECKPOINT_FILE = "sam2.1_hiera_small.pt"
CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/segment_anything_2/092824/" + CHECKPOINT_FILE
CHECKPOINT_MB = 185
INSTALL_HELP = (
    "1. Close this program and double-click setup_env.bat in the project folder (it makes the project's own environment, funlab\n"
    "   and installs PyTorch and sam2; use  setup_env.bat gpu  for an NVIDIA GPU).\n"
    "2. Start the program with run_fungus.bat, so it uses the funlab environment.\n"
    "3. Return to this window and press \"Download weights\" (or choose the .pt file).")


class SamUnavailable(RuntimeError):
    """SAM cannot be used yet (package or weights missing).  See message."""


# ----------------------------------------------------------------------------------------------- what is installed
def models_dir() -> str:
    return os.path.join(project_dir(), "models")


def find_checkpoint(preferred: str = "") -> str:
    """The weights file: the one chosen in the setup window, else models/ in the project folder, else beside it."""
    for path in (preferred, os.path.join(models_dir(), CHECKPOINT_FILE),
                 os.path.join(project_dir(), CHECKPOINT_FILE),
                 os.path.join(os.path.expanduser("~"), ".fungus_area", CHECKPOINT_FILE)):
        if path and os.path.isfile(path):
            return path
    return ""


def describe(preferred: str = "") -> dict:
    """Cheap facts (no heavy imports): are the packages there and where are the weights?"""
    return {"torch": importlib.util.find_spec("torch") is not None,
            "sam2": importlib.util.find_spec("sam2") is not None,
            "checkpoint": find_checkpoint(preferred)}


def ready(preferred: str = "") -> tuple:
    """(True, "") or (False, what is missing)."""
    info = describe(preferred)
    if not info["torch"] or not info["sam2"]:
        missing = " and ".join(n for n, ok in (("PyTorch", info["torch"]), ("the sam2 package", info["sam2"])) if not ok)
        return False, f"SAM needs {missing}."
    if not info["checkpoint"]:
        return False, f"The SAM weights ({CHECKPOINT_FILE}, about {CHECKPOINT_MB} MB) are not downloaded yet."
    return True, ""


def download_checkpoint(dest_dir: str | None = None, url: str = CHECKPOINT_URL) -> str:
    """Downloads the SAM 2.1 Small weights (blocking; call it from a worker thread).  Returns the file path."""
    import urllib.request
    dest_dir = dest_dir or models_dir()
    os.makedirs(dest_dir, exist_ok=True)
    dest = os.path.join(dest_dir, CHECKPOINT_FILE)
    part = dest + ".part"
    request = urllib.request.Request(url, headers={"User-Agent": "fungus-area-measure"})
    try:
        with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
            while True:
                chunk = response.read(1 << 20)
                if not chunk:
                    break
                out.write(chunk)
        if os.path.getsize(part) < 50 * 1024 * 1024:
            raise OSError("The download is too small to be the SAM weights.")
        os.replace(part, dest)
    except BaseException:
        if os.path.exists(part):
            os.remove(part)
        raise
    return dest


# ----------------------------------------------------------------------------------------------- the engine
class SamEngine:
    """SAM 2.1 Small behind two calls: ``set_image`` (slow: once per picture) and ``predict`` (fast)."""

    def __init__(self, checkpoint: str | None, device: str | None = None):
        try:
            import warnings
            with warnings.catch_warnings():                    # PyTorch's own "torch.jit.script is deprecated" notice
                warnings.simplefilter("ignore", FutureWarning)
                import torch
                from sam2.build_sam import build_sam2
                from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise SamUnavailable("SAM needs PyTorch and the sam2 package.\n" + INSTALL_HELP) from exc
        self._torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.checkpoint = checkpoint
        self.predictor = SAM2ImagePredictor(build_sam2(CONFIG, checkpoint, device=self.device))
        self._key = None

    def _context(self):
        import contextlib
        stack = contextlib.ExitStack()
        stack.enter_context(self._torch.inference_mode())
        if self.device == "cuda":
            stack.enter_context(self._torch.autocast("cuda", dtype=self._torch.bfloat16))
        return stack

    def set_image(self, key, rgb: np.ndarray) -> None:
        """Computes the picture's embedding unless it is already the current one."""
        if key is not None and key == self._key:
            return
        with self._context():
            self.predictor.set_image(rgb)
        self._key = key

    def predict(self, box, points, labels):
        """(mask as bool, score) for a box [x1, y1, x2, y2] and optional points [(x, y)] with labels (1 / 0)."""
        kwargs = {"box": np.asarray(box, np.float32), "multimask_output": False}
        if len(points):
            kwargs["point_coords"] = np.asarray(points, np.float32).reshape(-1, 2)
            kwargs["point_labels"] = np.asarray(labels, np.int32)
        with self._context():
            masks, scores, _ = self.predictor.predict(**kwargs)
        return masks[0] > 0.5, float(scores[0])


_engine = None
_engine_path = None
_lock = threading.Lock()


def get_engine(checkpoint: str):
    """The shared engine (built on first use; rebuilt when another weights file is chosen)."""
    global _engine, _engine_path
    with _lock:
        if _engine is None or _engine_path != checkpoint:
            if not checkpoint or not os.path.isfile(checkpoint):
                raise SamUnavailable(f"The SAM weights ({CHECKPOINT_FILE}) were not found.")
            _engine, _engine_path = SamEngine(checkpoint), checkpoint
        return _engine


def reset_engine() -> None:
    global _engine, _engine_path
    with _lock:
        _engine, _engine_path = None, None


# ----------------------------------------------------------------------------------------------- one outline
def segment_with_sam(engine, key, bgr: np.ndarray, selection, points: list):
    """The colony inside ``selection`` according to SAM.  ``points`` = [(x, y, label), ...] in picture pixels.
    Returns (mask 0/255, clipped, score)."""
    region = core.region_mask(selection, bgr.shape)
    box = core.region_box(region)
    if box is None:
        return np.zeros(bgr.shape[:2], np.uint8), False, 0.0
    engine.set_image(key, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    raw, score = engine.predict(box, [(x, y) for x, y, _l in points], [int(l) for _x, _y, l in points])
    mask = cv2.bitwise_and((raw.astype(np.uint8)) * 255, region)            # never outside what you selected
    clean = core.clean_mask(mask)
    return clean, core.touches_border(clean, region), score
