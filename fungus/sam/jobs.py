"""The SAM jobs of Fungus Area Measure."""
from __future__ import annotations

import numpy as np

from fungus import sam
from fungus import core


def sam_job(kind, stamp, checkpoint, key, bgr, selection, points, params) -> dict:
    """SAM's outline of the colony inside the selection (box prompt) and the clicks (point prompts)."""
    engine = sam.get_engine(checkpoint)
    mask, clipped, score = sam.segment_with_sam(engine, key, bgr, selection, points)
    return {"kind": kind, "stamp": stamp, "mask": mask, "clipped": clipped, "score": score,
            "area": int(np.count_nonzero(mask)), "layer": core.overlay_layer(mask, params),
            "device": getattr(engine, "device", "")}


def sam_prepare_job(checkpoint, key, bgr) -> dict:
    """Loads the model (first time) and embeds the picture, so the first outline appears quickly."""
    import cv2
    engine = sam.get_engine(checkpoint)
    engine.set_image(key, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return {"kind": "sam_ready", "key": key, "device": getattr(engine, "device", "")}


def sam_download_job() -> dict:
    return {"kind": "sam_downloaded", "path": sam.download_checkpoint()}
