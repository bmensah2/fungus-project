"""The slow jobs the windows hand to a Worker (reading images, segmenting, saving, scanning folders)."""
from __future__ import annotations

import json

import numpy as np

from fungus import core


# ----------------------------------------------------------------------------------------------- jobs
def load_job(path: str, fixed_exposure: bool) -> dict:
    image = core.load_image(path, fixed_exposure)
    return {"kind": "load", "image": image, "light": core.lightness(image)}


def segment_job(kind: str, stamp, light, cached_enh, cached_key, want_key, params, selection, shape) -> dict:
    """Segmentation of one selection.  Reuses the enhanced lightness when it is already known."""
    enh = cached_enh if (cached_enh is not None and cached_key == want_key) else core.enhance(light, params)
    mask, clipped = core.segment(enh, core.region_mask(selection, shape), params)
    return {"kind": kind, "stamp": stamp, "key": want_key, "enh": enh, "mask": mask, "clipped": clipped,
            "area": int(np.count_nonzero(mask)), "layer": core.overlay_layer(mask, params)}


def recolor_job(mask: np.ndarray, params) -> dict:
    return {"kind": "layer", "mask": mask, "layer": core.overlay_layer(mask, params)}


def enhance_job(key, light, params) -> dict:
    return {"kind": "display", "key": key, "enh": core.enhance(light, params)}


def save_job(save_dir, rel, image, mask, params, metrics, selection, method="threshold", sam_points=None) -> dict:
    comparison, mask_file = core.save_outputs(save_dir, rel, image, mask, params, metrics, selection, method,
                                              sam_points)
    return {"kind": "save", "comparison": comparison, "mask_file": mask_file}


def calibration_job(path: str, scales, also=()) -> dict:
    """Writes the calibration file (both dish parts); ``also`` are extra copies (the project folder) that may fail quietly."""
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    core.save_scales(path, scales)
    for extra in also:
        try:
            core.save_scales(extra, scales)
        except OSError:
            pass
    return {"kind": "calibration_saved", "path": path}


def scan_job(parent_dir, recursive, dedupe, save_dir) -> dict:
    import os
    names = core.list_images(parent_dir, recursive, dedupe)
    rows = core.read_rows(os.path.join(save_dir, core.CSV_NAME)) if save_dir else []
    return {"kind": "scan", "parent": parent_dir, "names": names, "rows": rows}


def rows_job(save_dir: str, with_calibration: bool) -> dict:
    import os
    rows = core.read_rows(os.path.join(save_dir, core.CSV_NAME)) if save_dir else []
    scales, source = core.find_scales(save_dir) if with_calibration else (None, "")      # project folder first
    return {"kind": "rows", "save_dir": save_dir, "rows": rows, "scales": scales, "cal_source": source,
            "save_has_file": bool(save_dir) and os.path.isfile(os.path.join(save_dir, core.CALIBRATION_NAME)),
            "with_calibration": with_calibration}


def restore_job(save_dir, rel, light, shape, params) -> dict | None:
    """What was saved for an image that was measured before: its row, selection and mask."""
    import os
    row = next((r for r in core.read_rows(os.path.join(save_dir, core.CSV_NAME)) if r.get("image_file") == rel), None)
    if row is None:
        return {"kind": "restore", "rel": rel, "row": None}
    sel = None
    try:
        sel = core.Selection.from_json(row["selection"]) if row.get("selection") else None
    except (ValueError, KeyError, TypeError):
        pass
    if sel is not None and not sel.is_valid():
        sel = None
    used = core.params_from_row(row, params)
    mask = core.read_saved_mask(save_dir, rel)
    if mask is not None and mask.shape != tuple(shape[:2]):
        mask = None
    if mask is None and sel is not None and row.get("method") != "sam":    # no mask file: redo it from the row's own settings
        mask, _ = core.segment(core.enhance(light, used), core.region_mask(sel, shape), used)
    layer = core.overlay_layer(mask, params) if mask is not None else None
    points = []
    try:
        points = [(float(x), float(y), int(l)) for x, y, l in json.loads(row.get("sam_points") or "[]")]
    except (ValueError, TypeError):
        pass
    return {"kind": "restore", "rel": rel, "row": row, "sel": sel, "mask": mask, "used": used, "layer": layer,
            "points": points}
