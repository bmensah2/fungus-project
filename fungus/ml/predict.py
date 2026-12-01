"""Measuring with a trained model (no training code in here)."""
from __future__ import annotations

import os
import threading

import cv2
import numpy as np

from fungus import core
from fungus.ml.checkpoint import find_model_file, load_run, read_model_file
from fungus.ml.config import TrainConfig
from fungus.ml.model import build_model, device_name, infer_prob, postprocess
from fungus.utils.files import write_csv
from fungus.utils.progress import progress_bar


class Predictor:
    """A trained model, ready to outline colonies on new pictures (BGR arrays as the measuring program loads them).
    ``source`` is a run folder, any folder with one .pt file in it, or the .pt file."""

    def __init__(self, source: str, device: str | None = None):
        model_path = find_model_file(source)
        self.run = load_run(os.path.dirname(os.path.abspath(model_path)))
        state, embedded = read_model_file(model_path)
        config = {**embedded, **self.run["config"]} if self.run["config"] else embedded
        if not config:
            raise ValueError(f"{self.run['name']}: the model file has no settings in it and there is no config.json "
                             "beside it. Export the run again (export_model.py) or train a new one.")
        self.run["config"] = config
        self.cfg = TrainConfig.from_json(config)
        self.device = device_name(device)
        self.model = build_model(self.cfg.arch, False)
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()

    def probability(self, bgr: np.ndarray) -> np.ndarray:
        return infer_prob(self.model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), self.device, self.cfg.long_side)

    def mask(self, bgr: np.ndarray, threshold: float | None = None, mode: str | None = None) -> np.ndarray:
        thr = self.cfg.threshold if threshold is None else threshold
        return postprocess((self.probability(bgr) >= thr).astype(np.uint8) * 255, mode or self.cfg.postprocess)


    def masks(self, bgr: np.ndarray, regions: list, threshold: float | None = None, mode: str | None = None) -> list:
        """One mask per region (0/255 images the picture's size, e.g. one region per dish).  The model runs once on the
        whole picture; each region is cut out and cleaned on its own, so every dish keeps its own colony."""
        thr = self.cfg.threshold if threshold is None else threshold
        binary = (self.probability(bgr) >= thr).astype(np.uint8) * 255
        return [postprocess(cv2.bitwise_and(binary, region), mode or self.cfg.postprocess) for region in regions]


PREDICT_FIELDS = ["image_file", "area_pixels", "area_mm2", "area_cm2", "pct_coverage", "equiv_diam_mm", "run",
                  "threshold", "mask_file", "overlay_file"]


def predict_folder(predictor: Predictor, files: list, out_dir: str, cal=None, dish_mm: float | None = None,
                   threshold: float | None = None, mode: str | None = None, log=print, progress=None,
                   stop: threading.Event | None = None, console: bool = False) -> list:
    """Outlines the colony on every file; writes masks/, overlays/ and predictions.csv into ``out_dir``."""
    os.makedirs(os.path.join(out_dir, "masks"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "overlays"), exist_ok=True)
    rows = []
    bar = progress_bar(len(files), "Predicting", console, "picture")
    for i, path in enumerate(files, 1):
        if stop is not None and stop.is_set():
            break
        bar.update()
        image = core.load_image(path)
        mask = predictor.mask(image, threshold, mode)
        stem = core.safe_stem(os.path.basename(path))
        mask_file, overlay_file = f"masks/{stem}_pred_mask.png", f"overlays/{stem}_pred.png"
        cv2.imwrite(os.path.join(out_dir, mask_file), mask)
        cv2.imwrite(os.path.join(out_dir, overlay_file), outline_overlay(image, mask))
        use = cal if cal is not None and cal.applies_to(image.shape) else None
        m = core.compute_metrics(int(np.count_nonzero(mask)), use, dish_mm)
        rows.append({"image_file": os.path.basename(path), "area_pixels": m["area_pixels"],
                     "area_mm2": round(m["area_mm2"], 3) if m["has_scale"] else "",
                     "area_cm2": round(m["area_cm2"], 4) if m["has_scale"] else "",
                     "pct_coverage": round(m["pct_coverage"], 2) if m["has_scale"] else "",
                     "equiv_diam_mm": round(m["equiv_diam_mm"], 2) if m["has_scale"] else "",
                     "run": predictor.run["name"], "threshold": predictor.cfg.threshold if threshold is None else threshold,
                     "mask_file": mask_file, "overlay_file": overlay_file})
        log(f"{os.path.basename(path)}: {m['area_pixels']:,} px" + (f", {m['area_mm2']:.1f} mm2" if m["has_scale"] else ""))
        if progress:
            progress(i, len(files))
    bar.close()
    write_csv(os.path.join(out_dir, "predictions.csv"), rows, PREDICT_FIELDS)
    return rows


def outline_overlay(bgr: np.ndarray, pred: np.ndarray, true: np.ndarray | None = None) -> np.ndarray:
    """The picture with the predicted outline in red (and the labelled one in green, when given)."""
    out = bgr.copy()
    if true is not None:
        contours, _ = cv2.findContours((true > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(out, contours, -1, (80, 220, 80), 2)
    contours, _ = cv2.findContours((pred > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, contours, -1, (60, 60, 255), 2)
    return out
