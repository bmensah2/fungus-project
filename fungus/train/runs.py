"""Run folders of the Fungus Training Studio: naming, reading, listing, exporting a run as a model."""
from __future__ import annotations

import os
import re
import shutil
import time

from fungus.ml.checkpoint import find_model_file, load_run, read_model_file, save_model
from fungus.ml.config import TrainConfig


# ----------------------------------------------------------------------------------------------- run folders
def safe_run_name(name: str) -> str:
    name = re.sub(r"[^\w\-. ]+", "_", (name or "").strip()).strip(" ._")
    return name or time.strftime("run_%Y%m%d_%H%M%S")


def new_run_dir(runs_dir: str, name: str) -> str:
    """A folder that does not exist yet (a name that is taken gets _2, _3 ...) - a run is never overwritten."""
    base = safe_run_name(name)
    path, n = os.path.join(runs_dir, base), 2
    while os.path.exists(path):
        path = os.path.join(runs_dir, f"{base}_{n}")
        n += 1
    os.makedirs(path)
    return path


def list_runs(runs_dir: str) -> list:
    """The finished or running folders in ``runs_dir`` that look like runs, newest first."""
    out = []
    if runs_dir and os.path.isdir(runs_dir):
        for name in os.listdir(runs_dir):
            path = os.path.join(runs_dir, name)
            if os.path.isfile(os.path.join(path, "config.json")):
                run = load_run(path)
                run["created"] = os.path.getmtime(os.path.join(path, "config.json"))
                run["has_model"] = os.path.isfile(os.path.join(path, "model.pt"))
                out.append(run)
    out.sort(key=lambda r: r["created"], reverse=True)
    return out


HISTORY_FIELDS = ["epoch", "train_loss", "val_dice", "val_iou", "lr", "seconds"]
PREDICTION_FIELDS = ["stem", "split", "true_area_px", "pred_area_px", "area_error_pct", "iou", "dice"]


def export_model(run_dir: str, models_dir: str, name: str = "") -> str:
    """Copies a trained run into the Fungus App's Models folder: <models_dir>/<name>/model.pt with the settings inside.
    Returns the new model folder (a name that is taken gets _2, _3 ...)."""
    state, embedded = read_model_file(find_model_file(run_dir))
    config = embedded or load_run(run_dir)["config"]
    if not config:
        raise ValueError("This run has no settings (config.json), so its model cannot be exported.")
    os.makedirs(models_dir, exist_ok=True)
    dest = new_run_dir(models_dir, name or os.path.basename(run_dir.rstrip("\\/")))
    save_model(os.path.join(dest, "model.pt"), state, TrainConfig.from_json(config).to_json())
    return dest


def copy_run_config(src_run: str) -> TrainConfig:
    """The settings of an older run (to re-train with the same or changed settings in a new run)."""
    cfg = TrainConfig.from_json(load_run(src_run)["config"])
    cfg.init_from, cfg.fine_tune = "", ""
    return cfg


def remove_incomplete(run_dir: str) -> None:
    """Deletes a run folder that never got a model (a failed start), so it does not clutter the Runs list."""
    if os.path.isdir(run_dir) and not os.path.isfile(os.path.join(run_dir, "model.pt")):
        shutil.rmtree(run_dir, ignore_errors=True)
