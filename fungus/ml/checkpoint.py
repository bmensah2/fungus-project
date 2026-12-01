"""The model file (.pt): weights and settings in one file."""
from __future__ import annotations

import os

from fungus.utils.files import read_json


def load_run(run_dir: str) -> dict:
    """Everything saved about a run: config, split, metrics (each {} when it is not there yet)."""
    return {"path": run_dir, "name": os.path.basename(run_dir.rstrip("\\/")),
            "config": read_json(os.path.join(run_dir, "config.json")) or {},
            "split": read_json(os.path.join(run_dir, "split.json")) or {},
            "metrics": read_json(os.path.join(run_dir, "metrics.json")) or {}}


# ----------------------------------------------------------------------------------------------- prediction
CHECKPOINT_FORMAT = "fungus-unet-1"


def save_model(path: str, state: dict, config: dict) -> None:
    """One self-contained file: the weights and the settings the model needs (network, picture size, threshold,
    clean-up), so a model can be used from a folder that holds nothing but this .pt file."""
    import torch
    torch.save({"format": CHECKPOINT_FORMAT, "state_dict": state, "config": config}, path)


def read_model_file(path: str):
    """(weights, settings).  Reads the self-contained file; an older file (weights only) gives empty settings."""
    import torch
    data = torch.load(path, map_location="cpu")
    if isinstance(data, dict) and data.get("format") == CHECKPOINT_FORMAT:
        return data["state_dict"], data.get("config") or {}
    return data, {}


def find_model_file(source: str) -> str:
    """The .pt file of a run folder (model.pt), of any folder that holds one .pt file, or the file itself."""
    if os.path.isfile(source):
        return source
    if os.path.isfile(os.path.join(source, "model.pt")):
        return os.path.join(source, "model.pt")
    found = sorted(f for f in os.listdir(source) if f.lower().endswith(".pt")) if os.path.isdir(source) else []
    if not found:
        raise FileNotFoundError(f"{os.path.basename(source.rstrip(chr(92) + '/'))} has no model file (.pt) "
                                "(a run that did not finish training has none).")
    return os.path.join(source, found[0])
