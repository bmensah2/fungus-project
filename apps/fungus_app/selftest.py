"""A quick check that a built (or plain) Fungus App really works: every library loads, a model can be built, saved,
loaded and run, and the main window opens.  Used by the build (packaging/) on every operating system.

    FungusApp --selftest result.txt        writes "OK ..." (or the error) into result.txt and exits with 0 / 1"""
from __future__ import annotations

import os
import sys
import tempfile
import traceback


def run(out_path: str | None = None) -> int:
    lines = []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            os.environ["FUNGUS_SETTINGS_DIR"] = tmp                 # the user's own settings are not touched
            lines += _check(tmp)
        text, code = "OK " + "; ".join(lines), 0
    except BaseException:                                           # the whole point: report anything
        text, code = "FAILED\n" + traceback.format_exc(), 1
    if out_path:
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    return code


def _check(tmp: str) -> list:
    import cv2
    import numpy as np
    import torch
    from PyQt5.QtWidgets import QApplication

    from fungus import core
    from fungus.ml.checkpoint import save_model
    from fungus.ml.config import TrainConfig
    from fungus.ml.model import build_model
    from fungus.ml.predict import Predictor

    notes = [f"torch {torch.__version__}", f"cv2 {cv2.__version__}"]
    cfg = TrainConfig(arch="unet_small", pretrained=False, long_side=128)
    model = build_model(cfg.arch, False)
    path = os.path.join(tmp, "model.pt")
    save_model(path, model.state_dict(), cfg.to_json())
    predictor = Predictor(path, "cpu")
    rng = np.random.default_rng(0)
    image = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
    mask = predictor.mask(image)
    assert mask.shape == image.shape[:2], "the model returned a mask of the wrong size"
    resnet = build_model("unet_resnet18", False)                    # the ResNet-18 U-Net (the one the models use)
    assert resnet is not None
    notes.append("model ok")

    dishes = core.find_dishes(image, 100.0)
    assert isinstance(dishes, list)
    layer = core.overlay_layer(mask, core.Params())
    assert layer is not None
    notes.append("core ok")

    app = QApplication.instance() or QApplication(sys.argv[:1])
    from apps.fungus_app import main as fungus_app
    window = fungus_app.MainWindow()
    window.show()
    for _ in range(5):
        app.processEvents()
    assert not window.grab().isNull()
    window.close()
    for _ in range(3):
        app.processEvents()
    notes.append("window ok")
    return notes
