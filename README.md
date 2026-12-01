# Fungus programs

Three programs that measure fungus colony area on dish images. They share one package, `fungus/`, and never import from each other, so each can be built as its own executable.

| Program | Start | What it does |
|---|---|---|
| Fungus App | `run_fungusapp.bat` (`python -m apps.fungus_app`) | Measures new images with a trained model. Finds the `trained_model` folder next to the program. |
| Fungus Area Measure | `run_fungus.bat` (`python -m apps.area_measure`) | Outline the colony by hand or with SAM, measure it, collect masks for training. |
| Fungus Training Studio | `run_training.bat` (`python -m apps.training_studio`) | Train and score a U-Net on the collected masks. |
| Original script | `python fungus_area_measure.py [image]` | The first single-file version (OpenCV windows). Asks for the image when none is given; uses the shared dish scale from `fungus/core`. |

## Layout

```
fungus/            shared code (no program imports from another program)
  utils/           paths, settings, files, console progress
  core/            images, segmentation, calibration (Base/Lid), metrics, storage - no windows, no PyTorch
  ml/              running a trained model (config, network, model file, Predictor) - no training code
  train/           data, runs, trainer, plots   (uses ml/)
  sam/             SAM 2.1 engine and its jobs   (Fungus Area Measure only)
  ui/              dark theme, ImageView
  workers/         Worker (background thread) and the shared jobs
apps/
  fungus_app/  area_measure/  training_studio/     main.py (the windows), help_text.py, __main__.py
tests/             pytest tests; test_architecture.py keeps the rules above
export_model.py    copies a trained run into a Model folder (older runs only)
```

Import rules (checked by `tests/test_architecture.py`): `apps/<program>` imports only from `fungus/`; inside `fungus/`, utils < core < ml < train, and sam, ui and workers use only core and utils. The Fungus App does not load the training code or SAM.

Run the tests with `python -m pytest tests -q`.
