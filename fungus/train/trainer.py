"""Training and scoring a model."""
from __future__ import annotations

import json
import math
import os
import random
import shutil
import threading
import time

import cv2
import numpy as np

from fungus.ml.checkpoint import load_run, read_model_file, save_model
from fungus.ml.config import FINE_TUNE_MODES, TrainConfig
from fungus.ml.model import build_model, device_name, infer_prob, postprocess
from fungus.ml.predict import Predictor
from fungus.train.data import (
    SPLITS,
    assign_groups,
    BatchLoader,
    check_split,
    load_samples,
    make_split,
    mask_metrics,
    read_pair)
from fungus.train.runs import HISTORY_FIELDS, PREDICTION_FIELDS, new_run_dir
from fungus.utils.files import read_json, write_csv
from fungus.utils.progress import progress_bar


# ----------------------------------------------------------------------------------------------- training
def _dice_loss(logits, target):
    import torch
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    den = p.sum((1, 2, 3)) + target.sum((1, 2, 3))
    return (1.0 - (2.0 * inter + 1.0) / (den + 1.0)).mean()


def _set_frozen(model, frozen: bool) -> None:
    for p in model.encoder.parameters():
        p.requires_grad = not frozen


def _train_mode(model, frozen_encoder: bool) -> None:
    model.train()
    if frozen_encoder:                                  # a frozen encoder keeps its batch-norm statistics too
        for m in model.encoder.modules():
            if m.__class__.__name__.startswith("BatchNorm"):
                m.eval()


def train(cfg: TrainConfig, dataset_dir: str, run_dir: str, split: dict | None = None, log=print, progress=None,
          on_epoch=None, stop: threading.Event | None = None, device: str | None = None, console: bool = False) -> dict:
    """Trains one run into ``run_dir`` (an empty, existing folder).  Returns the run's metrics dictionary."""
    import torch
    import torch.nn.functional as F

    started = time.time()
    stop = stop or threading.Event()
    samples, notes = load_samples(dataset_dir, cfg.only_checked)
    for note in notes:
        log(note)
    if not samples:
        raise ValueError("There are no pictures to train on (the manifest is empty or everything is unchecked).")
    assign_groups(samples, cfg.group_size)
    split = split or make_split(samples, cfg.val_frac, cfg.test_frac, cfg.seed)
    problems = check_split(samples, split)
    if problems:
        raise ValueError("The split is not usable: " + " ".join(problems))
    by_stem = {s.stem: s for s in samples}
    device = device_name(device)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    parent = None
    if cfg.init_from:
        parent = load_run(cfg.init_from)
        if not os.path.isfile(os.path.join(cfg.init_from, "model.pt")):
            raise FileNotFoundError("The run to fine-tune has no model.pt.")
        cfg.arch = parent["config"].get("arch", cfg.arch)
        cfg.long_side = parent["config"].get("long_side", cfg.long_side)
    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as fh:
        json.dump({**cfg.to_json(), "dataset": dataset_dir, "device": device, "images": len(samples),
                   "created": time.strftime("%Y-%m-%d %H:%M:%S")}, fh, indent=2)
    with open(os.path.join(run_dir, "split.json"), "w", encoding="utf-8") as fh:
        json.dump({**split, "groups": {s.stem: s.group for s in samples}}, fh, indent=2)

    log(f"{len(samples)} pictures: train {len(split['train'])}, val {len(split['val'])}, test {len(split['test'])}."
        f"  Device: {device}.")
    cache = {}
    bar = progress_bar(len(samples), "Reading pictures", console, "picture", leave=False)
    for s in samples:
        cache[s.stem] = read_pair(s, cfg.long_side)
        bar.update()
    bar.close()
    log(f"Pictures read and shrunk to a long side of {cfg.long_side} px.")

    model = build_model(cfg.arch, cfg.pretrained and not cfg.init_from, log)
    frozen = False
    if parent is not None:
        model.load_state_dict(read_model_file(os.path.join(cfg.init_from, "model.pt"))[0])
        frozen = cfg.fine_tune == "decoder"
        log(f"Fine-tuning '{parent['name']}': {FINE_TUNE_MODES.get(cfg.fine_tune, 'entire network')}. "
            "The original run is not changed.")
    model.to(device)
    _set_frozen(model, frozen)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))
    train_stems = split["train"]
    monitor = split["val"] or split["train"]
    if not split["val"]:
        log("There is no validation set (too few groups), so the best epoch is chosen on the training pictures.")

    def validate() -> tuple:
        dices, ious = [], []
        for stem in monitor:
            img, mk = cache[stem]
            pred = (infer_prob(model, img, device) >= cfg.threshold).astype(np.uint8) * 255
            m = mask_metrics(pred, mk)
            dices.append(m["dice"])
            ious.append(m["iou"])
        return float(np.mean(dices)), float(np.mean(ious))

    history, best, best_epoch, best_state, waited = [], -1.0, 0, None, 0
    steps = max(1, int(math.ceil(len(train_stems) * cfg.patches_per_image / cfg.batch)))
    loader = BatchLoader(cache, train_stems, cfg, rng, cfg.workers)
    log(f"Batches of {cfg.batch} crops are prepared by {loader.workers} thread(s) while the {device} trains.")
    stopped = False
    epoch_bar = progress_bar(cfg.epochs, "Training", console, "epoch")
    for epoch in range(1, cfg.epochs + 1):
        if stop.is_set():
            stopped = True
            break
        t0 = time.time()
        _train_mode(model, frozen)
        total = 0.0
        step_bar = progress_bar(steps, f"Epoch {epoch}/{cfg.epochs}", console, "step", leave=False, position=1)
        batches = loader.epoch(steps)
        for xb, yb in batches:
            if stop.is_set():
                break
            x = xb.to(device)
            y = torch.from_numpy(yb).to(device)
            logits = model(x)
            loss = F.binary_cross_entropy_with_logits(logits, y) + _dice_loss(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.item())
            step_bar.update()
            step_bar.set_postfix(loss=f"{float(loss.item()):.3f}")
        batches.close()                                  # drops the batches that were prepared but not used
        step_bar.close()
        sched.step()
        val_dice, val_iou = validate()
        row = {"epoch": epoch, "train_loss": round(total / steps, 5), "val_dice": round(val_dice, 5),
               "val_iou": round(val_iou, 5), "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - t0, 2)}
        history.append(row)
        write_csv(os.path.join(run_dir, "history.csv"), history, HISTORY_FIELDS)
        improved = val_dice > best
        if improved:
            best, best_epoch, waited = val_dice, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            save_model(os.path.join(run_dir, "model.pt"), best_state, cfg.to_json())
        else:
            waited += 1
        log(f"Epoch {epoch}/{cfg.epochs}  loss {row['train_loss']:.4f}  val Dice {val_dice:.4f}  "
            f"val IoU {val_iou:.4f}{'  (best)' if improved else ''}")
        epoch_bar.update()
        epoch_bar.set_postfix(loss=f"{row['train_loss']:.3f}", val_dice=f"{val_dice:.3f}", best=f"{best:.3f}")
        if on_epoch:
            on_epoch(row)
        if progress:
            progress(epoch, cfg.epochs)
        if waited >= cfg.patience:
            log(f"No improvement for {cfg.patience} epochs - stopping early.")
            break
    epoch_bar.close()
    if best_state is None:
        raise RuntimeError("Training was stopped before one epoch finished, so there is no model to keep.")
    stopped = stopped or stop.is_set()
    model.load_state_dict(best_state)
    model.to(device)
    log(f"Best epoch: {best_epoch} (val Dice {best:.4f}).  Evaluating on every set ...")
    metrics = evaluate_run(model, cfg, split, by_stem, run_dir, device, console)
    if parent is not None:                              # the original model on the very same pictures
        original = build_model(cfg.arch, False)
        original.load_state_dict(read_model_file(os.path.join(cfg.init_from, "model.pt"))[0])
        original.to(device)
        pcfg = TrainConfig.from_json(parent["config"])
        metrics["parent"] = {"name": parent["name"],
                             "splits": summarize(evaluate_rows(original, pcfg, split, by_stem, device))}
    metrics.update({"best_epoch": best_epoch, "best_val_dice": best, "epochs_run": len(history), "stopped": stopped,
                    "seconds": round(time.time() - started, 1), "device": device})
    with open(os.path.join(run_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)
    for name in SPLITS:
        s = metrics["splits"].get(name)
        if s:
            log(f"{name}: IoU {s['iou']:.3f}  Dice {s['dice']:.3f}  area error {s['area_error_abs_pct']:.1f} %")
    log("Done.  The run is saved in " + run_dir)
    return metrics


def evaluate_rows(model, cfg: TrainConfig, split: dict, by_stem: dict, device: str, out_dir: str | None = None,
                  console: bool = False) -> list:
    """Every picture in its saved size: Dice, IoU and the area error (the masks go to ``out_dir`` when given)."""
    rows = []
    bar = progress_bar(sum(len(split.get(n, [])) for n in SPLITS), "Evaluating", console, "picture", leave=False)
    for name in SPLITS:
        for stem in split.get(name, []):
            bar.update()
            s = by_stem[stem]
            bgr = cv2.imread(s.image, cv2.IMREAD_COLOR)
            true = cv2.imread(s.mask, cv2.IMREAD_GRAYSCALE)
            prob = infer_prob(model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), device, cfg.long_side)
            pred = postprocess((prob >= cfg.threshold).astype(np.uint8) * 255, cfg.postprocess)
            if out_dir:
                cv2.imwrite(os.path.join(out_dir, stem + ".png"), pred)
            m = mask_metrics(pred, true)
            rows.append({"stem": stem, "split": name, "true_area_px": m["true_area"], "pred_area_px": m["pred_area"],
                         "area_error_pct": round(m["area_error_pct"], 3), "iou": round(m["iou"], 5),
                         "dice": round(m["dice"], 5)})
    bar.close()
    return rows


def evaluate_run(model, cfg: TrainConfig, split: dict, by_stem: dict, run_dir: str, device: str,
                 console: bool = False) -> dict:
    """Evaluates the run on every set; masks go to run_dir/predictions, numbers to predictions.csv."""
    out_dir = os.path.join(run_dir, "predictions")
    os.makedirs(out_dir, exist_ok=True)
    rows = evaluate_rows(model, cfg, split, by_stem, device, out_dir, console)
    write_csv(os.path.join(run_dir, "predictions.csv"), rows, PREDICTION_FIELDS)
    return {"splits": summarize(rows)}


def summarize(rows: list, names=SPLITS) -> dict:
    out = {}
    for name in names:
        part = [r for r in rows if r["split"] == name]
        if part:
            err = [float(r["area_error_pct"]) for r in part]
            out[name] = {"n": len(part), "iou": float(np.mean([float(r["iou"]) for r in part])),
                         "dice": float(np.mean([float(r["dice"]) for r in part])),
                         "area_error_abs_pct": float(np.mean(np.abs(err))), "area_error_pct": float(np.mean(err))}
    return out


# ----------------------------------------------------------------------------------------------- held-out scoring
HELD_OUT = "held-out"
EXTERNAL_DIR = "external"


def _same_folder(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def external_scores(run_dir: str) -> list:
    """The held-out scores saved inside a run (newest first): name, path, dataset, summary ..."""
    out, root = [], os.path.join(run_dir, EXTERNAL_DIR)
    if os.path.isdir(root):
        for name in os.listdir(root):
            info = read_json(os.path.join(root, name, "score.json"))
            if info and os.path.isfile(os.path.join(root, name, "predictions.csv")):
                info.update({"name": name, "path": os.path.join(root, name)})
                out.append(info)
    out.sort(key=lambda i: i.get("created", ""), reverse=True)
    return out


def score_dataset(run_dir: str, dataset_dir: str, only_checked: bool = True, log=print, progress=None,
                  stop: threading.Event | None = None, console: bool = False, predictor: "Predictor | None" = None):
    """Scores a finished run on pictures it never trained on (a dataset folder from the measuring program).

    Nothing is trained or changed.  Pictures whose name was used for training or validation by this run are left out,
    so the score stays honest.  Results go to <run>/external/<name>/ (predictions.csv, predictions/, score.json); an
    earlier score is never overwritten.  Returns the score info, or None when stopped.
    """
    predictor = predictor or Predictor(run_dir)
    cfg, split = predictor.cfg, predictor.run["split"]
    trained_on = predictor.run["config"].get("dataset")
    if trained_on and _same_folder(str(trained_on), dataset_dir):
        raise ValueError("This is the dataset the model was trained on.  Choose a dataset folder of other pictures "
                         "(the Prediction tab already shows this run's own train, val and test scores).")
    samples, notes = load_samples(dataset_dir, only_checked)
    seen = set(split.get("train", [])) | set(split.get("val", []))
    skipped = [s.stem for s in samples if s.stem in seen]
    samples = [s for s in samples if s.stem not in seen]
    for note in notes:
        log(note)
    if skipped:
        log(f"{len(skipped)} picture(s) have the same name as pictures this model trained on or was validated on and "
            f"are left out: {', '.join(skipped[:8])}{' ...' if len(skipped) > 8 else ''}")
    if not samples:
        raise ValueError("There are no pictures left to score (the dataset is empty, or every picture was used by "
                         "this run).")
    base = os.path.basename(dataset_dir.rstrip("\\/"))
    if base.lower() == "dataset":                      # the folder is usually called "dataset": use the one above it
        base = os.path.basename(os.path.dirname(os.path.abspath(dataset_dir))) or base
    out_dir = new_run_dir(os.path.join(run_dir, EXTERNAL_DIR), base)
    os.makedirs(os.path.join(out_dir, "predictions"), exist_ok=True)
    rows, bar = [], progress_bar(len(samples), "Scoring", console, "picture")
    for i, s in enumerate(samples, 1):
        if stop is not None and stop.is_set():
            bar.close()
            shutil.rmtree(out_dir, ignore_errors=True)
            return None
        bar.update()
        bgr, true = cv2.imread(s.image, cv2.IMREAD_COLOR), cv2.imread(s.mask, cv2.IMREAD_GRAYSCALE)
        if bgr is None or true is None:
            log(f"{s.stem}: could not be read - left out.")
            continue
        pred = predictor.mask(bgr)
        if pred.shape != true.shape:
            pred = cv2.resize(pred, (true.shape[1], true.shape[0]), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(os.path.join(out_dir, "predictions", s.stem + ".png"), pred)
        m = mask_metrics(pred, true)
        rows.append({"stem": s.stem, "split": HELD_OUT, "true_area_px": m["true_area"], "pred_area_px": m["pred_area"],
                     "area_error_pct": round(m["area_error_pct"], 3), "iou": round(m["iou"], 5),
                     "dice": round(m["dice"], 5)})
        if progress:
            progress(i, len(samples))
    bar.close()
    if not rows:
        shutil.rmtree(out_dir, ignore_errors=True)
        raise ValueError("None of the pictures could be read.")
    write_csv(os.path.join(out_dir, "predictions.csv"), rows, PREDICTION_FIELDS)
    info = {"dataset": os.path.abspath(dataset_dir), "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "run": predictor.run["name"], "threshold": cfg.threshold, "postprocess": cfg.postprocess,
            "left_out_seen_in_training": skipped, "summary": summarize(rows, (HELD_OUT,))[HELD_OUT]}
    with open(os.path.join(out_dir, "score.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=2)
    s = info["summary"]
    log(f"Held-out score on {s['n']} pictures: IoU {s['iou']:.3f}  Dice {s['dice']:.3f}  "
        f"area error {s['area_error_abs_pct']:.1f} % (mean {s['area_error_pct']:+.1f} %).  Saved in {out_dir}")
    info.update({"name": os.path.basename(out_dir), "path": out_dir})
    return info
