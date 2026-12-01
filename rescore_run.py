"""Scores a finished run again with each clean-up mode (largest blob / every blob / none) - nothing is saved or changed.

    python rescore_run.py /path/to/run_folder [--dataset /path/to/dataset] [--stems IMG_0354 IMG_0079 ...]

Shows, for the train / val / test sets, the Dice and the area error of every mode, and (with --stems) the area of the
named images under each mode, so you can see whether a mode such as "all" fixes colonies that fall into several pieces."""
from __future__ import annotations

import argparse
import copy
import os
import sys

import numpy as np

from fungus import train as ft

MODES = ("largest", "all", "none")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="the run folder (it holds model.pt, config.json and split.json)")
    ap.add_argument("--dataset", help="the dataset folder (default: the one the run was trained on)")
    ap.add_argument("--stems", nargs="*", default=[], help="images to list one by one, e.g. IMG_0354")
    ap.add_argument("--only", nargs="*", default=list(ft.SPLITS), help="which sets to score (default: train val test)")
    args = ap.parse_args(argv)

    predictor = ft.Predictor(args.run)
    cfg = copy.deepcopy(predictor.cfg)
    run = predictor.run
    dataset = args.dataset or run["config"].get("dataset", "")
    if not dataset or not os.path.isdir(dataset):
        print("Cannot find the dataset folder - give it with --dataset.")
        return 1
    split = {name: run["split"].get(name, []) for name in ft.SPLITS}
    if not any(split.values()):
        print("The run has no split.json, so there is nothing to score.")
        return 1
    split = {name: (ids if name in args.only else []) for name, ids in split.items()}
    samples, notes = ft.load_samples(dataset, cfg.only_checked)
    by_stem = {s.stem: s for s in samples}
    missing = [s for ids in split.values() for s in ids if s not in by_stem]
    if missing:
        print(f"{len(missing)} image(s) of the split are not in the dataset (for example {missing[0]}).")
        return 1
    print(f"Run {run['name']}: cleanup used for training = '{cfg.postprocess}'.  Device: {predictor.device}.")

    results = {}
    for mode in MODES:
        cfg.postprocess = mode
        rows = ft.evaluate_rows(predictor.model, cfg, split, by_stem, predictor.device)
        results[mode] = {r["stem"]: r for r in rows}
        summary = ft.summarize(rows)
        for name in ft.SPLITS:
            s = summary.get(name)
            if s:
                print(f"{mode:8s} {name:5s} n={s['n']:3d}  Dice {s['dice']:.4f}  IoU {s['iou']:.4f}  "
                      f"area error {s['area_error_abs_pct']:.2f} % (average {s['area_error_pct']:+.2f} %)")
    if args.stems:
        print("\nImage      true area  " + "  ".join(f"{m:>16s}" for m in MODES))
        for stem in args.stems:
            if stem not in results["largest"]:
                print(f"{stem:10s} (not in the scored sets)")
                continue
            true = int(results["largest"][stem]["true_area_px"])
            cells = [f"{int(results[m][stem]['pred_area_px']):7d} ({float(results[m][stem]['area_error_pct']):+6.1f}%)"
                     for m in MODES]
            print(f"{stem:10s} {true:9d}  " + "  ".join(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
