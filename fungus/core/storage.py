"""What is written to the Save folder: CSV rows, masks, overlays, the training dataset, renaming."""
from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import replace
from datetime import datetime

import cv2
import numpy as np

from fungus.core.images import IMAGE_EXTS, lightness
from fungus.core.metrics import footer_text, summary_text
from fungus.core.report import build_report
from fungus.core.segmentation import Params, Selection, composite, enhance, mask_bbox, overlay_layer


CSV_NAME = "fungus_measurements.csv"
MASK_DIR = "masks"            # inside the Save folder: <name>_mask.png
IMAGE_DIR = "images"          # inside the Save folder: <name>_measured.png (older saves: <name>_comparison.png)
DATASET_DIR = "dataset"        # inside the Save folder: images/<name>.png, masks/<name>.png and manifest.csv
MANIFEST_NAME = "manifest.csv"
MANIFEST_FIELDS = ["image_file", "stem", "image", "mask", "method", "checked", "area_pixels", "width", "height",
                   "timestamp", "selection", "sam_points", "clahe_contrast", "l_threshold", "blur", "morphology",
                   "fixed_exposure"]
CSV_FIELDS = [
    "timestamp", "image_file", "area_pixels", "area_mm2", "area_cm2", "area_in2", "area_m2",
    "dish_coverage_pct", "equiv_diameter_mm", "dish_diameter_px", "dish_diameter_mm", "mm_per_pixel",
    "clahe_contrast", "l_threshold", "blur", "morphology",
    "fixed_exposure", "selection", "method", "sam_points",
]


# ----------------------------------------------------------------------------------------------- csv
def make_row(image_file: str, m: dict, params: Params, sel: Selection, method: str = "threshold",
             sam_points: list | None = None) -> dict:
    scaled = m["has_scale"]
    return {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "image_file": image_file,
        "area_pixels": m["area_pixels"],
        "area_mm2": f"{m['area_mm2']:.4f}" if scaled else "",
        "area_cm2": f"{m['area_cm2']:.6f}" if scaled else "",
        "area_in2": f"{m['area_in2']:.6f}" if scaled else "",
        "area_m2": f"{m['area_m2']:.8f}" if scaled else "",
        "dish_coverage_pct": f"{m['pct_coverage']:.2f}" if scaled else "",
        "equiv_diameter_mm": f"{m['equiv_diam_mm']:.2f}" if scaled else "",
        "dish_diameter_px": f"{m['dish_diameter_px']:.1f}" if scaled else "",
        "dish_diameter_mm": m["dish_diameter_mm"] if scaled else "",
        "mm_per_pixel": f"{m['mm_per_pixel']:.6f}" if scaled else "",
        "clahe_contrast": params.clahe, "l_threshold": params.l_thresh, "blur": params.blur,
        "morphology": params.morph, "fixed_exposure": int(params.fixed_exposure),
        "selection": sel.to_json(),
        "method": method, "sam_points": json.dumps(sam_points) if sam_points else "",
    }


def read_rows(csv_path: str) -> list[dict]:
    if not os.path.isfile(csv_path):
        return []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def upsert_row(csv_path: str, row: dict) -> None:
    """One row per image: an existing row for the same image_file is replaced, otherwise the row is appended.
    Raises PermissionError when the file is open in another program (Excel)."""
    rows = read_rows(csv_path)
    for i, old in enumerate(rows):
        if old.get("image_file") == row["image_file"]:
            rows[i] = row
            break
    else:
        rows.append(row)
    write_rows(csv_path, rows)


def write_rows(csv_path: str, rows: list, base_fields: list | None = None) -> None:
    base = base_fields or CSV_FIELDS
    extra = [k for r in rows for k in r if k not in base and k is not None]
    fields = base + sorted(set(extra), key=extra.index)
    fd, tmp = tempfile.mkstemp(suffix=".tmp", dir=os.path.dirname(os.path.abspath(csv_path)))
    try:
        with os.fdopen(fd, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fields, restval="", extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(tmp, csv_path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def rename_rows(csv_path: str, mapping: dict) -> int:
    """Gives the rows of renamed pictures their new image_file.  Returns how many rows changed."""
    rows = read_rows(csv_path)
    changed = 0
    for row in rows:
        new = mapping.get(row.get("image_file"))
        if new:
            row["image_file"], changed = new, changed + 1
    if changed:
        write_rows(csv_path, rows)
    return changed


def _rename_manifest(path: str, mapping: dict) -> None:
    rows = read_rows(path)
    changed = False
    for row in rows:
        new = mapping.get(row.get("image_file"))
        if new:
            stem = safe_stem(new)
            row.update({"image_file": new, "stem": stem, "image": f"images/{stem}.png", "mask": f"masks/{stem}.png"})
            changed = True
    if changed:
        write_rows(path, rows, MANIFEST_FIELDS)


def safe_stem(image_file: str) -> str:
    """'plate 3/IMG_0052.CR3' -> 'plate 3_IMG_0052'  (a file name for the figures)"""
    stem = os.path.splitext(image_file)[0]
    return re.sub(r'[\\/:*?"<>|]+', "_", stem)


def save_png(path: str, picture: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", picture)
    if not ok:
        raise RuntimeError(f"Cannot encode {path}")
    buf.tofile(path)                                                        # unicode-safe on Windows


def export_dataset(save_dir: str, image_file: str, image: np.ndarray, mask: np.ndarray, params: Params,
                   sel: Selection, method: str, sam_points: list | None) -> None:
    """One training pair per measured picture: dataset/images/<name>.png, dataset/masks/<name>.png (0/255, same size)
    and a row in dataset/manifest.csv.  ``checked`` is 1 because you accepted the mask with Measure; set it to 0
    in the manifest to leave a picture out of training."""
    root = os.path.join(save_dir, DATASET_DIR)
    os.makedirs(os.path.join(root, "images"), exist_ok=True)
    os.makedirs(os.path.join(root, "masks"), exist_ok=True)
    stem = safe_stem(image_file)
    save_png(os.path.join(root, "images", f"{stem}.png"), image)
    save_png(os.path.join(root, "masks", f"{stem}.png"), ((mask > 0) * 255).astype(np.uint8))
    row = {"image_file": image_file, "stem": stem, "image": f"images/{stem}.png", "mask": f"masks/{stem}.png",
           "method": method, "checked": 1, "area_pixels": int(np.count_nonzero(mask)), "width": image.shape[1],
           "height": image.shape[0], "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
           "selection": sel.to_json(), "sam_points": json.dumps(sam_points) if sam_points else "",
           "clahe_contrast": params.clahe, "l_threshold": params.l_thresh, "blur": params.blur,
           "morphology": params.morph, "fixed_exposure": int(params.fixed_exposure)}
    path = os.path.join(root, MANIFEST_NAME)
    rows = read_rows(path)
    for i, old in enumerate(rows):
        if old.get("image_file") == image_file:
            rows[i] = row
            break
    else:
        rows.append(row)
    write_rows(path, rows, MANIFEST_FIELDS)


def save_outputs(save_dir: str, image_file: str, image: np.ndarray, mask: np.ndarray, params: Params,
                 m: dict, sel: Selection, method: str = "threshold", sam_points: list | None = None):
    """Writes the comparison figure (images/) and the mask (masks/), then adds the row to the CSV (top level).  Returns the file paths."""
    mask_dir, image_dir = os.path.join(save_dir, MASK_DIR), os.path.join(save_dir, IMAGE_DIR)
    os.makedirs(mask_dir, exist_ok=True)
    os.makedirs(image_dir, exist_ok=True)
    stem = safe_stem(image_file)
    x1, y1, x2, y2 = mask_bbox(mask)
    layer = overlay_layer(mask, params)
    crop = image[y1:y2, x1:x2]
    lightness_crop = cv2.cvtColor(enhance(lightness(image), params)[y1:y2, x1:x2], cv2.COLOR_GRAY2BGR)
    figure = build_report(image, image_file, crop, lightness_crop, composite(image, layer)[y1:y2, x1:x2],
                          footer_text(m))
    comparison = os.path.join(image_dir, f"{stem}_measured.png")
    mask_file = os.path.join(mask_dir, f"{stem}_mask.png")
    for path, picture in ((comparison, figure), (mask_file, mask)):
        save_png(path, picture)
    export_dataset(save_dir, image_file, image, mask, params, sel, method, sam_points)
    upsert_row(os.path.join(save_dir, CSV_NAME), make_row(image_file, m, params, sel, method, sam_points))
    return comparison, mask_file


# ----------------------------------------------------------------------------------------------- saved results
def read_saved_mask(save_dir: str, image_file: str):
    """The mask saved when this image was measured (255 = colony), or None."""
    name = f"{safe_stem(image_file)}_mask.png"
    for path in (os.path.join(save_dir, MASK_DIR, name), os.path.join(save_dir, name)):   # older saves: top level
        if os.path.isfile(path):
            break
    else:
        return None
    mask = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
    return None if mask is None else ((mask > 0) * 255).astype(np.uint8)


def params_from_row(row: dict, base: Params) -> Params:
    """``base`` with the segmentation settings that were used for this CSV row."""
    try:
        return replace(base, clahe=int(float(row["clahe_contrast"])), l_thresh=int(float(row["l_threshold"])),
                       blur=int(float(row["blur"])), morph=int(float(row["morphology"])))
    except (KeyError, ValueError, TypeError):
        return base


def summary_from_row(row: dict) -> str:
    try:
        m = {"has_scale": bool(row.get("area_mm2")), "area_pixels": int(float(row["area_pixels"]))}
        if m["has_scale"]:
            m.update(area_mm2=float(row["area_mm2"]), area_cm2=float(row["area_cm2"]),
                     pct_coverage=float(row["dish_coverage_pct"]), equiv_diam=float(row["equiv_diameter_mm"]))
            m["equiv_diam_mm"] = m.pop("equiv_diam")
        return summary_text(m)
    except (KeyError, ValueError, TypeError):
        return "(no numbers stored)"


# ----------------------------------------------------------------------------------------------- renaming
_BAD_NAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]')


def check_new_name(stem: str) -> str:
    """The cleaned new name (without extension), or ValueError saying what is wrong with it."""
    stem = stem.strip()
    if not stem:
        raise ValueError("The name is empty.")
    if _BAD_NAME.search(stem):
        raise ValueError('A file name cannot contain  \\ / : * ? " < > |')
    if stem.endswith("."):
        raise ValueError("A file name cannot end with a dot.")
    return stem


def rename_picture(parent_dir: str, rel: str, new_stem: str, save_dir: str = "") -> list:
    """Renames a picture and what belongs to it.

    * every picture of the same name in that folder (the .CR3 next to a .PNG) keeps its extension and gets the new name;
    * in the Save folder the CSV rows, the mask and the measured figure (also an older _comparison one) follow the new name.
    Returns ([(old_rel, new_rel), ...], note); the note is "" unless the Save folder could not be fully updated.  ValueError: bad name.  FileExistsError: the name is taken.
    OSError (for example a file still being read): nothing is changed."""
    new_stem = check_new_name(new_stem)
    head, name = os.path.split(rel)
    stem = os.path.splitext(name)[0]
    folder = os.path.join(parent_dir, head)
    files = os.listdir(folder)
    mine = [f for f in files if os.path.splitext(f)[0].lower() == stem.lower()
            and os.path.splitext(f)[1].lower() in IMAGE_EXTS and os.path.isfile(os.path.join(folder, f))]
    if name not in mine:
        raise FileNotFoundError(name)
    taken = {f.lower() for f in files} - {f.lower() for f in mine}
    for f in files:                                                     # another picture already has that name
        if os.path.splitext(f)[0].lower() == new_stem.lower() and f not in mine \
                and os.path.splitext(f)[1].lower() in IMAGE_EXTS:
            raise FileExistsError(f"A picture called {f} already exists in this folder.")
    pairs = [(f, new_stem + os.path.splitext(f)[1]) for f in sorted(mine)]
    for _old, new in pairs:
        if new.lower() in taken:
            raise FileExistsError(f"{new} already exists in this folder.")

    done = []
    try:
        for old, new in pairs:
            tmp = os.path.join(folder, new) if old.lower() != new.lower() else os.path.join(folder, new + ".renaming")
            os.rename(os.path.join(folder, old), tmp)
            done.append((old, new, tmp))
            if tmp.endswith(".renaming"):                              # only the capitals changed
                os.rename(tmp, os.path.join(folder, new))
    except OSError:
        for old, new, tmp in reversed(done):                             # put everything back
            for here in (os.path.join(folder, new), tmp):
                if os.path.exists(here):
                    os.rename(here, os.path.join(folder, old))
                    break
        raise

    mapping = {(f"{head}/{o}" if head else o): (f"{head}/{n}" if head else n) for o, n in pairs}
    note = ""
    if save_dir and os.path.isdir(save_dir):
        try:
            for old_rel, new_rel in mapping.items():
                for sub, suffix in ((MASK_DIR, "_mask.png"), (IMAGE_DIR, "_measured.png"), (IMAGE_DIR, "_comparison.png"), ("", "_mask.png")):
                    src = os.path.join(save_dir, sub, safe_stem(old_rel) + suffix)
                    if os.path.isfile(src):
                        os.replace(src, os.path.join(save_dir, sub, safe_stem(new_rel) + suffix))
            for old_rel, new_rel in mapping.items():
                for sub in ("images", "masks"):
                    src = os.path.join(save_dir, DATASET_DIR, sub, safe_stem(old_rel) + ".png")
                    if os.path.isfile(src):
                        os.replace(src, os.path.join(save_dir, DATASET_DIR, sub, safe_stem(new_rel) + ".png"))
            rename_rows(os.path.join(save_dir, CSV_NAME), mapping)
            _rename_manifest(os.path.join(save_dir, DATASET_DIR, MANIFEST_NAME), mapping)
        except PermissionError:                                         # the CSV is open in Excel
            note = "The pictures were renamed, but the CSV or result files are in use. Close Excel and rename again."
    return list(mapping.items()), note


def open_folder(path: str) -> bool:
    """Show a folder in the system file browser.  Returns False if it could not be opened."""
    path = os.path.normpath(os.path.abspath(path))
    if not os.path.isdir(path):
        return False
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)                      # Explorer; more reliable than QDesktopServices
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
        return True
    except Exception:
        return False
