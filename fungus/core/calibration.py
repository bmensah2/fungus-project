"""The dish scale: pixels to mm for the Base and the Lid, the one calibration file and its defaults."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace

from fungus.core.images import WORKING_WIDTH
from fungus.utils.files import atomic_write
from fungus.utils.paths import data_dir


CALIBRATION_NAME = "fungus_calibration.json"


# ----------------------------------------------------------------------------------------------- calibration
@dataclass
class Calibration:
    """The dish measured on a picture of ``width`` x ``height`` pixels (working size)."""
    dish_px: float                       # dish diameter in pixels
    width: int
    height: int
    center: tuple | None = None
    source: str = ""
    part: str = ""                       # which rim the circle was drawn on: "base" or "lid" (see DISH_PARTS)

    def applies_to(self, shape) -> bool:
        return self.dish_px > 0 and (self.height, self.width) == tuple(shape[:2])

    def mm_per_pixel(self, dish_mm: float) -> float:
        return dish_mm / self.dish_px


def _record(cal: Calibration, dish_mm: float) -> dict:
    return {"dish_diameter_mm": dish_mm, "image_width": cal.width, "image_height": cal.height,
            "mm_per_pixel": cal.mm_per_pixel(dish_mm), "dish_diameter_px": cal.dish_px,
            "dish_center": list(cal.center) if cal.center else None, "calibrated_on": cal.source,
            "dish_part": cal.part}


def _from_record(raw: dict):
    """(Calibration, dish_mm) from one saved record, or None.  Also reads the file the old script wrote."""
    try:
        dish_mm = float(raw["dish_diameter_mm"])
        dish_px = float(raw.get("dish_diameter_px") or dish_mm / float(raw["mm_per_pixel"]))
        center = tuple(raw["dish_center"]) if raw.get("dish_center") else None
        return Calibration(dish_px, int(raw["image_width"]), int(raw["image_height"]), center,
                           str(raw.get("calibrated_on", "")), str(raw.get("dish_part", ""))), dish_mm
    except (ValueError, KeyError, TypeError, ZeroDivisionError, AttributeError):
        return None


def _read_json(path: str):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def save_calibration(path: str, cal: Calibration, dish_mm: float) -> None:
    """One dish part in a file of its own (the older format; the programs now write both parts with save_scales)."""
    atomic_write(path, json.dumps(_record(cal, dish_mm), indent=2))


def load_calibration(path: str):
    """Returns (Calibration, dish_mm) or None for a file with one dish part."""
    raw = _read_json(path)
    return _from_record(raw) if isinstance(raw, dict) else None


# The two halves of a petri dish: the colony grows in the base, the lid is a little wider and sits over it.
DISH_PARTS = {"base": ("Base", 86.0), "lid": ("Lid", 90.0)}      # label, inner diameter in mm (measured)


# The scale every program starts with, until the dish is calibrated: the dish measured on a 1400 x 933 picture.
DEFAULT_SIZE = (WORKING_WIDTH, 933)                               # width, height
DEFAULT_DISH_PX = {"base": 500.0, "lid": 522.0}                  # Base: 500 px = 86 mm   Lid: 522 px = 90 mm


class DishScales:
    """The dish scale of the Base and of the Lid together (each: a Calibration and its inner diameter in mm) and
    which of the two is selected.  One file holds both: fungus_calibration.json."""

    def __init__(self):
        self.cals = {key: Calibration(DEFAULT_DISH_PX[key], DEFAULT_SIZE[0], DEFAULT_SIZE[1], None, "default", key)
                     for key in DISH_PARTS}
        self.mm = {key: mm for key, (_label, mm) in DISH_PARTS.items()}
        self.part = "base"

    # ---- the selected part
    @property
    def cal(self) -> Calibration:
        return self.cals[self.part]

    @property
    def dish_mm(self) -> float:
        return self.mm[self.part]

    def select(self, part: str) -> None:
        if part in self.cals:
            self.part = part

    def set(self, part: str, cal: Calibration, dish_mm: float | None = None) -> None:
        """A new calibration of ``part`` (it becomes the selected part)."""
        cal.part = part
        self.cals[part] = cal
        if dish_mm is not None:
            self.mm[part] = dish_mm
        self.part = part

    def is_default(self, part: str | None = None) -> bool:
        return self.cals[part or self.part].source == "default"

    def copy(self) -> "DishScales":
        other = DishScales()
        other.cals = {k: replace(c) for k, c in self.cals.items()}
        other.mm, other.part = dict(self.mm), self.part
        return other

    # ---- the file
    def to_json(self) -> dict:
        return {"dish_part": self.part, **{key: _record(self.cals[key], self.mm[key]) for key in DISH_PARTS}}

    @staticmethod
    def from_json(raw) -> "DishScales | None":
        """Reads the file with both parts, and the older file with one part (the other part keeps its default)."""
        if not isinstance(raw, dict):
            return None
        scales, found = DishScales(), []
        if any(isinstance(raw.get(key), dict) for key in DISH_PARTS):
            for key in DISH_PARTS:
                got = _from_record(raw[key]) if isinstance(raw.get(key), dict) else None
                if got:
                    got[0].part = key
                    scales.cals[key], scales.mm[key] = got
                    found.append(key)
            chosen = raw.get("dish_part")
            scales.part = chosen if chosen in found else (found[0] if found else "base")
        else:
            got = _from_record(raw)
            if got is None:
                return None
            cal, mm = got
            part = cal.part if cal.part in DISH_PARTS else next(
                (k for k, (_l, std) in DISH_PARTS.items() if abs(std - mm) < 0.05), "base")
            cal.part = part
            scales.cals[part], scales.mm[part], scales.part = cal, mm, part
            found.append(part)
        return scales if found else None


def save_scales(path: str, scales: DishScales) -> None:
    atomic_write(path, json.dumps(scales.to_json(), indent=2))


def load_scales(path: str):
    """DishScales from a calibration file (both parts, or the older one-part file), or None."""
    return DishScales.from_json(_read_json(path))


def project_calibration_path() -> str:
    return os.path.join(data_dir(), CALIBRATION_NAME)


def find_scales(save_dir: str = ""):
    """The dish scales to start with: the file in the project folder first, the Save folder's file if the project
    folder has none, else the defaults.  Returns (DishScales, "project" | "save" | "default")."""
    for source, folder in (("project", data_dir()), ("save", save_dir)):
        if folder:
            found = load_scales(os.path.join(folder, CALIBRATION_NAME))
            if found:
                return found, source
    return DishScales(), "default"


def find_calibration(save_dir: str = ""):
    """(Calibration, dish_mm, source) of the selected dish part (see find_scales).  Never None: the defaults
    are used when no file is found."""
    scales, source = find_scales(save_dir)
    return scales.cal, scales.dish_mm, source


def scale_text(cal: Calibration, dish_mm: float, source: str) -> str:
    """One line for the windows: the part, mm per pixel and where the scale came from."""
    where = {"project": "project folder", "save": "Save folder", "default": "default"}.get(source, source)
    part = DISH_PARTS.get(cal.part, ("",))[0].lower()
    return (f"Dish scale{f' ({part})' if part else ''}: {dish_mm / cal.dish_px:.4f} mm/px ({dish_mm:g} mm = "
            f"{cal.dish_px:.0f} px, {where}), for {cal.width}x{cal.height} images.")
