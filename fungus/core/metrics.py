"""The numbers of one measurement (areas, % of the dish) and the texts that explain them."""
from __future__ import annotations

import math

import numpy as np

from fungus.core.calibration import Calibration


# ----------------------------------------------------------------------------------------------- metrics
def compute_metrics(pixel_area: int, cal: Calibration | None, dish_mm: float | None) -> dict:
    out = {"has_scale": False, "area_pixels": int(pixel_area)}
    if cal is None or not dish_mm or cal.dish_px <= 0:
        return out
    mm_px = dish_mm / cal.dish_px
    area_mm2 = pixel_area * mm_px ** 2
    out.update({
        "has_scale": True, "dish_diameter_px": cal.dish_px, "dish_diameter_mm": dish_mm, "mm_per_pixel": mm_px,
        "area_mm2": area_mm2, "area_cm2": area_mm2 / 100.0, "area_in2": area_mm2 / 645.16,
        "area_m2": area_mm2 / 1_000_000.0,
        "pct_coverage": pixel_area / (np.pi * (cal.dish_px / 2.0) ** 2) * 100.0,
        "equiv_diam_mm": 2.0 * np.sqrt(area_mm2 / np.pi),
    })
    return out


def formula_sections(area_px, cal, dish_mm, params, segmentation: list | None = None,
                     coverage_label: str = "Dish %") -> list:
    """Every calculation, with the numbers of the current picture filled in.
    Returns [(title, [(what, formula, working), ...]), ...]; ``working`` is "" when a number is not known yet.
    ``segmentation`` replaces the rows of the first section (a program that finds the colony another way);
    ``coverage_label`` is the name of the area-as-a-percentage-of-the-dish result."""
    scaled = cal is not None and bool(dish_mm) and cal.dish_px > 0
    mm_px = dish_mm / cal.dish_px if scaled else None
    mm2_px = mm_px ** 2 if scaled else None
    have = area_px is not None
    area_mm2 = area_px * mm2_px if (have and scaled) else None
    dish_area_px = math.pi * (cal.dish_px / 2.0) ** 2 if scaled else None

    default_segmentation = [
        ("Picture", "shrunk to 1,400 px wide, converted to lightness (L of LAB)", ""),
        ("CLAHE", "clip limit = CLAHE contrast \u00f7 10",
         f"{params.clahe} \u00f7 10 = {params.clip_limit():g}   (8 x 8 tiles, whole picture)"),
        ("Blur", "Gaussian blur, odd kernel size", f"{params.blur_size()} x {params.blur_size()}"),
        ("Threshold", "fungus = enhanced lightness > L Threshold, inside your selection only", f"> {params.l_thresh}"),
        ("Smoothing", "close, then open, with an elliptical kernel", f"{params.morph_size()} x {params.morph_size()}"),
        ("Cleaning", "keep the largest connected blob, fill its holes (e.g. the plug)", ""),
        ("Area (px)", "number of pixels in the final mask", f"{area_px:,} px" if have else ""),
    ]
    scale = [
        ("mm per pixel", "dish diameter (mm) \u00f7 dish diameter (px)",
         f"{dish_mm:g} \u00f7 {cal.dish_px:.2f} = {mm_px:.6f} mm/px" if scaled else ""),
        ("mm\u00b2 per pixel", "(mm per pixel)\u00b2", f"{mm_px:.6f}\u00b2 = {mm2_px:.6f} mm\u00b2" if scaled else ""),
    ]
    results = [
        ("Area (mm\u00b2)", "Area (px) \u00d7 mm\u00b2 per pixel",
         f"{area_px:,} \u00d7 {mm2_px:.6f} = {area_mm2:,.1f} mm\u00b2" if area_mm2 is not None else ""),
        ("Area (cm\u00b2)", "Area (mm\u00b2) \u00f7 100", f"{area_mm2 / 100:.2f} cm\u00b2" if area_mm2 is not None else ""),
        ("Area (in\u00b2)", "Area (mm\u00b2) \u00f7 645.16", f"{area_mm2 / 645.16:.3f} in\u00b2" if area_mm2 is not None else ""),
        ("Area (m\u00b2)", "Area (mm\u00b2) \u00f7 1,000,000", f"{area_mm2 / 1e6:.6f} m\u00b2" if area_mm2 is not None else ""),
        ("\u00d8 (equivalent diameter)", "2 \u00d7 \u221a(Area mm\u00b2 \u00f7 \u03c0)",
         f"2 \u00d7 \u221a({area_mm2:,.1f} \u00f7 \u03c0) = {2 * math.sqrt(area_mm2 / math.pi):.1f} mm"
         if area_mm2 is not None else ""),
        ("Dish area (px)", "\u03c0 \u00d7 (dish diameter px \u00f7 2)\u00b2",
         f"\u03c0 \u00d7 ({cal.dish_px:.2f} \u00f7 2)\u00b2 = {dish_area_px:,.0f} px" if scaled else ""),
        (coverage_label, "Area (px) \u00f7 dish area (px) \u00d7 100",
         f"{area_px:,} \u00f7 {dish_area_px:,.0f} \u00d7 100 = {area_px / dish_area_px * 100:.1f} %"
         if (have and scaled) else ""),
    ]
    return [("1. Finding the colony", segmentation if segmentation is not None else default_segmentation),
            ("2. Dish scale", scale), ("3. Results", results)]


def summary_text(m: dict) -> str:
    if not m["has_scale"]:
        return f"Area: {m['area_pixels']:,} px  (no dish scale)"
    return (f"Area: {m['area_pixels']:,} px  |  {m['area_mm2']:,.1f} mm²  |  {m['area_cm2']:.2f} cm²  |  "
            f"{m['pct_coverage']:.1f}% of dish  |  Ø {m['equiv_diam_mm']:.1f} mm")


def footer_text(m: dict) -> str:       # cv2 fonts have no superscripts
    if not m["has_scale"]:
        return f"Area: {m['area_pixels']:,} px"
    return (f"Area: {m['area_pixels']:,} px | {m['area_mm2']:,.1f} mm^2 | {m['area_cm2']:.2f} cm^2 | "
            f"Diameter: {m['equiv_diam_mm']:.1f} mm")
