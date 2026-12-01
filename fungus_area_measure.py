"""Fungus area measure - the original single-script version (OpenCV windows, no Qt).

    python fungus_area_measure.py  [image file]

Without an image file a file dialog asks for one.  The dish scale comes from fungus_calibration.json in the project
folder (the same file the other programs use); until a dish is calibrated it uses the built-in scale of 1400 x 933
pixel images: Base 500 px = 86 mm, Lid 522 px = 90 mm.  Results are written to the project folder.
"""
import os
import csv
import sys
from datetime import datetime
import cv2
import numpy as np
import matplotlib.pyplot as plt

from fungus.core.calibration import Calibration, DISH_PARTS, find_scales, project_calibration_path, save_scales
from fungus.core.images import RAW_EXTS
from fungus.utils.paths import data_dir

# ============================================================
# SETTINGS
# ============================================================
DISH_PART = "base"  # "base" (86 mm inside) or "lid" (90 mm inside)
DISH_DIAMETER_MM = DISH_PARTS[DISH_PART][1]  # set None for pixels only
OUT_DIR = data_dir()                         # where the PNGs and the CSV go (the project folder)
CSV_PATH = os.path.join(OUT_DIR, "fungus_measurements.csv")
CALIBRATION_PATH = project_calibration_path()

# ============================================================
# CHOOSE AND LOAD THE IMAGE
# ============================================================
def choose_image():
    """The image from the command line, else from a file dialog.  Returns "" when nothing was chosen."""
    if len(sys.argv) > 1:
        return sys.argv[1]
    try:
        import tkinter
        from tkinter import filedialog
    except ImportError:
        print("Give the image file on the command line:  python fungus_area_measure.py <image file>")
        return ""
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    raw_types = " ".join("*" + e for e in sorted(RAW_EXTS))
    path = filedialog.askopenfilename(title="Choose the image to measure", filetypes=[
        ("Images", raw_types + " *.jpg *.jpeg *.png *.tif *.tiff *.bmp"), ("All files", "*.*")])
    root.destroy()
    return path


def load_any(path):
    """A RAW file (needs rawpy) or a plain image file, as a BGR array."""
    if os.path.splitext(path)[1].lower() in RAW_EXTS:
        import rawpy
        with rawpy.imread(path) as raw:
            rgb = raw.postprocess(use_camera_wb=True, output_bps=8, no_auto_bright=False)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    data = np.fromfile(path, dtype=np.uint8)              # also works for folders with accents
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read the image: {path}")
    return image


IMAGE_PATH = choose_image()
if not IMAGE_PATH:
    sys.exit("No image chosen.")
if not os.path.isfile(IMAGE_PATH):
    sys.exit(f"Image not found: {IMAGE_PATH}")
print("Loading image...")
image = load_any(IMAGE_PATH)

max_display_width = 1400
if image.shape[1] > max_display_width:
    scale = max_display_width / image.shape[1]
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

# ============================================================
# HELPER: INTERACTIVE CIRCLE SELECTOR
# ============================================================
def select_circle(img, window_name):
    clone = img.copy()
    center = None
    radius = 0
    drawing = False

    def mouse_cb(event, x, y, flags, param):
        nonlocal center, radius, drawing, clone
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            center = (x, y)
            radius = 0
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            radius = int(np.hypot(x - center[0], y - center[1]))
            clone = img.copy()
            cv2.circle(clone, center, radius, (0, 255, 0), 2)
            cv2.circle(clone, center, 3, (0, 0, 255), -1)
        elif event == cv2.EVENT_LBUTTONUP:
            drawing = False
            radius = int(np.hypot(x - center[0], y - center[1]))

    cv2.namedWindow(window_name)
    cv2.setMouseCallback(window_name, mouse_cb)
    print(f"[{window_name}] Click center of circle and drag outward. Press ENTER/SPACE to confirm.")

    while True:
        cv2.imshow(window_name, clone)
        key = cv2.waitKey(20) & 0xFF
        if key in (13, 32) and radius > 0:  # Enter or Space
            break
        elif key == 27:
            raise RuntimeError("Selection cancelled.")

    cv2.destroyWindow(window_name)
    return center, radius

# ============================================================
# HELPER: CALCULATE METRICS & SAVE FILES
# ============================================================
def compute_metrics(pixel_area, dish_radius, dish_diameter_mm):
    has_scale = (dish_diameter_mm is not None and dish_radius > 0)
    if not has_scale:
        return {
            "has_scale": False,
            "dish_diameter_px": "",
            "dish_diameter_mm": "",
            "mm_per_pixel": "",
            "area_mm2": "",
            "area_cm2": "",
            "area_in2": "",
            "area_m2": "",
            "pct_coverage": "",
            "equiv_diam_mm": "",
        }

    dish_diameter_px = dish_radius * 2
    mm_per_pixel = dish_diameter_mm / dish_diameter_px
    area_mm2 = pixel_area * (mm_per_pixel ** 2)
    area_cm2 = area_mm2 / 100.0
    area_in2 = area_mm2 / 645.16
    area_m2 = area_mm2 / 1_000_000.0
    dish_area_px = np.pi * (dish_radius ** 2)
    pct_coverage = (pixel_area / dish_area_px) * 100.0
    equiv_diam_mm = 2.0 * np.sqrt(area_mm2 / np.pi)

    return {
        "has_scale": True,
        "dish_diameter_px": dish_diameter_px,
        "dish_diameter_mm": dish_diameter_mm,
        "mm_per_pixel": mm_per_pixel,
        "area_mm2": area_mm2,
        "area_cm2": area_cm2,
        "area_in2": area_in2,
        "area_m2": area_m2,
        "pct_coverage": pct_coverage,
        "equiv_diam_mm": equiv_diam_mm,
    }

def build_side_by_side(raw_crop, overlay_img, pixel_area):
    header_h = 36
    footer_h = 36
    h, w = raw_crop.shape[:2]
    divider_w = 6
    canvas = np.full((h + header_h + footer_h, w * 2 + divider_w, 3), 30, dtype=np.uint8)

    cv2.putText(canvas, "Fungus ROI", (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Segmented Fungus overlay", (w + divider_w + 12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    area_text = f"Area of fungus: {pixel_area:,} px"
    text_size, _ = cv2.getTextSize(area_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    text_x = (canvas.shape[1] - text_size[0]) // 2
    cv2.putText(canvas, area_text, (text_x, header_h + h + 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 1, cv2.LINE_AA)

    canvas[header_h:header_h + h, 0:w] = raw_crop
    canvas[header_h:header_h + h, w + divider_w:w * 2 + divider_w] = overlay_img
    return canvas

def export_to_csv(csv_path, image_path, pixel_area, metrics, params):
    file_exists = os.path.isfile(csv_path)
    headers = [
        "timestamp",
        "image_file",
        "area_pixels",
        "area_mm2",
        "area_cm2",
        "area_in2",
        "area_m2",
        "dish_coverage_pct",
        "equiv_diameter_mm",
        "dish_diameter_px",
        "dish_diameter_mm",
        "mm_per_pixel",
        "clahe_contrast",
        "l_threshold",
        "blur",
        "morphology",
    ]

    row = [
        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        os.path.basename(image_path),
        pixel_area,
        f"{metrics['area_mm2']:.4f}" if metrics["has_scale"] else "",
        f"{metrics['area_cm2']:.6f}" if metrics["has_scale"] else "",
        f"{metrics['area_in2']:.6f}" if metrics["has_scale"] else "",
        f"{metrics['area_m2']:.8f}" if metrics["has_scale"] else "",
        f"{metrics['pct_coverage']:.2f}" if metrics["has_scale"] else "",
        f"{metrics['equiv_diam_mm']:.2f}" if metrics["has_scale"] else "",
        metrics["dish_diameter_px"],
        metrics["dish_diameter_mm"],
        f"{metrics['mm_per_pixel']:.6f}" if metrics["has_scale"] else "",
        params["clahe"],
        params["l_thresh"],
        params["blur"],
        params["morph"],
    ]

    with open(csv_path, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(headers)
        writer.writerow(row)

# ============================================================
# 1. CALIBRATE DISH & ISOLATE COLONY REGION
# ============================================================
image_width, image_height = image.shape[1], image.shape[0]
dish_radius = 0
dish_diameter_pixels = 0

if DISH_DIAMETER_MM is not None:
    scales, scales_from = find_scales()                       # the project's file, else the built-in scale
    cal = scales.cals[DISH_PART]
    if cal.applies_to(image.shape):
        dish_diameter_pixels = cal.dish_px
        dish_radius = dish_diameter_pixels / 2
        mm_per_pixel = DISH_DIAMETER_MM / dish_diameter_pixels
        label = "built-in" if cal.source == "default" else "saved"
        print(f"Using the {label} {DISH_PART} dish scale ({dish_diameter_pixels:.1f} px = {DISH_DIAMETER_MM:g} mm, {mm_per_pixel:.6f} mm/px).")
    else:
        print(f"No {DISH_PART} dish scale for {image_width} x {image_height} images; calibrating.")
        center, dish_radius = select_circle(image, "Step 1: Drag from Dish Center to Inner Rim")
        dish_diameter_pixels = dish_radius * 2
        mm_per_pixel = DISH_DIAMETER_MM / dish_diameter_pixels
        scales.set(DISH_PART, Calibration(float(dish_diameter_pixels), image_width, image_height,
                                          (float(center[0]), float(center[1])), os.path.basename(IMAGE_PATH), DISH_PART),
                   DISH_DIAMETER_MM)
        save_scales(CALIBRATION_PATH, scales)                 # keeps the other part as it was
        print(f"Saved dish calibration to {CALIBRATION_PATH}.")
else:
    print("Dish calibration disabled; results will be reported in pixels only.")

colony_center, colony_radius = select_circle(image, "Step 2: Drag Around Fungus (Exclude Rim)")

# Crop around the colony circle with slight padding
pad = 15
r_crop = colony_radius + pad
x1 = max(0, colony_center[0] - r_crop)
y1 = max(0, colony_center[1] - r_crop)
x2 = min(image.shape[1], colony_center[0] + r_crop)
y2 = min(image.shape[0], colony_center[1] + r_crop)

crop = image[y1:y2, x1:x2].copy()

# Create circular search mask inside crop
circle_mask = np.zeros(crop.shape[:2], dtype=np.uint8)
local_center = (colony_center[0] - x1, colony_center[1] - y1)
cv2.circle(circle_mask, local_center, colony_radius, 255, -1)

# Extract Lightness (L) channel from LAB color space
lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
l_channel = lab[:, :, 0]

# ============================================================
# LIGHTNESS, CONTRAST & OVERLAY CONTROLS
# ============================================================
cv2.namedWindow("Fungus Controls")
def nothing(_):
    pass

cv2.createTrackbar("CLAHE Contrast", "Fungus Controls", 100, 100, nothing)
cv2.createTrackbar("L Threshold", "Fungus Controls", 172, 255, nothing)
cv2.createTrackbar("Blur", "Fungus Controls", 3, 31, nothing)
cv2.createTrackbar("Morphology", "Fungus Controls", 3, 31, nothing)

# Overlay appearance controls
cv2.createTrackbar("Fill Opacity %", "Fungus Controls", 25, 100, nothing)
cv2.createTrackbar("Overlay Color", "Fungus Controls", 0, 3, nothing)   # 0:Green, 1:Cyan, 2:Magenta, 3:Yellow
cv2.createTrackbar("Outline Only", "Fungus Controls", 0, 1, nothing)

OVERLAY_COLORS = [
    np.array([0, 255, 0], dtype=np.float32),    # 0: Green (BGR)
    np.array([255, 255, 0], dtype=np.float32),  # 1: Cyan (BGR)
    np.array([255, 0, 255], dtype=np.float32),  # 2: Magenta (BGR)
    np.array([0, 255, 255], dtype=np.float32),  # 3: Yellow (BGR)
]

pixel_area = 0
clean_mask = np.zeros(crop.shape[:2], dtype=np.uint8)
overlay = crop.copy()
show_overlay = True

has_scale = (DISH_DIAMETER_MM is not None and dish_diameter_pixels > 0)
mm_per_pixel = (DISH_DIAMETER_MM / dish_diameter_pixels) if has_scale else None
base_name = os.path.splitext(os.path.basename(IMAGE_PATH))[0]

print("Controls: [T] Toggle Overlay | [O] Outline Only | [S] Save CSV + PNGs | [Q] Quit")
while True:
    clahe_raw = cv2.getTrackbarPos("CLAHE Contrast", "Fungus Controls")
    clip_limit = max(0.1, clahe_raw / 10.0)
    l_thresh = cv2.getTrackbarPos("L Threshold", "Fungus Controls")
    blur_size = max(1, cv2.getTrackbarPos("Blur", "Fungus Controls"))
    if blur_size % 2 == 0:
        blur_size += 1
    morph_size = max(1, cv2.getTrackbarPos("Morphology", "Fungus Controls"))

    # Read overlay appearance sliders
    outline_only = cv2.getTrackbarPos("Outline Only", "Fungus Controls")
    alpha = 0.0 if outline_only == 1 else (cv2.getTrackbarPos("Fill Opacity %", "Fungus Controls") / 100.0)
    color_idx = cv2.getTrackbarPos("Overlay Color", "Fungus Controls")
    fill_color = OVERLAY_COLORS[color_idx]

    # Enhance local contrast on Lightness channel
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    enhanced_l = clahe.apply(l_channel)
    blurred = cv2.GaussianBlur(enhanced_l, (blur_size, blur_size), 0)

    # Threshold bright mycelium and apply circular boundary mask
    _, mask = cv2.threshold(blurred, l_thresh, 255, cv2.THRESH_BINARY)
    mask = cv2.bitwise_and(mask, circle_mask)

    # Smooth edges
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_size, morph_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    # Keep largest component
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean_mask = np.zeros_like(mask)
    if n_labels > 1:
        largest_label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        clean_mask[labels == largest_label] = 255

    # Fill interior holes (such as the dark central inoculation plug)
    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(clean_mask, contours, -1, 255, thickness=cv2.FILLED)
    pixel_area = int(np.count_nonzero(clean_mask))

    # Build visual overlay (always prepared for saving)
    overlay = crop.copy()
    if alpha > 0:
        selected = clean_mask > 0
        overlay[selected] = ((1.0 - alpha) * crop[selected] + alpha * fill_color).astype(np.uint8)

    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 0, 255), 1)  # Crisp 1px red border

    # Choose between overlay view and raw view based on 'T' toggle
    if show_overlay:
        display_img = overlay
    else:
        display_img = crop.copy()

    cv2.imshow("Enhanced Lightness", blurred)
    cv2.imshow("Fungus Area Overlay", display_img)
    key = cv2.waitKey(30) & 0xFF
    if key in (ord("t"), ord("T")):
        show_overlay = not show_overlay
    elif key in (ord("o"), ord("O")):
        cv2.setTrackbarPos("Outline Only", "Fungus Controls", 1 - outline_only)
    elif key in (ord("s"), ord("S")):
        metrics = compute_metrics(pixel_area, dish_radius, DISH_DIAMETER_MM)
        params = {
            "clahe": clahe_raw,
            "l_thresh": l_thresh,
            "blur": blur_size,
            "morph": morph_size,
        }
        side_by_side = build_side_by_side(crop, overlay, pixel_area)
        comp_file = os.path.join(OUT_DIR, f"{base_name}_comparison.png")
        mask_file = os.path.join(OUT_DIR, f"{base_name}_mask.png")
        cv2.imwrite(comp_file, side_by_side)
        cv2.imwrite(mask_file, clean_mask)
        export_to_csv(CSV_PATH, IMAGE_PATH, pixel_area, metrics, params)
        print(f"\nSaved side-by-side image: {comp_file}")
        print(f"Saved binary mask:       {mask_file}")
        print(f"Appended row to CSV:     {CSV_PATH}")
        break
    elif key in (ord("q"), ord("Q"), 27):
        break

cv2.destroyAllWindows()

# ============================================================
# TERMINAL SUMMARY & FINAL PLOT
# ============================================================

metrics = compute_metrics(pixel_area, dish_radius, DISH_DIAMETER_MM)
print("\n========== FUNGUS AREA ==========")
print(f"Area (pixels):       {pixel_area:,} px")
plot_title = f"Segmented Fungus overlay — {pixel_area:,} px"
if metrics["has_scale"]:
    print(f"Dish calibration:    {metrics['dish_diameter_px']} px = {metrics['dish_diameter_mm']} mm ({metrics['mm_per_pixel']:.6f} mm/px)")
    print(f"Square millimeters:  {metrics['area_mm2']:.2f} mm^2")
    print(f"Square centimeters:  {metrics['area_cm2']:.4f} cm^2")
    print(f"Square inches:       {metrics['area_in2']:.4f} in^2")
    print(f"Square meters:        {metrics['area_m2']:.6f} m^2")
    print(f"Dish coverage:        {metrics['pct_coverage']:.2f}%")
    print(f"Equivalent diameter:  {metrics['equiv_diam_mm']:.2f} mm")
    plot_title += (
        f"\n{metrics['area_mm2']:.1f} mm² | {metrics['area_cm2']:.2f} cm² | "
        f"{metrics['area_in2']:.2f} in² ({metrics['pct_coverage']:.1f}% dish)"
    )

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
plt.title("Fungus ROI")
plt.axis("off")
plt.subplot(1, 2, 2)
plt.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
plt.title(plot_title)
plt.axis("off")
plt.tight_layout()
plt.show()

