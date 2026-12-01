"""Tests for fungus_core and the GUI (run: python -m pytest tests/test_fungus.py -q).  Uses synthetic plates only."""
import csv
import json
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import pytest
from PyQt5.QtCore import QEvent, QPoint, QPointF, QRect, Qt
from PyQt5.QtGui import QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QMessageBox

from fungus import core

W, H = 2000, 1333                 # shrunk to 1400 x 933 on loading
SCALE = 1400 / W
DISH_R, COLONY_R = 560, 300       # in picture pixels of the 2000-wide file


def make_plate(path, colony_r=COLONY_R, seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), (150, 140, 128), np.float32)             # bluish-grey agar (BGR)
    yy, xx = np.mgrid[:H, :W]
    d = np.hypot(xx - 1000, yy - 660)
    img[d > DISH_R] = (70, 70, 70)                                    # outside the dish
    soft = np.clip((colony_r - d) / 12.0, 0, 1)[..., None]            # colony: pale, soft edge
    img = img * (1 - soft) + np.array((228, 232, 232), np.float32) * soft
    plug = np.clip((22 - d) / 4.0, 0, 1)[..., None]                   # dark inoculation plug
    img = img * (1 - plug) + np.array((70, 90, 100), np.float32) * plug
    img += rng.normal(0, 2.0, img.shape)
    cv2.imwrite(path, np.clip(img, 0, 255).astype(np.uint8))


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def plate(tmp_path):
    path = str(tmp_path / "plate.png")
    make_plate(path)
    return path


@pytest.fixture
def loaded(plate):
    image = core.load_image(plate)
    return image, core.lightness(image)


def circle_around(r_extra, shape=None, scale=SCALE):
    return core.Selection("circle", [1000 * scale, 660 * scale, (COLONY_R + r_extra) * scale])


# ----------------------------------------------------------------------------------------------- core
def test_loads_at_working_width(loaded):
    image, _ = loaded
    assert image.shape[1] == core.WORKING_WIDTH


def test_area_is_close_to_the_true_colony(loaded):
    image, light = loaded
    mask, clipped = core.segment(core.enhance(light, core.Params()),
                                 core.region_mask(circle_around(60), image.shape), core.Params())
    true_area = np.pi * (COLONY_R * SCALE) ** 2
    assert abs(np.count_nonzero(mask) - true_area) / true_area < 0.05
    assert not clipped


def test_area_does_not_depend_on_how_big_the_selection_is(loaded):
    """The old script ran CLAHE on the crop, so the area moved with the selection."""
    image, light = loaded
    params = core.Params()
    enhanced = core.enhance(light, params)
    areas = {np.count_nonzero(core.segment(enhanced, core.region_mask(circle_around(extra), image.shape), params)[0])
             for extra in (40, 80, 150, 220)}
    assert len(areas) == 1


def test_tight_selection_is_reported_as_clipped(loaded):
    image, light = loaded
    mask, clipped = core.segment(core.enhance(light, core.Params()),
                                 core.region_mask(circle_around(-60), image.shape), core.Params())
    assert clipped and np.count_nonzero(mask) > 0


@pytest.mark.parametrize("sel", [
    core.Selection("circle", [100, 100, 50]),
    core.Selection("rectangle", [10, 20, 200, 150]),
    core.Selection("polygon", [10, 10, 200, 20, 150, 180, 20, 120]),
    core.Selection("freehand", [10, 10, 200, 20, 150, 180]),
])
def test_selection_json_and_region(sel):
    again = core.Selection.from_json(sel.to_json())
    assert again.tool == sel.tool and again.is_valid()
    region = core.region_mask(again, (400, 400, 3))
    assert region.shape == (400, 400) and np.count_nonzero(region) > 100


def test_tiny_selections_are_invalid():
    assert not core.Selection("circle", [10, 10, 1]).is_valid()
    assert not core.Selection("rectangle", [10, 10, 11, 11]).is_valid()
    assert not core.Selection("polygon", [1, 1, 2, 2]).is_valid()


def test_dish_scale_follows_the_dish_diameter_setting(tmp_path):
    cal = core.Calibration(522.0, 1400, 934, (700, 467), "a.CR3")
    assert cal.mm_per_pixel(90.0) == pytest.approx(90.0 / 522.0)
    a90 = core.compute_metrics(48620, cal, 90.0)["area_mm2"]
    a86 = core.compute_metrics(48620, cal, 86.0)["area_mm2"]
    assert a86 / a90 == pytest.approx((86 / 90) ** 2)
    path = str(tmp_path / "cal.json")
    core.save_calibration(path, cal, 86.0)
    back, mm = core.load_calibration(path)
    assert mm == 86.0 and back.dish_px == 522.0 and back.center == (700, 467)


def test_the_old_calibration_file_still_loads(tmp_path):
    old = tmp_path / "old.json"                                           # what the first version wrote: one dish part
    old.write_text(json.dumps({"dish_diameter_mm": 90.0, "image_width": 1400, "image_height": 934,
                               "mm_per_pixel": 0.1724137931034483}))
    cal, mm = core.load_calibration(str(old))
    assert mm == 90.0 and cal.dish_px == pytest.approx(522.0, rel=1e-3) and (cal.width, cal.height) == (1400, 934)
    scales = core.load_scales(str(old))                                   # in the new reader: the 90 mm one is the lid
    assert scales.part == "lid" and scales.cals["lid"].dish_px == pytest.approx(522.0, rel=1e-3)
    assert scales.cals["base"].dish_px == 500.0 and scales.cals["base"].source == "default"      # the base keeps its default


def test_the_defaults_are_500_px_for_the_base_and_522_px_for_the_lid():
    scales = core.DishScales()
    assert (scales.cals["base"].dish_px, scales.mm["base"]) == (500.0, 86.0)
    assert (scales.cals["lid"].dish_px, scales.mm["lid"]) == (522.0, 90.0)
    assert all((c.width, c.height, c.source) == (1400, 933, "default") for c in scales.cals.values())
    assert scales.part == "base" and scales.cal.mm_per_pixel(scales.dish_mm) == pytest.approx(0.172)
    scales.select("lid")
    assert scales.cal.dish_px == 522.0 and scales.dish_mm == 90.0
    assert scales.cal.mm_per_pixel(scales.dish_mm) == pytest.approx(90.0 / 522.0)


def test_one_file_holds_both_dish_parts_and_which_one_is_selected(tmp_path):
    path = str(tmp_path / core.CALIBRATION_NAME)
    scales = core.DishScales()
    scales.set("base", core.Calibration(503.0, 1400, 933, (700, 450), "IMG_0001.JPG"), 86.0)
    scales.set("lid", core.Calibration(525.0, 1400, 933, (710, 460), "IMG_0002.JPG"), 90.5)
    scales.select("base")
    core.save_scales(path, scales)
    raw = json.load(open(path))
    assert set(raw) == {"dish_part", "base", "lid"} and raw["dish_part"] == "base"
    assert raw["lid"]["dish_diameter_px"] == 525.0 and raw["lid"]["dish_diameter_mm"] == 90.5
    assert raw["base"]["calibrated_on"] == "IMG_0001.JPG" and raw["lid"]["dish_part"] == "lid"
    back = core.load_scales(path)
    assert back.part == "base" and back.cals["base"].dish_px == 503.0 and back.cals["lid"].dish_px == 525.0
    assert back.mm == {"base": 86.0, "lid": 90.5} and back.cals["lid"].center == (710, 460)
    assert core.DishScales.from_json({"nonsense": 1}) is None and core.load_scales(str(tmp_path / "none.json")) is None


def test_a_file_with_only_one_part_keeps_the_default_of_the_other(tmp_path):
    path = str(tmp_path / "one.json")
    json.dump({"dish_part": "lid", "lid": {"dish_diameter_mm": 90.0, "image_width": 1400, "image_height": 933,
                                          "dish_diameter_px": 530.0}}, open(path, "w"))
    scales = core.load_scales(path)
    assert scales.part == "lid" and scales.cal.dish_px == 530.0 and scales.cals["base"].dish_px == 500.0


def test_scale_text_names_the_part_the_scale_and_where_it_came_from():
    cal, mm, source = core.find_calibration("")
    text = core.scale_text(cal, mm, "default")
    assert "(base)" in text and "0.1720 mm/px" in text and "86 mm = 500 px" in text and "default" in text
    assert "1400x933" in text


def test_calibration_only_applies_to_the_same_picture_size():
    cal = core.Calibration(500, 1400, 934)
    assert cal.applies_to((934, 1400, 3)) and not cal.applies_to((900, 1400, 3))


def test_csv_has_one_row_per_image_and_keeps_old_rows(tmp_path):
    path = str(tmp_path / "m.csv")
    old_header = core.CSV_FIELDS[:16]
    with open(path, "w", newline="") as fh:                                 # a file made by the old script
        w = csv.writer(fh)
        w.writerow(old_header)
        w.writerow(["2026-11-19 03:22:50", "IMG_0052.CR3", 48808] + [""] * 13)
    sel = core.Selection("circle", [10, 10, 5])
    m = core.compute_metrics(1000, core.Calibration(500, 100, 100), 90.0)
    core.upsert_row(path, core.make_row("IMG_0052.CR3", m, core.Params(), sel))
    core.upsert_row(path, core.make_row("other.CR3", m, core.Params(), sel))
    core.upsert_row(path, core.make_row("other.CR3", m, core.Params(l_thresh=150), sel))
    rows = core.read_rows(path)
    assert [r["image_file"] for r in rows] == ["IMG_0052.CR3", "other.CR3"]
    assert rows[0]["area_pixels"] == "1000" and rows[1]["l_threshold"] == "150"
    assert json.loads(rows[1]["selection"])["tool"] == "circle"


def test_list_images_is_recursive_and_natural(tmp_path):
    for name in ("IMG_10.jpg", "IMG_2.jpg", "sub/IMG_1.CR3", "notes.txt"):
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"x")
    assert core.list_images(str(tmp_path)) == ["IMG_2.jpg", "IMG_10.jpg", "sub/IMG_1.CR3"]
    assert core.list_images(str(tmp_path), recursive=False) == ["IMG_2.jpg", "IMG_10.jpg"]


def test_one_file_per_picture_prefers_png_then_jpg_then_raw(tmp_path):
    for name in ("IMG_0039.CR3", "IMG_0039.JPG", "IMG_0040.CR3", "IMG_0040.JPG", "IMG_0040.PNG", "IMG_0041.CR3",
                 "sub/IMG_0039.CR3"):
        p = tmp_path / name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"x")
    assert core.list_images(str(tmp_path)) == ["IMG_0039.JPG", "IMG_0040.PNG", "IMG_0041.CR3", "sub/IMG_0039.CR3"]
    assert len(core.list_images(str(tmp_path), one_per_name=False)) == 7


def test_save_outputs_writes_figure_mask_and_row(tmp_path, loaded):
    image, light = loaded
    params, sel = core.Params(), circle_around(60)
    mask, _ = core.segment(core.enhance(light, params), core.region_mask(sel, image.shape), params)
    cal = core.Calibration(1000.0, image.shape[1], image.shape[0])
    m = core.compute_metrics(int(np.count_nonzero(mask)), cal, 90.0)
    figure, mask_file = core.save_outputs(str(tmp_path / "out"), "plate 3/IMG_0052.CR3", image, mask, params, m, sel)
    assert os.path.basename(figure) == "plate 3_IMG_0052_measured.png" and os.path.isfile(mask_file)
    assert os.path.dirname(figure) == str(tmp_path / "out" / "images")
    assert os.path.dirname(mask_file) == str(tmp_path / "out" / "masks")
    assert core.read_saved_mask(str(tmp_path / "out"), "plate 3/IMG_0052.CR3").shape == mask.shape
    assert cv2.imread(mask_file, 0).shape == mask.shape
    assert len(core.read_rows(str(tmp_path / "out" / core.CSV_NAME))) == 1


# ----------------------------------------------------------------------------------------------- GUI
@pytest.fixture
def app(qapp, tmp_path, monkeypatch, plate):
    monkeypatch.setenv("FUNGUS_SETTINGS_DIR", str(tmp_path))
    monkeypatch.setenv("FUNGUS_PROJECT_DIR", str(tmp_path / "project"))     # never the real project folder
    (tmp_path / "project").mkdir()
    from apps.area_measure import main as ui
    from fungus import sam as _sam
    monkeypatch.setattr(_sam, "ready", lambda preferred="": (False, "SAM is not set up in the tests."))   # Threshold start
    parent = tmp_path / "pictures"
    parent.mkdir()
    for i in (1, 2):
        make_plate(str(parent / f"plate_{i}.png"), seed=i)
    win = ui.MainWindow()
    win.resize(1300, 900)
    win.show()
    qapp.processEvents()
    win.pictures, win.out = str(parent), str(tmp_path / "results")
    win._set_parent_dir(win.pictures)
    win._set_save_dir(win.out)
    assert win.wait_until_idle()
    yield win
    win.close()


def widget_point(win, x, y):
    p = win.view.to_widget(QPointF(x, y))
    return QPoint(int(round(p.x())), int(round(p.y())))


def drag_to(view, point):
    """A real mouse-move with the left button down (QTest.mouseMove does not deliver one offscreen)."""
    QApplication.sendEvent(view, QMouseEvent(QEvent.MouseMove, QPointF(point), Qt.NoButton, Qt.LeftButton,
                                             Qt.NoModifier))


def draw(win, tool, kind):
    """Draws a selection around the colony of the loaded plate (image coordinates, 1400-wide)."""
    win.tool_buttons[tool].click()
    cx, cy, r = 1000 * SCALE, 660 * SCALE, (COLONY_R + 70) * SCALE
    v = win.view
    if kind == "drag-circle":
        QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, widget_point(win, cx, cy))
        QTest.mouseMove(v, widget_point(win, cx + r / 2, cy))
        QTest.mouseMove(v, widget_point(win, cx + r, cy))
        QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, widget_point(win, cx + r, cy))
    elif kind == "drag-rect":
        QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, widget_point(win, cx - r, cy - r))
        QTest.mouseMove(v, widget_point(win, cx, cy))
        QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, widget_point(win, cx + r, cy + r))
    elif kind == "polygon":
        corners = [(cx - r, cy - r), (cx + r, cy - r), (cx + r, cy + r), (cx - r, cy + r)]
        for x, y in corners[:-1]:
            QTest.mouseClick(v, Qt.LeftButton, Qt.NoModifier, widget_point(win, x, y))
        QTest.mouseDClick(v, Qt.LeftButton, Qt.NoModifier, widget_point(win, *corners[-1]))
    elif kind == "freehand":
        ang = np.linspace(0, 2 * np.pi, 40)
        pts = [(cx + r * np.cos(a), cy + r * np.sin(a)) for a in ang]
        QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, widget_point(win, *pts[0]))
        for x, y in pts[1:]:
            drag_to(v, widget_point(win, x, y))
        QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, widget_point(win, *pts[-1]))
    assert win.wait_until_idle()


def pick(win, row=0):
    win.file_list.setCurrentRow(row)
    assert win.wait_until_idle()


def measure(win):
    win.measure()
    assert win.wait_until_idle()


def preview(win):
    win._update_preview()
    assert win.wait_until_idle()


def draw_dish(win, radius=DISH_R):
    win.calibrate_btn.click()
    QApplication.processEvents()                                     # the layout settles before we aim
    cx, cy, r = 1000 * SCALE, 660 * SCALE, radius * SCALE
    v = win.view
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, widget_point(win, cx, cy))
    QTest.mouseMove(v, widget_point(win, cx + r, cy))
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, widget_point(win, cx + r, cy))
    assert win.wait_until_idle()


def calibrate(win):
    draw_dish(win)
    win.accept_cal_btn.click()
    assert win.wait_until_idle()


def test_the_list_shows_every_image(app):
    assert app.file_list.count() == 2 and "2 image" in app.count_label.text()


def test_all_four_tools_make_a_selection_and_a_preview(app):
    pick(app)
    for tool, kind, name in (("circle", "drag-circle", "circle"), ("rectangle", "drag-rect", "rectangle"),
                             ("polygon", "polygon", "polygon"), ("freehand", "freehand", "freehand")):
        app._clear_selection()
        draw(app, tool, kind)
        assert app.selection is not None and app.selection.tool == name, tool
        preview(app)
        assert app._mask is not None and np.count_nonzero(app._mask) > 50000, tool
    assert "Preview" in app.result_label.text()


def test_the_same_colony_gives_the_same_area_with_every_tool(app):
    pick(app)
    areas = []
    for tool, kind in (("circle", "drag-circle"), ("rectangle", "drag-rect"), ("polygon", "polygon"),
                       ("freehand", "freehand")):
        draw(app, tool, kind)
        preview(app)
        areas.append(int(np.count_nonzero(app._mask)))
    assert max(areas) - min(areas) <= 2, areas


def test_calibrate_then_measure_saves_figures_csv_and_table(app):
    pick(app)
    calibrate(app)
    assert app.cal is not None and app.cal.dish_px == pytest.approx(2 * DISH_R * SCALE, rel=0.01)
    assert os.path.isfile(os.path.join(app.out, core.CALIBRATION_NAME))
    draw(app, "circle", "drag-circle")
    app.measure_btn.click()
    assert app.wait_until_idle()
    rows = core.read_rows(os.path.join(app.out, core.CSV_NAME))
    assert len(rows) == 1 and rows[0]["image_file"] == "plate_1.png" and float(rows[0]["area_cm2"]) > 5
    assert os.path.isfile(os.path.join(app.out, "images", "plate_1_measured.png"))
    assert os.path.isfile(os.path.join(app.out, "masks", "plate_1_mask.png"))
    assert not os.path.exists(os.path.join(app.out, "plate_1_mask.png"))          # nothing loose at the top level
    assert app.table.rowCount() == 1 and app.table.item(0, 0).text() == "plate_1.png"
    assert app.file_list.item(0).text().startswith("✓") and "Saved" in app.result_label.text()
    expected = np.pi * (COLONY_R * SCALE) ** 2 * (86.0 / (2 * DISH_R * SCALE)) ** 2 / 100
    assert float(rows[0]["area_cm2"]) == pytest.approx(expected, rel=0.06)


def test_measuring_again_replaces_the_row_and_a_second_image_adds_one(app):
    pick(app)
    calibrate(app)
    draw(app, "circle", "drag-circle")
    measure(app)
    measure(app)
    assert len(core.read_rows(os.path.join(app.out, core.CSV_NAME))) == 1
    pick(app, 1)
    draw(app, "rectangle", "drag-rect")
    measure(app)
    assert app.table.rowCount() == 2


def test_changing_the_dish_diameter_rescales_the_result(app):
    pick(app)
    calibrate(app)
    draw(app, "circle", "drag-circle")
    measure(app)
    a86 = float(core.read_rows(os.path.join(app.out, core.CSV_NAME))[0]["area_mm2"])      # the base is the default
    app.dish_spin.setValue(90.0)
    measure(app)
    a90 = float(core.read_rows(os.path.join(app.out, core.CSV_NAME))[0]["area_mm2"])
    assert a90 / a86 == pytest.approx((90 / 86) ** 2, rel=1e-3)
    assert core.load_scales(os.path.join(app.out, core.CALIBRATION_NAME)).dish_mm == 90.0


def test_a_clipped_selection_asks_before_saving(app, monkeypatch):
    pick(app)
    calibrate(app)
    app.tool_buttons["circle"].click()
    cx, cy, r = 1000 * SCALE, 660 * SCALE, (COLONY_R - 80) * SCALE
    v = app.view
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, widget_point(app, cx, cy))
    QTest.mouseMove(v, widget_point(app, cx + r, cy))
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, widget_point(app, cx + r, cy))
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[1]) or QMessageBox.No)
    measure(app)
    assert asked == ["Selection too small"]
    assert core.read_rows(os.path.join(app.out, core.CSV_NAME)) == []


def test_without_a_scale_it_asks_and_pixels_only_works(app, monkeypatch):
    pick(app)
    app.scales.set("base", core.Calibration(500.0, 1000, 700, None, "x"), 86.0)       # a scale for another picture size
    app.cal = app.scales.cal
    draw(app, "circle", "drag-circle")
    asked = []
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: asked.append(a[1]) or QMessageBox.Yes)
    measure(app)
    assert asked == ["No dish scale"]
    row = core.read_rows(os.path.join(app.out, core.CSV_NAME))[0]
    assert int(row["area_pixels"]) > 50000 and row["area_mm2"] == ""


def test_one_menu_item_opens_one_non_modal_window_with_every_setting(app):
    pick(app)
    assert app.act_settings.text() == "Threshold Settings"
    assert not app.settings.isVisible()
    app.act_settings.trigger()
    assert app.settings.isVisible() and not app.settings.isModal()
    for key in ("clahe", "l_thresh", "blur", "morph", "opacity"):
        assert key in app.settings.spins
    assert app.settings.color.count() == 4 and app.settings.outline and app.settings.exposure


def test_settings_window_changes_the_result_and_resets(app):
    pick(app)
    draw(app, "circle", "drag-circle")
    preview(app)
    before = int(np.count_nonzero(app._mask))
    app.act_settings.trigger()
    app.settings.spins["l_thresh"].setValue(235)
    preview(app)
    assert app.params.l_thresh == 235
    assert int(np.count_nonzero(app._mask)) < before
    app.settings.resetAll.emit()
    assert app.params.l_thresh == 172 and app.settings.spins["l_thresh"].value() == 172
    app.settings.spins["blur"].setValue(9)
    app.settings.spins["blur"].setValue(core.DEFAULTS.blur)
    assert app.params.blur == core.DEFAULTS.blur


def test_overlay_exposure_and_lightness_view(app):
    pick(app)
    app.settings.color.setCurrentText("Magenta")
    app.settings.outline.setChecked(True)
    assert app.params.color == "Magenta" and app.params.outline_only is True
    app.settings.exposure.setChecked(False)
    assert app.params.fixed_exposure is False
    assert app.wait_until_idle()                                     # the picture is read again on the loader thread
    assert app.image is not None
    app.lightness_btn.setChecked(True)
    assert app.wait_until_idle()
    app.settings.resetAll.emit()
    assert app.wait_until_idle()
    assert app.params.__dict__ == core.Params().__dict__
    app.lightness_btn.setChecked(False)
    assert app.wait_until_idle()


def test_calibration_needs_accept_and_only_then_writes_the_json(app):
    pick(app)
    cal_file = os.path.join(app.out, core.CALIBRATION_NAME)
    assert not app.accept_row.isVisible()
    draw_dish(app)
    assert app.accept_row.isVisible() and app.accept_cal_btn.isEnabled()
    assert app.cal.source == "default" and not os.path.exists(cal_file)          # drawn, not accepted yet
    draw_dish(app, DISH_R - 40)                                      # adjust by drawing again
    assert app._cal_candidate.data[2] == pytest.approx((DISH_R - 40) * SCALE, rel=0.01)
    app.accept_cal_btn.click()
    assert app.wait_until_idle()
    assert app.cal.source != "default" and os.path.isfile(cal_file) and not app.accept_row.isVisible()
    assert app.cal.dish_px == pytest.approx(2 * (DISH_R - 40) * SCALE, rel=0.01)


def test_enter_accepts_and_escape_cancels_the_calibration(app):
    pick(app)
    cal_file = os.path.join(app.out, core.CALIBRATION_NAME)
    draw_dish(app)
    QTest.keyClick(app.view, Qt.Key_Escape)
    assert app.cal.source == "default" and not os.path.exists(cal_file) and not app.accept_row.isVisible()
    draw_dish(app)
    QTest.keyClick(app.view, Qt.Key_Return)
    assert app.wait_until_idle()
    assert app.cal.source != "default" and os.path.isfile(cal_file)


def test_pictures_in_several_formats_are_listed_once(app, tmp_path):
    folder = tmp_path / "pictures"
    (folder / "plate_1.CR3").write_bytes(b"raw")
    (folder / "plate_1.JPG").write_bytes(b"jpg")
    app._populate_list()
    assert app.wait_until_idle()
    names = [app.file_list.item(i).data(Qt.UserRole) for i in range(app.file_list.count())]
    assert names.count("plate_1.png") == 1 and "plate_1.CR3" not in names and "plate_1.JPG" not in names
    app.dedupe_box.setChecked(False)
    assert app.wait_until_idle()
    names = [app.file_list.item(i).data(Qt.UserRole) for i in range(app.file_list.count())]
    assert "plate_1.CR3" in names and "plate_1.JPG" in names


def test_a_measured_image_comes_back_with_its_overlay(app):
    pick(app)
    calibrate(app)
    draw(app, "polygon", "polygon")
    measure(app)
    saved_area = int(np.count_nonzero(app._mask))
    pick(app, 1)
    assert app._mask is None and app.selection is None and app.view._layer is None
    pick(app, 0)                                                     # back to the measured one
    QTest.qWait(200)
    assert app.view._layer is not None and app._showing_saved
    assert int(np.count_nonzero(app._mask)) == saved_area
    assert app.selection is not None and app.selection.tool == "polygon"
    assert app.result_label.text().startswith("Saved") and "px" in app.result_label.text()
    app.settings.color.setCurrentText("Cyan")                        # re-colours, keeps the saved result
    QTest.qWait(200)
    assert app._showing_saved and int(np.count_nonzero(app._mask)) == saved_area
    app.settings.spins["l_thresh"].setValue(200)                     # a real setting change re-measures
    QTest.qWait(200)
    assert not app._showing_saved and int(np.count_nonzero(app._mask)) != saved_area


def test_saved_overlay_is_rebuilt_from_the_row_when_the_mask_file_is_gone(app):
    pick(app)
    calibrate(app)
    draw(app, "circle", "drag-circle")
    measure(app)
    saved_area = int(np.count_nonzero(app._mask))
    os.remove(os.path.join(app.out, "masks", "plate_1_mask.png"))
    app.settings.spins["l_thresh"].setValue(200)                     # current settings now differ
    pick(app, 1)
    pick(app, 0)
    QTest.qWait(200)
    assert int(np.count_nonzero(app._mask)) == saved_area
    assert "current settings differ" in app.result_label.text()


def test_dark_theme_and_the_table_is_on_the_right(app):
    from PyQt5.QtGui import QColor
    assert QApplication.palette().color(app.palette().Window).lightness() < 80
    middle_left = app.view.mapTo(app, QPoint(0, 0)).x()
    assert app.table.mapTo(app, QPoint(0, 0)).x() > middle_left + app.view.width() - 5
    assert app.file_list.mapTo(app, QPoint(0, 0)).x() < middle_left
    assert QColor(app.file_list.item(0).foreground().color()).lightness() > 150     # readable on the dark list


def test_settings_are_remembered_but_the_folders_start_empty_and_only_the_dialogs_open_there(app, qapp, monkeypatch):
    from apps.area_measure import main as ui
    app.settings.spins["blur"].setValue(7)
    app.dish_spin.setValue(87.5)
    app.close()
    again = ui.MainWindow()
    assert again.wait_until_idle()
    assert again.parent_dir == "" and again.save_dir == "" and again.file_list.count() == 0
    assert again.parent_edit.text() == "" and again.save_edit.text() == ""
    assert again.params.blur == 7 and again.dish_spin.value() == 87.5
    opened = []
    monkeypatch.setattr(ui.QFileDialog, "getExistingDirectory",
                        staticmethod(lambda parent, title, start="": opened.append(start) or ""))
    again._browse_parent()
    again._browse_save()
    assert opened[0] == os.path.normpath(app.pictures)
    assert opened[1] == os.path.normpath(app.out)                    # changing the dish setting wrote the file there
    assert again.parent_dir == "" and again.save_dir == ""
    again.close()


def test_a_wrong_file_does_not_crash(app, tmp_path):
    (tmp_path / "pictures" / "broken.png").write_bytes(b"not an image")
    app._populate_list()
    assert app.wait_until_idle()
    names = [app.file_list.item(i).data(Qt.UserRole) for i in range(app.file_list.count())]
    pick(app, names.index("broken.png"))
    assert app.image is None and "Cannot open" in app.result_label.text()


def test_polygon_backspace_and_escape(app):
    pick(app)
    app.tool_buttons["polygon"].click()
    v = app.view
    for x, y in ((100, 100), (300, 100), (300, 300)):
        QTest.mouseClick(v, Qt.LeftButton, Qt.NoModifier, widget_point(app, x, y))
    assert len(v._pts) == 3
    QTest.keyClick(v, Qt.Key_Backspace)
    assert len(v._pts) == 2
    QTest.keyClick(v, Qt.Key_Escape)
    assert v._pts == [] and app.selection is None


def test_masks_saved_the_old_way_are_still_found(tmp_path, loaded):
    image, _ = loaded
    mask = np.zeros(image.shape[:2], np.uint8)
    mask[100:200, 100:200] = 255
    ok, buf = cv2.imencode(".png", mask)
    buf.tofile(str(tmp_path / "a_mask.png"))                         # top-level, as the first version saved it
    assert core.read_saved_mask(str(tmp_path), "a.png").shape == mask.shape
    assert core.read_saved_mask(str(tmp_path), "missing.png") is None


def test_the_dish_ring_is_hidden_and_only_shows_when_checking(app):
    pick(app)
    assert app.check_dish_btn.isEnabled() and not app.view._dish_visible          # the default scale is there
    calibrate(app)
    assert app.check_dish_btn.isEnabled() and not app.view._dish_visible          # hidden right after Accept
    app.check_dish_btn.setChecked(True)
    assert app.view._dish_visible and "Drag the dashed ring" in app.hint_label.text() and "hold D" in app.hint_label.text()
    app.check_dish_btn.setChecked(False)
    assert not app.view._dish_visible and "Drag from one corner" in app.hint_label.text()


def test_dragging_the_ring_moves_only_the_ring(app):
    pick(app)
    calibrate(app)
    centre, radius = app.cal.center, app.cal.dish_px
    app.check_dish_btn.setChecked(True)
    v = app.view
    start = widget_point(app, centre[0], centre[1])
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, start)
    drag_to(v, start + QPoint(60, 30))
    drag_to(v, start + QPoint(90, 45))
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, start + QPoint(90, 45))
    assert v._dish_off.x() > 10 and v._dish_off.y() > 5
    assert app.selection is None                                      # nothing was drawn
    assert app.cal.center == centre and app.cal.dish_px == radius     # the calibration itself is untouched
    app.check_dish_btn.setChecked(False)
    app.check_dish_btn.setChecked(True)
    assert v._dish_off.x() == 0 and v._dish_off.y() == 0              # opens again on the saved position


def test_the_ring_hides_itself_on_tool_image_escape_and_recalibration(app):
    pick(app)
    calibrate(app)
    for how in ("tool", "image", "escape", "calibrate"):
        app.check_dish_btn.setChecked(True)
        assert app.view._dish_visible
        if how == "tool":
            app.tool_buttons["rectangle"].click()
        elif how == "image":
            pick(app, 1)
            assert not app.check_dish_btn.isEnabled() or not app.check_dish_btn.isChecked()
        elif how == "escape":
            QTest.keyClick(app.view, Qt.Key_Escape)
        else:
            app.calibrate_btn.click()
            assert not app.check_dish_btn.isEnabled()
            QTest.keyClick(app.view, Qt.Key_Escape)
        assert not app.check_dish_btn.isChecked() and not app.view._dish_visible, how
        if how == "image":
            pick(app, 0)


def test_the_mouse_is_a_cross_hair_over_the_picture(app):
    v = app.view
    assert v.cursor().shape() == Qt.ArrowCursor                         # no picture yet
    pick(app)
    assert v.cursor().shape() == Qt.CrossCursor
    for tool in ("rectangle", "polygon", "freehand", "circle"):
        app.tool_buttons[tool].click()
        assert v.cursor().shape() == Qt.CrossCursor, tool
    calibrate(app)
    assert v.cursor().shape() == Qt.CrossCursor
    app.check_dish_btn.setChecked(True)
    assert v.cursor().shape() == Qt.SizeAllCursor                       # dragging the ring
    app.check_dish_btn.setChecked(False)
    assert v.cursor().shape() == Qt.CrossCursor
    QTest.mousePress(v, Qt.LeftButton, Qt.ControlModifier, QPoint(200, 200))
    assert v.cursor().shape() == Qt.ClosedHandCursor                    # panning
    QTest.mouseRelease(v, Qt.LeftButton, Qt.ControlModifier, QPoint(200, 200))
    assert v.cursor().shape() == Qt.CrossCursor


# ----------------------------------------------------------------------------------------------- threads
def test_loading_previewing_saving_scanning_and_preloading_run_on_six_different_threads(app):
    import threading
    pick(app)                                                        # load + scan + restore
    calibrate(app)                                                   # calibration file written by the saver
    draw(app, "circle", "drag-circle")                               # live preview
    measure(app)                                                     # measure + figures + CSV
    main = threading.get_ident()
    threads = {w.name: w.last_thread for w in app._all_workers()}
    assert set(threads) == {"loader", "preview", "saver", "scanner", "preloader", "sam"}   # sam stays idle here
    assert threads["loader"] is None or threads["loader"] != main          # a cached picture needs no loader job
    ran = {k: v for k, v in threads.items() if v is not None}
    assert {"preview", "saver", "scanner", "preloader"} <= set(ran), threads
    assert main not in ran.values(), "slow work ran on the window thread"
    assert len(set(ran.values())) == len(ran), f"workers share a thread: {threads}"


def test_the_window_stays_responsive_while_a_picture_loads(app, monkeypatch):
    import time
    from PyQt5.QtCore import QTimer
    real = core.load_image
    monkeypatch.setattr(core, "load_image", lambda *a, **k: (time.sleep(0.6), real(*a, **k))[1])
    app._cache.clear()
    ticks = []
    timer = QTimer()
    timer.timeout.connect(lambda: ticks.append(1))
    timer.start(20)
    started = time.monotonic()
    app.file_list.setCurrentRow(0)
    assert time.monotonic() - started < 0.25                         # the click did not wait for the file
    assert app.image is None and "Loading" in app.statusBar().currentMessage()
    app.wait_until_idle()
    timer.stop()
    assert len(ticks) >= 10, "the event loop was blocked while loading"
    assert app.image is not None


def test_choosing_another_picture_while_one_loads_shows_only_the_last_choice(app, monkeypatch):
    import time
    real = core.load_image
    monkeypatch.setattr(core, "load_image", lambda p, *a, **k: (time.sleep(0.5 if "plate_1" in p else 0.05),
                                                                real(p, *a, **k))[1])
    app._cache.clear()
    app.file_list.setCurrentRow(0)                                   # slow one
    app.file_list.setCurrentRow(1)                                   # quick one, chosen right after
    assert app.wait_until_idle()
    assert app.rel == "plate_2.png" and app.image is not None


def test_measuring_and_saving_do_not_freeze_the_window(app, monkeypatch):
    import time
    pick(app)
    calibrate(app)
    draw(app, "circle", "drag-circle")
    real = core.save_outputs
    monkeypatch.setattr(core, "save_outputs", lambda *a, **k: (time.sleep(0.6), real(*a, **k))[1])
    started = time.monotonic()
    app.measure()
    assert time.monotonic() - started < 0.3                          # returns at once
    assert not app.measure_btn.isEnabled()                           # and guards against a second click
    app.measure()                                                    # ignored while busy
    assert app.wait_until_idle(5000)
    assert app.measure_btn.isEnabled()
    assert len(core.read_rows(os.path.join(app.out, core.CSV_NAME))) == 1


def test_a_slow_preview_does_not_block_and_only_the_newest_result_is_shown(app, monkeypatch):
    import time
    pick(app)
    real = core.segment
    monkeypatch.setattr(core, "segment", lambda *a, **k: (time.sleep(0.4), real(*a, **k))[1])
    draw(app, "circle", "drag-circle")                               # waits for the slow preview to finish
    first = int(np.count_nonzero(app._mask))
    started = time.monotonic()
    draw_selection = core.Selection("rectangle", [300, 150, 1100, 800])
    app._on_shape_done(draw_selection)
    app._preview_timer.stop()
    app._update_preview()
    assert time.monotonic() - started < 0.2                          # the window did not wait for it
    app.view.set_selection(None)
    app.selection = core.Selection("rectangle", [350, 160, 1050, 790])   # changes again before the result arrives
    app._update_preview()
    assert app.wait_until_idle()
    assert app._mask is not None and app.selection.data[0] == 350    # the older rectangle's result was dropped
    assert first > 0


def test_a_failed_background_job_is_reported_not_swallowed(app, monkeypatch):
    def boom(*a, **k):
        raise PermissionError("locked")
    pick(app)
    calibrate(app)
    draw(app, "circle", "drag-circle")
    monkeypatch.setattr(core, "save_outputs", boom)
    seen = []
    monkeypatch.setattr(QMessageBox, "critical", lambda *a, **k: seen.append(a[1]))
    measure(app)
    assert seen == ["Cannot write the CSV"] and app.measure_btn.isEnabled()


# ----------------------------------------------------------------------------------------------- layout, preload
def test_the_layout_after_the_latest_request(app):
    assert app.tool_group.buttons()[0].text() == "Rectangle (R)" and app.tool_buttons["rectangle"].isChecked()
    assert app.view._tool == "rectangle" and app.hint_label.text().startswith("Drag from one corner")
    assert [b.text() for b in app.tool_group.buttons()] == ["Rectangle (R)", "Circle (C)", "Polygon (P)", "Freehand (B)",
                                                            "Pan (H)"]
    assert not hasattr(app, "summary_label")                          # the default values are no longer printed
    titles = [app.table.horizontalHeaderItem(i).text() for i in range(app.table.columnCount())]
    assert "L thr." not in titles and "Measured" not in titles and len(titles) == 6
    top = lambda w: w.mapTo(app, QPoint(0, 0))
    for name in ("tools_btn", "settings_btn", "dish_btn", "formulas_btn"):    # all are in the Tools menu
        assert not hasattr(app, name)
    assert not app.hint_label.isVisible() and top(app.result_label).y() < top(app.view).y()    # the result line is on top
    assert top(app.measure_btn).y() > top(app.view).y() + app.view.height() - 2                    # under the picture
    centre_button = top(app.measure_btn).x() + app.measure_btn.width() / 2
    centre_view = top(app.view).x() + app.view.width() / 2
    assert abs(centre_button - centre_view) < 12                                                    # in the middle


def test_the_whole_folder_is_loaded_in_the_background_so_clicks_are_instant(app):
    assert len(app._cache) == 2 and "all loaded" in app.count_label.text()
    app.file_list.setCurrentRow(1)                                    # no waiting: it must already be there
    assert app.image is not None and app.rel == "plate_2.png"
    assert app.view._placeholder == "" and "Loading" not in app.statusBar().currentMessage()
    app.file_list.setCurrentRow(0)
    assert app.image is not None and app.rel == "plate_1.png"


def test_a_new_parent_folder_is_loaded_in_full(app, tmp_path):
    other = tmp_path / "second"
    other.mkdir()
    for i in (1, 2, 3):
        make_plate(str(other / f"b_{i}.png"), seed=10 + i)
    app._set_parent_dir(str(other))
    assert app.wait_until_idle()
    assert len(app._cache) == 3 and "3 image(s)" in app.count_label.text() and "all loaded" in app.count_label.text()
    assert all(k[0].startswith(str(other)) for k in app._cache)       # nothing left over from the old folder


def test_progress_is_shown_while_the_folder_loads(app, tmp_path, monkeypatch):
    import time
    other = tmp_path / "third"
    other.mkdir()
    for i in (1, 2, 3):
        make_plate(str(other / f"c_{i}.png"), seed=20 + i)
    real = core.load_image
    monkeypatch.setattr(core, "load_image", lambda *a, **k: (time.sleep(0.25), real(*a, **k))[1])
    app._set_parent_dir(str(other))
    seen = set()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and "all loaded" not in app.count_label.text():
        QApplication.processEvents()
        seen.add(app.count_label.text())
        time.sleep(0.01)
    assert any("/3 loaded" in t for t in seen), seen
    assert "3 image(s)  \u00b7  all loaded" == app.count_label.text()


def test_the_memory_limit_stops_the_preload_but_clicks_still_load(app, tmp_path, monkeypatch):
    from apps.area_measure import main as ui
    other = tmp_path / "fourth"
    other.mkdir()
    for i in (1, 2, 3, 4):
        make_plate(str(other / f"d_{i}.png"), seed=30 + i)
    monkeypatch.setattr(ui, "CACHE_BUDGET", 9_000_000)                # room for about one picture
    app._set_parent_dir(str(other))
    assert app.wait_until_idle()
    assert len(app._cache) < 4 and "memory limit" in app.count_label.text()
    names = app._list_names()
    missing = next(i for i, n in enumerate(names) if app._cache_key(n) not in app._cache)
    pick(app, missing)                                               # still opens, read on demand
    assert app.image is not None and app.rel == names[missing]


def test_the_exposure_setting_does_not_reload_pictures_that_are_not_raw(app, monkeypatch):
    pick(app)
    calls = []
    real = core.load_image
    monkeypatch.setattr(core, "load_image", lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    before = dict(app._cache)
    app.settings.exposure.setChecked(False)
    assert app.wait_until_idle()
    assert calls == [] and set(app._cache) == set(before) and app.image is not None
    app.settings.exposure.setChecked(True)
    assert app.wait_until_idle()
    assert calls == []


def test_each_picture_of_a_new_folder_is_read_exactly_once(app, tmp_path, monkeypatch):
    import time
    other = tmp_path / "fifth"
    other.mkdir()
    for i in (1, 2, 3):
        make_plate(str(other / f"e_{i}.png"), seed=40 + i)
    calls = []
    real = core.load_image
    monkeypatch.setattr(core, "load_image", lambda p, *a, **k: (calls.append(os.path.basename(p)), time.sleep(0.2),
                                                                real(p, *a, **k))[2])
    app._set_parent_dir(str(other))
    assert app.wait_until_idle()
    assert app.image is None and sorted(calls) == ["e_1.png", "e_2.png", "e_3.png"]   # each read exactly once


# ----------------------------------------------------------------------------------------------- figure text
def test_the_figure_shows_the_diameter_instead_of_the_dish_percentage():
    m = core.compute_metrics(49743, core.Calibration(784.0, 1400, 933), 90.0)
    text = core.footer_text(m)
    assert text.startswith("Area: 49,743 px")
    assert "Diameter: " in text and "dish" not in text and "%" not in text
    assert f"{m['equiv_diam_mm']:.1f} mm" in text                    # the same number as the table column
    assert core.footer_text(core.compute_metrics(1000, None, None)) == "Area: 1,000 px"


@pytest.mark.parametrize("width", [150, 230, 300, 600])
def test_the_figure_text_is_never_cut_off(width):
    crop = np.full((120, width, 3), 120, np.uint8)
    m = core.compute_metrics(49743, core.Calibration(784.0, 1400, 933), 90.0)
    figure = core.build_comparison(crop, crop.copy(), core.footer_text(m))
    footer_rows = figure[120 + 36:, :]
    assert footer_rows.shape[0] in (36, 62)
    assert footer_rows[:, :4].max() == 30 and footer_rows[:, -4:].max() == 30     # nothing touches either edge
    assert footer_rows.max() > 200                                                # and the text is there
    assert figure[:36, -4:].max() == 30


def test_the_right_table_is_wide_enough_to_show_every_column(app, monkeypatch):
    """No horizontal scrolling, and the last column is fully inside the visible table."""
    class Wide:                                               # the offscreen "monitor" is only 800 px wide
        def availableGeometry(self):
            return QRect(0, 0, 3000, 1200)
    monkeypatch.setattr(app, "screen", lambda: Wide())
    app.show()
    assert app.wait_until_idle()                              # let the start-up table refresh finish first
    rows = [{"image_file": "IMG_0048_with_a_rather_long_name.png", "area_pixels": "49743", "area_mm2": "1385.7",
             "area_cm2": "13.86", "dish_coverage_pct": "21.8", "equiv_diameter_mm": "42.0"}]
    app._fill_table(rows)
    QApplication.processEvents()
    table = app.table
    last = table.columnCount() - 1
    right_edge = table.columnViewportPosition(last) + table.columnWidth(last)
    assert table.horizontalScrollBar().maximum() == 0
    assert right_edge <= table.viewport().width()


# ----------------------------------------------------------------------------------------------- calibration sources
def test_the_project_folder_calibration_wins_and_the_save_folder_is_the_fallback(tmp_path, monkeypatch):
    project, save = tmp_path / "project", tmp_path / "save"
    project.mkdir()
    save.mkdir()
    monkeypatch.setenv("FUNGUS_PROJECT_DIR", str(project))
    cal, mm, source = core.find_calibration(str(save))                     # no file anywhere: the defaults
    assert (cal.dish_px, mm, source) == (500.0, 86.0, "default")
    core.save_calibration(str(save / core.CALIBRATION_NAME), core.Calibration(700.0, 1400, 933, None, "s", "base"), 86.0)
    cal, mm, source = core.find_calibration(str(save))
    assert (cal.dish_px, mm, source) == (700.0, 86.0, "save")
    core.save_calibration(str(project / core.CALIBRATION_NAME), core.Calibration(800.0, 1400, 933, None, "p", "lid"), 90.0)
    cal, mm, source = core.find_calibration(str(save))
    assert (cal.dish_px, mm, cal.part, source) == (800.0, 90.0, "lid", "project")
    assert core.find_calibration("")[2] == "project"                       # no Save folder needed


def test_choosing_a_save_folder_loads_the_project_calibration_and_copies_it_there(app, tmp_path):
    core.save_calibration(core.project_calibration_path(), core.Calibration(777.0, 1400, 933, None, "x", "base"), 86.0)
    other = tmp_path / "another_results"
    other.mkdir()
    core.save_calibration(str(other / core.CALIBRATION_NAME), core.Calibration(555.0, 1400, 933, None, "y", "base"), 86.0)
    app._set_save_dir(str(other))
    assert app.wait_until_idle()
    assert app.cal.dish_px == 777.0                                          # the project file, not the Save folder's own
    assert app.dish_spin.value() == 86.0 and app._part() == "base"


def test_a_save_folder_without_a_file_gets_a_copy_of_the_project_calibration(app, tmp_path):
    core.save_calibration(core.project_calibration_path(), core.Calibration(777.0, 1400, 933, None, "x", "lid"), 90.0)
    fresh = tmp_path / "fresh_results"
    app._set_save_dir(str(fresh))
    assert app.wait_until_idle()
    assert app._part() == "lid" and app.dish_spin.value() == 90.0
    copy = core.load_scales(str(fresh / core.CALIBRATION_NAME))
    assert copy is not None and copy.part == "lid" and copy.cals["lid"].dish_px == 777.0
    assert copy.cals["base"].dish_px == 500.0                                 # both parts are in the one file


def test_accepting_a_calibration_writes_the_project_folder_and_the_save_folder(app):
    pick(app)
    calibrate(app)
    assert app.wait_until_idle()
    here, there = core.load_scales(core.project_calibration_path()), \
        core.load_scales(os.path.join(app.out, core.CALIBRATION_NAME))
    assert here is not None and there is not None and here.cal.dish_px == there.cal.dish_px
    assert here.part == "base" and here.dish_mm == 86.0 and here.cals["lid"].dish_px == 522.0


def test_the_base_is_86_mm_and_the_lid_90_mm(app):
    assert app._part() == "base" and app.dish_spin.value() == 86.0
    app.dish_part_box.setCurrentIndex(app.dish_part_box.findData("lid"))
    assert app.dish_spin.value() == 90.0
    app.dish_spin.setValue(89.5)                                            # each part remembers its own value
    app.dish_part_box.setCurrentIndex(app.dish_part_box.findData("base"))
    assert app.dish_spin.value() == 86.0
    app.dish_part_box.setCurrentIndex(app.dish_part_box.findData("lid"))
    assert app.dish_spin.value() == 89.5


def test_the_chosen_part_is_stored_with_the_calibration(app):
    app.dish_part_box.setCurrentIndex(app.dish_part_box.findData("lid"))
    pick(app)
    calibrate(app)
    assert app.wait_until_idle()
    assert app.cal.part == "lid"
    saved = core.load_scales(os.path.join(app.out, core.CALIBRATION_NAME))
    assert saved.part == "lid" and saved.cal.part == "lid" and saved.cals["base"].dish_px == 500.0


# ----------------------------------------------------------------------------------------------- renaming
def test_renaming_moves_the_picture_its_raw_partner_and_the_saved_results(tmp_path):
    pics, save = tmp_path / "pics", tmp_path / "save"
    (pics / "sub").mkdir(parents=True)
    (save / "masks").mkdir(parents=True)
    (save / "images").mkdir()
    for name in ("sub/IMG_1.png", "sub/IMG_1.CR3", "sub/IMG_2.png"):
        (pics / name).write_bytes(b"x")
    (save / "masks" / "sub_IMG_1_mask.png").write_bytes(b"m")
    (save / "images" / "sub_IMG_1_comparison.png").write_bytes(b"c")              # an older save
    (save / "images" / "sub_IMG_1_measured.png").write_bytes(b"c")
    core.upsert_row(str(save / core.CSV_NAME), {"image_file": "sub/IMG_1.png", "area_pixels": 5})
    core.upsert_row(str(save / core.CSV_NAME), {"image_file": "sub/IMG_2.png", "area_pixels": 6})

    pairs, note = core.rename_picture(str(pics), "sub/IMG_1.png", "colony A", str(save))
    assert note == "" and dict(pairs) == {"sub/IMG_1.CR3": "sub/colony A.CR3", "sub/IMG_1.png": "sub/colony A.png"}
    assert sorted(os.listdir(pics / "sub")) == ["IMG_2.png", "colony A.CR3", "colony A.png"]
    assert (save / "masks" / "sub_colony A_mask.png").is_file() and not (save / "masks" / "sub_IMG_1_mask.png").exists()
    assert (save / "images" / "sub_colony A_comparison.png").is_file() and (save / "images" / "sub_colony A_measured.png").is_file()
    assert [r["image_file"] for r in core.read_rows(str(save / core.CSV_NAME))] == ["sub/colony A.png", "sub/IMG_2.png"]


def test_renaming_refuses_bad_or_taken_names_and_changes_nothing(tmp_path):
    for name in ("a.png", "b.png", "a.CR3"):
        (tmp_path / name).write_bytes(b"x")
    for bad in ("", "  ", "x/y", 'q?"', "end."):
        with pytest.raises(ValueError):
            core.rename_picture(str(tmp_path), "a.png", bad)
    with pytest.raises(FileExistsError):
        core.rename_picture(str(tmp_path), "a.png", "b")
    assert sorted(os.listdir(tmp_path)) == ["a.CR3", "a.png", "b.png"]
    core.rename_picture(str(tmp_path), "a.png", "A")                         # only the capitals change
    assert sorted(os.listdir(tmp_path)) == ["A.CR3", "A.png", "b.png"]


def test_renaming_in_the_window_updates_the_list_table_and_keeps_the_picture(app):
    pick(app)
    calibrate(app)
    draw(app, "circle", "drag-circle")
    measure(app)
    assert app.rename_picture("plate_1.png", "colony_one") == ""
    assert app.wait_until_idle()
    names = [app.file_list.item(i).data(Qt.UserRole) for i in range(app.file_list.count())]
    assert names == ["colony_one.png", "plate_2.png"]
    assert app.rel == "colony_one.png" and app.image is not None            # still on screen, no reload needed
    assert app.table.item(0, 0).text() == "colony_one.png"
    assert app.file_list.item(0).text().startswith("✓")
    assert os.path.isfile(os.path.join(app.pictures, "colony_one.png"))
    assert os.path.isfile(os.path.join(app.out, "masks", "colony_one_mask.png"))
    assert "already exists" in app.rename_picture("colony_one.png", "plate_2")


# ----------------------------------------------------------------------------------------------- saved figure layout
def test_the_saved_figure_has_the_picture_on_the_left_and_three_views_on_the_right(tmp_path, loaded):
    image, light = loaded
    params, sel = core.Params(), circle_around(60)
    mask, _ = core.segment(core.enhance(light, params), core.region_mask(sel, image.shape), params)
    m = core.compute_metrics(int(np.count_nonzero(mask)), core.Calibration(1000.0, image.shape[1], image.shape[0]), 90.0)
    path, _ = core.save_outputs(str(tmp_path / "out"), "IMG_8080.JPG", image, mask, params, m, sel)
    figure = cv2.imread(path)
    x1, y1, x2, y2 = core.mask_bbox(mask)
    h, w = y2 - y1, x2 - x1
    col_w = max(w, 220)
    assert figure.shape[0] >= 3 * (30 + h) + 2 * 6                       # three tiles stacked
    right = figure[:, figure.shape[1] - col_w:]
    # the three tiles, from the top: photo, lightness (grey: all channels equal), overlay
    tile = lambda i: right[i * (30 + h + 6) + 30: i * (30 + h + 6) + 30 + h, (col_w - w) // 2:(col_w - w) // 2 + w]
    assert np.array_equal(tile(0), image[y1:y2, x1:x2])
    assert np.array_equal(tile(1)[:, :, 0], tile(1)[:, :, 1])
    assert np.array_equal(tile(1)[:, :, 0], core.enhance(light, params)[y1:y2, x1:x2])
    assert not np.array_equal(tile(2), tile(0))                          # the overlay is drawn on it
    left = figure[30:3 * (30 + h) + 2 * 6, :figure.shape[1] - col_w - 8]
    assert left.max() > 100 and figure[:30, :figure.shape[1] - col_w - 8].max() > 200            # the whole picture and its file name


@pytest.mark.parametrize("size", [(40, 30), (200, 150), (700, 700)])
def test_the_report_figure_fits_any_crop_size(size):
    original = np.full((933, 1400, 3), 90, np.uint8)
    crop = np.full((size[1], size[0], 3), 120, np.uint8)
    figure = core.build_report(original, "IMG_8080.JPG", crop, crop.copy(), crop.copy(),
                               "Area: 49,743 px | 1,385.7 mm^2 | 13.86 cm^2 | Diameter: 42.0 mm")
    assert figure.shape[0] >= 3 * (30 + size[1])
    for i in range(3):                                                    # no title touches the right edge
        assert figure[i * (30 + size[1] + 6):i * (30 + size[1] + 6) + 30, -4:].max() == 30
    assert figure[:30, :1].max() == 30 and figure[-36:, :4].max() == 30 and figure[-36:, -4:].max() == 30


# ----------------------------------------------------------------------------------------------- resizing the dish circle
def ring_point(win, angle_deg=0.0, extra=0.0):
    """A point on the circle that is waiting for Accept (or the check ring), ``extra`` image pixels further out."""
    cx, cy, r = win.view._ring()
    a = np.radians(angle_deg)
    return widget_point(win, cx + (r + extra) * np.cos(a), cy + (r + extra) * np.sin(a))


def move_to(view, point, buttons=Qt.NoButton):
    QApplication.sendEvent(view, QMouseEvent(QEvent.MouseMove, QPointF(point), Qt.NoButton, buttons, Qt.NoModifier))


def test_dragging_the_edge_of_the_drawn_circle_changes_its_diameter(app):
    pick(app)
    draw_dish(app)
    before = app._cal_candidate.data[2]
    v = app.view
    start, mid, end = ring_point(app), ring_point(app, 0, 20), ring_point(app, 0, 40)     # aimed before it moves
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, start)
    drag_to(v, mid)
    drag_to(v, end)
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, end)
    assert app._cal_candidate.data[2] == pytest.approx(before + 40, abs=2)
    assert app._cal_candidate.data[:2] == pytest.approx([1000 * SCALE, 660 * SCALE], abs=1.5)      # the centre stays
    assert app.accept_cal_btn.isEnabled() and "Fine-tune" in app.result_label.text()


def test_the_accepted_ring_can_be_resized_and_saved(app):
    pick(app)
    calibrate(app)
    old = app.cal.dish_px
    app.check_dish_btn.setChecked(True)
    v = app.view
    start, end = ring_point(app, 90), ring_point(app, 90, -15)
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, start)
    drag_to(v, end)
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, end)
    assert app._calibrating and app.accept_row.isVisible()                # it turned into a circle to Accept
    assert app._cal_candidate.data[2] * 2 == pytest.approx(old - 30, abs=2)
    assert app.cal.dish_px == old                                         # nothing saved yet
    app.accept_cal_btn.click()
    assert app.wait_until_idle()
    assert app.cal.dish_px == pytest.approx(old - 30, abs=2)
    assert core.load_scales(os.path.join(app.out, core.CALIBRATION_NAME)).cal.dish_px == pytest.approx(old - 30, abs=2)


def test_holding_d_makes_the_circle_follow_the_mouse_until_it_is_set(app):
    pick(app)
    draw_dish(app)
    v = app.view
    QTest.keyPress(v, Qt.Key_D)
    target = ring_point(app, 30, 55)
    move_to(v, target)
    r = v._ring()[2]
    assert r == pytest.approx(DISH_R * SCALE + 55, abs=3)                 # live, before anything is set
    assert app._cal_candidate.data[2] == pytest.approx(DISH_R * SCALE, abs=2)    # the window is told only when it is set
    QTest.keyRelease(v, Qt.Key_D)
    assert app._cal_candidate.data[2] == pytest.approx(DISH_R * SCALE + 55, abs=3)
    move_to(v, ring_point(app, 0, 300))                                   # D is up: moving no longer changes it
    assert app._cal_candidate.data[2] == pytest.approx(DISH_R * SCALE + 55, abs=3)


def test_a_click_while_holding_d_sets_the_size(app):
    pick(app)
    draw_dish(app)
    v = app.view
    QTest.keyPress(v, Qt.Key_D)
    move_to(v, ring_point(app, 200, -40))
    QTest.mouseClick(v, Qt.LeftButton, Qt.NoModifier, ring_point(app, 200, -40))
    assert app._cal_candidate.data[2] == pytest.approx(DISH_R * SCALE - 40, abs=3)
    move_to(v, ring_point(app, 0, 100))
    QTest.keyRelease(v, Qt.Key_D)
    assert app._cal_candidate.data[2] == pytest.approx(DISH_R * SCALE - 40, abs=3)


def test_holding_plus_and_minus_grows_and_shrinks_the_circle(app):
    pick(app)
    draw_dish(app)
    v, r0 = app.view, app._cal_candidate.data[2]
    for _ in range(6):
        QTest.keyClick(v, Qt.Key_Plus)
    assert app._cal_candidate.data[2] == pytest.approx(r0 + 3.0)
    QTest.keyClick(v, Qt.Key_Minus, Qt.ShiftModifier)                       # Shift = five times the step
    assert app._cal_candidate.data[2] == pytest.approx(r0 + 0.5)
    QTest.keyPress(v, Qt.Key_Up)                                            # held down: nothing is told until released
    QTest.keyPress(v, Qt.Key_Up)
    assert app._cal_candidate.data[2] == pytest.approx(r0 + 0.5)
    QTest.keyRelease(v, Qt.Key_Up)
    assert app._cal_candidate.data[2] == pytest.approx(r0 + 1.5)


def test_right_clicking_the_circle_asks_for_a_size_and_outside_it_does_nothing(app, monkeypatch):
    from apps.area_measure import main as ui
    pick(app)
    draw_dish(app)
    v, asked = app.view, []
    answer = {"value": (777.0, True)}
    monkeypatch.setattr(ui.QInputDialog, "getDouble",
                        staticmethod(lambda *a, **k: (asked.append(a[3]), answer["value"])[1]))   # a[3] = the shown value
    QTest.mouseClick(v, Qt.RightButton, Qt.NoModifier, widget_point(app, 1000 * SCALE, 660 * SCALE))
    assert asked == [pytest.approx(2 * DISH_R * SCALE, abs=4)]                     # the dialog starts at the current size
    assert app._cal_candidate.data[2] == pytest.approx(388.5)               # and the typed value is applied
    answer["value"] = (500.0, False)                                        # Cancel changes nothing
    QTest.mouseClick(v, Qt.RightButton, Qt.NoModifier, widget_point(app, 1000 * SCALE, 660 * SCALE))
    assert len(asked) == 2 and app._cal_candidate.data[2] == pytest.approx(388.5)
    QTest.mouseClick(v, Qt.RightButton, Qt.NoModifier, ring_point(app, 0, 500))
    assert len(asked) == 2                                                  # outside the circle: no dialog
    v.set_ring_diameter(900.0)                                              # what the typed value does
    assert app._cal_candidate.data[2] == pytest.approx(450.0)
    v.set_ring_diameter(-5.0)                                               # nonsense is ignored
    assert app._cal_candidate.data[2] == pytest.approx(450.0)


def test_a_right_click_on_the_accepted_ring_can_also_resize_it(app):
    pick(app)
    calibrate(app)
    app.check_dish_btn.setChecked(True)
    app.view.set_ring_diameter(app.cal.dish_px + 24)
    assert app._calibrating and app._cal_candidate.data[2] * 2 == pytest.approx(app.cal.dish_px + 24)


# ----------------------------------------------------------------------------------------------- the Pan tool
def test_the_pan_tool_moves_the_picture_and_draws_nothing(app):
    pick(app)
    v = app.view
    app.tool_buttons["pan"].click()
    assert v._tool == "pan" and v.cursor().shape() == Qt.OpenHandCursor and "Drag to move the picture" in app.hint_label.text()
    start = QPoint(200, 200)
    before = QPointF(v._pan)
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, start)
    drag_to(v, start + QPoint(40, 25))
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, start + QPoint(40, 25))
    assert v._pan.x() - before.x() == pytest.approx(40) and v._pan.y() - before.y() == pytest.approx(25)
    assert app.selection is None and not v._drawing


def test_pan_during_calibration_keeps_the_circle_and_can_still_resize_and_move_it(app):
    pick(app)
    draw_dish(app)
    v = app.view
    r0, c0 = app._cal_candidate.data[2], list(app._cal_candidate.data[:2])
    app.tool_buttons["pan"].click()
    assert app._calibrating and app._cal_candidate is not None and v._tool == "pan"      # not cancelled
    assert "PAN" in app.hint_label.text()
    # dragging empty picture pans it ...
    pan0 = QPointF(v._pan)
    far = QPoint(40, 40)
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, far)
    drag_to(v, far + QPoint(30, 10))
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, far + QPoint(30, 10))
    assert v._pan.x() - pan0.x() == pytest.approx(30) and app._cal_candidate.data[2] == pytest.approx(r0)
    # ... the circle's edge still resizes it ...
    start, end = ring_point(app), ring_point(app, 0, 25)
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, start)
    drag_to(v, end)
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, end)
    assert app._cal_candidate.data[2] == pytest.approx(r0 + 25, abs=2)
    # ... and Shift+drag inside it moves it
    inside = widget_point(app, *app._cal_candidate.data[:2])
    QTest.mousePress(v, Qt.LeftButton, Qt.ShiftModifier, inside)
    drag_to(v, inside + QPoint(30, 20))
    QTest.mouseRelease(v, Qt.LeftButton, Qt.ShiftModifier, inside + QPoint(30, 20))
    moved = app._cal_candidate.data
    assert moved[0] > c0[0] + 5 and moved[1] > c0[1] + 3 and moved[2] == pytest.approx(r0 + 25, abs=2)
    app.accept_cal_btn.click()                                              # and it can still be saved
    assert app.wait_until_idle()
    assert app.cal.dish_px == pytest.approx(2 * (r0 + 25), abs=4) and not app._calibrating


def test_choosing_circle_again_during_calibration_does_not_cancel_it(app):
    pick(app)
    draw_dish(app)
    app.tool_buttons["pan"].click()
    app.tool_buttons["circle"].click()
    assert app._calibrating and app._cal_candidate is not None and app.view._tool == "circle"
    app.tool_buttons["rectangle"].click()                                   # any other tool still cancels, as before
    assert not app._calibrating


def test_the_check_ring_stays_when_pan_is_chosen_and_pan_survives_a_resize(app):
    pick(app)
    calibrate(app)
    app.check_dish_btn.setChecked(True)
    app.tool_buttons["pan"].click()
    assert app.view._dish_visible and app.check_dish_btn.isChecked()
    v = app.view
    start, end = ring_point(app, 90), ring_point(app, 90, -12)
    QTest.mousePress(v, Qt.LeftButton, Qt.NoModifier, start)
    drag_to(v, end)
    QTest.mouseRelease(v, Qt.LeftButton, Qt.NoModifier, end)
    assert app._calibrating and v._tool == "pan" and app.tool_buttons["pan"].isChecked()    # still panning
    app.accept_cal_btn.click()
    assert app.wait_until_idle()
    assert app.tool_buttons["pan"].isChecked()                              # the tool you had comes back


def test_the_figure_titles_are_centred_over_their_pictures():
    original = np.full((600, 900, 3), 90, np.uint8)
    crop = np.full((200, 300, 3), 120, np.uint8)
    figure = core.build_report(original, "IMG_1.JPG", crop, crop.copy(), crop.copy(), "Area: 1 px")
    right_x0 = figure.shape[1] - 300
    for i in range(3):                                                    # each title's ink is centred on the tile
        strip = figure[i * 236:i * 236 + 30, right_x0:]
        cols = np.where(strip.max(axis=(0, 2)) > 100)[0]
        assert abs((cols[0] + cols[-1]) / 2 - 150) <= 6
    left_w = figure.shape[1] - 300 - 8
    cols = np.where(figure[:30, :left_w].max(axis=(0, 2)) > 100)[0]
    assert abs((cols[0] + cols[-1]) / 2 - left_w / 2) <= 6


# ----------------------------------------------------------------------------------------------- formulas
def test_the_formulas_use_the_numbers_of_the_calibration_and_the_area():
    cal = core.Calibration(493.5895253586336, 1400, 933, None, "IMG_0001.JPG", "base")
    sections = dict(core.formula_sections(37364, cal, 86.0, core.Params()))
    text = " ".join(" ".join(row) for rows in sections.values() for row in rows)
    assert "0.174234" in text and "0.030357" in text                     # mm per pixel, mm2 per pixel
    assert "37,364 px" in text and "1,134.3 mm" in text and "11.34 cm" in text and "1.758 in" in text
    assert "= 38.0 mm" in text and "19.5 %" in text and "191,347 px" in text
    assert "172" in text and "clip limit" in text
    assert [t for t, _ in core.formula_sections(None, None, 86.0, core.Params())] == \
        ["1. Finding the colony", "2. Dish scale", "3. Results"]
    blank = [w for t, rows in core.formula_sections(None, None, 86.0, core.Params()) if t[0] in "23" for _a, _f, w in rows]
    assert blank == [""] * len(blank)                                    # no numbers are made up without data


def test_the_formulas_window_shows_the_picture_on_screen(app):
    pick(app)
    calibrate(app)
    draw(app, "circle", "drag-circle")
    assert app.wait_until_idle()
    app.act_formulas.trigger()
    win = app.formulas
    assert win is not None and win.isVisible()
    area = int(np.count_nonzero(app._mask))
    text = win.text.toPlainText()
    assert f"{area:,} px" in text and "mm per pixel" in text and "Dish %" in text and "plate_1.png" in text
    app.params.l_thresh = 150                                             # the open window follows the settings
    app._params_updated("l_thresh")
    assert "> 150" in win.text.toPlainText()
    app._clear_selection()
    assert "draw a selection" in win.text.toPlainText()


# ----------------------------------------------------------------------------------------------- SAM
from fungus import sam as fungus_sam                                                   # noqa: E402


class FakeEngine:
    """Stands in for SAM 2.1: the colony disc inside the box, minus a disc around every 'not fungus' click."""
    device = "cpu"

    def __init__(self):
        self.embedded, self.calls = [], []

    def set_image(self, key, rgb):
        if key not in self.embedded:
            self.embedded.append(key)

    def predict(self, box, points, labels):
        self.calls.append((list(box), list(points), list(labels)))
        yy, xx = np.mgrid[:int(933), :1400]
        mask = np.hypot(xx - 1000 * SCALE, yy - 660 * SCALE) <= COLONY_R * SCALE
        for (x, y), label in zip(points, labels):
            if label == 0:
                mask &= np.hypot(xx - x, yy - y) > 25
        return mask, 0.9


@pytest.fixture
def sam_app(app, monkeypatch):
    engine = FakeEngine()
    monkeypatch.setattr(fungus_sam, "get_engine", lambda checkpoint: engine)
    monkeypatch.setattr(fungus_sam, "ready", lambda preferred="": (True, ""))
    app.fake_engine = engine
    return app


def sam_click(win, x, y, button=Qt.LeftButton):
    QTest.mouseClick(win.view, button, Qt.NoModifier, widget_point(win, x, y))
    assert win.wait_until_idle()


def test_core_helpers_for_sam_are_consistent_with_segment(loaded):
    image, light = loaded
    sel = circle_around(60)
    region = core.region_mask(sel, image.shape)
    mask, clipped = core.segment(core.enhance(light, core.Params()), region, core.Params())
    assert core.touches_border(mask, region) == clipped
    x1, y1, x2, y2 = core.region_box(region)
    assert x2 - x1 >= 2 * (COLONY_R + 55) * SCALE
    assert core.region_box(np.zeros_like(region)) is None
    assert core.clean_mask(mask).tolist() == mask.tolist()


def test_sam_cannot_be_switched_on_without_its_weights_and_says_why(app):
    app.sam_btn.click()
    QApplication.processEvents()
    assert not app.sam_btn.isChecked() and not app._sam_on
    assert app.sam_setup is not None and app.sam_setup.isVisible()
    assert "sam" in app.statusBar().currentMessage().lower() and "sam" in app.sam_setup.status.text().lower()
    app.sam_setup.close()


def test_box_gives_a_sam_outline_and_clicks_refine_it(sam_app):
    win = sam_app
    pick(win)
    win.sam_btn.click()
    assert win.wait_until_idle() and win._sam_on and win.view._sam_on
    draw(win, "rectangle", "drag-rect")
    assert win._mask_from_sam and win.selection.tool == "rectangle"
    full = int(np.count_nonzero(win._mask))
    assert abs(full - np.pi * (COLONY_R * SCALE) ** 2) / full < 0.03
    assert "SAM preview" in win.result_label.text()
    box, pts, labels = win.fake_engine.calls[-1]
    assert not pts and box[2] > box[0]
    cx, cy = 1000 * SCALE, 660 * SCALE
    sam_click(win, cx + 205, cy, Qt.RightButton)                    # right-click = not fungus
    assert win._sam_points == [(pytest.approx(cx + 205, abs=1.5), pytest.approx(cy, abs=1.5), 0)]
    assert int(np.count_nonzero(win._mask)) < full
    assert win.fake_engine.calls[-1][2] == [0]
    sam_click(win, cx, cy + 100)                                    # click = fungus
    assert [p[2] for p in win._sam_points] == [0, 1]
    assert win.fake_engine.calls[-1][2] == [0, 1]
    win._undo_sam_point()
    assert win.wait_until_idle() and len(win._sam_points) == 1
    win._clear_sam_points()
    assert win.wait_until_idle() and not win._sam_points and int(np.count_nonzero(win._mask)) == full
    assert len(win.fake_engine.embedded) == 1                       # the picture was embedded only once


def test_a_click_without_a_box_asks_for_the_box_first(sam_app):
    win = sam_app
    pick(win)
    win.sam_btn.click()
    win.tool_buttons["rectangle"].click()
    sam_click(win, 700, 400)
    assert not win._sam_points and "box" in win.result_label.text().lower() + win.statusBar().currentMessage().lower()


def test_a_new_box_or_another_picture_forgets_the_clicks(sam_app):
    win = sam_app
    pick(win)
    win.sam_btn.click()
    draw(win, "rectangle", "drag-rect")
    sam_click(win, 1000 * SCALE + 205, 660 * SCALE, Qt.RightButton)
    assert len(win._sam_points) == 1
    draw(win, "rectangle", "drag-rect")
    assert not win._sam_points and not win.view._points
    sam_click(win, 1000 * SCALE + 205, 660 * SCALE, Qt.RightButton)
    pick(win, 1)
    assert not win._sam_points and win._mask is None


def test_measuring_with_sam_saves_the_sam_mask_and_a_dataset_row(sam_app):
    win = sam_app
    pick(win)
    calibrate(win)
    win.sam_btn.click()
    draw(win, "rectangle", "drag-rect")
    sam_click(win, 1000 * SCALE + 205, 660 * SCALE, Qt.RightButton)
    shown = int(np.count_nonzero(win._mask))
    measure(win)
    assert win.result_label.text().startswith("Saved") and "(SAM)" in win.result_label.text()
    saved = cv2.imread(os.path.join(win.out, "masks", "plate_1_mask.png"), cv2.IMREAD_GRAYSCALE)
    assert int(np.count_nonzero(saved)) == shown                    # exactly what was on screen
    row = core.read_rows(os.path.join(win.out, core.CSV_NAME))[0]
    assert row["method"] == "sam" and json.loads(row["sam_points"])[0][2] == 0
    ds = os.path.join(win.out, core.DATASET_DIR)
    assert os.path.isfile(os.path.join(ds, "images", "plate_1.png"))
    assert int(np.count_nonzero(cv2.imread(os.path.join(ds, "masks", "plate_1.png"), 0))) == shown
    manifest = core.read_rows(os.path.join(ds, core.MANIFEST_NAME))
    assert len(manifest) == 1 and manifest[0]["method"] == "sam" and manifest[0]["checked"] == "1"


def test_threshold_measuring_also_feeds_the_dataset_and_a_remeasure_replaces_the_row(app):
    pick(app)
    calibrate(app)
    draw(app, "circle", "drag-circle")
    measure(app)
    measure(app)
    manifest = core.read_rows(os.path.join(app.out, core.DATASET_DIR, core.MANIFEST_NAME))
    assert len(manifest) == 1 and manifest[0]["method"] == "threshold"
    assert core.read_rows(os.path.join(app.out, core.CSV_NAME))[0]["method"] == "threshold"


def test_a_saved_sam_result_comes_back_with_its_clicks(sam_app):
    win = sam_app
    pick(win)
    calibrate(win)
    win.sam_btn.click()
    draw(win, "rectangle", "drag-rect")
    sam_click(win, 1000 * SCALE + 205, 660 * SCALE, Qt.RightButton)
    measure(win)
    area = int(np.count_nonzero(win._mask))
    pick(win, 1)
    win.threshold_btn.click()                                       # threshold mode for the other picture
    pick(win, 0)
    QTest.qWait(300)
    assert win._showing_saved and int(np.count_nonzero(win._mask)) == area
    assert len(win._sam_points) == 1 and len(win.view._points) == 1


def test_renaming_also_renames_the_dataset_files_and_manifest_rows(tmp_path):
    img = core.load_image(_png(tmp_path / "a.png"))
    mask = np.zeros(img.shape[:2], np.uint8)
    mask[100:200, 100:200] = 255
    sel = core.Selection("rectangle", [50, 50, 300, 300])
    save = str(tmp_path / "out")
    core.save_outputs(save, "a.png", img, mask, core.Params(), core.compute_metrics(int(mask.sum() // 255), None, 86.0),
                      sel, "sam", [(120, 130, 1)])
    pics = str(tmp_path / "pics")
    os.makedirs(pics)
    os.replace(str(tmp_path / "a.png"), os.path.join(pics, "a.png"))
    core.rename_picture(pics, "a.png", "b", save)
    ds = os.path.join(save, core.DATASET_DIR)
    assert os.path.isfile(os.path.join(ds, "images", "b.png")) and not os.path.exists(os.path.join(ds, "images", "a.png"))
    assert os.path.isfile(os.path.join(ds, "masks", "b.png"))
    rows = core.read_rows(os.path.join(ds, core.MANIFEST_NAME))
    assert [r["stem"] for r in rows] == ["b"] and rows[0]["image"].endswith("b.png")


def _png(path):
    make_plate(str(path))
    return str(path)


def test_the_setup_window_reports_what_is_missing_and_a_chosen_file_is_remembered(app, tmp_path, monkeypatch):
    app._show_sam_setup()
    assert "Weights:" in app.sam_setup.status.text() and "sam2 package" in app.sam_setup.status.text()
    weights = tmp_path / "x.pt"
    weights.write_bytes(b"0")
    from apps.area_measure import main as ui
    monkeypatch.setattr(ui.QFileDialog, "getOpenFileName", staticmethod(lambda *a, **k: (str(weights), "")))
    app._choose_sam_weights()
    assert app._sam_pref == str(weights) and fungus_sam.find_checkpoint(app._sam_pref) == str(weights)
    app.sam_setup.close()


def test_a_missing_model_during_a_preview_switches_sam_off_with_a_reason(app, monkeypatch):
    monkeypatch.setattr(fungus_sam, "ready", lambda preferred="": (True, ""))
    pick(app)
    app.sam_btn.click()
    QTest.qWait(500)                                                 # preparing the picture: get_engine raises SamUnavailable
    assert app.wait_until_idle()
    assert not app._sam_on and not app.sam_btn.isChecked() and not app.view._sam_on
    assert "weights" in app.result_label.text().lower()
    if app.sam_setup:
        app.sam_setup.close()


def test_the_download_helper_rejects_a_tiny_file_and_cleans_up(tmp_path):
    src = tmp_path / "small.bin"
    src.write_bytes(b"x" * 1000)
    with pytest.raises(OSError):
        fungus_sam.download_checkpoint(str(tmp_path / "models"), src.as_uri())
    assert not os.path.exists(str(tmp_path / "models" / (fungus_sam.CHECKPOINT_FILE + ".part")))


def test_the_real_sam2_api_works_with_random_weights(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("sam2")
    import torch
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    engine = fungus_sam.SamEngine.__new__(fungus_sam.SamEngine)
    engine._torch, engine.device, engine._key = torch, "cpu", None
    engine.predictor = SAM2ImagePredictor(build_sam2(fungus_sam.CONFIG, None, device="cpu"))
    rgb = (np.random.default_rng(0).random((256, 256, 3)) * 255).astype(np.uint8)
    engine.set_image("k", rgb)
    mask, score = engine.predict([40, 40, 200, 200], [(100, 100), (30, 30)], [1, 0])
    assert mask.shape == (256, 256) and mask.dtype == bool and 0.0 <= score <= 1.0


def test_a_tick_chooses_threshold_or_sam_and_only_one_is_ticked(sam_app):
    win = sam_app
    assert win.threshold_btn.isChecked() and not win.sam_btn.isChecked() and not win._sam_on
    pick(win)
    draw(win, "rectangle", "drag-rect")
    threshold_area = int(np.count_nonzero(win._mask))
    assert not win._mask_from_sam and win.result_label.text().startswith("Preview")
    win.sam_btn.click()
    assert win.wait_until_idle() and win._sam_on and win.sam_btn.isChecked() and not win.threshold_btn.isChecked()
    assert win._mask_from_sam and "SAM preview" in win.result_label.text()
    win.threshold_btn.click()
    assert win.wait_until_idle() and not win._sam_on and not win.view._sam_on and not win.sam_btn.isChecked()
    assert not win._mask_from_sam and int(np.count_nonzero(win._mask)) == threshold_area
    assert win.result_label.text().startswith("Preview")
    win.view.pointAdded.emit(10.0, 10.0, 1)                          # clicks do nothing in threshold mode
    assert not win._sam_points


# ----------------------------------------------------------------------------------------------- layout: list ticks, method, dish scale
def test_the_two_list_ticks_are_hidden_but_stay_on(app):
    assert not app.recursive_box.isVisible() and not app.dedupe_box.isVisible()
    assert app.recursive_box.isChecked() and app.dedupe_box.isChecked()
    assert app.file_list.count() == 2                                # both pictures are listed with the ticks on


def test_outline_method_sits_right_under_the_folders(app):
    from PyQt5.QtWidgets import QGroupBox
    app.show()
    QApplication.processEvents()
    method = next(g for g in app.findChildren(QGroupBox) if g.title() == "Outline method")
    y = lambda w: w.mapTo(app, w.rect().topLeft()).y()
    assert y(app.parent_edit) < y(app.save_edit) < y(method) < y(app.count_label) < y(app.file_list)
    assert not [g for g in app.findChildren(QGroupBox) if g.title() == "Dish scale"]


def test_dish_scale_is_a_small_popup_opened_from_the_tools_menu(app):
    from PyQt5.QtWidgets import QDialog, QPushButton
    win = app.dish_window
    assert isinstance(win, QDialog) and win.windowTitle() == "Dish scale" and not win.isVisible()
    assert not win.isModal() and win.parent() is app and bool(win.windowFlags() & Qt.Tool)
    assert app.act_dish.text() == "Dish Scale"
    app.show()
    QApplication.processEvents()
    for widget in (app.dish_part_box, app.dish_spin, app.calibrate_btn, app.check_dish_btn, app.scale_label):
        assert win.isAncestorOf(widget)
    app.act_dish.trigger()
    QApplication.processEvents()
    assert win.isVisible() and win.width() < 500 and win.height() < 300
    assert not any(b.autoDefault() for b in win.findChildren(QPushButton))


def test_starting_a_calibration_opens_the_dish_scale_popup_with_its_instructions(app):
    pick(app)
    assert not app.dish_window.isVisible()
    app._start_calibration()
    QApplication.processEvents()
    assert app.dish_window.isVisible() and app.accept_row.isVisible()
    assert app.dish_hint.isVisible() and "CALIBRATING" in app.dish_hint.text()      # the instructions are in the popup
    app.cancel_cal_btn.click()
    assert not app.dish_hint.isVisible()
    calibrate(app)
    assert "mm/px" in app.scale_label.text() and not app.dish_hint.isVisible()


# ----------------------------------------------------------------------------------------------- floating Tools panel
def test_the_selection_tools_are_in_a_floating_panel_opened_from_the_tools_menu(app):
    from PyQt5.QtWidgets import QDialog, QPushButton
    win = app.tools_window
    assert isinstance(win, QDialog) and win.windowTitle() == "Annotation tools" and not win.isVisible() and not win.isModal()
    assert bool(win.windowFlags() & Qt.Tool) and win.parent() is app
    for widget in (*app.tool_buttons.values(), app.clear_btn, app.fit_btn, app.lightness_btn):
        assert win.isAncestorOf(widget)
    assert app.act_tools.text() == "Annotation tools"
    app.show()
    QApplication.processEvents()
    assert [w.text() for w in (app.clear_btn, app.fit_btn, app.lightness_btn)] == ["Clear (X)", "Fit (F)", "Lightness (L)"]
    app.act_tools.trigger()
    QApplication.processEvents()
    assert win.isVisible() and win.width() < 340                           # a narrow panel (fonts differ)
    assert not any(b.autoDefault() for b in win.findChildren(QPushButton))


def test_keyboard_shortcuts_choose_tools_clear_and_toggle_lightness(app):
    pick(app)
    app.show()
    app.act_tools.trigger()
    app.activateWindow()
    QTest.qWaitForWindowActive(app)
    for key, tool in ((Qt.Key_C, "circle"), (Qt.Key_P, "polygon"), (Qt.Key_B, "freehand"), (Qt.Key_H, "pan"),
                      (Qt.Key_R, "rectangle")):
        QTest.keyClick(app, key)
        assert app.view._tool == tool and app.tool_buttons[tool].isChecked()
    draw(app, "rectangle", "drag-rect")
    assert app.selection is not None
    QTest.keyClick(app, Qt.Key_X)
    assert app.selection is None
    QTest.keyClick(app, Qt.Key_L)
    assert app.lightness_btn.isChecked() and app.wait_until_idle()
    QTest.keyClick(app, Qt.Key_L)
    assert not app.lightness_btn.isChecked() and app.wait_until_idle()


def test_the_shortcuts_also_work_while_the_tools_panel_has_focus(app):
    app.act_tools.trigger()
    app.tools_window.activateWindow()
    QTest.qWaitForWindowActive(app.tools_window)
    QTest.keyClick(app.tools_window, Qt.Key_C)
    assert app.view._tool == "circle"
    QTest.keyClick(app.tools_window, Qt.Key_L)
    assert app.lightness_btn.isChecked()
    app.lightness_btn.setChecked(False)
    assert app.wait_until_idle()


def test_typing_in_a_folder_box_does_not_trigger_a_tool_key(app):
    app.show()
    app.activateWindow()
    QTest.qWaitForWindowActive(app)
    app.save_edit.clear()
    app.save_edit.setFocus()
    before = app.view._tool
    QTest.keyClicks(app.save_edit, "crop")
    assert app.save_edit.text() == "crop" and app.view._tool == before
    app.save_edit.clear()


# ----------------------------------------------------------------------------------------------- menus, help, SAM at start
def test_the_menu_bar_has_file_tools_and_help(app):
    bar = app.menuBar()
    assert [a.text() for a in bar.actions()] == ["&File", "&Tools", "&Help"]
    menus = {a.text(): a.menu() for a in bar.actions()}
    assert [a.text() for a in menus["&Tools"].actions()] == ["Annotation tools", "Threshold Settings", "Dish Scale",
                                                             "Formulas"]
    assert [a.text() for a in menus["&Help"].actions()] == ["General info", "How to measure fungus area",
                                                            "Mouse and keyboard"]
    file_texts = [a.text() for a in menus["&File"].actions() if not a.isSeparator()]
    assert file_texts[:2] == ["Parent folder\u2026", "Save folder\u2026"] and file_texts[-1] == "Exit"
    assert not any("open save folder" in a.text().lower() for m in menus.values() for a in m.actions())


def test_the_tools_menu_opens_the_four_windows(app):
    app.act_tools.trigger()
    app.act_settings.trigger()
    app.act_dish.trigger()
    app.act_formulas.trigger()
    QApplication.processEvents()
    assert app.tools_window.isVisible() and app.tools_window.windowTitle() == "Annotation tools"
    assert app.settings.isVisible() and app.dish_window.isVisible()
    assert app.formulas is not None and app.formulas.isVisible()


def test_the_file_menu_chooses_the_folders_and_exits(app, monkeypatch, tmp_path):
    from PyQt5.QtWidgets import QFileDialog
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(other)))
    app.act_save.trigger()
    assert os.path.samefile(app.save_dir, str(other)) and os.path.samefile(app.save_edit.text(), str(other))
    app.act_parent.trigger()
    assert os.path.samefile(app.parent_dir, str(other))


def test_help_has_general_info_how_to_measure_and_every_shortcut(app):
    from apps.area_measure import help_text as fungus_help
    assert app.help_window is None
    app.act_help_howto.trigger()
    win = app.help_window
    assert win.isVisible() and win.topics.currentItem().text() == "How to measure fungus area"
    text = win.text.toPlainText()
    assert "Calibrate dish" in text and "Measure" in text and "Annotation tools" in text
    app.act_help_keys.trigger()
    keys = win.text.toPlainText()
    assert fungus_help.HINT_LINE in keys.replace("\n", " ")                    # the line under the Measure button
    for needle in ("Rectangle", "Circle", "Polygon", "Freehand", "Pan", "Clear", "Fit", "Lightness", "Ctrl + M", "F1"):
        assert needle in keys
    for letter in ("R", "C", "P", "B", "H", "X", "F", "L"):
        assert any(line.strip().startswith(letter) for line in keys.splitlines())
    app.act_help_general.trigger()
    assert win.topics.currentItem().text() == "General info" and "Area px" in win.text.toPlainText()
    assert [t[1] for t in fungus_help.TOPICS] == [win.topics.item(i).text() for i in range(3)]


def test_there_is_no_open_save_folder_button_or_code(app):
    from PyQt5.QtWidgets import QPushButton
    assert not [b for b in app.findChildren(QPushButton) if "open save folder" in b.text().lower()]
    assert not hasattr(app, "_open_save_folder")
    from apps.area_measure import main as fungus_area_app
    assert "open_save_folder" not in open(fungus_area_app.__file__, encoding="utf-8").read().lower().replace(" ", "_")


def test_ctrl_m_still_measures_once(app):
    pick(app)
    calibrate(app)
    draw(app, "rectangle", "drag-rect")
    preview(app)
    app.show()
    app.activateWindow()
    QTest.qWaitForWindowActive(app)
    QTest.keyClick(app, Qt.Key_M, Qt.ControlModifier)
    assert app.wait_until_idle()
    assert len(core.read_rows(os.path.join(app.out, core.CSV_NAME))) == 1


def test_sam_is_ticked_at_start_when_it_is_ready_and_threshold_when_it_is_not(app, monkeypatch, tmp_path):
    from apps.area_measure import main as ui
    assert app.threshold_btn.isChecked() and not app.sam_btn.isChecked() and not app._sam_on     # the fixture: not ready
    monkeypatch.setattr(fungus_sam, "ready", lambda preferred="": (True, ""))
    win = ui.MainWindow()
    try:
        assert win.sam_btn.isChecked() and not win.threshold_btn.isChecked() and win._sam_on and win.view._sam_on
        assert win.sam_label.text().startswith("SAM")
    finally:
        win.close()
    monkeypatch.setattr(fungus_sam, "ready", lambda preferred="": (False, "SAM needs PyTorch."))
    win = ui.MainWindow()
    try:
        assert win.threshold_btn.isChecked() and not win._sam_on
        assert "SAM needs PyTorch." in win.statusBar().currentMessage() and "Threshold" in win.statusBar().currentMessage()
        assert win.sam_setup is None                                  # no pop-up at start
    finally:
        win.close()


def test_nothing_is_written_below_the_measure_button(app):
    from PyQt5.QtWidgets import QLabel
    app.show()
    QApplication.processEvents()
    pick(app)
    below = app.measure_btn.mapTo(app, QPoint(0, 0)).y() + app.measure_btn.height()
    middle = app.view.parentWidget()
    under = [w for w in middle.findChildren(QLabel)
             if w.isVisible() and middle.isAncestorOf(w) and w.mapTo(app, QPoint(0, 0)).y() >= below]
    assert under == [] and not app.hint_label.isVisible()


def test_checking_the_dish_size_shows_its_instructions_in_the_dish_scale_window(app):
    pick(app)
    calibrate(app)
    assert not app.dish_hint.isVisible()
    app.check_dish_btn.setChecked(True)
    assert app.dish_hint.isVisible() and "Drag the dashed ring" in app.dish_hint.text()
    app.check_dish_btn.setChecked(False)
    assert not app.dish_hint.isVisible()


# ----------------------------------------------------------------------------------------------- both dish parts, one file
def test_a_picture_is_measured_in_mm_with_the_default_scale_before_any_calibration(app):
    pick(app)
    assert app.cal.dish_px == 500.0 and app.cal.source == "default" and "default" in app.scale_label.text()
    draw(app, "circle", "drag-circle")
    measure(app)
    row = core.read_rows(os.path.join(app.out, core.CSV_NAME))[0]
    assert row["area_mm2"] != "" and float(row["area_mm2"]) == pytest.approx(int(row["area_pixels"]) * 0.172 ** 2, rel=1e-3)


def test_choosing_the_lid_selects_its_own_scale_without_calibrating(app):
    pick(app)
    app.dish_part_box.setCurrentIndex(app.dish_part_box.findData("lid"))
    assert app.cal.dish_px == 522.0 and app.dish_spin.value() == 90.0 and app.cal.part == "lid"
    assert "lid 522 px = 90 mm" in app.scale_label.text()
    assert app.view._dish[2] == 261.0                                         # the check ring follows the part
    app.dish_part_box.setCurrentIndex(app.dish_part_box.findData("base"))
    assert app.cal.dish_px == 500.0 and app.dish_spin.value() == 86.0


def test_calibrating_one_part_leaves_the_other_and_both_are_in_the_one_file(app):
    pick(app)
    calibrate(app)                                                            # the base
    base_px = app.cal.dish_px
    app.dish_part_box.setCurrentIndex(app.dish_part_box.findData("lid"))
    assert app.cal.dish_px == 522.0                                           # the lid is as it was
    draw_dish(app, DISH_R - 30)
    app.accept_cal_btn.click()
    assert app.wait_until_idle()
    lid_px = app.cal.dish_px
    assert lid_px == pytest.approx(2 * (DISH_R - 30) * SCALE, rel=0.01) and app.cal.part == "lid"
    saved = core.load_scales(os.path.join(app.out, core.CALIBRATION_NAME))
    assert saved.part == "lid" and saved.cals["lid"].dish_px == lid_px and saved.cals["base"].dish_px == base_px
    app.dish_part_box.setCurrentIndex(app.dish_part_box.findData("base"))     # back to the base: its own calibration
    assert app.cal.dish_px == base_px and app.cal.source != "default"
    assert app.wait_until_idle()
    assert core.load_scales(os.path.join(app.out, core.CALIBRATION_NAME)).part == "base"
