"""Tests for the Fungus App (run: python -m pytest tests/test_fungus_app.py -q).  Synthetic plates and a tiny trained model."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import shutil

import cv2
import numpy as np
import pytest
from PyQt5.QtCore import QPoint, QPointF, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from apps.fungus_app import main as fa
from fungus import core
from fungus import train as ft
from tests.test_train import make_dataset, small_cfg

W, H = 1400, 933


def make_plate(path, r=300, seed=0, size=(W, H)):
    """A pale colony on grey agar, the same look as the training pictures."""
    rng = np.random.default_rng(seed)
    w, h = size
    yy, xx = np.mgrid[:h, :w]
    d = np.hypot(xx - w / 2, yy - h / 2)
    img = np.full((h, w, 3), (140, 130, 120), np.float32)
    img[d <= r] = (225, 230, 230)
    img += rng.normal(0, 3, img.shape)
    cv2.imwrite(path, np.clip(img, 0, 255).astype(np.uint8))


DISH_INNER = 190                                       # radius of a dish in the pictures with several dishes
FOUR_DISHES = [(350, 250), (1050, 250), (350, 680), (1050, 680)]
COLONIES = [60, 90, 120, 150]                          # colony radius in each dish: its area tells which dish it is


def make_dishes(path, centres=FOUR_DISHES, radii=COLONIES, seed=0):
    """Several dishes on a dark bench, each with a pale colony on grey agar (the look of the training pictures)."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), 70, np.float32)
    for (cx, cy), r in zip(centres, radii):
        cv2.circle(img, (cx, cy), int(DISH_INNER * core.RIM_RATIO), (185, 185, 185), -1)
        cv2.circle(img, (cx, cy), DISH_INNER, (140, 130, 120), -1)
        cv2.circle(img, (cx, cy), r, (225, 230, 230), -1)
    img += rng.normal(0, 3, img.shape)
    cv2.imwrite(path, np.clip(img, 0, 255).astype(np.uint8))


@pytest.fixture
def dish_folders(tmp_path):
    """One picture of four dishes, one of two, one with a single dish (of the same size)."""
    pics, save = tmp_path / "dish_pictures", tmp_path / "dish_results"
    pics.mkdir()
    save.mkdir()
    make_dishes(str(pics / "IMG_0001.png"))
    make_dishes(str(pics / "IMG_0002.png"), FOUR_DISHES[:2], COLONIES[1:3], seed=1)
    make_dishes(str(pics / "IMG_0003.png"), [(700, 466)], [100], seed=2)
    return str(pics), str(save)


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    pytest.importorskip("torch")
    root = tmp_path_factory.mktemp("model")
    ds = make_dataset(root, radii=(0.06, 0.30))                  # small and large colonies, like the dishes
    os.makedirs(root / "runs")
    run = ft.new_run_dir(str(root / "runs"), "tiny")
    ft.train(small_cfg(epochs=16, lr=5e-3, patience=16), ds, run, log=lambda *_: None)
    return {"runs": str(root / "runs"), "run": run}


def model_folder(root, run, names):
    """A Model folder: one subfolder per model holding only the .pt file."""
    for name in names:
        os.makedirs(os.path.join(root, name))
        shutil.copy(os.path.join(run, "model.pt"), os.path.join(root, name, "model.pt"))
    return str(root)


@pytest.fixture
def models_one(run_dir, tmp_path):
    return model_folder(tmp_path / "Models_one", run_dir["run"], ["tiny"])


@pytest.fixture
def models_two(run_dir, tmp_path):
    return model_folder(tmp_path / "Models_two", run_dir["run"], ["tiny", "tiny_b"])


@pytest.fixture
def folders(tmp_path):
    pics, save = tmp_path / "pictures", tmp_path / "results"
    (pics / "plate 2").mkdir(parents=True)
    save.mkdir()
    for i, r in enumerate((260, 300)):
        make_plate(str(pics / f"IMG_{i + 1:04d}.png"), r=r, seed=i)
    make_plate(str(pics / "plate 2" / "IMG_0003.png"), r=280, seed=3)
    return str(pics), str(save)


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("FUNGUS_SETTINGS_DIR", str(tmp_path))
    monkeypatch.setenv("FUNGUS_PROJECT_DIR", str(tmp_path / "project"))      # no trained_model folder in it
    w = fa.MainWindow()
    w.show()
    yield w
    w.close()


def wait_for(cond, win, ms=20000):
    waited = 0
    while not cond() and waited < ms:
        QTest.qWait(30)
        waited += 30
    assert cond(), "timed out"


def idle(win):
    wait_for(lambda: win.io.idle and win.engine.idle and not win._measuring, win)
    QTest.qWait(30)


def calibrate(save, dish_px=1100.0, dish_mm=86.0):
    core.save_calibration(os.path.join(save, core.CALIBRATION_NAME),
                          core.Calibration(dish_px, W, H, (W / 2, H / 2), "test", "base"), dish_mm)


def ready(win, models, folders, scale=True):
    pics, save = folders
    if scale:
        calibrate(save)
    win.set_model_folder(models)
    win._set_image_dir(pics)
    win._set_save_dir(save)
    wait_for(lambda: win.file_list.count() == 3 and win.predictor is not None, win)
    idle(win)


def shown(win, row):
    """The value of one of the four results (0 = Image Name ... 3 = Fungus %) as it is shown on the image."""
    return win.values[fa.RESULT_ROWS[row][1]]


def pick(win, row):
    win.file_list.setCurrentRow(row)
    wait_for(lambda: win.image is not None and win._dishes_known() and win.io.idle, win)


def status(win):
    return win.statusBar().currentMessage()


# ----------------------------------------------------------------------------------------------- pure helpers
def test_dish_area_is_pi_r_squared():
    assert fa.dish_area_mm2(86.0) == pytest.approx(np.pi * 43.0 ** 2)


def test_find_models_lists_one_model_per_subfolder(models_two, tmp_path):
    found = fa.find_models(models_two)
    assert [n for n, _ in found] == ["tiny", "tiny_b"]
    assert all(p.endswith("model.pt") and os.path.isfile(p) for _, p in found)
    assert fa.find_models(str(tmp_path / "nothing")) == [] and fa.find_models("") == []


def test_the_pt_file_may_have_any_name_and_a_pt_in_the_folder_itself_counts(tmp_path):
    root = tmp_path / "m"
    (root / "wheat").mkdir(parents=True)
    (root / "wheat" / "best_unet.pt").write_bytes(b"x")
    (root / "empty").mkdir()
    (root / "notes.txt").write_text("hi")
    (root / "loose.pt").write_bytes(b"x")
    (root / "two").mkdir()
    for name in ("a.pt", "b.PT"):
        (root / "two" / name).write_bytes(b"x")
    assert [n for n, _ in fa.find_models(str(root))] == ["loose", "two/a.pt", "two/b.PT", "wheat"]


def test_a_model_folder_with_only_the_pt_file_is_enough(run_dir, models_one):
    sub = os.path.join(models_one, "tiny")
    assert os.listdir(sub) == ["model.pt"]                         # no config.json beside it
    pred = ft.Predictor(os.path.join(sub, "model.pt"))
    assert pred.cfg.arch == "unet_small" and pred.run["name"] == "tiny"


def test_an_older_model_file_without_settings_is_exported_with_them(run_dir, tmp_path):
    import torch
    old = tmp_path / "oldrun"
    shutil.copytree(run_dir["run"], old)
    state, embedded = ft.read_model_file(str(old / "model.pt"))
    assert embedded                                               # new runs keep their settings inside
    torch.save(state, str(old / "model.pt"))                      # the old format: weights only
    assert ft.read_model_file(str(old / "model.pt"))[1] == {}
    lone = tmp_path / "lone"
    lone.mkdir()
    shutil.copy(old / "model.pt", lone / "model.pt")
    with pytest.raises(ValueError, match="no settings"):
        ft.Predictor(str(lone / "model.pt"))
    dest = ft.export_model(str(old), str(tmp_path / "Models"), "old wheat")
    assert os.listdir(dest) == ["model.pt"] and os.path.basename(dest) == "old wheat"
    pred = ft.Predictor(os.path.join(dest, "model.pt"))
    assert pred.cfg.arch == "unet_small"
    assert os.path.basename(ft.export_model(str(old), str(tmp_path / "Models"), "old wheat")) == "old wheat_2"


def test_export_model_cli(run_dir, tmp_path, capsys):
    import export_model
    assert export_model.main([]) == 1
    assert export_model.main([run_dir["run"], str(tmp_path / "M")]) == 0
    assert os.path.isfile(str(tmp_path / "M" / "tiny" / "model.pt"))


def test_the_csv_has_one_row_per_picture_and_the_four_columns_first(tmp_path):
    path = str(tmp_path / fa.CSV_NAME)
    m = core.compute_metrics(5000, core.Calibration(1000.0, 10, 10), 86.0)
    fa.upsert(path, [fa.csv_row("a.png", m, 86.0, "run1", "overlays/a_overlay.png")])
    fa.upsert(path, [fa.csv_row("b.png", m, 86.0, "run1", "overlays/b_overlay.png")])
    fa.upsert(path, [fa.csv_row("a.png", core.compute_metrics(9000, core.Calibration(1000.0, 10, 10), 86.0), 86.0,
                                "run1", "overlays/a_overlay.png")])
    rows = fa.read_results(path)
    assert [r["Image Name"] for r in rows] == ["a.png", "b.png"]
    assert list(rows[0])[:5] == ["Image Name", "Dish #", "Total Dish area (mm2)", "Fungus area (mm2)", "Fungus %"]
    assert rows[0]["Dish #"] == "1"
    assert float(rows[0]["Total Dish area (mm2)"]) == pytest.approx(np.pi * 43.0 ** 2, abs=0.01)
    assert int(rows[0]["Fungus area (px)"]) == 9000
    assert float(rows[0]["Fungus %"]) == pytest.approx(9000 / (np.pi * 500.0 ** 2) * 100, abs=0.01)


def test_without_a_scale_the_mm_columns_are_empty():
    row = fa.csv_row("a.png", core.compute_metrics(1234, None, None), None, "run1", "o.png")
    assert row["Fungus area (mm2)"] == row["Total Dish area (mm2)"] == row["Fungus %"] == ""
    assert row["Fungus area (px)"] == 1234


def test_the_program_does_not_need_the_measuring_app_or_the_training_window():
    import subprocess
    code = ("import sys; sys.modules['apps.area_measure'] = None; sys.modules['apps.training_studio'] = None; "
            "import apps.fungus_app.main; print('ok')")
    out = subprocess.run([sys.executable, "-c", code], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         capture_output=True, text=True, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert out.stdout.strip() == "ok", out.stderr


# ----------------------------------------------------------------------------------------------- the window
def test_it_starts_empty_with_the_layout_asked_for(win):
    assert win.windowTitle() == "Fungus App"
    assert win.image_edit.text() == win.save_edit.text() == "" and win.model_box.count() == 1
    assert win.model_box.itemText(0).startswith("Choose a model")
    left = win.split.widget(0)
    ys = [left.mapFromGlobal(w.mapToGlobal(w.rect().topLeft())).y()
          for w in (win.model_box, win.image_edit, win.save_edit, win.file_list)]
    assert ys == sorted(ys)
    # nothing above the picture (the numbers are in the table); Measure is under it
    assert not hasattr(win, "result_label")
    vy = win.view.mapTo(win, win.view.rect().topLeft()).y()
    assert vy < win.measure_btn.mapTo(win, win.measure_btn.rect().topLeft()).y()
    middle = win.split.widget(1)
    assert middle.layout().itemAt(0).widget() is win.view
    assert win.split.count() == 2 and not hasattr(win, "table")                    # no table panel on the right
    assert [label for label, _key in fa.RESULT_ROWS] == \
        ["Image Name", "Total Dish area (mm\u00b2)", "Fungus area (mm\u00b2)", "Fungus %"]
    assert win.view.badge_rect() is None and win.result_note.text() == ""
    assert [m.title() for m in [a.menu() for a in win.menuBar().actions()]] == ["&File", "&Tools", "&Help"]


def test_the_results_are_on_the_image_and_in_one_line_under_it(win, models_one, folders):
    ready(win, models_one, folders)
    pick(win, 1)
    wait_for(lambda: win.image is not None, win)
    box = win.view.badge_rect()                                                   # painted on the picture itself
    origin = win.view.to_widget(QPointF(0, 0))
    assert box is not None and box.left() >= origin.x() and box.top() >= origin.y()          # inside its top left
    assert box.right() < win.view.to_widget(QPointF(win.image.shape[1], 0)).x() * 0.7
    assert box.width() / win.view._scale() < win.image.shape[1] * 0.65
    note_top = win.result_note.mapTo(win, win.result_note.rect().topLeft()).y()
    view_bottom = win.view.mapTo(win, win.view.rect().bottomLeft()).y()
    assert note_top >= view_bottom and win.result_note.height() < 40                              # under it, one line
    assert win.result_note.text().startswith("IMG_0002.png") and "Fungus %" in win.result_note.text()
    win.measure_btn.click()
    idle(win)
    for row, (label, _key) in enumerate(fa.RESULT_ROWS):
        assert (label, shown(win, row)) in win.badge_panels[0][0]
    assert all(shown(win, row) in win.result_note.text() for row in range(1, 4)) and shown(win, 3).endswith("%")
    assert shown(win, 2) != fa.NONE


def test_the_panel_on_the_screen_is_the_panel_of_the_saved_overlay_and_grows_with_the_zoom(win, models_one, folders):
    from fungus.ui.badge import BadgeLayout
    ready(win, models_one, folders)
    pick(win, 0)
    wait_for(lambda: win.image is not None, win)
    win.resize(1500, 950)
    QTest.qWait(50)
    width = win.image.shape[1]
    lay = BadgeLayout(width, win.badge_panels[0][0])
    box = win.view.badge_rect()
    s = win.view._scale()
    o = win.view.to_widget(QPointF(0, 0))
    assert abs(box.left() - (o.x() + lay.box.left() * s)) < 1e-6 and abs(box.width() - lay.box.width() * s) < 1e-6
    before = box.width()
    win.view._zoom *= 2
    win.view.update()
    assert abs(win.view.badge_rect().width() / before - 2) < 1e-6                 # it scales with the picture
    assert lay.label_font.pixelSize() >= 20 and abs(lay.label_font.pixelSize() - lay.value_font.pixelSize()) <= 3


def test_each_label_shares_its_baseline_with_its_value():
    from fungus.ui.badge import BadgeLayout
    lay = BadgeLayout(1400, [("Image Name", "IMG_0001.png"), ("Fungus %", "19.85 %")])
    assert lay.baseline(1) - lay.baseline(0) == lay.row_h                          # evenly spaced lines
    long = BadgeLayout(1400, [("Image Name", "x" * 300), ("Fungus %", "1 %")])
    assert long.box.width() <= 1400 * 0.62 + 2 * long.pad                          # a long name is shortened


def test_the_badge_does_not_catch_the_mouse_and_steps_aside_while_the_dish_circle_is_set(win, models_one, folders):
    ready(win, models_one, folders)
    pick(win, 0)
    wait_for(lambda: win.image is not None, win)
    assert win.view.badge_rect() is not None                               # a drawing on the picture, not a widget
    win.act_dish.trigger()
    win.calibrate_btn.click()
    assert win.view.badge_rect() is None
    win.cancel_cal_btn.click()
    assert win.view.badge_rect() is not None
    win.check_dish_btn.setChecked(True)
    assert win.view.badge_rect() is None
    win.check_dish_btn.setChecked(False)
    assert win.view.badge_rect() is not None


def test_formulas_are_in_the_tools_menu_with_the_numbers_of_the_image(win, models_one, folders):
    tools = [a.menu() for a in win.menuBar().actions() if a.menu().title() == "&Tools"][0]
    assert "Formulas" in [a.text() for a in tools.actions()] and win.formulas is None
    ready(win, models_one, folders)
    pick(win, 1)
    wait_for(lambda: win.image is not None, win)
    win.act_formulas.trigger()
    assert win.formulas is not None and win.formulas.isVisible()
    text = win.formulas.text.toPlainText()
    assert "press Measure" in text and "Model" in text and "tiny: " in text            # nothing measured yet
    win.measure_btn.click()
    idle(win)
    text = win.formulas.text.toPlainText()                                             # it follows the measurement
    area = int(fa.read_results(os.path.join(folders[1], fa.CSV_NAME))[0]["Fungus area (px)"])
    assert f"{area:,} px" in text and "mm per pixel" in text and "Fungus %" in text and "numbers are for the measured" in text
    assert "CLAHE" not in text                                                          # the model, not the threshold
    win.file_list.setCurrentRow(0)                                                      # another, unmeasured image
    wait_for(lambda: win.rel == "IMG_0001.png", win)
    assert "press Measure" in win.formulas.text.toPlainText()


def test_formulas_without_a_model_or_a_matching_scale_say_what_is_missing(win, folders):
    win._set_image_dir(folders[0])
    wait_for(lambda: win.file_list.count() == 3, win)
    pick(win, 0)
    wait_for(lambda: win.image is not None, win)
    win.act_formulas.trigger()
    assert "no model chosen" in win.formulas.text.toPlainText()


def test_measure_asks_for_what_is_missing(win, models_one, folders):
    win.measure()
    assert "model" in status(win).lower()
    win.set_model_folder(models_one)
    wait_for(lambda: win.predictor is not None, win)
    win.measure()
    assert "image" in status(win).lower()
    win._set_image_dir(folders[0])
    wait_for(lambda: win.file_list.count() == 3, win)
    pick(win, 0)
    win.measure()
    assert "save folder" in status(win).lower()
    assert not os.path.exists(os.path.join(folders[1], fa.CSV_NAME))


def test_one_model_is_chosen_for_you_and_several_wait_for_a_choice(win, models_one, models_two, tmp_path):
    win.set_model_folder(models_one)
    assert win.model_box.currentIndex() == 1 and win.model_box.currentText() == "tiny"
    wait_for(lambda: win.predictor is not None, win)
    assert win.model_label.text().startswith("Model Loaded")
    win.set_model_folder(models_two)
    assert win.predictor is None and win.model_box.currentIndex() == 0 and win.model_box.count() == 3
    assert "2 models" in win.model_label.text()
    win.model_box.setCurrentIndex(2)
    wait_for(lambda: win.predictor is not None, win)
    assert win.model_name == "tiny_b"
    win.set_model_folder(str(tmp_path))
    assert win.predictor is None and "No model" in win.model_label.text()


def test_a_model_file_that_cannot_be_read_says_so(win, tmp_path):
    root = tmp_path / "Models" / "broken"
    root.mkdir(parents=True)
    (root / "model.pt").write_bytes(b"not a model")
    win.set_model_folder(str(tmp_path / "Models"))
    wait_for(lambda: "Could not load" in win.model_label.text(), win)
    assert win.predictor is None


def test_the_log_says_what_the_program_did(win, models_one, folders, tmp_path, monkeypatch):
    from fungus.utils import applog
    monkeypatch.setattr(applog, "_file", None)
    monkeypatch.setattr(applog, "_closed", False)
    monkeypatch.setattr(applog, "_hooks", lambda: None)
    monkeypatch.setattr("faulthandler.enable", lambda *_a, **_k: None)
    monkeypatch.setattr("atexit.register", lambda *_a, **_k: None)
    path = applog.start("Fungus App")
    try:
        ready(win, models_one, folders)
        pick(win, 1)
        win.measure_btn.click()
        idle(win)
        win.measure_all_btn.click()
        idle(win)
        content = open(path, encoding="utf-8").read()
    finally:
        applog._file.close()
    assert "Model loaded: tiny" in content
    assert "Started: Measure IMG_0002.png" in content and "Measured IMG_0002.png: 1 dish(es)" in content
    assert "Measure All started: 3 image(s)" in content and "Measure All ended: 3 of 3 measured" in content


def test_measuring_fills_the_table_the_csv_and_the_overlay(win, models_one, folders):
    pics, save = folders
    ready(win, models_one, folders)
    pick(win, 1)
    assert shown(win, 0) == "IMG_0002.png" and shown(win, 2) == fa.NONE
    win.measure_btn.click()
    idle(win)
    rows = fa.read_results(os.path.join(save, fa.CSV_NAME))
    assert len(rows) == 1 and rows[0]["Image Name"] == "IMG_0002.png" and rows[0]["Model"] == "tiny"
    assert float(rows[0]["Fungus %"]) == pytest.approx(np.pi * 300 ** 2 / (np.pi * 550 ** 2) * 100, rel=0.15)
    mm2 = float(rows[0]["Fungus area (mm2)"])
    assert mm2 == pytest.approx(int(rows[0]["Fungus area (px)"]) * (86.0 / 1100.0) ** 2, rel=0.001)
    assert shown(win, 1) == f"{np.pi * 43.0 ** 2:,.2f}"
    assert shown(win, 2) == f"{mm2:,.2f}"
    assert shown(win, 3) == f"{float(rows[0]['Fungus %']):.2f} %"
    assert os.path.isfile(os.path.join(save, rows[0]["Overlay file"]))
    assert win.file_list.item(1).text().startswith("\u2713") and not win.file_list.item(0).text().startswith("\u2713")
    assert win._mask is not None and win.view._layer is not None
    assert "measured" in status(win)


def test_the_overlay_picture_has_the_outline_and_is_the_size_of_the_working_picture(win, models_one, folders):
    ready(win, models_one, folders)
    pick(win, 0)
    win.measure()
    idle(win)
    row = fa.read_results(os.path.join(folders[1], fa.CSV_NAME))[0]
    saved = cv2.imread(os.path.join(folders[1], row["Overlay file"]))
    assert saved.shape == win.image.shape
    assert np.all(saved == (0, 0, 255), axis=2).sum() > 200          # the red outline of the colony


def test_the_saved_overlay_has_the_same_panel_as_the_screen_in_its_top_left_corner(win, models_one, folders):
    ready(win, models_one, folders)
    pick(win, 1)
    win.measure()
    idle(win)
    row = fa.read_results(os.path.join(folders[1], fa.CSV_NAME))[0]
    saved = cv2.imread(os.path.join(folders[1], row["Overlay file"]))
    plain = core.composite(win.image, core.overlay_layer(win._mask, win.params))      # image + outline, no numbers
    changed = np.any(saved != plain, axis=2)
    ys, xs = np.nonzero(changed)
    assert len(ys) > 3000                                                    # the panel is drawn ...
    assert xs.min() >= 0 and ys.min() >= 0 and xs.max() < saved.shape[1] * 0.5 and ys.max() < saved.shape[0] * 0.4
    assert np.array_equal(saved[saved.shape[0] // 2:], plain[plain.shape[0] // 2:])    # ... and only there
    assert win.view.badge_rect() is not None                                              # the screen has it too


def test_measuring_again_replaces_the_row_and_each_picture_gets_its_own(win, models_one, folders):
    ready(win, models_one, folders)
    for row in (0, 2, 0):
        pick(win, row)
        win.measure()
        idle(win)
    rows = fa.read_results(os.path.join(folders[1], fa.CSV_NAME))
    assert sorted(r["Image Name"] for r in rows) == ["IMG_0001.png", "plate 2/IMG_0003.png"]
    assert os.path.isfile(os.path.join(folders[1], "overlays", "plate 2_IMG_0003_overlay.png"))


def test_a_measured_picture_shows_its_saved_numbers_and_overlay_when_clicked(win, models_one, folders):
    ready(win, models_one, folders)
    pick(win, 0)
    win.measure()
    idle(win)
    saved_text = shown(win, 2)
    win.file_list.setCurrentRow(1)
    wait_for(lambda: win.image is not None and win.rel == "IMG_0002.png", win)
    assert shown(win, 2) == fa.NONE
    win.file_list.setCurrentRow(0)
    QTest.qWait(80)
    assert shown(win, 2) == saved_text and shown(win, 0) == "IMG_0001.png"
    assert win.view._layer is None and win._saved is not None       # the saved overlay is the picture itself
    assert win.view.badge_rect() is None and shown(win, 0) == "IMG_0001.png"   # its numbers are already drawn on it


def test_a_second_session_reads_the_csv_and_ticks_the_pictures(qapp, tmp_path, monkeypatch, models_one, folders):
    monkeypatch.setenv("FUNGUS_SETTINGS_DIR", str(tmp_path))
    first = fa.MainWindow()
    ready(first, models_one, folders)
    pick(first, 2)
    first.measure()
    idle(first)
    first.close()
    second = fa.MainWindow()
    second._set_image_dir(folders[0])
    second._set_save_dir(folders[1])
    wait_for(lambda: second.file_list.count() == 3, second)
    idle(second)
    assert [second.file_list.item(i).text().startswith("\u2713") for i in range(3)] == [False, False, True]
    second.close()


def test_a_picture_that_does_not_fit_the_scale_saves_pixels_only(win, models_one, folders):
    pics, save = folders
    calibrate(save)
    make_plate(os.path.join(pics, "IMG_0009.png"), size=(1000, 700))                  # another working size
    win.set_model_folder(models_one)
    win._set_image_dir(pics)
    win._set_save_dir(save)
    wait_for(lambda: win.file_list.count() == 4 and win.predictor is not None, win)
    win.file_list.setCurrentRow(2)                                                    # IMG_0009 sorts before "plate 2/"
    wait_for(lambda: win.image is not None and win.rel == "IMG_0009.png", win)
    assert "Calibrate again" in win.scale_label.text()
    win.measure()
    idle(win)
    row = fa.read_results(os.path.join(save, fa.CSV_NAME))[0]
    assert row["Fungus area (mm2)"] == "" and int(row["Fungus area (px)"]) > 0
    assert shown(win, 2) == fa.NONE and "no dish scale" in status(win).lower()


def test_the_csv_open_in_excel_does_not_lose_the_result(win, models_one, folders, monkeypatch):
    ready(win, models_one, folders)
    pick(win, 0)

    def locked(*_a, **_k):
        raise PermissionError

    monkeypatch.setattr(fa, "upsert", locked)
    win.measure()
    idle(win)
    assert "Excel" in status(win) and win.measure_btn.isEnabled()


# ----------------------------------------------------------------------------------------------- the dish scale window
def test_dish_scale_opens_the_full_calibration_window(win):
    win.act_dish.trigger()
    w = win.dish_window
    assert w.isVisible() and w.windowTitle() == "Dish scale"
    assert win.dish_part_box.count() == 2 and win.dish_spin.value() == 86.0
    assert win.calibrate_btn.text() == "Calibrate dish" and win.check_dish_btn.text() == "Check dish size"
    assert not win.check_dish_btn.isEnabled() and not win.accept_row.isVisible()
    assert "0.1720 mm/px" in win.scale_label.text() and "base 500 px = 86 mm, default" in win.scale_label.text()
    win.calibrate_btn.click()                                           # no picture yet
    assert "image" in status(win).lower() and not win._calibrating


def draw_dish(win, r=550):
    win._start_calibration()
    win._on_shape_done(core.Selection("circle", [W / 2, H / 2, r]))
    win._accept_calibration()


def test_calibrating_in_the_window_sets_the_scale_and_saves_it(win, models_one, folders):
    pics, save = folders
    ready(win, models_one, folders, scale=False)
    pick(win, 0)
    win.act_dish.trigger()
    win.calibrate_btn.click()
    assert win._calibrating and win.view._tool == "circle" and win.accept_row.isVisible()
    assert not win.accept_cal_btn.isEnabled() and "CALIBRATING" in win.dish_hint.text()
    assert "picture first" in win._problem() or "calibration" in win._problem()
    win._on_shape_done(core.Selection("circle", [W / 2, H / 2, 550.0]))
    assert win.accept_cal_btn.isEnabled()
    win.accept_cal_btn.click()
    assert not win._calibrating and win.view._tool == "pan" and not win.accept_row.isVisible()
    assert win.cal.dish_px == 1100.0 and win.cal.part == "base"
    assert "0.0782 mm/px" in win.scale_label.text()
    saved = core.load_scales(os.path.join(save, core.CALIBRATION_NAME))
    assert saved.cal.dish_px == 1100.0 and saved.dish_mm == 86.0 and saved.cals["lid"].dish_px == 522.0
    assert win.check_dish_btn.isEnabled() and win.view._dish == (W / 2, H / 2, 550.0)
    win.measure()
    idle(win)
    assert float(fa.read_results(os.path.join(save, fa.CSV_NAME))[0]["Fungus area (mm2)"]) > 0


def test_cancel_leaves_the_scale_as_it_was_and_esc_cancels(win, models_one, folders):
    ready(win, models_one, folders)
    pick(win, 0)
    win._start_calibration()
    win._on_shape_done(core.Selection("circle", [W / 2, H / 2, 300.0]))
    win.cancel_cal_btn.click()
    assert win.cal.dish_px == 1100.0 and not win._calibrating
    win._start_calibration()
    win.view.cancelled.emit()
    assert win.cal.dish_px == 1100.0 and not win._calibrating and win.view._tool == "pan"


def test_selecting_another_picture_cancels_a_calibration(win, models_one, folders):
    ready(win, models_one, folders)
    pick(win, 0)
    win._start_calibration()
    win.file_list.setCurrentRow(1)
    assert not win._calibrating and win.accept_row.isHidden()


def test_check_dish_size_shows_the_ring_and_the_hint(win, models_one, folders):
    ready(win, models_one, folders)
    pick(win, 0)
    win.act_dish.trigger()
    assert win.check_dish_btn.isEnabled()
    win.check_dish_btn.click()
    assert win.view._dish_visible and "dashed ring" in win.dish_hint.text() and not win.dish_hint.isHidden()
    win.check_dish_btn.click()
    assert not win.view._dish_visible and win.dish_hint.isHidden()


def test_dragging_the_ring_makes_a_new_circle_to_accept(win, models_one, folders):
    ready(win, models_one, folders)
    pick(win, 0)
    win.view.ringEdited.emit(W / 2, H / 2, 500.0)
    assert win._calibrating and win._cal_candidate.data == [W / 2, H / 2, 500.0]
    win.view.confirmed.emit()                                            # Enter accepts
    assert win.cal.dish_px == 1000.0 and not win._calibrating


def test_the_lid_has_its_own_diameter_and_changes_are_saved(win, models_one, folders):
    pics, save = folders
    ready(win, models_one, folders)
    win.dish_part_box.setCurrentIndex(1)
    assert win.dish_spin.value() == 90.0 and win.cal.part == "lid"
    assert core.load_scales(os.path.join(save, core.CALIBRATION_NAME)).dish_mm == 90.0
    win.dish_spin.setValue(91.5)
    assert core.load_scales(os.path.join(save, core.CALIBRATION_NAME)).dish_mm == 91.5
    win.dish_part_box.setCurrentIndex(0)
    assert win.dish_spin.value() == 86.0


def test_the_scale_comes_from_the_save_folder_first_then_from_what_this_program_remembers(qapp, tmp_path, monkeypatch,
                                                                                         models_one, folders):
    monkeypatch.setenv("FUNGUS_SETTINGS_DIR", str(tmp_path))
    pics, save = folders
    first = fa.MainWindow()
    ready(first, models_one, folders, scale=False)
    pick(first, 0)
    draw_dish(first, 550)
    first.close()
    other = tmp_path / "other results"
    other.mkdir()
    second = fa.MainWindow()                                              # remembers the last scale ...
    assert second.cal.dish_px == 1100.0 and second.cal_source == "this program"
    second._set_save_dir(str(other))                                      # ... copies it beside the new results ...
    assert os.path.isfile(str(other / core.CALIBRATION_NAME))
    calibrate(save, 900.0, 90.0)
    second._set_save_dir(save)                                            # ... but a Save folder's own scale wins
    assert second.cal.dish_px == 900.0 and second.cal_source == "the Save folder" and second.dish_spin.value() == 90.0
    second.close()


# ----------------------------------------------------------------------------------------------- overlay, help, folders
def test_overlay_settings_change_the_picture_and_are_kept(win, models_one, folders):
    ready(win, models_one, folders)
    pick(win, 0)
    win.measure()
    idle(win)
    assert win.params.opacity == core.DEFAULTS.opacity and win.params.color == "Green"
    win.overlay_window.color.setCurrentText("Cyan")
    win.overlay_window.spin.setValue(60)
    assert win.params.color == "Cyan" and win.params.opacity == 60
    win.close()
    again = fa.MainWindow()
    assert again.params.color == "Cyan" and again.params.opacity == 60
    again.close()


def test_help_menu_and_shortcuts(win):
    win.act_help.trigger()
    assert win.help_window.isVisible() and win.help_window.topics.count() == 2
    text = win.help_window.text.toPlainText()
    assert "Model folder" in text or "Model" in text
    win.help_window.show_topic("general")
    assert "Model folder" in win.help_window.text.toPlainText() and "Dish Scale" in win.help_window.text.toPlainText()
    assert win.act_images.shortcut().toString() == "Ctrl+O" and win.act_save.shortcut().toString() == "Ctrl+Shift+O"
    win.act_overlay.trigger()
    assert win.overlay_window.isVisible()


def test_the_browse_dialogs_open_where_you_were_last_but_the_boxes_stay_empty(win, folders, monkeypatch):
    pics, save = folders
    seen = []
    monkeypatch.setattr(fa.QFileDialog, "getExistingDirectory", lambda *a, **k: seen.append(a[2]) or pics)
    win._browse_images()
    win._set_image_dir("")
    win._browse_images()
    assert seen == ["", pics]
    again = fa.MainWindow()
    assert again.image_edit.text() == again.save_edit.text() == ""
    again.close()


def test_measure_is_grey_until_a_model_is_loaded_and_a_picture_is_selected_and_while_measuring(win, models_one, folders):
    assert not win.measure_btn.isEnabled() and not win.act_measure.isEnabled()
    win.set_model_folder(models_one)                                      # model loading, no picture yet
    wait_for(lambda: win.predictor is not None, win)
    assert not win.measure_btn.isEnabled()
    win._set_image_dir(folders[0])
    win._set_save_dir(folders[1])
    wait_for(lambda: win.file_list.count() == 3, win)
    assert not win.measure_btn.isEnabled()
    win.file_list.setCurrentRow(0)                                        # picture loading
    assert not win.measure_btn.isEnabled()
    wait_for(lambda: win.image is not None, win)
    assert win.measure_btn.isEnabled() and win.act_measure.isEnabled()
    win.measure()
    assert not win.measure_btn.isEnabled() and not win.act_measure.isEnabled()
    idle(win)
    assert win.measure_btn.isEnabled()
    win.model_box.setCurrentIndex(0)                                      # no model again
    assert not win.measure_btn.isEnabled()


def test_measure_is_grey_again_when_the_picture_goes_away(win, models_one, folders):
    ready(win, models_one, folders)
    pick(win, 0)
    assert win.measure_btn.isEnabled()
    win._set_image_dir("")
    assert not win.measure_btn.isEnabled()


def drag(view, start, delta):
    """A left-button drag as the mouse makes it (QTest.mouseMove does not deliver moves in the offscreen platform)."""
    from PyQt5.QtGui import QMouseEvent
    from PyQt5.QtCore import QEvent, QPointF
    end = start + delta
    QTest.mousePress(view, Qt.LeftButton, Qt.NoModifier, start)
    view.mouseMoveEvent(QMouseEvent(QEvent.MouseMove, QPointF(end), Qt.NoButton, Qt.LeftButton, Qt.NoModifier))
    QTest.mouseRelease(view, Qt.LeftButton, Qt.NoModifier, end)


def test_in_check_mode_a_drag_moves_only_the_ring_and_the_picture_stays(win, models_one, folders):
    from PyQt5.QtCore import QPointF
    ready(win, models_one, folders)
    pick(win, 0)
    win.act_dish.trigger()
    start = QPointF(win.view._pan)                                          # a copy: the view changes it in place
    win.check_dish_btn.click()
    assert win.view._dish_visible
    centre = win.view.to_widget(QPointF(W / 2, H / 2)).toPoint()
    drag(win.view, centre, QPoint(60, 25))
    assert win.view._dish_off.x() > 10 and win.view._dish_off.y() > 5       # the ring moved ...
    assert win.view._pan == start                                           # ... the picture did not
    assert win.cal.dish_px == 1100.0 and not win._calibrating               # and the scale is unchanged
    win.check_dish_btn.click()                                              # off: dragging pans the picture again
    assert win.view._tool == "pan" and not win.view._dish_visible
    drag(win.view, centre, QPoint(30, 10))
    assert win.view._pan != start


def test_the_dish_window_follows_its_text_without_being_resized_by_hand(win, models_one, folders):
    ready(win, models_one, folders)
    pick(win, 0)
    win.act_dish.trigger()
    QTest.qWait(30)
    small = win.dish_window.height()
    win.calibrate_btn.click()                                              # a long hint appears
    QTest.qWait(30)
    big = win.dish_window.height()
    assert big > small + 40
    assert win.dish_window.height() >= win.dish_window.layout().minimumSize().height()
    assert win.dish_hint.height() >= win.dish_hint.heightForWidth(fa.DISH_TEXT_WIDTH) - 2   # nothing cut off
    assert win.scale_label.height() >= win.scale_label.heightForWidth(fa.DISH_TEXT_WIDTH) - 2
    win.cancel_cal_btn.click()
    QTest.qWait(30)
    assert win.dish_window.height() == small


def test_the_dish_window_is_always_fixed_to_exactly_its_content(win, models_one, folders):
    ready(win, models_one, folders)
    pick(win, 0)
    win.act_dish.trigger()
    w = win.dish_window

    def exact():
        want = w.layout().sizeHint()
        assert w.minimumSize() == w.maximumSize() == w.size() and w.size().height() >= want.height() - 1
    exact()
    win.calibrate_btn.click()
    exact()
    win.cancel_cal_btn.click()
    exact()
    win.check_dish_btn.setEnabled(True)
    win.check_dish_btn.setChecked(True)
    exact()
    win.check_dish_btn.setChecked(False)
    exact()


# ----------------------------------------------------------------------------------------------- both dish parts, one file
def test_it_starts_with_the_default_scales_of_the_base_and_the_lid(win):
    assert win.cal.dish_px == 500.0 and win.dish_spin.value() == 86.0 and win.cal_source == "default"
    win.dish_part_box.setCurrentIndex(1)
    assert win.cal.dish_px == 522.0 and win.dish_spin.value() == 90.0 and win.cal.part == "lid"
    assert "lid 522 px = 90 mm, default" in win.scale_label.text()


def test_measuring_in_mm_works_with_the_default_scale_and_the_lid_uses_its_own(win, models_one, folders):
    ready(win, models_one, folders, scale=False)
    pick(win, 0)
    win.measure()
    idle(win)
    base = fa.read_results(os.path.join(folders[1], fa.CSV_NAME))[0]
    px = int(base["Fungus area (px)"])
    assert float(base["Fungus area (mm2)"]) == pytest.approx(px * (86.0 / 500.0) ** 2, abs=0.01)
    assert float(base["Total Dish area (mm2)"]) == pytest.approx(np.pi * 43.0 ** 2, abs=0.01)
    win.dish_part_box.setCurrentIndex(1)                                     # the lid
    win.measure()
    idle(win)
    lid = fa.read_results(os.path.join(folders[1], fa.CSV_NAME))[0]
    lid_px = int(lid["Fungus area (px)"])                                    # the lid's dish size can shift the outline a pixel or two
    assert lid_px == pytest.approx(px, rel=0.01)
    assert float(lid["Fungus area (mm2)"]) == pytest.approx(lid_px * (90.0 / 522.0) ** 2, abs=0.01)
    assert float(lid["Total Dish area (mm2)"]) == pytest.approx(np.pi * 45.0 ** 2, abs=0.01)


def test_one_file_in_the_save_folder_holds_both_parts_and_the_selected_one(win, models_one, folders):
    pics, save = folders
    ready(win, models_one, folders, scale=False)
    pick(win, 0)
    draw_dish(win, 500)                                                      # calibrate the base: 1000 px
    win.dish_part_box.setCurrentIndex(1)
    saved = core.load_scales(os.path.join(save, core.CALIBRATION_NAME))
    assert saved.part == "lid" and saved.cals["base"].dish_px == 1000.0 and saved.cals["lid"].dish_px == 522.0
    assert saved.mm == {"base": 86.0, "lid": 90.0}
    win.dish_part_box.setCurrentIndex(0)
    assert win.cal.dish_px == 1000.0 and core.load_scales(os.path.join(save, core.CALIBRATION_NAME)).part == "base"


def test_a_second_session_remembers_both_parts_and_the_selected_one(qapp, tmp_path, monkeypatch, models_one, folders):
    monkeypatch.setenv("FUNGUS_SETTINGS_DIR", str(tmp_path))
    first = fa.MainWindow()
    ready(first, models_one, folders, scale=False)
    pick(first, 0)
    draw_dish(first, 500)
    first.dish_part_box.setCurrentIndex(1)
    first.close()
    second = fa.MainWindow()                                                  # no Save folder: this program's memory
    assert second.cal_source == "this program" and second.dish_part_box.currentData() == "lid"
    assert second.cal.dish_px == 522.0 and second.scales.cals["base"].dish_px == 1000.0
    second.close()


def test_the_trained_model_folder_in_the_project_folder_is_found_when_the_app_opens(qapp, run_dir, tmp_path, monkeypatch):
    project = tmp_path / "project"
    model_folder(project / "trained_model", run_dir["run"], ["tiny"])
    monkeypatch.setenv("FUNGUS_SETTINGS_DIR", str(tmp_path))
    monkeypatch.setenv("FUNGUS_PROJECT_DIR", str(project))
    assert fa.default_model_folder() == str(project / "trained_model")
    w = fa.MainWindow()
    w.show()
    try:
        assert w.model_box.count() == 2 and w.model_box.currentText() == "tiny"
        wait_for(lambda: w.predictor is not None, w)
        assert w.predictor is not None                                       # the only model is loaded at once
        assert not w.cfg.value("last_model_dir", "")                         # not remembered as something she chose
    finally:
        w.close()


def test_several_models_in_the_trained_model_folder_wait_for_a_choice(qapp, run_dir, tmp_path, monkeypatch):
    project = tmp_path / "project"
    model_folder(project / "trained_model", run_dir["run"], ["tiny", "tiny_b"])
    monkeypatch.setenv("FUNGUS_SETTINGS_DIR", str(tmp_path))
    monkeypatch.setenv("FUNGUS_PROJECT_DIR", str(project))
    w = fa.MainWindow()
    w.show()
    try:
        assert w.model_box.count() == 3 and w.model_box.currentIndex() == 0 and w.predictor is None
        assert "2 models" in w.model_label.text()
    finally:
        w.close()


def test_without_a_trained_model_folder_the_app_starts_empty_and_browse_still_works(win, models_one):
    assert fa.default_model_folder() == ""
    assert win.model_box.count() == 1 and win.predictor is None
    win.set_model_folder(models_one)
    assert win.model_box.count() == 2
    assert win.cfg.value("last_model_dir") == models_one


def test_an_empty_trained_model_folder_is_ignored(tmp_path, monkeypatch):
    os.makedirs(tmp_path / "project" / "trained_model" / "empty")
    monkeypatch.setenv("FUNGUS_PROJECT_DIR", str(tmp_path / "project"))
    assert fa.default_model_folder() == ""


# ----------------------------------------------------------------------------------------------- several dishes
def ready_dishes(win, models, dish_folders):
    pics, save = dish_folders
    calibrate(save, dish_px=2.0 * DISH_INNER)
    win.set_model_folder(models)
    win._set_image_dir(pics)
    win._set_save_dir(save)
    wait_for(lambda: win.file_list.count() == 3 and win.predictor is not None, win)
    idle(win)




def test_every_dish_of_a_picture_is_found_numbered_and_measured(win, models_one, dish_folders):
    ready_dishes(win, models_one, dish_folders)
    pick(win, 0)
    assert [d.number for d in win.dishes] == [1, 2, 3, 4]
    assert len(win.view._dishes) == 4 and win.view.badge_rects() == []             # circles + numbers first
    win.measure()
    idle(win)
    rows = fa.read_results(os.path.join(dish_folders[1], fa.CSV_NAME))
    assert [r["Image Name"] for r in rows] == ["IMG_0001.png"] * 4 and [r["Dish #"] for r in rows] == ["1", "2", "3", "4"]
    mm2_px = 86.0 / (2 * DISH_INNER)
    for row, radius in zip(rows, COLONIES):                                       # each dish has its own colony
        assert int(row["Fungus area (px)"]) == pytest.approx(np.pi * radius ** 2, rel=0.12)
        assert float(row["Fungus area (mm2)"]) == pytest.approx(int(row["Fungus area (px)"]) * mm2_px ** 2, abs=0.02)
        assert float(row["Fungus %"]) == pytest.approx(int(row["Fungus area (px)"]) / (np.pi * DISH_INNER ** 2) * 100, abs=0.02)
        assert float(row["Total Dish area (mm2)"]) == pytest.approx(np.pi * 43.0 ** 2, abs=0.01)
    xs = [(float(r["Dish x (px)"]), float(r["Dish y (px)"])) for r in rows]
    assert all(abs(x - cx) < 10 and abs(y - cy) < 10 for (x, y), (cx, cy) in zip(xs, FOUR_DISHES))
    assert len(win.view.badge_rects()) == 4 and len(win.view._dishes) == 4        # a panel on each dish ...
    assert "measured (4 dishes)" in status(win)
    for box, (cx, cy) in zip(win.view.badge_rects(), FOUR_DISHES):                # each panel sits on its own dish
        centre = win.view.to_widget(QPointF(cx, cy))
        assert abs(box.center().x() - centre.x()) < win.view._scale() * DISH_INNER * 1.3
        assert abs(box.center().y() - centre.y()) < win.view._scale() * DISH_INNER * 1.3
    note = win.result_note.text()
    assert note.startswith("IMG_0001.png") and all(f"Dish {n}:" in note for n in (1, 2, 3, 4))
    assert shown(win, 0) == "IMG_0001.png" and shown(win, 2) == f"{float(rows[0]['Fungus area (mm2)']):,.2f}"


def test_the_saved_overlay_has_a_panel_and_a_circle_on_every_dish(win, models_one, dish_folders):
    ready_dishes(win, models_one, dish_folders)
    pick(win, 0)
    win.measure()
    idle(win)
    saved = cv2.imread(os.path.join(dish_folders[1], "overlays", "IMG_0001_overlay.png"))
    plain = core.composite(win.image, core.overlay_layer(win._mask, win.params))
    changed = np.any(saved != plain, axis=2)
    for cx, cy in FOUR_DISHES:                                                    # something drawn in every dish's square
        square = changed[cy - 210:cy + 210, cx - 210:cx + 210]
        assert np.count_nonzero(square) > 6000
    assert np.count_nonzero(changed[:, 575:835]) == 0                             # and nothing between the dishes
    pick(win, 1)                                                                  # another picture, then back
    pick(win, 0)
    QTest.qWait(80)
    assert win._saved is not None and win.view.badge_rects() == [] and win.view._dishes == []   # it is all on the image
    assert len(win.rows["IMG_0001.png"]) == 4


def test_a_picture_with_one_dish_finds_and_numbers_it_too(win, models_one, dish_folders):
    ready_dishes(win, models_one, dish_folders)
    pick(win, 2)
    assert [(d.number, d.cut) for d in win.dishes] == [(1, False)]
    assert len(win.view._dishes) == 1 and win.view.badge_rects() == []                 # circle + number first
    win.measure()
    idle(win)
    rows = fa.read_results(os.path.join(dish_folders[1], fa.CSV_NAME))
    assert [(r["Image Name"], r["Dish #"]) for r in rows] == [("IMG_0003.png", "1")]
    assert float(rows[0]["Dish x (px)"]) == pytest.approx(700, abs=12) and rows[0]["Cut off"] == ""
    assert int(rows[0]["Fungus area (px)"]) == pytest.approx(np.pi * 100 ** 2, rel=0.12)
    (box,) = win.view.badge_rects()                                                   # one dish: the panel is top left
    corner = win.view.to_widget(QPointF(0, 0))                                        # of the image, like before ...
    assert abs(box.left() - corner.x()) < 40 * win.view._scale() + 40 and abs(box.top() - corner.y()) < 40 * win.view._scale() + 40
    assert win.badge_panels == [(fa.panel_rows(rows[0], False), None, None)]
    assert win.badge_panels[0][0][0] == ("Image Name", "IMG_0003.png")                # ... with the image name
    assert len(win.view._dishes) == 1                                                 # ... and the dish keeps its number
    assert shown(win, 0) == "IMG_0003.png" and "measured and added" in status(win)
    saved = cv2.imread(os.path.join(dish_folders[1], "overlays", "IMG_0003_overlay.png"))
    plain = core.composite(win.image, core.overlay_layer(win._mask, win.params))
    changed = np.any(saved != plain, axis=2)
    assert changed[:150, :450].sum() > 2000                                           # the panel at the top left
    assert changed[466 - 215:466 + 215, 700 - 215:700 + 215].sum() > 300              # the dashed circle and number tag


def test_measuring_a_picture_again_replaces_all_its_dish_rows_in_place(win, models_one, dish_folders):
    ready_dishes(win, models_one, dish_folders)
    for row in (0, 1, 0):
        pick(win, row)
        win.measure()
        idle(win)
    rows = fa.read_results(os.path.join(dish_folders[1], fa.CSV_NAME))
    assert [(r["Image Name"], r["Dish #"]) for r in rows] == \
        [("IMG_0001.png", str(n)) for n in (1, 2, 3, 4)] + [("IMG_0002.png", "1"), ("IMG_0002.png", "2")]
    assert [n for n, rs in win.rows.items() if len(rs) > 1] == ["IMG_0001.png", "IMG_0002.png"]


def test_without_a_dish_of_the_calibrated_size_the_whole_picture_is_one_dish(win, models_one, folders):
    ready(win, models_one, folders)                       # the plates are far bigger than the calibrated dish
    pick(win, 0)
    assert win.dishes == []
    win.measure()
    idle(win)
    rows = fa.read_results(os.path.join(folders[1], fa.CSV_NAME))
    assert [(r["Image Name"], r["Dish #"], r["Dish x (px)"]) for r in rows] == [("IMG_0001.png", "1", "")]
    assert "no round dish" in status(win)


def test_the_csv_has_only_the_wanted_columns_and_the_rest_is_kept_beside_it(tmp_path):
    path = str(tmp_path / fa.CSV_NAME)
    m = core.compute_metrics(5000, core.Calibration(1000.0, 10, 10), 86.0)
    dish = type("D", (), {"cx": 700.0, "cy": 466.5, "outer": 550.0})()
    fa.upsert(path, [fa.csv_row("a.png", m, 86.0, "tiny", "overlays/a_overlay.png", dish, 1, fa.CUT_DISH)])
    raw = core.read_rows(path)
    assert list(raw[0]) == ["Image Name", "Dish #", "Total Dish area (mm2)", "Fungus area (mm2)", "Fungus %",
                            "Fungus area (px)", "Overlay file", "Time"]
    text = open(path, encoding="utf-8").read()
    for dropped in ("Model", "Dish x", "Dish y", "Dish radius", "Cut off", "Dish %"):
        assert dropped not in text.splitlines()[0]
    again = fa.read_results(path)[0]                                       # the app still gets them back
    assert (again["Model"], again["Cut off"]) == ("tiny", fa.CUT_DISH)
    assert fa.dish_geometry(again) == (700.0, 466.5, 550.0)


def test_an_older_csv_keeps_its_dish_positions_when_its_columns_are_dropped(tmp_path):
    path = str(tmp_path / fa.CSV_NAME)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        fh.write("Image Name,Dish #,Total Dish area (mm2),Fungus area (mm2),Dish %,Fungus area (px),Model,Overlay file,"
                 "Time,Dish x (px),Dish y (px),Dish radius (px),Cut off\n")
        fh.write("old.png,1,5808.80,100.00,1.72,3000,tiny,overlays/o.png,2026-01-01 10:00:00,640.0,400.0,540.0,\n")
    m = core.compute_metrics(5000, core.Calibration(1000.0, 10, 10), 86.0)
    fa.upsert(path, [fa.csv_row("new.png", m, 86.0, "tiny", "o.png")])      # rewrites the file with the new columns
    assert "Dish x" not in open(path, encoding="utf-8").readline()
    old = fa.read_results(path)[0]
    assert old["Image Name"] == "old.png" and old["Fungus %"] == "1.72"
    assert fa.dish_geometry(old) == (640.0, 400.0, 540.0) and old["Model"] == "tiny"


def test_a_csv_from_before_the_dishes_is_still_read_and_gets_dish_1(tmp_path):
    path = str(tmp_path / fa.CSV_NAME)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        fh.write("Image Name,Total Dish area (mm2),Fungus area (mm2),Dish %,Fungus area (px),Model,Overlay file,Time\n")
        fh.write("old.png,5808.80,100.00,1.72,3000,tiny,overlays/old_overlay.png,2026-01-01 10:00:00\n")
    grouped = fa.group_rows(fa.read_results(path))
    assert list(grouped) == ["old.png"] and fa.dish_number(grouped["old.png"][0]) == 1
    m = core.compute_metrics(5000, core.Calibration(1000.0, 10, 10), 86.0)
    fa.upsert(path, [fa.csv_row("new.png", m, 86.0, "run1", "o.png")])
    rows = fa.read_results(path)
    assert [(r["Image Name"], r["Dish #"]) for r in rows] == [("old.png", "1"), ("new.png", "1")]
    assert rows[0]["Fungus area (px)"] == "3000"
    assert rows[0]["Fungus %"] == "1.72"                                   # the old "Dish %" column, under its new name


def test_the_dish_rows_of_a_picture_are_grouped_in_dish_order():
    rows = [{"Image Name": "a", "Dish #": "2"}, {"Image Name": "b", "Dish #": "1"}, {"Image Name": "a", "Dish #": "1"},
            {"Image Name": "a", "Dish #": "10"}]
    grouped = fa.group_rows(rows)
    assert [r["Dish #"] for r in grouped["a"]] == ["1", "2", "10"] and list(grouped) == ["a", "b"]


def test_the_panel_of_a_dish_says_which_dish_and_sits_in_the_same_place_with_the_same_text_size_on_every_dish():
    m = core.compute_metrics(8000, core.Calibration(380.0, W, H), 86.0)
    dishes = [core.Dish(n, cx, cy, r, 190.0, n == 2) for n, ((cx, cy), r) in enumerate(zip(FOUR_DISHES, (209, 215, 209, 209)), 1)]
    rows = [fa.csv_row("p.png", m, 86.0, "run1", "o.png", d, d.number, fa.CUT_DISH if d.cut else "") for d in dishes]
    panels = fa.dish_panels((H, W, 3), rows)
    assert [p[0][0] for p in panels] == [("Dish", "Dish 1"), ("Dish", "Dish 2 (cut off)"), ("Dish", "Dish 3"), ("Dish", "Dish 4")]
    assert len({round(p[1], 6) for p in panels}) == 1                          # one text size on all the panels
    for (_rows, _k, at), d in zip(panels, dishes):                              # always on the top left of its dish
        assert at == pytest.approx((d.cx - d.outer, d.cy - d.outer))
    near_edge = core.Dish(1, 30.0, 30.0, 209.0, 190.0, True)                    # a dish that is mostly outside the picture
    pair = [fa.csv_row("p.png", m, 86.0, "r", "o.png", near_edge, 1, fa.CUT_DISH), rows[3]]
    (_r, _k, at), _second = fa.dish_panels((H, W, 3), pair)
    assert at[0] >= 0 and at[1] >= 0                                            # the panel stays inside the picture
    one = fa.dish_panels((H, W, 3), rows[:1])                                   # one dish found: the panel is at the top left
    assert one == [(fa.panel_rows(rows[0], False), None, None)] and one[0][0][0][0] == "Image Name"   # of the image
    assert [c[0] for c in fa.dish_circles(rows[:1])] == [1]                     # (its circle and number stay on the dish)
    none = dict(rows[0], **{"Dish x (px)": "", "Dish y (px)": "", "Dish radius (px)": ""})    # no dish found
    assert fa.dish_panels((H, W, 3), [none]) == [(fa.panel_rows(none, False), None, None)]
    assert fa.dish_panels((H, W, 3), [none])[0][0][0][0] == "Image Name" and fa.dish_circles([none]) == []
    assert [c[0] for c in fa.dish_circles(rows)] == [1, 2, 3, 4]


def test_the_dish_numbers_stay_on_the_dishes_after_measuring_and_are_burned_into_the_saved_overlay(win, models_one, dish_folders):
    ready_dishes(win, models_one, dish_folders)
    pick(win, 0)
    win.measure()
    idle(win)
    assert [n for n, *_ in win.view._dishes] == [1, 2, 3, 4] and len(win.view.badge_rects()) == 4   # numbers + panels
    saved = cv2.imread(os.path.join(dish_folders[1], "overlays", "IMG_0001_overlay.png"))
    plain = core.composite(win.image, core.overlay_layer(win._mask, win.params))
    changed = np.any(saved != plain, axis=2)
    for cx, cy in FOUR_DISHES:                                                   # the number tag at the bottom of each dish
        tag = changed[int(cy + 0.74 * 209):int(cy + 0.94 * 209), int(cx - 0.12 * 209):int(cx + 0.12 * 209)]
        assert tag.mean() > 0.6
        assert saved[int(cy + 0.74 * 209):int(cy + 0.94 * 209), int(cx - 0.12 * 209):int(cx + 0.12 * 209)].max() > 200   # white digit
    pick(win, 1)
    pick(win, 0)
    QTest.qWait(80)
    assert win._saved is not None and win.view._dishes == []                    # the saved image shows its own numbers


def test_one_model_run_gives_each_dish_its_own_colony(win, models_one, dish_folders):
    ready_dishes(win, models_one, dish_folders)
    pick(win, 0)
    regions = [core.dish_region(win.image.shape, d) for d in win.dishes]
    masks = win.predictor.masks(win.image, regions)
    assert len(masks) == 4
    for mask, region, radius in zip(masks, regions, COLONIES):
        assert not np.any(mask[region == 0])                                   # nothing outside its own dish
        assert np.count_nonzero(mask) == pytest.approx(np.pi * radius ** 2, rel=0.12)
    both = win.predictor.masks(win.image, [regions[0]])
    assert np.count_nonzero(both[0]) == np.count_nonzero(masks[0])


def test_the_formulas_say_they_are_for_dish_1_when_there_are_several(win, models_one, dish_folders):
    ready_dishes(win, models_one, dish_folders)
    pick(win, 0)
    win.measure()
    idle(win)
    win._show_formulas()
    assert "numbers are for Dish 1 (of several)" in win.formulas.text.toPlainText()


# ----------------------------------------------------------------------------------------------- dishes cut off
@pytest.fixture
def cut_folders(tmp_path):
    """One picture whose right dish runs off the edge (its colony is in view), one whose colony is cut off too."""
    pics, save = tmp_path / "cut_pictures", tmp_path / "cut_results"
    pics.mkdir()
    save.mkdir()
    make_dishes(str(pics / "IMG_0001.png"), [(400, 466), (1320, 466)], [90, 60])
    make_dishes(str(pics / "IMG_0002.png"), [(400, 466), (1380, 466)], [90, 60], seed=1)
    make_dishes(str(pics / "IMG_0003.png"), [(400, 466), (900, 466)], [90, 40], seed=2)
    return str(pics), str(save)


def test_a_dish_cut_off_by_the_edge_is_numbered_measured_and_flagged(win, models_one, cut_folders):
    ready_dishes(win, models_one, cut_folders)
    pick(win, 0)
    assert [(d.number, d.cut) for d in win.dishes] == [(1, False), (2, True)]
    assert len(win.view._dishes) == 2                                             # the cut dish has its circle too
    win.measure()
    idle(win)
    rows = fa.read_results(os.path.join(cut_folders[1], fa.CSV_NAME))
    assert [(r["Dish #"], r["Cut off"]) for r in rows] == [("1", ""), ("2", fa.CUT_DISH)]
    assert int(rows[1]["Fungus area (px)"]) == pytest.approx(np.pi * 60 ** 2, rel=0.2)    # its colony is in view
    assert float(rows[1]["Total Dish area (mm2)"]) == float(rows[0]["Total Dish area (mm2)"])   # the whole dish
    assert float(rows[1]["Dish x (px)"]) == pytest.approx(1320, abs=25)
    assert [p[0][0] for p in win.badge_panels] == [("Dish", "Dish 1"), ("Dish", "Dish 2 (cut off)")]
    assert "Dish 2 runs off the edge" in status(win) and "cut off" in status(win)
    saved = cv2.imread(os.path.join(cut_folders[1], "overlays", "IMG_0001_overlay.png"))
    assert saved is not None and saved.shape == win.image.shape


def test_a_colony_that_is_cut_off_too_is_flagged_as_such(win, models_one, cut_folders):
    ready_dishes(win, models_one, cut_folders)
    pick(win, 1)
    win.measure()
    idle(win)
    rows = fa.read_results(os.path.join(cut_folders[1], fa.CSV_NAME))
    assert [(r["Dish #"], r["Cut off"]) for r in rows] == [("1", ""), ("2", fa.CUT_COLONY)]
    assert "Dish 2 runs off the edge" in status(win)


def test_dishes_that_are_all_in_view_have_an_empty_cut_off_column(win, models_one, cut_folders):
    ready_dishes(win, models_one, cut_folders)
    pick(win, 2)
    win.measure()
    idle(win)
    rows = fa.read_results(os.path.join(cut_folders[1], fa.CSV_NAME))
    assert [r["Cut off"] for r in rows] == ["", ""] and "measured (2 dishes)" in status(win)
    assert [p[0][0][1] for p in win.badge_panels] == ["Dish 1", "Dish 2"]


# ----------------------------------------------------------------------------------------------- nothing slow on the window thread
@pytest.fixture
def find_log(monkeypatch):
    """Records the thread and the picture of every dish search (the real search still runs, a little slowed down)."""
    import threading
    import time
    calls = []
    real = core.find_dishes

    def spy(image, dish_px):
        calls.append(threading.get_ident())
        time.sleep(0.4)
        return real(image, dish_px)
    monkeypatch.setattr(core, "find_dishes", spy)
    return calls


def test_the_dishes_are_looked_for_in_a_background_thread_and_the_picture_shows_at_once(win, models_one, dish_folders, find_log):
    import threading
    ready_dishes(win, models_one, dish_folders)
    del find_log[:]
    win.file_list.setCurrentRow(0)
    wait_for(lambda: win.image is not None, win)
    assert not win._dishes_known() and win.dishes == [] and win.view.badge_rect() is None      # still searching ...
    assert win.view._base is not None                                                          # ... the picture is there
    wait_for(win._dishes_known, win)
    idle(win)
    assert [d.number for d in win.dishes] == [1, 2, 3, 4] and len(win.view._dishes) == 4        # circles + numbers appear
    assert find_log and threading.get_ident() not in find_log                                    # never on this thread


def test_measure_while_the_dishes_are_still_being_looked_for_finds_them_in_the_job(win, models_one, dish_folders, find_log):
    import threading
    ready_dishes(win, models_one, dish_folders)
    del find_log[:]
    win.file_list.setCurrentRow(0)
    wait_for(lambda: win.image is not None, win)
    win.measure()                                                      # the search of the io thread is not done yet
    idle(win)
    rows = fa.read_results(os.path.join(dish_folders[1], fa.CSV_NAME))
    assert [r["Dish #"] for r in rows] == ["1", "2", "3", "4"]
    assert threading.get_ident() not in find_log
    assert win._dishes_known() and len(win.dishes) == 4 and len(win.view.badge_rects()) == 4


def test_a_picture_is_searched_once_and_its_saved_overlay_is_read_once(win, models_one, dish_folders, find_log, monkeypatch):
    ready_dishes(win, models_one, dish_folders)
    pick(win, 0)
    win.measure()
    idle(win)
    pick(win, 1)                                                        # both pictures have been on screen now
    del find_log[:]
    reads = []
    real = cv2.imdecode
    monkeypatch.setattr(cv2, "imdecode", lambda *a, **k: reads.append(1) or real(*a, **k))
    for row in (0, 1, 0, 1, 0):
        pick(win, row)
    QTest.qWait(80)
    assert win._saved is not None and win.rel == "IMG_0001.png"        # the measured picture shows its saved overlay
    assert find_log == [] and reads == []                               # nothing searched or decoded again


def test_a_new_dish_size_searches_again_but_the_same_size_does_not(win, models_one, dish_folders, find_log):
    ready_dishes(win, models_one, dish_folders)
    pick(win, 0)
    first = len(find_log)
    win._update_dish_overlay()
    win._update_dish_overlay()
    assert len(find_log) == first                                       # remembered
    win.cal = core.Calibration(2.0 * DISH_INNER + 60, W, H, (W / 2, H / 2), "test", "base")
    win._update_dish_overlay()
    wait_for(win._dishes_known, win)
    idle(win)
    assert len(find_log) == first + 1


# ----------------------------------------------------------------------------------------------- Measure All
def test_measure_all_measures_every_image_with_a_progress_bar(win, models_one, dish_folders):
    ready_dishes(win, models_one, dish_folders)
    assert win.measure_all_btn.text() == "Measure All" and win.measure_all_btn.isEnabled()
    assert not win.progress.isVisible()
    pick(win, 1)                                                         # an image is on screen while it runs
    win.measure_all_btn.click()
    assert win._measuring and win.measure_all_btn.text() == "Stop" and win.progress.isVisible()
    assert win.progress.maximum() == 3 and not win.measure_btn.isEnabled()
    assert not win.model_box.isEnabled() and not win.image_edit.isEnabled() and not win.save_edit.isEnabled()
    idle(win)
    rows = fa.read_results(os.path.join(dish_folders[1], fa.CSV_NAME))
    assert sorted({r["Image Name"] for r in rows}) == ["IMG_0001.png", "IMG_0002.png", "IMG_0003.png"]
    assert len(rows) == 4 + 2 + 1                                        # one row per dish
    assert not win.progress.isVisible() and win.measure_all_btn.text() == "Measure All"
    assert win.model_box.isEnabled() and win.image_edit.isEnabled() and win.measure_btn.isEnabled()
    assert "3 of 3" in status(win)
    assert all(win.file_list.item(i).text().startswith("✓") for i in range(3))
    assert win._mask is not None and win.rel == "IMG_0002.png"           # the image on screen shows its outline
    assert len(os.listdir(os.path.join(dish_folders[1], fa.OVERLAY_DIR))) == 3        # one overlay per image


def test_measure_all_gives_the_same_numbers_as_measure(win, models_one, dish_folders):
    ready_dishes(win, models_one, dish_folders)
    pick(win, 0)
    win.measure()
    idle(win)
    one = {r["Dish #"]: r["Fungus area (px)"] for r in fa.read_results(os.path.join(dish_folders[1], fa.CSV_NAME))}
    win.measure_all()
    idle(win)
    again = {r["Dish #"]: r["Fungus area (px)"] for r in fa.read_results(os.path.join(dish_folders[1], fa.CSV_NAME))
             if r["Image Name"] == "IMG_0001.png"}
    assert again == one


def test_measure_all_can_be_stopped(win, models_one, dish_folders):
    ready_dishes(win, models_one, dish_folders)
    win.measure_all()
    win.measure_all()                                                    # the button is Stop now
    assert win.measure_all_btn.text() == "Stopping…" and not win.measure_all_btn.isEnabled()
    idle(win)
    rows = fa.read_results(os.path.join(dish_folders[1], fa.CSV_NAME))
    assert {r["Image Name"] for r in rows} == {"IMG_0001.png"}           # the image in progress was finished
    assert "stopped" in status(win) and win.measure_all_btn.text() == "Measure All" and win._batch is None


def test_measure_all_needs_a_model_and_images_and_a_save_folder(win, models_one, dish_folders):
    assert not win.measure_all_btn.isEnabled() and not win.act_measure_all.isEnabled()
    pics, save = dish_folders
    win.set_model_folder(models_one)
    win._set_image_dir(pics)
    wait_for(lambda: win.file_list.count() == 3 and win.predictor is not None, win)
    idle(win)
    assert win.measure_all_btn.isEnabled()
    win.measure_all()                                                    # no Save folder yet
    assert "Save folder" in status(win) and win._batch is None


def test_measure_all_goes_on_when_one_image_fails(win, models_one, dish_folders, monkeypatch):
    ready_dishes(win, models_one, dish_folders)
    real = fa.measure_job

    def flaky(predictor, image, rel, *args, **kwargs):
        if rel == "IMG_0002.png":
            raise ValueError("bad pixels")
        return real(predictor, image, rel, *args, **kwargs)

    monkeypatch.setattr(fa, "measure_job", flaky)
    win.measure_all()
    idle(win)
    rows = fa.read_results(os.path.join(dish_folders[1], fa.CSV_NAME))
    assert {r["Image Name"] for r in rows} == {"IMG_0001.png", "IMG_0003.png"}
    assert "2 of 3" in status(win) and "IMG_0002.png" in status(win) and "bad pixels" in status(win)
    assert win._batch is None


def test_measure_all_stops_when_the_csv_is_open_in_excel(win, models_one, dish_folders, monkeypatch):
    ready_dishes(win, models_one, dish_folders)

    def locked(*_a, **_k):
        raise PermissionError

    monkeypatch.setattr(fa, "upsert", locked)
    win.measure_all()
    idle(win)
    assert "Excel" in status(win) and "Measure All again" in status(win) and "1 of 3" in status(win)
    assert win._batch is None and win.measure_all_btn.isEnabled()


def test_the_dish_scale_cannot_be_started_while_measure_all_runs(win, models_one, dish_folders):
    ready_dishes(win, models_one, dish_folders)
    pick(win, 0)
    win.measure_all()
    assert not win.act_dish.isEnabled()
    win._start_calibration()
    assert not win._calibrating and "Measure All" in status(win)
    idle(win)
    assert win.act_dish.isEnabled()
