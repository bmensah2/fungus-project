"""Tests for fungus_train and the training window (run: python -m pytest tests/test_train.py -q).  Synthetic data only."""
import csv
import json
import os
import sys
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import numpy as np
import pytest

from fungus import core
from fungus import train as ft

W, H = 320, 213


def make_dataset(root, n=12, checked=None, size=(W, H), start=1, radii=(0.18, 0.28)):
    """n small plates (pale disc colony on grey agar) in the layout the measuring program writes (colony radius =
    ``radii`` x the picture height)."""
    ds = os.path.join(str(root), "dataset")
    os.makedirs(os.path.join(ds, "images"))
    os.makedirs(os.path.join(ds, "masks"))
    rng = np.random.default_rng(1)
    rows = []
    w, h = size
    yy, xx = np.mgrid[:h, :w]
    for i in range(start, start + n):
        cx, cy, r = w * rng.uniform(0.35, 0.65), h * rng.uniform(0.4, 0.6), h * rng.uniform(*radii)
        d = np.hypot(xx - cx, yy - cy)
        img = np.full((h, w, 3), (140, 130, 120), np.float32)
        img[d <= r] = (225, 230, 230)
        img += rng.normal(0, 3, img.shape)
        mask = ((d <= r) * 255).astype(np.uint8)
        stem = f"IMG_{i:04d}"
        cv2.imwrite(os.path.join(ds, "images", stem + ".png"), np.clip(img, 0, 255).astype(np.uint8))
        cv2.imwrite(os.path.join(ds, "masks", stem + ".png"), mask)
        rows.append({"image_file": stem + ".JPG", "stem": stem, "image": f"images/{stem}.png",
                     "mask": f"masks/{stem}.png", "method": "sam" if i % 2 else "threshold",
                     "checked": "0" if checked and i in checked else "1", "area_pixels": int(np.count_nonzero(mask))})
    with open(os.path.join(ds, core.MANIFEST_NAME), "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=core.MANIFEST_FIELDS, restval="")
        writer.writeheader()
        writer.writerows(rows)
    return ds


def small_cfg(**kw):
    base = dict(arch="unet_small", pretrained=False, long_side=160, patch=96, patches_per_image=2, batch=4,
                epochs=3, patience=5, lr=3e-3)
    base.update(kw)
    return ft.TrainConfig(**base)


@pytest.fixture
def ds(tmp_path):
    return make_dataset(tmp_path)


# ----------------------------------------------------------------------------------------------- data and split
def test_the_manifest_is_read_and_unchecked_or_missing_pictures_are_left_out(tmp_path):
    ds = make_dataset(tmp_path, n=6, checked={2})
    os.remove(os.path.join(ds, "masks", "IMG_0005.png"))
    samples, notes = ft.load_samples(ds)
    assert [s.stem for s in samples] == ["IMG_0001", "IMG_0003", "IMG_0004", "IMG_0006"]
    assert any("checked=0" in n for n in notes) and any("IMG_0005" in n for n in notes)
    assert len(ft.load_samples(ds, only_checked=False)[0]) == 5


def test_a_folder_without_a_manifest_says_what_to_choose(tmp_path):
    with pytest.raises(FileNotFoundError, match="dataset"):
        ft.load_samples(str(tmp_path))


def test_consecutive_pictures_share_a_group_and_a_group_is_never_split(ds):
    samples, _ = ft.load_samples(ds)
    ft.assign_groups(samples, 2)
    assert [s.group for s in samples] == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
    for seed in range(20):
        split = ft.make_split(samples, 0.2, 0.2, seed)
        assert ft.check_split(samples, split) == []
        assert sorted(sum(split.values(), [])) == sorted(s.stem for s in samples)
        assert len(split["val"]) == 2 and len(split["test"]) == 2 and len(split["train"]) == 8
    assert ft.make_split(samples, 0.2, 0.2, 1) == ft.make_split(samples, 0.2, 0.2, 1)
    assert len({json.dumps(ft.make_split(samples, 0.2, 0.2, seed)) for seed in range(20)}) > 3     # the seed changes it


def test_check_split_finds_leakage_and_an_empty_train_set(ds):
    samples, _ = ft.load_samples(ds)
    ft.assign_groups(samples, 2)
    bad = {"train": ["IMG_0001"], "val": ["IMG_0002"], "test": []}
    assert any("leakage" in p for p in ft.check_split(samples, bad))
    assert any("empty" in p for p in ft.check_split(samples, {"train": [], "val": ["IMG_0001"], "test": []}))


def test_tiny_datasets_still_get_a_train_set(tmp_path):
    ds = make_dataset(tmp_path, n=4)
    samples, _ = ft.load_samples(ds)
    ft.assign_groups(samples, 2)
    split = ft.make_split(samples, 0.2, 0.2, 0)
    assert split["train"] and ft.check_split(samples, split) == [] and not split["val"] and not split["test"]


# ----------------------------------------------------------------------------------------------- pictures, augmentation
def test_pairs_are_shrunk_to_the_long_side_and_stay_aligned(ds):
    sample = ft.load_samples(ds)[0][0]
    img, mask = ft.read_pair(sample, 160)
    assert img.shape == (106, 160, 3) and mask.shape == (106, 160) and set(np.unique(mask)) <= {0, 1}
    full_img, full_mask = ft.read_pair(sample)
    assert full_img.shape[:2] == (H, W) and abs(int(mask.sum()) * (W / 160) ** 2 - int(full_mask.sum())) < 0.05 * full_mask.sum()


def test_augmented_crops_have_the_patch_size_keep_the_label_and_are_reproducible(ds):
    sample = ft.load_samples(ds)[0][0]
    img, mask = ft.read_pair(sample, 160)
    cfg = small_cfg()
    a1 = ft.augment(img, mask, cfg, np.random.default_rng(5))
    a2 = ft.augment(img, mask, cfg, np.random.default_rng(5))
    assert a1[0].shape == (96, 96, 3) and a1[1].shape == (96, 96) and a1[0].dtype == np.uint8
    assert np.array_equal(a1[0], a2[0]) and np.array_equal(a1[1], a2[1])
    inside = [ft.augment(img, mask, cfg, np.random.default_rng(i))[1].any() for i in range(40)]
    assert sum(inside) > 25                                          # most crops contain the colony
    plain = small_cfg(aug_flip=False, aug_rotate=False, aug_scale=False, aug_color=False, aug_noise=False)
    p_img, p_mask = ft.augment(img, mask, plain, np.random.default_rng(0))
    assert p_img.shape == (96, 96, 3)
    # with no augmentation the colour of the colony pixels is the picture's own
    assert abs(float(p_img[p_mask > 0].mean()) - float(img[mask > 0].mean())) < 1.5


def _loader_cache(ds, cfg):
    samples = ft.load_samples(ds)[0]
    return {s.stem: ft.read_pair(s, cfg.long_side) for s in samples}


def test_batch_loader_gives_the_same_batches_with_any_number_of_threads(ds):
    cfg = small_cfg(batch=5)
    cache = _loader_cache(ds, cfg)
    stems = sorted(cache)

    def run(workers):
        loader = ft.BatchLoader(cache, stems, cfg, np.random.default_rng(11), workers)
        return [(x.numpy(), y) for x, y in loader.epoch(7)]

    one, many = run(1), run(8)
    assert len(one) == 7 and one[0][0].shape == (5, 3, 96, 96) and one[0][1].shape == (5, 1, 96, 96)
    assert one[0][0].dtype == np.float32 and one[0][1].dtype == np.float32
    for (x1, y1), (x2, y2) in zip(one, many):
        assert np.array_equal(x1, x2) and np.array_equal(y1, y2)
    different = run(1)
    again = ft.BatchLoader(cache, stems, cfg, np.random.default_rng(12), 1)
    assert not np.array_equal(different[0][0], next(again.epoch(1))[0].numpy())      # another seed, other crops


def test_batch_loader_can_be_closed_early_and_reused(ds):
    cfg = small_cfg(batch=3)
    cache = _loader_cache(ds, cfg)
    loader = ft.BatchLoader(cache, sorted(cache), cfg, np.random.default_rng(0), 4)
    batches = loader.epoch(50)
    next(batches)
    batches.close()                                                  # like pressing Stop: no hang, nothing left running
    assert sum(1 for _ in loader.epoch(3)) == 3
    assert ft.BatchLoader(cache, sorted(cache), cfg, np.random.default_rng(0), 0).workers >= 1       # 0 = automatic


def test_batch_loader_passes_on_a_failing_crop(ds, monkeypatch):
    cfg = small_cfg()
    cache = _loader_cache(ds, cfg)

    def broken(*_a, **_k):
        raise ValueError("bad crop")

    monkeypatch.setattr("fungus.train.data.augment", broken)
    loader = ft.BatchLoader(cache, sorted(cache), cfg, np.random.default_rng(0), 2)
    with pytest.raises(ValueError, match="bad crop"):
        list(loader.epoch(2))


def test_postprocess_keeps_the_largest_blob_and_fills_holes():
    m = np.zeros((100, 100), np.uint8)
    m[20:70, 20:70] = 255
    m[40:45, 40:45] = 0                                             # a hole
    m[85:90, 85:90] = 255                                           # a stray blob
    out = ft.postprocess(m, "largest")
    assert out[42, 42] == 255 and out[87, 87] == 0
    assert ft.postprocess(m, "none")[42, 42] == 0 and ft.postprocess(m, "none")[87, 87] == 255
    big = np.zeros((200, 200), np.uint8)
    big[10:60, 10:60] = 255
    big[120:180, 120:180] = 255
    assert ft.postprocess(big, "all")[150, 150] == 255 and ft.postprocess(big, "largest")[30, 30] == 0
    assert not ft.postprocess(np.zeros((9, 9), np.uint8)).any()


def test_mask_metrics():
    a = np.zeros((10, 10), np.uint8)
    a[:5] = 255
    b = np.zeros((10, 10), np.uint8)
    b[:6] = 255
    m = ft.mask_metrics(b, a)
    assert m["true_area"] == 50 and m["pred_area"] == 60 and m["area_error_pct"] == pytest.approx(20.0)
    assert m["iou"] == pytest.approx(50 / 60) and m["dice"] == pytest.approx(100 / 110)
    assert ft.mask_metrics(a, a)["dice"] == 1.0


# ----------------------------------------------------------------------------------------------- models
@pytest.mark.parametrize("arch", ["unet_small", "unet_resnet18"])
def test_both_models_give_one_logit_per_pixel(arch):
    torch = pytest.importorskip("torch")
    model = ft.build_model(arch, pretrained=False)
    assert model.encoder is not None and model.decoder is not None
    out = model(torch.zeros(2, 3, 96, 128))
    assert out.shape == (2, 1, 96, 128)


def test_a_picture_of_any_size_gets_a_probability_map_of_its_own_size():
    pytest.importorskip("torch")
    model = ft.build_model("unet_small", False)
    prob = ft.infer_prob(model, np.zeros((101, 143, 3), np.uint8), "cpu", long_side=96)
    assert prob.shape == (101, 143) and 0 <= prob.min() and prob.max() <= 1


# ----------------------------------------------------------------------------------------------- a real (tiny) run
@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    pytest.importorskip("torch")
    root = tmp_path_factory.mktemp("run")
    ds = make_dataset(root)
    run = ft.new_run_dir(str(root / "runs"), "first") if os.path.isdir(root / "runs") else None
    os.makedirs(root / "runs", exist_ok=True)
    run = ft.new_run_dir(str(root / "runs"), "first")
    logs, rows = [], []
    metrics = ft.train(small_cfg(epochs=8, lr=5e-3), ds, run, log=logs.append, on_epoch=rows.append)
    return {"root": str(root), "ds": ds, "run": run, "metrics": metrics, "logs": logs, "rows": rows}


def test_training_writes_everything_a_run_needs(trained):
    run = trained["run"]
    for name in ("config.json", "split.json", "history.csv", "model.pt", "metrics.json", "predictions.csv"):
        assert os.path.isfile(os.path.join(run, name)), name
    assert len(os.listdir(os.path.join(run, "predictions"))) == 12
    assert len(trained["rows"]) == len(ft.read_csv(os.path.join(run, "history.csv"))) == trained["metrics"]["epochs_run"]
    split = json.load(open(os.path.join(run, "split.json")))
    assert set(split["train"]) | set(split["val"]) | set(split["test"]) == {f"IMG_{i:04d}" for i in range(1, 13)}
    assert any("Best epoch" in line for line in trained["logs"])


def test_the_model_learns_the_colony(trained):
    s = trained["metrics"]["splits"]
    assert s["train"]["dice"] > 0.8 and s["test"]["dice"] > 0.7
    assert s["test"]["area_error_abs_pct"] < 25


def test_a_saved_run_predicts_on_new_pictures_without_the_training_code_state(trained):
    pred = ft.Predictor(trained["run"])
    img = cv2.imread(os.path.join(trained["ds"], "images", "IMG_0001.png"))
    mask = pred.mask(img)
    true = cv2.imread(os.path.join(trained["ds"], "masks", "IMG_0001.png"), 0)
    assert mask.shape == true.shape and ft.mask_metrics(mask, true)["dice"] > 0.7
    assert ft.list_runs(os.path.dirname(trained["run"]))[0]["name"] == "first"


def test_predict_folder_writes_masks_overlays_and_a_csv_with_areas(trained, tmp_path):
    pred = ft.Predictor(trained["run"])
    files = [os.path.join(trained["ds"], "images", f"IMG_000{i}.png") for i in (1, 2)]
    rows = ft.predict_folder(pred, files, str(tmp_path / "out"), cal=core.Calibration(dish_px=300, width=1400, height=933),
                             dish_mm=86.0)
    assert len(rows) == 2 and os.path.isfile(tmp_path / "out" / "masks" / "IMG_0001_pred_mask.png")
    assert os.path.isfile(tmp_path / "out" / "overlays" / "IMG_0002_pred.png")
    got = ft.read_csv(str(tmp_path / "out" / "predictions.csv"))
    assert got[0]["area_pixels"] and got[0]["area_mm2"] == ""         # the scale is for 1400x933 pictures, these are small


def test_fine_tuning_makes_a_new_run_and_never_changes_the_original(trained):
    run = trained["run"]
    before = open(os.path.join(run, "model.pt"), "rb").read()
    new = ft.new_run_dir(os.path.dirname(run), "tuned")
    cfg = small_cfg(epochs=2, lr=1e-3, init_from=run, fine_tune="decoder")
    ft.train(cfg, trained["ds"], new, log=lambda *_: None)
    assert open(os.path.join(run, "model.pt"), "rb").read() == before
    assert ft.load_run(new)["config"]["init_from"] == run and os.path.isfile(os.path.join(new, "model.pt"))
    # frozen encoder: its weights are the original's weights
    import torch
    a, b = ft.read_model_file(os.path.join(run, "model.pt"))[0], ft.read_model_file(os.path.join(new, "model.pt"))[0]
    enc = [k for k in a if k.startswith("encoder.") and a[k].dtype.is_floating_point and "running" not in k]
    assert enc and all(torch.equal(a[k], b[k]) for k in enc)
    assert any(not torch.equal(a[k], b[k]) for k in a if k.startswith("decoder.") and a[k].dtype.is_floating_point)


def test_a_run_name_that_exists_gets_a_new_folder(tmp_path):
    first = ft.new_run_dir(str(tmp_path), "run one")
    second = ft.new_run_dir(str(tmp_path), "run one")
    assert first != second and os.path.isdir(first) and os.path.isdir(second)
    assert os.path.basename(ft.new_run_dir(str(tmp_path), "../bad:name")).startswith("bad")


def test_stopping_early_keeps_the_best_model_so_far(ds, tmp_path):
    pytest.importorskip("torch")
    stop = threading.Event()
    run = ft.new_run_dir(str(tmp_path), "stopped")
    metrics = ft.train(small_cfg(epochs=50), ds, run, log=lambda *_: None, stop=stop,
                       on_epoch=lambda row: stop.set() if row["epoch"] >= 2 else None)
    assert metrics["stopped"] and metrics["epochs_run"] == 2 and os.path.isfile(os.path.join(run, "model.pt"))


# ----------------------------------------------------------------------------------------------- the window
from PyQt5.QtTest import QTest                                       # noqa: E402
from PyQt5.QtWidgets import QApplication, QDialog, QMessageBox       # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("FUNGUS_SETTINGS_DIR", str(tmp_path))
    monkeypatch.setenv("FUNGUS_PROJECT_DIR", str(tmp_path / "project"))
    (tmp_path / "project").mkdir()
    from apps.training_studio import main as ta
    w = ta.TrainWindow()
    w.show()
    w.root = tmp_path
    w.ds = make_dataset(tmp_path)
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: QMessageBox.Ok))
    yield w
    w.close()


def wait_for(win, cond, seconds=120):
    import time
    end = time.time() + seconds
    while time.time() < end:
        QApplication.processEvents()
        if cond():
            return True
        QTest.qWait(40)
    return False


def tiny_settings(win):
    win.long_side.setValue(256)                                      # the window's minimum
    win.patch.setCurrentText("192")
    win.patches_per_image.setValue(2)
    win.arch.setCurrentIndex(win.arch.findData("unet_small"))
    win.epochs.setValue(4)
    win.batch.setValue(4)
    win.lr.setValue(0.005)
    win.patience.setValue(10)


def idle(win):
    return win.job is None or not win.job.isRunning()


def test_the_window_starts_empty_with_the_hslab_tab_layout(win):
    assert win.dataset_dir == "" and win.data_edit.text() == "" and win.runs_edit.text() == ""
    assert [win.top_tabs.tabText(i) for i in range(2)] == ["Pipeline", "Evaluate && Predict"]
    assert [win.pipe_tabs.tabText(i) for i in range(4)] == ["Data && Calibration", "Preprocess", "Split", "Models"]
    assert [win.eval_tabs.tabText(i) for i in range(7)] == ["Log", "Summary", "Runs", "Training", "Prediction",
                                                            "Visualization", "Predict"]
    assert not win.start_btn.isEnabled() and "dataset" in win.start_note.text().lower()


def test_loading_a_dataset_fills_the_table_the_split_and_the_viewer(win):
    win.set_dataset(win.ds)
    assert win.data_table.rowCount() == 12 and "12 pictures" in win.data_summary.text()
    assert win.split_table.rowCount() == 6 and "no group is shared" in win.split_label.text().lower()
    win.data_table.selectRow(3)
    assert "IMG_0004" in win.data_caption.text()
    assert win.start_btn.isEnabled()
    win.set_dataset(str(win.root))                                   # a folder without a manifest
    assert win.samples == [] and "manifest" in win.data_summary.text().lower() and not win.start_btn.isEnabled()


def test_a_group_moved_by_hand_keeps_the_leak_check_honest(win):
    win.set_dataset(win.ds)
    group0 = [s.stem for s in win.samples if s.group == 0]
    for name in ft.SPLITS:
        win.split[name] = [x for x in win.split[name] if x not in group0]
    win.split["train"] += group0[:1]
    win.split["val"] += group0[1:]
    win._fill_split()
    assert "leakage" in win.split_label.text()
    assert not win.start_btn.isEnabled() or "problem" in win.start_note.text().lower()


def test_augmentation_preview_makes_a_picture(win):
    win.set_dataset(win.ds)
    win.long_side.setValue(256)
    win._preview_augment()
    assert win.pre_view._base is not None and "network sees" in win.pre_label.text()


def test_settings_are_remembered_but_not_the_folders(win, qapp):
    from apps.training_studio import main as ta
    win.set_dataset(win.ds)
    win.epochs.setValue(7)
    win.seed.setValue(11)
    win.close()
    again = ta.TrainWindow()
    assert again.epochs.value() == 7 and again.seed.value() == 11
    assert again.dataset_dir == "" and again.data_edit.text() == "" and again.runs_edit.text() == ""
    assert again._start_dir("dataset_dir")() == os.path.dirname(win.ds) or again._start_dir("dataset_dir")() == win.ds
    again.close()


def test_training_from_the_window_makes_a_run_and_fills_every_tab(win):
    win.set_dataset(win.ds)
    tiny_settings(win)
    win.set_runs_dir("")                                             # no Runs folder: it asks, nothing starts
    win.start_training()
    assert win.job is None and win.runs_edit.text() == ""
    win.set_runs_dir(str(win.root / "runs"))
    win.run_name.setText("gui run")
    win.start_training()
    assert wait_for(win, lambda: win.job is not None and idle(win) and win.progress.value() == 100)
    run = os.path.join(str(win.root), "runs", "gui run")
    assert os.path.isfile(os.path.join(run, "model.pt")) and os.path.isfile(os.path.join(run, "metrics.json"))
    assert win.run_combo.currentText() == "gui run" and win.runs_table.rowCount() == 1
    assert win.summary_table.rowCount() == 3 and "gui run" in win.summary_info.text()
    assert len(win.loss_chart.series["loss"][0]) == 4 and len(win.dice_chart.series["val Dice"][0]) == 4
    assert win.pred_table.rowCount() == 12
    win.pred_table.selectRow(0)
    assert win.pred_view._base is not None and "green" in win.pred_caption.text().lower()
    assert "Epoch 4/4" in win.log_box.toPlainText()
    assert win.start_btn.isEnabled() and not win.stop_btn.isEnabled()


def test_retrain_loads_the_settings_and_fine_tune_makes_a_new_run(win, monkeypatch):
    from apps.training_studio import main as ta
    win.set_dataset(win.ds)
    tiny_settings(win)
    win.set_runs_dir(str(win.root / "runs"))
    win.run_name.setText("base")
    win.start_training()
    assert wait_for(win, lambda: idle(win) and win.progress.value() == 100)
    base = os.path.join(str(win.root), "runs", "base")
    before = open(os.path.join(base, "model.pt"), "rb").read()
    win.epochs.setValue(30)
    win._retrain()
    assert win.epochs.value() == 4 and win.run_name.text() == "base_retrain"
    new_ds = make_dataset(win.root / "new_data")

    class Fake(ta.FineTuneDialog):
        def exec_(self):
            self.data_edit.setText(new_ds)
            self.mode.setCurrentIndex(self.mode.findData("decoder"))
            self.epochs.setValue(2)
            return QDialog.Accepted
    monkeypatch.setattr(ta, "FineTuneDialog", Fake)
    win._fine_tune()
    assert wait_for(win, lambda: idle(win) and win.progress.value() == 100)
    assert open(os.path.join(base, "model.pt"), "rb").read() == before
    names = [r["name"] for r in ft.list_runs(win.runs_dir)]
    assert "base" in names and "base_finetune" in names
    tuned = ft.load_run(os.path.join(win.runs_dir, "base_finetune"))
    assert tuned["config"]["init_from"] == base and tuned["config"]["dataset"] == new_ds
    assert "parent" in tuned["metrics"]
    win.run_combo.setCurrentIndex(win.run_combo.findText("base_finetune"))
    assert win.parent_table.isVisible() or win.parent_table.rowCount() > 0


def test_predicting_new_pictures_writes_files_and_shows_the_outline(win):
    win.set_dataset(win.ds)
    tiny_settings(win)
    win.set_runs_dir(str(win.root / "runs"))
    win.start_training()
    assert wait_for(win, lambda: idle(win) and win.progress.value() == 100)
    win.in_edit.setText(os.path.join(win.ds, "images"))
    win.out_edit.setText(str(win.root / "predicted"))
    win.start_prediction()
    assert wait_for(win, lambda: idle(win) and win.result_table.rowCount() == 12)
    assert os.path.isfile(win.root / "predicted" / "predictions.csv")
    assert os.path.isfile(win.root / "predicted" / "masks" / "IMG_0001_pred_mask.png")
    assert win.result_view._base is not None


def test_stop_keeps_the_best_model_and_a_failed_start_leaves_no_empty_run(win, monkeypatch):
    win.set_dataset(win.ds)
    tiny_settings(win)
    win.epochs.setValue(200)
    win.set_runs_dir(str(win.root / "runs"))
    win.start_training()
    assert wait_for(win, lambda: win.job is not None and win.job.isRunning() and win.loss_chart.series.get("loss") and win.loss_chart.series["loss"][0])
    win.stop_job()
    assert wait_for(win, lambda: idle(win))
    assert wait_for(win, lambda: win.summary_table.rowCount() == 3)
    assert ft.load_run(win.current_run)["metrics"]["stopped"]
    # a failure removes the half-made run folder
    monkeypatch.setattr(ft, "train", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    runs_before = os.listdir(win.runs_dir)
    win.start_training()
    assert wait_for(win, lambda: idle(win) and win.job_label.text() == "Failed.")
    assert sorted(os.listdir(win.runs_dir)) == sorted(runs_before)


# ----------------------------------------------------------------------------------------------- console progress, figures, layout
def test_tqdm_bars_show_on_the_console_only_when_asked(ds, tmp_path, capsys):
    pytest.importorskip("torch")
    run = ft.new_run_dir(str(tmp_path), "quiet")
    ft.train(small_cfg(epochs=1), ds, run, log=lambda *_: None)
    assert "epoch" not in capsys.readouterr().err
    run = ft.new_run_dir(str(tmp_path), "loud")
    ft.train(small_cfg(epochs=2), ds, run, log=lambda *_: None, console=True)
    err = capsys.readouterr().err
    assert "Training" in err and "epoch" in err and "Evaluating" in err and "val_dice" in err


def test_every_figure_renders_and_save_all_writes_the_pngs(trained, tmp_path):
    pytest.importorskip("matplotlib")
    from fungus.train import plots as fp
    from matplotlib.figure import Figure
    b = fp.bundle(trained["run"])
    runs = ft.list_runs(os.path.dirname(trained["run"]))
    names = fp.available(b, runs)
    for needed in ("Training curves", "Metrics: train, validation, test", "Predicted vs true area", "Area error",
                   "Bland-Altman agreement", "Best and worst outlines"):
        assert needed in names
    assert "Original vs fine-tuned" not in names                       # this run was not fine-tuned
    for name in names:
        assert isinstance(fp.render(name, b, runs), Figure), name
    paths = fp.save_all(b, runs, str(tmp_path / "figs"))
    assert len(paths) == len(names) and all(os.path.getsize(p) > 5000 for p in paths)
    assert os.path.dirname(fp.save_all(b, runs)[0]) == os.path.join(trained["run"], "figures")


def test_figures_for_a_run_with_nothing_yet_say_so_instead_of_failing(tmp_path):
    pytest.importorskip("matplotlib")
    from fungus.train import plots as fp
    run = ft.new_run_dir(str(tmp_path), "empty")
    with open(os.path.join(run, "config.json"), "w") as fh:
        json.dump({"arch": "unet_small"}, fh)
    b = fp.bundle(run)
    for name in fp.available(b, []):
        assert fp.render(name, b, []) is not None


def test_the_visualization_tab_lists_the_figures_draws_one_and_saves_all(win, monkeypatch):
    pytest.importorskip("matplotlib")
    win.set_dataset(win.ds)
    tiny_settings(win)
    win.set_runs_dir(str(win.root / "runs"))
    win.start_training()
    assert wait_for(win, lambda: idle(win) and win.progress.value() == 100)
    win.top_tabs.setCurrentIndex(1)
    win.eval_tabs.setCurrentIndex(win.VIZ_TAB)
    QApplication.processEvents()
    assert win.viz_list.count() >= 9 and win.viz_list.item(0).text() == "Training curves"
    win.viz_list.setCurrentRow(3)
    QApplication.processEvents()
    from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
    canvases = win.findChildren(FigureCanvasQTAgg)
    assert canvases and canvases[-1].figure.axes
    from apps.training_studio import main as ta
    monkeypatch.setattr(ta.core, "open_folder", lambda path: True)
    win._save_figures()
    assert len(os.listdir(os.path.join(win.current_run, "figures"))) == win.viz_list.count()


def test_the_summary_table_shows_every_row_and_the_prediction_table_fits_its_columns(win):
    win.set_dataset(win.ds)
    tiny_settings(win)
    win.set_runs_dir(str(win.root / "runs"))
    win.start_training()
    assert wait_for(win, lambda: idle(win) and win.progress.value() == 100)
    win.top_tabs.setCurrentIndex(1)
    win.eval_tabs.setCurrentIndex(1)
    QApplication.processEvents()
    t = win.summary_table
    assert t.rowCount() == 3
    assert t.height() >= t.horizontalHeader().height() + t.verticalHeader().length()      # no row is cut off
    pt = win.pred_table
    assert pt.width() >= sum(pt.columnWidth(c) for c in range(pt.columnCount()))
    assert win.pred_left.width() == pt.width()
    win.eval_tabs.setCurrentIndex(4)
    QApplication.processEvents()
    assert win.pred_view.width() >= 300                                                   # the picture gets the rest
    assert win.pred_view.width() + win.pred_left.width() >= win.eval_tabs.width() - 80


def test_predict_has_the_picture_in_the_middle_and_the_table_on_the_right(win):
    win.top_tabs.setCurrentIndex(1)
    win.eval_tabs.setCurrentIndex(win.PREDICT_TAB)
    win.resize(1500, 880)
    QApplication.processEvents()
    x = lambda w: w.mapTo(win, w.rect().topLeft()).x()
    assert x(win.in_edit) < x(win.result_view) < x(win.result_table)
    assert win.result_table.width() == sum(win.result_table.columnWidth(c) for c in range(6)) + \
        win.result_table.verticalScrollBar().sizeHint().width() + 6


def test_each_group_has_one_info_icon_that_explains_all_its_settings(win):
    from PyQt5.QtWidgets import QToolButton
    def icons(page):
        return [b for b in page.findChildren(QToolButton) if b.objectName() == "info"]
    pre = icons(win.pipe_tabs.widget(1))
    assert len(pre) == 2                                                # picture + crops, and augmentation
    tips = " ".join(b.toolTip() for b in pre)
    for word in ("Picture size", "Training crop", "Flips", "Rotation", "Noise"):
        assert word in tips
    assert len(icons(win.pipe_tabs.widget(2))) == 1 and "Pictures per group" in icons(win.pipe_tabs.widget(2))[0].toolTip()
    models = icons(win.pipe_tabs.widget(3))
    assert len(models) == 2 and "Learning rate" in models[0].toolTip() and "Runs folder" in models[1].toolTip()
    assert len(icons(win.eval_tabs.widget(2))) == 1                     # Runs: Re-train and Fine-tune together


def test_open_folder_opens_the_selected_run_and_reports_failure(win, monkeypatch):
    from apps.training_studio import main as ta
    win.set_dataset(win.ds)
    tiny_settings(win)
    win.set_runs_dir(str(win.root / "runs"))
    win.start_training()
    assert wait_for(win, lambda: idle(win) and win.progress.value() == 100)
    opened = []
    monkeypatch.setattr(ta.core, "open_folder", lambda path: opened.append(path) or True)
    win._open_run_folder()
    assert opened and os.path.samefile(opened[0], win.current_run)
    monkeypatch.setattr(ta.core, "open_folder", lambda path: False)
    monkeypatch.setattr(ta.QDesktopServices, "openUrl", staticmethod(lambda url: False))
    win._open_run_folder()
    assert "Could not open" in win.statusBar().currentMessage()


def test_core_open_folder_rejects_a_missing_folder(tmp_path):
    assert core.open_folder(str(tmp_path / "nope")) is False


def test_choosing_a_dataset_fills_the_runs_folder_beside_it_but_never_replaces_a_chosen_one(win):
    assert win.runs_dir == ""
    win.set_dataset(win.ds)
    assert os.path.samefile(win.runs_dir, os.path.dirname(win.ds))
    assert win.runs_edit.text() == win.runs_dir
    mine = str(win.root / "my_runs")
    os.makedirs(mine)
    win.set_runs_dir(mine)
    win.set_dataset(win.ds, force=True)
    assert win.runs_dir == os.path.normpath(mine)


# ----------------------------------------------------------------------------------------------- held-out scoring
def test_a_run_is_scored_on_other_pictures_without_changing_anything(trained, tmp_path):
    other = make_dataset(tmp_path, n=5, start=100)
    run = trained["run"]
    before = sorted(os.listdir(run))
    info = ft.score_dataset(run, other)
    assert info["summary"]["n"] == 5 and set(info["summary"]) >= {"iou", "dice", "area_error_abs_pct", "area_error_pct"}
    assert 0 <= info["summary"]["dice"] <= 1 and os.path.samefile(info["dataset"], other)
    rows = ft.read_csv(os.path.join(info["path"], "predictions.csv"))
    assert [r["split"] for r in rows] == [ft.HELD_OUT] * 5
    for r in rows:                                                 # the numbers match the saved masks
        pred = cv2.imread(os.path.join(info["path"], "predictions", r["stem"] + ".png"), cv2.IMREAD_GRAYSCALE)
        true = cv2.imread(os.path.join(other, "masks", r["stem"] + ".png"), cv2.IMREAD_GRAYSCALE)
        assert ft.mask_metrics(pred, true)["true_area"] == int(r["true_area_px"])
        assert abs(ft.mask_metrics(pred, true)["dice"] - float(r["dice"])) < 1e-4
    assert sorted(f for f in os.listdir(run) if f != ft.EXTERNAL_DIR) == [f for f in before if f != ft.EXTERNAL_DIR]
    again = ft.score_dataset(run, other)                           # never overwritten
    assert again["path"] != info["path"] and os.path.isdir(info["path"])
    assert [i["path"] for i in ft.external_scores(run)].count(info["path"]) == 1 and len(ft.external_scores(run)) >= 2


def test_scoring_refuses_the_training_dataset_and_leaves_out_pictures_the_run_trained_on(trained, tmp_path):
    with pytest.raises(ValueError, match="trained on"):
        ft.score_dataset(trained["run"], trained["ds"])
    copy = make_dataset(tmp_path, n=12)                            # same picture names, other folder
    split = ft.load_run(trained["run"])["split"]
    seen = set(split["train"]) | set(split["val"])
    logs = []
    if set(split["test"]):
        info = ft.score_dataset(trained["run"], copy, log=logs.append)
        assert set(info["left_out_seen_in_training"]) == seen
        rows = ft.read_csv(os.path.join(info["path"], "predictions.csv"))
        assert {r["stem"] for r in rows} == set(split["test"]) and any("left out" in m for m in logs)
    else:
        with pytest.raises(ValueError):
            ft.score_dataset(trained["run"], copy)


def test_stopping_a_score_keeps_nothing(trained, tmp_path):
    other = make_dataset(tmp_path, n=3, start=200)
    flag = threading.Event()
    flag.set()
    n_before = len(ft.external_scores(trained["run"]))
    assert ft.score_dataset(trained["run"], other, stop=flag) is None
    assert len(ft.external_scores(trained["run"])) == n_before


def test_the_prediction_tab_scores_another_dataset_and_shows_it(win, tmp_path_factory):
    other = make_dataset(tmp_path_factory.mktemp("held"), n=4, start=300)
    win.set_dataset(win.ds)
    tiny_settings(win)
    win.set_runs_dir(str(win.root / "runs"))
    win.start_training()
    assert wait_for(win, lambda: idle(win) and win.progress.value() == 100)
    assert win.pred_source.count() == 1 and win.score_btn.isEnabled()
    win.start_scoring(other)
    assert wait_for(win, lambda: idle(win) and win.pred_source.count() == 2)
    assert win.eval_tabs.currentIndex() == win.PRED_TAB
    assert win.pred_source.currentText().startswith("held-out") and not win.pred_filter.isEnabled()
    assert win.pred_table.rowCount() == 4 and "Held-out score on 4 pictures" in win.score_label.text()
    win.pred_table.selectRow(0)
    QApplication.processEvents()
    assert "held-out" in win.pred_caption.text() and "IoU" in win.pred_caption.text()
    win.pred_source.setCurrentIndex(0)
    QApplication.processEvents()
    assert win.pred_filter.isEnabled() and win.score_label.text() == ""
    assert win.pred_table.rowCount() == len(win.samples)


# ----------------------------------------------------------------------------------------------- the ResNet-18 encoder
def test_the_built_in_resnet18_encoder_matches_torchvisions_exactly():
    """The Fungus App builds the encoder itself (no torchvision inside the built program); a model trained with
    torchvision's ResNet-18 must load into it and give the same numbers."""
    torch = pytest.importorskip("torch")
    tv = pytest.importorskip("torchvision")
    from fungus.ml.model import build_model
    ours = build_model("unet_resnet18", False).eval()
    net = tv.models.resnet18(weights=None)
    theirs = build_model("unet_resnet18", False).eval()
    theirs.encoder = torch.nn.ModuleList([torch.nn.Sequential(net.conv1, net.bn1, net.relu),
                                          torch.nn.Sequential(net.maxpool, net.layer1), net.layer2, net.layer3,
                                          net.layer4]).eval()
    assert list(ours.state_dict()) == list(theirs.state_dict())              # the same layer names, in the same order
    for m in theirs.modules():                                              # not the default statistics: make them matter
        if isinstance(m, torch.nn.BatchNorm2d):
            m.running_mean.normal_(0, 0.1)
            m.running_var.uniform_(0.5, 1.5)
    ours.load_state_dict(theirs.state_dict())
    x = torch.randn(1, 3, 96, 128)
    with torch.no_grad():
        assert torch.allclose(ours(x), theirs(x), atol=1e-5)
