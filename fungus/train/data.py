"""The training data: samples from the dataset folder, the train/validation/test split, augmentation."""
from __future__ import annotations

import math
import os
import random
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np

from fungus import core
from fungus.ml.config import TrainConfig
from fungus.ml.model import fit_size, to_tensor_batch


SPLITS = ("train", "val", "test")


# ----------------------------------------------------------------------------------------------- the dataset
@dataclass
class Sample:
    stem: str
    image: str
    mask: str
    method: str = ""
    area: int = 0
    group: int = 0


def load_samples(dataset_dir: str, only_checked: bool = True):
    """The pictures listed in the dataset's manifest.  Returns (samples, notes); the notes say what was left out."""
    path = os.path.join(dataset_dir, core.MANIFEST_NAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No {core.MANIFEST_NAME} in {dataset_dir}.  Choose the 'dataset' folder that the "
                                "measuring program writes (it holds images, masks and manifest.csv).")
    samples, notes, unchecked = [], [], 0
    for row in core.read_rows(path):
        stem = (row.get("stem") or "").strip()
        if not stem:
            continue
        if only_checked and str(row.get("checked", "1")).strip().lower() in ("0", "false", "no"):
            unchecked += 1
            continue
        image = os.path.join(dataset_dir, row.get("image") or f"images/{stem}.png")
        mask = os.path.join(dataset_dir, row.get("mask") or f"masks/{stem}.png")
        if not (os.path.isfile(image) and os.path.isfile(mask)):
            notes.append(f"{stem}: the image or mask file is missing - left out.")
            continue
        try:
            area = int(float(row.get("area_pixels") or 0))
        except ValueError:
            area = 0
        samples.append(Sample(stem, image, mask, (row.get("method") or "").strip(), area))
    if unchecked:
        notes.append(f"{unchecked} picture(s) marked checked=0 are left out.")
    samples.sort(key=lambda s: core.natural_key(s.stem))
    return samples, notes


def assign_groups(samples: list, size: int) -> None:
    """Consecutive pictures (in name order) share a group: IMG_0001+IMG_0002 are group 0 when size is 2."""
    size = max(1, int(size))
    for i, s in enumerate(sorted(samples, key=lambda s: core.natural_key(s.stem))):
        s.group = i // size


def make_split(samples: list, val_frac: float, test_frac: float, seed: int) -> dict:
    """Whole groups go to train / val / test (never one picture of a group in two sets).  {"train": [stems], ...}"""
    groups = sorted({s.group for s in samples})
    n = len(groups)
    rng = random.Random(seed)
    order = groups[:]
    rng.shuffle(order)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    if n >= 3:                                            # with enough groups every wanted set gets at least one
        if test_frac > 0 and n_test == 0:
            n_test = 1
        if val_frac > 0 and n_val == 0:
            n_val = 1
        while n_test + n_val > n - 1:                     # train always keeps at least one group
            if n_val >= n_test and n_val > 0:
                n_val -= 1
            else:
                n_test -= 1
    else:
        n_test = n_val = 0
    test_g, val_g = set(order[:n_test]), set(order[n_test:n_test + n_val])
    out = {k: [] for k in SPLITS}
    for s in samples:
        out["test" if s.group in test_g else "val" if s.group in val_g else "train"].append(s.stem)
    return out


def check_split(samples: list, split: dict) -> list:
    """Problems with a split: a group in two sets, a missing picture, an empty train set.  [] means it is fine."""
    by_stem = {s.stem: s for s in samples}
    problems, seen = [], {}
    for name in SPLITS:
        for stem in split.get(name, []):
            if stem not in by_stem:
                problems.append(f"{stem} is in the split but not in the dataset.")
                continue
            g = by_stem[stem].group
            if g in seen and seen[g] != name:
                problems.append(f"Group {g} is in both {seen[g]} and {name} (leakage).")
            seen.setdefault(g, name)
    if not split.get("train"):
        problems.append("The train set is empty.")
    return problems


def read_pair(sample: Sample, long_side: int | None = None):
    """(RGB uint8, mask uint8 0/1) of one sample, shrunk so that the long side is ``long_side`` (None = as saved)."""
    bgr = cv2.imread(sample.image, cv2.IMREAD_COLOR)
    mask = cv2.imread(sample.mask, cv2.IMREAD_GRAYSCALE)
    if bgr is None or mask is None:
        raise OSError(f"Cannot read {sample.stem}")
    if mask.shape != bgr.shape[:2]:
        raise ValueError(f"{sample.stem}: the mask is {mask.shape[1]}x{mask.shape[0]} but the picture is "
                         f"{bgr.shape[1]}x{bgr.shape[0]}")
    if long_side:
        size = fit_size(bgr.shape, long_side)
        bgr = cv2.resize(bgr, size, interpolation=cv2.INTER_AREA)
        mask = cv2.resize(mask, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (mask > 127).astype(np.uint8)


def augment(img: np.ndarray, mask: np.ndarray, cfg: TrainConfig, rng) -> tuple:
    """One random training crop (cfg.patch square) with flips, rotation, scale and colour changes."""
    patch = int(cfg.patch)
    h, w = mask.shape
    ys, xs = np.nonzero(mask)
    if len(xs) and rng.random() < 0.7:                    # mostly crops that contain the colony
        cx = float(xs.mean() + rng.uniform(-0.35, 0.35) * patch)
        cy = float(ys.mean() + rng.uniform(-0.35, 0.35) * patch)
    else:
        cx, cy = float(rng.uniform(0, w)), float(rng.uniform(0, h))
    angle = float(rng.uniform(0, 360)) if cfg.aug_rotate else 0.0
    scale = math.exp(rng.uniform(math.log(0.8), math.log(1.25))) if cfg.aug_scale else 1.0
    m = cv2.getRotationMatrix2D((cx, cy), angle, scale)
    m[0, 2] += patch / 2.0 - cx
    m[1, 2] += patch / 2.0 - cy
    im = cv2.warpAffine(img, m, (patch, patch), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mk = cv2.warpAffine(mask, m, (patch, patch), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT)
    if cfg.aug_flip:
        if rng.random() < 0.5:
            im, mk = im[:, ::-1], mk[:, ::-1]
        if rng.random() < 0.5:
            im, mk = im[::-1], mk[::-1]
    if cfg.aug_color:
        f = im.astype(np.float32) * float(rng.uniform(0.8, 1.2))                  # brightness
        f = (f - 128.0) * float(rng.uniform(0.8, 1.2)) + 128.0                    # contrast
        f *= rng.uniform(0.95, 1.05, 3).astype(np.float32)                        # a slight colour cast
        im = f
    if cfg.aug_noise:
        im = im.astype(np.float32) + rng.normal(0, float(rng.uniform(0, 4)), im.shape).astype(np.float32)
    im = np.clip(im, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(im), np.ascontiguousarray(mk)


def auto_workers() -> int:
    """How many threads prepare batches when the setting is 0: most of the cores, but not all of them."""
    return max(1, min(32, (os.cpu_count() or 2) - 1))


class BatchLoader:
    """Prepares the training batches on several threads, a few batches ahead of the one the GPU is working on.

    The random choices (which pictures, which augmentation) are all made in the calling thread in a fixed order and each
    crop gets its own seed, so a run gives the same batches whatever the number of threads or their timing.  cv2 and
    numpy release the GIL for their heavy work, so threads are enough (and the pictures are shared, never copied)."""

    def __init__(self, cache: dict, stems: list, cfg: TrainConfig, rng, workers: int = 0):
        self.cache, self.stems, self.cfg, self.rng = cache, stems, cfg, rng
        self.workers = int(workers) if workers and workers > 0 else auto_workers()

    def _plan(self) -> list:
        n = len(self.stems)
        picks = [self.stems[int(self.rng.integers(n))] for _ in range(self.cfg.batch)]
        seeds = [int(s) for s in self.rng.integers(0, 2 ** 32, size=self.cfg.batch)]
        return list(zip(picks, seeds))

    def _make(self, plan: list):
        pairs = [augment(*self.cache[stem], self.cfg, np.random.default_rng(seed)) for stem, seed in plan]
        x = to_tensor_batch([a for a, _ in pairs])
        y = np.stack([b for _, b in pairs]).astype(np.float32)[:, None]
        return x, y

    def epoch(self, steps: int):
        """Yields ``steps`` batches (x: float tensor, y: float array), the next ones already being made."""
        ahead = min(steps, self.workers + 2)
        pending = deque()
        with ThreadPoolExecutor(self.workers, thread_name_prefix="batch") as pool:
            try:
                for _ in range(ahead):
                    pending.append(pool.submit(self._make, self._plan()))
                for done in range(steps):
                    batch = pending.popleft().result()
                    if done + ahead < steps:
                        pending.append(pool.submit(self._make, self._plan()))
                    yield batch
            finally:
                for future in pending:                         # stopped early: the batches not started are dropped
                    future.cancel()


def mask_metrics(pred: np.ndarray, true: np.ndarray) -> dict:
    p, t = pred > 0, true > 0
    inter = int(np.count_nonzero(p & t))
    union = int(np.count_nonzero(p | t))
    pa, ta = int(np.count_nonzero(p)), int(np.count_nonzero(t))
    return {"iou": inter / union if union else 1.0, "dice": 2.0 * inter / (pa + ta) if pa + ta else 1.0,
            "pred_area": pa, "true_area": ta,
            "area_error_pct": (pa - ta) / ta * 100.0 if ta else (0.0 if not pa else 100.0)}
