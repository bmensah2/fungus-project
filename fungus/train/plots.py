"""The figures of the Fungus Training Studio (curves, scores, scatter plots)."""
from __future__ import annotations

import os

import cv2
import numpy as np
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from fungus import train as ft
from fungus import core


BG, AX, FG, GRID = "#1e1e1e", "#252526", "#cccccc", "#3c3c3c"
SET_COLORS = {"train": "#89d185", "val": "#d7ba7d", "test": "#569cd6"}
LABELS = {"train": "Train", "val": "Validation", "test": "Test"}


# ----------------------------------------------------------------------------------------------- data
def bundle(run_dir: str) -> dict:
    """The run's saved numbers: config / metrics, the epoch history and the per-picture predictions (as numbers)."""
    run = ft.load_run(run_dir)
    history = [{k: float(v) for k, v in row.items()} for row in ft.read_csv(os.path.join(run_dir, "history.csv"))]
    preds = []
    for row in ft.read_csv(os.path.join(run_dir, "predictions.csv")):
        preds.append({"stem": row["stem"], "split": row["split"], "true": float(row["true_area_px"]),
                      "pred": float(row["pred_area_px"]), "err": float(row["area_error_pct"]),
                      "iou": float(row["iou"]), "dice": float(row["dice"])})
    preds.sort(key=lambda r: core.natural_key(r["stem"]))
    return {"path": run_dir, "run": run, "history": history, "preds": preds}


def _split_rows(b: dict, name: str) -> list:
    return [r for r in b["preds"] if r["split"] == name]


def _sets(b: dict) -> list:
    return [s for s in ft.SPLITS if _split_rows(b, s)]


# ----------------------------------------------------------------------------------------------- style
def _fig(width: float, height: float) -> Figure:
    return Figure(figsize=(width, height), facecolor=BG, layout="constrained")


def _style(ax, title: str = "", xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor(AX)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.tick_params(colors=FG, labelsize=8)
    ax.set_title(title, color=FG, fontsize=10, fontweight="bold")
    ax.set_xlabel(xlabel, color=FG, fontsize=9)
    ax.set_ylabel(ylabel, color=FG, fontsize=9)
    ax.grid(True, color=GRID, alpha=0.6, linewidth=0.6)
    ax.set_axisbelow(True)


def _legend(ax, **kw) -> None:
    ax.legend(facecolor=AX, edgecolor=GRID, labelcolor=FG, fontsize=8, **kw)


def _empty(message: str) -> Figure:
    fig = _fig(6, 4)
    fig.text(0.5, 0.5, message, color=FG, ha="center", va="center", fontsize=11)
    return fig


def _need_preds(b: dict):
    return None if b["preds"] else _empty("This run has no predictions yet (it did not finish).")


# ----------------------------------------------------------------------------------------------- the figures
def training_curves(b: dict, runs=None) -> Figure:
    h = b["history"]
    if not h:
        return _empty("No epochs yet")
    ep = [r["epoch"] for r in h]
    best = b["run"]["metrics"].get("best_epoch")
    fig = _fig(11, 7)
    axes = fig.subplots(2, 2)
    for ax, key, title, color in ((axes[0, 0], "train_loss", "Training loss (BCE + Dice)", "#d7ba7d"),
                                  (axes[0, 1], "val_dice", "Validation Dice", SET_COLORS["train"]),
                                  (axes[1, 0], "val_iou", "Validation IoU", SET_COLORS["test"]),
                                  (axes[1, 1], "lr", "Learning rate", "#c586c0")):
        ax.plot(ep, [r[key] for r in h], color=color, linewidth=2)
        _style(ax, title, "epoch")
        if best and key in ("val_dice", "val_iou"):
            ax.axvline(best, color="#f44747", linestyle="--", linewidth=1)
            ax.text(best, ax.get_ylim()[0], f" best epoch {int(best)}", color="#f44747", fontsize=8, va="bottom")
    return fig


def metrics_by_set(b: dict, runs=None) -> Figure:
    splits = b["run"]["metrics"].get("splits", {})
    if not splits:
        return _empty("This run has no metrics yet.")
    names = [s for s in ft.SPLITS if s in splits]
    fig = _fig(11, 7)
    grid = fig.add_gridspec(2, 2, height_ratios=[3, 1.2])
    ax1, ax2, ax3 = fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])
    x = np.arange(len(names))
    for k, (key, label, color) in enumerate((("iou", "IoU", "#569cd6"), ("dice", "Dice", "#89d185"))):
        vals = [splits[n][key] for n in names]
        bars = ax1.bar(x + (k - 0.5) * 0.36, vals, 0.34, label=label, color=color)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", color=FG, fontsize=8)
    ax1.set_xticks(x, [LABELS[n] for n in names])
    ax1.set_ylim(0, 1.1)
    _style(ax1, "Overlap with true masks (higher is better)")
    _legend(ax1, loc="lower right")
    for k, (key, label, color) in enumerate((("area_error_abs_pct", "Mean |area error| %", "#d7ba7d"),
                                             ("area_error_pct", "Mean area error % (bias)", "#c586c0"))):
        vals = [splits[n][key] for n in names]
        bars = ax2.bar(x + (k - 0.5) * 0.36, vals, 0.34, label=label, color=color)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.1f}", ha="center",
                     va="bottom" if v >= 0 else "top", color=FG, fontsize=8)
    ax2.axhline(0, color=FG, linewidth=0.8)
    ax2.set_xticks(x, [LABELS[n] for n in names])
    _style(ax2, "Area error (closer to 0 is better)", ylabel="%")
    _legend(ax2)
    ax3.axis("off")
    rows = [[LABELS[n], splits[n]["n"], f"{splits[n]['iou']:.3f}", f"{splits[n]['dice']:.3f}",
             f"{splits[n]['area_error_abs_pct']:.2f}", f"{splits[n]['area_error_pct']:+.2f}"] for n in names]
    table = ax3.table(cellText=rows, colLabels=["Set", "Pictures", "IoU", "Dice", "Mean |area error| %",
                                                "Mean area error %"], loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (r, _c), cell in table.get_celld().items():
        cell.set_facecolor(AX if r else "#333333")
        cell.set_edgecolor(GRID)
        cell.get_text().set_color(FG)
    return fig


def per_picture(b: dict, runs=None) -> Figure:
    empty = _need_preds(b)
    if empty:
        return empty
    p = b["preds"]
    fig = _fig(max(8, 0.45 * len(p) + 3), 7)
    axes = fig.subplots(2, 1, sharex=True)
    x = np.arange(len(p))
    colors = [SET_COLORS[r["split"]] for r in p]
    for ax, key, title in ((axes[0], "dice", "Dice per picture"), (axes[1], "iou", "IoU per picture")):
        ax.bar(x, [r[key] for r in p], color=colors)
        ax.set_ylim(0, 1.05)
        _style(ax, title)
    axes[1].set_xticks(x, [r["stem"] for r in p], rotation=90, fontsize=7)
    axes[0].legend(handles=[Patch(color=SET_COLORS[s], label=LABELS[s]) for s in _sets(b)], facecolor=AX,
                   edgecolor=GRID, labelcolor=FG, fontsize=8, loc="lower right")
    return fig


def area_scatter(b: dict, runs=None) -> Figure:
    empty = _need_preds(b)
    if empty:
        return empty
    p = b["preds"]
    fig = _fig(7.5, 7)
    ax = fig.add_subplot(111)
    top = max(max(r["true"], r["pred"]) for r in p) * 1.08 or 1
    xs = np.array([0, top])
    ax.plot(xs, xs, color=FG, linewidth=1, label="perfect")
    ax.fill_between(xs, xs * 0.9, xs * 1.1, color=FG, alpha=0.12, label="±10 %")
    for s in _sets(b):
        rows = _split_rows(b, s)
        ax.scatter([r["true"] for r in rows], [r["pred"] for r in rows], color=SET_COLORS[s], label=LABELS[s],
                   s=46, edgecolor=BG, zorder=3)
    t, q = np.array([r["true"] for r in p]), np.array([r["pred"] for r in p])
    ss = float(((t - t.mean()) ** 2).sum())
    r2 = 1 - float(((t - q) ** 2).sum()) / ss if len(p) > 1 and ss > 0 else float("nan")
    ax.text(0.04, 0.95, f"R² = {r2:.3f}\nmean |error| = {np.mean(np.abs([r['err'] for r in p])):.1f} %\n"
                        f"pictures: {len(p)}", transform=ax.transAxes, va="top", color=FG, fontsize=9)
    ax.set_xlim(0, top)
    ax.set_ylim(0, top)
    ax.set_aspect("equal", adjustable="box")
    _style(ax, "Area: the model against true masks", "true mask (px)", "model (px)")
    _legend(ax, loc="lower right")
    return fig


def area_error(b: dict, runs=None) -> Figure:
    empty = _need_preds(b)
    if empty:
        return empty
    p = b["preds"]
    fig = _fig(11, 5.5)
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.6]})
    sets = _sets(b)
    ax1.hist([[r["err"] for r in _split_rows(b, s)] for s in sets], bins=10, stacked=True,
             color=[SET_COLORS[s] for s in sets], label=[LABELS[s] for s in sets])
    ax1.axvline(0, color=FG, linewidth=0.8)
    _style(ax1, "How far off is the area?", "area error (%)", "pictures")
    _legend(ax1)
    x = np.arange(len(p))
    ax2.axhspan(-10, 10, color=FG, alpha=0.12)
    ax2.bar(x, [r["err"] for r in p], color=[SET_COLORS[r["split"]] for r in p])
    ax2.axhline(0, color=FG, linewidth=0.8)
    ax2.set_xticks(x, [r["stem"] for r in p], rotation=90, fontsize=7)
    _style(ax2, "Signed area error per picture (shaded: ±10 %)", ylabel="model vs true mask (%)")
    return fig


def bland_altman(b: dict, runs=None) -> Figure:
    empty = _need_preds(b)
    if empty:
        return empty
    p = b["preds"]
    mean = np.array([(r["true"] + r["pred"]) / 2 for r in p])
    diff = np.array([(r["pred"] - r["true"]) / ((r["true"] + r["pred"]) / 2 or 1) * 100 for r in p])
    fig = _fig(8, 5.5)
    ax = fig.add_subplot(111)
    for s in _sets(b):
        idx = [i for i, r in enumerate(p) if r["split"] == s]
        ax.scatter(mean[idx], diff[idx], color=SET_COLORS[s], label=LABELS[s], s=46, edgecolor=BG, zorder=3)
    bias, sd = float(diff.mean()), float(diff.std(ddof=1)) if len(diff) > 1 else 0.0
    for value, style, text in ((bias, "-", f"bias {bias:+.1f} %"), (bias + 1.96 * sd, "--", f"+1.96 SD {bias + 1.96 * sd:+.1f} %"),
                               (bias - 1.96 * sd, "--", f"-1.96 SD {bias - 1.96 * sd:+.1f} %")):
        ax.axhline(value, color="#f44747" if style == "--" else FG, linestyle=style, linewidth=1)
        ax.text(ax.get_xlim()[1], value, text + " ", color=FG, fontsize=8, ha="right", va="bottom")
    _style(ax, "Bland-Altman: agreement of the area", "mean of model and true mask (px)", "difference (% of the mean)")
    _legend(ax, loc="upper left")
    return fig


def error_vs_size(b: dict, runs=None) -> Figure:
    empty = _need_preds(b)
    if empty:
        return empty
    fig = _fig(8, 5.5)
    ax = fig.add_subplot(111)
    for s in _sets(b):
        rows = _split_rows(b, s)
        ax.scatter([r["true"] for r in rows], [abs(r["err"]) for r in rows], color=SET_COLORS[s], label=LABELS[s],
                   s=46, edgecolor=BG, zorder=3)
    _style(ax, "Is the model worse on small or large colonies?", "colony area in true mask (px)", "|area error| (%)")
    _legend(ax)
    return fig


def distributions(b: dict, runs=None) -> Figure:
    empty = _need_preds(b)
    if empty:
        return empty
    fig = _fig(11, 5.5)
    axes = fig.subplots(1, 3)
    sets = _sets(b)
    rng = np.random.default_rng(0)
    for ax, key, title, fn in ((axes[0], "dice", "Dice", lambda v: v), (axes[1], "iou", "IoU", lambda v: v),
                               (axes[2], "err", "|Area error| %", abs)):
        data = [[fn(r[key]) for r in _split_rows(b, s)] for s in sets]
        box = ax.boxplot(data, positions=range(len(sets)), widths=0.5, patch_artist=True, showfliers=False)
        for patch, s in zip(box["boxes"], sets):
            patch.set_facecolor(SET_COLORS[s])
            patch.set_alpha(0.35)
            patch.set_edgecolor(SET_COLORS[s])
        for line in box["medians"]:
            line.set_color(FG)
        for line in box["whiskers"] + box["caps"]:
            line.set_color(GRID)
        for i, (s, values) in enumerate(zip(sets, data)):
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(values)), values, color=SET_COLORS[s], s=26, zorder=3)
        ax.set_xticks(range(len(sets)), [LABELS[s] for s in sets])
        _style(ax, title)
    return fig


def examples(b: dict, runs=None) -> Figure:
    """The three worst and the three best pictures (test set when there is one): green = true mask, red = model."""
    empty = _need_preds(b)
    if empty:
        return empty
    data = b["run"]["config"].get("dataset", "")
    pool = _split_rows(b, "test") or b["preds"]
    ranked = sorted(pool, key=lambda r: r["dice"])
    picks = ranked[:3] + [r for r in ranked[::-1][:3] if r not in ranked[:3]]
    fig = _fig(12, 7.5)
    axes = np.atleast_1d(fig.subplots(2, 3)).ravel()
    for ax in axes:
        ax.axis("off")
        ax.set_facecolor(BG)
    for ax, r in zip(axes, picks):
        bgr = cv2.imread(os.path.join(data, "images", r["stem"] + ".png"))
        true = cv2.imread(os.path.join(data, "masks", r["stem"] + ".png"), cv2.IMREAD_GRAYSCALE)
        pred = cv2.imread(os.path.join(b["path"], "predictions", r["stem"] + ".png"), cv2.IMREAD_GRAYSCALE)
        if bgr is None or true is None or pred is None:
            ax.text(0.5, 0.5, "files not found", color=FG, ha="center", transform=ax.transAxes)
            continue
        over = ft.outline_overlay(bgr, pred, true)
        x, y, w, h = cv2.boundingRect(((true > 0) | (pred > 0)).astype(np.uint8))
        pad = int(0.25 * max(w, h)) + 10
        crop = over[max(0, y - pad):y + h + pad, max(0, x - pad):x + w + pad]
        ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{r['stem']} ({r['split']})  Dice {r['dice']:.3f}  error {r['err']:+.1f} %", color=FG, fontsize=9)
    fig.suptitle("Worst (top row) and best (bottom row) outlines - green: true mask, red: the model", color=FG,
                 fontsize=10)
    return fig


def original_vs_tuned(b: dict, runs=None) -> Figure:
    m = b["run"]["metrics"]
    if "parent" not in m:
        return _empty("This run was not fine-tuned from another run.")
    old, new = m["parent"]["splits"], m["splits"]
    names = [s for s in ft.SPLITS if s in new and s in old]
    fig = _fig(11, 5)
    axes = fig.subplots(1, 3)
    x = np.arange(len(names))
    for ax, key, title in ((axes[0], "dice", "Dice"), (axes[1], "iou", "IoU"),
                           (axes[2], "area_error_abs_pct", "Mean |area error| %")):
        for k, (spl, label, color) in enumerate(((old, m["parent"]["name"] + " (original)", "#808080"),
                                                 (new, b["run"]["name"] + " (fine-tuned)", "#569cd6"))):
            vals = [spl[n][key] for n in names]
            bars = ax.bar(x + (k - 0.5) * 0.36, vals, 0.34, color=color, label=label)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", color=FG, fontsize=8)
        ax.set_xticks(x, [LABELS[n] for n in names])
        _style(ax, title)
    _legend(axes[0], loc="lower left")
    return fig


def runs_compared(b: dict, runs=None) -> Figure:
    rows = [r for r in (runs or []) if r["metrics"].get("splits")]
    if len(rows) < 2:
        return _empty("Train at least two runs to compare them.")
    rows = sorted(rows, key=lambda r: r["created"])
    fig = _fig(max(8, 1.1 * len(rows) + 4), 5.5)
    ax1, ax2 = fig.subplots(1, 2)
    x = np.arange(len(rows))
    for ax, key, title in ((ax1, "dice", "Dice (test, else validation)"), (ax2, "area_error_abs_pct", "Mean |area error| %")):
        vals = []
        for r in rows:
            s = r["metrics"]["splits"]
            vals.append((s.get("test") or s.get("val") or s.get("train"))[key])
        colors = ["#f44747" if r["name"] == b["run"]["name"] else "#569cd6" for r in rows]
        bars = ax.bar(x, vals, color=colors)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", color=FG, fontsize=8)
        ax.set_xticks(x, [r["name"] for r in rows], rotation=60, ha="right", fontsize=8)
        _style(ax, title)
    return fig


FIGURES = {
    "Training curves": training_curves,
    "Metrics: train, validation, test": metrics_by_set,
    "Per-picture scores": per_picture,
    "Predicted vs true area": area_scatter,
    "Area error": area_error,
    "Bland-Altman agreement": bland_altman,
    "Error vs colony size": error_vs_size,
    "Score distributions": distributions,
    "Best and worst outlines": examples,
    "Original vs fine-tuned": original_vs_tuned,
    "Runs compared": runs_compared,
}


def available(b: dict, runs=None) -> list:
    """The figures that make sense for this run (fine-tune and run comparison only when they apply)."""
    names = list(FIGURES)
    if "parent" not in b["run"]["metrics"]:
        names.remove("Original vs fine-tuned")
    if len([r for r in (runs or []) if r["metrics"].get("splits")]) < 2:
        names.remove("Runs compared")
    return names


def render(name: str, b: dict, runs=None) -> Figure:
    return FIGURES[name](b, runs)


def safe_file_name(name: str) -> str:
    return "".join(c if c.isalnum() else "_" for c in name).strip("_").lower()


def save_all(b: dict, runs=None, out_dir: str | None = None, dpi: int = 150) -> list:
    """Writes every available figure as a PNG into <run>/figures (or ``out_dir``).  Returns the file paths."""
    out_dir = out_dir or os.path.join(b["path"], "figures")
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for i, name in enumerate(available(b, runs), 1):
        path = os.path.join(out_dir, f"{i:02d}_{safe_file_name(name)}.png")
        fig = render(name, b, runs)
        fig.savefig(path, dpi=dpi, facecolor=fig.get_facecolor())
        paths.append(path)
    return paths
