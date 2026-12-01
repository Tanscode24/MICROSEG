"""Publication-style static figures (matplotlib, non-interactive Agg backend).

Design rules used throughout:
* One fixed colour per method (never re-assigned by rank), from a palette
  validated for colour-vision deficiency (CVD) separation. Because some
  colours have < 3:1 contrast on white, every series also has a distinct
  marker shape and a legend, and all numbers are exported as CSV tables.
* Single y-axis per panel, recessive grid, titles + axis labels + legends.
* Instance masks are drawn as outlines over the image so that touching
  nuclei remain distinguishable.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from skimage import segmentation  # noqa: E402

METHOD_COLORS = {"otsu": "#257de0", "adaptive": "#f47230", "watershed": "#00b894", "cellpose": "#f2a600"}
METHOD_MARKERS = {"otsu": "o", "adaptive": "s", "watershed": "^", "cellpose": "D"}
METHOD_LABELS = {"otsu": "Otsu + CC", "adaptive": "Adaptive + CC", "watershed": "Otsu + watershed",
                 "cellpose": "Cellpose (pretrained)"}
GT_COLOR = "#ffffff"
PRED_COLOR = "#f2a600"
TEXT = "#191919"
TEXT2 = "#666666"


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "legend.frameon": False,
        "figure.dpi": 100, "savefig.bbox": "tight", "lines.linewidth": 1.5, "lines.markersize": 5,
    })


def _save(fig, path: str | Path, dpi: int = 200) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def label_cmap_image(labels: np.ndarray, seed: int = 3) -> np.ndarray:
    """Random (but reproducible) colour per instance on black background."""
    rng = np.random.default_rng(seed)
    n = int(labels.max())
    colours = np.vstack([[0, 0, 0], rng.uniform(0.25, 1.0, size=(max(n, 1), 3))])
    return colours[labels]


def overlay(image: np.ndarray, pred: np.ndarray | None = None, gt: np.ndarray | None = None) -> np.ndarray:
    """Grey image with GT outlines (white) and predicted outlines (amber)."""
    from .preprocessing import percentile_normalize

    base = percentile_normalize(image, 0.5, 99.5)
    rgb = np.dstack([base] * 3)
    if gt is not None and gt.max() > 0:
        rgb[segmentation.find_boundaries(gt, mode="inner")] = (1.0, 1.0, 1.0)
    if pred is not None and pred.max() > 0:
        rgb[segmentation.find_boundaries(pred, mode="inner")] = matplotlib.colors.to_rgb(PRED_COLOR)
    return rgb


def figure_pipeline_panels(original, preprocessed, binary, instances, gt, path, title: str,
                           dpi: int = 200) -> Path:
    """Six-panel overview: original, preprocessed, binary, watershed instances, GT, overlay."""
    set_style()
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 7.2))
    from .preprocessing import percentile_normalize

    panels = [
        (percentile_normalize(original, 0.5, 99.5), "gray", "(a) Original (display-scaled)"),
        (preprocessed, "gray", "(b) Preprocessed"),
        (binary, "gray", f"(c) Binary mask"),
        (label_cmap_image(instances), None, f"(d) Watershed instances (n={int(instances.max())})"),
        (label_cmap_image(gt) if gt is not None else np.zeros_like(original), None,
         f"(e) Ground truth (n={int(gt.max()) if gt is not None else 0})"),
        (overlay(original, instances, gt), None, "(f) Overlay: GT white, prediction amber"),
    ]
    for ax, (img, cmap, t) in zip(axes.ravel(), panels):
        ax.imshow(img, cmap=cmap, interpolation="nearest")
        ax.set_title(t, loc="left")
        ax.set_axis_off()
    fig.suptitle(title, x=0.01, ha="left", fontsize=11, color=TEXT)
    fig.tight_layout()
    return _save(fig, path, dpi)


def figure_method_overlays(image, predictions: dict[str, np.ndarray], gt, path, title: str,
                           dpi: int = 200) -> Path:
    set_style()
    n = len(predictions)
    fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.8), squeeze=False)
    for ax, (method, pred) in zip(axes[0], predictions.items()):
        ax.imshow(overlay(image, pred, gt))
        ax.set_title(f"{METHOD_LABELS.get(method, method)} (n={int(pred.max())})", loc="left")
        ax.set_axis_off()
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    fig.tight_layout()
    return _save(fig, path, dpi)


def figure_method_comparison(df: pd.DataFrame, path, title: str,
                             metrics=("pixel_dice", "object_f1", "mean_ap", "count_rel_error"),
                             dpi: int = 200) -> Path:
    """Per-image distribution (dots) and mean (bar outline) of each metric for each method."""
    set_style()
    methods = [m for m in METHOD_COLORS if m in df["method"].unique()] + \
              [m for m in df["method"].unique() if m not in METHOD_COLORS]
    nice = {"pixel_dice": "Pixel Dice", "pixel_iou": "Pixel IoU", "object_f1": "Object F1 @ IoU 0.5",
            "mean_ap": "Mean accuracy, IoU 0.5-0.95", "count_rel_error": "Relative count error",
            "object_precision": "Object precision", "object_recall": "Object recall"}
    fig, axes = plt.subplots(1, len(metrics), figsize=(3.0 * len(metrics), 3.4))
    rng = np.random.default_rng(0)
    for ax, metric in zip(np.atleast_1d(axes), metrics):
        for i, m in enumerate(methods):
            vals = df.loc[df["method"] == m, metric].dropna().to_numpy()
            if vals.size == 0:
                continue
            x = i + rng.uniform(-0.15, 0.15, vals.size)
            ax.scatter(x, vals, s=12, color=METHOD_COLORS.get(m, "#888888"),
                       marker=METHOD_MARKERS.get(m, "o"), alpha=0.7, linewidths=0)
            ax.hlines(vals.mean(), i - 0.3, i + 0.3, color=TEXT, linewidth=1.5)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels([METHOD_LABELS.get(m, m) for m in methods], rotation=30, ha="right")
        ax.set_title(nice.get(metric, metric), loc="left")
        ax.grid(axis="x", visible=False)
    fig.suptitle(title + "\nDots: individual images; black line: mean", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return _save(fig, path, dpi)


def figure_robustness(df: pd.DataFrame, path, title: str, metric: str = "object_f1",
                      dpi: int = 200) -> Path:
    """Metric vs degradation severity, one panel per degradation, mean +/- SD across images."""
    set_style()
    kinds = [k for k in ("gaussian_noise", "contrast", "brightness", "blur") if k in df["degradation"].unique()]
    xlabels = {"gaussian_noise": "Noise sigma (fraction of range)", "contrast": "Contrast factor",
               "brightness": "Brightness offset (fraction of range)", "blur": "Blur sigma (pixels)"}
    fig, axes = plt.subplots(1, len(kinds), figsize=(3.3 * len(kinds), 3.3), sharey=True, squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        sub = df[df["degradation"] == kind]
        for m in [x for x in METHOD_COLORS if x in sub["method"].unique()]:
            g = sub[sub["method"] == m].groupby("level")[metric].agg(["mean", "std"]).reset_index()
            ax.errorbar(g["level"], g["mean"], yerr=g["std"].fillna(0), color=METHOD_COLORS[m],
                        marker=METHOD_MARKERS[m], capsize=2, label=METHOD_LABELS[m])
        ax.set_xlabel(xlabels[kind])
        ax.set_title(kind.replace("_", " ").capitalize(), loc="left")
        if kind == "contrast":
            ax.invert_xaxis()
    axes[0][0].set_ylabel(metric.replace("_", " "))
    axes[0][-1].legend(loc="lower left", fontsize=8)
    fig.suptitle(title + "\nMean +/- SD across images", x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return _save(fig, path, dpi)


def figure_count_comparison(df: pd.DataFrame, path, title: str, dpi: int = 200) -> Path:
    set_style()
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    hi = float(max(df["n_gt"].max(), df["n_pred"].max())) * 1.05 + 1
    ax.plot([0, hi], [0, hi], color=TEXT2, linewidth=1, linestyle="--", label="Perfect agreement")
    for m in [x for x in METHOD_COLORS if x in df["method"].unique()]:
        s = df[df["method"] == m]
        ax.scatter(s["n_gt"], s["n_pred"], s=18, color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                   label=METHOD_LABELS[m], alpha=0.8, linewidths=0)
    ax.set_xlim(0, hi); ax.set_ylim(0, hi)
    ax.set_xlabel("Ground-truth nuclei per image")
    ax.set_ylabel("Predicted nuclei per image")
    ax.set_title(title, loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path, dpi)


def figure_touching_pairs(df: pd.DataFrame, path, title: str, dpi: int = 200) -> Path:
    set_style()
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for m in [x for x in METHOD_COLORS if x in df["method"].unique()]:
        g = df[df["method"] == m].groupby("separation")["correctly_split"].mean().reset_index()
        ax.plot(g["separation"], g["correctly_split"], color=METHOD_COLORS[m], marker=METHOD_MARKERS[m],
                label=METHOD_LABELS[m])
    ax.axvline(0, color=TEXT2, linewidth=0.8, linestyle=":")
    ax.set_xlabel("Edge separation between the two nuclei (pixels; <0 = overlapping)")
    ax.set_ylabel("Fraction of trials with both\nnuclei matched (IoU >= 0.5)")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title, loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path, dpi)


def figure_crowding(df: pd.DataFrame, path, title: str, dpi: int = 200) -> Path:
    set_style()
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    for m in [x for x in METHOD_COLORS if x in df["method"].unique()]:
        g = df[df["method"] == m].groupby("gap_bin", observed=False)["matched"].mean()
        ax.plot(range(len(g)), g.values, color=METHOD_COLORS[m], marker=METHOD_MARKERS[m], label=METHOD_LABELS[m])
        ticks = [str(b) for b in g.index]
    ax.set_xticks(range(len(ticks)))
    ax.set_xticklabels(ticks, rotation=20)
    ax.set_xlabel("Gap to nearest neighbouring nucleus (pixels)")
    ax.set_ylabel("Object recall")
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title, loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, path, dpi)


def figure_dataset_statistics(stats: pd.DataFrame, path, title: str, dpi: int = 200) -> Path:
    set_style()
    cols = [c for c in ("n_nuclei", "area_median", "intensity_p99") if c in stats]
    names = {"n_nuclei": "Nuclei per image", "area_median": "Median nucleus area (px)",
             "intensity_p99": "99th-percentile intensity (raw)"}
    fig, axes = plt.subplots(1, len(cols), figsize=(3.4 * len(cols), 3.0), squeeze=False)
    for ax, c in zip(axes[0], cols):
        ax.hist(stats[c].dropna(), bins=20, color=METHOD_COLORS["otsu"], edgecolor="white", linewidth=0.8)
        ax.set_xlabel(names[c]); ax.set_ylabel("Images")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10)
    fig.tight_layout()
    return _save(fig, path, dpi)
