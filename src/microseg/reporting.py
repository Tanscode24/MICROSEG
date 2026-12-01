"""CSV, JSON and Markdown outputs for experiments."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .utils import environment_info, write_json

SUMMARY_METRICS = ["pixel_dice", "pixel_iou", "pixel_precision", "pixel_recall",
                   "object_precision", "object_recall", "object_f1", "mean_ap", "mean_matched_iou",
                   "count_abs_error", "count_rel_error", "false_positives", "missed_instances",
                   "n_merges", "n_splits", "seconds"]


def save_table(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6g")
    return path


def summarize(df: pd.DataFrame, group: list[str] | None = None) -> pd.DataFrame:
    """Per-method macro averages (mean, SD, median over images) and micro-averaged object scores.

    Micro-averaged scores pool TP/FP/FN across all images before dividing, so
    images with many nuclei weigh more; macro averages weigh every image equally.
    Both are reported because they can differ substantially.
    """
    group = group or ["method"]
    rows = []
    for key, sub in df.groupby(group, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group, key))
        row["n_images"] = len(sub)
        for m in SUMMARY_METRICS:
            if m in sub:
                v = pd.to_numeric(sub[m], errors="coerce")
                row[f"{m}_mean"] = float(np.nanmean(v)) if v.notna().any() else np.nan
                row[f"{m}_sd"] = float(np.nanstd(v, ddof=1)) if v.notna().sum() > 1 else np.nan
                row[f"{m}_median"] = float(np.nanmedian(v)) if v.notna().any() else np.nan
        if {"tp", "false_positives", "missed_instances"} <= set(sub.columns):
            tp, fp, fn = sub["tp"].sum(), sub["false_positives"].sum(), sub["missed_instances"].sum()
            row["micro_object_precision"] = tp / (tp + fp) if tp + fp else np.nan
            row["micro_object_recall"] = tp / (tp + fn) if tp + fn else np.nan
            row["micro_object_f1"] = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else np.nan
            row["total_gt"] = int(sub["n_gt"].sum())
            row["total_pred"] = int(sub["n_pred"].sum())
        rows.append(row)
    return pd.DataFrame(rows)


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "n/a"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    return f"{float(v):.3f}"


def markdown_table(summary: pd.DataFrame, columns: list[str]) -> str:
    cols = [c for c in columns if c in summary.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in summary.iterrows():
        lines.append("| " + " | ".join(_fmt(r[c]) if not isinstance(r[c], str) else r[c] for c in cols) + " |")
    return "\n".join(lines)


def write_experiment_summary(out_dir: str | Path, data_kind: str, summary: pd.DataFrame, cfg: dict,
                             extra: dict | None = None) -> tuple[Path, Path]:
    """Write ``summary.json`` and ``summary.md`` for one experiment run."""
    out_dir = Path(out_dir)
    banner = ""
    if data_kind.upper().startswith("SYNTH"):
        banner = ("> **SYNTHETIC DATA - SOFTWARE FUNCTIONALITY CHECK ONLY.** These numbers come from "
                  "procedurally generated images and are not microscopy or biological findings.\n\n")
    meta = {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "data_kind": data_kind, "environment": environment_info(), "config": cfg,
            "summary": summary.to_dict(orient="records")}
    if extra:
        meta.update(extra)
    jpath = write_json(meta, out_dir / "summary.json")
    md = [f"# Experiment summary ({data_kind})", "", banner,
          f"Generated (UTC): {meta['generated_utc']}", "",
          "## Per-method results (macro mean over images)", "",
          markdown_table(summary, ["method", "n_images", "pixel_dice_mean", "pixel_iou_mean",
                                   "object_precision_mean", "object_recall_mean", "object_f1_mean",
                                   "mean_ap_mean", "count_rel_error_mean", "n_merges_mean",
                                   "n_splits_mean"]), "",
          "## Micro-averaged object scores (TP/FP/FN pooled over images)", "",
          markdown_table(summary, ["method", "total_gt", "total_pred", "micro_object_precision",
                                   "micro_object_recall", "micro_object_f1"]), "",
          "Matching: Hungarian one-to-one assignment, TP if IoU >= "
          f"{cfg['evaluation']['iou_threshold']}. See docs/methodology.md.", ""]
    mpath = out_dir / "summary.md"
    mpath.write_text("\n".join(md), encoding="utf-8")
    return jpath, mpath
