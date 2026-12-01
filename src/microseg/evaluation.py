"""Evaluation metrics for instance-labelled nuclei masks.

Two levels are reported because they answer different questions.

Pixel level (foreground vs background, labels ignored)
------------------------------------------------------
TP/FP/FN are pixel counts of ``gt > 0`` vs ``pred > 0``.

* Dice = 2TP / (2TP + FP + FN)     (identical to pixel F1)
* IoU (Jaccard) = TP / (TP + FP + FN)
* Precision = TP / (TP + FP),  Recall = TP / (TP + FN)

A segmentation can score a high pixel Dice while merging every pair of
touching nuclei, so pixel metrics alone are inadequate for counting tasks.

Instance level (object matching)
--------------------------------
1. The IoU between every ground-truth object g and predicted object p is
   computed from the label contingency table.
2. A one-to-one assignment maximising total IoU is found with the Hungarian
   algorithm (``scipy.optimize.linear_sum_assignment``).
3. An assigned pair is a **true positive** only if IoU >= ``iou_threshold``
   (default 0.5). For thresholds > 0.5 a match is necessarily unique, so the
   assignment step only matters for thresholds <= 0.5.
4. Unmatched predictions are **false positives**; unmatched ground-truth
   objects are **false negatives (missed instances)**.

Reported: object precision TP/(TP+FP), object recall TP/(TP+FN), object F1
2TP/(2TP+FP+FN), DSB-2018-style accuracy TP/(TP+FP+FN) averaged over IoU
thresholds 0.50:0.05:0.95 (``mean_ap``), mean IoU of matched pairs, absolute
count error |N_pred - N_gt| and relative count error |N_pred - N_gt| / N_gt.

Merge / split errors (inspired by Caicedo et al., 2019; our own definitions)
---------------------------------------------------------------------------
* split: a GT object of which >= 2 predicted objects each cover at least
  ``overlap`` (default 25 %) of the GT object's area.
* merge: a predicted object that contains >= 2 GT objects, each with at
  least ``overlap`` of its own area inside that prediction.

Undefined ratios (0/0) are returned as NaN, except that when both GT and
prediction are empty every agreement score is 1.0. Aggregate with nanmean.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from skimage import segmentation

NAN = float("nan")


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b > 0 else NAN


def _relabel(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels)
    if labels.dtype == bool:
        from skimage import measure

        labels = measure.label(labels)
    return segmentation.relabel_sequential(labels.astype(np.int64))[0]


# ------------------------------------------------------------------- pixel level
def pixel_metrics(gt: np.ndarray, pred: np.ndarray) -> dict:
    g = np.asarray(gt) > 0
    p = np.asarray(pred) > 0
    if g.shape != p.shape:
        raise ValueError(f"Shape mismatch: gt {g.shape} vs pred {p.shape}")
    tp = int(np.logical_and(g, p).sum())
    fp = int(np.logical_and(~g, p).sum())
    fn = int(np.logical_and(g, ~p).sum())
    if tp + fp + fn == 0:  # both empty: perfect agreement
        return {"pixel_dice": 1.0, "pixel_iou": 1.0, "pixel_precision": 1.0,
                "pixel_recall": 1.0, "pixel_f1": 1.0, "pixel_tp": 0, "pixel_fp": 0, "pixel_fn": 0}
    dice = 2 * tp / (2 * tp + fp + fn)
    return {
        "pixel_dice": float(dice),
        "pixel_iou": float(tp / (tp + fp + fn)),
        "pixel_precision": _safe_div(tp, tp + fp),
        "pixel_recall": _safe_div(tp, tp + fn),
        "pixel_f1": float(dice),
        "pixel_tp": tp, "pixel_fp": fp, "pixel_fn": fn,
    }


# ---------------------------------------------------------------- instance level
def overlap_table(gt: np.ndarray, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (intersection[n_gt+1, n_pred+1], gt_areas, pred_areas); row/col 0 = background."""
    g = _relabel(gt)
    p = _relabel(pred)
    if g.shape != p.shape:
        raise ValueError(f"Shape mismatch: gt {g.shape} vs pred {p.shape}")
    ng, npr = int(g.max()), int(p.max())
    idx = g.ravel() * (npr + 1) + p.ravel()
    inter = np.bincount(idx, minlength=(ng + 1) * (npr + 1)).reshape(ng + 1, npr + 1)
    return inter, inter.sum(axis=1), inter.sum(axis=0)


def iou_matrix(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """IoU between every GT object (rows) and predicted object (cols), background excluded."""
    inter, ga, pa = overlap_table(gt, pred)
    inter = inter[1:, 1:].astype(np.float64)
    union = ga[1:, None] + pa[None, 1:] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, inter / union, 0.0)
    return iou


def match_instances(iou: np.ndarray, iou_threshold: float = 0.5) -> list[tuple[int, int, float]]:
    """Hungarian one-to-one matching; returns (gt_index, pred_index, iou) with iou >= threshold.

    Indices are 0-based positions in the IoU matrix (object label - 1).
    """
    if iou.size == 0:
        return []
    rows, cols = linear_sum_assignment(-iou)
    return [(int(r), int(c), float(iou[r, c])) for r, c in zip(rows, cols) if iou[r, c] >= iou_threshold]


def merge_split_counts(gt: np.ndarray, pred: np.ndarray, overlap: float = 0.25) -> dict:
    inter, ga, pa = overlap_table(gt, pred)
    inter = inter[1:, 1:].astype(np.float64)
    if inter.size == 0:
        return {"n_merges": 0, "n_splits": 0}
    gt_frac = inter / np.maximum(ga[1:, None], 1)   # fraction of each GT object covered by each pred
    significant = gt_frac >= overlap
    splits = int((significant.sum(axis=1) >= 2).sum())
    merges = int((significant.sum(axis=0) >= 2).sum())
    return {"n_merges": merges, "n_splits": splits}


def instance_metrics(gt: np.ndarray, pred: np.ndarray, iou_threshold: float = 0.5,
                     ap_thresholds: list[float] | None = None, overlap: float = 0.25) -> dict:
    iou = iou_matrix(gt, pred)
    n_gt, n_pred = iou.shape
    matches = match_instances(iou, iou_threshold)
    tp = len(matches)
    fp, fn = n_pred - tp, n_gt - tp
    out = {
        "n_gt": n_gt, "n_pred": n_pred, "tp": tp,
        "false_positives": fp, "missed_instances": fn,
        "object_precision": 1.0 if n_gt == n_pred == 0 else _safe_div(tp, tp + fp),
        "object_recall": 1.0 if n_gt == n_pred == 0 else _safe_div(tp, tp + fn),
        "object_f1": 1.0 if n_gt == n_pred == 0 else _safe_div(2 * tp, 2 * tp + fp + fn),
        "mean_matched_iou": float(np.mean([m[2] for m in matches])) if matches else NAN,
        "count_abs_error": abs(n_pred - n_gt),
        "count_rel_error": _safe_div(abs(n_pred - n_gt), n_gt),
        "count_signed_error": n_pred - n_gt,
    }
    ths = ap_thresholds or [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    if n_gt == n_pred == 0:
        out["mean_ap"] = 1.0
    else:
        accs = []
        for t in ths:
            k = len(match_instances(iou, t))
            accs.append(k / (k + (n_pred - k) + (n_gt - k)))
        out["mean_ap"] = float(np.mean(accs))
    out.update(merge_split_counts(gt, pred, overlap))
    return out


def evaluate(gt: np.ndarray, pred: np.ndarray, cfg: dict | None = None) -> dict:
    """All pixel- and instance-level metrics for one image."""
    from .config import DEFAULT_CONFIG

    e = dict(DEFAULT_CONFIG["evaluation"])
    if cfg:
        e.update(cfg.get("evaluation", {}))
    res = pixel_metrics(gt, pred)
    res.update(instance_metrics(gt, pred, float(e["iou_threshold"]), list(e["ap_thresholds"]),
                                float(e["merge_split_overlap"])))
    return res


def per_object_recall_table(gt: np.ndarray, pred: np.ndarray, iou_threshold: float = 0.5):
    """For each GT object: label, best IoU and whether it was matched (for stratified analyses)."""
    import pandas as pd

    iou = iou_matrix(gt, pred)
    matched = {m[0] for m in match_instances(iou, iou_threshold)}
    best = iou.max(axis=1) if iou.shape[1] else np.zeros(iou.shape[0])
    return pd.DataFrame({"gt_label": np.arange(1, iou.shape[0] + 1),
                         "best_iou": best, "matched": [i in matched for i in range(iou.shape[0])]})
