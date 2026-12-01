"""End-to-end orchestration: segmentation, evaluation and experiments."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import classical, evaluation, preprocessing, robustness, synthetic, watershed
from .data_loader import ImagePair, find_pairs, load_image, load_mask, load_splits, save_label_image
from .utils import get_logger, timer

AVAILABLE_METHODS = ("otsu", "adaptive", "watershed", "cellpose")


def build_cellpose(cfg: dict):
    """Create a Cellpose segmenter, or return None (with a log message) if unavailable."""
    from .deep_learning import CellposeSegmenter, cellpose_available, settings_from_config

    log = get_logger()
    if not cellpose_available():
        log.warning("Cellpose not installed - skipping 'cellpose' method (classical methods unaffected).")
        return None
    try:
        seg = CellposeSegmenter(settings_from_config(cfg))
        log.info(f"Cellpose ready: {seg.describe()}")
        return seg
    except Exception as exc:  # weights download / CUDA problems
        log.warning(f"Cellpose could not be initialised ({exc}); skipping.")
        return None


def segment(image: np.ndarray, method: str, cfg: dict, cellpose_segmenter=None) -> dict:
    """Segment one raw image. Returns dict with 'labels', 'preprocessed', 'binary'."""
    method = method.lower()
    if method == "cellpose":
        if cellpose_segmenter is None:
            raise RuntimeError("Cellpose requested but no segmenter available")
        lab = cellpose_segmenter.segment(np.asarray(image, dtype=np.float32))
        return {"labels": lab, "preprocessed": None, "binary": lab > 0}
    pre = preprocessing.preprocess(image, cfg)
    if method in ("otsu", "adaptive"):
        binary = classical.binary_mask(pre, cfg, method)
        lab = classical.label_components(binary)
    elif method == "watershed":
        binary = classical.binary_mask(pre, cfg, cfg["classical"]["threshold_method"])
        w = cfg["watershed"]
        lab = watershed.watershed_from_mask(binary, int(w["min_distance"]), float(w["smoothing_sigma"]),
                                            w.get("footprint_size"), float(w["compactness"]),
                                            int(w["min_object_size"]))
    else:
        raise ValueError(f"Unknown method '{method}'. Options: {AVAILABLE_METHODS}")
    return {"labels": lab, "preprocessed": pre, "binary": binary}


def resolve_methods(cfg: dict, methods: list[str] | None) -> tuple[list[str], object]:
    methods = [m.lower() for m in (methods or cfg["methods"])]
    if cfg.get("cellpose", {}).get("enabled") and "cellpose" not in methods:
        methods.append("cellpose")
    cp = build_cellpose(cfg) if "cellpose" in methods else None
    if "cellpose" in methods and cp is None:
        methods = [m for m in methods if m != "cellpose"]
    return methods, cp


def collect_pairs(root: str | Path, cfg: dict, split: str | None = None) -> list[ImagePair]:
    root = Path(root)
    p = cfg["paths"]
    splits = load_splits(root / p["metadata_subdir"])
    pairing = find_pairs(root / p["images_subdir"], root / p["masks_subdir"], splits)
    pairs = pairing.pairs
    if split:
        if split not in splits:
            raise ValueError(f"Split '{split}' not found in {root / p['metadata_subdir']}")
        pairs = [x for x in pairs if x.split == split]
    return pairs


def run_dataset(pairs: list[ImagePair], cfg: dict, methods: list[str] | None = None,
                masks_dir: str | Path | None = None, limit: int | None = None) -> pd.DataFrame:
    """Segment + evaluate every pair with every method -> per-image metrics table."""
    log = get_logger()
    methods, cp = resolve_methods(cfg, methods)
    ch = cfg["dataset"]["image_channel"]
    dec = cfg["dataset"]["mask_decoding"]
    rows = []
    for i, pair in enumerate(pairs[:limit] if limit else pairs):
        img = load_image(pair.image_path, channel=ch)
        gt = load_mask(pair.mask_path, dec) if pair.mask_path else None
        for m in methods:
            with timer() as t:
                lab = segment(img, m, cfg, cp)["labels"]
            row = {"image_id": pair.image_id, "split": pair.split, "method": m, "seconds": t["seconds"],
                   "n_pred": int(lab.max())}
            if gt is not None:
                row.update(evaluation.evaluate(gt, lab, cfg))
            rows.append(row)
            if masks_dir is not None:
                save_label_image(lab, Path(masks_dir) / m / f"{pair.image_id}.tif")
        log.info(f"[{i + 1}/{len(pairs)}] {pair.image_id} done")
    return pd.DataFrame(rows)


def run_robustness(pairs: list[ImagePair], cfg: dict, methods: list[str] | None = None,
                   limit: int | None = None) -> pd.DataFrame:
    """Evaluate every method under every degradation level."""
    log = get_logger()
    methods, cp = resolve_methods(cfg, methods)
    rng = np.random.default_rng(cfg["project"]["seed"])
    levels = robustness.degradation_levels(cfg)
    r = cfg["robustness"]
    rows = []
    sel = pairs[:limit] if limit else pairs
    for i, pair in enumerate(sel):
        img = load_image(pair.image_path, channel=cfg["dataset"]["image_channel"])
        gt = load_mask(pair.mask_path, cfg["dataset"]["mask_decoding"])
        for kind, vals in levels.items():
            for level in vals:
                deg = robustness.degrade(img, kind, level, rng, int(r.get("quantization_levels", 4096)),
                                         float(r.get("contrast_noise_sigma", 0.01)))
                q = preprocessing.image_quality(deg, gt > 0)
                for m in methods:
                    lab = segment(deg, m, cfg, cp)["labels"]
                    row = {"image_id": pair.image_id, "method": m, "degradation": kind, "level": level,
                           "snr": q.get("snr"), "noise_sigma_est": q["noise_sigma"]}
                    row.update(evaluation.evaluate(gt, lab, cfg))
                    rows.append(row)
        log.info(f"[robustness {i + 1}/{len(sel)}] {pair.image_id} done")
    return pd.DataFrame(rows)


def run_touching_pairs(cfg: dict, methods: list[str] | None = None,
                       separations=(-14, -12, -10, -8, -6, -4, -2, 0, 1, 2, 4, 6), trials: int = 10,
                       radius: float = 12.0) -> pd.DataFrame:
    """Synthetic controlled experiment: can each method split two nuclei at a given separation?

    Synthetic by design (the separation must be controlled exactly); this
    characterises algorithm behaviour, not biology.
    """
    methods, cp = resolve_methods(cfg, [m for m in (methods or cfg["methods"])])
    rows = []
    for sep in separations:
        for t in range(trials):
            img, gt = synthetic.touching_pair(float(sep), radius=radius, seed=1000 * t + int(round(sep * 10)) + 500)
            for m in methods:
                lab = segment(img, m, cfg, cp)["labels"]
                res = evaluation.instance_metrics(gt, lab, float(cfg["evaluation"]["iou_threshold"]))
                rows.append({"separation": sep, "trial": t, "method": m, "n_pred": res["n_pred"],
                             "tp": res["tp"], "correctly_split": res["tp"] == 2 and res["n_pred"] == 2})
    return pd.DataFrame(rows)


def run_crowding(pairs: list[ImagePair], cfg: dict, methods: list[str] | None = None,
                 limit: int | None = None) -> pd.DataFrame:
    """Per-GT-object recall stratified by gap to the nearest neighbouring nucleus."""
    methods, cp = resolve_methods(cfg, methods)
    bins = list(cfg["robustness"]["crowding_bins_px"])
    frames = []
    for pair in (pairs[:limit] if limit else pairs):
        img = load_image(pair.image_path, channel=cfg["dataset"]["image_channel"])
        gt = load_mask(pair.mask_path, cfg["dataset"]["mask_decoding"])
        for m in methods:
            lab = segment(img, m, cfg, cp)["labels"]
            df = robustness.crowding_recall(gt, lab, bins, float(cfg["evaluation"]["iou_threshold"]))
            df["method"], df["image_id"] = m, pair.image_id
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
