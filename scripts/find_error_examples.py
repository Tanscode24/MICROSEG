"""Find and plot clear examples of the three main error types on the test split.

    python scripts/find_error_examples.py --config config_tuned.yaml --dataset bbbc039 --split test

Searches every image for:
  1. MERGE  - one watershed object that contains two or more ground-truth
              nuclei (each with >= 50 % of its area inside that object).
  2. SPLIT  - one ground-truth nucleus divided between two or more watershed
              objects (each covering >= 25 % of it).
  3. MISSED DIM NUCLEUS - an isolated ground-truth nucleus (gap to nearest
              neighbour >= 10 px) that neither Otsu nor watershed matched
              (IoU >= 0.5), ranked by how dim it is relative to the other
              nuclei in the same image.
Only "typical" nuclei are eligible, so that examples are representative:
  * the object must not touch the image border (cut-off nuclei are atypical);
  * its area must be at least --min-area-frac (default 0.4) x the median
    nucleus area of that image (excludes tiny annotation fragments).
For each type the clearest example is chosen automatically, a zoomed figure is
saved, and a short data-derived description is written.

Outputs
    results/figures/<run>/examples/example_merge.png, example_split.png, example_missed_dim.png
    results/figures/<run>/examples/examples.md   (captions with image names)
    results/tables/<run>/error_examples.json
If reports/research_report.md contains the tokens {{EXAMPLE_MERGE}},
{{EXAMPLE_SPLIT}} or {{EXAMPLE_MISSED}}, they are replaced by the descriptions.
"""

from __future__ import annotations

import argparse
import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from skimage import measure, segmentation  # noqa: E402

from _common import ROOT, add_common_args, dataset_root, load_config, results_paths  # noqa: E402

from microseg import evaluation, pipeline  # noqa: E402
from microseg.data_loader import load_image, load_mask  # noqa: E402
from microseg.robustness import nearest_neighbour_gap  # noqa: E402
from microseg.visualization import METHOD_LABELS, set_style  # noqa: E402

METHODS = ["otsu", "adaptive", "watershed"]
GT_RGB = (1.0, 1.0, 1.0)
PRED_RGB = matplotlib.colors.to_rgb("#f2a600")
TARGET_RGB = matplotlib.colors.to_rgb("#00b894")


def overlap(gt: np.ndarray, pred: np.ndarray):
    inter, ga, pa = evaluation.overlap_table(gt, pred)
    return inter[1:, 1:].astype(float), ga[1:].astype(float), pa[1:].astype(float)


def matched_gt(gt: np.ndarray, pred: np.ndarray, thr: float) -> set[int]:
    """1-based GT labels that are true positives."""
    return {m[0] + 1 for m in evaluation.match_instances(evaluation.iou_matrix(gt, pred), thr)}


def crop_box(mask: np.ndarray, shape, margin: int = 25):
    rr, cc = np.nonzero(mask)
    r0, r1 = max(rr.min() - margin, 0), min(rr.max() + margin + 1, shape[0])
    c0, c1 = max(cc.min() - margin, 0), min(cc.max() + margin + 1, shape[1])
    return slice(r0, r1), slice(c0, c1)


def stretch(img: np.ndarray) -> np.ndarray:
    lo, hi = np.percentile(img, [0.5, 99.5])
    return np.clip((img.astype(float) - lo) / max(hi - lo, 1e-9), 0, 1)


def outline(base: np.ndarray, labels: np.ndarray, rgb, target: np.ndarray | None = None) -> np.ndarray:
    out = np.dstack([base] * 3).copy() if base.ndim == 2 else base.copy()
    if labels.max() > 0:
        out[segmentation.find_boundaries(labels, mode="inner")] = rgb
    if target is not None and target.any():
        out[segmentation.find_boundaries(target, mode="inner")] = TARGET_RGB
    return out


def plot_example(kind: str, ex: dict, img, gt, preds, path, dpi: int) -> None:
    set_style()
    sl = ex["_crop"]
    base = stretch(img[sl])
    target = ex["_target"][sl]
    panels = [(np.dstack([base] * 3), "Image (contrast stretched to crop)"),
              (outline(base, gt[sl], GT_RGB, target), "Ground truth (target in teal)")]
    for m in METHODS:
        n = len(np.unique(preds[m][sl][target])) - (1 if 0 in preds[m][sl][target] else 0)
        panels.append((outline(base, preds[m][sl], PRED_RGB), f"{METHOD_LABELS[m]}\n{n} object(s) over target"))
    fig, axes = plt.subplots(1, len(panels), figsize=(3.0 * len(panels), 3.4))
    for ax, (im, t) in zip(axes, panels):
        ax.imshow(im, interpolation="nearest")
        ax.set_title(t, fontsize=8, loc="left")
        ax.set_axis_off()
    fig.suptitle(f"{kind}: {ex['image_id']}  (rows {sl[0].start}-{sl[0].stop}, cols {sl[1].start}-{sl[1].stop})",
                 x=0.01, ha="left", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.90))  # leave room so the title never overlaps panel titles
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description="Find clear merge / split / missed-dim examples")
    add_common_args(ap)
    ap.add_argument("--split", default="test")
    ap.add_argument("--no-report-update", action="store_true")
    ap.add_argument("--min-area-frac", type=float, default=0.4,
                    help="Minimum target area as a fraction of the image's median nucleus area")
    args = ap.parse_args()
    cfg = load_config(args.config)
    thr = float(cfg["evaluation"]["iou_threshold"])
    root = dataset_root(cfg, args.dataset, args.root)
    pairs = pipeline.collect_pairs(root, cfg, args.split)
    if not pairs:
        print(f"No pairs found under {root}")
        return 1
    run = f"{args.dataset}_{args.split}"
    out = results_paths(cfg, run)
    best: dict[str, dict | None] = {"merge": None, "split": None, "missed_dim": None}

    for k, pair in enumerate(pairs):
        img = load_image(pair.image_path, cfg["dataset"]["image_channel"])
        gt = load_mask(pair.mask_path, cfg["dataset"]["mask_decoding"])
        if gt.max() == 0:
            continue
        preds = {m: pipeline.segment(img, m, cfg)["labels"] for m in METHODS}
        ws = preds["watershed"]
        inter, ga, pa = overlap(gt, ws)
        frac_gt = inter / np.maximum(ga[:, None], 1)
        med_area = float(np.median(ga)) if ga.size else 1.0
        border = set(np.unique(np.concatenate([gt[0], gt[-1], gt[:, 0], gt[:, -1]]))) - {0}
        eligible = np.array([(lab not in border) and (ga[lab - 1] >= args.min_area_frac * med_area)
                             for lab in range(1, int(gt.max()) + 1)], dtype=bool)

        # 1. merge: watershed object holding >= 2 GT nuclei at >= 50 % each
        for j in range(inter.shape[1]):
            members = np.nonzero((frac_gt[:, j] >= 0.5) & eligible)[0]
            if members.size >= 2:
                score = float(frac_gt[members, j].min()) + 0.01 * members.size
                if best["merge"] is None or score > best["merge"]["score"]:
                    tgt = np.isin(gt, members + 1)
                    otsu_inter, _, _ = overlap(gt, preds["otsu"])
                    otsu_split = int(np.count_nonzero(otsu_inter[members].sum(axis=0) > 0))
                    best["merge"] = {"image_id": pair.image_id, "score": score, "n_gt": int(members.size),
                                     "area_vs_median": [round(float(ga[i]) / med_area, 2) for i in members],
                                     "gt_areas": [int(ga[i]) for i in members],
                                     "min_coverage": round(float(frac_gt[members, j].min()), 2),
                                     "otsu_objects": otsu_split,
                                     "_target": tgt, "_crop": crop_box(tgt, gt.shape), "_k": k}

        # 2. split: GT nucleus shared by >= 2 watershed objects at >= 25 % each
        props = {p.label: p for p in measure.regionprops(gt)}
        for i in range(inter.shape[0]):
            if not eligible[i]:
                continue
            parts = np.nonzero(frac_gt[i] >= 0.25)[0]
            if parts.size >= 2:
                score = float(np.sort(frac_gt[i, parts])[-2])  # second-largest share = how even the split is
                if best["split"] is None or score > best["split"]["score"]:
                    p = props[i + 1]
                    tgt = gt == (i + 1)
                    best["split"] = {"image_id": pair.image_id, "score": score, "n_parts": int(parts.size),
                                     "area": int(ga[i]), "area_vs_median": round(float(ga[i]) / med_area, 2),
                                     "eccentricity": round(float(p.eccentricity), 2),
                                     "solidity": round(float(p.solidity), 2),
                                     "_target": tgt, "_crop": crop_box(tgt, gt.shape), "_k": k}

        # 3. missed dim isolated nucleus
        found = {m: matched_gt(gt, preds[m], thr) for m in METHODS}
        gaps = nearest_neighbour_gap(gt).set_index("gt_label")["nn_gap_px"]
        means = np.asarray(measure.regionprops_table(gt, intensity_image=img.astype(float),
                                                     properties=("label", "intensity_mean"))["intensity_mean"])
        bg = float(np.median(img[gt == 0]))
        med_signal = float(np.median(means)) - bg
        for lab in range(1, int(gt.max()) + 1):
            if (not eligible[lab - 1] or gaps.get(lab, 0) < 10
                    or lab in found["otsu"] or lab in found["watershed"]):
                continue
            rel = (means[lab - 1] - bg) / med_signal if med_signal > 0 else np.nan
            if not np.isfinite(rel):
                continue
            score = -rel  # dimmer = better example
            if best["missed_dim"] is None or score > best["missed_dim"]["score"]:
                tgt = gt == lab
                best["missed_dim"] = {"image_id": pair.image_id, "score": score,
                                      "relative_signal": round(float(rel), 2), "area": int(ga[lab - 1]),
                                      "area_vs_median": round(float(ga[lab - 1]) / med_area, 2),
                                      "gap_px": float(gaps[lab]), "found_by_adaptive": lab in found["adaptive"],
                                      "_target": tgt, "_crop": crop_box(tgt, gt.shape), "_k": k}
        print(f"[{k + 1}/{len(pairs)}] {pair.image_id[:40]} searched")

    # ---- figures + text
    fig_dir = out["figures"] / "examples"
    fig_dir.mkdir(parents=True, exist_ok=True)
    texts, captions, record = {}, ["# Error examples (automatically selected)", ""], {}
    names = {"merge": "example_merge.png", "split": "example_split.png", "missed_dim": "example_missed_dim.png"}
    for kind, ex in best.items():
        if ex is None:
            texts[kind] = None
            captions += [f"**{kind}**: no example meeting the criteria was found.", ""]
            continue
        pair = pairs[ex["_k"]]
        img = load_image(pair.image_path, cfg["dataset"]["image_channel"])
        gt = load_mask(pair.mask_path, cfg["dataset"]["mask_decoding"])
        preds = {m: pipeline.segment(img, m, cfg)["labels"] for m in METHODS}
        plot_example(kind.replace("_", " ").upper(), ex, img, gt, preds, fig_dir / names[kind], cfg["figures"]["dpi"])
        sl = ex["_crop"]
        loc = f"image `{ex['image_id']}` (rows {sl[0].start}–{sl[0].stop}, columns {sl[1].start}–{sl[1].stop})"
        if kind == "merge":
            texts[kind] = (f"{loc}: a single watershed object contains {ex['n_gt']} annotated nuclei "
                           f"(areas {', '.join(map(str, ex['gt_areas']))} px, i.e. "
                           f"{', '.join(map(str, ex['area_vs_median']))}× the median area in that image; each at "
                           f"least {int(ex['min_coverage'] * 100)} % inside it), which Otsu + CC covers with "
                           f"{ex['otsu_objects']} object(s)")
        elif kind == "split":
            texts[kind] = (f"{loc}: one annotated nucleus of {ex['area']} px ({ex['area_vs_median']}× the median "
                           f"area in that image; eccentricity {ex['eccentricity']}, solidity {ex['solidity']}) "
                           f"is divided into {ex['n_parts']} watershed objects")
        else:
            texts[kind] = (f"{loc}: an isolated nucleus ({ex['area']} px, {ex['area_vs_median']}× the median area; "
                           f"{ex['gap_px']:.0f} px from its nearest "
                           f"neighbour) whose background-corrected signal is {ex['relative_signal']}× the median "
                           f"nucleus in that image is missed by Otsu and watershed, and "
                           f"{'is' if ex['found_by_adaptive'] else 'is also not'} recovered by adaptive thresholding")
        captions += [f"**{names[kind]}**: {texts[kind]}. Panels: crop of the raw image (display contrast "
                     "stretched), ground truth (white; target nucleus or nuclei in teal), and predictions of each "
                     "method (amber).", ""]
        record[kind] = {k: v for k, v in ex.items() if not k.startswith("_")}
        record[kind]["description"] = texts[kind]
    (fig_dir / "examples.md").write_text("\n".join(captions), encoding="utf-8")
    (out["tables"] / "error_examples.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("\n".join(captions))

    # ---- fill report tokens
    rpt = ROOT / "reports" / "research_report.md"
    if not args.no_report_update and rpt.exists() and args.dataset == "bbbc039":
        s = rpt.read_text(encoding="utf-8")
        tokens = {"{{EXAMPLE_MERGE}}": texts.get("merge"), "{{EXAMPLE_SPLIT}}": texts.get("split"),
                  "{{EXAMPLE_MISSED}}": texts.get("missed_dim")}
        n = 0
        for tok, txt in tokens.items():
            if tok in s and txt:
                s = s.replace(tok, txt)
                n += 1
        if n:
            rpt.write_text(s, encoding="utf-8")
            print(f"\nFilled {n} example description(s) into {rpt}")
        elif any(t in s for t in tokens):
            print("\nSome example tokens could not be filled (no example found).")
    print(f"\nFigures: {fig_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
