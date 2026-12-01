"""Create summary figures from result tables (no re-segmentation).

    python scripts/generate_figures.py --dataset bbbc039 --split test
    python scripts/generate_figures.py --dataset synthetic

Reads results/tables/<dataset>_<split>/ and <dataset>_<split>_benchmark/
and writes figures + captions.md to results/figures/<dataset>_<split>/.
"""

from __future__ import annotations

import argparse
import sys

import pandas as pd

from _common import add_common_args, data_kind, load_config, results_paths

from microseg import visualization as viz


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate summary figures")
    add_common_args(ap)
    ap.add_argument("--split", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    kind = data_kind(args.dataset)
    tag = "SYNTHETIC (software test) - " if kind == "SYNTHETIC" else "BBBC039 - "
    run = f"{args.dataset}_{args.split or 'all'}"
    main_t = results_paths(cfg, run)
    bench_t = results_paths(cfg, run + "_benchmark")["tables"]
    fig_dir, dpi = main_t["figures"], cfg["figures"]["dpi"]
    captions = [f"# Figure captions ({kind})", ""]
    made = 0

    f = main_t["tables"] / "per_image_metrics.csv"
    if f.exists():
        df = pd.read_csv(f)
        if "pixel_dice" in df:
            viz.figure_method_comparison(df, fig_dir / "method_comparison.png", tag + "segmentation quality per method", dpi=dpi)
            captions += ["**method_comparison.png** - Per-image pixel Dice, object F1 (Hungarian matching, IoU >= "
                         f"{cfg['evaluation']['iou_threshold']}), mean accuracy over IoU 0.50-0.95 and relative count "
                         f"error for each method; dots are images (n={df['image_id'].nunique()}), black lines are means.", ""]
            viz.figure_count_comparison(df, fig_dir / "count_comparison.png", tag + "nuclei counts", dpi=dpi)
            captions += ["**count_comparison.png** - Predicted vs ground-truth nuclei per image. Points below the "
                         "dashed line indicate under-counting (typically merged touching nuclei).", ""]
            made += 2
    else:
        print(f"Missing {f}; run scripts/run_pipeline.py first.")

    f = bench_t / "robustness.csv"
    if f.exists():
        rob = pd.read_csv(f)
        for metric in ("object_f1", "pixel_dice"):
            viz.figure_robustness(rob, fig_dir / f"robustness_{metric}.png", tag + f"robustness ({metric})", metric, dpi)
            captions += [f"**robustness_{metric}.png** - {metric} as each degradation becomes more severe "
                         f"(n={rob['image_id'].nunique()} images). Contrast reduction includes fixed noise "
                         f"(sigma={cfg['robustness']['contrast_noise_sigma']}); all degraded images re-quantised to "
                         f"{cfg['robustness']['quantization_levels']} levels. Error bars: SD across images.", ""]
            made += 1
    f = bench_t / "touching_pairs.csv"
    if f.exists():
        tp = pd.read_csv(f)
        viz.figure_touching_pairs(tp, fig_dir / "touching_pairs.png", "Synthetic touching-pair experiment", dpi)
        captions += ["**touching_pairs.png** - SYNTHETIC controlled experiment: fraction of trials in which both of two "
                     "disc-shaped nuclei (radius 12 px) were recovered at IoU >= 0.5, versus edge separation. "
                     f"{tp['trial'].nunique()} noise realisations per separation.", ""]
        made += 1
    f = bench_t / "crowding.csv"
    if f.exists():
        cr = pd.read_csv(f)
        order = list(dict.fromkeys(cr["gap_bin"]))
        cr["gap_bin"] = pd.Categorical(cr["gap_bin"], categories=sorted(order, key=lambda s: float(s.strip("[(").split(",")[0])), ordered=True)
        viz.figure_crowding(cr, fig_dir / "crowding_recall.png", tag + "recall vs crowding", dpi)
        captions += ["**crowding_recall.png** - Object recall of ground-truth nuclei grouped by boundary-to-boundary gap "
                     "to their nearest neighbour (0 = touching).", ""]
        made += 1
    (fig_dir / "captions.md").write_text("\n".join(captions), encoding="utf-8")
    print(f"{made} figures written to {fig_dir}")
    return 0 if made else 1


if __name__ == "__main__":
    sys.exit(main())
