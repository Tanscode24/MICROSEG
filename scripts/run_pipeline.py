"""Segment and evaluate a dataset with every configured method.

    python scripts/run_pipeline.py --dataset bbbc039 --split test
    python scripts/run_pipeline.py --dataset synthetic
    python scripts/run_pipeline.py --dataset bbbc039 --split test --methods otsu watershed cellpose

Outputs (run name = <dataset>_<split|all>):
    results/tables/<run>/per_image_metrics.csv
    results/tables/<run>/method_summary.csv, summary.json, summary.md
    results/masks/<run>/<method>/<image_id>.tif     (instance labels, uint16)
    results/figures/<run>/pipeline_<image_id>.png    (six-panel overview)
    results/figures/<run>/methods_<image_id>.png     (overlays per method)
    results/logs/<run>.log, results/logs/<run>_config.yaml
"""

from __future__ import annotations

import argparse
import sys

from _common import add_common_args, data_kind, dataset_root, load_config, results_paths

from microseg import pipeline
from microseg.config import save_config
from microseg.data_loader import load_image, load_mask
from microseg.reporting import save_table, summarize, write_experiment_summary
from microseg.utils import get_logger, set_seed
from microseg.visualization import figure_method_overlays, figure_pipeline_panels


def main() -> int:
    ap = argparse.ArgumentParser(description="Run segmentation + evaluation")
    add_common_args(ap)
    ap.add_argument("--split", default=None, help="training | validation | test (default: all)")
    ap.add_argument("--methods", nargs="+", default=None, help="otsu adaptive watershed cellpose")
    ap.add_argument("--limit", type=int, default=None, help="Process only the first N images")
    ap.add_argument("--n-figures", type=int, default=2, help="Example figures to draw")
    ap.add_argument("--no-masks", action="store_true", help="Do not save predicted masks")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["seed"]))
    run = f"{args.dataset}_{args.split or 'all'}"
    out = results_paths(cfg, run)
    log = get_logger(out["logs"] / f"{run}.log")
    save_config(cfg, out["logs"] / f"{run}_config.yaml")
    kind = data_kind(args.dataset)
    if kind == "SYNTHETIC":
        log.warning("SYNTHETIC data: results check software behaviour only - not findings.")

    root = dataset_root(cfg, args.dataset, args.root)
    try:
        pairs = pipeline.collect_pairs(root, cfg, args.split)
    except ValueError as exc:
        log.error(str(exc))
        return 1
    if not pairs:
        log.error(f"No image-mask pairs found under {root}. See data/README.md.")
        return 1
    log.info(f"{len(pairs)} image-mask pairs from {root} (split={args.split or 'all'})")

    df = pipeline.run_dataset(pairs, cfg, args.methods, None if args.no_masks else out["masks"], args.limit)
    df.insert(0, "data_kind", kind)
    save_table(df, out["tables"] / "per_image_metrics.csv")
    summary = summarize(df)
    save_table(summary, out["tables"] / "method_summary.csv")
    write_experiment_summary(out["tables"], kind, summary, cfg, {"run": run, "dataset_root": str(root)})
    log.info("\n" + summary[["method", "n_images", "pixel_dice_mean", "object_f1_mean",
                             "mean_ap_mean", "count_rel_error_mean"]].to_string(index=False))

    methods_used = list(df["method"].unique())
    cp = pipeline.build_cellpose(cfg) if "cellpose" in methods_used else None
    for pair in pairs[: args.n_figures]:
        img = load_image(pair.image_path, cfg["dataset"]["image_channel"])
        gt = load_mask(pair.mask_path, cfg["dataset"]["mask_decoding"])
        ws = pipeline.segment(img, "watershed", cfg)
        figure_pipeline_panels(img, ws["preprocessed"], ws["binary"], ws["labels"], gt,
                               out["figures"] / f"pipeline_{pair.image_id}.png",
                               f"{kind}: {pair.image_id} - classical pipeline stages", cfg["figures"]["dpi"])
        preds = {m: pipeline.segment(img, m, cfg, cp)["labels"] for m in methods_used}
        figure_method_overlays(img, preds, gt, out["figures"] / f"methods_{pair.image_id}.png",
                               f"{kind}: {pair.image_id} - method comparison (GT white, prediction amber)",
                               cfg["figures"]["dpi"])
    log.info(f"Tables: {out['tables']}")
    log.info(f"Figures: {out['figures']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
