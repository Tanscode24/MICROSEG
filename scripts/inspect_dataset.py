"""Validate a dataset folder and compute dataset statistics.

    python scripts/inspect_dataset.py --dataset bbbc039
    python scripts/inspect_dataset.py --dataset synthetic

Writes:
    results/tables/<dataset>_inspection/validation_per_image.csv
    results/tables/<dataset>_inspection/dataset_statistics.csv
    results/logs/<dataset>_validation.txt
    results/figures/<dataset>_inspection/dataset_statistics.png
Exit code 1 if validation fails (errors found).
"""

from __future__ import annotations

import argparse
import sys

from _common import add_common_args, data_kind, dataset_root, load_config, results_paths

from microseg.data_loader import dataset_statistics, find_pairs, inspect_image, load_splits
from microseg.reporting import save_table
from microseg.validation import validate_dataset
from microseg.visualization import figure_dataset_statistics


def main() -> int:
    ap = argparse.ArgumentParser(description="Validate dataset integrity")
    add_common_args(ap)
    ap.add_argument("--no-stats", action="store_true", help="Skip per-image statistics")
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = dataset_root(cfg, args.dataset, args.root)
    d = cfg["dataset"]
    is_real = args.dataset == "bbbc039"
    report = validate_dataset(root, cfg["paths"]["images_subdir"], cfg["paths"]["masks_subdir"],
                              cfg["paths"]["metadata_subdir"],
                              expected_count=d["expected_count"] if is_real else None,
                              expected_shape=tuple(d["expected_shape"]) if is_real else None,
                              expected_dtype=d["expected_dtype"] if is_real else None,
                              channel=d["image_channel"])
    out = results_paths(cfg, f"{args.dataset}_inspection")
    text = report.to_text()
    if not is_real:
        text = "SYNTHETIC DATA (software test only)\n" + text
    print(text)
    (out["logs"] / f"{args.dataset}_validation.txt").write_text(text, encoding="utf-8")
    if not report.per_image.empty:
        save_table(report.per_image, out["tables"] / "validation_per_image.csv")
    if report.ok and not args.no_stats:
        splits = load_splits(root / cfg["paths"]["metadata_subdir"])
        pairs = find_pairs(root / cfg["paths"]["images_subdir"], root / cfg["paths"]["masks_subdir"], splits).pairs
        if pairs:
            print("\nExample image header:", inspect_image(pairs[0].image_path))
            stats = dataset_statistics(pairs, d["image_channel"], d["mask_decoding"])
            save_table(stats, out["tables"] / "dataset_statistics.csv")
            print("\nDataset statistics (summary):")
            print(stats.describe().T[["mean", "std", "min", "max"]].to_string())
            figure_dataset_statistics(stats, out["figures"] / "dataset_statistics.png",
                                      f"{data_kind(args.dataset)} dataset statistics (n={len(stats)} images)",
                                      cfg["figures"]["dpi"])
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main())
