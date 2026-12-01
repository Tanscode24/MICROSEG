"""Assemble result tables into a Markdown results section.

    python scripts/generate_report.py --dataset bbbc039 --split test
    python scripts/generate_report.py --dataset synthetic

BBBC039 -> reports/generated_results.md (the result tables used in
           reports/research_report.md).
SYNTHETIC -> results/tables/synthetic_all/SYNTHETIC_software_check.md
           (never written into reports/, so it cannot be mistaken for findings).
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from _common import ROOT, add_common_args, data_kind, load_config, results_paths

from microseg.reporting import markdown_table


def display_path(path: Path) -> str:
    """Path relative to the project root when possible.

    On Windows, os.path.relpath raises ValueError when the two paths are on
    different drives (e.g. results on C: and project on D:); fall back to the
    absolute path in that case.
    """
    try:
        return os.path.relpath(path, ROOT)
    except ValueError:
        return str(path)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate results markdown")
    add_common_args(ap)
    ap.add_argument("--split", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    kind = data_kind(args.dataset)
    run = f"{args.dataset}_{args.split or 'all'}"
    t = results_paths(cfg, run)["tables"]
    b = results_paths(cfg, run + "_benchmark")["tables"]
    lines = [f"# Generated results - {kind} ({args.split or 'all images'})", "",
             f"Generated {datetime.now(timezone.utc).isoformat(timespec='seconds')} from {display_path(t)}", ""]
    if kind == "SYNTHETIC":
        lines += ["> **SYNTHETIC DATA. These numbers verify that the software runs end to end. "
                  "They are not microscopy results and must not be reported as findings.**", ""]
    f = t / "method_summary.csv"
    if not f.exists():
        print(f"Missing {f}. Run scripts/run_pipeline.py first.")
        return 1
    s = pd.read_csv(f)
    lines += ["## Segmentation accuracy (macro mean over images)", "",
              markdown_table(s, ["method", "n_images", "pixel_dice_mean", "pixel_iou_mean", "object_precision_mean",
                                 "object_recall_mean", "object_f1_mean", "mean_ap_mean", "mean_matched_iou_mean"]), "",
              "## Counting and error types", "",
              markdown_table(s, ["method", "total_gt", "total_pred", "count_abs_error_mean", "count_rel_error_mean",
                                 "false_positives_mean", "missed_instances_mean", "n_merges_mean", "n_splits_mean"]), "",
              "## Micro-averaged object scores", "",
              markdown_table(s, ["method", "micro_object_precision", "micro_object_recall", "micro_object_f1"]), ""]
    f = b / "robustness_summary.csv"
    if f.exists():
        r = pd.read_csv(f)
        lines += ["## Robustness (object F1, macro mean)", ""]
        for kind_ in r["degradation"].unique():
            sub = r[r["degradation"] == kind_].pivot(index="level", columns="method", values="object_f1_mean").reset_index()
            sub.columns = [str(c) for c in sub.columns]
            lines += [f"### {kind_}", "", markdown_table(sub, list(sub.columns)), ""]
    f = b / "touching_pairs.csv"
    if f.exists():
        tp = pd.read_csv(f)
        piv = tp.groupby(["separation", "method"])["correctly_split"].mean().unstack().reset_index()
        piv.columns = [str(c) for c in piv.columns]
        lines += ["## Touching-pair experiment (SYNTHETIC by design; fraction correctly split)", "",
                  markdown_table(piv, list(piv.columns)), ""]
    f = b / "crowding.csv"
    if f.exists():
        cr = pd.read_csv(f)
        piv = cr.groupby(["gap_bin", "method"])["matched"].mean().unstack()
        counts = cr[cr["method"] == cr["method"].iloc[0]].groupby("gap_bin").size()
        piv.insert(0, "n_gt_objects", counts)
        piv = piv.reset_index()
        piv["_start"] = piv["gap_bin"].map(lambda s: float(str(s).strip("[(").split(",")[0]))
        piv = piv.sort_values("_start").drop(columns="_start")  # numeric, not text, order
        piv.columns = [str(c) for c in piv.columns]
        lines += ["## Recall by nearest-neighbour gap", "", markdown_table(piv, list(piv.columns)), ""]
    target = (ROOT / "reports" / "generated_results.md") if kind == "BBBC039" else (t / "SYNTHETIC_software_check.md")
    target.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
