"""Grid search of key classical parameters on a TUNING split (never the test split).

    python scripts/tune_parameters.py --dataset bbbc039 --split validation
    python scripts/tune_parameters.py --dataset bbbc039 --split validation --write-config

Searches watershed ``min_distance`` x Gaussian ``sigma`` x ``min_object_size``
and ranks settings by mean object F1 (IoU 0.5). With --write-config the best
setting is written to config_tuned.yaml (config.yaml is never overwritten).
"""

from __future__ import annotations

import argparse
import copy
import itertools
import sys

import pandas as pd

from _common import ROOT, add_common_args, dataset_root, load_config, results_paths

from microseg import pipeline
from microseg.config import save_config
from microseg.reporting import save_table
from microseg.utils import get_logger


def main() -> int:
    ap = argparse.ArgumentParser(description="Tune classical parameters")
    add_common_args(ap)
    ap.add_argument("--split", default="validation")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--min-distance", nargs="+", type=int, default=[4, 5, 7, 9, 11])
    ap.add_argument("--sigma", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    ap.add_argument("--min-size", nargs="+", type=int, default=[15, 30, 60])
    ap.add_argument("--write-config", action="store_true")
    args = ap.parse_args()
    if args.split == "test":
        print("Refusing to tune on the test split (it must stay held out).")
        return 2
    cfg = load_config(args.config)
    run = f"{args.dataset}_{args.split}_tuning"
    out = results_paths(cfg, run)
    log = get_logger(out["logs"] / f"{run}.log")
    root = dataset_root(cfg, args.dataset, args.root)
    try:
        pairs = pipeline.collect_pairs(root, cfg, args.split)
    except ValueError as exc:
        log.warning(f"{exc}; falling back to all images (do NOT report test results from these).")
        pairs = pipeline.collect_pairs(root, cfg, None)
    rows = []
    for md, sg, ms in itertools.product(args.min_distance, args.sigma, args.min_size):
        c = copy.deepcopy(cfg)
        c["watershed"]["min_distance"] = md
        c["preprocessing"]["gaussian_sigma"] = sg
        c["classical"]["min_object_size"] = ms
        c["watershed"]["min_object_size"] = ms
        df = pipeline.run_dataset(pairs, c, ["watershed"], None, args.limit)
        rows.append({"min_distance": md, "gaussian_sigma": sg, "min_object_size": ms,
                     "object_f1": df["object_f1"].mean(), "mean_ap": df["mean_ap"].mean(),
                     "pixel_dice": df["pixel_dice"].mean(), "count_rel_error": df["count_rel_error"].mean()})
        log.info(f"min_distance={md} sigma={sg} min_size={ms} -> F1={rows[-1]['object_f1']:.3f}")
    res = pd.DataFrame(rows).sort_values("object_f1", ascending=False)
    save_table(res, out["tables"] / "grid_search.csv")
    best = res.iloc[0]
    log.info(f"Best: {best.to_dict()}")
    if args.write_config:
        c = copy.deepcopy(cfg)
        c["watershed"]["min_distance"] = int(best["min_distance"])
        c["preprocessing"]["gaussian_sigma"] = float(best["gaussian_sigma"])
        c["classical"]["min_object_size"] = int(best["min_object_size"])
        c["watershed"]["min_object_size"] = int(best["min_object_size"])
        save_config(c, ROOT / "config_tuned.yaml")
        log.info("Wrote config_tuned.yaml - use with --config config_tuned.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
