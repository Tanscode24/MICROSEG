"""Robustness benchmark: image degradations, touching nuclei and crowding.

    python scripts/run_benchmark.py --dataset bbbc039 --split test
    python scripts/run_benchmark.py --dataset bbbc039 --split test --limit 20   # quicker
    python scripts/run_benchmark.py --dataset synthetic

Experiments
    1. Degradations (noise, contrast, brightness, blur) on the chosen images.
    2. Touching-pair experiment: synthetic pairs at controlled separation
       (always synthetic by design - characterises algorithm behaviour).
    3. Crowding: recall stratified by nearest-neighbour gap on the chosen images.

Outputs: results/tables/<dataset>_<split>_benchmark/{robustness,touching_pairs,crowding}.csv
"""

from __future__ import annotations

import argparse
import sys

from _common import add_common_args, data_kind, dataset_root, load_config, results_paths

from microseg import pipeline
from microseg.config import save_config
from microseg.reporting import save_table, summarize
from microseg.utils import get_logger, set_seed


def main() -> int:
    ap = argparse.ArgumentParser(description="Robustness benchmark")
    add_common_args(ap)
    ap.add_argument("--split", default=None)
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None, help="Use only the first N images")
    ap.add_argument("--trials", type=int, default=10, help="Trials per separation (touching pairs)")
    ap.add_argument("--skip", nargs="*", default=[], choices=["degradation", "touching", "crowding"])
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_seed(int(cfg["project"]["seed"]))
    kind = data_kind(args.dataset)
    run = f"{args.dataset}_{args.split or 'all'}_benchmark"
    out = results_paths(cfg, run)
    log = get_logger(out["logs"] / f"{run}.log")
    save_config(cfg, out["logs"] / f"{run}_config.yaml")
    root = dataset_root(cfg, args.dataset, args.root)
    pairs = pipeline.collect_pairs(root, cfg, args.split)
    if not pairs:
        log.error(f"No image-mask pairs found under {root}")
        return 1

    if "degradation" not in args.skip:
        log.info("Experiment 1: degradations")
        rob = pipeline.run_robustness(pairs, cfg, args.methods, args.limit)
        rob.insert(0, "data_kind", kind)
        save_table(rob, out["tables"] / "robustness.csv")
        save_table(summarize(rob, ["method", "degradation", "level"]), out["tables"] / "robustness_summary.csv")
    if "touching" not in args.skip:
        log.info("Experiment 2: touching pairs (synthetic, controlled separation)")
        tp = pipeline.run_touching_pairs(cfg, args.methods, trials=args.trials)
        tp.insert(0, "data_kind", "SYNTHETIC")
        save_table(tp, out["tables"] / "touching_pairs.csv")
        log.info("\n" + tp.groupby(["method", "separation"])["correctly_split"].mean().unstack().round(2).to_string())
    if "crowding" not in args.skip:
        log.info("Experiment 3: crowding-stratified recall")
        cr = pipeline.run_crowding(pairs, cfg, args.methods, args.limit)
        cr.insert(0, "data_kind", kind)
        cr["gap_bin"] = cr["gap_bin"].astype(str)
        save_table(cr, out["tables"] / "crowding.csv")
    log.info(f"Tables written to {out['tables']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
