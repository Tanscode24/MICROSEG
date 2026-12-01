"""Statistical comparison of methods: bootstrap confidence intervals and paired tests.

    python scripts/stats_compare.py --dataset bbbc039 --split test

Reads  results/tables/<dataset>_<split>/per_image_metrics.csv
Writes results/tables/<dataset>_<split>/stats_method_ci.csv
       results/tables/<dataset>_<split>/stats_paired_differences.csv
       results/tables/<dataset>_<split>/stats_summary.md

Method
------
* Per-method mean of each metric with a 95 % percentile bootstrap confidence
  interval (images resampled with replacement, 10,000 resamples, fixed seed).
* For every pair of methods: mean paired difference (A - B) on the SAME images,
  its 95 % bootstrap CI, and a two-sided Wilcoxon signed-rank test.
* Images where a metric is undefined (NaN, e.g. recall when the ground truth
  is empty) are dropped for that metric only, and the number used is reported.
* With several metrics and method pairs, p-values are also given with a
  Holm-Bonferroni correction across all tests in the table.
"""

from __future__ import annotations

import argparse
import itertools
import sys

import numpy as np
import pandas as pd
from scipy import stats

from _common import add_common_args, data_kind, load_config, results_paths

from microseg.reporting import markdown_table, save_table

METRICS = ["object_f1", "mean_ap", "pixel_dice", "count_rel_error", "object_precision", "object_recall"]
N_BOOT = 10000


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int = N_BOOT) -> tuple[float, float]:
    """95 % percentile bootstrap CI of the mean."""
    values = np.asarray(values, dtype=float)
    if values.size < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, values.size, size=(n_boot, values.size))
    means = values[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(lo), float(hi)


def holm(pvalues: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (NaN entries are left as NaN)."""
    p = np.asarray(pvalues, dtype=float)
    ok = ~np.isnan(p)
    adj = np.full_like(p, np.nan)
    if ok.sum() == 0:
        return adj.tolist()
    order = np.argsort(p[ok])
    m = ok.sum()
    sorted_p = p[ok][order]
    running = 0.0
    out = np.empty(m)
    for rank, pv in enumerate(sorted_p):
        running = max(running, min(1.0, (m - rank) * pv))
        out[rank] = running
    tmp = np.empty(m)
    tmp[order] = out
    adj[ok] = tmp
    return adj.tolist()


def main() -> int:
    ap = argparse.ArgumentParser(description="Bootstrap CIs and paired tests between methods")
    add_common_args(ap)
    ap.add_argument("--split", default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    cfg = load_config(args.config)
    kind = data_kind(args.dataset)
    run = f"{args.dataset}_{args.split or 'all'}"
    tdir = results_paths(cfg, run)["tables"]
    f = tdir / "per_image_metrics.csv"
    if not f.exists():
        print(f"Missing {f}. Run scripts/run_pipeline.py first.")
        return 1
    df = pd.read_csv(f)
    rng = np.random.default_rng(args.seed)
    methods = list(dict.fromkeys(df["method"]))
    metrics = [m for m in METRICS if m in df.columns]

    # ---- per-method means with CIs
    rows = []
    for method in methods:
        sub = df[df["method"] == method]
        for metric in metrics:
            v = pd.to_numeric(sub[metric], errors="coerce").dropna().to_numpy()
            lo, hi = bootstrap_ci(v, rng)
            rows.append({"method": method, "metric": metric, "n_images": int(v.size),
                         "mean": float(v.mean()) if v.size else np.nan, "ci95_low": lo, "ci95_high": hi})
    ci = pd.DataFrame(rows)
    save_table(ci, tdir / "stats_method_ci.csv")

    # ---- paired differences
    wide = {m: df.pivot_table(index="image_id", columns="method", values=m, aggfunc="first")
            for m in metrics}
    prow = []
    for a, b in itertools.combinations(methods, 2):
        for metric in metrics:
            w = wide[metric]
            if a not in w or b not in w:
                continue
            pair = w[[a, b]].apply(pd.to_numeric, errors="coerce").dropna()
            d = (pair[a] - pair[b]).to_numpy()
            lo, hi = bootstrap_ci(d, rng)
            if d.size >= 2 and np.any(d != 0):
                p = float(stats.wilcoxon(pair[a], pair[b], zero_method="wilcox",
                                         alternative="two-sided").pvalue)
            else:
                p = float("nan")
            prow.append({"method_a": a, "method_b": b, "metric": metric, "n_images": int(d.size),
                         "mean_diff_a_minus_b": float(d.mean()) if d.size else np.nan,
                         "ci95_low": lo, "ci95_high": hi,
                         "a_better_images": int((d > 0).sum()) if metric != "count_rel_error" else int((d < 0).sum()),
                         "wilcoxon_p": p})
    paired = pd.DataFrame(prow)
    if not paired.empty:
        paired["wilcoxon_p_holm"] = holm(paired["wilcoxon_p"].tolist())
    save_table(paired, tdir / "stats_paired_differences.csv")

    # ---- markdown
    lines = [f"# Statistical comparison - {kind} ({args.split or 'all images'})", ""]
    if kind == "SYNTHETIC":
        lines += ["> **SYNTHETIC DATA - software check only, not findings.**", ""]
    lines += [f"Bootstrap: {N_BOOT} resamples of images, seed {args.seed}. Paired test: two-sided Wilcoxon "
              "signed-rank; Holm-corrected p-values across all rows. For count_rel_error lower is better; "
              "'a_better_images' counts images where method A is better.", "",
              "## Means with 95 % bootstrap CI", ""]
    show = ci.copy()
    show["mean [95% CI]"] = show.apply(lambda r: f"{r['mean']:.3f} [{r['ci95_low']:.3f}, {r['ci95_high']:.3f}]", axis=1)
    piv = show.pivot(index="method", columns="metric", values="mean [95% CI]").reset_index()
    piv = piv[["method"] + [m for m in metrics if m in piv.columns]]
    lines += [markdown_table(piv, list(piv.columns)), "", "## Paired differences (A - B)", ""]
    if not paired.empty:
        p2 = paired.copy()
        p2["diff [95% CI]"] = p2.apply(
            lambda r: f"{r['mean_diff_a_minus_b']:+.3f} [{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}]", axis=1)
        p2["p (Holm)"] = p2["wilcoxon_p_holm"].map(lambda v: "n/a" if pd.isna(v) else (f"{v:.2g}" if v >= 1e-4 else "<1e-4"))
        p2["A better"] = p2["a_better_images"].astype(str) + "/" + p2["n_images"].astype(str)
        lines += [markdown_table(p2, ["method_a", "method_b", "metric", "diff [95% CI]", "A better", "p (Holm)"]), ""]
    (tdir / "stats_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {tdir / 'stats_summary.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
