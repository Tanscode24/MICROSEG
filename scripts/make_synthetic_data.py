"""Generate the SYNTHETIC sample dataset used for software testing.

    python scripts/make_synthetic_data.py --n 6

Synthetic images are NOT microscopy data. Results on them only show that the
software works; they are never reported as findings.
"""

from __future__ import annotations

import argparse

from _common import ROOT, load_config, dataset_root

from microseg.synthetic import write_sample_dataset


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "config.yaml"))
    ap.add_argument("--n", type=int, default=6, help="Number of images")
    ap.add_argument("--size", type=int, default=256, help="Image side length (px)")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    root = dataset_root(cfg, "synthetic", args.root)
    names = write_sample_dataset(root, n_images=args.n, shape=(args.size, args.size),
                                 seed=int(cfg["project"]["seed"]))
    print(f"Wrote {len(names)} SYNTHETIC images to {root}")


if __name__ == "__main__":
    main()
