"""End-to-end checks on SYNTHETIC data: pipeline, CSV export, figures, CLI."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from microseg import pipeline, synthetic, visualization as viz
from microseg.config import load_config, save_config
from microseg.reporting import save_table, summarize, write_experiment_summary

ROOT = Path(__file__).resolve().parents[1]


def test_generator_properties():
    img, lab = synthetic.generate_image(shape=(160, 160), n_nuclei=15, n_touching_pairs=2, seed=3)
    assert img.dtype == np.uint16 and img.max() <= 4095
    assert lab.max() >= 10
    assert np.array_equal(np.unique(lab), np.arange(lab.max() + 1))  # sequential
    a, b = synthetic.generate_image(seed=9), synthetic.generate_image(seed=9)
    assert np.array_equal(a[0], b[0])  # reproducible


def test_colour_encoding_touching_differs():
    _, lab = synthetic.touching_pair(-2)
    rgb = synthetic.encode_color_mask(lab)
    assert not np.array_equal(rgb[lab == 1][0], rgb[lab == 2][0])


def test_full_dataset_run_and_exports(synthetic_dataset, cfg, tmp_path):
    pairs = pipeline.collect_pairs(synthetic_dataset, cfg)
    df = pipeline.run_dataset(pairs, cfg, ["otsu", "watershed"], masks_dir=tmp_path / "masks")
    assert len(df) == 6
    assert (tmp_path / "masks" / "watershed" / "SYNTHETIC_000.tif").exists()
    s = summarize(df)
    assert set(s["method"]) == {"otsu", "watershed"}
    csv = save_table(df, tmp_path / "t" / "per_image.csv")
    back = pd.read_csv(csv)
    assert len(back) == 6 and "object_f1" in back
    j, m = write_experiment_summary(tmp_path / "t", "SYNTHETIC", s, cfg)
    assert "SYNTHETIC DATA" in m.read_text(encoding="utf-8")


def test_split_filter(synthetic_dataset, cfg):
    assert len(pipeline.collect_pairs(synthetic_dataset, cfg, "test")) == 2
    import pytest
    with pytest.raises(ValueError):
        pipeline.collect_pairs(synthetic_dataset, cfg, "validation")


def test_experiments_small(synthetic_dataset, cfg):
    pairs = pipeline.collect_pairs(synthetic_dataset, cfg)[:1]
    c = load_config(ROOT / "config.yaml")
    c["robustness"]["gaussian_noise_sigma"] = [0.0, 0.05]
    for k in ("contrast_factor", "brightness_shift", "blur_sigma"):
        c["robustness"][k] = c["robustness"][k][:2]
    rob = pipeline.run_robustness(pairs, c, ["otsu"])
    assert len(rob) == 8 and rob["object_f1"].between(0, 1).all()
    tp = pipeline.run_touching_pairs(c, ["otsu", "watershed"], separations=(-2, 6), trials=2)
    assert len(tp) == 8
    assert tp[(tp.method == "watershed") & (tp.separation == -2)]["correctly_split"].all()
    cr = pipeline.run_crowding(pairs, c, ["watershed"])
    assert {"nn_gap_px", "matched", "gap_bin"} <= set(cr.columns)


def test_figures_written(synth_image, cfg, tmp_path):
    img, gt = synth_image
    out = pipeline.segment(img, "watershed", cfg)
    p = viz.figure_pipeline_panels(img, out["preprocessed"], out["binary"], out["labels"], gt,
                                   tmp_path / "panel.png", "test", dpi=60)
    assert p.exists() and p.stat().st_size > 5000
    df = pd.DataFrame({"method": ["otsu", "watershed"] * 2, "pixel_dice": [0.9, 0.95, 0.8, 0.9],
                       "object_f1": [0.7, 0.9, 0.6, 0.8], "mean_ap": [0.5, 0.6, 0.4, 0.5],
                       "count_rel_error": [0.1, 0.0, 0.2, 0.05], "n_gt": [10, 10, 12, 12],
                       "n_pred": [8, 10, 9, 12]})
    assert viz.figure_method_comparison(df, tmp_path / "cmp.png", "t", dpi=60).exists()
    assert viz.figure_count_comparison(df, tmp_path / "cnt.png", "t", dpi=60).exists()


def test_config_roundtrip(tmp_path, cfg):
    p = save_config(cfg, tmp_path / "c.yaml")
    assert load_config(p) == cfg


def test_cli_end_to_end(tmp_path):
    """Run the real command-line scripts on a temporary synthetic dataset."""
    cfg = load_config(ROOT / "config.yaml")
    cfg["paths"]["results_dir"] = str(tmp_path / "results")
    cfg["paths"]["synthetic_root"] = str(tmp_path / "synth")
    cfg["robustness"]["gaussian_noise_sigma"] = [0.0, 0.05]
    cfg_path = save_config(cfg, tmp_path / "cfg.yaml")
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), MPLBACKEND="Agg")
    py = sys.executable
    cmds = [
        [py, "scripts/make_synthetic_data.py", "--config", str(cfg_path), "--n", "2", "--size", "128"],
        [py, "scripts/inspect_dataset.py", "--config", str(cfg_path), "--dataset", "synthetic"],
        [py, "scripts/run_pipeline.py", "--config", str(cfg_path), "--dataset", "synthetic", "--n-figures", "1"],
        [py, "scripts/run_benchmark.py", "--config", str(cfg_path), "--dataset", "synthetic", "--trials", "1"],
        [py, "scripts/generate_figures.py", "--config", str(cfg_path), "--dataset", "synthetic"],
        [py, "scripts/generate_report.py", "--config", str(cfg_path), "--dataset", "synthetic"],
    ]
    for cmd in cmds:
        r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, f"{cmd[1]} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"
    res = tmp_path / "results"
    assert (res / "tables" / "synthetic_all" / "per_image_metrics.csv").exists()
    assert (res / "tables" / "synthetic_all_benchmark" / "robustness.csv").exists()
    assert (res / "figures" / "synthetic_all" / "robustness_object_f1.png").exists()
    assert (res / "tables" / "synthetic_all" / "SYNTHETIC_software_check.md").exists()
