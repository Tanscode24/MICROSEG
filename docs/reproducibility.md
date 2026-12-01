# Reproducibility

## Principles
1. **Configuration as data.** Every parameter lives in `config.yaml`. Each run saves the configuration it actually used to `results/logs/<run>_config.yaml`, and saves `summary.json` with the package versions.
2. **Fixed seeds.** `project.seed` (42) controls the degradation noise and the synthetic data.
3. **Held-out test split.** Parameters are tuned on `validation` (or `training`) only. `tune_parameters.py` refuses to run on `test`.
4. **Deterministic classical pipeline.** Otsu, morphology and watershed contain no randomness, so the same input and configuration give identical masks.
5. **Separated data kinds.** Every results table has a `data_kind` column (`BBBC039` or `SYNTHETIC`). Synthetic reports are never written to `reports/`.
6. **Tested metrics.** The metrics are checked against hand-computed values.

## Verification actually performed (build environment, 30 Nov 2026)

Environment: Linux x86-64, Python 3.13.18, numpy 2.5.3, scipy 1.18.1, scikit-image 0.26.0, pandas 3.0.5, matplotlib 3.11.2, tifffile 2026.9.20. No GPU. Cellpose was not installed.

| Check | Result |
|---|---|
| `pytest` (65 tests in 5 files plus `conftest.py`) | **65 passed** in about 8 s. Full log: `results/logs/pytest_report.txt` |
| `scripts/make_synthetic_data.py` | OK. Wrote 6 images |
| `scripts/inspect_dataset.py --dataset synthetic` | OK. PASS, with expected `channel0` decoding warnings (see dataset docs) |
| `scripts/run_pipeline.py --dataset synthetic` | OK |
| `scripts/run_benchmark.py --dataset synthetic` | OK. Degradation, touching-pair and crowding experiments |
| `scripts/generate_figures.py --dataset synthetic` | OK. 6 summary figures plus `captions.md` |
| `scripts/generate_report.py --dataset synthetic` | OK. Written to `results/tables/synthetic_all/` |
| `scripts/tune_parameters.py --split training` (synthetic) | OK |
| `scripts/tune_parameters.py --split test` | Refused, as designed |
| `scripts/run_pipeline.py --dataset bbbc039` without data | Clear error message, exit code 1, as designed |
| Notebooks 01–06 executed with `nbclient` (synthetic fallback) | All 6 executed without error. They are saved **without outputs** |
| `scripts/download_bbbc039.py` | **Not executed successfully.** The BBBC server was unreachable from the build environment |
| Cellpose inference | **Not executed.** PyTorch and the weights were unavailable |
| Windows 11 execution (author's machine, Python 3.14) | 65 passed, after a fix for `os.path.relpath` across drives. `pip.exe` was blocked by Application Control, so use `python -m pip` |
| BBBC039 experiments (author's machine) | validation PASS, tuning, test-split comparison, statistics and robustness all completed |

## Reproducing everything on your machine

```powershell
python -m pytest -q
python scripts/download_bbbc039.py
python scripts/inspect_dataset.py --dataset bbbc039
python scripts/tune_parameters.py --dataset bbbc039 --split validation --write-config
python scripts/run_pipeline.py  --config config_tuned.yaml --dataset bbbc039 --split test
python scripts/run_benchmark.py --config config_tuned.yaml --dataset bbbc039 --split test
python scripts/generate_figures.py --dataset bbbc039 --split test
python scripts/generate_report.py  --dataset bbbc039 --split test
```

Approximate run time on a 4-core laptop CPU for the classical methods: a few seconds for the main comparison, and minutes for the full robustness benchmark (200 test-split images would take longer; use `--limit` for a first pass). These are estimates, not measurements on your hardware.

## What to archive with your results
* `results/tables/bbbc039_test*/` (CSV, `summary.json`, `summary.md`)
* `results/logs/*_config.yaml`
* the git commit hash of the code
* `results/logs/pytest_report.txt` from your own machine
