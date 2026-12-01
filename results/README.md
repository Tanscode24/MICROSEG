# Results

```
results/
├── tables/<run>/     per_image_metrics.csv · method_summary.csv · summary.json · summary.md
├── figures/<run>/    PNG figures + captions.md
├── masks/<run>/      predicted instance masks (uint16 TIFF; not shipped)
└── logs/             run logs, config snapshots, pytest_report.txt
```

Run names are `<dataset>_<split>`, with `_benchmark` and `_tuning` variants.

## What is included in this release

| Folder | Content | Status |
|---|---|---|
| `tables/synthetic_all*`, `figures/synthetic_all`, `tables/synthetic_inspection`, `tables/synthetic_training_tuning` | Outputs on the **SYNTHETIC** sample | **Software check only. Not findings** |
| `logs/pytest_report.txt` | Full verbose test log from the build environment | Verified |
| `*/bbbc039_*` | — | **Does not exist yet.** It is created when you run the pipeline on the real dataset |

Every CSV has a `data_kind` column. Treat any row marked `SYNTHETIC` as a software check.
