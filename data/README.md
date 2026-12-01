# Data

```
data/
├── raw/BBBC039/        ← put the real dataset here (not included in the ZIP)
│   ├── images/         200 × .tif
│   ├── masks/          200 × .png
│   └── metadata/       training.txt · validation.txt · test.txt
├── processed/          (reserved for derived data; currently unused)
└── sample/synthetic/   6 SYNTHETIC test images (software testing only)
```

## Getting BBBC039

**Option A: script** (PowerShell, inside the activated venv):

```powershell
python scripts/download_bbbc039.py
python scripts/inspect_dataset.py --dataset bbbc039
```

**Option B: manual.** Download from https://bbbc.broadinstitute.org/BBBC039:
* images.zip, https://data.broadinstitute.org/bbbc/BBBC039/images.zip (77.9 MB)
* masks.zip, https://data.broadinstitute.org/bbbc/BBBC039/masks.zip (2.8 MB)
* metadata.zip (18 KB, linked from the page)

Extract them so that the `.tif` files sit directly inside `images/`, the `.png` files inside `masks/`, and the `.txt` split files inside `metadata/`. If the zips contain an extra top-level folder, move the files up one level. If you place the zips in `data/raw/BBBC039/_downloads/`, then `python scripts/download_bbbc039.py --skip-download` does the extraction for you.

## Why the dataset is not in the ZIP

BBBC039 is CC0, so redistribution would be allowed. It was left out because it is about 80 MB, and because the build environment could not download it. Fetching it from the official source also guarantees you have the authentic, unmodified files.

## Synthetic sample

You can regenerate it at any time with `python scripts/make_synthetic_data.py`. See `data/sample/README.md`. **It is not microscopy data.**
