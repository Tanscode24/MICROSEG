"""Download and arrange the BBBC039 dataset.

Usage (PowerShell, from the MICROSEG folder):
    python scripts/download_bbbc039.py

Source: https://bbbc.broadinstitute.org/BBBC039 (licence: CC0 1.0).
Download links verified on that page (Nov 2026):
    images.zip  (~77.9 MB) https://data.broadinstitute.org/bbbc/BBBC039/images.zip
    masks.zip   (~2.8 MB)  https://data.broadinstitute.org/bbbc/BBBC039/masks.zip
The page lists metadata.zip (18 KB, split files) but did not show a direct URL
in our check. This script TRIES the same base URL; if that fails, download
metadata.zip manually from the dataset page and re-run with --skip-download.

Result:
    data/raw/BBBC039/images/*.tif
    data/raw/BBBC039/masks/*.png
    data/raw/BBBC039/metadata/{training,validation,test}.txt
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from _common import ROOT

BASE = "https://data.broadinstitute.org/bbbc/BBBC039/"
FILES = {"images": "images.zip", "masks": "masks.zip", "metadata": "metadata.zip"}


def download(url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  already downloaded: {dest.name}")
        return True
    print(f"  downloading {url}")
    try:
        with urllib.request.urlopen(url, timeout=120) as r, dest.open("wb") as f:
            shutil.copyfileobj(r, f)
        return True
    except Exception as exc:
        print(f"  FAILED: {exc}")
        if dest.exists():
            dest.unlink()
        return False


def extract_flat(zpath: Path, target: Path) -> int:
    """Extract regular files by base name only (ignores folders and unsafe paths)."""
    target.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            name = Path(info.filename).name
            if info.is_dir() or not name or name.startswith(".") or "__MACOSX" in info.filename:
                continue
            with z.open(info) as src, (target / name).open("wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dest", default=str(ROOT / "data" / "raw" / "BBBC039"))
    ap.add_argument("--skip-download", action="store_true", help="Only extract zips already in --dest/_downloads")
    args = ap.parse_args()
    dest = Path(args.dest)
    dl = dest / "_downloads"
    dl.mkdir(parents=True, exist_ok=True)
    ok = True
    for sub, fname in FILES.items():
        z = dl / fname
        if not args.skip_download and not download(BASE + fname, z):
            if sub == "metadata":
                print("  metadata.zip not available at the assumed URL - get it from "
                      "https://bbbc.broadinstitute.org/BBBC039 and place it in", dl)
            else:
                ok = False
            continue
        if z.exists():
            n = extract_flat(z, dest / sub)
            print(f"  extracted {n} files -> {dest / sub}")
    print("Done." if ok else "Some downloads failed; see messages above.")
    print("Next: python scripts/inspect_dataset.py --dataset bbbc039")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
