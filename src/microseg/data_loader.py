"""Data handling: image I/O, mask decoding and image-mask pairing.

BBBC039 facts (verified against https://bbbc.broadinstitute.org/BBBC039):

* 200 fields of view, 520 x 696 pixels, 16-bit TIFF, Hoechst (DNA) channel,
  U2OS cells, ~23,000 manually annotated nuclei.
* Ground truth is stored as PNG files "encoding masks of independent nuclei";
  "if two nuclei touch, they are labeled with a different color", and the
  annotations "need to be decoded into labelled matrices".
* The official decoding example (gist by J. C. Caicedo) keeps channel 0 and
  applies connected-component labelling to it.

``decode_mask`` implements that decoding. The default ``rgb_code`` mode packs
all colour channels into a single integer before labelling, which reproduces
the gist whenever channel 0 already distinguishes touching nuclei and is
strictly safer if two touching nuclei differ only in another channel.
``scripts/inspect_dataset.py`` reports whether the two modes ever disagree
on the real masks, so the interpretation is checked empirically rather than
assumed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import tifffile
from skimage import measure, segmentation

IMAGE_EXTENSIONS = (".tif", ".tiff")
MASK_EXTENSIONS = (".png", ".tif", ".tiff")


@dataclass
class ImagePair:
    """One image and (optionally) its ground-truth mask."""

    image_id: str
    image_path: Path
    mask_path: Path | None = None
    split: str | None = None


@dataclass
class PairingResult:
    pairs: list[ImagePair] = field(default_factory=list)
    images_without_mask: list[str] = field(default_factory=list)
    masks_without_image: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- I/O
def load_image(path: str | Path, channel: int | None = 0) -> np.ndarray:
    """Load a TIFF (or PNG) image, preserving its dtype (8- or 16-bit).

    Multi-channel images are reduced to a single 2-D plane by selecting
    ``channel``. The channel axis is assumed to be the smallest axis of size
    <= 4 that is either first or last.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        img = tifffile.imread(str(path))
    else:
        import imageio.v3 as iio

        img = iio.imread(str(path))
    img = np.asarray(img)
    img = np.squeeze(img)
    if img.ndim == 2:
        return img
    if img.ndim == 3:
        if channel is None:
            raise ValueError(f"Multi-channel image {path.name} needs a channel index")
        axis = channel_axis(img)
        if channel >= img.shape[axis]:
            raise IndexError(f"Channel {channel} not present in {path.name} (shape {img.shape})")
        return np.take(img, channel, axis=axis)
    raise ValueError(f"Unsupported image dimensionality {img.shape} for {path.name}")


def channel_axis(img: np.ndarray) -> int:
    """Guess the channel axis of a 3-D array (first or last axis with size <= 4)."""
    if img.ndim != 3:
        raise ValueError("channel_axis expects a 3-D array")
    if img.shape[-1] <= 4:
        return img.ndim - 1
    if img.shape[0] <= 4:
        return 0
    raise ValueError(f"Cannot identify a channel axis in shape {img.shape}")


def inspect_image(path: str | Path) -> dict:
    """Return dimension, channel and dtype information without modifying the image."""
    path = Path(path)
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        raw = np.asarray(tifffile.imread(str(path)))
    else:
        import imageio.v3 as iio

        raw = np.asarray(iio.imread(str(path)))
    info = {
        "file": path.name,
        "shape": tuple(int(s) for s in raw.shape),
        "ndim": int(raw.ndim),
        "dtype": str(raw.dtype),
        "bit_depth": int(raw.dtype.itemsize * 8),
        "n_channels": 1,
        "min": float(raw.min()) if raw.size else float("nan"),
        "max": float(raw.max()) if raw.size else float("nan"),
        "mean": float(raw.mean()) if raw.size else float("nan"),
        "n_unique": int(np.unique(raw).size),
    }
    sq = np.squeeze(raw)
    if sq.ndim == 3:
        try:
            info["n_channels"] = int(sq.shape[channel_axis(sq)])
        except ValueError:
            info["n_channels"] = -1
    if np.issubdtype(raw.dtype, np.integer):
        info["dtype_max"] = int(np.iinfo(raw.dtype).max)
        # Effective bit depth actually used by the data (e.g. 12-bit data in a 16-bit container)
        info["effective_bits"] = int(np.ceil(np.log2(max(info["max"], 1) + 1)))
    return info


def decode_mask(mask: np.ndarray, method: str = "rgb_code", connectivity: int | None = None) -> np.ndarray:
    """Decode a colour-coded ground-truth mask into an instance label image.

    Parameters
    ----------
    mask : array
        2-D label/binary image or 3-D colour image (H, W, C).
    method : {"rgb_code", "channel0"}
        ``channel0`` reproduces the official BBBC039 example (channel 0 then
        connected-component labelling). ``rgb_code`` packs R, G, B into one
        integer first, so that touching nuclei that differ in *any* channel
        stay separate.
    connectivity : int or None
        Passed to :func:`skimage.measure.label`. ``None`` = full connectivity
        (8-connectivity in 2-D), which is scikit-image's default and the
        behaviour of the official example.

    Returns
    -------
    labels : (H, W) int32 array, 0 = background, 1..N = nuclei (sequential).
    """
    mask = np.asarray(mask)
    if mask.ndim == 3:
        if mask.shape[-1] == 4:  # drop alpha
            mask = mask[..., :3]
        if method == "channel0":
            code = mask[..., 0].astype(np.int64)
        elif method == "rgb_code":
            m = mask.astype(np.int64)
            code = np.zeros(mask.shape[:2], dtype=np.int64)
            for c in range(m.shape[-1]):
                code = code * 65536 + m[..., c]
        else:
            raise ValueError(f"Unknown mask decoding method: {method}")
    elif mask.ndim == 2:
        code = mask.astype(np.int64)
    else:
        raise ValueError(f"Unsupported mask shape {mask.shape}")
    labels = measure.label(code, background=0, connectivity=connectivity)
    labels, _, _ = segmentation.relabel_sequential(labels)
    return labels.astype(np.int32)


def load_mask(path: str | Path, method: str = "rgb_code") -> np.ndarray:
    """Load and decode a ground-truth mask file into instance labels."""
    path = Path(path)
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        raw = np.asarray(tifffile.imread(str(path)))
    else:
        import imageio.v3 as iio

        raw = np.asarray(iio.imread(str(path)))
    return decode_mask(np.squeeze(raw), method=method)


def load_label_image(path: str | Path) -> np.ndarray:
    """Load an instance label image saved by this project (no re-labelling)."""
    return np.asarray(tifffile.imread(str(path))).astype(np.int32)


def save_label_image(labels: np.ndarray, path: str | Path) -> Path:
    """Save an instance label image as an integer TIFF (uint16 if possible)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    labels = np.asarray(labels)
    dtype = np.uint16 if labels.max(initial=0) < 65536 else np.uint32
    tifffile.imwrite(str(path), labels.astype(dtype), compression="zlib")
    return path


# ---------------------------------------------------------------------- pairing
def _list_files(directory: Path, extensions: Iterable[str]) -> list[Path]:
    if not directory.exists():
        return []
    exts = tuple(e.lower() for e in extensions)
    return sorted(p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in exts)


def find_pairs(image_dir: str | Path, mask_dir: str | Path | None = None,
               splits: dict[str, set[str]] | None = None) -> PairingResult:
    """Match images to masks by file stem (name without extension)."""
    image_dir = Path(image_dir)
    images = {p.stem: p for p in _list_files(image_dir, IMAGE_EXTENSIONS)}
    masks: dict[str, Path] = {}
    if mask_dir is not None:
        masks = {p.stem: p for p in _list_files(Path(mask_dir), MASK_EXTENSIONS)}
    result = PairingResult()
    for stem, img_path in images.items():
        split = None
        if splits:
            split = next((name for name, stems in splits.items() if stem in stems), None)
        if mask_dir is not None and stem not in masks:
            result.images_without_mask.append(stem)
            continue
        result.pairs.append(ImagePair(stem, img_path, masks.get(stem), split))
    result.masks_without_image = sorted(set(masks) - set(images))
    return result


def load_splits(metadata_dir: str | Path) -> dict[str, set[str]]:
    """Read BBBC039 split files (``training.txt``, ``validation.txt``, ``test.txt``).

    Each line holds one file name; the stem is used for matching so that the
    files work whether they list ``.png`` mask names or ``.tif`` image names.
    Missing files are skipped silently (returns an empty dict if none exist).
    """
    metadata_dir = Path(metadata_dir)
    splits: dict[str, set[str]] = {}
    for name in ("training", "validation", "test"):
        f = metadata_dir / f"{name}.txt"
        if f.exists():
            stems = {Path(line.strip()).stem for line in f.read_text(encoding="utf-8").splitlines()
                     if line.strip()}
            splits[name] = stems
    return splits


# ------------------------------------------------------------------- statistics
def object_statistics(labels: np.ndarray) -> pd.DataFrame:
    """Per-object morphology for an instance label image."""
    cols = ["label", "area", "eccentricity", "solidity", "equivalent_diameter",
            "centroid_row", "centroid_col"]
    if labels.max(initial=0) == 0:
        return pd.DataFrame(columns=cols)
    props = measure.regionprops_table(
        labels, properties=("label", "area", "eccentricity", "solidity",
                            "equivalent_diameter_area", "centroid"))
    df = pd.DataFrame(props).rename(columns={"equivalent_diameter_area": "equivalent_diameter",
                                             "centroid-0": "centroid_row",
                                             "centroid-1": "centroid_col"})
    return df[cols]


def dataset_statistics(pairs: list[ImagePair], channel: int = 0,
                       mask_method: str = "rgb_code") -> pd.DataFrame:
    """Per-image intensity and (if masks exist) nuclei-count/area statistics."""
    rows = []
    for pair in pairs:
        img = load_image(pair.image_path, channel=channel)
        row = {
            "image_id": pair.image_id,
            "split": pair.split,
            "height": img.shape[0],
            "width": img.shape[1],
            "dtype": str(img.dtype),
            "intensity_min": float(img.min()),
            "intensity_max": float(img.max()),
            "intensity_mean": float(img.mean()),
            "intensity_p1": float(np.percentile(img, 1)),
            "intensity_p99": float(np.percentile(img, 99)),
        }
        if pair.mask_path is not None:
            lab = load_mask(pair.mask_path, method=mask_method)
            areas = np.bincount(lab.ravel())[1:]
            areas = areas[areas > 0]
            row.update({
                "n_nuclei": int(areas.size),
                "foreground_fraction": float((lab > 0).mean()),
                "area_mean": float(areas.mean()) if areas.size else float("nan"),
                "area_median": float(np.median(areas)) if areas.size else float("nan"),
                "area_min": int(areas.min()) if areas.size else 0,
                "area_max": int(areas.max()) if areas.size else 0,
            })
        rows.append(row)
    return pd.DataFrame(rows)
