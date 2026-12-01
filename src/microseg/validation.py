"""Dataset integrity checks.

``validate_dataset`` checks that a dataset folder is complete and internally
consistent *before* any experiment is run. It never modifies data.

Checks performed
----------------
1. Required directories exist.
2. Every image has a mask and every mask has an image (matched by file stem).
3. Every file can be read.
4. Image and mask spatial shapes agree.
5. Image shape / dtype / count match the expected BBBC039 values (warnings).
6. Images are not constant (all pixels identical).
7. Masks contain at least one object.
8. The two mask decodings (``rgb_code`` vs official ``channel0``) agree.
9. No duplicate images (identical SHA-256 of pixel data).
10. Split files (if present) do not overlap and cover the paired images.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data_loader import IMAGE_EXTENSIONS, find_pairs, load_image, load_splits

try:  # PNG reader
    import imageio.v3 as iio
except Exception:  # pragma: no cover
    iio = None


@dataclass
class ValidationReport:
    root: str
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    per_image: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def ok(self) -> bool:
        return not self.errors

    def to_text(self) -> str:
        lines = [f"Dataset validation: {self.root}", "=" * 60]
        for k, v in self.summary.items():
            lines.append(f"{k:32s}: {v}")
        lines.append("-" * 60)
        lines.append(f"Errors   ({len(self.errors)}):")
        lines += [f"  - {e}" for e in self.errors[:50]] or ["  none"]
        lines.append(f"Warnings ({len(self.warnings)}):")
        lines += [f"  - {w}" for w in self.warnings[:50]] or ["  none"]
        lines.append("-" * 60)
        lines.append("RESULT: " + ("PASS" if self.ok else "FAIL"))
        return "\n".join(lines)


def _read_raw(path: Path) -> np.ndarray:
    if path.suffix.lower() in IMAGE_EXTENSIONS:
        import tifffile

        return np.asarray(tifffile.imread(str(path)))
    return np.asarray(iio.imread(str(path)))


def validate_dataset(root: str | Path, images_subdir: str = "images", masks_subdir: str = "masks",
                     metadata_subdir: str = "metadata", expected_count: int | None = None,
                     expected_shape: tuple[int, int] | None = None,
                     expected_dtype: str | None = None, channel: int = 0) -> ValidationReport:
    from .data_loader import decode_mask

    root = Path(root)
    report = ValidationReport(root=str(root))
    img_dir, mask_dir, meta_dir = root / images_subdir, root / masks_subdir, root / metadata_subdir

    for d, required in ((img_dir, True), (mask_dir, True), (meta_dir, False)):
        if not d.exists():
            (report.errors if required else report.warnings).append(f"Directory missing: {d}")
    if report.errors:
        report.summary = {"status": "directories missing"}
        return report

    splits = load_splits(meta_dir) if meta_dir.exists() else {}
    pairing = find_pairs(img_dir, mask_dir, splits=splits)
    for s in pairing.images_without_mask:
        report.errors.append(f"Image without mask: {s}")
    for s in pairing.masks_without_image:
        report.errors.append(f"Mask without image: {s}")

    rows, hashes = [], {}
    for pair in pairing.pairs:
        row = {"image_id": pair.image_id, "split": pair.split, "readable": True}
        try:
            raw_img = np.squeeze(_read_raw(pair.image_path))
            img = load_image(pair.image_path, channel=channel)
            raw_mask = np.squeeze(_read_raw(pair.mask_path))
        except Exception as exc:  # unreadable / corrupt
            row["readable"] = False
            report.errors.append(f"Unreadable file for {pair.image_id}: {exc}")
            rows.append(row)
            continue
        row.update({
            "image_shape": tuple(raw_img.shape), "image_dtype": str(raw_img.dtype),
            "mask_shape": tuple(raw_mask.shape), "mask_dtype": str(raw_mask.dtype),
            "image_min": float(img.min()), "image_max": float(img.max()),
        })
        if img.shape != raw_mask.shape[:2]:
            report.errors.append(f"Shape mismatch {pair.image_id}: image {img.shape} vs mask {raw_mask.shape[:2]}")
        if expected_shape is not None and tuple(img.shape) != tuple(expected_shape):
            report.warnings.append(f"Unexpected shape {pair.image_id}: {img.shape} (expected {tuple(expected_shape)})")
        if expected_dtype is not None and str(raw_img.dtype) != expected_dtype:
            report.warnings.append(f"Unexpected dtype {pair.image_id}: {raw_img.dtype} (expected {expected_dtype})")
        if img.min() == img.max():
            report.errors.append(f"Constant image: {pair.image_id}")
        lab_rgb = decode_mask(raw_mask, "rgb_code")
        lab_c0 = decode_mask(raw_mask, "channel0") if raw_mask.ndim == 3 else lab_rgb
        n_rgb, n_c0 = int(lab_rgb.max()), int(lab_c0.max())
        row.update({"n_objects_rgb_code": n_rgb, "n_objects_channel0": n_c0})
        if n_rgb == 0:
            report.warnings.append(f"Mask with no objects: {pair.image_id}")
        if n_rgb != n_c0:
            report.warnings.append(f"Decoding disagreement {pair.image_id}: rgb_code={n_rgb}, channel0={n_c0}")
        digest = hashlib.sha256(np.ascontiguousarray(raw_img).tobytes()).hexdigest()
        if digest in hashes:
            report.warnings.append(f"Duplicate image content: {pair.image_id} == {hashes[digest]}")
        hashes[digest] = pair.image_id
        rows.append(row)

    if splits:
        names = list(splits)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                overlap = splits[names[i]] & splits[names[j]]
                if overlap:
                    report.errors.append(f"Split overlap {names[i]}/{names[j]}: {len(overlap)} items")
        unassigned = [p.image_id for p in pairing.pairs if p.split is None]
        if unassigned:
            report.warnings.append(f"{len(unassigned)} paired images not listed in any split file")

    n_pairs = len(pairing.pairs)
    if expected_count is not None and n_pairs != expected_count:
        report.warnings.append(f"Found {n_pairs} image-mask pairs (expected {expected_count})")

    df = pd.DataFrame(rows)
    report.per_image = df
    report.summary = {
        "n_images": n_pairs + len(pairing.images_without_mask),
        "n_masks": n_pairs + len(pairing.masks_without_image),
        "n_pairs": n_pairs,
        "splits": {k: len(v) for k, v in splits.items()} if splits else "no split files",
        "image_dtypes": sorted(df["image_dtype"].unique().tolist()) if "image_dtype" in df else [],
        "image_shapes": sorted({str(s) for s in df["image_shape"]}) if "image_shape" in df else [],
        "total_objects_rgb_code": int(df["n_objects_rgb_code"].sum()) if "n_objects_rgb_code" in df else 0,
        "total_objects_channel0": int(df["n_objects_channel0"].sum()) if "n_objects_channel0" in df else 0,
    }
    return report
