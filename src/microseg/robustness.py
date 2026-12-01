"""Controlled image degradations and crowding analysis.

Degradation model
-----------------
Each raw image is first rescaled losslessly (affine) to ``u`` in [0, 1] using
its own min and max. Degradations are applied to ``u``; the result is clipped
to [0, 1] (simulating sensor saturation / under-range) and re-quantised to
``levels`` grey levels (default 4096 = 12-bit) to mimic digitisation.

* ``gaussian_noise``  : u + N(0, sigma^2)                      (read noise)
* ``contrast``        : mean + c (u - mean) + N(0, sigma_fix^2)
                        Signal shrinks while noise stays fixed, i.e. lower
                        SNR, as with shorter exposure / weaker staining.
* ``brightness``      : u + b, then clipped                    (offset error:
                        positive b saturates bright nuclei, negative b
                        crushes dim nuclei to zero)
* ``blur``            : Gaussian PSF of sigma pixels           (defocus)

Why contrast also gets fixed noise: MICROSEG normalises every image by its own
percentiles, so a *pure* global affine change of intensity is almost exactly
undone by preprocessing. Testing it alone would only show that invariance.
The fixed-noise contrast model tests the physically relevant case.

Crowding
--------
``nearest_neighbour_gap`` gives, for each GT nucleus, the boundary-to-boundary
pixel gap to the closest other nucleus (0 = touching). Recall can then be
stratified by crowding on the *real* data, complementing the synthetic
touching-pair experiment in :mod:`microseg.synthetic`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage import filters, measure

DEGRADATIONS = ("gaussian_noise", "contrast", "brightness", "blur")


def to_unit(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image, dtype=np.float64)
    lo, hi = img.min(), img.max()
    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    return ((img - lo) / (hi - lo)).astype(np.float32)


def quantize(u: np.ndarray, levels: int = 4096) -> np.ndarray:
    u = np.clip(u, 0.0, 1.0)
    if levels and levels > 1:
        u = np.round(u * (levels - 1)) / (levels - 1)
    return u.astype(np.float32)


def degrade(image: np.ndarray, kind: str, level: float, rng: np.random.Generator | None = None,
            levels: int = 4096, contrast_noise_sigma: float = 0.01) -> np.ndarray:
    """Apply one degradation at one severity level; returns float32 in [0, 1]."""
    rng = rng if rng is not None else np.random.default_rng(0)
    u = to_unit(image).astype(np.float64)
    if kind == "gaussian_noise":
        if level > 0:
            u = u + rng.normal(0.0, level, u.shape)
    elif kind == "contrast":
        m = u.mean()
        u = m + float(level) * (u - m)
        if contrast_noise_sigma > 0:
            u = u + rng.normal(0.0, contrast_noise_sigma, u.shape)
    elif kind == "brightness":
        u = u + float(level)
    elif kind == "blur":
        if level > 0:
            u = filters.gaussian(u, sigma=float(level), preserve_range=True)
    else:
        raise ValueError(f"Unknown degradation '{kind}'. Options: {DEGRADATIONS}")
    return quantize(u, levels)


def degradation_levels(cfg: dict) -> dict[str, list[float]]:
    r = cfg["robustness"]
    return {"gaussian_noise": list(r["gaussian_noise_sigma"]),
            "contrast": list(r["contrast_factor"]),
            "brightness": list(r["brightness_shift"]),
            "blur": list(r["blur_sigma"])}


def nearest_neighbour_gap(labels: np.ndarray, max_gap: int = 30) -> pd.DataFrame:
    """Boundary-to-boundary gap (pixels) from each object to its nearest neighbour.

    0 means the objects touch. Gaps larger than ``max_gap`` are reported as
    ``max_gap`` (treated as isolated). Computed in a local window per object.
    """
    labels = np.asarray(labels)
    rows = []
    for region in measure.regionprops(labels):
        r0, c0, r1, c1 = region.bbox
        R0, C0 = max(r0 - max_gap - 1, 0), max(c0 - max_gap - 1, 0)
        R1, C1 = min(r1 + max_gap + 1, labels.shape[0]), min(c1 + max_gap + 1, labels.shape[1])
        win = labels[R0:R1, C0:C1]
        others = (win > 0) & (win != region.label)
        if not others.any():
            gap = float(max_gap)
        else:
            dist = ndi.distance_transform_edt(~others)
            gap = float(dist[win == region.label].min()) - 1.0
            gap = min(max(gap, 0.0), float(max_gap))
        rows.append({"gt_label": region.label, "nn_gap_px": gap, "area": int(region.area)})
    return pd.DataFrame(rows, columns=["gt_label", "nn_gap_px", "area"])


def crowding_recall(gt: np.ndarray, pred: np.ndarray, bins: list[float],
                    iou_threshold: float = 0.5) -> pd.DataFrame:
    """Per-object match outcome joined with crowding gap and binned."""
    from .evaluation import per_object_recall_table

    gaps = nearest_neighbour_gap(gt)
    rec = per_object_recall_table(gt, pred, iou_threshold)
    df = rec.merge(gaps, on="gt_label", how="left")
    df["gap_bin"] = pd.cut(df["nn_gap_px"], bins=bins, right=False, include_lowest=True)
    return df
