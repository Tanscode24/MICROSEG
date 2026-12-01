"""Preprocessing and image-quality analysis.

All functions accept integer or float 2-D arrays and return ``float32``
images. ``preprocess`` applies the configured chain in a fixed, documented
order:

    1. (optional) background correction  - subtract a large-scale Gaussian estimate
    2. percentile clipping + rescaling to [0, 1]
    3. denoising                          - Gaussian or median filter
    4. (optional) CLAHE                   - contrast-limited adaptive histogram equalisation
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import exposure, filters


def to_float(image: np.ndarray) -> np.ndarray:
    """Convert to float32 *without* rescaling (raw intensity units)."""
    return np.asarray(image, dtype=np.float32)


def normalize_minmax(image: np.ndarray) -> np.ndarray:
    """Linearly rescale to [0, 1]. A constant image maps to all zeros."""
    img = to_float(image)
    lo, hi = float(img.min()), float(img.max())
    if hi <= lo:
        return np.zeros_like(img, dtype=np.float32)
    return ((img - lo) / (hi - lo)).astype(np.float32)


def normalize_dtype(image: np.ndarray) -> np.ndarray:
    """Divide by the dtype maximum (e.g. 65535 for uint16) -> [0, 1]."""
    if np.issubdtype(image.dtype, np.integer):
        return (to_float(image) / float(np.iinfo(image.dtype).max)).astype(np.float32)
    return to_float(image)


def percentile_normalize(image: np.ndarray, low: float = 1.0, high: float = 99.8) -> np.ndarray:
    """Clip to the [low, high] percentiles and rescale to [0, 1].

    Robust to hot pixels and saturated debris, which otherwise compress the
    dynamic range of a min-max normalisation.
    """
    if not 0 <= low < high <= 100:
        raise ValueError("Percentiles must satisfy 0 <= low < high <= 100")
    img = to_float(image)
    lo, hi = np.percentile(img, [low, high])
    if hi <= lo:
        return normalize_minmax(img)
    return np.clip((img - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


def gaussian_filter(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    if sigma <= 0:
        return to_float(image)
    return filters.gaussian(to_float(image), sigma=sigma, preserve_range=True).astype(np.float32)


def median_filter(image: np.ndarray, size: int = 3) -> np.ndarray:
    if size <= 1:
        return to_float(image)
    return ndi.median_filter(to_float(image), size=int(size)).astype(np.float32)


def clahe(image: np.ndarray, clip_limit: float = 0.01, kernel_size: int | None = None) -> np.ndarray:
    """Contrast-limited adaptive histogram equalisation (input rescaled to [0, 1] first)."""
    img = normalize_minmax(image)
    return exposure.equalize_adapthist(img, clip_limit=clip_limit, kernel_size=kernel_size).astype(np.float32)


def background_correction(image: np.ndarray, sigma: float = 50.0) -> np.ndarray:
    """Subtract a smooth background estimated with a large Gaussian (>> nucleus size).

    The result is clipped at zero. ``sigma`` should be several times the
    nucleus diameter so that nuclei themselves do not leak into the estimate.
    """
    img = to_float(image)
    background = filters.gaussian(img, sigma=sigma, preserve_range=True)
    return np.clip(img - background, 0, None).astype(np.float32)


def preprocess(image: np.ndarray, cfg: dict | None = None) -> np.ndarray:
    """Apply the configured preprocessing chain and return a float32 image in [0, 1]."""
    from .config import DEFAULT_CONFIG

    p = dict(DEFAULT_CONFIG["preprocessing"])
    if cfg:
        p.update(cfg.get("preprocessing", cfg))
    img = to_float(image)
    if p.get("background_correction"):
        img = background_correction(img, sigma=float(p["background_sigma"]))
    img = percentile_normalize(img, float(p["percentile_low"]), float(p["percentile_high"]))
    denoise = (p.get("denoise") or "none").lower()
    if denoise == "gaussian":
        img = gaussian_filter(img, float(p["gaussian_sigma"]))
    elif denoise == "median":
        img = median_filter(img, int(p["median_size"]))
    elif denoise != "none":
        raise ValueError(f"Unknown denoise option: {denoise}")
    if p.get("clahe"):
        img = clahe(img, float(p["clahe_clip_limit"]), p.get("clahe_kernel_size"))
    return np.clip(img, 0.0, 1.0).astype(np.float32)


# ------------------------------------------------------------------ image quality
def noise_sigma(image: np.ndarray) -> float:
    """Fast noise standard-deviation estimate (Immerkaer, 1996).

    Convolves with a kernel that cancels locally planar structure and
    averages the absolute response. Needs no extra dependency (unlike the
    wavelet estimator in scikit-image, which requires PyWavelets).
    """
    img = to_float(image)
    if img.shape[0] < 3 or img.shape[1] < 3:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)
    r = ndi.convolve(img, k, mode="reflect")[1:-1, 1:-1]
    h, w = img.shape
    return float(np.sqrt(np.pi / 2.0) * np.abs(r).sum() / (6.0 * (w - 2) * (h - 2)))


def image_quality(image: np.ndarray, foreground: np.ndarray | None = None) -> dict:
    """Simple, interpretable image-quality descriptors.

    * ``noise_sigma``      - Immerkaer (1996) fast noise estimate, on [0,1]-scaled data
    * ``michelson``        - (p99 - p1) / (p99 + p1) on raw intensities
    * ``sharpness``        - variance of the Laplacian on [0,1]-scaled data
    * ``saturated_frac``   - fraction of pixels at the dtype maximum (integer images)
    * ``snr`` / ``cnr``    - only if a foreground mask is supplied:
                             (mean_fg - mean_bg) / std_bg and / sqrt(var_fg + var_bg)
    """
    raw = to_float(image)
    scaled = normalize_minmax(raw)
    p1, p99 = np.percentile(raw, [1, 99])
    q = {
        "mean": float(raw.mean()),
        "std": float(raw.std()),
        "p1": float(p1),
        "p99": float(p99),
        "dynamic_range": float(p99 - p1),
        "michelson": float((p99 - p1) / (p99 + p1)) if (p99 + p1) > 0 else 0.0,
        "noise_sigma": noise_sigma(scaled),
        "sharpness": float(ndi.laplace(scaled).var()),
        "saturated_frac": float((image >= np.iinfo(image.dtype).max).mean())
        if np.issubdtype(np.asarray(image).dtype, np.integer) else 0.0,
    }
    if foreground is not None:
        fg = np.asarray(foreground) > 0
        if fg.any() and (~fg).any():
            mf, mb = raw[fg].mean(), raw[~fg].mean()
            sf, sb = raw[fg].std(), raw[~fg].std()
            q["snr"] = float((mf - mb) / sb) if sb > 0 else float("inf")
            q["cnr"] = float((mf - mb) / np.sqrt(sf ** 2 + sb ** 2)) if (sf + sb) > 0 else float("inf")
    return q
