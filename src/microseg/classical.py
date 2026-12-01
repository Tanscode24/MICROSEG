"""Classical threshold-based segmentation.

Pipeline: preprocessed image -> threshold (Otsu or adaptive) -> morphology
(opening, closing, hole filling, small-object removal) -> connected
components -> instance labels.

Connected-component labelling cannot separate touching nuclei; that is the
job of :mod:`microseg.watershed`. Keeping both lets the study quantify how
much the watershed step actually contributes.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, measure, morphology, segmentation


def otsu_mask(image: np.ndarray) -> np.ndarray:
    """Global Otsu threshold (Otsu, 1979). A constant image yields an empty mask."""
    img = np.asarray(image, dtype=np.float32)
    if img.max() <= img.min():
        return np.zeros(img.shape, dtype=bool)
    t = filters.threshold_otsu(img)
    return img > t


def adaptive_mask(image: np.ndarray, block_size: int = 101, offset: float = -0.01,
                  global_floor: float = 0.5) -> np.ndarray:
    """Local (adaptive) threshold.

    A pixel is foreground if it exceeds the Gaussian-weighted local mean minus
    ``offset`` (scikit-image convention: a *negative* offset raises the
    threshold). Because a purely local threshold also fires on background
    noise far from any nucleus, pixels must additionally exceed
    ``global_floor x Otsu`` (set ``global_floor=0`` to disable).
    """
    img = np.asarray(image, dtype=np.float32)
    if img.max() <= img.min():
        return np.zeros(img.shape, dtype=bool)
    if block_size % 2 == 0:
        block_size += 1
    local = filters.threshold_local(img, block_size=block_size, method="gaussian", offset=offset)
    mask = img > local
    if global_floor > 0:
        mask &= img > global_floor * filters.threshold_otsu(img)
    return mask


def remove_small(labels_or_mask: np.ndarray, min_size: int) -> np.ndarray:
    """Remove connected objects smaller than ``min_size`` pixels.

    Implemented directly (rather than via ``morphology.remove_small_objects``)
    so behaviour is identical across scikit-image versions.
    """
    arr = np.asarray(labels_or_mask)
    is_bool = arr.dtype == bool
    labels = measure.label(arr) if is_bool else arr.astype(np.int64)
    if min_size <= 1 or labels.max() == 0:
        return arr.copy()
    sizes = np.bincount(labels.ravel())
    small = sizes < min_size
    small[0] = False
    out = labels.copy()
    out[small[labels]] = 0
    return out > 0 if is_bool else out.astype(arr.dtype)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    return ndi.binary_fill_holes(np.asarray(mask, dtype=bool))


def morphological_cleanup(mask: np.ndarray, opening_radius: int = 1, closing_radius: int = 1,
                          min_size: int = 30, holes: bool = True) -> np.ndarray:
    """Opening (removes specks / thin bridges), closing (seals gaps), hole filling, size filter."""
    m = np.asarray(mask, dtype=bool)
    if opening_radius > 0:
        m = ndi.binary_opening(m, structure=morphology.disk(opening_radius))
    if closing_radius > 0:
        m = ndi.binary_closing(m, structure=morphology.disk(closing_radius), border_value=0)
    if holes:
        m = fill_holes(m)
    return remove_small(m, min_size)


def label_components(mask: np.ndarray, connectivity: int = 1) -> np.ndarray:
    """Connected-component labelling (4-connectivity by default) -> sequential int32 labels."""
    labels = measure.label(np.asarray(mask, dtype=bool), connectivity=connectivity)
    return segmentation.relabel_sequential(labels)[0].astype(np.int32)


def binary_mask(image: np.ndarray, cfg: dict | None = None, method: str | None = None) -> np.ndarray:
    """Threshold + morphology -> cleaned binary foreground mask."""
    from .config import DEFAULT_CONFIG

    c = dict(DEFAULT_CONFIG["classical"])
    if cfg:
        c.update(cfg.get("classical", cfg))
    method = (method or c["threshold_method"]).lower()
    if method == "otsu":
        m = otsu_mask(image)
    elif method == "adaptive":
        m = adaptive_mask(image, int(c["adaptive_block_size"]), float(c["adaptive_offset"]),
                          float(c.get("adaptive_global_floor", 0.5)))
    else:
        raise ValueError(f"Unknown threshold method: {method}")
    return morphological_cleanup(m, int(c["opening_radius"]), int(c["closing_radius"]),
                                 int(c["min_object_size"]), bool(c["fill_holes"]))


def segment_threshold(image: np.ndarray, cfg: dict | None = None, method: str | None = None) -> np.ndarray:
    """Full classical instance segmentation without watershed splitting."""
    return label_components(binary_mask(image, cfg, method))
