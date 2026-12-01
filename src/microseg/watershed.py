"""Marker-controlled watershed for separating touching nuclei.

Method (Beucher & Meyer; Meyer & Beucher 1990):

1. Euclidean distance transform of the foreground mask: each foreground pixel
   gets its distance to the nearest background pixel, so roughly convex
   nuclei become "hills" peaking near their centres.
2. Light Gaussian smoothing of the distance map suppresses spurious peaks on
   irregular boundaries (main source of over-segmentation).
3. Markers = local maxima of the smoothed distance map, at least
   ``min_distance`` pixels apart, computed *within* each connected component.
   Every component receives at least one marker, so no object can vanish.
4. Watershed flooding of the negated distance map from the markers, restricted
   to the foreground mask. Touching nuclei that produced separate peaks are
   split along the "neck" between them.

The critical parameter is ``min_distance``: roughly the radius of the
smallest nucleus that should be resolved. Too small -> over-segmentation of
elongated nuclei; too large -> touching pairs stay merged.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from skimage import feature, filters, measure, segmentation

from .classical import binary_mask, remove_small


def distance_map(mask: np.ndarray, smoothing_sigma: float = 1.0) -> np.ndarray:
    dist = ndi.distance_transform_edt(np.asarray(mask, dtype=bool)).astype(np.float32)
    if smoothing_sigma > 0:
        dist = filters.gaussian(dist, sigma=smoothing_sigma, preserve_range=True).astype(np.float32)
    return dist


def find_markers(dist: np.ndarray, mask: np.ndarray, min_distance: int = 7,
                 footprint_size: int | None = 7) -> np.ndarray:
    """Return an int32 marker image (one positive label per seed)."""
    mask = np.asarray(mask, dtype=bool)
    components = measure.label(mask, connectivity=1)
    markers = np.zeros(mask.shape, dtype=np.int32)
    if components.max() == 0:
        return markers
    footprint = np.ones((footprint_size, footprint_size), bool) if footprint_size else None
    coords = feature.peak_local_max(dist, min_distance=int(min_distance), labels=components,
                                    footprint=footprint, exclude_border=False)
    for i, (r, c) in enumerate(coords, start=1):
        markers[r, c] = i
    # Guarantee one marker per connected component (tiny / flat objects can lack a peak).
    next_label = markers.max() + 1
    have_marker = np.unique(components[markers > 0])
    for region in measure.regionprops(components, intensity_image=dist):
        if region.label in have_marker:
            continue
        sub = region.intensity_image
        rr, cc = np.unravel_index(np.argmax(np.where(region.image, sub, -1)), sub.shape)
        markers[region.bbox[0] + rr, region.bbox[1] + cc] = next_label
        next_label += 1
    return markers


def watershed_from_mask(mask: np.ndarray, min_distance: int = 7, smoothing_sigma: float = 1.0,
                        footprint_size: int | None = 7, compactness: float = 0.0,
                        min_object_size: int = 0) -> np.ndarray:
    """Split a binary mask into instances with distance-transform watershed."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32)
    dist = distance_map(mask, smoothing_sigma)
    markers = find_markers(dist, mask, min_distance, footprint_size)
    labels = segmentation.watershed(-dist, markers, mask=mask, compactness=compactness)
    if min_object_size > 1:
        labels = remove_small(labels, min_object_size)
    return segmentation.relabel_sequential(labels)[0].astype(np.int32)


def segment_watershed(image: np.ndarray, cfg: dict | None = None,
                      threshold_method: str | None = None) -> np.ndarray:
    """Threshold + morphology (from :mod:`classical`) followed by watershed splitting."""
    from .config import DEFAULT_CONFIG

    w = dict(DEFAULT_CONFIG["watershed"])
    if cfg and "watershed" in cfg:
        w.update(cfg["watershed"])
    mask = binary_mask(image, cfg, threshold_method)
    return watershed_from_mask(mask, int(w["min_distance"]), float(w["smoothing_sigma"]),
                               w.get("footprint_size"), float(w["compactness"]),
                               int(w["min_object_size"]))
