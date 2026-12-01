"""Configuration handling.

All experiment parameters live in ``config.yaml``. ``load_config`` merges the
YAML file over the defaults below, so a missing key never crashes a run and
every run records the complete parameter set it actually used.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG: dict[str, Any] = {
    "project": {"name": "MICROSEG", "seed": 42},
    "paths": {
        "bbbc039_root": "data/raw/BBBC039",
        "images_subdir": "images",
        "masks_subdir": "masks",
        "metadata_subdir": "metadata",
        "synthetic_root": "data/sample/synthetic",
        "results_dir": "results",
    },
    "dataset": {
        "expected_count": 200,
        "expected_shape": [520, 696],
        "expected_dtype": "uint16",
        "mask_decoding": "rgb_code",  # "rgb_code" or "channel0" (official gist)
        "image_channel": 0,
    },
    "preprocessing": {
        "percentile_low": 1.0,
        "percentile_high": 99.8,
        "background_correction": False,
        "background_sigma": 50.0,
        "denoise": "gaussian",  # "none", "gaussian", "median"
        "gaussian_sigma": 1.0,
        "median_size": 3,
        "clahe": False,
        "clahe_clip_limit": 0.01,
        "clahe_kernel_size": None,
    },
    "classical": {
        "threshold_method": "otsu",  # "otsu" or "adaptive"
        "adaptive_block_size": 101,
        "adaptive_offset": -0.01,
        "adaptive_global_floor": 0.5,
        "opening_radius": 1,
        "closing_radius": 1,
        "min_object_size": 30,
        "fill_holes": True,
    },
    "watershed": {
        "min_distance": 7,
        "smoothing_sigma": 1.0,
        "footprint_size": 7,
        "compactness": 0.0,
        "min_object_size": 30,
    },
    "cellpose": {
        "enabled": False,
        "pretrained_model": "auto",  # "auto" -> version default; or "nuclei", "cpsam", ...
        "diameter": None,
        "flow_threshold": 0.4,
        "cellprob_threshold": 0.0,
        "use_gpu": "auto",
    },
    "evaluation": {
        "iou_threshold": 0.5,
        "ap_thresholds": [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95],
        "merge_split_overlap": 0.25,
    },
    "robustness": {
        "gaussian_noise_sigma": [0.0, 0.01, 0.02, 0.05, 0.1],
        "contrast_factor": [1.0, 0.75, 0.5, 0.25, 0.1],
        "brightness_shift": [-0.3, -0.15, 0.0, 0.15, 0.3],
        "blur_sigma": [0.0, 1.0, 2.0, 3.0, 4.0],
        "crowding_bins_px": [0, 1, 3, 6, 10, 31],
        "quantization_levels": 4096,
        "contrast_noise_sigma": 0.01,
    },
    "methods": ["otsu", "adaptive", "watershed"],
    "figures": {"dpi": 200, "format": "png"},
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load ``config.yaml`` (if given / present) merged over ``DEFAULT_CONFIG``."""
    if path is None:
        return copy.deepcopy(DEFAULT_CONFIG)
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        user_cfg = yaml.safe_load(fh) or {}
    if not isinstance(user_cfg, dict):
        raise ValueError(f"Configuration file must contain a mapping: {path}")
    return _deep_merge(DEFAULT_CONFIG, user_cfg)


def save_config(cfg: dict, path: str | Path) -> Path:
    """Save a configuration snapshot (used to record what a run actually used)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    return path


def resolve_path(cfg: dict, key: str, root: str | Path | None = None) -> Path:
    """Resolve ``cfg['paths'][key]`` relative to ``root`` (default: repository root)."""
    from .utils import project_root

    p = Path(cfg["paths"][key])
    if p.is_absolute():
        return p
    return (Path(root) if root is not None else project_root()) / p
