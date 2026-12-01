"""General utilities: logging, seeding, paths, environment capture."""

from __future__ import annotations

import json
import logging
import platform
import random
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np

LOGGER_NAME = "microseg"


def get_logger(log_file: str | Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Return the package logger, optionally also writing to ``log_file``."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(level)
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
               for h in logger.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        existing = [h for h in logger.handlers if isinstance(h, logging.FileHandler)
                    and Path(h.baseFilename) == log_file.resolve()]
        if not existing:
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(fmt)
            logger.addHandler(fh)
    logger.propagate = False
    return logger


def set_seed(seed: int) -> np.random.Generator:
    """Seed Python and NumPy RNGs and return a NumPy Generator."""
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if needed and return it as a Path."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def project_root() -> Path:
    """Repository root (two levels above this file's package directory)."""
    return Path(__file__).resolve().parents[2]


@contextmanager
def timer() -> Iterator[dict]:
    """Context manager that records elapsed wall time in ``result['seconds']``."""
    result: dict = {}
    start = time.perf_counter()
    try:
        yield result
    finally:
        result["seconds"] = time.perf_counter() - start


def environment_info() -> dict:
    """Capture software versions for reproducibility records."""
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
    }
    for name in ["numpy", "scipy", "skimage", "tifffile", "matplotlib", "pandas", "yaml",
                 "imageio", "cellpose", "torch"]:
        try:
            mod = __import__(name)
            info[name] = getattr(mod, "__version__", "unknown")
        except Exception:  # pragma: no cover - depends on environment
            info[name] = None
    try:
        import torch  # type: ignore

        info["cuda_available"] = bool(torch.cuda.is_available())
    except Exception:
        info["cuda_available"] = False
    return info


def write_json(obj: dict, path: str | Path) -> Path:
    """Write a JSON file with NumPy-safe conversion."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return str(o)

    path.write_text(json.dumps(obj, indent=2, default=_default), encoding="utf-8")
    return path
