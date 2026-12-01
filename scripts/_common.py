"""Shared helpers for command-line scripts.

Makes the scripts runnable both after ``pip install -e .`` and directly from
a fresh checkout (by adding ``src/`` to ``sys.path``).
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
try:
    import microseg  # noqa: F401
except ImportError:  # running from a checkout without installation
    sys.path.insert(0, str(ROOT / "src"))

from microseg.config import load_config  # noqa: E402


def dataset_root(cfg: dict, dataset: str, root: str | None = None) -> Path:
    if root:
        return Path(root)
    key = "bbbc039_root" if dataset == "bbbc039" else "synthetic_root"
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p


def data_kind(dataset: str) -> str:
    return "BBBC039" if dataset == "bbbc039" else "SYNTHETIC"


def add_common_args(parser) -> None:
    parser.add_argument("--config", default=str(ROOT / "config.yaml"), help="Path to config.yaml")
    parser.add_argument("--dataset", choices=["bbbc039", "synthetic"], default="bbbc039")
    parser.add_argument("--root", default=None, help="Override dataset root folder")


def results_paths(cfg: dict, run: str) -> dict[str, Path]:
    base = Path(cfg["paths"]["results_dir"])
    base = base if base.is_absolute() else ROOT / base
    out = {k: base / k / run for k in ("tables", "figures", "masks")}
    out["logs"] = base / "logs"
    for p in out.values():
        p.mkdir(parents=True, exist_ok=True)
    return out


__all__ = ["ROOT", "load_config", "dataset_root", "data_kind", "add_common_args", "results_paths"]
