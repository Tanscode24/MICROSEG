"""Optional comparison with a *pretrained* Cellpose model.

IMPORTANT
---------
* No model is trained in this project. Cellpose is used strictly for
  inference with publicly released pretrained weights.
* Cellpose is optional. Every other part of MICROSEG works without it.
* Provenance (checked while building this project, Nov 2026):
    - Package: ``cellpose`` on PyPI (latest seen: 4.2.1.1), BSD-3-Clause licence,
      Copyright Howard Hughes Medical Institute. Repository:
      https://github.com/MouseLand/cellpose
    - Cellpose >= 4 ships Cellpose-SAM style models (default ``cpsam_v2`` in
      4.2.x) whose weights are downloaded on first use from
      https://huggingface.co/mouseland/cellpose-sam . Check the model card
      for the weights' licence and terms before redistributing results.
    - Cellpose 3.x exposes ``models.Cellpose(model_type="nuclei")``; Cellpose 4
      removed that class and uses ``models.CellposeModel(pretrained_model=...)``.
      This wrapper supports both.
* BBBC039 overlaps with BBBC038 (Data Science Bowl 2018), and generalist
  models are trained on large public collections. A pretrained model may
  therefore have seen some of these images; Cellpose results on BBBC039 are
  NOT a clean held-out test of the model. See docs/limitations.md.

References: Stringer et al. 2021 (Nature Methods, doi:10.1038/s41592-020-01018-x);
Pachitariu, Rariden & Stringer 2025 (bioRxiv, doi:10.1101/2025.04.28.651001).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def cellpose_available() -> bool:
    try:
        import cellpose  # noqa: F401
        from cellpose import models  # noqa: F401

        return True
    except Exception:
        return False


def cellpose_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("cellpose")
    except Exception:
        return None


def gpu_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


@dataclass
class CellposeSettings:
    pretrained_model: str = "auto"
    diameter: float | None = None
    flow_threshold: float = 0.4
    cellprob_threshold: float = 0.0
    use_gpu: bool | str = "auto"


class CellposeSegmenter:
    """Thin, version-tolerant wrapper around Cellpose inference."""

    def __init__(self, settings: CellposeSettings | None = None):
        if not cellpose_available():
            raise ImportError(
                "Cellpose is not installed. It is optional: install with "
                "`pip install cellpose` (see environment/environment_notes.md), "
                "or run only the classical methods.")
        from cellpose import models

        self.settings = settings or CellposeSettings()
        self.version = cellpose_version() or "unknown"
        self.major = int(self.version.split(".")[0]) if self.version[0].isdigit() else 0
        gpu = gpu_available() if self.settings.use_gpu == "auto" else bool(self.settings.use_gpu)
        self.gpu = gpu
        name = self.settings.pretrained_model
        if self.major >= 4:
            kwargs = {"gpu": gpu}
            if name and name != "auto":
                kwargs["pretrained_model"] = name
            self.model = models.CellposeModel(**kwargs)
            self.model_name = name if name != "auto" else "package default (cpsam family)"
        else:
            model_type = "nuclei" if name in (None, "auto") else name
            self.model = models.Cellpose(gpu=gpu, model_type=model_type)
            self.model_name = model_type

    def describe(self) -> dict:
        return {"package": "cellpose", "version": self.version, "model": self.model_name,
                "gpu": self.gpu, "diameter": self.settings.diameter,
                "flow_threshold": self.settings.flow_threshold,
                "cellprob_threshold": self.settings.cellprob_threshold,
                "trained_in_this_project": False}

    def segment(self, image: np.ndarray) -> np.ndarray:
        """Segment one 2-D grayscale image; returns int32 instance labels."""
        img = np.asarray(image, dtype=np.float32)
        s = self.settings
        if self.major >= 4:
            out = self.model.eval(img, diameter=s.diameter, flow_threshold=s.flow_threshold,
                                  cellprob_threshold=s.cellprob_threshold)
        else:
            out = self.model.eval(img, diameter=s.diameter, channels=[0, 0],
                                  flow_threshold=s.flow_threshold,
                                  cellprob_threshold=s.cellprob_threshold)
        masks = out[0]  # v3 returns 4 values, v4 returns 3; masks always first
        return np.asarray(masks, dtype=np.int32)


def settings_from_config(cfg: dict) -> CellposeSettings:
    c = cfg.get("cellpose", {})
    return CellposeSettings(pretrained_model=c.get("pretrained_model", "auto"),
                            diameter=c.get("diameter"),
                            flow_threshold=float(c.get("flow_threshold", 0.4)),
                            cellprob_threshold=float(c.get("cellprob_threshold", 0.0)),
                            use_gpu=c.get("use_gpu", "auto"))
