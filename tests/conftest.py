"""Shared pytest fixtures. All test data is SYNTHETIC and generated on the fly."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
try:
    import microseg  # noqa: F401
except ImportError:
    sys.path.insert(0, str(ROOT / "src"))

from microseg import synthetic  # noqa: E402
from microseg.config import load_config  # noqa: E402


@pytest.fixture(scope="session")
def cfg():
    return load_config(ROOT / "config.yaml")


@pytest.fixture(scope="session")
def synth_image():
    """(uint16 image, int32 labels) with several touching pairs."""
    return synthetic.generate_image(shape=(200, 200), n_nuclei=18, n_touching_pairs=3, seed=11)


@pytest.fixture()
def two_squares():
    lab = np.zeros((40, 40), np.int32)
    lab[5:15, 5:15] = 1
    lab[20:30, 20:30] = 2
    return lab


@pytest.fixture()
def synthetic_dataset(tmp_path):
    root = tmp_path / "synthetic"
    synthetic.write_sample_dataset(root, n_images=3, shape=(128, 128), seed=5)
    return root
