from pathlib import Path

import numpy as np
import pytest

from rnsbursts.config import load_config

ROOT = Path(__file__).resolve().parents[1]
K_TEST = 4.0  # fixed burst threshold for tests that run before calibration exists


@pytest.fixture
def cfg():
    return load_config(ROOT / "config" / "default.yaml")


@pytest.fixture
def rng():
    return np.random.default_rng(0)
