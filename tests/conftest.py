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


# ---- Task 7: calibration and acceptance run once per session (slow) ----
# The calibration grid is 4 exponents x 3 low-pass x 3 high-pass = 36 conditions. Tests use 6 clips
# (x 4 channels) per condition (the production default is 20) to keep the suite tractable; the k
# reported in the Task 7 report comes from the default 20. Recovery uses the default 40 clips per
# exponent at every amplitude multiple.
N_CLIPS_TEST = 6


@pytest.fixture(scope="session")
def calibration():
    from rnsbursts.bursts import calibration_table, k_from_table

    cfg = load_config(ROOT / "config" / "default.yaml")
    table = calibration_table(cfg, seed=0, n_clips_per_condition=N_CLIPS_TEST)
    return k_from_table(table, cfg), table


@pytest.fixture(scope="session")
def acceptance(calibration):
    from rnsbursts.validate import run_acceptance

    cfg = load_config(ROOT / "config" / "default.yaml")
    k, _ = calibration
    return run_acceptance(cfg, k, seed=1, n_clips_per_condition=N_CLIPS_TEST)

