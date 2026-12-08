import numpy as np

from rnsbursts.descriptive import pretrigger_summary
from rnsbursts.io.synthetic import SyntheticSource
from tests.conftest import K_TEST

METRICS = ["burst_rate_per_s", "dur_mean_s", "amp_rel_mean", "ap_exponent"]


def _source():
    return SyntheticSource(2, 5, seed=3, frac_long_episode=0.6, dur_s=40, n_channels=2)


def test_one_row_per_patient_trigger_band_no_p(cfg):
    src = _source()
    df = pretrigger_summary(src, cfg, K_TEST)
    assert "p" not in df.columns and not any(c.startswith("p_") for c in df.columns)
    assert not df.duplicated(["patient", "trigger", "band"]).any()
    assert (df.trigger != "scheduled").all() and set(df.trigger) == {"long_episode"}
    assert set(df.patient) <= {"SYN000", "SYN001"} and len(df) >= 2
    assert {"beta", "low_gamma"} == set(df.band)
    for m in METRICS:
        assert {f"{m}_median", f"{m}_q25", f"{m}_q75"} <= set(df.columns)
        ok = df[[f"{m}_q25", f"{m}_median", f"{m}_q75"]].dropna()
        assert (ok.iloc[:, 0] <= ok.iloc[:, 1] + 1e-12).all() and (ok.iloc[:, 1] <= ok.iloc[:, 2] + 1e-12).all()
    n_long = {p: sum(1 for c in src.clips() if c.patient == p and c.trigger != "scheduled")
              for p in df.patient.unique()}
    assert dict(zip(df.patient, df.n_clips)) == n_long


def test_no_nonscheduled_clips_gives_empty_frame(cfg):
    src = SyntheticSource(1, 2, seed=1, frac_long_episode=0.0, dur_s=40, n_channels=1)
    df = pretrigger_summary(src, cfg, K_TEST)
    assert len(df) == 0 and "n_clips" in df.columns
