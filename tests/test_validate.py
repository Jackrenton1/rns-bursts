import numpy as np
import pandas as pd
import pytest

import rnsbursts.validate as validate
from rnsbursts.io.synthetic import PlantedBurst
from rnsbursts.types import Burst, FilterSettings
from rnsbursts.validate import gate_rows, match_bursts, stim_rows

REQUIRED = {"false_rate", "rate_recovery", "onset_error", "stim_coverage_125",
            "stim_coverage_200", "coupling_gate", "bandwidth_rules"}


def _b(on, off, f=20.0):
    return Burst("CH1", "beta", on, off, f, 5.0)


def test_match_requires_half_of_planted_span_and_beta_peak():
    p = PlantedBurst(0, 10.0, 6, 20.0, 8.0)                      # span 10.0-10.3
    m = match_bursts([_b(10.15, 10.5)], [p], (13, 30))            # overlap 0.15 = 50%
    assert m[0] == 0
    m = match_bursts([_b(10.16, 10.5)], [p], (13, 30))            # 0.14 < 50%
    assert m[0] is None
    m = match_bursts([_b(10.0, 10.3, f=35.0)], [p], (13, 30))     # peak outside beta
    assert m[0] is None


def test_match_is_one_to_one():
    ps = [PlantedBurst(0, 10.0, 6, 20.0, 8.0), PlantedBurst(0, 10.35, 6, 20.0, 8.0)]
    # one long detection covering both planted bursts can only match one of them
    m = match_bursts([_b(9.9, 10.8)], ps, (13, 30))
    assert sorted(x for x in m if x is not None) == [0] and m.count(None) == 1


def test_gate_rows_pass_with_real_rules(cfg):
    rows = {r["test"]: r for r in gate_rows(cfg)}
    assert set(rows) == {"coupling_gate", "bandwidth_rules"}
    assert all(r["passed"] for r in rows.values())


def test_gate_rows_catch_broken_coupling(cfg, monkeypatch):
    monkeypatch.setattr(validate, "coupling_allowed", lambda f: "chan_80_100")
    rows = {r["test"]: r for r in gate_rows(cfg)}
    assert not rows["coupling_gate"]["passed"] and rows["bandwidth_rules"]["passed"]


def test_gate_rows_catch_broken_band_plan(cfg, monkeypatch):
    real = validate.band_plan
    def pooled(f, cfg):                                         # pools 60 Hz into low_gamma
        plan = real(f, cfg)
        if "low_gamma_narrow" in plan:
            plan["low_gamma"] = plan.pop("low_gamma_narrow")
        return plan
    monkeypatch.setattr(validate, "band_plan", pooled)
    rows = {r["test"]: r for r in gate_rows(cfg)}
    assert not rows["bandwidth_rules"]["passed"]


def test_stim_rows(cfg):
    rows = {r["test"]: r for r in stim_rows(cfg, seed=1)}
    assert set(rows) == {"stim_coverage_125", "stim_coverage_200"}
    for r in rows.values():
        assert r["threshold"] == 0.95 and r["passed"] and 0.95 <= r["value"] <= 1.0


@pytest.mark.slow
def test_acceptance_report_all_pass(acceptance):
    rep = acceptance
    assert list(rep.columns[:4]) == ["test", "value", "threshold", "passed"]
    assert set(rep.test) >= REQUIRED
    assert rep.test.is_unique
    assert rep.passed.all(), rep.to_string()


@pytest.mark.slow
def test_acceptance_sensitivity_curve(acceptance, calibration):
    k, _ = calibration
    curve = acceptance.attrs["sensitivity_curve"]
    assert isinstance(curve, pd.DataFrame)
    assert np.isclose(curve.amp_ratio.min(), k) and np.isclose(curve.amp_ratio.max(), 4 * k)
    assert set(curve.exponent) == {1.0, 1.5, 2.0, 2.5}
    assert {"planted", "detected", "matched", "ratio", "matched_frac"} <= set(curve.columns)
    # sensitivity rises with amplitude
    by_amp = curve.groupby("amp_ratio").matched_frac.mean()
    assert by_amp.iloc[-1] >= by_amp.iloc[0]
