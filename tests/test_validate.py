import numpy as np
import pandas as pd
import pytest

import rnsbursts.validate as validate
from rnsbursts.io.synthetic import PlantedBurst
from rnsbursts.types import Burst, FilterSettings
from rnsbursts.validate import (
    detection_floor, false_rate_pvalues, gate_rows, match_bursts, recovery_trials, reference_span,
    stim_rows,
)

REQUIRED = {"false_rate", "detection_floor", "onset_error", "stim_coverage_125",
            "stim_coverage_200", "coupling_gate", "bandwidth_rules"}


def _b(on, off, f=20.0):
    return Burst("CH1", "beta", on, off, f, 5.0)


def test_reference_span_is_hann_half_amplitude():
    p = PlantedBurst(0, 10.0, 6, 20.0, 8.0)                      # T = 0.3 s
    assert np.allclose(reference_span(p), (10.075, 10.225))


def test_match_requires_half_of_reference_span_and_beta_peak():
    p = PlantedBurst(0, 10.0, 6, 20.0, 8.0)                      # reference span 10.075-10.225
    assert match_bursts([_b(10.15, 10.5)], [p], (13, 30))[0] == 0      # overlap 0.075 = 50%
    assert match_bursts([_b(10.16, 10.5)], [p], (13, 30))[0] is None   # 0.065 < 50%
    assert match_bursts([_b(10.0, 10.3, f=35.0)], [p], (13, 30))[0] is None  # peak outside beta


def test_match_is_one_to_one():
    ps = [PlantedBurst(0, 10.0, 6, 20.0, 8.0), PlantedBurst(0, 10.35, 6, 20.0, 8.0)]
    m = match_bursts([_b(9.9, 10.8)], ps, (13, 30))
    assert sorted(x for x in m if x is not None) == [0] and m.count(None) == 1


def test_detection_floor_rule():
    rows = []
    for m, sens, ratio in [(1.0, 0.5, 0.7), (1.5, 0.95, 1.15), (2.0, 0.92, 1.05), (2.5, 0.85, 1.0)]:
        for e in (1.0, 2.5):
            rows.append(dict(amp_mult=m, exponent=e, sensitivity=sens, false_corrected_ratio=ratio))
    curve = pd.DataFrame(rows)
    assert detection_floor(curve) == 2.0
    curve.loc[(curve.amp_mult == 2.0) & (curve.exponent == 2.5), "sensitivity"] = 0.89
    assert detection_floor(curve) == float("inf")              # every exponent must pass


def test_false_rate_pvalues():
    t = pd.DataFrame(dict(n_bursts=[50, 70, 0], valid_s=[1000.0, 1000.0, 1000.0]))
    p = false_rate_pvalues(t, 0.05).p_value.to_numpy()
    assert p[0] > 0.4 and p[1] < 0.01 and p[2] == 1.0


def test_false_corrected_ratio_uses_given_rate(cfg):
    s, _ = recovery_trials(cfg, 6.0, 12.0, seed=3, n_clips=2, exponents=(1.5,),
                           false_rates={1.5: 0.02})
    r = s.iloc[0]
    assert r.expected_false == pytest.approx(0.02 * r.valid_s)
    assert r.false_corrected_ratio == pytest.approx((r.detected - 0.02 * r.valid_s) / r.planted)
    assert r.sensitivity == pytest.approx(r.matched / r.planted) and 170 < r.valid_s < 180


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
    assert np.isclose(curve.amp_ratio.min(), k["beta"]) and np.isclose(curve.amp_ratio.max(), 4 * k["beta"])
    assert set(curve.exponent) == {1.0, 1.5, 2.0, 2.5}
    assert {"planted", "detected", "matched", "sensitivity", "false_corrected_ratio",
            "valid_s", "expected_false"} <= set(curve.columns)
    assert curve.false_rate_per_s.notna().all()
    by_amp = curve.groupby("amp_ratio").sensitivity.mean()
    assert by_amp.iloc[-1] >= by_amp.iloc[0]
