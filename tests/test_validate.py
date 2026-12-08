import numpy as np
import pandas as pd
import pytest

import rnsbursts.validate as validate
from rnsbursts.io.synthetic import PlantedBurst
from rnsbursts.types import Burst, FilterSettings
from rnsbursts.validate import (
    detection_floor, false_rate_pvalues, gate_rows, match_bursts, recovery_clip_pair,
    recovery_trials, reference_span, stim_rows,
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


def test_match_requires_peak_within_3hz_of_planted():
    p = PlantedBurst(0, 10.0, 6, 20.0, 8.0)
    assert match_bursts([_b(10.0, 10.3, f=23.0)], [p], (13, 30))[0] == 0
    assert match_bursts([_b(10.0, 10.3, f=23.5)], [p], (13, 30))[0] is None
    assert match_bursts([_b(10.0, 10.3, f=16.5)], [p], (13, 30))[0] is None


def test_calibration_and_acceptance_never_share_a_clip(cfg, monkeypatch):
    import types
    import rnsbursts.io.synthetic as syn
    import rnsbursts.validate as V
    from rnsbursts.bursts import calibrate_k

    seen = []
    def fake_make_clip(rng, **kw):            # record the generator, return a flat (dropped) clip
        seen.append(str(rng.bit_generator.state["state"]))
        return types.SimpleNamespace(data=np.zeros((1, 100))), {}
    monkeypatch.setattr(syn, "make_clip", fake_make_clip)

    class Stop(Exception):
        pass
    def stop(*a, **kw):
        raise Stop
    monkeypatch.setattr(V, "sensitivity_curve", stop)
    k = {"beta": 5.5, "low_gamma": 5.75, "low_gamma_narrow": 5.25}
    for s in (0, 1):
        seen.clear()
        with pytest.raises(ValueError):          # all clips dropped: no k reaches the target
            calibrate_k(cfg, seed=s, n_clips_per_condition=2)
        cal = set(seen)
        seen.clear()
        with pytest.raises(Stop):
            V.run_acceptance(cfg, k, seed=s, n_clips_per_condition=2)
        acc = set(seen)
        assert len(cal) == len(acc) == 4 * 3 * 3 * 2     # every condition incl. high-pass 4/8/12
        assert not cal & acc


@pytest.mark.parametrize("bad", [{"beta": 5.5}, {"beta": 5.5, "low_gamma": 5.75, "low_gamma_narrow": 0},
                                 {"beta": 5.5, "low_gamma": 5.75, "low_gamma_narrow": 5.0, "x": 1.0}, 5.5])
def test_run_acceptance_checks_k_before_tables(cfg, monkeypatch, bad):
    import rnsbursts.validate as V
    def boom(*a, **kw):
        raise AssertionError("tables built before k was checked")
    monkeypatch.setattr(V, "calibration_table", boom)
    with pytest.raises(ValueError, match="k must map"):
        V.run_acceptance(cfg, bad)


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


def test_twin_background_bit_identical():
    """clip - twin is exactly the device-filtered planted-burst signal: no background left."""
    import copy
    import scipy.signal
    from rnsbursts.io import synthetic as syn
    from rnsbursts.validate import _plant

    seed, expo, j, amp, fs, dur = 3, 1.5, 0, 12.0, 250.0, 90.0
    clip, twin, planted = recovery_clip_pair(seed, expo, j, amp)
    x, y = clip.data[0], twin.data[0]
    # causal device filters: before the first burst the two are bit-identical
    i_first = int(round(planted[0].onset_s * fs))
    assert i_first > 250 and np.array_equal(x[:i_first], y[:i_first])
    assert not np.array_equal(x, y)
    # rebuild the filtered burst signal exactly as make_clip does (phases follow the background)
    rng = np.random.default_rng([seed, 1, int(round(10 * expo)), j])
    _plant(rng, 5, dur, amp_ratio=amp)
    syn.make_clip(rng, exponent=expo, n_channels=1, dur_s=dur)   # consumes the background draws
    warm = int(round(syn._WARMUP_S * fs))
    b = np.zeros(int(round(dur * fs)) + warm)
    for p in planted:
        m = int(round(p.n_cycles / p.freq_hz * fs))
        i0 = warm + int(round(p.onset_s * fs))
        amp_uv = np.sqrt(p.amp_ratio * syn._band_power(expo, p.freq_hz - 2, p.freq_hz + 2) * 16 / 3)
        t = np.arange(m) / fs
        b[i0:i0 + m] += amp_uv * np.hanning(m) * np.sin(2 * np.pi * p.freq_hz * t + rng.uniform(0, 2 * np.pi))
    for kind, fc in (("highpass", 4), ("lowpass", 90)):
        b = scipy.signal.sosfilt(scipy.signal.butter(2, fc, btype=kind, fs=fs, output="sos"), b)
    b = b[warm:]
    assert np.allclose(x - b, y, rtol=0, atol=1e-9 * np.abs(x).max())


def test_false_corrected_ratio_is_paired_twin_difference(cfg):
    s, per = recovery_trials(cfg, 5.5, 22.0, seed=3, n_clips=2, exponents=(1.5,))
    r = s.iloc[0]
    assert r.false_corrected_ratio == pytest.approx((r.detected - r.twin_detected) / r.planted)
    assert r.sensitivity == pytest.approx(r.matched / r.planted) and 170 < r.valid_s < 180
    # twins with no planted bursts at all: corrected ratio would be 0 at amp ~0 and twin counts
    # do not depend on the amplitude
    s0, _ = recovery_trials(cfg, 5.5, 1e-9, seed=3, n_clips=2, exponents=(1.5,))
    assert s0.iloc[0].twin_detected == r.twin_detected
    assert s0.iloc[0].detected == s0.iloc[0].twin_detected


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
    assert {"planted", "detected", "twin_detected", "matched", "sensitivity",
            "false_corrected_ratio", "valid_s"} <= set(curve.columns)
    # paired twins: one twin count per exponent, identical at every amplitude
    assert (curve.groupby("exponent").twin_detected.nunique() == 1).all()
    by_amp = curve.groupby("amp_ratio").sensitivity.mean()
    assert by_amp.iloc[-1] >= by_amp.iloc[0]
