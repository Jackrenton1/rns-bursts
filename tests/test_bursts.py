import numpy as np
import pytest

from rnsbursts.bursts import (
    K_GRID, calibrate_k, channel_bursts, detect_bursts, detect_bursts_envelope,
    detect_bursts_percentile, prepare_channel, tfr_freqs,
)
from rnsbursts.io.synthetic import PlantedBurst, make_clip
from rnsbursts.spectral import clip_aperiodic, clip_spectrum, clip_tfr
from rnsbursts.types import Burst, FilterSettings

FS = 250.0
FREQS = np.arange(10.0, 41.0)  # 1 Hz grid


def _flat(n_s=10.0):
    n = int(n_s * FS)
    return np.ones((FREQS.size, n)), np.ones(FREQS.size), np.zeros(n, bool)


def _blob(power, f0, t0, dur, value, half_hz=1):
    rows = np.flatnonzero(np.abs(FREQS - f0) <= half_hz)
    i0, i1 = int(round(t0 * FS)), int(round((t0 + dur) * FS))
    power[rows, i0:i1] = value
    power[np.flatnonzero(FREQS == f0), i0:i1] = value * 1.5  # peak row
    return i0, i1


# ---------------------------------------------------------------- unit: detection rules

def test_detects_blob_with_onset_offset_peak():
    power, ap, mask = _flat()
    i0, i1 = _blob(power, 20, 2.0, 0.4, 8.0)
    out = detect_bursts(power, FREQS, ap, mask, FS, (13, 30), k=4.0, channel="CH1", band_name="beta")
    assert len(out) == 1
    b = out[0]
    assert isinstance(b, Burst) and b.channel == "CH1" and b.band == "beta"
    assert b.onset_s == pytest.approx(i0 / FS) and b.offset_s == pytest.approx(i1 / FS)
    assert b.peak_freq_hz == 20 and b.peak_rel_amp == pytest.approx(12.0)


def test_relative_to_aperiodic_not_raw_power():
    power, ap, mask = _flat()
    power *= 3.0
    ap = ap * 3.0
    _blob(power, 20, 2.0, 0.4, 3.0 * 8.0)
    assert len(detect_bursts(power, FREQS, ap, mask, FS, (13, 30), k=4.0)) == 1
    assert len(detect_bursts(power, FREQS, ap * 10, mask, FS, (13, 30), k=4.0)) == 0


def test_min_cycles_of_peak_frequency():
    # 3 cycles at 20 Hz = 0.15 s = 37.5 samples
    power, ap, mask = _flat()
    _blob(power, 20, 2.0, 37 / FS, 8.0)
    assert detect_bursts(power, FREQS, ap, mask, FS, (13, 30), k=4.0) == []
    power, ap, mask = _flat()
    _blob(power, 20, 2.0, 38 / FS, 8.0)
    assert len(detect_bursts(power, FREQS, ap, mask, FS, (13, 30), k=4.0)) == 1
    assert detect_bursts(power, FREQS, ap, mask, FS, (13, 30), k=4.0, min_cycles=4) == []


def test_duration_measured_at_peak_frequency_band():
    # a long low-amplitude tail at 25-26 Hz (> 1 Hz from the 20 Hz peak) does not lengthen the burst
    power, ap, mask = _flat()
    _blob(power, 20, 2.0, 0.1, 8.0)                       # 2 cycles at the peak
    power[np.flatnonzero((FREQS >= 22) & (FREQS <= 26)), int(2.0 * FS):int(3.0 * FS)] = 5.0
    assert detect_bursts(power, FREQS, ap, mask, FS, (13, 30), k=4.0) == []


def test_peak_must_lie_in_band():
    power, ap, mask = _flat()
    _blob(power, 12, 2.0, 0.5, 8.0)            # alpha burst bleeding into 13 Hz
    _blob(power, 35, 5.0, 0.5, 8.0)            # entirely above beta
    assert detect_bursts(power, FREQS, ap, mask, FS, (13, 30), k=4.0) == []
    assert len(detect_bursts(power, FREQS, ap, mask, FS, (31, 40), k=4.0)) == 1


def test_four_connectivity_diagonal_is_two_components():
    power, ap, mask = _flat()
    r20, r21 = np.flatnonzero(FREQS == 20)[0], np.flatnonzero(FREQS == 21)[0]
    power[r20, 500:600] = 10.0
    power[r21, 600:700] = 9.0                  # touches only diagonally
    out = detect_bursts(power, FREQS, ap, mask, FS, (13, 30), k=4.0)
    assert len(out) == 2


@pytest.mark.parametrize("two_d", [False, True])
def test_mask_breaks_bursts_unit(two_d):
    power, ap, mask = _flat()
    _blob(power, 20, 2.0, 2.0, 8.0)
    m0, m1 = int(2.75 * FS), int(3.25 * FS)
    mask[m0:m1] = True
    m = np.broadcast_to(mask, power.shape).copy() if two_d else mask
    out = detect_bursts(power, FREQS, ap, m, FS, (13, 30), k=4.0)
    assert len(out) == 2
    assert out[0].offset_s == pytest.approx(m0 / FS) and out[1].onset_s == pytest.approx(m1 / FS)


def test_mask_shape_checked():
    power, ap, mask = _flat()
    with pytest.raises(ValueError):
        detect_bursts(power, FREQS, ap, mask[:-1], FS, (13, 30), k=4.0)


def test_masked_span_breaks_burst(cfg):
    # a planted burst with its middle 0.5 s masked yields 0 or 2 detections, never one spanning the mask
    freqs = np.arange(12.0, 32.0)
    for seed in range(3):
        clip, _ = make_clip(np.random.default_rng(seed), exponent=1.5, n_channels=1,
                            bursts=[PlantedBurst(0, 30.0, 80, 20.0, 10.0)])  # 4 s burst
        x = clip.data[0]
        mask = np.zeros(x.size, bool)
        mask[int(31.75 * FS):int(32.25 * FS)] = True
        fs_, psd = clip_spectrum(x, mask, FS, cfg)
        fit = clip_aperiodic(fs_, psd, (6, 80), cfg)
        power, invalid = clip_tfr(x, mask, FS, freqs, cfg)
        out = detect_bursts(power, freqs, fit.psd(freqs), invalid, FS, (13, 30), k=4.0)
        assert not any(b.onset_s < 32.25 and b.offset_s > 31.75 for b in out)  # never spans it
        # the detections abutting the mask's invalid zone (inner ends of the two halves); the
        # Hann flanks near 30 s and 34 s may fragment, so they are not counted here
        near = [b for b in out if b.offset_s > 31.25 and b.onset_s < 32.75]
        assert len(near) in (0, 2)
        if near:
            assert near[0].offset_s <= 31.75 and near[1].onset_s >= 32.25


@pytest.mark.parametrize("peak_hz,beta_n,gamma_n", [(30, 1, 1), (31, 0, 1), (29, 1, 0)])
def test_burst_straddling_30hz_windowed_labelling(peak_hz, beta_n, gamma_n):
    """Windowed labelling (band +- 1 row): a burst spanning 28-32 Hz is detected in the band
    holding its peak; a peak exactly at the shared 30 Hz edge counts in both bands."""
    power, ap, mask = _flat()
    rows = np.flatnonzero((FREQS >= 28) & (FREQS <= 32))
    power[rows, 500:700] = 8.0
    power[np.flatnonzero(FREQS == peak_hz), 500:700] = 12.0
    beta = detect_bursts(power, FREQS, ap, mask, FS, (13, 30), k=4.0)
    gamma = detect_bursts(power, FREQS, ap, mask, FS, (30, 40), k=4.0)
    assert len(beta) == beta_n and len(gamma) == gamma_n
    assert all(b.peak_freq_hz == peak_hz for b in beta + gamma)


def test_calibration_table_equals_detect_bursts(cfg):
    from rnsbursts.bursts import calibration_rng, calibration_table
    ks = [4.0, 5.5]
    t = calibration_table(cfg, seed=5, n_clips_per_condition=1, ks=ks, exponents=(1.5,),
                          lowpasses=(90,), highpasses=(8,), n_channels=2)
    clip, _ = make_clip(calibration_rng(5, 0, 1.5, 90, 8, 0), exponent=1.5, lowpass_hz=90,
                        highpass_hz=8, n_channels=2)
    want = {}
    for x in clip.data:
        prep = prepare_channel(x, FS, FilterSettings(90, 8), cfg)
        for name, band in prep.bands.items():
            for k in ks:
                n = len(detect_bursts(prep.power, prep.freqs, prep.ap_psd, prep.invalid, FS, band, k))
                want[(name, k)] = want.get((name, k), 0) + n
    got = {(r.band, r.k): r.n_bursts for r in t.itertuples()}
    assert got == want and sum(want.values()) > 0


# ---------------------------------------------------------------- production channel path

def test_tfr_freqs_cover_band_neighbours(cfg):
    f = tfr_freqs({"beta": (13, 30), "low_gamma": (30, 80)}, cfg)
    assert f[0] == 12 and f[-1] == 81 and np.allclose(np.diff(f), 1.0)


def test_prepare_channel_and_channel_bursts(cfg):
    clip, _ = make_clip(np.random.default_rng(5), exponent=1.5, n_channels=1, lowpass_hz=60,
                        bursts=[PlantedBurst(0, 40.0, 8, 20.0, 12.0)])
    prep = prepare_channel(clip.data[0], FS, FilterSettings(60, 4), cfg)
    assert prep.reason is None and set(prep.bands) == {"beta", "low_gamma_narrow"}
    res = channel_bursts(prep, cfg, k=4.0, channel="CH1")
    assert set(res) == {"beta", "low_gamma_narrow"}
    bursts, valid_s = res["beta"]
    assert 85 < valid_s < 90
    assert any(b.onset_s < 40.32 and b.offset_s > 40.0 for b in bursts)


def test_prepare_channel_flat_dropped(cfg):
    prep = prepare_channel(np.zeros(int(90 * FS)), FS, FilterSettings(90, 4), cfg)
    assert prep.reason == "flat_signal"


# ---------------------------------------------------------------- alternatives

def _alt_clip(seed=3):
    # 10 cycles: the wide-band (13-30 Hz) envelope fragments shorter bursts at amp_ratio 10
    # (measured over 20 seeds at envelope k 1.5: 85% of 8-cycle, 92% of 10-cycle bursts hit)
    planted = [PlantedBurst(0, 20.0, 10, 20.0, 10.0), PlantedBurst(0, 50.0, 10, 18.0, 10.0),
               PlantedBurst(0, 70.0, 10, 24.0, 10.0)]
    clip, _ = make_clip(np.random.default_rng(seed), exponent=1.5, n_channels=1, bursts=planted)
    return clip.data[0], planted


def _overlaps(b, p):
    return b.onset_s < p.onset_s + p.n_cycles / p.freq_hz and b.offset_s > p.onset_s


def test_percentile_alternative(cfg):
    x, planted = _alt_clip()
    freqs = np.arange(12.0, 32.0)
    mask = np.zeros(x.size, bool)
    power, invalid = clip_tfr(x, mask, FS, freqs, cfg)
    out = detect_bursts_percentile(power, freqs, invalid, FS, (13, 30), pct=95, band_name="beta")
    assert out and all(isinstance(b, Burst) for b in out)
    assert all(13 <= b.peak_freq_hz <= 30 for b in out)
    for p in planted:
        assert any(_overlaps(b, p) for b in out)


def test_envelope_alternative():
    x, planted = _alt_clip()
    out = detect_bursts_envelope(x, np.zeros(x.size, bool), FS, (13, 30), k=1.5, band_name="beta")
    assert out and all(isinstance(b, Burst) for b in out)
    assert all(13 <= b.peak_freq_hz <= 30 for b in out)
    for p in planted:
        assert any(_overlaps(b, p) for b in out)


def test_envelope_mask_breaks_bursts():
    x, planted = _alt_clip()
    mask = np.zeros(x.size, bool)
    mask[int(20.1 * FS):int(20.3 * FS)] = True
    out = detect_bursts_envelope(x, mask, FS, (13, 30), k=1.5)
    assert all(b.offset_s <= 20.1 + 1e-9 or b.onset_s >= 20.3 - 1e-9 for b in out)


@pytest.mark.parametrize("method", ["percentile", "envelope", "aperiodic"])
def test_method_dispatch(cfg, method):
    x, planted = _alt_clip()
    cfg = {**cfg, "bursts": {**cfg["bursts"], "method": method}}
    prep = prepare_channel(x, FS, FilterSettings(90, 4), cfg)
    bursts, _ = channel_bursts(prep, cfg, k=4.0)["beta"]
    for p in planted:
        assert any(_overlaps(b, p) for b in bursts)


def test_unknown_method_rejected(cfg):
    x, _ = _alt_clip()
    cfg = {**cfg, "bursts": {**cfg["bursts"], "method": "magic"}}
    prep = prepare_channel(x, FS, FilterSettings(90, 4), cfg)
    with pytest.raises(ValueError, match="method"):
        channel_bursts(prep, cfg, k=4.0)


# ---------------------------------------------------------------- calibration (slow, session fixtures)

def test_k_grid():
    assert K_GRID[0] == 2.0 and K_GRID[-1] == 20.0 and np.allclose(np.diff(K_GRID), 0.25)


def test_k_from_table_per_band_smallest_passing_without_monotonicity(cfg):
    import pandas as pd
    from rnsbursts.bursts import k_from_table
    rows = []
    for k, r1, r2 in [(2.0, 0.3, 0.2), (2.25, 0.04, 0.06), (2.5, 0.05, 0.01), (2.75, 0.06, 0.0), (3.0, 0.0, 0.0)]:
        rows += [dict(k=k, band="beta", lowpass_hz=90, rate_per_s=r1),
                 dict(k=k, band="beta", lowpass_hz=60, rate_per_s=r1 / 2),
                 dict(k=k, band="low_gamma", lowpass_hz=90, rate_per_s=r2)]
    # each band from its own worst case; smallest passing k even though 2.75 fails again
    assert k_from_table(pd.DataFrame(rows), cfg) == {"beta": 2.25, "low_gamma": 2.5}
    bad = pd.DataFrame([dict(k=2.0, band="beta", rate_per_s=1.0)])
    with pytest.raises(ValueError, match="no k.*beta"):
        k_from_table(bad, cfg)


def test_calibrate_k_wiring(cfg, monkeypatch):
    import pandas as pd
    import rnsbursts.bursts as B
    seen = {}
    def fake(cfg_, seed, n):
        seen.update(seed=seed, n=n)
        return pd.DataFrame([dict(k=3.0, band="beta", rate_per_s=0.01),
                             dict(k=3.0, band="low_gamma", rate_per_s=0.01)])
    monkeypatch.setattr(B, "calibration_table", fake)
    assert calibrate_k(cfg, seed=7, n_clips_per_condition=11) == {"beta": 3.0, "low_gamma": 3.0}
    assert seen == dict(seed=7, n=11)


def test_channel_bursts_per_band_k(cfg):
    clip, _ = make_clip(np.random.default_rng(5), exponent=1.5, n_channels=1,
                        bursts=[PlantedBurst(0, 40.0, 8, 20.0, 12.0)])
    prep = prepare_channel(clip.data[0], FS, FilterSettings(90, 4), cfg)
    res = channel_bursts(prep, cfg, k={"beta": 4.0, "low_gamma": 1000.0})
    assert res["beta"][0] and res["low_gamma"][0] == []
    assert channel_bursts(prep, cfg, k=4.0)["beta"][0] == res["beta"][0]


# ---------------------------------------------------------------- calibration and gate (slow)

@pytest.mark.slow
def test_calibrated_k_is_smallest_passing_per_band(calibration, cfg):
    k, table = calibration
    assert set(k) == {"beta", "low_gamma", "low_gamma_narrow"}
    limit = cfg["bursts"]["max_false_rate_per_s"]
    assert set(table.exponent) == {1.0, 1.5, 2.0, 2.5} and set(table.lowpass_hz) == {60, 90, 120}
    assert set(table.highpass_hz) == {4, 8, 12}
    assert table.groupby(["exponent", "lowpass_hz", "highpass_hz"]).ngroups == 36
    assert set(table[table.band == "low_gamma"].lowpass_hz) == {90, 120}
    assert set(table[table.band == "low_gamma_narrow"].lowpass_hz) == {60}
    for band, kb in k.items():
        assert 2.0 < kb <= 20.0
        worst = table[table.band == band].groupby("k")["rate_per_s"].max()
        assert worst.loc[kb] <= limit
        assert worst.loc[kb - 0.25] > limit


@pytest.mark.slow
def test_no_bursts_on_pure_noise_at_calibrated_k(acceptance, cfg):
    # fresh seed (acceptance runs seed=1, calibration seed=0), each band at its own k: the count
    # must not be significantly above 0.05/s x valid seconds (one-sided exact Poisson, p >= 0.05)
    from scipy.stats import poisson
    rates = acceptance.attrs["false_rates"]
    k = acceptance.attrs["k"]
    # exponents x high-pass {4, 8, 12} x (beta + one gamma band) per low-pass
    assert len(rates) == 4 * 3 * (2 + 2 + 2) and set(rates.highpass_hz) == {4, 8, 12}
    assert (rates.k == rates.band.map(k)).all()
    limit = cfg["bursts"]["max_false_rate_per_s"]
    p = poisson.sf(rates.n_bursts - 1, limit * rates.valid_s)
    assert np.allclose(p, rates.p_value)
    assert (p >= 0.05).all(), rates.to_string()


@pytest.mark.slow
def test_detection_floor(acceptance):
    # A90 = smallest m (x k_beta) where every exponent has sensitivity >= 0.90 and
    # |false-corrected ratio - 1| <= 0.10; must exist within 4 x k_beta
    curve = acceptance.attrs["sensitivity_curve"]
    assert set(curve.exponent) == {1.0, 1.5, 2.0, 2.5} and (curve.planted == 200).all()
    a90 = acceptance.attrs["a90"]
    assert a90 <= 4.0, curve.to_string()
    at = curve[curve.amp_mult == a90]
    assert (at.sensitivity >= 0.90).all()
    assert ((at.false_corrected_ratio - 1).abs() <= 0.10).all()
    for m in sorted(curve.amp_mult.unique()):
        if m < a90:                               # A90 is the smallest passing multiple
            below = curve[curve.amp_mult == m]
            assert not ((below.sensitivity >= 0.90) & ((below.false_corrected_ratio - 1).abs() <= 0.10)).all()


@pytest.mark.slow
def test_onset_error(acceptance):
    # matched bursts at A90 (overlap >= 50% of the Hann half-amplitude span): median |onset error|
    # vs the half-amplitude onset <= 0.050 s for every exponent
    a90 = acceptance.attrs["a90"]
    per = acceptance.attrs["recovery_bursts"]
    matched = per[(per.amp_mult == a90) & per.matched]
    assert set(matched.exponent) == {1.0, 1.5, 2.0, 2.5}   # not vacuous
    for _, g in matched.groupby("exponent"):
        assert g.onset_err_s.abs().median() <= 0.050
