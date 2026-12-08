import numpy as np
import pytest
import scipy.signal

from rnsbursts.bandwidth import band_plan, coupling_allowed, estimate_rolloff, usable_range
from rnsbursts.io.synthetic import make_clip
from rnsbursts.types import FilterSettings


@pytest.mark.parametrize("lp,hp,expected", [
    (90, 4,     {"beta": (13, 30), "low_gamma": (30, 80)}),
    (120, 4,    {"beta": (13, 30), "low_gamma": (30, 110)}),
    (60, 4,     {"beta": (13, 30), "low_gamma_narrow": (30, 50)}),
    (30, 4,     {}),                                   # beta overlap 13-20 = 7 Hz < 10
    (90, 12,    {"beta": (14, 30), "low_gamma": (30, 80)}),
    (None, None, {"beta": (13, 30)}),                  # unknown: beta only
    (None, 8,   {"beta": (13, 30)}),
])
def test_band_plan(lp, hp, expected, cfg):
    assert band_plan(FilterSettings(lp, hp), cfg) == expected


def test_usable_range_cap(cfg):
    assert usable_range(FilterSettings(120, 4), cfg) == (6, 110)
    assert usable_range(FilterSettings(None, None), cfg) == (6, 80)


def test_coupling_gate():
    assert coupling_allowed(FilterSettings(120, 4)) == "chan_80_100"
    assert coupling_allowed(FilterSettings(90, 4)) == "beta_lowgamma"
    assert coupling_allowed(FilterSettings(60, 4)) == "beta_lowgamma"
    assert coupling_allowed(FilterSettings(30, 4)) == "off"
    assert coupling_allowed(FilterSettings(None, 4)) == "off"


def _rolloff_for(lowpass_hz, rng):
    clip, _ = make_clip(rng, exponent=1.5, lowpass_hz=lowpass_hz, highpass_hz=None,
                        dur_s=300, n_channels=1)
    freqs, psd = scipy.signal.welch(clip.data[0], fs=clip.fs, window="hann",
                                    nperseg=int(2 * clip.fs), noverlap=int(clip.fs))
    m = (freqs >= 6) & (freqs <= 25)
    slope, icpt = np.polyfit(np.log10(freqs[m]), np.log10(psd[m]), 1)
    ap = 10 ** (icpt + slope * np.log10(np.maximum(freqs, freqs[1])))
    return estimate_rolloff(freqs, psd, ap)


def test_rolloff_flags_hidden_60hz(rng):
    r60 = _rolloff_for(60, rng)
    assert r60 is not None and 45 <= r60 <= 65
    r30 = _rolloff_for(30, rng)
    assert r30 is not None and r30 < 45


def test_rolloff_none_when_no_filter(rng):
    assert _rolloff_for(None, rng) is None


def test_rolloff_synthetic_edges():
    f = np.arange(0, 125.5, 0.5)
    ap = np.ones_like(f)
    psd = np.ones_like(f)
    psd[f >= 50] = 0.1                       # 10 dB down from 50 Hz
    assert estimate_rolloff(f, psd, ap) == 50.0
    psd2 = np.ones_like(f)
    psd2[(f >= 50) & (f < 53)] = 0.1         # only 3 Hz dip < 5 Hz
    assert estimate_rolloff(f, psd2, ap) is None
