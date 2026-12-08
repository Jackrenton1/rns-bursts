import numpy as np
import pytest

from rnsbursts.io.synthetic import PlantedBurst, make_clip
from rnsbursts.spectral import AperiodicFit, fit_aperiodic, morlet_power, welch_psd

NOMASK = lambda clip: np.zeros(clip.data.shape[1], bool)  # noqa: E731


@pytest.mark.parametrize("exponent", [1.0, 1.5, 2.0, 2.5])
def test_aperiodic_exponent_recovered_unfiltered(exponent):
    clip, _ = make_clip(np.random.default_rng(20), exponent=exponent, lowpass_hz=None, highpass_hz=None)
    f, p = welch_psd(clip.data[0], NOMASK(clip), 250)
    fit = fit_aperiodic(f, p, (6, 80))
    assert abs(fit.exponent - exponent) < 0.2


@pytest.mark.parametrize("exponent", [1.0, 1.5, 2.0, 2.5])
def test_aperiodic_exponent_recovered_device_filtered(exponent):
    clip, _ = make_clip(np.random.default_rng(20), exponent=exponent, lowpass_hz=90, highpass_hz=4)
    f, p = welch_psd(clip.data[0], NOMASK(clip), 250)
    fit = fit_aperiodic(f, p, (6, 80))
    print(f"filtered exponent {exponent}: fit {fit.exponent:.3f} bias {fit.exponent - exponent:+.3f}")
    assert abs(fit.exponent - exponent) < 0.35


def test_exponent_unbiased_by_beta_peak():
    clip, _ = make_clip(np.random.default_rng(21), exponent=1.5, lowpass_hz=None, highpass_hz=None,
                        bursts=[PlantedBurst(0, t, 10, 20, 10.0) for t in range(5, 85, 10)])
    f, p = welch_psd(clip.data[0], NOMASK(clip), 250)
    assert abs(fit_aperiodic(f, p, (6, 80)).exponent - 1.5) < 0.25


def test_welch_skips_masked_windows():
    clip, _ = make_clip(np.random.default_rng(22), exponent=1.5)
    x = clip.data[0].copy()
    mask = np.zeros(x.shape[0], bool)
    mask[5000:5200] = True
    f, p0 = welch_psd(x, mask, 250)
    x2 = x.copy()
    x2[5050] += 1e4
    f, p1 = welch_psd(x2, mask, 250)
    np.testing.assert_allclose(p1, p0, rtol=0.01)
    # without the mask the spike would matter
    f, p2 = welch_psd(x2, np.zeros_like(mask), 250)
    assert p2[-20:].mean() > 100 * p0[-20:].mean()


def test_welch_no_complete_window_raises():
    x = np.random.default_rng(0).standard_normal(2000)
    mask = np.zeros(2000, bool)
    mask[::100] = True  # every 2 s window (500 samples) has a masked sample
    with pytest.raises(ValueError, match="no complete"):
        welch_psd(x, mask, 250)


def test_welch_units_density():
    x = np.random.default_rng(1).standard_normal(250 * 120)
    f, p = welch_psd(x, np.zeros(x.size, bool), 250)
    # white noise, var 1 -> one-sided density 2/fs
    assert np.mean(p[5:-5]) == pytest.approx(2 / 250, rel=0.1)


def test_morlet_shape():
    p = morlet_power(np.random.default_rng(0).standard_normal(2500), 250, np.arange(13, 31))
    assert p.shape == (18, 2500)


def test_aperiodic_fit_psd_linear_and_knee():
    fit = AperiodicFit(offset=1.0, exponent=2.0, knee=None)
    np.testing.assert_allclose(fit.psd(np.array([10.0])), [10 ** (1.0 - 2.0)])
    fk = AperiodicFit(offset=1.0, exponent=2.0, knee=20.0)
    np.testing.assert_allclose(fk.psd(np.array([10.0])), [10 / (20 + 100)])


def test_fit_aperiodic_knee_mode():
    f = np.linspace(1, 100, 400)
    p = 10 ** (1.0 - np.log10(20 + f**2))
    fit = fit_aperiodic(f, p, (3, 80), mode="knee")
    assert fit.knee is not None
    assert fit.exponent == pytest.approx(2.0, abs=0.1)


def test_fit_aperiodic_bad_mode():
    with pytest.raises(ValueError):
        fit_aperiodic(np.arange(1, 50.0), np.arange(1, 50.0), (6, 40), mode="bogus")


def test_morlet_over_aperiodic_fit_near_one():
    ratios = []
    for seed in range(3):
        clip, _ = make_clip(np.random.default_rng(30 + seed), exponent=1.5, lowpass_hz=None, highpass_hz=None)
        x = clip.data[0]
        f, p = welch_psd(x, np.zeros(x.size, bool), 250)
        fit = fit_aperiodic(f, p, (6, 80))
        freqs = np.arange(10, 61, 1.0)
        mp = morlet_power(x, 250, freqs)
        edge = 250
        mean_p = mp[:, edge:-edge].mean(axis=1)
        ratios.append(np.mean(mean_p / fit.psd(freqs)))
    r = float(np.mean(ratios))
    print("morlet/fit ratio", r)
    assert 0.7 < r < 1.4
