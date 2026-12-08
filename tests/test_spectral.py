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


# ---- config wiring and masked/edge handling ----
import inspect

from rnsbursts.spectral import clip_aperiodic, clip_spectrum, clip_tfr, tfr_invalid


def test_keyword_defaults_match_yaml(cfg):
    d = {k: v.default for k, v in inspect.signature(welch_psd).parameters.items()}
    assert d["win_s"] == cfg["welch"]["win_s"]
    assert d["overlap"] == cfg["welch"]["overlap"]
    assert d["window"] == cfg["welch"]["window"]
    d = {k: v.default for k, v in inspect.signature(fit_aperiodic).parameters.items()}
    assert d["mode"] == cfg["aperiodic"]["mode"]
    assert tuple(d["peak_width_limits"]) == tuple(cfg["aperiodic"]["peak_width_limits"])
    assert d["max_n_peaks"] == cfg["aperiodic"]["max_n_peaks"]
    d = {k: v.default for k, v in inspect.signature(morlet_power).parameters.items()}
    assert d["n_cycles"] == cfg["morlet"]["n_cycles"]
    assert d["halfwidth_sigma"] == cfg["morlet"]["invalid_halfwidth_sigma"]
    d = {k: v.default for k, v in inspect.signature(tfr_invalid).parameters.items()}
    assert d["n_cycles"] == cfg["morlet"]["n_cycles"]
    assert d["halfwidth_sigma"] == cfg["morlet"]["invalid_halfwidth_sigma"]


def test_config_changes_output(cfg):
    x = np.random.default_rng(3).standard_normal(250 * 60)
    m = np.zeros(x.size, bool)
    f2, _ = clip_spectrum(x, m, 250, cfg)
    cfg["welch"]["win_s"] = 4.0
    f4, _ = clip_spectrum(x, m, 250, cfg)
    assert f2[1] == pytest.approx(0.5) and f4[1] == pytest.approx(0.25)
    p7, _ = clip_tfr(x[:3000], m[:3000], 250, np.array([20.0]), cfg)
    cfg["morlet"]["n_cycles"] = 3
    p3, inv3 = clip_tfr(x[:3000], m[:3000], 250, np.array([20.0]), cfg)
    assert not np.allclose(p7, p3)
    h3 = int(np.ceil(5 * 3 / (2 * np.pi * 20) * 250))  # 5 sigma_t = 0.119 s
    assert inv3[0, :h3].all() and not inv3[0, h3:h3 + 20].any()


def test_clip_aperiodic_uses_cfg_mode(cfg):
    f = np.linspace(1, 100, 400)
    p = 10 ** (1.0 - np.log10(20 + f**2))
    assert clip_aperiodic(f, p, (3, 80), cfg).knee is None
    cfg["aperiodic"]["mode"] = "knee"
    assert clip_aperiodic(f, p, (3, 80), cfg).knee is not None


@pytest.mark.parametrize("f0", [10.0, 40.0])
def test_tfr_invalid_zone_width(f0):
    fs, n = 250, 2500
    mask = np.zeros(n, bool)
    mask[1000:1010] = True
    inv = tfr_invalid(mask, fs, np.array([f0]), 7)[0]
    h = int(np.ceil(5 * 7 / (2 * np.pi * f0) * fs))
    assert inv[:h].all() and not inv[h]
    assert inv[n - h:].all() and not inv[n - h - 1]
    assert inv[1000 - h] and not inv[1000 - h - 1]
    assert inv[1009 + h] and not inv[1009 + h + 1]


def test_morlet_masked_matches_unmasked_outside_invalid_zone():
    rng = np.random.default_rng(5)
    n = 4000
    x = rng.standard_normal(n)
    mask = np.zeros(n, bool)
    mask[1900:2100] = True
    freqs = np.array([10.0, 20.0, 40.0])
    a = morlet_power(x, 250, freqs, mask=mask)
    b = morlet_power(x, 250, freqs)
    inv = tfr_invalid(mask, 250, freqs, 7)
    assert (~inv).sum() > 0 and inv.sum() > 0
    np.testing.assert_allclose(a[~inv], b[~inv], rtol=1e-6)
    # and the zone is not trivially everything: power does differ inside it
    assert not np.allclose(a[inv], b[inv], rtol=1e-3)
    xn = x.copy()
    xn[mask] = np.nan
    assert np.isfinite(morlet_power(xn, 250, freqs, mask=mask)).all()


def test_morlet_wavelet_longer_than_signal():
    with pytest.raises(ValueError, match="longer than"):
        morlet_power(np.zeros(250), 250, np.array([5.0]))


def test_aperiodic_psd_rejects_nonpositive_freq():
    with pytest.raises(ValueError):
        AperiodicFit(1.0, 1.0, None).psd(np.array([0.0, 1.0]))
