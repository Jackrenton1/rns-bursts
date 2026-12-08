import numpy as np
import pytest

from rnsbursts.io.synthetic import PlantedBurst, StimSpec, make_clip
from rnsbursts.qc.masks import channel_mask, saturation_mask, stim_mask, usable_seconds


@pytest.mark.parametrize("freq", [125, 200])
@pytest.mark.parametrize("exponent", [1.0, 2.5])
def test_stim_mask_coverage(freq, exponent):
    clip, truth = make_clip(np.random.default_rng(10), exponent=exponent,
                            stim=[StimSpec(freq, 20, 1.0, 400), StimSpec(freq, 60, 5.0, 400)])
    m = stim_mask(clip.data[0], 250)
    assert m[truth["stim_mask"]].mean() >= 0.95


@pytest.mark.parametrize("freq", [125, 200])
@pytest.mark.parametrize("exponent", [1.0, 2.5])
@pytest.mark.parametrize("amp", [100, 200])
def test_stim_mask_lower_amplitude(freq, exponent, amp):
    """Sensitivity: stim at 6-12x the background sd is still caught."""
    clip, truth = make_clip(np.random.default_rng(10), exponent=exponent,
                            stim=[StimSpec(freq, 20, 1.0, amp), StimSpec(freq, 60, 5.0, amp)])
    m = stim_mask(clip.data[0], 250)
    assert m[truth["stim_mask"]].mean() >= 0.95


@pytest.mark.parametrize("exponent", [1.0, 1.5, 2.5])
def test_stim_mask_quiet_on_clean_bursty_signal(exponent):
    clip, _ = make_clip(np.random.default_rng(11), exponent=exponent,
                        bursts=[PlantedBurst(0, 30, 8, 20, 10.0), PlantedBurst(0, 50, 8, 60, 10.0)])
    assert stim_mask(clip.data[0], 250).mean() <= 0.01


def test_stim_mask_margin_dilates():
    clip, truth = make_clip(np.random.default_rng(10), exponent=1.5, stim=[StimSpec(125, 40, 1.0, 400)])
    x = clip.data[0]
    narrow, wide = stim_mask(x, 250, margin_s=0.0), stim_mask(x, 250, margin_s=0.25)
    assert wide.sum() > narrow.sum() and (wide | ~narrow).all()
    assert wide[int(39.8 * 250)]


def test_saturation_detected():
    clip, _ = make_clip(np.random.default_rng(12), exponent=1.0, saturate_at_uv=80.0,
                        stim=[StimSpec(125, 5, 2, 1000)])
    assert saturation_mask(clip.data[0], 250).any()


def test_saturation_flat_rail_run_and_margin():
    x = np.sin(np.arange(2500) / 20.0) * 50
    x[1000:1010] = 100.0
    m = saturation_mask(x, 250, margin_s=0.1)
    assert m[1000:1010].all() and m[1000 - 25] and m[1010 + 24] and not m[1010 + 26]
    assert m.sum() == 10 + 50


def test_no_saturation_on_clean_clip():
    clip, _ = make_clip(np.random.default_rng(14), exponent=1.5)
    assert not saturation_mask(clip.data[0], 250).any()


def test_saturation_explicit_rail():
    x = np.zeros(1000)
    x[500] = 90.0
    assert saturation_mask(x, 250, rail_uv=90.0, margin_s=0.0)[500]
    assert not saturation_mask(x, 250, rail_uv=None, margin_s=0.0).any()  # one sample is not a rail


def test_fully_masked_channel_dropped(cfg):                 # Review Focus 1
    clip, _ = make_clip(np.random.default_rng(13), exponent=1.5, stim=[StimSpec(125, 0, 90, 400)])
    _, reason = channel_mask(clip.data[0], 250, cfg)
    assert reason == "too_short"


def test_flat_channel_dropped(cfg):                          # Review Focus 2
    _, reason = channel_mask(np.zeros(250 * 90), 250, cfg)
    assert reason == "flat_signal"
    _, reason = channel_mask(np.full(250 * 90, 7.0), 250, cfg)
    assert reason == "flat_signal"


def test_clean_channel_kept(cfg):
    clip, _ = make_clip(np.random.default_rng(15), exponent=1.5)
    mask, reason = channel_mask(clip.data[0], 250, cfg)
    assert reason is None and usable_seconds(mask, 250) > 85


def test_usable_seconds():
    m = np.zeros(1000, bool)
    m[:250] = True
    assert usable_seconds(m, 250) == 3.0


# ---- fix round 1: config, repetition requirement, physiology false-mask guards ----

def _bg_sd(clip):
    return float(np.std(clip.data[0]))


@pytest.mark.parametrize("exponent", [1.0, 2.5])
@pytest.mark.parametrize("height", [5.0, 8.0])
def test_isolated_sharp_wave_not_masked(exponent, height):
    clip, _ = make_clip(np.random.default_rng(21), exponent=exponent)
    x = clip.data[0].copy()
    sd = x.std()
    n = int(0.07 * 250)  # ~70 ms biphasic (up-down) transient
    tri = np.concatenate([np.linspace(0, 1, n // 4), np.linspace(1, -1, n // 2), np.linspace(-1, 0, n - n // 4 - n // 2)])
    for t0 in (20, 45, 70):
        x[int(t0 * 250): int(t0 * 250) + len(tri)] += height * sd * tri
    assert stim_mask(x, 250).mean() <= 0.01


@pytest.mark.parametrize("exponent", [1.0, 2.5])
@pytest.mark.parametrize("f", [1.0, 2.0])
def test_slow_high_amplitude_wave_not_masked(exponent, f):
    clip, _ = make_clip(np.random.default_rng(22), exponent=exponent)
    x = clip.data[0] + 5.0 * clip.data[0].std() * np.sin(2 * np.pi * f * np.arange(clip.data.shape[1]) / 250)
    assert stim_mask(x, 250).mean() <= 0.01
    assert not saturation_mask(x, 250).any()


@pytest.mark.parametrize("freq", [125, 200])
@pytest.mark.parametrize("exponent", [1.0, 2.5])
def test_two_stim_epochs_different_amplitudes(freq, exponent):
    clip, truth = make_clip(np.random.default_rng(23), exponent=exponent,
                            stim=[StimSpec(freq, 10, 12.0, 400), StimSpec(freq, 50, 15.0, 100)])
    assert 0.29 < truth["stim_mask"].mean() < 0.31
    m = stim_mask(clip.data[0], 250)
    s = truth["stim_mask"]
    first, second = s & (np.arange(s.size) < 40 * 250), s & (np.arange(s.size) >= 40 * 250)
    assert m[first].mean() >= 0.95 and m[second].mean() >= 0.95


def test_biphasic_both_polarity_train_detected():
    """Contamination on both sides of the background (every sample a +/- pulse half)."""
    clip, _ = make_clip(np.random.default_rng(24), exponent=1.5)
    x = clip.data[0].copy()
    sl = slice(20 * 250, 30 * 250)
    x[sl][0::4] += 300.0
    x[sl][2::4] -= 300.0
    m = stim_mask(x, 250)
    assert m[sl].mean() >= 0.95 and m.sum() - m[sl].sum() < 0.5 * 250 * 2


def test_defaults_match_yaml(cfg):
    import inspect
    q = cfg["qc"]
    s, t = inspect.signature(stim_mask).parameters, inspect.signature(saturation_mask).parameters
    assert (s["margin_s"].default, s["z_thresh"].default, s["core_frac"].default,
            s["min_events"].default, s["window_s"].default, s["max_event_samples"].default) == (
        q["stim_margin_s"], q["stim_z_thresh"], q["stim_core_frac"], q["stim_min_events"], q["stim_event_window_s"], q["stim_max_event_samples"])
    assert (t["margin_s"].default, t["tol"].default, t["min_run"].default, t["max_gap"].default, t["rail_uv"].default) == (
        q["sat_margin_s"], q["sat_tol"], q["sat_min_run"], q["sat_max_gap"], q["rail_uv"])


def test_channel_mask_reads_config(cfg):
    clip, _ = make_clip(np.random.default_rng(25), exponent=1.5, stim=[StimSpec(125, 20, 5.0, 400)])
    base, _ = channel_mask(clip.data[0], 250, cfg)
    wide = {**cfg, "qc": {**cfg["qc"], "stim_margin_s": 1.0}}
    assert channel_mask(clip.data[0], 250, wide)[0].sum() > base.sum()
    strict = {**cfg, "qc": {**cfg["qc"], "stim_z_thresh": 1e6}}
    assert channel_mask(clip.data[0], 250, strict)[0].sum() == 0
