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
