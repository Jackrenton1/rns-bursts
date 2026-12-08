import scipy.ndimage
import numpy as np
import pandas as pd
import scipy.signal

from rnsbursts.io.base import ClipSource
from rnsbursts.io.synthetic import PlantedBurst, StimSpec, SyntheticSource, make_clip


def _welch(x, fs=250):
    return scipy.signal.welch(x, fs=fs, nperseg=500)


def test_background_exponent_recovered():
    clip, _ = make_clip(np.random.default_rng(0), exponent=2.0, lowpass_hz=None, highpass_hz=None)
    f, p = _welch(clip.data[0])
    sel = (f >= 5) & (f <= 60)
    slope = np.polyfit(np.log10(f[sel]), np.log10(p[sel]), 1)[0]
    assert abs(-slope - 2.0) < 0.15


def test_lowpass_emulation_attenuates_3db_at_cutoff():
    clip, _ = make_clip(np.random.default_rng(5), exponent=0.0, lowpass_hz=60, highpass_hz=None, dur_s=300)
    f, p = _welch(clip.data[0])
    pass_p = p[(f >= 10) & (f <= 30)].mean()
    cut_p = p[(f >= 59) & (f <= 61)].mean()
    assert abs(cut_p / pass_p - 0.5) < 0.1  # +-20% of 0.5


def test_planted_burst_amp_ratio():
    bursts = [PlantedBurst(0, 8.0 + 9 * i, 6, 20, 8.0) for i in range(9)]
    clip, truth = make_clip(np.random.default_rng(1), exponent=1.5, bursts=bursts, dur_s=100)
    assert truth["bursts"] == bursts
    x = clip.data[0]
    sos = scipy.signal.butter(4, [10, 30], btype="bandpass", fs=250, output="sos")
    y = scipy.signal.sosfiltfilt(sos, x)
    mask = np.zeros(len(x), bool)
    for b in bursts:
        mask[int(b.onset_s * 250) : int((b.onset_s + b.n_cycles / b.freq_hz) * 250)] = True
    # keep a margin so burst ringing does not contaminate the "outside" estimate
    outside = np.ones(len(x), bool)
    outside[scipy.ndimage.binary_dilation(mask, iterations=125)] = False
    outside[:1000] = False
    ms_out = (y[outside] ** 2).mean()
    ms_in = (y[mask] ** 2).mean()
    # planted burst mean-square = amp_ratio * background power in 18-22 Hz (measured outside)
    f, p = _welch(x[outside][: (outside.sum() // 500) * 500])
    bg_18_22 = p[(f >= 18) & (f <= 22)].mean() * 4.0
    ratio = (ms_in - ms_out) / bg_18_22
    assert abs(ratio - 8.0) / 8.0 < 0.25


def test_stim_artifact_aliases():
    clip, truth = make_clip(np.random.default_rng(2), exponent=1.5, stim=[StimSpec(200, 10, 20, 500)])
    seg = clip.data[0][truth["stim_mask"]]
    f, p = _welch(seg)
    assert abs(f[np.argmax(p)] - 50) < 0.6
    assert truth["stim_mask"].sum() == 20 * 250


def test_saturation_clips_at_rail():
    clip, _ = make_clip(np.random.default_rng(3), exponent=1.0, saturate_at_uv=100.0,
                        stim=[StimSpec(125, 5, 3, 1000)])
    assert np.abs(clip.data).max() <= 100.0 + 1e-9
    assert np.abs(clip.data).max() > 99.0


def test_reported_filters_and_defaults_not_shared():
    clip, truth = make_clip(np.random.default_rng(4), exponent=1.5, n_channels=2, dur_s=10)
    assert clip.data.shape == (2, 2500)
    assert truth["true_filters"].lowpass_hz == 90 and clip.channels[0].filters.highpass_hz == 4
    assert clip.timestamp.tzinfo is not None


def test_source_is_reproducible():
    a = [c.data.sum() for c in SyntheticSource(2, 3, seed=7, dur_s=20).clips()]
    b = [c.data.sum() for c in SyntheticSource(2, 3, seed=7, dur_s=20).clips()]
    assert a == b


def test_source_protocol_tables_and_timestamps():
    src = SyntheticSource(2, 24, seed=1, dur_s=10, frac_long_episode=0.25)
    assert isinstance(src, ClipSource)
    clips = list(src.clips())
    assert len(clips) == 48 and {c.patient for c in clips} == {"SYN000", "SYN001"}
    assert all(c.timestamp.tzinfo is not None for c in clips)
    sched = [c for c in clips if c.trigger == "scheduled" and c.patient == "SYN000"]
    assert len(sched) == 18
    assert len({c.timestamp.hour for c in sched}) >= 16  # spread across the clock
    assert len({c.timestamp.date() for c in clips}) > 1
    ev = src.events()
    assert list(ev.columns) == ["patient", "time", "kind"] and len(ev) == 12
    sz = src.seizure_labels()
    assert list(sz.columns) == ["patient", "time"] and len(sz) >= 2
    assert src.programming() is None
    t = src.truth(clips[0].clip_id)
    assert {"bursts", "stim_mask", "true_filters"} <= set(t)


def test_night_rate_ratio_and_filter_options():
    src = SyntheticSource(2, 48, seed=3, dur_s=20, night_rate_ratio=4.0, beta_rate_per_s=0.1,
                          frac_long_episode=0.0, lowpass_hz=[60, None], highpass_hz=None)
    night = day = 0
    n_night = n_day = 0
    for c in src.clips():
        h = c.timestamp.tz_convert("America/New_York").hour
        nb = len(src.truth(c.clip_id)["bursts"])
        if h >= 19 or h < 7:
            night += nb; n_night += 1
        else:
            day += nb; n_day += 1
    assert 2.5 < (night / n_night) / (day / n_day) < 6.0
    c0 = next(c for c in src.clips() if c.patient == "SYN000")
    c1 = next(c for c in src.clips() if c.patient == "SYN001")
    assert c0.channels[0].filters.lowpass_hz == 60
    assert c1.channels[0].filters.lowpass_hz is None and c1.channels[0].filters.highpass_hz is None
    assert src.truth(c1.clip_id)["true_filters"].lowpass_hz == 90  # unknown meta, default filtering
