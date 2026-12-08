import dataclasses

import numpy as np
import pandas as pd
import pytest

from rnsbursts.features import COLUMNS, build_feature_table, clip_features
from rnsbursts.io.synthetic import SyntheticSource, make_clip
from rnsbursts.types import FilterSettings
from tests.conftest import K_TEST


def _clip(rng, **kw):
    kw.setdefault("exponent", 1.5)
    kw.setdefault("lowpass_hz", 60)
    kw.setdefault("dur_s", 60)
    return make_clip(rng, **kw)[0]


def test_rows_follow_band_plan(cfg, rng):
    clip = _clip(rng)  # beta + low_gamma_narrow
    df, drops = clip_features(clip, cfg, k=K_TEST)
    assert list(df.columns) == COLUMNS
    assert set(df.band) == {"beta", "low_gamma_narrow"}
    assert len(df) == clip.data.shape[0] * 2
    assert drops == []


def test_filters_read_per_channel(cfg, rng):
    clip = _clip(rng, lowpass_hz=120)
    clip.channels[2:] = [dataclasses.replace(c, filters=FilterSettings(None, 4)) for c in clip.channels[2:]]
    df, _ = clip_features(clip, cfg, k=K_TEST)
    g = df[df.band == "low_gamma"]
    assert set(g.channel) == {"CH1", "CH2"}
    assert set(df[df.channel.isin(["CH3", "CH4"])].band) == {"beta"}
    assert df[df.channel == "CH1"].lowpass_hz.eq(120).all()
    assert df[df.channel == "CH3"].lowpass_hz.isna().all()


def test_filters_read_per_clip(cfg, rng):
    a = _clip(rng, lowpass_hz=120)
    b = _clip(rng, lowpass_hz=120, reported_filters=FilterSettings(60, 4))
    assert "low_gamma" in set(clip_features(a, cfg, k=K_TEST)[0].band)
    assert set(clip_features(b, cfg, k=K_TEST)[0].band) == {"beta", "low_gamma_narrow"}


def test_unknown_lowpass_gets_rolloff_flag(cfg, rng):
    clip = _clip(rng, lowpass_hz=30, reported_filters=FilterSettings(None, 4))
    df, _ = clip_features(clip, cfg, k=K_TEST)
    assert df.rolloff_flag.all()
    assert df.rolloff_hz.notna().all() and (df.rolloff_hz < 45).all()
    assert df.qc_flags.str.contains("rolloff_below_45").all()
    assert df.qc_flags.str.contains("filters_unknown").all()
    assert not df.qc_flags.str.contains("settings_unknown").any()  # that name is the epoch flag


def test_known_lowpass_no_rolloff_flag(cfg, rng):
    df, _ = clip_features(_clip(rng, lowpass_hz=30), cfg, k=K_TEST)
    assert not df.rolloff_flag.any()
    assert (df.qc_flags == "").all()


def test_burst_rate_matches_count(cfg, rng):
    df, _ = clip_features(_clip(rng, exponent=1.0), cfg, k=K_TEST)
    assert np.allclose(df.burst_rate_per_s, df.burst_count / df.usable_s)
    assert (df.usable_s > 0).all() and (df.usable_s <= df.unmasked_s + 1e-9).all()
    empty = df[df.burst_count == 0]
    for c in ("dur_mean_s", "dur_median_s", "amp_rel_mean", "peak_freq_mean_hz"):
        assert empty[c].isna().all()
    assert (empty.burst_rate_per_s == 0).all()


def test_per_band_k_dict(cfg, rng):
    clip = _clip(rng)
    k = {"beta": 5.5, "low_gamma": 6.0, "low_gamma_narrow": 5.25}
    df, _ = clip_features(clip, cfg, k=k)
    assert len(df) == 8


def test_pre_trigger_segment(cfg, rng):
    clip = _clip(rng, dur_s=90)
    snap = dict(cfg["qc"])
    df, drops = clip_features(clip, cfg, k=K_TEST, segment=(0, 30))
    assert len(df) and (df.usable_s <= 30).all() and (df.unmasked_s <= 30 + 1e-9).all()
    assert cfg["qc"] == snap  # caller's cfg not mutated


def test_all_masked_channel_dropped_run_continues(cfg, rng):
    clip = _clip(rng)
    clip.data[1] = 0.0                       # flat
    clip.data[2, :] = np.where(np.arange(clip.data.shape[1]) < 250 * 10, clip.data[2], 0.0)  # mostly flat
    df, drops = clip_features(clip, cfg, k=K_TEST)
    assert {d["channel"] for d in drops} >= {"CH2"}
    assert [d for d in drops if d["channel"] == "CH2"][0]["reason"] == "flat_signal"
    assert set(d["clip_id"] for d in drops) == {clip.clip_id}
    assert not set(df.channel) & {d["channel"] for d in drops}
    assert {"CH1", "CH4"} <= set(df.channel)


def test_segment_min_length_is_fraction_of_segment(cfg, rng):
    clip = _clip(rng, dur_s=90)
    df, drops = clip_features(clip, cfg, k=K_TEST, segment=(0, 20))  # 20 s < qc.min_usable_s
    assert len(df) > 0 and drops == []


def test_night_and_metadata(cfg, rng):
    clip = _clip(rng, timestamp=pd.Timestamp("2026-05-04 02:00", tz="America/New_York"))
    df, _ = clip_features(clip, cfg, k=K_TEST)
    assert df.night.all()
    assert (df.patient == clip.patient).all() and (df.trigger == "scheduled").all()


def test_build_feature_table_writes_files(cfg, tmp_path):
    src = SyntheticSource(2, 2, seed=3, dur_s=40)
    df = build_feature_table(src, cfg, K_TEST, tmp_path)
    for name in ("features.parquet", "features.csv", "exclusions.csv", "run_record_features.json"):
        assert (tmp_path / name).exists()
    back = pd.read_parquet(tmp_path / "features.parquet")
    assert len(back) == len(df) > 0
    assert list(pd.read_csv(tmp_path / "exclusions.csv").columns) == ["patient", "clip_id", "channel", "reason"]
    assert not any("SYN" in p.name for p in tmp_path.iterdir())


# ----------------------------------------------------------------- final review m5, m6

def test_band_edges_recorded(cfg, rng):
    clip = _clip(rng, lowpass_hz=60, reported_filters=FilterSettings(60, 12))
    df, _ = clip_features(clip, cfg, k=K_TEST)
    edges = df.drop_duplicates("band").set_index("band")[["band_lo_hz", "band_hi_hz"]]
    assert tuple(edges.loc["beta"]) == (14, 30)
    assert tuple(edges.loc["low_gamma_narrow"]) == (30, 50)


def test_sampling_rate_mismatch_refused(cfg, rng):
    from rnsbursts.features import SamplingRateError

    clip = dataclasses.replace(_clip(rng), fs=256.0)
    with pytest.raises(SamplingRateError, match=r"fs 256.*config fs 250"):
        clip_features(clip, cfg, k=K_TEST)
