import dataclasses

import numpy as np
import scipy.signal
import pandas as pd
import pytest

from rnsbursts.bandwidth import coupling_allowed, usable_range
from rnsbursts.coupling import coupling_table, cross_pac, local_pac
from rnsbursts.io.synthetic import SyntheticSource, make_clip
from rnsbursts.types import ChannelInfo, Clip, FilterSettings

FS = 250.0


def _noise(seed, dur_s=60, lp=90, exponent=1.5):
    clip, _ = make_clip(np.random.default_rng(seed), exponent=exponent, lowpass_hz=lp,
                        dur_s=dur_s, n_channels=1)
    return clip.data[0]


def _bandpass(x, lo, hi):
    sos = scipy.signal.butter(3, [lo, hi], btype="bandpass", fs=FS, output="sos")
    return scipy.signal.sosfiltfilt(sos, x)


def _planted(seed, dur_s=60, phase_hz=(12, 18), amp_hz=(34, 46)):
    """Returns (phase_signal, amp_signal): a wandering 12-18 Hz rhythm and 34-46 Hz activity whose
    amplitude is locked to that rhythm's phase, each on top of 1/f noise. The phase wanders
    (band-passed noise, not a pure sine), so shifting one signal against the other destroys the
    coupling, as with real data."""
    rng = np.random.default_rng(seed)
    n = int(dur_s * FS)
    rhythm = _bandpass(rng.standard_normal(n), *phase_hz)
    rhythm /= rhythm.std()
    phi = np.angle(scipy.signal.hilbert(rhythm))
    carrier = _bandpass(rng.standard_normal(n), *amp_hz)
    carrier /= carrier.std()
    base_p, base_a = _noise(seed, dur_s), _noise(seed + 1, dur_s)
    high = carrier * (1 + np.cos(phi)) * 0.5 * base_a.std()
    return base_p + 0.5 * base_p.std() * rhythm, base_a + high, rhythm, high


def _coupled(seed, dur_s=60):
    xp, xa, _, high = _planted(seed, dur_s)
    return xp + high  # one channel carrying both the rhythm and the locked fast activity


def test_detects_planted_coupling():
    fs = FilterSettings(90, 4)
    mode = coupling_allowed(fs)
    assert mode == "beta_lowgamma"
    x = _coupled(1)
    res = local_pac(x, np.zeros(x.size, bool), FS, mode, n_surrogates=50, seed=0,
                    f_high=usable_range(fs, {"rns": {"default_lowpass": 90, "default_highpass": 4},
                                             "bands": {"gamma_cap_hz": 115}})[1])
    assert res["mode"] == "beta_lowgamma" and res["status"] == "ok"
    assert res["phase_band"] == (13, 30) and res["amp_band"] == (30, 80)
    assert res["p_surrogate"] < 0.05
    assert res["mi_peak"] >= res["mi"] > 0
    assert 13 <= res["peak_phase_hz"] <= 30 and 30 <= res["peak_amp_hz"] <= 80


@pytest.mark.slow
def test_no_coupling_on_noise():
    # Under no coupling each clip is significant with probability ~0.05, so "at most 3 of 20
    # significant" is the binomial bound: P(X >= 4 | n=20, p=0.05) ~ 0.016.
    n_sig = 0
    for seed in range(20):
        x = _noise(100 + seed)
        res = local_pac(x, np.zeros(x.size, bool), FS, "beta_lowgamma", n_surrogates=40,
                        seed=seed, f_high=80)
        n_sig += res["p_surrogate"] <= 0.05
    assert n_sig <= 3, f"{n_sig} of 20 noise seeds were significant"


def test_off_mode_computes_nothing():
    x = _noise(2)
    assert local_pac(x, np.zeros(x.size, bool), FS, "off") == {"mode": "off"}


def test_bands_chan_80_100():
    x = _noise(3, lp=None)
    res = local_pac(x, np.zeros(x.size, bool), FS, "chan_80_100", n_surrogates=3, seed=0)
    assert res["phase_band"] == (5, 25) and res["amp_band"] == (80, 100)


def test_amp_band_never_beyond_f_high():
    x = _noise(4)
    res = local_pac(x, np.zeros(x.size, bool), FS, "beta_lowgamma", n_surrogates=3, f_high=51)
    assert res["amp_band"] == (30, 50)  # 2 Hz grid stops at the last point <= f_high


def test_too_short_after_masking():
    x = _noise(5)
    mask = np.zeros(x.size, bool)
    mask[::int(20 * FS)] = True  # runs of at most 20 s
    assert local_pac(x, mask, FS, "beta_lowgamma", n_surrogates=3, f_high=50) == {
        "mode": "beta_lowgamma", "status": "too_short"}


def test_longest_unmasked_segment_is_used():
    x = _noise(6, dur_s=90)
    mask = np.zeros(x.size, bool)
    mask[int(10 * FS):int(20 * FS)] = True  # leaves 10 s + 70 s
    res = local_pac(x, mask, FS, "beta_lowgamma", n_surrogates=3, f_high=50)
    assert res["status"] == "ok" and res["segment_s"] == pytest.approx(70.0)


def test_deterministic_given_seed():
    x = _coupled(7)
    m = np.zeros(x.size, bool)
    a = local_pac(x, m, FS, "beta_lowgamma", n_surrogates=10, seed=3, f_high=50)
    b = local_pac(x, m, FS, "beta_lowgamma", n_surrogates=10, seed=3, f_high=50)
    assert a == b


def test_cross_pac_detects_planted_and_is_directional():
    xp, xa, _, _ = _planted(8)
    m = np.zeros(xp.size, bool)
    res = cross_pac(xp, xa, m, FS, "beta_lowgamma", n_surrogates=50, seed=0, f_high=80)
    assert res["p_surrogate"] < 0.05
    rev = cross_pac(xa, xp, m, FS, "beta_lowgamma", n_surrogates=50, seed=0, f_high=80)
    assert rev["mi"] < res["mi"]


def test_p_value_formula_bounds():
    x = _noise(10)
    res = local_pac(x, np.zeros(x.size, bool), FS, "beta_lowgamma", n_surrogates=9, f_high=50)
    assert 1 / 10 <= res["p_surrogate"] <= 1.0
    assert (res["p_surrogate"] * 10) == pytest.approx(round(res["p_surrogate"] * 10))


def _cfg(cfg, n=3, min_seg=30):
    return {**cfg, "coupling": {**cfg["coupling"], "n_surrogates": n, "min_segment_s": min_seg}}


def test_gate_respected(cfg, tmp_path):
    src = SyntheticSource(1, 3, seed=0, lowpass_hz=30, dur_s=40, frac_long_episode=0.0)
    df = coupling_table(src, _cfg(cfg), tmp_path)
    assert len(df) == 3 * 4
    assert (df["mode"] == "off").all() and (df["status"] == "gated").all()
    assert df[["mi", "mi_peak", "p_surrogate"]].isna().all().all()
    assert (tmp_path / "coupling.csv").exists()
    assert (tmp_path / "run_record_coupling.json").exists()


def test_unknown_lowpass_is_off(cfg, tmp_path):
    src = SyntheticSource(1, 2, seed=1, lowpass_hz=None, dur_s=40, frac_long_episode=0.0)
    df = coupling_table(src, _cfg(cfg), tmp_path)
    assert (df["mode"] == "off").all() and df["lowpass_hz"].isna().all()


def test_table_modes_scheduled_only_and_columns(cfg, tmp_path):
    src = SyntheticSource(2, 4, seed=2, lowpass_hz=[90, 60], dur_s=40, frac_long_episode=0.25)
    df = coupling_table(src, _cfg(cfg), tmp_path)
    assert list(df.columns[:13]) == ["patient", "clip_id", "timestamp", "kind", "channel",
                                     "lowpass_hz", "mode", "status", "phase_band", "amp_band",
                                     "mi", "mi_peak", "p_surrogate"]
    sched = {c.clip_id for c in src.clips() if c.trigger == "scheduled"}
    assert set(df["clip_id"]) == sched
    assert (df.loc[df.lowpass_hz == 90, "mode"] == "beta_lowgamma").all()
    assert (df.loc[df.lowpass_hz == 60, "mode"] == "beta_lowgamma").all()
    assert (df.loc[df.lowpass_hz == 60, "amp_band"] == "30-50").all()
    assert (df.loc[df.lowpass_hz == 90, "amp_band"] == "30-80").all()
    assert (df["status"] == "ok").all()  # 40 s clips hold a 30 s unmasked segment


class _Src:
    def __init__(self, clip):
        self.clip = clip

    def clips(self):
        yield self.clip

    def events(self):
        return None

    def seizure_labels(self):
        return None

    def programming(self):
        return None


def test_cross_rows_only_for_known_different_locations(cfg, tmp_path):
    clip, _ = make_clip(np.random.default_rng(0), exponent=1.5, lowpass_hz=90, dur_s=40,
                        n_channels=4)
    locs = ["thalamic", "hippocampal", "unknown", "thalamic"]
    clip.channels = [ChannelInfo(f"CH{i + 1}", loc, FilterSettings(90, 4)) for i, loc in enumerate(locs)]
    df = coupling_table(_Src(clip), _cfg(cfg), tmp_path)
    cross = df[df.kind == "cross"]
    assert set(cross.channel) == {"CH1→CH2", "CH2→CH1", "CH2→CH4", "CH4→CH2"}
    assert len(df[df.kind == "local"]) == 4
    assert (cross["mode"] == "beta_lowgamma").all()


def test_cross_pair_off_if_either_channel_gated(cfg, tmp_path):
    clip, _ = make_clip(np.random.default_rng(0), exponent=1.5, lowpass_hz=90, dur_s=40, n_channels=2)
    clip.channels = [ChannelInfo("A", "thalamic", FilterSettings(90, 4)),
                     ChannelInfo("B", "hippocampal", FilterSettings(30, 4))]
    df = coupling_table(_Src(clip), _cfg(cfg), tmp_path)
    assert (df[df.kind == "cross"]["mode"] == "off").all()
    assert (df[df.kind == "cross"]["status"] == "gated").all()


def test_flat_channel_does_not_raise(cfg, tmp_path):
    clip, _ = make_clip(np.random.default_rng(0), exponent=1.5, lowpass_hz=90, dur_s=40, n_channels=2)
    clip.data[1] = 0.0
    df = coupling_table(_Src(clip), _cfg(cfg), tmp_path)
    row = df[(df.kind == "local") & (df.channel == "CH2")].iloc[0]
    assert row.status == "flat_signal" and np.isnan(row.mi)


def test_clip_selection_count_evenness_determinism():
    from rnsbursts.coupling import select_clips

    t0 = pd.Timestamp("2026-05-01", tz="America/New_York")
    keys = [("A", t0 + pd.Timedelta(hours=i), f"A{i:03d}") for i in range(95)][::-1]  # unsorted
    keys += [("B", t0 + pd.Timedelta(hours=i), f"B{i:03d}") for i in range(7)]
    chosen, counts = select_clips(keys, 20)
    assert counts == {"A": {"n_clips_available": 95, "n_clips_used": 20},
                      "B": {"n_clips_available": 7, "n_clips_used": 7}}
    a = sorted(int(cid[1:]) for patient, cid in chosen if patient == "A")
    assert len(a) == 20 and a[0] == 0 and a[-1] == 94
    gaps = np.diff(a)
    assert gaps.max() - gaps.min() <= 1  # evenly spread
    assert sum(patient == "B" for patient, _ in chosen) == 7
    assert select_clips(list(reversed(keys)), 20)[0] == chosen


def test_table_respects_max_clips_and_records_counts(cfg, tmp_path):
    import json

    src = SyntheticSource(1, 5, seed=4, lowpass_hz=30, dur_s=40, frac_long_episode=0.0)
    c = _cfg(cfg)
    c["coupling"]["max_clips_per_patient"] = 2
    df = coupling_table(src, c, tmp_path)
    assert df["clip_id"].nunique() == 2
    rec = json.loads((tmp_path / "run_record_coupling.json").read_text())
    assert rec["clips_per_patient"]["SYN000"] == {"n_clips_available": 5, "n_clips_used": 2}


class _ListSource:
    def __init__(self, clips):
        self._clips = clips

    def clips(self):
        yield from self._clips

    def events(self):
        return None

    def seizure_labels(self):
        return None

    def programming(self):
        return None


def test_selection_keyed_on_patient_and_clip_id(cfg, tmp_path):
    """Clip ids repeat across patients (per-patient numbering): selection must not leak.

    A's earliest clip is "c0", B's earliest is "c2"; with 1 clip per patient the buggy clip-id-only
    filter would let both "c0" and "c2" through for each patient (4 clips instead of 2)."""
    t0 = pd.Timestamp("2026-05-04 12:00", tz="America/New_York")
    clips = []
    for patient, order in (("A", ["c0", "c1", "c2"]), ("B", ["c2", "c1", "c0"])):
        for i, cid in enumerate(order):
            clip, _ = make_clip(np.random.default_rng(i), exponent=1.5, lowpass_hz=30, dur_s=40,
                                n_channels=1, patient=patient, clip_id=cid,
                                timestamp=t0 + pd.Timedelta(hours=i))
            clips.append(clip)
    c = _cfg(cfg)
    c["coupling"]["max_clips_per_patient"] = 1
    df = coupling_table(_ListSource(clips), c, tmp_path)
    assert sorted(zip(df["patient"], df["clip_id"])) == [("A", "c0"), ("B", "c2")]


# ----------------------------------------------------------------- final review I6

def test_phase_rows_below_f_low_dropped():
    x = _noise(11)
    m = np.zeros(x.size, bool)
    res = local_pac(x, m, FS, "beta_lowgamma", n_surrogates=0, f_low=14, f_high=50)
    assert res["status"] == "ok" and res["phase_band"] == (14, 30) and res["amp_band"] == (30, 50)
    assert res["peak_phase_hz"] >= 14
    res = local_pac(x, m, FS, "chan_80_100", n_surrogates=0, f_low=10, f_high=110)
    assert res["phase_band"] == (10, 25) and res["amp_band"] == (80, 100)


def test_amp_rows_above_f_high_dropped_in_every_mode():
    x = _noise(12)
    res = local_pac(x, np.zeros(x.size, bool), FS, "chan_80_100", n_surrogates=0, f_high=95)
    assert res["amp_band"] == (80, 94)


def test_fewer_than_two_phase_rows_is_gated():
    x = _noise(13)
    res = local_pac(x, np.zeros(x.size, bool), FS, "beta_lowgamma", n_surrogates=0, f_low=14,
                    f_high=50, phase_step=12)  # grid 13, 25 -> only 25 is >= 14
    assert res == {"mode": "off", "status": "gated", "gate_reason": "fewer_than_2_phase_rows_in_range"}


def test_table_clips_phase_band_to_channel_f_low(cfg, tmp_path):
    src = SyntheticSource(1, 2, seed=5, lowpass_hz=90, highpass_hz=12, dur_s=40, frac_long_episode=0.0)
    df = coupling_table(src, _cfg(cfg), tmp_path)
    assert (df["status"] == "ok").all() and (df["phase_band"] == "14-30").all()
    assert (df["f_low"] == 14).all() and (df["f_high"] == 80).all() and (df["highpass_hz"] == 12).all()


def test_cross_rows_record_both_channels_settings(cfg, tmp_path):
    clip, _ = make_clip(np.random.default_rng(0), exponent=1.5, lowpass_hz=90, dur_s=40, n_channels=2)
    clip.channels = [ChannelInfo("A", "thalamic", FilterSettings(90, 4)),
                     ChannelInfo("B", "hippocampal", FilterSettings(60, 12))]
    df = coupling_table(_Src(clip), _cfg(cfg), tmp_path).set_index("channel")
    for col in ("highpass_hz", "f_low", "f_high", "phase_lowpass_hz", "phase_highpass_hz",
                "amp_lowpass_hz", "amp_highpass_hz", "gate_reason"):
        assert col in df.columns
    ab, ba = df.loc["A→B"], df.loc["B→A"]
    assert (ab.phase_lowpass_hz, ab.phase_highpass_hz, ab.amp_lowpass_hz, ab.amp_highpass_hz) == (90, 4, 60, 12)
    assert (ba.phase_lowpass_hz, ba.phase_highpass_hz, ba.amp_lowpass_hz, ba.amp_highpass_hz) == (60, 12, 90, 4)
    assert (ab.lowpass_hz, ab.highpass_hz, ab.f_low, ab.f_high) == (60, 12, 14, 50)
    assert ab.phase_band == "14-30" and ab.amp_band == "30-50"
    assert (df.loc["A", "f_low"], df.loc["A", "f_high"], df.loc["B", "f_low"]) == (6, 80, 14)


def test_gate_reason_recorded(cfg, tmp_path):
    clip, _ = make_clip(np.random.default_rng(0), exponent=1.5, lowpass_hz=90, dur_s=40, n_channels=3)
    clip.channels = [ChannelInfo("A", "thalamic", FilterSettings(90, 4)),
                     ChannelInfo("B", "hippocampal", FilterSettings(30, 4)),
                     ChannelInfo("C", "other_cortical", FilterSettings(None, 4))]
    df = coupling_table(_Src(clip), _cfg(cfg), tmp_path).set_index("channel")
    assert df.loc["B", "gate_reason"] == "lowpass_below_60_hz"
    assert df.loc["C", "gate_reason"] == "lowpass_unknown"
    assert df.loc["A→B", "gate_reason"] == "channel_gated"
    assert pd.isna(df.loc["A", "gate_reason"])


def test_table_uses_only_the_kept_clip_set(cfg, tmp_path):
    src = SyntheticSource(2, 4, seed=6, lowpass_hz=30, dur_s=40, frac_long_episode=0.0)
    ids = [(c.patient, c.clip_id) for c in src.clips()]
    keep = {ids[1], ids[6]}
    df = coupling_table(src, _cfg(cfg), tmp_path, keep_clips=keep)
    assert set(zip(df["patient"], df["clip_id"])) == keep


def test_mean_comodulogram_saved_per_mode_and_lowpass(cfg, tmp_path, caplog):
    from rnsbursts.coupling import load_comod

    src = SyntheticSource(2, 2, seed=7, lowpass_hz=[90, 60], highpass_hz=[4, 12], dur_s=40,
                          frac_long_episode=0.0, n_channels=1)
    with caplog.at_level("INFO", logger="rnsbursts"):
        df = coupling_table(src, _cfg(cfg), tmp_path)
    comod = load_comod(tmp_path / "coupling_comod.npz")
    assert set(comod) == {("beta_lowgamma", 90.0), ("beta_lowgamma", 60.0)}
    c90, c60 = comod[("beta_lowgamma", 90.0)], comod[("beta_lowgamma", 60.0)]
    assert c90["phase_hz"][0] == 13 and c90["amp_hz"][-1] == 80 and c90["n_clips"] == 2
    assert c60["phase_hz"][0] == 14 and c60["amp_hz"][-1] == 50
    assert c90["comod"].shape == (c90["phase_hz"].size, c90["amp_hz"].size)
    rows = df[(df.kind == "local") & (df.lowpass_hz == 90)]
    assert np.nanmean(c90["comod"]) == pytest.approx(rows["mi"].mean())
    msgs = [r.getMessage() for r in caplog.records]
    assert "coupling: clip 1 of 4" in msgs and "coupling: clip 4 of 4" in msgs
    assert not any("SYN" in m for m in msgs)  # counts only, no keys or ids
