import numpy as np
import pandas as pd

from rnsbursts.io.synthetic import SyntheticSource
from rnsbursts.qc.periictal import (exclusion_audit, periictal_keep, seizure_times, tag_epochs)

TZ = "America/New_York"


def _clips(patient, stamps, trigger="scheduled"):
    return pd.DataFrame(dict(patient=patient, clip_id=[f"{patient}{i}" for i in range(len(stamps))],
                             timestamp=pd.DatetimeIndex(stamps).tz_localize(TZ) if pd.DatetimeIndex(stamps).tz is None
                             else pd.DatetimeIndex(stamps), trigger=trigger))


class _Src:
    def __init__(self, labels=None, events=None):
        self._l, self._e = labels, events

    def clips(self):
        return iter(())

    def events(self):
        return self._e

    def seizure_labels(self):
        return self._l

    def programming(self):
        return None


def test_seizure_source_priority():
    clips = _clips("P", ["2026-01-01 03:00", "2026-01-02 04:00"]).assign(trigger=["long_episode", "scheduled"])
    lab = pd.DataFrame(dict(patient=["P"], time=pd.to_datetime(["2026-01-05"]).tz_localize(TZ)))
    ev = pd.DataFrame(dict(patient=["P", "P"], time=pd.to_datetime(["2026-01-06", "2026-01-07"]).tz_localize(TZ),
                           kind=["long_episode", "other"]))
    s, src = seizure_times(_Src(labels=lab, events=ev), clips)
    assert src == {"P": "labels"} and len(s) == 1
    s, src = seizure_times(_Src(events=ev), clips)
    assert src == {"P": "event_log"} and len(s) == 1 and s.time.iloc[0] == ev.time.iloc[0]
    s, src = seizure_times(_Src(), clips)
    assert src == {"P": "stored_clips"} and len(s) == 1 and s.time.iloc[0] == clips.timestamp.iloc[0]
    assert list(s.columns) == ["patient", "time"]


def test_seizure_source_falls_back_per_patient():
    """Labels cover only P, the event log only Q: R falls back to its stored long-episode clips."""
    clips = pd.concat([
        _clips("P", ["2026-01-01 03:00", "2026-01-02 04:00"]),
        _clips("Q", ["2026-01-01 05:00", "2026-01-02 06:00"]),
        _clips("R", ["2026-01-01 07:00", "2026-01-02 08:00"]),
    ], ignore_index=True)
    clips["trigger"] = ["long_episode", "scheduled"] * 3
    lab = pd.DataFrame(dict(patient=["P"], time=pd.to_datetime(["2026-01-05"]).tz_localize(TZ)))
    ev = pd.DataFrame(dict(patient=["Q", "Q"], time=pd.to_datetime(["2026-01-06", "2026-01-07"]).tz_localize(TZ),
                           kind=["long_episode", "other"]))
    s, src = seizure_times(_Src(labels=lab, events=ev), clips)
    assert src == {"P": "labels", "Q": "event_log", "R": "stored_clips"}
    by = s.groupby("patient")["time"].apply(list).to_dict()
    assert by["P"] == [lab.time.iloc[0]] and by["Q"] == [ev.time.iloc[0]]
    assert by["R"] == [clips.timestamp.iloc[4]]
    assert list(s.columns) == ["patient", "time"]


def test_warns_when_long_episode_patient_has_no_seizures(caplog):
    """Q is in the event log (another kind only) and so takes it, but has a stored long-episode clip:
    zero seizure times is suspicious and is warned about (count only, no keys)."""
    clips = pd.concat([_clips("P", ["2026-01-01 03:00"]), _clips("Q", ["2026-01-01 05:00"])],
                      ignore_index=True).assign(trigger="long_episode")
    ev = pd.DataFrame(dict(patient=["P", "Q"], time=pd.to_datetime(["2026-01-06", "2026-01-07"]).tz_localize(TZ),
                           kind=["long_episode", "other"]))
    with caplog.at_level("WARNING", logger="rnsbursts"):
        s, src = seizure_times(_Src(events=ev), clips)
    assert src == {"P": "event_log", "Q": "event_log"} and set(s.patient) == {"P"}
    msgs = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(msgs) == 1 and "1 patient(s)" in msgs[0] and "long-episode" in msgs[0]
    assert "Q" not in msgs[0].replace("QC", "")


def test_no_warning_when_long_episode_patients_have_seizures(caplog):
    clips = _clips("P", ["2026-01-01 03:00"]).assign(trigger="long_episode")
    with caplog.at_level("WARNING", logger="rnsbursts"):
        seizure_times(_Src(), clips)
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_seizure_times_synthetic():
    src = SyntheticSource(n_patients=2, clips_per_patient=6, seed=0)
    clips = pd.DataFrame([dict(patient=c.patient, clip_id=c.clip_id, timestamp=c.timestamp, trigger=c.trigger)
                          for c in src.clips()])
    s, which = seizure_times(src, clips)
    assert which == {"SYN000": "labels", "SYN001": "labels"} and {"patient", "time"} <= set(s.columns)


def test_periictal_window():
    t = pd.Timestamp("2026-01-10 12:00", tz=TZ)
    stamps = ["2026-01-10 09:59", "2026-01-10 10:00", "2026-01-10 17:59", "2026-01-10 18:00", "2026-01-10 18:01"]
    clips = _clips("P", stamps)
    sz = pd.DataFrame(dict(patient=["P"], time=[t]))
    keep = periictal_keep(clips, sz, 2, 6)
    assert keep.tolist() == [True, False, False, True, True]   # [t-2h, t+6h) half-open
    other = _clips("Q", stamps)
    assert periictal_keep(other, sz, 2, 6).all()               # per patient
    assert periictal_keep(clips, sz.iloc[0:0], 2, 6).all()


def test_periictal_sensitivity_window():
    t = pd.Timestamp("2026-01-10 12:00", tz=TZ)
    clips = _clips("P", ["2026-01-10 10:30", "2026-01-10 11:30", "2026-01-10 13:30"])
    keep = periictal_keep(clips, pd.DataFrame(dict(patient=["P"], time=[t])), 1, 1)
    assert keep.tolist() == [True, False, True]


def _audit_frame(nd, nn, patient="P"):
    stamps = [f"2026-01-01 {9 + i % 8:02d}:00" for i in range(nd)] + [f"2026-01-01 {22 + i % 2:02d}:00" for i in range(nn)]
    return _clips(patient, pd.to_datetime(stamps))


def test_audit_flags():
    clips = _audit_frame(25, 25)
    keep = pd.Series(False, index=clips.index)
    keep.iloc[:10] = True
    keep.iloc[25:30] = True                      # 15 kept
    r = exclusion_audit(clips, keep).loc["P"]
    assert (r.stored_day, r.stored_night, r.kept_day, r.kept_night) == (25, 25, 10, 5)
    assert r.flag_low_n and not r.flag_ratio     # 2:1 is exactly 2-fold, not more

    clips = _audit_frame(50, 50)
    keep = pd.Series(False, index=clips.index)
    keep.iloc[:40] = True
    keep.iloc[50:60] = True                      # 40 day / 10 night
    r = exclusion_audit(clips, keep).loc["P"]
    assert not r.flag_low_n and r.flag_ratio


def test_audit_ratio_both_directions_and_zero():
    clips = _audit_frame(50, 50)
    keep = pd.Series(False, index=clips.index)
    keep.iloc[:10] = True
    keep.iloc[50:100] = True                     # 10 day / 50 night
    assert exclusion_audit(clips, keep).loc["P"].flag_ratio
    keep = pd.Series(False, index=clips.index)
    keep.iloc[:30] = True                        # zero night kept
    assert exclusion_audit(clips, keep).loc["P"].flag_ratio


def test_audit_counts_only_scheduled():
    clips = _audit_frame(30, 30)
    clips.loc[clips.index[:10], "trigger"] = "magnet"
    r = exclusion_audit(clips, pd.Series(True, index=clips.index)).loc["P"]
    assert r.stored_day == 20 and r.kept_day == 20 and r.stored_night == 30


def test_no_programming_keeps_last_six_months():
    stamps = pd.date_range("2025-06-15", "2026-01-15", freq="15D")
    clips = _clips("P", stamps)
    out = tag_epochs(clips, None, window_months=6)
    assert out.settings_unknown.all()
    assert out.timestamp.min() >= pd.Timestamp("2025-08-01", tz=TZ)
    assert out.timestamp.max() == clips.timestamp.max()
    assert set(out.epoch) <= {"2025-08", "2025-09", "2025-10", "2025-11", "2025-12", "2026-01"}
    assert out.stim_freq_hz.isna().all()
    other = tag_epochs(pd.concat([clips, _clips("Q", ["2025-01-01", "2025-02-01"])], ignore_index=True), None, 6)
    assert (other.patient == "Q").sum() == 2     # per-patient windows


def test_programming_epochs_assigned():
    clips = _clips("P", ["2026-01-05 10:00", "2026-02-05 10:00", "2026-05-05 10:00"])
    prog = pd.DataFrame(dict(patient=["P", "P"],
                             start=pd.to_datetime(["2026-01-01", "2026-02-01"]).tz_localize(TZ),
                             end=pd.to_datetime(["2026-02-01", "2026-03-01"]).tz_localize(TZ),
                             epoch=["E1", "E2"], stim_freq_hz=[100.0, 200.0]))
    out = tag_epochs(clips, prog)
    assert out.epoch.tolist()[:2] == ["E1", "E2"]
    assert out.stim_freq_hz.tolist()[:2] == [100.0, 200.0]
    assert out.settings_unknown.tolist() == [False, False, True]
    assert len(out) == 3


def test_programming_missing_patient_falls_back():
    stamps = pd.date_range("2025-06-15", "2026-01-15", freq="15D")
    a = _clips("A", stamps)
    b = _clips("B", ["2026-01-05 10:00", "2026-02-05 10:00", "2026-05-05 10:00"])
    prog = pd.DataFrame(dict(patient=["B", "B"],
                             start=pd.to_datetime(["2026-01-01", "2026-02-01"]).tz_localize(TZ),
                             end=pd.to_datetime(["2026-02-01", pd.NaT]).tz_localize(TZ),
                             epoch=["E1", "E2"], stim_freq_hz=[100.0, 200.0]))
    out = tag_epochs(pd.concat([a, b], ignore_index=True), prog, window_months=6)
    oa, ob = out[out.patient == "A"], out[out.patient == "B"]
    assert oa.settings_unknown.all() and oa.timestamp.min() >= pd.Timestamp("2025-08-01", tz=TZ)
    assert set(oa.epoch) <= {"2025-08", "2025-09", "2025-10", "2025-11", "2025-12", "2026-01"}
    assert len(ob) == 3                                        # programmed patient not windowed
    assert ob.epoch.tolist() == ["E1", "E2", "E2"]             # NaT end = open-ended
    assert ob.settings_unknown.tolist() == [False, False, False]


def test_programming_gap_is_unprogrammed():
    clips = _clips("P", ["2026-01-05 10:00", "2026-03-05 10:00"])
    prog = pd.DataFrame(dict(patient=["P"], start=pd.to_datetime(["2026-01-01"]).tz_localize(TZ),
                             end=pd.to_datetime(["2026-02-01"]).tz_localize(TZ),
                             epoch=["E1"], stim_freq_hz=[100.0]))
    out = tag_epochs(clips, prog)
    assert out.epoch.tolist() == ["E1", "unprogrammed"]
    assert out.settings_unknown.tolist() == [False, True]


def test_audit_zero_kept_period():
    # stored both sides, one side fully removed -> flagged
    clips = _audit_frame(10, 10)
    keep = pd.Series(False, index=clips.index)
    keep.iloc[:10] = True
    assert exclusion_audit(clips, keep).loc["P"].flag_ratio
    # one-sided stored (no night clips), all removed -> flagged
    clips = _audit_frame(10, 0)
    assert exclusion_audit(clips, pd.Series(False, index=clips.index)).loc["P"].flag_ratio
    # one-sided stored, all kept: nothing to compare -> not flagged
    clips = _audit_frame(10, 0)
    assert not exclusion_audit(clips, pd.Series(True, index=clips.index)).loc["P"].flag_ratio
    # zero stored night, kept day partial: not flagged
    keep = pd.Series(False, index=clips.index)
    keep.iloc[:5] = True
    assert not exclusion_audit(clips, keep).loc["P"].flag_ratio


def test_audit_timezone_and_day_hours():
    # naive UTC 12:00-13:00 = 07:00-08:00 EST -> day; UTC-hour bucketing would say day too, so use 02:00 UTC = 21:00 night
    stamps = pd.to_datetime(["2026-01-01 12:00"] * 3 + ["2026-01-02 02:00"] * 3)
    clips = pd.DataFrame(dict(patient="P", clip_id=range(6), timestamp=stamps, trigger="scheduled"))
    r = exclusion_audit(clips, pd.Series(True, index=clips.index)).loc["P"]
    assert (r.stored_day, r.stored_night) == (3, 3)
    r = exclusion_audit(clips, pd.Series(True, index=clips.index), day_hours=(8, 19)).loc["P"]
    assert (r.stored_day, r.stored_night) == (0, 6)            # 07:00 local now night


def test_audit_multi_patient():
    a, b = _audit_frame(30, 30, "A"), _audit_frame(8, 8, "B")
    clips = pd.concat([a, b], ignore_index=True)
    keep = pd.Series(True, index=clips.index)
    r = exclusion_audit(clips, keep)
    assert list(r.index) == ["A", "B"]
    assert not r.loc["A"].flag_low_n and r.loc["B"].flag_low_n
    assert r.loc["A"].stored_day == 30 and r.loc["B"].kept_night == 8


def test_stored_clips_seizure_drops_itself_and_neighbours():
    stamps = ["2026-01-10 09:00", "2026-01-10 11:00", "2026-01-10 12:00", "2026-01-10 17:00",
              "2026-01-10 19:00", "2026-01-12 12:00"]
    clips = _clips("P", stamps)
    clips.loc[2, "trigger"] = "long_episode"                   # the seizure clip, 12:00
    sz, which = seizure_times(_Src(), clips)
    assert which == {"P": "stored_clips"}
    keep = periictal_keep(clips, sz, 2, 6)
    assert keep.tolist() == [True, False, False, False, True, True]
