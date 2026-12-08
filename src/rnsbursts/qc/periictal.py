"""Peri-ictal exclusion, programming epochs and the exclusion audit."""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from rnsbursts.io.base import ClipSource
from rnsbursts.timeofday import is_night


def _utc(s: pd.Series) -> pd.Series:
    """Comparable instants: aware values to UTC, naive values read as UTC."""
    return pd.to_datetime(s, utc=True)


def seizure_times(source: ClipSource, clips: pd.DataFrame
                  ) -> tuple[pd.DataFrame, Literal["labels", "event_log", "stored_clips"]]:
    """Seizure times (``patient, time``), by priority: labels, event-log long episodes,
    stored long-episode clips."""
    labels = source.seizure_labels()
    if labels is not None:
        return labels[["patient", "time"]].reset_index(drop=True), "labels"
    events = source.events()
    if events is not None:
        ev = events[events["kind"] == "long_episode"]
        return ev[["patient", "time"]].reset_index(drop=True), "event_log"
    le = clips[clips["trigger"] == "long_episode"]
    return (le[["patient", "timestamp"]].rename(columns={"timestamp": "time"}).reset_index(drop=True),
            "stored_clips")


def periictal_keep(clips: pd.DataFrame, seizures: pd.DataFrame, before_h: float, after_h: float) -> pd.Series:
    """True = keep. A clip is dropped if in ``[t - before_h, t + after_h)`` of a seizure
    ``t`` of the same patient."""
    keep = pd.Series(True, index=clips.index)
    if len(seizures) == 0 or len(clips) == 0:
        return keep
    ts = _utc(clips["timestamp"])
    before, after = pd.Timedelta(hours=before_h), pd.Timedelta(hours=after_h)
    for patient, sz in seizures.groupby("patient"):
        idx = clips.index[clips["patient"] == patient]
        if len(idx) == 0:
            continue
        t = ts.loc[idx]
        drop = pd.Series(False, index=idx)
        for s in _utc(sz["time"]):
            drop |= (t >= s - before) & (t < s + after)
        keep.loc[idx] = ~drop
    return keep


def tag_epochs(clips: pd.DataFrame, programming: pd.DataFrame | None, window_months: int = 6) -> pd.DataFrame:
    """Add ``epoch``, ``stim_freq_hz``, ``settings_unknown``.

    With programming: each clip takes the epoch whose ``[start, end)`` contains it (clips in
    no epoch get ``settings_unknown=True``). Without: epoch is the calendar month ("YYYY-MM"),
    ``settings_unknown`` is True, and only each patient's last ``window_months`` calendar months
    (the month of the last clip and the ``window_months - 1`` before it) are kept.
    """
    out = clips.copy()
    out["epoch"] = pd.Series(pd.NA, index=out.index, dtype=object)
    out["stim_freq_hz"] = np.nan
    out["settings_unknown"] = True
    if programming is None:
        if len(out) == 0:
            return out
        month = out["timestamp"].dt.strftime("%Y-%m")
        per = out["timestamp"].dt.tz_localize(None).dt.to_period("M") \
            if out["timestamp"].dt.tz is not None else out["timestamp"].dt.to_period("M")
        last = per.groupby(out["patient"]).transform("max")
        keep = per > last - window_months
        out["epoch"] = month
        return out[keep].copy()
    ts = _utc(out["timestamp"])
    prog_t0, prog_t1 = _utc(programming["start"]), _utc(programming["end"])
    for i in programming.index:
        m = (out["patient"] == programming.at[i, "patient"]) & (ts >= prog_t0[i]) & (ts < prog_t1[i])
        out.loc[m, "epoch"] = programming.at[i, "epoch"]
        out.loc[m, "stim_freq_hz"] = programming.at[i, "stim_freq_hz"]
        out.loc[m, "settings_unknown"] = False
    return out


def exclusion_audit(clips: pd.DataFrame, keep: pd.Series, min_kept: int = 20, max_fold: float = 2.0) -> pd.DataFrame:
    """Per patient counts of scheduled clips stored and kept, by day/night, with flags.

    ``flag_low_n``: kept scheduled < ``min_kept``. ``flag_ratio``: kept day:night differs from
    stored day:night by more than ``max_fold`` in either direction, or a period with stored
    clips is left with none (when both periods have stored clips).
    """
    s = clips[clips["trigger"] == "scheduled"].copy()
    s["night"] = is_night(s["timestamp"])
    s["kept"] = keep.reindex(s.index).fillna(False).astype(bool)
    rows = {}
    for patient in clips["patient"].unique():
        g = s[s["patient"] == patient]
        sd, sn = int((~g["night"]).sum()), int(g["night"].sum())
        kd, kn = int((~g["night"] & g["kept"]).sum()), int((g["night"] & g["kept"]).sum())
        if sd > 0 and sn > 0:
            if kd == 0 or kn == 0:
                ratio_flag = True
            else:
                fold = (kd / kn) / (sd / sn)
                ratio_flag = bool(fold > max_fold or fold < 1.0 / max_fold)
        else:
            ratio_flag = False
        rows[patient] = dict(stored_day=sd, stored_night=sn, kept_day=kd, kept_night=kn,
                             flag_low_n=bool(kd + kn < min_kept), flag_ratio=ratio_flag)
    df = pd.DataFrame.from_dict(rows, orient="index",
                                columns=["stored_day", "stored_night", "kept_day", "kept_night",
                                         "flag_low_n", "flag_ratio"])
    df.index.name = "patient"
    return df
