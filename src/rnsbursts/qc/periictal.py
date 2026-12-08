"""Peri-ictal exclusion, programming epochs and the exclusion audit."""
from __future__ import annotations

import logging
from typing import Literal

import pandas as pd

from rnsbursts.io.base import ClipSource
from rnsbursts.timeofday import DAY_HOURS, TZ, is_night, to_local

log = logging.getLogger("rnsbursts")


def _utc(s: pd.Series) -> pd.Series:
    """Comparable instants: aware values to UTC, naive values read as UTC."""
    return pd.to_datetime(s, utc=True)


SeizureSource = Literal["labels", "event_log", "stored_clips"]


def seizure_times(source: ClipSource, clips: pd.DataFrame
                  ) -> tuple[pd.DataFrame, dict[str, SeizureSource]]:
    """Seizure times (``patient, time``) and the source used, chosen per patient.

    Priority: clinician labels, then event-log long episodes, then stored long-episode clips. A
    patient absent from a higher source (no row in the labels table; no row of any kind in the
    event log) falls back to the next one, so partial label coverage never leaves the other
    patients without seizure times. Patients are those of ``clips``. Returns ``(seizures,
    {patient: source})``. Logs a warning (count only, no keys) when patients with a stored
    long-episode clip end with zero seizure times (see the audit's ``flag_no_seizures``).
    """
    labels = source.seizure_labels()
    events = source.events()
    lab_p = set(labels["patient"]) if labels is not None else set()
    ev_p = set(events["patient"]) if events is not None else set()
    le = clips[clips["trigger"] == "long_episode"]
    parts, which = [], {}
    for patient in pd.unique(clips["patient"]):
        if patient in lab_p:
            which[patient] = "labels"
            parts.append(labels.loc[labels["patient"] == patient, ["patient", "time"]])
        elif patient in ev_p:
            which[patient] = "event_log"
            ev = events[(events["patient"] == patient) & (events["kind"] == "long_episode")]
            parts.append(ev[["patient", "time"]])
        else:
            which[patient] = "stored_clips"
            parts.append(le.loc[le["patient"] == patient, ["patient", "timestamp"]]
                         .rename(columns={"timestamp": "time"}))
    parts = [x for x in parts if len(x)]
    out = (pd.concat(parts, ignore_index=True) if parts
           else pd.DataFrame(columns=["patient", "time"]))
    missing = no_seizure_patients(clips, out)
    if missing:
        log.warning("%d patient(s) with stored long-episode clips have zero seizure times from "
                    "their seizure source; peri-ictal exclusion removes nothing for them (see "
                    "audit.csv flag_no_seizures and seizure_source)", len(missing))
    return out, which


def no_seizure_patients(clips: pd.DataFrame, seizures: pd.DataFrame) -> set:
    """Patients with at least one stored long-episode clip but no seizure time."""
    le = set(clips.loc[clips["trigger"] == "long_episode", "patient"])
    return le - set(seizures["patient"])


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


def _fallback_months(out: pd.DataFrame, rows: pd.Index, window_months: int, tz: str) -> pd.Index:
    """Calendar-month epochs for ``rows``; returns the index of rows inside each patient's
    last ``window_months`` calendar months (month of the last clip and the N-1 before)."""
    sub = out.loc[rows]
    local = to_local(sub["timestamp"], tz)
    out.loc[rows, "epoch"] = local.dt.strftime("%Y-%m")
    per = local.dt.tz_localize(None).dt.to_period("M")
    last = per.groupby(sub["patient"]).transform("max")
    return rows[(per > last - window_months).to_numpy()]


def tag_epochs(clips: pd.DataFrame, programming: pd.DataFrame | None, window_months: int = 6,
               tz: str = TZ) -> pd.DataFrame:
    """Add ``epoch``, ``stim_freq_hz``, ``settings_unknown``.

    Patients with programming rows: each clip takes the epoch whose ``[start, end)`` contains
    it (``end`` NaT = open-ended); clips in no epoch get epoch "unprogrammed" and
    ``settings_unknown=True``. Patients without programming rows (or no table at all): epoch is
    the local calendar month ("YYYY-MM"), ``settings_unknown`` True, and only the patient's last
    ``window_months`` calendar months are kept. ``clips`` must have a unique index.
    """
    out = clips.copy()
    out["epoch"] = pd.Series(pd.NA, index=out.index, dtype=object)
    out["stim_freq_hz"] = float("nan")
    out["settings_unknown"] = True
    if len(out) == 0:
        return out
    has_rows = out["patient"].isin(set(programming["patient"])) if programming is not None \
        else pd.Series(False, index=out.index)
    keep = pd.Series(True, index=out.index)
    fb = out.index[~has_rows.to_numpy()]
    if len(fb):
        keep.loc[fb] = False
        keep.loc[_fallback_months(out, fb, window_months, tz)] = True
    if programming is not None:
        ts = pd.to_datetime(out["timestamp"], utc=True)
        out.loc[has_rows, "epoch"] = "unprogrammed"
        for i in programming.index:
            t0, t1 = pd.to_datetime(programming.at[i, "start"], utc=True), pd.to_datetime(programming.at[i, "end"], utc=True)
            m = (out["patient"] == programming.at[i, "patient"])
            if not pd.isna(t0):
                m &= ts >= t0
            if not pd.isna(t1):
                m &= ts < t1
            out.loc[m, "epoch"] = programming.at[i, "epoch"]
            out.loc[m, "stim_freq_hz"] = programming.at[i, "stim_freq_hz"]
            out.loc[m, "settings_unknown"] = False
    return out[keep].copy()


def exclusion_audit(clips: pd.DataFrame, keep: pd.Series, min_kept: int = 20, max_fold: float = 2.0,
                    tz: str = TZ, day_hours: tuple[int, int] = DAY_HOURS) -> pd.DataFrame:
    """Per patient counts of scheduled clips stored and kept, by local day/night, with flags.

    ``flag_low_n``: kept scheduled < ``min_kept``. ``flag_ratio``: a period with stored clips
    has none kept, or (when both periods have stored and kept clips) kept day:night differs from
    stored day:night by more than ``max_fold`` in either direction. A period with no stored
    clips is not compared.
    """
    s = clips[clips["trigger"] == "scheduled"].copy()
    s["night"] = is_night(s["timestamp"], tz, day_hours)
    s["kept"] = keep.reindex(s.index).fillna(False).astype(bool)
    rows = {}
    for patient in clips["patient"].unique():
        g = s[s["patient"] == patient]
        sd, sn = int((~g["night"]).sum()), int(g["night"].sum())
        kd, kn = int((~g["night"] & g["kept"]).sum()), int((g["night"] & g["kept"]).sum())
        flag = (sd > 0 and kd == 0) or (sn > 0 and kn == 0)
        if not flag and sd > 0 and sn > 0:
            fold = (kd / kn) / (sd / sn)
            flag = bool(fold > max_fold or fold < 1.0 / max_fold)
        rows[patient] = dict(stored_day=sd, stored_night=sn, kept_day=kd, kept_night=kn,
                             flag_low_n=bool(kd + kn < min_kept), flag_ratio=bool(flag))
    df = pd.DataFrame.from_dict(rows, orient="index",
                                columns=["stored_day", "stored_night", "kept_day", "kept_night",
                                         "flag_low_n", "flag_ratio"])
    df.index.name = "patient"
    return df
