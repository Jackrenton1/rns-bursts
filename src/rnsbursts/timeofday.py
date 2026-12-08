"""Local time conversion and day/night assignment."""
from __future__ import annotations

from typing import Literal

import pandas as pd

DAY_START_H = 7
DAY_END_H = 19
MIN_DISTINCT_HOURS = 4
MIN_CLIPS_PER_PERIOD = 5


def to_local(ts: pd.Series, tz: str, assume_utc_if_naive: bool = True) -> pd.Series:
    """Convert timestamps to ``tz``. Naive values are taken as UTC (unless told otherwise,
    in which case they are read as already local); aware values are converted."""
    ts = pd.to_datetime(ts)
    if ts.dt.tz is None:
        return ts.dt.tz_localize("UTC" if assume_utc_if_naive else tz, ambiguous="NaT",
                                 nonexistent="shift_forward").dt.tz_convert(tz)
    return ts.dt.tz_convert(tz)


def is_night(local_ts: pd.Series, day_hours: tuple[int, int] = (DAY_START_H, DAY_END_H)) -> pd.Series:
    """True for hour >= day_hours[1] or < day_hours[0] (local clock hour)."""
    h = pd.to_datetime(local_ts).dt.hour
    return (h >= day_hours[1]) | (h < day_hours[0])


def time_design(sched: pd.DataFrame) -> dict[str, Literal["day_night", "slot"]]:
    """Per patient: ``day_night`` if scheduled clips cover >= 4 distinct local clock hours and
    >= 5 clips in each of day and night, else ``slot``. Non-scheduled clips are ignored."""
    s = sched[sched["trigger"] == "scheduled"]
    out: dict[str, Literal["day_night", "slot"]] = {}
    for patient in sched["patient"].unique():
        g = s[s["patient"] == patient]
        night = is_night(g["timestamp"])
        n_hours = g["timestamp"].dt.hour.nunique()
        ok = n_hours >= MIN_DISTINCT_HOURS and int(night.sum()) >= MIN_CLIPS_PER_PERIOD \
            and int((~night).sum()) >= MIN_CLIPS_PER_PERIOD
        out[patient] = "day_night" if ok else "slot"
    return out
