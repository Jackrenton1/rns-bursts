"""Local time conversion and day/night assignment.

Defaults of the keyword parameters equal ``config/default.yaml`` (guarded by a test);
production callers should pass the config values.
"""
from __future__ import annotations

from typing import Literal

import pandas as pd

TZ = "America/New_York"
DAY_HOURS = (7, 19)


def to_local(ts: pd.Series, tz: str = TZ, assume_utc_if_naive: bool = True) -> pd.Series:
    """Convert timestamps to ``tz``. Naive values are taken as UTC (unless told otherwise,
    in which case they are read as already local); aware values are converted."""
    ts = pd.to_datetime(ts)
    if ts.dt.tz is None:
        return ts.dt.tz_localize("UTC" if assume_utc_if_naive else tz, ambiguous="NaT",
                                 nonexistent="shift_forward").dt.tz_convert(tz)
    return ts.dt.tz_convert(tz)


def is_night(ts: pd.Series, tz: str = TZ, day_hours: tuple[int, int] = DAY_HOURS) -> pd.Series:
    """True for local hour >= day_hours[1] or < day_hours[0]. ``ts`` is converted with
    ``to_local`` first (naive = UTC, aware = tz_convert)."""
    h = to_local(ts, tz).dt.hour
    return (h >= day_hours[1]) | (h < day_hours[0])


def time_design(sched: pd.DataFrame, tz: str = TZ, day_hours: tuple[int, int] = DAY_HOURS,
                min_distinct_hours: int = 4, min_clips_per_period: int = 5
                ) -> dict[str, Literal["day_night", "slot"]]:
    """Per patient: ``day_night`` if scheduled clips cover >= ``min_distinct_hours`` distinct
    local clock hours and >= ``min_clips_per_period`` clips in each of day and night, else
    ``slot``. Non-scheduled clips are ignored."""
    s = sched[sched["trigger"] == "scheduled"]
    out: dict[str, Literal["day_night", "slot"]] = {}
    for patient in sched["patient"].unique():
        g = s[s["patient"] == patient]
        local = to_local(g["timestamp"], tz)
        night = is_night(g["timestamp"], tz, day_hours)
        ok = (local.dt.hour.nunique() >= min_distinct_hours
              and int(night.sum()) >= min_clips_per_period
              and int((~night).sum()) >= min_clips_per_period)
        out[patient] = "day_night" if ok else "slot"
    return out
