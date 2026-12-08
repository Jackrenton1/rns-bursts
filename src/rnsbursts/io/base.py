"""The ClipSource protocol: anything that yields RNS clips plus optional side tables.

Timestamp contract (clip timestamps and every time column of the side tables): values should be
timezone-aware ``pd.Timestamp``s; the pipeline converts them to the configured local timezone
before any day/night or clock-hour assignment. A source whose export stores naive (zone-less)
times must declare their zone in ``naive_timestamp_tz`` (e.g. ``"America/New_York"`` for local
wall-clock times, ``"UTC"`` for UTC); `rnsbursts run` then localises them to that zone
(``LocalisedSource``). A non-synthetic source with naive times and no declared zone is refused,
never silently read as UTC. The synthetic source is exempt (its times are aware).
"""
from __future__ import annotations

from typing import Iterator, Protocol, runtime_checkable

import pandas as pd

from rnsbursts.types import Clip

SIDE_TIME_COLUMNS = {"events": ("time",), "seizure_labels": ("time",),
                     "programming": ("start", "end")}


@runtime_checkable
class ClipSource(Protocol):
    naive_timestamp_tz: str | None = None
    """Zone of the source's naive timestamps (IANA name), or None if all its times are aware.
    Optional: a source without the attribute counts as None."""

    def clips(self) -> Iterator[Clip]:
        """Yield clips (any trigger type)."""

    def events(self) -> pd.DataFrame | None:
        """Event log with columns ``patient, time, kind``, or None."""

    def seizure_labels(self) -> pd.DataFrame | None:
        """Seizure times with columns ``patient, time``, or None."""

    def programming(self) -> pd.DataFrame | None:
        """Programming epochs with columns ``patient, start, end, epoch, stim_freq_hz``, or None."""


def is_naive(value) -> bool:
    """True for a non-missing time value without a timezone."""
    if value is None:
        return False
    try:
        ts = pd.Timestamp(value)
    except (TypeError, ValueError):
        return False
    return not pd.isna(ts) and ts.tzinfo is None


def localise(value, tz: str):
    """``value`` localised to ``tz`` if naive (ambiguous fall-back times read as standard time,
    nonexistent spring-forward times shifted forward); aware and missing values unchanged."""
    if not is_naive(value):
        return value
    return pd.Timestamp(value).tz_localize(tz, ambiguous=False, nonexistent="shift_forward")


def localise_series(s: pd.Series, tz: str) -> pd.Series:
    out = s.map(lambda v: localise(v, tz))
    try:
        return pd.to_datetime(out)
    except (TypeError, ValueError):  # mixed zones stay object
        return out


class LocalisedSource:
    """Wraps a source whose naive times are in ``tz``: yields clips and side tables with those
    times localised to ``tz`` (aware times untouched)."""

    naive_timestamp_tz = None  # every time it yields is aware

    def __init__(self, source: ClipSource, tz: str):
        self.source, self.tz = source, tz

    def clips(self) -> Iterator[Clip]:
        from dataclasses import replace

        for c in self.source.clips():
            yield replace(c, timestamp=localise(c.timestamp, self.tz)) if is_naive(c.timestamp) else c

    def _table(self, name: str) -> pd.DataFrame | None:
        df = getattr(self.source, name)()
        if df is None:
            return None
        df = df.copy()
        for col in SIDE_TIME_COLUMNS[name]:
            if col in df:
                df[col] = localise_series(df[col], self.tz)
        return df

    def events(self) -> pd.DataFrame | None:
        return self._table("events")

    def seizure_labels(self) -> pd.DataFrame | None:
        return self._table("seizure_labels")

    def programming(self) -> pd.DataFrame | None:
        return self._table("programming")
