"""The ClipSource protocol: anything that yields RNS clips plus optional side tables."""
from __future__ import annotations

from typing import Iterator, Protocol, runtime_checkable

import pandas as pd

from rnsbursts.types import Clip


@runtime_checkable
class ClipSource(Protocol):
    def clips(self) -> Iterator[Clip]:
        """Yield clips (any trigger type)."""

    def events(self) -> pd.DataFrame | None:
        """Event log with columns ``patient, time, kind``, or None."""

    def seizure_labels(self) -> pd.DataFrame | None:
        """Seizure times with columns ``patient, time``, or None."""

    def programming(self) -> pd.DataFrame | None:
        """Programming epochs with columns ``patient, start, end, epoch, stim_freq_hz``, or None."""
