"""Core data types shared across the pipeline."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FilterSettings:
    """RNS hardware filter settings in Hz; None means unknown (never guessed)."""

    lowpass_hz: float | None
    highpass_hz: float | None


@dataclass
class ChannelInfo:
    label: str
    location: Literal["thalamic", "hippocampal", "other_cortical", "unknown"]
    filters: FilterSettings


@dataclass
class Clip:
    patient: str
    clip_id: str
    timestamp: pd.Timestamp
    """Clip start. Should be timezone-aware; the pipeline converts it to the configured local zone
    before day/night assignment. A naive value is accepted only from a source that declares the
    zone (``ClipSource.naive_timestamp_tz``; see ``rnsbursts.io.base``), or from the synthetic
    source and direct library calls, where naive means UTC."""
    trigger: Literal["scheduled", "long_episode", "saturation", "magnet", "other"]
    fs: float
    data: np.ndarray  # (n_channels, n_samples), microvolts
    channels: list[ChannelInfo]


@dataclass
class Burst:
    channel: str
    band: str
    onset_s: float
    offset_s: float
    peak_freq_hz: float
    peak_rel_amp: float
