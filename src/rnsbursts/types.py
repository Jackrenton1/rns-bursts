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
