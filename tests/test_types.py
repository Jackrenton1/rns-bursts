import dataclasses

import numpy as np
import pandas as pd
import pytest

from rnsbursts.types import Burst, ChannelInfo, Clip, FilterSettings


def test_filter_settings_frozen_and_unknown_is_none():
    f = FilterSettings(lowpass_hz=None, highpass_hz=4)
    assert f.lowpass_hz is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        f.lowpass_hz = 90


def test_clip_holds_variable_channel_count():
    chans = [ChannelInfo(f"c{i}", "unknown", FilterSettings(90, 4)) for i in range(3)]
    clip = Clip("P1", "clip0", pd.Timestamp("2024-03-10 06:30"), "scheduled", 250.0,
                np.zeros((3, 500)), chans)
    assert clip.data.shape == (len(clip.channels), 500)


def test_burst_fields():
    b = Burst("c0", "beta", 1.0, 1.2, 20.0, 5.0)
    assert b.offset_s > b.onset_s and b.band == "beta"
