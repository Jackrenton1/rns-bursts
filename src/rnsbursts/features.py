"""Per clip x channel x band burst feature table, plus a log of dropped channels."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .bandwidth import estimate_rolloff
from .bandwidth import usable_range
from .bursts import channel_bursts, clip_aperiodic, prepare_channel
from .config import detector_method
from .io.base import ClipSource
from .runrecord import write_run_record
from .timeofday import is_night
from .types import Clip

COLUMNS = ["patient", "clip_id", "timestamp", "night", "trigger", "channel", "location",
           "lowpass_hz", "highpass_hz", "usable_s", "unmasked_s", "band", "band_lo_hz", "band_hi_hz",
           "burst_count",
           "burst_rate_per_s", "dur_mean_s", "dur_median_s", "amp_rel_mean", "peak_freq_mean_hz",
           "frac_time_in_burst", "band_power", "ap_exponent", "ap_offset", "rolloff_hz",
           "rolloff_flag", "qc_flags", "detector_method"]
DROP_COLUMNS = ["patient", "clip_id", "channel", "reason"]
_NAN = float("nan")


class SamplingRateError(ValueError):
    """A clip's sampling rate differs from the config's ``fs`` (k and the filters assume it)."""


def _nan_none(v):
    return _NAN if v is None else float(v)


def _rolloff_reference(prep, filters, cfg):
    """Aperiodic reference for roll-off detection: a refit over (f_low, ``bandwidth.rolloff_ref_hi_hz``).

    The channel fit spans the whole usable range, and when the low-pass is unknown that range runs
    to 80 Hz, so a real roll-off steepens the fit and hides itself (a true 30 Hz filter gave fitted
    exponents ~3.7 and no detection). Fitting only below the roll-off keeps the reference honest.
    """
    lo = usable_range(filters, cfg)[0]
    try:
        return clip_aperiodic(prep.welch_freqs, prep.welch_psd,
                              (lo, cfg["bandwidth"]["rolloff_ref_hi_hz"]), cfg)
    except ValueError:
        return prep.fit


def clip_features(clip: Clip, cfg: dict, k: float | dict[str, float],
                  segment: tuple[float, float] | None = None) -> tuple[pd.DataFrame, list[dict]]:
    """One row per channel x band of that channel's ``band_plan`` and one drop record per dropped
    channel (``patient, clip_id, channel, reason``; such channels get no feature rows).

    Filter settings are read from each channel's own metadata. ``k`` is the per-band mapping (or one
    scalar) passed straight to ``channel_bursts``.

    ``segment=(t0, t1)`` analyses only that window (seconds from clip start; data are sliced before
    ``prepare_channel``). For a segment the channel's minimum usable length is 0.8 x the segment
    length instead of ``qc.min_usable_s`` (applied on a copy of ``cfg``; the caller's is untouched).
    """
    fs = clip.fs
    if float(fs) != float(cfg["fs"]):
        raise SamplingRateError(
            f"clip sampling rate fs {fs:g} Hz differs from the config fs {cfg['fs']:g} Hz: the "
            f"calibrated k and the analysis assume the config rate; resample in the adapter or use "
            f"a config (calibrated and validated) for this rate")
    data = clip.data
    if segment is not None:
        t0, t1 = segment
        i0, i1 = max(0, int(round(t0 * fs))), min(data.shape[1], int(round(t1 * fs)))
        data = data[:, i0:i1]
        cfg = {**cfg, "qc": {**cfg["qc"], "min_usable_s": 0.8 * (i1 - i0) / fs}}
    night = bool(is_night(pd.Series([clip.timestamp]), tz=cfg["timezone"],
                          day_hours=tuple(cfg["day_hours"])).iloc[0])
    flag_hz = cfg["bandwidth"]["rolloff_flag_hz"]
    method = detector_method(cfg)
    rows, drops = [], []
    for x, ch in zip(data, clip.channels):
        prep = prepare_channel(x, fs, ch.filters, cfg)
        if prep.reason is not None:
            drops.append(dict(patient=clip.patient, clip_id=clip.clip_id, channel=ch.label,
                              reason=prep.reason))
            continue
        res = channel_bursts(prep, cfg, k, ch.label)
        rolloff = estimate_rolloff(prep.welch_freqs, prep.welch_psd,
                                   _rolloff_reference(prep, ch.filters, cfg).psd(prep.welch_freqs))
        unknown = ch.filters.lowpass_hz is None
        rflag = bool(unknown and rolloff is not None and rolloff < flag_hz)
        flags = []
        if unknown or ch.filters.highpass_hz is None:
            flags.append("filters_unknown")
        if rflag:
            flags.append(f"rolloff_below_{flag_hz:g}")
        unmasked_s = float(prep.mask.size - prep.mask.sum()) / fs
        for band, (bursts, valid_s) in res.items():
            lo, hi = prep.bands[band]
            sel = (prep.welch_freqs >= lo) & (prep.welch_freqs <= hi)
            n = len(bursts)
            dur = np.array([b.offset_s - b.onset_s for b in bursts])
            rows.append(dict(
                patient=clip.patient, clip_id=clip.clip_id, timestamp=clip.timestamp, night=night,
                trigger=clip.trigger, channel=ch.label, location=ch.location,
                lowpass_hz=_nan_none(ch.filters.lowpass_hz), highpass_hz=_nan_none(ch.filters.highpass_hz),
                usable_s=valid_s, unmasked_s=unmasked_s, band=band, band_lo_hz=float(lo),
                band_hi_hz=float(hi), burst_count=n,
                burst_rate_per_s=n / valid_s if valid_s > 0 else _NAN,
                dur_mean_s=float(dur.mean()) if n else _NAN,
                dur_median_s=float(np.median(dur)) if n else _NAN,
                amp_rel_mean=float(np.mean([b.peak_rel_amp for b in bursts])) if n else _NAN,
                peak_freq_mean_hz=float(np.mean([b.peak_freq_hz for b in bursts])) if n else _NAN,
                frac_time_in_burst=float(dur.sum()) / valid_s if valid_s > 0 else _NAN,
                band_power=float(prep.welch_psd[sel].mean() * (hi - lo)) if sel.any() else _NAN,
                ap_exponent=prep.fit.exponent, ap_offset=prep.fit.offset,
                rolloff_hz=_nan_none(rolloff), rolloff_flag=rflag, qc_flags=";".join(flags),
                detector_method=method))
    return pd.DataFrame(rows, columns=COLUMNS), drops


def build_feature_table(source: ClipSource, cfg: dict, k: float | dict[str, float],
                        out_dir: Path) -> pd.DataFrame:
    """Features for every clip of ``source``; writes ``features.parquet``, ``features.csv``,
    ``exclusions.csv`` and the "features" run record into ``out_dir`` and returns the table."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    frames, drops = [], []
    for clip in source.clips():
        f, d = clip_features(clip, cfg, k)
        frames.append(f)
        drops.extend(d)
    frames = [f for f in frames if len(f)]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)
    df.to_parquet(out_dir / "features.parquet", index=False)
    df.to_csv(out_dir / "features.csv", index=False)
    pd.DataFrame(drops, columns=DROP_COLUMNS).to_csv(out_dir / "exclusions.csv", index=False)
    write_run_record(out_dir, cfg, "features")
    return df
