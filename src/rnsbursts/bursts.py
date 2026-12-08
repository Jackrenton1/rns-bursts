"""Burst detection and k calibration.

Primary detector (``method: aperiodic``; spec 5.5)
--------------------------------------------------
A burst is a 4-connected time-frequency region where Morlet power exceeds ``k`` times the
clip x channel aperiodic fit at that frequency::

    ratio = power / ap_psd[:, None]          # rows: band frequencies plus one neighbour each side
    above = ratio > k, with invalid samples (masked or Morlet edge zones) forced below threshold
    label 4-connected components of ``above``
    per component: peak (f*, t*) = argmax ratio; keep if band[0] <= f* <= band[1]
                   extent = first..last sample of the component in rows |f - f*| <= 1 Hz
                   keep if extent >= min_cycles / f*
    Burst(onset = first / fs, offset = (last + 1) / fs, f*, peak ratio)

Only the band's rows plus the nearest row below and above it are labelled (windowed labelling;
ratified): the neighbour rows let a component that really peaks outside the band (an alpha burst
bleeding into 13 Hz) be recognised and rejected instead of being cut at the band edge and
counted. Adjacent bands share their edge (beta 13-30, low gamma 30-..): a component straddling
30 Hz is labelled separately in each band's window and is detected in the band that contains its
peak *within that window*; a peak exactly at 30 Hz lies in both bands, so such a burst is
counted in both (both edges inclusive, as specified). A component peaking at 31 Hz is rejected
in beta (its window's top neighbour row holds the peak) and detected in low gamma, and vice versa
at 29 Hz.

Calibration (spec 5.5, 5.9)
---------------------------
``k`` is per band (``{"beta": .., "low_gamma": .., "low_gamma_narrow": ..}``; spec: "0.05 false
bursts per second per band"): for each band, the smallest value on ``K_GRID`` (2.0-20.0 by
0.25) whose worst-case false-burst rate over the conditions where that band exists is <=
``bursts.max_false_rate_per_s``. Conditions: pure 1/f clips with exponents
{1.0, 1.5, 2.0, 2.5} x low-pass {60, 90, 120} x high-pass {4, 8, 12}, each with its
``band_plan`` (spec 5.9: every low-pass and high-pass setting). Each
clip x channel goes through the production path (QC mask, Welch, aperiodic fit over the usable
range, Morlet power, invalid zones). The count is evaluated at *every* grid k (no monotonicity
assumption): the Morlet power is computed once per channel and all grid values are scored on
it; a grid value at or above the channel's largest valid ratio has no supra-threshold pixel and
scores 0. False rate = detections / seconds of valid time (samples valid at every in-band row).

Alternatives (sensitivity analyses only; ``bursts.method``): per-frequency percentile threshold
on the clip's own power, and a band-pass Hilbert-envelope threshold. Neither is calibrated.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import scipy.ndimage as ndi
import scipy.signal

from rnsbursts.bandwidth import band_plan, usable_range
from rnsbursts.qc.masks import channel_mask
from rnsbursts.spectral import AperiodicFit, clip_aperiodic, clip_spectrum, clip_tfr
from rnsbursts.types import Burst, FilterSettings

K_GRID = np.round(np.arange(2.0, 20.0 + 1e-9, 0.25), 2)
CAL_EXPONENTS = (1.0, 1.5, 2.0, 2.5)
CAL_LOWPASS = (60, 90, 120)
CAL_HIGHPASS = (4, 8, 12)
_FOUR = ndi.generate_binary_structure(2, 1)
_NEAR_HZ = 1.0
_ENV_EDGE_CYCLES = 3.0  # envelope detector: invalid margin, in cycles of the band's low edge


# ------------------------------------------------------------------------------- core

def _band_rows(freqs: np.ndarray, band) -> slice | None:
    """Rows of the band plus the nearest row on each side (if present)."""
    inb = np.flatnonzero((freqs >= band[0]) & (freqs <= band[1]))
    if inb.size == 0:
        return None
    return slice(max(inb[0] - 1, 0), min(inb[-1] + 1, freqs.size - 1) + 1)


def _invalid_2d(mask, shape) -> np.ndarray:
    mask = np.asarray(mask, bool)
    if mask.shape == (shape[1],):
        return np.broadcast_to(mask, shape)
    if mask.shape == tuple(shape):
        return mask
    raise ValueError(f"mask must have shape ({shape[1]},) or {tuple(shape)}, got {mask.shape}")


def _valid_seconds(invalid: np.ndarray, freqs: np.ndarray, band, fs: float) -> float:
    """Seconds valid at every in-band row (the widest edge zone, i.e. the lowest frequency, rules)."""
    inb = (freqs >= band[0]) & (freqs <= band[1])
    if not inb.any():
        return 0.0
    return float((~invalid[inb].any(axis=0)).sum() / fs)


@dataclass
class _Found:
    onset: np.ndarray    # first sample (int)
    last: np.ndarray     # last sample (int, inclusive)
    fpeak: np.ndarray
    peak: np.ndarray     # peak ratio

    def __len__(self):
        return self.onset.size


_EMPTY = _Found(np.empty(0, int), np.empty(0, int), np.empty(0), np.empty(0))


def _detect_ratio(ratio: np.ndarray, freqs: np.ndarray, fs: float, band, k: float,
                  min_cycles: float, colmax: np.ndarray | None = None) -> _Found:
    """Core rule on a ratio array whose invalid pixels are already 0 (see module docstring).

    Columns with no supra-threshold pixel are dropped before labelling, keeping one empty
    separator column between runs, which cannot change any component (pure speed-up).
    """
    if colmax is None:
        colmax = ratio.max(axis=0)
    cols = np.flatnonzero(colmax > k)
    if cols.size == 0:
        return _EMPTY
    gap = np.diff(cols) > 1
    pos = np.arange(cols.size) + np.concatenate(([0], np.cumsum(gap)))
    comp = np.zeros((ratio.shape[0], pos[-1] + 1), bool)
    comp[:, pos] = ratio[:, cols] > k
    lab, n = ndi.label(comp, structure=_FOUR)
    colmap = np.full(pos[-1] + 1, -1)
    colmap[pos] = cols
    r, c = np.nonzero(lab)
    lid = lab[r, c] - 1
    t = colmap[c]
    v = ratio[r, t]
    order = np.lexsort((-v, lid))
    first = order[np.flatnonzero(np.r_[True, np.diff(lid[order]) != 0])]  # argmax per label
    fpeak = freqs[r[first]]
    peak = v[first]
    near = np.abs(freqs[r] - fpeak[lid]) <= _NEAR_HZ + 1e-9
    on = np.full(n, np.iinfo(np.int64).max)
    last = np.full(n, -1)
    np.minimum.at(on, lid[near], t[near])
    np.maximum.at(last, lid[near], t[near])
    dur = (last - on + 1) / fs
    keep = (fpeak >= band[0]) & (fpeak <= band[1]) & (dur >= min_cycles / fpeak)
    o = np.argsort(on[keep], kind="stable")
    return _Found(on[keep][o], last[keep][o], fpeak[keep][o], peak[keep][o])


def _masked_ratio(power, freqs, ref, mask, band):
    power = np.asarray(power, float)
    freqs = np.asarray(freqs, float)
    ref = np.asarray(ref, float)
    if power.ndim != 2 or power.shape[0] != freqs.size or ref.shape != freqs.shape:
        raise ValueError("power must be (n_freqs, n_samples) and the reference (n_freqs,)")
    invalid = _invalid_2d(mask, power.shape)
    sl = _band_rows(freqs, band)
    if sl is None:
        return None, None, invalid
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = power[sl] / ref[sl, None]
    ratio = np.where(invalid[sl] | ~np.isfinite(ratio), 0.0, ratio)
    return ratio, freqs[sl], invalid


def _to_bursts(found: _Found, fs, channel, band_name) -> list[Burst]:
    return [
        Burst(channel, band_name, float(a / fs), float((b + 1) / fs), float(f), float(p))
        for a, b, f, p in zip(found.onset, found.last, found.fpeak, found.peak)
    ]


def detect_bursts(power: np.ndarray, freqs: np.ndarray, ap_psd: np.ndarray, mask: np.ndarray,
                  fs: float, band: tuple[float, float], k: float, min_cycles: float = 3,
                  channel: str = "", band_name: str = "") -> list[Burst]:
    """Bursts where ``power > k * ap_psd`` (see module docstring); sorted by onset.

    ``mask``: bool, (n_samples,) or (n_freqs, n_samples) (e.g. ``clip_tfr``'s ``invalid``);
    True samples count as below threshold, so they break bursts. ``peak_rel_amp`` is the peak
    power / aperiodic power ratio.
    """
    if not k > 0:
        raise ValueError("k must be positive")
    ratio, f, _ = _masked_ratio(power, freqs, ap_psd, mask, band)
    if ratio is None:
        return []
    return _to_bursts(_detect_ratio(ratio, f, fs, band, k, min_cycles), fs, channel, band_name)


def detect_bursts_percentile(power: np.ndarray, freqs: np.ndarray, mask: np.ndarray, fs: float,
                             band: tuple[float, float], pct: float = 95, min_cycles: float = 3,
                             channel: str = "", band_name: str = "") -> list[Burst]:
    """Sensitivity alternative: threshold = per-frequency ``pct`` percentile of the clip's own
    valid power (Lundqvist-style). Same component rules as ``detect_bursts``; ``peak_rel_amp``
    is peak power / that percentile. Vulnerable to aperiodic shifts (spec 5.5)."""
    power = np.asarray(power, float)
    invalid = _invalid_2d(mask, power.shape)
    thr = np.full(power.shape[0], np.inf)
    for i in range(power.shape[0]):
        v = power[i, ~invalid[i]]
        if v.size:
            thr[i] = np.percentile(v, pct)
    return detect_bursts(power, freqs, thr, invalid, fs, band, 1.0, min_cycles, channel, band_name)


def envelope_invalid(mask: np.ndarray, fs: float, band) -> np.ndarray:
    """Envelope detector's invalid samples: masked samples and clip edges, dilated by
    ``_ENV_EDGE_CYCLES`` cycles of the band's low edge (band-pass ringing)."""
    mask = np.asarray(mask, bool)
    h = int(np.ceil(_ENV_EDGE_CYCLES / band[0] * fs))
    out = ndi.maximum_filter1d(mask.astype(np.uint8), 2 * h + 1, mode="constant") > 0
    out[:h] = True
    out[max(out.size - h, 0):] = True
    return out


def detect_bursts_envelope(x: np.ndarray, mask: np.ndarray, fs: float, band: tuple[float, float],
                           k: float, min_cycles: float = 3, channel: str = "",
                           band_name: str = "") -> list[Burst]:
    """Sensitivity alternative: 4th-order Butterworth band-pass applied forward-backward
    (zero phase), Hilbert amplitude, threshold = ``k`` x median valid amplitude.

    A burst is a run above threshold; its peak frequency is the median instantaneous frequency
    over the run (must lie in the band) and it must last ``min_cycles`` cycles of it.
    ``peak_rel_amp`` = (peak amplitude / median amplitude)**2, a power ratio like the others.
    Masked samples are zero-filled before filtering and, with the clip edges, invalidated by
    ``envelope_invalid``.
    """
    x = np.asarray(x, float)
    mask = np.asarray(mask, bool)
    if mask.shape != x.shape:
        raise ValueError("x and mask must have the same shape")
    if mask.all():
        return []
    xf = x - x[~mask].mean()
    xf[mask] = 0.0
    sos = scipy.signal.butter(4, band, btype="bandpass", fs=fs, output="sos")
    a = scipy.signal.hilbert(scipy.signal.sosfiltfilt(sos, xf))
    amp = np.abs(a)
    valid = ~envelope_invalid(mask, fs, band)
    if not valid.any():
        return []
    med = float(np.median(amp[valid]))
    above = (amp > k * med) & valid
    inst_f = np.diff(np.unwrap(np.angle(a))) * fs / (2 * np.pi)
    inst_f = np.r_[inst_f, inst_f[-1:]]
    lab, n = ndi.label(above)
    out = []
    for sl in ndi.find_objects(lab):
        s, e = sl[0].start, sl[0].stop
        f = float(np.median(inst_f[s:e]))
        if not (band[0] <= f <= band[1]) or (e - s) / fs < min_cycles / f:
            continue
        rel = float((amp[s:e].max() / med) ** 2)
        out.append(Burst(channel, band_name, s / fs, e / fs, f, rel))
    return out


# ------------------------------------------------------------------- production channel path

def tfr_freqs(bands: dict, cfg: dict) -> np.ndarray:
    """1-Hz-step (``morlet.freq_step_hz``) grid from one step below the lowest band edge to one
    step above the highest, so every band has its neighbour rows."""
    step = float(cfg["morlet"]["freq_step_hz"])
    lo = min(b[0] for b in bands.values()) - step
    hi = max(b[1] for b in bands.values()) + step
    return np.arange(lo, hi + step / 2, step)


@dataclass
class ChannelTFR:
    """Everything detection needs for one clip x channel (``reason`` set = channel dropped)."""

    x: np.ndarray
    fs: float
    filters: FilterSettings
    mask: np.ndarray
    reason: str | None
    bands: dict = field(default_factory=dict)
    fit: AperiodicFit | None = None
    freqs: np.ndarray | None = None
    power: np.ndarray | None = None
    invalid: np.ndarray | None = None
    ap_psd: np.ndarray | None = None
    welch_freqs: np.ndarray | None = None  # the channel's own Welch spectrum (unmasked windows)
    welch_psd: np.ndarray | None = None


def prepare_channel(x: np.ndarray, fs: float, filters: FilterSettings, cfg: dict,
                    bands: tuple[str, ...] | None = None) -> ChannelTFR:
    """QC mask -> Welch -> aperiodic fit over the usable range -> Morlet power and invalid zones.

    ``bands`` restricts the channel's ``band_plan`` (validation uses beta only). Drop reasons:
    those of ``channel_mask``, ``"no_band"`` (empty plan), ``"too_short"`` (no 2-s Welch window).
    """
    x = np.asarray(x, float)
    mask, reason = channel_mask(x, fs, cfg)
    plan = band_plan(filters, cfg)
    if bands is not None:
        plan = {b: v for b, v in plan.items() if b in bands}
    out = ChannelTFR(x=x, fs=fs, filters=filters, mask=mask, reason=reason, bands=plan)
    if reason is not None:
        return out
    if not plan:
        out.reason = "no_band"
        return out
    try:
        f, psd = clip_spectrum(x, mask, fs, cfg)
    except ValueError:
        out.reason = "too_short"
        return out
    out.welch_freqs, out.welch_psd = f[f > 0], psd[f > 0]  # drop DC (the 1/f fit is undefined there)
    out.fit = clip_aperiodic(f, psd, usable_range(filters, cfg), cfg)
    out.freqs = tfr_freqs(plan, cfg)
    out.power, out.invalid = clip_tfr(x, mask, fs, out.freqs, cfg)
    out.ap_psd = out.fit.psd(out.freqs)
    return out


def channel_bursts(prep: ChannelTFR, cfg: dict, k: float | dict[str, float],
                   channel: str = "") -> dict[str, tuple[list[Burst], float]]:
    """``{band: (bursts, valid_s)}`` for a prepared channel, by ``bursts.method``.

    ``aperiodic`` uses ``k[band]`` (a per-band mapping, as calibrated) or one scalar ``k`` for
    every band; ``percentile`` uses ``bursts.percentile``; ``envelope`` uses
    ``bursts.envelope_k`` (amplitude multiple of the median; not calibrated). ``valid_s`` is the
    method's own valid time for the band. A dropped channel returns ``{}``.
    """
    if prep.reason is not None:
        return {}
    b = cfg["bursts"]
    method = b.get("method", "aperiodic")
    mc = b["min_cycles"]
    out = {}
    for name, band in prep.bands.items():
        if method == "aperiodic":
            kb = k[name] if isinstance(k, dict) else k
            found = detect_bursts(prep.power, prep.freqs, prep.ap_psd, prep.invalid, prep.fs,
                                  band, kb, mc, channel, name)
        elif method == "percentile":
            found = detect_bursts_percentile(prep.power, prep.freqs, prep.invalid, prep.fs, band,
                                             b["percentile"], mc, channel, name)
        elif method == "envelope":
            found = detect_bursts_envelope(prep.x, prep.mask, prep.fs, band, b["envelope_k"], mc,
                                           channel, name)
        else:
            raise ValueError(f"bursts.method must be aperiodic, percentile or envelope, got {method!r}")
        if method == "envelope":
            valid_s = float((~envelope_invalid(prep.mask, prep.fs, band)).sum() / prep.fs)
        else:
            valid_s = _valid_seconds(prep.invalid, prep.freqs, band, prep.fs)
        out[name] = (found, valid_s)
    return out


# ------------------------------------------------------------------------------ calibration

def calibration_rng(seed: int, stream: int, exponent: float, lowpass: float, highpass: float,
                    j: int) -> np.random.Generator:
    """Generator for pure-noise clip j of a condition. ``stream`` separates uses of the same
    ``seed``: 0 = calibration, 3 = acceptance false-rate check (1 = recovery, 2 = stim)."""
    return np.random.default_rng([seed, stream, int(round(10 * exponent)), int(lowpass),
                                  int(highpass), j])


def calibration_table(cfg: dict, seed: int = 0, n_clips_per_condition: int = 20,
                      ks=None, exponents=CAL_EXPONENTS, lowpasses=CAL_LOWPASS,
                      highpasses=CAL_HIGHPASS, dur_s: float = 90.0,
                      n_channels: int = 4, stream: int = 0) -> pd.DataFrame:
    """False-burst counts on pure 1/f clips for every condition x band x k.

    Conditions: ``exponents x lowpasses x highpasses``, each with its ``band_plan``.
    Columns: ``exponent, lowpass_hz, highpass_hz, band, k, n_bursts, valid_s, rate_per_s,
    n_channels`` (``n_channels`` = clip x channels analysed). Clip j of a condition uses
    ``calibration_rng(seed, stream, exponent, lowpass, highpass, j)``.
    """
    from rnsbursts.io.synthetic import make_clip

    ks = K_GRID if ks is None else np.asarray(ks, float)
    fs = float(cfg["fs"])
    mc = cfg["bursts"]["min_cycles"]
    rows = []
    for expo in exponents:
        for lp in lowpasses:
            for hp in highpasses:
                filt = FilterSettings(lp, hp)
                plan = band_plan(filt, cfg)
                counts = {b: np.zeros(ks.size, int) for b in plan}
                valid = {b: 0.0 for b in plan}
                n_used = 0
                for j in range(n_clips_per_condition):
                    rng = calibration_rng(seed, stream, expo, lp, hp, j)
                    clip, _ = make_clip(rng, exponent=expo, lowpass_hz=lp, highpass_hz=hp,
                                        dur_s=dur_s, n_channels=n_channels, fs=fs)
                    for x in clip.data:
                        prep = prepare_channel(x, fs, filt, cfg)
                        if prep.reason is not None:
                            continue
                        n_used += 1
                        for name, band in plan.items():
                            ratio, f, _ = _masked_ratio(prep.power, prep.freqs, prep.ap_psd,
                                                        prep.invalid, band)
                            valid[name] += _valid_seconds(prep.invalid, prep.freqs, band, fs)
                            colmax = ratio.max(axis=0)
                            top = float(colmax.max())
                            for i, k in enumerate(ks):
                                if k >= top:
                                    break  # nothing above any larger k either
                                counts[name][i] += len(
                                    _detect_ratio(ratio, f, fs, band, k, mc, colmax))
                for name in plan:
                    for i, k in enumerate(ks):
                        rows.append(dict(
                            exponent=float(expo), lowpass_hz=lp, highpass_hz=hp, band=name,
                            k=float(k), n_bursts=int(counts[name][i]), valid_s=valid[name],
                            rate_per_s=counts[name][i] / valid[name] if valid[name] > 0 else np.nan,
                            n_channels=n_used,
                        ))
    return pd.DataFrame(rows)


def k_from_table(table: pd.DataFrame, cfg: dict) -> dict[str, float]:
    """Per band: smallest k whose worst-case rate over that band's conditions is <= the limit."""
    limit = cfg["bursts"]["max_false_rate_per_s"]
    out = {}
    for band, g in table.groupby("band"):
        worst = g.groupby("k")["rate_per_s"].max()
        ok = worst[worst <= limit]
        if ok.empty:
            raise ValueError(f"no k on the grid reaches a false rate <= {limit}/s for {band} "
                             f"(lowest worst-case {worst.min():.4f}/s)")
        out[str(band)] = float(ok.index.min())
    return out


def calibrate_k(cfg: dict, seed: int = 0, n_clips_per_condition: int = 20) -> dict[str, float]:
    """Calibrated per-band burst thresholds ``{band: k}`` (see module docstring)."""
    return k_from_table(calibration_table(cfg, seed, n_clips_per_condition), cfg)
