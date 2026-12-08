"""Spectral estimates: Welch PSD, aperiodic (1/f) fit, Morlet power.

Units: ``welch_psd`` and ``morlet_power`` both return one-sided power spectral
density in (input units)^2 / Hz, and ``AperiodicFit.psd`` returns the same in
linear power, so the three can be compared directly (burst threshold =
k * AperiodicFit.psd(freqs)).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import scipy.signal


def welch_psd(
    x: np.ndarray,
    mask: np.ndarray,
    fs: float,
    win_s: float = 2.0,
    overlap: float = 0.5,
    window: str = "hann",
) -> tuple[np.ndarray, np.ndarray]:
    """Welch one-sided PSD (density, units^2/Hz) over windows with no masked sample.

    Returns ``(freqs, psd)``. Raises ValueError if no window is entirely unmasked.
    """
    x = np.asarray(x, float)
    mask = np.asarray(mask, bool)
    if x.shape != mask.shape:
        raise ValueError("welch_psd: x and mask must have the same shape")
    nper = int(round(win_s * fs))
    step = max(1, int(round(nper * (1.0 - overlap))))
    w = scipy.signal.get_window(window, nper)
    csum = np.concatenate([[0], np.cumsum(mask.astype(np.int64))])
    segs = []
    for s in range(0, x.size - nper + 1, step):
        if csum[s + nper] - csum[s] == 0:
            seg = x[s:s + nper]
            segs.append(seg - seg.mean())
    if not segs:
        raise ValueError(
            f"welch_psd: no complete unmasked {win_s:g} s window "
            f"({int(mask.sum())} of {mask.size} samples masked)"
        )
    spec = np.fft.rfft(np.asarray(segs) * w, axis=1)
    psd = (np.abs(spec) ** 2).mean(axis=0) * 2.0 / (fs * np.sum(w**2))
    psd[0] /= 2.0
    if nper % 2 == 0:
        psd[-1] /= 2.0
    return np.fft.rfftfreq(nper, 1.0 / fs), psd


@dataclass(frozen=True)
class AperiodicFit:
    """log10 P(f) = offset - log10(knee + f**exponent) (knee given) or offset - exponent*log10(f)."""

    offset: float
    exponent: float
    knee: float | None = None

    def psd(self, freqs: np.ndarray) -> np.ndarray:
        """Aperiodic fit as linear power density (same units as ``welch_psd``)."""
        f = np.asarray(freqs, float)
        if np.any(f <= 0):
            raise ValueError("AperiodicFit.psd: frequencies must be > 0")
        if self.knee is None:
            log_p = self.offset - self.exponent * np.log10(f)
        else:
            log_p = self.offset - np.log10(self.knee + f**self.exponent)
        return 10.0**log_p


def fit_aperiodic(
    freqs: np.ndarray,
    psd: np.ndarray,
    frange: tuple[float, float],
    mode: Literal["fixed", "knee"] = "fixed",
    peak_width_limits: tuple[float, float] = (1.0, 12.0),
    max_n_peaks: int = 6,
) -> AperiodicFit:
    """Fit the aperiodic component with specparam; peaks are modelled so they do not bias it."""
    if mode not in ("fixed", "knee"):
        raise ValueError(f"fit_aperiodic: mode must be 'fixed' or 'knee', got {mode!r}")
    from specparam import SpectralModel

    model = SpectralModel(
        aperiodic_mode=mode, peak_width_limits=tuple(peak_width_limits), max_n_peaks=int(max_n_peaks),
        verbose=False
    )
    model.fit(np.asarray(freqs, float), np.asarray(psd, float), [float(frange[0]), float(frange[1])])
    p = np.asarray(model.get_params("aperiodic"), float)
    if mode == "knee":
        return AperiodicFit(offset=float(p[0]), exponent=float(p[2]), knee=float(p[1]))
    return AperiodicFit(offset=float(p[0]), exponent=float(p[1]), knee=None)


def morlet_power(
    x: np.ndarray,
    fs: float,
    freqs: np.ndarray,
    n_cycles: float = 7,
    mask: np.ndarray | None = None,
    halfwidth_sigma: float = 5.0,
) -> np.ndarray:
    """Morlet time-frequency power, shape ``(n_freqs, n_samples)``.

    Scaled to one-sided PSD density (units^2/Hz): MNE's power for white noise of
    variance s2 is 2*s2, and the one-sided density is 2*s2/fs, so power/fs.
    Masked samples are replaced by the unmasked mean before convolution (no NaN
    propagation); use ``tfr_invalid`` to find the contaminated samples.
    """
    from mne.time_frequency import tfr_array_morlet

    x = np.array(x, float)
    freqs = np.asarray(freqs, float)
    if mask is not None:
        mask = np.asarray(mask, bool)
        if mask.shape != x.shape:
            raise ValueError("morlet_power: x and mask must have the same shape")
        if mask.all():
            raise ValueError("morlet_power: every sample is masked")
        x[mask] = x[~mask].mean()
    half = halfwidth_sigma * n_cycles / (2.0 * np.pi * freqs.min())
    if 2 * half * fs > x.size:
        raise ValueError(
            f"morlet_power: wavelet at {freqs.min():g} Hz ({2 * half:.2f} s) is longer than "
            f"the signal ({x.size / fs:.2f} s)"
        )
    p = tfr_array_morlet(
        x[None, None, :], sfreq=fs, freqs=freqs, n_cycles=n_cycles,
        output="power", verbose=False,
    )[0, 0]
    return p / fs


def tfr_invalid(
    mask: np.ndarray, fs: float, freqs: np.ndarray, n_cycles: float = 7,
    halfwidth_sigma: float = 5.0,
) -> np.ndarray:
    """Bool ``(n_freqs, n_samples)``: True where Morlet power is contaminated.

    Masked samples dilated, at each frequency f, by ``halfwidth_sigma * sigma_t`` seconds
    with sigma_t = n_cycles/(2 pi f) (MNE's Morlet kernel extends 5 sigma_t each side),
    plus the first and last ``halfwidth_sigma * sigma_t`` seconds of the clip.
    """
    mask = np.asarray(mask, bool)
    freqs = np.asarray(freqs, float)
    n = mask.size
    idx = np.flatnonzero(mask)
    csum = np.concatenate([[0], np.cumsum(mask.astype(np.int64))])
    out = np.zeros((freqs.size, n), bool)
    pos = np.arange(n)
    for i, f in enumerate(freqs):
        h = int(np.ceil(halfwidth_sigma * n_cycles / (2.0 * np.pi * f) * fs))
        lo = np.clip(pos - h, 0, n)
        hi = np.clip(pos + h + 1, 0, n)
        row = (csum[hi] - csum[lo]) > 0
        row[:h] = True
        if h > 0:
            row[n - h:] = True
        out[i] = row
    return out


def clip_spectrum(x, mask, fs, cfg) -> tuple[np.ndarray, np.ndarray]:
    """Welch PSD using ``welch.win_s``, ``welch.overlap``, ``welch.window`` from cfg."""
    w = cfg["welch"]
    return welch_psd(x, mask, fs, win_s=w["win_s"], overlap=w["overlap"], window=w["window"])


def clip_aperiodic(freqs, psd, frange, cfg) -> AperiodicFit:
    """Aperiodic fit using ``aperiodic.mode``, ``peak_width_limits``, ``max_n_peaks`` from cfg."""
    a = cfg["aperiodic"]
    return fit_aperiodic(
        freqs, psd, frange, mode=a["mode"],
        peak_width_limits=tuple(a["peak_width_limits"]), max_n_peaks=a["max_n_peaks"],
    )


def clip_tfr(x, mask, fs, freqs, cfg) -> tuple[np.ndarray, np.ndarray]:
    """Morlet power (PSD units) and invalid-zone mask, using ``morlet.n_cycles`` from cfg."""
    n_cycles = cfg["morlet"]["n_cycles"]
    hs = cfg["morlet"]["invalid_halfwidth_sigma"]
    return (
        morlet_power(x, fs, freqs, n_cycles=n_cycles, mask=mask, halfwidth_sigma=hs),
        tfr_invalid(mask, fs, freqs, n_cycles=n_cycles, halfwidth_sigma=hs),
    )
