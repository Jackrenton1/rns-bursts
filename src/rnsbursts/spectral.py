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
) -> AperiodicFit:
    """Fit the aperiodic component with specparam; peaks are modelled so they do not bias it."""
    if mode not in ("fixed", "knee"):
        raise ValueError(f"fit_aperiodic: mode must be 'fixed' or 'knee', got {mode!r}")
    from specparam import SpectralModel

    model = SpectralModel(
        aperiodic_mode=mode, peak_width_limits=(1.0, 12.0), max_n_peaks=6, verbose=False
    )
    model.fit(np.asarray(freqs, float), np.asarray(psd, float), [float(frange[0]), float(frange[1])])
    p = np.asarray(model.get_params("aperiodic"), float)
    if mode == "knee":
        return AperiodicFit(offset=float(p[0]), exponent=float(p[2]), knee=float(p[1]))
    return AperiodicFit(offset=float(p[0]), exponent=float(p[1]), knee=None)


def morlet_power(x: np.ndarray, fs: float, freqs: np.ndarray, n_cycles: float = 7) -> np.ndarray:
    """Morlet time-frequency power, shape ``(n_freqs, n_samples)``.

    Scaled to one-sided PSD density (units^2/Hz): MNE's power for white noise of
    variance s2 is 2*s2, and the one-sided density is 2*s2/fs, so power/fs.
    """
    from mne.time_frequency import tfr_array_morlet

    x = np.asarray(x, float)
    p = tfr_array_morlet(
        x[None, None, :], sfreq=fs, freqs=np.asarray(freqs, float), n_cycles=n_cycles,
        output="power", verbose=False,
    )[0, 0]
    return p / fs
