"""Per-channel bandwidth rules driven by RNS filter settings (None = unknown)."""
from __future__ import annotations

from typing import Literal

import numpy as np

from rnsbursts.types import FilterSettings


def _num(x: float) -> float | int:
    """Return an int for whole numbers so results compare equal to plain tuples."""
    return int(x) if float(x).is_integer() else float(x)


def usable_range(f: FilterSettings, cfg: dict) -> tuple[float, float]:
    """(f_low, f_high): high-pass + 2 Hz to min(low-pass - 10, gamma cap); unknowns use defaults."""
    hp = cfg["rns"]["default_highpass"] if f.highpass_hz is None else f.highpass_hz
    lp = cfg["rns"]["default_lowpass"] if f.lowpass_hz is None else f.lowpass_hz
    return _num(hp + 2), _num(min(lp - 10, cfg["bands"]["gamma_cap_hz"]))


def band_plan(f: FilterSettings, cfg: dict) -> dict[str, tuple[float, float]]:
    """Analysable bands for a channel; an empty dict means the channel is dropped."""
    f_low, f_high = usable_range(f, cfg)
    b_lo, b_hi = cfg["bands"]["beta"]
    lo, hi = max(b_lo, f_low), min(b_hi, f_high)
    if hi - lo < cfg["bands"]["beta_min_width_hz"]:
        return {}
    plan: dict[str, tuple[float, float]] = {"beta": (_num(lo), _num(hi))}
    if f.lowpass_hz is None:
        return plan  # unknown low-pass: no gamma
    gamma_lo = b_hi  # low gamma starts where beta ends
    if f.lowpass_hz >= cfg["rns"]["default_lowpass"]:
        plan["low_gamma"] = (_num(gamma_lo), _num(f_high))
    else:
        n_lo, n_hi = cfg["bands"]["low_gamma_narrow"]
        if f_high >= n_hi:
            plan["low_gamma_narrow"] = (_num(n_lo), _num(n_hi))
    return plan


def coupling_allowed(f: FilterSettings) -> Literal["chan_80_100", "beta_lowgamma", "off"]:
    """Which phase-amplitude coupling analysis the filter settings support."""
    lp = f.lowpass_hz
    if lp is None:
        return "off"
    if lp >= 110:  # usable range reaches 100 Hz
        return "chan_80_100"
    if lp >= 60:
        return "beta_lowgamma"
    return "off"


def estimate_rolloff(freqs: np.ndarray, psd: np.ndarray, ap_psd: np.ndarray) -> float | None:
    """Lowest frequency >= 20 Hz from which psd stays >= 3 dB below ap_psd for 5 Hz, else None."""
    freqs = np.asarray(freqs, float)
    psd = np.asarray(psd, float)
    ap_psd = np.asarray(ap_psd, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        below = 10 * np.log10(ap_psd / psd) >= 3.0
    below = below & np.isfinite(ap_psd) & (ap_psd > 0)
    below |= (psd <= 0) & (ap_psd > 0)
    for i in np.flatnonzero(freqs >= 20):
        f0 = freqs[i]
        if freqs[-1] < f0 + 5:
            break
        win = (freqs >= f0) & (freqs <= f0 + 5)
        if below[win].all():
            return float(f0)
    return None
