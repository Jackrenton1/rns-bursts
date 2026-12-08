"""Saturation and stimulation masks (True = masked).

Masked samples are excluded from all later spectral and burst analysis, so the stimulation
detector has to catch nearly all artifact without masking real oscillations.

Stimulation detector
--------------------
RNS stimulation is a train of very short (~ms) charge-balanced pulses. At 250 Hz each pulse is
only one or two samples, and depending on the stimulation frequency its aliased line can land
anywhere (125 Hz stays at 125 Hz, 200 Hz aliases to 50 Hz), so a spectral-line detector is not
reliable. Instead two sample-domain features are compared with the clip's own robust scale:

* ``|x - background centre|`` - pulses are far larger than the background sd;
* ``|diff(x)|``         - pulses are sharper than physiology, which matters for steep (1/f^2.5)
  backgrounds whose sample-to-sample change is much smaller than their amplitude.

Each feature's centre/scale is a *lower-tail quantile* estimate, not median/MAD: a pulse
train can touch half the samples (125 Hz) or every sample's difference, which wrecks the median
and MAD but leaves the lowest quantiles on the quiet samples. For clean Gaussian data the
estimates are unbiased; contamination only inflates them (conservative: fewer detections).
A sample is a hit when either feature exceeds ``_Z_THRESH`` scales; hits are dilated by
``margin_s`` on both sides, which also bridges the gaps between pulses.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.special import ndtri

_Q = 0.10
_Q_TO_SD = float(ndtri((1 + _Q) / 2))  # |N(0,1)| quantile at _Q
_Z25 = float(-ndtri(0.25))  # 0.6745
_Z10 = float(-ndtri(_Q))    # 1.2816
_Z_THRESH = 6.0
_RAIL_TOL = 0.005
_RAIL_MIN_RUN = 3
_RAIL_MAX_GAP = 2  # rail hits this close (in samples) belong to one run, see _rail_run_present


def _dilate(hit: np.ndarray, n: int) -> np.ndarray:
    if n <= 0 or not hit.any():
        return hit.copy()
    return maximum_filter1d(hit.astype(np.uint8), size=2 * n + 1, mode="constant") > 0


def _low_q_sd(a: np.ndarray) -> float:
    return float(np.quantile(np.abs(a), _Q) / _Q_TO_SD)


def _lower_tail_centre_sd(x: np.ndarray) -> tuple[float, float]:
    """Centre and sd of the background from the 10th and 25th percentiles of ``x``.

    For Gaussian data these two quantiles fix (mean, sd) exactly. Unlike the median they stay
    on the quiet background when up to ~half the samples are pulses (e.g. a 125 Hz train,
    where every other sample is a pulse), because pulses sit in the upper tail; the
    estimate degrades gracefully (sd and centre inflated by < 1.5 sd for 50% positive
    contamination).
    """
    q10, q25 = np.quantile(x, [_Q, 0.25])
    sd = (q25 - q10) / (_Z10 - _Z25)
    return float(q25 + _Z25 * sd), float(sd)


def _rail_run_present(hit: np.ndarray) -> bool:
    """>= 3 rail samples in one run.

    Consecutive samples at the rail are the textbook signature, but a clipped stimulation
    train at 125 Hz puts a rail sample on every *other* sample, so hits separated by up to
    ``_RAIL_MAX_GAP`` samples count as one run. Chance coincidence of the maximum is still
    negligible for continuous-valued data.
    """
    idx = np.flatnonzero(hit)
    if len(idx) < _RAIL_MIN_RUN:
        return False
    run = np.concatenate([[1], np.cumsum(np.diff(idx) > _RAIL_MAX_GAP) + 1])
    return bool(np.bincount(run).max() >= _RAIL_MIN_RUN)


def saturation_mask(x: np.ndarray, fs: float, rail_uv: float | None = None,
                    margin_s: float = 0.1) -> np.ndarray:
    """Samples at the amplifier rail (within 0.5%), dilated by ``margin_s``.

    ``rail_uv=None``: the rail is max|x| if at least 3 samples sit within 0.5% of it in a run
    (see ``_rail_run_present``); otherwise the clip is not saturated.
    """
    x = np.asarray(x, dtype=float)
    a = np.abs(x)
    if rail_uv is None:
        if a.size == 0:
            return np.zeros(x.shape, bool)
        rail = float(a.max())
        if rail <= 0 or not _rail_run_present(a >= rail * (1 - _RAIL_TOL)):
            return np.zeros(x.shape, bool)
    else:
        rail = float(rail_uv)
    hit = a >= rail * (1 - _RAIL_TOL)
    return _dilate(hit, int(round(margin_s * fs)))


def stim_mask(x: np.ndarray, fs: float, margin_s: float = 0.25) -> np.ndarray:
    """Stimulation-artifact mask (see module docstring), dilated by ``margin_s``."""
    x = np.asarray(x, dtype=float)
    if x.size < 3:
        return np.zeros(x.shape, bool)
    centre, sd_x = _lower_tail_centre_sd(x)
    d = np.diff(x, prepend=x[0])
    hit = np.zeros(x.shape, bool)
    for feat, sd in ((x - centre, sd_x), (d, _low_q_sd(d))):
        if sd > 1e-9:  # constant signal: nothing to detect
            hit |= np.abs(feat) > _Z_THRESH * sd
    return _dilate(hit, int(round(margin_s * fs)))


def usable_seconds(mask: np.ndarray, fs: float) -> float:
    return float((~np.asarray(mask, bool)).sum() / fs)


def channel_mask(x: np.ndarray, fs: float, cfg: dict) -> tuple[np.ndarray, str | None]:
    """Union of saturation and stimulation masks, and the drop reason (or None).

    ``"flat_signal"``: std of the unmasked samples < 1e-6 uV (flat/disconnected channel);
    ``"too_short"``: unmasked time < ``qc.min_usable_s``.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0 or float(np.std(x)) < 1e-6:  # all-constant: "saturation" would mask it all
        return np.zeros(x.shape, bool), "flat_signal"
    mask = saturation_mask(x, fs) | stim_mask(x, fs)
    keep = x[~mask]
    if keep.size == 0:
        return mask, "too_short"
    if float(np.std(keep)) < 1e-6:
        return mask, "flat_signal"
    if usable_seconds(mask, fs) < cfg["qc"]["min_usable_s"]:
        return mask, "too_short"
    return mask, None
