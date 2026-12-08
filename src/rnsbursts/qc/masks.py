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

Each feature's centre/scale is the shortest-interval (densest 40%) estimate, which stays on the
quiet background when a pulse train touches up to half the samples with either polarity
(biphasic pulses), where median/MAD and one-sided tail quantiles are biased. For clean Gaussian
data it is nearly unbiased. A sample is a hit when either feature exceeds ``z_thresh`` scales,
and hits are kept only where the pulse train repeats (several short events within ~0.1 s); kept hits
are dilated by ``margin_s`` on both sides, which also bridges the gaps between pulses.
All tunables are in config qc.* (defaults below equal the YAML).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d
from scipy.special import ndtri


def _dilate(hit: np.ndarray, n: int) -> np.ndarray:
    if n <= 0 or not hit.any():
        return hit.copy()
    return maximum_filter1d(hit.astype(np.uint8), size=2 * n + 1, mode="constant") > 0


def _core_sd(a: np.ndarray, core_frac: float) -> float:
    """Background sd from the shortest interval holding ``core_frac`` of the samples.

    Robust to contamination on *both* sides (biphasic pulses put outliers in the upper and
    lower tail): the shortest interval is placed wherever samples are densest, i.e. on the
    quiet background, and contaminants of either sign only matter if they outnumber it
    (``core_frac`` of the samples must be background-like; a median/MAD or one-sided tail
    quantile is biased by two-sided contamination). A Gaussian's central ``core_frac`` has
    width 2*z*sd with z = ndtri((1+core_frac)/2).
    """
    s = np.sort(a)
    k = max(int(core_frac * s.size), 2)
    if s.size <= k:
        return float(np.std(s))
    width = float((s[k:] - s[:-k]).min())
    return width / (2.0 * float(ndtri((1 + core_frac) / 2)))


def _core_centre(a: np.ndarray, core_frac: float) -> float:
    s = np.sort(a)
    k = max(int(core_frac * s.size), 2)
    if s.size <= k:
        return float(np.median(s))
    i = int(np.argmin(s[k:] - s[:-k]))
    return float(np.median(s[i : i + k + 1]))


def _rail_run_present(hit: np.ndarray, min_run: int, max_gap: int) -> bool:
    """>= ``min_run`` rail samples in one run.

    Consecutive samples at the rail are the textbook signature, but a clipped stimulation
    train at 125 Hz puts a rail sample on every *other* sample, so hits separated by up to
    ``max_gap`` samples count as one run. Chance coincidence of the maximum is still
    negligible for continuous-valued noisy data (a noiseless slow wave could still pass).
    """
    idx = np.flatnonzero(hit)
    if len(idx) < min_run:
        return False
    run = np.concatenate([[1], np.cumsum(np.diff(idx) > max_gap) + 1])
    return bool(np.bincount(run).max() >= min_run)


def saturation_mask(x: np.ndarray, fs: float, rail_uv: float | None = None,
                    margin_s: float = 0.1, tol: float = 0.005, min_run: int = 3,
                    max_gap: int = 2) -> np.ndarray:
    """Samples at the amplifier rail (within ``tol``), dilated by ``margin_s``.

    ``rail_uv=None``: the rail is max|x| if at least ``min_run`` samples sit within ``tol`` of
    it in a run (see ``_rail_run_present``); otherwise the clip is not saturated.
    Defaults equal ``qc.sat_*`` in config/default.yaml.
    """
    x = np.asarray(x, dtype=float)
    a = np.abs(x)
    if rail_uv is None:
        if a.size == 0:
            return np.zeros(x.shape, bool)
        rail = float(a.max())
        if rail <= 0 or not _rail_run_present(a >= rail * (1 - tol), min_run, max_gap):
            return np.zeros(x.shape, bool)
    else:
        rail = float(rail_uv)
    return _dilate(a >= rail * (1 - tol), int(round(margin_s * fs)))


def _train_hits(f: np.ndarray, thr: float, min_events: int, w: int, max_len: int) -> np.ndarray:
    """Hits of ``|f| > thr`` that belong to a repeating train.

    An *event* is a run of same-sign hits (a 1-sample dip below threshold is bridged, so noise
    ripple on one edge is not several events) no longer than ``max_len`` samples: a pulse is a
    sample or two, a sharp wave's edge or a slow wave is longer. Opposite-sign hits are always
    separate events, so a biphasic pulse counts twice (conservative towards masking) while a
    125 Hz train yields one event every sample or two. A hit is kept when ``min_events`` events
    fall within ``w`` samples of each other.
    """
    sgn = np.where(np.abs(f) > thr, np.sign(f), 0).astype(int)
    idx = np.flatnonzero(sgn)
    if idx.size < min_events:
        return np.zeros(f.shape, bool)
    brk = (np.diff(idx) > 2) | (sgn[idx][1:] != sgn[idx][:-1])
    gid = np.concatenate([[0], np.cumsum(brk)])
    first = idx[np.r_[True, brk]]
    last = idx[np.r_[brk, True]]
    keep = (last - first + 1) <= max_len
    pos = first[keep]
    n = f.size
    if pos.size < min_events:
        return np.zeros(f.shape, bool)
    i = np.flatnonzero(pos[min_events - 1:] - pos[: pos.size - min_events + 1] < w)
    diff = np.zeros(n + 1, int)
    np.add.at(diff, pos[i], 1)
    np.add.at(diff, pos[i + min_events - 1] + 1, -1)
    covered = np.cumsum(diff)[:n] > 0
    return (sgn != 0) & covered


def stim_mask(x: np.ndarray, fs: float, margin_s: float = 0.25, z_thresh: float = 6.0,
              core_frac: float = 0.4, min_events: int = 5, window_s: float = 0.1,
              max_event_samples: int = 3) -> np.ndarray:
    """Stimulation-artifact mask (see module docstring), dilated by ``margin_s``.

    Hits: ``|x - background centre|`` or ``|diff(x)|`` above ``z_thresh`` robust sd
    (``_core_sd``). Repetition: hits count only inside a train, i.e. ``min_events`` separate
    short events within ``window_s`` (``_train_hits``). A 125 Hz train has 12 pulses and a
    200 Hz train 20 per 0.1 s, so 5 events are met even when only a fraction of pulses clear
    the threshold; an isolated interictal sharp wave (a few events at most, each edge long) or a
    slow wave is left alone.
    Scale refinement: stimulation epochs covering a large fraction of the clip inflate the
    scale (a 30% contaminant inflates the core sd ~1.5x) and can hide weaker epochs, so the
    scale is re-estimated up to twice from samples outside the dilated detections and hits are
    unioned.
    Defaults equal ``qc.stim_*`` in config/default.yaml.
    """
    x = np.asarray(x, dtype=float)
    n = x.size
    m = int(round(margin_s * fs))
    w = max(int(round(window_s * fs)), 1)
    if n < 3:
        return np.zeros(x.shape, bool)
    d = np.diff(x, prepend=x[0])
    ref = np.ones(n, bool)  # samples used for the scale estimate
    acc = np.zeros(n, bool)
    for _ in range(3):
        hit = np.zeros(n, bool)
        if ref.sum() < max(10 * w, 50):
            break
        for feat in (x, d):
            sd = _core_sd(feat[ref], core_frac)
            if sd > 1e-9:  # constant signal: nothing to detect
                centre = _core_centre(feat[ref], core_frac) if feat is x else 0.0
                hit |= _train_hits(feat - centre, z_thresh * sd, min_events, w, max_event_samples)
        new = acc | hit
        if (new == acc).all():
            break
        acc = new
        ref = ~_dilate(acc, m)
    return _dilate(acc, m)


def usable_seconds(mask: np.ndarray, fs: float) -> float:
    return float((~np.asarray(mask, bool)).sum() / fs)


def channel_mask(x: np.ndarray, fs: float, cfg: dict) -> tuple[np.ndarray, str | None]:
    """Union of saturation and stimulation masks, and the drop reason (or None).

    All parameters come from ``cfg["qc"]``. ``"flat_signal"``: std < ``flat_std_uv``;
    ``"too_short"``: unmasked time < ``min_usable_s``.
    """
    q = cfg["qc"]
    x = np.asarray(x, dtype=float)
    if x.size == 0 or float(np.std(x)) < q["flat_std_uv"]:  # constant would be "saturated"
        return np.zeros(x.shape, bool), "flat_signal"
    mask = saturation_mask(
        x, fs, rail_uv=q["rail_uv"], margin_s=q["sat_margin_s"], tol=q["sat_tol"],
        min_run=q["sat_min_run"], max_gap=q["sat_max_gap"],
    ) | stim_mask(
        x, fs, margin_s=q["stim_margin_s"], z_thresh=q["stim_z_thresh"],
        core_frac=q["stim_core_frac"], min_events=q["stim_min_events"],
        window_s=q["stim_event_window_s"],
        max_event_samples=q["stim_max_event_samples"],
    )
    keep = x[~mask]
    if keep.size == 0:
        return mask, "too_short"
    if float(np.std(keep)) < q["flat_std_uv"]:
        return mask, "flat_signal"
    if usable_seconds(mask, fs) < q["min_usable_s"]:
        return mask, "too_short"
    return mask, None
