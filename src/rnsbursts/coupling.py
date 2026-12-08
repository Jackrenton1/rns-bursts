"""Bandwidth-gated phase-amplitude coupling (PAC), after Young et al. 2024.

Method: ``pactools.Comodulogram(method="duprelatour")`` (driven auto-regressive model). In that
method the *phase* signal is band-passed around each phase frequency (``low_fq_width`` = 2 Hz,
pactools' default, kept explicit here) and the amplitude signal is not band-passed at all: an
order-10 driven AR model is fitted to it and its spectrum is evaluated at ``high_fq_range``.
So the amplitude "band" is exactly the evaluation grid; we restrict that grid to ``<= f_high``
(``high_fq_width`` is unused by this method).

Summary statistic ("mi"): the mean of ``comod_`` over the phase x amplitude grid (phase step 1 Hz,
amplitude step 2 Hz by default); the peak value and its (phase, amplitude) frequency are recorded
too. Significance: the amplitude-providing signal is circularly shifted by a random lag drawn
uniformly from [1 s, segment length - 1 s]; ``p = (1 + #{surrogate >= observed}) / (n + 1)``.

Modes (from ``bandwidth.coupling_allowed``): ``chan_80_100`` = phase 5-25 Hz / amplitude 80-100 Hz;
``beta_lowgamma`` = phase 13-30 Hz / amplitude 30 Hz to the channel's ``f_high``; ``off`` = nothing
is computed.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from .bandwidth import coupling_allowed, usable_range
from .io.base import ClipSource
from .qc.masks import channel_mask
from .runrecord import write_run_record

_PHASE_BANDS = {"chan_80_100": (5, 25), "beta_lowgamma": (13, 30)}
_LOW_FQ_WIDTH = 2.0  # pactools default, set deliberately
_DEFAULT_F_HIGH = 50  # lowest f_high a beta_lowgamma channel can have (low-pass 60 Hz)
_MODE_RANK = {"off": 0, "beta_lowgamma": 1, "chan_80_100": 2}
COLUMNS = ["patient", "clip_id", "timestamp", "kind", "channel", "lowpass_hz", "mode", "status",
           "phase_band", "amp_band", "mi", "mi_peak", "p_surrogate",
           "peak_phase_hz", "peak_amp_hz", "segment_s", "n_surrogates"]


def _grid(lo, hi, step):
    """Frequencies lo, lo+step, ... never beyond hi."""
    n = int(np.floor((hi - lo) / step + 1e-9))
    return lo + step * np.arange(n + 1)


def _bands(mode, f_high):
    if mode == "chan_80_100":
        return _PHASE_BANDS[mode], (80, 100)
    if mode == "beta_lowgamma":
        return _PHASE_BANDS[mode], (30, _DEFAULT_F_HIGH if f_high is None else f_high)
    raise ValueError(f"unknown coupling mode {mode!r}")


def _longest_run(mask: np.ndarray) -> tuple[int, int]:
    """[i0, i1) of the longest run of False in ``mask`` (empty (0, 0) if none)."""
    free = np.concatenate([[False], ~np.asarray(mask, bool), [False]]).astype(np.int8)
    d = np.diff(free)
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    if starts.size == 0:
        return 0, 0
    k = int(np.argmax(ends - starts))
    return int(starts[k]), int(ends[k])


def _comodulogram(low, high, fs, phase_f, amp_f):
    from pactools import Comodulogram

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        cm = Comodulogram(fs=fs, low_fq_range=phase_f, low_fq_width=_LOW_FQ_WIDTH,
                          high_fq_range=amp_f, method="duprelatour", progress_bar=False,
                          random_state=0)  # driver extraction uses randomness
        cm.fit(low, high)
    return np.asarray(cm.comod_, float)


def _pac(x_phase, x_amp, mask, fs, mode, n_surrogates, seed, f_high, min_segment_s,
         phase_step, amp_step):
    if mode == "off":
        return {"mode": "off"}
    (p_lo, p_hi), (a_lo, a_hi) = _bands(mode, f_high)
    i0, i1 = _longest_run(mask)
    if (i1 - i0) / fs < min_segment_s:
        return {"mode": mode, "status": "too_short"}
    low = np.asarray(x_phase, float)[i0:i1]
    high = np.asarray(x_amp, float)[i0:i1]
    phase_f, amp_f = _grid(p_lo, p_hi, phase_step), _grid(a_lo, a_hi, amp_step)
    comod = _comodulogram(low, high, fs, phase_f, amp_f)
    obs = float(comod.mean())
    ip, ia = np.unravel_index(int(np.argmax(comod)), comod.shape)
    p = float("nan")
    if n_surrogates > 0:
        rng = np.random.default_rng(seed)
        n = high.size
        lags = rng.integers(int(round(fs)), n - int(round(fs)) + 1, size=n_surrogates)
        surr = np.array([_comodulogram(low, np.roll(high, int(g)), fs, phase_f, amp_f).mean()
                         for g in lags])
        p = float((1 + np.sum(surr >= obs)) / (n_surrogates + 1))
    return {"mode": mode, "status": "ok", "phase_band": (p_lo, p_hi),
            "amp_band": (a_lo, float(amp_f[-1]) if amp_f[-1] != int(amp_f[-1]) else int(amp_f[-1])),
            "mi": obs, "mi_peak": float(comod[ip, ia]), "peak_phase_hz": float(phase_f[ip]),
            "peak_amp_hz": float(amp_f[ia]), "p_surrogate": p, "n_surrogates": n_surrogates,
            "segment_s": (i1 - i0) / fs}


def local_pac(x: np.ndarray, mask: np.ndarray, fs: float, mode: str, n_surrogates: int = 200,
              seed: int = 0, *, f_high: float | None = None, min_segment_s: float = 30,
              phase_step: float = 1, amp_step: float = 2) -> dict:
    """Within-channel PAC on the longest unmasked segment (>= ``min_segment_s``).

    ``f_high`` (the channel's usable upper edge) caps the ``beta_lowgamma`` amplitude band;
    None means 50 Hz, the lowest value that mode can have. ``off`` returns ``{"mode": "off"}``;
    no usable segment returns ``{"mode": mode, "status": "too_short"}``.
    """
    return _pac(x, x, mask, fs, mode, n_surrogates, seed, f_high, min_segment_s,
                phase_step, amp_step)


def cross_pac(x_phase: np.ndarray, x_amp: np.ndarray, mask: np.ndarray, fs: float, mode: str,
              n_surrogates: int = 200, seed: int = 0, *, f_high: float | None = None,
              min_segment_s: float = 30, phase_step: float = 1, amp_step: float = 2) -> dict:
    """PAC between channels: phase of ``x_phase`` modulating amplitude of ``x_amp`` (one
    direction; call twice for both). ``mask`` is the union of the two channels' masks."""
    return _pac(x_phase, x_amp, mask, fs, mode, n_surrogates, seed, f_high, min_segment_s,
                phase_step, amp_step)


def _band_str(b):
    return None if b is None else f"{b[0]:g}-{b[1]:g}"


def _row(clip, kind, channel, lowpass, res, status=None):
    res = dict(res)
    if status is not None:
        res["status"] = status
    nan = float("nan")
    return {"patient": clip.patient, "clip_id": clip.clip_id, "timestamp": clip.timestamp,
            "kind": kind, "channel": channel, "lowpass_hz": nan if lowpass is None else lowpass,
            "mode": res["mode"], "status": res["status"],
            "phase_band": _band_str(res.get("phase_band")), "amp_band": _band_str(res.get("amp_band")),
            "mi": res.get("mi", nan), "mi_peak": res.get("mi_peak", nan),
            "p_surrogate": res.get("p_surrogate", nan), "peak_phase_hz": res.get("peak_phase_hz", nan),
            "peak_amp_hz": res.get("peak_amp_hz", nan), "segment_s": res.get("segment_s", nan),
            "n_surrogates": res.get("n_surrogates", nan)}


def select_clips(keys: list[tuple[str, pd.Timestamp, str]], max_per_patient: int) -> tuple[set, dict]:
    """Choose at most ``max_per_patient`` clips per patient: sort by timestamp (clip id breaks
    ties) and take evenly spaced indices, so the choice is deterministic and spans the whole
    recording. ``keys`` = (patient, timestamp, clip_id). Returns (selected ``(patient, clip_id)``
    pairs, per-patient ``{"n_clips_available", "n_clips_used"}``). Selection is keyed on the pair,
    so clip ids that repeat across patients (per-patient numbering) do not leak between them."""
    by_patient: dict[str, list] = {}
    for patient, ts, cid in keys:
        by_patient.setdefault(patient, []).append((ts, cid))
    chosen, counts = set(), {}
    for patient, items in by_patient.items():
        items.sort()
        n = len(items)
        idx = np.arange(n) if n <= max_per_patient else np.round(
            np.linspace(0, n - 1, max_per_patient)).astype(int)
        chosen.update((patient, items[i][1]) for i in idx)
        counts[patient] = {"n_clips_available": n, "n_clips_used": len(idx)}
    return chosen, counts


def coupling_table(source: ClipSource, cfg: dict, out_dir: Path) -> pd.DataFrame:
    """PAC for every scheduled clip: one ``local`` row per channel and one ``cross`` row per
    ordered channel pair whose locations are both known and differ. ChannelInfo has no lead id,
    so "different lead" is approximated by "different location". At most
    ``coupling.max_clips_per_patient`` scheduled clips per patient are analysed (``select_clips``).
    In ``beta_lowgamma`` the phase band's top (30 Hz) touches the amplitude band's bottom (30 Hz),
    as specified.

    Gating is per channel from that channel's own filter settings (never cached per patient); a
    cross pair needs both channels allowed and runs the lesser mode with the smaller ``f_high``.
    Gated rows have ``mode="off"``, ``status="gated"`` and NaN values; masking failures give
    ``status`` ``flat_signal`` / ``too_short`` (mode kept). Writes ``coupling.csv`` and a run record.
    """
    cc = cfg["coupling"]
    kw = dict(n_surrogates=cc["n_surrogates"], min_segment_s=cc["min_segment_s"],
              phase_step=cc.get("phase_step_hz", 1), amp_step=cc.get("amp_step_hz", 2))
    rows, counter = [], 0

    def seed():
        nonlocal counter
        counter += 1
        return int(np.random.SeedSequence([cc["seed"], counter]).generate_state(1)[0])

    keys = [(c.patient, c.timestamp, c.clip_id) for c in source.clips() if c.trigger == "scheduled"]
    chosen, clip_counts = select_clips(keys, cc["max_clips_per_patient"])
    for clip in source.clips():
        if clip.trigger != "scheduled" or (clip.patient, clip.clip_id) not in chosen:
            continue
        chans = []
        for x, ch in zip(clip.data, clip.channels):
            mask, reason = channel_mask(x, clip.fs, cfg)
            chans.append(dict(x=x, ch=ch, mask=mask, reason=reason, mode=coupling_allowed(ch.filters),
                              f_high=usable_range(ch.filters, cfg)[1]))
        for c in chans:
            ch = c["ch"]
            if c["mode"] == "off":
                res, status = {"mode": "off"}, "gated"
            elif c["reason"] is not None:
                res, status = {"mode": c["mode"]}, c["reason"]
            else:
                res, status = local_pac(c["x"], c["mask"], clip.fs, c["mode"], seed=seed(),
                                        f_high=c["f_high"], **kw), None
            rows.append(_row(clip, "local", ch.label, ch.filters.lowpass_hz, res, status))
        for i, a in enumerate(chans):
            for j, b in enumerate(chans):
                la, lb = a["ch"].location, b["ch"].location
                if i == j or "unknown" in (la, lb) or la == lb:
                    continue
                label = f"{a['ch'].label}→{b['ch'].label}"
                lps = [a["ch"].filters.lowpass_hz, b["ch"].filters.lowpass_hz]
                lp = None if None in lps else min(lps)
                if "off" in (a["mode"], b["mode"]):
                    res, status = {"mode": "off"}, "gated"
                else:
                    mode = min(a["mode"], b["mode"], key=_MODE_RANK.get)
                    reason = a["reason"] or b["reason"]
                    if reason is not None:
                        res, status = {"mode": mode}, reason
                    else:
                        res, status = cross_pac(a["x"], b["x"], a["mask"] | b["mask"], clip.fs,
                                                mode, seed=seed(),
                                                f_high=min(a["f_high"], b["f_high"]), **kw), None
                rows.append(_row(clip, "cross", label, lp, res, status))
    df = pd.DataFrame(rows, columns=COLUMNS)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "coupling.csv", index=False)
    write_run_record(out_dir, cfg, "coupling", extra={
        "coupling": {"method": "duprelatour", "low_fq_width_hz": _LOW_FQ_WIDTH,
                     "phase_step_hz": kw["phase_step"], "amp_step_hz": kw["amp_step"],
                     "n_surrogates": kw["n_surrogates"], "seed": cc["seed"],
                     "min_segment_s": kw["min_segment_s"], "summary": "mean comod_ over grid"},
        "n_rows": len(df), "max_clips_per_patient": cc["max_clips_per_patient"],
        "clips_per_patient": clip_counts})
    return df
