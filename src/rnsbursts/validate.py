"""Acceptance harness (spec 5.9): the gate that must pass before any patient clip is processed.

``run_acceptance(cfg, k)`` (``k`` = per-band mapping) returns one row per test (``test, value,
threshold, passed, comparison, detail``) and writes nothing; supporting tables ride along in
``DataFrame.attrs`` (``false_rates``, ``sensitivity_curve``, ``recovery_bursts``) for the CLI.

Rows (controller rulings after the first acceptance run):

* ``false_rate`` - fresh-seed pure 1/f clips at each band's own k, every condition x band: fail
  only if the count is significantly above ``max_false_rate_per_s`` x valid seconds (one-sided
  exact Poisson test, p < 0.05 per condition x band, no multiplicity correction). Value = the
  smallest p.
* ``detection_floor`` - A90: the smallest multiple m of k_beta (m in 1.0..4.0 by 0.5) at which,
  for every exponent, ``sensitivity`` (matched / planted) >= 0.90 and
  ``|false_corrected_ratio - 1|`` <= 0.10, where
  ``false_corrected_ratio = (all detections - false_rate x valid_s) / planted`` and the false rate
  is that run's pure-noise beta rate at k_beta for the same exponent and filter setting.
  Threshold A90 <= 4.0; not found = fail (value inf).
* ``onset_error`` - at m = A90, max over exponents of the median |onset error| <= 0.050 s.
* ``stim_coverage_125/200``, ``coupling_gate``, ``bandwidth_rules`` - Task 3/4 rules.

Recovery protocol: clips at low-pass 90 / high-pass 4, one channel, five beta bursts each (15-25
Hz, 4-8 cycles, non-overlapping with >= 0.5 s gaps, >= 1 s from the clip ends), 40 clips per
exponent, production path (``prepare_channel`` -> ``detect_bursts`` at k_beta). A planted burst's
reference span is its Hann half-amplitude span, [start + T/4, start + 3T/4] with T the window
length; a detection matches when it overlaps >= 50% of that span and its peak lies in beta
(one-to-one, largest overlap first); onset error = detected onset - (start + T/4).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from rnsbursts.bandwidth import band_plan, coupling_allowed, usable_range
from rnsbursts.bursts import (
    CAL_EXPONENTS, _valid_seconds, calibration_table, detect_bursts, prepare_channel,
)
from rnsbursts.io.synthetic import PlantedBurst, StimSpec, make_clip
from rnsbursts.qc.masks import channel_mask
from rnsbursts.types import Burst, FilterSettings

SENSITIVITY_MULTS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
FLOOR_SENSITIVITY = 0.90
FLOOR_RATIO_TOL = 0.10
FLOOR_MAX_MULT = 4.0
ONSET_MAX_S = 0.050
POISSON_ALPHA = 0.05


# ------------------------------------------------------------------------------ matching

def reference_span(p: PlantedBurst) -> tuple[float, float]:
    """Hann half-amplitude span of a planted burst: [start + T/4, start + 3T/4]."""
    t = p.n_cycles / p.freq_hz
    return p.onset_s + t / 4, p.onset_s + 3 * t / 4


def match_bursts(detections: list[Burst], planted: list[PlantedBurst],
                 band: tuple[float, float]) -> list[int | None]:
    """For each planted burst, the index of its matched detection (or None), one-to-one:
    overlap >= 50% of the planted reference span, detection peak inside ``band``."""
    cands = []
    for i, p in enumerate(planted):
        p0, p1 = reference_span(p)
        for j, d in enumerate(detections):
            if not band[0] <= d.peak_freq_hz <= band[1]:
                continue
            ov = min(p1, d.offset_s) - max(p0, d.onset_s)
            if ov >= 0.5 * (p1 - p0) - 1e-9:
                cands.append((-ov / (p1 - p0), i, j))
    out: list[int | None] = [None] * len(planted)
    used = set()
    for _, i, j in sorted(cands):
        if out[i] is None and j not in used:
            out[i] = j
            used.add(j)
    return out


# ------------------------------------------------------------------------------ recovery

def _plant(rng, n_bursts, dur_s, fband=(15.0, 25.0), cycles=(4.0, 8.0), amp_ratio=1.0, gap_s=0.5):
    out, taken = [], []
    while len(out) < n_bursts:
        f = float(rng.uniform(*fband))
        cyc = float(rng.uniform(*cycles))
        d = cyc / f
        on = float(rng.uniform(1.0, dur_s - 1.0 - d))
        if all(on + d + gap_s <= a or on >= b + gap_s for a, b in taken):
            taken.append((on, on + d))
            out.append(PlantedBurst(0, on, cyc, f, amp_ratio))
    return sorted(out, key=lambda b: b.onset_s)


def recovery_trials(cfg: dict, k: float, amp_ratio: float, seed: int = 0, n_clips: int = 40,
                    exponents=CAL_EXPONENTS, n_bursts: int = 5, lowpass_hz: float = 90,
                    highpass_hz: float = 4, dur_s: float = 90.0,
                    false_rates: dict[float, float] | None = None,
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Planted-burst recovery at one amplitude with the beta threshold ``k`` (module docstring).

    Returns ``(summary, per_burst)``. ``summary``: one row per exponent with ``planted,
    detected, matched, extra, valid_s, ratio (= detected / planted), sensitivity
    (= matched / planted), false_rate_per_s, expected_false, false_corrected_ratio,
    median_abs_onset_err_s``; the last three are NaN unless ``false_rates`` ({exponent: pure-noise
    beta rate per valid second at this k and filter setting}) is given. ``per_burst``: one row
    per planted burst with ``matched`` and ``onset_err_s`` / ``offset_err_s`` (detection minus
    the half-amplitude reference points; NaN when unmatched).
    Clip j uses ``default_rng([seed, 1, round(10*exponent), j])``: noise and burst layout do not
    depend on ``amp_ratio``, so a sensitivity curve is paired across amplitudes.
    """
    fs = float(cfg["fs"])
    beta = tuple(cfg["bands"]["beta"])
    filt = FilterSettings(lowpass_hz, highpass_hz)
    mc = cfg["bursts"]["min_cycles"]
    per, summ = [], []
    for expo in exponents:
        planted_n = detected_n = matched_n = 0
        valid_s = 0.0
        errs = []
        for j in range(n_clips):
            rng = np.random.default_rng([seed, 1, int(round(10 * expo)), j])
            planted = _plant(rng, n_bursts, dur_s, amp_ratio=amp_ratio)
            clip, _ = make_clip(rng, exponent=expo, bursts=planted, lowpass_hz=lowpass_hz,
                                highpass_hz=highpass_hz, dur_s=dur_s, n_channels=1, fs=fs)
            prep = prepare_channel(clip.data[0], fs, filt, cfg, bands=("beta",))
            if prep.reason is not None:
                raise RuntimeError(f"recovery clip dropped by QC: {prep.reason}")
            band = prep.bands["beta"]
            dets = detect_bursts(prep.power, prep.freqs, prep.ap_psd, prep.invalid, fs, band, k,
                                 mc, "CH1", "beta")
            valid_s += _valid_seconds(prep.invalid, prep.freqs, band, fs)
            m = match_bursts(dets, planted, beta)
            planted_n += len(planted)
            detected_n += len(dets)
            matched_n += sum(x is not None for x in m)
            for p, idx in zip(planted, m):
                d = dets[idx] if idx is not None else None
                r0, r1 = reference_span(p)
                if d is not None:
                    errs.append(d.onset_s - r0)
                per.append(dict(
                    exponent=float(expo), clip=j, amp_ratio=amp_ratio, onset_s=p.onset_s,
                    n_cycles=p.n_cycles, freq_hz=p.freq_hz, ref_onset_s=r0, ref_offset_s=r1,
                    matched=d is not None,
                    onset_err_s=(d.onset_s - r0) if d else np.nan,
                    offset_err_s=(d.offset_s - r1) if d else np.nan,
                    det_peak_freq_hz=d.peak_freq_hz if d else np.nan,
                ))
        fr = np.nan if false_rates is None else float(false_rates[float(expo)])
        exp_false = fr * valid_s
        summ.append(dict(
            exponent=float(expo), amp_ratio=amp_ratio, planted=planted_n, detected=detected_n,
            matched=matched_n, extra=detected_n - matched_n, valid_s=valid_s,
            ratio=detected_n / planted_n, sensitivity=matched_n / planted_n,
            false_rate_per_s=fr, expected_false=exp_false,
            false_corrected_ratio=(detected_n - exp_false) / planted_n,
            median_abs_onset_err_s=float(np.median(np.abs(errs))) if errs else np.nan,
        ))
    return pd.DataFrame(summ), pd.DataFrame(per)


def sensitivity_curve(cfg: dict, k: float, seed: int = 0, n_clips: int = 40,
                      mults=SENSITIVITY_MULTS, false_rates: dict[float, float] | None = None,
                      ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Recovery vs amp_ratio = m x k (beta k) for m in ``mults``; ``(curve, per_burst)``,
    both with an ``amp_mult`` column."""
    parts, bursts = [], []
    for m in mults:
        s, b = recovery_trials(cfg, k, amp_ratio=m * k, seed=seed, n_clips=n_clips,
                               false_rates=false_rates)
        s.insert(1, "amp_mult", m)
        b.insert(1, "amp_mult", m)
        parts.append(s)
        bursts.append(b)
    return pd.concat(parts, ignore_index=True), pd.concat(bursts, ignore_index=True)


def detection_floor(curve: pd.DataFrame) -> float:
    """A90: smallest ``amp_mult`` at which every exponent has sensitivity >= 0.90 and
    |false_corrected_ratio - 1| <= 0.10; ``inf`` if none."""
    ok = (curve.sensitivity >= FLOOR_SENSITIVITY) & (
        (curve.false_corrected_ratio - 1).abs() <= FLOOR_RATIO_TOL + 1e-12)
    good = ok.groupby(curve.amp_mult).all()
    good = good[good]
    return float(good.index.min()) if len(good) else float("inf")


def false_rate_pvalues(table: pd.DataFrame, limit: float) -> pd.DataFrame:
    """Adds ``expected_at_limit`` and ``p_value`` = P(X >= n_bursts) for X ~ Poisson(limit x
    valid_s): small p means significantly more false bursts than the target allows."""
    from scipy.stats import poisson

    out = table.copy()
    out["expected_at_limit"] = limit * out.valid_s
    out["p_value"] = poisson.sf(out.n_bursts - 1, out.expected_at_limit)
    return out


# ------------------------------------------------------------------------------ gate rows

def _row(test, value, threshold, comparison, detail=""):
    passed = value <= threshold if comparison == "<=" else value >= threshold
    return dict(test=test, value=float(value), threshold=float(threshold), passed=bool(passed),
                comparison=comparison, detail=detail)


def stim_rows(cfg: dict, seed: int = 0, exponents=CAL_EXPONENTS) -> list[dict]:
    """Coverage of planted 400 uV stimulation (125 Hz; 200 Hz aliasing to 50 Hz) by the
    production QC mask (``channel_mask``), worst case over exponents; as in Task 4."""
    fs = float(cfg["fs"])
    rows = []
    for freq in (125, 200):
        cov = {}
        for expo in exponents:
            rng = np.random.default_rng([seed, 2, freq, int(round(10 * expo))])
            clip, truth = make_clip(rng, exponent=expo, n_channels=1, fs=fs,
                                    stim=[StimSpec(freq, 20, 1.0, 400), StimSpec(freq, 60, 5.0, 400)])
            mask, _ = channel_mask(clip.data[0], fs, cfg)
            cov[expo] = float(mask[truth["stim_mask"]].mean())
        worst = min(cov.values())
        rows.append(_row(f"stim_coverage_{freq}", worst, 0.95, ">=",
                         "; ".join(f"exp {e}: {v:.4f}" for e, v in cov.items())))
    return rows


def _expected_plan(lp, hp, cfg):
    """Task 3 bandwidth rules re-derived from the global constraints (independent of band_plan)."""
    r = cfg["rns"]
    b = cfg["bands"]
    hp_e = r["default_highpass"] if hp is None else hp
    lp_e = r["default_lowpass"] if lp is None else lp
    f_low, f_high = hp_e + 2, min(lp_e - 10, b["gamma_cap_hz"])
    lo, hi = max(b["beta"][0], f_low), min(b["beta"][1], f_high)
    if hi - lo < b["beta_min_width_hz"]:
        return (f_low, f_high), {}
    plan = {"beta": (lo, hi)}
    if lp is not None and lp >= 90:
        plan["low_gamma"] = (b["beta"][1], f_high)
    elif lp == 60:
        plan["low_gamma_narrow"] = tuple(b["low_gamma_narrow"])
    return (f_low, f_high), plan


def gate_rows(cfg: dict) -> list[dict]:
    """``coupling_gate``: 80-100 Hz coupling off for every low-pass below 120 Hz (and unknown),
    on at 120. ``bandwidth_rules``: ``usable_range`` and ``band_plan`` equal the rules re-derived
    for every low-pass x high-pass setting (and unknowns). Value = number of violations."""
    lps = list(cfg["rns"]["lowpass_settings"]) + [None]
    hps = list(cfg["rns"]["highpass_settings"]) + [None]
    bad_c, bad_b = [], []
    for lp in lps:
        for hp in hps:
            f = FilterSettings(lp, hp)
            want_on = lp is not None and lp >= 120
            if (coupling_allowed(f) == "chan_80_100") != want_on:
                bad_c.append(f"lp={lp},hp={hp}")
            rng_exp, plan_exp = _expected_plan(lp, hp, cfg)
            got = {kk: tuple(v) for kk, v in band_plan(f, cfg).items()}
            if tuple(usable_range(f, cfg)) != rng_exp or got != plan_exp:
                bad_b.append(f"lp={lp},hp={hp}: got {got}, want {plan_exp}")
    n = len(lps) * len(hps)
    return [
        _row("coupling_gate", len(bad_c), 0, "<=", f"{n} settings; violations: {bad_c}"),
        _row("bandwidth_rules", len(bad_b), 0, "<=", f"{n} settings; violations: {bad_b}"),
    ]


# ------------------------------------------------------------------------------ report

def run_acceptance(cfg: dict, k: dict[str, float], seed: int = 0, n_clips_per_condition: int = 20,
                   n_recovery_clips: int = 40) -> pd.DataFrame:
    """Acceptance report at frozen per-band ``k`` (spec 5.9, rows in the module docstring);
    every row must pass before patient data. Writes nothing."""
    if not isinstance(k, dict) or "beta" not in k:
        raise ValueError("run_acceptance: k must be a per-band mapping containing 'beta'")
    limit = cfg["bursts"]["max_false_rate_per_s"]
    fr = calibration_table(cfg, seed=seed, n_clips_per_condition=n_clips_per_condition,
                           ks=sorted(set(k.values())))
    missing = set(fr.band) - set(k)
    if missing:
        raise ValueError(f"run_acceptance: no k for bands {sorted(missing)}")
    fr = fr[fr.k == fr.band.map(k)].reset_index(drop=True)
    fr = false_rate_pvalues(fr, limit)
    w = fr.loc[fr.p_value.idxmin()]
    rows = [_row("false_rate", w.p_value, POISSON_ALPHA, ">=",
                 f"one-sided Poisson vs {limit}/s per condition x band; min p at exp {w.exponent}, "
                 f"lp {w.lowpass_hz}, {w.band}: {int(w.n_bursts)} vs {w.expected_at_limit:.1f} "
                 f"expected ({w.rate_per_s:.4f}/s); max rate {fr.rate_per_s.max():.4f}/s")]

    kb = k["beta"]
    beta90 = fr[(fr.band == "beta") & (fr.lowpass_hz == 90) & (fr.highpass_hz == 4)]
    rates = dict(zip(beta90.exponent.astype(float), beta90.rate_per_s))
    curve, bursts = sensitivity_curve(cfg, kb, seed=seed, n_clips=n_recovery_clips, false_rates=rates)
    a90 = detection_floor(curve)
    at = curve[curve.amp_mult == a90]
    rows.append(_row("detection_floor", a90, FLOOR_MAX_MULT, "<=",
                     f"A90 in multiples of k_beta={kb}; at A90: " + "; ".join(
                         f"exp {r.exponent}: sens {r.sensitivity:.3f}, corr ratio "
                         f"{r.false_corrected_ratio:.3f}" for r in at.itertuples())))
    if np.isfinite(a90):
        onset = float(at.median_abs_onset_err_s.max())
        det = "median |onset error| s at A90: " + "; ".join(
            f"exp {r.exponent}: {r.median_abs_onset_err_s:.4f}" for r in at.itertuples())
    else:
        onset, det = float("inf"), "no A90 within 4 x k_beta"
    rows.append(_row("onset_error", onset, ONSET_MAX_S, "<=", det))
    rows += stim_rows(cfg, seed)
    rows += gate_rows(cfg)
    rep = pd.DataFrame(rows, columns=["test", "value", "threshold", "passed", "comparison", "detail"])
    rep.attrs.update(k=dict(k), seed=seed, a90=a90, false_rates=fr, sensitivity_curve=curve,
                     recovery_bursts=bursts)
    return rep
