"""Acceptance harness (spec 5.9): the gate that must pass before any patient clip is processed.

``run_acceptance(cfg, k)`` returns one row per test (``test, value, threshold, passed,
comparison, detail``) and writes nothing; the supporting tables ride along in ``DataFrame.attrs``
(``false_rates``, ``recovery``, ``recovery_bursts``, ``sensitivity_curve``) for the CLI to save.

Recovery protocol (controller ruling): clips at low-pass 90 / high-pass 4, one channel, five beta
bursts each (15-25 Hz, 4-8 cycles, amp_ratio = 2k, non-overlapping with >= 0.5 s gaps, >= 1 s
from the clip ends), 40 clips per exponent. Each clip goes through the production path
(``prepare_channel`` -> ``detect_bursts`` at ``k``, beta band). A detection matches a planted
burst when their spans overlap by >= 50% of the planted span and its peak lies in beta;
matching is one-to-one (largest overlap first).

``rate recovery = all beta detections / planted bursts`` on the planted channel, matched or not:
the quantity the pipeline reports is a burst *rate*, so a false detection inflates it exactly
as it would in patient data, and a missed burst deflates it; extra detections count against
the ratio. ``matched_frac`` (sensitivity) is reported beside it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from rnsbursts.bandwidth import band_plan, coupling_allowed, usable_range
from rnsbursts.bursts import CAL_EXPONENTS, calibration_table, detect_bursts, prepare_channel
from rnsbursts.io.synthetic import PlantedBurst, StimSpec, make_clip
from rnsbursts.qc.masks import channel_mask
from rnsbursts.types import Burst, FilterSettings

SENSITIVITY_MULTS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)


# ------------------------------------------------------------------------------ matching

def match_bursts(detections: list[Burst], planted: list[PlantedBurst],
                 band: tuple[float, float]) -> list[int | None]:
    """For each planted burst, the index of its matched detection (or None), one-to-one."""
    cands = []
    for i, p in enumerate(planted):
        p0, p1 = p.onset_s, p.onset_s + p.n_cycles / p.freq_hz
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
                    highpass_hz: float = 4, dur_s: float = 90.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Planted-burst recovery at one amplitude (see module docstring).

    Returns ``(summary, per_burst)``. ``summary``: one row per exponent with ``planted,
    detected, matched, extra, ratio (= detected / planted), matched_frac,
    median_abs_onset_err_s``. ``per_burst``: one row per planted burst with ``matched`` and
    ``onset_err_s`` / ``offset_err_s`` (detection minus planted; NaN when unmatched).
    Clip j uses ``default_rng([seed, 1, round(10*exponent), j])``: the noise and burst layout do
    not depend on ``amp_ratio``, so a sensitivity curve is paired across amplitudes.
    """
    fs = float(cfg["fs"])
    beta = tuple(cfg["bands"]["beta"])
    filt = FilterSettings(lowpass_hz, highpass_hz)
    mc = cfg["bursts"]["min_cycles"]
    per, summ = [], []
    for expo in exponents:
        planted_n = detected_n = matched_n = 0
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
            m = match_bursts(dets, planted, beta)
            planted_n += len(planted)
            detected_n += len(dets)
            matched_n += sum(x is not None for x in m)
            for p, idx in zip(planted, m):
                d = dets[idx] if idx is not None else None
                per.append(dict(
                    exponent=float(expo), clip=j, amp_ratio=amp_ratio, onset_s=p.onset_s,
                    n_cycles=p.n_cycles, freq_hz=p.freq_hz, matched=d is not None,
                    onset_err_s=(d.onset_s - p.onset_s) if d else np.nan,
                    offset_err_s=(d.offset_s - (p.onset_s + p.n_cycles / p.freq_hz)) if d else np.nan,
                    det_peak_freq_hz=d.peak_freq_hz if d else np.nan,
                ))
        errs = pd.DataFrame(per)
        errs = errs[(errs.exponent == float(expo)) & errs.matched]
        summ.append(dict(
            exponent=float(expo), amp_ratio=amp_ratio, planted=planted_n, detected=detected_n,
            matched=matched_n, extra=detected_n - matched_n, ratio=detected_n / planted_n,
            matched_frac=matched_n / planted_n,
            median_abs_onset_err_s=float(errs.onset_err_s.abs().median()) if len(errs) else np.nan,
        ))
    return pd.DataFrame(summ), pd.DataFrame(per)


def sensitivity_curve(cfg: dict, k: float, seed: int = 0, n_clips: int = 10,
                      mults=SENSITIVITY_MULTS) -> pd.DataFrame:
    """Recovery vs amp_ratio from k to 4k (not pass/fail); one row per exponent x amplitude."""
    parts = []
    for m in mults:
        s, _ = recovery_trials(cfg, k, amp_ratio=m * k, seed=seed, n_clips=n_clips)
        s.insert(1, "amp_mult", m)
        parts.append(s)
    return pd.concat(parts, ignore_index=True)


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

def run_acceptance(cfg: dict, k: float, seed: int = 0, n_clips_per_condition: int = 20,
                   n_recovery_clips: int = 40, n_sensitivity_clips: int = 40) -> pd.DataFrame:
    """Acceptance report at a frozen ``k`` (spec 5.9); every row must pass before patient data.

    Rows: ``false_rate`` (worst condition x band rate on fresh pure-1/f clips, <= limit),
    ``rate_recovery`` (max over exponents of |detected/planted - 1| at amp_ratio 2k, <= 0.10),
    ``onset_error`` (max over exponents of the median |onset error| of matched bursts,
    <= 0.050 s), ``stim_coverage_125`` / ``stim_coverage_200`` (>= 0.95), ``coupling_gate`` and
    ``bandwidth_rules`` (0 violations). Writes nothing.
    """
    limit = cfg["bursts"]["max_false_rate_per_s"]
    fr = calibration_table(cfg, seed=seed, n_clips_per_condition=n_clips_per_condition, ks=[k])
    worst = fr.loc[fr.rate_per_s.idxmax()]
    rows = [_row("false_rate", worst.rate_per_s, limit, "<=",
                 f"worst: exp {worst.exponent}, lp {worst.lowpass_hz}, {worst.band}; "
                 f"{int(fr.n_bursts.sum())} detections in {fr.valid_s.sum():.0f} band-s")]
    rec, rec_b = recovery_trials(cfg, k, amp_ratio=2 * k, seed=seed, n_clips=n_recovery_clips)
    rows.append(_row("rate_recovery", float((rec.ratio - 1).abs().max()), 0.10, "<=",
                     "detected/planted: " + "; ".join(
                         f"exp {r.exponent}: {r.ratio:.3f} ({r.detected}/{r.planted}, "
                         f"matched {r.matched})" for r in rec.itertuples())))
    rows.append(_row("onset_error", float(rec.median_abs_onset_err_s.max()), 0.050, "<=",
                     "median |onset error| s: " + "; ".join(
                         f"exp {r.exponent}: {r.median_abs_onset_err_s:.4f}" for r in rec.itertuples())))
    rows += stim_rows(cfg, seed)
    rows += gate_rows(cfg)
    rep = pd.DataFrame(rows, columns=["test", "value", "threshold", "passed", "comparison", "detail"])
    rep.attrs.update(
        k=float(k), seed=seed, false_rates=fr, recovery=rec, recovery_bursts=rec_b,
        sensitivity_curve=sensitivity_curve(cfg, k, seed=seed, n_clips=n_sensitivity_clips),
    )
    return rep
