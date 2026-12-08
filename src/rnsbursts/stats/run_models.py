"""Statistical models for the day/night beta-burst result (spec 5.7).

Engines, chosen per analysis by ``run_models``:

- ``glmmTMB`` (default): ``models.R`` via ``Rscript``; data go out as a temporary CSV and results
  come back as JSON. An R error raises ``RuntimeError`` with R's stderr; there is no silent
  fallback when R is present.
- ``statsmodels_fallback``: only when ``Rscript`` is not on PATH. Poisson mixed GLM (Laplace /
  MAP fit of ``PoissonBayesMixedGLM``), which has no offset and no overdispersion term; see
  ``_FALLBACK_CAVEATS``.
- ``permutation``: fewer than ``stats.min_patients_mixed`` day/night patients; a sign-flip test on
  per-patient mean night-minus-day differences.
"""
from __future__ import annotations

import itertools
import json
import logging
import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd

from rnsbursts.runrecord import write_run_record
from rnsbursts.timeofday import TZ, to_local

log = logging.getLogger(__name__)

R_SCRIPT = Path(__file__).with_name("models.R")
NIGHT_MODELS = ("primary", "duration", "aperiodic")      # BH family: night term of each
_R_NAMES = {"primary": "primary_nb", "duration": "duration_gamma", "aperiodic": "aperiodic_gaussian"}
_LOG_LINK = {"primary_nb", "primary_poisson", "duration_gamma", "slot_nb",
             "primary_poisson_mixed", "duration_lognormal_lmm"}
_R_COLUMNS = ["subset", "patient", "channel", "location", "epoch", "slot", "night", "usable_s",
              "burst_count", "dur_mean_s", "ap_exponent"]
_EST_COLUMNS = ["model", "term", "estimate", "se", "ci_low", "ci_high", "z", "p",
                "rate_ratio", "rr_ci_low", "rr_ci_high"]
_FALLBACK_CAVEATS = [
    "PoissonBayesMixedGLM has no offset: log(usable_s) (centred) enters as a covariate",
    "no overdispersion term: counts are treated as Poisson given the random effects, so SEs and "
    "p-values are likely too small for overdispersed counts",
    "SEs are posterior SDs from a Laplace (MAP) approximation, p-values from a normal approximation",
    "duration uses a Gaussian LMM on log(dur_mean_s) (ratio of geometric means), not a Gamma GLMM",
    "no Poisson comparison, DHARMa tests, per-location effects or location x night LRT",
]


# ------------------------------------------------------------------ helpers anyone may use

def bh_adjust(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values (step-up, capped at 1). NaNs stay NaN and do not count
    toward the number of tests. Index is preserved."""
    p = pd.Series(p, dtype=float)
    out = pd.Series(np.nan, index=p.index)
    ok = p.notna().to_numpy()
    m = int(ok.sum())
    if m == 0:
        return out
    v = p.to_numpy()[ok]
    order = np.argsort(v)
    scaled = v[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(scaled[::-1])[::-1]
    res = np.empty(m)
    res[order] = np.minimum(adj, 1.0)
    out.iloc[np.flatnonzero(ok)] = res
    return out


def lopo_splits(df: pd.DataFrame) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """Leave-one-patient-out (train, test) positional row indices, one split per patient (sorted).
    The only splitter any patient-level prediction may use."""
    patients = df["patient"].to_numpy()
    uniq = sorted(pd.unique(patients))
    if len(uniq) < 2:
        raise ValueError("lopo_splits needs at least 2 patients")
    for p in uniq:
        test = patients == p
        yield np.flatnonzero(~test), np.flatnonzero(test)


# ------------------------------------------------------------------ model data

def prepare_model_data(features: pd.DataFrame, clips: pd.DataFrame, keep: pd.Series,
                       epochs: pd.DataFrame, design: dict[str, str], tz: str = TZ) -> pd.DataFrame:
    """Rows for the models: beta band, scheduled clips, kept (peri-ictal), inside the epoch window,
    no roll-off flag, patient with a time design.

    ``clips`` is the clip table (``patient, clip_id, timestamp, trigger``) that ``keep`` is aligned
    to; ``epochs`` is ``tag_epochs`` output. Everything is joined on ``clip_id``. Adds ``night``
    (0/1), ``epoch``, ``design`` and ``slot`` (local clock hour "HH" for slot-design patients, else
    missing). Exclusions are logged and returned in ``df.attrs["excluded"]`` as
    ``{"rows": {reason: n}, "patients": {patient: reason}}``; a patient's reason is the step that
    removed its last rows. Nothing is written.
    """
    if clips["clip_id"].duplicated().any():
        raise ValueError("clip table: clip_id must be unique")
    if not keep.index.sort_values().equals(clips.index.sort_values()):
        raise ValueError("keep must be aligned to the clip table's index")
    keep_by_clip = pd.Series(keep.reindex(clips.index).astype(bool).to_numpy(),
                             index=clips["clip_id"].to_numpy())
    trig_by_clip = pd.Series(clips["trigger"].to_numpy(), index=clips["clip_id"].to_numpy())
    in_epochs = set(epochs["clip_id"])

    df = features.copy()
    cid = df["clip_id"]
    rolloff = df["rolloff_flag"].astype("boolean").fillna(False).astype(bool) \
        if "rolloff_flag" in df else pd.Series(False, index=df.index)
    steps = [
        ("not_beta", df["band"] != "beta"),
        ("no_clip_record", ~cid.isin(trig_by_clip.index)),
        ("not_scheduled", cid.map(trig_by_clip) != "scheduled"),
        ("periictal", ~cid.map(keep_by_clip).fillna(False).astype(bool)),
        ("outside_epoch_window", ~cid.isin(in_epochs)),
        ("rolloff_flag", rolloff),
        ("no_time_design", ~df["patient"].isin(set(design))),
        ("missing_outcome", df["burst_count"].isna() | ~(df["usable_s"] > 0)),
    ]
    alive = pd.Series(True, index=df.index)
    rows: dict[str, int] = {}
    patients: dict[str, str] = {}
    universe = list(dict.fromkeys(list(features["patient"]) + list(clips["patient"])))
    for p in universe:
        if p not in set(features["patient"]):
            patients[p] = "no_feature_rows"
    for reason, bad in steps:
        drop = alive & bad.fillna(True).astype(bool)
        rows[reason] = int(drop.sum())
        before = set(df.loc[alive, "patient"])
        alive &= ~drop
        for p in before - set(df.loc[alive, "patient"]):
            patients[p] = reason
    for reason, n in rows.items():
        if n:
            log.info("model data: %d rows excluded (%s)", n, reason)
    for p, reason in patients.items():
        log.warning("patient %s excluded from models: no rows left after %s", p, reason)

    out = df[alive].copy()
    ep = epochs.drop_duplicates("clip_id").set_index("clip_id")["epoch"]
    out["epoch"] = out["clip_id"].map(ep).astype(object)
    out["night"] = out["night"].astype(bool).astype(int)
    out["design"] = out["patient"].map(design)
    out["location"] = out["location"].fillna("unknown") if "location" in out else "unknown"
    out["slot"] = pd.Series(pd.NA, index=out.index, dtype=object)
    is_slot = out["design"] == "slot"
    if is_slot.any():
        hours = to_local(out.loc[is_slot, "timestamp"], tz).dt.hour
        out.loc[is_slot, "slot"] = hours.map(lambda h: f"{int(h):02d}")
    out = out.reset_index(drop=True)
    out.attrs["excluded"] = {"rows": rows, "patients": dict(sorted(patients.items()))}
    return out


# ------------------------------------------------------------------ permutation engine

def _sign_flip(diffs: np.ndarray, n_perm: int, seed: int) -> tuple[float, bool, float]:
    """Two-sided sign-flip test of mean(diffs) = 0. Exact when 2^n <= n_perm.
    Returns (p, exact, smallest attainable p)."""
    n = len(diffs)
    obs = abs(diffs.mean())
    tol = 1e-12 * max(1.0, obs)
    if 2 ** n <= n_perm:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))
        stats = np.abs(signs @ diffs / n)
        return float(np.mean(stats >= obs - tol)), True, 2.0 / 2 ** n
    rng = np.random.default_rng(seed)
    signs = rng.choice((1.0, -1.0), size=(n_perm, n))
    stats = np.abs(signs @ diffs / n)
    return float((1 + np.sum(stats >= obs - tol)) / (n_perm + 1)), False, 1.0 / (n_perm + 1)


def _per_patient_diff(md: pd.DataFrame, value: pd.Series) -> tuple[pd.Series, dict[str, str]]:
    d = md.assign(_v=value.to_numpy())
    d = d[np.isfinite(d["_v"])]
    means = d.groupby(["patient", "night"])["_v"].mean().unstack()
    dropped = {}
    for p in sorted(md["patient"].unique()):
        if p not in means.index or pd.isna(means.loc[p].get(1, np.nan)):
            dropped[p] = "no night rows"
        elif pd.isna(means.loc[p].get(0, np.nan)):
            dropped[p] = "no day rows"
    ok = [p for p in means.index if p not in dropped]
    return (means.loc[ok, 1] - means.loc[ok, 0]) if ok else pd.Series(dtype=float), dropped


def _permutation(md: pd.DataFrame, value: pd.Series, n_perm: int, seed: int) -> dict:
    diff, dropped = _per_patient_diff(md, value)
    res = dict(n_patients=int(len(diff)), dropped_patients=dropped, n_perm=n_perm, seed=seed,
               per_patient=diff.to_dict())
    if len(diff) == 0:
        return {**res, "mean_diff": np.nan, "rate_ratio": np.nan, "p": np.nan, "exact": False,
                "p_min": np.nan}
    p, exact, p_min = _sign_flip(diff.to_numpy(float), n_perm, seed)
    m = float(diff.mean())
    return {**res, "mean_diff": m, "rate_ratio": float(np.exp(m)), "p": p, "exact": exact,
            "p_min": p_min}


def permutation_day_night(model_data: pd.DataFrame, n_perm: int = 10000, seed: int = 0) -> dict:
    """Sign-flip test on per-patient mean of log((count + 0.5) / usable_s), night minus day.

    Patients lacking day or night rows are dropped (``dropped_patients``). Exact enumeration when
    2^n_patients <= n_perm, else ``n_perm`` seeded random flips with p = (1 + #extreme)/(n_perm + 1).
    ``rate_ratio`` = exp(mean difference); ``p_min`` is the smallest attainable p.
    """
    lr = np.log((model_data["burst_count"].astype(float) + 0.5) / model_data["usable_s"].astype(float))
    return _permutation(model_data, lr, n_perm, seed)


def _run_permutation(dn: pd.DataFrame, n_perm: int, seed: int) -> tuple[pd.DataFrame, dict]:
    pos = (dn["burst_count"] > 0) & (dn["dur_mean_s"] > 0)
    values = {
        "primary": np.log((dn["burst_count"].astype(float) + 0.5) / dn["usable_s"].astype(float)),
        "duration": np.log(dn["dur_mean_s"].where(pos).astype(float)),
        "aperiodic": dn["ap_exponent"].astype(float),
    }
    rows, diag = [], {}
    for name, v in values.items():
        r = _permutation(dn, v, n_perm, seed)
        diag[name] = r
        ratio = r["rate_ratio"] if name != "aperiodic" else np.nan
        rows.append(dict(model=name, term="night", estimate=r["mean_diff"], se=np.nan,
                         ci_low=np.nan, ci_high=np.nan, p=r["p"], ratio=ratio,
                         ratio_ci_low=np.nan, ratio_ci_high=np.nan, n_patients=r["n_patients"]))
    return pd.DataFrame(rows), diag


# ------------------------------------------------------------------ mixed-model design

def _design_terms(d: pd.DataFrame) -> dict[str, bool]:
    known = set(d["location"].dropna()) - {"unknown"}
    return {"location": len(known) >= 2,
            "epoch": bool(d.groupby("patient")["epoch"].nunique().max() > 1)}


def _epoch_labels(d: pd.DataFrame) -> pd.Series:
    """Epoch nested in patient: "patient|epoch", except each patient's most populated epoch (ties:
    first in sort order), which is the shared reference "ref". Epoch coefficients are then
    within-patient contrasts and do not absorb the patient random intercept."""
    counts = d.groupby(["patient", "epoch"]).size()
    ref = counts.groupby(level=0).idxmax()
    lab = d["patient"].astype(str) + "|" + d["epoch"].astype(str)
    is_ref = [(p, e) == ref[p] for p, e in zip(d["patient"], d["epoch"])]
    return lab.mask(pd.Series(is_ref, index=d.index), "ref")


def _night_fixed(terms: dict[str, bool], patsy: bool = False) -> tuple[str, str | None]:
    loc = "C(location, Sum)" if patsy else "location"
    ep = "C(epoch, Treatment('ref'))" if patsy else "epoch"
    fixed = f"night * {loc}" if terms["location"] else "night"
    reduced = f"night + {loc}" if terms["location"] else None
    if terms["epoch"]:
        fixed += f" + {ep}"
        reduced = reduced + f" + {ep}" if reduced else None
    return fixed, reduced


def _with_epoch(d: pd.DataFrame, use: bool) -> pd.DataFrame:
    d = d.copy()
    d["epoch"] = _epoch_labels(d) if use else "ref"
    return d


# ------------------------------------------------------------------ R engine

def _terms_frame(model: str, terms: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(terms, columns=["term", "estimate", "se", "ci_low", "ci_high", "z", "p"])
    df = df.astype({c: float for c in ["estimate", "se", "ci_low", "ci_high", "z", "p"]})
    df.insert(0, "model", model)
    log_link = model in _LOG_LINK
    for src, dst in (("estimate", "rate_ratio"), ("ci_low", "rr_ci_low"), ("ci_high", "rr_ci_high")):
        df[dst] = np.exp(df[src]) if log_link else np.nan
    return df[_EST_COLUMNS]


def _run_r(data: pd.DataFrame, specs: list[dict], cfg: dict) -> dict:
    st = cfg["stats"]
    rscript = shutil.which("Rscript")
    with tempfile.TemporaryDirectory(prefix="rnsbursts_r_") as tmp:
        tmp = Path(tmp)
        data.reindex(columns=_R_COLUMNS).to_csv(tmp / "data.csv", index=False)
        spec = {"seed": int(st.get("seed", 0)), "n_sim": int(st.get("dharma_n_sim", 250)),
                "models": specs}
        (tmp / "spec.json").write_text(json.dumps(spec))
        cmd = [rscript, "--vanilla", str(R_SCRIPT), str(tmp / "data.csv"), str(tmp / "spec.json"),
               str(tmp / "out.json")]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True,
                                  timeout=float(st.get("r_timeout_s", 1800)))
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"Rscript timed out after {e.timeout} s; stderr:\n{e.stderr}") from e
        if proc.returncode != 0 or not (tmp / "out.json").exists():
            raise RuntimeError(f"Rscript failed (exit {proc.returncode}); stderr:\n{proc.stderr}")
        return json.loads((tmp / "out.json").read_text())


def _model_diag(m: dict) -> dict:
    keys = ["family", "formula", "n_obs", "n_patients", "n_channels", "converged", "pdHess",
            "optimizer_message", "aic", "loglik", "sigma", "re_sd", "dharma_simulation", "dispersion_p",
            "uniformity_p",
            "warnings", "error", "lrt"]
    return {k: m[k] for k in keys if k in m}


def _r_specs(night: dict | None, slot: dict | None) -> list[dict]:
    specs = []
    if night is not None:
        base = dict(subset="day_night", fixed=night["fixed"])
        specs += [
            dict(base, name="primary_nb", response="burst_count", family="nbinom2", offset=True,
                 required=True, dharma=True, per_location=night["terms"]["location"],
                 fixed_reduced=night["reduced"]),
            dict(base, name="primary_poisson", response="burst_count", family="poisson",
                 offset=True, dharma=True),
            dict(base, name="duration_gamma", response="dur_mean_s", family="gamma_log",
                 rows="count_pos"),
            dict(base, name="aperiodic_gaussian", response="ap_exponent", family="gaussian",
                 rows="ap_finite"),
        ]
    if slot is not None:
        specs.append(dict(name="slot_nb", subset="slot", fixed=slot["fixed"], response="burst_count",
                          family="nbinom2", offset=True, required=True, dharma=True))
    for s in specs:
        s.setdefault("rows", "all")
    return specs


def _fit_r(data: pd.DataFrame, night: dict | None, slot: dict | None, cfg: dict) -> dict:
    out = _run_r(data, _r_specs(night, slot), cfg)
    frames, diags = {}, {}
    for name, m in out["models"].items():
        terms = list(m.get("terms") or []) + list(m.get("per_location") or [])
        frames[name] = _terms_frame(name, terms)
        diags[name] = _model_diag(m)
        if m.get("error"):
            warnings.warn(f"R model {name} failed: {m['error']}")
    versions = {k: out.get(k) for k in ("r_version", "glmmTMB_version", "DHARMa_version")}
    return {"frames": frames, "diags": diags, "versions": versions}


# ------------------------------------------------------------------ statsmodels fallback

def _sm_fit(name: str, fn) -> tuple[pd.DataFrame, dict]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            frame, diag = fn()
        except Exception as e:                                    # noqa: BLE001 - reported
            frame, diag = _terms_frame(name, []), {"error": f"{type(e).__name__}: {e}"}
    diag["warnings"] = [str(w.message) for w in caught]
    if diag.get("converged") is None and "error" not in diag:
        # PoissonBayesMixedGLM.fit_map reports non-convergence only as a warning
        diag["converged"] = not any("did not converge" in m for m in diag["warnings"])
    return frame, diag


def _sm_poisson(name: str, d: pd.DataFrame, fixed: str) -> tuple[pd.DataFrame, dict]:
    from statsmodels.genmod.bayes_mixed_glm import PoissonBayesMixedGLM

    d = d.assign(log_usable_c=np.log(d["usable_s"]) - np.log(d["usable_s"]).mean(),
                 pc=d["patient"].astype(str) + "|" + d["channel"].astype(str))
    model = PoissonBayesMixedGLM.from_formula(
        f"burst_count ~ {fixed} + log_usable_c",
        {"patient": "0 + C(patient)", "channel": "0 + C(pc)"}, d)
    res = model.fit_map()
    names = model.exog_names[: model.k_fep]
    est, se = np.asarray(res.fe_mean), np.asarray(res.fe_sd)
    from scipy.stats import norm
    terms = [dict(term=n, estimate=e, se=s, ci_low=e - 1.959964 * s,
                  ci_high=e + 1.959964 * s, z=e / s, p=2 * norm.sf(abs(e / s)))
             for n, e, s in zip(names, est, se)]
    vc_sd = np.exp(np.asarray(res.vcp_mean))
    diag = dict(family="poisson (PoissonBayesMixedGLM, fit_map)", n_obs=len(d),
                n_patients=int(d["patient"].nunique()), n_channels=int(d["pc"].nunique()),
                converged=None, re_sd=dict(zip(model.vcp_names, vc_sd.tolist())))
    return _terms_frame(name, terms), diag


def _sm_lmm(name: str, d: pd.DataFrame, response: str, fixed: str) -> tuple[pd.DataFrame, dict]:
    import statsmodels.formula.api as smf

    res = smf.mixedlm(f"{response} ~ {fixed}", d, groups=d["patient"],
                      vc_formula={"channel": "0 + C(channel)"}).fit(reml=True)
    ci = res.conf_int()
    fe = res.fe_params.index
    terms = [dict(term=t, estimate=res.params[t], se=res.bse[t], ci_low=ci.loc[t, 0],
                  ci_high=ci.loc[t, 1], z=res.tvalues[t], p=res.pvalues[t]) for t in fe]
    diag = dict(family="gaussian LMM (statsmodels MixedLM, REML)", n_obs=int(res.nobs),
                n_patients=int(d["patient"].nunique()), converged=bool(res.converged))
    return _terms_frame(name, terms), diag


def _fit_statsmodels(data: pd.DataFrame, night: dict | None, slot: dict | None) -> dict:
    frames, diags = {}, {}
    if night is not None:
        d = data[data["subset"] == "day_night"]
        fx = night["fixed_patsy"]
        jobs = {
            "primary_poisson_mixed": lambda: _sm_poisson("primary_poisson_mixed", d, fx),
            "duration_lognormal_lmm": lambda: _sm_lmm(
                "duration_lognormal_lmm",
                d[(d["burst_count"] > 0) & (d["dur_mean_s"] > 0)].assign(
                    log_dur=lambda x: np.log(x["dur_mean_s"])), "log_dur", fx),
            "aperiodic_gaussian": lambda: _sm_lmm(
                "aperiodic_gaussian", d[np.isfinite(d["ap_exponent"])], "ap_exponent", fx),
        }
        for name, fn in jobs.items():
            frames[name], diags[name] = _sm_fit(name, fn)
        if diags["primary_poisson_mixed"].get("error"):
            raise RuntimeError(f"statsmodels primary model failed: "
                               f"{diags['primary_poisson_mixed']['error']}")
    if slot is not None:
        d = data[data["subset"] == "slot"]
        frames["slot_poisson_mixed"], diags["slot_poisson_mixed"] = _sm_fit(
            "slot_poisson_mixed", lambda: _sm_poisson("slot_poisson_mixed", d, slot["fixed_patsy"]))
    import statsmodels
    return {"frames": frames, "diags": diags, "versions": {"statsmodels": statsmodels.__version__},
            "caveats": _FALLBACK_CAVEATS}


_FALLBACK_NAMES = {"primary": "primary_poisson_mixed", "duration": "duration_lognormal_lmm",
                   "aperiodic": "aperiodic_gaussian", "slot": "slot_poisson_mixed"}


# ------------------------------------------------------------------ run_models

def _night_effects(frames: dict[str, pd.DataFrame], names: dict[str, str]) -> pd.DataFrame:
    rows = []
    for key in NIGHT_MODELS:
        f = frames.get(names[key])
        if f is None:
            continue
        r = f[f["term"] == "night"]
        if len(r) != 1:
            continue
        r = r.iloc[0]
        rows.append(dict(model=key, fitted_model=names[key], term="night", estimate=r.estimate,
                         se=r.se, ci_low=r.ci_low, ci_high=r.ci_high, p=r.p, ratio=r.rate_ratio,
                         ratio_ci_low=r.rr_ci_low, ratio_ci_high=r.rr_ci_high))
    return pd.DataFrame(rows)


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient="records")
    return str(o)


def run_models(model_data: pd.DataFrame, out_dir: Path, cfg: dict) -> dict:
    """Fit the spec 5.7 models on ``prepare_model_data`` output.

    The night analysis uses day/night-design patients; with fewer than
    ``stats.min_patients_mixed`` of them it is the sign-flip permutation test, else the mixed model
    (glmmTMB if ``Rscript`` is on PATH, else the statsmodels fallback). Slot-design patients get a
    separate slot model (``result["slot"]``) when there are at least ``min_patients_mixed`` of them.

    Returns ``engine``, ``engine_reason``, ``estimates`` (headline model terms; the ``night`` row
    carries ``p_bh``), ``night_effects`` (night term of primary, duration and aperiodic models with
    raw and BH-adjusted p), ``all_estimates`` (every fitted model), ``slot`` and ``diagnostics``.
    Writes ``stats_estimates.csv``, ``stats_night_effects.csv``, ``stats_diagnostics.json`` and the
    "stats" run record (with engine and reason) into ``out_dir``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    st = cfg["stats"]
    min_p = int(st["min_patients_mixed"])
    n_perm, seed = int(st.get("n_perm", 10000)), int(st.get("seed", 0))

    md = model_data.copy()
    if "design" not in md:
        md["design"] = "day_night"
    md["location"] = md["location"].fillna("unknown") if "location" in md else "unknown"
    if "epoch" not in md:
        md["epoch"] = "ref"
    md["epoch"] = md["epoch"].fillna("none")
    dn = md[md["design"] == "day_night"].copy()
    sl = md[md["design"] == "slot"].copy()
    n_dn, n_sl = dn["patient"].nunique(), sl["patient"].nunique()

    rscript = shutil.which("Rscript")
    mixed_engine = "glmmTMB" if rscript else "statsmodels_fallback"
    mixed_reason = (f"Rscript found at {rscript}" if rscript else
                    "Rscript not found on PATH; statsmodels fallback")
    skipped: dict[str, str] = {}
    diagnostics: dict = {"excluded": model_data.attrs.get("excluded"),
                         "night_patients": sorted(dn["patient"].unique()),
                         "slot_patients": sorted(sl["patient"].unique()),
                         "min_patients_mixed": min_p}

    # ---- night analysis: engine choice
    night_spec = None
    if n_dn < min_p:
        engine = "permutation"
        engine_reason = (f"{n_dn} day/night-design patients < stats.min_patients_mixed ({min_p}); "
                         f"sign-flip test on per-patient night-day differences")
    else:
        engine, engine_reason = mixed_engine, mixed_reason
        if dn["night"].nunique() < 2:
            skipped["night"] = "day/night rows contain only one period"
        else:
            terms = _design_terms(dn)
            dn = _with_epoch(dn, terms["epoch"])
            fixed, reduced = _night_fixed(terms)
            night_spec = dict(terms=terms, fixed=fixed, reduced=reduced,
                              fixed_patsy=_night_fixed(terms, patsy=True)[0])
            diagnostics["terms"] = terms
    if n_dn == 0:
        skipped["night"] = "no day/night-design patients"

    # ---- slot model
    slot_spec = None
    if n_sl == 0:
        skipped["slot"] = "no slot-design patients"
    elif n_sl < min_p:
        skipped["slot"] = f"{n_sl} slot-design patients < stats.min_patients_mixed ({min_p})"
    else:
        ep = bool(sl.groupby("patient")["epoch"].nunique().max() > 1)
        sl = _with_epoch(sl, ep)
        has_slots = sl["slot"].nunique() >= 2
        fixed = " + ".join((["slot"] if has_slots else []) + (["epoch"] if ep else [])) or "1"
        fixed_p = " + ".join((["C(slot)"] if has_slots else []) +
                             (["C(epoch, Treatment('ref'))"] if ep else [])) or "1"
        slot_spec = dict(fixed=fixed, fixed_patsy=fixed_p, terms={"slot": has_slots, "epoch": ep})

    # ---- fit
    frames: dict[str, pd.DataFrame] = {}
    model_diags: dict[str, dict] = {}
    if engine == "permutation" and n_dn > 0:
        ne, perm = _run_permutation(dn, n_perm, seed)
        diagnostics["permutation"] = perm
        ne["p_bh"] = bh_adjust(ne["p"]).to_numpy()
        night_effects = ne
        estimates = pd.DataFrame([dict(model="permutation_sign_flip", term="night",
                                       estimate=r.estimate, se=np.nan, ci_low=np.nan,
                                       ci_high=np.nan, z=np.nan, p=r.p, rate_ratio=r.ratio,
                                       rr_ci_low=np.nan, rr_ci_high=np.nan)
                                  for r in ne.itertuples() if r.model == "primary"])
        frames["permutation_sign_flip"] = estimates.copy()
    else:
        night_effects = pd.DataFrame()
        estimates = pd.DataFrame(columns=_EST_COLUMNS)

    mixed_night = night_spec if engine != "permutation" else None
    slot_result: dict
    if mixed_night is not None or slot_spec is not None:
        parts = []
        if mixed_night is not None:
            parts.append(dn.assign(subset="day_night"))
        if slot_spec is not None:
            parts.append(sl.assign(subset="slot"))
        data = pd.concat(parts, ignore_index=True)
        if rscript:
            fit = _fit_r(data, mixed_night, slot_spec, cfg)
            names = _R_NAMES
            slot_name = "slot_nb"
        else:
            fit = _fit_statsmodels(data, mixed_night, slot_spec)
            names = {k: _FALLBACK_NAMES[k] for k in NIGHT_MODELS}
            slot_name = _FALLBACK_NAMES["slot"]
            diagnostics["fallback_caveats"] = fit["caveats"]
        frames.update(fit["frames"])
        model_diags.update(fit["diags"])
        diagnostics["versions"] = fit["versions"]
        if mixed_night is not None:
            night_effects = _night_effects(fit["frames"], names)
            night_effects["p_bh"] = bh_adjust(night_effects["p"]).to_numpy() \
                if len(night_effects) else []
            missing = [k for k in NIGHT_MODELS if k not in set(night_effects.get("model", []))]
            if missing:
                msg = f"no night estimate from model(s) {missing} (failed or term dropped)"
                warnings.warn(msg)
                diagnostics.setdefault("warnings", []).append(msg)
            estimates = fit["frames"][names["primary"]].copy()
            prim = model_diags[names["primary"]]
            if not prim.get("pdHess", True) or prim.get("converged") is False:
                msg = f"primary model {names['primary']}: converged={prim.get('converged')}, " \
                      f"pdHess={prim.get('pdHess')}; estimates are unreliable"
                warnings.warn(msg)
                diagnostics.setdefault("warnings", []).append(msg)
            if rscript:
                nb, po = model_diags.get("primary_nb", {}), model_diags.get("primary_poisson", {})
                diagnostics["aic"] = {"nbinom2": nb.get("aic"), "poisson": po.get("aic")}
                diagnostics["dispersion_p"] = {"nbinom2": nb.get("dispersion_p"),
                                               "poisson": po.get("dispersion_p")}
                if "lrt" in nb:
                    diagnostics["location_interaction"] = nb["lrt"]
        if slot_spec is not None:
            slot_result = {"engine": mixed_engine, "terms": slot_spec["terms"],
                           "estimates": fit["frames"][slot_name],
                           "diagnostics": model_diags[slot_name]}
        else:
            slot_result = {"skipped": skipped["slot"]}
    else:
        slot_result = {"skipped": skipped.get("slot", "not fitted")}

    if len(night_effects):
        p_bh = night_effects.set_index("model")["p_bh"]
        estimates["p_bh"] = np.where(estimates["term"] == "night", p_bh.get("primary", np.nan), np.nan)
    else:
        estimates["p_bh"] = np.nan
    all_estimates = pd.concat([f for f in frames.values() if len(f)], ignore_index=True) \
        if any(len(f) for f in frames.values()) else pd.DataFrame(columns=_EST_COLUMNS)

    diagnostics["models"] = model_diags
    diagnostics["skipped"] = skipped
    result = {"engine": engine, "engine_reason": engine_reason, "estimates": estimates,
              "night_effects": night_effects, "all_estimates": all_estimates, "slot": slot_result,
              "diagnostics": diagnostics}

    all_estimates.to_csv(out_dir / "stats_estimates.csv", index=False)
    night_effects.to_csv(out_dir / "stats_night_effects.csv", index=False)
    (out_dir / "stats_diagnostics.json").write_text(json.dumps(
        {"engine": engine, "engine_reason": engine_reason, "slot_engine": slot_result.get("engine"),
         **diagnostics}, indent=2, default=_jsonable))
    write_run_record(out_dir, cfg, "stats", extra={"engine": engine, "engine_reason": engine_reason,
                                                    "slot": slot_result.get("engine") or
                                                    slot_result.get("skipped")})
    return result
