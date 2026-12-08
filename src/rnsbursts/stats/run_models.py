"""Statistical models for the day/night beta-burst result (spec 5.7).

Engines, chosen per analysis by ``run_models``:

- ``glmmTMB`` (default): ``models.R`` via ``Rscript``; data go out as a temporary CSV and results
  come back as JSON. An R error raises ``RuntimeError`` with R's stderr; there is no silent
  fallback when R is present.
- ``statsmodels_fallback``: only when ``Rscript`` is not on PATH (a warning is emitted). GEE with
  NB2 variance, log link, offset log(usable_s), patient clusters, exchangeable working correlation
  and bias-reduced sandwich SEs. Population-averaged; see ``_FALLBACK_CAVEATS``.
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
_LOG_LINK = {"primary_nb", "primary_nb_pooled", "primary_poisson", "primary_poisson_pooled",
             "duration_gamma", "slot_nb", "slot_poisson",
             "primary_gee_nb", "primary_gee_nb_pooled", "duration_gee_gamma", "slot_gee_nb"}
_R_COLUMNS = ["subset", "patient", "channel", "location", "epoch", "slot", "night", "usable_s",
              "burst_count", "dur_mean_s", "ap_exponent"]
_EST_COLUMNS = ["model", "term", "estimate", "se", "ci_low", "ci_high", "z", "p",
                "rate_ratio", "rr_ci_low", "rr_ci_high"]
_FALLBACK_CAVEATS = [
    "GEE estimates are population-averaged (marginal), not conditional on patient; with a log link "
    "and random intercepts only, the night coefficient coincides with the conditional one, the "
    "intercept does not",
    "clusters are patients (exchangeable working correlation); channel nesting is handled only "
    "through the sandwich variance",
    "bias-reduced (Mancl-DeRouen) sandwich SEs; still approximate with few patients",
    "no Poisson comparison or DHARMa tests; the interaction test is a robust Wald test, not an LRT",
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
    (0/1), ``epoch``, ``settings_unknown`` (from ``epochs``; only epochs with known settings
    enter the models), ``design`` and ``slot`` (local clock hour "HH" for slot-design patients, else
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
    ep = epochs.drop_duplicates("clip_id").set_index("clip_id")
    out["epoch"] = out["clip_id"].map(ep["epoch"]).astype(object)
    su = ep["settings_unknown"] if "settings_unknown" in ep else pd.Series(True, index=ep.index)
    out["settings_unknown"] = out["clip_id"].map(su).astype("boolean").fillna(True).astype(bool)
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

def _known_epoch(d: pd.DataFrame) -> pd.Series:
    """True where the clip's epoch is a known programming epoch (``settings_unknown`` False).
    Calendar-month epochs of the no-programming fallback only define the analysis window."""
    if "settings_unknown" not in d:
        return pd.Series(False, index=d.index)
    return ~d["settings_unknown"].astype("boolean").fillna(True).astype(bool)


def _design_terms(d: pd.DataFrame) -> dict[str, bool]:
    known = set(d["location"].dropna()) - {"unknown"}
    k = d[_known_epoch(d)]
    return {"location": len(known) >= 2,
            "epoch": bool(len(k) and k.groupby("patient")["epoch"].nunique().max() > 1)}


def _epoch_labels(d: pd.DataFrame) -> pd.Series:
    """Known programming epochs nested in patient: "patient|epoch", except each patient's most
    populated known epoch (ties: first in sort order), which is the shared reference "ref". Rows
    without a known epoch are "ref" too. Epoch coefficients are then within-patient contrasts and
    do not absorb the patient random intercept."""
    lab = pd.Series("ref", index=d.index, dtype=object)
    known = _known_epoch(d)
    k = d[known]
    if len(k) == 0:
        return lab
    ref = k.groupby(["patient", "epoch"]).size().groupby(level=0).idxmax()
    pe = k["patient"].astype(str) + "|" + k["epoch"].astype(str)
    is_ref = pd.Series([(p, e) == ref[p] for p, e in zip(k["patient"], k["epoch"])], index=k.index)
    lab.loc[k.index] = pe.mask(is_ref, "ref")
    return lab


def _night_fixed(terms: dict[str, bool], patsy: bool = False) -> tuple[str, str]:
    """(interaction-or-plain formula, no-interaction formula); identical without location."""
    loc = "C(location, Sum)" if patsy else "location"
    ep = " + C(epoch, Treatment('ref'))" if patsy else " + epoch"
    fixed = f"night * {loc}" if terms["location"] else "night"
    pooled = f"night + {loc}" if terms["location"] else "night"
    if terms["epoch"]:
        fixed, pooled = fixed + ep, pooled + ep
    return fixed, pooled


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


def _run_r(data: pd.DataFrame, specs: list[dict], cfg: dict, work_dir: Path | None = None) -> dict:
    """Run models.R. The exchange files (model data, spec, results) go to a temporary directory
    created inside ``work_dir`` (the run's output directory), so patient-derived data never land
    in the system temp dir; it is removed afterwards."""
    st = cfg["stats"]
    rscript = shutil.which("Rscript")
    if work_dir is not None:
        Path(work_dir).mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="rnsbursts_r_", dir=work_dir) as tmp:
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
            err = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
            raise RuntimeError(f"Rscript timed out after {e.timeout} s; stderr:\n{err}") from e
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
    """Model specs for models.R. With an eligible location x night interaction the primary model
    carries it (per-location effects, LRT against the pooled form) and ``primary_<family>_pooled``
    is the no-interaction model; secondaries always use the no-interaction form. Every count model
    is fitted as NB and as Poisson (both with DHARMa checks); none is individually required:
    ``_fit_r`` needs at least one family to fit (``choose_family``)."""
    specs = []
    if night is not None:
        loc = night["terms"]["location"]
        base = dict(subset="day_night", response="burst_count", offset=True, dharma=True)
        for fam, tag in (("nbinom2", "nb"), ("poisson", "poisson")):
            specs.append(dict(base, name=f"primary_{tag}", fixed=night["fixed"], family=fam,
                              per_location=loc, fixed_reduced=night["pooled"] if loc else None))
            if loc:
                specs.append(dict(base, name=f"primary_{tag}_pooled", fixed=night["pooled"],
                                  family=fam))
        specs += [
            dict(subset="day_night", name="duration_gamma", fixed=night["pooled"],
                 response="dur_mean_s", family="gamma_log", rows="count_pos"),
            dict(subset="day_night", name="aperiodic_gaussian", fixed=night["pooled"],
                 response="ap_exponent", family="gaussian", rows="ap_finite"),
        ]
    if slot is not None:
        for fam, tag in (("nbinom2", "nb"), ("poisson", "poisson")):
            specs.append(dict(name=f"slot_{tag}", subset="slot", fixed=slot["fixed"],
                              response="burst_count", family=fam, offset=True, dharma=True))
    for s in specs:
        s.setdefault("rows", "all")
    return specs


_R_ROLES = {"primary": "primary_nb", "primary_pooled": "primary_nb_pooled",
            "duration": "duration_gamma", "aperiodic": "aperiodic_gaussian", "slot": "slot_nb"}
THETA_MAX = 1e3        # NB2 theta above this: overdispersion negligible
AIC_MARGIN = 2.0       # Poisson kept unless the NB improves AIC by more than this
DISPERSION_ALPHA = 0.05  # NB non-PD: Poisson accepted only if its DHARMa dispersion p >= this
NB_NONPD_REJECTED = "NB Hessian not positive definite; Poisson rejected by dispersion test"


def _finite(v) -> float | None:
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def choose_family(nb: dict, po: dict) -> dict:
    """Spec 5.7 family rule for a count model, from the NB and Poisson fits' diagnostics.

    In order: NB fit failed -> Poisson; Poisson fit failed -> NB; NB Hessian not positive
    definite -> Poisson only if the Poisson DHARMa dispersion p >= ``DISPERSION_ALPHA`` (a non-PD
    NB is often a near-zero random-effect variance, not theta -> inf), else NB (warned by the
    caller); NB theta (glmmTMB ``sigma``) > ``THETA_MAX`` -> Poisson; AIC_Poisson <= AIC_NB +
    ``AIC_MARGIN`` -> Poisson; else NB. Returns ``{family, reason, aic_nb, aic_poisson, theta,
    pdHess_nb, dispersion_p_poisson}``."""
    disp = _finite(po.get("dispersion_p"))
    aic_nb, aic_po, theta = _finite(nb.get("aic")), _finite(po.get("aic")), _finite(nb.get("sigma"))
    pd_nb = bool(nb.get("pdHess"))
    rec = {"aic_nb": aic_nb, "aic_poisson": aic_po, "theta": theta, "pdHess_nb": pd_nb,
           "dispersion_p_poisson": disp}
    if not nb or nb.get("error"):
        return dict(rec, family="poisson", reason=f"NB fit failed: {nb.get('error', 'missing')}")
    if not po or po.get("error"):
        return dict(rec, family="nbinom2", reason=f"Poisson fit failed: {po.get('error', 'missing')}")
    if not pd_nb:
        if disp is not None and disp >= DISPERSION_ALPHA:
            return dict(rec, family="poisson", reason=(
                f"NB fit has a non-positive-definite Hessian; Poisson dispersion p {disp:.3g} >= "
                f"{DISPERSION_ALPHA:g}"))
        return dict(rec, family="nbinom2", reason=(
            f"{NB_NONPD_REJECTED} (p {disp if disp is None else format(disp, '.3g')} < "
            f"{DISPERSION_ALPHA:g} or unavailable)"))
    if theta is not None and theta > THETA_MAX:
        return dict(rec, family="poisson", reason=f"NB theta {theta:.3g} > {THETA_MAX:g}: "
                                                  f"overdispersion negligible")
    if aic_nb is not None and aic_po is not None:
        if aic_po <= aic_nb + AIC_MARGIN:
            return dict(rec, family="poisson", reason=f"AIC_Poisson {aic_po:.1f} <= AIC_NB "
                                                      f"{aic_nb:.1f} + {AIC_MARGIN:g}")
        return dict(rec, family="nbinom2", reason=f"AIC_Poisson {aic_po:.1f} > AIC_NB {aic_nb:.1f} "
                                                  f"+ {AIC_MARGIN:g}: overdispersed")
    return dict(rec, family="nbinom2", reason="AIC unavailable; NB kept")


def _ok(diags: dict, name: str) -> bool:
    d = diags.get(name)
    return d is not None and not d.get("error")


def _pick_family(diags: dict, label: str, nb_names: list[str], po_names: list[str]
                 ) -> tuple[dict, list[str], list[str]]:
    """``choose_family`` on ``nb_names[0]`` vs ``po_names[0]``, then make sure every model the
    chosen family needs (e.g. its pooled companion) fitted; if not, switch to the other family
    (warned). Raises RuntimeError when neither family can supply the models. Returns
    (family_choice, chosen model names, warning messages)."""
    msgs = []
    if not _ok(diags, nb_names[0]) and not _ok(diags, po_names[0]):
        raise RuntimeError(f"{label}: both the NB and the Poisson model failed: "
                           f"NB: {diags.get(nb_names[0], {}).get('error')}; "
                           f"Poisson: {diags.get(po_names[0], {}).get('error')}")
    fc = choose_family(diags.get(nb_names[0], {}), diags.get(po_names[0], {}))
    if fc["family"] == "nbinom2" and not fc["pdHess_nb"]:
        msgs.append(f"{label}: {NB_NONPD_REJECTED}")
    names, other = (po_names, nb_names) if fc["family"] == "poisson" else (nb_names, po_names)
    bad = [n for n in names if not _ok(diags, n)]
    if bad:
        if not all(_ok(diags, n) for n in other):
            raise RuntimeError(f"{label}: no family has all its models: {bad} failed and "
                               f"{[n for n in other if not _ok(diags, n)]} failed")
        alt = "nbinom2" if fc["family"] == "poisson" else "poisson"
        why = "; ".join(f"{n}: {diags.get(n, {}).get('error', 'missing')}" for n in bad)
        msg = f"{label}: {fc['family']} chosen but {', '.join(bad)} failed ({why}); using {alt}"
        msgs.append(msg)
        fc = dict(fc, family=alt, reason=f"{fc['reason']}; {msg}")
        names = other
    return fc, names, msgs


def _fit_r(data: pd.DataFrame, night: dict | None, slot: dict | None, cfg: dict,
           work_dir: Path | None = None) -> dict:
    out = _run_r(data, _r_specs(night, slot), cfg, work_dir)
    frames, diags = {}, {}
    for name, m in out["models"].items():
        terms = list(m.get("terms") or []) + list(m.get("per_location") or [])
        frames[name] = _terms_frame(name, terms)
        diags[name] = _model_diag(m)
        if m.get("error"):
            warnings.warn(f"R model {name} failed: {m['error']}")
    versions = {k: out.get(k) for k in ("r_version", "glmmTMB_version", "DHARMa_version")}
    roles = dict(_R_ROLES)
    fit = {"frames": frames, "diags": diags, "versions": versions, "roles": roles,
           "interaction_test": None, "family_choice": None, "slot_family_choice": None,
           "warnings": []}
    if night is not None:
        loc = night["terms"]["location"]
        suffix = ["", "_pooled"] if loc else [""]
        fc, names, msgs = _pick_family(diags, "primary", [f"primary_nb{x}" for x in suffix],
                                       [f"primary_poisson{x}" for x in suffix])
        roles["primary"] = names[0]
        roles["primary_pooled"] = names[1] if loc else f"{names[0]}_pooled"  # unused without loc
        fit["family_choice"] = fc
        fit["warnings"] += msgs
        lrt = diags.get(names[0], {}).get("lrt")
        fit["interaction_test"] = dict(lrt, method="likelihood-ratio", model=names[0]) if lrt else None
    if slot is not None:
        fc, names, msgs = _pick_family(diags, "slot", ["slot_nb"], ["slot_poisson"])
        roles["slot"] = names[0]
        fit["slot_family_choice"] = fc
        fit["warnings"] += msgs
    return fit


# ------------------------------------------------------------------ statsmodels fallback (GEE)

def _sm_fit(name: str, fn) -> tuple[pd.DataFrame, dict]:
    """Run one fallback fit, capturing warnings; convergence = no ConvergenceWarning."""
    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            frame, diag = fn()
        except Exception as e:                                    # noqa: BLE001 - reported
            frame, diag = _terms_frame(name, []), {"error": f"{type(e).__name__}: {e}"}
    diag["warnings"] = [str(w.message) for w in caught]
    if "error" not in diag:
        diag["converged"] = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    return frame, diag


def _wald_rows(params: pd.Series, cov: pd.DataFrame, combos: dict[str, pd.Series]) -> list[dict]:
    from scipy.stats import norm

    rows = []
    for term, g in combos.items():
        g = g.reindex(params.index).fillna(0.0)
        est = float(g @ params)
        se = float(np.sqrt(g @ cov.loc[params.index, params.index] @ g))
        rows.append(dict(term=term, estimate=est, se=se, ci_low=est - 1.959964 * se,
                         ci_high=est + 1.959964 * se, z=est / se, p=2 * norm.sf(abs(est / se))))
    return rows


def _gee(name: str, d: pd.DataFrame, response: str, fixed: str, family: str, offset: bool,
         per_location: bool = False) -> tuple[pd.DataFrame, dict]:
    """Marginal (population-averaged) GEE: clusters = patients, exchangeable working correlation,
    bias-reduced (Mancl-DeRouen) sandwich SEs for few clusters. ``nb``: NB2 variance with alpha
    from a preliminary NB2 GLM of the same mean model (marginal overdispersion)."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    off = np.log(d["usable_s"].astype(float)) if offset else None
    formula = f"{response} ~ {fixed}"
    diag: dict = {"n_obs": int(len(d)), "n_patients": int(d["patient"].nunique()),
                  "cov_type": "bias_reduced", "working_correlation": "exchangeable (patient)"}
    if family == "nb":
        nb = smf.negativebinomial(formula, d, offset=off).fit(disp=0, maxiter=200)
        alpha = float(nb.params["alpha"])
        fam = sm.families.NegativeBinomial(alpha=alpha)
        diag.update(family=f"GEE negative binomial (NB2, alpha={alpha:.4g} from NB2 GLM), log link",
                    alpha=alpha)
    elif family == "gamma":
        fam = sm.families.Gamma(link=sm.families.links.Log())
        diag["family"] = "GEE Gamma, log link"
    else:
        fam = sm.families.Gaussian()
        diag["family"] = "GEE Gaussian, identity link"
    res = smf.gee(formula, "patient", d, offset=off, family=fam,
                  cov_struct=sm.cov_struct.Exchangeable()).fit(cov_type="bias_reduced")
    params, cov = res.params, res.cov_params()
    diag["working_corr"] = float(res.model.cov_struct.dep_params)
    rows = _wald_rows(params, cov, {t: pd.Series({t: 1.0}) for t in params.index})
    if per_location:
        from patsy.contrasts import Sum

        levels = sorted(d["location"].unique())
        C = Sum().code_without_intercept(levels).matrix
        ints = [f"night:C(location, Sum)[S.{lv}]" for lv in levels[:-1]]
        combos = {f"night@{lv}": pd.Series({"night": 1.0, **dict(zip(ints, C[i]))})
                  for i, lv in enumerate(levels)}
        rows += _wald_rows(params, cov, combos)
        R = np.zeros((len(ints), len(params)))
        for j, t in enumerate(ints):
            R[j, list(params.index).index(t)] = 1.0
        w = res.wald_test(R, scalar=True)
        diag["interaction_test"] = dict(method="robust Wald (GEE)", chisq=float(np.squeeze(w.statistic)),
                                        df=len(ints), p=float(np.squeeze(w.pvalue)))
    return _terms_frame(name, rows), diag


_GEE_ROLES = {"primary": "primary_gee_nb", "primary_pooled": "primary_gee_nb_pooled",
              "duration": "duration_gee_gamma", "aperiodic": "aperiodic_gee_gaussian",
              "slot": "slot_gee_nb"}


def _fit_statsmodels(data: pd.DataFrame, night: dict | None, slot: dict | None) -> dict:
    frames, diags = {}, {}
    if night is not None:
        d = data[data["subset"] == "day_night"]
        loc = night["terms"]["location"]
        fx, pooled = night["fixed_patsy"], night["pooled_patsy"]
        pos = d[(d["burst_count"] > 0) & (d["dur_mean_s"] > 0)]
        jobs = {"primary_gee_nb": lambda: _gee("primary_gee_nb", d, "burst_count", fx, "nb", True,
                                               per_location=loc)}
        if loc:
            jobs["primary_gee_nb_pooled"] = lambda: _gee("primary_gee_nb_pooled", d, "burst_count",
                                                         pooled, "nb", True)
        jobs["duration_gee_gamma"] = lambda: _gee("duration_gee_gamma", pos, "dur_mean_s", pooled,
                                                  "gamma", False)
        jobs["aperiodic_gee_gaussian"] = lambda: _gee(
            "aperiodic_gee_gaussian", d[np.isfinite(d["ap_exponent"])], "ap_exponent", pooled,
            "gaussian", False)
        for name, fn in jobs.items():
            frames[name], diags[name] = _sm_fit(name, fn)
        for req in ("primary_gee_nb", "primary_gee_nb_pooled"):
            if diags.get(req, {}).get("error"):
                raise RuntimeError(f"statsmodels model {req} failed: {diags[req]['error']}")
    if slot is not None:
        d = data[data["subset"] == "slot"]
        frames["slot_gee_nb"], diags["slot_gee_nb"] = _sm_fit(
            "slot_gee_nb", lambda: _gee("slot_gee_nb", d, "burst_count", slot["fixed_patsy"], "nb", True))
    import statsmodels
    return {"frames": frames, "diags": diags, "versions": {"statsmodels": statsmodels.__version__},
            "roles": _GEE_ROLES, "caveats": _FALLBACK_CAVEATS,
            "interaction_test": diags.get("primary_gee_nb", {}).get("interaction_test")}


# ------------------------------------------------------------------ run_models

HEADLINE_ALPHA = 0.05
_FALLBACK_FAMILY = {"family": "nbinom2", "reason": "statsmodels fallback: NB2 GEE only, no Poisson "
                                                  "comparison", "aic_nb": None, "aic_poisson": None,
                    "theta": None, "pdHess_nb": None, "dispersion_p_poisson": None}


def _night_rows(frame: pd.DataFrame, terms: list[str]) -> pd.DataFrame:
    return frame[frame["term"].isin(terms)]


def _headline(fit: dict, terms: dict[str, bool]) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Spec 5.7 headline rule. With an eligible location x night interaction: pooled (night row of
    the no-interaction model) if the interaction test p >= 0.05, else per-location night rows of
    the interaction model. Without one: pooled. Returns (headline record, estimates, primary
    night rows for the BH family)."""
    roles, frames = fit["roles"], fit["frames"]
    full = frames[roles["primary"]].copy()
    if not terms["location"]:
        return ({"choice": "pooled", "lrt_p": None, "alpha": HEADLINE_ALPHA,
                 "reason": "no eligible location x night interaction"},
                full, _night_rows(full, ["night"]))
    test = fit.get("interaction_test") or {}
    p = test.get("p")
    if p is not None and np.isfinite(p) and p >= HEADLINE_ALPHA:
        est = frames[roles["primary_pooled"]].copy()
        rec = {"choice": "pooled", "lrt_p": p, "alpha": HEADLINE_ALPHA,
               "reason": "location x night interaction not significant", "test": test}
        return rec, est, _night_rows(est, ["night"])
    reason = ("location x night interaction significant" if p is not None and np.isfinite(p)
              else "interaction test unavailable; not pooling")
    # the interaction model's `night` is a sum-contrast mean over locations, not a pooled effect
    full["term"] = full["term"].replace("night", "night_mean_over_locations")
    rec = {"choice": "per_location", "lrt_p": p, "alpha": HEADLINE_ALPHA, "reason": reason,
           "test": test}
    return rec, full, full[full["term"].str.startswith("night@")]


def _night_effects(primary_rows: pd.DataFrame, fit: dict) -> pd.DataFrame:
    """Night rows of the BH family: the headline primary row(s), duration and aperiodic."""
    roles, frames = fit["roles"], fit["frames"]
    parts = [primary_rows.assign(role="primary")]
    for key in ("duration", "aperiodic"):
        f = frames.get(roles[key])
        if f is not None:
            parts.append(_night_rows(f, ["night"]).assign(role=key))
    df = pd.concat(parts, ignore_index=True)
    return pd.DataFrame(dict(model=df["role"], fitted_model=df["model"], term=df["term"],
                             estimate=df["estimate"], se=df["se"], ci_low=df["ci_low"],
                             ci_high=df["ci_high"], p=df["p"], ratio=df["rate_ratio"],
                             ratio_ci_low=df["rr_ci_low"], ratio_ci_high=df["rr_ci_high"]))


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

    ``engine`` is "none" when no night analysis runs. Headline rule (spec 5.7, recorded in
    ``diagnostics["headline"]``): with an eligible location x night interaction, the interaction
    and the no-interaction model are both fitted; interaction test p >= 0.05 -> "pooled" (``night``
    row from the no-interaction model), else "per_location" (``night@<location>`` rows). Without
    one -> "pooled". Secondary models use the no-interaction form.

    Family (glmmTMB engine, spec 5.7, ``choose_family``): each count model (primary, slot) is
    fitted as NB and as Poisson; Poisson is chosen when the NB fit failed, or the NB Hessian is not
    positive definite and the Poisson DHARMa dispersion p >= 0.05 (otherwise NB, warned), or theta
    > 1e3, or AIC_Poisson <= AIC_NB + 2; else NB. If a model the chosen family needs (its pooled
    companion) failed, the other family is used (warned); if neither family fits, RuntimeError.
    The chosen family's models carry the headline, the location LRT and the BH family;
    ``diagnostics["family_choice"]`` (and ``result["slot"]["family_choice"]``) record ``family,
    reason, aic_nb, aic_poisson, theta, pdHess_nb, dispersion_p_poisson``. The fallback is NB GEE.

    Returns ``engine``, ``engine_reason``, ``estimates`` (headline model terms; headline night
    rows carry ``p_bh``), ``night_effects`` (headline primary night row(s), duration and aperiodic
    night terms, raw and BH-adjusted p), ``all_estimates`` (every fitted model), ``slot`` and
    ``diagnostics``. CSV outputs carry an ``engine`` column.
    Writes ``stats_estimates.csv``, ``stats_night_effects.csv``, ``stats_diagnostics.json`` and the
    "stats" run record (with engine and reason) into ``out_dir``.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    st = cfg["stats"]
    min_p = int(st["min_patients_mixed"])
    n_perm, seed = int(st.get("n_perm", 10000)), int(st.get("seed", 0))

    md = model_data.copy()
    md["night"] = md["night"].astype(bool).astype(int)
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
    if n_dn == 0:
        engine, engine_reason = "none", "no day/night-design patients"
        skipped["night"] = engine_reason
    elif dn["night"].nunique() < 2:
        engine, engine_reason = "none", "day/night rows contain only one period"
        skipped["night"] = engine_reason
    elif n_dn < min_p:
        engine = "permutation"
        engine_reason = (f"{n_dn} day/night-design patients < stats.min_patients_mixed ({min_p}); "
                         f"sign-flip test on per-patient night-day differences")
    else:
        engine, engine_reason = mixed_engine, mixed_reason
        terms = _design_terms(dn)
        dn = _with_epoch(dn, terms["epoch"])
        fixed, pooled = _night_fixed(terms)
        fixed_p, pooled_p = _night_fixed(terms, patsy=True)
        night_spec = dict(terms=terms, fixed=fixed, pooled=pooled, fixed_patsy=fixed_p,
                          pooled_patsy=pooled_p)
        diagnostics["terms"] = terms

    # ---- slot model
    slot_spec = None
    if n_sl == 0:
        skipped["slot"] = "no slot-design patients"
    elif n_sl < min_p:
        skipped["slot"] = f"{n_sl} slot-design patients < stats.min_patients_mixed ({min_p})"
    else:
        ep = _design_terms(sl)["epoch"]
        sl = _with_epoch(sl, ep)
        has_slots = sl["slot"].nunique() >= 2
        fixed = " + ".join((["slot"] if has_slots else []) + (["epoch"] if ep else [])) or "1"
        fixed_p = " + ".join((["C(slot)"] if has_slots else []) +
                             (["C(epoch, Treatment('ref'))"] if ep else [])) or "1"
        slot_spec = dict(fixed=fixed, fixed_patsy=fixed_p, terms={"slot": has_slots, "epoch": ep})

    # ---- fit
    frames: dict[str, pd.DataFrame] = {}
    model_diags: dict[str, dict] = {}
    night_effects = pd.DataFrame()
    estimates = pd.DataFrame(columns=_EST_COLUMNS)
    versions: dict = {}
    if engine == "permutation":
        ne, perm = _run_permutation(dn, n_perm, seed)
        diagnostics["permutation"] = perm
        night_effects = ne.assign(fitted_model="permutation_sign_flip")
        estimates = pd.DataFrame([dict(model="permutation_sign_flip", term="night",
                                       estimate=r.estimate, se=np.nan, ci_low=np.nan,
                                       ci_high=np.nan, z=np.nan, p=r.p, rate_ratio=r.ratio,
                                       rr_ci_low=np.nan, rr_ci_high=np.nan)
                                  for r in ne.itertuples() if r.model == "primary"])
        frames["permutation_sign_flip"] = estimates.copy()
        diagnostics["headline"] = {"choice": "pooled", "lrt_p": None, "alpha": HEADLINE_ALPHA,
                                   "reason": "permutation engine (no location model)"}
        diagnostics["family_choice"] = dict(_FALLBACK_FAMILY, family=None,
                                            reason="permutation engine (no count model)")

    mixed_night = night_spec if engine in ("glmmTMB", "statsmodels_fallback") else None
    if mixed_night is not None or slot_spec is not None:
        parts = []
        if mixed_night is not None:
            parts.append(dn.assign(subset="day_night"))
        if slot_spec is not None:
            parts.append(sl.assign(subset="slot"))
        data = pd.concat(parts, ignore_index=True)
        if rscript:
            fit = _fit_r(data, mixed_night, slot_spec, cfg, out_dir)
        else:
            msg = ("Rscript not found: using the statsmodels GEE fallback (population-averaged, "
                   "patient-clustered, bias-reduced sandwich SEs); see diagnostics['fallback_caveats']")
            warnings.warn(msg)
            diagnostics.setdefault("warnings", []).append(msg)
            fit = _fit_statsmodels(data, mixed_night, slot_spec)
            diagnostics["fallback_caveats"] = fit["caveats"]
        frames.update(fit["frames"])
        model_diags.update(fit["diags"])
        versions = fit["versions"]
        diagnostics["versions"] = versions
        roles = fit["roles"]
        for msg in fit.get("warnings", []):
            warnings.warn(msg)
            diagnostics.setdefault("warnings", []).append(msg)
        if mixed_night is not None:
            diagnostics["family_choice"] = fit.get("family_choice") or _FALLBACK_FAMILY
            headline, estimates, primary_rows = _headline(fit, mixed_night["terms"])
            diagnostics["headline"] = headline
            if headline.get("test"):
                diagnostics["location_interaction"] = headline["test"]
            night_effects = _night_effects(primary_rows, fit)
            for key in NIGHT_MODELS:
                if key not in set(night_effects["model"]):
                    msg = f"no night estimate from the {key} model (failed or term dropped)"
                    warnings.warn(msg)
                    diagnostics.setdefault("warnings", []).append(msg)
            for key in ("primary", "primary_pooled"):
                dg = model_diags.get(roles[key])
                if dg is not None and (dg.get("pdHess") is False or dg.get("converged") is False):
                    msg = (f"{roles[key]}: converged={dg.get('converged')}, "
                           f"pdHess={dg.get('pdHess')}; estimates are unreliable")
                    warnings.warn(msg)
                    diagnostics.setdefault("warnings", []).append(msg)
            if rscript:
                nb, po = model_diags.get("primary_nb", {}), model_diags.get("primary_poisson", {})
                diagnostics["aic"] = {"nbinom2": nb.get("aic"), "poisson": po.get("aic")}
                diagnostics["dispersion_p"] = {"nbinom2": nb.get("dispersion_p"),
                                               "poisson": po.get("dispersion_p")}
        if slot_spec is not None:
            slot_result = {"engine": mixed_engine, "terms": slot_spec["terms"],
                           "family_choice": fit.get("slot_family_choice") or _FALLBACK_FAMILY,
                           "model": roles["slot"],
                           "estimates": fit["frames"][roles["slot"]],
                           "diagnostics": model_diags[roles["slot"]]}
        else:
            slot_result = {"skipped": skipped["slot"]}
    else:
        slot_result = {"skipped": skipped.get("slot", "not fitted")}

    if len(night_effects):
        night_effects["p_bh"] = bh_adjust(night_effects["p"]).to_numpy()
        prim = night_effects[night_effects["model"] == "primary"].set_index("term")["p_bh"]
        estimates["p_bh"] = estimates["term"].map(prim).astype(float)
    else:
        estimates["p_bh"] = np.nan
    all_estimates = pd.concat([f for f in frames.values() if len(f)], ignore_index=True) \
        if any(len(f) for f in frames.values()) else pd.DataFrame(columns=_EST_COLUMNS)

    diagnostics["models"] = model_diags
    diagnostics["skipped"] = skipped
    result = {"engine": engine, "engine_reason": engine_reason, "estimates": estimates,
              "night_effects": night_effects, "all_estimates": all_estimates, "slot": slot_result,
              "diagnostics": diagnostics}

    slot_engine = slot_result.get("engine")
    eng_col = all_estimates["model"].map(
        lambda m: slot_engine if m in ("slot_nb", "slot_poisson", "slot_gee_nb") else engine)
    all_estimates.assign(engine=eng_col.to_numpy()).to_csv(out_dir / "stats_estimates.csv", index=False)
    night_effects.assign(engine=engine).to_csv(out_dir / "stats_night_effects.csv", index=False)
    (out_dir / "stats_diagnostics.json").write_text(json.dumps(
        {"engine": engine, "engine_reason": engine_reason, "slot_engine": slot_engine,
         **diagnostics}, indent=2, default=_jsonable))
    write_run_record(out_dir, cfg, "stats", extra={
        "engine": engine, "engine_reason": engine_reason,
        "slot": slot_engine or slot_result.get("skipped"),
        "headline": (diagnostics.get("headline") or {}).get("choice"),
        "family": (diagnostics.get("family_choice") or {}).get("family"),
        "model_versions": versions})
    return result
