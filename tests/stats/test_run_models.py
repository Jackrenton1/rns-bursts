"""Task 9: statistical models (glmmTMB via Rscript, statsmodels fallback, permutation engine)."""
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from conftest import ROOT
from rnsbursts.config import load_config
from rnsbursts.stats import run_models as rm
from rnsbursts.stats.run_models import (bh_adjust, lopo_splits, permutation_day_night,
                                        prepare_model_data, run_models)

HAS_R = shutil.which("Rscript") is not None
needs_r = pytest.mark.skipif(not HAS_R, reason="Rscript not on PATH")
CFG = load_config(ROOT / "config" / "default.yaml")
TRUE_RR = 1.5


def simulate(n_patients=10, n_channels=4, n_clips=80, theta=3.0, rr=TRUE_RR, seed=0,
             locations=None, epochs_per_patient=1, design="day_night", loc_rr=None,
             settings_unknown=False, poisson=False):
    """Model-ready rows: NB counts (Poisson counts if ``poisson``) with patient and channel random
    intercepts.

    log mu = log(usable_s) + b0 + log(rr) * night + u_p + v_c(p); u ~ N(0, 0.5^2), v ~ N(0, 0.3^2);
    usable_s ~ U(60, 90); NB2 with size theta. Durations Gamma (shape 4, mean 0.15 s, no night
    effect) where count > 0; aperiodic exponent Gaussian (no night effect). ``loc_rr`` maps a
    location to its own night rate ratio (overrides ``rr``).
    """
    rng = np.random.default_rng(seed)
    b0 = np.log(0.04)
    rows = []
    for p in range(n_patients):
        u = rng.normal(0, 0.5)
        loc = locations[p % len(locations)] if locations else "unknown"
        prr = loc_rr[loc] if loc_rr else rr
        for c in range(n_channels):
            v = rng.normal(0, 0.3)
            for k in range(n_clips):
                night = int(k % 2)
                usable = rng.uniform(60, 90)
                mu = usable * np.exp(b0 + np.log(prr) * night + u + v)
                count = rng.poisson(mu) if poisson else rng.negative_binomial(theta, theta / (theta + mu))
                dur = rng.gamma(4.0, 0.15 / 4.0) if count > 0 else np.nan
                rows.append(dict(
                    patient=f"P{p}", clip_id=f"P{p}_{k:04d}", channel=f"ch{c}", location=loc,
                    night=night, usable_s=usable, burst_count=int(count), dur_mean_s=dur,
                    ap_exponent=1.5 + u * 0.2 + rng.normal(0, 0.1),
                    epoch=f"e{k * epochs_per_patient // n_clips}", design=design,
                    settings_unknown=settings_unknown,
                    slot=f"{(3 + 12 * night):02d}" if design == "slot" else None))
    return pd.DataFrame(rows)


SIM = simulate()


@pytest.fixture(scope="module")
def r_result(tmp_path_factory):
    if not HAS_R:
        pytest.skip("Rscript not on PATH")
    return run_models(SIM, tmp_path_factory.mktemp("r"), CFG)


# ---------------------------------------------------------------- brief tests

@needs_r
def test_recovers_known_night_effect(r_result):
    rr = r_result["estimates"].query("term == 'night'").rate_ratio.item()
    assert 1.3 < rr < 1.7 and r_result["engine"] == "glmmTMB"


def test_permutation_for_few_patients(tmp_path):
    res = run_models(SIM.query("patient in ['P0','P1','P2']"), tmp_path, CFG)
    assert res["engine"] == "permutation"


def _feature_inputs():
    """Feature rows, clip table, keep, epochs and design for 10 patients; P9 is fully peri-ictal."""
    clips, feats = [], []
    t0 = pd.Timestamp("2026-03-02 12:00", tz="UTC")
    for p in range(10):
        for k in range(12):
            cid = f"P{p}_{k:04d}"
            ts = t0 + pd.Timedelta(hours=7 * k + p)
            trig = "scheduled" if k < 10 else "magnet"
            clips.append(dict(patient=f"P{p}", clip_id=cid, timestamp=ts, trigger=trig))
            for ch in ("ch0", "ch1"):
                for band in ("beta", "low_gamma"):
                    feats.append(dict(patient=f"P{p}", clip_id=cid, timestamp=ts, night=bool(k % 2),
                                      trigger=trig, channel=ch, location="unknown", usable_s=80.0,
                                      band=band, burst_count=3, dur_mean_s=0.2, ap_exponent=1.4,
                                      rolloff_flag=False))
    clips = pd.DataFrame(clips, index=pd.RangeIndex(100, 100 + 120))
    feats = pd.DataFrame(feats)
    keep = pd.Series(True, index=clips.index)
    keep[clips["patient"] == "P9"] = False
    epochs = clips.assign(epoch="2026-03")
    design = {f"P{p}": "day_night" for p in range(10)}
    return feats, clips, keep, epochs, design


def test_patient_without_rows_dropped(caplog):                         # Review Focus 3
    feats, clips, keep, epochs, design = _feature_inputs()
    with caplog.at_level(logging.WARNING):
        md = prepare_model_data(feats, clips, keep, epochs, design)
    assert "P9" not in set(md.patient)
    assert md.patient.nunique() == 9
    assert md.attrs["excluded"]["patients"] == {"P9": "periictal"}
    assert "P9" in caplog.text


@pytest.fixture(scope="module")
def fallback_result(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(shutil, "which", lambda _: None)
    try:
        with pytest.warns(UserWarning, match="statsmodels GEE fallback"):
            res = run_models(SIM, tmp_path_factory.mktemp("fb"), CFG)
    finally:
        mp.undo()
    return res


def test_fallback_when_no_r(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.warns(UserWarning, match="statsmodels GEE fallback"):
        res = run_models(SIM, tmp_path, CFG)
    assert res["engine"] == "statsmodels_fallback"
    assert "Rscript" in res["engine_reason"]
    rr = res["estimates"].query("term == 'night'").rate_ratio.item()
    assert 1.3 < rr < 1.7
    assert pd.read_csv(tmp_path / "stats_estimates.csv")["engine"].eq("statsmodels_fallback").all()
    assert pd.read_csv(tmp_path / "stats_night_effects.csv")["engine"].eq("statsmodels_fallback").all()
    assert any("population-averaged" in c for c in res["diagnostics"]["fallback_caveats"])
    assert res["diagnostics"]["models"]["primary_gee_nb"]["converged"] is True


@needs_r
def test_fallback_gee_se_close_to_glmmtmb(fallback_result, r_result):
    se_gee = fallback_result["estimates"].query("term == 'night'").se.item()
    se_r = r_result["estimates"].query("term == 'night'").se.item()
    assert abs(se_gee / se_r - 1) < 0.30
    ne = fallback_result["night_effects"].set_index("model")
    assert set(ne.index) == {"primary", "duration", "aperiodic"}
    assert ne.loc["primary", "ratio_ci_low"] < TRUE_RR < ne.loc["primary", "ratio_ci_high"]


def test_bh():
    assert np.allclose(bh_adjust(pd.Series([0.01, 0.04, 0.03])), [0.03, 0.04, 0.04])


def test_lopo_never_shares_patients():
    n = 0
    for tr, te in lopo_splits(SIM):
        assert set(SIM.patient.iloc[tr]).isdisjoint(set(SIM.patient.iloc[te]))
        assert SIM.patient.iloc[te].nunique() == 1
        assert len(tr) + len(te) == len(SIM)
        n += 1
    assert n == SIM.patient.nunique()


# ---------------------------------------------------------------- prepare_model_data

def test_prepare_filters_and_counts_reasons():
    feats, clips, keep, epochs, design = _feature_inputs()
    # P0: one clip outside the epoch window, one channel row with a roll-off flag
    epochs = epochs[epochs["clip_id"] != "P0_0000"]
    feats.loc[(feats.clip_id == "P0_0001") & (feats.channel == "ch0"), "rolloff_flag"] = True
    md = prepare_model_data(feats, clips, keep, epochs, design)
    ex = md.attrs["excluded"]["rows"]
    assert ex["not_beta"] == 10 * 12 * 2
    assert ex["not_scheduled"] == 10 * 2 * 2          # 2 magnet clips x 2 channels, beta only
    assert ex["periictal"] == 10 * 2                  # P9 scheduled beta rows
    assert ex["outside_epoch_window"] == 2
    assert ex["rolloff_flag"] == 1
    assert set(md.band) == {"beta"} and set(md.trigger) == {"scheduled"}
    assert len(md) == 9 * 10 * 2 - 3
    assert md["night"].isin([0, 1]).all() and md["epoch"].eq("2026-03").all()
    assert md["slot"].isna().all()


def test_prepare_adds_slot_for_slot_design():
    feats, clips, keep, epochs, design = _feature_inputs()
    design["P1"] = "slot"
    md = prepare_model_data(feats, clips, keep, epochs, design, tz="America/New_York")
    s = md[md.patient == "P1"]
    local_h = pd.to_datetime(s.timestamp, utc=True).dt.tz_convert("America/New_York").dt.hour
    assert (s["slot"] == local_h.map(lambda h: f"{h:02d}")).all()
    assert md.loc[md.patient != "P1", "slot"].isna().all()
    assert set(md.loc[md.patient == "P1", "design"]) == {"slot"}


def test_prepare_patient_with_only_unscheduled_clips_named():
    feats, clips, keep, epochs, design = _feature_inputs()
    feats.loc[feats.patient == "P3", "trigger"] = "magnet"
    clips.loc[clips.patient == "P3", "trigger"] = "magnet"
    md = prepare_model_data(feats, clips, keep, epochs, design)
    assert md.attrs["excluded"]["patients"] == {"P3": "not_scheduled", "P9": "periictal"}


def test_prepare_rejects_misaligned_keep():
    feats, clips, keep, epochs, design = _feature_inputs()
    with pytest.raises(ValueError, match="keep"):
        prepare_model_data(feats, clips, keep.iloc[:-5], epochs, design)


# ---------------------------------------------------------------- permutation

def test_permutation_exact_enumeration_known_p():
    rows = []
    for p, d in enumerate([0.5, 0.4, 0.6]):          # all night > day
        for night in (0, 1):
            rate = 0.05 * np.exp(d * night)
            rows.append(dict(patient=f"P{p}", night=night, usable_s=100.0, burst_count=rate * 100 - 0.5))
    res = permutation_day_night(pd.DataFrame(rows))
    assert res["exact"] and res["n_patients"] == 3
    assert res["p"] == pytest.approx(2 / 8)           # only all + and all - are as extreme
    assert res["p_min"] == pytest.approx(2 / 8)
    assert res["rate_ratio"] == pytest.approx(np.exp(0.5))


def test_permutation_monte_carlo_seeded_and_detects_effect():
    md = SIM[SIM.patient.isin([f"P{i}" for i in range(10)])]
    a = permutation_day_night(md, n_perm=500, seed=1)
    b = permutation_day_night(md, n_perm=500, seed=1)
    assert not a["exact"] and a["p"] == b["p"]
    assert a["p"] < 0.01 and 1.3 < a["rate_ratio"] < 1.7


def test_permutation_drops_patient_without_both_periods():
    md = SIM[SIM.patient.isin(["P0", "P1", "P2"])].copy()
    md = md[~((md.patient == "P2") & (md.night == 1))]
    res = permutation_day_night(md)
    assert res["n_patients"] == 2 and res["dropped_patients"] == {"P2": "no night rows"}


def test_permutation_engine_reports_bh_and_writes_record(tmp_path):
    res = run_models(SIM.query("patient in ['P0','P1','P2']"), tmp_path, CFG)
    ne = res["night_effects"]
    assert set(ne.model) == {"primary", "duration", "aperiodic"}
    assert ne["p_bh"].notna().all() and (ne["p_bh"] >= ne["p"] - 1e-12).all()
    rec = json.loads((tmp_path / "run_record_stats.json").read_text())
    assert rec["engine"] == "permutation" and "min_patients_mixed" in rec["engine_reason"]


# ---------------------------------------------------------------- glmmTMB engine details

@needs_r
def test_r_result_reports_assumption_checks(r_result):
    d = r_result["diagnostics"]
    nb, po = d["models"]["primary_nb"], d["models"]["primary_poisson"]
    assert nb["pdHess"] is True and nb["converged"] is True
    assert nb["aic"] < po["aic"]                      # simulated data are overdispersed
    assert 0 <= nb["dispersion_p"] <= 1 and po["dispersion_p"] < 0.05
    assert 1.5 < nb["sigma"] < 6                       # theta = 3
    est = r_result["estimates"].query("term == 'night'").iloc[0]
    assert est.rr_ci_low < TRUE_RR < est.rr_ci_high
    assert np.isclose(est.rr_ci_low, np.exp(est.estimate - 1.959964 * est.se))


@needs_r
def test_r_secondary_models_and_bh(r_result):
    ne = r_result["night_effects"].set_index("model")
    assert set(ne.index) == {"primary", "duration", "aperiodic"}
    assert ne.loc["primary", "p"] < 1e-6
    assert 0.8 < ne.loc["duration", "ratio"] < 1.2    # no simulated duration effect
    assert abs(ne.loc["aperiodic", "estimate"]) < 0.05
    assert np.allclose(ne["p_bh"], bh_adjust(ne["p"]))
    assert r_result["estimates"].query("term == 'night'").p_bh.item() == ne.loc["primary", "p_bh"]
    assert r_result["slot"] == {"skipped": "no slot-design patients"}
    assert r_result["diagnostics"]["headline"]["choice"] == "pooled"
    assert r_result["diagnostics"]["headline"]["lrt_p"] is None


LOC_RR = {"thalamic": 1.2, "hippocampal": 2.0}


@needs_r
def test_r_location_interaction_per_location_headline_epochs_and_slot(tmp_path):
    a = simulate(n_patients=8, n_channels=2, n_clips=40, seed=3,
                 locations=list(LOC_RR), epochs_per_patient=2, loc_rr=LOC_RR)
    s = simulate(n_patients=6, n_channels=2, n_clips=40, seed=4, design="slot")
    s["patient"] = "S" + s["patient"]
    s["clip_id"] = "S" + s["clip_id"]
    res = run_models(pd.concat([a, s], ignore_index=True), tmp_path, CFG)
    d = res["diagnostics"]
    assert d["terms"] == {"location": True, "epoch": True}
    h = d["headline"]
    assert h["choice"] == "per_location" and h["lrt_p"] < 0.05 and h["alpha"] == 0.05
    est = res["estimates"].set_index("term")
    assert "night" not in est.index and "night_mean_over_locations" in est.index
    for loc, rr in LOC_RR.items():
        row = est.loc[f"night@{loc}"]
        assert row.rr_ci_low < rr < row.rr_ci_high
        assert np.isfinite(row.p_bh)
    ne = res["night_effects"]
    assert set(ne.loc[ne.model == "primary", "term"]) == {"night@thalamic", "night@hippocampal"}
    assert np.allclose(ne["p_bh"], bh_adjust(ne["p"]))
    assert any(t.startswith("epoch") for t in est.index)
    assert res["slot"]["engine"] == "glmmTMB"
    assert res["slot"]["family_choice"]["family"] == "nbinom2"   # theta 3 slot data
    assert res["slot"]["model"] == "slot_nb"
    assert res["slot"]["estimates"].term.str.startswith("slot").any()
    assert set(a.patient) == set(d["night_patients"])


@needs_r
def test_r_location_without_interaction_pools(tmp_path):
    a = simulate(n_patients=8, n_channels=2, n_clips=40, seed=5, locations=list(LOC_RR))
    res = run_models(a, tmp_path, CFG)
    h = res["diagnostics"]["headline"]
    assert h["choice"] == "pooled" and h["lrt_p"] >= 0.05
    night = res["estimates"].query("term == 'night'")
    assert night.model.item() == "primary_nb_pooled"
    assert night.rr_ci_low.item() < TRUE_RR < night.rr_ci_high.item()
    assert not res["estimates"].term.str.startswith("night:").any()


def test_fallback_location_interaction_per_location(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    a = simulate(n_patients=8, n_channels=2, n_clips=40, seed=3, locations=list(LOC_RR),
                 loc_rr=LOC_RR)
    with pytest.warns(UserWarning, match="fallback"):
        res = run_models(a, tmp_path, CFG)
    h = res["diagnostics"]["headline"]
    assert h["choice"] == "per_location" and h["test"]["method"] == "robust Wald (GEE)"
    est = res["estimates"].set_index("term")
    for loc, rr in LOC_RR.items():
        assert est.loc[f"night@{loc}", "rr_ci_low"] < rr < est.loc[f"night@{loc}", "rr_ci_high"]


def test_month_epochs_never_enter_as_fixed_effects(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    md = simulate(n_patients=6, n_channels=2, n_clips=40, seed=6, epochs_per_patient=3,
                  settings_unknown=True)
    with pytest.warns(UserWarning):
        res = run_models(md, tmp_path, CFG)
    assert res["diagnostics"]["terms"]["epoch"] is False
    assert not res["all_estimates"].term.str.contains("epoch").any()
    known = md.assign(settings_unknown=False)
    with pytest.warns(UserWarning):
        res2 = run_models(known, tmp_path, CFG)
    assert res2["diagnostics"]["terms"]["epoch"] is True
    assert res2["estimates"].term.str.contains("epoch").any()


def test_epoch_labels_only_known_epochs():
    d = pd.DataFrame(dict(patient=["P0"] * 5 + ["P1"] * 3,
                          epoch=["A", "A", "B", "2026-01", "2026-02", "X", "Y", "Y"],
                          settings_unknown=[False, False, False, True, True, False, False, False]))
    assert list(rm._epoch_labels(d)) == ["ref", "ref", "P0|B", "ref", "ref", "P1|X", "ref", "ref"]


def test_prepare_carries_settings_unknown():
    feats, clips, keep, epochs, design = _feature_inputs()
    epochs["settings_unknown"] = epochs["clip_id"].str.startswith("P0")
    md = prepare_model_data(feats, clips, keep, epochs, design)
    assert md.loc[md.patient == "P0", "settings_unknown"].all()
    assert not md.loc[md.patient != "P0", "settings_unknown"].any()


def test_engine_none_when_nothing_fitted(tmp_path):
    md = SIM[SIM.patient.isin(["P0", "P1"])].assign(design="slot", slot="03")
    res = run_models(md, tmp_path, CFG)
    assert res["engine"] == "none" and res["diagnostics"]["skipped"]["night"]
    assert "slot-design patients" in res["slot"]["skipped"]


def test_run_models_accepts_boolean_night(tmp_path):
    md = SIM.query("patient in ['P0','P1','P2']").assign(night=lambda x: x.night.astype(bool))
    res = run_models(md, tmp_path, CFG)
    assert res["engine"] == "permutation" and 1.2 < res["estimates"].rate_ratio.item() < 1.9


def test_r_timeout_bytes_stderr_decoded(tmp_path, monkeypatch):
    import subprocess

    def boom(*a, **k):
        raise subprocess.TimeoutExpired(cmd="Rscript", timeout=1, stderr=b"slow fit here")
    monkeypatch.setattr(shutil, "which", lambda _: "/usr/bin/Rscript")
    monkeypatch.setattr(subprocess, "run", boom)
    with pytest.raises(RuntimeError, match="slow fit here") as ei:
        run_models(SIM, tmp_path, CFG)
    assert "b'" not in str(ei.value)


def test_run_record_extra_cannot_override_core_keys(tmp_path):
    from rnsbursts.runrecord import write_run_record
    with pytest.raises(ValueError, match="collide"):
        write_run_record(tmp_path, CFG, "stats", extra={"stage": "x"})


@needs_r
def test_r_failure_raises_with_stderr(tmp_path, monkeypatch):
    bad = tmp_path / "bad.R"
    bad.write_text('stop("deliberate failure 42")\n')
    monkeypatch.setattr(rm, "R_SCRIPT", bad)
    with pytest.raises(RuntimeError, match="deliberate failure 42"):
        run_models(SIM, tmp_path, CFG)


@needs_r
def test_r_run_record_and_outputs(r_result, tmp_path_factory):
    out = tmp_path_factory.getbasetemp()
    rec = next(out.glob("r*/run_record_stats.json"))
    data = json.loads(rec.read_text())
    assert data["engine"] == "glmmTMB" and data["stage"] == "stats"
    assert data["headline"] == "pooled"
    assert data["model_versions"]["glmmTMB_version"] and data["model_versions"]["DHARMa_version"]
    assert pd.read_csv(rec.parent / "stats_estimates.csv")["engine"].eq("glmmTMB").all()
    assert (rec.parent / "stats_estimates.csv").exists()
    assert (rec.parent / "stats_diagnostics.json").exists()


def test_fallback_marks_nonconvergence_from_warning():
    import warnings as w

    from statsmodels.tools.sm_exceptions import ConvergenceWarning

    def fn():
        w.warn("Iteration limit reached prior to convergence", ConvergenceWarning)
        return rm._terms_frame("primary_gee_nb", []), {}
    _, diag = rm._sm_fit("primary_gee_nb", fn)
    assert diag["converged"] is False and "convergence" in diag["warnings"][0]


# ---------------------------------------------------------------- family choice (controller ruling)

FAMILY_KEYS = {"family", "reason", "aic_nb", "aic_poisson", "theta", "pdHess_nb",
               "dispersion_p_poisson"}


@needs_r
def test_family_choice_nb_on_overdispersed(r_result):
    fc = r_result["diagnostics"]["family_choice"]
    assert set(fc) == FAMILY_KEYS
    assert fc["family"] == "nbinom2" and fc["pdHess_nb"] is True
    assert fc["aic_poisson"] > fc["aic_nb"] + 2 and 1.5 < fc["theta"] < 6
    assert r_result["estimates"].model.unique().tolist() == ["primary_nb"]
    assert r_result["night_effects"].query("model == 'primary'").fitted_model.item() == "primary_nb"


@needs_r
def test_family_choice_poisson_on_equidispersed(tmp_path):
    md = simulate(n_patients=8, n_channels=2, n_clips=40, seed=7, poisson=True)
    res = run_models(md, tmp_path, CFG)
    fc = res["diagnostics"]["family_choice"]
    assert set(fc) == FAMILY_KEYS and fc["family"] == "poisson"
    assert fc["reason"]  # pdHess, theta or AIC rule, whichever fired first
    night = res["estimates"].query("term == 'night'")
    assert night.model.item() == "primary_poisson"
    assert night.rr_ci_low.item() < TRUE_RR < night.rr_ci_high.item()
    ne = res["night_effects"]
    assert ne.query("model == 'primary'").fitted_model.item() == "primary_poisson"
    assert np.allclose(ne["p_bh"], bh_adjust(ne["p"]))
    assert res["estimates"].query("term == 'night'").p_bh.item() == ne.query("model == 'primary'").p_bh.item()
    rec = json.loads((tmp_path / "stats_diagnostics.json").read_text())
    assert rec["family_choice"]["family"] == "poisson"


@needs_r
def test_family_choice_poisson_keeps_location_headline_logic(tmp_path):
    md = simulate(n_patients=8, n_channels=2, n_clips=40, seed=5, locations=list(LOC_RR),
                  poisson=True)
    res = run_models(md, tmp_path, CFG)
    assert res["diagnostics"]["family_choice"]["family"] == "poisson"
    h = res["diagnostics"]["headline"]
    assert h["choice"] == "pooled" and h["lrt_p"] >= 0.05
    assert res["estimates"].query("term == 'night'").model.item() == "primary_poisson_pooled"


def test_family_choice_rule():
    nb = dict(pdHess=True, sigma=3.0, aic=100.0)
    po = dict(pdHess=True, aic=150.0, dispersion_p=0.4)
    assert rm.choose_family(nb, po)["family"] == "nbinom2"
    assert rm.choose_family(dict(nb, sigma=2e3), po)["family"] == "poisson"
    assert rm.choose_family(nb, dict(po, aic=101.9))["family"] == "poisson"
    assert rm.choose_family(nb, dict(po, aic=102.1))["family"] == "nbinom2"
    assert rm.choose_family(nb, dict(po, error="boom"))["family"] == "nbinom2"
    fc = rm.choose_family(dict(error="nb boom"), po)                       # M-8: failed != non-PD
    assert fc["family"] == "poisson" and fc["reason"].startswith("NB fit failed: nb boom")
    assert rm.choose_family(nb, po)["dispersion_p_poisson"] == 0.4


def test_family_choice_nonpd_branch_both_outcomes():
    nonpd = dict(pdHess=False, sigma=2e7, aic=None)
    ok = rm.choose_family(nonpd, dict(pdHess=True, aic=150.0, dispersion_p=0.30))
    assert ok["family"] == "poisson" and "non-positive-definite" in ok["reason"]
    rej = rm.choose_family(nonpd, dict(pdHess=True, aic=150.0, dispersion_p=0.01))
    assert rej["family"] == "nbinom2" and rm.NB_NONPD_REJECTED in rej["reason"]
    assert rej["dispersion_p_poisson"] == 0.01
    assert rm.choose_family(nonpd, dict(pdHess=True, aic=150.0))["family"] == "nbinom2"  # no p


def _diags(**errors):
    names = ["primary_nb", "primary_nb_pooled", "primary_poisson", "primary_poisson_pooled"]
    d = {n: dict(pdHess=True, sigma=2e3 if "nb" in n else 1.0, aic=100.0, dispersion_p=0.5)
         for n in names}  # theta 2e3 -> Poisson
    for n, e in errors.items():
        d[n] = {"error": e}
    return d


def test_pick_family_falls_back_when_pooled_fails():
    nb, po = ["primary_nb", "primary_nb_pooled"], ["primary_poisson", "primary_poisson_pooled"]
    fc, names, msgs = rm._pick_family(_diags(), "primary", nb, po)
    assert fc["family"] == "poisson" and names == po and msgs == []
    fc, names, msgs = rm._pick_family(_diags(primary_poisson_pooled="singular"), "primary", nb, po)
    assert fc["family"] == "nbinom2" and names == nb
    assert len(msgs) == 1 and "primary_poisson_pooled failed" in msgs[0] and "using nbinom2" in msgs[0]
    with pytest.raises(RuntimeError, match="no family has all its models"):
        rm._pick_family(_diags(primary_poisson_pooled="x", primary_nb_pooled="y"), "primary", nb, po)
    with pytest.raises(RuntimeError, match="both the NB and the Poisson model failed"):
        rm._pick_family(_diags(primary_poisson="x", primary_nb="y"), "primary", nb, po)


def test_pick_family_warns_when_nonpd_nb_kept():
    d = {"slot_nb": dict(pdHess=False, sigma=5.0, aic=None),
         "slot_poisson": dict(pdHess=True, aic=99.0, dispersion_p=0.001)}
    fc, names, msgs = rm._pick_family(d, "slot", ["slot_nb"], ["slot_poisson"])
    assert fc["family"] == "nbinom2" and names == ["slot_nb"]
    assert msgs == [f"slot: {rm.NB_NONPD_REJECTED}"]


def _force_nb_nonpd(monkeypatch):
    real = rm._run_r

    def patched(data, specs, cfg, work_dir=None):
        out = real(data, specs, cfg, work_dir)
        out["models"]["primary_nb"]["pdHess"] = False
        return out
    monkeypatch.setattr(rm, "_run_r", patched)


@needs_r
def test_nonpd_nb_on_overdispersed_keeps_nb_and_warns(tmp_path, monkeypatch):
    _force_nb_nonpd(monkeypatch)
    # theta 1.5: clearly overdispersed. (DHARMa's unconditional dispersion test is conservative:
    # at theta 3 with 8 x 2 x 40 rows its Poisson p was 0.28, so the rule would take Poisson.)
    md = simulate(n_patients=8, n_channels=4, n_clips=60, seed=11, theta=1.5)
    with pytest.warns(UserWarning, match="Poisson rejected by dispersion test"):
        res = run_models(md, tmp_path, CFG)
    fc = res["diagnostics"]["family_choice"]
    assert fc["family"] == "nbinom2" and fc["dispersion_p_poisson"] < 0.05
    assert res["estimates"].query("term == 'night'").model.item() == "primary_nb"


@needs_r
def test_nonpd_nb_on_equidispersed_chooses_poisson(tmp_path, monkeypatch):
    _force_nb_nonpd(monkeypatch)
    md = simulate(n_patients=8, n_channels=2, n_clips=40, seed=12, poisson=True)
    res = run_models(md, tmp_path, CFG)
    fc = res["diagnostics"]["family_choice"]
    assert fc["family"] == "poisson" and "non-positive-definite" in fc["reason"]
    assert fc["dispersion_p_poisson"] >= 0.05
    assert res["estimates"].query("term == 'night'").model.item() == "primary_poisson"


@needs_r
def test_failed_poisson_pooled_falls_back_to_nb_headline(tmp_path, monkeypatch):
    real = rm._run_r

    def patched(data, specs, cfg, work_dir=None):
        out = real(data, specs, cfg, work_dir)
        out["models"]["primary_poisson_pooled"] = {"family": "poisson", "error": "forced", "terms": []}
        return out
    monkeypatch.setattr(rm, "_run_r", patched)
    md = simulate(n_patients=8, n_channels=2, n_clips=40, seed=5, locations=list(LOC_RR), poisson=True)
    with pytest.warns(UserWarning, match="using nbinom2"):
        res = run_models(md, tmp_path, CFG)
    assert res["diagnostics"]["family_choice"]["family"] == "nbinom2"
    night = res["estimates"].query("term == 'night'")
    assert night.model.item() == "primary_nb_pooled" and np.isfinite(night.rate_ratio.item())


@needs_r
def test_slot_family_choice(tmp_path):
    s = simulate(n_patients=6, n_channels=2, n_clips=40, seed=13, design="slot", poisson=True)
    res = run_models(s, tmp_path, CFG)
    fc = res["slot"]["family_choice"]
    assert set(fc) == FAMILY_KEYS and fc["family"] == "poisson"
    assert res["slot"]["model"] == "slot_poisson"
    assert res["slot"]["estimates"].model.unique().tolist() == ["slot_poisson"]


def test_fallback_records_family_choice(fallback_result):
    fc = fallback_result["diagnostics"]["family_choice"]
    assert set(fc) == FAMILY_KEYS and fc["family"] == "nbinom2" and "fallback" in fc["reason"]


@needs_r
def test_r_exchange_files_live_under_out_dir(tmp_path, monkeypatch):
    """m7: the data handed to R is written inside the output directory (patient data never goes
    to the system temp dir) and removed afterwards."""
    import tempfile as _tf

    seen = []
    real = _tf.TemporaryDirectory

    def spy(*a, **kw):
        seen.append(kw.get("dir"))
        return real(*a, **kw)

    monkeypatch.setattr(rm.tempfile, "TemporaryDirectory", spy)
    md = simulate(n_patients=8, n_channels=2, n_clips=20, seed=21, poisson=True)
    run_models(md, tmp_path, CFG)
    assert seen and all(Path(d) == tmp_path for d in seen)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith("rnsbursts_r_")]
