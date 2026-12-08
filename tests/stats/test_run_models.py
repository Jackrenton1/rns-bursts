"""Task 9: statistical models (glmmTMB via Rscript, statsmodels fallback, permutation engine)."""
import json
import logging
import shutil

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
             locations=None, epochs_per_patient=1, design="day_night"):
    """Model-ready rows: NB counts with patient and channel random intercepts.

    log mu = log(usable_s) + b0 + log(rr) * night + u_p + v_c(p); u ~ N(0, 0.5^2), v ~ N(0, 0.3^2);
    usable_s ~ U(60, 90); NB2 with size theta. Durations Gamma (shape 4, mean 0.15 s, no night
    effect) where count > 0; aperiodic exponent Gaussian (no night effect).
    """
    rng = np.random.default_rng(seed)
    b0 = np.log(0.04)
    rows = []
    for p in range(n_patients):
        u = rng.normal(0, 0.5)
        loc = locations[p % len(locations)] if locations else "unknown"
        for c in range(n_channels):
            v = rng.normal(0, 0.3)
            for k in range(n_clips):
                night = int(k % 2)
                usable = rng.uniform(60, 90)
                mu = usable * np.exp(b0 + np.log(rr) * night + u + v)
                count = rng.negative_binomial(theta, theta / (theta + mu))
                dur = rng.gamma(4.0, 0.15 / 4.0) if count > 0 else np.nan
                rows.append(dict(
                    patient=f"P{p}", clip_id=f"P{p}_{k:04d}", channel=f"ch{c}", location=loc,
                    night=night, usable_s=usable, burst_count=int(count), dur_mean_s=dur,
                    ap_exponent=1.5 + u * 0.2 + rng.normal(0, 0.1),
                    epoch=f"e{k * epochs_per_patient // n_clips}", design=design,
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


@pytest.mark.filterwarnings("ignore")
def test_fallback_when_no_r(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    res = run_models(SIM, tmp_path, CFG)
    assert res["engine"] == "statsmodels_fallback"
    assert "Rscript" in res["engine_reason"]
    rr = res["estimates"].query("term == 'night'").rate_ratio.item()
    assert 1.3 < rr < 1.7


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


@needs_r
def test_r_location_interaction_epochs_and_slot(tmp_path):
    a = simulate(n_patients=8, n_channels=2, n_clips=40, seed=3,
                 locations=["thalamic", "hippocampal"], epochs_per_patient=2)
    s = simulate(n_patients=6, n_channels=2, n_clips=40, seed=4, design="slot")
    s["patient"] = "S" + s["patient"]
    s["clip_id"] = "S" + s["clip_id"]
    res = run_models(pd.concat([a, s], ignore_index=True), tmp_path, CFG)
    d = res["diagnostics"]
    assert d["terms"] == {"location": True, "epoch": True}
    terms = set(res["estimates"].term)
    assert {"night", "night@thalamic", "night@hippocampal"} <= terms
    assert any(t.startswith("epoch") for t in terms)
    assert 0 <= d["location_interaction"]["p"] <= 1
    assert res["slot"]["engine"] == "glmmTMB"
    assert res["slot"]["estimates"].term.str.startswith("slot").any()
    assert set(a.patient) == set(res["diagnostics"]["night_patients"])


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
    assert (rec.parent / "stats_estimates.csv").exists()
    assert (rec.parent / "stats_diagnostics.json").exists()


def test_fallback_marks_nonconvergence_from_warning():
    import warnings as w

    def fn():
        w.warn("Laplace fitting did not converge, |gradient|=0.01")
        return rm._terms_frame("primary_poisson_mixed", []), {"converged": None}
    _, diag = rm._sm_fit("primary_poisson_mixed", fn)
    assert diag["converged"] is False and "did not converge" in diag["warnings"][0]
