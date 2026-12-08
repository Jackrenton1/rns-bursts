"""CLI: the validation gate, adapter registry and an end-to-end synthetic run (Task 12).

The end-to-end run (``e2e`` fixture, slow) uses reduced settings so the suite stays tractable;
they are listed in ``E2E_*`` below and are NOT production settings:

* calibrate ``--n-clips 2`` (production 20), validate ``--n-clips 2 --n-recovery-clips 40``
  (production 20 / 40; recovery at 20 gives A90 = 4.0, on the gate edge, so it stays at 40);
* ``coupling.n_surrogates`` 5, ``coupling.max_clips_per_patient`` 2, ``stats.dharma_n_sim`` 50;
* ``SyntheticSource(8, E2E_CLIPS, seed=3, night_rate_ratio=1.5)``.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from rnsbursts import cli
from rnsbursts.config import config_hash, load_config

ROOT = Path(__file__).resolve().parents[1]
K = {"beta": 5.5, "low_gamma": 6.0, "low_gamma_narrow": 5.25}

E2E_CLIPS = 60
E2E_CAL_CLIPS = 2
E2E_VAL_CLIPS = 2
E2E_RECOVERY_CLIPS = 40
PLANTED_RR = 1.5
PLANTED_DAY_RATE = 0.1  # SyntheticSource default beta_rate_per_s (planted bursts/s per channel)


# ----------------------------------------------------------------------------- helpers

_DROP = object()  # _validation(..., key=_DROP) removes the key

class StubSource:
    """A non-synthetic adapter stand-in: the gate must stop before it is ever read."""

    def __init__(self, **options):
        self.options = options

    def clips(self):
        raise AssertionError("the validation gate must refuse before any clip is read")

    def events(self):
        return None

    def seizure_labels(self):
        return None

    def programming(self):
        return None


def _write_cfg(path: Path, k=K, k_calibration_clips=20, **overrides) -> Path:
    raw = yaml.safe_load((ROOT / "config" / "default.yaml").read_text())
    raw["bursts"]["k"] = k
    if k_calibration_clips is None:
        raw["bursts"].pop("k_calibration_clips", None)
    else:
        raw["bursts"]["k_calibration_clips"] = k_calibration_clips
    for dotted, value in overrides.items():
        cur = raw
        *head, last = dotted.split("__")
        for part in head:
            cur = cur[part]
        cur[last] = value
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def _validation(out: Path, cfg: dict, **changes) -> Path:
    rec = {"config_hash": config_hash(cfg), "k": cfg["bursts"]["k"], "passed": True,
           "rows": [{"test": "false_rate", "passed": True}, {"test": "detection_floor", "passed": True}],
           "A90": 3.5, "code_version": "0.1.0", "timestamp": "2026-12-08T00:00:00+00:00",
           "settings": {"seed": 1, "n_clips_per_condition": 20, "n_recovery_clips": 40}}
    rec.update(changes)
    for key in [k for k, v in changes.items() if v is _DROP]:
        del rec[key]
    out.mkdir(parents=True, exist_ok=True)
    p = out / "validation.json"
    p.write_text(json.dumps(rec))
    return p


@pytest.fixture
def stub_adapter(monkeypatch):
    monkeypatch.setitem(cli.ADAPTERS, "stub", StubSource)


# ----------------------------------------------------------------------------- fast tests

def test_version_is_release():
    from rnsbursts._version import __version__
    assert __version__ == "0.1.0"


def test_console_entry_point_declared():
    import tomllib
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert meta["project"]["scripts"]["rnsbursts"] == "rnsbursts.cli:main"


def test_module_help_runs():
    r = subprocess.run([sys.executable, "-m", "rnsbursts", "--help"], capture_output=True, text=True,
                       cwd=ROOT, env={"PYTHONPATH": str(ROOT / "src"), "PATH": "/usr/bin:/bin"})
    assert r.returncode == 0, r.stderr
    for cmd in ("calibrate", "validate", "run"):
        assert cmd in r.stdout


def test_registry_has_synthetic_only():
    assert set(cli.ADAPTERS) == {"synthetic"}


def test_unknown_source_is_a_clear_error(tmp_path, capsys):
    c = _write_cfg(tmp_path / "c.yaml")
    rc = cli.main(["run", "--config", str(c), "--source", "nope", "--out", str(tmp_path / "o")])
    err = capsys.readouterr().err
    assert rc != 0
    assert "unknown source 'nope'" in err and "synthetic" in err


def test_run_refuses_nonsynthetic_without_validation(tmp_path, capsys, stub_adapter):
    c = _write_cfg(tmp_path / "c.yaml")
    out = tmp_path / "o"
    rc = cli.main(["run", "--config", str(c), "--source", "stub", "--out", str(out)])
    err = capsys.readouterr().err
    assert rc != 0
    assert "validation.json" in err and "rnsbursts validate" in err
    assert not (out / "features.parquet").exists()


@pytest.mark.parametrize("change, needle", [
    ({"passed": False}, "did not pass"),
    ({"config_hash": "000000000000"}, "config_hash"),
    ({"k": {"beta": 9.0, "low_gamma": 6.0, "low_gamma_narrow": 5.25}}, "k"),
])
def test_run_refuses_nonsynthetic_on_mismatch(tmp_path, capsys, stub_adapter, change, needle):
    c = _write_cfg(tmp_path / "c.yaml")
    out = tmp_path / "o"
    _validation(out, load_config(c), **change)
    rc = cli.main(["run", "--config", str(c), "--source", "stub", "--out", str(out)])
    err = capsys.readouterr().err
    assert rc != 0
    assert needle in err
    if "k" in change:
        assert "beta" in err  # names the band whose k differs


def test_gate_accepts_matching_validation(tmp_path):
    c = _write_cfg(tmp_path / "c.yaml")
    cfg = load_config(c)
    _validation(tmp_path, cfg)
    assert cli.check_validation(tmp_path, cfg) is not None


def _refusal(tmp_path, capsys, cfg_kw=None, **change) -> str:
    c = _write_cfg(tmp_path / "c.yaml", **(cfg_kw or {}))
    out = tmp_path / "o"
    _validation(out, load_config(c), **change)
    rc = cli.main(["run", "--config", str(c), "--source", "stub", "--out", str(out)])
    err = capsys.readouterr().err
    assert rc == 2 and "refusing to run" in err
    assert not (out / "features.parquet").exists()
    return err


@pytest.mark.parametrize("settings, needle", [
    ({"seed": 1, "n_clips_per_condition": 2, "n_recovery_clips": 40},
     "n_clips_per_condition=2 < validation.min_calibration_clips (20)"),
    ({"seed": 1, "n_clips_per_condition": 20, "n_recovery_clips": 2},
     "n_recovery_clips=2 < validation.min_recovery_clips (40)"),
    ({"seed": 1}, "n_clips_per_condition not recorded"),
])
def test_gate_refuses_small_validation(tmp_path, capsys, stub_adapter, settings, needle):
    assert needle in _refusal(tmp_path, capsys, settings=settings)


@pytest.mark.parametrize("kc, needle", [
    (None, "bursts.k_calibration_clips is missing"),
    (5, "bursts.k_calibration_clips=5 < validation.min_calibration_clips (20)"),
])
def test_gate_refuses_small_calibration(tmp_path, capsys, stub_adapter, kc, needle):
    assert needle in _refusal(tmp_path, capsys, cfg_kw={"k_calibration_clips": kc})


def test_gate_minimums_come_from_config(tmp_path, stub_adapter):
    c = _write_cfg(tmp_path / "c.yaml", k_calibration_clips=5, validation__min_calibration_clips=5,
                   validation__min_recovery_clips=10)
    cfg = load_config(c)
    _validation(tmp_path, cfg, settings={"n_clips_per_condition": 5, "n_recovery_clips": 10})
    assert cli.check_validation(tmp_path, cfg)["passed"] is True


@pytest.mark.parametrize("change, needle", [
    ({"rows": []}, "no acceptance rows"),
    ({"rows": [{"test": "false_rate", "passed": True}, {"test": "onset_error", "passed": False}]},
     "acceptance rows not passed: onset_error"),
    ({"A90": _DROP}, "no A90"),
    ({"A90": None}, "no A90"),
    ({"timestamp": _DROP}, "no timestamp"),
])
def test_gate_rechecks_rows_and_fields(tmp_path, capsys, stub_adapter, change, needle):
    assert needle in _refusal(tmp_path, capsys, **change)


@pytest.mark.parametrize("payload", ["[1, 2]", "\"passed\"", "null"])
def test_gate_rejects_non_object_json(tmp_path, payload):
    cfg = load_config(_write_cfg(tmp_path / "c.yaml"))
    (tmp_path / "validation.json").write_text(payload)
    with pytest.raises(cli.CLIError, match="not a JSON object"):
        cli.check_validation(tmp_path, cfg)


class _ListSource:
    def __init__(self, clips):
        self._clips = clips

    def clips(self):
        yield from self._clips

    def events(self):
        return None

    def seizure_labels(self):
        return None

    def programming(self):
        return None


def test_run_refuses_clip_ids_shared_across_patients(tmp_path, capsys, monkeypatch):
    from rnsbursts.io.synthetic import make_clip
    clips = [make_clip(np.random.default_rng(i), exponent=1.5, dur_s=5, n_channels=1, patient=p,
                       clip_id=cid)[0]
             for i, (p, cid) in enumerate([("A", "c1"), ("B", "c1"), ("A", "c2"), ("B", "c3")])]
    monkeypatch.setitem(cli.ADAPTERS, "synthetic", lambda **_: _ListSource(clips))
    c = _write_cfg(tmp_path / "c.yaml")
    out = tmp_path / "o"
    rc = cli.main(["run", "--config", str(c), "--source", "synthetic", "--out", str(out)])
    err = capsys.readouterr().err
    assert rc == 2 and "more than one patient" in err and "c1 (2 patients)" in err
    assert not (out / "features.parquet").exists()


def test_gate_rejects_unreadable_validation(tmp_path):
    cfg = load_config(_write_cfg(tmp_path / "c.yaml"))
    (tmp_path / "validation.json").write_text("{not json")
    with pytest.raises(cli.CLIError, match="validation.json"):
        cli.check_validation(tmp_path, cfg)


@pytest.mark.parametrize("cmd", ["validate", "run"])
def test_null_k_is_an_error(tmp_path, capsys, cmd):
    c = _write_cfg(tmp_path / "c.yaml", k=None)
    argv = [cmd, "--config", str(c), "--out", str(tmp_path / "o")]
    if cmd == "run":
        argv += ["--source", "synthetic"]
    rc = cli.main(argv)
    assert rc != 0
    assert "bursts.k is null" in capsys.readouterr().err


def test_source_config_unknown_option(tmp_path, capsys):
    c = _write_cfg(tmp_path / "c.yaml")
    sc = tmp_path / "src.yaml"
    sc.write_text("n_patients: 2\nbogus_option: 1\n")
    rc = cli.main(["run", "--config", str(c), "--source", "synthetic", "--source-config", str(sc),
                   "--out", str(tmp_path / "o")])
    assert rc != 0
    assert "bogus_option" in capsys.readouterr().err


def test_forest_rows_include_secondary_night_rows():
    est = pd.DataFrame([
        dict(model="primary_nb", term="(Intercept)", rate_ratio=0.1, rr_ci_low=0.08, rr_ci_high=0.12),
        dict(model="primary_nb", term="night", rate_ratio=1.4, rr_ci_low=1.3, rr_ci_high=1.5)])
    all_est = pd.concat([est, pd.DataFrame([
        dict(model="duration_gamma", term="night", rate_ratio=1.0, rr_ci_low=0.9, rr_ci_high=1.1),
        dict(model="duration_gamma", term="(Intercept)", rate_ratio=0.2, rr_ci_low=0.1, rr_ci_high=0.3),
        dict(model="primary_poisson", term="night", rate_ratio=1.4, rr_ci_low=1.3, rr_ci_high=1.5)])])
    ne = pd.DataFrame(dict(model=["primary", "duration"], fitted_model=["primary_nb", "duration_gamma"]))
    rows = cli.forest_estimates({"estimates": est, "all_estimates": all_est, "night_effects": ne,
                                 "engine": "glmmTMB"})
    assert sorted(zip(rows["model"], rows["term"])) == [
        ("duration_gamma", "night"), ("primary_nb", "(Intercept)"), ("primary_nb", "night")]
    assert (rows["engine"] == "glmmTMB").all()


# ----------------------------------------------------------------------------- end to end

@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    base = tmp_path_factory.mktemp("e2e")
    raw = yaml.safe_load((ROOT / "config" / "default.yaml").read_text())
    raw["coupling"]["n_surrogates"] = 5
    raw["coupling"]["max_clips_per_patient"] = 2
    raw["stats"]["dharma_n_sim"] = 50
    cfg_dir = base / "config"
    cfg_dir.mkdir()
    (cfg_dir / "study.yaml").write_text(yaml.safe_dump(raw, sort_keys=False))
    src = base / "source.yaml"
    src.write_text(yaml.safe_dump({"n_patients": 8, "clips_per_patient": E2E_CLIPS, "seed": 3,
                                   "night_rate_ratio": PLANTED_RR}))
    out = base / "results"
    rc = {}
    rc["calibrate"] = cli.main(["calibrate", "--config", str(cfg_dir / "study.yaml"),
                                "--n-clips", str(E2E_CAL_CLIPS)])
    cal = cfg_dir / "calibrated.yaml"
    rc["validate"] = cli.main(["validate", "--config", str(cal), "--out", str(out),
                               "--n-clips", str(E2E_VAL_CLIPS),
                               "--n-recovery-clips", str(E2E_RECOVERY_CLIPS)])
    rc["run"] = cli.main(["run", "--config", str(cal), "--source", "synthetic", "--source-config",
                          str(src), "--out", str(out), "--sensitivity"])
    return dict(base=base, cfg_dir=cfg_dir, cal=cal, out=out, rc=rc)


@pytest.mark.slow
def test_e2e_exit_codes(e2e):
    assert e2e["rc"] == {"calibrate": 0, "validate": 0, "run": 0}


@pytest.mark.slow
def test_e2e_calibration_outputs(e2e):
    cfg = load_config(e2e["cal"])
    k = cfg["bursts"]["k"]
    assert set(k) == {"beta", "low_gamma", "low_gamma_narrow"} and all(v > 1 for v in k.values())
    cal = pd.read_csv(e2e["cfg_dir"] / "calibration.csv")
    assert {"exponent", "lowpass_hz", "highpass_hz", "band", "k", "rate_per_s"} <= set(cal.columns)
    assert (cal["k"] == cal["band"].map(k)).all()
    rec = json.loads((e2e["cfg_dir"] / "run_record_calibration.json").read_text())
    assert rec["k"] == k and rec["n_clips_per_condition"] == E2E_CAL_CLIPS
    assert cfg["bursts"]["k_calibration_clips"] == E2E_CAL_CLIPS


@pytest.mark.slow
def test_e2e_small_validation_would_not_open_the_gate(e2e):
    """The e2e's reduced validation is fine for synthetic data but must not admit a real source."""
    with pytest.raises(cli.CLIError) as ei:
        cli.check_validation(e2e["out"], load_config(e2e["cal"]))
    msg = str(ei.value)
    assert f"n_clips_per_condition={E2E_VAL_CLIPS} < validation.min_calibration_clips (20)" in msg
    assert f"k_calibration_clips={E2E_CAL_CLIPS} < validation.min_calibration_clips (20)" in msg


@pytest.mark.slow
def test_e2e_validation_outputs(e2e):
    out = e2e["out"]
    cfg = load_config(e2e["cal"])
    v = json.loads((out / "validation.json").read_text())
    assert set(v) >= {"config_hash", "k", "passed", "rows", "A90", "code_version", "timestamp"}
    assert v["passed"] is True and v["config_hash"] == config_hash(cfg) and v["k"] == cfg["bursts"]["k"]
    assert v["code_version"] == "0.1.0" and v["A90"] is not None and v["A90"] <= 4.0
    rep = pd.read_csv(out / "validation_report.csv")
    assert rep["passed"].all() and len(rep) == len(v["rows"])
    assert len(pd.read_csv(out / "sensitivity_curve.csv")) and len(pd.read_csv(out / "false_rates.csv"))
    assert (out / "run_record_validation.json").exists()


@pytest.mark.slow
def test_e2e_run_outputs(e2e):
    out = e2e["out"]
    for name in ("features.parquet", "features.csv", "exclusions.csv", "audit.csv", "models.json",
                 "models_sensitivity.json", "pretrigger.csv", "coupling.csv",
                 "stats_estimates.csv", "stats_night_effects.csv"):
        assert (out / name).exists(), name
    figs = {p.stem for p in (out / "figures").iterdir()}
    assert {"rate_by_hour", "night_forest", "ap_exponent", "coupling_summary"} <= figs
    assert any(f.startswith("example_clip") for f in figs)
    for stage in ("features", "exclusion", "stats", "coupling", "pretrigger", "figures", "run"):
        rec = json.loads((out / f"run_record_{stage}.json").read_text())
        assert rec["config_hash"] == config_hash(load_config(e2e["cal"])) and rec["code_version"] == "0.1.0"
    audit = pd.read_csv(out / "audit.csv")
    assert len(audit) == 8 and {"kept_day", "kept_night", "flag_low_n", "flag_ratio",
                                "seizure_source"} <= set(audit.columns)
    pre = pd.read_csv(out / "pretrigger.csv")
    assert len(pre) and set(pre["trigger"]) == {"long_episode"}


@pytest.mark.slow
def test_e2e_models_json(e2e):
    m = json.loads((e2e["out"] / "models.json").read_text())
    assert m["engine"] in ("glmmTMB", "statsmodels_fallback")
    assert m["periictal"] == {"before_h": 2, "after_h": 6}
    assert m["seizure_source"] == "labels"
    fc = m["diagnostics"]["family_choice"]
    assert fc["family"] == "poisson"  # synthetic counts are equidispersed (spec 5.7 family rule)
    assert m["night_primary"][0]["fitted_model"] == "primary_poisson"
    assert {"estimates", "night_effects", "diagnostics"} <= set(m["paths"])
    assert "all_estimates" not in m and "estimates" not in m
    prim = [r for r in m["night_primary"] if r["term"] == "night"]
    assert len(prim) == 1


@pytest.mark.slow
def test_e2e_sensitivity_uses_1h_window(e2e):
    out = e2e["out"]
    s = json.loads((out / "models_sensitivity.json").read_text())
    assert s["periictal"] == {"before_h": 1, "after_h": 1}
    main = json.loads((out / "models.json").read_text())
    excl = lambda m: m["diagnostics"]["excluded"]["rows"]["periictal"]  # noqa: E731
    assert excl(s) < excl(main)  # a shorter window excludes fewer rows
    assert (out / "sensitivity" / "stats_night_effects.csv").exists()


def _night_rr(e2e):
    m = json.loads((e2e["out"] / "models.json").read_text())
    r = [r for r in m["night_primary"] if r["term"] == "night"][0]
    return r["ratio"], r["ratio_ci_low"], r["ratio_ci_high"]


@pytest.mark.slow
def test_e2e_night_effect_detected(e2e):
    """The planted night effect is found in the right direction: the headline ratio is above 1 and
    every primary count model that produced a CI (NB, Poisson) has its CI above 1."""
    rr, lo, hi = _night_rr(e2e)
    assert rr > 1.0
    est = pd.read_csv(e2e["out"] / "stats_estimates.csv")
    rows = est[est["model"].str.startswith("primary") & (est["term"] == "night")
               & est["rr_ci_low"].notna()]
    print(rows[["model", "rate_ratio", "rr_ci_low", "rr_ci_high"]].to_string(index=False))
    assert len(rows) and (rows["rr_ci_low"] > 1.0).all()


def predicted_attenuated_rr(out: Path, planted_day_rate: float = PLANTED_DAY_RATE,
                            planted_rr: float = PLANTED_RR, lowpass_hz: float = 90,
                            highpass_hz: float = 4) -> dict:
    """Night/day ratio of DETECTED beta bursts expected when the planted ratio is ``planted_rr``.

    Detected rate = s * planted rate + f, with f the beta false-burst floor (the acceptance run's
    measured false rate for the source's lp/hp, pooled over exponents: ``false_rates.csv``) and s
    the detection sensitivity for the generator's bursts, s = (D - f) / planted_day_rate, D the
    detected day rate of the run's scheduled beta rows. The floor does not scale with night, so
    RR_det = (s * planted_day_rate * planted_rr + f) / (s * planted_day_rate + f).
    """
    fr = pd.read_csv(out / "false_rates.csv")
    fr = fr[(fr["band"] == "beta") & (fr["lowpass_hz"] == lowpass_hz) & (fr["highpass_hz"] == highpass_hz)]
    f = fr["n_bursts"].sum() / fr["valid_s"].sum()
    feat = pd.read_parquet(out / "features.parquet")
    day = feat[(feat["band"] == "beta") & (feat["trigger"] == "scheduled") & ~feat["night"].astype(bool)]
    d = day["burst_count"].sum() / day["usable_s"].sum()
    s = (d - f) / planted_day_rate
    rr = (s * planted_day_rate * planted_rr + f) / (s * planted_day_rate + f)
    return dict(false_floor=f, day_rate=d, sensitivity=s, rr=rr)


@pytest.mark.slow
def test_e2e_night_ci_contains_predicted_attenuated_ratio(e2e):
    """The planted 1.5 is attenuated toward 1 by the false-burst floor and by sensitivity below A90;
    the headline CI must contain the ratio predicted from the run's own measured floor."""
    rr, lo, hi = _night_rr(e2e)
    pred = predicted_attenuated_rr(e2e["out"])
    print(f"night RR {rr:.3f} ({lo:.3f}-{hi:.3f}); predicted attenuated {pred['rr']:.3f} "
          f"(floor {pred['false_floor']:.4f}/s, day rate {pred['day_rate']:.4f}/s, "
          f"sensitivity {pred['sensitivity']:.3f}); planted {PLANTED_RR}")
    assert 0 < pred["sensitivity"] <= 1
    assert 1.0 < pred["rr"] < PLANTED_RR
    assert lo is not None and hi is not None, f"headline night RR {rr} has no CI"
    assert lo <= pred["rr"] <= hi
