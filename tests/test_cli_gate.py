"""The validation gate after the final whole-branch review (items I1, I2, I3, I9).

* I1 - validation is defined for the aperiodic detector only; a sensitivity run with another
  ``bursts.method`` is admitted only on top of a passing aperiodic validation of an otherwise
  identical config, and every output says which detector ran.
* I2 - the config can raise but never lower the gate's sample-size minimums (code floors 20 / 40).
* I3 - the validation must have been made by the same code (``code_hash``).
* I9 - a non-synthetic run refuses an ``--out`` inside the package's git work tree.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from rnsbursts import cli
from rnsbursts.config import config_hash, gate_config_hash, load_config
from rnsbursts.io.synthetic import SyntheticSource
from rnsbursts.runrecord import code_hash
from test_cli_e2e import ROOT, StubSource, _validation, _write_cfg

TINY_SOURCE = dict(n_patients=3, clips_per_patient=10, seed=1, dur_s=40, n_channels=1)


class FakeRealSource(SyntheticSource):
    """A synthetic source registered under another name, so the gate treats it as real data."""

    def __init__(self, **options):
        opts = {**TINY_SOURCE, **options}
        super().__init__(opts.pop("n_patients"), opts.pop("clips_per_patient"), opts.pop("seed"), **opts)


@pytest.fixture
def adapters(monkeypatch):
    monkeypatch.setitem(cli.ADAPTERS, "stub", StubSource)
    monkeypatch.setitem(cli.ADAPTERS, "fake", FakeRealSource)


def _run(cfg_path: Path, out: Path, source: str, *extra: str) -> int:
    return cli.main(["-q", "run", "--config", str(cfg_path), "--source", source, "--out", str(out),
                     "--no-coupling", "--no-sensitivity", *extra])


# ----------------------------------------------------------------------------- I1

def test_validate_refuses_non_aperiodic_method(tmp_path, monkeypatch, capsys):
    import rnsbursts.validate as V

    def boom(*a, **k):
        raise AssertionError("the harness must not run for a non-aperiodic detector")

    monkeypatch.setattr(V, "run_acceptance", boom)
    c = _write_cfg(tmp_path / "c.yaml", bursts__method="envelope")
    out = tmp_path / "o"
    rc = cli.main(["validate", "--config", str(c), "--out", str(out)])
    assert rc == cli.EXIT_FAILED
    rec = json.loads((out / "validation.json").read_text())
    assert rec["passed"] is False
    assert rec["reason"] == "validation is defined for method aperiodic only"
    assert rec["detector_method"] == "envelope"
    assert "aperiodic only" in capsys.readouterr().out


def test_gate_hash_normalises_detector_method(tmp_path):
    ap = load_config(_write_cfg(tmp_path / "a.yaml"))
    env = load_config(_write_cfg(tmp_path / "e.yaml", bursts__method="envelope"))
    assert config_hash(ap) != config_hash(env)
    assert gate_config_hash(ap) == gate_config_hash(env) == config_hash(ap)
    _validation(tmp_path, ap)
    assert cli.check_validation(tmp_path, env)["passed"] is True


def test_run_with_envelope_after_aperiodic_validation(tmp_path, adapters):
    ap = load_config(_write_cfg(tmp_path / "a.yaml"))
    c = _write_cfg(tmp_path / "e.yaml", bursts__method="envelope", stats__dharma_n_sim=20)
    ap_same = load_config(_write_cfg(tmp_path / "a2.yaml", stats__dharma_n_sim=20))
    out = tmp_path / "o"
    _validation(out, ap_same)
    assert gate_config_hash(ap_same) != gate_config_hash(ap)  # dharma_n_sim is part of the hash
    assert _run(c, out, "fake", "--fig-format", "svg") == 0
    m = json.loads((out / "models.json").read_text())
    assert m["detector_method"] == "envelope"
    rec = json.loads((out / "run_record_run.json").read_text())
    assert rec["detector_method"] == "envelope"
    assert pd.read_csv(out / "features.csv")["detector_method"].unique().tolist() == ["envelope"]
    assert "detector: envelope" in (out / "figures" / "night_forest.svg").read_text()


def test_run_refused_when_anything_else_differs(tmp_path, adapters, capsys):
    ap = load_config(_write_cfg(tmp_path / "a.yaml"))
    c = _write_cfg(tmp_path / "e.yaml", bursts__method="envelope", qc__min_usable_s=20)
    out = tmp_path / "o"
    _validation(out, ap)
    assert _run(c, out, "stub") == cli.EXIT_ERROR
    assert "config_hash differs" in capsys.readouterr().err


# ----------------------------------------------------------------------------- I2

def test_config_cannot_lower_gate_minimums(tmp_path, adapters):
    c = _write_cfg(tmp_path / "c.yaml", k_calibration_clips=5, validation__min_calibration_clips=5,
                   validation__min_recovery_clips=10)
    cfg = load_config(c)
    assert cli.effective_min_clips(cfg) == (20, 40)
    _validation(tmp_path, cfg, settings={"n_clips_per_condition": 5, "n_recovery_clips": 10})
    with pytest.raises(cli.CLIError) as ei:
        cli.check_validation(tmp_path, cfg)
    msg = str(ei.value)
    assert "n_clips_per_condition=5 < minimum 20" in msg
    assert "n_recovery_clips=10 < minimum 40" in msg
    assert "k_calibration_clips=5 < minimum 20" in msg


def test_config_can_raise_gate_minimums(tmp_path):
    c = _write_cfg(tmp_path / "c.yaml", k_calibration_clips=30, validation__min_calibration_clips=30,
                   validation__min_recovery_clips=60)
    cfg = load_config(c)
    assert cli.effective_min_clips(cfg) == (30, 60)
    _validation(tmp_path, cfg)  # 20 / 40
    with pytest.raises(cli.CLIError, match="n_clips_per_condition=20 < minimum 30"):
        cli.check_validation(tmp_path, cfg)


# ----------------------------------------------------------------------------- I3

def test_code_hash_is_stable_hex():
    h = code_hash()
    assert h == code_hash() and len(h) == 64 and int(h, 16) >= 0


def test_gate_refuses_code_hash_mismatch(tmp_path, adapters, capsys):
    c = _write_cfg(tmp_path / "c.yaml")
    out = tmp_path / "o"
    _validation(out, load_config(c), code_hash="0" * 64)
    assert _run(c, out, "stub") == cli.EXIT_ERROR
    err = capsys.readouterr().err
    assert f"code_hash differs (validated {'0' * 64}, current {code_hash()})" in err


def test_gate_refuses_missing_code_hash(tmp_path, adapters, capsys):
    from test_cli_e2e import _DROP
    c = _write_cfg(tmp_path / "c.yaml")
    out = tmp_path / "o"
    _validation(out, load_config(c), code_hash=_DROP)
    assert _run(c, out, "stub") == cli.EXIT_ERROR
    assert "code_hash differs (validated None" in capsys.readouterr().err


def test_synthetic_run_ignores_code_hash_and_records_it(tmp_path):
    c = _write_cfg(tmp_path / "c.yaml", stats__dharma_n_sim=20)
    out = tmp_path / "o"
    _validation(out, load_config(c), code_hash="0" * 64)
    src = tmp_path / "s.yaml"
    src.write_text(yaml.safe_dump(TINY_SOURCE))
    assert _run(c, out, "synthetic", "--source-config", str(src)) == 0
    for stage in ("features", "exclusion", "stats", "run"):
        assert json.loads((out / f"run_record_{stage}.json").read_text())["code_hash"] == code_hash()


# ----------------------------------------------------------------------------- I9

def test_run_refuses_out_inside_package_git_tree(tmp_path, adapters, capsys):
    c = _write_cfg(tmp_path / "c.yaml")
    out = ROOT / "results_gate_test_never_created"
    assert _run(c, out, "stub") == cli.EXIT_ERROR
    err = capsys.readouterr().err
    assert "inside the git work tree" in err and str(ROOT) in err
    assert not out.exists()


def test_out_check_skipped_outside_a_git_tree(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "package_repo_root", lambda: None)
    cli.check_out_dir(ROOT / "results")  # no git tree known: nothing to check


def test_package_repo_root_found():
    assert cli.package_repo_root() == ROOT


def test_gitignore_covers_outputs():
    lines = {ln.strip() for ln in (ROOT / ".gitignore").read_text().splitlines()
             if ln.strip() and not ln.lstrip().startswith("#")}
    assert {"results*/", "out*/", "dist/", "*.parquet", "features.csv", "validation.json",
            "run_record_*.json", "figures/", "calibration.csv", "coupling*.csv",
            "coupling_comod.npz", "exclusions*.csv"} <= lines
    assert "calibrated.yaml" not in lines
