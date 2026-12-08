import json

import pytest

from conftest import ROOT, K_TEST
from rnsbursts.config import config_hash, load_config
from rnsbursts.runrecord import write_run_record

DEFAULT = ROOT / "config" / "default.yaml"


def test_default_config_values():
    cfg = load_config(DEFAULT)
    assert cfg["fs"] == 250
    assert cfg["bands"]["beta"] == [13, 30]
    assert cfg["bursts"]["min_cycles"] == 3
    assert cfg["bursts"]["max_false_rate_per_s"] == 0.05
    assert cfg["morlet"]["n_cycles"] == 7
    assert cfg["periictal"]["before_h"] == 2 and cfg["periictal"]["after_h"] == 6
    assert cfg["qc"]["min_usable_s"] == 30
    assert cfg["timezone"] == "America/New_York"
    assert cfg["bursts"]["k"] is None
    assert cfg["rns"]["lowpass_settings"] == [30, 60, 90, 120]
    assert cfg["rns"]["highpass_settings"] == [4, 8, 12]


def test_fixture_cfg_and_constant(cfg, rng):
    assert cfg["fs"] == 250
    assert K_TEST == 4.0
    assert 0 <= rng.random() < 1


def test_config_hash_stable_and_sensitive():
    cfg = load_config(DEFAULT)
    assert config_hash(cfg) == config_hash(dict(cfg))
    assert len(config_hash(cfg)) == 12
    changed = {**cfg, "fs": 256}
    assert config_hash(changed) != config_hash(cfg)


def _write_modified(tmp_path, text_from, text_to):
    p = tmp_path / "bad.yaml"
    p.write_text(DEFAULT.read_text().replace(text_from, text_to))
    return p


def test_invalid_lowpass_rejected(tmp_path):
    p = _write_modified(tmp_path, "lowpass_settings: [30, 60, 90, 120]",
                        "lowpass_settings: [30, 60, 75]")
    with pytest.raises(ValueError, match="lowpass_settings"):
        load_config(p)


def test_invalid_highpass_rejected(tmp_path):
    p = _write_modified(tmp_path, "highpass_settings: [4, 8, 12]",
                        "highpass_settings: [4, 8, 10]")
    with pytest.raises(ValueError, match="highpass_settings"):
        load_config(p)


def test_missing_key_rejected(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("fs: 250\n")
    with pytest.raises(ValueError, match="timezone"):
        load_config(p)


def test_invalid_aperiodic_mode_rejected(tmp_path):
    p = _write_modified(tmp_path, "mode: fixed", "mode: bogus")
    with pytest.raises(ValueError, match="aperiodic.mode"):
        load_config(p)


def test_run_record_fields(tmp_path, cfg):
    p = write_run_record(tmp_path, cfg, stage="test")
    rec = json.loads(p.read_text())
    assert set(rec) >= {"config_hash", "code_version", "packages", "timestamp", "stage"}
    assert rec["config_hash"] == config_hash(cfg)
    assert rec["stage"] == "test"
    assert "numpy" in rec["packages"]


def test_bursts_k_null_or_positive_mapping(tmp_path):
    full = "  k: {beta: 5.5, low_gamma: 6, low_gamma_narrow: 5.25} "
    ok = _write_modified(tmp_path, "  k: null ", full)
    assert load_config(ok)["bursts"]["k"] == {"beta": 5.5, "low_gamma": 6, "low_gamma_narrow": 5.25}
    for bad in ("  k: 5.75 ", "  k: {} ",
                "  k: {beta: 5.5, low_gamma: 6} ",                                  # missing band
                "  k: {beta: 5.5, low_gamma: 6, low_gamma_narrow: 5, alpha: 3} ",  # unknown band
                "  k: {beta: -1, low_gamma: 6, low_gamma_narrow: 5} ",
                "  k: {beta: true, low_gamma: 6, low_gamma_narrow: 5} ",
                "  k: {beta: x, low_gamma: 6, low_gamma_narrow: 5} "):
        p = _write_modified(tmp_path, "  k: null ", bad)
        with pytest.raises(ValueError, match="bursts.k"):
            load_config(p)


# ----------------------------------------------------------------- final review m1

@pytest.mark.parametrize("section", ["bandwidth", "time_design", "coupling", "descriptive"])
def test_new_required_sections(tmp_path, section):
    import yaml
    raw = yaml.safe_load(DEFAULT.read_text())
    del raw[section]
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"missing key '{section}'"):
        load_config(p)


@pytest.mark.parametrize("dotted, value, needle", [
    ("coupling.min_segment_s", 1.5, "coupling.min_segment_s"),
    ("coupling.min_segment_s", "x", "coupling.min_segment_s"),
    ("coupling.n_surrogates", -1, "coupling.n_surrogates"),
    ("coupling.n_surrogates", 2.5, "coupling.n_surrogates"),
    ("validation.min_calibration_clips", 0, "validation.min_calibration_clips"),
    ("validation.min_recovery_clips", True, "validation.min_recovery_clips"),
])
def test_range_checks_name_the_key(tmp_path, dotted, value, needle):
    import yaml
    raw = yaml.safe_load(DEFAULT.read_text())
    sec, key = dotted.split(".")
    raw[sec][key] = value
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=needle.replace(".", r"\.")):
        load_config(p)


def test_range_checks_accept_boundaries(tmp_path):
    import yaml
    raw = yaml.safe_load(DEFAULT.read_text())
    raw["coupling"].update(min_segment_s=2, n_surrogates=0)
    raw["validation"].update(min_calibration_clips=1, min_recovery_clips=1)
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(raw))
    load_config(p)
