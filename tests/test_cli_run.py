"""`rnsbursts run` behaviour fixed after the final whole-branch review: per-patient seizure source
(I4), naive timestamps (I5), and the exclusion log (m9). Tiny synthetic cohorts (a few seconds per run)."""
from __future__ import annotations

import dataclasses
import json

import pandas as pd
import pytest

from rnsbursts import cli
from rnsbursts.config import load_config
from rnsbursts.io.base import LocalisedSource
from rnsbursts.timeofday import is_night
from test_cli_e2e import _validation, _write_cfg
from test_cli_gate import TINY_SOURCE, FakeRealSource, _run

TZ = "America/New_York"


class NaiveLocalSource(FakeRealSource):
    """Clips (and seizure / event times) as naive local wall-clock times, as many exports store them."""

    def clips(self):
        for c in super().clips():
            yield dataclasses.replace(c, timestamp=c.timestamp.tz_localize(None))

    def seizure_labels(self):
        s = super().seizure_labels()
        return s.assign(time=s["time"].dt.tz_localize(None))

    def events(self):
        e = super().events()
        return e.assign(time=e["time"].dt.tz_localize(None))


class DeclaredNaiveSource(NaiveLocalSource):
    naive_timestamp_tz = TZ


@pytest.fixture
def adapters(monkeypatch):
    monkeypatch.setitem(cli.ADAPTERS, "fake", FakeRealSource)
    monkeypatch.setitem(cli.ADAPTERS, "naive", NaiveLocalSource)
    monkeypatch.setitem(cli.ADAPTERS, "declared", DeclaredNaiveSource)


def _gated(tmp_path, **cfg_kw):
    c = _write_cfg(tmp_path / "c.yaml", stats__dharma_n_sim=20, **cfg_kw)
    out = tmp_path / "o"
    _validation(out, load_config(c))
    return c, out


# ----------------------------------------------------------------------------- I5

def test_run_refuses_naive_timestamps_unless_declared(tmp_path, adapters, capsys):
    c, out = _gated(tmp_path)
    assert _run(c, out, "naive") == cli.EXIT_ERROR
    err = capsys.readouterr().err
    assert "naive" in err and "naive_timestamp_tz" in err
    assert f"{TINY_SOURCE['n_patients'] * TINY_SOURCE['clips_per_patient']} clip timestamp(s)" in err
    assert not (out / "features.parquet").exists()


def test_check_timestamps_counts_side_tables():
    src = DeclaredNaiveSource()
    src.naive_timestamp_tz = None
    clips = cli.clip_table(src)
    with pytest.raises(cli.CLIError, match=r"seizure_labels\.time"):
        cli.check_timestamps(src, clips)


def test_declared_zone_localises_naive_times(tmp_path, adapters):
    """Naive local wall times read in the declared zone give exactly the day/night of the aware
    originals; read as UTC (the old silent default) they would not."""
    c, out = _gated(tmp_path)
    assert _run(c, out, "declared") == 0
    feat = pd.read_parquet(out / "features.parquet")
    truth = {cl.clip_id: cl.timestamp for cl in FakeRealSource().clips()}
    want = is_night(feat["clip_id"].map(truth), TZ).to_numpy()
    assert (feat["night"].to_numpy(bool) == want).all()
    as_utc = is_night(feat["clip_id"].map(lambda i: truth[i].tz_localize(None)), TZ).to_numpy()
    assert (as_utc != want).any()  # the test would catch a UTC reading
    m = json.loads((out / "models.json").read_text())
    assert set(m["seizure_source"].values()) == {"labels"}
    rec = json.loads((out / "run_record_run.json").read_text())
    assert rec["naive_timestamp_tz"] == TZ


def test_localised_source_localises_side_tables():
    src = LocalisedSource(NaiveLocalSource(), TZ)
    assert all(cl.timestamp.tzinfo is not None for cl in src.clips())
    assert str(src.seizure_labels()["time"].dt.tz) == TZ
    assert str(src.events()["time"].dt.tz) == TZ
    orig = FakeRealSource().seizure_labels()["time"]
    assert (src.seizure_labels()["time"] == orig).all()


def test_synthetic_source_keeps_naive_behaviour(tmp_path, monkeypatch):
    monkeypatch.setitem(cli.ADAPTERS, "synthetic", NaiveLocalSource)
    c = _write_cfg(tmp_path / "c.yaml", stats__dharma_n_sim=20)
    assert _run(c, tmp_path / "o", "synthetic") == 0


# ----------------------------------------------------------------------------- I4

class PartialLabelSource(FakeRealSource):
    """Labels for the first patient only, no event log: the others fall back to stored clips."""

    def seizure_labels(self):
        s = super().seizure_labels()
        return s[s["patient"] == "SYN000"].reset_index(drop=True)

    def events(self):
        return None


def test_audit_records_seizure_source_per_patient(tmp_path, monkeypatch):
    monkeypatch.setitem(cli.ADAPTERS, "partial", PartialLabelSource)
    c, out = _gated(tmp_path)
    assert _run(c, out, "partial") == 0
    audit = pd.read_csv(out / "audit.csv", index_col="patient")
    assert audit["seizure_source"].to_dict() == {"SYN000": "labels", "SYN001": "stored_clips",
                                                 "SYN002": "stored_clips"}
    m = json.loads((out / "models.json").read_text())
    assert m["seizure_source"] == audit["seizure_source"].to_dict()


# ----------------------------------------------------------------------------- m9

def test_analysis_exclusions_reasons():
    ts = pd.Timestamp("2026-05-04 12:00", tz=TZ)
    clips = pd.DataFrame(dict(patient=["A"] * 4 + ["B"], clip_id=["a1", "a2", "a3", "a4", "b1"],
                              timestamp=[ts] * 5,
                              trigger=["scheduled", "scheduled", "scheduled", "long_episode", "scheduled"]))
    keep = pd.Series([False, True, True, False, True], index=clips.index)
    epochs = clips.drop(index=[2, 0])  # a3 (and a1) outside the epoch window
    feats = pd.DataFrame(dict(patient=["A", "A", "B", "B"], clip_id=["a2", "a2", "b1", "b1"],
                              channel=["c1", "c1", "c2", "c3"], band=["beta", "low_gamma"] * 2,
                              trigger="scheduled", rolloff_flag=[True, True, False, True]))
    ex = cli.analysis_exclusions(feats, clips, keep, epochs)
    got = sorted(map(tuple, ex[["clip_id", "channel", "reason"]].to_numpy()))
    assert got == [("a1", "all", "outside_epoch_window"), ("a1", "all", "periictal"),
                   ("a2", "c1", "rolloff_flag"), ("a3", "all", "outside_epoch_window"),
                   ("b1", "c3", "rolloff_flag")]  # long-episode a4 is not in the analysis set
    assert list(ex.columns) == ["patient", "clip_id", "channel", "reason"]


def test_run_logs_periictal_drops_in_exclusions(tmp_path, adapters):
    c, out = _gated(tmp_path)
    assert _run(c, out, "fake") == 0
    ex = pd.read_csv(out / "exclusions.csv")
    m = json.loads((out / "models.json").read_text())
    n_pi = m["diagnostics"]["excluded"]["rows"]["periictal"]
    assert n_pi > 0
    assert (ex["reason"] == "periictal").sum() == n_pi  # one channel: one beta row per clip
    assert (out / "exclusions_sensitivity.csv").exists() is False  # --no-sensitivity


# ----------------------------------------------------------------------------- I6 (c)

def test_run_passes_kept_clip_set_to_coupling(tmp_path, adapters, monkeypatch):
    import rnsbursts.coupling as C

    seen = {}
    real = C.coupling_table

    def spy(source, cfg, out_dir, keep_clips=None):
        seen["keep"] = keep_clips
        return real(source, {**cfg, "coupling": {**cfg["coupling"], "n_surrogates": 0,
                                                 "max_clips_per_patient": 1}}, out_dir, keep_clips)

    monkeypatch.setattr(C, "coupling_table", spy)
    c, out = _gated(tmp_path)
    rc = cli.main(["-q", "run", "--config", str(c), "--source", "fake", "--out", str(out),
                   "--no-sensitivity"])
    assert rc == 0
    ex = pd.read_csv(out / "exclusions.csv")
    dropped = set(zip(ex.loc[ex.reason.isin(["periictal", "outside_epoch_window"]), "patient"],
                      ex.loc[ex.reason.isin(["periictal", "outside_epoch_window"]), "clip_id"]))
    sched = {(cl.patient, cl.clip_id) for cl in FakeRealSource().clips() if cl.trigger == "scheduled"}
    assert dropped and seen["keep"] & sched == sched - dropped  # coupling then takes scheduled only
    coup = pd.read_csv(out / "coupling.csv")
    assert set(zip(coup.patient, coup.clip_id)) <= seen["keep"]
    assert {"comodulograms.png", "coupling_mi_distribution.png"} <= {p.name for p in (out / "figures").iterdir()}


# ----------------------------------------------------------------------------- I7

def test_run_writes_daynight_summary(tmp_path, adapters):
    from rnsbursts.descriptive import DAYNIGHT_COLUMNS

    c, out = _gated(tmp_path)
    assert _run(c, out, "fake") == 0
    dn = pd.read_csv(out / "daynight_summary.csv")
    assert list(dn.columns) == DAYNIGHT_COLUMNS
    assert set(dn["period"]) == {"day", "night"} and set(dn["band"]) >= {"beta"}
    assert dn["ap_exponent_median"].notna().all()


# ----------------------------------------------------------------------------- m6, m8, m10

class _FsSource(FakeRealSource):
    def clips(self):
        for c in super().clips():
            yield dataclasses.replace(c, fs=256.0)


def test_run_refuses_clip_fs_mismatch(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(cli.ADAPTERS, "synthetic", _FsSource)
    c = _write_cfg(tmp_path / "c.yaml")
    assert _run(c, tmp_path / "o", "synthetic") == cli.EXIT_ERROR
    err = capsys.readouterr().err
    assert "fs 256 Hz differs from the config fs 250 Hz" in err


class _Stop(Exception):
    pass


@pytest.mark.parametrize("n, floor_cfg, warned", [(5, None, True), (20, None, False),
                                                  (20, 30, True), (30, 30, False)])
def test_calibrate_warns_below_effective_minimum(tmp_path, monkeypatch, caplog, n, floor_cfg, warned):
    def stop(*a, **k):
        raise _Stop

    monkeypatch.setattr(cli, "calibration_table", stop)
    kw = {} if floor_cfg is None else {"validation__min_calibration_clips": floor_cfg}
    c = _write_cfg(tmp_path / "c.yaml", k=None, k_calibration_clips=None, **kw)
    with caplog.at_level("WARNING", logger="rnsbursts"), pytest.raises(_Stop):
        cli.main(["calibrate", "--config", str(c), "--n-clips", str(n)])
    msgs = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert bool(msgs) == warned
    if warned:
        assert f"--n-clips {n} is below" in msgs[0] and "will refuse" in msgs[0]


def test_run_record_says_gamma_not_validated(tmp_path, adapters):
    c, out = _gated(tmp_path)
    assert _run(c, out, "fake") == 0
    rec = json.loads((out / "run_record_run.json").read_text())
    assert rec["gamma_validated"] is False
