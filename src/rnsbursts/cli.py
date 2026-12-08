"""Command-line entry point: ``rnsbursts calibrate | validate | run``.

* ``calibrate`` - calibrates the per-band burst threshold k on pure 1/f synthetic clips and writes
  a copy of the config with ``bursts.k`` set (``calibrated.yaml``), the per-condition false rates
  at the chosen k (``calibration.csv``) and a run record.
* ``validate`` - runs the acceptance harness (spec 5.9) at the config's frozen k and writes
  ``validation_report.csv``, ``sensitivity_curve.csv``, ``false_rates.csv`` and ``validation.json``.
  Exit code 1 if any row fails. Validation is defined for ``bursts.method: aperiodic`` only; any
  other method is marked not passed without running the harness.
* ``run`` - the analysis. A non-synthetic source is refused unless ``--out`` lies outside the
  package's git work tree (``check_out_dir``) and ``<out>/validation.json`` shows a passed
  validation with the same gate config hash (``bursts.method`` normalised to aperiodic), k and
  code hash (``check_validation``).

Sources come from ``ADAPTERS`` (name -> factory taking the ``--source-config`` options as keyword
arguments). Only ``synthetic`` is registered; the RNI adapter is added once an export is seen.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from ._version import __version__
from .bursts import calibration_table, channel_bursts, k_from_table, prepare_channel
from .config import VALIDATED_METHOD, config_hash, detector_method, gate_config_hash, load_config
from .io.base import SIDE_TIME_COLUMNS, ClipSource, LocalisedSource, is_naive, localise
from .io.synthetic import SyntheticSource
from .runrecord import code_hash, write_run_record

log = logging.getLogger("rnsbursts")

EXIT_OK, EXIT_FAILED, EXIT_ERROR = 0, 1, 2


class CLIError(Exception):
    """A user-facing error: printed as ``rnsbursts: error: <message>``, exit code 2."""


# ------------------------------------------------------------------------------ sources

def _synthetic(n_patients: int = 8, clips_per_patient: int = 60, seed: int = 0,
               **options) -> SyntheticSource:
    """Synthetic source; ``options`` go to ``SyntheticSource`` (night_rate_ratio, beta_rate_per_s,
    lowpass_hz, highpass_hz, frac_long_episode, n_seizures, n_days, dur_s, n_channels, ...)."""
    return SyntheticSource(n_patients, clips_per_patient, seed, **options)


ADAPTERS: dict[str, Callable[..., ClipSource]] = {"synthetic": _synthetic}
SYNTHETIC = "synthetic"


def make_source(name: str, options: dict) -> ClipSource:
    if name not in ADAPTERS:
        raise CLIError(f"unknown source '{name}'; known sources: {', '.join(sorted(ADAPTERS))}")
    try:
        return ADAPTERS[name](**options)
    except TypeError as e:
        raise CLIError(f"source '{name}': bad option in --source-config: {e}") from e


def _source_options(path: str | None) -> dict:
    if path is None:
        return {}
    opts = yaml.safe_load(Path(path).read_text()) or {}
    if not isinstance(opts, dict):
        raise CLIError(f"--source-config {path}: top level must be a mapping of options")
    return opts


# ------------------------------------------------------------------------------ helpers

def _clean(o):
    """JSON-safe copy: DataFrames dropped by the caller; numpy scalars unwrapped; NaN/inf -> None."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, pd.DataFrame):
        return _clean(o.to_dict(orient="records"))
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(float(o)) else None
    if o is None or isinstance(o, (int, str)):
        return o
    if o is pd.NA or o is pd.NaT:
        return None
    return str(o)


def _dump_json(path: Path, obj) -> Path:
    path.write_text(json.dumps(_clean(obj), indent=2))
    return path


def _load(path: str) -> dict:
    try:
        return load_config(path)
    except (OSError, ValueError, yaml.YAMLError) as e:
        raise CLIError(f"config {path}: {e}") from e


def _need_k(cfg: dict, path: str) -> dict:
    k = cfg["bursts"].get("k")
    if k is None:
        raise CLIError(f"bursts.k is null in {path}: run `rnsbursts calibrate --config {path}` and use "
                       f"the calibrated.yaml it writes")
    return dict(k)


# ------------------------------------------------------------------------------ calibrate

def cmd_calibrate(args) -> int:
    cfg = _load(args.config)
    out = Path(args.out) if args.out else Path(args.config).resolve().parent
    out.mkdir(parents=True, exist_ok=True)
    min_cal = effective_min_clips(cfg)[0]
    if args.n_clips < min_cal:
        log.warning("calibrate --n-clips %d is below the gate minimum %d clips per condition "
                    "(validation.min_calibration_clips, never below the code floor %d): fine for "
                    "synthetic tests, but `rnsbursts run` will refuse a non-synthetic source with "
                    "this k", args.n_clips, min_cal, FLOOR_MIN_CALIBRATION_CLIPS)
    log.info("calibrating k: %d clips per condition, seed %d", args.n_clips, args.seed)
    table = calibration_table(cfg, seed=args.seed, n_clips_per_condition=args.n_clips)
    k = k_from_table(table, cfg)  # == calibrate_k(cfg, seed, n_clips), keeping the table
    at_k = table[table["k"] == table["band"].map(k)].reset_index(drop=True)
    at_k.to_csv(out / "calibration.csv", index=False)

    raw = yaml.safe_load(Path(args.config).read_text())
    raw["bursts"]["k"] = {b: float(v) for b, v in k.items()}
    raw["bursts"]["k_calibration_clips"] = int(args.n_clips)
    header = (f"# Written by `rnsbursts calibrate` {__version__} from {Path(args.config).name} "
              f"(n_clips={args.n_clips}, seed={args.seed}). bursts.k is frozen: do not edit.\n")
    cal_path = out / "calibrated.yaml"
    cal_path.write_text(header + yaml.safe_dump(raw, sort_keys=False))
    cal_cfg = load_config(cal_path)
    write_run_record(out, cal_cfg, "calibration", extra={
        "k": k, "n_clips_per_condition": args.n_clips, "seed": args.seed,
        "input_config_hash": config_hash(cfg), "worst_rate_per_s": {
            b: float(g["rate_per_s"].max()) for b, g in at_k.groupby("band")}})
    print(f"k = {k}\nwrote {cal_path} (config_hash {config_hash(cal_cfg)}) and {out / 'calibration.csv'}")
    return EXIT_OK


# ------------------------------------------------------------------------------ validate

def cmd_validate(args) -> int:
    from .validate import run_acceptance

    cfg = _load(args.config)
    k = _need_k(cfg, args.config)
    out = Path(args.out) if args.out else Path(args.config).resolve().parent
    out.mkdir(parents=True, exist_ok=True)
    settings = {"seed": args.seed, "n_clips_per_condition": args.n_clips,
                "n_recovery_clips": args.n_recovery_clips}
    method = detector_method(cfg)
    if method != VALIDATED_METHOD:
        reason = "validation is defined for method aperiodic only"
        _dump_json(out / "validation.json", {
            "config_hash": config_hash(cfg), "k": k, "passed": False, "reason": reason, "rows": [],
            "A90": None, "detector_method": method, "code_version": __version__,
            "code_hash": code_hash(), "timestamp": datetime.now(timezone.utc).isoformat(),
            "settings": settings})
        write_run_record(out, cfg, "validation", extra={"passed": False, "reason": reason,
                                                        "detector_method": method})
        print(f"NOT PASSED: {reason} (bursts.method is {method!r}); validate the same config with "
              f"bursts.method: aperiodic, then run the {method} sensitivity analysis on top of it; "
              f"wrote {out / 'validation.json'}")
        return EXIT_FAILED
    log.info("acceptance at k=%s: %d clips per condition, %d recovery clips, seed %d",
             k, args.n_clips, args.n_recovery_clips, args.seed)
    rep = run_acceptance(cfg, k, seed=args.seed, n_clips_per_condition=args.n_clips,
                         n_recovery_clips=args.n_recovery_clips)
    rep.to_csv(out / "validation_report.csv", index=False)
    rep.attrs["sensitivity_curve"].to_csv(out / "sensitivity_curve.csv", index=False)
    rep.attrs["false_rates"].to_csv(out / "false_rates.csv", index=False)
    passed = bool(rep["passed"].all())
    a90 = rep.attrs["a90"]
    _dump_json(out / "validation.json", {
        "config_hash": gate_config_hash(cfg), "k": k, "passed": passed,
        "rows": rep.to_dict(orient="records"), "A90": a90, "detector_method": method,
        "code_version": __version__, "code_hash": code_hash(),
        "timestamp": datetime.now(timezone.utc).isoformat(), "settings": settings})
    write_run_record(out, cfg, "validation", extra={
        "passed": passed, "A90": a90 if math.isfinite(a90) else None, "seed": args.seed,
        "n_clips_per_condition": args.n_clips, "n_recovery_clips": args.n_recovery_clips})
    with pd.option_context("display.width", 200, "display.max_colwidth", 60):
        print(rep[["test", "value", "threshold", "comparison", "passed"]].to_string(index=False))
    print(f"A90 (sensitivity floor) = {a90} x k_beta; {'PASSED' if passed else 'FAILED'}; "
          f"wrote {out / 'validation.json'}")
    return EXIT_OK if passed else EXIT_FAILED


# ------------------------------------------------------------------------------ run

FLOOR_MIN_CALIBRATION_CLIPS = 20  # code floors: the config can raise the minimums, never lower them
FLOOR_MIN_RECOVERY_CLIPS = 40


def effective_min_clips(cfg: dict) -> tuple[int, int]:
    """``(min_calibration_clips, min_recovery_clips)`` the gate enforces: the larger of the
    config's ``validation.*`` value and the code floor (20 / 40)."""
    v = cfg.get("validation") or {}
    return (max(int(v.get("min_calibration_clips", 0) or 0), FLOOR_MIN_CALIBRATION_CLIPS),
            max(int(v.get("min_recovery_clips", 0) or 0), FLOOR_MIN_RECOVERY_CLIPS))


def package_repo_root() -> Path | None:
    """The git work tree that contains this package (the nearest parent holding ``.git``, a
    directory or a worktree's file), or None when the package is not inside one (an installed
    wheel). Pure filesystem walk: git need not be installed."""
    here = Path(__file__).resolve().parent
    for d in (here, *here.parents):
        if (d / ".git").exists():
            return d
    return None


def check_out_dir(out: Path) -> None:
    """Refuse a non-synthetic ``--out`` inside the package's git work tree, where patient outputs
    could be committed. Skipped when the package is not in a git tree."""
    root = package_repo_root()
    if root is None:
        return
    target = Path(out).expanduser().resolve()
    if target == root or root in target.parents:
        raise CLIError(f"refusing to write patient outputs to {target}: it is inside the git work "
                       f"tree of the rnsbursts code ({root}); choose an --out outside the clone "
                       f"(validate into that directory too)")


def check_validation(out: Path, cfg: dict) -> dict:
    """The validation gate for non-synthetic sources. ``<out>/validation.json`` must be a JSON object
    with ``passed: true``, a non-empty ``rows`` list whose every row passed, ``A90`` and
    ``timestamp``, this config's gate hash (``gate_config_hash``: ``bursts.method`` normalised to
    aperiodic) and k, this code's ``code_hash``, and sample sizes at least the effective minimums
    (``effective_min_clips``: the config's ``validation.min_calibration_clips`` /
    ``min_recovery_clips`` raised to the code floors 20 / 40); the config's
    ``bursts.k_calibration_clips`` must be at least the calibration minimum. There is no override.
    Returns the record; raises CLIError naming every problem found."""
    path = Path(out) / "validation.json"
    fix = (f"run `rnsbursts validate --config <this config> --out {out}` at the required sample "
           f"sizes and get every row to pass before analysing patient data")
    if not path.exists():
        raise CLIError(f"refusing to run on a non-synthetic source: {path} not found; {fix}")
    try:
        rec = json.loads(path.read_text())
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise CLIError(f"refusing to run: cannot read {path} ({e}); {fix}") from e
    if not isinstance(rec, dict):
        raise CLIError(f"refusing to run: {path} is not a JSON object (got {type(rec).__name__}); {fix}")
    problems = []
    if rec.get("passed") is not True:
        problems.append("the recorded validation did not pass")
    rows = rec.get("rows")
    if not isinstance(rows, list) or not rows:
        problems.append("it records no acceptance rows")
    else:
        failed = [str(r.get("test", "?")) if isinstance(r, dict) else "?" for r in rows
                  if not (isinstance(r, dict) and r.get("passed") is True)]
        if failed:
            problems.append(f"acceptance rows not passed: {', '.join(failed)}")
    for key in ("A90", "timestamp"):
        if rec.get(key) is None:
            problems.append(f"it has no {key}")
    want_hash = gate_config_hash(cfg)
    if rec.get("config_hash") != want_hash:
        problems.append(f"config_hash differs (validated {rec.get('config_hash')}, current {want_hash})")
    k_now, k_val = cfg["bursts"].get("k") or {}, rec.get("k") or {}
    if not isinstance(k_val, dict):
        k_val = {}
    if k_now != k_val:
        bands = sorted(b for b in set(k_now) | set(k_val) if k_now.get(b) != k_val.get(b))
        problems.append("k differs for " + ", ".join(
            f"{b} (validated {k_val.get(b)}, current {k_now.get(b)})" for b in bands))
    want_code = code_hash()
    if rec.get("code_hash") != want_code:
        problems.append(f"code_hash differs (validated {rec.get('code_hash')}, current {want_code}): "
                        f"the code changed since validation")
    min_cal, min_rec = effective_min_clips(cfg)
    settings = rec.get("settings") if isinstance(rec.get("settings"), dict) else {}
    for key, minimum, cfg_key in (("n_clips_per_condition", min_cal, "min_calibration_clips"),
                                  ("n_recovery_clips", min_rec, "min_recovery_clips")):
        n = settings.get(key)
        if not isinstance(n, int) or isinstance(n, bool):
            problems.append(f"validation {key} not recorded")
        elif n < minimum:
            problems.append(f"validation used {key}={n} < minimum {minimum} (validation.{cfg_key}, "
                            f"never below the code floor)")
    kc = cfg["bursts"].get("k_calibration_clips")
    if not isinstance(kc, int) or isinstance(kc, bool):
        problems.append("the config's bursts.k_calibration_clips is missing: k must come from "
                        "`rnsbursts calibrate` (which records it)")
    elif kc < min_cal:
        problems.append(f"k was calibrated with bursts.k_calibration_clips={kc} < minimum {min_cal} "
                        f"(validation.min_calibration_clips, never below the code floor); recalibrate")
    if problems:
        raise CLIError(f"refusing to run on a non-synthetic source: {path}: " + "; ".join(problems)
                       + f"; {fix}")
    if rec.get("code_version") != __version__:
        log.warning("validation.json was written by code version %s; this is %s",
                    rec.get("code_version"), __version__)
    return rec


def check_clip_ids(clips: pd.DataFrame, n_examples: int = 5) -> None:
    """Refuse a clip table whose clip ids are not unique: ids shared by several patients (the
    analysis joins on clip id) or repeated within a patient."""
    per = clips.groupby("clip_id")["patient"].agg(["nunique", "size"])
    cross = per[per["nunique"] > 1]
    if len(cross):
        ex = ", ".join(f"{cid} ({n} patients)" for cid, n in cross["nunique"].head(n_examples).items())
        raise CLIError(f"clip ids must be unique across patients: {len(cross)} clip id(s) appear "
                       f"under more than one patient, e.g. {ex}; make the adapter prefix ids with "
                       f"the patient key")
    dup = per[per["size"] > 1]
    if len(dup):
        ex = ", ".join(f"{cid} (x{n})" for cid, n in dup["size"].head(n_examples).items())
        raise CLIError(f"clip ids must be unique: {len(dup)} clip id(s) repeat within a patient, "
                       f"e.g. {ex}")


def check_timestamps(source: ClipSource, clips: pd.DataFrame
                     ) -> tuple[ClipSource, pd.DataFrame, str | None]:
    """Naive timestamps from a non-synthetic source (I5). Clip times and side-table times
    (``events.time``, ``seizure_labels.time``, ``programming.start/end``) must be timezone-aware
    unless the source declares ``naive_timestamp_tz``; then the source is wrapped so every naive
    value is localised to that zone (not UTC). Returns ``(source, clips, declared zone)``; raises
    CLIError naming the naive counts when the zone is not declared."""
    tz = getattr(source, "naive_timestamp_tz", None)
    counts = {"clip timestamp(s)": int(sum(is_naive(t) for t in clips["timestamp"]))}
    for name, cols in SIDE_TIME_COLUMNS.items():
        df = getattr(source, name)()
        if df is None:
            continue
        for col in cols:
            if col in df:
                counts[f"{name}.{col} value(s)"] = int(sum(is_naive(v) for v in df[col]))
    naive = {k: v for k, v in counts.items() if v}
    if not naive:
        return source, clips, tz
    if tz is None:
        raise CLIError("refusing to run: the source gives naive (zone-less) times ("
                       + ", ".join(f"{v} {k}" for k, v in naive.items())
                       + "); they are never assumed to be UTC. Declare the zone the export uses "
                         "as the adapter's naive_timestamp_tz (e.g. 'America/New_York' for local "
                         "wall-clock times, 'UTC'), or make its times timezone-aware")
    try:
        localised = clips.assign(timestamp=[localise(t, tz) for t in clips["timestamp"]])
    except Exception as e:  # unknown zone name
        raise CLIError(f"source naive_timestamp_tz {tz!r} is not a usable timezone: {e}") from e
    log.info("localising naive source times to the declared zone %s", tz)
    return LocalisedSource(source, tz), localised, tz


def clip_table(source: ClipSource) -> pd.DataFrame:
    rows = [dict(patient=c.patient, clip_id=c.clip_id, timestamp=c.timestamp, trigger=c.trigger)
            for c in source.clips()]
    return pd.DataFrame(rows, columns=["patient", "clip_id", "timestamp", "trigger"])


def forest_estimates(result: dict) -> pd.DataFrame:
    """Headline estimates plus the night rows of the secondary models (duration, aperiodic) taken
    from ``all_estimates``, with an ``engine`` column, for ``fig_night_forest``."""
    est = result["estimates"]
    ne, alle = result.get("night_effects"), result.get("all_estimates")
    parts = [est]
    if ne is not None and len(ne) and alle is not None and len(alle) and "fitted_model" in ne:
        sec = set(ne.loc[ne["model"] != "primary", "fitted_model"]) - set(est.get("model", []))
        t = alle["term"].astype(str)
        parts.append(alle[alle["model"].isin(sec) & ((t == "night") | t.str.startswith("night@"))])
    parts = [p for p in parts if len(p)]
    out = pd.concat(parts, ignore_index=True) if parts else est.copy()
    return out.assign(engine=result.get("engine", "unknown"))


def _exclusion(source, clips, cfg, before_h, after_h):
    from .qc.periictal import (exclusion_audit, no_seizure_patients, periictal_keep, seizure_times,
                               tag_epochs)
    from .timeofday import time_design

    tz, dh = cfg["timezone"], tuple(cfg["day_hours"])
    seizures, sz_source = seizure_times(source, clips)
    keep = periictal_keep(clips, seizures, before_h, after_h)
    epochs = tag_epochs(clips, source.programming(), window_months=cfg["epochs"]["window_months"], tz=tz)
    audit = exclusion_audit(clips, keep, min_kept=cfg["audit"]["min_kept_scheduled"],
                            max_fold=cfg["audit"]["max_ratio_fold"], tz=tz, day_hours=dh)
    audit["seizure_source"] = audit.index.map(sz_source)
    audit["flag_no_seizures"] = audit.index.isin(list(no_seizure_patients(clips, seizures)))
    kept = epochs[keep.reindex(epochs.index).to_numpy()]
    td = cfg["time_design"]
    design = time_design(kept, tz=tz, day_hours=dh, min_distinct_hours=td["min_distinct_hours"],
                         min_clips_per_period=td["min_clips_per_period"])
    return dict(seizures=seizures, seizure_source=sz_source, keep=keep, epochs=epochs, audit=audit,
                design=design, kept_ids=set(zip(kept["patient"], kept["clip_id"])))


EXCLUSION_COLUMNS = ["patient", "clip_id", "channel", "reason"]


def analysis_exclusions(features: pd.DataFrame, clips: pd.DataFrame, keep: pd.Series,
                        epochs: pd.DataFrame) -> pd.DataFrame:
    """Per-clip drops from the analysis set (scheduled clips) beyond channel QC, for
    ``exclusions.csv`` (spec 5.3): ``periictal`` (inside the peri-ictal window) and
    ``outside_epoch_window`` (outside the programming-epoch / 6-month window), both with channel
    ``all``; ``rolloff_flag`` per clip x channel whose roll-off flag removes it from the models.
    A clip can carry several reasons. Reason names match the model diagnostics' ``excluded``."""
    sched = clips[clips["trigger"] == "scheduled"]
    k = keep.reindex(sched.index).fillna(False).astype(bool)
    rows = [sched.loc[~k, ["patient", "clip_id"]].assign(channel="all", reason="periictal"),
            sched.loc[~sched.index.isin(epochs.index), ["patient", "clip_id"]]
            .assign(channel="all", reason="outside_epoch_window")]
    if len(features) and "rolloff_flag" in features:
        f = features[(features["trigger"] == "scheduled")
                     & features["rolloff_flag"].astype("boolean").fillna(False).astype(bool)]
        rows.append(f[["patient", "clip_id", "channel"]].drop_duplicates().assign(reason="rolloff_flag"))
    rows = [r for r in rows if len(r)]
    if not rows:
        return pd.DataFrame(columns=EXCLUSION_COLUMNS)
    return pd.concat(rows, ignore_index=True)[EXCLUSION_COLUMNS]


def _write_exclusions(path: Path, qc_drops: pd.DataFrame, analysis: pd.DataFrame) -> None:
    parts = [d for d in (qc_drops, analysis) if len(d)]
    (pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=EXCLUSION_COLUMNS)
     ).to_csv(path, index=False)


def _models(features, clips, ex, cfg, out_dir: Path, before_h, after_h) -> dict:
    from .stats.run_models import prepare_model_data, run_models

    md = prepare_model_data(features, clips, ex["keep"], ex["epochs"], ex["design"], tz=cfg["timezone"])
    res = run_models(md, out_dir, cfg)
    ne = res["night_effects"]
    summary = {k: v for k, v in res.items() if not isinstance(v, pd.DataFrame)}
    if isinstance(summary.get("slot"), dict):
        summary["slot"] = {k: v for k, v in summary["slot"].items() if not isinstance(v, pd.DataFrame)}
    summary.update({
        "detector_method": detector_method(cfg),
        "periictal": {"before_h": before_h, "after_h": after_h},
        "seizure_source": ex["seizure_source"],
        "time_design": ex["design"],
        "n_model_rows": len(md),
        "night_primary": ne[ne["model"] == "primary"].to_dict(orient="records") if len(ne) else [],
        "paths": {"estimates": str(out_dir / "stats_estimates.csv"),
                  "night_effects": str(out_dir / "stats_night_effects.csv"),
                  "diagnostics": str(out_dir / "stats_diagnostics.json"),
                  "run_record": str(out_dir / "run_record_stats.json")},
    })
    return {"result": res, "summary": summary}


def _example_clip(source, features, cfg, k, fig_dir, fmt, patients):
    from .figures import fig_example_clip

    b = features[(features["band"] == "beta") & (features["trigger"] == "scheduled")]
    if not len(b):
        return None
    top = b.sort_values(["burst_count", "patient", "clip_id", "channel"],
                        ascending=[False, True, True, True]).iloc[0]
    for clip in source.clips():
        if clip.patient == top["patient"] and clip.clip_id == top["clip_id"]:
            i = [ch.label for ch in clip.channels].index(top["channel"])
            ch = clip.channels[i]
            prep = prepare_channel(clip.data[i], clip.fs, ch.filters, cfg)
            bursts = [x for band, (bb, _) in channel_bursts(prep, cfg, k, ch.label).items() for x in bb] \
                if prep.reason is None else []
            return fig_example_clip(clip, bursts, fig_dir, fmt, channel=i, patients=patients,
                                    name="most_beta_bursts")
    return None


def cmd_run(args) -> int:
    from .coupling import coupling_table
    from .descriptive import daynight_summary, pretrigger_summary
    from .features import SamplingRateError, build_feature_table
    from . import figures as F

    cfg = _load(args.config)
    k = _need_k(cfg, args.config)
    out = Path(args.out)
    options = _source_options(args.source_config)
    if args.source not in ADAPTERS:
        raise CLIError(f"unknown source '{args.source}'; known sources: {', '.join(sorted(ADAPTERS))}")
    validation = None
    if args.source != SYNTHETIC:
        check_out_dir(out)
        validation = check_validation(out, cfg)
    source = make_source(args.source, options)
    out.mkdir(parents=True, exist_ok=True)
    tz, dh, fmt = cfg["timezone"], tuple(cfg["day_hours"]), args.fig_format
    pi = cfg["periictal"]

    clips = clip_table(source)
    check_clip_ids(clips)
    naive_tz = None
    if args.source != SYNTHETIC:
        source, clips, naive_tz = check_timestamps(source, clips)

    log.info("features")
    try:
        features = build_feature_table(source, cfg, k, out)
    except SamplingRateError as e:
        raise CLIError(f"refusing to analyse: {e}") from e

    log.info("seizures, peri-ictal exclusion, epochs, audit")
    ex = _exclusion(source, clips, cfg, pi["before_h"], pi["after_h"])
    ex["audit"].to_csv(out / "audit.csv")
    qc_drops = pd.read_csv(out / "exclusions.csv", dtype=str, keep_default_na=False)
    _write_exclusions(out / "exclusions.csv", qc_drops,
                      analysis_exclusions(features, clips, ex["keep"], ex["epochs"]))
    write_run_record(out, cfg, "exclusion", extra={
        "seizure_source": ex["seizure_source"], "n_seizures": len(ex["seizures"]),
        "periictal": {"before_h": pi["before_h"], "after_h": pi["after_h"]},
        "n_clips": len(clips), "n_kept": int(ex["keep"].sum()), "n_in_epoch_window": len(ex["epochs"]),
        "time_design": ex["design"]})

    log.info("models")
    main = _models(features, clips, ex, cfg, out, pi["before_h"], pi["after_h"])
    _dump_json(out / "models.json", main["summary"])

    outputs = ["features.parquet", "features.csv", "exclusions.csv", "audit.csv", "models.json"]
    if args.sensitivity:
        log.info("sensitivity rerun: peri-ictal %s h before / %s h after",
                 pi["sensitivity_before_h"], pi["sensitivity_after_h"])
        ex_s = _exclusion(source, clips, cfg, pi["sensitivity_before_h"], pi["sensitivity_after_h"])
        ex_s["audit"].to_csv(out / "audit_sensitivity.csv")
        _write_exclusions(out / "exclusions_sensitivity.csv", qc_drops,
                          analysis_exclusions(features, clips, ex_s["keep"], ex_s["epochs"]))
        sens = _models(features, clips, ex_s, cfg, out / "sensitivity",
                       pi["sensitivity_before_h"], pi["sensitivity_after_h"])
        _dump_json(out / "models_sensitivity.json", sens["summary"])
        outputs += ["audit_sensitivity.csv", "exclusions_sensitivity.csv", "models_sensitivity.json"]

    coupling = None
    if args.no_coupling:
        log.info("coupling skipped (--no-coupling)")
    else:
        log.info("coupling")
        coupling = coupling_table(source, cfg, out, keep_clips=ex["kept_ids"])
        outputs += ["coupling.csv", "coupling_comod.npz"]

    log.info("day/night descriptive summary (amp_rel_mean, aperiodic exponent)")
    daynight_summary(features, ex["kept_ids"]).to_csv(out / "daynight_summary.csv", index=False)
    outputs.append("daynight_summary.csv")

    log.info("pre-trigger summary")
    pre = pretrigger_summary(source, cfg, k)
    pre.to_csv(out / "pretrigger.csv", index=False)
    write_run_record(out, cfg, "pretrigger", extra={"pretrigger_s": cfg["descriptive"]["pretrigger_s"],
                                                    "n_rows": len(pre)})
    outputs.append("pretrigger.csv")

    log.info("figures")
    fig_dir = out / "figures"
    patients = sorted(clips["patient"].unique())
    figs = [F.fig_rate_by_hour(features, tz, fig_dir, fmt, day_hours=dh),
            F.fig_night_forest(forest_estimates(main["result"]),
                               main["result"]["diagnostics"].get("headline") or {}, fig_dir, fmt,
                               detector_method=detector_method(cfg)),
            F.fig_ap_exponent(features, fig_dir, fmt, patients=patients)]
    ex_fig = _example_clip(source, features, cfg, k, fig_dir, fmt, patients)
    if ex_fig is not None:
        figs.append(ex_fig)
    if coupling is not None:
        from .coupling import load_comod

        figs.append(F.fig_coupling_mi(coupling, fig_dir, fmt, alpha=cfg["coupling"]["alpha"],
                                      patients=patients))
        figs.append(F.fig_comodulograms(load_comod(out / "coupling_comod.npz"), fig_dir, fmt))
    write_run_record(out, cfg, "figures", extra={"files": [str(p.relative_to(out)) for p in figs]})

    write_run_record(out, cfg, "run", extra={
        "source": args.source, "source_options": options, "naive_timestamp_tz": naive_tz,
        "detector_method": detector_method(cfg),
        "gamma_validated": False,  # acceptance covers beta recovery only (low-gamma never planted)
        "sensitivity": bool(args.sensitivity),
        "coupling": not args.no_coupling, "validation": validation, "outputs": outputs,
        "figures": [str(p.relative_to(out)) for p in figs]})
    m = main["summary"]
    for r in m["night_primary"]:
        log.info("night %s: ratio %s (95%% CI %s-%s), engine %s", r.get("term"), r.get("ratio"),
                 r.get("ratio_ci_low"), r.get("ratio_ci_high"), m["engine"])
    print(f"done: outputs in {out}")
    return EXIT_OK


# ------------------------------------------------------------------------------ argparse

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rnsbursts", description=(
        "Beta-burst pipeline for NeuroPace RNS recordings: calibrate k, validate the detector, run "
        "the analysis. Patient data must stay on RNI systems."))
    p.add_argument("--version", action="version", version=f"rnsbursts {__version__}")
    p.add_argument("-q", "--quiet", action="store_true", help="warnings and errors only")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("calibrate", help="calibrate the per-band burst threshold k on pure 1/f clips")
    c.add_argument("--config", required=True, help="config YAML (bursts.k may be null)")
    c.add_argument("--out", help="output directory (default: the config's directory)")
    c.add_argument("--n-clips", type=int, default=20, help="clips per condition (default 20)")
    c.add_argument("--seed", type=int, default=0, help="calibration seed (default 0)")
    c.set_defaults(func=cmd_calibrate)

    v = sub.add_parser("validate", help="acceptance harness at the config's frozen k (exit 1 on failure)")
    v.add_argument("--config", required=True, help="calibrated config YAML (bursts.k set)")
    v.add_argument("--out", help="output directory; use the same one as `run` "
                                 "(default: the config's directory)")
    v.add_argument("--n-clips", type=int, default=20, help="false-rate clips per condition (default 20)")
    v.add_argument("--seed", type=int, default=1, help="acceptance seed (default 1)")
    v.add_argument("--n-recovery-clips", type=int, default=40,
                   help="recovery clips per exponent and amplitude (default 40)")
    v.set_defaults(func=cmd_validate)

    r = sub.add_parser("run", help="features, exclusion, models, coupling, summaries and figures")
    r.add_argument("--config", required=True, help="calibrated config YAML (bursts.k set)")
    r.add_argument("--source", required=True, help=f"clip source: one of {sorted(ADAPTERS)}")
    r.add_argument("--source-config", help="YAML mapping of source options (synthetic: n_patients, "
                                           "clips_per_patient, seed, night_rate_ratio, ...)")
    r.add_argument("--out", required=True, help="output directory (holds validation.json for "
                                                "non-synthetic sources)")
    r.add_argument("--sensitivity", action=argparse.BooleanOptionalAction, default=True,
                   help="rerun the models with the periictal.sensitivity_* window (1 h / 1 h); on by "
                        "default (spec 5.3: both results are reported), --no-sensitivity skips it")
    r.add_argument("--no-coupling", action="store_true", help="skip the coupling module")
    r.add_argument("--fig-format", default="png", choices=["png", "svg", "pdf"],
                   help="figure format (default png)")
    r.set_defaults(func=cmd_run)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        return args.func(args)
    except CLIError as e:
        print(f"rnsbursts: error: {e}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
