"""Config loading, validation and hashing."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml

ALLOWED_LOWPASS = {30, 60, 90, 120}
ALLOWED_HIGHPASS = {4, 8, 12}
APERIODIC_MODES = {"fixed", "knee"}
BAND_NAMES = ("beta", "low_gamma", "low_gamma_narrow")

_REQUIRED = [
    "fs", "timezone", "day_hours", "rns", "bands", "morlet", "welch", "aperiodic",
    "bursts", "qc", "periictal", "audit", "epochs", "stats",
    "bandwidth", "time_design", "coupling", "descriptive",
]


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _check_ranges(cfg: dict) -> None:
    v = _get(cfg, "coupling.min_segment_s")
    if not _is_num(v) or v < 2:
        raise ValueError(f"config: coupling.min_segment_s must be a number >= 2 (s), got {v!r}")
    v = _get(cfg, "coupling.n_surrogates")
    if not _is_int(v) or v < 0:
        raise ValueError(f"config: coupling.n_surrogates must be an integer >= 0, got {v!r}")
    for key in ("min_calibration_clips", "min_recovery_clips"):
        val = (cfg.get("validation") or {}).get(key)
        if val is not None and (not _is_int(val) or val < 1):
            raise ValueError(f"config: validation.{key} must be an integer >= 1, got {val!r}")


def _get(cfg: dict, dotted: str):
    cur = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise ValueError(f"config: missing key '{dotted}'")
        cur = cur[part]
    return cur


def validate_config(cfg: dict) -> dict:
    """Raise ValueError naming the offending key; return cfg."""
    if not isinstance(cfg, dict):
        raise ValueError("config: top level must be a mapping")
    for key in _REQUIRED:
        _get(cfg, key)
    for key in ("rns.lowpass_settings", "rns.highpass_settings"):
        _get(cfg, key)
    bad = set(cfg["rns"]["lowpass_settings"]) - ALLOWED_LOWPASS
    if bad:
        raise ValueError(f"config: rns.lowpass_settings has invalid values {sorted(bad)}; "
                         f"allowed {sorted(ALLOWED_LOWPASS)}")
    bad = set(cfg["rns"]["highpass_settings"]) - ALLOWED_HIGHPASS
    if bad:
        raise ValueError(f"config: rns.highpass_settings has invalid values {sorted(bad)}; "
                         f"allowed {sorted(ALLOWED_HIGHPASS)}")
    if cfg["aperiodic"].get("mode") not in APERIODIC_MODES:
        raise ValueError(f"config: aperiodic.mode must be one of {sorted(APERIODIC_MODES)}")
    k = cfg["bursts"].get("k")
    if k is not None:
        if not isinstance(k, dict) or set(k) != set(BAND_NAMES):
            raise ValueError(f"config: bursts.k must be null or a mapping with exactly the bands "
                             f"{list(BAND_NAMES)} to positive numbers")
        for band, v in k.items():
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not v > 0:
                raise ValueError(f"config: bursts.k.{band} must be a positive number, got {v!r}")
    _check_ranges(cfg)
    if not cfg["fs"] > 0:
        raise ValueError("config: fs must be positive")
    if len(cfg["day_hours"]) != 2:
        raise ValueError("config: day_hours must be [start, end]")
    return cfg


def load_config(path: str | Path) -> dict:
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    return validate_config(cfg)


def config_hash(cfg: dict) -> str:
    canon = json.dumps(cfg, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canon.encode()).hexdigest()[:12]


VALIDATED_METHOD = "aperiodic"


def detector_method(cfg: dict) -> str:
    """The burst detector a config runs (``bursts.method``, default ``aperiodic``)."""
    return str(cfg["bursts"].get("method", VALIDATED_METHOD))


def gate_config_hash(cfg: dict) -> str:
    """``config_hash`` with ``bursts.method`` set to ``aperiodic``: the hash the validation gate
    compares. Validation is defined for the aperiodic detector only, so a sensitivity run with
    another detector is admitted on top of a passing aperiodic validation of an otherwise
    identical config (every other key, including ``bursts.percentile`` / ``envelope_k``, counts)."""
    return config_hash({**cfg, "bursts": {**cfg["bursts"], "method": VALIDATED_METHOD}})
