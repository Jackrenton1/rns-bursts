"""Run record written by every pipeline stage."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path

from ._version import __version__
from .config import config_hash

_PACKAGES = ["numpy", "scipy", "pandas", "matplotlib", "mne", "specparam", "pactools",
             "pyarrow", "pyyaml", "statsmodels"]


def _package_versions() -> dict:
    out = {}
    for name in _PACKAGES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def write_run_record(out_dir: Path, cfg: dict, stage: str, extra: dict | None = None) -> Path:
    """Write ``run_record_<stage>.json``; ``extra`` keys (e.g. the stats engine) are added to it."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "config_hash": config_hash(cfg),
        "code_version": __version__,
        "packages": _package_versions(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "stage": stage,
    }
    clash = set(extra or {}) & set(rec)
    if clash:
        raise ValueError(f"run record: extra keys {sorted(clash)} collide with core keys")
    rec.update(extra or {})
    path = out_dir / f"run_record_{stage}.json"
    path.write_text(json.dumps(rec, indent=2))
    return path
