"""Descriptive (non-inferential) summaries of non-scheduled clips (spec 5.3)."""
from __future__ import annotations

import pandas as pd

from .features import clip_features
from .io.base import ClipSource

METRICS = ["burst_rate_per_s", "dur_mean_s", "amp_rel_mean", "ap_exponent"]
_KEYS = ["patient", "trigger", "band"]


def _columns() -> list[str]:
    return _KEYS + ["n_clips"] + [f"{m}_{s}" for m in METRICS for s in ("median", "q25", "q75")]


def pretrigger_summary(source: ClipSource, cfg: dict, k: float | dict[str, float]) -> pd.DataFrame:
    """Per patient x trigger x band summary of the first ``descriptive.pretrigger_s`` s (30) of every non-scheduled clip.

    Features come from ``clip_features(..., segment=(0, 30))`` with no peri-ictal exclusion. The
    unit of summary is the clip x channel feature row; ``n_clips`` counts distinct clips that
    contributed at least one row. Each metric gets ``_median``, ``_q25`` and ``_q75`` columns
    (NaNs skipped, e.g. duration of a row without bursts). Descriptive only: no p-values.
    """
    segment = (0.0, float(cfg["descriptive"]["pretrigger_s"]))
    frames = []
    for clip in source.clips():
        if clip.trigger == "scheduled":
            continue
        f, _ = clip_features(clip, cfg, k, segment=segment)
        if len(f):
            frames.append(f)
    if not frames:
        return pd.DataFrame(columns=_columns())
    df = pd.concat(frames, ignore_index=True)
    rows = []
    for key, g in df.groupby(_KEYS, sort=True):
        row = dict(zip(_KEYS, key), n_clips=int(g["clip_id"].nunique()))
        for m in METRICS:
            v = g[m].dropna()
            row[f"{m}_median"] = float(v.median()) if len(v) else float("nan")
            row[f"{m}_q25"] = float(v.quantile(0.25)) if len(v) else float("nan")
            row[f"{m}_q75"] = float(v.quantile(0.75)) if len(v) else float("nan")
        rows.append(row)
    return pd.DataFrame(rows, columns=_columns())
