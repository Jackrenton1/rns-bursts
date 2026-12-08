"""Figures for the clinical reader (spec 5.11).

Every figure shows patients only as pseudonyms ``P01, P02, ...`` (``patient_labels``: sorted
original keys). No original key, clip id or timestamp is drawn. Pass ``patients`` (the full list
of patient keys of the run) to keep the same pseudonyms across figures whose input frames cover
different patient subsets (e.g. the coupling table holds only scheduled clips).
"""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .timeofday import DAY_HOURS, to_local  # noqa: E402
from .types import Burst, Clip  # noqa: E402

# Defaults equal config/default.yaml (guarded by a test); callers should pass the config values.
ALPHA = 0.05

# Okabe-Ito
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
      "yellow": "#F0E442", "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7"}
_CYCLE = [OI[k] for k in ("blue", "orange", "green", "vermillion", "sky", "purple", "yellow", "black")]
STYLE = {
    "font.family": ["sans-serif"], "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 10, "axes.labelsize": 10, "axes.titlesize": 11, "xtick.labelsize": 9,
    "ytick.labelsize": 9, "legend.fontsize": 9, "figure.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "svg.fonttype": "none", "figure.dpi": 100, "savefig.dpi": 200,
    "axes.prop_cycle": matplotlib.cycler(color=_CYCLE),
}


def patient_labels(patients: Iterable[str]) -> dict[str, str]:
    """Sorted unique original keys -> ``P01, P02, ...`` (width grows past 99 patients)."""
    keys = sorted({str(p) for p in patients})
    w = max(2, len(str(len(keys))))
    return {k: f"P{i + 1:0{w}d}" for i, k in enumerate(keys)}


def _labels(frame_patients, patients) -> dict[str, str]:
    return patient_labels(patients if patients is not None else frame_patients)


def _save(fig, out_dir: Path, name: str, fmt: str) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.{fmt}"
    meta = {"Date": None} if fmt == "svg" else None
    fig.savefig(path, format=fmt, bbox_inches="tight", metadata=meta)
    plt.close(fig)
    return path


def _note(ax, text):
    ax.text(0.5, 0.5, text, ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


def _jitter(n, width, seed=0):
    return np.random.default_rng(seed).uniform(-width, width, n)


# ------------------------------------------------------------------------------- figures

def fig_rate_by_hour(features: pd.DataFrame, tz: str, out_dir: Path, fmt: str = "png",
                     day_hours: tuple[int, int] = DAY_HOURS) -> Path:
    """Beta burst rate (clip mean over channels) against local hour of day, all clips, by trigger.
    Night (local hour >= day_hours[1] or < day_hours[0]) is shaded."""
    d0, d1 = day_hours
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        need = {"band", "clip_id", "timestamp", "trigger", "burst_rate_per_s"}
        d = features[features["band"] == "beta"] if need <= set(features.columns) else None
        if d is not None:
            d = d.dropna(subset=["timestamp"])
        if d is None or len(d) == 0:
            _note(ax, "No beta-band rows")
        else:
            clip = d.groupby("clip_id", as_index=False).agg(
                timestamp=("timestamp", "first"), trigger=("trigger", "first"),
                rate=("burst_rate_per_s", "mean"))
            loc = to_local(clip["timestamp"], tz)
            clip = clip[loc.notna()]
            loc = loc[loc.notna()]
            clip["hour"] = loc.dt.hour + loc.dt.minute / 60.0
            for x0, x1 in ((0, d0), (d1, 24)):
                if x1 > x0:
                    ax.axvspan(x0, x1, color="0.93", zorder=0, lw=0)
            for i, (trig, g) in enumerate(clip.groupby("trigger")):
                ax.scatter((g["hour"] + _jitter(len(g), 0.25, i)) % 24, g["rate"], s=18, alpha=0.75,
                           color=_CYCLE[i % len(_CYCLE)], label=f"{trig} (n={len(g)})", lw=0)
            hb = clip.assign(h=np.floor(clip["hour"]).astype(int)).groupby("h")["rate"].median()
            ax.plot(hb.index + 0.5, hb.values, color="k", lw=1.5, label="hourly median (all clips)")
            ax.set_xlim(0, 24)
            ax.set_xticks(range(0, 25, 3))
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        ax.set_xlabel(f"Local hour of day (h); shaded = night ({d1:02d}:00-{d0:02d}:00)")
        ax.set_ylabel("Beta burst rate (bursts/s)")
        ax.set_title("Beta burst rate by local hour (descriptive)", loc="left")
        fig.tight_layout()
        return _save(fig, out_dir, "rate_by_hour", fmt)


def _night_rows(estimates: pd.DataFrame, headline: dict) -> pd.DataFrame:
    e = estimates
    if len(e) == 0 or not {"term", "rate_ratio", "rr_ci_low", "rr_ci_high"} <= set(e.columns):
        return e.iloc[0:0]
    per_loc = (headline or {}).get("choice") == "per_location"
    t = e["term"].astype(str)
    keep = t.str.startswith("night@") if per_loc else (t == "night")
    # secondary models' night terms (duration, aperiodic, ...) ride along with the headline rows
    sec = (t == "night") if per_loc else t.str.startswith("night@")
    d = e[keep | sec]
    ok = d[["rate_ratio", "rr_ci_low", "rr_ci_high"]].apply(pd.to_numeric, errors="coerce").notna().all(axis=1)
    out = d[ok & (d[["rate_ratio", "rr_ci_low", "rr_ci_high"]] > 0).all(axis=1)]
    # rows without a usable ratio + CI (e.g. a non-positive-definite Hessian) are not drawn; the
    # figure names them, and model labels are decided on all candidate rows, so a secondary row
    # cannot pose as the headline when the headline row is the one dropped
    rr = pd.to_numeric(d["rate_ratio"], errors="coerce")
    ratio_rows = d[rr.notna() & (rr > 0)]  # identity-link rows (e.g. aperiodic LMM) have no ratio
    out.attrs["dropped"] = sorted({str(m) for m in ratio_rows.loc[
        ~ratio_rows.index.isin(out.index), "model"]}) if "model" in d else []
    out.attrs["multi"] = bool("model" in d and ratio_rows["model"].nunique() > 1)
    return out


def fig_night_forest(estimates: pd.DataFrame, headline: dict, out_dir: Path, fmt: str = "png",
                     detector_method: str | None = None) -> Path:
    """Forest plot of night-vs-day rate ratios (log x axis, 95% CI, reference line at 1). The title
    names the stats engine, the headline rule and (when given) the burst detector."""
    with plt.rc_context(STYLE):
        d = _night_rows(estimates, headline)
        fig, ax = plt.subplots(figsize=(7.5, max(2.6, 0.6 * len(d) + 1.8)))
        choice = (headline or {}).get("choice", "unknown")
        engine = (str(estimates["engine"].iloc[0]) if "engine" in estimates and len(estimates) else "unknown")
        if len(d) == 0:
            _note(ax, "No night estimates available")
        else:
            multi = d.attrs.get("multi", False)
            labels = []
            for r in d.itertuples():
                term = str(r.term)
                lab = "night vs day (pooled)" if term == "night" else f"night vs day: {term.split('@', 1)[1]}"
                labels.append(f"{lab}\n[{r.model}]" if multi else lab)
            y = np.arange(len(d))[::-1]
            rr = d["rate_ratio"].to_numpy(float)
            lo, hi = d["rr_ci_low"].to_numpy(float), d["rr_ci_high"].to_numpy(float)
            ax.errorbar(rr, y, xerr=[rr - lo, hi - rr], fmt="o", color=OI["blue"], ecolor=OI["blue"],
                        capsize=3, ms=6)
            ax.axvline(1.0, color="k", lw=1)
            ax.set_xscale("log")
            lo_t, hi_t = min(lo.min(), 1.0), max(hi.max(), 1.0)
            ticks = [v for v in (0.1, 0.2, 0.25, 0.33, 0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 3, 4, 5, 10)
                     if lo_t / 1.3 <= v <= hi_t * 1.3]
            if len(ticks) >= 2:
                ax.set_xticks(ticks)
            ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_yticks(y)
            ax.set_yticklabels(labels)
            ax.set_ylim(-0.7, len(d) - 0.3)
            ax.set_xlabel("Ratio, night vs day (log scale; 95% CI)")
        det = f"; detector: {detector_method}" if detector_method else ""
        ax.set_title(f"Night effect (engine: {engine}; headline: {choice}{det})", loc="left")
        if d.attrs.get("dropped"):
            fig.text(0.01, 0.01, "Not drawn (ratio has no CI): " + ", ".join(d.attrs["dropped"]),
                     ha="left", va="bottom", fontsize=9)
        fig.tight_layout(rect=(0, 0.06 if d.attrs.get("dropped") else 0, 1, 1))
        return _save(fig, out_dir, "night_forest", fmt)


def fig_example_clip(clip: Clip, bursts: list[Burst], out_dir: Path, fmt: str = "png",
                     channel: int = 0, window_s: float = 10.0, patients: Iterable[str] | None = None,
                     name: str = "") -> Path:
    """Raw trace of one channel (µV against s) with detected bursts shaded, in a ``window_s``
    window that starts just before the first burst of that channel (or at 0 s). ``name`` is a suffix
    for the file name (``example_clip_<name>.<fmt>``) so several examples can coexist."""
    ch = clip.channels[channel]
    pseudonym = _labels([clip.patient], patients)[clip.patient]
    mine = sorted((b for b in bursts if b.channel == ch.label), key=lambda b: b.onset_s)
    dur = clip.data.shape[1] / clip.fs
    t0 = max(0.0, min(mine[0].onset_s - 1.0, dur - window_s)) if mine else 0.0
    t1 = min(dur, t0 + window_s)
    i0, i1 = int(round(t0 * clip.fs)), int(round(t1 * clip.fs))
    t = np.arange(i0, i1) / clip.fs
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 3.4))
        ax.plot(t, clip.data[channel, i0:i1], color="0.2", lw=0.8)
        bands = sorted({b.band for b in mine})
        for b in mine:
            if b.offset_s < t0 or b.onset_s > t1:
                continue
            c = _CYCLE[2 + bands.index(b.band)] if bands.index(b.band) < 5 else OI["purple"]
            ax.axvspan(b.onset_s, b.offset_s, color=c, alpha=0.35, lw=0)
        for i, band in enumerate(bands):
            ax.plot([], [], color=_CYCLE[2 + i] if i < 5 else OI["purple"], lw=6, alpha=0.5,
                    label=f"{band} burst")
        if bands:
            ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        ax.set_xlim(t0, t1)
        ax.set_xlabel("Time from clip start (s)")
        ax.set_ylabel("Amplitude (µV)")
        where = "" if ch.location == "unknown" else f", {ch.location} channel"
        ax.set_title(f"Example clip, {pseudonym}{where}", loc="left")
        fig.tight_layout()
        return _save(fig, out_dir, f"example_clip_{name}" if name else "example_clip", fmt)


def fig_ap_exponent(features: pd.DataFrame, out_dir: Path, fmt: str = "png",
                    patients: Iterable[str] | None = None) -> Path:
    """Per-patient distributions of the aperiodic exponent (beta rows: one per clip x channel)."""
    ok = {"band", "patient", "ap_exponent"} <= set(features.columns)
    d = features[features["band"] == "beta"].dropna(subset=["ap_exponent"]) if ok else features.iloc[0:0]
    lab = _labels(features["patient"].unique() if "patient" in features else [], patients)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(max(4.5, 0.9 * len(lab) + 2.5), 4.0))
        if len(d) == 0:
            _note(ax, "No aperiodic fits")
        else:
            order = [p for p in lab if p in set(d["patient"])]
            data = [d.loc[d["patient"] == p, "ap_exponent"].to_numpy(float) for p in order]
            pos = np.arange(len(order))
            ax.boxplot(data, positions=pos, widths=0.55, showfliers=False,
                       medianprops=dict(color=OI["vermillion"], lw=1.5),
                       boxprops=dict(color="0.3"), whiskerprops=dict(color="0.3"),
                       capprops=dict(color="0.3"))
            for i, v in enumerate(data):
                ax.scatter(i + _jitter(len(v), 0.15, i), v, s=8, color=OI["blue"], alpha=0.5, lw=0)
            ax.set_xticks(pos)
            ax.set_xticklabels([lab[p] for p in order])
        ax.set_xlabel("Patient")
        ax.set_ylabel("Aperiodic exponent (unitless)")
        ax.set_title("Aperiodic exponent per patient (clip x channel)", loc="left")
        fig.tight_layout()
        return _save(fig, out_dir, "ap_exponent", fmt)


def fig_coupling_mi(coupling: pd.DataFrame, out_dir: Path, fmt: str = "png",
                    patients: Iterable[str] | None = None, alpha: float = ALPHA) -> Path:
    """``coupling_mi_distribution``: per-patient distributions of the local PAC summary MI (the
    grid mean of each comodulogram), one panel per mode (modes are never pooled); rows with
    ``p_surrogate < alpha`` are filled, others open, rows without a p-value are drawn as grey
    crosses. The comodulograms themselves are ``fig_comodulograms``. Local rows that are not ok (gated / too_short / flat_signal) and rows
    with no MI are counted in a text line, not plotted; cross-channel rows are counted separately."""
    cols = {"patient", "kind", "status", "mi", "mode", "p_surrogate"}
    c = coupling if cols <= set(coupling.columns) else pd.DataFrame(columns=sorted(cols))
    lab = _labels(c["patient"].unique(), patients)
    is_local = c["kind"] == "local"
    n_cross = int((~is_local).sum())
    loc_rows = c[is_local]
    plot = loc_rows[(loc_rows["status"] == "ok") & loc_rows["mi"].notna()]
    skipped = loc_rows.drop(plot.index)
    counts = (skipped["status"].fillna("unknown").where(skipped["status"] != "ok", "ok_no_MI")
              .value_counts().to_dict())
    modes = sorted(plot["mode"].unique())
    with plt.rc_context(STYLE):
        n = max(1, len(modes))
        fig, axes = plt.subplots(1, n, figsize=(max(5.0, 3.8 * n), 4.4), sharey=True, squeeze=False)
        axes = axes[0]
        if not modes:
            _note(axes[0], "No local coupling estimates")
        has_nan_p = has_ns = has_sig = False
        for ax, mode in zip(axes, modes):
            g = plot[plot["mode"] == mode]
            order = [p for p in lab if p in set(g["patient"])]
            for i, p in enumerate(order):
                v = g[g["patient"] == p]
                pv = v["p_surrogate"].to_numpy(float)
                nop = np.isnan(pv)
                has_nan_p |= bool(nop.any())
                sig = ~nop & (pv < alpha)
                x = i + _jitter(len(v), 0.18, i)
                mi = v["mi"].to_numpy(float)
                ns = ~nop & ~sig
                has_ns |= bool(ns.any())
                has_sig |= bool(sig.any())
                ax.scatter(x[ns], mi[ns], s=22, facecolors="none", edgecolors=OI["blue"], lw=1)
                ax.scatter(x[sig], mi[sig], s=22, color=OI["vermillion"], lw=0)
                ax.scatter(x[nop], mi[nop], s=26, marker="x", color="0.4", lw=1)
            ax.set_xticks(range(len(order)))
            ax.set_xticklabels([lab[p] for p in order])
            ax.set_xlabel("Patient")
            ax.set_title(mode, fontsize=10)
        axes[0].set_ylabel("Mean modulation index (MI, unitless)")
        if has_sig or not has_nan_p:
            axes[-1].scatter([], [], s=22, color=OI["vermillion"], label=f"p < {alpha:g} (surrogate)")
        if has_ns or not has_nan_p:
            axes[-1].scatter([], [], s=22, facecolors="none", edgecolors=OI["blue"],
                             label=f"p \u2265 {alpha:g}")
        if has_nan_p:
            axes[-1].scatter([], [], s=26, marker="x", color="0.4", label="no p-value")
        axes[-1].legend(frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.suptitle("Coupling MI distribution (local channels)", x=0.01, ha="left")
        cap = ("Local rows not plotted: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items()))
               if counts else "Local rows not plotted: none")
        fig.text(0.01, 0.0, f"{cap}; {n_cross} cross-channel rows not shown.", ha="left", va="top",
                 fontsize=9)
        fig.tight_layout(rect=(0, 0.03, 1, 0.95))
        return _save(fig, out_dir, "coupling_mi_distribution", fmt)


def fig_comodulograms(comod: dict, out_dir: Path, fmt: str = "png") -> Path:
    """``comodulograms``: the mean local comodulogram per (mode, low-pass) from
    ``coupling.load_comod`` (spec 5.11), one panel each; modes and low-pass settings are never
    pooled. Pooled over patients and clips; descriptive (significance is per row in
    ``coupling.csv``). Cells no channel-clip covered are blank."""
    keys = sorted(comod, key=lambda k: (k[0], k[1]))
    with plt.rc_context(STYLE):
        n = max(1, len(keys))
        fig, axes = plt.subplots(1, n, figsize=(max(5.0, 4.2 * n), 4.2), squeeze=False)
        axes = axes[0]
        if not keys:
            _note(axes[0], "No comodulograms (coupling not run on any channel)")
        for ax, key in zip(axes, keys):
            v = comod[key]
            ph, am, c = np.asarray(v["phase_hz"]), np.asarray(v["amp_hz"]), np.asarray(v["comod"])
            dp = ph[1] - ph[0] if ph.size > 1 else 1.0
            da = am[1] - am[0] if am.size > 1 else 1.0
            im = ax.imshow(np.ma.masked_invalid(c.T), origin="lower", aspect="auto", cmap="viridis",
                           extent=(ph[0] - dp / 2, ph[-1] + dp / 2, am[0] - da / 2, am[-1] + da / 2))
            cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.set_label("Mean MI (unitless)")
            ax.set_xlabel("Phase frequency (Hz)")
            ax.set_ylabel("Amplitude frequency (Hz)")
            ax.set_title(f"{key[0]}, low-pass {key[1]:g} Hz\n(n = {int(v['n_clips'])} channel-clips)",
                         fontsize=10)
        fig.suptitle("Mean comodulograms by coupling mode and low-pass setting", x=0.01, ha="left")
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        return _save(fig, out_dir, "comodulograms", fmt)
