import json
import re

import numpy as np
import pandas as pd
import pytest

from rnsbursts import figures as F
from rnsbursts.bursts import channel_bursts, prepare_channel
from rnsbursts.io.synthetic import PlantedBurst, make_clip
from tests.conftest import K_TEST

KEYS = ["SYN000", "SYN001", "SYN002"]


def _features(rng):
    rows = []
    for pi, p in enumerate(KEYS):
        for i in range(12):
            ts = pd.Timestamp("2026-05-04", tz="America/New_York") + pd.Timedelta(hours=2 * i + pi)
            for ch in ("CH1", "CH2"):
                rows.append(dict(patient=p, clip_id=f"{p}_{i:04d}", timestamp=ts,
                                 trigger="scheduled" if i % 3 else "long_episode", channel=ch,
                                 band="beta", burst_rate_per_s=rng.uniform(0, 0.4),
                                 ap_exponent=rng.uniform(1, 2.5)))
    return pd.DataFrame(rows)


def _coupling():
    rows = []
    for pi, p in enumerate(KEYS):
        for i in range(8):
            rows.append(dict(patient=p, clip_id=f"{p}_{i:04d}", timestamp=pd.Timestamp("2026-05-04"),
                             kind="local", channel="CH1", lowpass_hz=90.0,
                             mode="beta_lowgamma" if i % 2 else "chan_80_100", status="ok",
                             mi=0.01 * (i + 1), p_surrogate=0.01 if i % 3 == 0 else 0.4))
        rows.append(dict(patient=p, clip_id=f"{p}_x", timestamp=pd.Timestamp("2026-05-04"), kind="local",
                         channel="CH2", lowpass_hz=30.0, mode="off", status="gated", mi=np.nan,
                         p_surrogate=np.nan))
        rows.append(dict(patient=p, clip_id=f"{p}_y", timestamp=pd.Timestamp("2026-05-04"), kind="cross",
                         channel="CH1→CH2", lowpass_hz=90.0, mode="beta_lowgamma", status="ok",
                         mi=0.5, p_surrogate=0.01))
    return pd.DataFrame(rows)


def _estimates(per_location=False):
    if per_location:
        rows = [("primary_nb", "night@thalamic", 0.4, 0.2, 0.6), ("primary_nb", "night@hippocampal", -0.1, -0.4, 0.2)]
    else:
        rows = [("primary_nb_pooled", "night", 0.3, 0.1, 0.5), ("duration_gamma", "night", 0.05, -0.1, 0.2),
                ("primary_nb_pooled", "(Intercept)", -2, -3, -1)]
    df = pd.DataFrame(rows, columns=["model", "term", "estimate", "ci_low", "ci_high"])
    for a, b in (("estimate", "rate_ratio"), ("ci_low", "rr_ci_low"), ("ci_high", "rr_ci_high")):
        df[b] = np.exp(df[a])
    df["p"] = 0.03
    df["p_bh"] = 0.05
    df["engine"] = "statsmodels_fallback"
    return df


def _svg_text(path):
    return re.sub(r"<[^>]+>", " ", path.read_text())


def _assert_clean(path, extra=()):
    txt = _svg_text(path)
    for k in [*KEYS, "SYN", "2026-05", "_0000", *extra]:
        assert k not in txt, k


def test_patient_labels_sorted_and_stable():
    assert F.patient_labels(["b", "a", "b", "c"]) == {"a": "P01", "b": "P02", "c": "P03"}
    many = F.patient_labels([f"x{i:02d}" for i in range(12)])
    assert many["x00"] == "P01" and many["x11"] == "P12"


def test_png_nonempty_and_return_path(tmp_path, rng):
    p = F.fig_rate_by_hour(_features(rng), "America/New_York", tmp_path)
    assert p.suffix == ".png" and p.parent == tmp_path and p.stat().st_size > 1000
    assert p.read_bytes()[:4] == b"\x89PNG"


def test_rate_by_hour_svg(tmp_path, rng):
    p = F.fig_rate_by_hour(_features(rng), "America/New_York", tmp_path, "svg")
    txt = _svg_text(p)
    assert "descriptive" in txt and "bursts/s" in txt and "long_episode" in txt
    _assert_clean(p)


def test_ap_exponent_svg(tmp_path, rng):
    p = F.fig_ap_exponent(_features(rng), tmp_path, "svg")
    txt = _svg_text(p)
    assert all(l in txt for l in ("P01", "P02", "P03"))
    _assert_clean(p)


def test_coupling_mi_svg(tmp_path):
    p = F.fig_coupling_mi(_coupling(), tmp_path, "svg")
    txt = _svg_text(p)
    assert "Coupling MI distribution (local channels)" in txt and "gated" in txt
    assert p.stem == "coupling_mi_distribution"
    assert "chan_80_100" in txt and "beta_lowgamma" in txt
    _assert_clean(p)


def test_coupling_mi_cross_rows_not_plotted(tmp_path):
    c = _coupling()
    c = c[c.kind == "cross"]
    p = F.fig_coupling_mi(c, tmp_path, "svg")
    assert p.exists()


@pytest.mark.parametrize("per_loc", [False, True])
def test_night_forest_svg(tmp_path, per_loc):
    head = {"choice": "per_location" if per_loc else "pooled"}
    p = F.fig_night_forest(_estimates(per_loc), head, tmp_path, "svg")
    txt = _svg_text(p)
    assert "statsmodels_fallback" in txt and head["choice"] in txt
    assert "(Intercept)" not in txt
    if per_loc:
        assert "thalamic" in txt and "hippocampal" in txt
    _assert_clean(p)


def test_night_forest_empty(tmp_path):
    est = pd.DataFrame(columns=["model", "term", "rate_ratio", "rr_ci_low", "rr_ci_high"])
    assert F.fig_night_forest(est, {"choice": "pooled"}, tmp_path).exists()


def test_example_clip_svg(tmp_path, cfg, rng):
    clip, _ = make_clip(rng, exponent=1.5, bursts=[PlantedBurst(0, 20.0, 6, 20.0, 12.0)], dur_s=40,
                        patient="SYN000", clip_id="SYN000_0000")
    prep = prepare_channel(clip.data[0], clip.fs, clip.channels[0].filters, cfg)
    bursts = channel_bursts(prep, cfg, K_TEST, clip.channels[0].label)["beta"][0]
    p = F.fig_example_clip(clip, bursts, tmp_path, "svg")
    txt = _svg_text(p)
    assert "µV" in txt and "(s)" in txt
    _assert_clean(p)
    assert "CH1" not in txt


def test_defaults_match_config(cfg):
    assert F.ALPHA == cfg["coupling"]["alpha"]
    assert tuple(cfg["day_hours"]) == F.DAY_HOURS


def test_rate_by_hour_x_positions(tmp_path, monkeypatch):
    seen = {}
    import matplotlib.axes as max
    orig = max.Axes.plot

    def spy(self, *a, **k):
        if k.get("color") == "k":
            seen["x"] = list(a[0])
        return orig(self, *a, **k)

    monkeypatch.setattr(max.Axes, "plot", spy)
    f = pd.DataFrame([dict(patient="a", clip_id="c1", timestamp=pd.Timestamp("2026-05-05 03:00", tz="UTC"),
                           trigger="scheduled", channel="CH1", band="beta", burst_rate_per_s=0.2)])
    F.fig_rate_by_hour(f, "America/New_York", tmp_path, "svg")
    assert seen["x"] == [23.5]
    F.fig_rate_by_hour(f, "Asia/Tokyo", tmp_path, "svg")
    assert seen["x"] == [12.5]


def test_rate_by_hour_day_hours_label_and_shading(tmp_path, rng):
    p = F.fig_rate_by_hour(_features(rng), "America/New_York", tmp_path, "svg", day_hours=(8, 20))
    assert "20:00-08:00" in _svg_text(p)


def test_rate_by_hour_empty_inputs(tmp_path, rng):
    assert "No beta-band rows" in _svg_text(F.fig_rate_by_hour(pd.DataFrame(), "UTC", tmp_path, "svg"))
    nb = _features(rng).assign(band="low_gamma")
    assert "No beta-band rows" in _svg_text(F.fig_rate_by_hour(nb, "UTC", tmp_path, "svg"))
    nat = _features(rng).assign(timestamp=pd.NaT)
    assert "No beta-band rows" in _svg_text(F.fig_rate_by_hour(nat, "UTC", tmp_path, "svg"))
    part = _features(rng)
    part.loc[0, "timestamp"] = pd.NaT
    assert F.fig_rate_by_hour(part, "UTC", tmp_path, "svg").exists()


def test_columnless_empty_frames(tmp_path):
    e = pd.DataFrame()
    assert F.fig_ap_exponent(e, tmp_path, "svg").exists()
    assert F.fig_night_forest(e, {"choice": "pooled"}, tmp_path, "svg").exists()
    assert F.fig_coupling_mi(e, tmp_path, "svg").exists()


def test_coupling_mi_alpha_in_legend(tmp_path):
    txt = _svg_text(F.fig_coupling_mi(_coupling(), tmp_path, "svg", alpha=0.01))
    assert "p &lt; 0.01" in txt or "p < 0.01" in txt


def test_coupling_mi_caption_counts(tmp_path):
    txt = _svg_text(F.fig_coupling_mi(_coupling(), tmp_path, "svg"))
    assert "gated 3" in txt and "3 cross-channel rows not shown" in txt


def test_coupling_mi_all_gated(tmp_path):
    c = _coupling()
    c = c[c.status == "gated"]
    txt = _svg_text(F.fig_coupling_mi(c, tmp_path, "svg"))
    assert "No local coupling estimates" in txt and "gated 3" in txt


def test_coupling_mi_nan_p_not_labelled_ns(tmp_path):
    c = _coupling()
    c.loc[(c.status == "ok") & (c.kind == "local"), "p_surrogate"] = np.nan
    txt = _svg_text(F.fig_coupling_mi(c, tmp_path, "svg"))
    assert "no p-value" in txt and "p ≥" not in txt


def test_example_clip_name_suffix(tmp_path, cfg, rng):
    clip, _ = make_clip(rng, exponent=1.5, dur_s=40)
    a = F.fig_example_clip(clip, [], tmp_path, "svg", name="a")
    b = F.fig_example_clip(clip, [], tmp_path, "svg", name="b")
    assert a != b and a.exists() and b.exists()


def test_rendered_text_at_least_nine_pt(tmp_path, rng):
    """Every text artist on every figure is >= 9 pt (checked on the live figures)."""
    import matplotlib.pyplot as plt
    seen = []
    orig = F._save

    def spy(fig, *a, **k):
        seen.append(min(t.get_fontsize() for t in fig.findobj(plt.Text) if t.get_text().strip()))
        return orig(fig, *a, **k)

    F._save = spy
    try:
        F.fig_rate_by_hour(_features(rng), "UTC", tmp_path)
        F.fig_ap_exponent(_features(rng), tmp_path)
        F.fig_coupling_mi(_coupling(), tmp_path)
        F.fig_night_forest(_estimates(), {"choice": "pooled"}, tmp_path)
        clip, _ = make_clip(rng, exponent=1.5, dur_s=20)
        F.fig_example_clip(clip, [], tmp_path)
    finally:
        F._save = orig
    assert len(seen) == 5 and min(seen) >= 9


def test_night_forest_labels_models_when_headline_row_lacks_ci(tmp_path):
    """A headline row without a CI (e.g. a non-positive-definite Hessian) is not drawn; the rows
    that remain keep their model labels (a secondary row must not pose as the headline) and the
    omission is stated."""
    e = pd.DataFrame([
        dict(model="primary_nb", term="night", rate_ratio=1.34, rr_ci_low=np.nan, rr_ci_high=np.nan),
        dict(model="duration_gamma", term="night", rate_ratio=1.0, rr_ci_low=0.99, rr_ci_high=1.02),
        dict(model="aperiodic_gaussian", term="night", rate_ratio=np.nan, rr_ci_low=np.nan,
             rr_ci_high=np.nan)])
    txt = _svg_text(F.fig_night_forest(e.assign(engine="glmmTMB"), {"choice": "pooled"}, tmp_path, "svg"))
    assert "[duration_gamma]" in txt
    assert "no CI" in txt and "primary_nb" in txt
    assert "aperiodic_gaussian" not in txt  # not a ratio: never on this axis, not "dropped"


def _comod():
    ph, am = np.arange(13, 31, 1.0), np.arange(30, 81, 2.0)
    c = np.outer(np.linspace(0, 1, ph.size), np.linspace(1, 0, am.size))
    return {("beta_lowgamma", 90.0): dict(phase_hz=ph, amp_hz=am, comod=c, n=np.ones_like(c), n_clips=7),
            ("beta_lowgamma", 60.0): dict(phase_hz=ph[1:], amp_hz=am[:11], comod=c[1:, :11],
                                          n=np.ones_like(c[1:, :11]), n_clips=3),
            ("chan_80_100", 120.0): dict(phase_hz=np.arange(6, 26, 1.0), amp_hz=np.arange(80, 101, 2.0),
                                         comod=np.full((20, 11), 0.2), n=np.ones((20, 11)), n_clips=2)}


def test_comodulograms_faceted_by_mode_and_lowpass(tmp_path):
    p = F.fig_comodulograms(_comod(), tmp_path, "svg")
    assert p.stem == "comodulograms"
    txt = _svg_text(p)
    for title in ("beta_lowgamma, low-pass 60 Hz", "beta_lowgamma, low-pass 90 Hz",
                  "chan_80_100, low-pass 120 Hz"):
        assert title in txt
    assert "Phase frequency (Hz)" in txt and "Amplitude frequency (Hz)" in txt
    _assert_clean(p)


def test_comodulograms_empty(tmp_path):
    txt = _svg_text(F.fig_comodulograms({}, tmp_path, "svg"))
    assert "No comodulograms" in txt
