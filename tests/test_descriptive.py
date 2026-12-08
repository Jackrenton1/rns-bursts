import numpy as np
import pandas as pd
import pytest

from rnsbursts.descriptive import pretrigger_summary
from rnsbursts.io.synthetic import SyntheticSource
from tests.conftest import K_TEST

METRICS = ["burst_rate_per_s", "dur_mean_s", "amp_rel_mean", "ap_exponent"]


def _source():
    return SyntheticSource(2, 5, seed=3, frac_long_episode=0.6, dur_s=40, n_channels=2)


def test_one_row_per_patient_trigger_band_no_p(cfg):
    src = _source()
    df = pretrigger_summary(src, cfg, K_TEST)
    assert "p" not in df.columns and not any(c.startswith("p_") for c in df.columns)
    assert not df.duplicated(["patient", "trigger", "band"]).any()
    assert (df.trigger != "scheduled").all() and set(df.trigger) == {"long_episode"}
    assert set(df.patient) <= {"SYN000", "SYN001"} and len(df) >= 2
    assert {"beta", "low_gamma"} == set(df.band)
    for m in METRICS:
        assert {f"{m}_median", f"{m}_q25", f"{m}_q75"} <= set(df.columns)
        ok = df[[f"{m}_q25", f"{m}_median", f"{m}_q75"]].dropna()
        assert (ok.iloc[:, 0] <= ok.iloc[:, 1] + 1e-12).all() and (ok.iloc[:, 1] <= ok.iloc[:, 2] + 1e-12).all()
    n_long = {p: sum(1 for c in src.clips() if c.patient == p and c.trigger != "scheduled")
              for p in df.patient.unique()}
    assert dict(zip(df.patient, df.n_clips)) == n_long


def test_no_nonscheduled_clips_gives_empty_frame(cfg):
    src = SyntheticSource(1, 2, seed=1, frac_long_episode=0.0, dur_s=40, n_channels=1)
    df = pretrigger_summary(src, cfg, K_TEST)
    assert len(df) == 0 and "n_clips" in df.columns


def _feat_rows():
    import numpy as np
    rows = []
    for p in ("A", "B"):
        for i in range(8):
            for band in ("beta", "low_gamma"):
                rows.append(dict(patient=p, clip_id=f"{p}{i}", channel="CH1", band=band,
                                 trigger="scheduled" if i < 6 else "long_episode", night=i % 2 == 1,
                                 amp_rel_mean=float(i + 1) if i != 2 else np.nan,
                                 ap_exponent=1.0 + 0.1 * i))
    return pd.DataFrame(rows)


def test_daynight_summary_columns_and_values():
    from rnsbursts.descriptive import DAYNIGHT_COLUMNS, daynight_summary

    out = daynight_summary(_feat_rows())
    assert list(out.columns) == DAYNIGHT_COLUMNS
    for col in ("amp_rel_mean_median", "amp_rel_mean_q25", "amp_rel_mean_q75",
                "ap_exponent_median", "ap_exponent_q25", "ap_exponent_q75", "period", "n_clips"):
        assert col in out.columns
    assert not ({"p", "p_value", "p_bh"} & set(out.columns))  # descriptive: no p-values
    r = out[(out.patient == "A") & (out.band == "beta") & (out.period == "day")].iloc[0]
    assert r.n_clips == 3 and r.amp_rel_mean_median == 3.0  # clips 0, 2 (amp NaN), 4 -> 1, 5
    assert r.ap_exponent_median == pytest.approx(1.2)
    assert len(out) == 2 * 2 * 2  # patient x band x period, scheduled clips only


def test_daynight_summary_restricted_to_kept_clips():
    from rnsbursts.descriptive import daynight_summary

    out = daynight_summary(_feat_rows(), keep_clips={("A", "A0"), ("A", "A1")})
    assert set(out.patient) == {"A"} and out.n_clips.tolist() == [1, 1, 1, 1]
