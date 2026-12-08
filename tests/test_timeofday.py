import pandas as pd

from rnsbursts.timeofday import is_night, time_design, to_local

TZ = "America/New_York"


def test_dst_utc_conversion():
    ts = pd.Series(pd.to_datetime(["2026-03-08 11:30:00"]))
    local = to_local(ts, TZ)
    assert local.iloc[0].hour == 7 and local.iloc[0].minute == 30
    assert not is_night(local).iloc[0]
    assert is_night(to_local(pd.Series(pd.to_datetime(["2026-03-08 10:30:00"])), TZ)).iloc[0]


def test_aware_is_converted():
    ts = pd.Series(pd.to_datetime(["2026-01-01 12:00"]).tz_localize("UTC"))
    assert to_local(ts, TZ).iloc[0].hour == 7


def test_night_boundaries():
    s = pd.Series(pd.to_datetime(["2026-01-01 06:59", "2026-01-01 07:00",
                                  "2026-01-01 18:59", "2026-01-01 19:00"]).tz_localize(TZ))
    assert is_night(s).tolist() == [True, False, False, True]


def _sched(patient, hours, per_hour=1):
    rows = []
    for d in range(per_hour):
        for h in hours:
            rows.append(dict(patient=patient, clip_id=f"{patient}{d}_{h}",
                             timestamp=pd.Timestamp(2026, 1, 1 + d, h, 0, tz=TZ), trigger="scheduled"))
    return rows


def test_time_design_rule():
    a = _sched("A", [1, 3, 5, 9, 12, 15, 20, 22], per_hour=1) + _sched("A", [8, 10, 21, 23], per_hour=1)
    b = _sched("B", [0, 12], per_hour=10)
    df = pd.DataFrame(a + b)
    out = time_design(df)
    assert out["A"] == "day_night"   # 12 distinct hours; 5 day, 7 night
    assert out["B"] == "slot"        # many clips but only 2 distinct hours


def test_time_design_needs_five_each():
    rows = _sched("C", [9, 10, 11, 12, 13, 14], per_hour=1) + _sched("C", [1, 2], per_hour=1)
    assert time_design(pd.DataFrame(rows))["C"] == "slot"


def test_time_design_ignores_nonscheduled():
    df = pd.DataFrame(_sched("D", [0, 12], per_hour=3))
    extra = pd.DataFrame(_sched("D", [1, 3, 5, 9, 13, 15, 20, 22], per_hour=1)).assign(trigger="long_episode")
    assert time_design(pd.concat([df, extra]))["D"] == "slot"
