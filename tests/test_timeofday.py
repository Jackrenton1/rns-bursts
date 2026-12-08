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


def _utc(*stamps):
    return pd.Series(pd.to_datetime(list(stamps)))


def test_is_night_naive_is_utc_and_aware_utc_converted():
    naive = _utc("2026-01-01 11:30", "2026-01-01 12:30")      # 06:30, 07:30 EST
    assert is_night(naive).tolist() == [True, False]
    aware = naive.dt.tz_localize("UTC")
    assert is_night(aware).tolist() == [True, False]           # not bucketed by UTC hour
    assert is_night(_utc("2026-01-01 12:30"), tz="UTC").tolist() == [False]


def test_is_night_day_hours_param():
    s = _utc("2026-01-01 14:00")                               # 09:00 EST
    assert not is_night(s).iloc[0]
    assert is_night(s, day_hours=(10, 18)).iloc[0]


def test_fall_back_repeated_hour():
    # 2026-11-01: 01:xx local happens twice (05:30 UTC EDT, 06:30 UTC EST); 12:00 UTC = 07:00 EST
    s = _utc("2026-11-01 05:30", "2026-11-01 06:30", "2026-11-01 11:59", "2026-11-01 12:00")
    loc = to_local(s, TZ)
    assert loc.dt.hour.tolist() == [1, 1, 6, 7]
    assert is_night(s).tolist() == [True, True, True, False]


def test_spring_forward_transition():
    s = _utc("2026-03-08 06:59", "2026-03-08 07:00", "2026-03-08 22:59", "2026-03-08 23:00")
    # 01:59 EST, 03:00 EDT (02:xx skipped), 18:59 EDT, 19:00 EDT
    assert to_local(s, TZ).dt.hour.tolist() == [1, 3, 18, 19]
    assert is_night(s).tolist() == [True, True, False, True]


def test_time_design_fall_back_counts_local_hours():
    # naive UTC stamps; two hours (05:30/06:30 UTC) both map to local hour 1 -> counted once
    stamps = ["2026-11-01 05:30", "2026-11-01 06:30"] * 3 + ["2026-11-01 15:00"] * 6   # 01:xx x6, 10:00 x6
    df = pd.DataFrame(dict(patient="P", clip_id=range(12), timestamp=pd.to_datetime(stamps), trigger="scheduled"))
    assert time_design(df)["P"] == "slot"                       # only 2 distinct local hours
    assert time_design(df, min_distinct_hours=2)["P"] == "day_night"


def test_time_design_utc_aware_uses_local_hours():
    # UTC hours 19,20 are "night" by UTC hour but 14:00/15:00 local = day
    stamps = pd.to_datetime(["2026-01-01 19:00"] * 3 + ["2026-01-01 20:00"] * 3
                            + ["2026-01-02 02:00"] * 3 + ["2026-01-02 03:00"] * 3).tz_localize("UTC")
    df = pd.DataFrame(dict(patient="P", clip_id=range(12), timestamp=stamps, trigger="scheduled"))
    assert time_design(df)["P"] == "day_night"
    assert time_design(df, tz="UTC")["P"] == "slot"


def test_defaults_match_yaml(cfg):
    import inspect
    td, nt = inspect.signature(time_design).parameters, inspect.signature(is_night).parameters
    c = cfg["time_design"]
    assert (td["min_distinct_hours"].default, td["min_clips_per_period"].default) == (
        c["min_distinct_hours"], c["min_clips_per_period"])
    assert tuple(td["day_hours"].default) == tuple(nt["day_hours"].default) == tuple(cfg["day_hours"])
    assert td["tz"].default == nt["tz"].default == cfg["timezone"]
    assert inspect.signature(to_local).parameters["tz"].default == cfg["timezone"]
