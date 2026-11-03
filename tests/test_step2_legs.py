"""Step 2 invariants: only scope carrier/airports survive; the planning day is
a Tue/Wed/Thu whose count is closest to the median of those days."""
import pandas as pd

from src.legs import choose_planning_day, legs_per_day


def test_filter_scope(legs, cfg):
    airports = set(cfg["scope"]["airports"])
    assert (legs["OP_UNIQUE_CARRIER"] == cfg["scope"]["carrier"]).all()
    assert legs["ORIGIN"].isin(airports).all() and legs["DEST"].isin(airports).all()
    assert (legs["ORIGIN"] != legs["DEST"]).all()


def test_filter_keeps_cancelled(raw, legs, cfg):
    airports = set(cfg["scope"]["airports"])
    src = raw[(raw["OP_UNIQUE_CARRIER"] == cfg["scope"]["carrier"])
              & raw["ORIGIN"].isin(airports) & raw["DEST"].isin(airports)]
    assert legs["CANCELLED"].sum() == src["CANCELLED"].sum()


def test_planning_day_rule_synthetic():
    dates = pd.date_range("2025-09-01", periods=10)          # Mon .. Wed
    n = [100, 10, 20, 30, 999, 999, 999, 100, 25, 50]        # Tue/Wed/Thu: 10,20,30,25,50 -> median 25
    legs = pd.DataFrame({"FL_DATE": dates.repeat(n), "CANCELLED": 0})
    counts = legs_per_day(legs)
    cfg = {"scope": {"planning_day": None, "planning_weekdays": [1, 2, 3]}}
    assert choose_planning_day(counts, cfg) == pd.Timestamp("2025-09-09")


def test_planning_day_real(legs, cfg):
    counts = legs_per_day(legs)
    day = choose_planning_day(counts, cfg)
    assert day.weekday() in cfg["scope"]["planning_weekdays"]
    cand = counts[counts.index.day_of_week.isin(cfg["scope"]["planning_weekdays"])]["legs"]
    assert abs(counts.loc[day, "legs"] - cand.median()) == (cand - cand.median()).abs().min()
