"""Step 5 invariants: breaks/overlaps are detected; the planning-day rotations
are continuous with no overlap; K equals the number of distinct tails; tau is
positive and no larger than the median ground time."""
import pandas as pd

from src.legs import choose_planning_day, legs_per_day
from src.rotations import build_rotations, ground_time_stats, tail_summary

from .conftest import make_legs


def test_break_and_overlap_detection():
    legs = make_legs([
        ("2025-09-02", "N1", "HNL", "OGG", 360, 400),
        ("2025-09-02", "N1", "OGG", "HNL", 430, 470),   # continuous, ground 30
        ("2025-09-02", "N1", "LIH", "HNL", 460, 500),   # break (HNL != LIH) and overlap (460 < 470)
        ("2025-09-02", "N2", "HNL", "KOA", 300, 350),
    ])
    rot = build_rotations(legs)
    n1 = rot[rot["TAIL_NUM"] == "N1"].sort_values("seq")
    assert n1["is_break"].tolist() == [False, True, False]
    assert n1["is_overlap"].tolist() == [False, True, False]
    assert n1["ground_min"].iloc[0] == 30
    assert not rot.loc[rot["TAIL_NUM"] == "N2", "is_break"].any()


def test_tail_summary_synthetic():
    rot = build_rotations(make_legs([
        ("2025-09-02", "N1", "HNL", "OGG", 360, 400),
        ("2025-09-02", "N1", "OGG", "HNL", 430, 470),
        ("2025-09-02", "N2", "HNL", "KOA", 300, 350),
    ]))
    t = tail_summary(rot, pd.Timestamp("2025-09-02"))
    assert len(t) == 2
    assert t.loc["N1", "start_airport"] == "HNL" and t.loc["N1", "end_airport"] == "HNL"
    assert t.loc["N1", "block_min"] == 80


def test_planning_day_continuous(rot, legs, cfg):
    day = choose_planning_day(legs_per_day(legs), cfg)
    d = rot[rot["FL_DATE"] == day]
    assert not d["is_break"].any()
    assert not d["is_overlap"].any()
    assert len(tail_summary(rot, day)) == d["TAIL_NUM"].nunique()


def test_tau_uses_landing_station():
    cfg = {"rotations": {"tau_min": {"HNL": 35, "OGG": 30}}}
    rot = build_rotations(make_legs([
        ("2025-09-02", "N1", "HNL", "OGG", 360, 400),
        ("2025-09-02", "N1", "OGG", "HNL", 430, 470),   # 30 at OGG: ok (tau OGG = 30)
        ("2025-09-02", "N1", "HNL", "OGG", 502, 540),   # 32 at HNL: violates tau HNL = 35
    ]))
    from src.rotations import check_turns
    out = check_turns(rot, cfg).sort_values("seq")
    assert out["tau_min"].tolist() == [30, 35, 30]
    assert out["turn_ok"].tolist() == [True, False, True]


def test_planning_day_turns_ok(rot, cfg):
    from src.rotations import check_turns
    r = check_turns(rot, cfg)
    assert r.loc[r["FL_DATE"] == pd.Timestamp(cfg["scope"]["planning_day"]), "turn_ok"].all()


def test_tau(rot, cfg):
    tau, ground = ground_time_stats(rot, cfg)
    assert 0 < tau <= ground["ground_min"].median()
    assert (ground["ground_min"] >= 0).all()
