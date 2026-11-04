"""Steps 6-8 invariants.

6: aircraft used = distinct tails; block total = sum of leg blocks; mean wait
   is within [MCT, Dmax].
7: only consecutive X->HNL->Y coupons with no break at HNL and X != Y count;
   scaling by sample_scale / days_in_month.
8: every kept pair is a real X->HNL / HNL->Y leg pair with MCT <= gap <= Dmax;
   kept weight >= coverage * allocated; allocation never exceeds demand.
"""
import numpy as np
import pandas as pd
import pytest

from src.allocate import allocate_transfers
from src.baseline import baseline_kpis
from src.demand import classify, hub_pairs, transfer_matrix
from src.rotations import day_legs

TCFG = {"scope": {"hub": "HNL"},
        "transfers": {"mct_min": 25, "dmax_min": 180, "coverage": 0.85, "sample_scale": 2.5,
                      "min_market_pax_per_day": 1.0,
                      "days_in_month": 30, "connection_rule": "provisional"}}


def coupons(rows):
    """rows: (itin, mkt, seq, origin, dest, trip_break_provisional, trip_break)"""
    df = pd.DataFrame(rows, columns=["ItinID", "MktID", "SeqNum", "Origin", "Dest",
                                     "Trip_Break_Provisional", "Trip_Break"])
    df["Passengers"] = 1.0
    return df


def test_demand_classification_and_scaling():
    c = coupons([
        ("a", "m1", 1, "OGG", "HNL", None, None), ("a", "m1", 2, "HNL", "LIH", "X", "X"),  # connection
        ("b", "m2", 1, "OGG", "HNL", "X", "X"), ("b", "m3", 2, "HNL", "LIH", "X", "X"),      # stopover
        ("c", "m4", 1, "OGG", "HNL", "X", "X"), ("c", "m5", 2, "HNL", "OGG", "X", "X"),      # return
        ("d", "m6", 1, "OGG", "HNL", None, None), ("d", "m6", 3, "HNL", "LIH", "X", "X"),  # not consecutive
        ("e", "m7", 1, "KOA", "HNL", None, "X"), ("e", "m7", 2, "HNL", "LIH", "X", "X"),   # final disagrees
    ])
    p = hub_pairs(c, "HNL")
    assert sorted(p["ItinID"]) == ["a", "b", "c", "e"]
    lab = dict(zip(p["ItinID"], classify(p, "provisional")))
    assert lab == {"a": "connection", "b": "stopover", "c": "return", "e": "connection"}
    assert classify(p, "final")[p["ItinID"] == "e"].item() == "stopover"
    m, _ = transfer_matrix(c, TCFG)
    assert set(zip(m["X"], m["Y"])) == {("OGG", "LIH"), ("KOA", "LIH")}
    assert np.allclose(m["pax_per_day"], 2.5 / 30)


def _legs(rows):
    d = pd.DataFrame(rows, columns=["leg_id", "TAIL_NUM", "ORIGIN", "DEST", "dep_min", "arr_min"])
    d["block_min"] = d["arr_min"] - d["dep_min"]
    return d


def test_allocation_first_feasible_and_window():
    d = _legs([
        ("i1", "A", "OGG", "HNL", 400, 440),
        ("i2", "B", "OGG", "HNL", 700, 740),
        ("i3", "C", "OGG", "HNL", 1200, 1240),   # no outbound after -> gets nothing
        ("o1", "D", "HNL", "LIH", 460, 500),     # gap 20 < MCT 25
        ("o2", "E", "HNL", "LIH", 480, 520),     # first feasible for i1 (gap 40)
        ("o3", "F", "HNL", "LIH", 500, 540),
        ("o4", "G", "HNL", "LIH", 800, 840),     # i2 gap 60
    ])
    m = pd.DataFrame({"X": ["OGG"], "Y": ["LIH"], "pax_per_day": [10.0]})
    C, st = allocate_transfers(m, d, {**TCFG, "transfers": {**TCFG["transfers"], "coverage": 1.0}})
    assert set(zip(C["in_leg_id"], C["out_leg_id"])) == {("i1", "o2"), ("i2", "o4")}
    assert np.allclose(C["weight_pax_per_day"], 5.0)
    assert st["inbound_legs_with_connection"] == 2


def test_real_transfers_valid(rot, cfg):
    from src.demand import load_coupons
    if not (cfg["paths"]["raw_dir"] / cfg["paths"]["db1c_coupon_file"]).exists():
        pytest.skip("DB1C file not available")
    day = pd.Timestamp(cfg["scope"]["planning_day"])
    dl = day_legs(rot, day)
    assert dl["leg_id"].is_unique
    m, _ = transfer_matrix(load_coupons(cfg), cfg)
    C, st = allocate_transfers(m, dl, cfg)
    t = cfg["transfers"]
    assert C["gap_min"].between(t["mct_min"], t["dmax_min"]).all()
    legs = dl.set_index("leg_id")
    X, Y = C["market_od"].str[:3], C["market_od"].str[4:]
    assert (legs.loc[C["in_leg_id"], "ORIGIN"].values == X.values).all()
    assert (legs.loc[C["in_leg_id"], "DEST"] == "HNL").all()
    assert (legs.loc[C["out_leg_id"], "ORIGIN"] == "HNL").all()
    assert (legs.loc[C["out_leg_id"], "DEST"].values == Y.values).all()
    pm = st["per_market"]
    assert (pm["pax_kept"] >= t["coverage"] * pm["pax_per_day"] - 1e-9).all()   # coverage per market
    assert (pm["pax_per_day"] >= t["min_market_pax_per_day"]).all()
    assert st["pax_allocated"] <= st["pax_total"] + 1e-9

    k = baseline_kpis(dl, C)
    assert k["aircraft_used"] == dl["TAIL_NUM"].nunique()
    assert np.isclose(k["block_h_total"], dl["block_min"].sum() / 60, atol=0.01)
    assert t["mct_min"] <= k["transfer_wait_mean_min"] <= t["dmax_min"]
