"""Steps 9-10 invariants: the real schedule satisfies every model constraint
of M1 (and of all instances); the validator detects injected violations;
arcs and big-M are consistent; instance files round-trip."""
import copy

import pandas as pd
import pytest

from src.allocate import allocate_transfers
from src.demand import load_coupons, transfer_matrix
from src.model_params import build_arcs, build_instance, instance_spec, rolling_max
from src.rotations import check_turns, day_legs
from src.write_instance import read_instance, validate_baseline, write_instance


@pytest.fixture(scope="module")
def built(rot, cfg):
    if not (cfg["paths"]["raw_dir"] / cfg["paths"]["db1c_coupon_file"]).exists():
        pytest.skip("DB1C file not available")
    r = check_turns(rot, cfg)
    m, _ = transfer_matrix(load_coupons(cfg), cfg)
    out = {}
    for name in cfg["instances"]:
        spec = instance_spec(cfg, name)
        dl = day_legs(r, spec["day"])
        C, _ = allocate_transfers(m, dl, cfg)
        out[name] = build_instance(spec, dl, C, cfg)
    return out


def test_all_baselines_feasible(built):
    for name, inst in built.items():
        assert validate_baseline(inst) == [], name


def test_roundtrip_files(built, cfg, tmp_path):
    inst = built["M1"]
    back = read_instance(write_instance(inst, tmp_path / "M1"))
    assert back["legs"].equals(inst["legs"])
    assert validate_baseline(back) == []


def test_targets_and_starts(built):
    lo_hi = {"S1": (10, 15), "S2": (15, 25), "S3": (25, 40)}
    for name, (lo, hi) in lo_hi.items():
        assert lo <= len(built[name]["legs"]) <= hi, name
    for name, inst in built.items():
        p = inst["params"]
        assert sum(p["start_avail"].values()) == p["K"]


def test_validator_catches_violations(built):
    inst = built["M1"]

    def broken(mut):
        x = copy.deepcopy(inst)
        mut(x)
        return {v["constraint"] for v in validate_baseline(x)}

    def off_grid(x):                      # departure 1 min off the option grid
        x["baseline"].loc[0, ["dep_min", "arr_min"]] += 1
    assert any(c.startswith("(1)") for c in broken(off_grid))

    def short_turn(x):                    # make tau at HNL longer than every real turn
        x["arcs"].loc[x["arcs"]["station"] == "HNL", "tau_min"] = 500
        x["params"]["tau"]["HNL"] = 500
    assert any(c.startswith("(6)") for c in broken(short_turn))

    def small_m(x):
        x["arcs"]["big_m"] = 0
    assert "(6) big-M validity" in broken(small_m)

    def tight_cap(x):
        x["params"]["cap_dep"] = [1] * len(x["params"]["cap_dep"])
    assert "(7) hub dep capacity" in broken(tight_cap)

    def swap_tail(x):                     # move a leg to another tail -> continuity / arc broken
        b = x["baseline"]
        tails = b["tail"].unique()
        i = b.index[(b["tail"] == tails[0]) & (b["seq"] == 1)][0]
        b.loc[i, "tail"] = tails[1]
    assert any(c.startswith("(2)/(3)") or c.startswith("(5)") for c in broken(swap_tail))

    def high_mct(x):
        x["params"]["mct"] = 200
    assert "(8) transfer window (hard)" in broken(high_mct)


def test_arcs_and_big_m():
    legs = pd.DataFrame({"leg_id": ["a", "b", "c"], "ORIGIN": ["HNL", "OGG", "OGG"],
                         "DEST": ["OGG", "HNL", "HNL"], "block_min": [40, 40, 40],
                         "win_lo_min": [300, 300, 600], "win_hi_min": [420, 420, 720]})
    arcs = build_arcs(legs, {"HNL": 35, "OGG": 30})
    got = {(f, t): m for f, t, m in zip(arcs["from_leg"], arcs["to_leg"], arcs["big_m"])}
    # a->b: lo_a + 40 + 30 = 370 <= hi_b 420 -> arc; M = 420 + 70 - 300 = 190
    # a->c: M = 420 + 70 - 600 < 0 -> 0 (constraint never binding)
    # b->a: lands HNL, tau 35: 300 + 75 <= 420 -> arc; M = 420 + 75 - 300 = 195
    # c->a: 600 + 75 > 420 -> no arc
    assert got == {("a", "b"): 190, ("a", "c"): 0, ("b", "a"): 195}


def test_rolling_max():
    assert rolling_max(pd.Series([0, 4, 5, 14, 15, 29]), 5, 15) == 4   # slots 0,0,1,2 in [0,15)
