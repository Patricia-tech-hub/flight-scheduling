"""evaluate() invariants: every instance's baseline is feasible (soft and hard)
with all connections made and objective = waiting; broken schedules are
detected; a single missed connection is costed in soft mode and makes the
schedule infeasible in hard mode; weights change the objective as defined."""
import copy

import pytest

from src.config import load_config
from src.evaluate import evaluate, kpi_table
from src.instance import Schedule, load_instance

CFG = load_config("config.yaml")
NAMES = list(CFG["instances"])


def _available(name):
    return (CFG["paths"]["instances_dir"] / name / "params.json").exists()


pytestmark = pytest.mark.skipif(not all(_available(n) for n in NAMES),
                                reason="instances not built (python -m src.make_instance --name all)")


@pytest.fixture(scope="module")
def m1():
    return load_instance("M1")


def clone(s: Schedule) -> Schedule:
    return Schedule(dep=dict(s.dep), rotations=copy.deepcopy(s.rotations))


@pytest.mark.parametrize("name", NAMES)
def test_baseline_feasible_all_instances(name):
    inst = load_instance(name)
    for mode in ("soft", "hard"):
        r = evaluate(inst, inst.baseline_schedule, transfers_mode=mode)
        assert r["feasible"], (name, mode, r["violations"][:3])
    k = r["kpis"]
    assert k["aircraft_used"] == inst.params["K"]
    assert k["connections_missed_pairs"] == 0
    assert k["connections_made_pairs"] == len(inst.transfers)
    assert k["departure_deviation_total_min"] == 0
    assert r["objective"] == pytest.approx(k["transfer_wait_total_pax_min"], abs=0.01)


def test_loader(m1):
    assert len(m1.legs) == 140 and m1.params["K"] == 15
    assert len(m1.baseline_schedule.rotations) == 15
    assert sum(len(r) for r in m1.baseline_schedule.rotations) == 140
    assert len(m1.big_m) == len(m1.arcs)
    assert len(m1.transfer_pairs) == len(m1.transfers)
    assert len(m1.dep_options(m1.legs["leg_id"].iloc[0])) == 25


def _one_missed(m1):
    """Find a single-leg time shift that misses exactly one transfer pair and
    violates nothing else (soft mode)."""
    base = m1.baseline_schedule
    for i, j in m1.transfer_pairs:
        for leg, sign in ((j, -1), (i, +1)):        # outbound earlier / inbound later
            for k in range(1, 13):
                s = clone(base)
                s.dep[leg] = base.dep[leg] + sign * 5 * k
                r = evaluate(m1, s, transfers_mode="soft")
                if r["kpis"]["connections_missed_pairs"] == 0:
                    continue
                if r["feasible"] and r["kpis"]["connections_missed_pairs"] == 1:
                    return s, r
                break
    pytest.fail("no single-missed-connection schedule found")


def test_one_missed_connection_soft_vs_hard(m1):
    s, soft = _one_missed(m1)
    k = soft["kpis"]
    miss = soft["transfers"][~soft["transfers"]["made"]]
    pax = float(miss["weight_pax_per_day"].iloc[0])
    assert soft["feasible"] and k["connections_missed_pairs"] == 1
    assert k["connections_missed_pax"] == pytest.approx(pax, abs=0.01)
    assert soft["objective"] == pytest.approx(
        k["transfer_wait_total_pax_min"] + 240 * pax + 0.1 * k["departure_deviation_total_min"], abs=0.01)

    hard = evaluate(m1, s, transfers_mode="hard")
    assert not hard["feasible"]
    assert [v["constraint"] for v in hard["violations"]] == ["(8) transfer window (hard)"]

    for pen in (180, 360):                           # sensitivity of the missed penalty
        r = evaluate(m1, s, weights={"missed": pen})
        assert r["objective"] == pytest.approx(soft["objective"] + (pen - 240) * pax, abs=0.01)


def test_broken_schedules(m1):
    base = m1.baseline_schedule
    leg0 = base.rotations[0][0]

    s = clone(base); s.dep[leg0] += 1                                   # off the 5-min grid
    assert any(v["constraint"].startswith("(1)") for v in evaluate(m1, s)["violations"])

    s = clone(base); s.dep[leg0] += 65                                  # outside the ±60 window
    assert not evaluate(m1, s)["feasible"]

    s = clone(base); s.rotations[0] = s.rotations[0][1:]                # leg not flown
    r = evaluate(m1, s)
    assert not r["feasible"] and r["kpis"] is None

    s = clone(base); s.rotations[1].append(leg0)                        # leg flown twice
    assert not evaluate(m1, s)["feasible"]

    s = clone(base); del s.dep[leg0]                                    # no departure time
    assert not evaluate(m1, s)["feasible"]

    s = clone(base); s.rotations[0], s.rotations[1] = (s.rotations[0][:2] + s.rotations[1][2:],
                                                         s.rotations[1][:2] + s.rotations[0][2:])
    assert not evaluate(m1, s)["feasible"]                              # swapped rotation tails

    s = clone(base)                                                     # turnaround too short
    rot = s.rotations[0]
    s.dep[rot[1]] = s.dep[rot[0]] + int(m1.leg.loc[rot[0], "block_min"]) // 5 * 5
    cons = {v["constraint"] for v in evaluate(m1, s)["violations"]}
    assert cons & {"(6) turnaround", "(1) departure option"}

    r = evaluate(m1, base, k_exact=14)                                  # fixed-K mismatch
    assert [v["constraint"] for v in r["violations"]] == ["(9) fleet size"]


def test_kpi_table(m1):
    t = kpi_table({"M1": evaluate(m1, m1.baseline_schedule)})
    assert t.loc["M1", "aircraft_used"] == 15
