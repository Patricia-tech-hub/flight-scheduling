"""Step 10 — write instance files and validate the real schedule against
every model constraint (numbering as in ``src.model_params``)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd


def write_instance(inst: dict, out_dir: Path) -> Path:
    """Write legs.csv, transfers.csv, arcs.csv, baseline.csv, params.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in ("legs", "transfers", "arcs", "baseline"):
        inst[k].to_csv(out_dir / f"{k}.csv", index=False)
    with open(out_dir / "params.json", "w", encoding="utf-8") as f:
        json.dump(inst["params"], f, indent=1)
    return out_dir


def read_instance(in_dir: Path) -> dict:
    """Read an instance back from disk (leg ids as strings)."""
    d = {k: pd.read_csv(in_dir / f"{k}.csv", dtype={"leg_id": str, "in_leg_id": str,
                                                     "out_leg_id": str, "from_leg": str, "to_leg": str})
         for k in ("legs", "transfers", "arcs", "baseline")}
    with open(in_dir / "params.json", encoding="utf-8") as f:
        d["params"] = json.load(f)
    return d


def baseline_objective(inst: dict) -> dict:
    """Objective value of the real schedule: lambda*aircraft + mu*deviation + pi*waiting."""
    p, legs, base, C = inst["params"], inst["legs"], inst["baseline"], inst["transfers"]
    w = p["objective"]
    t = base.set_index("leg_id")["dep_min"]
    blk = legs.set_index("leg_id")["block_min"]
    dev = (t.loc[legs["leg_id"]].values - legs["pref_dep_min"].values).__abs__().sum()
    gap = t.loc[C["out_leg_id"]].values - (t.loc[C["in_leg_id"]].values + blk.loc[C["in_leg_id"]].values)
    wait = float((C["weight_pax_per_day"].values * gap).sum())
    ac = int(base["tail"].nunique())
    return {"aircraft": ac, "deviation_min": int(dev), "wait_pax_min": round(wait, 1),
            "lambda_term": w["lambda"] * ac, "mu_term": w["mu"] * int(dev), "pi_term": round(w["pi"] * wait, 1),
            "total": round(w["lambda"] * ac + w["mu"] * int(dev) + w["pi"] * wait, 1)}


def validate_baseline(inst: dict) -> list[dict]:
    """Check the real schedule (baseline.csv times + tail sequences) against
    constraints (1)-(8) and against the parameters themselves. Returns a list
    of violations (empty = feasible)."""
    p, legs, arcs, base, C = (inst[k] for k in ("params", "legs", "arcs", "baseline", "transfers"))
    V = []

    def bad(constraint, detail):
        V.append({"constraint": constraint, "detail": detail})

    L = legs.set_index("leg_id")
    if not legs["leg_id"].is_unique:
        bad("data", "duplicate leg_id")
    if (legs["block_min"] <= 0).any():
        bad("data", "block_min <= 0")

    # (1) each leg flown exactly once, at one of its departure options
    cnt = base["leg_id"].value_counts()
    for lid in legs["leg_id"]:
        if cnt.get(lid, 0) != 1:
            bad("(1) one departure option", f"{lid} appears {cnt.get(lid, 0)} times in baseline")
    b = base.merge(legs, on="leg_id", how="left")
    off = b["dep_min"] - b["pref_dep_min"]
    for r in b[(off % p["slot_min"] != 0) | (b["dep_min"] < b["win_lo_min"]) | (b["dep_min"] > b["win_hi_min"])].itertuples():
        bad("(1) one departure option", f"{r.leg_id} dep {r.dep_min} not an option in [{r.win_lo_min},{r.win_hi_min}]")
    for r in b[b["arr_min"] != b["dep_min"] + b["block_min"]].itertuples():
        bad("data", f"{r.leg_id} arr != dep + block")

    # rotations from tail sequences
    b = b.sort_values(["tail", "seq"])
    nxt = b.groupby("tail").shift(-1)
    pairs = pd.DataFrame({"from_leg": b["leg_id"], "to_leg": nxt["leg_id"], "dest_i": b["dest"],
                          "orig_j": nxt["origin"], "arr_i": b["arr_min"], "dep_j": nxt["dep_min"],
                          "dep_i": b["dep_min"], "blk_i": b["block_min"]}).dropna(subset=["to_leg"])
    used = set(zip(pairs["from_leg"], pairs["to_leg"]))
    arcset = arcs.set_index(["from_leg", "to_leg"])

    # (2)/(3) one predecessor / successor: every used pair must be an arc in A
    for r in pairs.itertuples():
        if r.dest_i != r.orig_j:
            bad("(2)/(3) rotation continuity", f"{r.from_leg} ends {r.dest_i}, {r.to_leg} starts {r.orig_j}")
        if (r.from_leg, r.to_leg) not in arcset.index:
            bad("(2)/(3) arc in A", f"{r.from_leg}->{r.to_leg} used but not in arc set")
    preds = pairs["to_leg"].value_counts()
    succs = pairs["from_leg"].value_counts()
    if (preds > 1).any() or (succs > 1).any():
        bad("(2)/(3)", "a leg has more than one predecessor/successor")

    # (4) start availability and fleet size
    first = b[b["seq"] == 0]
    starts = first["origin"].value_counts()
    for a, n in starts.items():
        if n > p["start_avail"].get(a, 0):
            bad("(4) start availability", f"{n} aircraft start at {a}, available {p['start_avail'].get(a, 0)}")
    if len(first) > p["K"]:
        bad("(4) fleet size", f"{len(first)} aircraft used > K = {p['K']}")

    # (5) end balance
    if p["end_balance"]:
        last = b.groupby("tail").tail(1)
        ends = last["dest"].value_counts()
        for a in set(starts.index) | set(ends.index):
            if ends.get(a, 0) != starts.get(a, 0):
                bad("(5) end balance", f"{a}: {starts.get(a, 0)} start, {ends.get(a, 0)} end")

    # (6) turnaround with big-M, checked on EVERY arc (y = 1 if used, else 0)
    t = b.set_index("leg_id")["dep_min"]
    a = arcs.copy()
    a["t_i"] = t.loc[a["from_leg"]].values
    a["t_j"] = t.loc[a["to_leg"]].values
    a["b_i"] = L.loc[a["from_leg"], "block_min"].values
    a["y"] = [(f, g) in used for f, g in zip(a["from_leg"], a["to_leg"])]
    a["tau_ok"] = a["tau_min"] == a["station"].map(p["tau"])
    lhs = a["t_j"] - (a["t_i"] + a["b_i"] + a["tau_min"] - a["big_m"] * (~a["y"]))
    for r in a[lhs < 0].itertuples():
        kind = "turnaround (used arc)" if r.y else "big-M too small (unused arc)"
        bad(f"(6) {kind}", f"{r.from_leg}->{r.to_leg} at {r.station}: ground "
            f"{r.t_j - r.t_i - r.b_i} < tau {r.tau_min}" if r.y else
            f"{r.from_leg}->{r.to_leg}: M = {r.big_m}")
    for r in a[~a["tau_ok"]].itertuples():
        bad("(6) tau", f"arc {r.from_leg}->{r.to_leg} uses tau {r.tau_min} != station {r.station}")
    # big-M must be valid for all window combinations: M >= hi_i + b_i + tau - lo_j
    need = (L.loc[a["from_leg"], "win_hi_min"].values + a["b_i"] + a["tau_min"]
            - L.loc[a["to_leg"], "win_lo_min"].values)
    for r in a[a["big_m"] < need].itertuples():
        bad("(6) big-M validity", f"{r.from_leg}->{r.to_leg}: M {r.big_m} below worst case")

    # (7) hub capacity (rolling windows of whole slots)
    s, width = p["slot_min"], p["hub_cap_bucket_min"] // p["slot_min"]
    for kind, col, end_col, cap in (("dep", "origin", "dep_min", p["cap_dep"]),
                                    ("arr", "dest", "arr_min", p["cap_arr"])):
        times = b.loc[b[col] == p["hub"], end_col]
        if len(times) == 0:
            continue
        slots = (times.values // s).astype(int)
        n = np.bincount(slots, minlength=len(cap))
        for sig in range(len(n)):
            tot = n[sig:sig + width].sum()
            lim = min(cap[min(x, len(cap) - 1)] for x in range(sig, sig + width))
            if tot > lim:
                bad(f"(7) hub {kind} capacity", f"window starting {sig * s // 60:02d}:{sig * s % 60:02d}: "
                    f"{tot} > {lim}")

    # (8) transfers
    if len(C):
        gap = (t.loc[C["out_leg_id"]].values
               - (t.loc[C["in_leg_id"]].values + L.loc[C["in_leg_id"], "block_min"].values))
        for (i, j), g_ in zip(zip(C["in_leg_id"], C["out_leg_id"]), gap):
            if not (p["mct"] <= g_ <= p["dmax"]):
                bad("(8) transfer window", f"{i}->{j}: gap {g_} not in [{p['mct']},{p['dmax']}]")
            if L.loc[i, "dest"] != p["hub"] or L.loc[j, "origin"] != p["hub"]:
                bad("(8) transfer legs", f"{i}->{j} is not an X->hub / hub->Y pair")
    return V
