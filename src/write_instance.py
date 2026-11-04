"""Step 10 — write instance files and validate schedules against every model
constraint (numbering as in ``src.model_params``).

``validate_schedule`` is the single source of truth for feasibility: it is
used for the baseline check in step 10 and by ``src.evaluate.evaluate``.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ID_COLS = {"leg_id": str, "in_leg_id": str, "out_leg_id": str, "from_leg": str, "to_leg": str}


def write_instance(inst: dict, out_dir: Path) -> Path:
    """Write legs.csv, transfers.csv, arcs.csv, baseline.csv, params.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for k in ("legs", "transfers", "arcs", "baseline"):
        inst[k].to_csv(out_dir / f"{k}.csv", index=False)
    with open(out_dir / "params.json", "w", encoding="utf-8") as f:
        json.dump(inst["params"], f, indent=1)
    return out_dir


def read_instance(in_dir: Path) -> dict:
    """Read an instance back from disk as a dict of DataFrames + params."""
    d = {k: pd.read_csv(in_dir / f"{k}.csv", dtype=ID_COLS)
         for k in ("legs", "transfers", "arcs", "baseline")}
    with open(in_dir / "params.json", encoding="utf-8") as f:
        d["params"] = json.load(f)
    return d


def _get(inst, key):
    return inst[key] if isinstance(inst, dict) else getattr(inst, key)


def transfer_gaps(inst, dep: pd.Series) -> pd.DataFrame:
    """Transfer pairs with gap = dep_out - (dep_in + block_in) and ``made``
    (mct <= gap <= dmax) for departure times ``dep`` (Series by leg_id)."""
    p, legs, C = _get(inst, "params"), _get(inst, "legs"), _get(inst, "transfers")
    blk = legs.set_index("leg_id")["block_min"]
    out = C[["in_leg_id", "out_leg_id", "market_od", "weight_pax_per_day"]].copy()
    out["gap_min"] = (dep.loc[C["out_leg_id"]].values
                      - dep.loc[C["in_leg_id"]].values - blk.loc[C["in_leg_id"]].values)
    out["made"] = out["gap_min"].between(p["mct"], p["dmax"])
    return out


def validate_schedule(inst, sched: pd.DataFrame, transfers_mode: str = "hard",
                      k_exact: int | None = None) -> list[dict]:
    """Check a schedule against constraints (1)-(9).

    ``sched`` has one row per leg: leg_id, tail (rotation id), seq (position
    in the rotation), dep_min; arr_min is optional (checked = dep + block if
    present). ``transfers_mode`` 'hard' lists every pair outside
    [mct, dmax] as a violation; 'soft' does not (missed pairs are costed by
    the evaluator). ``k_exact``: if given, the number of rotations must equal
    it (fixed-K runs); otherwise it must be <= K. Returns a list of
    {"constraint", "detail"} dicts — empty means feasible.
    """
    p, legs, arcs, C = (_get(inst, k) for k in ("params", "legs", "arcs", "transfers"))
    V = []

    def bad(constraint, detail):
        V.append({"constraint": constraint, "detail": detail})

    L = legs.set_index("leg_id")
    if not legs["leg_id"].is_unique:
        bad("data", "duplicate leg_id in instance")
    if (legs["block_min"] <= 0).any():
        bad("data", "block_min <= 0")

    # structural: every leg exactly once, no unknown legs, a time for every leg
    sched = sched.copy()
    sched["leg_id"] = sched["leg_id"].astype(str)
    unknown = set(sched["leg_id"]) - set(legs["leg_id"])
    for lid in sorted(unknown):
        bad("data", f"unknown leg {lid} in schedule")
    cnt = sched["leg_id"].value_counts()
    for lid in legs["leg_id"]:
        if cnt.get(lid, 0) != 1:
            bad("(1)-(3) every leg flown once", f"{lid} appears {cnt.get(lid, 0)} times in rotations")
    if sched["dep_min"].isna().any():
        bad("(1) departure option", "missing departure time")
    if V:                                   # cannot check further without a complete schedule
        return V

    # (1) departure on an option inside the window
    b = sched.merge(legs, on="leg_id", how="left")
    off = b["dep_min"] - b["pref_dep_min"]
    for r in b[(off % p["slot_min"] != 0) | (b["dep_min"] < b["win_lo_min"])
               | (b["dep_min"] > b["win_hi_min"])].itertuples():
        bad("(1) departure option", f"{r.leg_id} dep {r.dep_min} not an option in "
            f"[{r.win_lo_min},{r.win_hi_min}] step {p['slot_min']} from {r.pref_dep_min}")
    if "arr_min" in b:
        for r in b[b["arr_min"] != b["dep_min"] + b["block_min"]].itertuples():
            bad("data", f"{r.leg_id} arr != dep + block")
    b["arr_min"] = b["dep_min"] + b["block_min"]

    # rotations
    b = b.sort_values(["tail", "seq"])
    if b.duplicated(["tail", "seq"]).any():
        bad("(2)/(3) rotation order", "duplicate (tail, seq)")
    nxt = b.groupby("tail").shift(-1)
    pairs = pd.DataFrame({"from_leg": b["leg_id"], "to_leg": nxt["leg_id"], "dest_i": b["dest"],
                          "orig_j": nxt["origin"]}).dropna(subset=["to_leg"])
    used = set(zip(pairs["from_leg"], pairs["to_leg"]))
    arcset = set(zip(arcs["from_leg"], arcs["to_leg"]))

    # (2)/(3) consecutive legs of a rotation must be an arc of A (same airport)
    for r in pairs.itertuples():
        if r.dest_i != r.orig_j:
            bad("(2)/(3) rotation continuity", f"{r.from_leg} ends {r.dest_i}, {r.to_leg} starts {r.orig_j}")
        elif (r.from_leg, r.to_leg) not in arcset:
            bad("(2)/(3) arc in A", f"{r.from_leg}->{r.to_leg} used but not in arc set")

    # (4) start availability, (9) fleet size
    first = b.groupby("tail").head(1)
    starts = first["origin"].value_counts()
    for a, n in starts.items():
        if n > p["start_avail"].get(a, 0):
            bad("(4) start availability", f"{n} aircraft start at {a}, available {p['start_avail'].get(a, 0)}")
    n_used = len(first)
    if k_exact is not None and n_used != k_exact:
        bad("(9) fleet size", f"{n_used} aircraft used != K = {k_exact}")
    if n_used > p["K"]:
        bad("(9) fleet size", f"{n_used} aircraft used > K = {p['K']}")

    # (5) end balance
    if p["end_balance"]:
        ends = b.groupby("tail").tail(1)["dest"].value_counts()
        for a in sorted(set(starts.index) | set(ends.index)):
            if ends.get(a, 0) != starts.get(a, 0):
                bad("(5) end balance", f"{a}: {starts.get(a, 0)} start, {ends.get(a, 0)} end")

    # (6) turnaround with big-M on EVERY arc (y = 1 if used, else 0)
    t = b.set_index("leg_id")["dep_min"]
    a = arcs.copy()
    a["t_i"] = t.loc[a["from_leg"]].values
    a["t_j"] = t.loc[a["to_leg"]].values
    a["b_i"] = L.loc[a["from_leg"], "block_min"].values
    a["y"] = [(f, g) in used for f, g in zip(a["from_leg"], a["to_leg"])]
    lhs = a["t_j"] - (a["t_i"] + a["b_i"] + a["tau_min"] - a["big_m"] * (~a["y"]))
    for r in a[lhs < 0].itertuples():
        if r.y:
            bad("(6) turnaround", f"{r.from_leg}->{r.to_leg} at {r.station}: ground "
                f"{r.t_j - r.t_i - r.b_i} < tau {r.tau_min}")
        else:
            bad("(6) big-M too small", f"{r.from_leg}->{r.to_leg}: M = {r.big_m}")
    for r in a[a["tau_min"] != a["station"].map(p["tau"])].itertuples():
        bad("(6) tau", f"arc {r.from_leg}->{r.to_leg} uses tau {r.tau_min} != station {r.station}")
    need = (L.loc[a["from_leg"], "win_hi_min"].values + a["b_i"] + a["tau_min"]
            - L.loc[a["to_leg"], "win_lo_min"].values)
    for r in a[a["big_m"] < need].itertuples():
        bad("(6) big-M validity", f"{r.from_leg}->{r.to_leg}: M {r.big_m} below worst case")

    # (7) hub capacity (rolling windows of whole slots)
    s, width = p["slot_min"], p["hub_cap_bucket_min"] // p["slot_min"]
    for kind, col, tcol, cap in (("dep", "origin", "dep_min", p["cap_dep"]),
                                 ("arr", "dest", "arr_min", p["cap_arr"])):
        times = b.loc[b[col] == p["hub"], tcol]
        if len(times) == 0:
            continue
        n = np.bincount((times.values // s).astype(int), minlength=len(cap))
        for sig in range(len(n)):
            tot = n[sig:sig + width].sum()
            lim = min(cap[min(x, len(cap) - 1)] for x in range(sig, sig + width))
            if tot > lim:
                bad(f"(7) hub {kind} capacity",
                    f"window starting {sig * s // 60:02d}:{sig * s % 60:02d}: {tot} > {lim}")

    # (8) transfers
    if len(C):
        for i, j in zip(C["in_leg_id"], C["out_leg_id"]):
            if L.loc[i, "dest"] != p["hub"] or L.loc[j, "origin"] != p["hub"]:
                bad("data", f"transfer {i}->{j} is not an X->hub / hub->Y pair")
        if transfers_mode == "hard":
            g = transfer_gaps(inst, t)
            for r in g[~g["made"]].itertuples():
                bad("(8) transfer window (hard)", f"{r.in_leg_id}->{r.out_leg_id}: gap {r.gap_min} "
                    f"not in [{p['mct']},{p['dmax']}] ({r.weight_pax_per_day:.2f} pax)")
        elif transfers_mode != "soft":
            raise ValueError(f"transfers_mode must be 'soft' or 'hard', got {transfers_mode}")
    return V


def validate_baseline(inst: dict) -> list[dict]:
    """Step 10 check: the real schedule (baseline.csv) must satisfy every
    constraint, with transfers checked in hard mode (all pairs made)."""
    return validate_schedule(inst, _get(inst, "baseline"), transfers_mode="hard")
