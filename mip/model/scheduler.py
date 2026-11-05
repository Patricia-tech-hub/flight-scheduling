"""HA inter-island flight scheduler — first implementation.

Solves the simplified two-objective HA formulation (OPT3_HA_formulation.pdf) with a
single combined objective, using OR-Tools CP-SAT (integer-exact, so the objective
weights cause no numerical trouble).

Model (leg-based):
  variables   x[i,k]  leg i departs at option k (one-hot over the 5-min grid in the window)
              t[i]    departure time of leg i   (= sum_k opt_k x[i,k])
              y[i,j]  the aircraft flying i flies j next           (i,j) in arcs
              u[i]/v[i]  leg i is the first / last leg of a rotation
  objective   min  lambda_A * N  +  sum_C w_ij * gap_ij  +  lambda_dev * sum_i |t_i - p_i|
              with N = sum_i u_i (number of aircraft), gap_ij = t_j - t_i - block_i.
  constraints (1) one departure option per leg
              (2)/(3) one predecessor / successor per leg (-> rotations)
              (4) starts per airport <= start_avail
              (5) daily balance (end where you start), full-day instances
              (6) turnaround  t_j >= t_i + block_i + tau(dest_i)  when y[i,j]=1   (reified)
              (7) hub capacity: <= cap departures and arrivals per rolling 15-min window
              (8) connection (HARD): gap_ij >= mct   (dmax dropped)

Aircraft are interchangeable (all 717s); rotations are anonymous (r0, r1, ...).
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from ortools.sat.python import cp_model


@dataclass
class SolveResult:
    dep: dict          # leg_id -> optimized departure minute
    rotations: list     # list of ordered leg_id lists (one per aircraft)
    n_aircraft: int
    waiting: float      # total pax-minutes of connection waiting
    deviation: int      # total |t_i - p_i| minutes
    status: str
    optimal: bool
    gap: float          # relative objective gap (best bound), 0.0 if proven optimal
    wall_time: float
    obj_scaled: float
    params: dict        # lambda_A, lambda_dev, time_limit, scale, etc.


def build_and_solve(inst, lambda_A=10000.0, lambda_dev=0.01, time_limit=120,
                    workers=8, scale=1000, warm_start=True, log=False,
                    seed=1, include_waiting=True, fleet_max=None,
                    hint_dep=None, det_time=None, warm_rot=None) -> SolveResult:
    """Solve one instance.

    include_waiting=False -> pure fleet minimization (find the minimum feasible
      number of aircraft), keeping only the tiny deviation regulariser.
    fleet_max -> add N <= fleet_max (e.g. to polish waiting at a known fleet level).
    hint_dep -> {leg_id: minute} extra warm-start for departure times (else baseline).
    """
    legs = inst.legs
    L = list(legs["leg_id"])
    leg = inst.leg
    P = inst.params
    slot = int(P["slot_min"])
    bucket = int(P["hub_cap_bucket_min"])
    width = bucket // slot
    hub = P["hub"]
    tau = {a: int(t) for a, t in P["tau"].items()}
    mct = int(P["mct"])
    cap_dep = int(P["cap_dep_value"])
    cap_arr = int(P["cap_arr_value"])
    start_avail = {a: int(c) for a, c in P["start_avail"].items()}
    end_balance = bool(P["end_balance"])

    origin = {i: leg.loc[i, "origin"] for i in L}
    dest = {i: leg.loc[i, "dest"] for i in L}
    block = {i: int(leg.loc[i, "block_min"]) for i in L}
    pref = {i: int(leg.loc[i, "pref_dep_min"]) for i in L}
    opts = {i: inst.dep_options(i) for i in L}

    wts = {(i, j): float(w) for (i, j), w in
           zip(inst.transfer_pairs, inst.transfers["weight_pax_per_day"])}

    m = cp_model.CpModel()

    # --- departure-time choice + deviation ------------------------------------
    x, t, dev = {}, {}, {}
    for i in L:
        ks = opts[i]
        xi = [m.NewBoolVar(f"x_{i}_{k}") for k in range(len(ks))]
        m.AddExactlyOne(xi)
        ti = m.NewIntVar(min(ks), max(ks), f"t_{i}")
        m.Add(ti == sum(ks[k] * xi[k] for k in range(len(ks))))
        di = m.NewIntVar(0, max(abs(o - pref[i]) for o in ks), f"dev_{i}")
        m.Add(di == sum(abs(ks[k] - pref[i]) * xi[k] for k in range(len(ks))))
        x[i], t[i], dev[i] = xi, ti, di

    # --- rotation structure ---------------------------------------------------
    arcs = list(zip(inst.arcs["from_leg"], inst.arcs["to_leg"]))
    y, preds, succs = {}, defaultdict(list), defaultdict(list)
    for a, b in arcs:
        y[(a, b)] = m.NewBoolVar(f"y_{a}_{b}")
        succs[a].append(b)
        preds[b].append(a)
    u = {i: m.NewBoolVar(f"u_{i}") for i in L}
    v = {i: m.NewBoolVar(f"v_{i}") for i in L}

    by_o, by_d = defaultdict(list), defaultdict(list)
    for i in L:
        by_o[origin[i]].append(i)
        by_d[dest[i]].append(i)

    for i in L:                                                    # (2),(3)
        m.Add(sum(y[(h, i)] for h in preds[i]) + u[i] == 1)
        m.Add(sum(y[(i, j)] for j in succs[i]) + v[i] == 1)
    for a in set(origin.values()):                                 # (4)
        m.Add(sum(u[i] for i in by_o[a]) <= start_avail.get(a, 0))
    if end_balance:                                                # (5)
        for a in set(list(origin.values()) + list(dest.values())):
            m.Add(sum(v[i] for i in by_d[a]) == sum(u[i] for i in by_o[a]))
    for a, b in arcs:                                              # (6) reified, no big-M
        m.Add(t[b] >= t[a] + block[a] + tau[dest[a]]).OnlyEnforceIf(y[(a, b)])
    for (i, j) in inst.transfer_pairs:                             # (8) hard connection
        m.Add(t[j] - t[i] - block[i] >= mct)

    # (7) hub capacity over rolling windows (built from the one-hot options)
    dep_slots, arr_slots = defaultdict(list), defaultdict(list)
    for i in L:
        ks = opts[i]
        if origin[i] == hub:
            for k, o in enumerate(ks):
                dep_slots[o // slot].append(x[i][k])
        if dest[i] == hub:
            for k, o in enumerate(ks):
                arr_slots[(o + block[i]) // slot].append(x[i][k])

    def window_caps(slot_bools, cap):
        if not slot_bools:
            return
        for s0 in range(min(slot_bools), max(slot_bools) + 1):
            bs = [b for s in range(s0, s0 + width) for b in slot_bools.get(s, [])]
            if len(bs) > cap:
                m.Add(sum(bs) <= cap)
    window_caps(dep_slots, cap_dep)
    window_caps(arr_slots, cap_arr)

    # --- objective (single combined goal, integer-scaled) ---------------------
    N = sum(u[i] for i in L)
    wait = sum(int(round(wts[(i, j)] * scale)) * (t[j] - t[i] - block[i])
               for (i, j) in inst.transfer_pairs)
    devsum = sum(dev[i] for i in L)
    lamA = int(round(lambda_A * scale))
    lamD = int(round(lambda_dev * scale))
    if fleet_max is not None:
        m.Add(N <= int(fleet_max))
    obj = lamA * N + lamD * devsum + (wait if include_waiting else 0)
    m.Minimize(obj)

    # --- warm start from the real schedule ------------------------------------
    if warm_start:
        base = inst.baseline_schedule
        rot_src = warm_rot if warm_rot is not None else base.rotations
        hint_arcs = {(rot[k], rot[k + 1]) for rot in rot_src
                     for k in range(len(rot) - 1)}
        hd = hint_dep or {}
        for i in L:
            bd = int(hd.get(i, base.dep[i]))
            for k, o in enumerate(opts[i]):
                m.AddHint(x[i][k], 1 if o == bd else 0)
        for rot in rot_src:
            for idx, i in enumerate(rot):
                m.AddHint(u[i], 1 if idx == 0 else 0)
                m.AddHint(v[i], 1 if idx == len(rot) - 1 else 0)
        for a, b in arcs:
            m.AddHint(y[(a, b)], 1 if (a, b) in hint_arcs else 0)

    # --- solve ----------------------------------------------------------------
    solver = cp_model.CpSolver()
    if det_time is not None:
        # deterministic stop -> machine-independent, reproducible result
        solver.parameters.max_deterministic_time = float(det_time)
    else:
        solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = int(workers)
    solver.parameters.random_seed = int(seed)
    solver.parameters.log_search_progress = bool(log)
    status = solver.Solve(m)
    status_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"no solution found (status={status_name})")

    dep = {i: int(solver.Value(t[i])) for i in L}
    nxt = {a: b for (a, b) in arcs if solver.Value(y[(a, b)]) == 1}
    starts = [i for i in L if solver.Value(u[i]) == 1]
    rotations = []
    for s in starts:
        rot, cur, guard = [s], s, 0
        while cur in nxt and guard < len(L) + 1:
            cur = nxt[cur]
            rot.append(cur)
            guard += 1
        rotations.append(rot)
    assert sum(len(r) for r in rotations) == len(L), "legs not covered exactly once"

    waiting = sum(wts[(i, j)] * (dep[j] - dep[i] - block[i])
                  for (i, j) in inst.transfer_pairs)
    deviation = sum(abs(dep[i] - pref[i]) for i in L)
    best = solver.BestObjectiveBound()
    obj = solver.ObjectiveValue()
    gap = 0.0 if status == cp_model.OPTIMAL else (abs(obj - best) / max(1.0, abs(obj)))

    return SolveResult(
        dep=dep, rotations=rotations, n_aircraft=len(starts),
        waiting=waiting, deviation=deviation,
        status=status_name, optimal=(status == cp_model.OPTIMAL),
        gap=gap, wall_time=solver.WallTime(), obj_scaled=obj,
        params=dict(lambda_A=lambda_A, lambda_dev=lambda_dev, time_limit=time_limit,
                    scale=scale, warm_start=warm_start, workers=workers),
    )
