"""CP-SAT model: given the day's flights, choose departure times, aircraft rotations and
passenger connections at HNL. See docs/model_proposal.tex for the formulation."""
from __future__ import annotations

from collections import defaultdict

from ortools.sat.python import cp_model

from .instance import HUB, Instance
from .solution import Solution

SCALE = 100  # objective is in pax-min; scaled to integers for CP-SAT


def solve(inst: Instance, time_limit: float = 60, workers: int = 8,
          warm_start: bool = True, log: bool = False, hint=None, on_improve=None) -> Solution:
    s, F = inst.settings, inst.flights
    m = cp_model.CpModel()

    # ---- departure times on the grid ----------------------------------------
    t, rng = {}, {}
    for i in F:
        lo, hi = inst.dep_range(i)
        if lo > hi:
            raise ValueError(f"flight {i} cannot fit in its operating window")
        k = m.NewIntVar(lo // s.grid, hi // s.grid, f"k_{i}")
        t[i] = m.NewIntVar(lo, hi, f"t_{i}")
        m.Add(t[i] == s.grid * k)
        rng[i] = (lo, hi)

    # ---- aircraft rotations ---------------------------------------------------
    y, preds, succs = {}, defaultdict(list), defaultdict(list)
    for i, fi in F.items():
        for j, fj in F.items():
            if i != j and fi.dest == fj.origin and \
               rng[i][0] + fi.block + inst.tau[fi.dest] <= rng[j][1]:
                y[i, j] = m.NewBoolVar(f"y_{i}_{j}")
                succs[i].append(j)
                preds[j].append(i)
    u = {i: m.NewBoolVar(f"u_{i}") for i in F}   # first flight of an aircraft
    v = {i: m.NewBoolVar(f"v_{i}") for i in F}   # last flight of an aircraft
    for i in F:
        m.Add(sum(y[h, i] for h in preds[i]) + u[i] == 1)
        m.Add(sum(y[i, j] for j in succs[i]) + v[i] == 1)
    for a in inst.airports:
        starts = [u[i] for i in F if F[i].origin == a]
        ends = [v[i] for i in F if F[i].dest == a]
        m.Add(sum(starts) <= inst.start[a])
        m.Add(sum(ends) == sum(starts))
    if s.fix_aircraft is not None:
        m.Add(sum(u.values()) == s.fix_aircraft)
    if s.max_aircraft is not None:
        m.Add(sum(u.values()) <= s.max_aircraft)
    for (i, j), yij in y.items():
        m.Add(t[j] >= t[i] + F[i].block + inst.tau[F[i].dest]).OnlyEnforceIf(yij)

    # ---- hub capacity: at most cap HNL departures / arrivals in any window -------
    if s.hub_cap is not None:
        for side in ("dep", "arr"):
            ivs = []
            for i, f in F.items():
                if (side == "dep" and f.origin == HUB) or (side == "arr" and f.dest == HUB):
                    start = t[i] if side == "dep" else t[i] + f.block
                    ivs.append(m.NewFixedSizeIntervalVar(start, s.hub_window, f"{side}_{i}"))
            m.AddCumulative(ivs, [1] * len(ivs), s.hub_cap)

    # ---- spacing on each route ------------------------------------------------
    shortfall, sh_info, conn_info = [], [], []   # *_info: kept to build a complete hint
    for route, fids in inst.routes().items():
        if len(fids) < 2:
            continue
        g = inst.target_gap(route, len(fids))
        for a, b in zip(fids, fids[1:]):
            m.Add(t[b] >= t[a])                     # keep the labelled order
            sh = m.NewIntVar(0, g, f"short_{a}_{b}")
            m.Add(sh >= g - (t[b] - t[a]))
            shortfall.append(sh)
            sh_info.append((sh, a, b, g))

    # ---- passenger connections at HNL ---------------------------------------------
    wait_terms, miss_terms = [], []
    for (i, Y), pax in inst.connecting_load().items():
        arr_lo = rng[i][0] + F[i].block
        outs = [j for j in inst.outbound(Y) if rng[j][1] >= arr_lo + s.mct]
        z = {j: m.NewBoolVar(f"z_{i}_{j}") for j in outs}
        miss = m.NewBoolVar(f"miss_{i}_{Y}")
        m.AddExactlyOne(list(z.values()) + [miss])
        w = m.NewIntVar(0, 24 * 60, f"w_{i}_{Y}")
        m.Add(w >= s.mct).OnlyEnforceIf(miss.Not())   # every made connection waits >= mct
        for j, zij in z.items():
            m.Add(t[j] >= t[i] + F[i].block + s.mct).OnlyEnforceIf(zij)
            m.Add(w >= t[j] - t[i] - F[i].block).OnlyEnforceIf(zij)
        conn_info.append((i, z, miss, w))
        coef = int(round(pax * SCALE))
        wait_terms.append(coef * w)
        miss_terms.append(int(round(pax * s.penalty * SCALE)) * miss)

    # ---- objective -----------------------------------------------------------
    m.Minimize(int(round(s.lam_a * SCALE)) * sum(u.values())
               + int(round(s.lam_s * SCALE)) * sum(shortfall)
               + sum(wait_terms) + sum(miss_terms))

    # ---- warm start (a hint only, not a constraint) --------------------------------
    # default: the real schedule; or pass hint=(dep, rotations), e.g. a previous run's result
    if hint is None and warm_start and inst.real_rotations:
        hint = (inst.real_dep, inst.real_rotations)
    if hint is not None:
        h_dep, h_rot = hint
        g = s.grid
        for i in F:
            if i in h_dep:
                lo, hi = rng[i]
                m.AddHint(t[i], min(hi, max(lo, int(round(h_dep[i] / g)) * g)))
        nxt = {a: b for rot in h_rot for a, b in zip(rot, rot[1:])}
        firsts = {rot[0] for rot in h_rot if rot}
        lasts = {rot[-1] for rot in h_rot if rot}
        for (i, j), yij in y.items():
            m.AddHint(yij, int(nxt.get(i) == j))
        for i in F:
            m.AddHint(u[i], int(i in firsts))
            m.AddHint(v[i], int(i in lasts))
        # complete the hint (spacing, connections, waits) so CP-SAT starts from this exact schedule
        if all(i in h_dep for i in F):
            ht = {i: min(rng[i][1], max(rng[i][0], int(round(h_dep[i] / g)) * g)) for i in F}
            for sh, a, b, gap in sh_info:
                m.AddHint(sh, max(0, min(gap, gap - (ht[b] - ht[a]))))
            for i, z, miss, w in conn_info:
                ready = ht[i] + F[i].block + s.mct
                ok = [j for j in z if ht[j] >= ready]
                j0 = min(ok, key=lambda j: ht[j]) if ok else None
                for j, zij in z.items():
                    m.AddHint(zij, int(j == j0))
                m.AddHint(miss, int(j0 is None))
                m.AddHint(w, ht[j0] - ht[i] - F[i].block if j0 else 0)

    def extract(val):
        dep = {i: val(t[i]) for i in F}
        nxt = {i: j for (i, j), yij in y.items() if val(yij)}
        rotations = []
        for i in F:
            if val(u[i]):
                rot = [i]
                while rot[-1] in nxt:
                    rot.append(nxt[rot[-1]])
                rotations.append(rot)
        return dep, rotations

    class Checkpoint(cp_model.CpSolverSolutionCallback):
        """Pass every improved schedule to on_improve (at most every 30 s, plus the last)."""
        def __init__(self):
            super().__init__()
            self.last = -1e9

        def on_solution_callback(self):
            if self.WallTime() - self.last >= 30:
                self.last = self.WallTime()
                dep, rot = extract(self.Value)
                on_improve(dep, rot, self.ObjectiveValue() / SCALE, self.BestObjectiveBound() / SCALE,
                           self.WallTime())

    # ---- solve ---------------------------------------------------------------
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = int(workers)
    solver.parameters.log_search_progress = log
    status = solver.Solve(m, Checkpoint()) if on_improve else solver.Solve(m)
    name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return Solution({}, [], name, float("nan"), solver.BestObjectiveBound() / SCALE,
                        float("nan"), solver.WallTime())

    dep, rotations = extract(solver.Value)
    obj, bound = solver.ObjectiveValue() / SCALE, solver.BestObjectiveBound() / SCALE
    gap = 0.0 if status == cp_model.OPTIMAL else abs(obj - bound) / max(1.0, abs(obj))
    return Solution(dep, rotations, name, obj, bound, gap, solver.WallTime())
