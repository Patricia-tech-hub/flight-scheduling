"""Time-space network MIP (HiGHS): same problem and objective as model.py, written so the
LP relaxation is meaningful.

Time is cut into slots of `grid` minutes. For each flight i and slot k:

    D[i,k] = 1  if flight i has departed by slot k        (binary, non-decreasing in k)

so "i leaves in slot k" is D[i,k] - D[i,k-1], and its departure time is
t_i = grid * (k_hi - sum_k D[i,k]).

Aircraft (replaces y/u/v and the big-M turnaround rules of model.py):
    S_a  aircraft parked at airport a at the start of the day (integer, <= n_a)
    for every airport a and slot k:
        S_a + #(flights into a that are ready again by slot k) - #(flights out of a by slot k) >= 0
    "ready again" = landed + turnaround of a, rounded up to the grid. Aircraft used N = sum_a S_a.
    Rotations are not variables; they are read off afterwards (any aircraft that is ready).

Passengers (replaces z/miss and the big-M wait rules):
    for each connecting group (inbound flight i, destination Y), per slot k:
        e[k] >= e[k-1] + ready[k] - giveup[k] - (flights to Y leaving in slot k)
    e[k] = 1 while the group sits at HNL waiting; giveup[k] <= ready[k] marks the group as
    missed (cost P instead of waiting). wait = (mct rounded up to the grid) + grid * sum_k e[k].

Hub capacity, operating hours and route spacing are the same rules as model.py, written in D.
"""
from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from .instance import HUB, Instance
from .solution import Solution


class _Builder:
    """Collect columns and rows, then hand them to HiGHS in one go."""

    def __init__(self):
        self.lb, self.ub, self.cost, self.integer = [], [], [], []
        self.r_lo, self.r_hi, self.r_start, self.r_idx, self.r_val = [], [], [0], [], []
        self.offset = 0.0

    def var(self, lb=0.0, ub=1.0, cost=0.0, integer=False) -> int:
        self.lb.append(lb); self.ub.append(ub); self.cost.append(cost); self.integer.append(integer)
        return len(self.lb) - 1

    def row(self, terms: Dict[int, float], const: float = 0.0, lo=-math.inf, hi=math.inf) -> None:
        """lo <= sum(terms) + const <= hi."""
        terms = {c: v for c, v in terms.items() if v != 0}
        if not terms:
            if const < lo - 1e-9 or const > hi + 1e-9:
                raise ValueError("constant row is infeasible")
            return
        self.r_lo.append(lo - const); self.r_hi.append(hi - const)
        self.r_idx.extend(terms); self.r_val.extend(terms.values())
        self.r_start.append(len(self.r_idx))

    def highs(self):
        import highspy
        h = highspy.Highs()
        n = len(self.lb)
        h.addVars(n, np.array(self.lb), np.array(self.ub))
        h.changeColsCost(n, np.arange(n, dtype=np.int32), np.array(self.cost))
        ints = np.array([c for c in range(n) if self.integer[c]], dtype=np.int32)
        h.changeColsIntegrality(len(ints), ints, np.full(len(ints), highspy.HighsVarType.kInteger))
        m = len(self.r_lo)
        h.addRows(m, np.array(self.r_lo), np.array(self.r_hi), len(self.r_idx),
                  np.array(self.r_start[:-1], dtype=np.int32), np.array(self.r_idx, dtype=np.int32),
                  np.array(self.r_val))
        h.changeObjectiveOffset(self.offset)
        return h


def _add(terms: Dict[int, float], expr, coef: float = 1.0) -> float:
    """Add coef*expr into terms; expr = (col or None, const). Returns the constant part."""
    col, const = expr
    if col is not None:
        terms[col] = terms.get(col, 0.0) + coef
    return coef * const


def solve(inst: Instance, time_limit: float = 60, workers: int = 8, warm_start: bool = True,
          log: bool = False, hint=None, on_improve=None, fix: Optional[Dict[str, int]] = None,
          backend: str = "highs") -> Solution:
    """backend: "highs" (MIP) or "cpsat" (same linear model, solved by CP-SAT).
    fix={flight: dep minute} pins departure times (used to check the model against evaluate)."""
    s, F = inst.settings, inst.flights
    g = s.grid
    B = _Builder()

    # ---- departure slots: D[i,k] for k_lo <= k < k_hi (D = 0 before, 1 from k_hi on) --------
    klo, khi, D = {}, {}, {}
    for i in F:
        lo, hi = inst.dep_range(i)
        if lo > hi:
            raise ValueError(f"flight {i} cannot fit in its operating window")
        klo[i], khi[i] = lo // g, hi // g
        for k in range(klo[i], khi[i]):
            D[i, k] = B.var(integer=True)
            if fix is not None and i in fix:
                B.lb[-1] = B.ub[-1] = float(k * g >= fix[i])
        for k in range(klo[i] + 1, khi[i]):
            B.row({D[i, k - 1]: 1, D[i, k]: -1}, hi=0)          # once departed, stays departed

    def dep_by(i, k):
        """(column, constant) for 'flight i has departed by slot k'."""
        if k < klo[i]:
            return None, 0.0
        if k >= khi[i]:
            return None, 1.0
        return D[i, k], 0.0

    def t_terms(i, coef, terms):
        """add coef * t_i into terms, return the constant part."""
        for k in range(klo[i], khi[i]):
            terms[D[i, k]] = terms.get(D[i, k], 0.0) - coef * g
        return coef * g * khi[i]

    # ---- aircraft flow on the time-space network -----------------------------------------
    S = {a: B.var(0, inst.start[a], cost=s.lam_a, integer=True) for a in inst.airports}
    shift = {i: math.ceil((f.block + inst.tau[f.dest]) / g) for i, f in F.items()}
    for a in inst.airports:
        n_in = sum(f.dest == a for f in F.values())
        n_out = sum(f.origin == a for f in F.values())
        if n_in != n_out:
            raise ValueError(f"{a}: {n_in} flights in but {n_out} out; aircraft cannot end where they start")
        outs = [i for i, f in F.items() if f.origin == a]
        ins = [i for i, f in F.items() if f.dest == a]
        slots = sorted({k for i in outs for k in range(klo[i], khi[i] + 1)})
        for k in slots:
            terms, const = {S[a]: 1.0}, 0.0
            for i in ins:
                const += _add(terms, dep_by(i, k - shift[i]), 1)
            for i in outs:
                const += _add(terms, dep_by(i, k), -1)
            B.row(terms, const, lo=0)
    N = {S[a]: 1.0 for a in inst.airports}
    if s.fix_aircraft is not None:
        B.row(N, lo=s.fix_aircraft, hi=s.fix_aircraft)
    if s.max_aircraft is not None:
        B.row(N, hi=s.max_aircraft)

    # ---- hub capacity: at most cap HNL departures / arrivals in any window -----------------
    if s.hub_cap is not None:
        W = s.hub_window
        for side in ("dep", "arr"):
            fl = [i for i, f in F.items() if (f.origin if side == "dep" else f.dest) == HUB]
            off = {i: (0 if side == "dep" else F[i].block) for i in fl}       # event = k*g + off
            starts = sorted({k * g + off[i] for i in fl for k in range(klo[i], khi[i] + 1)})
            seen = set()
            for t0 in starts:
                terms, const, key = {}, 0.0, []
                for i in fl:
                    k1 = math.ceil((t0 - off[i]) / g)              # first slot with event >= t0
                    k2 = math.ceil((t0 + W - off[i]) / g) - 1      # last slot with event < t0 + W
                    k1, k2 = max(k1, klo[i]), min(k2, khi[i])
                    if k1 > k2:
                        continue
                    key.append((i, k1, k2))
                    const += _add(terms, dep_by(i, k2), 1)
                    const += _add(terms, dep_by(i, k1 - 1), -1)
                key = tuple(key)
                if len(key) > s.hub_cap and key not in seen:
                    seen.add(key)
                    B.row(terms, const, hi=s.hub_cap)

    # ---- spacing on each route -----------------------------------------------------------------
    for route, fids in inst.routes().items():
        if len(fids) < 2:
            continue
        gap = inst.target_gap(route, len(fids))
        for a, b in zip(fids, fids[1:]):
            for k in range(klo[b], khi[b]):                  # b departed by k  =>  a departed by k
                terms = {D[b, k]: 1.0}
                const = _add(terms, dep_by(a, k), -1)
                B.row(terms, const, hi=0)
            sh = B.var(0, gap, cost=s.lam_s)                 # sh >= gap - (t_b - t_a)
            terms = {sh: 1.0}
            const = t_terms(b, 1, terms) + t_terms(a, -1, terms)   # sh + t_b - t_a >= gap
            B.row(terms, const, lo=gap)

    # ---- passenger connections at HNL ----------------------------------------------------------
    # h[Y,k] = number of HNL->Y flights leaving in slot k
    h = {}
    for Y in {Y for (_, Y) in inst.connecting_load()}:
        outs = inst.outbound(Y)
        for k in sorted({k for j in outs for k in range(klo[j], khi[j] + 1)}):
            h[Y, k] = B.var(0, len(outs))
            terms, const = {h[Y, k]: 1.0}, 0.0
            for j in outs:
                const += _add(terms, dep_by(j, k), -1)
                const += _add(terms, dep_by(j, k - 1), 1)
            B.row(terms, const, lo=0, hi=0)

    for (i, Y), pax in inst.connecting_load().items():
        c = math.ceil((F[i].block + s.mct) / g)     # slots from i's departure to "ready to board"
        rho = c * g - F[i].block                      # minimum wait (mct rounded up to the grid)
        outs = inst.outbound(Y)
        k_last = max((khi[j] for j in outs), default=-1)   # last slot a flight to Y can leave
        r_lo = klo[i] + c                             # earliest slot the group can be ready
        # cost = pax * (rho*(1-m) + g*sum(e) + P*m),  m = sum(giveup) + P(ready after k_last)
        B.offset += pax * rho
        mcoef = pax * (s.penalty - rho)
        late = dep_by(i, k_last - c)                  # departed in time to be ready by k_last
        B.offset += mcoef * (1 - late[1])
        if late[0] is not None:
            B.cost[late[0]] -= mcoef
        prev = None
        for k in range(r_lo, k_last + 1):             # waiting can last until the last flight to Y
            e = B.var(0, 1 if k < k_last else 0, cost=pax * g)
            mu = B.var(0, 1, cost=mcoef)
            terms = {e: 1.0, mu: 1.0}
            if prev is not None:
                terms[prev] = -1.0
            ready = {}
            rc = _add(ready, dep_by(i, k - c), 1) + _add(ready, dep_by(i, k - c - 1), -1)
            const = 0.0
            for col, v in ready.items():
                terms[col] = terms.get(col, 0.0) - v
            const -= rc
            if (Y, k) in h:
                terms[h[Y, k]] = terms.get(h[Y, k], 0.0) + 1.0
            B.row(terms, const, lo=0)                 # e_k - e_{k-1} - ready_k + mu_k + h_k >= 0
            t2 = {mu: 1.0}
            for col, v in ready.items():
                t2[col] = t2.get(col, 0.0) - v
            B.row(t2, -rc, hi=0)                      # give up only when the group becomes ready
            prev = e

    if log:
        print(f"  TSN model: {len(B.lb):,} columns ({len(D):,} binary), {len(B.r_lo):,} rows, "
              f"{len(B.r_idx):,} nonzeros", flush=True)

    # warm start: departure slots of the real schedule or of a given one
    if hint is None and warm_start and inst.real_dep:
        hint = (inst.real_dep, inst.real_rotations)
    start_vals = {}
    if hint is not None:
        for (i, k), col in D.items():
            if i in hint[0]:
                kd = min(khi[i], max(klo[i], int(round(hint[0][i] / g))))
                start_vals[col] = 1.0 if k >= kd else 0.0

    def extract(val):
        dep = {i: g * (khi[i] - sum(int(round(val(D[i, k]))) for k in range(klo[i], khi[i]))) for i in F}
        return dep, rotations_from(inst, dep)

    run = _solve_cpsat if backend == "cpsat" else _solve_highs
    return run(B, start_vals, extract, time_limit, workers, log, on_improve)


def _solve_highs(B, start_vals, extract, time_limit, workers, log, on_improve) -> Solution:
    import highspy
    model = B.highs()
    model.setOptionValue("time_limit", float(time_limit))
    model.setOptionValue("threads", int(workers))
    model.setOptionValue("output_flag", bool(log))
    model.setOptionValue("mip_rel_gap", 1e-4)
    if start_vals:
        model.setSolution(len(start_vals), np.array(list(start_vals), dtype=np.int32),
                          np.array(list(start_vals.values())))
    t0 = time.time()
    if on_improve is not None:
        last = [-1e9]

        def cb(e):
            wall = time.time() - t0
            if wall - last[0] >= 30:
                last[0] = wall
                x = np.array(e.data_out.mip_solution)
                dep, rot = extract(lambda c: x[c])
                on_improve(dep, rot, e.data_out.objective_function_value, e.data_out.mip_dual_bound, wall)
        model.cbMipImprovingSolution.subscribe(cb)

    model.run()
    wall = time.time() - t0
    info = model.getInfo()
    bound = info.mip_dual_bound
    if info.primal_solution_status != 2:   # no feasible solution
        return Solution({}, [], model.modelStatusToString(model.getModelStatus()), float("nan"),
                        bound, float("nan"), wall)
    x = np.array(model.getSolution().col_value)
    dep, rotations = extract(lambda c: x[c])
    obj = info.objective_function_value
    name = "OPTIMAL" if model.getModelStatus() == highspy.HighsModelStatus.kOptimal else "FEASIBLE"
    gap = 0.0 if name == "OPTIMAL" else abs(obj - bound) / max(1.0, abs(obj))
    return Solution(dep, rotations, name, obj, bound, gap, wall)


def _solve_cpsat(B, start_vals, extract, time_limit, workers, log, on_improve) -> Solution:
    """Same linear model in CP-SAT (all variables are integer at an integer schedule:
    waiting/give-up flags are 0/1, shortfalls and counts are whole minutes / flights)."""
    from ortools.sat.python import cp_model
    SCALE = 100
    m = cp_model.CpModel()
    v = [m.NewIntVar(int(round(lb)), int(round(ub)), "") for lb, ub in zip(B.lb, B.ub)]
    for r in range(len(B.r_lo)):
        a, b = B.r_start[r], B.r_start[r + 1]
        coefs = [int(round(c)) for c in B.r_val[a:b]]
        expr = cp_model.LinearExpr.WeightedSum([v[c] for c in B.r_idx[a:b]], coefs)
        lo, hi = B.r_lo[r], B.r_hi[r]
        if lo > -math.inf and hi < math.inf:
            m.AddLinearConstraint(expr, int(math.ceil(lo - 1e-9)), int(math.floor(hi + 1e-9)))
        elif lo > -math.inf:
            m.Add(expr >= int(math.ceil(lo - 1e-9)))
        else:
            m.Add(expr <= int(math.floor(hi + 1e-9)))
    cost = [int(round(c * SCALE)) for c in B.cost]
    nz = [c for c in range(len(cost)) if cost[c]]
    m.Minimize(cp_model.LinearExpr.WeightedSum([v[c] for c in nz], [cost[c] for c in nz]))
    to_obj = lambda z: z / SCALE + B.offset

    if start_vals:
        # complete the hint: fix the hinted departure slots and let CP-SAT fill in the rest
        m2 = m.Clone()
        for c, x in start_vals.items():
            m2.Add(m2.GetIntVarFromProtoIndex(c) == int(x))
        s2 = cp_model.CpSolver()
        s2.parameters.max_time_in_seconds = 60.0
        s2.parameters.num_workers = int(workers)
        if s2.Solve(m2) in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            for c in range(len(v)):
                m.AddHint(v[c], s2.Value(v[c]))
            if log:
                print(f"  warm start accepted: objective {to_obj(s2.ObjectiveValue()):,.0f}", flush=True)
        else:
            for c, x in start_vals.items():
                m.AddHint(v[c], int(x))
            if log:
                print("  warm start not feasible on this grid; passed as a partial hint", flush=True)

    class Checkpoint(cp_model.CpSolverSolutionCallback):
        def __init__(self):
            super().__init__()
            self.last = -1e9

        def on_solution_callback(self):
            if self.WallTime() - self.last >= 30:
                self.last = self.WallTime()
                dep, rot = extract(lambda c: self.Value(v[c]))
                on_improve(dep, rot, to_obj(self.ObjectiveValue()), to_obj(self.BestObjectiveBound()),
                           self.WallTime())

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = int(workers)
    solver.parameters.log_search_progress = log
    status = solver.Solve(m, Checkpoint()) if on_improve else solver.Solve(m)
    name = solver.StatusName(status)
    bound = to_obj(solver.BestObjectiveBound())
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return Solution({}, [], name, float("nan"), bound, float("nan"), solver.WallTime())
    dep, rotations = extract(lambda c: solver.Value(v[c]))
    obj = to_obj(solver.ObjectiveValue())
    gap = 0.0 if status == cp_model.OPTIMAL else abs(obj - bound) / max(1.0, abs(obj))
    return Solution(dep, rotations, name, obj, bound, gap, solver.WallTime())


def rotations_from(inst: Instance, dep: Dict[str, int]) -> List[List[str]]:
    """Chain flights into aircraft: each departure takes an aircraft that is already ready at
    its airport (the one that has been waiting longest). Aircraft start where the flow says."""
    F = inst.flights
    ready = defaultdict(list)          # airport -> [(ready_minute, rotation index)]
    rotations: List[List[str]] = []
    for i in sorted(F, key=lambda i: (dep[i], i)):
        a = F[i].origin
        free = [p for p in ready[a] if p[0] <= dep[i]]
        if free:
            p = min(free)
            ready[a].remove(p)
            r = p[1]
        else:                          # nothing ready here: a new aircraft starts the day at a
            rotations.append([])
            r = len(rotations) - 1
        rotations[r].append(i)
        ready[F[i].dest].append((dep[i] + F[i].block + inst.tau[F[i].dest], r))
    return rotations
