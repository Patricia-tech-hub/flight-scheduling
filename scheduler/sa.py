"""Simulated annealing for the route-level model with a fixed fleet K.

Solution: a departure period for every flight. Everything else is computed exactly:
  - aircraft needed at airport a = largest shortfall of the running count
    (aircraft ready after landing + turnaround, minus departures) over the day;
  - spacing = sum over routes of max(0, L_r - gap) between consecutive departures,
    which equals the MIP's sum of e[r,t].

Two ways to treat the fleet limit (sum_a needed_a <= K and needed_a <= N_a):
  hard: any move that breaks it is rejected; the search starts from a feasible schedule
  soft: objective = spacing + M * (aircraft over the limit); may start anywhere

    python3 -m scheduler.sa --mode hard --fleets 11,12,13 --seeds 3 --seconds 30
    python3 -m scheduler.sa --mode soft --fleets 11,12,13 --seeds 3 --seconds 30
"""
from __future__ import annotations

import argparse
import math
import random
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from .instance import ROOT, Settings, load_instance
from .model_route import build
from .run import read_schedule


def setup(omega=30, grid=5, day="M1"):
    """Instance for one day (a folder in data/instances/), turnaround omega everywhere."""
    inst = load_instance(None, Settings(grid=grid, hub_cap=None), day_dir=ROOT / "data/instances" / day)
    inst = replace(inst, tau={k: omega for k in inst.tau})
    _, idx = build(inst, omega, grid)
    return inst, idx


class State:
    """Departure periods + incremental bookkeeping for fleet need and spacing."""

    def __init__(self, inst, idx, periods):
        self.F = list(inst.flights)
        self.R = idx["R"]
        self.T = idx["T"]
        self.airports = list(inst.airports)
        self.N = np.array([inst.start[a] for a in self.airports])
        ai = {a: k for k, a in enumerate(self.airports)}
        self.route_of = {i: (inst.flights[i].origin, inst.flights[i].dest) for i in self.F}
        self.org = {i: ai[inst.flights[i].origin] for i in self.F}
        self.dst = {i: ai[inst.flights[i].dest] for i in self.F}
        self.p = {i: self.R[self.route_of[i]]["p"] for i in self.F}
        self.flights_on = {r: [i for i in self.F if self.route_of[i] == r] for r in self.R}
        self.t = dict(periods)
        self.net = np.zeros((len(self.airports), self.T + 1), dtype=np.int64)
        for i in self.F:
            self._add(i, +1)
        self.need = np.array([self._need(a) for a in range(len(self.airports))])
        self.sp = {r: self._route_spacing(r) for r in self.R}

    def _add(self, i, sign):
        t = self.t[i]
        self.net[self.org[i], t] -= sign
        self.net[self.dst[i], t + self.p[i]] += sign

    def _need(self, a):
        return max(0, -int(np.cumsum(self.net[a]).min()))

    def _route_spacing(self, r):
        L = self.R[r]["L"]
        ts = sorted(self.t[i] for i in self.flights_on[r])
        return sum(max(0, L - (b - a)) for a, b in zip(ts, ts[1:]))

    def spacing(self):
        return sum(self.sp.values())

    def fleet(self):
        return int(self.need.sum())

    def excess(self, K):
        return int(np.maximum(0, self.need - self.N).sum()) + max(0, self.fleet() - K)

    def move(self, changes):
        """Apply {flight: new period}; return an undo record."""
        undo = {i: self.t[i] for i in changes}
        old_need, old_sp = self.need.copy(), {}
        touched_a, touched_r = set(), set()
        for i, nt in changes.items():
            self._add(i, -1)
            self.t[i] = nt
            self._add(i, +1)
            touched_a |= {self.org[i], self.dst[i]}
            touched_r.add(self.route_of[i])
        for a in touched_a:
            self.need[a] = self._need(a)
        for r in touched_r:
            old_sp[r] = self.sp[r]
            self.sp[r] = self._route_spacing(r)
        return undo, old_need, old_sp

    def revert(self, rec):
        undo, old_need, old_sp = rec
        for i, ot in undo.items():
            self._add(i, -1)
            self.t[i] = ot
            self._add(i, +1)
        self.need = old_need
        self.sp.update(old_sp)


def even_start(idx, inst):
    """Every route perfectly spaced (spacing 0); ignores aircraft."""
    per = {}
    for r, fids in idx["routes"].items():
        v = idx["R"][r]
        span = v["t_hi"] - v["t_lo"]
        step = span / max(1, len(fids) - 1) if len(fids) > 1 else 0
        for k, i in enumerate(fids):
            per[i] = v["t_lo"] + int(round(k * step)) if len(fids) > 1 else (v["t_lo"] + v["t_hi"]) // 2
    return per


def anneal(K, mode, seed, seconds, start, M=100.0, T0=20.0, T1=0.05, day="M1"):
    inst, idx = setup(day=day)
    rng = random.Random(seed)
    s = State(inst, idx, start)
    cost = (lambda: s.spacing()) if mode == "hard" else (lambda: s.spacing() + M * s.excess(K))
    if mode == "hard" and s.excess(K) > 0:
        return dict(mode=mode, K=K, seed=seed, status="start infeasible for hard limit")
    cur = cost()
    best = (s.spacing(), dict(s.t)) if s.excess(K) == 0 else (math.inf, None)
    F, R = s.F, s.R
    tried = accepted = rejected_fleet = 0
    trace = []
    t0 = time.time()
    while True:
        el = time.time() - t0
        if el >= seconds:
            break
        temp = T0 * (T1 / T0) ** (el / seconds)
        # move: shift one flight (80%) or a whole route (20%)
        if rng.random() < 0.8:
            i = rng.choice(F)
            v = R[s.route_of[i]]
            nt = s.t[i] + rng.choice([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6])
            if not v["t_lo"] <= nt <= v["t_hi"]:
                continue
            changes = {i: nt}
        else:
            r = rng.choice(list(R))
            v, d = R[r], rng.choice([-3, -2, -1, 1, 2, 3])
            changes = {i: s.t[i] + d for i in s.flights_on[r]}
            if not all(v["t_lo"] <= nt <= v["t_hi"] for nt in changes.values()):
                continue
        tried += 1
        rec = s.move(changes)
        if mode == "hard" and s.excess(K) > 0:
            s.revert(rec)
            rejected_fleet += 1
            continue
        new = cost()
        if new <= cur or rng.random() < math.exp((cur - new) / temp):
            cur = new
            accepted += 1
            if s.excess(K) == 0 and s.spacing() < best[0]:
                best = (s.spacing(), dict(s.t))
                trace.append((round(el, 1), best[0]))
        else:
            s.revert(rec)
    return dict(mode=mode, K=K, seed=seed, status="ok", best_spacing=best[0],
                seconds=seconds, moves_tried=tried, accepted=accepted,
                rejected_by_fleet_limit=rejected_fleet,
                pct_rejected_by_fleet=round(100 * rejected_fleet / max(1, tried), 1),
                trace=trace, schedule=best[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["hard", "soft"], default="hard")
    ap.add_argument("--fleets", default="11,12,13")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=30, help="per run")
    ap.add_argument("--start", default="mip-fleet",
                    help="'mip-fleet' = the fleet-only MIP schedule (11 aircraft, spacing 853), "
                         "'even' = every route perfectly spaced (needs too many aircraft), or a schedule.csv")
    ap.add_argument("--M", type=float, default=1000.0, help="soft mode: penalty per aircraft over the limit")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "sa")
    a = ap.parse_args()

    inst, idx = setup()
    base = idx["base"]
    if a.start == "even":
        start = even_start(idx, inst)
    else:
        path = ROOT / "results/route_model/schedule.csv" if a.start == "mip-fleet" else Path(a.start)
        dep, _ = read_schedule(path)
        start = {i: (m - base) // 5 for i, m in dep.items()}
    s0 = State(inst, idx, start)
    print(f"start: fleet needed {s0.fleet()} (per airport {dict(zip(s0.airports, s0.need.tolist()))}), "
          f"spacing {s0.spacing()}", flush=True)

    jobs = [(int(K), a.mode, seed, a.seconds, start, a.M) for K in a.fleets.split(",") for seed in range(a.seeds)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(anneal, *zip(*jobs)))

    import pandas as pd
    tag = a.start if a.start in ("even", "mip-fleet") else "custom"
    out = a.out / (f"{a.mode}_{tag}" + (f"_M{a.M:g}" if a.mode == "soft" else ""))
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("trace", "schedule")} for r in res])
    df.to_csv(out / "runs.csv", index=False)
    print(df.drop(columns=["status"]).to_string(index=False))
    for r in res:
        if r.get("trace"):
            print(f"K={r['K']} seed={r['seed']} improvements (sec, spacing): {r['trace'][-6:]}")
    print(f"wrote {out / 'runs.csv'}")


if __name__ == "__main__":
    main()
