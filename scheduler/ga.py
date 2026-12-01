"""Memetic genetic algorithm for the route-level model with a fixed fleet K.

Same solution and scoring as scheduler/sa.py (a departure period per flight; exact
aircraft need and spacing from sa.State). Per generation step (steady state):
  1. pick two parents by tournament;
  2. route-wise crossover: each route's whole timetable comes from parent A or B;
  3. mutation: a few random SA moves;
  4. repair: a crossover child almost never fits in K aircraft, so fix_fleet shifts
     flights at the airport/time where aircraft run short until it fits (or gives up),
     then a short hill climb on spacing that stays within K aircraft;
  5. the child replaces the worst member if it is better and not a duplicate.
Only children that fit in K aircraft count as solutions.

    python3 -m scheduler.ga --fleets 11,12,13 --seeds 3 --seconds 60
    python3 -m scheduler.ga --mode soft --M 300,1000 --fleets 11 --seeds 4 --seconds 600
"""
from __future__ import annotations

import argparse
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .instance import ROOT
from .run import read_schedule
from .sa import State, setup

SHIFTS = [-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]


def load(s: State, periods):
    """Reuse a State's static data for a new schedule."""
    s.t = dict(periods)
    s.net[:] = 0
    for i in s.F:
        s._add(i, +1)
    s.need = np.array([s._need(a) for a in range(len(s.airports))])
    s.sp = {r: s._route_spacing(r) for r in s.R}


def propose(s: State, rng):
    """One SA move: shift a flight (80%) or a whole route (20%); None if out of window."""
    if rng.random() < 0.8:
        i = rng.choice(s.F)
        v = s.R[s.route_of[i]]
        nt = s.t[i] + rng.choice(SHIFTS)
        return {i: nt} if v["t_lo"] <= nt <= v["t_hi"] else None
    r = rng.choice(list(s.R))
    v, d = s.R[r], rng.choice([-3, -2, -1, 1, 2, 3])
    ch = {i: s.t[i] + d for i in s.flights_on[r]}
    return ch if all(v["t_lo"] <= nt <= v["t_hi"] for nt in ch.values()) else None


def score(s, K, M):
    return s.spacing() + M * s.excess(K)


def climb(s, K, M, steps, rng, feasible_only=False):
    """Hill climb (equal moves accepted). feasible_only: never leave the K-aircraft region."""
    cur = score(s, K, M)
    for _ in range(steps):
        ch = propose(s, rng)
        if ch is None:
            continue
        rec = s.move(ch)
        new = score(s, K, M)
        if (feasible_only and s.excess(K) > 0) or new > cur:
            s.revert(rec)
        else:
            cur = new
    return cur


def fix_fleet(s, K, M, max_iter=40, reach=12):
    """Greedy fleet repair. At each airport, find the moment it is shortest of aircraft
    (lowest running count); try delaying a departure from just before that moment to just
    after it, or moving an arrival forward to land before it. Apply the best move; repeat."""
    for _ in range(max_iter):
        if s.excess(K) == 0:
            return True
        cur, best = score(s, K, M), None
        for a in range(len(s.airports)):
            if s.need[a] == 0:
                continue
            tmin = int(np.cumsum(s.net[a]).argmin())
            cands = []
            for i in s.F:
                v = s.R[s.route_of[i]]
                if s.org[i] == a and tmin - reach <= s.t[i] <= tmin:
                    cands += [{i: nt} for nt in range(tmin + 1, tmin + 7) if nt <= v["t_hi"]]
                if s.dst[i] == a and tmin < s.t[i] + s.p[i] <= tmin + reach:
                    cands += [{i: nt} for nt in range(tmin - s.p[i] - 5, tmin - s.p[i] + 1) if nt >= v["t_lo"]]
            for ch in cands:
                rec = s.move(ch)
                f = score(s, K, M)
                s.revert(rec)
                if f < cur and (best is None or f < best[0]):
                    best = (f, ch)
        if best is None:
            return False
        s.move(best[1])
    return s.excess(K) == 0


def evolve(K, seed, seconds, start, pop=40, M=1000.0, mut=3, repair=400, tour=3, mode="hard", day="M1"):
    inst, idx = setup(day=day)
    rng = random.Random(seed)
    s = State(inst, idx, start)
    routes = list(s.R)

    # initial population: the start schedule plus random walks inside the K-aircraft region
    P = []
    for k in range(pop):
        load(s, start)
        if k:
            for _ in range(rng.randint(200, 2000)):
                ch = propose(s, rng)
                if ch is None:
                    continue
                rec = s.move(ch)
                if s.excess(K) > 0:
                    s.revert(rec)
        P.append((score(s, K, M), dict(s.t), s.excess(K)))
    feas = [(f, t) for f, t, e in P if e == 0]
    best = min(feas, key=lambda x: x[0]) if feas else (np.inf, None)

    t0 = time.time()
    children = fit_after_cross = fixed = replaced = 0
    trace = []
    while time.time() - t0 < seconds:
        pa = min(rng.sample(P, tour), key=lambda x: x[0])[1]
        pb = min(rng.sample(P, tour), key=lambda x: x[0])[1]
        child = {}
        for r in routes:
            src = pa if rng.random() < 0.5 else pb
            for i in s.flights_on[r]:
                child[i] = src[i]
        load(s, child)
        children += 1
        if s.excess(K) == 0:
            fit_after_cross += 1
        for _ in range(mut):
            ch = propose(s, rng)
            if ch is not None:
                s.move(ch)
        if mode == "hard":
            if not fix_fleet(s, K, M):
                continue
            fixed += 1
            f = climb(s, K, M, repair, rng, feasible_only=True)
        else:  # soft: repair as far as it gets; over-limit children may still enter, penalised by M per aircraft
            fix_fleet(s, K, M)
            f = climb(s, K, M, repair, rng)
            fixed += s.excess(K) == 0
        if s.excess(K) == 0 and s.spacing() < best[0]:
            best = (s.spacing(), dict(s.t))
            trace.append((round(time.time() - t0, 1), best[0]))
        worst = max(range(pop), key=lambda k: P[k][0])
        if f < P[worst][0] and all(f != g or s.t != t for g, t, _ in P):
            P[worst] = (f, dict(s.t), s.excess(K))
            replaced += 1
    return dict(mode=mode, M=M, K=K, seed=seed, best_spacing=best[0], seconds=seconds, pop=pop,
                children=children, pct_fit_after_crossover=round(100 * fit_after_cross / max(1, children), 1),
                pct_repaired=round(100 * fixed / max(1, children), 1),
                replaced=replaced, pop_best=min(f for f, _, _ in P), pop_mean=round(np.mean([f for f, _, _ in P]), 1),
                pop_pct_within_K=round(100 * np.mean([e == 0 for _, _, e in P]), 1),
                trace=trace, schedule=best[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fleets", default="11,12,13")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=60, help="per run")
    ap.add_argument("--start", default="mip-fleet", help="'mip-fleet' or a schedule.csv")
    ap.add_argument("--pop", type=int, default=40)
    ap.add_argument("--repair", type=int, default=400, help="hill-climb moves per child")
    ap.add_argument("--mode", choices=["hard", "soft"], default="hard")
    ap.add_argument("--M", default="1000", help="penalty per aircraft over the limit; comma list allowed")
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "ga")
    a = ap.parse_args()

    inst, idx = setup()
    path = ROOT / "results/route_model/schedule.csv" if a.start == "mip-fleet" else Path(a.start)
    dep, _ = read_schedule(path)
    start = {i: (m - idx["base"]) // 5 for i, m in dep.items()}

    jobs = [(int(K), seed, a.seconds, start, a.pop, float(M), 3, a.repair, 3, a.mode)
            for M in a.M.split(",") for K in a.fleets.split(",") for seed in range(a.seeds)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(evolve, *zip(*jobs)))

    import pandas as pd
    out = a.out / (f"{int(a.seconds)}s" + ("" if a.mode == "hard" else f"_soft_M{a.M.replace(',', '-')}"))
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("trace", "schedule")} for r in res])
    df.to_csv(out / "runs.csv", index=False)
    print(df.to_string(index=False))
    for r in res:
        print(f"M={r['M']:g} K={r['K']} seed={r['seed']} improvements (sec, spacing): {r['trace'][-6:]}")
    print(f"wrote {out / 'runs.csv'}")


if __name__ == "__main__":
    main()
