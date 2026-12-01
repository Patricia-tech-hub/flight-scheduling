"""Ant colony optimisation (MAX-MIN ant system + local search) for the route-level model
with a fixed fleet K.

Same solution and scoring as scheduler/sa.py (a departure period per flight; exact
aircraft need and spacing from sa.State).

Pheromone tau[r, k, t] = how attractive it is for the k-th departure of route r to be in period t.
Each ant builds a whole day in time order while tracking aircraft:
  - it starts with Y0[a] aircraft at each airport (sum = K, Y0[a] <= N_a);
  - each route picks its next departure period with probability
        tau[r, t]^alpha * eta[r, t]^beta,
    where eta prefers a gap of at least L_r after the previous departure, without
    wasting room that later departures need;
  - a flight only leaves when an aircraft is on the ground at its origin; otherwise it
    waits a period. Landed aircraft are ready again p_r periods later (block + turnaround).
If a route's window closes with no aircraft on the ground, the flight leaves anyway on a
"borrowed" aircraft; such ants go through fix_fleet (the GA's fleet repair) and are
dropped if it cannot bring them back to K aircraft.
Each ant then gets a short hill climb (staying within K aircraft). The iteration-best
ant (every 5th iteration: the overall best) reinforces its periods; pheromone stays in
[tau_min, 1] and is reset when the search stagnates.

    python3 -m scheduler.aco --fleets 11,12,13,14 --seeds 3 --seconds 300
"""
from __future__ import annotations

import argparse
import random
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .ga import climb, fix_fleet, load
from .instance import ROOT
from .run import read_schedule
from .sa import State, setup


def start_fleet(s, base, K, rng):
    """Initial aircraft per airport: the best schedule's need, any extra aircraft
    (K above that need) spread at random within N_a."""
    y = base.copy()
    while y.sum() < K and (y < s.N).any():
        a = rng.choice([a for a in range(len(y)) if y[a] < s.N[a]])
        y[a] += 1
    return y


def construct(s, tau, y0, rng, alpha=1.0, beta=2.0, q0=0.98):
    """One ant: route-level departure periods built in time order with aircraft tracking.
    Returns {flight: period}."""
    routes = list(s.R)
    n = {r: len(s.flights_on[r]) for r in routes}
    o = {r: s.org[s.flights_on[r][0]] for r in routes}
    d = {r: s.dst[s.flights_on[r][0]] for r in routes}
    left = dict(n)
    placed = {r: [] for r in routes}
    avail = y0.astype(int).copy()
    ready = np.zeros((len(s.airports), s.T + 60), dtype=int)

    def pick(r, last, band=6):
        """Next departure period of route r. Candidate list: periods within `band` of the
        pheromone peak for this departure or of the spacing target, not before `last`."""
        v = s.R[r]
        lo, hi, L, m = v["t_lo"], v["t_hi"], v["L"], left[r]
        ph_k = tau[r][n[r] - m]
        if last is None:
            first = lo
            late = lo + max(0, (hi - lo) - (n[r] - 1) * L)    # free room before the first flight
            target = lo
        else:
            first = last
            late = last + max(1, (hi - last) / m)              # even spread of what is left; later wastes room
            target = last + min(L, late - last)
        peak = int(ph_k[: hi + 1].argmax())
        ts = np.unique(np.concatenate([np.arange(peak - band, peak + band + 1),
                                       np.arange(int(target) - band, int(target) + band + 1)]))
        ts = ts[(ts >= first) & (ts <= hi)]
        if ts.size == 0:
            ts = np.array([max(first, min(hi, peak))])
        gap = ts - (last if last is not None else lo - L)
        pen = np.maximum(0, L - gap) + np.maximum(0, ts - late)
        ph = ph_k[ts].copy()
        ph[0] = max(ph[0], ph_k[: ts[0] + 1].max())            # running late: a peak already passed means "go now"
        if rng.random() < q0:                                   # exploit: follow the strongest trail
            return int(ts[ph.argmax()])
        w = ph ** alpha * (1.0 / (1.0 + pen)) ** beta           # explore: trail x heuristic
        return int(rng.choices(ts, weights=w)[0])

    nxt = {r: pick(r, None) for r in routes}
    for t in range(s.T + 1):
        avail += ready[:, t]
        moved = True
        while moved:
            moved = False
            due = [r for r in routes if left[r] and nxt[r] <= t]
            rng.shuffle(due)
            due.sort(key=lambda r: s.R[r]["t_hi"] - t)         # routes closest to their deadline first
            for r in due:
                if avail[o[r]] <= 0 and t + 1 <= s.R[r]["t_hi"]:
                    nxt[r] = t + 1                              # wait for an aircraft
                    continue
                # an aircraft is there, or the window closes: leave anyway (borrowed aircraft, repaired later)
                avail[o[r]] = max(0, avail[o[r]] - 1)          # a borrowed aircraft adds one, it is not a debt
                ready[d[r], t + s.R[r]["p"]] += 1
                placed[r].append(t)
                left[r] -= 1
                if left[r]:
                    nxt[r] = pick(r, t)
                    moved = moved or nxt[r] <= t
        if not any(left.values()):
            break
    return {i: tt for r in routes for i, tt in zip(s.flights_on[r], sorted(placed[r]))}


def colony(K, seed, seconds, start, ants=10, ls=1500, rho=0.1, tau_min=0.02, alpha=1.0, beta=2.0,
           q0=0.98, stagnate=60, day="M1"):
    inst, idx = setup(day=day)
    rng = random.Random(seed)
    s = State(inst, idx, start)
    routes = list(s.R)
    W = s.T + 60

    def deposit(tau, periods, amount):
        for r in routes:
            for k, t in enumerate(sorted(periods[i] for i in s.flights_on[r])):
                tau[r][k, t] += amount
                tau[r][k, max(0, t - 1)] += amount / 2            # a little credit to neighbours
                tau[r][k, min(W - 1, t + 1)] += amount / 2
            np.clip(tau[r], tau_min, 1.0, out=tau[r])

    def fresh():
        tau = {r: np.full((len(s.flights_on[r]), W), 0.5) for r in routes}
        deposit(tau, best[1], 0.3)
        return tau

    if s.excess(K) == 0:
        best = (s.spacing(), dict(s.t), s.need.copy())
    else:                                                       # start does not fit: seed from start anyway
        best = (np.inf, dict(s.t), np.minimum(s.need, s.N))
    tau = fresh()

    t0 = time.time()
    it = built = failed = resets = since = 0
    trace = []
    while time.time() - t0 < seconds:
        it += 1
        it_best = None
        for _ in range(ants):
            y0 = start_fleet(s, best[2].copy(), K, rng)
            per = construct(s, tau, y0, rng, alpha, beta, q0)
            load(s, per)
            if s.excess(K) > 0 and not fix_fleet(s, K, 1000.0):
                failed += 1
                continue
            built += 1
            climb(s, K, 0.0, ls, rng, feasible_only=True)
            sp = s.spacing()
            if it_best is None or sp < it_best[0]:
                it_best = (sp, dict(s.t), s.need.copy())
        for r in routes:
            tau[r] *= 1 - rho
        if it_best is not None and it_best[0] < best[0]:
            best, since = it_best, 0
            trace.append((round(time.time() - t0, 1), best[0]))
        else:
            since += 1
        src = best if (it % 5 == 0 or it_best is None) else it_best
        if src[0] < np.inf:
            deposit(tau, src[1], rho)
        if since >= stagnate:                                   # MMAS restart
            tau, since = fresh(), 0
            resets += 1
    return dict(K=K, seed=seed, best_spacing=best[0], seconds=seconds, ants=ants, iterations=it,
                ants_built=built, pct_ants_unrepaired=round(100 * failed / max(1, built + failed), 1),
                resets=resets, trace=trace, schedule=best[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fleets", default="11,12,13,14")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=300, help="per run")
    ap.add_argument("--start", default="mip-fleet", help="'mip-fleet' or a schedule.csv")
    ap.add_argument("--ants", type=int, default=10)
    ap.add_argument("--ls", type=int, default=1500, help="hill-climb moves per ant")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "aco")
    a = ap.parse_args()

    inst, idx = setup()
    path = ROOT / "results/route_model/schedule.csv" if a.start == "mip-fleet" else Path(a.start)
    dep, _ = read_schedule(path)
    start = {i: (m - idx["base"]) // 5 for i, m in dep.items()}

    jobs = [(int(K), seed, a.seconds, start, a.ants, a.ls) for K in a.fleets.split(",") for seed in range(a.seeds)]
    with ProcessPoolExecutor(min(a.workers, len(jobs))) as ex:
        res = list(ex.map(colony, *zip(*jobs)))

    import pandas as pd
    out = a.out / f"{int(a.seconds)}s"
    out.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([{k: v for k, v in r.items() if k not in ("trace", "schedule")} for r in res])
    df.to_csv(out / "runs.csv", index=False)
    print(df.to_string(index=False))
    for r in res:
        print(f"K={r['K']} seed={r['seed']} improvements (sec, spacing): {r['trace'][-6:]}")
    print(f"wrote {out / 'runs.csv'}")


if __name__ == "__main__":
    main()
