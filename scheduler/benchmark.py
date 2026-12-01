"""Benchmark SA, GA and ACO over several days and fleet sizes.

For each day (a folder in data/instances/):
  1. fleet-only MIP (min aircraft, no spacing term): gives the day's minimum fleet K*
     and a schedule that fits in K* aircraft, which every heuristic starts from;
  2. for K = K*+offset (default offsets 0,1,2,3), run each heuristic with every seed
     for the same time (hard fleet limit for all three).
No spacing MIP: each heuristic is scored against the best spacing any run found for
that day and K ("best known").

    python3 -m scheduler.benchmark --stage1-only                      # K* per day only
    python3 -m scheduler.benchmark --seconds 300 --seeds 3 --workers 12

Results go to results/benchmark/<seconds>s/:
  fleet_min.csv  K* per day          runs.csv     one row per run (written as runs finish;
  summary.csv    per day, K, method                a rerun skips runs already in it)
  start_<day>.csv the K* start schedule   schedules/  best schedule per day, K, method
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from .instance import ROOT
from .model_route import build, solve_point
from .model_tsn import rotations_from
from .run import read_schedule, write_schedule
from .sa import State, anneal, setup

DAYS = "M1,M3,D0901,D0903,D0905,D0906,D0907"
LABEL = {"M1": "Tue 09-02", "M3": "Tue 09-16", "D0901": "Mon 09-01 (Labor Day)",
         "D0903": "Wed 09-03", "D0905": "Fri 09-05", "D0906": "Sat 09-06", "D0907": "Sun 09-07"}
KEYS = ["day", "K", "method", "seed"]


def fleet_min(day, time_limit, out):
    """Stage 1 for one day: min aircraft. Returns (summary row, start periods)."""
    inst, _ = setup(day=day)
    B, idx = build(inst, 30, 5)
    row, sched, _ = solve_point(inst, idx, B.highs(), 1.0, 0.0, time_limit, False, None, 5)
    if sched is None:
        raise RuntimeError(f"{day}: fleet-only MIP found no schedule ({row['status']})")
    dep, rotations = sched
    write_schedule(inst, dep, rotations, out / f"start_{day}.csv")
    start = {i: (m - idx["base"]) // 5 for i, m in dep.items()}
    s = State(inst, idx, start)
    return dict(day=day, label=LABEL.get(day, day), flights=len(inst.flights),
                real_fleet=len(inst.real_rotations), K_min=row["fleet"],
                K_min_proven=row["status"] == "Optimal", start_spacing=s.spacing(),
                seconds=row["seconds"]), start


def run_one(method, day, K, seed, seconds, start):
    """One heuristic run; the result is re-scored from scratch as a check."""
    t0 = time.time()
    if method == "SA":
        r = anneal(K, "hard", seed, seconds, start, day=day)
    elif method == "GA":
        from .ga import evolve
        r = evolve(K, seed, seconds, start, day=day)
    else:
        from .aco import colony
        r = colony(K, seed, seconds, start, day=day)
    inst, idx = setup(day=day)
    s = State(inst, idx, r["schedule"])
    assert s.excess(K) == 0 and s.spacing() == r["best_spacing"], (method, day, K, seed)
    return dict(day=day, K=K, method=method, seed=seed, best_spacing=int(r["best_spacing"]),
                fleet_used=s.fleet(), seconds=round(time.time() - t0, 1),
                first_found=r["trace"][0][0] if r["trace"] else 0.0,
                last_improved=r["trace"][-1][0] if r["trace"] else 0.0), r["schedule"]


def summarize(runs, fm):
    g = runs.groupby(["day", "K", "method"]).best_spacing
    sm = pd.DataFrame(dict(best=g.min(), median=g.median(), worst=g.max(), seeds=g.size())).reset_index()
    sm["best_known"] = sm.groupby(["day", "K"]).best.transform("min")
    sm["gap"] = sm.best - sm.best_known
    sm["gap_pct"] = np.where(sm.best_known > 0, (100 * sm.gap / sm.best_known.clip(lower=1)).round(1), np.nan)
    sm["rank"] = sm.groupby(["day", "K"]).best.rank(method="min").astype(int)
    sm = sm.merge(fm[["day", "K_min"]], on="day")
    sm.insert(2, "K_offset", sm.K - sm.K_min)
    return sm.drop(columns="K_min")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--days", default=DAYS)
    ap.add_argument("--offsets", default="0,1,2,3", help="fleet sizes K = K* + offset")
    ap.add_argument("--methods", default="SA,GA,ACO")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--seconds", type=float, default=300, help="per heuristic run")
    ap.add_argument("--stage1-limit", type=float, default=300, help="fleet-only MIP time limit per day")
    ap.add_argument("--stage1-only", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()

    days = a.days.split(",")
    out = a.out or ROOT / "results" / "benchmark" / f"{int(a.seconds)}s"
    (out / "schedules").mkdir(parents=True, exist_ok=True)

    # stage 1: K* and start schedule per day (reused if already computed)
    fm_path, rows, starts = out / "fleet_min.csv", [], {}
    old = pd.read_csv(fm_path).set_index("day") if fm_path.exists() else None
    for d in days:
        inst, idx = setup(day=d)
        if old is not None and d in old.index and (out / f"start_{d}.csv").exists():
            dep, _ = read_schedule(out / f"start_{d}.csv")
            starts[d] = {i: (m - idx["base"]) // 5 for i, m in dep.items()}
            rows.append(old.loc[d].to_dict() | {"day": d})
            continue
        row, starts[d] = fleet_min(d, a.stage1_limit, out)
        rows.append(row)
        print(f"[stage 1] {d} ({row['label']}): {row['flights']} flights, K* = {row['K_min']}"
              f"{'' if row['K_min_proven'] else ' (NOT proven)'}, real fleet {row['real_fleet']}, "
              f"start spacing {row['start_spacing']}, {row['seconds']}s", flush=True)
    fm = pd.DataFrame(rows)[["day", "label", "flights", "real_fleet", "K_min", "K_min_proven",
                             "start_spacing", "seconds"]]
    fm.to_csv(fm_path, index=False)
    print("\n" + fm.to_string(index=False), flush=True)
    if a.stage1_only:
        return

    # stage 2: heuristics
    kmin = dict(zip(fm.day, fm.K_min))
    jobs = [(m, d, int(kmin[d]) + int(o), seed) for d in days for o in a.offsets.split(",")
            for m in a.methods.split(",") for seed in range(a.seeds)]
    runs_path = out / "runs.csv"
    done = pd.read_csv(runs_path) if runs_path.exists() else pd.DataFrame(columns=KEYS)
    have = set(map(tuple, done[KEYS].astype(str).values))
    todo = [j for j in jobs if tuple(map(str, j)) not in have]
    print(f"\n{len(jobs)} runs, {len(jobs) - len(todo)} already done, {len(todo)} to go "
          f"(~{np.ceil(len(todo) / a.workers) * a.seconds / 60:.0f} min on {a.workers} workers)", flush=True)

    results = [done] if len(done) else []
    with ProcessPoolExecutor(a.workers) as ex:
        fut = {ex.submit(run_one, *j, a.seconds, starts[j[1]]): j for j in todo}
        for n, f in enumerate(as_completed(fut), 1):
            row, sched = f.result()
            pd.DataFrame([row]).to_csv(runs_path, mode="a", header=not runs_path.exists(), index=False)
            results.append(pd.DataFrame([row]))
            print(f"[{n}/{len(todo)}] {row['day']} K={row['K']} {row['method']} seed {row['seed']}: "
                  f"spacing {row['best_spacing']}", flush=True)
            # keep the best schedule per day, K, method
            allr = pd.concat(results)
            same = allr[(allr.day == row["day"]) & (allr.K == row["K"]) & (allr.method == row["method"])]
            if row["best_spacing"] <= same.best_spacing.min():
                inst, idx = setup(day=row["day"])
                dep = {i: idx["base"] + 5 * t for i, t in sched.items()}
                write_schedule(inst, dep, rotations_from(inst, dep),
                               out / "schedules" / f"{row['day']}_K{row['K']}_{row['method']}.csv")

    runs = pd.read_csv(runs_path)
    sm = summarize(runs, fm)
    sm.to_csv(out / "summary.csv", index=False)
    print("\n" + sm.to_string(index=False))
    wide = sm.pivot_table(index=["day", "K"], columns="method", values="best").astype(int)
    print("\nbest spacing per day and fleet size:\n" + wide.to_string())
    print("\nper method: wins (ties count), mean rank, mean gap to best known")
    print(sm.groupby("method").agg(wins=("rank", lambda r: int((r == 1).sum())), mean_rank=("rank", "mean"),
                                   mean_gap=("gap", "mean")).round(2).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
