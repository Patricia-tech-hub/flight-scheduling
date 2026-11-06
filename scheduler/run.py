"""Solve one day and compare with the real Hawaiian schedule.

    python3 -m scheduler.run                                  # all 5 airports, 60 s
    python3 -m scheduler.run --airports HNL,OGG,KOA --time-limit 120
    python3 -m scheduler.run --lam-s 10 --penalty 360 --no-hub-cap
    python3 -m scheduler.run --max-aircraft 13 --time-limit 10800 --out results/fleet13 \\
        --hint results/fleet14/schedule.csv
    python3 -m scheduler.run --model tsn --grid 10 --time-limit 600   # time-space network MIP (HiGHS)
    python3 -m scheduler.run --model tsn-cpsat --hint results/fleet12/schedule.csv   # same model, CP-SAT
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from .evaluate import evaluate
from .instance import ROOT, Settings, load_instance


def hhmm(m: int) -> str:
    return f"{m // 60:02d}:{m % 60:02d}"


def to_min(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def read_schedule(path: Path):
    """dep times + rotations from a schedule.csv written by this script."""
    df = pd.read_csv(path)
    dep = {r.flight: to_min(r.dep) for r in df.itertuples()}
    df = df.assign(dep_min=df.dep.map(to_min)).sort_values(["aircraft", "dep_min"])
    rotations = [list(g.flight) for _, g in df.groupby("aircraft")]
    return dep, rotations


def write_schedule(inst, dep, rotations, path: Path) -> None:
    plane = {i: n + 1 for n, rot in enumerate(rotations) for i in rot}
    sched = pd.DataFrame([dict(flight=i, origin=f.origin, dest=f.dest, dep=hhmm(dep[i]),
                               arr=hhmm(dep[i] + f.block), aircraft=plane[i],
                               real_dep=hhmm(inst.real_dep[i]) if i in inst.real_dep else "")
                          for i, f in inst.flights.items()])
    sched.sort_values(["aircraft", "dep"]).to_csv(path, index=False)


def main() -> None:
    d = Settings()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["cpsat", "tsn", "tsn-cpsat"], default="cpsat",
                    help="cpsat = model.py; tsn = time-space network (model_tsn.py) solved by HiGHS; "
                         "tsn-cpsat = the same network model solved by CP-SAT")
    ap.add_argument("--airports", default="all", help="'all' or e.g. HNL,OGG,KOA")
    ap.add_argument("--time-limit", type=float, default=60, help="solver seconds")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--grid", type=int, default=d.grid, help="departure time step (min)")
    ap.add_argument("--lam-a", type=float, default=d.lam_a, help="weight per aircraft")
    ap.add_argument("--lam-s", type=float, default=d.lam_s, help="weight per minute of spacing shortfall")
    ap.add_argument("--penalty", type=float, default=d.penalty, help="pax-min per missed connection")
    ap.add_argument("--mct", type=int, default=d.mct, help="minimum connection time (min)")
    ap.add_argument("--fix-aircraft", type=int, default=None, help="use exactly this many aircraft")
    ap.add_argument("--max-aircraft", type=int, default=None, help="use at most this many aircraft")
    ap.add_argument("--no-hub-cap", action="store_true", help="drop the HNL 4-per-15-min limit")
    ap.add_argument("--no-warm-start", action="store_true")
    ap.add_argument("--hint", type=Path, default=None,
                    help="start from this schedule.csv instead of the real schedule")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default results/<instance>)")
    ap.add_argument("--log", action="store_true", help="show solver progress")
    a = ap.parse_args()

    settings = Settings(grid=a.grid, lam_a=a.lam_a, lam_s=a.lam_s, penalty=a.penalty, mct=a.mct,
                        hub_cap=None if a.no_hub_cap else d.hub_cap,
                        fix_aircraft=a.fix_aircraft, max_aircraft=a.max_aircraft)
    airports = None if a.airports == "all" else [x.strip().upper() for x in a.airports.split(",")]
    inst = load_instance(airports, settings)
    print(f"[{inst.name}] {len(inst.flights)} flights, {sum(inst.start.values())} aircraft available, "
          f"{sum(inst.demand.values()):.0f} connecting pax/day in {len(inst.demand)} markets", flush=True)

    out = a.out if a.out else ROOT / "results" / inst.name
    if not out.is_absolute():
        out = ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    real = evaluate(inst, inst.real_dep, inst.real_rotations)
    meta = dict(instance=inst.name, model=a.model, settings=vars(settings), time_limit=a.time_limit,
                hint=str(a.hint) if a.hint else None)

    # save the best schedule so far while the solver runs
    def checkpoint(dep, rotations, obj, bound, wall):
        write_schedule(inst, dep, rotations, out / "schedule.csv")
        opt = evaluate(inst, dep, rotations)
        (out / "kpis.json").write_text(json.dumps(dict(
            meta, solver=dict(status="RUNNING", objective=obj, bound=bound, wall_time=wall),
            optimized=opt, real=real), indent=1))
        with open(out / "progress.csv", "a") as fh:
            fh.write(f"{time.strftime('%H:%M:%S')},{wall:.0f},{opt['aircraft']},{obj:.1f},"
                     f"{bound:.1f},{opt['avg_wait_min']},{opt['missed_pax']}\n")
        print(f"  {wall:7.0f}s  aircraft {opt['aircraft']}  objective {obj:,.0f}  "
              f"avg wait {opt['avg_wait_min']}  missed {opt['missed_pax']}", flush=True)

    (out / "progress.csv").write_text("clock,seconds,aircraft,objective,bound,avg_wait_min,missed_pax\n")
    hint = read_schedule(a.hint) if a.hint else None
    if a.model.startswith("tsn"):     # import only the chosen solver (see scheduler/solution.py)
        from functools import partial
        from .model_tsn import solve
        solve = partial(solve, backend="cpsat" if a.model == "tsn-cpsat" else "highs")
    else:
        from .model import solve
    sol = solve(inst, a.time_limit, a.workers, warm_start=not a.no_warm_start, log=a.log,
                hint=hint, on_improve=checkpoint)
    print(f"solver: {sol.status}, {sol.wall_time:.0f}s, objective {sol.objective:,.0f}, "
          f"bound {sol.bound:,.0f}, gap {sol.gap:.1%}", flush=True)

    if not sol.dep:   # no schedule found (or proven impossible)
        (out / "kpis.json").write_text(json.dumps(dict(
            meta, solver=dict(status=sol.status, objective=None, bound=sol.bound,
                              wall_time=sol.wall_time), optimized=None, real=real), indent=1))
        (out / "schedule.csv").unlink(missing_ok=True)
        verdict = "proven impossible" if sol.status == "INFEASIBLE" else "none found in the time limit"
        print(f"no schedule: {verdict}. wrote {out / 'kpis.json'}")
        return

    opt = evaluate(inst, sol.dep, sol.rotations)
    rows = [("aircraft", "aircraft"), ("connection wait (pax-min)", "wait_pax_min"),
            ("avg wait per connecting pax (min)", "avg_wait_min"), ("missed connections (pax)", "missed_pax"),
            ("spacing shortfall (min)", "spacing_shortfall_min"), ("objective", "objective")]
    print(f"\n{'':36}{'real':>12}{'optimized':>12}")
    for label, k in rows:
        print(f"{label:36}{str(real[k]):>12}{str(opt[k]):>12}")
    print(f"{'rule violations':36}{len(real['violations']):>12}{len(opt['violations']):>12}")
    if real["violations"]:
        print(f"  note: the real schedule breaks {len(real['violations'])} rule(s) on this instance, "
              f"e.g. {real['violations'][0]!r}; its numbers are not a like-for-like comparison.")
    for v in opt["violations"][:5]:
        print("  OPTIMIZED VIOLATION:", v)

    write_schedule(inst, sol.dep, sol.rotations, out / "schedule.csv")
    (out / "kpis.json").write_text(json.dumps(dict(
        meta, solver=dict(status=sol.status, objective=sol.objective, bound=sol.bound,
                          gap=sol.gap, wall_time=sol.wall_time),
        optimized=opt, real=real), indent=1))
    print(f"\nwrote {out / 'schedule.csv'} and {out / 'kpis.json'}")


if __name__ == "__main__":
    main()
