"""Route-level time-space network model (the whiteboard model).

    x[r,t]  number of flights on route r = (i,j) departing in 5-min period t   (integer >= 0)
    Y[i,t]  aircraft on the ground and ready at airport i at the end of period t (integer >= 0)
    S[i]    aircraft at airport i at the start of the day (integer, <= N_i)
    e[r,t]  excess departures on route r in the L_r-period window starting at t (>= 0)

    min  alpha * sum_i S_i + beta * sum_{r,t} e[r,t]      (one weighted objective)
    s.t. (1) sum_t x[r,t] = d_r
         (2) x[r,t] = 0 outside the route's operating window
         (3) Y[i,t] = Y[i,t-1] + sum_{r into i} x[r, t-p_r] - sum_{r out of i} x[r,t]   (Y[i,-1] = S_i)
         (4) x[r, t-p_r] = 0 when t - p_r < 0
         (5) S_i <= N_i
         (6) Y[i,T] = S_i
         (7) e[r,t] >= sum_{t'=t}^{t+L_r-1} x[r,t'] - 1
    with p_r = ceil((f_r + omega) / grid) and L_r = floor(window_r / grid / d_r).

    python3 -m scheduler.model_route --alpha 100 --beta 1 --time-limit 120          # one point
    python3 -m scheduler.model_route --frontier 0.5,5,20,50,100,200,1000 --time-limit 120
        # efficient frontier: one weighted solve per alpha/beta ratio (beta = 1)
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .evaluate import evaluate
from .instance import ROOT, Settings, load_instance
from .model_tsn import _Builder, rotations_from
from .run import read_schedule, write_schedule


def build(inst, omega: int, grid: int):
    """Build the model. Returns the builder and index maps."""
    s, F = inst.settings, inst.flights
    base = s.day[0]                                  # period 0 starts at 05:30
    routes = inst.routes()                           # (i,j) -> flight ids
    R = {}
    for r, fids in routes.items():
        f = max(F[k].block for k in fids)
        lo, hi = s.direct if F[fids[0]].is_direct else s.day
        t_lo = math.ceil((lo - base) / grid)
        t_hi = (hi - f - base) // grid               # arrive by closing time
        R[r] = dict(d=len(fids), f=f, p=math.ceil((f + omega) / grid), t_lo=t_lo, t_hi=t_hi,
                    L=max(1, (hi - lo) // grid // len(fids)))
        if t_hi < t_lo:
            raise ValueError(f"route {r} cannot fit in its window")
    T = max(v["t_hi"] + v["p"] for v in R.values())  # last period an aircraft becomes ready

    B = _Builder()
    S = {a: B.var(0, inst.start[a], integer=True) for a in inst.airports}
    x = {(r, t): B.var(0, v["d"], integer=True)
         for r, v in R.items() for t in range(v["t_lo"], v["t_hi"] + 1)}       # (2)
    Y = {(a, t): B.var(0, math.inf, integer=True) for a in inst.airports for t in range(T + 1)}

    for r, v in R.items():                                                   # (1)
        B.row({x[r, t]: 1 for t in range(v["t_lo"], v["t_hi"] + 1)}, lo=v["d"], hi=v["d"])

    for a in inst.airports:                                                  # (3), (4)
        for t in range(T + 1):
            terms = {Y[a, t]: 1.0, (Y[a, t - 1] if t else S[a]): -1.0}
            for r, v in R.items():
                if r[1] == a and (r, t - v["p"]) in x:
                    terms[x[r, t - v["p"]]] = terms.get(x[r, t - v["p"]], 0) - 1
                if r[0] == a and (r, t) in x:
                    terms[x[r, t]] = terms.get(x[r, t], 0) + 1
            B.row(terms, lo=0, hi=0)
        B.row({Y[a, T]: 1, S[a]: -1}, lo=0, hi=0)                             # (6)

    e = {}
    for r, v in R.items():                                                   # (7)
        if v["d"] < 2:
            continue
        for t in range(v["t_lo"] - v["L"] + 1, v["t_hi"] + 1):
            win = [x[r, k] for k in range(t, t + v["L"]) if (r, k) in x]
            e[r, t] = B.var(0, math.inf)
            terms = {e[r, t]: 1.0}
            for c in win:
                terms[c] = -1.0
            B.row(terms, lo=-1)
    return B, dict(S=S, x=x, Y=Y, e=e, R=R, T=T, base=base, routes=routes)


def run_solve(h, time_limit, log, start=None, on_improve=None):
    h.setOptionValue("time_limit", float(time_limit))
    h.setOptionValue("output_flag", bool(log))
    h.setOptionValue("mip_rel_gap", 1e-6)
    if start is not None:
        n = len(start)
        h.setSolution(n, np.arange(n, dtype=np.int32), np.asarray(start, dtype=float))
    t0 = time.time()
    if on_improve is not None:
        def cb(e):
            on_improve(np.array(e.data_out.mip_solution), e.data_out.objective_function_value,
                       e.data_out.mip_dual_bound, time.time() - t0)
        h.cbMipImprovingSolution.subscribe(cb)
    h.run()
    if on_improve is not None:
        h.cbMipImprovingSolution.clear()
    info = h.getInfo()
    ok = info.primal_solution_status == 2
    status = h.modelStatusToString(h.getModelStatus())
    obj = info.objective_function_value if ok else float("nan")
    return dict(status=status, objective=obj, bound=info.mip_dual_bound, wall=time.time() - t0,
                x=np.array(h.getSolution().col_value) if ok else None)


def to_schedule(inst, idx, vals):
    """Route counts -> departure minute per flight (flights keep their label order per route)."""
    dep = {}
    for r, fids in idx["routes"].items():
        periods = []
        for (rr, t), c in idx["x"].items():
            if rr == r:
                periods += [t] * int(round(vals[c]))
        for fid, t in zip(fids, sorted(periods)):
            dep[fid] = t
    return dep


def spacing_penalty(inst, idx, dep, grid):
    """Model objective term sum e[r,t] for any schedule (dep in minutes)."""
    total = 0
    for r, fids in idx["routes"].items():
        v = idx["R"][r]
        if v["d"] < 2:
            continue
        per = [(dep[i] - idx["base"]) // grid for i in fids]
        for t in range(v["t_lo"] - v["L"] + 1, v["t_hi"] + 1):
            total += max(0, sum(t <= p < t + v["L"] for p in per) - 1)
    return total


def start_vector(inst, idx, n_cols, dep, grid):
    """Turn a schedule (dep minutes) into a full solution vector for the model, or None if it
    does not fit (outside windows, or needs more aircraft somewhere than are available)."""
    vals = np.zeros(n_cols)
    cnt = {}
    for r, fids in idx["routes"].items():
        v = idx["R"][r]
        for i in fids:
            t = int(round((dep[i] - idx["base"]) / grid))
            if not v["t_lo"] <= t <= v["t_hi"]:
                return None
            cnt[r, t] = cnt.get((r, t), 0) + 1
    for k, c in cnt.items():
        vals[idx["x"][k]] = c
    T = idx["T"]
    for a, s_col in idx["S"].items():
        net = [0] * (T + 1)
        for (r, t), c in cnt.items():
            if r[0] == a:
                net[t] -= c
            if r[1] == a:
                net[t + idx["R"][r]["p"]] += c
        run, low = 0, 0
        for t in range(T + 1):
            run += net[t]
            low = min(low, run)
        S = -low
        if S > inst.start[a] or run != 0:
            return None
        vals[s_col] = S
        run = S
        for t in range(T + 1):
            run += net[t]
            vals[idx["Y"][a, t]] = run
    for (r, t), c in idx["e"].items():
        L = idx["R"][r]["L"]
        vals[c] = max(0, sum(cnt.get((r, k), 0) for k in range(t, t + L)) - 1)
    return vals


def solve_point(inst, idx, h, alpha, beta, time_limit, log, start, grid, save_dir=None):
    """One weighted solve; returns a summary row, the schedule, and the solver vector."""
    S_cols = np.array(list(idx["S"].values()), dtype=np.int32)
    e_cols = np.array(list(idx["e"].values()), dtype=np.int32)
    h.changeColsCost(len(S_cols), S_cols, np.full(len(S_cols), float(alpha)))
    h.changeColsCost(len(e_cols), e_cols, np.full(len(e_cols), float(beta)))
    on_improve = None
    if save_dir is not None:          # save every improved schedule while the solver runs
        save_dir.mkdir(parents=True, exist_ok=True)
        prog = save_dir / "progress.csv"
        prog.write_text("clock,seconds,fleet,spacing_periods,bound\n")

        def on_improve(x, obj, bound, wall):
            dep = {i: idx["base"] + grid * t for i, t in to_schedule(inst, idx, x).items()}
            write_schedule(inst, dep, rotations_from(inst, dep), save_dir / "schedule.csv")
            fleet = int(round(sum(x[c] for c in S_cols)))
            sp = int(round(sum(x[c] for c in e_cols)))
            with open(prog, "a") as fh:
                fh.write(f"{time.strftime('%H:%M:%S')},{wall:.0f},{fleet},{sp},{bound:.1f}\n")
            print(f"  {wall:7.0f}s  fleet {fleet}  spacing {sp}  bound {bound:.1f}", flush=True)
    st = run_solve(h, time_limit, log, start, on_improve)
    if st["x"] is None:
        return dict(alpha=alpha, beta=beta, status=st["status"]), None, None
    vals = st["x"]
    fleet = int(round(sum(vals[c] for c in S_cols)))
    spacing = int(round(sum(vals[c] for c in e_cols)))
    dep = {i: idx["base"] + grid * t for i, t in to_schedule(inst, idx, vals).items()}
    rotations = rotations_from(inst, dep)
    row = dict(alpha=alpha, beta=beta, fleet=fleet, spacing_periods=spacing,
               spacing_min=grid * spacing, objective=round(st["objective"], 1),
               bound=round(st["bound"], 1), status=st["status"], seconds=round(st["wall"]),
               aircraft_in_rotations=len(rotations))
    return row, (dep, rotations), vals


def warm_start(a, inst, idx, B):
    """Full solution vector from --hint (if given) or the real schedule; None if neither fits."""
    for name, dep0 in ([("hint", read_schedule(a.hint)[0])] if a.hint else []) + [("real", inst.real_dep)]:
        start = start_vector(inst, idx, len(B.lb), dep0, a.grid)
        if start is not None:
            print(f"warm start: {name} schedule, fleet {int(sum(start[c] for c in idx['S'].values()))}, "
                  f"spacing {int(sum(start[c] for c in idx['e'].values()))} periods", flush=True)
            return start
        print(f"warm start: {name} schedule does not fit the model (omega={a.omega}, {a.grid}-min periods)")
    return None


def fleet_frontier(a, inst, idx, B, h, out, real_fleet, real_sp):
    """For each fleet size K: fleet <= K, minimize spacing. Each solution warm-starts the next K."""
    import pandas as pd
    S_cols = np.array(list(idx["S"].values()), dtype=np.int32)
    row_k = h.getNumRow()
    h.addRow(0, 0, len(S_cols), S_cols, np.ones(len(S_cols)))
    start = warm_start(a, inst, idx, B)
    rows = []
    for K in sorted(int(k) for k in a.fleets.split(",")):
        h.changeRowBounds(row_k, 0, K)
        if start is not None and sum(start[c] for c in S_cols) > K + 1e-6:
            start = None                                      # warm start needs more aircraft
        row, sched, vals = solve_point(inst, idx, h, 0.0, 1.0, a.time_limit, a.log, start, a.grid,
                                       save_dir=out / f"fleet_{K}")
        row = dict(fleet_limit=K, **{k: v for k, v in row.items() if k not in ("alpha", "beta")})
        rows.append(row)
        if sched is None:
            print(f"fleet <= {K}: {row['status']} (no solution)", flush=True)
            continue
        start = vals
        gap = (row["objective"] - row["bound"]) / max(1, row["objective"])
        row["gap"] = round(gap, 3)
        print(f"fleet <= {K}: uses {row['fleet']}, spacing {row['spacing_periods']} periods "
              f"({row['spacing_min']} min), bound {row['bound']:.0f}, gap {gap:.0%}, "
              f"{row['status']}, {row['seconds']}s", flush=True)
        dep, rotations = sched
        sub = out / f"fleet_{K}"
        sub.mkdir(exist_ok=True)
        write_schedule(inst, dep, rotations, sub / "schedule.csv")
        (sub / "kpis.json").write_text(json.dumps(dict(
            model="route", omega=a.omega, grid=a.grid, solve=row,
            evaluated=evaluate(inst, dep, rotations)), indent=1))

    df = pd.DataFrame(rows)
    if "spacing_periods" in df:
        # implied weight: spacing saved by the K-th aircraft (the alpha at which it is worth buying)
        df["implied_alpha"] = (-df.spacing_periods.diff()).round(0)
    df.to_csv(out / "frontier.csv", index=False)
    print("\n" + df.to_string(index=False))
    print(f"real schedule: fleet {real_fleet}, spacing {real_sp} periods ({a.grid * real_sp} min)")
    plot_frontier(df, real_fleet, real_sp, a.time_limit, out / "frontier.png")
    print(f"wrote {out / 'frontier.csv'} and {out / 'frontier.png'}")


def plot_frontier(df, real_fleet, real_sp, time_limit, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, surf, blue, orange = "#0b0b0b", "#52514e", "#fcfcfb", "#2a78d6", "#eb6834"
    df = df.dropna(subset=["spacing_periods"])
    fig, ax = plt.subplots(figsize=(7, 4.5), facecolor=surf)
    ax.set_facecolor(surf)
    ax.plot(df.fleet_limit, df.spacing_periods, color=blue, lw=2, marker="o", ms=8,
            markeredgecolor=surf, markeredgewidth=2, label="best schedule found", zorder=3)
    ax.plot(df.fleet_limit, df.bound, color=blue, lw=1.2, ls="--", alpha=0.6,
            label="solver lower bound", zorder=2)
    for x, y in zip(df.fleet_limit, df.spacing_periods):
        ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 10),
                    ha="center", fontsize=9, color=ink)
    ax.plot([real_fleet], [real_sp], marker="D", ms=8, color=orange, markeredgecolor=surf,
            markeredgewidth=2, ls="none", label="real Hawaiian schedule", zorder=4)
    ax.annotate(f"real: {real_sp}", (real_fleet, real_sp), textcoords="offset points",
                xytext=(-10, 10), ha="right", fontsize=9, color=ink)
    ax.set_xlabel("aircraft (fleet limit)", color=ink2)
    ax.set_ylabel("spacing penalty (5-min periods short of target gap)", color=ink2)
    ax.set_title(f"Fleet vs spacing frontier ({time_limit:g} s per solve)", color=ink, loc="left")
    ax.set_xticks(sorted(set(df.fleet_limit) | {real_fleet}))
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color="#e4e3df", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#c9c8c2")
    ax.tick_params(colors=ink2)
    ax.legend(frameon=False, fontsize=9, labelcolor=ink2)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alpha", type=float, default=100, help="weight per aircraft")
    ap.add_argument("--beta", type=float, default=1, help="weight per period of spacing excess")
    ap.add_argument("--frontier", default=None,
                    help="comma-separated alpha values (beta = 1): one weighted solve each")
    ap.add_argument("--fleets", default=None,
                    help="comma-separated fleet sizes, e.g. 11,12,13,14,15: for each, fleet <= K "
                         "and minimize spacing (epsilon-constraint frontier)")
    ap.add_argument("--time-limit", type=float, default=60, help="seconds per solve")
    ap.add_argument("--omega", type=int, default=30, help="turnaround (min), all airports")
    ap.add_argument("--grid", type=int, default=5, help="period length (min)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "route_model")
    ap.add_argument("--hint", type=Path, default=None,
                    help="schedule.csv to start from (default: the real schedule, if it fits)")
    ap.add_argument("--log", action="store_true")
    a = ap.parse_args()

    inst = load_instance(None, Settings(grid=a.grid, hub_cap=None))
    inst = replace(inst, tau={k: a.omega for k in inst.tau})    # model turnaround everywhere
    B, idx = build(inst, a.omega, a.grid)
    print(f"{len(inst.flights)} flights on {len(idx['R'])} routes, {idx['T'] + 1} periods; "
          f"{len(B.lb)} variables, {len(B.r_lo)} rows", flush=True)
    h = B.highs()
    out = a.out if a.out.is_absolute() else ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)

    real_sp = spacing_penalty(inst, idx, inst.real_dep, a.grid)
    real_fleet = len(inst.real_rotations)
    print(f"real schedule: fleet {real_fleet}, spacing penalty {real_sp} periods", flush=True)

    if a.fleets:
        return fleet_frontier(a, inst, idx, B, h, out, real_fleet, real_sp)

    points = [(float(x), 1.0) for x in a.frontier.split(",")] if a.frontier else [(a.alpha, a.beta)]
    points.sort(key=lambda p: -p[0] / p[1])          # fewest aircraft first; warm-start along the way
    start = warm_start(a, inst, idx, B)
    rows = []
    for alpha, beta in points:
        row, sched, vals = solve_point(inst, idx, h, alpha, beta, a.time_limit, a.log, start, a.grid)
        rows.append(row)
        if sched is None:
            print(f"alpha {alpha:g}, beta {beta:g}: {row['status']} (no solution)", flush=True)
            continue
        start = vals
        print(f"alpha {alpha:>7g}, beta {beta:g}: fleet {row['fleet']}, spacing {row['spacing_periods']} "
              f"periods, objective {row['objective']:,.0f}, bound {row['bound']:,.0f}, "
              f"{row['status']}, {row['seconds']}s", flush=True)
        dep, rotations = sched
        sub = out / f"alpha_{alpha:g}_beta_{beta:g}"
        sub.mkdir(exist_ok=True)
        write_schedule(inst, dep, rotations, sub / "schedule.csv")
        (sub / "kpis.json").write_text(json.dumps(dict(
            model="route", omega=a.omega, grid=a.grid, solve=row,
            evaluated=evaluate(inst, dep, rotations)), indent=1))

    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(out / "frontier.csv", index=False)
    if "fleet" not in df or df.fleet.isna().all():
        print("no solutions found")
        return
    ok = df.dropna(subset=["fleet"])
    print("\nfrontier (non-dominated points):")
    best = ok.sort_values(["fleet", "spacing_periods"]).drop_duplicates("fleet")
    best = best[best.spacing_periods < best.spacing_periods.cummin().shift(fill_value=float("inf"))]
    print(best[["fleet", "spacing_periods", "spacing_min", "alpha", "status"]].to_string(index=False))
    print(f"real schedule: fleet {real_fleet}, spacing {real_sp} periods ({a.grid * real_sp} min)")
    print(f"wrote {out / 'frontier.csv'}")


if __name__ == "__main__":
    main()
