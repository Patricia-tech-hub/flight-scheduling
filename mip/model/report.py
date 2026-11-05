"""Turn a SolveResult into a results spreadsheet: flight schedule + deviation
and KPI summaries, compared to the real (baseline) schedule."""
from __future__ import annotations

import pandas as pd


def hhmm(x):
    if x is None:
        return None
    x = int(round(x))
    return f"{(x // 60) % 24:02d}:{x % 60:02d}"


def _baseline_waiting(inst):
    bd = inst.baseline_schedule.dep
    leg = inst.leg
    rows = []
    for (i, j), w in zip(inst.transfer_pairs, inst.transfers["weight_pax_per_day"]):
        gap = int(bd[j]) - int(bd[i]) - int(leg.loc[i, "block_min"])
        rows.append((i, j, float(w), gap))
    return rows


def build_tables(inst, r, dmax_ref=180):
    """Return a dict of DataFrames for the workbook."""
    leg = inst.leg
    L = list(inst.legs["leg_id"])
    block = {i: int(leg.loc[i, "block_min"]) for i in L}
    pref = {i: int(leg.loc[i, "pref_dep_min"]) for i in L}
    bdep = {i: int(d) for i, d in inst.baseline_schedule.dep.items()}

    # rotation id + sequence per leg
    rot_of, seq_of = {}, {}
    for rid, rot in enumerate(r.rotations):
        for s, lid in enumerate(rot):
            rot_of[lid] = f"r{rid}"
            seq_of[lid] = s
    in_conn = set(i for i, _ in inst.transfer_pairs) | set(j for _, j in inst.transfer_pairs)

    # ---- Schedule sheet ----
    srows = []
    for i in L:
        od = r.dep[i]
        srows.append(dict(
            leg_id=i, origin=leg.loc[i, "origin"], dest=leg.loc[i, "dest"],
            block_min=block[i],
            baseline_dep=bdep[i], baseline_dep_hhmm=hhmm(bdep[i]),
            optimized_dep=od, optimized_dep_hhmm=hhmm(od),
            deviation_min=od - pref[i],
            optimized_arr=od + block[i], optimized_arr_hhmm=hhmm(od + block[i]),
            rotation_id=rot_of[i], seq_in_rotation=seq_of[i],
            in_connection=(i in in_conn),
        ))
    schedule = pd.DataFrame(srows).sort_values(["rotation_id", "seq_in_rotation"]).reset_index(drop=True)

    # ---- Rotations sheet ----
    rrows = []
    for rid, rot in enumerate(r.rotations):
        deps = [r.dep[l] for l in rot]
        arrs = [r.dep[l] + block[l] for l in rot]
        blkh = sum(block[l] for l in rot) / 60
        rrows.append(dict(
            rotation_id=f"r{rid}", n_legs=len(rot),
            start_airport=leg.loc[rot[0], "origin"], end_airport=leg.loc[rot[-1], "dest"],
            first_dep_hhmm=hhmm(min(deps)), last_arr_hhmm=hhmm(max(arrs)),
            block_hours=round(blkh, 2), legs=" -> ".join(rot),
        ))
    rotations = pd.DataFrame(rrows).sort_values("rotation_id").reset_index(drop=True)

    # ---- Deviations summary ----
    dev = schedule["deviation_min"]
    absdev = dev.abs()
    def bucket(a):
        a = abs(a)
        return ("0" if a == 0 else "1-5" if a <= 5 else "6-15" if a <= 15
                else "16-30" if a <= 30 else "31-60" if a <= 60 else ">60")
    bcounts = schedule["deviation_min"].map(bucket).value_counts()
    order = ["0", "1-5", "6-15", "16-30", "31-60", ">60"]
    drows = [
        ("legs total", len(dev)),
        ("legs unchanged (dev = 0)", int((dev == 0).sum())),
        ("legs moved", int((dev != 0).sum())),
        ("legs earlier (dev < 0)", int((dev < 0).sum())),
        ("legs later (dev > 0)", int((dev > 0).sum())),
        ("mean |deviation| (min)", round(float(absdev.mean()), 2)),
        ("median |deviation| (min)", round(float(absdev.median()), 2)),
        ("max |deviation| (min)", int(absdev.max())),
        ("total |deviation| (min)", int(absdev.sum())),
    ] + [(f"legs with |dev| {b} min", int(bcounts.get(b, 0))) for b in order]
    deviations = pd.DataFrame(drows, columns=["metric", "value"])

    # ---- Connections sheet ----
    crows = []
    base = {(i, j): (w, g) for (i, j, w, g) in _baseline_waiting(inst)}
    for (i, j), w in zip(inst.transfer_pairs, inst.transfers["weight_pax_per_day"]):
        w = float(w)
        bg = base[(i, j)][1]
        og = r.dep[j] - r.dep[i] - block[i]
        crows.append(dict(
            in_leg=i, out_leg=j,
            market=inst.transfers.set_index(["in_leg_id", "out_leg_id"]).loc[(i, j), "market_od"],
            pax_per_day=round(w, 3),
            baseline_gap_min=bg, optimized_gap_min=og, gap_change_min=og - bg,
            baseline_wait_paxmin=round(w * bg, 1), optimized_wait_paxmin=round(w * og, 1),
            wait_change_paxmin=round(w * (og - bg), 1),
            over_dmax_ref=(og > dmax_ref),
        ))
    connections = pd.DataFrame(crows)

    # ---- KPI summary ----
    pax_total = float(inst.transfers["weight_pax_per_day"].sum())
    base_wait = sum(w * g for (_, _, w, g) in _baseline_waiting(inst))
    base_dev = sum(abs(bdep[i] - pref[i]) for i in L)   # = 0 (baseline is at pref)
    avg_b = round(base_wait / pax_total, 2) if pax_total else 0.0
    avg_o = round(r.waiting / pax_total, 2) if pax_total else 0.0
    kpi = pd.DataFrame([
        ("aircraft used", inst.params["K"], r.n_aircraft),
        ("total connection waiting (pax-min)", round(base_wait, 1), round(r.waiting, 1)),
        ("avg wait per transfer pax (min)", avg_b, avg_o),
        ("connections required (all hard-made)", len(inst.transfer_pairs), len(inst.transfer_pairs)),
        ("connections over dmax=180 ref", int(connections["over_dmax_ref"].sum() if len(connections) else 0),
         int(connections["over_dmax_ref"].sum() if len(connections) else 0)),
        ("total departure deviation (min)", base_dev, r.deviation),
        ("legs moved from real time", 0, int((schedule["deviation_min"] != 0).sum())),
    ], columns=["metric", "baseline", "optimized"])

    meta = pd.DataFrame([
        ("instance", inst.name), ("legs", len(L)), ("transfer_pairs", len(inst.transfer_pairs)),
        ("lambda_A (pax-min per aircraft)", r.params["lambda_A"]),
        ("lambda_dev (per deviation min)", r.params["lambda_dev"]),
        ("mct (min)", inst.params["mct"]), ("dmax", "dropped (gap >= mct only)"),
        ("window_min (+/-)", inst.params["window_min"]),
        ("solver", "OR-Tools CP-SAT"), ("status", r.status),
        ("proven_optimal", r.optimal), ("reported_gap_pct", round(r.gap * 100, 2)),
        ("solve_time_s", round(r.wall_time, 1)),
    ], columns=["setting", "value"])

    return {"KPI_summary": kpi, "Schedule": schedule, "Rotations": rotations,
            "Deviations": deviations, "Connections": connections, "Run_info": meta}


def write_xlsx(path, tables):
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for sheet in ["KPI_summary", "Run_info", "Schedule", "Rotations", "Deviations", "Connections"]:
            tables[sheet].to_excel(xw, sheet_name=sheet, index=False)
            ws = xw.sheets[sheet]
            for col in ws.columns:
                width = max((len(str(c.value)) for c in col if c.value is not None), default=10)
                ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 10), 48)
    return path
