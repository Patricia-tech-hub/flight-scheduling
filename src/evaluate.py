"""Evaluate any schedule (MIP solution, heuristic solution or baseline) on
an instance: feasibility, violations, KPIs and objective.

Feasibility comes from ``src.write_instance.validate_schedule`` — the same
checks as the step-10 baseline validation (one source of truth).

Agreed objective (fleet size fixed per run):
    wait      * sum_{made pairs}   w_ij * gap_ij        (pax-minutes waiting at HNL)
  + missed    * sum_{missed pairs} w_ij                 (missed transfer passengers)
  + deviation * sum_legs |dep_i - real dep_i|           (minutes)
A pair is *made* if mct <= gap <= dmax, gap = dep_out - (dep_in + block_in).
transfers_mode 'soft' (default): missed pairs are only costed.
transfers_mode 'hard': any missed pair is also a violation (schedule infeasible).
"""
import pandas as pd

from src.instance import Instance, Schedule
from src.write_instance import transfer_gaps, validate_schedule


def evaluate(instance: Instance, schedule: Schedule, weights: dict | None = None,
             transfers_mode: str | None = None, k_exact: int | None = None) -> dict:
    """Evaluate ``schedule`` on ``instance``.

    weights: {"wait", "missed", "deviation"}; missing keys default to
      ``instance.params["objective"]`` (1 / 240 / 0.1).
    transfers_mode: 'soft' | 'hard'; default ``instance.params["transfers_mode"]``.
    k_exact: require exactly this many aircraft (fixed-K experiments).

    Returns {"feasible", "violations", "kpis", "objective", "transfers"} where
    ``transfers`` is the per-pair table (gap, made). KPIs are computed even
    for infeasible schedules when every leg has a time and appears once.
    """
    w = {**instance.params["objective"], **(weights or {})}
    mode = transfers_mode or instance.params.get("transfers_mode", "soft")
    sched = schedule.to_frame()
    viol = validate_schedule(instance, sched, transfers_mode=mode, k_exact=k_exact)
    out = {"feasible": not viol, "violations": viol, "kpis": None, "objective": None,
           "transfers": None, "weights": w, "transfers_mode": mode}

    complete = (set(sched["leg_id"]) == set(instance.legs["leg_id"])
                and sched["leg_id"].is_unique and sched["dep_min"].notna().all())
    if not complete:
        return out

    legs = instance.leg
    dep = sched.set_index("leg_id")["dep_min"].astype(int)
    g = transfer_gaps(instance, dep)
    made, miss = g[g["made"]], g[~g["made"]]
    wait = float((made["weight_pax_per_day"] * made["gap_min"]).sum())
    pax_made = float(made["weight_pax_per_day"].sum())
    pax_missed = float(miss["weight_pax_per_day"].sum())
    dev = int((dep - legs.loc[dep.index, "pref_dep_min"]).abs().sum())
    blk = sched.assign(block_min=legs.loc[sched["leg_id"], "block_min"].values) \
               .groupby("tail")["block_min"].sum() / 60
    used = int(sched["tail"].nunique())
    obj = w["wait"] * wait + w["missed"] * pax_missed + w["deviation"] * dev

    out["kpis"] = {
        "aircraft_used": used,
        "transfer_wait_total_pax_min": round(wait, 2),
        "transfer_wait_avg_min": round(wait / pax_made, 2) if pax_made else None,
        "connections_made_pairs": int(len(made)), "connections_made_pax": round(pax_made, 2),
        "connections_missed_pairs": int(len(miss)), "connections_missed_pax": round(pax_missed, 2),
        "block_h_per_aircraft_mean": round(float(blk.mean()), 3),
        "block_h_per_aircraft_min": round(float(blk.min()), 3),
        "block_h_per_aircraft_max": round(float(blk.max()), 3),
        "block_h_per_aircraft": {k: round(float(v), 3) for k, v in blk.items()},
        "departure_deviation_total_min": dev,
    }
    out["objective"] = round(obj, 3)
    out["transfers"] = g
    return out


def kpi_table(results: dict[str, dict]) -> pd.DataFrame:
    """Compact table of objective + scalar KPIs for several evaluate() results."""
    rows = {}
    for name, r in results.items():
        k = {key: v for key, v in (r["kpis"] or {}).items() if not isinstance(v, dict)}
        rows[name] = {"feasible": r["feasible"], "objective": r["objective"], **k}
    return pd.DataFrame(rows).T
