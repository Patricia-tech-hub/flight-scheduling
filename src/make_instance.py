"""CLI: python -m src.make_instance --config config.yaml --name M1

Runs pipeline steps 1-10: load, filter, fleet join, times, rotations,
baseline KPIs, transfer demand, allocation (intermediate parquet in
data/interim/), then model parameters and instance files in
data/instances/<name>/ with validation of the real schedule.
--name all builds every instance in config.instances.
"""
import argparse

import numpy as np
import pandas as pd

from src.allocate import allocate_transfers
from src.baseline import baseline_kpis
from src.config import load_config
from src.demand import classify, coding_report, hub_pairs, load_coupons, transfer_matrix
from src.fleet import fleet_join
from src.legs import choose_planning_day, filter_legs, legs_per_day
from src.load import load_ontime
from src.evaluate import evaluate
from src.instance import load_instance
from src.model_params import apply_overrides, build_instance, instance_spec
from src.write_instance import read_instance, validate_baseline, write_instance
from src.rotations import (build_rotations, check_turns, continuity_report, day_legs,
                           ground_time_stats, overnight_report, tail_summary)
from src.times import add_times


def _fmt(m: float) -> str:
    m = int(m)
    return f"{m // 60:02d}:{m % 60:02d}"


def run_steps_1_to_5(cfg: dict) -> dict:
    """Run steps 1-5, print a summary after each, write interim parquet files,
    and return the intermediate objects."""
    pd.set_option("display.width", 200)
    raw = load_ontime(cfg)

    legs = filter_legs(raw, cfg)
    counts = legs_per_day(legs)
    print("\nLegs per day (all inter-island HA legs, before fleet join):")
    print(counts.assign(date=counts.index.strftime("%a %m-%d")).set_index("date").to_string())
    day = choose_planning_day(counts, cfg)

    kept, dropped = fleet_join(legs, cfg)
    counts_717 = kept.groupby("FL_DATE").size()
    print(f"[3 fleet] 717 legs on planning day {day:%Y-%m-%d}: {counts_717.get(day, 0)}")

    timed = add_times(kept)
    if (timed["block_min"] <= 0).any():
        raise ValueError("legs with non-positive block time")

    rot = build_rotations(timed)
    month_issues = continuity_report(rot)
    day_issues = continuity_report(rot, day)
    print(f"\n[5 rotations] month: {int(rot['is_break'].sum())} breaks, "
          f"{int(rot['is_overlap'].sum())} overlaps over {len(rot):,} legs")
    if len(month_issues):
        print(month_issues.to_string())
    print(f"[5 rotations] planning day: {len(day_issues)} breaks/overlaps")

    on = overnight_report(rot)
    print(f"[5 overnight] {len(on)} tail-night pairs; mismatched: {int((~on['overnight_ok']).sum())}")
    if (~on["overnight_ok"]).any():
        print(on[~on["overnight_ok"]].to_string())

    tails = tail_summary(rot, day)
    K = len(tails)
    print(f"\n[5 fleet] planning day {day:%Y-%m-%d}: K = {K} aircraft")
    show = tails.assign(first_dep=tails["first_dep_min"].map(_fmt),
                        last_arr=tails["last_arr_min"].map(_fmt),
                        block_h=(tails["block_min"] / 60).round(2))
    print(show[["legs", "start_airport", "end_airport", "first_dep", "last_arr",
                "block_h", "breaks", "cancelled"]].to_string())
    print("Start airports:", tails["start_airport"].value_counts().to_dict(),
          "| End airports:", tails["end_airport"].value_counts().to_dict())
    k_by_day = rot.groupby("FL_DATE")["TAIL_NUM"].nunique()
    print(f"Tails/day over month: min {k_by_day.min()}, median {k_by_day.median():g}, max {k_by_day.max()}")

    tau, ground = ground_time_stats(rot, cfg)
    tau_day, ground_day = ground_time_stats(rot, cfg, day)
    p = cfg["rotations"]["tau_percentile"]
    qs = [0, 1, 5, 10, 25, 50, 75, 90, 95, 100]
    dist = pd.DataFrame({
        "month": np.percentile(ground["ground_min"], qs),
        "planning_day": np.percentile(ground_day["ground_min"], qs),
    }, index=[f"p{q}" for q in qs])
    print(f"\n[5 ground] n = {len(ground):,} (month), {len(ground_day)} (planning day)")
    print(dist.to_string())
    print("By station (month):")
    print(ground.groupby("station")["ground_min"].describe(percentiles=[.05, .5, .95]).round(1).to_string())
    bins = [0, 25, 30, 35, 40, 45, 50, 60, 90, 120, 240, 1440]
    hist = pd.cut(ground["ground_min"], bins, right=False).value_counts().sort_index()
    print("Histogram (month):")
    print(hist.to_string())
    print(f"observed p{p} = {tau} min (month); planning day p{p} = {tau_day} min")
    rot = check_turns(rot, cfg)
    print(f"[5 tau] configured tau per landing station: {cfg['rotations']['tau_min']}")
    bad = rot[~rot["turn_ok"]]
    print(f"[5 tau] turns below tau: month {len(bad)} "
          f"({bad['DEST'].value_counts().to_dict()}); "
          f"planning day {int((bad['FL_DATE'] == day).sum())}")
    for d_ in sorted({day, *[pd.Timestamp(i["day"]) for i in cfg["instances"].values() if "day" in i]}):
        bd = bad[bad["FL_DATE"] == d_]
        if len(bd):
            print(f"  {d_:%Y-%m-%d}:")
            print(bd[["TAIL_NUM", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST", "CRS_ARR_TIME",
                      "next_fl_num", "ground_min", "tau_min"]].to_string(index=False))

    out = cfg["paths"]["interim_dir"]
    out.mkdir(parents=True, exist_ok=True)
    rot.to_parquet(out / "legs_rotations_month.parquet", index=False)
    tails.to_parquet(out / f"tails_{day:%Y%m%d}.parquet")
    print(f"\nWrote {out / 'legs_rotations_month.parquet'} and tails_{day:%Y%m%d}.parquet")
    return dict(raw=raw, legs=legs, counts=counts, day=day, kept=kept, dropped=dropped,
                rot=rot, tails=tails, K=K, tau=tau, ground=ground)


def run_steps_6_to_8(cfg: dict, res: dict) -> dict:
    """Run steps 7 (demand), 8 (allocation) and 6 (baseline KPIs, which need
    the transfer set for the waiting KPI) for the planning day."""
    day, hub = res["day"], cfg["scope"]["hub"]
    dlegs = day_legs(res["rot"], day)

    # --- step 7: inspect coding, then build demand
    c = load_coupons(cfg)
    print("\n[7 coding] distinct values (all coupons):")
    for col, vc in coding_report(c).items():
        print(f"-- {col}:\n{vc.to_string()}")
    p = hub_pairs(c, hub)
    lab = pd.DataFrame({r: classify(p, r) for r in ("provisional", "final", "market")})
    print(f"\n[7 coding] {len(p):,} consecutive X->HNL->Y coupon pairs; labels by rule:")
    print(lab.apply(pd.Series.value_counts).fillna(0).astype(int).to_string())
    print("provisional vs final (rows = provisional):")
    print(pd.crosstab(lab["provisional"], lab["final"]).to_string())
    dwb = pd.cut(p["DwellTime"], [-2, 0, 30, 45, 60, 90, 120, 240, 1440, 9998, 10000],
                 right=False).astype(str)
    print("DwellTime at HNL by provisional label:")
    print(pd.crosstab(dwb, lab["provisional"]).to_string())

    cols = ["ItinID", "MktID", "SeqNum", "Coupons", "Origin", "Dest", "DwellTime",
            "Trip_Break", "Trip_Break_Provisional", "RpCarrier"]
    picks = {
        "connection (all rules agree)": (lab.nunique(axis=1) == 1) & (lab["provisional"] == "connection"),
        "connection, long-ish dwell": (lab["provisional"] == "connection") & p["DwellTime"].between(90, 180),
        "stopover (all rules agree)": (lab.nunique(axis=1) == 1) & (lab["provisional"] == "stopover"),
        "return X->HNL->X": lab["provisional"] == "return",
        "disagreement: final=stopover, provisional=connection":
            (lab["final"] == "stopover") & (lab["provisional"] == "connection"),
    }
    print("\n[7 examples] 5 itineraries through HNL:")
    for name, mask in picks.items():
        itin = p.loc[mask, "ItinID"].iloc[len(p.loc[mask]) // 2]
        print(f"-- {name}\n{c[c['ItinID'] == itin].sort_values('SeqNum')[cols].to_string(index=False)}")

    matrix, pairs = transfer_matrix(c, cfg)
    conn = pairs[pairs["label"] == "connection"]
    print(f"[7 demand] SchFlMonth of connecting coupon k: "
          f"{conn['SchFlMonth'].value_counts().to_dict()} (all kept, divided by "
          f"{cfg['transfers']['days_in_month']})")
    piv = matrix.pivot(index="X", columns="Y", values="pax_per_day").fillna(0).round(1)
    print("Daily transfer pax X (rows) -> HNL -> Y (cols):")
    print(piv.to_string())
    for r in ("final", "market"):
        alt = transfer_matrix(c, {**cfg, "transfers": {**cfg["transfers"], "connection_rule": r}})[0]
        print(f"   (rule '{r}' would give {alt['pax_per_day'].sum():.1f} pax/day)")

    # --- step 8
    C, stats = allocate_transfers(matrix, dlegs, cfg)
    if stats["unserved"]:
        print("Unserved markets:", [(x, y, round(v, 1)) for x, y, v in stats["unserved"]])
    print(f"Gap distribution of kept pairs (min): "
          f"{C['gap_min'].describe()[['min', '25%', '50%', '75%', 'max']].to_dict()}")
    print("Per market:")
    print(stats["per_market"].round(2).to_string())

    # --- step 6
    kpis = baseline_kpis(dlegs, C)
    print(f"\n[6 baseline] {day:%Y-%m-%d}:")
    for k_, v in kpis.items():
        print(f"  {k_}: {v}")

    out = cfg["paths"]["interim_dir"]
    matrix.to_parquet(out / "transfer_matrix.parquet", index=False)
    C.to_parquet(out / f"transfers_{day:%Y%m%d}.parquet", index=False)
    dlegs.to_parquet(out / f"legs_{day:%Y%m%d}.parquet", index=False)
    print(f"Wrote transfer_matrix.parquet, transfers_{day:%Y%m%d}.parquet, legs_{day:%Y%m%d}.parquet")
    return dict(matrix=matrix, pairs=pairs, C=C, stats=stats, kpis=kpis, dlegs=dlegs, coupons=c)


def run_steps_9_10(cfg: dict, res: dict, r68: dict, names: list[str]) -> pd.DataFrame:
    """Build (step 9), write and validate (step 10) each named instance.

    Transfer sets: the planning day's C from step 8; other days, and variants
    whose ``overrides`` change the transfer settings (MCT, connection rule),
    get steps 7-8 recomputed with the overridden config. Each instance is read
    back from disk before validation, and its baseline is evaluated with
    ``src.evaluate``. Returns a summary table; raises SystemExit(1) after
    listing violations if M1 is infeasible for its baseline.
    """
    t0 = cfg["transfers"]
    cache = {(res["day"], t0["connection_rule"], t0["mct_min"]): (r68["dlegs"], r68["C"])}
    matrices = {t0["connection_rule"]: r68["matrix"]}
    rows, failures = [], {}
    for name in names:
        spec = instance_spec(cfg, name)
        icfg = apply_overrides(cfg, spec["overrides"])
        t = icfg["transfers"]
        key = (spec["day"], t["connection_rule"], t["mct_min"])
        if key not in cache:
            print(f"\n[9 {name}] recomputing steps 7-8: day {spec['day']:%Y-%m-%d}, "
                  f"rule {t['connection_rule']}, MCT {t['mct_min']}")
            if t["connection_rule"] not in matrices:
                matrices[t["connection_rule"]] = transfer_matrix(r68["coupons"], icfg)[0]
            dl = day_legs(res["rot"], spec["day"])
            cache[key] = (dl, allocate_transfers(matrices[t["connection_rule"]], dl, icfg)[0])
        dl, C = cache[key]
        inst = build_instance(spec, dl, C, icfg)
        out = write_instance(inst, icfg["paths"]["instances_dir"] / name)
        back = read_instance(out)
        viol = validate_baseline(back)
        loaded = load_instance(name, icfg["paths"]["instances_dir"])
        ev = evaluate(loaded, loaded.baseline_schedule)
        k = ev["kpis"]
        c = back["params"]["counts"]
        rows.append({"instance": name, "day": back["params"]["day"],
                     "airports": "+".join(back["params"]["airports"]),
                     "until": spec["dep_before"] or "full", "window": f"±{spec['window_min']}",
                     "legs": c["legs"], "K": c["K"], "transfer_pairs": c["transfer_pairs"],
                     "arcs": c["arcs"], "bin_x": c["bin_x"], "bin_y": c["bin_y"],
                     "bin_u": c["bin_u"], "bin_v": c["bin_v"], "bin_z": c["bin_z"],
                     "binaries": c["binaries"],
                     "cap_dep/arr": f"{back['params']['cap_dep_value']}/{back['params']['cap_arr_value']}",
                     "transfer_pax": k["connections_made_pax"] + k["connections_missed_pax"],
                     "wait_avg": k["transfer_wait_avg_min"], "block_h_mean": k["block_h_per_aircraft_mean"],
                     "baseline_obj": ev["objective"], "violations": len(viol)})
        print(f"[10 {name}] wrote {out}; baseline violations: {len(viol)}; objective {ev['objective']}")
        if viol:
            failures[name] = viol
    summary = pd.DataFrame(rows).set_index("instance")
    print("\n[9/10] instance summary:")
    print(summary.to_string())
    for name, viol in failures.items():
        print(f"\n[10 {name}] VIOLATIONS ({len(viol)}):")
        print(pd.DataFrame(viol).to_string(index=False))
    if "M1" in failures:
        print("\nM1 baseline violates the model — stopping (parameters not changed).")
        raise SystemExit(1)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--name", default="M1", help="instance name from config.instances, or 'all'")
    args = ap.parse_args()
    cfg = load_config(args.config)
    names = list(cfg["instances"]) if args.name == "all" else [args.name]
    res = run_steps_1_to_5(cfg)
    r68 = run_steps_6_to_8(cfg, res)
    run_steps_9_10(cfg, res, r68, names)


if __name__ == "__main__":
    main()
