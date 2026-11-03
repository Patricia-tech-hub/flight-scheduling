"""CLI: python -m src.make_instance --config config.yaml --name M1

Currently runs pipeline steps 1-5 (load, filter, fleet join, times, rotations)
and writes intermediate parquet files to data/interim/. Steps 6-10 are not
implemented yet.
"""
import argparse

import numpy as np
import pandas as pd

from src.config import load_config
from src.fleet import fleet_join
from src.legs import choose_planning_day, filter_legs, legs_per_day
from src.load import load_ontime
from src.rotations import (build_rotations, continuity_report, ground_time_stats,
                           overnight_report, tail_summary)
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
    print(f"tau = p{p} = {tau} min (month); planning day p{p} = {tau_day} min")

    out = cfg["paths"]["interim_dir"]
    out.mkdir(parents=True, exist_ok=True)
    rot.to_parquet(out / "legs_rotations_month.parquet", index=False)
    tails.to_parquet(out / f"tails_{day:%Y%m%d}.parquet")
    print(f"\nWrote {out / 'legs_rotations_month.parquet'} and tails_{day:%Y%m%d}.parquet")
    return dict(raw=raw, legs=legs, counts=counts, day=day, kept=kept, dropped=dropped,
                rot=rot, tails=tails, K=K, tau=tau, ground=ground)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--name", default="M1", help="instance name (used from step 6 on)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    run_steps_1_to_5(cfg)
    print(f"\nSteps 6-10 not implemented yet; instance '{args.name}' not written.")


if __name__ == "__main__":
    main()
