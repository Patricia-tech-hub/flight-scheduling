"""Island-to-island passenger demand (origin -> destination, per day) from the DB1C ticket sample.

Each ticket is cut into one-way trips. A trip ends where the passenger
  - stays (Trip_Break_Provisional == "X" on the coupon arriving there), or
  - leaves the island network (the next coupon on the ticket is not in the file).
A trip's demand is (first island origin -> last island destination). Mainland
hops are dropped, so e.g. LAX->HNL->LIH counts as an HNL->LIH trip.

usage: python scripts/build_od_demand.py [coupon_csv] [out_csv]
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/raw/db1c_coupon_HI_202509.csv"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data/processed/od_demand.csv"

SAMPLE_SCALE = 2.5   # the file is a 40% ticket sample
MONTH, DAYS = 9, 30  # September 2025
HUB = "HNL"

c = pd.read_csv(SRC, dtype={"ItinID": str}).sort_values(["ItinID", "SeqNum"]).reset_index(drop=True)

# --- cut tickets into trips ---------------------------------------------------
same_ticket = c["ItinID"].eq(c["ItinID"].shift())
continues = same_ticket & c["SeqNum"].eq(c["SeqNum"].shift() + 1)   # previous coupon is the hop right before
prev_break = c["Trip_Break_Provisional"].shift().notna()             # passenger stayed at previous destination
c["trip"] = (~continues | prev_break).cumsum()

trips = c.groupby("trip").agg(
    origin=("Origin", "first"),
    dest=("Dest", "last"),
    hops=("Origin", "size"),
    path=("Dest", lambda d: "-".join(d.iloc[:-1])),   # connection airports, in order
    month=("SchFlMonth", "first"),
)
n_all = len(trips)
trips = trips[trips["month"] == MONTH]
n_month = len(trips)
loops = trips["origin"] == trips["dest"]
trips = trips[~loops]

trips["route"] = trips["path"].map(lambda p: "nonstop" if p == "" else f"via {p}")

# --- per-day demand per market ------------------------------------------------
scale = SAMPLE_SCALE / DAYS
od = trips.groupby(["origin", "dest"]).size().rename("sample_trips").to_frame()
od["pax_per_day"] = od["sample_trips"] * scale
by_route = (trips.assign(kind=trips["route"].where(trips["route"].isin(["nonstop", f"via {HUB}"]), "other"))
            .groupby(["origin", "dest", "kind"]).size().unstack(fill_value=0) * scale)
for k in ["nonstop", f"via {HUB}", "other"]:
    od[f"{k.replace(' ', '_')}_pax_per_day"] = by_route.get(k, 0.0)
od = od.fillna(0.0).reset_index().sort_values("pax_per_day", ascending=False)

OUT.parent.mkdir(parents=True, exist_ok=True)
od.round(2).to_csv(OUT, index=False)

# --- summary ------------------------------------------------------------------
print(f"coupons {len(c):,}  tickets {c['ItinID'].nunique():,}  trips {n_all:,}")
print(f"kept: flown in month {MONTH}: {n_month:,}  minus {loops.sum():,} that end where they start -> {len(trips):,}")
print(f"total demand: {od['pax_per_day'].sum():,.0f} pax/day "
      f"(nonstop {od['nonstop_pax_per_day'].sum():,.0f}, via {HUB} {od[f'via_{HUB}_pax_per_day'].sum():,.0f}, "
      f"other {od['other_pax_per_day'].sum():,.0f})")
print("\npax/day, origin (rows) -> destination (columns):")
print(od.pivot(index="origin", columns="dest", values="pax_per_day").fillna(0).round(0).astype(int).to_string())
print(f"\nwrote {OUT}")
