# Flight scheduling project — preprocessing

University Optimization III group project. We adapt the timetabling + aircraft-routing model from
Kepir et al. (2016), "Flight-Scheduling Optimization and Automation for AnadoluJet", *Interfaces* 46(4),
to US data, then solve it with a MIP (Gurobi) and a heuristic (simulated annealing with exact routing
inside), and benchmark the two.

This file covers the **preprocessing stage**: raw BTS/FAA files in, model-ready instance files out.
Do not build the MIP or heuristic until `make_instance` passes its validation step (step 10).

## Scope decisions (already made)

- Carrier: Hawaiian Airlines (`OP_UNIQUE_CARRIER == "HA"`), inter-island network only.
- Airports: HNL (hub), OGG, LIH, KOA, ITO. All on Hawaii time (UTC−10, no DST), so no time-zone conversion.
- Fleet: Boeing 717-200 only (identified via FAA registry join).
- Month: September 2025. ~135–148 inter-island 717 legs/day, 15–18 tails/day.
- Plan one representative day (pick in step 2); the schedule repeats daily.

## Raw data (in `data/raw/`, never modified, never committed)

| File | Source | Notes |
| --- | --- | --- |
| `T_ONTIME_REPORTING.csv` | BTS Reporting Carrier On-Time, Sep 2025 | Columns: FL_DATE, OP_UNIQUE_CARRIER, TAIL_NUM, OP_CARRIER_FL_NUM, ORIGIN, DEST, *_AIRPORT_ID, CRS_DEP_TIME, CRS_ARR_TIME, CANCELLED, CRS_ELAPSED_TIME, DISTANCE. FL_DATE looks like `9/1/2025 12:00:00 AM`. Times are local `hhmm` strings — read with `dtype=str` to keep leading zeros. |
| `MASTER.txt` | FAA Releasable Aircraft DB | ~195 MB. Only need `N-NUMBER` and `MFR MDL CODE` (`usecols`). N-numbers have **no leading "N"** and are space-padded; strip. File has a UTF-8 BOM. |
| `ACFTREF.txt` | FAA Releasable Aircraft DB | Join `CODE` ↔ `MFR MDL CODE`; `MODEL == "717-200"`. Space-padded, BOM. |
| `db1c_coupon_HI_202509.csv` | BTS DB1C (OD40) Coupon, Sep 2025, **already filtered** by `src/stream_db1c.py` to Hawaiian inter-island coupons (both ends in the 5 airports, `OpCarrier == "HA"`) | 145,755 rows, one row per sampled passenger coupon (`Passengers` = 1). Columns: ItinID, MktID, SeqNum, Coupons, RpYear, RpMonth, SchFlMonth, Origin, Dest, DwellTime, Viapoint, RpCarrier, IssuingCarrier, MktCarrier, OpCarrier, Passengers, Trip_Break, Trip_Break_Provisional, CouponType. 40% sample → scale counts by 2.5. Inspect the values of `Trip_Break`, `DwellTime` and `CouponType` before using them. |

The DB1C **Market file is not needed**: `Trip_Break` in the Coupon file marks stopovers. Do not re-download DB1C;
`src/stream_db1c.py` is the (already used) extraction tool, leave it as is.

## Pipeline (one module per step group, in `src/`)

1. **Load** raw on-time file; parse FL_DATE to a date.
2. **Filter legs**: HA, origin and dest both in the 5 airports. Count legs per day; choose the planning day = a Tue/Wed/Thu with the median leg count. Keep cancelled legs (we use scheduled times).
3. **Fleet join**: tail → FAA MASTER → ACFTREF; keep 717-200. Log legs with missing/other type (expect ~8 in the month) to `data/interim/dropped_legs.csv`.
4. **Times**: `hhmm` → minutes after midnight; `2400` → 1440; if arrival < departure, add 1440.
5. **Rotations**: sort each tail's legs by departure; check continuity (dest of leg k == origin of leg k+1); flag breaks. Derive real fleet size K, start/end airport per tail, and observed ground times (τ = 5th percentile, report the distribution).
6. **Baseline KPIs**: aircraft used, block hours per aircraft, transfer waiting under the real timetable.
7. **Transfer demand**: read `db1c_coupon_HI_202509.csv`; within each ItinID, find consecutive coupons (SeqNum k, k+1) X→HNL then HNL→Y with X≠Y and **no trip break at HNL** (`Trip_Break` on coupon k empty, i.e. HNL is a connection, not a destination; confirm the coding by looking at the values first). Passengers per (X,Y) × 2.5 / 30 days. Report how many itineraries were classed as connections vs stopovers.
8. **Allocate to leg pairs**: split each market's daily flow equally over its inbound X→HNL legs; pair each with the first outbound HNL→Y leg with MCT ≤ gap ≤ Δmax in the real schedule. Keep pairs covering the top 85% of passengers. Output = transfer set C with weights w_ij.
9. **Model parameters**: slot length 5 min; departure window ±60 min around real time; hub capacity per slot = max real HNL departures (and arrivals) in any 15-min bucket; arc set of possible aircraft connections; tight per-arc big-M.
10. **Write + validate**: write the instance files below, then check that the real schedule (times + rotations) satisfies every model constraint. If it does not, a parameter or the pipeline is wrong — fix before moving on.

All tunable numbers live in `config.yaml` (τ percentile, MCT=35, Δmax=180, window=60, slot=5, coverage=0.85, planning day) — never hard-code them.

## Outputs (`data/instances/<name>/`)

- `legs.csv`: `leg_id,origin,dest,block_min,pref_dep_min,win_lo_min,win_hi_min,tail_baseline`
- `transfers.csv`: `in_leg_id,out_leg_id,market_od,weight_pax_per_day`
- `params.json`: tau, mct, dmax, K, slot_min, cap_dep/cap_arr by slot, objective weights lambda, mu, pi
- `baseline.csv`: real departure times and tail sequence per leg

Instances: S1 (HNL+OGG, morning, 10–15 legs), S2 (+LIH, 15–25), S3 (all five, morning half-day, 25–40),
S4 (= S3 with ±30/±90 windows), M1 (full day ±60), M2 (full day ±120), M3 (second full day ±60).
When cutting a time span, fix each aircraft's starting airport to where its tail really was.

## Environment (Windows)

- Conda env `flightsched` (see `environment.yml`). Shell commands may not run inside the activated env, so call
  its Python explicitly: `C:\Users\patri\anaconda3\envs\flightsched\python.exe`. Install extra packages with that
  Python's `-m pip`, and add them to `environment.yml`.
- The project lives in a OneDrive folder: keep large intermediate files in `data/interim/` as parquet, and do not
  write temp files elsewhere in the tree.
- Solver: Gurobi if a license is available, otherwise HiGHS (`highspy`). Not needed for preprocessing.

## Conventions

- Layout: `data/raw/`, `data/interim/` (parquet), `data/instances/`, `src/`, `notebooks/` (exploration only), `tests/`.
- Every step is a function with a docstring; a CLI `python -m src.make_instance --config config.yaml --name M1` runs 1–10.
- Write a `pytest` test for each step's key invariant (e.g. no leg with block ≤ 0, rotations continuous, baseline feasible).
- Print a short summary after each step (row counts, dropped rows and why). Never silently drop data.
- `data/` is in `.gitignore`.
