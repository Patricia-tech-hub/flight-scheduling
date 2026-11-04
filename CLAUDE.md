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
5. **Rotations**: sort each tail's legs by departure; check continuity (dest of leg k == origin of leg k+1); flag breaks. Derive real fleet size K, start/end airport per tail, and observed ground times (report the distribution). **Aircraft turnaround τ is per station, applied at the station where the aircraft lands** (the arriving leg's dest): τ = {HNL: 35, LIH: 28, ITO: 29, OGG: 30, KOA: 30} min (from the observed per-station 5th percentiles; HNL is higher). Rotations, baseline, arcs, big-M and validation all use τ of the landing station.
6. **Baseline KPIs**: aircraft used, block hours per aircraft, turns below τ, transfer waiting under the real timetable (needs step 8's C, so it runs after step 8).
7. **Transfer demand**: read `db1c_coupon_HI_202509.csv`; within each ItinID, find consecutive coupons (SeqNum k, k+1) X→HNL then HNL→Y with X≠Y and **no trip break at HNL**. Coding (checked on the data): **`Trip_Break_Provisional` empty on coupon k = connection at HNL**; X = trip break (stopover). It agrees 100% with `MktID` changes and with dwell times; the final `Trip_Break` field misclassifies ~1,060 short-dwell same-market connections as stopovers and is kept only as a robustness option (`transfers.connection_rule: final`). X→HNL→X pairs are returns, never transfers. `CouponType` is always "A" (uninformative). Passengers per (X,Y) × 2.5 / 30 days. Report how many itineraries were classed as connections vs stopovers.
8. **Allocate to leg pairs**: drop markets below 1 transfer pax/day (removes ITO↔KOA); split each market's daily flow equally over its inbound X→HNL legs that have a feasible connection; pair each with the first outbound HNL→Y leg with MCT ≤ gap ≤ Δmax in the real schedule. **Apply the 85% coverage within each market** (pairs ordered by weight, then shortest gap), not globally. Output = transfer set C with weights w_ij.
9. **Model parameters**: slot length 5 min; departure window ±60 min around real time; hub capacity per slot = max real HNL departures (and arrivals) in any 15-min bucket; arc set of possible aircraft connections; tight per-arc big-M.
10. **Write + validate**: write the instance files below, then check that the real schedule (times + rotations) satisfies every model constraint. If it does not, a parameter or the pipeline is wrong — fix before moving on.

All tunable numbers live in `config.yaml` (τ per station, passenger MCT=25 with sensitivity values 30 and 35, Δmax=180, window=60, slot=5, coverage=0.85 per market, min market flow=1 pax/day, connection rule, planning day 2025-09-02, second day 2025-09-16 for M3) — never hard-code them.

## Outputs (`data/instances/<name>/`)

- `legs.csv`: `leg_id,origin,dest,block_min,pref_dep_min,win_lo_min,win_hi_min,tail_baseline`
- `transfers.csv`: `in_leg_id,out_leg_id,market_od,weight_pax_per_day,gap_lo_min,gap_hi_min`
- `params.json`: tau, mct, dmax, K, start_avail, slot_min, cap_dep/cap_arr by slot, transfers_mode, objective weights wait, missed, deviation
- `baseline.csv`: real departure times and tail sequence per leg
- `arcs.csv`: `from_leg,to_leg,station,tau_min,big_m` (aircraft connection arcs with per-arc big-M)

The model these files encode (variables, constraints (1)–(8), objective) is documented in `src/model_params.py`.

Instances: S1 (HNL+OGG, morning, 10–15 legs), S2 (+LIH, 15–25), S3 (all five, morning half-day, 25–40),
S4a/S4b (= S3 with ±30/±90 windows), M1 (full day ±60), M2 (full day ±120), M3 (second full day 2025-09-16, ±60).
Cut-offs per instance are in `config.yaml`. When cutting a time span, fix each aircraft's starting airport to where its tail really was;
per tail, keep only the continuous prefix of its in-network legs before the cut-off.

## Environment (Windows)

- Conda env `flightsched` (see `environment.yml`). Shell commands may not run inside the activated env, so call
  its Python explicitly: `C:\Users\patri\anaconda3\envs\flightsched\python.exe`. Install extra packages with that
  Python's `-m pip`, and add them to `environment.yml`.
- The project lives in a OneDrive folder: keep large intermediate files in `data/interim/` as parquet, and do not
  write temp files elsewhere in the tree.
- Solvers: OR-Tools (`ortools`) and HiGHS (`highspy`); no Gurobi license. Not needed for preprocessing.

## Hand-off (preprocessing is done)

- `DATA.md` documents every instance, file, column, assumption and the agreed model for the MIP/heuristic team.
- `src/instance.py`: `load_instance(name)` → `Instance` dataclass (legs, transfers, arcs, big_m, params, baseline_schedule).
- `src/evaluate.py`: `evaluate(instance, schedule, weights=None, transfers_mode=None, k_exact=None)`. Feasibility comes
  from `src.write_instance.validate_schedule`, the single source of truth also used for the step-10 baseline check.
- Agreed model: soft transfers (`transfers.transfers_mode: soft`, missed penalty 240 pax-min per passenger, sensitivity
  180/360); objective = waiting + 240·missed pax + 0.1·deviation; fixed-K runs on M1 at K = 15, 14, 13.
- Sensitivity variants are instances with `overrides` in `config.yaml` (built: `M1_mct35`, `M1_finalbreak`).

## Conventions

- Layout: `data/raw/`, `data/interim/` (parquet), `data/instances/`, `src/`, `notebooks/` (exploration only), `tests/`.
- Every step is a function with a docstring; a CLI `python -m src.make_instance --config config.yaml --name M1` runs 1–10.
- Write a `pytest` test for each step's key invariant (e.g. no leg with block ≤ 0, rotations continuous, baseline feasible).
- Print a short summary after each step (row counts, dropped rows and why). Never silently drop data.
- Git: `data/raw/` and `data/interim/` are in `.gitignore` (large, never committed). `data/instances/` **is tracked**
  (small, model-ready files for the MIP/heuristic team): after changing the pipeline or `config.yaml`, rebuild with
  `--name all`, run the tests, and commit the regenerated instances together with the code change.
