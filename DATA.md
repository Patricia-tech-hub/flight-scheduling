# Data hand-off: Hawaiian inter-island flight-scheduling instances

Model-ready instances for the timetabling + aircraft-routing problem adapted from Kepir et al. (2016),
*Flight-Scheduling Optimization and Automation for AnadoluJet*, Interfaces 46(4). This document covers what
preprocessing produced. Building the MIP (OR-Tools / HiGHS) and the heuristic is the next stage.

- Network: Hawaiian Airlines (HA) Boeing 717-200 inter-island flights between **HNL** (hub), **OGG**, **LIH**, **KOA**
  and **ITO**. All five airports are on Hawaii time (UTC−10, no DST), so there is no time-zone handling.
- Times are **minutes after midnight, Hawaii local time**, on the scheduled (CRS) timetable.
- Planning day: **Tue 2025-09-02**. Second day for M3: **Tue 2025-09-16**. Every Tuesday in September has the same timetable.

## Getting started

1. Clone the repository. The instance files in `data/instances/` are tracked in git, so no raw data is needed.
2. Create the environment: `conda env create -f environment.yml`, then `conda activate flightsched`.
3. Optionally run `python -m pytest tests`. Without `data/raw/`, the tests that rebuild from raw data are skipped. The instance and `evaluate` tests run.
4. From the repository root, run the quick-start example below. It should print `feasible: True` and `objective: 14913.651`.
5. Pass every MIP or heuristic solution to `evaluate` (use `k_exact=K` for fixed-K runs).

## Quick start

```python
from src.instance import load_instance
from src.evaluate import evaluate

inst = load_instance("M1")                      # data/instances/M1/
sched = inst.baseline_schedule                  # Schedule(dep={leg_id: min}, rotations=[[leg_id, ...], ...])
res = evaluate(inst, sched)                     # soft transfers, weights 1 / 240 / 0.1 from params.json
print("feasible:", res["feasible"], "| violations:", len(res["violations"]))
print("objective:", res["objective"])
for k, v in res["kpis"].items():
    if not isinstance(v, dict):
        print(f"  {k}: {v}")
```

Run it from the repository root. It prints `feasible: True | violations: 0`, `objective: 14913.651`, 15 aircraft,
132 connections made carrying 284.75 transfer passengers a day, and an average wait of 52.37 min.

A solution from the MIP or heuristic is passed in the same form:
`Schedule(dep={"HA113": 336, ...}, rotations=[["HA113", "HA104", ...], ...])`.
Use one rotation per aircraft, list its legs in flying order, and give every leg exactly one rotation and one departure time.

## Instances

| Instance | Day | Airports | Legs departing before | Window | Legs | K | Aircraft available at start | End balance | Transfer pairs | Transfer pax/day | Arcs (with M>0) | Binaries x+y+u+v+z = total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 | 09-02 | HNL, OGG | 11:00 | ±60 | 14 | 7 | HNL 4, OGG 3 | no | 0 | 0 | 61 | 350+61+14+14+0 = **439** |
| S2 | 09-02 | HNL, OGG, LIH | 10:00 | ±60 | 21 | 11 | HNL 7, OGG 2, LIH 2 | no | 6 | 13.3 | 104 | 525+104+21+21+6 = **677** |
| S3 | 09-02 | all 5 | 10:00 | ±60 | 38 | 13 | HNL 7, KOA 2, LIH 2, OGG 1, ITO 1 | no | 26 | 59.0 | 251 | 950+251+38+38+26 = **1,303** |
| S4a | 09-02 | all 5 | 10:00 | ±30 | 38 | 13 | as S3 | no | 26 | 59.0 | 166 | 494+166+38+38+26 = **762** |
| S4b | 09-02 | all 5 | 10:00 | ±90 | 38 | 13 | as S3 | no | 26 | 59.0 | 312 | 1406+312+38+38+26 = **1,820** |
| **M1** | 09-02 | all 5 | full day | ±60 | 140 | 15 | HNL 8, OGG 2, KOA 2, LIH 2, ITO 1 | yes | 132 | 284.8 | 2,976 (1,284) | 3500+2976+140+140+132 = **6,888** |
| M2 | 09-02 | all 5 | full day | ±120 | 140 | 15 | as M1 | yes | 132 | 284.8 | 3,601 | 6860+3601+140+140+132 = **10,873** |
| M3 | 09-16 | all 5 | full day | ±60 | 140 | 16 | HNL 9, OGG 2, KOA 2, LIH 2, ITO 1 | yes | 132 | 284.8 | 2,976 | **6,888** |
| M1_mct35 | 09-02 | all 5 | full day | ±60 | 140 | 15 | as M1 | yes | 132 | 285.9 | 2,976 | **6,888** |
| M1_finalbreak | 09-02 | all 5 | full day | ±60 | 140 | 15 | as M1 | yes | 86 | 213.6 | 2,976 | **6,842** |

Hub capacity is 4 departures and 4 arrivals at HNL in any rolling 15-minute window, for every instance.
The variant instances are M1 with one setting changed: `M1_mct35` uses passenger MCT = 35 min, and `M1_finalbreak`
classifies connections with the final `Trip_Break` field (see Assumptions).

The S instances are morning cuts of 9/2. For each tail I keep its legs inside the instance's airports that depart before
the cut-off, for as long as they connect (each leg starts where the previous one ended). Each aircraft starts where its
tail really was. If a tail briefly leaves the sub-network (e.g. HNL→KOA→HNL in S1), the model sees that aircraft as idle at
HNL during the trip. This is an approximation, and it only affects S1 and S2.

## Files (`data/instances/<name>/`)

### `legs.csv`: one row per flight leg
| Column | Unit | Meaning |
|---|---|---|
| `leg_id` | – | `HA<flight number>` (unique within the day; a repeated number would get `_2`) |
| `origin`, `dest` | IATA | departure and arrival airport |
| `block_min` | min | scheduled block time = BTS `CRS_ELAPSED_TIME` (35–58 min) |
| `pref_dep_min` | min after midnight | real scheduled departure (BTS `CRS_DEP_TIME`) |
| `win_lo_min`, `win_hi_min` | min after midnight | departure window = `pref_dep_min` ∓ window |
| `tail_baseline` | FAA N-number | the aircraft that really flew the leg |

Allowed departure times are `pref_dep_min + 5k` inside the window (25 options at ±60, 49 at ±120). `inst.dep_options(leg_id)` lists them.
Arrival = departure + `block_min`.

### `transfers.csv`: the transfer set C (passenger connections at HNL)
| Column | Unit | Meaning |
|---|---|---|
| `in_leg_id` | – | inbound leg X→HNL |
| `out_leg_id` | – | outbound leg HNL→Y |
| `market_od` | `X-Y` | passenger market |
| `weight_pax_per_day` | passengers/day | w_ij, average daily transfer passengers on this pair |
| `gap_lo_min`, `gap_hi_min` | min | smallest and largest possible gap `dep_out − arr_in` over the two windows (for tight big-Ms on z_ij) |

### `arcs.csv`: possible aircraft connections A
| Column | Unit | Meaning |
|---|---|---|
| `from_leg`, `to_leg` | – | the aircraft may fly `to_leg` right after `from_leg` (`dest(from) = origin(to)`, and some times in the windows fit) |
| `station` | IATA | where `from_leg` lands, i.e. where the turnaround happens |
| `tau_min` | min | minimum turnaround τ at that station |
| `big_m` | min | tightest valid M for `t_to ≥ t_from + block_from + τ − M(1 − y)`, = max(0, hi_from + block_from + τ − lo_to). M = 0 means the constraint can never bind and can be dropped. |

### `baseline.csv`: the real schedule
| Column | Unit | Meaning |
|---|---|---|
| `leg_id` | – | leg |
| `tail` | FAA N-number | real aircraft |
| `seq` | – | 0-based position in that aircraft's day |
| `dep_min`, `arr_min` | min after midnight | real scheduled departure / arrival |

### `params.json`
| Key | Meaning |
|---|---|
| `name`, `day`, `airports`, `hub`, `dep_before`, `window_min` | instance definition |
| `tau` | minimum turnaround per landing station {HNL 35, LIH 28, ITO 29, OGG 30, KOA 30} min |
| `mct`, `dmax` | passenger connection window at HNL: 25 and 180 min |
| `connection_rule`, `transfers_mode` | `provisional`/`final` (how the demand was built); `soft`/`hard` |
| `K` | number of aircraft in the real schedule (upper bound / fixed-K value) |
| `start_avail` | aircraft available per airport at the start of the day (the real tails' first origins) |
| `end_balance` | if true, aircraft must end at the airports they started from, in the same numbers (daily repeat); full-day instances only |
| `slot_min` | 5: departure-option step and capacity slot length |
| `hub_cap_bucket_min` | 15: rolling capacity window (3 slots) |
| `cap_dep`, `cap_arr` | capacity per absolute 5-min slot σ = ⌊minute/5⌋ from `cap_slot_origin_min` = 0 (constant 4) |
| `cap_dep_value`, `cap_arr_value` | the same value as a scalar |
| `objective` | weights `wait` 1.0, `missed` 240, `deviation` 0.1 |
| `sensitivity` | values to test: MCT 25/30/35, rule provisional/final, missed penalty 180/240/360 |
| `overrides` | config changes for this variant (e.g. `{"transfers.mct_min": 35}`) |
| `counts` | legs, K, transfer pairs, arcs, binary counts by type, arcs with M > 0 |

## Sources

| Source | File | Used for |
|---|---|---|
| BTS Reporting Carrier On-Time Performance, September 2025 (TranStats) | `data/raw/T_ONTIME_REPORTING.csv` | legs, scheduled times, block times, tails |
| BTS DB1C (Airline Origin & Destination Survey, 40% ticket sample) Coupon file, September 2025; one row = one sampled passenger coupon | `data/raw/db1c_coupon_HI_202509.csv`, extracted by `src/stream_db1c.py` | transfer demand at HNL |
| FAA Releasable Aircraft Database: `MASTER.txt` + `ACFTREF.txt` | `data/raw/` | tail number → aircraft model (717-200) |

## Assumptions (all values in `config.yaml`)

| Assumption | Value | Basis |
|---|---|---|
| Carrier, airports, fleet | HA; HNL, OGG, LIH, KOA, ITO; 717-200 | project scope |
| Planning day | Tue 2025-09-02 | Tue/Wed/Thu day with the median leg count (140). Every Tuesday has 140 legs and the earliest was taken. |
| Second day (M3) | Tue 2025-09-16 | same timetable, different tail assignment (K = 16) |
| Cancelled legs | kept (scheduled times) | the 8 cancelled legs in the month have no tail and fall out in the fleet join |
| Turnaround τ | HNL 35, LIH 28, ITO 29, OGG 30, KOA 30 min, at the landing station | observed 5th percentiles of ground time per station (Sep 2025). On 9/2 and 9/16 no real turn is below τ; across the month 24 HNL turns are (probably aircraft swaps). |
| Passenger MCT / Δmax | 25 / 180 min | 16% of observed DB1C connections dwell < 30 min at HNL; sensitivity 30 and 35 |
| Connection coding | `Trip_Break_Provisional` empty on the X→HNL coupon = connection | agrees 100% with `MktID` market splits and with dwell times. The final `Trip_Break` flags ~1,060 short-dwell same-market connections as stopovers and is the robustness option (`M1_finalbreak`). X→HNL→X = return, never a transfer. |
| Demand scaling | passengers × 2.5 / 30 | 40% sample, 30 days |
| Market filter | ≥ 1 transfer pax/day | removes ITO↔KOA (0.25 and 0.08 pax/day) |
| Allocation | each market's flow split equally over its inbound legs that have a feasible connection; each paired with the first outbound with MCT ≤ gap ≤ Δmax in the real schedule | — |
| Coverage | within each market, keep pairs covering ≥ 85% of its passengers | weights are equal within a market, so the cut keeps the shortest connections |
| Departure options | real time ± window in 5-min steps | ±60 default; ±30/±90 (S4a/b), ±120 (M2) |
| Hub capacity | 4 departures and 4 arrivals at HNL per rolling 15 min | max observed on the real full day (also used for the cut instances) |
| Fleet | K = real number of tails; start airports = real | end balance on full-day instances so the schedule repeats daily |

## Preprocessing steps (`python -m src.make_instance --config config.yaml --name all`)

1. **Load** the BTS on-time file (562,439 rows, all US carriers, Sep 2025) and parse dates.
2. **Filter** to HA with both ends in the 5 airports: 4,204 legs (136–148 per day, weekly pattern). Choose the planning day (above).
3. **Fleet join** via FAA MASTER → ACFTREF: all 19 HA tails are 717-200. 8 legs dropped (cancelled, no tail number), logged in `data/interim/dropped_legs.csv`.
4. **Times**: `hhmm` → minutes; block = arrival − departure, matching `CRS_ELAPSED_TIME` on every leg. No leg crosses midnight.
5. **Rotations** per tail and day: 9/2 and 9/16 have no breaks, overlaps or turns below τ. The month has 6 breaks and 10 overlaps on other days (aircraft swaps). K = 15 on 9/2.
6. **Baseline KPIs** (computed after step 8): table below.
7. **Transfer demand** from DB1C: 18,046 consecutive X→HNL→Y coupon pairs are 3,892 connections (3,067 itineraries), 194 stopovers (193) and 13,960 returns X→HNL→X (13,951). That gives 324.3 transfer pax/day in 12 markets.
8. **Allocation** to leg pairs on the instance day: 151 feasible pairs, of which 132 are kept, carrying 284.8 pax/day (87.8% of demand).
9. **Model parameters**: departure options, hub capacity, arcs, big-M (`src/model_params.py`, which also states the full formulation).
10. **Write + validate**: files are written, read back, and the real schedule is checked against every constraint with `validate_schedule`, transfers in hard mode. **All instances: 0 violations.**

## Baseline KPIs (real schedule, `evaluate`, soft mode, default weights)

| Instance | Aircraft | Block h/aircraft (mean) | Connections made (pairs / pax) | Missed | Avg wait (min) | Total wait (pax-min) | Deviation (min) | Objective |
|---|---|---|---|---|---|---|---|---|
| S1 | 7 | 1.39 | 0 / 0 | 0 | – | 0 | 0 | 0.0 |
| S2 | 11 | 1.30 | 6 / 13.31 | 0 | 53.56 | 712.85 | 0 | 712.85 |
| S3, S4a, S4b | 13 | 2.20 | 26 / 59.02 | 0 | 50.86 | 3,001.34 | 0 | 3,001.34 |
| **M1**, M2 | 15 | 7.00 (3.83–8.88; 104.98 total) | 132 / 284.75 | 0 | 52.37 | 14,913.65 | 0 | **14,913.65** |
| M3 | 16 | 6.56 | 132 / 284.75 | 0 | 52.37 | 14,913.65 | 0 | 14,913.65 |
| M1_mct35 | 15 | 7.00 | 132 / 285.90 | 0 | 64.40 | 18,410.59 | 0 | 18,410.59 |
| M1_finalbreak | 15 | 7.00 | 86 / 213.64 | 0 | 53.45 | 11,418.15 | 0 | 11,418.15 |

By construction the baseline makes every connection: pairs were built from the real schedule.

## Agreed model for the MIP/heuristic team

**Decision variables.** x[i,k] picks departure option k of leg i. y[i,j] is 1 if the aircraft flying i flies j next
((i,j) ∈ arcs). u[j] / v[i] mark the first / last leg of an aircraft. **z[i,j] is 1 if transfer pair (i,j) is made.**

**Constraints.** These are numbered as in `src/model_params.py` and in the violation messages of `evaluate`.

1. Each leg departs at exactly one option.
2. Each leg has one predecessor (a leg or start).
3. Each leg has one successor (a leg or end).
4. Starts per airport ≤ `start_avail`.
5. End balance per airport (full-day instances).
6. Turnaround `t_j ≥ t_i + b_i + τ(dest_i) − M_ij(1 − y_ij)` with `big_m` from `arcs.csv`.
7. HNL departures and arrivals ≤ 4 in every rolling 15-min window.
8. Transfers are **SOFT**: z_ij = 1 is allowed only if `mct ≤ gap_ij ≤ dmax`. Use `gap_lo_min`/`gap_hi_min` for the big-Ms.
9. Fleet size: Σ u = K.

**Objective.** With K fixed:

  minimise   1 · Σ_C w_ij · gap_ij · z_ij  +  **240** · Σ_C w_ij (1 − z_ij)  +  0.1 · Σ_i |t_i − pref_i|

That is: transfer waiting of made connections in pax-minutes, plus 240 pax-minutes per missed transfer passenger, plus
0.1 per minute of departure deviation. Linearise the waiting term with ω_ij ≥ gap_ij − gap_hi_min·(1 − z_ij), ω_ij ≥ 0,
and cost w_ij·ω_ij. Test the missed penalty at **180 and 360** as well: `evaluate(inst, s, weights={"missed": 180})`.

**Hard transfers** are the alternative (`transfers_mode: hard` in config, or `evaluate(..., transfers_mode="hard")`).
Every pair must then be made, and a missed pair is listed as a violation. *Check this choice (soft vs hard) against
the full Kepir et al. (2016) paper before final runs.*

**K and the main experiment.**
1. First compute the **minimum K** that covers all 140 legs of M1, ignoring transfers: minimise Σ u subject to (1)–(7) and (9) as ≤.
2. Then run **fixed-K experiments on M1 at K = 15, 14, 13**, minimising the objective with exactly K aircraft.
   `evaluate(inst, s, k_exact=14)` checks the aircraft count.
3. `start_avail` caps the starts per airport at the real counts, and end balance still applies.

**Checking solutions.** Pass every MIP or heuristic solution through `evaluate`. It uses the same constraint checker
that validated the baseline, so the MIP and the heuristic are judged identically. One call on M1 takes about 60 ms.

**Optional extension.** Instead of a fixed (inbound, outbound) pair, let transfer passengers take the earliest feasible
HNL→Y flight after their arrival. The pair would then be re-chosen when times change, rather than being missed.

## Sensitivity options (`config.yaml` → `sensitivity`)

| Option | Values (default first) | How to use |
|---|---|---|
| MCT | 25, 30, 35 | instance variants. `M1_mct35` is built; add e.g. `M1_mct30: {overrides: {transfers.mct_min: 30}}` under `instances` and rebuild |
| Connection rule | provisional, final | `M1_finalbreak` is built |
| Missed penalty | 240, 180, 360 | evaluation weight only: `evaluate(inst, s, weights={"missed": 360})` |
| Transfer mode | soft, hard | `evaluate(..., transfers_mode="hard")` |

## Rebuilding from raw data

Only needed to change or regenerate instances. `data/instances/` is in git, but `data/raw/` and `data/interim/` are not.
To rebuild, put the four raw files in `data/raw/` (see Sources; the DB1C file comes from
`python -m src.stream_db1c "<BTS Coupon zip URL>" data/raw/db1c_coupon_HI_202509.csv`), then run:

```
python -m src.make_instance --config config.yaml --name all
python -m pytest tests
```

Commit the regenerated `data/instances/` together with the code or config change that produced it.
