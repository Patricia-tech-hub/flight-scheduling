# MIP model — HA inter-island flight scheduling (M1)

Timetabling + aircraft-routing optimization for **Hawaiian Airlines** inter-island service
(HNL hub, Boeing 717-200), adapted from Kepir et al. (2016). This is the **model stage** — the
preprocessing that builds the instances lives in the repo's `src/` and `data/`.

**Full model:** [`formulation.pdf`](formulation.pdf) · **Results write-up:** [`results/M1_KPIs.pdf`](results/M1_KPIs.pdf)

## Objective (single combined goal)

```
min   lambda_A * N  +  sum_{(i,j) in C} w_ij * (t_j - t_i - b_i)  +  lambda_dev * sum_i |t_i - p_i|
```

- `N = sum_i u_i` = **number of aircraft** (anonymous rotations; 717s interchangeable).
- middle term = **connecting-passenger waiting** at HNL; **all 132 connections hard-made** (`gap >= mct`, `dmax` dropped).
- last term = small regularizer keeping departures near the published times.

Constraints: one departure option per leg; one predecessor/successor (rotations); starts per airport
`<= start_avail`; daily end-balance; reified turnaround (no big-M); hub capacity 4 dep / 4 arr per rolling
15-min window. No operating-hour / overnight / spacing constraints (dropped for HA).

## M1 result (vs the real schedule)

The optimized schedule **beats the airline's real schedule on every axis** — fewer aircraft *and* less passenger waiting:

| | baseline (real schedule) | optimized |
|---|--:|--:|
| aircraft | 15 | **12** |
| connection waiting (pax-min) | 14,914 | **12,420** |
| avg wait per transfer pax (min) | 52.4 | **43.6** |
| departure deviation (total min) | 0 | 4,395 |
| legs retimed | 0 | 124 of 140 |
| connections made (of 132) | 132 | **132** |

0 constraint violations under the repo's own validator — 3 fewer aircraft and ~17% less connecting-passenger
waiting at the same time.

**Not certified optimal.** This is a strong *feasible* solution, not a proven optimum: on the full 140-leg
instance CP-SAT's lower bound stays loose, so optimality can't be certified in practical time (the source paper
didn't attempt a proof either). For an exact benchmark we separately solve a reduced three-island sub-network
(HNL+OGG+KOA) to certified optimality. `lambda_A` is the fleet-vs-wait dial (raise it to push fleet harder, lower
it to favor shorter waits).

## Layout

```
mip/
├── formulation.pdf            the model, every constraint explained
├── requirements.txt
├── model/                     code
│   ├── scheduler.py           CP-SAT model + solve
│   ├── report.py              schedule xlsx + KPI/deviation tables
│   ├── gantt.py               Gantt figure
│   ├── kpis_pdf.py            KPIs PDF (matplotlib, no LaTeX)
│   ├── outputs.py             writes all results/ files
│   ├── run_M1.py              solve M1 (deterministic) → results/
│   ├── make_reports.py        rebuild results/ from the saved solution (no solve)
│   └── repo_paths.py          locates the repo (portable)
├── notebooks/
│   └── M1_flight_scheduling.ipynb
└── results/
    ├── M1_solution.json       the solution (reference / source of truth)
    ├── M1_schedule.xlsx       schedule + KPIs + deviations + per-connection detail
    ├── M1_gantt.pdf           visual schedule (one lane per aircraft)
    └── M1_KPIs.pdf            KPIs + deviations + Gantt
```

## Reproduce

```bash
pip install -r requirements.txt
python model/make_reports.py    # rebuild xlsx/Gantt/KPIs from results/M1_solution.json (no solve — deterministic)
python model/run_M1.py          # re-solve with the parallel search (keeps the committed solution unless it finds better)
```

**Reproducibility.** `results/M1_solution.json` is the committed source of truth — the best schedule we found
(12 aircraft, 12,420 pax-min). `make_reports.py` rebuilds every output file from it deterministically, so anyone
regenerates the **identical** schedule, Gantt and KPIs, and the validator independently confirms it (0 violations,
all 132 connections). `run_M1.py` *re-derives* a solution with CP-SAT's parallel portfolio (8 workers); the portfolio
is not bit-reproducible across machines, so a re-run may land on a different schedule of similar quality — it therefore
keeps the committed solution unless it finds a strictly better one. (A single-worker deterministic solve is fully
reproducible but settles higher, ~17,000 pax-min; the committed value needs the portfolio search.)

This folder must sit **inside the flight-scheduling repo** (it imports the repo's `src/` and reads
`data/instances/`). The repo root is auto-detected; override with `FLIGHT_SCHED_ROOT=/path/to/repo`.
