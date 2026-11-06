"""Check any schedule against the model's rules and compute its KPIs.

Independent of the optimizer: it only sees departure times and aircraft rotations, so it can
score the optimized schedule and the real Hawaiian schedule with the same yardstick.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List

from .instance import HUB, Instance


def evaluate(inst: Instance, dep: Dict[str, int], rotations: List[List[str]]) -> dict:
    s, F = inst.settings, inst.flights
    arr = {i: dep[i] + F[i].block for i in dep}
    bad: List[str] = []

    # each flight flown exactly once
    flown = Counter(i for rot in rotations for i in rot)
    for i in F:
        if flown[i] != 1:
            bad.append(f"{i} flown {flown[i]} times")

    # operating hours
    for i in F:
        lo, hi = inst.window(i)
        if i in dep and not (dep[i] >= lo and arr[i] <= hi):
            bad.append(f"{i} outside hours ({dep[i]}-{arr[i]})")

    # rotations: continuity and turnaround
    for rot in rotations:
        for a, b in zip(rot, rot[1:]):
            if F[a].dest != F[b].origin:
                bad.append(f"rotation break {a}({F[a].dest}) -> {b}({F[b].origin})")
            elif dep[b] < arr[a] + inst.tau[F[a].dest]:
                bad.append(f"turnaround too short {a} -> {b}")

    # aircraft start / end positions
    starts = Counter(F[r[0]].origin for r in rotations if r)
    ends = Counter(F[r[-1]].dest for r in rotations if r)
    for a in inst.airports:
        if starts[a] > inst.start[a]:
            bad.append(f"{starts[a]} aircraft start at {a}, only {inst.start[a]} there")
        if ends[a] != starts[a]:
            bad.append(f"{a}: {starts[a]} aircraft start but {ends[a]} end there")

    # hub capacity
    if s.hub_cap is not None:
        for label, times in (("departures", [dep[i] for i in F if F[i].origin == HUB]),
                             ("arrivals", [arr[i] for i in F if F[i].dest == HUB])):
            times = sorted(times)
            for k, t0 in enumerate(times):
                n = sum(1 for t in times[k:] if t < t0 + s.hub_window)
                if n > s.hub_cap:
                    bad.append(f"{n} HNL {label} in {s.hub_window} min from {t0}")
                    break

    # ---- KPIs ----
    shortfall = 0
    for route, fids in inst.routes().items():
        if len(fids) < 2:
            continue
        g = inst.target_gap(route, len(fids))
        times = sorted(dep[i] for i in fids)
        shortfall += sum(max(0, g - (b - a)) for a, b in zip(times, times[1:]))

    # each connecting group takes the earliest onward flight it can make
    q = inst.connecting_load()
    outs = defaultdict(list)
    for j, f in F.items():
        if f.origin == HUB:
            outs[f.dest].append(dep[j])
    wait = missed = made = 0.0
    for (i, Y), pax in q.items():
        ok = [t for t in outs[Y] if t >= arr[i] + s.mct]
        if ok:
            wait += pax * (min(ok) - arr[i])
            made += pax
        else:
            missed += pax

    n_air = sum(1 for r in rotations if r)
    objective = s.lam_a * n_air + s.lam_s * shortfall + wait + s.penalty * missed
    return dict(
        feasible=not bad, violations=bad,
        aircraft=n_air,
        spacing_shortfall_min=shortfall,
        connecting_pax=round(made + missed, 1),
        wait_pax_min=round(wait, 1),
        avg_wait_min=round(wait / made, 1) if made else None,
        missed_pax=round(missed, 1),
        objective=round(objective, 1),
    )
