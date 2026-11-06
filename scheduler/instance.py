"""Load one day's scheduling problem: flights, aircraft start positions, turnaround times,
connecting demand at HNL, and the real Hawaiian schedule (used only for comparison)."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HUB = "HNL"
ALL_AIRPORTS = ["HNL", "OGG", "LIH", "KOA", "ITO"]


@dataclass
class Settings:
    """Model parameters (times in minutes after midnight)."""
    grid: int = 5                       # departure times are multiples of this
    day: Tuple[int, int] = (330, 1350)  # 05:30-22:30: depart at/after, arrive at/before
    direct: Tuple[int, int] = (480, 1080)  # 08:00-18:00 for island-to-island hops
    mct: int = 25                       # minimum connection time at HNL
    hub_cap: Optional[int] = 4          # max HNL departures (and arrivals) per window; None = off
    hub_window: int = 15
    lam_a: float = 20000.0              # weight per aircraft (pax-min)
    lam_s: float = 5.0                  # weight per minute of spacing shortfall
    penalty: float = 240.0              # pax-min per missed connecting passenger
    min_market: float = 1.0             # drop connecting markets below this many pax/day
    fix_aircraft: Optional[int] = None  # if set, use exactly this many aircraft
    max_aircraft: Optional[int] = None  # if set, use at most this many aircraft


@dataclass
class Flight:
    id: str
    origin: str
    dest: str
    block: int

    @property
    def is_direct(self) -> bool:
        return HUB not in (self.origin, self.dest)


@dataclass
class Instance:
    name: str
    airports: List[str]
    flights: Dict[str, Flight]
    tau: Dict[str, int]                    # minimum turnaround at each airport
    start: Dict[str, int]                  # aircraft parked at each airport at day start
    demand: Dict[Tuple[str, str], float]   # connecting pax/day X -> HNL -> Y
    settings: Settings
    real_dep: Dict[str, int] = field(default_factory=dict)
    real_rotations: List[List[str]] = field(default_factory=list)

    # ---- helpers used by both the model and the checker ----
    def window(self, fid: str) -> Tuple[int, int]:
        """(earliest departure, latest arrival) allowed for a flight."""
        f, s = self.flights[fid], self.settings
        return s.direct if f.is_direct else s.day

    def dep_range(self, fid: str) -> Tuple[int, int]:
        """Earliest and latest departure on the grid."""
        lo, hi = self.window(fid)
        g = self.settings.grid
        lo = -(-lo // g) * g
        hi = ((hi - self.flights[fid].block) // g) * g
        return lo, hi

    def routes(self) -> Dict[Tuple[str, str], List[str]]:
        """Flights per route, labelled in real-departure order (a labelling only:
        the model is free to choose any times, it just keeps this order)."""
        r = defaultdict(list)
        for fid in sorted(self.flights, key=lambda x: (self.real_dep.get(x, 0), x)):
            f = self.flights[fid]
            r[(f.origin, f.dest)].append(fid)
        return dict(r)

    def target_gap(self, route: Tuple[str, str], n: int) -> int:
        """Ideal spacing between consecutive flights on a route: window length / count."""
        lo, hi = self.settings.direct if HUB not in route else self.settings.day
        return int(round((hi - lo) / n))

    def inbound(self, X: str) -> List[str]:
        return [i for i, f in self.flights.items() if f.origin == X and f.dest == HUB]

    def outbound(self, Y: str) -> List[str]:
        return [j for j, f in self.flights.items() if f.origin == HUB and f.dest == Y]

    def connecting_load(self) -> Dict[Tuple[str, str], float]:
        """q_iY: connecting pax on inbound flight i bound for Y (market demand split evenly
        over the market's inbound flights)."""
        q = {}
        for (X, Y), pax in self.demand.items():
            ins = self.inbound(X)
            for i in ins:
                q[(i, Y)] = pax / len(ins)
        return q


def load_instance(airports: Optional[List[str]] = None, settings: Optional[Settings] = None,
                  day_dir: Path = ROOT / "data/instances/M1",
                  demand_csv: Path = ROOT / "data/processed/od_demand.csv") -> Instance:
    airports = sorted(airports or ALL_AIRPORTS)
    if HUB not in airports:
        raise ValueError("the airport list must include HNL")
    settings = settings or Settings()
    keep = set(airports)

    legs = pd.read_csv(day_dir / "legs.csv")
    legs = legs[legs.origin.isin(keep) & legs.dest.isin(keep)]
    flights = {r.leg_id: Flight(r.leg_id, r.origin, r.dest, int(r.block_min))
               for r in legs.itertuples()}

    params = json.loads((day_dir / "params.json").read_text())
    tau = {a: int(params["tau"][a]) for a in airports}

    # real schedule, restricted to the kept flights
    base = pd.read_csv(day_dir / "baseline.csv").sort_values(["tail", "seq"])
    base = base[base.leg_id.isin(flights)]
    real_dep = {r.leg_id: int(r.dep_min) for r in base.itertuples()}
    real_rot = [list(g.leg_id) for _, g in base.groupby("tail", sort=False)]

    # aircraft start positions = where each real aircraft's first (kept) flight leaves from
    start = Counter(flights[rot[0]].origin for rot in real_rot)
    start = {a: start.get(a, 0) for a in airports}

    od = pd.read_csv(demand_csv)
    od = od[od.origin.isin(keep) & od.dest.isin(keep) & (od.origin != HUB) & (od.dest != HUB)
            & (od.via_HNL_pax_per_day >= settings.min_market)]
    demand = {(r.origin, r.dest): float(r.via_HNL_pax_per_day) for r in od.itertuples()}

    name = "all" if keep == set(ALL_AIRPORTS) else "-".join(airports)
    return Instance(name, airports, flights, tau, start, demand, settings, real_dep, real_rot)
