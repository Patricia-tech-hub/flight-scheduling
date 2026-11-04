"""Load a model-ready instance for the MIP / heuristic.

    from src.instance import load_instance
    inst = load_instance("M1")
    inst.legs            # DataFrame, one row per leg (see DATA.md)
    inst.baseline_schedule.dep["HA123"], inst.baseline_schedule.rotations[0]
"""
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.write_instance import read_instance


@dataclass
class Schedule:
    """A solution: departure time (minutes after midnight) per leg_id, and
    the aircraft rotations as ordered lists of leg_ids (one list per aircraft)."""
    dep: dict[str, int]
    rotations: list[list[str]]

    def to_frame(self) -> pd.DataFrame:
        """One row per leg: leg_id, tail ("r<k>"), seq, dep_min (dep_min is
        NaN for a leg in a rotation without a departure time)."""
        rows = [(lid, f"r{k}", s, self.dep.get(lid)) for k, rot in enumerate(self.rotations)
                for s, lid in enumerate(rot)]
        return pd.DataFrame(rows, columns=["leg_id", "tail", "seq", "dep_min"])


@dataclass
class Instance:
    """All data of one instance (files in data/instances/<name>/).

    legs       leg_id, origin, dest, block_min, pref_dep_min, win_lo_min, win_hi_min, tail_baseline
    transfers  in_leg_id, out_leg_id, market_od, weight_pax_per_day, gap_lo_min, gap_hi_min
    arcs       from_leg, to_leg, station, tau_min, big_m
    baseline   leg_id, tail, seq, dep_min, arr_min (the real schedule)
    params     dict from params.json (tau, mct, dmax, K, start_avail, cap_dep/cap_arr, objective, ...)
    """
    name: str
    legs: pd.DataFrame
    transfers: pd.DataFrame
    arcs: pd.DataFrame
    baseline: pd.DataFrame
    params: dict
    path: Path
    big_m: dict[tuple[str, str], int] = field(init=False)
    transfer_pairs: list[tuple[str, str]] = field(init=False)
    baseline_schedule: Schedule = field(init=False)

    def __post_init__(self):
        self.big_m = {(f, t): int(m) for f, t, m in
                      zip(self.arcs["from_leg"], self.arcs["to_leg"], self.arcs["big_m"])}
        self.transfer_pairs = list(zip(self.transfers["in_leg_id"], self.transfers["out_leg_id"]))
        b = self.baseline.sort_values(["tail", "seq"])
        self.baseline_schedule = Schedule(
            dep={l: int(d) for l, d in zip(b["leg_id"], b["dep_min"])},
            rotations=[g["leg_id"].tolist() for _, g in b.groupby("tail", sort=True)])

    @property
    def leg(self) -> pd.DataFrame:
        """``legs`` indexed by leg_id, for lookups like ``inst.leg.loc['HA123', 'block_min']``."""
        return self.legs.set_index("leg_id")

    def dep_options(self, leg_id: str) -> list[int]:
        """Allowed departure times of a leg: real time + k * slot_min within the window."""
        r = self.leg.loc[leg_id]
        s = self.params["slot_min"]
        return list(range(int(r["win_lo_min"]), int(r["win_hi_min"]) + 1, s))


def load_instance(name: str, instances_dir: str | Path | None = None,
                  config: str | Path = "config.yaml") -> Instance:
    """Load ``data/instances/<name>/`` (or ``instances_dir/<name>``) into an
    :class:`Instance`. Run ``python -m src.make_instance --name all`` first."""
    base = Path(instances_dir) if instances_dir else load_config(config)["paths"]["instances_dir"]
    path = base / name
    if not (path / "params.json").exists():
        raise FileNotFoundError(f"{path} not found — build it with "
                                f"python -m src.make_instance --config config.yaml --name {name}")
    d = read_instance(path)
    return Instance(name=name, path=path, **d)
