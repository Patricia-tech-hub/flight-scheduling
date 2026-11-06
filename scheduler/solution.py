"""Result of a solve, shared by model.py (CP-SAT) and model_tsn.py (HiGHS).
Kept separate so each solver module loads only its own library: OR-Tools and highspy ship
different builds of the HiGHS library and must not be loaded into the same process."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


@dataclass
class Solution:
    dep: Dict[str, int]
    rotations: List[List[str]]
    status: str
    objective: float      # pax-min (unscaled)
    bound: float          # best proven lower bound, pax-min
    gap: float            # relative gap, 0 if proven optimal
    wall_time: float
