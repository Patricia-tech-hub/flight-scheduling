"""Locate the flight-scheduling repo and this folder's results dir, so the code
runs wherever it sits inside the repo. Override the repo with FLIGHT_SCHED_ROOT."""
import os
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).resolve().parent          # mip/model
MIP_ROOT = MODEL_DIR.parent                          # mip
RESULTS = MIP_ROOT / "results"


def find_repo_root() -> Path:
    env = os.environ.get("FLIGHT_SCHED_ROOT")
    if env:
        return Path(env).resolve()
    for p in [MODEL_DIR, *MODEL_DIR.parents]:
        if (p / "src" / "instance.py").exists() and (p / "data" / "instances").exists():
            return p
    raise RuntimeError(
        "Could not locate the flight-scheduling repo root (a directory with "
        "src/instance.py and data/instances/). Place this mip/ folder inside the "
        "repo, or set FLIGHT_SCHED_ROOT to the repo path."
    )


REPO = find_repo_root()
INSTANCES = REPO / "data" / "instances"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
