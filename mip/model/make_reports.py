"""Rebuild all M1 report files (xlsx, Gantt pdf, KPIs pdf) from the committed
results/M1_solution.json, without re-solving. Run:  python model/make_reports.py
"""
import json

import repo_paths  # noqa: F401
from src.instance import load_instance
from scheduler import SolveResult
from outputs import write_all


def main():
    inst = load_instance("M1", instances_dir=str(repo_paths.INSTANCES))
    j = json.loads((repo_paths.RESULTS / "M1_solution.json").read_text())
    r = SolveResult(
        dep={k: int(v) for k, v in j["dep"].items()}, rotations=j["rotations"],
        n_aircraft=j["n_aircraft"], waiting=float(j["waiting"]), deviation=int(j["deviation"]),
        status=j.get("status", "FEASIBLE"), optimal=j.get("optimal", False),
        gap=float(j.get("gap", 0.0)), wall_time=0.0, obj_scaled=0.0,
        params=j.get("params", {"lambda_A": 10000.0, "lambda_dev": 0.01}),
    )
    write_all(inst, r)
    print("rebuilt results/ (xlsx, gantt pdf, KPIs pdf) from M1_solution.json")


if __name__ == "__main__":
    main()
