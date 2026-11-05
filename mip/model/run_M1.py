"""Solve M1 and write deliverables — parallel portfolio search.

Staged:
  stage 1  minimize the fleet            -> N_min = 12
  stage 2  fix fleet <= N_min, minimize connecting-passenger waiting

Both stages use OR-Tools CP-SAT's parallel portfolio (workers=8) — that is how the
committed 12-aircraft / 12,420-pax-min schedule was found. The portfolio is NOT
bit-reproducible across machines (worker races), so the exact schedule a re-run
finds can differ; quality is similar. The committed result lives in
results/M1_solution.json and its reports regenerate deterministically with
`python model/make_reports.py`.

To avoid degrading the committed result, this script writes results/ only if it
finds a strictly better solution (fewer aircraft, or same fleet with less waiting).

    python model/run_M1.py
    python model/run_M1.py --stage1 300 --stage2 900
"""
import argparse
import json

import repo_paths  # noqa: F401  (puts the repo's src/ on sys.path)
from src.instance import load_instance, Schedule
from src.evaluate import evaluate
from scheduler import build_and_solve
from outputs import write_all, combined_objective, LAM_A, LAM_D

SEED, WORKERS = 1, 8
STAGE1_S, STAGE2_S = 300.0, 900.0


def better(ac_a, wait_a, ac_b, wait_b):
    """Is solution A strictly better than B? (fewer aircraft, else less waiting.)"""
    return (ac_a, wait_a) < (ac_b, wait_b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1", type=float, default=STAGE1_S, help="stage-1 wall-clock seconds")
    ap.add_argument("--stage2", type=float, default=STAGE2_S, help="stage-2 wall-clock seconds")
    args = ap.parse_args()

    inst = load_instance("M1", instances_dir=str(repo_paths.INSTANCES))
    print(f"[M1] legs={len(inst.legs)} connections={len(inst.transfer_pairs)} real_fleet={inst.params['K']}")

    print(f"  stage 1: minimize fleet (workers={WORKERS}, {args.stage1:.0f}s)...")
    f = build_and_solve(inst, lambda_A=LAM_A, lambda_dev=LAM_D, include_waiting=False,
                        time_limit=args.stage1, seed=SEED, workers=WORKERS, warm_start=True)
    print(f"    N_min = {f.n_aircraft}")

    print(f"  stage 2: minimize waiting at fleet <= {f.n_aircraft} (workers={WORKERS}, {args.stage2:.0f}s)...")
    r = build_and_solve(inst, lambda_A=LAM_A, lambda_dev=LAM_D, time_limit=args.stage2,
                        seed=SEED, workers=WORKERS, warm_start=True,
                        hint_dep=f.dep, warm_rot=f.rotations, fleet_max=f.n_aircraft)

    chk = evaluate(inst, Schedule(dep=r.dep, rotations=r.rotations), transfers_mode="soft")
    print(f"\n  found: aircraft {r.n_aircraft} | waiting {r.waiting:.0f} pax-min | deviation {r.deviation} min")
    print(f"  all {len(inst.transfer_pairs)} connections kept | combined objective {combined_objective(r):.0f} | "
          f"feasible={chk['feasible']} violations={len(chk['violations'])}")

    sol_path = repo_paths.RESULTS / "M1_solution.json"
    if sol_path.exists():
        c = json.loads(sol_path.read_text())
        if not better(r.n_aircraft, r.waiting, c["n_aircraft"], float(c["waiting"])):
            print(f"  committed solution ({c['n_aircraft']} ac, {float(c['waiting']):.0f} pax-min) is as good or "
                  f"better — keeping it. Run `python model/make_reports.py` to rebuild its reports.")
            return
    write_all(inst, r)
    print("  new best — wrote results/M1_schedule.xlsx, M1_gantt.pdf, M1_KPIs.pdf, M1_solution.json")


if __name__ == "__main__":
    main()
