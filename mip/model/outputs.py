"""Write all M1 deliverables from a solved result: schedule xlsx, Gantt pdf,
KPIs pdf, and the solution json. Used by run_M1.py (after solving) and
make_reports.py (from a committed solution, no solving)."""
import json

import gantt
import kpis_pdf
import report
from repo_paths import RESULTS

LAM_A, LAM_D = 10000.0, 0.01


def combined_objective(r):
    return LAM_A * r.n_aircraft + r.waiting + LAM_D * r.deviation


def write_all(inst, r):
    RESULTS.mkdir(parents=True, exist_ok=True)
    tables = report.build_tables(inst, r, dmax_ref=inst.params.get("dmax", 180))
    report.write_xlsx(RESULTS / f"{inst.name}_schedule.xlsx", tables)

    gfig = gantt.make_gantt(inst, r.dep, r.rotations)
    gfig.savefig(RESULTS / f"{inst.name}_gantt.pdf", bbox_inches="tight")
    kpis_pdf.build_kpis_pdf(tables, inst, r, gfig, RESULTS / f"{inst.name}_KPIs.pdf")

    (RESULTS / f"{inst.name}_solution.json").write_text(json.dumps({
        "instance": inst.name, "dep": r.dep, "rotations": r.rotations,
        "n_aircraft": r.n_aircraft, "waiting": round(r.waiting, 2),
        "deviation": r.deviation, "status": r.status, "optimal": r.optimal,
        "gap": round(r.gap, 4), "combined_objective": round(combined_objective(r), 2),
        "params": r.params,
    }, indent=1))
    return tables
