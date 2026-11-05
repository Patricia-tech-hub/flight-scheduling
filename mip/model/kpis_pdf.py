"""Render the M1 KPIs / deviations (+ the Gantt) to a PDF, using matplotlib only
(no LaTeX needed, so it regenerates anywhere the Python deps are installed)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ACCENT = "#14508C"


def _table(ax, df, title):
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=ACCENT, pad=8)
    cells = [[str(v) for v in row] for row in df.values]
    tbl = ax.table(cellText=cells, colLabels=list(df.columns), loc="upper left", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)
    tbl.scale(1, 1.45)
    for (ri, _), cell in tbl.get_celld().items():
        cell.set_edgecolor("0.85")
        if ri == 0:
            cell.set_facecolor(ACCENT)
            cell.set_text_props(color="white", fontweight="bold")
        elif ri % 2 == 0:
            cell.set_facecolor("#F4F7FA")
    tbl.auto_set_column_width(col=list(range(len(df.columns))))


def build_kpis_pdf(tables, inst, r, gantt_fig, out):
    note = (
        "Model: single combined objective  min  lambda_A*N + sum_C w_ij*(t_j-t_i-b_i) "
        "+ lambda_dev*sum|t_i-p_i|  (lambda_A=10000, lambda_dev=0.01). Connections are hard "
        "(gap >= mct = 25 min; dmax dropped). Solver: OR-Tools CP-SAT, deterministic stop "
        "(max_deterministic_time), fixed seed and workers -> reproducible. Warm-started from the "
        "real schedule, which is feasible, so the fleet cannot exceed the real 15.\n\n"
        "Caveat: the solver reaches 12 aircraft but does not prove optimality in the budget, and "
        "11 aircraft was not reached (inconclusive) -- motivating the planned heuristic / "
        "matheuristic phase. lambda_A is the fleet-vs-wait dial: a smaller value keeps 13 aircraft "
        "with shorter waits. Full per-flight detail: results/M1_schedule.xlsx."
    )
    with PdfPages(out) as pdf:
        fig = plt.figure(figsize=(8.27, 11.69))
        fig.suptitle(f"{inst.name} Results — HA Inter-Island Flight Scheduling",
                     fontsize=15, fontweight="bold", color=ACCENT, y=0.975)
        fig.text(0.5, 0.945, "Optimized daily schedule vs. the real schedule",
                 ha="center", fontsize=10, color="0.3")
        gs = fig.add_gridspec(3, 1, height_ratios=[0.9, 1.5, 1.0],
                              left=0.07, right=0.93, top=0.90, bottom=0.05, hspace=0.35)
        _table(fig.add_subplot(gs[0]), tables["KPI_summary"], "KPIs: baseline vs. optimized")
        _table(fig.add_subplot(gs[1]), tables["Deviations"], "Departure deviations from published schedule")
        axn = fig.add_subplot(gs[2])
        axn.axis("off")
        axn.set_title("Method & caveats", loc="left", fontsize=11, fontweight="bold", color=ACCENT, pad=8)
        axn.text(0, 0.95, note, va="top", ha="left", fontsize=8.6, wrap=True,
                 transform=axn.transAxes, color="0.15")
        pdf.savefig(fig)
        plt.close(fig)

        # Gantt on its own (wide) page, kept at native size for legibility
        pdf.savefig(gantt_fig, bbox_inches="tight")
    return out
