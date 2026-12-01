"""Timetable plots of the 11-aircraft solutions on Tue 2 Sep (M1): MIP (penalty 38) vs SA, GA, ACO.

    python3 -m scheduler.plot_schedules

One row per route (routes with at least 2 flights), time on x. Each departure is a dot with a
light bar for its target gap L_r; when the next departure falls inside that bar the pair is
bunched, drawn in red (penalty = L_r - gap periods).
Writes results/schedule_plots/K11_<method>.png and K11_all.png.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from .instance import ROOT
from .run import read_schedule
from .sa import setup

SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
BAND, BAD = "#dcdad2", "#d6453d"
SOURCES = [("MIP", "Exact MIP (HiGHS, 83 min)", ROOT / "results/route_model/fleet11_long/fleet_11/schedule.csv"),
           ("SA", "Simulated annealing (5 min)", ROOT / "results/benchmark/300s/schedules/M1_K11_SA.csv"),
           ("ACO", "Ant colony (5 min)", ROOT / "results/benchmark/300s/schedules/M1_K11_ACO.csv"),
           ("GA", "Genetic algorithm (5 min)", ROOT / "results/benchmark/300s/schedules/M1_K11_GA.csv")]
OUT = ROOT / "results/schedule_plots"


def routes_order(idx):
    """Hub routes (out and back next to each other, busiest first), then direct hops with >= 2 flights."""
    R = idx["R"]
    hub = sorted({tuple(sorted(r, key=lambda a: a != "HNL")) for r in R if "HNL" in r},
                 key=lambda r: -R[r]["d"])
    order = [x for o, d in hub for x in ((o, d), (d, o))]
    order += sorted((r for r in R if "HNL" not in r and R[r]["d"] >= 2), key=lambda r: r)
    return order


def draw(ax, inst, idx, dep, title):
    base, R = idx["base"], idx["R"]
    order = routes_order(idx)
    total = 0
    for y, r in enumerate(order):
        L = R[r]["L"]
        ts = sorted((dep[i] - base) // 5 for i in idx["routes"][r])
        for t in ts:
            ax.barh(y, L * 5 / 60, left=(base + 5 * t) / 60, height=0.55, color=BAND, edgecolor=SURF, lw=1.2, zorder=1)
        pen = 0
        for a, b in zip(ts, ts[1:]):
            if b - a < L:
                pen += L - (b - a)
                ax.plot([(base + 5 * a) / 60, (base + 5 * b) / 60], [y, y], color=BAD, lw=2.5,
                        solid_capstyle="round", zorder=2)
        total += pen
        ax.scatter([(base + 5 * t) / 60 for t in ts], [y] * len(ts), s=14, color=INK, zorder=3, lw=0)
        ax.text(23.15, y, f"{pen}" if pen else "", va="center", ha="left", fontsize=7.5,
                color=BAD if pen else MUTED)
    ax.set_yticks(range(len(order)),
                  [f"{o}→{d}  ({R[(o, d)]['L'] * 5} min)" for o, d in order], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(5.4, 23.0)
    ax.set_xticks(range(6, 24, 2), [f"{h:02d}:00" for h in range(6, 24, 2)])
    ax.set_facecolor(SURF)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=7.5, length=0)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_title(f"{title}  ·  penalty {total}", loc="left", fontsize=10, color=INK, fontweight="bold")
    return total


def legend(fig, y):
    h = [Line2D([], [], color=INK, marker="o", lw=0, ms=4, label="departure"),
         Patch(color=BAND, label="target gap $L_r$ after it"),
         Line2D([], [], color=BAD, lw=2.5, label="next departure too soon (bunched)")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.01, y), ncol=3, frameon=False,
               fontsize=8.5, labelcolor=INK2, handlelength=1.8, columnspacing=1.6)


def main():
    inst, idx = setup(day="M1")
    OUT.mkdir(parents=True, exist_ok=True)
    scheds = {k: read_schedule(p)[0] for k, _, p in SOURCES}

    for k, title, _ in SOURCES:
        fig, ax = plt.subplots(figsize=(9, 4.6))
        fig.set_facecolor(SURF)
        pen = draw(ax, inst, idx, scheds[k], title)
        print(f"{k}: penalty {pen}")
        legend(fig, 0.995)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        fig.savefig(OUT / f"K11_{k}.png", dpi=170)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(15, 8.6), sharex=True)
    fig.set_facecolor(SURF)
    for ax, (k, title, _) in zip(axes.flat, SOURCES):
        draw(ax, inst, idx, scheds[k], title)
    fig.text(0.01, 0.985, "11 aircraft, Tue 2 Sep 2025: the MIP timetable has far fewer bunched departures",
             fontsize=13, fontweight="bold", color=INK, va="top")
    legend(fig, 0.955)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(OUT / "K11_all.png", dpi=170)
    plt.close(fig)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
