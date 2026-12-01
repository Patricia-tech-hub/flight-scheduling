"""Plots for the multi-day heuristic benchmark (results/benchmark/<seconds>s/).

    python3 -m scheduler.plot_benchmark [--dir results/benchmark/300s]

fig1_gap_by_fleet.png    mean gap to the best schedule found, per method and fleet size
fig2_min_fleet_by_day.png best spacing at the minimum fleet, per day and method
fig3_extra_aircraft.png   SA's best spacing as aircraft are added above the minimum
fig4_original_vs_perturbed.png  each method on the original day (Tue 2 Sep) vs the six other days
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .instance import ROOT

SURF, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
COLOR = {"SA": "#2a78d6", "ACO": "#eb6834", "GA": "#1baf7a"}     # categorical slots 1-3, fixed per method
MARKER = {"SA": "o", "ACO": "s", "GA": "D"}                       # shape as a second cue besides color
NAME = {"SA": "Simulated annealing", "ACO": "Ant colony", "GA": "Genetic algorithm"}
ORDER = ["SA", "ACO", "GA"]
DAY = {"D0901": "Mon 1 Sep (Labor Day)", "M1": "Tue 2 Sep", "D0903": "Wed 3 Sep", "D0905": "Fri 5 Sep",
       "D0906": "Sat 6 Sep", "D0907": "Sun 7 Sep", "M3": "Tue 16 Sep"}


def style(ax, title, subtitle, top=0.86):
    """Recessive axes; title + subtitle at the figure's left edge."""
    ax.set_facecolor(SURF)
    ax.figure.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    fig = ax.figure
    fig.text(0.02, 0.965, title, color=INK, fontsize=12, fontweight="bold", va="top")
    fig.text(0.02, 0.905, subtitle, color=INK2, fontsize=9, va="top")
    fig.tight_layout(rect=(0, 0, 1, top))


def fig1(sm, out):
    """Message: SA is best at every fleet size; ACO's edge over GA vanishes with a spare aircraft."""
    g = sm.groupby(["method", "K_offset"]).gap.mean().unstack(0)
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for m in ORDER:
        ax.plot(g.index, g[m], color=COLOR[m], lw=2, marker=MARKER[m], ms=8,
                markeredgecolor=SURF, markeredgewidth=2, zorder=3)
        ax.annotate(NAME[m], (g.index[0], g[m].iloc[0]), xytext=(-10, 0), textcoords="offset points",
                    ha="right", va="center", color=INK, fontsize=9)
    for m in ("ACO", "GA"):
        ax.annotate(f"{g[m].iloc[0]:.0f}", (0, g[m].iloc[0]), xytext=(10, 0), textcoords="offset points",
                    ha="left", va="center", color=INK2, fontsize=9)
    ax.set_xticks(g.index, ["minimum\nfleet K*"] + [f"K* + {k}" for k in g.index[1:]])
    ax.set_xlim(-1.3, g.index[-1] + 0.3)
    ax.set_ylim(bottom=-8)
    ax.set_ylabel("gap to best schedule found\n(spacing periods, mean over 7 days)", color=INK2, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    style(ax, "SA finds the best schedule at every fleet size",
          "Ant colony beats the genetic algorithm only at the minimum fleet")
    fig.savefig(out / "fig1_gap_by_fleet.png", dpi=150)
    plt.close(fig)


def fig2(sm, out):
    """Message: at the minimum fleet, the ranking SA < ACO < GA holds on every day."""
    d = sm[sm.K_offset == 0].pivot(index="day", columns="method", values="best")
    d = d.loc[d.SA.sort_values().index]                      # easiest day (for SA) at the top
    y = range(len(d))
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for k, (day, r) in enumerate(d.iterrows()):
        ax.plot([r.min(), r.max()], [k, k], color=GRID, lw=2, zorder=1)
    for m in ORDER:
        ax.scatter(d[m], y, s=60, color=COLOR[m], marker=MARKER[m], edgecolor=SURF, linewidth=2,
                   zorder=3, label=NAME[m])
    ks = sm[sm.K_offset == 0].groupby("day").K.first()
    ax.set_yticks(list(y), [f"{DAY.get(x, x)}  ·  {ks[x]} aircraft" for x in d.index])
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set_xlabel("best spacing penalty found (periods, lower is better)", color=INK2, fontsize=9)
    ax.grid(axis="x", color=GRID, lw=0.8)
    style(ax, "At the minimum fleet, the ranking holds on every day",
          "SA < ant colony < genetic algorithm on all 7 days (best of 3 seeds, 5 min each)", top=0.80)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=9, labelcolor=INK2, ncol=3,
               loc="upper left", bbox_to_anchor=(0.01, 0.865), handletextpad=0.3, columnspacing=1.5)
    fig.savefig(out / "fig2_min_fleet_by_day.png", dpi=150)
    plt.close(fig)


def fig3(sm, out):
    """Message: one aircraft above the minimum removes most of the spacing penalty."""
    sa = sm[sm.method == "SA"].pivot(index="K_offset", columns="day", values="best")
    mean = sa.mean(axis=1)
    fig, ax = plt.subplots(figsize=(7, 4.3))
    for day in sa.columns:
        ax.plot(sa.index, sa[day], color=AXIS, lw=1, zorder=1)
    hard = sa.iloc[0].idxmax()
    ax.annotate(DAY.get(hard, hard), (0, sa.loc[0, hard]), xytext=(8, 0), textcoords="offset points",
                va="center", color=MUTED, fontsize=8)
    ax.plot(mean.index, mean, color=COLOR["SA"], lw=2, marker="o", ms=8, markeredgecolor=SURF,
            markeredgewidth=2, zorder=3)
    for k, v in mean.items():
        ax.annotate(f"{v:.0f}", (k, v), xytext=(0, 10), textcoords="offset points", ha="center",
                    color=INK, fontsize=9)
    drop = 1 - mean.iloc[1] / mean.iloc[0]
    ax.set_xticks(sa.index, ["minimum\nfleet K*"] + [f"K* + {k}" for k in sa.index[1:]])
    ax.set_ylim(bottom=-5)
    ax.set_ylabel("SA best spacing penalty (periods)", color=INK2, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    style(ax, f"One extra aircraft removes {drop:.0%} of the spacing penalty",
          "Simulated annealing; blue = mean over 7 days, grey = each day")
    fig.savefig(out / "fig3_extra_aircraft.png", dpi=150)
    plt.close(fig)


def fig4(sm, out, original="M1"):
    """Message: each method does about as well on the original day as on the perturbed days."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig, axes = plt.subplots(1, 3, figsize=(10, 4.2), sharey=True)
    xs = sorted(sm.K_offset.unique())
    for ax, m in zip(axes, ORDER):
        d = sm[sm.method == m].pivot(index="K_offset", columns="day", values="best")
        other = d.drop(columns=original)
        ax.fill_between(xs, other.min(axis=1), other.max(axis=1), color=COLOR[m], alpha=0.15, lw=0)
        ax.plot(xs, other.median(axis=1), color=COLOR[m], lw=1.5, ls="--")
        ax.plot(xs, d[original], color=COLOR[m], lw=2, marker=MARKER[m], ms=7,
                markeredgecolor=SURF, markeredgewidth=2, zorder=3)
        ax.set_xticks(xs, ["K*"] + [f"K*+{k}" for k in xs[1:]])
        ax.grid(axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(AXIS)
        ax.tick_params(colors=INK2, labelsize=9)
        ax.set_facecolor(SURF)
        ax.text(0.97, 0.95, NAME[m], transform=ax.transAxes, ha="right", va="top", color=INK,
                fontsize=10, fontweight="bold")
    axes[0].set_ylabel("best spacing penalty (periods)", color=INK2, fontsize=9)
    axes[1].set_xlabel("fleet size (K* = minimum fleet of that day)", color=INK2, fontsize=9)
    handles = [Line2D([], [], color=INK2, lw=2, marker="o", markeredgecolor=SURF, label="original day (Tue 2 Sep)"),
               Line2D([], [], color=INK2, lw=1.5, ls="--", label="perturbed days: median"),
               Patch(color=INK2, alpha=0.15, lw=0, label="perturbed days: range (6 days)")]
    fig.set_facecolor(SURF)
    fig.text(0.02, 0.965, "Results on the original day carry over to the perturbed days", color=INK,
             fontsize=12, fontweight="bold", va="top")
    fig.text(0.02, 0.905, "Tue 2 Sep lies within each method's range over the other six days (SA at K*+1 slightly better); "
             "SA stays far ahead everywhere", color=INK2, fontsize=9, va="top")
    fig.legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK2, ncol=3, loc="upper left",
               bbox_to_anchor=(0.01, 0.865), handlelength=2.2, columnspacing=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.80))
    fig.savefig(out / "fig4_original_vs_perturbed.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=ROOT / "results/benchmark/300s")
    a = ap.parse_args()
    sm = pd.read_csv(a.dir / "summary.csv")
    for f in (fig1, fig2, fig3, fig4):
        f(sm, a.dir)
    print(f"wrote 4 figures to {a.dir}")


if __name__ == "__main__":
    main()
