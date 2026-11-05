"""Gantt figure for a solved schedule.

make_gantt(inst, dep, rotations) -> matplotlib Figure:
  one lane per aircraft; each flight a bar labelled HA<nnn>, coloured by the island
  it serves; italic codes mark the turnaround airport; bold codes at the lane ends
  are each aircraft's start/end airport; gray ticks show the original departure time.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

SPOKES = ["OGG", "LIH", "KOA", "ITO"]
PALETTE = {"OGG": "#2E86AB", "LIH": "#1B9E77", "KOA": "#D1495B", "ITO": "#E3A72F"}


def _hhmm(x):
    x = int(round(x))
    return f"{x // 60:02d}:{x % 60:02d}"


def make_gantt(inst, dep, rotations):
    leg = inst.leg
    base = inst.baseline_schedule.dep
    hub = inst.params["hub"]

    def spoke(i):
        o, d = leg.loc[i, "origin"], leg.loc[i, "dest"]
        return d if o == hub else o

    rots = sorted(rotations, key=lambda r: min(dep[l] for l in r))
    fig, ax = plt.subplots(figsize=(22, 0.78 * len(rots) + 1.6))
    H = 0.6
    for y, rot in enumerate(rots):
        for idx, i in enumerate(rot):
            b = int(leg.loc[i, "block_min"])
            t0, t1 = dep[i], dep[i] + b
            ax.barh(y, t1 - t0, left=t0, height=H, color=PALETTE[spoke(i)],
                    edgecolor="white", linewidth=0.6, zorder=3)
            ax.text((t0 + t1) / 2, y, i.replace("HA", ""), ha="center", va="center",
                    color="white", fontsize=6.3, fontweight="bold", zorder=4)
            ax.plot([base[i], base[i]], [y - H / 2 - 0.08, y - H / 2 - 0.02],
                    color="0.35", linewidth=1.1, zorder=5)
            if idx < len(rot) - 1:
                gmid = (t1 + dep[rot[idx + 1]]) / 2
                ax.text(gmid, y, leg.loc[i, "dest"], ha="center", va="center",
                        fontsize=6, color="0.35", style="italic", zorder=4)
        first, last = rot[0], rot[-1]
        ax.text(dep[first] - 14, y, leg.loc[first, "origin"], ha="right", va="center",
                fontsize=7.5, fontweight="bold", color="0.2")
        ax.text(dep[last] + int(leg.loc[last, "block_min"]) + 14, y, leg.loc[last, "dest"],
                ha="left", va="center", fontsize=7.5, fontweight="bold", color="0.2")

    ax.set_yticks(range(len(rots)))
    ax.set_yticklabels([f"AC {k + 1}  ({len(r)} legs)" for k, r in enumerate(rots)], fontsize=8)
    ax.invert_yaxis()
    tmin = min(dep.values()) - 40
    tmax = max(dep[l] + int(leg.loc[l, "block_min"]) for r in rots for l in r) + 40
    ax.set_xlim(tmin, tmax)
    ticks = list(range(5 * 60, int(tmax) + 60, 60))
    ax.set_xticks(ticks)
    ax.set_xticklabels([_hhmm(t) for t in ticks], fontsize=8)
    ax.set_xlabel("time of day (Hawaii local)", fontsize=9)
    ax.grid(axis="x", color="0.9", linewidth=0.6, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)

    legend = [Patch(facecolor=PALETTE[s], label=f"{s} (to/from {hub})") for s in SPOKES]
    legend.append(plt.Line2D([0], [0], color="0.35", lw=1.2, label="original dep time"))
    ax.legend(handles=legend, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.045),
              frameon=False, fontsize=8)

    wait = sum(float(w) * (dep[j] - dep[i] - int(leg.loc[i, "block_min"]))
               for (i, j), w in zip(inst.transfer_pairs, inst.transfers["weight_pax_per_day"]))
    ax.set_title(f"{inst.name}: optimized schedule — {len(rots)} aircraft "
                 f"(baseline {inst.params['K']}), {len(dep)} flights, all "
                 f"{len(inst.transfer_pairs)} connections kept, waiting {wait:.0f} pax-min",
                 fontsize=10, pad=24)
    fig.tight_layout()
    return fig
