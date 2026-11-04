"""Step 5 — aircraft rotations, continuity checks, fleet size and ground times."""
import numpy as np
import pandas as pd


def build_rotations(legs: pd.DataFrame) -> pd.DataFrame:
    """Order each tail's legs within each day and link consecutive legs.

    Adds per leg: ``seq`` (0-based position in the tail's day), ``next_origin``,
    ``next_dep_min``, ``ground_min`` (next departure - this arrival, at this
    leg's destination), ``is_break`` (dest != next origin) and ``is_overlap``
    (next departure before this arrival). Last legs of the day have NaN links.
    """
    df = legs.sort_values(["FL_DATE", "TAIL_NUM", "dep_min"]).reset_index(drop=True)
    g = df.groupby(["FL_DATE", "TAIL_NUM"], sort=False)
    df["seq"] = g.cumcount()
    df["next_origin"] = g["ORIGIN"].shift(-1)
    df["next_dep_min"] = g["dep_min"].shift(-1)
    df["next_fl_num"] = g["OP_CARRIER_FL_NUM"].shift(-1)
    has_next = df["next_origin"].notna()
    df["ground_min"] = df["next_dep_min"] - df["arr_min"]
    df["is_break"] = has_next & (df["DEST"] != df["next_origin"])
    df["is_overlap"] = has_next & (df["ground_min"] < 0)
    return df


def check_turns(rot: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add ``tau_min`` (minimum turnaround at the station where the aircraft
    lands, i.e. this leg's DEST, from ``rotations.tau_min``) and ``turn_ok``
    (ground_min >= tau_min; True for last legs of the day and for breaks,
    which are reported separately)."""
    tau = cfg["rotations"]["tau_min"]
    missing = set(rot["DEST"]) - set(tau)
    if missing:
        raise ValueError(f"no tau configured for stations {missing}")
    df = rot.copy()
    df["tau_min"] = df["DEST"].map(tau)
    linked = df["next_origin"].notna() & ~df["is_break"]
    df["turn_ok"] = ~linked | (df["ground_min"] >= df["tau_min"])
    return df


def day_legs(rot: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Legs of one day sorted by departure, with a ``leg_id`` = carrier +
    flight number (e.g. "HA123"), suffixed "_2", "_3" if a number repeats."""
    d = rot[rot["FL_DATE"] == day].sort_values(["dep_min", "TAIL_NUM"]).reset_index(drop=True)
    base = d["OP_UNIQUE_CARRIER"] + d["OP_CARRIER_FL_NUM"].astype(str)
    k = d.groupby(base).cumcount()
    d.insert(0, "leg_id", base.where(k == 0, base + "_" + (k + 1).astype(str)))
    return d


def continuity_report(rot: pd.DataFrame, day: pd.Timestamp | None = None) -> pd.DataFrame:
    """Return the legs whose successor does not start where they end (breaks)
    or starts before they arrive (overlaps), optionally for one day only."""
    sel = rot["is_break"] | rot["is_overlap"]
    if day is not None:
        sel &= rot["FL_DATE"] == day
    cols = ["FL_DATE", "TAIL_NUM", "seq", "OP_CARRIER_FL_NUM", "ORIGIN", "DEST",
            "CRS_DEP_TIME", "CRS_ARR_TIME", "next_fl_num", "next_origin", "ground_min",
            "is_break", "is_overlap", "CANCELLED"]
    return rot.loc[sel, cols].reset_index(drop=True)


def overnight_report(rot: pd.DataFrame) -> pd.DataFrame:
    """For each tail and pair of consecutive calendar days it flies, compare the
    last destination of day d with the first origin of day d+1. Returns one row
    per such pair with ``overnight_ok``."""
    first = rot[rot["seq"] == 0][["FL_DATE", "TAIL_NUM", "ORIGIN"]]
    last = rot[rot["next_origin"].isna()][["FL_DATE", "TAIL_NUM", "DEST"]].copy()
    last["FL_DATE"] = last["FL_DATE"] + pd.Timedelta(days=1)
    m = last.merge(first, on=["FL_DATE", "TAIL_NUM"], how="inner")
    m["overnight_ok"] = m["DEST"] == m["ORIGIN"]
    return m.rename(columns={"FL_DATE": "next_day", "DEST": "night_at", "ORIGIN": "next_first_origin"})


def tail_summary(rot: pd.DataFrame, day: pd.Timestamp) -> pd.DataFrame:
    """Per tail on ``day``: legs, start/end airport, first departure, last
    arrival, block minutes, breaks. ``len(result)`` is the real fleet size K."""
    d = rot[rot["FL_DATE"] == day]
    g = d.groupby("TAIL_NUM")
    out = pd.DataFrame({
        "legs": g.size(),
        "start_airport": g["ORIGIN"].first(),
        "end_airport": g["DEST"].last(),
        "first_dep_min": g["dep_min"].min(),
        "last_arr_min": g["arr_min"].max(),
        "block_min": g["block_min"].sum(),
        "breaks": g["is_break"].sum(),
        "cancelled": g["CANCELLED"].sum(),
    })
    return out


def ground_time_stats(rot: pd.DataFrame, cfg: dict, day: pd.Timestamp | None = None):
    """Distribution of observed ground (turn) times between continuous
    consecutive legs of the same tail on the same day.

    Breaks and overlaps are excluded. Returns ``(p, ground)`` where ``p`` is
    the observed ``rotations.tau_percentile`` percentile (rounded down; for
    reporting only — the model uses the per-station ``rotations.tau_min``)
    and ``ground`` the table of ground times with the landing station.
    """
    sel = rot["next_origin"].notna() & ~rot["is_break"] & ~rot["is_overlap"]
    if day is not None:
        sel &= rot["FL_DATE"] == day
    ground = rot.loc[sel, ["DEST", "ground_min"]].rename(columns={"DEST": "station"})
    p = cfg["rotations"]["tau_percentile"]
    tau = int(np.floor(np.percentile(ground["ground_min"], p)))
    return tau, ground
