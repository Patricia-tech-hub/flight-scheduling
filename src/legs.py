"""Step 2 — filter Hawaiian inter-island legs and choose the planning day."""
import pandas as pd


def filter_legs(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Keep legs of the scope carrier with both origin and destination in the
    scope airports. Cancelled legs are kept (the model uses scheduled times).

    Returns a copy with a fresh index and a ``CANCELLED`` count printed.
    """
    carrier = cfg["scope"]["carrier"]
    airports = set(cfg["scope"]["airports"])
    is_carrier = df["OP_UNIQUE_CARRIER"] == carrier
    in_net = df["ORIGIN"].isin(airports) & df["DEST"].isin(airports)
    legs = df[is_carrier & in_net].reset_index(drop=True)
    n_carrier = int(is_carrier.sum())
    print(f"[2 filter] {carrier}: {n_carrier:,} legs; inter-island: {len(legs):,} "
          f"(dropped {n_carrier - len(legs):,} {carrier} legs touching other airports); "
          f"cancelled kept: {int(legs['CANCELLED'].sum())}")
    return legs


def legs_per_day(legs: pd.DataFrame) -> pd.DataFrame:
    """Leg counts per FL_DATE with the weekday name, sorted by date."""
    counts = legs.groupby("FL_DATE").size().rename("legs").to_frame()
    counts["weekday"] = counts.index.day_name()
    counts["cancelled"] = legs.groupby("FL_DATE")["CANCELLED"].sum()
    return counts


def choose_planning_day(counts: pd.DataFrame, cfg: dict) -> pd.Timestamp:
    """Pick the planning day.

    If ``scope.planning_day`` is set in the config, use it. Otherwise, among
    days whose weekday is in ``scope.planning_weekdays`` (Tue/Wed/Thu), take
    the day whose leg count is closest to the median count of those days;
    ties are broken by the earliest date.
    """
    fixed = cfg["scope"].get("planning_day")
    if fixed:
        day = pd.Timestamp(fixed)
        if day not in counts.index:
            raise ValueError(f"configured planning_day {fixed} has no legs")
        print(f"[2 day] planning day fixed in config: {day:%Y-%m-%d}")
        return day
    cand = counts[counts.index.day_of_week.isin(cfg["scope"]["planning_weekdays"])]
    median = cand["legs"].median()
    dist = (cand["legs"] - median).abs()
    day = dist[dist == dist.min()].index.min()
    print(f"[2 day] {len(cand)} Tue/Wed/Thu days, median legs = {median:g}; "
          f"chosen {day:%Y-%m-%d} ({day:%A}) with {cand.loc[day, 'legs']} legs")
    return day
