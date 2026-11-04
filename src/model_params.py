"""Step 9 — model parameters: departure options, hub capacities, aircraft
connection arcs and per-arc big-M, for each instance.

Model these parameters are built for (the MIP will implement exactly this):

Sets: legs L; departure options D_i = {p_i + s*k : |s*k| <= W} (s = slot_min,
W = window); arcs A = {(i,j): dest_i = orig_j, lo_i + b_i + tau(dest_i) <= hi_j};
airports P; absolute slots sigma = floor(minute / s).

Binary variables:
  x[i,k]  leg i departs at option k                          (sum_i |D_i|)
  y[i,j]  the aircraft flying i flies j next                  (|A|)
  u[j]    j is the first leg of an aircraft (start at orig_j) (legs whose origin has start_avail > 0)
  v[i]    i is the last leg of an aircraft (ends at dest_i)   (|L|)
Departure time t_i = sum_k (p_i + s*k) x[i,k]  (an expression, not a variable).

Constraints:
  (1) sum_k x[i,k] = 1                                    every leg flown once
  (2) sum_h y[h,i] + u[i] = 1                             one predecessor
  (3) sum_j y[i,j] + v[i] = 1                             one successor
  (4) sum_{j: orig_j = a} u[j] <= start_avail[a]          aircraft start where tails were (sum = K)
  (5) if end_balance: sum_{i: dest_i = a} v[i] = sum_{j: orig_j = a} u[j]   (daily repeatable)
  (6) t_j >= t_i + b_i + tau(dest_i) - M_ij (1 - y[i,j])  turnaround at landing station,
      M_ij = max(0, hi_i + b_i + tau(dest_i) - lo_j)     (tightest valid value)
  (7) hub capacity: for every rolling window of hub_cap_bucket_min (3 slots), number of
      hub departures (resp. arrivals, slot of t_i + b_i) <= cap_dep (resp. cap_arr)
  (8) transfers (i,j) in C, gap g_ij = t_j - (t_i + b_i):
      soft (agreed default): binary z_ij = 1 iff the connection is made, which
        requires mct <= g_ij <= dmax; e.g. g_ij >= mct - (mct - gap_lo)(1 - z),
        g_ij <= dmax + (gap_hi - dmax)(1 - z), with gap_lo/gap_hi from transfers.csv.
      hard (transfers_mode = hard): mct <= g_ij <= dmax for every pair.
  (9) fleet size: sum_j u[j] = K (fixed-K experiments) or <= K.
Objective (K fixed): min  wait * sum_C w_ij g_ij z_ij          (waiting of made connections;
                                                          linearise with w_ij * omega_ij,
                                                          omega_ij >= g_ij - (gap_hi)(1 - z_ij), omega >= 0)
                        + missed * sum_C w_ij (1 - z_ij)    (missed passengers)
                        + deviation * sum_i |t_i - p_i|
Weights are in params.json["objective"] (wait 1, missed 240, deviation 0.1).
"""
import copy

import numpy as np
import pandas as pd


def apply_overrides(cfg: dict, overrides: dict | None) -> dict:
    """Return a copy of ``cfg`` with dotted-key overrides applied,
    e.g. {"transfers.mct_min": 35}."""
    out = copy.deepcopy(cfg)
    for key, val in (overrides or {}).items():
        node = out
        *path, last = key.split(".")
        for p in path:
            node = node[p]
        if last not in node:
            raise KeyError(f"override {key}: unknown config key")
        node[last] = val
    return out


def hhmm_str_to_min(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def instance_spec(cfg: dict, name: str) -> dict:
    """Resolve an instance definition from ``config.instances`` with defaults."""
    if name not in cfg["instances"]:
        raise KeyError(f"unknown instance {name}; known: {list(cfg['instances'])}")
    s = dict(cfg["instances"][name])
    s.setdefault("day", cfg["scope"]["planning_day"])
    s.setdefault("airports", cfg["scope"]["airports"])
    s.setdefault("dep_before", None)
    s.setdefault("window_min", cfg["model"]["window_min"])
    s.setdefault("end_balance", s["dep_before"] is None)
    s.setdefault("overrides", {})
    s["day"] = pd.Timestamp(s["day"])
    s["name"] = name
    return s


def select_instance_legs(dlegs: pd.DataFrame, spec: dict) -> pd.DataFrame:
    """Legs of the instance from one day's legs (with leg_id, TAIL_NUM, dep_min).

    Full day: all legs. Cut instance: legs with both ends in ``airports`` and
    departure before ``dep_before``; per tail, only the prefix of that
    subsequence that is continuous (dest of each leg = origin of the next) is
    kept, so every tail's baseline rotation stays feasible.
    """
    airports = set(spec["airports"])
    s = dlegs[dlegs["ORIGIN"].isin(airports) & dlegs["DEST"].isin(airports)]
    if spec["dep_before"]:
        s = s[s["dep_min"] < hhmm_str_to_min(spec["dep_before"])]
    keep = []
    for _, g in s.sort_values("dep_min").groupby("TAIL_NUM"):
        prev = None
        for r in g.itertuples():
            if prev is not None and r.ORIGIN != prev:
                break
            keep.append(r.leg_id)
            prev = r.DEST
    out = s[s["leg_id"].isin(keep)].sort_values(["dep_min", "leg_id"]).reset_index(drop=True)
    return out


def rolling_max(times_min: pd.Series, slot: int, bucket: int) -> int:
    """Max number of events in any rolling window of ``bucket`` minutes made of
    whole slots (event at minute m belongs to slot floor(m/slot))."""
    if len(times_min) == 0:
        return 0
    slots = (np.asarray(times_min) // slot).astype(int)
    width = bucket // slot
    counts = np.bincount(slots - slots.min(), minlength=1)
    win = np.convolve(counts, np.ones(width, dtype=int), mode="full")
    return int(win.max())


def hub_capacity(day_legs_all: pd.DataFrame, cfg: dict) -> tuple[int, int]:
    """Hub departure and arrival capacity = max real number of hub departures
    (arrivals) in any rolling ``hub_cap_bucket_min`` window on the full real day."""
    hub, slot, bucket = cfg["scope"]["hub"], cfg["model"]["slot_min"], cfg["model"]["hub_cap_bucket_min"]
    if bucket % slot:
        raise ValueError("hub_cap_bucket_min must be a multiple of slot_min")
    dep = day_legs_all.loc[day_legs_all["ORIGIN"] == hub, "dep_min"]
    arr = day_legs_all.loc[day_legs_all["DEST"] == hub, "arr_min"]
    return rolling_max(dep, slot, bucket), rolling_max(arr, slot, bucket)


def build_arcs(legs: pd.DataFrame, tau: dict) -> pd.DataFrame:
    """Aircraft connection arcs (i, j): dest_i = orig_j and j can follow i for
    some times in the windows, i.e. lo_i + b_i + tau(dest_i) <= hi_j.
    big_m = max(0, hi_i + b_i + tau - lo_j) is the tightest valid M for (6)."""
    a = legs[["leg_id", "DEST", "block_min", "win_lo_min", "win_hi_min"]].merge(
        legs[["leg_id", "ORIGIN", "win_lo_min", "win_hi_min"]],
        left_on="DEST", right_on="ORIGIN", suffixes=("_i", "_j"))
    a = a[a["leg_id_i"] != a["leg_id_j"]].copy()
    a["tau_min"] = a["DEST"].map(tau)
    a = a[a["win_lo_min_i"] + a["block_min"] + a["tau_min"] <= a["win_hi_min_j"]]
    a["big_m"] = (a["win_hi_min_i"] + a["block_min"] + a["tau_min"] - a["win_lo_min_j"]).clip(lower=0)
    return (a.rename(columns={"leg_id_i": "from_leg", "leg_id_j": "to_leg", "DEST": "station"})
            [["from_leg", "to_leg", "station", "tau_min", "big_m"]].reset_index(drop=True))


def build_instance(spec: dict, day_legs_all: pd.DataFrame, C_day: pd.DataFrame, cfg: dict) -> dict:
    """Assemble all model data for one instance (step 9).

    ``day_legs_all``: the full real day (leg_id, tails, times, turn checks);
    ``C_day``: the day's transfer set from step 8 (restricted here to the
    instance's legs). Returns a dict of DataFrames + params.
    """
    slot, W = cfg["model"]["slot_min"], spec["window_min"]
    if W % slot:
        raise ValueError("window must be a multiple of slot_min")
    tau = cfg["rotations"]["tau_min"]
    L = select_instance_legs(day_legs_all, spec)

    legs = pd.DataFrame({
        "leg_id": L["leg_id"], "origin": L["ORIGIN"], "dest": L["DEST"],
        "block_min": L["block_min"].astype(int), "pref_dep_min": L["dep_min"].astype(int),
        "win_lo_min": (L["dep_min"] - W).astype(int), "win_hi_min": (L["dep_min"] + W).astype(int),
        "tail_baseline": L["TAIL_NUM"],
    })
    if (legs["win_lo_min"] < 0).any():
        raise ValueError("window reaches before midnight")
    arcs = build_arcs(legs.rename(columns={"dest": "DEST", "origin": "ORIGIN"}), tau)

    ids = set(legs["leg_id"])
    C = C_day[C_day["in_leg_id"].isin(ids) & C_day["out_leg_id"].isin(ids)]
    transfers = C[["in_leg_id", "out_leg_id", "market_od", "weight_pax_per_day"]].reset_index(drop=True)
    Li = legs.set_index("leg_id")
    i_, j_ = transfers["in_leg_id"], transfers["out_leg_id"]
    # range of the gap dep_j - arr_i over the windows (for tight big-M on z_ij)
    transfers["gap_lo_min"] = (Li.loc[j_, "win_lo_min"].values
                               - Li.loc[i_, "win_hi_min"].values - Li.loc[i_, "block_min"].values)
    transfers["gap_hi_min"] = (Li.loc[j_, "win_hi_min"].values
                               - Li.loc[i_, "win_lo_min"].values - Li.loc[i_, "block_min"].values)

    base = L.sort_values(["TAIL_NUM", "dep_min"])
    base = pd.DataFrame({"leg_id": base["leg_id"], "tail": base["TAIL_NUM"],
                         "seq": base.groupby("TAIL_NUM").cumcount(),
                         "dep_min": base["dep_min"].astype(int),
                         "arr_min": base["arr_min"].astype(int)}).reset_index(drop=True)
    first = base[base["seq"] == 0].merge(legs[["leg_id", "origin"]], on="leg_id")
    start_avail = first["origin"].value_counts().to_dict()
    K = int(base["tail"].nunique())

    cap_dep, cap_arr = hub_capacity(day_legs_all, cfg)
    n_opt = 2 * W // slot + 1
    last_min = int(legs["win_hi_min"].max() + legs["block_min"].max())
    n_slots = last_min // slot + 1
    params = {
        "name": spec["name"], "day": f"{spec['day']:%Y-%m-%d}",
        "airports": sorted(set(legs["origin"]) | set(legs["dest"])), "hub": cfg["scope"]["hub"],
        "dep_before": spec["dep_before"], "window_min": W, "end_balance": bool(spec["end_balance"]),
        "tau": {a: tau[a] for a in sorted(tau)}, "tau_applies_at": "landing station (dest of arriving leg)",
        "mct": cfg["transfers"]["mct_min"], "dmax": cfg["transfers"]["dmax_min"],
        "connection_rule": cfg["transfers"]["connection_rule"],
        "transfers_mode": cfg["transfers"]["transfers_mode"],
        "overrides": spec["overrides"], "sensitivity": cfg["sensitivity"],
        "K": K, "start_avail": start_avail,
        "slot_min": slot, "dep_options_per_leg": n_opt,
        "hub_cap_bucket_min": cfg["model"]["hub_cap_bucket_min"],
        "cap_dep_value": cap_dep, "cap_arr_value": cap_arr,
        "cap_slot_origin_min": 0,
        "cap_dep": [cap_dep] * n_slots, "cap_arr": [cap_arr] * n_slots,
        "objective": {"wait": cfg["model"]["objective"]["wait"],
                      "missed": cfg["transfers"]["missed_penalty"],
                      "deviation": cfg["model"]["objective"]["deviation"]},
    }
    n_u = int(legs["origin"].map(lambda a: start_avail.get(a, 0) > 0).sum())
    soft = cfg["transfers"]["transfers_mode"] == "soft"
    counts = {"legs": len(legs), "K": K, "transfer_pairs": len(transfers), "arcs": len(arcs),
              "bin_x": len(legs) * n_opt, "bin_y": len(arcs), "bin_u": n_u, "bin_v": len(legs),
              "bin_z": len(transfers) if soft else 0}
    counts["binaries"] = sum(counts[k] for k in ("bin_x", "bin_y", "bin_u", "bin_v", "bin_z"))
    counts["bigM_constraints"] = int((arcs["big_m"] > 0).sum())
    params["counts"] = counts
    return {"legs": legs, "transfers": transfers, "arcs": arcs, "baseline": base, "params": params}
