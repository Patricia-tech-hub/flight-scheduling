"""Step 8 — allocate market transfer demand to (inbound, outbound) leg pairs."""
import pandas as pd


def allocate_transfers(matrix: pd.DataFrame, dlegs: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Allocate each market's daily flow to leg pairs of one day's real schedule.

    1. Markets below ``transfers.min_market_pax_per_day`` are dropped (reported).
    2. For market (X, Y) the inbound legs are the day's X->hub legs that have a
       feasible outbound, i.e. a hub->Y leg j with MCT <= dep_j - arr_i <= Dmax.
       The flow is split equally over those inbound legs, and each inbound leg
       is paired with its *first* feasible outbound. X->hub legs without a
       feasible outbound get nothing (reported).
    3. Coverage is applied **within each market**: pairs are ordered by weight
       (desc), then gap (asc, i.e. shortest connections first — weights are
       equal within a market, so this is the effective tie-break), then
       inbound arrival; the shortest prefix with at least ``transfers.coverage``
       of the market's allocated pax is kept.

    Returns ``(C, stats)``; C has columns in_leg_id, out_leg_id, market_od,
    weight_pax_per_day, arr_in_min, dep_out_min, gap_min.
    """
    t, hub = cfg["transfers"], cfg["scope"]["hub"]
    mct, dmax, cov = t["mct_min"], t["dmax_min"], t["coverage"]
    small = matrix[matrix["pax_per_day"] < t["min_market_pax_per_day"]]
    big = matrix[matrix["pax_per_day"] >= t["min_market_pax_per_day"]]
    inb = dlegs[dlegs["DEST"] == hub]
    outb = dlegs[dlegs["ORIGIN"] == hub]
    rows, unserved = [], []
    n_in_total = n_in_used = 0
    for X, Y, pax in big[["X", "Y", "pax_per_day"]].itertuples(index=False):
        ins = inb[inb["ORIGIN"] == X]
        outs = outb[outb["DEST"] == Y].sort_values("dep_min")
        pairs = []
        for i in ins.itertuples():
            gap = outs["dep_min"] - i.arr_min
            ok = outs[(gap >= mct) & (gap <= dmax)]
            if len(ok):
                j = ok.iloc[0]
                pairs.append((i.leg_id, j["leg_id"], i.arr_min, j["dep_min"]))
        n_in_total += len(ins)
        n_in_used += len(pairs)
        if not pairs:
            unserved.append((X, Y, pax))
            continue
        for a, b, arr, dep in pairs:
            rows.append((a, b, f"{X}-{Y}", pax / len(pairs), arr, dep))
    C = pd.DataFrame(rows, columns=["in_leg_id", "out_leg_id", "market_od",
                                    "weight_pax_per_day", "arr_in_min", "dep_out_min"])
    C["gap_min"] = C["dep_out_min"] - C["arr_in_min"]
    if C.duplicated(["in_leg_id", "out_leg_id"]).any():
        raise ValueError("duplicate (in, out) leg pairs")
    C = C.sort_values(["market_od", "weight_pax_per_day", "gap_min", "arr_in_min"],
                      ascending=[True, False, True, True]).reset_index(drop=True)
    g = C.groupby("market_od")["weight_pax_per_day"]
    share_before = (g.cumsum() - C["weight_pax_per_day"]) / g.transform("sum")
    keep = share_before < cov - 1e-9          # keep until the market reaches coverage
    kept = C[keep].sort_values(["arr_in_min", "dep_out_min"]).reset_index(drop=True)

    per_mkt = pd.DataFrame({
        "pax_per_day": big.set_index(big["X"] + "-" + big["Y"])["pax_per_day"],
        "pairs_all": C.groupby("market_od").size(),
        "pairs_kept": kept.groupby("market_od").size(),
        "pax_kept": kept.groupby("market_od")["weight_pax_per_day"].sum(),
    }).fillna(0)
    per_mkt["share_kept"] = per_mkt["pax_kept"] / per_mkt["pax_per_day"]

    total = matrix["pax_per_day"].sum()
    allocated = C["weight_pax_per_day"].sum()
    stats = dict(
        markets=len(matrix), markets_dropped_small=len(small),
        pax_dropped_small=small["pax_per_day"].sum(),
        small=list(zip(small["X"], small["Y"], small["pax_per_day"].round(2))),
        markets_unserved=len(unserved), pax_unserved=sum(u[2] for u in unserved), unserved=unserved,
        inbound_legs_considered=n_in_total, inbound_legs_with_connection=n_in_used,
        pairs_all=len(C), pairs_kept=len(kept), pax_total=total, pax_allocated=allocated,
        pax_kept=kept["weight_pax_per_day"].sum(), per_market=per_mkt,
    )
    print(f"[8 allocate] MCT {mct}, Dmax {dmax}; markets {len(matrix)}: dropped {len(small)} "
          f"below {t['min_market_pax_per_day']} pax/day {stats['small']}; "
          f"{len(unserved)} with no feasible pair")
    print(f"[8 allocate] inbound legs with a connection {n_in_used}/{n_in_total} (market x leg)")
    print(f"[8 allocate] pairs: {len(C)} -> kept {len(kept)} covering {stats['pax_kept']:.1f} "
          f"of {allocated:.1f} allocated pax/day ({stats['pax_kept'] / allocated:.1%}); "
          f"{stats['pax_kept'] / total:.1%} of total demand {total:.1f}")
    return kept, stats
