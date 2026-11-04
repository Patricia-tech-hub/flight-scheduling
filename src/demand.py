"""Step 7 — daily X->HNL->Y transfer demand from the DB1C coupon sample."""
import pandas as pd

BREAK_FIELDS = {"provisional": "Trip_Break_Provisional", "final": "Trip_Break"}


def load_coupons(cfg: dict) -> pd.DataFrame:
    """Read the pre-filtered DB1C coupon file (strings), with SeqNum, Coupons
    and Passengers as numbers and DwellTime as float (NaN on last coupons)."""
    path = cfg["paths"]["raw_dir"] / cfg["paths"]["db1c_coupon_file"]
    c = pd.read_csv(path, dtype=str)
    c["SeqNum"] = c["SeqNum"].astype(int)
    c["Coupons"] = c["Coupons"].astype(int)
    c["Passengers"] = c["Passengers"].astype(float)
    c["DwellTime"] = pd.to_numeric(c["DwellTime"], errors="coerce")
    print(f"[7 load] {len(c):,} coupons, {c['ItinID'].nunique():,} itineraries")
    return c


def coding_report(c: pd.DataFrame) -> dict:
    """Distinct values/counts of the fields that code trip breaks, for inspection."""
    out = {}
    for col in ("Trip_Break", "Trip_Break_Provisional", "CouponType"):
        out[col] = c[col].fillna("<empty>").value_counts()
    dw = c["DwellTime"]
    special = pd.Series({"NaN": dw.isna().sum(), "-1": (dw == -1).sum(), "9999": (dw == 9999).sum()})
    regular = dw[(dw >= 0) & (dw < 9999)]
    bins = pd.cut(regular, [0, 30, 45, 60, 90, 120, 240, 480, 1440, 9999], right=False).value_counts().sort_index()
    bins.index = bins.index.astype(str)
    out["DwellTime"] = pd.concat([special, bins])
    return out


def hub_pairs(c: pd.DataFrame, hub: str) -> pd.DataFrame:
    """All consecutive coupon pairs (SeqNum k, k+1 of the same ItinID) of the
    form X->hub then hub->Y, with fields of both coupons (suffix ``_2`` = k+1)."""
    c = c.sort_values(["ItinID", "SeqNum"])
    nxt = c.groupby("ItinID").shift(-1)
    p = c.join(nxt.add_suffix("_2"))
    p = p[(p["Dest"] == hub) & (p["Origin_2"] == hub) & (p["SeqNum_2"] == p["SeqNum"] + 1)].copy()
    p["X"], p["Y"] = p["Origin"], p["Dest_2"]
    p["same_mkt"] = p["MktID"] == p["MktID_2"]
    return p.reset_index(drop=True)


def classify(p: pd.DataFrame, rule: str) -> pd.Series:
    """Return a label per hub pair: 'connection', 'stopover' (trip break at the
    hub) or 'return' (X == Y, a turnaround, never a transfer)."""
    if rule == "market":
        brk = ~p["same_mkt"]
    else:
        brk = p[BREAK_FIELDS[rule]].notna()
    lab = pd.Series("connection", index=p.index)
    lab[brk] = "stopover"
    lab[p["X"] == p["Y"]] = "return"
    return lab


def transfer_matrix(c: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build daily transfer demand per market (X, Y).

    Connections are hub pairs labelled 'connection' by ``transfers.connection_rule``.
    Daily pax = sum(Passengers) * sample_scale / days_in_month. Returns
    ``(matrix, pairs)`` where ``matrix`` has columns X, Y, sample_pax, pax_per_day
    and ``pairs`` is the labelled hub-pair table (for reporting).
    """
    t = cfg["transfers"]
    p = hub_pairs(c, cfg["scope"]["hub"])
    p["label"] = classify(p, t["connection_rule"])
    conn = p[p["label"] == "connection"]
    m = (conn.groupby(["X", "Y"])["Passengers"].sum().rename("sample_pax").reset_index())
    m["pax_per_day"] = m["sample_pax"] * t["sample_scale"] / t["days_in_month"]
    m = m.sort_values("pax_per_day", ascending=False).reset_index(drop=True)
    n_lab = p["label"].value_counts()
    itin_lab = p.groupby("label")["ItinID"].nunique()
    print(f"[7 demand] rule = {t['connection_rule']}: {len(p):,} X->HNL->Y coupon pairs in "
          f"{p['ItinID'].nunique():,} itineraries")
    print(pd.DataFrame({"pairs": n_lab, "itineraries": itin_lab}).to_string())
    print(f"[7 demand] {len(m)} markets, {m['pax_per_day'].sum():.1f} transfer pax/day")
    return m, p
