"""Step 6 — baseline KPIs of the real schedule on the planning day."""
import pandas as pd


def baseline_kpis(dlegs: pd.DataFrame, transfers: pd.DataFrame | None = None) -> dict:
    """KPIs of the real timetable and rotations for one day.

    Aircraft used, block hours (total and per aircraft), legs per aircraft,
    and — if a transfer set ``C`` (step 8) is given — passenger-weighted
    transfer waiting at the hub: total pax-minutes and mean minutes per pax.
    """
    per_tail = dlegs.groupby("TAIL_NUM")["block_min"].sum() / 60
    k = {
        "aircraft_used": int(dlegs["TAIL_NUM"].nunique()),
        "legs": len(dlegs),
        "block_h_total": round(per_tail.sum(), 2),
        "block_h_per_ac_mean": round(per_tail.mean(), 2),
        "block_h_per_ac_min": round(per_tail.min(), 2),
        "block_h_per_ac_max": round(per_tail.max(), 2),
        "legs_per_ac_mean": round(dlegs.groupby("TAIL_NUM").size().mean(), 2),
    }
    if "turn_ok" in dlegs:
        # turnarounds checked against tau of the station where the aircraft lands
        k["turns_below_tau"] = int((~dlegs["turn_ok"]).sum())
    if transfers is not None and len(transfers):
        w = transfers["weight_pax_per_day"]
        k["transfer_pairs"] = len(transfers)
        k["transfer_pax_per_day"] = round(w.sum(), 2)
        k["transfer_wait_pax_min"] = round((w * transfers["gap_min"]).sum(), 1)
        k["transfer_wait_mean_min"] = round((w * transfers["gap_min"]).sum() / w.sum(), 1)
    return k
