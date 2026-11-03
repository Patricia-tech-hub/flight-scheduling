"""Step 4 — convert hhmm scheduled times to minutes after midnight."""
import pandas as pd


def hhmm_to_min(s: pd.Series) -> pd.Series:
    """Convert ``hhmm`` strings (e.g. "0835", "2400") to minutes after midnight.

    "2400" maps to 1440. Raises on malformed values (minutes >= 60, hours > 24).
    """
    s = s.astype(str).str.strip().str.zfill(4)
    ok = s.str.fullmatch(r"\d{4}")
    if not ok.all():
        raise ValueError(f"malformed hhmm values: {s[~ok].unique()[:5]}")
    h = s.str[:2].astype(int)
    m = s.str[2:].astype(int)
    if ((m >= 60) | (h > 24) | ((h == 24) & (m > 0))).any():
        raise ValueError("out-of-range hhmm values")
    return h * 60 + m


def add_times(legs: pd.DataFrame) -> pd.DataFrame:
    """Add ``dep_min``, ``arr_min`` and ``block_min``.

    If arrival < departure the leg crosses midnight and 1440 is added to the
    arrival. All airports are on Hawaii time, so block = arr - dep and should
    equal CRS_ELAPSED_TIME; mismatches are reported, not dropped.
    """
    df = legs.copy()
    df["dep_min"] = hhmm_to_min(df["CRS_DEP_TIME"])
    df["arr_min"] = hhmm_to_min(df["CRS_ARR_TIME"])
    overnight = df["arr_min"] < df["dep_min"]
    df.loc[overnight, "arr_min"] += 1440
    df["block_min"] = df["arr_min"] - df["dep_min"]
    mismatch = (df["block_min"] != df["CRS_ELAPSED_TIME"]).sum()
    print(f"[4 times] {len(df):,} legs; overnight arrivals shifted: {int(overnight.sum())}; "
          f"block min/median/max = {df['block_min'].min()}/{df['block_min'].median():g}/"
          f"{df['block_min'].max()}; block != CRS_ELAPSED_TIME: {int(mismatch)}")
    return df
