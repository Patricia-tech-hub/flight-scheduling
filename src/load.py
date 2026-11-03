"""Step 1 — load the raw BTS on-time file."""
import pandas as pd

FL_DATE_FORMAT = "%m/%d/%Y %I:%M:%S %p"   # e.g. "9/1/2025 12:00:00 AM"


def load_ontime(cfg: dict) -> pd.DataFrame:
    """Read T_ONTIME_REPORTING.csv as strings and parse FL_DATE to a date.

    All columns are read with ``dtype=str`` so that ``hhmm`` times keep their
    leading zeros. ``FL_DATE`` becomes a ``datetime64`` (midnight), ``CANCELLED``
    an int, ``CRS_ELAPSED_TIME`` and ``DISTANCE`` floats. Raises if any date
    fails to parse.
    """
    path = cfg["paths"]["raw_dir"] / cfg["paths"]["ontime_file"]
    df = pd.read_csv(path, dtype=str)
    df["FL_DATE"] = pd.to_datetime(df["FL_DATE"], format=FL_DATE_FORMAT)
    if df["FL_DATE"].isna().any():
        raise ValueError(f"{df['FL_DATE'].isna().sum()} rows with unparseable FL_DATE")
    df["CANCELLED"] = df["CANCELLED"].astype(float).astype(int)
    for col in ("CRS_ELAPSED_TIME", "DISTANCE"):
        df[col] = df[col].astype(float)
    print(f"[1 load] {len(df):,} rows, {df['OP_UNIQUE_CARRIER'].nunique()} carriers, "
          f"dates {df['FL_DATE'].min():%Y-%m-%d} .. {df['FL_DATE'].max():%Y-%m-%d}")
    return df
