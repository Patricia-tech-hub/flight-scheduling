"""Step 3 — join tails to the FAA registry and keep the scope aircraft type."""
import pandas as pd


def load_faa_types(cfg: dict) -> pd.DataFrame:
    """Return a table ``n_number`` (with leading "N") -> ``model`` from the FAA
    MASTER and ACFTREF files (space-padded, UTF-8 BOM)."""
    raw = cfg["paths"]["raw_dir"]
    master = pd.read_csv(raw / cfg["paths"]["faa_master_file"], dtype=str,
                         encoding="utf-8-sig", usecols=["N-NUMBER", "MFR MDL CODE"])
    ref = pd.read_csv(raw / cfg["paths"]["faa_acftref_file"], dtype=str,
                      encoding="utf-8-sig", usecols=["CODE", "MFR", "MODEL"])
    master = master.apply(lambda s: s.str.strip())
    ref = ref.apply(lambda s: s.str.strip())
    out = master.merge(ref, left_on="MFR MDL CODE", right_on="CODE", how="left")
    out["n_number"] = "N" + out["N-NUMBER"]
    return out[["n_number", "MFR", "MODEL"]].rename(columns={"MFR": "mfr", "MODEL": "model"})


def fleet_join(legs: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach the FAA model to every leg and keep only ``scope.aircraft_model``.

    Dropped legs (missing tail, tail not in the registry, or another model) are
    written to ``data/interim/dropped_legs.csv`` with a ``drop_reason`` column.
    Returns ``(kept, dropped)``; ``len(kept) + len(dropped) == len(legs)``.
    """
    model = cfg["scope"]["aircraft_model"]
    types = load_faa_types(cfg)
    if types["n_number"].duplicated().any():
        raise ValueError("duplicate N-numbers in FAA MASTER")
    df = legs.merge(types, left_on="TAIL_NUM", right_on="n_number", how="left",
                    validate="many_to_one").drop(columns="n_number")

    reason = pd.Series(pd.NA, index=df.index, dtype="string")
    reason[df["model"] != model] = "other model"
    reason[df["model"].isna()] = "tail not in FAA registry"
    reason[df["TAIL_NUM"].isna()] = "missing tail number"
    df["drop_reason"] = reason

    dropped = df[df["drop_reason"].notna()].reset_index(drop=True)
    kept = df[df["drop_reason"].isna()].drop(columns="drop_reason").reset_index(drop=True)

    out_dir = cfg["paths"]["interim_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    dropped.to_csv(out_dir / "dropped_legs.csv", index=False)

    print(f"[3 fleet] kept {len(kept):,} {model} legs on {kept['TAIL_NUM'].nunique()} tails; "
          f"dropped {len(dropped)} -> dropped_legs.csv")
    if len(dropped):
        summary = dropped.groupby("drop_reason").agg(
            legs=("drop_reason", "size"), cancelled=("CANCELLED", "sum"))
        print(summary.to_string())
    return kept, dropped
