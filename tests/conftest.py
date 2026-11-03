"""Shared fixtures. Real-data fixtures skip when data/raw is absent."""
import pandas as pd
import pytest

from src.config import load_config


@pytest.fixture(scope="session")
def cfg():
    return load_config("config.yaml")


@pytest.fixture(scope="session")
def raw(cfg):
    path = cfg["paths"]["raw_dir"] / cfg["paths"]["ontime_file"]
    if not path.exists():
        pytest.skip("raw on-time file not available")
    from src.load import load_ontime
    return load_ontime(cfg)


@pytest.fixture(scope="session")
def legs(raw, cfg):
    from src.legs import filter_legs
    return filter_legs(raw, cfg)


@pytest.fixture(scope="session")
def fleet(legs, cfg):
    from src.fleet import fleet_join
    return fleet_join(legs, cfg)


@pytest.fixture(scope="session")
def timed(fleet):
    from src.times import add_times
    return add_times(fleet[0])


@pytest.fixture(scope="session")
def rot(timed):
    from src.rotations import build_rotations
    return build_rotations(timed)


def make_legs(rows):
    """Build a tiny synthetic leg table: rows of (date, tail, origin, dest, dep, arr)."""
    df = pd.DataFrame(rows, columns=["FL_DATE", "TAIL_NUM", "ORIGIN", "DEST", "dep_min", "arr_min"])
    df["FL_DATE"] = pd.to_datetime(df["FL_DATE"])
    df["block_min"] = df["arr_min"] - df["dep_min"]
    df["OP_CARRIER_FL_NUM"] = [str(i) for i in range(len(df))]
    df["CANCELLED"] = 0
    return df
