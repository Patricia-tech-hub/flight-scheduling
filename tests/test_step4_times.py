"""Step 4 invariants: hhmm conversion incl. 2400 and midnight crossing; no leg
with block <= 0; block equals CRS_ELAPSED_TIME (single time zone)."""
import pandas as pd
import pytest

from src.times import add_times, hhmm_to_min


def test_hhmm_to_min():
    s = pd.Series(["0000", "0005", "0835", "1259", "2359", "2400", "945"])
    assert hhmm_to_min(s).tolist() == [0, 5, 515, 779, 1439, 1440, 585]


def test_hhmm_rejects_bad():
    with pytest.raises(ValueError):
        hhmm_to_min(pd.Series(["0860"]))
    with pytest.raises(ValueError):
        hhmm_to_min(pd.Series(["2401"]))


def test_midnight_crossing():
    legs = pd.DataFrame({"CRS_DEP_TIME": ["2330", "2300"], "CRS_ARR_TIME": ["0015", "2400"],
                         "CRS_ELAPSED_TIME": [45.0, 60.0]})
    out = add_times(legs)
    assert out["arr_min"].tolist() == [1455, 1440]
    assert out["block_min"].tolist() == [45, 60]


def test_real_block_positive(timed):
    assert (timed["block_min"] > 0).all()
    assert (timed["block_min"] == timed["CRS_ELAPSED_TIME"]).all()
