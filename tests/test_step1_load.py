"""Step 1 invariant: every FL_DATE parses, all in the configured month, and
hhmm times keep their leading zeros."""


def test_dates_parsed_and_in_month(raw, cfg):
    assert raw["FL_DATE"].notna().all()
    assert (raw["FL_DATE"].dt.year == cfg["scope"]["year"]).all()
    assert (raw["FL_DATE"].dt.month == cfg["scope"]["month"]).all()


def test_hhmm_keeps_leading_zeros(raw):
    for col in ("CRS_DEP_TIME", "CRS_ARR_TIME"):
        assert (raw[col].str.len() == 4).all()
