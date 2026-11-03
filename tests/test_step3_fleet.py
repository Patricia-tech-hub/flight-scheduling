"""Step 3 invariants: no leg disappears silently (kept + dropped = input), all
kept legs are the scope model, every dropped leg has a reason and is logged."""
import pandas as pd


def test_no_silent_drop(legs, fleet):
    kept, dropped = fleet
    assert len(kept) + len(dropped) == len(legs)


def test_kept_are_scope_model(fleet, cfg):
    kept, _ = fleet
    assert (kept["model"] == cfg["scope"]["aircraft_model"]).all()
    assert kept["TAIL_NUM"].notna().all()


def test_dropped_logged_with_reason(fleet, cfg):
    _, dropped = fleet
    assert dropped["drop_reason"].notna().all()
    logged = pd.read_csv(cfg["paths"]["interim_dir"] / "dropped_legs.csv")
    assert len(logged) == len(dropped)
