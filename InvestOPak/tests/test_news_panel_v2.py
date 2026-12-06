"""Timing and no-look-ahead tests for scripts/news_pipeline/build_news_panel_v2.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "news_pipeline"))
import build_news_panel_v2 as bp  # noqa: E402

CAL = pd.to_datetime(["2025-01-06", "2025-01-07", "2025-01-08", "2025-01-09", "2025-01-10",
                      "2025-01-13"]).to_numpy()          # Mon..Fri, next Mon


def _avail(ts, prec):
    return bp.available_session(pd.Series([ts]), pd.Series([prec]), CAL).iloc[0]


def test_psx_hours_alignment():
    # before the 15:00 cutoff on a trading day -> usable at that day's close
    assert _avail("2025-01-07T11:30:00+05:00", "DATETIME") == pd.Timestamp("2025-01-07")
    # after the cutoff (or after the 15:30 close) -> next trading day
    assert _avail("2025-01-07T15:10:00+05:00", "DATETIME") == pd.Timestamp("2025-01-08")
    assert _avail("2025-01-07T20:00:00+05:00", "DATETIME") == pd.Timestamp("2025-01-08")
    # UTC timestamps are converted to PKT first (09:00Z = 14:00 PKT, before cutoff)
    assert _avail("2025-01-07T09:00:00Z", "DATETIME") == pd.Timestamp("2025-01-07")
    # date only: time unknown -> conservatively next trading day
    assert _avail("2025-01-07", "DATE") == pd.Timestamp("2025-01-08")
    # weekend news -> Monday
    assert _avail("2025-01-11T10:00:00+05:00", "DATETIME") == pd.Timestamp("2025-01-13")
    # Friday after close -> Monday
    assert _avail("2025-01-10T18:00:00+05:00", "DATETIME") == pd.Timestamp("2025-01-13")


def test_no_news_is_not_neutral_and_no_lookahead():
    events = pd.DataFrame({"k": ["A", "A"], "session": pd.to_datetime(["2025-01-07", "2025-01-10"]),
                           "sent": [0.0, 0.8]})
    f = bp._rolling_block(bp._daily(events, "k", []), "k", CAL, "x", []).set_index("trading_date")
    # Monday: no news yet -> count 0, has_news 0, sentiment NaN (not 0)
    assert f.loc["2025-01-06", "x_count_5d"] == 0 and np.isnan(f.loc["2025-01-06", "x_sent_5d"])
    # Tuesday: one neutral article -> has_news 1 and sentiment exactly 0
    assert f.loc["2025-01-07", "x_has_news_1d"] == 1 and f.loc["2025-01-07", "x_sent_5d"] == 0.0
    # Thursday must not see Friday's positive article
    assert f.loc["2025-01-09", "x_sent_5d"] == 0.0
    # appending a future article does not change any earlier row
    more = pd.concat([events, pd.DataFrame({"k": ["A"], "session": [pd.Timestamp("2025-01-13")], "sent": [-1.0]})])
    g = bp._rolling_block(bp._daily(more, "k", []), "k", CAL, "x", []).set_index("trading_date")
    cols = [c for c in f.columns if c != "k"]
    pd.testing.assert_frame_equal(f.loc[:"2025-01-10", cols], g.loc[:"2025-01-10", cols])
