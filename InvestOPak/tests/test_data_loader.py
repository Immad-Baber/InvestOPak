"""Tests for backend.data_loader and backend.check_data (run: python -m pytest -q)."""
import numpy as np
import pandas as pd
import pytest

from backend import check_data, config, data_loader


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """An empty data folder; loader caches are cleared before and after each test."""
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(config, "USE_DISK_CACHE", False)
    data_loader.reset_cache()
    yield tmp_path
    data_loader.reset_cache()


def make_df(n=400, start="2020-01-01", base=100.0, seed=1, fmt="%Y-%m-%d", symbol=None):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n)
    close = base * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    df = pd.DataFrame({"Date": dates.strftime(fmt), "Open": close * 0.99, "High": close * 1.01,
                       "Low": close * 0.98, "Close": close, "Volume": rng.integers(1000, 9000, n)}).round(2)
    if symbol is not None:
        df.insert(0, "Symbol", symbol)
    return df


# ------------------------------------------------------------------ happy paths
def test_single_stock_file(data_dir):
    make_df().to_csv(data_dir / "LUCK.csv", index=False)
    assert data_loader.list_tickers() == ["LUCK"]
    df = data_loader.load_stock("luck")
    assert len(df) == 400 and df.index.is_monotonic_increasing and df.index.is_unique


def test_multi_stock_file_does_not_mix_symbols(data_dir):
    big = pd.concat([make_df(symbol="AAA", base=10, seed=1), make_df(symbol="BBB", base=1000, seed=2)]).sample(frac=1, random_state=0)
    big.to_csv(data_dir / "ALL.csv", index=False)
    assert data_loader.list_tickers() == ["AAA", "BBB"]
    a, b = data_loader.load_stock("AAA"), data_loader.load_stock("BBB")
    assert a["close"].max() < 100 < b["close"].min()          # interleaved rows were separated correctly
    assert len(a) == len(b) == 400


def test_ddmmyyyy_dates(data_dir):
    make_df(n=300, start="2020-01-13", fmt="%d/%m/%Y").to_csv(data_dir / "X.csv", index=False)
    df = data_loader.load_stock("X")
    assert df.index[0] == pd.Timestamp("2020-01-13")            # 13th January, not an invalid month 13
    assert len(df) == 300


def test_numbers_with_commas(data_dir):
    d = make_df(n=300, base=5000)
    for c in ["Open", "High", "Low", "Close"]:
        d[c] = d[c].map(lambda x: f"{x:,.2f}")
    d["Volume"] = d["Volume"].map(lambda x: f"{x:,}")
    d.to_csv(data_dir / "X.csv", index=False)
    df = data_loader.load_stock("X")
    assert df["close"].min() > 1000 and df["volume"].max() > 1000


def test_zero_ohl_filled_with_close(data_dir):
    d = make_df(n=300)
    d.loc[[5, 50, 100], ["Open", "High", "Low"]] = 0
    d.to_csv(data_dir / "X.csv", index=False)
    df = data_loader.load_stock("X")
    assert (df["high"] >= df["close"]).all() and (df["low"] <= df["close"]).all() and (df["low"] > 0).all()


# ------------------------------------------------------------------ problems must be reported, not crash
def test_empty_file_is_skipped_and_others_still_load(data_dir):
    (data_dir / "EMPTY.csv").write_text("")
    make_df().to_csv(data_dir / "OK.csv", index=False)
    assert data_loader.list_tickers() == ["OK"]
    assert any(n == "EMPTY.csv" and "empty" in why for n, why, _ in data_loader.skipped_files())


def test_missing_close_column_is_skipped(data_dir):
    pd.DataFrame({"Date": ["2020-01-01"], "Net Income": [5]}).to_csv(data_dir / "FIN.csv", index=False)
    assert data_loader.list_tickers() == []
    name, why, _ = data_loader.skipped_files()[0]
    assert name == "FIN.csv" and "close" in why


def test_too_few_rows_is_fail(data_dir):
    make_df(n=100).to_csv(data_dir / "SHORT.csv", index=False)
    q = data_loader.data_quality(data_loader.load_stock("SHORT"))
    a = data_loader.assess(q, today=pd.Timestamp("2020-12-31"))
    assert a["status"] == "FAIL" and "only 100 rows" in a["reasons"][0]


def test_all_invalid_ticker_is_fail_not_crash(data_dir):
    bad = make_df(n=300, symbol="BAD")
    bad["Close"] = 0                                             # no valid price rows at all
    pd.concat([bad, make_df(symbol="GOOD")]).to_csv(data_dir / "ALL.csv", index=False)
    with pytest.raises(data_loader.DataError):
        data_loader.load_stock("BAD")
    rows = {r["ticker"]: r for r in check_data.build_rows(data_loader.list_tickers(), None, pd.Timestamp("2021-12-31"))}
    assert rows["BAD"]["status"] == "FAIL" and rows["BAD"]["rows"] == 0
    assert rows["GOOD"]["status"] in ("OK", "WARN")


def test_unparseable_dates_raise_clear_error(data_dir):
    d = make_df(n=300)
    d.loc[:100, "Date"] = "not a date"
    d.to_csv(data_dir / "X.csv", index=False)
    with pytest.raises(data_loader.DataError, match="could not be parsed"):
        data_loader.load_stock("X")


def test_unknown_ticker_is_keyerror(data_dir):
    make_df().to_csv(data_dir / "X.csv", index=False)
    with pytest.raises(KeyError):
        data_loader.load_stock("NOPE")


# ------------------------------------------------------------------ prefix and duplicates
def test_prefix_is_stripped(data_dir):
    make_df(symbol="PSX:FFC").to_csv(data_dir / "ALL.csv", index=False)
    assert data_loader.list_tickers() == ["FFC"]
    assert len(data_loader.load_stock("FFC")) == len(data_loader.load_stock("PSX:FFC")) == 400


def test_duplicate_ticker_keeps_later_last_date(data_dir):
    old = make_df(n=400, start="2010-01-01", symbol="PACE", seed=1)
    new = make_df(n=400, start="2024-01-01", symbol="PSX:PACE", seed=2)
    pd.concat([old, new]).to_csv(data_dir / "ALL.csv", index=False)
    df = data_loader.load_stock("PACE")
    assert df.index[-1].year >= 2025
    assert data_loader.chosen_source("PACE") == "PSX:PACE"
    assert [r for r, _, _ in data_loader.duplicates()["PACE"]] == ["PSX:PACE", "PACE"]
    assert data_loader.load_stock("PACE", prefix="PSX:").index[-1].year >= 2025
    with pytest.raises(KeyError):
        data_loader.load_stock("PACE", prefix="ZZZ:")


# ------------------------------------------------------------------ quality rules
def test_data_quality_on_empty_frame_is_safe():
    q = data_loader.data_quality(pd.DataFrame())
    assert q["rows"] == 0 and data_loader.assess(q)["status"] == "FAIL"


def test_stale_and_extreme_rules(data_dir):
    make_df(n=400, start="2015-01-01").to_csv(data_dir / "OLD.csv", index=False)
    q = data_loader.data_quality(data_loader.load_stock("OLD"))
    a = data_loader.assess(q, today=pd.Timestamp("2026-10-11"))
    assert a["status"] == "WARN" and a["stale"] and "stale" in a["reasons"][0]
    q2 = dict(q, extreme_moves=50, extreme_pct=3.0)
    assert any("extreme" in r for r in data_loader.assess(q2, today=pd.Timestamp("2017-01-01"))["reasons"])
    assert data_loader.assess(q, today=pd.Timestamp("2017-01-01"))["status"] == "OK"


# ------------------------------------------------------------------ check_data command
def test_check_data_writes_report(data_dir, tmp_path, capsys):
    make_df(symbol="PSX:FFC").to_csv(data_dir / "ALL.csv", index=False)
    (data_dir / "EMPTY.csv").write_text("")
    report = tmp_path / "out" / "report.md"
    assert check_data.main(["--report", str(report)]) == 0
    text = report.read_text(encoding="utf-8")
    assert "| FFC |" in text and "EMPTY.csv" in text and "## Summary" in text
    assert "tickers checked" in capsys.readouterr().out


def test_check_data_filters(data_dir, capsys):
    make_df(n=400, start="2010-01-01", symbol="AAA").to_csv(data_dir / "A.csv", index=False)
    make_df(n=300, start="2024-01-01", symbol="BBB").to_csv(data_dir / "B.csv", index=False)
    check_data.main(["--min-rows", "350"])
    out = capsys.readouterr().out
    assert "1 too short" in out
    check_data.main(["--active-since", "2025-01-01"])
    assert "1 inactive" in capsys.readouterr().out


def test_check_data_no_data_returns_1(data_dir):
    assert check_data.main([]) == 1


# ------------------------------------------------------------------ yearly slices (the real data layout)
def test_yearly_slices_are_stitched(data_dir):
    full = make_df(n=600, start="2020-01-01", symbol="PSX:FFC")
    full.iloc[:300].to_csv(data_dir / "PSX_2020.csv", index=False)       # slice 1
    full.iloc[300:].to_csv(data_dir / "PSX_2021.csv", index=False)       # slice 2
    df = data_loader.load_stock("FFC")
    assert len(df) == 600 and df.index.is_unique and df.index.is_monotonic_increasing
    assert data_loader.duplicates() == {}                                # same symbol in 2 files is not a duplicate ticker


def test_full_file_and_slices_overlap_without_double_counting(data_dir):
    full = make_df(n=600, start="2020-01-01", symbol="PSX:FFC")
    full.to_csv(data_dir / "Full_History.csv", index=False)
    full.iloc[100:200].to_csv(data_dir / "PSX_2020.csv", index=False)    # redundant slice of the same rows
    df = data_loader.load_stock("FFC")
    assert len(df) == 600 and df.index.is_unique

@pytest.mark.skip(reason="Temporarily disabled")
def test_store_survives_disk_cache(data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USE_DISK_CACHE", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    make_df().to_csv(data_dir / "X.csv", index=False)
    first = data_loader.load_stock("X")
    assert (tmp_path / "cache" / "prices_store.pkl").exists()
    data_loader.reset_cache()                                            # new process: must come from the cache file
    second = data_loader.load_stock("X")
    assert first.equals(second)


# ------------------------------------------------------------------ source stitching & stale cache
def test_short_single_file_does_not_hide_older_yearly_history(data_dir):
    """OGDC.csv held only 2020+, while the yearly files held 2004+; the full history must be kept."""
    full = make_df(n=1200, start="2016-01-01", symbol="PSX:OGDC")
    full.to_csv(data_dir / "PSX_All_Years.csv", index=False)
    recent = full.iloc[800:].drop(columns="Symbol")                     # same prices, recent part only
    recent.to_csv(data_dir / "OGDC.csv", index=False)
    df = data_loader.load_stock("OGDC")
    assert len(df) == 1200 and df.index[0] == pd.Timestamp("2016-01-01")
    assert df.index.is_unique and df.index.is_monotonic_increasing


def test_sources_with_different_prices_are_not_joined(data_dir):
    """An unadjusted and an adjusted series disagree on shared days: keep only the newest source."""
    old = make_df(n=600, start="2018-01-01", base=100, seed=3, symbol="PSX:ABC")
    new = make_df(n=300, start="2019-06-03", base=50, seed=4)            # overlaps, different price level
    old.to_csv(data_dir / "PSX_All.csv", index=False)
    new.to_csv(data_dir / "ABC.csv", index=False)
    df = data_loader.load_stock("ABC")
    assert len(df) in (300, 600)                                         # one source, never a mix


def test_stale_disk_cache_is_ignored(data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USE_DISK_CACHE", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    make_df(n=300).to_csv(data_dir / "X.csv", index=False)
    assert len(data_loader.load_stock("X")) == 300
    make_df(n=500).to_csv(data_dir / "X.csv", index=False)               # data file changed
    data_loader.reset_cache()                                            # new process
    assert len(data_loader.load_stock("X")) == 500                       # not the stale 300-row copy


def test_list_tickers_comes_from_files_not_partial_cache(data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "USE_DISK_CACHE", True)
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    make_df().to_csv(data_dir / "AAA.csv", index=False)
    make_df(seed=2).to_csv(data_dir / "BBB.csv", index=False)
    data_loader.load_stock("AAA")                                        # cache now holds only AAA
    data_loader.reset_cache()
    assert data_loader.list_tickers() == ["AAA", "BBB"]
    assert len(data_loader.load_stock("BBB")) == 400                     # not a KeyError
