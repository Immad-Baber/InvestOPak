from backend import track_record


def _fake_result():
    """Minimal walk-forward result in the shape walkforward.run() writes."""
    per = lambda said, share, right, act, caught: {"said_days": said, "share_said": share, "right_when_said": right,
                                                    "share_actual": act, "caught_when_true": caught}
    return {
        "overall": {
            "resolved": 1000,
            "accuracy": {"hmm": .5, "simple_trend_rule": .55, "always_most_common_regime": .44,
                         "most_common_regime": "Bullish"},
            "kappa": {"hmm": .25, "simple_trend_rule": .30},
            "per_regime": {"Bullish": per(400, .4, .6, .44, .55), "Sideways": per(400, .4, .4, .31, .5),
                           "Bearish": per(200, .2, .5, .25, .4)},
            "detection": {"episodes": 50, "caught_pct": .6, "median_delay_days": 5.0},
            "hindsight_agreement": .8,
            "next_20d_volatility_by_label": {"Bullish": .14, "Bearish": .25},
            "calibration_comparison": {"raw_hmm": {"mean_prob": .95}, "platt_with_regime": {"mean_prob": .5}},
        },
        "by_year": [{"year": 2010, "hmm_accuracy": .5, "simple_rule_accuracy": .55, "days": 250,
                     "pct_said_bullish": .5, "pct_said_sideways": .3, "pct_said_bearish": .2,
                     "pct_actual_bullish": .4, "pct_actual_sideways": .4, "pct_actual_bearish": .2}],
        "folds": [{"test_year": 2010, "status": "ok", "said_mostly": "Bullish", "actually_mostly": "Sideways",
                   "actual_year_return": .1}],
    }


def test_build_plain_language_payload():
    t = track_record.build("TEST", _fake_result())
    assert t["available"] and t["tested_from"] == 2010 and t["right_pct"] == 50.0
    assert t["signals"]["Bullish"]["name"] == "Upward trend"
    assert t["signals"]["Bullish"]["right_when_said_pct"] == 60.0
    assert t["years"][0]["said_mostly"] == "Upward trend" and t["years"][0]["actually_mostly"] == "Sideways / range-bound"
    assert t["detection"]["median_days"] == 5.0
    assert t["verdict"]["level"] == "fair" and "simple rule" in t["verdict"]["text"]


def test_verdict_levels_are_honest():
    assert track_record._verdict(0.01, 0.3, 5000)["level"] == "none"
    assert track_record._verdict(0.1, 0.3, 5000)["level"] == "weak"
    assert track_record._verdict(0.5, 0.3, 5000)["level"] == "good"
    assert track_record._verdict(0.5, 0.3, 50)["level"] == "not_enough_data"


def test_unknown_ticker_is_unavailable():
    out = track_record.for_ticker("NO_SUCH_TICKER_XYZ")
    assert out["available"] is False and "reason" in out


def test_api_routes():
    from fastapi.testclient import TestClient
    from backend.main import app
    c = TestClient(app)
    assert c.get("/api/track-record").status_code == 200
    assert c.get("/api/track-record/NO_SUCH_TICKER_XYZ").json()["available"] is False


def test_previous_model_is_optional(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(track_record, "WF_DIR", tmp_path)
    (tmp_path / "market").mkdir()
    (tmp_path / "market" / "ABC.json").write_text(json.dumps(_fake_result()))
    out = track_record.for_ticker("ABC")
    assert out["available"] and out["previous_model"] is None
    (tmp_path / "previous_model" / "market").mkdir(parents=True)
    old = _fake_result(); old["overall"]["accuracy"]["hmm"] = .4
    (tmp_path / "previous_model" / "market" / "ABC.json").write_text(json.dumps(old))
    track_record._load.cache_clear()
    assert track_record.for_ticker("ABC")["previous_model"]["right_pct"] == 40.0
