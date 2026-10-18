"""Investor-facing "track record" built from the yearly walk-forward regime test (walkforward.py).

The walk-forward files are written for researchers (kappa, Brier, confusion matrices). This
module turns them into the plain questions an investor asks:

  * When the app said "upward trend", was the market really in an upward trend?
  * Is the model better than a simple rule anyone could apply to a price chart?
  * What did the app say in each past year, and what was really happening?

Every number is out-of-sample: for year Y the model had only seen data before Y, and on each
day it only used prices up to that day. "What was really happening" is judged afterwards from
actual prices (the trend from 10 trading days before to 10 days after the day).
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

from . import config

WF_DIR = config.DOCS_DIR / "walkforward"
PLAIN = {"Bullish": "Upward trend", "Sideways": "Sideways / range-bound", "Bearish": "Downward trend"}
ANSWER_KEY_IN_WORDS = ("We judge what the market was really doing on a day by looking, afterwards, at its "
                       "price over the 10 trading days before and the 10 after (about a month in total), "
                       "compared with how much that stock normally moves.")


def _pct(x, nd=1):
    return None if x is None else round(100 * float(x), nd)


@lru_cache(maxsize=2048)
def _load(path: str, mtime: float) -> Optional[dict]:   # mtime in the key -> reload after a re-run
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return None


def _read(path: Path) -> Optional[dict]:
    return _load(str(path), path.stat().st_mtime) if path.exists() else None


def _verdict(kappa: Optional[float], rule_kappa: Optional[float], n: int) -> dict:
    """Plain verdict. Kappa: 0 = no better than guessing, 1 = always right."""
    if kappa is None or n < 200:
        return {"level": "not_enough_data", "text": "There is not enough tested history yet to judge this."}
    beats_rule = rule_kappa is not None and kappa > rule_kappa
    if kappa >= 0.4:
        level, text = "good", "The trend label usually matched what the market was really doing."
    elif kappa >= 0.2:
        level, text = "fair", "The trend label matched reality more often than chance, but was often wrong."
    elif kappa >= 0.05:
        level, text = "weak", "The trend label was only slightly better than guessing."
    else:
        level, text = "none", "The trend label was no better than guessing."
    if rule_kappa is not None:
        text += (" It did better than a simple rule based on the last month's price change."
                 if beats_rule else " A simple rule based on the last month's price change did better.")
    return {"level": level, "text": text}


def build(ticker: str, d: dict) -> dict:
    """Convert one walk-forward result file into the investor-facing payload."""
    ov = d.get("overall", {})
    if not ov.get("resolved"):
        return {"ticker": ticker, "available": False, "reason": "No tested days yet."}
    acc, kap = ov["accuracy"], ov["kappa"]
    signals = {}
    for lab in ("Bullish", "Sideways", "Bearish"):
        p = ov["per_regime"].get(lab, {})
        if not p.get("said_days"):
            continue
        signals[lab] = {"name": PLAIN[lab], "days_said": p["said_days"], "share_said_pct": _pct(p["share_said"]),
                        "right_when_said_pct": _pct(p["right_when_said"]),
                        "share_actual_pct": _pct(p["share_actual"]),
                        "caught_when_true_pct": _pct(p["caught_when_true"])}
    folds = {f["test_year"]: f for f in d.get("folds", []) if f.get("status") == "ok"}
    years = []
    for y in d.get("by_year", []):
        f = folds.get(y["year"], {})
        years.append({
            "year": y["year"], "days": y.get("days"),
            "said": {k: _pct(y.get(f"pct_said_{k}")) for k in ("bullish", "sideways", "bearish")},
            "actual": {k: _pct(y.get(f"pct_actual_{k}")) for k in ("bullish", "sideways", "bearish")},
            "said_mostly": PLAIN.get(f.get("said_mostly") or y.get("said_mostly")),
            "actually_mostly": PLAIN.get(f.get("actually_mostly") or y.get("actually_mostly")),
            "right_pct": _pct(y.get("hmm_accuracy")), "simple_rule_right_pct": _pct(y.get("simple_rule_accuracy")),
            "year_return_pct": _pct(f.get("actual_year_return", y.get("actual_year_return"))),
        })
    det = ov.get("detection") or {}
    cc = ov.get("calibration_comparison") or {}
    vol = ov.get("next_20d_volatility_by_label") or {}
    return {
        "ticker": ticker, "available": True,
        "tested_from": years[0]["year"] if years else None, "tested_to": years[-1]["year"] if years else None,
        "years_tested": len(years), "days_checked": ov["resolved"],
        "right_pct": _pct(acc["hmm"]),
        "simple_rule_right_pct": _pct(acc["simple_trend_rule"]),
        "most_common": {"name": PLAIN.get(acc["most_common_regime"]), "right_pct": _pct(acc["always_most_common_regime"])},
        "kappa": kap["hmm"], "simple_rule_kappa": kap["simple_trend_rule"],
        "verdict": _verdict(kap["hmm"], kap["simple_trend_rule"], ov["resolved"]),
        "signals": signals,
        "detection": {"periods": det.get("episodes"), "caught_pct": _pct(det.get("caught_pct")),
                      "median_days": det.get("median_delay_days")},
        "consistency_pct": _pct(ov.get("hindsight_agreement")),
        "risk_next_month_pct": {PLAIN[k]: _pct(v, 0) for k, v in vol.items()},
        "confidence_check": {
            "model_felt_sure_pct": _pct(cc.get("raw_hmm", {}).get("mean_prob")),
            "actually_right_pct": _pct(acc["hmm"]),
            "adjusted_estimate_pct": _pct(cc.get("platt_with_regime", {}).get("mean_prob")),
        } if cc else None,
        "years": years,
    }


def _previous(sub: str, name: str) -> Optional[dict]:
    """The same test run on the previous model (inputs: return, 10-day volatility, 20-day momentum)."""
    d = _read(WF_DIR / "previous_model" / sub / name)
    ov = (d or {}).get("overall") or {}
    if not ov.get("resolved"):
        return None
    return {"right_pct": _pct(ov["accuracy"]["hmm"]), "kappa": ov["kappa"]["hmm"],
            "caught_pct": _pct((ov.get("detection") or {}).get("caught_pct"))}


def for_ticker(ticker: str) -> dict:
    t = ticker.upper().strip()
    for sub in ("market", "stocks"):
        d = _read(WF_DIR / sub / f"{t}.json")
        if d:
            out = build(t, d)
            out["previous_model"] = _previous(sub, f"{t}.json")
            return out
    s = _read(WF_DIR / "stocks" / "summary.json") or {}
    reason = (s.get("skipped") or {}).get(t)
    return {"ticker": t, "available": False,
            "reason": (f"Not tested: {reason}." if reason else
                       "This stock has not been tested (it may have less than 2 years of price history).")}


def overview() -> dict:
    """Market (KSE-100) track record, the all-stocks summary and the list of tested stocks."""
    market = for_ticker("KSE100")
    s = _read(WF_DIR / "stocks" / "summary.json")
    all_stocks = None
    if s:
        all_stocks = build("ALL", {"overall": s["overall"], "by_year": [], "folds": []})
        all_stocks["previous_model"] = _previous("stocks", "summary.json")
        all_stocks.update({
            "stocks_tested": len(s.get("tickers", [])), "stocks_skipped": len(s.get("skipped", {})),
            "period": s["overall"].get("period"),
            "years": [{"year": y["year"], "stocks": y["tickers"], "right_pct": _pct(y.get("hmm_accuracy")),
                       "simple_rule_right_pct": _pct(y.get("simple_rule_accuracy"))} for y in s.get("by_year", [])]})
    return {"market": market, "all_stocks": all_stocks,
            "tested_tickers": sorted(set((s or {}).get("tickers", [])) | ({"KSE100"} if market.get("available") else set())),
            "method_in_words": ("Each year, the model was trained only on the years before it, then used day by day on a "
                                "year it had never seen, using only prices up to that day. " + ANSWER_KEY_IN_WORDS)}
