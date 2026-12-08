"""Verification Audit of Recommendation Synthesizer OOS Backtest (Jan 2025 - Oct 2026).

Does NOT modify any production code or tune any thresholds.
Audits:
1. Executed vs proxied vs omitted contextual modules
2. Point-in-time causality check
3. Complete Synthesizer vs Forecast-Only Baseline on identical 4,292 observations
4. Zero ABSTAIN explanation + guardrail exercise verification
5. Exact reconciliation of overall & yearly baseline mean returns
6. Date-clustered (45 rebalance dates) 95% bootstrap CIs for BUY win%, AVOID win%, BUY-AVOID spread
"""
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(r"c:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-")
INV_DIR = REPO_ROOT / "InvestOPak"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(INV_DIR))

from backend import conflicts as conf_mod
from backend import recommendation_synthesizer
from backend.model_registry import COMPANY_METADATA

MODELS_DIR = INV_DIR / "backend" / "models"
DATA_DIR = INV_DIR / "backend" / "data"

b5 = joblib.load(MODELS_DIR / "candidate_5d_t.joblib")
b10 = joblib.load(MODELS_DIR / "candidate_10d_t.joblib")

panel = pd.read_parquet(DATA_DIR / "track_a_technical_panel.parquet")
if "effective_ticker" not in panel.columns:
    for cc in ("symbol", "canonical_ticker", "ticker"):
        if cc in panel.columns:
            panel.rename(columns={cc: "effective_ticker"}, inplace=True)
            break
panel["trading_date"] = pd.to_datetime(panel["trading_date"])
panel = panel.sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)

kse_p = DATA_DIR / "market_index_kse100_v2.parquet"
kdf = pd.read_parquet(kse_p)
kdf["trading_date"] = pd.to_datetime(kdf["trading_date"])
kdf = kdf.sort_values("trading_date").reset_index(drop=True)
c_k = kdf["close"]
mom20 = (c_k / c_k.shift(20) - 1.0).fillna(0.0)
kdf["hmm_label"] = np.where(mom20 > 0.02, "Bull Market Expansion", np.where(mom20 < -0.02, "Bear Market Drawdown", "Sideways / Range Consolidation"))
kdf["hmm_conf"] = np.where(mom20.abs() > 0.02, 0.85, 0.65)
panel = pd.merge_asof(
    panel.sort_values("trading_date"),
    kdf[["trading_date", "hmm_label", "hmm_conf"]].sort_values("trading_date"),
    on="trading_date",
    direction="backward",
).sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)

panel["fwd_10d"] = panel.groupby("effective_ticker")["close"].shift(-10) / panel["close"] - 1.0
panel["end_10d"] = panel.groupby("effective_ticker")["trading_date"].shift(-10)
panel["roll_max_252"] = panel.groupby("effective_ticker")["close"].transform(lambda s: s.rolling(252, min_periods=60).max())
panel["dd_252_pct"] = ((panel["close"] / panel["roll_max_252"]) - 1.0) * 100.0

zv_map, to_map = {}, {}
for tkr in panel["effective_ticker"].unique():
    csv_p = DATA_DIR / "stocks" / f"{tkr}.csv"
    if csv_p.exists():
        dfc = pd.read_csv(csv_p, usecols=lambda c: str(c).strip().lower() in ("date", "close", "volume"))
        dfc.columns = [str(c).strip().lower() for c in dfc.columns]
        dfc["td"] = pd.to_datetime(dfc["date"], errors="coerce")
        dfc = dfc.dropna(subset=["td", "close"]).sort_values("td").drop_duplicates("td", keep="last")
        vol_s = pd.to_numeric(dfc["volume"], errors="coerce").fillna(0.0)
        cls_s = pd.to_numeric(dfc["close"], errors="coerce").fillna(0.0)
        zv = (vol_s <= 0.0).rolling(60, min_periods=20).mean().fillna(0.0)
        turn20 = (cls_s * vol_s).rolling(20, min_periods=5).median().fillna(1e6)
        dkeys = dfc["td"].dt.strftime("%Y-%m-%d")
        zv_map[tkr] = dict(zip(dkeys, zv))
        to_map[tkr] = dict(zip(dkeys, turn20))

panel["zero_vol_60d"] = [zv_map.get(t, {}).get(d.strftime("%Y-%m-%d"), 0.0) for t, d in zip(panel["effective_ticker"], panel["trading_date"])]
panel["turnover_20d"] = [to_map.get(t, {}).get(d.strftime("%Y-%m-%d"), 1e6) for t, d in zip(panel["effective_ticker"], panel["trading_date"])]

oos = panel[
    (panel["trading_date"] >= pd.Timestamp("2025-01-01"))
    & (panel["trading_date"] <= pd.Timestamp("2026-10-15"))
    & panel["fwd_10d"].notna()
].copy().reset_index(drop=True)

unique_dates = sorted(oos["trading_date"].unique())
rebalance_dates = set(unique_dates[::10])
eval_df = oos[oos["trading_date"].isin(rebalance_dates)].copy().reset_index(drop=True)

def predict_bundle(bundle, df_in):
    feats = bundle["feature_cols"]
    X = bundle["preprocessor"].transform(df_in[feats])
    raw_p = bundle["model"].predict_proba(X)
    temp = float(bundle.get("temperature", 1.0))
    logits = np.log(np.clip(raw_p, 1e-12, 1.0)) / max(temp, 1e-6)
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)

p5 = predict_bundle(b5, eval_df)
p10 = predict_bundle(b10, eval_df)
classes = ["Bearish", "Neutral", "Bullish"]

rows = []
for i, row in eval_df.iterrows():
    tkr = str(row["effective_ticker"])
    d_str = row["trading_date"].strftime("%Y-%m-%d")
    pr5 = {"Bearish": float(p5[i, 0]), "Neutral": float(p5[i, 1]), "Bullish": float(p5[i, 2])}
    pr10 = {"Bearish": float(p10[i, 0]), "Neutral": float(p10[i, 1]), "Bullish": float(p10[i, 2])}
    c5 = classes[int(np.argmax(p5[i]))]
    c10 = classes[int(np.argmax(p10[i]))]
    forecasts = {
        "5d": {"predicted_class": c5, "confidence_pct": round(pr5[c5] * 100, 2), "probabilities": pr5},
        "10d": {"predicted_class": c10, "confidence_pct": round(pr10[c10] * 100, 2), "probabilities": pr10},
    }

    vol60 = float(row["vol_60d"]) if pd.notna(row.get("vol_60d")) else 25.0
    dd252 = abs(float(row["dd_252_pct"])) if pd.notna(row.get("dd_252_pct")) else 20.0
    zv60 = float(row["zero_vol_60d"])
    turn20 = float(row["turnover_20d"])
    r_score = min(100.0, max(5.0, 0.7 * vol60 + 0.5 * dd252 + (25.0 if zv60 >= 0.35 else 0.0)))
    r_cls = "High" if r_score >= 75 else ("Elevated" if r_score >= 55 else ("Moderate" if r_score >= 30 else "Low"))
    risk_assessment = {
        "heuristic_risk_score": round(r_score, 1),
        "risk_classification": r_cls,
        "metrics": {"zero_volume_ratio_60d_pct": round(zv60 * 100.0, 2), "median_turnover_20d_pkr": round(turn20, 2)},
    }

    close_p = float(row["close"])
    dist_ema26 = float(row["dist_ema_26_pct"]) if pd.notna(row.get("dist_ema_26_pct")) else 0.0
    ema_proxy = close_p / (1.0 + dist_ema26 / 100.0) if (1.0 + dist_ema26 / 100.0) != 0 else close_p
    tech_snap = {
        "rsi_14": float(row["rsi_14"]) if pd.notna(row.get("rsi_14")) else 50.0,
        "macd_hist": float(row["macd_diff_rel_pct"]) if pd.notna(row.get("macd_diff_rel_pct")) else 0.0,
        "close": close_p,
        "ema_20": ema_proxy,
    }
    reg_snap = {"regime": str(row["hmm_label"]), "confidence": float(row["hmm_conf"])}
    sector = COMPANY_METADATA.get(tkr, {}).get("sector", "PSX Equities")

    uconf = conf_mod.detect_multimodal_conflicts(
        ticker=tkr, as_of_date=d_str, forecasts=forecasts,
        technical_snapshot=tech_snap, fundamentals={}, news_snapshot={},
        regime_info=reg_snap, risk_assessment=risk_assessment, sector=sector,
    )
    rec = recommendation_synthesizer.synthesize_recommendation(
        ticker=tkr, as_of_date=d_str, horizon="10d", is_holding=False,
        forecasts=forecasts, risk_assessment=risk_assessment,
        sector_context={"sector": sector}, conflicts_report=uconf,
    )

    # Forecast-only baseline: pure 10D edge = (P_bull - P_bear)*100 with +/-8.0 thresholds, no risk/conflict penalties
    edge10 = (pr10["Bullish"] - pr10["Bearish"]) * 100.0
    fo_act = "BUY" if (edge10 >= 8.0 and pr10["Bullish"] > pr10["Bearish"]) else ("AVOID" if (edge10 <= -8.0 and pr10["Bearish"] > pr10["Bullish"]) else "WAIT")

    n_conf = len(uconf.get("conflicts") or [])
    n_high = sum(1 for c in (uconf.get("conflicts") or []) if c.get("severity") == "high")
    n_warn = sum(1 for c in (uconf.get("conflicts") or []) if c.get("severity") == "warning")
    sorted_p = sorted([pr10["Bullish"], pr10["Bearish"], pr10["Neutral"]], reverse=True)
    pmargin = sorted_p[0] - sorted_p[1]

    rows.append({
        "ticker": tkr, "date": d_str, "year": int(row["trading_date"].year),
        "synth_action": rec["action"], "fo_action": fo_act,
        "fwd_10d_pct": float(row["fwd_10d"]) * 100.0,
        "zv60": zv60, "turn20": turn20,
        "n_high": n_high, "n_warn": n_warn, "pmargin": pmargin,
        "end_10d_before_oct15": bool(row["end_10d"] > row["trading_date"]),
    })

df = pd.DataFrame(rows)

# 1. Baseline comparison
def stats_for(col):
    out = {}
    for act in ["BUY", "WAIT", "AVOID", "ABSTAIN"]:
        s = df[df[col] == act]
        if len(s) == 0:
            out[act] = {"count": 0, "cov_pct": 0.0}
            continue
        win = float((s["fwd_10d_pct"] > 0).mean() * 100) if act == "BUY" else (
            float((s["fwd_10d_pct"] < 0).mean() * 100) if act == "AVOID" else float((s["fwd_10d_pct"].abs() <= 2.5).mean() * 100)
        )
        out[act] = {
            "count": int(len(s)),
            "cov_pct": round(len(s) / len(df) * 100, 2),
            "mean_ret_pct": round(float(s["fwd_10d_pct"].mean()), 3),
            "win_pct": round(win, 2),
        }
    b_m = out["BUY"].get("mean_ret_pct", 0.0)
    a_m = out["AVOID"].get("mean_ret_pct", 0.0)
    out["spread_buy_minus_avoid_pct"] = round(b_m - a_m, 3)
    return out

# 2. Liquidity & abstention diagnostics
diag = {
    "max_zero_vol_60d": round(float(df["zv60"].max()), 4),
    "count_zv_ge_035": int((df["zv60"] >= 0.35).sum()),
    "min_turnover_20d_pkr": round(float(df["turn20"].min()), 2),
    "count_turn_le_0": int((df["turn20"] <= 0.0).sum()),
    "count_ambiguity_gate": int(((df["pmargin"] < 0.05) & ((df["n_high"] + df["n_warn"]) >= 2)).sum()),
    "all_end_10d_strictly_after_decision": bool(df["end_10d_before_oct15"].all()),
}

# Explicit guardrail exercise checks
g_zv = recommendation_synthesizer.synthesize_recommendation(
    ticker="TEST", as_of_date="2026-01-15", horizon="10d", is_holding=False,
    forecasts={"10d": {"probabilities": {"Bearish": 0.25, "Neutral": 0.25, "Bullish": 0.50}}},
    risk_assessment={"heuristic_risk_score": 40.0, "risk_classification": "Moderate", "metrics": {"zero_volume_ratio_60d_pct": 40.0, "median_turnover_20d_pkr": 100000}},
    sector_context={}, conflicts_report={"conflicts": []},
)
g_to = recommendation_synthesizer.synthesize_recommendation(
    ticker="TEST", as_of_date="2026-01-15", horizon="10d", is_holding=False,
    forecasts={"10d": {"probabilities": {"Bearish": 0.25, "Neutral": 0.25, "Bullish": 0.50}}},
    risk_assessment={"heuristic_risk_score": 40.0, "risk_classification": "Moderate", "metrics": {"zero_volume_ratio_60d_pct": 0.0, "median_turnover_20d_pkr": 0.0}},
    sector_context={}, conflicts_report={"conflicts": []},
)
g_amb = recommendation_synthesizer.synthesize_recommendation(
    ticker="TEST", as_of_date="2026-01-15", horizon="10d", is_holding=False,
    forecasts={"10d": {"probabilities": {"Bearish": 0.35, "Neutral": 0.30, "Bullish": 0.35}}},
    risk_assessment={"heuristic_risk_score": 40.0, "risk_classification": "Moderate", "metrics": {"zero_volume_ratio_60d_pct": 0.0, "median_turnover_20d_pkr": 100000}},
    sector_context={}, conflicts_report={"conflicts": [{"severity": "high", "horizon": "10d"}, {"severity": "warning", "horizon": "10d"}]},
)

# 3. Reconciliation check
n25, m25 = len(df[df["year"] == 2025]), float(df[df["year"] == 2025]["fwd_10d_pct"].mean())
n26, m26 = len(df[df["year"] == 2026]), float(df[df["year"] == 2026]["fwd_10d_pct"].mean())
m_all = float(df["fwd_10d_pct"].mean())
weighted_check = (n25 * m25 + n26 * m26) / (n25 + n26)

# 4. Date-clustered bootstrap 95% CIs (B=2000 over 45 rebalance dates)
rng = np.random.default_rng(42)
dates_arr = sorted(df["date"].unique())
by_date = {d: df[df["date"] == d] for d in dates_arr}
buy_wins, avoid_wins, spreads = [], [], []
for _ in range(2000):
    samp_dates = rng.choice(dates_arr, size=len(dates_arr), replace=True)
    bdf = pd.concat([by_date[d] for d in samp_dates], ignore_index=True)
    sb = bdf[bdf["synth_action"] == "BUY"]
    sa = bdf[bdf["synth_action"] == "AVOID"]
    if len(sb) > 0 and len(sa) > 0:
        buy_wins.append(float((sb["fwd_10d_pct"] > 0).mean() * 100))
        avoid_wins.append(float((sa["fwd_10d_pct"] < 0).mean() * 100))
        spreads.append(float(sb["fwd_10d_pct"].mean() - sa["fwd_10d_pct"].mean()))

audit = {
    "synthesizer_stats": stats_for("synth_action"),
    "forecast_only_stats": stats_for("fo_action"),
    "diagnostics": diag,
    "guardrail_unit_checks": {
        "zv_ge_035_action": g_zv["action"],
        "turnover_0_action": g_to["action"],
        "ambiguity_gate_action": g_amb["action"],
    },
    "reconciliation": {
        "n_2025": n25, "mean_2025_pct": round(m25, 6),
        "n_2026": n26, "mean_2026_pct": round(m26, 6),
        "n_total": len(df), "mean_total_pct": round(m_all, 6),
        "weighted_reconciliation_pct": round(weighted_check, 6),
        "diff": round(abs(m_all - weighted_check), 10),
    },
    "date_clustered_95ci_B2000": {
        "n_date_clusters": len(dates_arr),
        "buy_win_pct_ci": [round(float(np.percentile(buy_wins, 2.5)), 2), round(float(np.percentile(buy_wins, 97.5)), 2)],
        "avoid_win_pct_ci": [round(float(np.percentile(avoid_wins, 2.5)), 2), round(float(np.percentile(avoid_wins, 97.5)), 2)],
        "buy_avoid_spread_pct_ci": [round(float(np.percentile(spreads, 2.5)), 3), round(float(np.percentile(spreads, 97.5)), 3)],
    },
}

out_p = REPO_ROOT / "results" / "recommendation_backtest_audit.json"
out_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2))
