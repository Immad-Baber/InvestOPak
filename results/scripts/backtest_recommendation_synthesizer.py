"""Zero-leakage OOS backtest of Recommendation Synthesizer (Jan 2025 - Oct 2026).

Evaluates frozen candidate_5d_t.joblib and candidate_10d_t.joblib (trained <= 2023,
temperature-calibrated on 2024) combined with risk_engine, multimodal conflicts, and
recommendation_synthesizer.synthesize_recommendation() on non-overlapping 10-session
rebalance dates across all 102 eligible PSX equities.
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

# Merge KSE-100 HMM regime proxy causally
kse_p = DATA_DIR / "market_index_kse100_v2.parquet"
if kse_p.exists():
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
else:
    panel["hmm_label"] = "Sideways / Range Consolidation"
    panel["hmm_conf"] = 0.65

# Compute strictly causal forward 10D return and rolling 252D drawdown per ticker
panel["fwd_10d"] = panel.groupby("effective_ticker")["close"].shift(-10) / panel["close"] - 1.0
panel["end_10d"] = panel.groupby("effective_ticker")["trading_date"].shift(-10)
panel["roll_max_252"] = panel.groupby("effective_ticker")["close"].transform(lambda s: s.rolling(252, min_periods=60).max())
panel["dd_252_pct"] = ((panel["close"] / panel["roll_max_252"]) - 1.0) * 100.0

# Load real 60D zero-volume ratio & 20D avg turnover from per-stock CSVs (matches risk_engine.py)
zv_map = {}
to_map = {}
for tkr in panel["effective_ticker"].unique():
    csv_p = DATA_DIR / "stocks" / f"{tkr}.csv"
    if csv_p.exists():
        try:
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
        except Exception:
            pass
panel["zero_vol_60d"] = [
    zv_map.get(t, {}).get(d.strftime("%Y-%m-%d"), 0.0)
    for t, d in zip(panel["effective_ticker"], panel["trading_date"])
]
panel["turnover_20d"] = [
    to_map.get(t, {}).get(d.strftime("%Y-%m-%d"), 1e6)
    for t, d in zip(panel["effective_ticker"], panel["trading_date"])
]

# Filter to OOS period: Jan 1, 2025 to Oct 15, 2026 with valid fwd_10d
oos = panel[
    (panel["trading_date"] >= pd.Timestamp("2025-01-01"))
    & (panel["trading_date"] <= pd.Timestamp("2026-10-15"))
    & panel["fwd_10d"].notna()
].copy().reset_index(drop=True)

# Non-overlapping 10-trading-day rebalance dates
unique_dates = sorted(oos["trading_date"].unique())
rebalance_dates = set(unique_dates[::10])
eval_df = oos[oos["trading_date"].isin(rebalance_dates)].copy().reset_index(drop=True)
print(f"Evaluating {len(eval_df)} non-overlapping OOS decisions across {len(rebalance_dates)} rebalance dates and {eval_df['effective_ticker'].nunique()} stocks...")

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

records = []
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
    zv60 = float(row["zero_vol_60d"]) if pd.notna(row.get("zero_vol_60d")) else 0.0
    turn20 = float(row["turnover_20d"]) if pd.notna(row.get("turnover_20d")) else 1e6

    # Heuristic risk score matching risk_engine scale (0-100)
    r_score = min(100.0, max(5.0, 0.7 * vol60 + 0.5 * dd252 + (25.0 if zv60 >= 0.35 else 0.0)))
    r_cls = "High" if r_score >= 75 else ("Elevated" if r_score >= 55 else ("Moderate" if r_score >= 30 else "Low"))
    risk_assessment = {
        "heuristic_risk_score": round(r_score, 1),
        "risk_classification": r_cls,
        "metrics": {
            "zero_volume_ratio_60d_pct": round(zv60 * 100.0, 2),
            "median_turnover_20d_pkr": round(turn20, 2),
        },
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
    reg_snap = {"regime": str(row.get("hmm_label") or "Sideways"), "confidence": float(row.get("hmm_conf") or 0.65)}
    sector = COMPANY_METADATA.get(tkr, {}).get("sector", "PSX Equities")

    uconf = conf_mod.detect_multimodal_conflicts(
        ticker=tkr,
        as_of_date=d_str,
        forecasts=forecasts,
        technical_snapshot=tech_snap,
        fundamentals={},
        news_snapshot={},
        regime_info=reg_snap,
        risk_assessment=risk_assessment,
        sector=sector,
    )
    rec = recommendation_synthesizer.synthesize_recommendation(
        ticker=tkr,
        as_of_date=d_str,
        horizon="10d",
        is_holding=False,
        forecasts=forecasts,
        risk_assessment=risk_assessment,
        sector_context={"sector": sector},
        conflicts_report=uconf,
    )
    fwd10 = float(row["fwd_10d"])
    records.append({
        "ticker": tkr,
        "date": d_str,
        "year": int(row["trading_date"].year),
        "action": rec["action"],
        "score": float(rec.get("composite_score") or 0.0),
        "pred_10d": c10,
        "fwd_10d_pct": fwd10 * 100.0,
        "win_positive": 1 if fwd10 > 0 else 0,
        "hit_bull_band": 1 if fwd10 > 0.025 else 0,
        "hit_bear_band": 1 if fwd10 < -0.025 else 0,
    })

res_df = pd.DataFrame(records)

def summarize(df_sub):
    out = {}
    for act in ["BUY", "WAIT", "AVOID", "ABSTAIN"]:
        sub = df_sub[df_sub["action"] == act]
        n = len(sub)
        if n == 0:
            out[act] = {"count": 0}
            continue
        dir_acc = (
            float((sub["fwd_10d_pct"] > 0).mean() * 100) if act == "BUY"
            else (float((sub["fwd_10d_pct"] < 0).mean() * 100) if act == "AVOID"
                  else float((sub["fwd_10d_pct"].abs() <= 2.5).mean() * 100))
        )
        band_acc = (
            float(sub["hit_bull_band"].mean() * 100) if act == "BUY"
            else (float(sub["hit_bear_band"].mean() * 100) if act == "AVOID"
                  else float((sub["fwd_10d_pct"].abs() <= 2.5).mean() * 100))
        )
        out[act] = {
            "count": int(n),
            "share_pct": round(n / len(df_sub) * 100, 2),
            "mean_fwd_10d_pct": round(float(sub["fwd_10d_pct"].mean()), 3),
            "median_fwd_10d_pct": round(float(sub["fwd_10d_pct"].median()), 3),
            "directional_win_pct": round(dir_acc, 2),
            "strict_band_hit_pct": round(band_acc, 2),
        }
    out["ALL"] = {
        "count": int(len(df_sub)),
        "mean_fwd_10d_pct": round(float(df_sub["fwd_10d_pct"].mean()), 3),
        "positive_pct": round(float((df_sub["fwd_10d_pct"] > 0).mean() * 100), 2),
    }
    return out

summary = {
    "protocol": "Frozen candidate_5d_t + candidate_10d_t (trained <= 2023, calibrated 2024), non-overlapping 10D rebalance dates (Jan 2025 - Oct 2026)",
    "overall_2025_2026": summarize(res_df),
    "year_2025": summarize(res_df[res_df["year"] == 2025]),
    "year_2026": summarize(res_df[res_df["year"] == 2026]),
}

out_json = REPO_ROOT / "results" / "recommendation_backtest_2025_2026.json"
out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

md_lines = [
    "# Recommendation Synthesizer OOS Backtest (Jan 2025 – Oct 2026)",
    "",
    f"- **Protocol:** Frozen `candidate_5d_t.joblib` & `candidate_10d_t.joblib` (trained `<= 2023-12-31`, calibrated `2024`), non-overlapping 10-trading-day rebalance dates (`{len(rebalance_dates)}` dates, `{len(res_df)}` stock-decisions across `{res_df['ticker'].nunique()}` PSX equities).",
    "",
    "## Overall 2025–2026 Results",
    "| Action | Count | Share (%) | Mean 10D Return (%) | Median 10D Return (%) | Directional Win Rate (%) | Strict ±2.5% Band Hit (%) |",
    "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for act in ["BUY", "WAIT", "AVOID", "ABSTAIN"]:
    d = summary["overall_2025_2026"][act]
    if d["count"] == 0:
        md_lines.append(f"| {act} | 0 | 0.00% | — | — | — | — |")
    else:
        win_lbl = f"{d['directional_win_pct']}%" if act in ("BUY", "AVOID") else f"{d['directional_win_pct']}% (flat)"
        md_lines.append(f"| **{act}** | {d['count']} | {d['share_pct']}% | {d['mean_fwd_10d_pct']:+.3f}% | {d['median_fwd_10d_pct']:+.3f}% | {win_lbl} | {d['strict_band_hit_pct']}% |")
all_d = summary["overall_2025_2026"]["ALL"]
md_lines.append(f"| *All OOS (Baseline)* | {all_d['count']} | 100.00% | {all_d['mean_fwd_10d_pct']:+.3f}% | — | {all_d['positive_pct']}% (>0%) | — |")
md_lines += ["", "## Yearly Breakdown (2025 vs 2026)"]
for yr_key, yr_lbl in [("year_2025", "2025"), ("year_2026", "2026 (Jan–Oct)")]:
    md_lines += [f"### {yr_lbl}", "| Action | Count | Mean 10D Return (%) | Directional Win Rate (%) |", "| :--- | ---: | ---: | ---: |"]
    for act in ["BUY", "WAIT", "AVOID", "ABSTAIN"]:
        d = summary[yr_key][act]
        if d["count"] == 0:
            md_lines.append(f"| {act} | 0 | — | — |")
        else:
            md_lines.append(f"| {act} | {d['count']} | {d['mean_fwd_10d_pct']:+.3f}% | {d['directional_win_pct']}% |")
    md_lines.append("")

out_md = REPO_ROOT / "results" / "RECOMMENDATION_SYNTHESIZER_BACKTEST_2025_2026.md"
out_md.write_text("\n".join(md_lines), encoding="utf-8")
print(json.dumps(summary, indent=2))
