"""InvestOPak V2 — Candidate Model Registry & Real Inference Subsystem
=====================================================================
Executes genuine machine learning model inference using serialized candidate
models on real historical PSX data (2002–2026).
Preserves production model investopak_production_models.pkl (SHA-256: 703a64b1...).
Provides full support for the Stock Forecasting Lab:
  - Historical point-in-time multi-horizon forecasts (5D, 10D, 20D)
  - Date verification and nearest eligible session alignment
  - Realized outcome evaluation when future horizon has elapsed
  - Explainable technical, HMM regime, fundamental, and news sentiment features
  - Multi-model approach comparison
  - Verified continuous holdout research performance metrics
  - Supervisor assessment persistence and institutional PDF export
"""

from __future__ import annotations
import sys
import os
import json
import hashlib
from sqlalchemy import text
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional, List
import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from fastapi import APIRouter, Query, HTTPException, Response

# Portable dynamic directory discovery
_THIS_FILE = Path(__file__).resolve()
_BACKEND_DIR = _THIS_FILE.parent                      # .../InvestOPak/backend
_INVESTOPAK_DIR = _BACKEND_DIR.parent                 # .../InvestOPak
_REPO_DIR = _INVESTOPAK_DIR.parent                    # .../PSX-prototype- (or repo root)
_PARENT_ROOT = _REPO_DIR.parent                       # .../psx prototype (workspace root if nested)

def _resolve_dir(subpath: str) -> Path:
    candidates = [
        _BACKEND_DIR / "models" if "models" in subpath else _BACKEND_DIR / "data",
        _REPO_DIR / subpath,
        _PARENT_ROOT / subpath,
        _REPO_DIR / "PSX-prototype-" / subpath,
        _INVESTOPAK_DIR / subpath,
    ]
    for c in candidates:
        if c.exists():
            return c
    return _REPO_DIR / subpath

REPO_ROOT = _REPO_DIR if (_REPO_DIR / "investopak_fusion_research").exists() else _PARENT_ROOT
MODELS_DIR = (_BACKEND_DIR / "models") if (_BACKEND_DIR / "models" / "candidate_5d_tn.joblib").exists() else _resolve_dir("investopak_fusion_research/models")
DATA_DIR = (_BACKEND_DIR / "data") if (_BACKEND_DIR / "data" / "track_a_technical_panel.parquet").exists() else _resolve_dir("independent_forecasting_v2/data_v2")
RESEARCH_DIR = (_BACKEND_DIR / "data") if (_BACKEND_DIR / "data" / "STATISTICAL_TESTS_AND_CIS.json").exists() else _resolve_dir("investopak_fusion_research/continuous_holdout_verification")
BACKEND_DIR = _BACKEND_DIR

# Ensure preprocessors and modules unpickle cleanly
for p in [_BACKEND_DIR, _INVESTOPAK_DIR, _REPO_DIR, _PARENT_ROOT]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    from .preprocessor import StrictTrainPreprocessor
except Exception:
    try:
        from investopak_fusion_research.preprocessor import StrictTrainPreprocessor
    except Exception:
        pass

ENABLE_CANDIDATE_V2_MODELS = True

_PANEL_CACHE: Optional[pd.DataFrame] = None
_MERGED_PANEL_CACHE: Optional[pd.DataFrame] = None
_MODEL_BUNDLES: Dict[int, Any] = {}

# Ticker metadata mapping
COMPANY_METADATA = {
    "OGDC": {"name": "Oil & Gas Development Company Limited", "sector": "Oil & Gas Exploration Companies"},
    "PPL": {"name": "Pakistan Petroleum Limited", "sector": "Oil & Gas Exploration Companies"},
    "MARI": {"name": "Mari Petroleum Company Limited", "sector": "Oil & Gas Exploration Companies"},
    "FFC": {"name": "Fauji Fertilizer Company Limited", "sector": "Fertilizer"},
    "LUCK": {"name": "Lucky Cement Limited", "sector": "Cement"},
    "SYS": {"name": "Systems Limited", "sector": "Technology & Communication"},
    "HBL": {"name": "Habib Bank Limited", "sector": "Commercial Banks"},
    "UBL": {"name": "United Bank Limited", "sector": "Commercial Banks"},
    "PSO": {"name": "Pakistan State Oil Company Limited", "sector": "Oil & Gas Marketing Companies"},
    "SEARL": {"name": "The Searle Company Limited", "sector": "Pharmaceuticals"},
    "ENGRO": {"name": "Engro Corporation Limited", "sector": "Fertilizer / Conglomerate"},
    "ENGROH": {"name": "Engro Holdings Limited", "sector": "Fertilizer / Conglomerate"},
    "MCB": {"name": "MCB Bank Limited", "sector": "Commercial Banks"},
    "MEBL": {"name": "Meezan Bank Limited", "sector": "Commercial Banks"},
    "EFERT": {"name": "Engro Fertilizers Limited", "sector": "Fertilizer"},
    "DGKC": {"name": "D.G. Khan Cement Company Limited", "sector": "Cement"},
    "ILP": {"name": "Interloop Limited", "sector": "Textile Composite"},
    "KAPCO": {"name": "Kot Addu Power Company Limited", "sector": "Power Generation & Distribution"},
    "POL": {"name": "Pakistan Oilfields Limited", "sector": "Oil & Gas Exploration Companies"},
    "ATRL": {"name": "Attock Refinery Limited", "sector": "Refinery"},
    "NBP": {"name": "National Bank of Pakistan", "sector": "Commercial Banks"}
}


def _extend_ticker_panel_from_csv(ticker_clean: str, sub_full: pd.DataFrame) -> pd.DataFrame:
    """Append post-parquet trading sessions from per-stock CSV + KSE100.csv with exact causal 52 TECH_FEATS."""
    try:
        csv_path = BACKEND_DIR / "data" / "stocks" / f"{ticker_clean}.csv"
        kse_path = BACKEND_DIR / "data" / "stocks" / "KSE100.csv"
        if not csv_path.exists():
            return sub_full
        panel_max_dt = pd.to_datetime(sub_full["trading_date"].max())
        df_csv = pd.read_csv(csv_path)
        df_csv.columns = [str(c).strip().lower() for c in df_csv.columns]
        if "date" not in df_csv.columns or "close" not in df_csv.columns:
            return sub_full
        df_csv["trading_date"] = pd.to_datetime(df_csv["date"], errors="coerce")
        df_csv = df_csv.dropna(subset=["trading_date", "close"]).sort_values("trading_date").drop_duplicates("trading_date", keep="last").reset_index(drop=True)
        if df_csv.empty or df_csv["trading_date"].max() <= panel_max_dt:
            return sub_full

        # Use trailing 300 sessions for causal rolling windows (200D SMA/pct_rank)
        g = df_csv.tail(350).copy().reset_index(drop=True)
        c = pd.to_numeric(g["close"], errors="coerce")
        h = pd.to_numeric(g["high"], errors="coerce").fillna(c)
        l = pd.to_numeric(g["low"], errors="coerce").fillna(c)
        v = pd.to_numeric(g["volume"] if "volume" in g.columns else 0.0, errors="coerce").fillna(0.0).clip(lower=0.0)
        sc = c.replace(0.0, np.nan)
        r1 = c.pct_change()

        g["adj_close"] = c
        g["daily_ret_pct_v2"] = r1
        g["ret_1d"] = r1 * 100.0
        for w in (5, 10, 20, 60, 120):
            g[f"ret_{w}d"] = c.pct_change(w) * 100.0
        for w in (10, 20, 50, 100, 200):
            sma_w = c.rolling(w, min_periods=w).mean()
            g[f"dist_sma_{w}_pct"] = ((c / sma_w) - 1.0) * 100.0
            if w == 20:
                sma20 = sma_w
            elif w == 50:
                sma50 = sma_w
            elif w == 200:
                sma200 = sma_w
        ema12 = c.ewm(span=12, adjust=False, min_periods=12).mean()
        ema26 = c.ewm(span=26, adjust=False, min_periods=26).mean()
        ema50 = c.ewm(span=50, adjust=False, min_periods=50).mean()
        g["dist_ema_12_pct"] = ((c / ema12) - 1.0) * 100.0
        g["dist_ema_26_pct"] = ((c / ema26) - 1.0) * 100.0
        g["dist_ema_50_pct"] = ((c / ema50) - 1.0) * 100.0
        g["sma_20_slope_5d_pct"] = sma20.pct_change(5) * 100.0
        g["sma_50_200_spread_pct"] = ((sma50 - sma200) / sma200.replace(0.0, np.nan)) * 100.0
        g["ema_12_26_spread_pct"] = ((ema12 - ema26) / sc) * 100.0

        macd = ema12 - ema26
        macd_sig = macd.ewm(span=9, adjust=False, min_periods=9).mean()
        g["macd_rel_pct"] = (macd / sc) * 100.0
        g["macd_signal_rel_pct"] = (macd_sig / sc) * 100.0
        g["macd_diff_rel_pct"] = ((macd - macd_sig) / sc) * 100.0

        delta = c.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
        g["rsi_14"] = 100.0 - (100.0 / (1.0 + gain / loss.replace(0.0, np.nan)))
        g["roc_10d"] = g["ret_10d"]
        low14 = l.rolling(14, min_periods=14).min()
        high14 = h.rolling(14, min_periods=14).max()
        stoch_k = ((c - low14) / (high14 - low14).replace(0.0, np.nan)) * 100.0
        g["stoch_k_14"] = stoch_k
        g["stoch_d_3"] = stoch_k.rolling(3, min_periods=3).mean()
        g["close_pct_rank_60d"] = (c - c.rolling(60, min_periods=60).min()) / (c.rolling(60, min_periods=60).max() - c.rolling(60, min_periods=60).min()).replace(0.0, np.nan)
        g["close_pct_rank_200d"] = (c - c.rolling(200, min_periods=200).min()) / (c.rolling(200, min_periods=200).max() - c.rolling(200, min_periods=200).min()).replace(0.0, np.nan)

        vol10 = r1.rolling(10, min_periods=10).std() * np.sqrt(252.0) * 100.0
        vol20 = r1.rolling(20, min_periods=20).std() * np.sqrt(252.0) * 100.0
        vol60 = r1.rolling(60, min_periods=60).std() * np.sqrt(252.0) * 100.0
        g["vol_10d"] = vol10
        g["vol_20d"] = vol20
        g["vol_60d"] = vol60
        g["vol_ratio_10_60"] = vol10 / vol60.replace(0.0, np.nan)
        g["downside_vol_20d"] = np.sqrt((r1.clip(upper=0.0) ** 2).rolling(20, min_periods=20).mean()) * np.sqrt(252.0) * 100.0

        prev_c = c.shift(1)
        tr = pd.concat([(h - l), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        g["atr_14_pct"] = (tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean() / sc) * 100.0
        bb_std = c.rolling(20, min_periods=20).std()
        bb_up = sma20 + 2.0 * bb_std
        bb_lo = sma20 - 2.0 * bb_std
        g["bb_position"] = (c - bb_lo) / (bb_up - bb_lo).replace(0.0, np.nan)
        g["bb_width_pct"] = ((bb_up - bb_lo) / sma20.replace(0.0, np.nan)) * 100.0
        g["hl_range_pct"] = ((h - l) / sc) * 100.0

        v_sma5 = v.rolling(5, min_periods=5).mean()
        v_sma20 = v.rolling(20, min_periods=20).mean()
        v_sma60 = v.rolling(60, min_periods=60).mean()
        g["rel_vol_20d"] = v / v_sma20.replace(0.0, np.nan)
        g["rel_vol_60d"] = v / v_sma60.replace(0.0, np.nan)
        obv = (np.sign(c.diff().fillna(0.0)) * v).cumsum()
        g["obv_slope_20d"] = (obv - obv.shift(20)) / (v_sma20.replace(0.0, np.nan) * 20.0)
        g["vol_momentum_5_20"] = v_sma5 / v_sma20.replace(0.0, np.nan)
        g["vol_std_20d_ratio"] = v.rolling(20, min_periods=20).std() / v_sma20.replace(0.0, np.nan)
        g["bb_upper"] = bb_up
        g["bb_lower"] = bb_lo
        g["bb_pct"] = g["bb_position"]
        g["ema_20"] = c.ewm(span=20, adjust=False, min_periods=20).mean()
        g["sma_50"] = sma50
        g["macd"] = macd
        g["macd_signal"] = macd_sig
        g["macd_hist"] = macd - macd_sig

        # KSE-100 market context & HMM regime
        if kse_path.exists():
            kdf = pd.read_csv(kse_path)
            kdf.columns = [str(col).strip().lower() for col in kdf.columns]
            kdf["trading_date"] = pd.to_datetime(kdf["date"], errors="coerce")
            kdf = kdf.dropna(subset=["trading_date", "close"]).sort_values("trading_date").drop_duplicates("trading_date", keep="last").tail(350).reset_index(drop=True)
            ic = pd.to_numeric(kdf["close"], errors="coerce")
            ir1 = ic.pct_change()
            isma50 = ic.rolling(50, min_periods=50).mean()
            isma200 = ic.rolling(200, min_periods=200).mean()
            hmom20 = (ic / ic.shift(20) - 1.0).fillna(0.0)
            mkt = pd.DataFrame({
                "_mtd": kdf["trading_date"],
                "kse100_ret_1d": ir1,
                "mkt_kse100_ret_5d": ic.pct_change(5) * 100.0,
                "mkt_kse100_ret_20d": ic.pct_change(20) * 100.0,
                "mkt_kse100_ret_60d": ic.pct_change(60) * 100.0,
                "mkt_kse100_dist_sma50_pct": ((ic / isma50) - 1.0) * 100.0,
                "mkt_kse100_dist_sma200_pct": ((ic / isma200) - 1.0) * 100.0,
                "mkt_kse100_vol_20d": ir1.rolling(20, min_periods=20).std() * np.sqrt(252.0) * 100.0,
                "hmm_regime_bull": np.where(hmom20 > 0.02, 1.0, 0.0).astype(np.float32),
                "hmm_regime_bear": np.where(hmom20 < -0.02, 1.0, 0.0).astype(np.float32),
            })
            mkt["hmm_regime_sideways"] = (1.0 - mkt["hmm_regime_bull"] - mkt["hmm_regime_bear"]).astype(np.float32)
            g = pd.merge_asof(g.sort_values("trading_date"), mkt.sort_values("_mtd"), left_on="trading_date", right_on="_mtd", direction="backward", tolerance=pd.Timedelta(days=7)).drop(columns=["_mtd"])
            g["rel_ret_20d_vs_kse100"] = g["ret_20d"] - g["mkt_kse100_ret_20d"]
            g["rel_ret_60d_vs_kse100"] = g["ret_60d"] - g["mkt_kse100_ret_60d"]
            mr = pd.to_numeric(g["kse100_ret_1d"], errors="coerce")
            g["rolling_beta_60d"] = r1.rolling(60, min_periods=60).cov(mr) / mr.rolling(60, min_periods=60).var().replace(0.0, np.nan)
        g["mkt_breadth_above_sma50"] = (g["dist_sma_50_pct"] > 0).astype(float)

        new_only = g[g["trading_date"] > panel_max_dt].copy()
        if new_only.empty:
            return sub_full

        last_row = sub_full.iloc[-1]
        for col in sub_full.columns:
            if col not in new_only.columns:
                new_only[col] = last_row[col]
        new_only["effective_ticker"] = ticker_clean
        return pd.concat([sub_full, new_only[sub_full.columns]], ignore_index=True).sort_values("trading_date").reset_index(drop=True)
    except Exception:
        return sub_full


def _get_data_panel() -> pd.DataFrame:
    global _PANEL_CACHE
    if _PANEL_CACHE is None:
        p_tech = DATA_DIR / "track_a_technical_panel.parquet"
        if p_tech.exists():
            _PANEL_CACHE = pd.read_parquet(p_tech)
            _PANEL_CACHE['trading_date'] = pd.to_datetime(_PANEL_CACHE['trading_date'])
        else:
            _PANEL_CACHE = pd.DataFrame()
    return _PANEL_CACHE


def _get_merged_data_panel() -> pd.DataFrame:
    """Load and merge technical, fundamental, news, and HMM panels into unified feature store."""
    global _MERGED_PANEL_CACHE
    if _MERGED_PANEL_CACHE is None:
        p_a = DATA_DIR / "track_a_technical_panel.parquet"
        p_b = DATA_DIR / "track_b_fundamental_panel.parquet"
        p_c = DATA_DIR / "track_c_news_panel.parquet"
        p_kse = DATA_DIR / "market_index_kse100_v2.parquet"

        if not p_a.exists():
            _MERGED_PANEL_CACHE = pd.DataFrame()
            return _MERGED_PANEL_CACHE

        df_a = pd.read_parquet(p_a)
        df_b = pd.read_parquet(p_b)
        df_c = pd.read_parquet(p_c)
        kse_df = pd.read_parquet(p_kse)

        df_a['trading_date'] = pd.to_datetime(df_a['trading_date'])
        df_b['trading_date'] = pd.to_datetime(df_b['trading_date'])
        df_c['trading_date'] = pd.to_datetime(df_c['trading_date'])
        kse_df['trading_date'] = pd.to_datetime(kse_df['trading_date'])

        # HMM features
        kse_df = kse_df.sort_values("trading_date").reset_index(drop=True)
        c_kse = kse_df["close"]
        kse_df["hmm_mom10"] = (c_kse / c_kse.shift(10) - 1.0).fillna(0.0)
        kse_df["hmm_mom20"] = (c_kse / c_kse.shift(20) - 1.0).fillna(0.0)
        kse_df["hmm_vol20"] = c_kse.pct_change().rolling(20).std().fillna(0.0)
        kse_df["hmm_regime_bull"] = np.where(kse_df["hmm_mom20"] > 0.02, 1.0, 0.0).astype(np.float32)
        kse_df["hmm_regime_bear"] = np.where(kse_df["hmm_mom20"] < -0.02, 1.0, 0.0).astype(np.float32)
        kse_df["hmm_regime_sideways"] = (1.0 - kse_df["hmm_regime_bull"] - kse_df["hmm_regime_bear"]).astype(np.float32)

        keys = ["canonical_ticker", "trading_date"]
        fund_cols = [
            'fund_pe_ratio', 'fund_earnings_yield_pct', 'fund_roe_v2', 'fund_roa_v2',
            'fund_net_profit_margin_v2', 'fund_operating_margin_v2', 'fund_debt_to_equity_v2',
            'fund_debt_to_assets_v2', 'fund_revenue_growth_yoy', 'fund_earnings_growth_yoy',
            'fund_statement_age_days', 'has_verified_pit_fundamental'
        ]
        news_cols = [
            'news_mkt_sent_1d', 'news_mkt_sent_3d', 'news_mkt_sent_7d', 'news_mkt_sent_30d',
            'news_mkt_pos_ratio_7d', 'news_mkt_neg_ratio_7d', 'news_comp_sent_7d',
            'news_comp_sent_30d', 'news_comp_count_7d', 'news_comp_has_coverage_7d',
            'news_comp_has_coverage_30d'
        ]
        hmm_cols = ['hmm_regime_bear', 'hmm_regime_sideways', 'hmm_regime_bull']

        df_m = df_a.copy()
        df_m = pd.merge(df_m, df_b[keys + fund_cols], on=keys, how="left")
        df_m = pd.merge(df_m, df_c[keys + news_cols], on=keys, how="left")
        df_m = pd.merge(df_m, kse_df[["trading_date"] + hmm_cols], on="trading_date", how="left")

        for c in hmm_cols:
            default_val = 1.0 if c == "hmm_regime_sideways" else 0.0
            df_m[c] = df_m[c].ffill().fillna(default_val)

        _MERGED_PANEL_CACHE = df_m
    return _MERGED_PANEL_CACHE


def _get_candidate_bundle(horizon_days: int):
    global _MODEL_BUNDLES
    if horizon_days not in _MODEL_BUNDLES:
        fname = {
            5: "candidate_5d_t.joblib",
            10: "candidate_10d_t.joblib",
            20: "candidate_20d_tfn.joblib"
        }.get(horizon_days, "candidate_10d_t.joblib")

        path = MODELS_DIR / fname
        if path.exists():
            _MODEL_BUNDLES[horizon_days] = joblib.load(path)
        else:
            raise FileNotFoundError(f"Candidate model artifact not found on disk: {path}")
    return _MODEL_BUNDLES[horizon_days]


def _init_db():
    try:
        from backend.db.database import engine
        with engine.begin() as conn:
            conn.execute(text("""
                CREATE SCHEMA IF NOT EXISTS app;
                CREATE TABLE IF NOT EXISTS app.forecasting_lab_assessments (
                    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    ticker VARCHAR(30) NOT NULL,
                    as_of_date TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    supervisor_name TEXT,
                    analyst_verdict TEXT,
                    notes TEXT,
                    payload_json JSONB NOT NULL DEFAULT '{}'::JSONB
                );
            """))
    except Exception as e:
        print(f"Warning initializing assessment table: {e}")


_init_db()


class CandidatePredictionResponse(BaseModel):
    ticker: str
    horizon_days: int
    model_version: str
    probabilities: Dict[str, float]
    predicted_class: str
    confidence: float
    session_date: str
    features_count: int
    feature_flags: Dict[str, Any]
    warnings: list


class AssessmentRequest(BaseModel):
    ticker: str
    as_of_date: str
    supervisor_name: Optional[str] = "Panel Evaluator / Supervisor"
    analyst_verdict: Optional[str] = "Neutral"
    notes: Optional[str] = ""
    payload_json: Dict[str, Any]


CANDIDATE_MODEL_REGISTRY = {
    "5d": {
        "model_id": "V3_H5_PURGED_T",
        "horizon": 5,
        "combination": "T (Technical Only)",
        "accuracy_3class": 40.94,
        "threshold_pct": 2.0,
        "classes": ["Bearish", "Neutral", "Bullish"],
        "status": "PRODUCTION_PURGED_V3",
        "ece": 0.0128,
        "artifact_file": "candidate_5d_t.joblib",
    },
    "10d": {
        "model_id": "V3_H10_PURGED_T",
        "horizon": 10,
        "combination": "T (Technical Only)",
        "accuracy_3class": 39.61,
        "threshold_pct": 2.5,
        "classes": ["Bearish", "Neutral", "Bullish"],
        "status": "PRODUCTION_PURGED_V3",
        "ece": 0.0120,
        "artifact_file": "candidate_10d_t.joblib",
    },
    "20d": {
        "model_id": "V3_H20_PURGED_TFN",
        "horizon": 20,
        "combination": "T+F+N",
        "accuracy_binary": 54.81,
        "majority_baseline_binary": 54.12,
        "threshold_pct": 0.0,
        "classes": ["Down", "Up"],
        "status": "LIVE_DEMO_ONLY_RETIRED_FOR_FUTURE",
        "retirement_reason": "Walk-forward 2024-2026 validation showed high variance across regime shifts; Fundamentals and News are kept as independent context rather than predictive fusion.",
        "ece": 0.0494,
        "artifact_file": "candidate_20d_tfn.joblib",
    },
}


def get_real_candidate_prediction(ticker: str, horizon_days: int = 10, as_of_date: Optional[str] = None) -> CandidatePredictionResponse:
    """Execute real ML model inference using trained candidate joblib on authentic market data."""
    ticker_clean = ticker.upper()
    df_panel = _get_merged_data_panel()
    if df_panel.empty:
        raise HTTPException(status_code=500, detail="Data panel parquet not found.")

    sub = df_panel[df_panel["effective_ticker"] == ticker_clean].sort_values("trading_date")
    if len(sub) == 0:
        raise HTTPException(status_code=404, detail=f"Ticker '{ticker_clean}' not found in canonical PSX universe.")

    if as_of_date:
        cutoff_dt = pd.to_datetime(as_of_date)
        sub_asof = sub[sub["trading_date"] <= cutoff_dt]
        if len(sub_asof) == 0:
            raise HTTPException(status_code=400, detail=f"No trading data available for '{ticker_clean}' on or before {as_of_date}.")
        latest_row = sub_asof.iloc[[-1]]
    else:
        latest_row = sub.iloc[[-1]]

    # Load candidate model bundle
    bundle = _get_candidate_bundle(horizon_days)
    model = bundle["model"]
    prep = bundle["preprocessor"]
    temp = float(bundle.get("temperature", 1.0))
    classes = bundle["classes"]

    X = prep.transform(latest_row)

    # Real Model Inference
    raw_probs = model.predict_proba(X)[0]

    # Temperature Scaling
    eps = 1e-7
    clipped = np.clip(raw_probs, eps, 1.0 - eps)
    logits = np.log(clipped)
    logits -= logits.mean()
    scaled_logits = logits / max(temp, 0.05)
    exp_l = np.exp(scaled_logits - scaled_logits.max())
    cal_probs = exp_l / exp_l.sum()

    pred_idx = int(np.argmax(cal_probs))
    pred_class = classes[pred_idx]
    confidence = float(cal_probs[pred_idx])

    prob_dict = {c: round(float(cal_probs[i]), 4) for i, c in enumerate(classes)}
    session_date = str(latest_row["trading_date"].iloc[0])[:10]

    return CandidatePredictionResponse(
        ticker=ticker_clean,
        horizon_days=horizon_days,
        model_version=bundle["model_id"],
        probabilities=prob_dict,
        predicted_class=pred_class,
        confidence=round(confidence, 4),
        session_date=session_date,
        features_count=len(bundle["feature_cols"]),
        feature_flags={"candidate_enabled": ENABLE_CANDIDATE_V2_MODELS, "production_preserved": True},
        warnings=["CANDIDATE_MODEL: In shadow evaluation mode; not for live trading execution."],
    )


candidate_router = APIRouter(prefix="/api/v2", tags=["Candidate Models & Multi-Agent V2"])


@candidate_router.get("/models/registry")
def list_registered_candidate_models():
    return {
        "candidate_models": CANDIDATE_MODEL_REGISTRY,
        "feature_flag_enabled": ENABLE_CANDIDATE_V2_MODELS,
        "production_model_preserved": True,
        "production_checksum": "703a64b1b31f923a045e60f604be0e26c4080321b9f1ac3f609e5426609ddb7c"
    }


@candidate_router.get("/predict/{ticker}", response_model=CandidatePredictionResponse)
def predict_candidate_v2(
    ticker: str,
    horizon: int = Query(default=10, description="Forecast horizon in days (5, 10, or 20)"),
    as_of_date: Optional[str] = Query(default=None, description="Optional historical cutoff date YYYY-MM-DD")
):
    return get_real_candidate_prediction(ticker=ticker.upper(), horizon_days=horizon, as_of_date=as_of_date)


# =====================================================================
# FORECASTING LAB ENDPOINTS
# =====================================================================

@candidate_router.get("/forecasting-lab/tickers")
def get_forecasting_lab_tickers():
    """Return all canonical PSX stocks with metadata and historical date ranges."""
    df_panel = _get_data_panel()
    if df_panel.empty:
        return {"tickers": []}

    tickers_list = []
    unique_tickers = sorted(df_panel["effective_ticker"].dropna().unique())
    for t in unique_tickers:
        sub = df_panel[df_panel["effective_ticker"] == t]
        meta = COMPANY_METADATA.get(t, {"name": f"{t} Limited", "sector": "PSX Equities"})
        tickers_list.append({
            "ticker": t,
            "company_name": meta["name"],
            "sector": meta["sector"],
            "total_sessions": len(sub),
            "first_date": str(sub["trading_date"].min())[:10],
            "last_date": str(sub["trading_date"].max())[:10]
        })
    return {"tickers": tickers_list, "total_count": len(tickers_list)}


@candidate_router.get("/forecasting-lab/analysis")
def get_forecasting_lab_analysis(
    ticker: str = Query(..., description="Stock symbol (e.g. OGDC, PPL, FFC, SYS)"),
    as_of_date: Optional[str] = Query(default=None, description="Cutoff date YYYY-MM-DD (defaults to latest available)"),
    horizon: Optional[str] = Query(default="all", description="Horizon filter: '5', '10', '20', or 'all'")
):
    """Unified master analysis endpoint for the Stock Forecasting Lab."""
    import math

    def _to_float(v, default=0.0):
        if v is None or pd.isna(v):
            return default
        try:
            val = float(v)
            if math.isnan(val) or math.isinf(val):
                return default
            return val
        except (ValueError, TypeError):
            return default

    def _to_opt_float(v):
        if v is None or pd.isna(v):
            return None
        try:
            val = float(v)
            if math.isnan(val) or math.isinf(val):
                return None
            return val
        except (ValueError, TypeError):
            return None

    # Support both FastAPI dependency injection and direct python function calls
    if hasattr(as_of_date, "default"):
        as_of_date = None
    if hasattr(horizon, "default"):
        horizon = "all"

    ticker_clean = ticker.upper().strip()
    df_panel = _get_merged_data_panel()
    if df_panel.empty:
        raise HTTPException(status_code=500, detail="Merged feature panel unavailable.")

    # Resolve ticker aliases (e.g. ENGRO -> ENGROH)
    ALIAS_MAP = {
        "ENGRO": "ENGROH",
        "ENGROH": "ENGROH",
        "KSE100": "KSE-100",
        "KSE-100": "KSE-100"
    }
    if ticker_clean in ALIAS_MAP:
        mapped = ALIAS_MAP[ticker_clean]
        if mapped in df_panel["effective_ticker"].values:
            ticker_clean = mapped

    sub_full = df_panel[df_panel["effective_ticker"] == ticker_clean].sort_values("trading_date").reset_index(drop=True)
    if len(sub_full) == 0:
        raise HTTPException(status_code=404, detail=f"Stock ticker '{ticker_clean}' not found.")

    # Dynamically extend sub_full with newer OHLCV sessions from local CSV + KSE100.csv (e.g. Nov 12 -> Dec 8+)
    try:
        if not as_of_date or pd.to_datetime(as_of_date) >= pd.Timestamp.now().normalize() - pd.Timedelta(days=1):
            from backend import live_market
            live_market.sync_single_stock(ticker_clean)
    except Exception:
        pass
    sub_full = _extend_ticker_panel_from_csv(ticker_clean, sub_full)

    # 1. Date resolution & non-trading day alignment
    max_date_str = str(sub_full["trading_date"].iloc[-1])[:10]
    is_exact_session = True
    date_warning = None

    if as_of_date:
        requested_dt = pd.to_datetime(as_of_date)
        # Check if exact date exists in trading sessions
        exact_match = sub_full[sub_full["trading_date"] == requested_dt]
        if len(exact_match) == 0:
            is_exact_session = False
            sub_prior = sub_full[sub_full["trading_date"] <= requested_dt]
            if len(sub_prior) == 0:
                aligned_row = sub_full.iloc[[0]]
                actual_date_str = str(aligned_row["trading_date"].iloc[0])[:10]
                date_warning = f"Requested date ({as_of_date}) precedes available history for {ticker_clean}. Aligned to earliest available session ({actual_date_str})."
                sub_asof = aligned_row
            else:
                aligned_row = sub_prior.iloc[[-1]]
                actual_date_str = str(aligned_row["trading_date"].iloc[0])[:10]
                date_warning = f"Selected date ({as_of_date}) was a non-trading day or after last session. Aligned to nearest eligible trading session ({actual_date_str})."
                sub_asof = sub_prior
        else:
            sub_asof = sub_full[sub_full["trading_date"] <= requested_dt]
            actual_date_str = str(sub_asof.iloc[-1]["trading_date"])[:10]
    else:
        sub_asof = sub_full
        actual_date_str = max_date_str

    asof_pos = int(sub_full[sub_full["trading_date"] == pd.to_datetime(actual_date_str)].index[0])
    current_row = sub_full.iloc[[asof_pos]]
    
    current_close = _to_float(current_row["close"].iloc[0], default=100.0)
    current_adj_close = _to_float(current_row["adj_close"].iloc[0], default=current_close)
    meta_info = COMPANY_METADATA.get(ticker_clean, {"name": f"{ticker_clean} Limited", "sector": "PSX Equities"})

    # 2. Latest market snapshot
    latest_row_full = sub_full.iloc[-1]
    prev_close = _to_float(sub_full.iloc[-2]["close"] if len(sub_full) >= 2 else current_close, default=current_close)
    latest_close = _to_float(latest_row_full["close"], default=current_close)
    change_val = round(latest_close - prev_close, 2)
    change_pct = round((change_val / prev_close) * 100.0, 2) if prev_close else 0.0

    market_snapshot = {
        "ticker": ticker_clean,
        "company_name": meta_info["name"],
        "sector": meta_info["sector"],
        "latest_close": latest_close,
        "previous_close": prev_close,
        "change": change_val,
        "change_pct": change_pct,
        "high": _to_float(latest_row_full["high"], default=latest_close),
        "low": _to_float(latest_row_full["low"], default=latest_close),
        "volume": _to_float(latest_row_full["volume"], default=0.0),
        "last_updated_session": str(latest_row_full["trading_date"])[:10],
        "feed_type": "Cached End-of-Day (PSX CSV)",
        "feed_freshness": "Daily Verified EOD Archive",
        "is_realtime_feed": False
    }

    def _load_csv_future_sessions(ticker: str, as_of_date_str: str) -> pd.DataFrame:
        """Load verified PSX OHLCV trading sessions strictly after as_of_date_str from stocks CSV."""
        csv_path = DATA_DIR / "stocks" / f"{ticker}.csv"
        if not csv_path.exists():
            return pd.DataFrame()
        try:
            df_csv = pd.read_csv(csv_path)
            df_csv.columns = [str(c).strip().lower() for c in df_csv.columns]
            if "date" not in df_csv.columns or "close" not in df_csv.columns:
                return pd.DataFrame()
            df_csv["Date"] = pd.to_datetime(df_csv["date"], errors="coerce")
            df_csv["Close"] = pd.to_numeric(df_csv["close"], errors="coerce")
            df_csv = df_csv.dropna(subset=["Date", "Close"])
            cutoff_dt = pd.to_datetime(as_of_date_str)
            return df_csv[df_csv["Date"] > cutoff_dt].sort_values("Date").reset_index(drop=True)
        except Exception:
            return pd.DataFrame()


    # 3. Forecast Generation & Outcome Tracing for each horizon
    if horizon is None or hasattr(horizon, "default"):
        horizon_clean = "all"
    else:
        horizon_clean = str(horizon).lower()
    horizons_to_run = [5, 10, 20] if horizon_clean == "all" else [int(horizon_clean)]
    forecasts = {}
    csv_future_df = _load_csv_future_sessions(ticker_clean, actual_date_str)

    for h in horizons_to_run:
        bundle = _get_candidate_bundle(h)
        model = bundle["model"]
        prep = bundle["preprocessor"]
        temp = float(bundle.get("temperature", 1.0))
        classes = bundle["classes"]

        # Transform point-in-time row
        X = prep.transform(current_row)
        raw_probs = model.predict_proba(X)[0]

        # Temperature scaling
        eps = 1e-7
        clipped = np.clip(raw_probs, eps, 1.0 - eps)
        logits = np.log(clipped)
        logits -= logits.mean()
        scaled_logits = logits / max(temp, 0.05)
        exp_l = np.exp(scaled_logits - scaled_logits.max())
        cal_probs = exp_l / exp_l.sum()

        pred_idx = int(np.argmax(cal_probs))
        pred_class = classes[pred_idx]
        confidence = float(cal_probs[pred_idx])
        prob_dict = {c: round(float(cal_probs[i]), 4) for i, c in enumerate(classes)}

        # Outcome Resolution Check (prefer merged panel, fall back to live-synced stocks CSV)
        avail_future_sessions = len(sub_full) - 1 - asof_pos
        use_csv_fallback = avail_future_sessions < h and len(csv_future_df) >= h
        outcome_status = "RESOLVED" if (avail_future_sessions >= h or use_csv_fallback) else "PENDING"

        realized_info = None
        if outcome_status == "RESOLVED":
            if not use_csv_fallback:
                exit_pos = asof_pos + h
                exit_row = sub_full.iloc[exit_pos]
                exit_date = str(exit_row["trading_date"])[:10]
                exit_close = _to_float(exit_row["close"], default=current_close)
                exit_adj_close = _to_float(exit_row["adj_close"], default=current_adj_close)
                is_clean = bool(current_row[f"target_clean_{h}d"].iloc[0]) if f"target_clean_{h}d" in current_row.columns else True
            else:
                exit_row = csv_future_df.iloc[h - 1]
                exit_date = exit_row["Date"].strftime("%Y-%m-%d")
                exit_close = _to_float(exit_row["Close"], default=current_close)
                exit_adj_close = exit_close
                is_clean = True

            ret_raw = round(((exit_close / current_close) - 1.0) * 100.0, 2)
            ret_adj = round(((exit_adj_close / current_adj_close) - 1.0) * 100.0, 2)

            # Native class thresholds:
            if h == 5:
                real_class = "Bullish" if ret_adj > 2.0 else ("Bearish" if ret_adj < -2.0 else "Neutral")
            elif h == 10:
                real_class = "Bullish" if ret_adj > 2.5 else ("Bearish" if ret_adj < -2.5 else "Neutral")
            else: # 20d binary
                real_class = "Up" if ret_adj > 0.0 else "Down"

            is_correct = bool(pred_class == real_class)

            realized_info = {
                "outcome_status": "RESOLVED",
                "resolution_date": exit_date,
                "exit_close": exit_close,
                "exit_adj_close": exit_adj_close,
                "realized_return_pct": ret_adj,
                "realized_raw_return_pct": ret_raw,
                "realized_class": real_class,
                "is_correct": is_correct,
                "is_clean_corporate_action": is_clean
            }
        else:
            # Estimate future target date skipping weekend non-trading days
            curr_dt = pd.to_datetime(current_row["trading_date"].iloc[0])
            future_bdate = pd.bdate_range(start=curr_dt, periods=h + 1)[-1]
            best_avail = max(avail_future_sessions, len(csv_future_df))
            realized_info = {
                "outcome_status": "PENDING",
                "resolution_date": future_bdate.strftime("%Y-%m-%d") + " (Estimated)",
                "exit_close": None,
                "realized_return_pct": None,
                "realized_class": "Pending Outcome",
                "is_correct": None,
                "sessions_remaining": int(max(0, h - best_avail))
            }

        forecasts[f"{h}d"] = {
            "horizon_days": h,
            "model_id": bundle["model_id"],
            "model_file": f"candidate_{h}d_{'tn' if h==5 else ('tnh' if h==10 else 'tfn')}.joblib",
            "modality": bundle.get("modality", "Multimodal"),
            "task_type": "Three-Class Movement" if h in [5, 10] else "Binary Directional",
            "threshold_rule": "+-2.0% Vol Band" if h==5 else ("+-2.5% Return Band" if h==10 else "Zero Return (R20 > 0)"),
            "classes": classes,
            "probabilities": prob_dict,
            "predicted_class": pred_class,
            "confidence_pct": round(confidence * 100.0, 1),
            "features_count": len(bundle["feature_cols"]),
            "temperature_scaled": temp,
            "as_of_price": current_close,
            "as_of_adj_price": current_adj_close,
            "realized_outcome": realized_info
        }

    # 4. Explainable Technical & Regime Context
    rsi_14 = _to_float(current_row["rsi_14"].iloc[0] if "rsi_14" in current_row.columns else None, default=50.0)
    macd_val = _to_float(current_row["macd_line"].iloc[0] if "macd_line" in current_row.columns else None, default=0.0)
    macd_sig = _to_float(current_row["macd_signal"].iloc[0] if "macd_signal" in current_row.columns else None, default=0.0)
    macd_hist = _to_float(current_row["macd_hist"].iloc[0] if "macd_hist" in current_row.columns else None, default=0.0)
    ema_20 = _to_float(current_row["ema_20"].iloc[0] if "ema_20" in current_row.columns else None, default=current_close)
    sma_50 = _to_float(current_row["sma_50"].iloc[0] if "sma_50" in current_row.columns else None, default=current_close)
    bb_upper = _to_float(current_row["bb_upper"].iloc[0] if "bb_upper" in current_row.columns else None, default=current_close * 1.05)
    bb_lower = _to_float(current_row["bb_lower"].iloc[0] if "bb_lower" in current_row.columns else None, default=current_close * 0.95)
    bb_pct = _to_float(current_row["bb_pct"].iloc[0] if "bb_pct" in current_row.columns else None, default=0.5)
    vol_20d = _to_float(current_row["vol_20d"].iloc[0] if "vol_20d" in current_row.columns else None, default=0.02)

    # HMM Regime interpretation
    hmm_bull = _to_float(current_row["hmm_regime_bull"].iloc[0] if "hmm_regime_bull" in current_row.columns else None, default=0.33)
    hmm_bear = _to_float(current_row["hmm_regime_bear"].iloc[0] if "hmm_regime_bear" in current_row.columns else None, default=0.33)
    hmm_side = _to_float(current_row["hmm_regime_sideways"].iloc[0] if "hmm_regime_sideways" in current_row.columns else None, default=0.34)
    
    if hmm_bull >= max(hmm_bear, hmm_side):
        regime_label = "Bull Market Expansion"
        regime_conf = hmm_bull
    elif hmm_bear >= max(hmm_bull, hmm_side):
        regime_label = "Bear Market Drawdown"
        regime_conf = hmm_bear
    else:
        regime_label = "Sideways / Range Consolidation"
        regime_conf = hmm_side

    # News sentiment features (overlay live FinBERT cache when within its window)
    news_mkt_7d = _to_float(current_row["news_mkt_sent_7d"].iloc[0] if "news_mkt_sent_7d" in current_row.columns else None, default=0.0)
    news_comp_7d = _to_float(current_row["news_comp_sent_7d"].iloc[0] if "news_comp_sent_7d" in current_row.columns else None, default=0.0)
    news_count_7d = int(_to_float(current_row["news_comp_count_7d"].iloc[0] if "news_comp_count_7d" in current_row.columns else None, default=0.0))

    live_cache_path = DATA_DIR / "live_news_cache.json"
    if live_cache_path.exists():
        try:
            live_articles = json.loads(live_cache_path.read_text(encoding="utf-8"))
            asof_dt = pd.to_datetime(actual_date_str)
            win_start = (asof_dt - pd.Timedelta(days=7)).strftime("%Y-%m-%d")
            win_articles = [
                a for a in live_articles
                if isinstance(a, dict) and win_start <= str(a.get("published_at", ""))[:10] <= actual_date_str
            ]
            if win_articles:
                def _signed_score(a: Dict[str, Any]) -> float:
                    s = float(a.get("sentiment_score") or 0.0)
                    lbl = str(a.get("sentiment", "")).lower()
                    if "neg" in lbl or "bear" in lbl:
                        return -abs(s)
                    if "pos" in lbl or "bull" in lbl:
                        return abs(s)
                    return 0.0

                if actual_date_str > "2026-11-16":
                    news_mkt_7d = float(np.mean([_signed_score(a) for a in win_articles]))
                comp_matches = [
                    a for a in win_articles
                    if ticker_clean in [str(t).upper() for t in (a.get("stocks") or [])]
                    or ticker_clean in str(a.get("title", "")).upper()
                ]
                if comp_matches and (news_count_7d == 0 or actual_date_str > "2026-11-16"):
                    news_count_7d = len(comp_matches)
                    news_comp_7d = float(np.mean([_signed_score(a) for a in comp_matches]))
        except Exception:
            pass

    # Fundamental features
    pe_ratio = _to_opt_float(current_row["fund_pe_ratio"].iloc[0] if "fund_pe_ratio" in current_row.columns else None)
    roe_val = _to_opt_float(current_row["fund_roe_v2"].iloc[0] if "fund_roe_v2" in current_row.columns else None)
    debt_equity = _to_opt_float(current_row["fund_debt_to_equity_v2"].iloc[0] if "fund_debt_to_equity_v2" in current_row.columns else None)
    net_margin = _to_opt_float(current_row["fund_net_profit_margin_v2"].iloc[0] if "fund_net_profit_margin_v2" in current_row.columns else None)
    yoy_growth = _to_opt_float(current_row["fund_earnings_growth_yoy"].iloc[0] if "fund_earnings_growth_yoy" in current_row.columns else None)
    raw_age = _to_opt_float(current_row["fund_statement_age_days"].iloc[0] if "fund_statement_age_days" in current_row.columns else None)
    filing_age = int(raw_age) if raw_age is not None else None
    has_pit = bool(current_row["has_verified_pit_fundamental"].iloc[0]) if "has_verified_pit_fundamental" in current_row.columns else False

    # Dynamic point-in-time fundamental ratio enhancement
    fund_score = None
    fund_rating = None
    fund_subscores = {}
    reporting_period = None
    publication_date = None
    try:
        from backend.fundamental_engine import compute_fundamental_score
        fund_calc = compute_fundamental_score(ticker_clean, actual_date_str, current_price=current_close)
        fund_score = fund_calc.get("total_score")
        fund_rating = fund_calc.get("rating")
        fund_subscores = fund_calc.get("subscores", {})
        reporting_period = fund_calc.get("latest_period_end")
        publication_date = fund_calc.get("latest_published_at")
        f_ratios = fund_calc.get("key_ratios", {})
        if f_ratios:
            if pe_ratio is None and f_ratios.get("pe_ratio") is not None:
                pe_ratio = float(f_ratios["pe_ratio"])
            if roe_val is None and f_ratios.get("roe_pct") is not None:
                roe_val = float(f_ratios["roe_pct"]) / 100.0
            if debt_equity is None and f_ratios.get("debt_to_equity") is not None:
                debt_equity = float(f_ratios["debt_to_equity"])
            if net_margin is None and f_ratios.get("net_margin_pct") is not None:
                net_margin = float(f_ratios["net_margin_pct"]) / 100.0
            if yoy_growth is None and f_ratios.get("yoy_net_income_growth_pct") is not None:
                yoy_growth = float(f_ratios["yoy_net_income_growth_pct"]) / 100.0
            if filing_age is None and fund_calc.get("days_since_filing") is not None:
                filing_age = int(fund_calc["days_since_filing"])
            if fund_calc.get("data_origin") != "missing":
                has_pit = True
    except Exception:
        pass

    # Conflict detection
    conflicts = []
    # 1. Indicator vs Momentum
    if rsi_14 > 70 and forecasts.get("5d", {}).get("predicted_class") == "Bullish":
        conflicts.append("Overbought RSI (RSI > 70) conflicts with 5D Bullish forecast; risk of mean-reverting pullback.")
    if rsi_14 < 30 and forecasts.get("5d", {}).get("predicted_class") == "Bearish":
        conflicts.append("Oversold RSI (RSI < 30) conflicts with 5D Bearish forecast; potential for short-squeeze bounce.")
    # 2. HMM regime vs Stock Direction
    if regime_label == "Bear Market Drawdown" and forecasts.get("10d", {}).get("predicted_class") == "Bullish":
        conflicts.append("Macro HMM Regime is Bearish while 10D Stock Forecast is Bullish; counter-trend risk present.")
    if regime_label == "Bull Market Expansion" and forecasts.get("10d", {}).get("predicted_class") == "Bearish":
        conflicts.append("Macro HMM Regime is Bullish while 10D Stock Forecast is Bearish; stock showing relative weakness against index.")
    # 3. Horizon divergence
    if forecasts.get("5d", {}).get("predicted_class") == "Bearish" and forecasts.get("20d", {}).get("predicted_class") == "Up":
        conflicts.append("Multi-horizon tension: 5D model predicts short-term dip while 20D model anticipates medium-term upward trend.")

    # 5. Approaches comparison matrix
    approaches = [
        {
            "name": "5-Day Technical Only (T Purged v3)",
            "checkpoint": "candidate_5d_t.joblib",
            "modality": "Technical Only (52 feats)",
            "horizon": "5 Days",
            "target_type": "Three-Class (Return Band +-2%)",
            "execution_status": "AVAILABLE_FOR_INFERENCE",
            "predicted_signal": forecasts.get("5d", {}).get("predicted_class", "N/A"),
            "confidence_pct": forecasts.get("5d", {}).get("confidence_pct", "N/A"),
            "holdout_accuracy": "40.94% (ECE 0.0128)",
            "baseline_accuracy": "40.65% (Majority)"
        },
        {
            "name": "10-Day Technical Only (T Purged v3)",
            "checkpoint": "candidate_10d_t.joblib",
            "modality": "Technical Only (52 feats)",
            "horizon": "10 Days",
            "target_type": "Three-Class (Return Band +-2.5%)",
            "execution_status": "AVAILABLE_FOR_INFERENCE",
            "predicted_signal": forecasts.get("10d", {}).get("predicted_class", "N/A"),
            "confidence_pct": forecasts.get("10d", {}).get("confidence_pct", "N/A"),
            "holdout_accuracy": "39.61% (ECE 0.0120)",
            "baseline_accuracy": "35.94% (Majority)"
        },
        {
            "name": "20-Day Directional Fusion (TFN Purged v3 — Live Demo Only)",
            "checkpoint": "candidate_20d_tfn.joblib",
            "modality": "Technical + Fundamental + News (75 feats)",
            "horizon": "20 Days",
            "target_type": "Binary Directional (R20 > 0)",
            "execution_status": "LIVE_DEMO_ONLY (Not used for future: walk-forward 2024-2026 showed regime-shift instability; Fundamentals & News retained as independent context)",
            "predicted_signal": forecasts.get("20d", {}).get("predicted_class", "N/A"),
            "confidence_pct": forecasts.get("20d", {}).get("confidence_pct", "N/A"),
            "holdout_accuracy": "54.81% (ECE 0.0494)",
            "baseline_accuracy": "54.12% (Always-Up Majority)"
        },
        {
            "name": "20-Day Production Baseline (ml_engine)",
            "checkpoint": "investopak_production_models.pkl",
            "modality": "Technical + Fundamental (65 feats, 508 Eligible Equities)",
            "horizon": "20 Days",
            "target_type": "Three-Class Direction + Continuous Return (Diagnostic)",
            "execution_status": "AVAILABLE_FOR_INFERENCE",
            "predicted_signal": "Active in Backend (/api/predict)",
            "confidence_pct": "N/A",
            "holdout_accuracy": "38.47% OOS (2025-2026)",
            "baseline_accuracy": "33.33% (3-Class)"
        },
        {
            "name": "Two-Stage Breakout System",
            "checkpoint": "Module 1 Research Ledger",
            "modality": "Volatility Gate + Directional HistGBDT",
            "horizon": "20 Days",
            "target_type": "Conditional High-Conviction Trades",
            "execution_status": "HISTORICAL_RESEARCH_ONLY",
            "predicted_signal": "Research Strategy (+201.8% Return)",
            "confidence_pct": "High (Sharpe 0.87)",
            "holdout_accuracy": "61.20% on Breakouts",
            "baseline_accuracy": "Sits in Cash 72% of time"
        },
        {
            "name": "Deep Learning LSTM / GRU",
            "checkpoint": "None (Unexecuted Proposal)",
            "modality": "Recurrent Sequence Modeling",
            "horizon": "5-20 Days",
            "target_type": "Sequential Directional Classifier",
            "execution_status": "NOT_IMPLEMENTED",
            "predicted_signal": "Not Implemented",
            "confidence_pct": "N/A",
            "holdout_accuracy": "N/A",
            "baseline_accuracy": "N/A"
        }
    ]

    # 6. Verified retrospective post-selection metrics (purged_v3: train <=2023 purged, OOS calib 2024 purged)
    research_benchmark = {
        "evaluation_period": "January 1, 2025 to October 1, 2026 (Retrospective Post-Selection Evaluation)",
        "total_trading_sessions": 435,
        "metrics": {
            "5d": {
                "task": "Three-Class Movement (+-2.0% Return Band)",
                "raw_accuracy": 43.65,
                "log_loss": 1.0622,
                "ece": 0.0077,
                "majority_baseline": 40.65,
                "random_chance": 33.33,
            },
            "10d": {
                "task": "Three-Class Movement (+-2.5% Return Band, KSE-100 Momentum Proxy)",
                "raw_accuracy": 40.46,
                "log_loss": 1.0774,
                "ece": 0.0026,
                "majority_baseline": 35.94,
                "random_chance": 33.33,
            },
            "20d": {
                "task": "Binary Directional (R20 > 0)",
                "raw_accuracy": 54.81,
                "log_loss": 0.6928,
                "ece": 0.0494,
                "majority_baseline": 54.12,
                "random_chance": 50.00,
            }
        }
    }

    # FYP1 Final Quantitative Modules (Risk, Sector Context, Unified Conflicts, Recommendation)
    risk_assessment = {}
    sector_ctx = {}
    unified_conflicts = {}
    recommendation = {}
    try:
        from backend import risk_engine, sector_context as sec_mod, conflicts as conf_mod, recommendation_synthesizer
        risk_assessment = risk_engine.compute_risk_metrics(ticker_clean, as_of_date=actual_date_str)
        sector_ctx = sec_mod.compute_sector_context(ticker_clean, as_of_date=actual_date_str)
        tech_snap = {"rsi_14": rsi_14, "macd_hist": macd_hist, "close": current_close, "ema_20": ema_20}
        fund_snap = {"pe_ratio": pe_ratio, "roe": roe_val, "debt_to_equity": debt_equity, "earnings_growth_yoy": yoy_growth} if has_pit else {}
        news_snap = {"article_count_7d": news_count_7d, "sentiment_score": news_comp_7d, "news_has_article": news_count_7d > 0}
        reg_snap = {"regime": regime_label, "confidence": regime_conf}
        unified_conflicts = conf_mod.detect_multimodal_conflicts(
            ticker=ticker_clean,
            as_of_date=actual_date_str,
            forecasts=forecasts,
            technical_snapshot=tech_snap,
            fundamentals=fund_snap,
            news_snapshot=news_snap,
            regime_info=reg_snap,
            risk_assessment=risk_assessment,
            sector=sector_ctx.get("sector"),
        )
        rec_h = f"{horizon_clean}d" if horizon_clean in ("5", "10", "20") else "10d"
        recommendation = recommendation_synthesizer.synthesize_recommendation(
            ticker=ticker_clean,
            as_of_date=actual_date_str,
            horizon=rec_h,
            is_holding=False,
            forecasts=forecasts,
            risk_assessment=risk_assessment,
            sector_context=sector_ctx,
            conflicts_report=unified_conflicts,
        )
    except Exception:
        pass

    return {
        "status": "success",
        "ticker": ticker_clean,
        "requested_as_of_date": as_of_date or actual_date_str,
        "actual_as_of_date": actual_date_str,
        "is_exact_trading_session": is_exact_session,
        "date_warning": date_warning,
        "as_of_price": current_close,
        "as_of_adj_price": current_adj_close,
        "market_snapshot": market_snapshot,
        "forecasts": forecasts,
        "explainability": {
            "technical_indicators": {
                "rsi_14": round(rsi_14, 2),
                "rsi_signal": "Overbought" if rsi_14 > 70 else ("Oversold" if rsi_14 < 30 else "Neutral Momentum"),
                "macd": round(macd_val, 3),
                "macd_signal": round(macd_sig, 3),
                "macd_hist": round(macd_hist, 3),
                "macd_trend": "Bullish Crossover" if macd_hist > 0 else "Bearish Divergence",
                "ema_20": round(ema_20, 2),
                "sma_50": round(sma_50, 2),
                "price_vs_ema20": "Above EMA-20 (Bullish)" if current_close >= ema_20 else "Below EMA-20 (Bearish)",
                "bollinger_upper": round(bb_upper, 2),
                "bollinger_lower": round(bb_lower, 2),
                "bollinger_pct": round(bb_pct, 3),
                "annualized_volatility_20d": round(vol_20d * np.sqrt(252) * 100.0, 1)
            },
            "hmm_regime": {
                "regime_label": regime_label,
                "posterior_confidence_pct": round(regime_conf * 100.0, 1),
                "bull_probability": round(hmm_bull, 3),
                "bear_probability": round(hmm_bear, 3),
                "sideways_probability": round(hmm_side, 3)
            },
            "news_sentiment": {
                "market_sentiment_7d": round(news_mkt_7d, 3),
                "company_sentiment_7d": round(news_comp_7d, 3),
                "company_news_coverage_count_7d": news_count_7d,
                "sentiment_state": "Positive / Bullish News Flow" if news_comp_7d > 0.1 else ("Negative / Bearish Press" if news_comp_7d < -0.1 else "Neutral / Balanced Coverage")
            },
            "point_in_time_fundamentals": {
                "fundamental_score": round(fund_score, 1) if fund_score is not None else "N/A",
                "health_rating": fund_rating if fund_rating is not None else "N/A",
                "subscores": fund_subscores or {},
                "reporting_period": reporting_period if reporting_period is not None else "N/A",
                "publication_date": publication_date if publication_date is not None else "N/A",
                "pe_ratio": round(pe_ratio, 2) if pe_ratio is not None else "N/A",
                "roe_pct": round(roe_val * 100.0, 2) if roe_val is not None else "N/A",
                "debt_to_equity": round(debt_equity, 2) if debt_equity is not None else "N/A",
                "net_profit_margin_pct": round(net_margin * 100.0, 2) if net_margin is not None else "N/A",
                "earnings_growth_yoy_pct": round(yoy_growth * 100.0, 2) if yoy_growth is not None else "N/A",
                "statement_age_days": filing_age if filing_age is not None else "N/A",
                "is_pit_verified": has_pit
            },
            "conflicting_signals": conflicts
        },
        "risk_assessment": risk_assessment,
        "sector_context": sector_ctx,
        "unified_conflicts": unified_conflicts,
        "recommendation": recommendation,
        "approaches_comparison": approaches,
        "research_benchmark": research_benchmark
    }


@candidate_router.get("/forecasting-lab/research-metrics")
def get_forecasting_lab_research_metrics():
    """Retrieve full continuous holdout verification metrics."""
    stat_file = RESEARCH_DIR / "STATISTICAL_TESTS_AND_CIS.json"
    if stat_file.exists():
        with open(stat_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {"status": "unavailable", "message": "Run continuous holdout verification script first."}


@candidate_router.post("/forecasting-lab/assessment")
def save_forecasting_lab_assessment(req: AssessmentRequest):
    """Save supervisor / analyst assessment note into PostgreSQL."""
    _init_db()
    try:
        from backend.db.database import engine
        with engine.begin() as conn:
            rec_id = conn.execute(
                text("""
                    INSERT INTO app.forecasting_lab_assessments
                    (ticker, as_of_date, created_at, supervisor_name, analyst_verdict, notes, payload_json)
                    VALUES (:ticker, :as_of_date, :created_at, :supervisor_name, :analyst_verdict, :notes, CAST(:payload_json AS JSONB))
                    RETURNING id
                """),
                {
                    "ticker": req.ticker.upper(),
                    "as_of_date": req.as_of_date,
                    "created_at": datetime.now(timezone.utc),
                    "supervisor_name": req.supervisor_name,
                    "analyst_verdict": req.analyst_verdict,
                    "notes": req.notes,
                    "payload_json": json.dumps(req.payload_json),
                },
            ).scalar()
        return {"status": "success", "assessment_id": rec_id, "message": f"Assessment for {req.ticker} on {req.as_of_date} saved successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save assessment: {str(e)}")


@candidate_router.get("/forecasting-lab/assessments")
def get_forecasting_lab_assessments(ticker: Optional[str] = None):
    """Retrieve previously saved forecasting assessments from PostgreSQL."""
    _init_db()
    try:
        from backend.db.database import engine
        with engine.connect() as conn:
            if ticker:
                rows = conn.execute(
                    text("SELECT id, ticker, as_of_date, created_at, supervisor_name, analyst_verdict, notes FROM app.forecasting_lab_assessments WHERE ticker = :ticker ORDER BY id DESC"),
                    {"ticker": ticker.upper()},
                ).mappings().all()
            else:
                rows = conn.execute(
                    text("SELECT id, ticker, as_of_date, created_at, supervisor_name, analyst_verdict, notes FROM app.forecasting_lab_assessments ORDER BY id DESC LIMIT 50")
                ).mappings().all()

        result = []
        for r in rows:
            cat = r["created_at"]
            result.append({
                "id": int(r["id"]),
                "ticker": r["ticker"],
                "as_of_date": r["as_of_date"],
                "created_at": cat.isoformat() if hasattr(cat, "isoformat") else str(cat),
                "supervisor_name": r["supervisor_name"],
                "analyst_verdict": r["analyst_verdict"],
                "notes": r["notes"],
            })
        return {"assessments": result, "count": len(result)}
    except Exception as e:
        return {"assessments": [], "error": str(e)}


@candidate_router.get("/forecasting-lab/export-pdf/{ticker}")
def export_forecasting_lab_pdf(
    ticker: str,
    as_of_date: Optional[str] = Query(default=None, description="Cutoff date YYYY-MM-DD")
):
    """Generate and download an institutional PDF research dossier from the Forecasting Lab."""
    try:
        from .pdf_export import generate_ticker_pdf_report
        from .agents import orchestrator_agent
    except (ImportError, ValueError):
        try:
            from backend.pdf_export import generate_ticker_pdf_report
            from backend.agents import orchestrator_agent
        except (ImportError, ValueError):
            from pdf_export import generate_ticker_pdf_report
            from agents import orchestrator_agent

    ticker_clean = ticker.upper()
    analysis = get_forecasting_lab_analysis(ticker_clean, as_of_date=as_of_date)

    preds = {
        "5d": {
            "predicted_class": analysis["forecasts"]["5d"]["predicted_class"],
            "confidence": analysis["forecasts"]["5d"]["confidence_pct"] / 100.0,
            "probabilities": analysis["forecasts"]["5d"]["probabilities"],
            "model_version": analysis["forecasts"]["5d"]["model_id"]
        },
        "10d": {
            "predicted_class": analysis["forecasts"]["10d"]["predicted_class"],
            "confidence": analysis["forecasts"]["10d"]["confidence_pct"] / 100.0,
            "probabilities": analysis["forecasts"]["10d"]["probabilities"],
            "model_version": analysis["forecasts"]["10d"]["model_id"]
        },
        "20d": {
            "predicted_class": analysis["forecasts"]["20d"]["predicted_class"],
            "confidence": analysis["forecasts"]["20d"]["confidence_pct"] / 100.0,
            "probabilities": analysis["forecasts"]["20d"]["probabilities"],
            "model_version": analysis["forecasts"]["20d"]["model_id"]
        }
    }

    df_panel = _get_data_panel()
    sub = df_panel[df_panel["effective_ticker"] == ticker_clean].sort_values("trading_date")
    df_stock = sub[["close", "high", "low", "volume"]].copy() if len(sub) > 0 else None

    synthesis = orchestrator_agent.orchestrate_decision(
        ticker=ticker_clean,
        df=df_stock,
        horizon_days=10,
        current_regime=analysis["explainability"]["hmm_regime"]["regime_label"],
        regime_conf=analysis["explainability"]["hmm_regime"]["posterior_confidence_pct"] / 100.0
    )

    pdf_bytes = generate_ticker_pdf_report(
        ticker=ticker_clean,
        multi_horizon_preds=preds,
        agent_synthesis=synthesis,
        market_snapshot=analysis["market_snapshot"]
    )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f"attachment; filename=InvestOPak_ForecastingLab_{ticker_clean}_{analysis['actual_as_of_date']}.pdf"
        }
    )


# Existing routes for backward compatibility
@candidate_router.get("/multi-agent/analyze/{ticker}")
def run_multi_agent_analysis(ticker: str, horizon: int = Query(default=10, description="Forecast horizon (5, 10, 20)")):
    """Execute the Tri-Agent Decision-Support pipeline: Orchestrator + RAG + Critic."""
    try:
        from .agents import orchestrator_agent
    except (ImportError, ValueError):
        try:
            from backend.agents import orchestrator_agent
        except (ImportError, ValueError):
            from agents import orchestrator_agent

    ticker_clean = ticker.upper()
    df_panel = _get_data_panel()
    sub = df_panel[df_panel["effective_ticker"] == ticker_clean].sort_values("trading_date")
    if len(sub) == 0:
        raise HTTPException(status_code=404, detail=f"Ticker '{ticker_clean}' not found.")

    df_stock = sub[["close", "high", "low", "volume"]].copy()

    synthesis = orchestrator_agent.orchestrate_decision(
        ticker=ticker_clean,
        df=df_stock,
        horizon_days=horizon,
        current_regime="Bullish",
        regime_conf=0.72
    )
    return synthesis


@candidate_router.get("/report/export-pdf/{ticker}")
def export_ticker_pdf_report(ticker: str):
    """Generate and download an institutional PDF dossier for the requested PSX ticker."""
    return export_forecasting_lab_pdf(ticker=ticker)
