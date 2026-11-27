"""Train and serialize genuine candidate models for 5d, 10d, 20d horizons.
Produces real .joblib model files in investopak_fusion_research/models/.
"""

import os
import sys
import time
import json
import hashlib
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.optimize import minimize

_THIS_FILE = Path(__file__).resolve()
_RESEARCH_DIR = _THIS_FILE.parent
_REPO_DIR = _RESEARCH_DIR.parent
_PARENT_DIR = _REPO_DIR.parent

for p in [_REPO_DIR, _PARENT_DIR, _RESEARCH_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from investopak_fusion_research.preprocessor import StrictTrainPreprocessor

REPO_ROOT = _REPO_DIR if (_REPO_DIR / "investopak_fusion_research").exists() else _PARENT_DIR
DATA_V2_DIR = (_REPO_DIR / "independent_forecasting_v2" / "data_v2") if (_REPO_DIR / "independent_forecasting_v2").exists() else (_PARENT_DIR / "PSX-prototype-" / "independent_forecasting_v2" / "data_v2")
MODELS_DIR = _RESEARCH_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def fit_temperature(probs: np.ndarray, y_true: np.ndarray, is_binary: bool = False) -> float:
    eps = 1e-7
    clipped = np.clip(probs, eps, 1.0 - eps)
    logits = np.log(clipped)
    logits -= logits.mean(axis=1, keepdims=True)

    def nll(t_arr):
        t = t_arr[0]
        scaled = logits / max(t, 0.05)
        shifted = scaled - scaled.max(axis=1, keepdims=True)
        exp_s = np.exp(shifted)
        p = exp_s / exp_s.sum(axis=1, keepdims=True)
        p = np.clip(p, eps, 1.0 - eps)
        row_idx = np.arange(len(y_true))
        return -np.mean(np.log(p[row_idx, y_true.astype(int)]))

    res = minimize(nll, x0=[1.0], bounds=[(0.1, 5.0)], method="L-BFGS-B")
    return float(res.x[0]) if res.success else 1.0


def main():
    print("Loading data panels...")
    p_a = DATA_V2_DIR / "track_a_technical_panel.parquet"
    p_b = DATA_V2_DIR / "track_b_fundamental_panel.parquet"
    p_c = DATA_V2_DIR / "track_c_news_panel.parquet"
    p_kse = DATA_V2_DIR / "market_index_kse100_v2.parquet"

    df_a = pd.read_parquet(p_a)
    df_b = pd.read_parquet(p_b)
    df_c = pd.read_parquet(p_c)
    kse_df = pd.read_parquet(p_kse)

    meta_cols = {
        'canonical_company_id', 'original_ticker', 'canonical_ticker', 'effective_ticker',
        'ticker_resolution_status', 'trading_date', 'available_from_timestamp', 'availability_session',
        'source_name', 'sector_canonical', 'is_financial_sector', 'is_flat_ohlc', 'is_weekend',
        'is_verified_psx_trading_day', 'non_calendar_day_flag', 'cal_gap_days', 'is_discontinuity_bar',
        'discontinuity_diagnosis', 'adjustment_status', 'verified_adj_status', 'is_warmup_200d_v2',
        'prediction_timestamp', 'target_end_date_5d', 'target_ret_5d_pct', 'target_cls_5d', 'target_clean_5d',
        'target_end_date_10d', 'target_ret_10d_pct', 'target_cls_10d', 'target_clean_10d',
        'target_end_date_20d', 'target_ret_20d_pct', 'target_cls_20d', 'target_clean_20d',
        'target_end_date_60d', 'target_ret_60d_pct', 'target_cls_60d', 'target_clean_60d',
        'kse100_fwd_ret_20d_pct', 'target_excess_20d_pct', 'open', 'high', 'low', 'close', 'volume',
        'raw_close', 'verified_adj_close', 'adj_factor', 'adj_close', 'kse100_close', 'yr'
    }
    tech_feature_cols = [c for c in df_a.columns if c not in meta_cols]

    fund_feature_cols = [
        'fund_pe_ratio', 'fund_earnings_yield_pct', 'fund_roe_v2', 'fund_roa_v2',
        'fund_net_profit_margin_v2', 'fund_operating_margin_v2', 'fund_debt_to_equity_v2',
        'fund_debt_to_assets_v2', 'fund_revenue_growth_yoy', 'fund_earnings_growth_yoy',
        'fund_statement_age_days', 'has_verified_pit_fundamental'
    ]
    news_feature_cols = [
        'news_mkt_sent_1d', 'news_mkt_sent_3d', 'news_mkt_sent_7d', 'news_mkt_sent_30d',
        'news_mkt_pos_ratio_7d', 'news_mkt_neg_ratio_7d', 'news_comp_sent_7d',
        'news_comp_sent_30d', 'news_comp_count_7d', 'news_comp_has_coverage_7d',
        'news_comp_has_coverage_30d'
    ]

    # Simple KSE momentum & volatility for HMM-like proxy
    kse_df = kse_df.sort_values("trading_date").reset_index(drop=True)
    c_kse = kse_df["close"]
    kse_df["hmm_mom10"] = (c_kse / c_kse.shift(10) - 1.0).fillna(0.0)
    kse_df["hmm_mom20"] = (c_kse / c_kse.shift(20) - 1.0).fillna(0.0)
    kse_df["hmm_vol20"] = c_kse.pct_change().rolling(20).std().fillna(0.0)
    kse_df["hmm_regime_bull"] = np.where(kse_df["hmm_mom20"] > 0.02, 1.0, 0.0).astype(np.float32)
    kse_df["hmm_regime_bear"] = np.where(kse_df["hmm_mom20"] < -0.02, 1.0, 0.0).astype(np.float32)
    kse_df["hmm_regime_sideways"] = (1.0 - kse_df["hmm_regime_bull"] - kse_df["hmm_regime_bear"]).astype(np.float32)
    hmm_feature_cols = ['hmm_regime_bear', 'hmm_regime_sideways', 'hmm_regime_bull']

    keys = ["effective_ticker", "trading_date"]
    base_cols = keys + [
        "target_end_date_5d", "target_ret_5d_pct", "target_clean_5d",
        "target_end_date_10d", "target_ret_10d_pct", "target_clean_10d",
        "target_end_date_20d", "target_ret_20d_pct", "target_clean_20d",
        "close", "adj_close", "is_warmup_200d_v2"
    ] + tech_feature_cols

    df_merged = df_a[base_cols].copy()
    df_merged = pd.merge(df_merged, df_b[keys + fund_feature_cols], on=keys, how="inner")
    df_merged = pd.merge(df_merged, df_c[keys + news_feature_cols], on=keys, how="inner")
    df_merged = pd.merge(
        df_merged,
        kse_df[["trading_date"] + hmm_feature_cols],
        on="trading_date",
        how="left"
    )
    for c in hmm_feature_cols:
        df_merged[c] = df_merged[c].ffill().bfill()

    df_merged = df_merged[df_merged["is_warmup_200d_v2"]].reset_index(drop=True)
    df_merged["yr"] = pd.to_datetime(df_merged["trading_date"]).dt.year
    print(f"Data merged: {len(df_merged):,} rows.")

    # 1. Candidate 5-Day: T + N (3-Class)
    print("\n--- Training Candidate 5d Model (T+N) ---")
    feat_5d = tech_feature_cols + news_feature_cols
    df_5d = df_merged[df_merged["target_clean_5d"].astype(bool)].copy()
    # 3-Class threshold +-2.0%
    r5 = df_5d["target_ret_5d_pct"].to_numpy()
    y5 = np.where(r5 > 2.0, 2, np.where(r5 < -2.0, 0, 1))
    df_5d["y"] = y5

    tr_5d = df_5d[df_5d["yr"] <= 2024]
    va_5d = df_5d[df_5d["yr"] == 2024]
    prep_5d = StrictTrainPreprocessor(feat_5d).fit(tr_5d)
    X_tr_5d = prep_5d.transform(tr_5d)
    X_va_5d = prep_5d.transform(va_5d)

    clf_5d = HistGradientBoostingClassifier(
        max_iter=50, max_leaf_nodes=31, min_samples_leaf=40, learning_rate=0.06, random_state=42
    )
    clf_5d.fit(X_tr_5d, tr_5d["y"].to_numpy())
    va_probs_5d = clf_5d.predict_proba(X_va_5d)
    t_5d = fit_temperature(va_probs_5d, va_5d["y"].to_numpy(), is_binary=False)
    print(f"5d Model fitted. Classes: {clf_5d.classes_}, Temp: {t_5d:.3f}")

    bundle_5d = {
        "model": clf_5d,
        "preprocessor": prep_5d,
        "feature_cols": feat_5d,
        "classes": ["Bearish", "Neutral", "Bullish"],
        "class_indices": [0, 1, 2],
        "temperature": t_5d,
        "horizon_days": 5,
        "model_id": "V2_H5_EXPANDING_TN",
        "modality": "T+N",
        "trained_date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    p5 = MODELS_DIR / "candidate_5d_tn.joblib"
    joblib.dump(bundle_5d, p5)
    print(f"Saved {p5} ({p5.stat().st_size:,} bytes)")

    # 2. Candidate 10-Day: T + N + H (3-Class)
    print("\n--- Training Candidate 10d Model (T+N+H) ---")
    feat_10d = tech_feature_cols + news_feature_cols + hmm_feature_cols
    df_10d = df_merged[df_merged["target_clean_10d"].astype(bool)].copy()
    r10 = df_10d["target_ret_10d_pct"].to_numpy()
    y10 = np.where(r10 > 2.5, 2, np.where(r10 < -2.5, 0, 1))
    df_10d["y"] = y10

    tr_10d = df_10d[df_10d["yr"] <= 2024]
    va_10d = df_10d[df_10d["yr"] == 2024]
    prep_10d = StrictTrainPreprocessor(feat_10d).fit(tr_10d)
    X_tr_10d = prep_10d.transform(tr_10d)
    X_va_10d = prep_10d.transform(va_10d)

    clf_10d = HistGradientBoostingClassifier(
        max_iter=50, max_leaf_nodes=31, min_samples_leaf=40, learning_rate=0.06, random_state=42
    )
    clf_10d.fit(X_tr_10d, tr_10d["y"].to_numpy())
    va_probs_10d = clf_10d.predict_proba(X_va_10d)
    t_10d = fit_temperature(va_probs_10d, va_10d["y"].to_numpy(), is_binary=False)
    print(f"10d Model fitted. Classes: {clf_10d.classes_}, Temp: {t_10d:.3f}")

    bundle_10d = {
        "model": clf_10d,
        "preprocessor": prep_10d,
        "feature_cols": feat_10d,
        "classes": ["Bearish", "Neutral", "Bullish"],
        "class_indices": [0, 1, 2],
        "temperature": t_10d,
        "horizon_days": 10,
        "model_id": "V2_H10_EXPANDING_TNH",
        "modality": "T+N+H",
        "trained_date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    p10 = MODELS_DIR / "candidate_10d_tnh.joblib"
    joblib.dump(bundle_10d, p10)
    print(f"Saved {p10} ({p10.stat().st_size:,} bytes)")

    # 3. Candidate 20-Day: T + F + N (Binary)
    print("\n--- Training Candidate 20d Model (T+F+N) ---")
    feat_20d = tech_feature_cols + fund_feature_cols + news_feature_cols
    df_20d = df_merged[df_merged["target_clean_20d"].astype(bool)].copy()
    r20 = df_20d["target_ret_20d_pct"].to_numpy()
    y20 = np.where(r20 > 0.0, 1, 0)
    df_20d["y"] = y20

    tr_20d = df_20d[df_20d["yr"] <= 2024]
    va_20d = df_20d[df_20d["yr"] == 2024]
    prep_20d = StrictTrainPreprocessor(feat_20d).fit(tr_20d)
    X_tr_20d = prep_20d.transform(tr_20d)
    X_va_20d = prep_20d.transform(va_20d)

    clf_20d = HistGradientBoostingClassifier(
        max_iter=50, max_leaf_nodes=31, min_samples_leaf=40, learning_rate=0.06, random_state=42
    )
    clf_20d.fit(X_tr_20d, tr_20d["y"].to_numpy())
    va_probs_20d = clf_20d.predict_proba(X_va_20d)
    t_20d = fit_temperature(va_probs_20d, va_20d["y"].to_numpy(), is_binary=True)
    print(f"20d Model fitted. Classes: {clf_20d.classes_}, Temp: {t_20d:.3f}")

    bundle_20d = {
        "model": clf_20d,
        "preprocessor": prep_20d,
        "feature_cols": feat_20d,
        "classes": ["Down", "Up"],
        "class_indices": [0, 1],
        "temperature": t_20d,
        "horizon_days": 20,
        "model_id": "V2_H20_EXPANDING_TFN",
        "modality": "T+F+N",
        "trained_date": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    p20 = MODELS_DIR / "candidate_20d_tfn.joblib"
    joblib.dump(bundle_20d, p20)
    print(f"Saved {p20} ({p20.stat().st_size:,} bytes)")

    # Save metadata JSON with hashes
    hashes = {
        "candidate_5d_tn": hashlib.sha256(p5.read_bytes()).hexdigest(),
        "candidate_10d_tnh": hashlib.sha256(p10.read_bytes()).hexdigest(),
        "candidate_20d_tfn": hashlib.sha256(p20.read_bytes()).hexdigest(),
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (MODELS_DIR / "candidate_models_manifest.json").write_text(json.dumps(hashes, indent=2), encoding="utf-8")
    print("\nCandidate models training and serialization complete!")


if __name__ == "__main__":
    main()
