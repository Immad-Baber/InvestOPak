"""
Reproducible Training, OOS Calibration, and Promotion Script for InvestOPak 5D / 10D / 20D Models (purged_v3).

Portable across Windows and Linux using relative paths only.
Trains on <= 2023-12-31 (last H trading days of 2023 purged),
calibrates strictly out-of-sample on 2024 (last H trading days of 2024 purged),
and evaluates on 2025-01-01..2026-10-01 (retrospective post-selection evaluation).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "InvestOPak"))

from investopak_fusion_research.preprocessor import StrictTrainPreprocessor

DATA_DIR = REPO_ROOT / "InvestOPak" / "backend" / "data"
PROD_MODELS_DIR = REPO_ROOT / "InvestOPak" / "backend" / "models"
MANIFEST_OUT = REPO_ROOT / "docs" / "reports" / "MODEL_MANIFEST_AND_METRICS.json"

TECH_FEATS = [
    "daily_ret_pct_v2", "kse100_ret_1d", "mkt_kse100_ret_5d", "mkt_kse100_ret_20d",
    "mkt_kse100_ret_60d", "mkt_kse100_dist_sma50_pct", "mkt_kse100_dist_sma200_pct",
    "mkt_kse100_vol_20d", "ret_1d", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "ret_120d",
    "dist_sma_10_pct", "dist_sma_20_pct", "dist_sma_50_pct", "dist_sma_100_pct",
    "dist_sma_200_pct", "dist_ema_12_pct", "dist_ema_26_pct", "dist_ema_50_pct",
    "sma_20_slope_5d_pct", "sma_50_200_spread_pct", "ema_12_26_spread_pct",
    "macd_rel_pct", "macd_signal_rel_pct", "macd_diff_rel_pct", "rsi_14", "roc_10d",
    "stoch_k_14", "stoch_d_3", "close_pct_rank_60d", "close_pct_rank_200d",
    "vol_10d", "vol_20d", "vol_60d", "vol_ratio_10_60", "downside_vol_20d", "atr_14_pct",
    "bb_position", "bb_width_pct", "hl_range_pct", "rel_vol_20d", "rel_vol_60d",
    "obv_slope_20d", "vol_momentum_5_20", "vol_std_20d_ratio", "rel_ret_20d_vs_kse100",
    "rel_ret_60d_vs_kse100", "rolling_beta_60d", "mkt_breadth_above_sma50",
]

FUND_FEATS = [
    "fund_pe_ratio", "fund_earnings_yield_pct", "fund_roe_v2", "fund_roa_v2",
    "fund_net_profit_margin_v2", "fund_operating_margin_v2", "fund_debt_to_equity_v2",
    "fund_debt_to_assets_v2", "fund_revenue_growth_yoy", "fund_earnings_growth_yoy",
    "fund_statement_age_days", "has_verified_pit_fundamental",
]

NEWS_FEATS = [
    "news_mkt_sent_1d", "news_mkt_sent_3d", "news_mkt_sent_7d", "news_mkt_sent_30d",
    "news_mkt_pos_ratio_7d", "news_mkt_neg_ratio_7d", "news_comp_sent_7d",
    "news_comp_sent_30d", "news_comp_count_7d", "news_comp_has_coverage_7d",
    "news_comp_has_coverage_30d",
]

HMM_PROXY_FEATS = ["hmm_regime_bear", "hmm_regime_sideways", "hmm_regime_bull"]


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple:
    conf = probs.max(axis=1)
    pred = probs.argmax(axis=1)
    acc = (pred == y_true).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rel = []
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf <= bins[i + 1] if i == n_bins - 1 else conf < bins[i + 1])
        if mask.any():
            avg_c = float(conf[mask].mean())
            emp_a = float(acc[mask].mean())
            ece += (mask.sum() / len(y_true)) * abs(emp_a - avg_c)
            rel.append({"bin": f"{bins[i]:.1f}-{bins[i+1]:.1f}", "n": int(mask.sum()), "avg_conf": round(avg_c, 4), "emp_acc": round(emp_a, 4)})
    return float(ece), rel


def compute_brier(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> float:
    if n_classes == 2:
        return float(brier_score_loss(y_true, probs[:, 1]))
    y_oh = np.eye(n_classes)[y_true.astype(int)]
    return float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))


def fit_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    def nll(t_arr):
        t = max(float(t_arr[0]), 0.05)
        scaled = logits / t
        scaled -= scaled.max(axis=1, keepdims=True)
        p = np.exp(scaled)
        p /= p.sum(axis=1, keepdims=True)
        return log_loss(y, p)
    res = minimize(nll, x0=[1.0], bounds=[(0.1, 10.0)], method="L-BFGS-B")
    return float(res.x[0])


def apply_temp(probs: np.ndarray, temp: float) -> np.ndarray:
    logits = np.log(np.clip(probs, 1e-12, 1.0)) / temp
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def eval_all(y_true: np.ndarray, probs: np.ndarray, n_classes: int) -> Dict[str, Any]:
    pred = probs.argmax(axis=1)
    ece, rel = compute_ece(y_true, probs)
    prec, rec, _, _ = precision_recall_fscore_support(y_true, pred, average=None, zero_division=0)
    out: Dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, pred)), 4),
        "macro_f1": round(float(f1_score(y_true, pred, average="macro")), 4),
        "class_precision": [round(float(x), 4) for x in prec],
        "class_recall": [round(float(x), 4) for x in rec],
        "log_loss": round(float(log_loss(y_true, probs)), 4),
        "brier": round(compute_brier(y_true, probs, n_classes), 4),
        "ece": round(ece, 4),
        "reliability": rel,
    }
    if n_classes == 2:
        out["auroc"] = round(float(roc_auc_score(y_true, probs[:, 1])), 4)
    return out


def _read_pq(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except Exception:
        return pd.read_parquet(path)


def load_merged_panel() -> pd.DataFrame:
    df_a = _read_pq(DATA_DIR / "track_a_technical_panel.parquet")
    df_c = _read_pq(DATA_DIR / "track_c_news_panel.parquet")
    kse_df = _read_pq(DATA_DIR / "market_index_kse100_v2.parquet")

    for dframe in (df_a, df_c):
        if "symbol" not in dframe.columns:
            for cand_col in ("effective_ticker", "canonical_ticker", "ticker"):
                if cand_col in dframe.columns:
                    dframe.rename(columns={cand_col: "symbol"}, inplace=True)
                    break

    df_a["trading_date"] = pd.to_datetime(df_a["trading_date"])
    df_c["trading_date"] = pd.to_datetime(df_c["trading_date"])
    kse_df["trading_date"] = pd.to_datetime(kse_df["trading_date"])

    news_only = [c for c in NEWS_FEATS if c in df_c.columns and c not in df_a.columns]
    panel = df_a.merge(df_c[["symbol", "trading_date"] + news_only], on=["symbol", "trading_date"], how="left")

    fund_pq = next(REPO_ROOT.rglob("track_b_fundamental_panel.parquet"), None)
    if fund_pq is not None and fund_pq.exists():
        df_b = pd.read_parquet(fund_pq)
        if "symbol" not in df_b.columns:
            for cand_col in ("canonical_ticker", "effective_ticker", "ticker"):
                if cand_col in df_b.columns:
                    df_b.rename(columns={cand_col: "symbol"}, inplace=True)
                    break
        df_b["trading_date"] = pd.to_datetime(df_b["trading_date"])
        fund_only = [c for c in FUND_FEATS if c in df_b.columns and c not in panel.columns]
        if fund_only:
            panel = panel.merge(df_b[["symbol", "trading_date"] + fund_only], on=["symbol", "trading_date"], how="left")

    panel = panel.sort_values(["symbol", "trading_date"]).reset_index(drop=True)

    # KSE-100 20D momentum proxy (strictly backward-looking)
    kse = kse_df.sort_values("trading_date").reset_index(drop=True)
    mom20 = (kse["close"] / kse["close"].shift(20) - 1.0).fillna(0.0)
    kse["hmm_regime_bull"] = (mom20 > 0.02).astype(np.float32)
    kse["hmm_regime_bear"] = (mom20 < -0.02).astype(np.float32)
    kse["hmm_regime_sideways"] = (1.0 - kse["hmm_regime_bull"] - kse["hmm_regime_bear"]).astype(np.float32)
    panel = panel.merge(kse[["trading_date"] + HMM_PROXY_FEATS], on="trading_date", how="left")

    for h in (5, 10, 20):
        panel[f"fwd_{h}d"] = panel.groupby("symbol")["close"].shift(-h) / panel["close"] - 1.0
        panel[f"end_{h}d"] = panel.groupby("symbol")["trading_date"].shift(-h)

    return panel


def main() -> None:
    panel = load_merged_panel()
    panel["yr"] = panel["trading_date"].dt.year
    all_dates = sorted(panel["trading_date"].unique())
    d2023 = [d for d in all_dates if d.year == 2023]
    d2024 = [d for d in all_dates if d.year == 2024]

    PROD_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)

    configs = [
        ("5d", 5, TECH_FEATS + NEWS_FEATS, ["Bearish", "Neutral", "Bullish"], "V3_H5_PURGED_TN", "T+N", "candidate_5d_tn.joblib"),
        ("10d", 10, TECH_FEATS + NEWS_FEATS + HMM_PROXY_FEATS, ["Bearish", "Neutral", "Bullish"], "V3_H10_PURGED_TNH_PROXY", "T+N+KSE100-Proxy", "candidate_10d_tnh.joblib"),
        ("20d", 20, TECH_FEATS + FUND_FEATS + NEWS_FEATS, ["Down", "Up"], "V3_H20_PURGED_TFN", "T+F+N", "candidate_20d_tfn.joblib"),
    ]

    manifest: Dict[str, Any] = {"generated_at": datetime.datetime.now().isoformat(), "models": {}}

    for key, h, feat_cols, classes, model_id, modality, fname in configs:
        for mc in feat_cols:
            if mc not in panel.columns:
                panel[mc] = np.nan

        purge_2023 = set(d2023[-h:])
        purge_2024 = set(d2024[-h:])
        sub = panel.dropna(subset=[f"fwd_{h}d"]).copy()
        r = sub[f"fwd_{h}d"].to_numpy()
        if h == 5:
            y = np.where(r > 0.02, 2, np.where(r < -0.02, 0, 1))
        elif h == 10:
            y = np.where(r > 0.025, 2, np.where(r < -0.025, 0, 1))
        else:
            y = np.where(r > 0.0, 1, 0)
        sub["y"] = y

        tr = sub[
            (sub["yr"] <= 2023)
            & (~sub["trading_date"].isin(purge_2023))
            & (sub[f"end_{h}d"] < pd.Timestamp("2024-01-01"))
        ]
        cal = sub[
            (sub["yr"] == 2024)
            & (~sub["trading_date"].isin(purge_2024))
            & (sub[f"end_{h}d"] < pd.Timestamp("2025-01-01"))
        ]
        ev = sub[(sub["yr"] >= 2025) & (sub["trading_date"] <= "2026-10-01")]

        prep = StrictTrainPreprocessor(feat_cols)
        prep.fit(tr[feat_cols])
        X_tr = prep.transform(tr[feat_cols])
        X_cal = prep.transform(cal[feat_cols])
        X_ev = prep.transform(ev[feat_cols])

        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
        clf.fit(X_tr, tr["y"].to_numpy())

        p_cal_raw = clf.predict_proba(X_cal)
        temp = fit_temperature(np.log(np.clip(p_cal_raw, 1e-12, 1.0)), cal["y"].to_numpy())
        p_ev_raw = clf.predict_proba(X_ev)
        p_ev_cal = apply_temp(p_ev_raw, temp)

        bundle = {
            "model": clf,
            "preprocessor": prep,
            "feature_cols": feat_cols,
            "classes": classes,
            "class_indices": list(range(len(classes))),
            "temperature": temp,
            "horizon_days": h,
            "model_id": model_id,
            "modality": modality,
            "trained_date": f"data_through_{panel['trading_date'].max().date()}",
            "train_period": "<=2023-12-31 (purged)",
            "calib_period": "2024 (purged OOS)",
        }

        out_path = PROD_MODELS_DIR / fname
        joblib.dump(bundle, out_path)
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()

        metrics_cal = eval_all(ev["y"].to_numpy(), p_ev_cal, len(classes))
        manifest["models"][key] = {
            "file": str(out_path.relative_to(REPO_ROOT)),
            "model_id": model_id,
            "modality": modality,
            "feature_count": len(feat_cols),
            "temperature_oos": round(temp, 4),
            "n_train": int(len(tr)),
            "n_calib": int(len(cal)),
            "n_eval": int(len(ev)),
            "sha256": sha,
            "calibrated_metrics": metrics_cal,
        }
        print(f"Promoted {fname}: feats={len(feat_cols)}, T_oos={temp:.4f}, Acc={metrics_cal['accuracy']}, ECE={metrics_cal['ece']}, sha={sha[:12]}...", flush=True)

    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    cm_manifest = {
        Path(v["file"]).stem: v["sha256"]
        for v in manifest["models"].values()
    }
    cm_manifest["data_through"] = str(panel["trading_date"].max().date())
    (PROD_MODELS_DIR / "candidate_models_manifest.json").write_text(json.dumps(cm_manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest to {MANIFEST_OUT}")


if __name__ == "__main__":
    main()
