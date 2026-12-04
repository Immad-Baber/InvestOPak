"""
Evaluate Promoted Candidate Baselines (Uniform, Train-Prior, Date-Block Bootstrap CIs)
AND Independent OOS Evaluation of the 487-Stock Production Model (ml_engine).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "InvestOPak"))

from investopak_fusion_research.train_purged_v3_models import apply_temp, compute_brier, compute_ece, load_merged_panel
from backend.ml_engine import (
    compute_canonical_dataset_sha256,
    create_classifier,
    create_regressor,
    get_eligible_psx_universe,
)
from backend.dataset_builder import build_universe_dataset, get_experiment_data

OUT_JSON = REPO_ROOT / "docs" / "reports" / "CANDIDATE_AND_PROD_BENCHMARKS.json"
MODELS_DIR = REPO_ROOT / "InvestOPak" / "backend" / "models"


def date_block_ci(dates: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 400, seed: int = 42):
    rng = np.random.default_rng(seed)
    uniq = np.unique(dates)
    idx_map = {d: np.where(dates == d)[0] for d in uniq}
    accs = []
    for _ in range(n_boot):
        samp = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_map[d] for d in samp])
        accs.append(np.mean(y_true[idx] == y_pred[idx]))
    return [round(float(np.percentile(accs, 2.5)), 4), round(float(np.percentile(accs, 97.5)), 4)]


def eval_candidates_vs_baselines() -> Dict:
    panel = load_merged_panel()
    panel["yr"] = panel["trading_date"].dt.year
    all_dates = sorted(panel["trading_date"].unique())
    d2023 = [d for d in all_dates if d.year == 2023]
    out = {}

    for key, h, fname in [("5d", 5, "candidate_5d_tn.joblib"), ("10d", 10, "candidate_10d_tnh.joblib"), ("20d", 20, "candidate_20d_tfn.joblib")]:
        b = joblib.load(MODELS_DIR / fname)
        clf, prep, feats, temp = b["model"], b["preprocessor"], b["feature_cols"], b["temperature"]
        n_cls = len(b["classes"])
        for mc in feats:
            if mc not in panel.columns:
                panel[mc] = np.nan

        purge_2023 = set(d2023[-h:])
        sub = panel.dropna(subset=[f"fwd_{h}d"]).copy()
        r = sub[f"fwd_{h}d"].to_numpy()
        if h == 5:
            y = np.where(r > 0.02, 2, np.where(r < -0.02, 0, 1))
        elif h == 10:
            y = np.where(r > 0.025, 2, np.where(r < -0.025, 0, 1))
        else:
            y = np.where(r > 0.0, 1, 0)
        sub["y"] = y

        tr = sub[(sub["yr"] <= 2023) & (~sub["trading_date"].isin(purge_2023)) & (sub[f"end_{h}d"] < pd.Timestamp("2024-01-01"))]
        ev = sub[(sub["yr"] >= 2025) & (sub["trading_date"] <= "2026-10-01")]
        y_ev = ev["y"].to_numpy()

        X_ev = prep.transform(ev[feats])
        p_raw = clf.predict_proba(X_ev)
        p_cal = apply_temp(p_raw, temp)

        # Baselines: Uniform and <=2023 Train-Prior
        p_unif = np.full_like(p_cal, 1.0 / n_cls)
        counts = np.bincount(tr["y"].to_numpy(), minlength=n_cls).astype(float)
        priors = counts / counts.sum()
        p_prior = np.tile(priors, (len(y_ev), 1))

        ci_95 = date_block_ci(ev["trading_date"].to_numpy(), y_ev, p_cal.argmax(axis=1))
        out[key] = {
            "n_eval": int(len(y_ev)),
            "model_acc": round(float(accuracy_score(y_ev, p_cal.argmax(axis=1))), 4),
            "model_acc_95ci": ci_95,
            "model_log_loss": round(float(log_loss(y_ev, p_cal)), 4),
            "model_brier": round(float(compute_brier(y_ev, p_cal, n_cls)), 4),
            "uniform_log_loss": round(float(log_loss(y_ev, p_unif)), 4),
            "uniform_brier": round(float(compute_brier(y_ev, p_unif, n_cls)), 4),
            "train_prior_probs": [round(float(x), 4) for x in priors],
            "train_prior_log_loss": round(float(log_loss(y_ev, p_prior)), 4),
            "train_prior_brier": round(float(compute_brier(y_ev, p_prior, n_cls)), 4),
            "beats_uniform_logloss": bool(log_loss(y_ev, p_cal) < log_loss(y_ev, p_unif)),
            "beats_prior_logloss": bool(log_loss(y_ev, p_cal) < log_loss(y_ev, p_prior)),
        }
        print(f"[{key}] LL={out[key]['model_log_loss']} (unif={out[key]['uniform_log_loss']}, prior={out[key]['train_prior_log_loss']}) | Brier={out[key]['model_brier']} (unif={out[key]['uniform_brier']}) | CI={ci_95}", flush=True)
    return out


def eval_production_universe_oos() -> Dict:
    """Chronological holdout (train <= 2024-06-30 purged by actual label end dates, eval 2025-01-01..latest)."""
    elig, excl = get_eligible_psx_universe(min_bars=252, use_postgres=False)
    df_uni = build_universe_dataset(
        elig, horizon=20, allow_synthetic=False, require_fundamentals=False, use_postgres=False
    )
    df_uni = df_uni.sort_index()
    X, y_ret, y_dir, feats = get_experiment_data(df_uni, experiment="C")
    dates = pd.to_datetime(X.index)

    valid_rows = df_uni.loc[df_uni["target_return"].notna() & df_uni["target_direction_code"].notna()].copy()
    end_dates = pd.to_datetime(valid_rows["target_end_date"]) if "target_end_date" in valid_rows.columns else dates
    tr_mask = (dates <= pd.Timestamp("2024-06-30")) & (end_dates < pd.Timestamp("2025-01-01"))
    ev_mask = dates >= pd.Timestamp("2025-01-01")
    valid_cols = [c for c in feats if X.loc[tr_mask, c].notna().sum() >= 2]
    X_tr, y_dir_tr, y_ret_tr = X.loc[tr_mask, valid_cols], y_dir.loc[tr_mask], y_ret.loc[tr_mask]
    X_ev, y_dir_ev, y_ret_ev = X.loc[ev_mask, valid_cols], y_dir.loc[ev_mask], y_ret.loc[ev_mask]

    clf = create_classifier(random_state=42)
    clf.fit(X_tr, y_dir_tr)
    p_ev = clf.predict_proba(X_ev)
    pred_dir = p_ev.argmax(axis=1)

    reg = create_regressor(random_state=42)
    reg.fit(X_tr, y_ret_tr)
    pred_ret = reg.predict(X_ev)

    ev_rows = valid_rows.loc[ev_mask].copy()
    ev_rows["pred_ret"] = pred_ret
    ev_rows["abs_err"] = (ev_rows["target_return"] - ev_rows["pred_ret"]).abs()
    top5_outliers = [
        {
            "symbol": str(r["symbol"]),
            "date": str(dt.date()),
            "close": round(float(r["close"]), 4),
            "target_ret_pct": round(float(r["target_return"]), 2),
            "pred_ret_pct": round(float(r["pred_ret"]), 2),
            "abs_err_pct": round(float(r["abs_err"]), 2),
        }
        for dt, r in ev_rows.sort_values("abs_err", ascending=False).head(5).iterrows()
    ]
    naive_baselines = {}
    for bname, bval in [("zero", 0.0), ("train_mean", float(y_ret_tr.mean())), ("train_median", float(y_ret_tr.median()))]:
        arr = np.full(len(y_ret_ev), bval)
        naive_baselines[bname] = {
            "const_pct": round(bval, 2),
            "mae_pct": round(float(mean_absolute_error(y_ret_ev, arr)), 2),
            "rmse_pct": round(float(root_mean_squared_error(y_ret_ev, arr)), 2),
        }

    return {
        "canonical_dataset_source": "InvestOPak/backend/data/stocks/*.csv + fundamentals_pit_v2.parquet",
        "dataset_sha256": compute_canonical_dataset_sha256(elig),
        "deployment_total_samples": int(len(X)),
        "eligible_stocks_count": len(elig),
        "excluded_stocks_count": len(excl),
        "excluded_stocks": excl,
        "latest_dataset_date": str(dates.max().date()),
        "train_period": f"{dates[tr_mask].min().date()} to {dates[tr_mask].max().date()}",
        "eval_period": f"{dates[ev_mask].min().date()} to {dates[ev_mask].max().date()}",
        "n_train": int(len(X_tr)),
        "n_eval": int(len(X_ev)),
        "features_used": len(valid_cols),
        "accuracy": round(float(accuracy_score(y_dir_ev, pred_dir)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_dir_ev, pred_dir)), 4),
        "macro_f1": round(float(f1_score(y_dir_ev, pred_dir, average="macro")), 4),
        "log_loss": round(float(log_loss(y_dir_ev, p_ev)), 4),
        "reg_mae_pct": round(float(mean_absolute_error(y_ret_ev, pred_ret)), 2),
        "reg_rmse_pct": round(float(root_mean_squared_error(y_ret_ev, pred_ret)), 2),
        "reg_r2": round(float(r2_score(y_ret_ev, pred_ret)), 4),
        "reg_sign_accuracy": round(float(np.mean(np.sign(pred_ret) == np.sign(y_ret_ev))), 4),
        "reg_eval_quantiles_pct": {str(k): round(float(v), 2) for k, v in y_ret_ev.quantile([0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0]).items()},
        "reg_naive_baselines": naive_baselines,
        "reg_top5_abs_errors": top5_outliers,
    }


def main():
    cands = eval_candidates_vs_baselines()
    prod = eval_production_universe_oos()
    out = {"candidate_baselines_and_cis": cands, "production_full_universe_oos": prod}
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
