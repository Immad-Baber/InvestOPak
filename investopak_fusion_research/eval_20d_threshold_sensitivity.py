"""
20D Binary Classification Threshold Sensitivity Study (+-1%, +-2%, +-3%, +-4%, +-5% vs 0%).

Uses leakage-free 2024 purged validation for threshold comparison and reports 2025-2026 metrics.
Does NOT alter the production 20D target (> 0%).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from investopak_fusion_research.preprocessor import StrictTrainPreprocessor
from investopak_fusion_research.train_purged_v3_models import FUND_FEATS, NEWS_FEATS, TECH_FEATS, load_merged_panel

OUT_JSON = REPO_ROOT / "docs" / "reports" / "THRESHOLD_20D_SENSITIVITY.json"


def main() -> None:
    panel = load_merged_panel()
    panel["yr"] = panel["trading_date"].dt.year
    all_dates = sorted(panel["trading_date"].unique())
    purge_2023 = set([d for d in all_dates if d.year == 2023][-20:])
    purge_2024 = set([d for d in all_dates if d.year == 2024][-20:])

    feat_cols = TECH_FEATS + FUND_FEATS + NEWS_FEATS
    for mc in feat_cols:
        if mc not in panel.columns:
            panel[mc] = np.nan

    sub = panel.dropna(subset=["fwd_20d"]).copy()
    tr_base = sub[(sub["yr"] <= 2023) & (~sub["trading_date"].isin(purge_2023))]
    val_base = sub[(sub["yr"] == 2024) & (~sub["trading_date"].isin(purge_2024))]
    ev_base = sub[(sub["yr"] >= 2025) & (sub["trading_date"] <= "2026-10-01")]

    prep = StrictTrainPreprocessor(feat_cols)
    prep.fit(tr_base[feat_cols])
    X_val = prep.transform(val_base[feat_cols])
    X_ev = prep.transform(ev_base[feat_cols])

    results = []
    for thr_pct in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]:
        thr = thr_pct / 100.0
        # For >0% use all rows; for +-k% retain samples outside deadband [-thr, +thr] as clean Up (+k%) vs Down (-k%)
        if thr_pct == 0.0:
            tr_f, val_f, ev_f = tr_base, val_base, ev_base
            y_tr = (tr_f["fwd_20d"].to_numpy() > 0.0).astype(int)
            y_val = (val_f["fwd_20d"].to_numpy() > 0.0).astype(int)
            y_ev = (ev_f["fwd_20d"].to_numpy() > 0.0).astype(int)
            X_t, X_v, X_e = prep.transform(tr_f[feat_cols]), X_val, X_ev
        else:
            tr_mask = tr_base["fwd_20d"].abs() > thr
            val_mask = val_base["fwd_20d"].abs() > thr
            ev_mask = ev_base["fwd_20d"].abs() > thr
            tr_f = tr_base[tr_mask]
            val_f = val_base[val_mask]
            ev_f = ev_base[ev_mask]
            y_tr = (tr_f["fwd_20d"].to_numpy() > thr).astype(int)
            y_val = (val_f["fwd_20d"].to_numpy() > thr).astype(int)
            y_ev = (ev_f["fwd_20d"].to_numpy() > thr).astype(int)
            X_t = prep.transform(tr_f[feat_cols])
            X_v = prep.transform(val_f[feat_cols])
            X_e = prep.transform(ev_f[feat_cols])

        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_depth=6, random_state=42)
        clf.fit(X_t, y_tr)
        pv = clf.predict(X_v)
        pe = clf.predict(X_e)

        # Economic proxy: mean 20D return (%) when predicted Up
        up_rets = ev_f["fwd_20d"].to_numpy()[pe == 1] * 100.0
        row = {
            "threshold_pct": thr_pct,
            "retained_train_pct": round(len(tr_f) / max(len(tr_base), 1) * 100.0, 2),
            "retained_val_pct": round(len(val_f) / max(len(val_base), 1) * 100.0, 2),
            "retained_eval_pct": round(len(ev_f) / max(len(ev_base), 1) * 100.0, 2),
            "eval_up_share_pct": round(float(y_ev.mean() * 100.0), 2),
            "val_balanced_acc": round(float(balanced_accuracy_score(y_val, pv)), 4),
            "val_f1": round(float(f1_score(y_val, pv, zero_division=0)), 4),
            "eval_acc": round(float(accuracy_score(y_ev, pe)), 4),
            "eval_balanced_acc": round(float(balanced_accuracy_score(y_ev, pe)), 4),
            "eval_precision": round(float(precision_score(y_ev, pe, zero_division=0)), 4),
            "eval_recall": round(float(recall_score(y_ev, pe, zero_division=0)), 4),
            "eval_f1": round(float(f1_score(y_ev, pe, zero_division=0)), 4),
            "eval_pred_up_mean_ret_pct": round(float(np.mean(up_rets)) if len(up_rets) else 0.0, 2),
        }
        results.append(row)
        print(f"[thr=+-{thr_pct}%] val_bal={row['val_balanced_acc']} eval_bal={row['eval_balanced_acc']} retained={row['retained_eval_pct']}% mean_ret={row['eval_pred_up_mean_ret_pct']}%", flush=True)

    OUT_JSON.write_text(json.dumps({"threshold_sensitivity": results}, indent=2), encoding="utf-8")
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
