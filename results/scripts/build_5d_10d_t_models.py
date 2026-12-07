import hashlib
import json
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, r"c:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-")
from investopak_fusion_research.preprocessor import StrictTrainPreprocessor
from investopak_fusion_research.train_purged_v3_models import (
    DATA_DIR,
    PROD_MODELS_DIR,
    TECH_FEATS,
    apply_temp,
    eval_all,
    fit_temperature,
)

panel = pd.read_parquet(DATA_DIR / "track_a_technical_panel.parquet")
if "symbol" not in panel.columns:
    for cc in ("effective_ticker", "canonical_ticker", "ticker"):
        if cc in panel.columns:
            panel.rename(columns={cc: "symbol"}, inplace=True)
            break
panel["trading_date"] = pd.to_datetime(panel["trading_date"])
panel = panel.sort_values(["symbol", "trading_date"]).reset_index(drop=True)
panel["yr"] = panel["trading_date"].dt.year

all_dates = sorted(panel["trading_date"].unique())
d2023 = [d for d in all_dates if d.year == 2023]
d2024 = [d for d in all_dates if d.year == 2024]

results = {}
for h, model_id, fname in [
    (5, "V3_H5_PURGED_T", "candidate_5d_t.joblib"),
    (10, "V3_H10_PURGED_T", "candidate_10d_t.joblib"),
]:
    panel[f"fwd_{h}d"] = panel.groupby("symbol")["close"].shift(-h) / panel["close"] - 1.0
    panel[f"end_{h}d"] = panel.groupby("symbol")["trading_date"].shift(-h)
    sub = panel.dropna(subset=[f"fwd_{h}d", f"end_{h}d"]).copy()
    r = sub[f"fwd_{h}d"].to_numpy()
    thr = 0.02 if h == 5 else 0.025
    sub["y"] = np.where(r > thr, 2, np.where(r < -thr, 0, 1))

    tr = sub[(sub["yr"] <= 2023) & (~sub["trading_date"].isin(set(d2023[-h:]))) & (sub[f"end_{h}d"] < pd.Timestamp("2024-01-01"))]
    cal = sub[(sub["yr"] == 2024) & (~sub["trading_date"].isin(set(d2024[-h:]))) & (sub[f"end_{h}d"] < pd.Timestamp("2025-01-01"))]
    ev = sub[(sub["yr"] >= 2025) & (sub["trading_date"] <= pd.Timestamp("2026-10-01"))]

    prep = StrictTrainPreprocessor(TECH_FEATS).fit(tr[TECH_FEATS])
    X_tr, X_cal, X_ev = prep.transform(tr[TECH_FEATS]), prep.transform(cal[TECH_FEATS]), prep.transform(ev[TECH_FEATS])

    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=6, random_state=42)
    clf.fit(X_tr, tr["y"].to_numpy())

    temp = fit_temperature(np.log(np.clip(clf.predict_proba(X_cal), 1e-12, 1.0)), cal["y"].to_numpy())
    p_ev_cal = apply_temp(clf.predict_proba(X_ev), temp)
    metrics_cal = eval_all(ev["y"].to_numpy(), p_ev_cal, 3)

    bundle = {
        "model": clf,
        "preprocessor": prep,
        "feature_cols": list(TECH_FEATS),
        "classes": ["Bearish", "Neutral", "Bullish"],
        "class_indices": [0, 1, 2],
        "temperature": float(temp),
        "horizon_days": h,
        "model_id": model_id,
        "modality": "T (Technical Only)",
        "trained_date": f"data_through_{panel['trading_date'].max().date()}",
        "train_period": "<=2023-12-31 (purged)",
        "calib_period": "2024 (purged OOS)",
    }

    out_path = PROD_MODELS_DIR / fname
    joblib.dump(bundle, out_path)
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    results[f"{h}d"] = {"file": fname, "sha256": sha, "temp": round(float(temp), 4), "metrics": metrics_cal}
    print(f"Saved {fname}: feats={len(TECH_FEATS)}, T_oos={temp:.4f}, Acc={metrics_cal['accuracy']}, ECE={metrics_cal['ece']}, sha={sha[:12]}...")

print(json.dumps(results, indent=2))
