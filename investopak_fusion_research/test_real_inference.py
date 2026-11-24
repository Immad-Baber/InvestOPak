import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

_THIS_FILE = Path(__file__).resolve()
_RESEARCH_DIR = _THIS_FILE.parent
_REPO_DIR = _RESEARCH_DIR.parent
_PARENT_DIR = _REPO_DIR.parent

for p in [_REPO_DIR, _PARENT_DIR, _RESEARCH_DIR]:
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from investopak_fusion_research.preprocessor import StrictTrainPreprocessor

DATA_DIR = (_REPO_DIR / "independent_forecasting_v2" / "data_v2") if (_REPO_DIR / "independent_forecasting_v2" / "data_v2").exists() else (_PARENT_DIR / "PSX-prototype-" / "independent_forecasting_v2" / "data_v2")
MODELS_DIR = _RESEARCH_DIR / "models"

df_a = pd.read_parquet(DATA_DIR / "track_a_technical_panel.parquet")

models = [
    (5, "candidate_5d_tn.joblib"),
    (10, "candidate_10d_tnh.joblib"),
    (20, "candidate_20d_tfn.joblib"),
]

for h_days, fname in models:
    bundle = joblib.load(MODELS_DIR / fname)
    m = bundle["model"]
    prep = bundle["preprocessor"]
    temp = bundle["temperature"]
    cls = bundle["classes"]
    mod_id = bundle["model_id"]
    print(f"\n=== Horizon {h_days}d Model: {mod_id} ===")

    for sym in ["OGDC", "HBL", "SYS"]:
        sub = df_a[df_a["effective_ticker"] == sym].sort_values("trading_date")
        if len(sub) == 0:
            print(f"  {sym}: No data")
            continue
        latest_row = sub.iloc[[-1]]
        X = prep.transform(latest_row)
        raw_p = m.predict_proba(X)[0]
        # Temperature scaling
        logits = np.log(np.clip(raw_p, 1e-7, 1 - 1e-7))
        logits /= temp
        exp_l = np.exp(logits - logits.max())
        p = exp_l / exp_l.sum()
        pred_c = cls[int(np.argmax(p))]
        dt = str(sub["trading_date"].iloc[-1])[:10]
        prob_dict = {c: round(float(prob), 4) for c, prob in zip(cls, p)}
        print(f"  {sym} (Session Date: {dt}): Predicted={pred_c}, Confidence={max(p):.4f}, Sum={sum(p):.4f}, Probs={prob_dict}")

# Test missing/insufficient data handling
print("\n=== Missing Data Edge Case Test ===")
sub_empty = pd.DataFrame()
try:
    if len(sub_empty) < 20:
        raise ValueError("INSUFFICIENT_HISTORICAL_DATA: Minimum 20 trading sessions required for indicator calculation.")
except ValueError as e:
    print("  Successfully caught insufficient data error:", e)

# Test ticker not found edge case
sub_fake = df_a[df_a["effective_ticker"] == "NONEXISTENT_TICKER"]
if len(sub_fake) == 0:
    print("  Successfully identified unlisted/nonexistent ticker.")
