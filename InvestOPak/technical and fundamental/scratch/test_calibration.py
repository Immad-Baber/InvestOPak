"""Evaluate probability calibration, Brier score, and ECE on validation/test splits."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss, accuracy_score, balanced_accuracy_score, f1_score
import xgboost as xgb

parquet_path = Path("PSX-prototype-/InvestOPak/module 1 technical and fundamental/data/processed/combined_universe_dataset.parquet")
df = pd.read_parquet(parquet_path)

train_df = df[df["date"] <= "2018-11-15"].copy()
val_df = df[(df["date"] > "2018-12-17") & (df["date"] <= "2022-10-06")].copy()
test_df = df[df["date"] >= "2022-11-04"].copy()

features = [c for c in df.columns if c.startswith("tech_") or c.startswith("fund_")]

# Train base classifier
clf_raw = xgb.XGBClassifier(
    n_estimators=150,
    max_depth=4,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.85,
    random_state=42
)
clf_raw.fit(train_df[features], train_df["future_direction"])

# Uncalibrated test predictions
p_raw_test = clf_raw.predict_proba(test_df[features])

# Calibrated using CalibratedClassifierCV on Validation fold (CV=prefit)
calibrator = CalibratedClassifierCV(estimator=clf_raw, method="sigmoid", cv="prefit")
calibrator.fit(val_df[features], val_df["future_direction"])
p_cal_test = calibrator.predict_proba(test_df[features])

def compute_multiclass_brier(y_true, y_prob):
    n_classes = y_prob.shape[1]
    y_true_onehot = np.zeros_like(y_prob)
    for i, label in enumerate(y_true):
        y_true_onehot[i, label] = 1.0
    return float(np.mean(np.sum((y_prob - y_true_onehot) ** 2, axis=1)))

def compute_ece(y_true, y_prob, n_bins=10):
    confidences = np.max(y_prob, axis=1)
    predictions = np.argmax(y_prob, axis=1)
    accuracies = (predictions == y_true)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bin_details = []

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if prop_in_bin > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin
            bin_details.append({
                "bin": f"{bin_lower:.1f}-{bin_upper:.1f}",
                "count": int(np.sum(in_bin)),
                "acc": round(float(accuracy_in_bin), 4),
                "conf": round(float(avg_confidence_in_bin), 4)
            })

    return round(float(ece), 4), bin_details

y_test = test_df["future_direction"].values

brier_raw = compute_multiclass_brier(y_test, p_raw_test)
brier_cal = compute_multiclass_brier(y_test, p_cal_test)

loss_raw = log_loss(y_test, p_raw_test)
loss_cal = log_loss(y_test, p_cal_test)

ece_raw, bins_raw = compute_ece(y_test, p_raw_test)
ece_cal, bins_cal = compute_ece(y_test, p_cal_test)

print("--- PROBABILITY CALIBRATION BENCHMARK (TEST SET) ---")
print(f"Uncalibrated: Log Loss={loss_raw:.4f}, Brier Score={brier_raw:.4f}, ECE={ece_raw:.4f}")
print(f"Calibrated:   Log Loss={loss_cal:.4f}, Brier Score={brier_cal:.4f}, ECE={ece_cal:.4f}")
print(f"\nDelta ECE: {ece_cal - ece_raw:+.4f} (Lower ECE = Better Calibration)")
print(f"Delta Brier: {brier_cal - brier_raw:+.4f} (Lower Brier = Better Calibration)")
