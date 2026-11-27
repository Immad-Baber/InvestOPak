import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error

backend_dir = Path("PSX-prototype-/InvestOPak")
sys.path.insert(0, str(backend_dir))

from backend.dataset_builder import build_universe_dataset, get_experiment_data

# 1. Load Taha's production pickle
model_file = Path("PSX-prototype-/InvestOPak/backend/models/investopak_production_models.pkl")
with open(model_file, "rb") as f:
    bundle = pickle.load(f)

clf = bundle["classifier"]
reg = bundle["regressor"]
features = bundle["feature_cols"]
symbols = bundle["symbols"]
trained_at = bundle["trained_at"]
samples = bundle["total_training_samples"]

print("=== TAHA'S PRODUCTION MODEL BUNDLE ===")
print("File:", model_file)
print("Trained At:", trained_at)
print("Symbols Trained On:", symbols)
print("Features Count:", len(features))
print("Total Training Samples Recorded:", samples)
print("Classifier Type:", type(clf))
print("Regressor Type:", type(reg))

# 2. Build the exact dataset Taha used for these 4 symbols
print("\nBuilding dataset for symbols:", symbols)
df = build_universe_dataset(symbols, horizon=20, allow_synthetic=False, require_fundamentals=True)
print("Total rows in dataset:", len(df))

X, y_ret, y_dir, fcols = get_experiment_data(df, experiment="C")
print("Features in X:", len(fcols))

# 3. Predict using Taha's model
X_eval = X[features]
pred_dir = clf.predict(X_eval)
prob_dir = clf.predict_proba(X_eval)
pred_ret = reg.predict(X_eval)

acc = accuracy_score(y_dir, pred_dir) * 100.0
bal_acc = balanced_accuracy_score(y_dir, pred_dir) * 100.0
f1 = f1_score(y_dir, pred_dir, average="macro")
mae = mean_absolute_error(y_ret, pred_ret)
sign_acc = np.mean(np.sign(pred_ret) == np.sign(y_ret)) * 100.0

print("\n=== EVALUATION RESULTS OF TAHA'S MODEL ===")
print(f"Overall Accuracy: {acc:.2f}%")
print(f"Balanced Accuracy: {bal_acc:.2f}%")
print(f"Macro F1 Score: {f1:.4f}")
print(f"Regression MAE: {mae:.2f}%")
print(f"Directional Hit Rate (Sign Accuracy): {sign_acc:.2f}%")

# Per class distribution
counts = pd.Series(y_dir).value_counts().to_dict()
pred_counts = pd.Series(pred_dir).value_counts().to_dict()
print("\nActual Class Counts (0=Bearish, 1=Sideways, 2=Bullish):", counts)
print("Predicted Class Counts:", pred_counts)
