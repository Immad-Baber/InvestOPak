"""Evaluate equal-weight class decisions on chronological out-of-fold predictions."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report

def evaluate():
    path = Path(__file__).resolve().parent / "artifacts/oof_preds_model_4_full_plus_hmm.parquet"
    frame = pd.read_parquet(path).sort_values("trading_date")
    dates = frame.trading_date.unique()
    split = len(dates) // 2
    train = frame.trading_date < dates[split - 20]
    test = frame.trading_date >= dates[split]
    p = frame[["p_bearish", "p_sideways", "p_bullish"]]
    # Same-session breadth is available once all closing predictions are computed.
    market = p.groupby(frame.trading_date).transform("mean").add_suffix("_market")
    x = pd.concat([p, market], axis=1)
    model = LogisticRegression(class_weight="balanced", max_iter=1000)
    model.fit(x[train], frame.y_true[train])
    for name, pred in [("Original", p[test].to_numpy().argmax(axis=1)),
                       ("Balanced", model.predict(x[test]))]:
        print(name, classification_report(frame.y_true[test], pred, digits=4))

if __name__ == "__main__":
    evaluate()
