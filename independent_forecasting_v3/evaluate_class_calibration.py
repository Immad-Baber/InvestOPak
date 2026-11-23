"""Fit class intercepts on early out-of-fold predictions and evaluate later dates."""
from pathlib import Path

import numpy as np
import pandas as pd


def adjust(probabilities, weights):
    scores = probabilities * weights
    return scores / scores.sum(axis=1, keepdims=True)


def evaluate():
    path = Path(__file__).resolve().parent / "artifacts/oof_preds_model_4_full_plus_hmm.parquet"
    frame = pd.read_parquet(path).sort_values("trading_date")
    dates = frame.trading_date.unique()
    boundary = len(dates) // 2
    train = frame.trading_date < dates[boundary - 20]
    test = frame.trading_date >= dates[boundary]
    probs = frame[["p_bearish", "p_sideways", "p_bullish"]].to_numpy()
    labels = frame.y_true.to_numpy(dtype=int)
    prior = np.bincount(labels[train], minlength=3) / train.sum()
    weights = np.ones(3)
    for _ in range(100):
        weights *= prior / adjust(probs[train], weights).mean(axis=0)
    truth = labels[test]
    print("Test period", dates[boundary], dates[-1], "rows", len(truth))
    for name, scores in [("original", probs[test]), ("calibrated", adjust(probs[test], weights)),
                         ("prior", np.broadcast_to(prior, probs[test].shape))]:
        pred = scores.argmax(axis=1)
        print(name, "accuracy", np.mean(pred == truth), "recall by class",
              [round(np.mean(pred[truth == c] == c), 4) for c in range(3)])


if __name__ == "__main__":
    evaluate()
