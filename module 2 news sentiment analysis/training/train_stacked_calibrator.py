"""Train and honestly evaluate the stacked FinBERT + lexicon calibrator.

Run from inside the Module 2 folder:

    python -m training.train_stacked_calibrator
    python -m training.train_stacked_calibrator --test-labels artifacts/labels/psx_fresh_test_labels.csv

EVALUATION PROTOCOL (say this to examiners)
-------------------------------------------
1. The 250 human-labelled articles become the TRAINING/DEVELOPMENT set.
   Their accuracy is reported with repeated stratified 5-fold cross-validation:
   every score comes from articles the model did not see while fitting.
2. The FINAL number is reported once, on a fresh, randomly sampled, human-labelled
   test set that was never used for any decision (`--test-labels`).
   Until that file exists, the cross-validated number is labelled as an estimate.

Inputs (all local files, no API):
  artifacts/processed_data/processed_articles.parquet   FinBERT probabilities per article
  artifacts/labels/eval_v101_adjudication_master.csv     human labels (is_human_verified=True)
Outputs:
  artifacts/models/stacked_calibrator_v1.joblib
  artifacts/metrics/stacked_calibrator_results.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from sentiment.lexicon_baseline import LexiconSentimentModel  # noqa: E402
from sentiment.stacked_calibrator import CLASSES, StackedSentimentCalibrator, build_features  # noqa: E402

ARTIFACTS = MODULE_ROOT / "artifacts"
PROCESSED_PARQUET = ARTIFACTS / "processed_data" / "processed_articles.parquet"
DEV_LABELS = ARTIFACTS / "labels" / "eval_v101_adjudication_master.csv"
MODEL_PATH = ARTIFACTS / "models" / "stacked_calibrator_v1.joblib"
RESULTS_PATH = ARTIFACTS / "metrics" / "stacked_calibrator_results.json"

SEED = 42
N_SPLITS = 5
N_REPEATS = 10


PROCESSED_JSONL = ARTIFACTS / "processed_data" / "processed_articles.jsonl"
STACK_TAG = "+stacked"


def _raw_finbert_lookup(ids: set) -> Dict[str, Dict]:
    """RAW FinBERT probabilities for the given article IDs.

    Read from processed_articles.jsonl, the source of truth: after run_stacked_rescore.py every
    record keeps `finbert_raw_probabilities`. Records that were calibrated without keeping raw
    values (live-ingested articles) are skipped, so the calibrator is never trained or evaluated
    on its own output. Falls back to the parquet only if the JSONL does not exist.
    """
    found: Dict[str, Dict] = {}
    if PROCESSED_JSONL.exists():
        with PROCESSED_JSONL.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("article_id") not in ids:
                    continue
                raw = r.get("finbert_raw_probabilities")
                version = str(r.get("model_version", ""))
                if raw is None and version.startswith("finbert") and STACK_TAG not in version:
                    raw = r.get("sentiment_probabilities")  # never calibrated: these ARE raw scores
                if raw:
                    found[r["article_id"]] = {"probs": raw, "clean_headline": r.get("clean_headline", ""),
                                              "text_coverage": r.get("text_coverage", "HEADLINE_ONLY")}
        return found
    preds = pd.read_parquet(PROCESSED_PARQUET)
    cols = ("finbert_raw_prob_positive", "finbert_raw_prob_negative", "finbert_raw_prob_neutral")
    if not set(cols) <= set(preds.columns):
        if "model_version" in preds.columns and preds["model_version"].astype(str).str.contains(STACK_TAG, regex=False).any():
            raise SystemExit("processed_articles.parquet holds CALIBRATED scores and no raw FinBERT columns. "
                             "Run `py run_stacked_rescore.py` first (it restores the raw columns).")
        cols = ("prob_positive", "prob_negative", "prob_neutral")
    for r in preds[preds["article_id"].isin(ids)].itertuples():
        found[r.article_id] = {"probs": dict(zip(CLASSES, (getattr(r, c) for c in cols))),
                               "clean_headline": r.clean_headline, "text_coverage": r.text_coverage}
    return found


def _score_missing_with_finbert(texts: List[str]) -> Optional[List[Dict[str, float]]]:
    """Score articles that are not in the corpus (e.g. rotated out of the live-news cache)."""
    try:
        from config.settings import get_settings
        from sentiment.finbert_model import FinBERTModel

        s = get_settings()
        model = FinBERTModel(model_id=s.finbert_model_id, model_version=s.finbert_model_version,
                             max_length=s.max_seq_length)
        return [p.probabilities for p in model.predict_batch(texts, batch_size=16)]
    except Exception as exc:  # no model available: those rows are left out and reported
        print(f"  (could not run FinBERT for articles missing from the corpus: {exc})")
        return None


def _load_labelled(labels_path: Path, label_col_candidates: List[str]) -> pd.DataFrame:
    """Human labels + RAW FinBERT probabilities for every labelled article."""
    labels = pd.read_csv(labels_path)
    if "is_human_verified" not in labels.columns:
        raise ValueError(f"{labels_path.name}: missing is_human_verified column")
    verified = labels["is_human_verified"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    labels = labels[verified].copy()

    label_col = next((c for c in label_col_candidates if c in labels.columns), None)
    if label_col is None:
        raise ValueError(f"{labels_path.name}: none of {label_col_candidates} found")
    labels["gold"] = labels[label_col].astype(str).str.strip().str.upper()
    labels = labels[labels["gold"].isin(CLASSES)].reset_index(drop=True)
    text_col = "text_for_annotation" if "text_for_annotation" in labels.columns else "headline"
    labels["model_text"] = labels[text_col].fillna(labels.get("headline", "")).astype(str)

    lookup = _raw_finbert_lookup(set(labels["article_id"]))
    missing = [i for i, a in enumerate(labels["article_id"]) if a not in lookup]
    if missing:
        print(f"  {len(missing)} labelled articles are not in the corpus; scoring them directly with FinBERT")
        probs = _score_missing_with_finbert(labels.loc[missing, "model_text"].tolist())
        if probs is not None:
            for i, p in zip(missing, probs):
                cov = labels.at[i, "text_coverage"] if "text_coverage" in labels.columns else "HEADLINE_ONLY"
                lookup[labels.at[i, "article_id"]] = {"probs": p, "clean_headline": labels.at[i, "model_text"],
                                                      "text_coverage": cov}
    keep = labels["article_id"].isin(lookup.keys())
    if (~keep).sum():
        print(f"  WARNING: {(~keep).sum()} labelled articles left out (no FinBERT scores available)")
    df = labels[keep].reset_index(drop=True)
    if df.empty:
        raise ValueError(f"No rows of {labels_path.name} could be scored")
    df["clean_headline"] = [lookup[a]["clean_headline"] for a in df["article_id"]]
    df["text_coverage"] = [lookup[a]["text_coverage"] for a in df["article_id"]]
    for c, col in zip(CLASSES, ("prob_positive", "prob_negative", "prob_neutral")):
        df[col] = [float(lookup[a]["probs"][c]) for a in df["article_id"]]
    return df


def _features(df: pd.DataFrame) -> np.ndarray:
    fb = [
        {"POSITIVE": r.prob_positive, "NEGATIVE": r.prob_negative, "NEUTRAL": r.prob_neutral}
        for r in df.itertuples()
    ]
    lex = LexiconSentimentModel().predict_batch(
        list(df["model_text"]), ["en"] * len(df), list(df["text_coverage"].fillna("HEADLINE_ONLY"))
    )
    return build_features(fb, [p.probabilities for p in lex])


def _scores(y_true, y_pred) -> Dict[str, object]:
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", labels=CLASSES)), 4),
        "per_class_f1": dict(
            zip(CLASSES, [round(float(v), 4) for v in f1_score(y_true, y_pred, average=None, labels=CLASSES)])
        ),
        "confusion_matrix_rows_true_cols_pred": {
            "labels": CLASSES,
            "matrix": confusion_matrix(y_true, y_pred, labels=CLASSES).tolist(),
        },
    }


def event_groups(df: pd.DataFrame) -> np.ndarray:
    """One group per news EVENT. Syndicated copies of a story (same syndication_cluster_id, or same
    day + same opening words) share a group so they can never be on both sides of a CV split;
    otherwise the calibrator is scored on near-copies of its own training rows (leakage)."""
    import re
    if "event_id" in df.columns and df["event_id"].astype(str).str.len().gt(0).all():
        return df["event_id"].astype(str).to_numpy()
    if "syndication_cluster_id" in df.columns:
        cl = df["syndication_cluster_id"].astype(str)
    else:
        cl = pd.Series([""] * len(df), index=df.index)
    date = (df["publication_timestamp"].astype(str).str[:10] if "publication_timestamp" in df.columns
            else pd.Series([""] * len(df), index=df.index))
    words = df.get("headline", df["model_text"]).astype(str).map(
        lambda h: " ".join([w for w in re.sub(r"[^a-z0-9 ]", " ", h.lower()).split() if len(w) > 2][:6]))
    fallback = date + "|" + words
    return np.where(cl.str.len().gt(0) & ~cl.isin(["nan", "None"]), "C:" + cl, "H:" + fallback)


def cross_validate(X: np.ndarray, y: np.ndarray, groups: Optional[np.ndarray] = None,
                   dates: Optional[pd.Series] = None) -> Dict[str, object]:
    """Event-grouped CV (StratifiedGroupKFold, repeated with different shuffles) plus a
    chronological holdout: fit on the oldest 80% of events, score the newest 20%."""
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedGroupKFold

    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    finbert_pred = np.array(CLASSES)[np.argmax(X[:, :3], axis=1)]  # raw FinBERT argmax
    acc_fb, acc_st, f1_fb, f1_st = [], [], [], []
    n_splits = min(N_SPLITS, len(np.unique(groups)))
    for rep in range(N_REPEATS):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED + rep)
        for tr, te in cv.split(X, y, groups):
            assert not set(groups[tr]) & set(groups[te])          # no event on both sides
            model = StackedSentimentCalibrator(random_state=SEED).fit(X[tr], y[tr])
            pred = np.array(model.predict(X[te]))
            acc_st.append(accuracy_score(y[te], pred))
            f1_st.append(f1_score(y[te], pred, average="macro"))
            acc_fb.append(accuracy_score(y[te], finbert_pred[te]))
            f1_fb.append(f1_score(y[te], finbert_pred[te], average="macro"))

    def summary(a):
        return {"mean": round(float(np.mean(a)), 4), "std": round(float(np.std(a)), 4)}

    out: Dict[str, object] = {
        "protocol": f"StratifiedGroupKFold by news event (n_splits={n_splits}, {N_REPEATS} shuffles, seed={SEED})",
        "n_events": int(len(np.unique(groups))),
        "finbert_raw": {"accuracy": summary(acc_fb), "macro_f1": summary(f1_fb)},
        "stacked_calibrator": {"accuracy": summary(acc_st), "macro_f1": summary(f1_st)},
    }
    if dates is not None:
        d = pd.to_datetime(pd.Series(dates).astype(str).str[:10], errors="coerce")
        first = pd.Series(d.to_numpy()).groupby(groups).transform("min")      # event date
        cut = first.quantile(0.8)
        tr, te = np.flatnonzero(first <= cut), np.flatnonzero(first > cut)
        if len(te) >= 20 and len(np.unique(y[tr])) == len(CLASSES):
            model = StackedSentimentCalibrator(random_state=SEED).fit(X[tr], y[tr])
            pred = np.array(model.predict(X[te]))
            out["chronological_holdout"] = {
                "train_until": str(pd.Timestamp(cut).date()), "n_train": int(len(tr)), "n_test": int(len(te)),
                "finbert_raw": _scores(y[te], finbert_pred[te]),
                "stacked_calibrator": _scores(y[te], pred)}
    return out


def main(test_labels: Optional[Path] = None) -> Dict[str, object]:
    dev = _load_labelled(DEV_LABELS, ["adjudicated_article_sentiment", "gold_label"])
    X, y = _features(dev), dev["gold"].to_numpy()
    print(f"Development set: {len(dev)} human-verified articles {dict(pd.Series(y).value_counts())}")

    cv = cross_validate(X, y, event_groups(dev), dev.get("publication_timestamp"))
    print(
        f"  FinBERT raw  CV accuracy {cv['finbert_raw']['accuracy']['mean']:.3f}"
        f" (+/- {cv['finbert_raw']['accuracy']['std']:.3f})"
    )
    print(
        f"  Stacked      CV accuracy {cv['stacked_calibrator']['accuracy']['mean']:.3f}"
        f" (+/- {cv['stacked_calibrator']['accuracy']['std']:.3f})"
    )

    final = StackedSentimentCalibrator(random_state=SEED).fit(X, y)
    final.save(MODEL_PATH)
    print(f"  Saved fitted model -> {MODEL_PATH}")

    results: Dict[str, object] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": str(MODEL_PATH.relative_to(MODULE_ROOT)),
        "features": "log FinBERT P(POS,NEG,NEU) + lexicon P(POS,NEG,NEU)",
        "development_set": {"file": DEV_LABELS.name, "n": int(len(dev))},
        "cross_validation_on_development_set": cv,
        "final_test": "NOT RUN: pass --test-labels <fresh human-labelled CSV> to report the final number",
    }

    if test_labels is not None:
        test = _load_labelled(Path(test_labels), ["human_verified_label", "adjudicated_article_sentiment", "gold_label"])
        overlap = set(test["article_id"]) & set(dev["article_id"])
        if overlap:
            raise ValueError(f"{len(overlap)} test articles are also in the development set; refusing to score")
        Xt, yt = _features(test), test["gold"].to_numpy()
        fb_pred = np.array(CLASSES)[np.argmax(Xt[:, :3], axis=1)]
        results["final_test"] = {
            "file": Path(test_labels).name,
            "n": int(len(test)),
            "finbert_raw": _scores(yt, fb_pred),
            "stacked_calibrator": _scores(yt, final.predict(Xt)),
        }
        print(f"  FINAL TEST (n={len(test)}): FinBERT {results['final_test']['finbert_raw']['accuracy']:.3f}"
              f" -> stacked {results['final_test']['stacked_calibrator']['accuracy']:.3f}")

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"  Wrote {RESULTS_PATH}")
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Train/evaluate the stacked FinBERT+lexicon calibrator")
    ap.add_argument("--test-labels", type=Path, default=None, help="Fresh human-labelled test CSV")
    args = ap.parse_args()
    main(args.test_labels)
