"""Re-score every already-processed article with the stacked calibrator, WITHOUT re-running FinBERT.

Run from inside the Module 2 folder, after `python -m training.train_stacked_calibrator`:

    python run_stacked_rescore.py

WHY: FinBERT's raw probabilities for all ~40k articles are already stored in
artifacts/processed_data/processed_articles.jsonl. The calibrator only needs those
probabilities plus the lexicon score of the headline, so rescoring takes seconds
instead of hours of CPU inference.

SAFETY:
  * A backup of the JSONL is written first (processed_articles.pre_stacked_backup.jsonl).
  * FinBERT's raw probabilities are preserved in `finbert_raw_probabilities` so the
    calibrator is never retrained on its own outputs.
  * Running the script twice gives the same result (it always starts from the raw values).

LIMITATION (state it in the report): the stored record has no full body text, so the
lexicon feature uses the cleaned headline. 99.4% of the corpus is HEADLINE_ONLY, so
this affects about 0.6% of articles. Per-company window sentiments are NOT re-scored
here; they are re-scored the next time `run_pipeline.py` processes the article.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pandas as pd

MODULE_ROOT = Path(__file__).resolve().parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from config.settings import get_settings  # noqa: E402
from sentiment.inference import STACKED_CALIBRATOR_FILENAME  # noqa: E402
from sentiment.lexicon_baseline import LexiconSentimentModel  # noqa: E402
from sentiment.stacked_calibrator import CLASSES, StackedSentimentCalibrator, build_features  # noqa: E402

STACK_TAG = "+stacked_v1"


def main() -> None:
    settings = get_settings()
    jsonl = settings.processed_data_dir / "processed_articles.jsonl"
    parquet = settings.processed_data_dir / "processed_articles.parquet"
    model = StackedSentimentCalibrator.load(settings.models_dir / STACKED_CALIBRATOR_FILENAME)
    if model is None:
        raise SystemExit("No trained calibrator found. Run: python -m training.train_stacked_calibrator")
    if not jsonl.exists():
        raise SystemExit(f"Missing {jsonl}. Run run_pipeline.py first.")

    backup = jsonl.with_name("processed_articles.pre_stacked_backup.jsonl")
    if not backup.exists():  # never overwrite the original backup on a second run
        shutil.copy2(jsonl, backup)
        print(f"Backup written: {backup}")

    records = [json.loads(line) for line in jsonl.open("r", encoding="utf-8", errors="ignore") if line.strip()]

    # Always start from FinBERT's raw output so repeated runs are identical.
    already_calibrated = 0
    for r in records:
        if "finbert_raw_probabilities" not in r and STACK_TAG in str(r.get("model_version", "")):
            # Scored live by the engine with the calibrator already applied; raw values were not
            # stored, so re-applying the calibrator would calibrate twice. Leave it unchanged.
            already_calibrated += 1
            continue
        if "finbert_raw_probabilities" not in r:
            r["finbert_raw_probabilities"] = dict(r["sentiment_probabilities"])
            r["finbert_raw_sentiment"] = r["sentiment"]
            r["finbert_raw_model_version"] = r.get("model_version", "")

    eligible = [
        r for r in records
        if "finbert_raw_probabilities" in r
        and r.get("language", "en") in ("en", "UNKNOWN") and str(r.get("finbert_raw_model_version", "")).startswith("finbert")
    ]
    lex = LexiconSentimentModel().predict_batch(
        [r.get("clean_headline") or "" for r in eligible],
        ["en"] * len(eligible),
        [r.get("text_coverage") or "HEADLINE_ONLY" for r in eligible],
    )
    X = build_features([r["finbert_raw_probabilities"] for r in eligible], [p.probabilities for p in lex])
    changed = 0
    for r, probs in zip(eligible, model.predict_proba(X)):
        new_label = max(probs, key=probs.get)
        changed += int(new_label != r["finbert_raw_sentiment"])
        r["sentiment"] = new_label
        r["sentiment_probabilities"] = probs
        r["sentiment_confidence"] = round(probs[new_label], 6)
        r["is_calibrated"] = True
        r["model_version"] = r["finbert_raw_model_version"].split(STACK_TAG)[0] + STACK_TAG

    tmp = jsonl.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(jsonl)

    # Same flat layout as batch/processor.py, plus the raw FinBERT columns.
    flat = []
    for r in records:
        raw = r.get("finbert_raw_probabilities") or {}
        flat.append({
            "article_id": r["article_id"],
            "publication_timestamp": r["publication_timestamp"],
            "publication_date": r["publication_date"],
            "source": r["source"],
            "original_url": r["original_url"],
            "language": r["language"],
            "clean_headline": r["clean_headline"],
            "text_coverage": r["text_coverage"],
            "syndication_cluster_id": r["syndication_cluster_id"],
            "is_canonical_in_cluster": r["is_canonical_in_cluster"],
            "scope": r["scope"],
            "tickers_pipe": "|".join(r.get("tickers") or []),
            "sectors_pipe": "|".join(r.get("sectors") or []),
            "sentiment": r["sentiment"],
            "prob_positive": r["sentiment_probabilities"]["POSITIVE"],
            "prob_negative": r["sentiment_probabilities"]["NEGATIVE"],
            "prob_neutral": r["sentiment_probabilities"]["NEUTRAL"],
            "sentiment_confidence": r["sentiment_confidence"],
            "finbert_raw_sentiment": r.get("finbert_raw_sentiment"),
            "finbert_raw_prob_positive": raw.get("POSITIVE"),
            "finbert_raw_prob_negative": raw.get("NEGATIVE"),
            "finbert_raw_prob_neutral": raw.get("NEUTRAL"),
            "event_types_pipe": "|".join(r.get("event_types") or []),
            "model_version": r["model_version"],
            "inference_timestamp": r["inference_timestamp"],
        })
    df = pd.DataFrame(flat)
    df.to_parquet(parquet, index=False)

    print(f"Re-scored {len(eligible):,} of {len(records):,} articles; label changed for {changed:,}."
          f" ({already_calibrated:,} live articles were already calibrated and left unchanged.)")
    print("New label distribution:", df["sentiment"].value_counts().reindex(CLASSES).to_dict())
    print("Next: re-run the PIT feature export (run_v101_postprocess.py) so daily features use the new labels.")


if __name__ == "__main__":
    main()
