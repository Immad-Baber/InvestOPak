"""
Apply domain filter + confidence threshold to full corpus
AND prepare a 300-article PSX fine-tuning training label sheet.

Improvements implemented:
1. Domain filter: keep only articles with scope != OTHER OR tickers linked OR PSX-relevant sectors
2. Confidence threshold: flag predictions below 0.75 as UNCERTAIN
3. Re-export cleaned company_sentiment tables with filtered predictions
4. Sample 300 new articles for fine-tuning (excluding the 250 holdout IDs)
"""

from __future__ import annotations
import json
from pathlib import Path
import pandas as pd
import numpy as np

MODULE_ROOT = Path(__file__).resolve().parent
ARTIFACTS = MODULE_ROOT / "artifacts"
PROCESSED = ARTIFACTS / "processed_data"
LABELS = ARTIFACTS / "labels"
REPORTS = ARTIFACTS / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

PARQUET = PROCESSED / "processed_articles.parquet"
HOLDOUT_IDS_JSON = LABELS / "eval_v101_holdout_article_ids.json"
AI_LABELS_CSV = LABELS / "psx_250_ai_headline_labels.csv"

CONFIDENCE_THRESHOLD = 0.75
PSX_RELEVANT_SECTORS = {
    "COMMERCIAL BANKS", "OIL & GAS EXPLORATION COMPANIES", "CEMENT", "FERTILIZER",
    "POWER GENERATION & DISTRIBUTION", "TECHNOLOGY & COMMUNICATION", "TEXTILE COMPOSITE",
    "INSURANCE", "PHARMACEUTICALS", "AUTOMOBILE ASSEMBLER", "FOOD & PERSONAL CARE PRODUCTS",
    "Chemical", "CHEMICALS", "Oil & Gas Exploration & Marketing", "Gold & Forex / Macro",
    "Commercial Banks", "Fertilizer", "Cement", "REFINERY",
    "INV. BANKS / INV. COS. / SECURITIES COS.", "Transport", "Miscellaneous",
    "Paper, Board & Packaging", "MISCELLANEOUS"
}


def main():
    print("Loading processed_articles.parquet ...")
    df = pd.read_parquet(PARQUET)
    total = len(df)
    print(f"  Total canonical articles: {total:,}")

    # --- 1. DOMAIN FILTER ---
    has_ticker = df["tickers_pipe"].astype(str).str.strip().ne("")
    is_psx_scope = df["scope"].isin(["MARKET_WIDE", "SECTOR_WIDE", "COMPANY_SPECIFIC"])
    has_psx_sector = df["sectors_pipe"].astype(str).str.split("|").apply(
        lambda parts: any(p.strip() in PSX_RELEVANT_SECTORS for p in parts)
    )
    domain_mask = has_ticker | is_psx_scope | has_psx_sector
    df["is_psx_domain_relevant"] = domain_mask

    n_relevant = int(domain_mask.sum())
    n_filtered = total - n_relevant
    print(f"  PSX-domain-relevant articles: {n_relevant:,} ({n_relevant/total*100:.1f}%)")
    print(f"  Filtered out as off-domain:   {n_filtered:,} ({n_filtered/total*100:.1f}%)")

    # --- 2. CONFIDENCE THRESHOLD ---
    df["prediction_grade"] = "HIGH_CONF"
    df.loc[df["sentiment_confidence"] < CONFIDENCE_THRESHOLD, "prediction_grade"] = "LOW_CONF"
    df.loc[~domain_mask, "prediction_grade"] = "OFF_DOMAIN"
    df["sentiment_filtered"] = df["sentiment"]
    df.loc[df["prediction_grade"].isin(["LOW_CONF", "OFF_DOMAIN"]), "sentiment_filtered"] = "UNCERTAIN"

    grade_counts = df["prediction_grade"].value_counts().to_dict()
    print(f"\n  Prediction grade breakdown: {grade_counts}")

    trusted = df[df["prediction_grade"] == "HIGH_CONF"]
    print(f"  HIGH_CONF trusted predictions: {len(trusted):,}")
    print(f"  Sentiment (trusted only): {dict(trusted['sentiment'].value_counts())}")

    # --- 3. RE-EXPORT filtered unified corpus ---
    out_filtered = PROCESSED / "unified_news_corpus_filtered.csv"
    export_cols = [
        "article_id", "publication_timestamp", "publication_date", "source",
        "language", "text_coverage", "clean_headline", "scope",
        "tickers_pipe", "sectors_pipe",
        "sentiment", "sentiment_confidence", "prediction_grade", "sentiment_filtered",
        "prob_positive", "prob_negative", "prob_neutral",
        "event_types_pipe", "original_url",
        "is_psx_domain_relevant",
    ]
    df[export_cols].to_csv(out_filtered, index=False, encoding="utf-8")
    print(f"\n  Exported filtered corpus: {out_filtered}")

    # --- 4. REBUILD company_sentiment_daily_pit with filtered predictions ---
    # Load existing PIT table and join with filtered sentiments
    pit = pd.read_csv(PROCESSED / "company_sentiment_daily_pit.csv")

    # Map article-level filtered sentiments back
    art_sent_map = dict(zip(df["article_id"].astype(str), df["sentiment_filtered"].astype(str)))
    art_conf_map = dict(zip(df["article_id"].astype(str), df["sentiment_confidence"].astype(float)))

    print(f"  PIT rows before: {len(pit):,}")
    # Tag each PIT row's supporting articles with how many are HIGH_CONF PSX-relevant
    def count_trusted(ids_str):
        if not isinstance(ids_str, str) or not ids_str.strip():
            return 0
        ids = [i.strip() for i in ids_str.split("|") if i.strip()]
        return sum(1 for i in ids if art_sent_map.get(i, "UNCERTAIN") != "UNCERTAIN")

    pit["trusted_article_count_30d"] = pit["supporting_article_ids_30d"].apply(count_trusted)
    pit.to_csv(PROCESSED / "company_sentiment_daily_pit_filtered.csv", index=False, encoding="utf-8")
    print(f"  Exported filtered PIT: company_sentiment_daily_pit_filtered.csv")

    # --- 5. PREPARE 300-ARTICLE FINE-TUNING TRAINING SHEET ---
    holdout_ids = set()
    if HOLDOUT_IDS_JSON.exists():
        with HOLDOUT_IDS_JSON.open() as f:
            # The lock file is a dict {"purpose", "module0_version", "sample_size", "article_ids"}.
            # set(dict) returned only those 4 KEYS, so no test article was excluded and 10
            # holdout articles leaked into the old training sheet.
            holdout_ids = set(json.load(f)["article_ids"])
    if len(holdout_ids) != 250:
        raise SystemExit(f"Expected 250 holdout IDs, got {len(holdout_ids)}; refusing to build a leaky sheet")
    print(f"\n  Holdout IDs locked out of training: {len(holdout_ids)}")

    # Pool: PSX-domain-relevant, not in holdout. NOT filtered on model confidence:
    # a test set of only confident predictions would hide exactly the hard cases.
    pool = df[
        (df["is_psx_domain_relevant"]) &
        (~df["article_id"].isin(holdout_ids))
    ].copy()
    print(f"  Eligible pool for training labeling: {len(pool):,}")

    # FIX: the old sheet took FinBERT's 100 MOST CONFIDENT predictions per class. Those are
    # the easiest articles, so a model scored on them looks far better than it is, and
    # copying the AI label into the human column made it useless as ground truth.
    # Now: a plain random sample, no model label shown (blind), human column left empty.
    pool = pool.drop_duplicates("syndication_cluster_id")  # one article per syndication cluster
    training_sample = pool.sample(n=min(300, len(pool)), random_state=42)

    training_sheet = training_sample[[
        "article_id", "publication_timestamp", "source", "text_coverage",
        "clean_headline", "tickers_pipe", "sectors_pipe",
    ]].copy()
    training_sheet.rename(columns={
        "clean_headline": "headline",
        "tickers_pipe": "detected_tickers",
        "sectors_pipe": "detected_sectors",
    }, inplace=True)
    training_sheet["human_verified_label"] = ""   # POSITIVE / NEGATIVE / NEUTRAL, filled by a person
    training_sheet["is_human_verified"] = False   # set TRUE only after a person has labelled the row
    training_sheet["annotator_notes"] = ""

    out_training = LABELS / "psx_fresh_test_300_labeling_sheet.csv"
    if out_training.exists() and pd.read_csv(out_training)["human_verified_label"].notna().any():
        raise SystemExit(f"{out_training.name} already contains human labels; refusing to overwrite it")
    training_sheet.to_csv(out_training, index=False, encoding="utf-8")
    print(f"  Exported blind 300-article labelling sheet: {out_training}")

    # --- 6. SUMMARY REPORT ---
    summary = {
        "domain_filter": {
            "total_articles": total,
            "psx_relevant": n_relevant,
            "off_domain_filtered": n_filtered,
            "psx_relevance_pct": round(n_relevant/total*100, 2),
        },
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "prediction_grades": grade_counts,
        "trusted_high_conf_predictions": len(trusted),
        "trusted_sentiment_distribution": dict(trusted["sentiment"].value_counts()),
        "training_sheet": {
            "path": str(out_training),
            "rows": len(training_sheet),
            "sampling": "random (seed 42), one article per syndication cluster, holdout excluded, no model label shown",
            "note": "Human must fill 'human_verified_label' with POSITIVE / NEGATIVE / NEUTRAL and set is_human_verified=TRUE"
        }
    }
    def _to_native(obj):
        if isinstance(obj, dict):
            return {k: _to_native(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_to_native(i) for i in obj]
        if hasattr(obj, "item"):  # numpy scalar
            return obj.item()
        return obj

    (REPORTS / "accuracy_improvement_summary.json").write_text(
        json.dumps(_to_native(summary), indent=2), encoding="utf-8"
    )
    print("\n=== DONE ===")
    print(json.dumps(_to_native(summary), indent=2))


if __name__ == "__main__":
    main()
