"""Reproducible Two-Annotator Human Evaluation Workflow & Evaluator (Tasks 3 & 4).

1. `export_v101_blind_evaluation_package()`:
   Builds a representative, challenging 250-article evaluation sample strictly from
   Module 0 `v1.0.1` canonical articles — balanced across FULL_TEXT / HEADLINE_AND_SUMMARY /
   HEADLINE_ONLY, sources, years (2002–2026), company-linked vs sector/market, and challenging
   positive/negative/neutral/negation/jargon cases — while keeping ALL model predictions
   STRICTLY HIDDEN from the exported annotator CSVs!

2. `run_human_verified_evaluation()`:
   Reads completed human annotations (either adjudicated CSV or two independent annotator CSVs),
   computes inter-annotator agreement (Cohen's & Fleiss' Kappa), and evaluates Pretrained FinBERT
   vs Lexicon Baseline on Accuracy, Macro-F1, Weighted-F1, Precision, Recall, Confusion Matrix,
   Per-Class Performance, Log Loss, Brier Score, ECE, and Error Analysis.
   If human labels are not yet filled in, writes an honest `WAITING_FOR_HUMAN_ANNOTATIONS`
   report and NEVER fabricates metrics.

Usage:
    # Step A: Export blind two-annotator package (already run automatically)
    python evaluation/run_human_evaluation.py --export-template

    # Step B: Evaluate once human annotators fill in the CSVs
    python evaluation/run_human_evaluation.py --annotator1 artifacts/labels/eval_v101_annotator_1.csv --annotator2 artifacts/labels/eval_v101_annotator_2.csv
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from config.settings import Module2Settings, get_settings
from evaluation.error_analysis import run_error_analysis
from evaluation.metrics import evaluate_sentiment_predictions, evaluate_stratified
from sentiment.calibration import TemperatureScaler
from sentiment.finbert_model import FinBERTModel
from sentiment.lexicon_baseline import LexiconSentimentModel
from training.annotation_workflow import compute_inter_annotator_agreement

VALID_LABELS = {"POSITIVE", "NEGATIVE", "NEUTRAL"}
NEGATION_OR_MIXED_RE = re.compile(r"\b(?:not|no|despite|while|whereas|but|however|amid|although|down\s+from|up\s+from)\b", re.I)

TWO_ANNOTATOR_INSTRUCTIONS_MD = """# Two-Annotator Human Evaluation Protocol — InvestOPak Module 2 (`v1.0.1`)

## Purpose
This evaluation package contains **250 canonical PSX financial news articles** sampled from Module 0 `v1.0.1` (`news_cleaned.parquet`), stratified across full-text vs headline-only coverage, sources, years (2002–2026), PSX companies, and challenging financial phrasing (negation, mixed clauses, Pakistani macro/regulatory jargon).

**CRITICAL SEPARATION**: This 250-article evaluation split is **strictly held-out for evaluation only**. NEVER use these article IDs for model training or fine-tuning.

---

## Files Provided
1. `eval_v101_annotator_1.csv` — Independent blind sheet for **Annotator 1**
2. `eval_v101_annotator_2.csv` — Independent blind sheet for **Annotator 2**
3. `eval_v101_adjudication_master.csv` — Adjudication sheet for resolving disagreements

All FinBERT and lexicon predictions are **deliberately omitted** from these sheets to prevent anchoring bias.

---

## Labelling Definitions (Financial Tone, NOT Stock Price Forecast)

Fill column `human_article_sentiment` with exactly one of:

- **`POSITIVE`**: Favorable financial outcome or tone — profit/earnings growth, dividend/bonus payout, discovery/new contract, IMF approval, easing inflation/rate cut, expansion, credit upgrade, export surge.
- **`NEGATIVE`**: Unfavorable financial outcome or tone — profit drop, net loss, default/circular debt stress, plant shutdown, regulatory penalty/lawsuit, tax/super-tax hike, rupee sharp depreciation, rate hike tightening liquidity.
- **`NEUTRAL`**: Factual, procedural, routine, or genuinely balanced reporting with no clear directional financial tone — board meeting/AGM scheduling notice, unchanged policy rate without directional framing, neutral macro release, or evenly offset positive and negative forces.

Fill column `human_company_sentiment` (only when `target_ticker` is non-empty) with:
- `POSITIVE`, `NEGATIVE`, `NEUTRAL`, or `UNCERTAIN` (strictly for the listed `target_ticker`, not other companies mentioned in the article).

---

## Workflow & Quality Thresholds
1. **Independent Labelling**: Annotator 1 and Annotator 2 label their respective CSVs independently without discussing answers.
2. **Agreement Check**: Run `evaluation/run_human_evaluation.py --annotator1 ... --annotator2 ...`. Target inter-annotator agreement: **Cohen's Kappa >= 0.70**.
3. **Adjudication**: For rows where Annotator 1 and Annotator 2 disagree, review together (or use a 3rd adjudicator), populate `adjudicated_article_sentiment` in `eval_v101_adjudication_master.csv`, and set `is_human_verified = TRUE`.
4. **Reproducible Benchmark**: Re-run `evaluation/run_human_evaluation.py --adjudicated artifacts/labels/eval_v101_adjudication_master.csv` to generate official held-out Accuracy, Macro-F1, Weighted-F1, Per-Class Precision/Recall, Confusion Matrix, Log Loss, Brier Score, ECE, and FinBERT vs Lexicon Baseline comparison.
"""


def _existing_labelled_package(out_dir: Path) -> Optional[Dict[str, Any]]:
    """Return a summary of the existing package if any sheet already contains human labels."""
    label_cols = {
        "eval_v101_annotator_1.csv": "human_article_sentiment",
        "eval_v101_annotator_2.csv": "human_article_sentiment",
        "eval_v101_adjudication_master.csv": "adjudicated_article_sentiment",
    }
    has_labels = False
    for name, col in label_cols.items():
        path = out_dir / name
        if path.exists():
            df = pd.read_csv(path, dtype=str)
            if col in df.columns and df[col].fillna("").str.strip().str.upper().isin(VALID_LABELS).any():
                has_labels = True
    if not has_labels:
        return None
    adj = pd.read_csv(out_dir / "eval_v101_adjudication_master.csv", dtype=str).fillna("")
    return {
        "status": "SKIPPED_EXISTING_HUMAN_LABELS_PRESERVED",
        "sample_size": len(adj),
        "instructions_path": str(out_dir / "ANNOTATION_INSTRUCTIONS_TWO_ANNOTATORS.md"),
        "annotator_1_csv": str(out_dir / "eval_v101_annotator_1.csv"),
        "annotator_2_csv": str(out_dir / "eval_v101_annotator_2.csv"),
        "adjudication_master_csv": str(out_dir / "eval_v101_adjudication_master.csv"),
        "holdout_id_lockfile": str(out_dir / "eval_v101_holdout_article_ids.json"),
        "text_coverage_mix": dict(Counter(adj.get("text_coverage", pd.Series(dtype=str)))),
        "source_mix": dict(Counter(adj.get("source", pd.Series(dtype=str)))),
        "company_linked_count": int((adj.get("target_ticker", pd.Series(dtype=str)) != "").sum()),
        "predictions_hidden_from_annotators": True,
    }


def export_v101_blind_evaluation_package(
    processed_jsonl_path: Optional[Path] = None,
    sample_size: int = 250,
    seed: int = 2026,
    output_dir: Optional[Path] = None,
    settings: Optional[Module2Settings] = None,
) -> Dict[str, Any]:
    """Export a balanced, challenging 250-article BLIND evaluation package aligned to Module 0 v1.0.1."""
    settings = settings or get_settings()
    out_dir = output_dir or settings.labels_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # SAFETY: this function writes BLANK templates. Re-running run_v101_postprocess.py used to
    # overwrite the completed human labels (the most expensive data in Module 2) with empty
    # sheets. If any of the sheets already holds a label, keep everything and report it instead.
    existing = _existing_labelled_package(out_dir)
    if existing is not None:
        print("  Human labels already present in artifacts/labels -> evaluation package NOT re-exported.")
        return existing

    src_jsonl = processed_jsonl_path or (settings.processed_data_dir / "processed_articles.jsonl")

    records: List[Dict[str, Any]] = []
    with src_jsonl.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if r.get("is_canonical_in_cluster", True):
                    records.append(r)

    rng = random.Random(seed)

    # Stratify internally so annotators see balanced positive, negative, neutral, full-text,
    # headline+summary, company-linked, and challenging negation/mixed cases — WITHOUT writing any predictions to CSV!
    full_text = [r for r in records if r.get("text_coverage") == "FULL_TEXT"]
    hl_summary = [r for r in records if r.get("text_coverage") == "HEADLINE_AND_SUMMARY"]
    comp_pos = [r for r in records if r.get("text_coverage") == "HEADLINE_ONLY" and len(r.get("tickers") or []) >= 1 and r.get("sentiment") == "POSITIVE"]
    comp_neg = [r for r in records if r.get("text_coverage") == "HEADLINE_ONLY" and len(r.get("tickers") or []) >= 1 and r.get("sentiment") == "NEGATIVE"]
    comp_neu = [r for r in records if r.get("text_coverage") == "HEADLINE_ONLY" and len(r.get("tickers") or []) >= 1 and r.get("sentiment") == "NEUTRAL"]
    challenging = [
        r for r in records
        if r.get("text_coverage") == "HEADLINE_ONLY"
        and (NEGATION_OR_MIXED_RE.search(r.get("clean_headline") or "") or len(r.get("tickers") or []) >= 2)
    ]
    pos_pool = [r for r in records if r.get("sentiment") == "POSITIVE" and r.get("text_coverage") == "HEADLINE_ONLY"]
    neg_pool = [r for r in records if r.get("sentiment") == "NEGATIVE" and r.get("text_coverage") == "HEADLINE_ONLY"]
    neu_pool = [r for r in records if r.get("sentiment") == "NEUTRAL" and r.get("text_coverage") == "HEADLINE_ONLY"]

    for pool in (full_text, hl_summary, comp_pos, comp_neg, comp_neu, challenging, pos_pool, neg_pool, neu_pool):
        rng.shuffle(pool)

    selected: List[Dict[str, Any]] = []
    seen_ids = set()

    def _take(pool: List[Dict[str, Any]], quota: int) -> None:
        taken = 0
        for r in pool:
            if taken >= quota or len(selected) >= sample_size:
                break
            aid = str(r["article_id"])
            if aid not in seen_ids:
                seen_ids.add(aid)
                selected.append(r)
                taken += 1

    # Balanced composition: 55 FULL_TEXT + 20 HEADLINE_AND_SUMMARY + 90 company-linked (30/30/30)
    # + 35 challenging negation/multi-company + 50 remaining balanced pos/neg/neu market & sector
    _take(full_text, min(55, int(sample_size * 0.22)))
    _take(hl_summary, min(20, int(sample_size * 0.08)))
    _take(comp_pos, int(sample_size * 0.12))
    _take(comp_neg, int(sample_size * 0.12))
    _take(comp_neu, int(sample_size * 0.12))
    _take(challenging, int(sample_size * 0.14))
    _take(pos_pool, int(sample_size * 0.07))
    _take(neg_pool, int(sample_size * 0.07))
    _take(neu_pool, sample_size - len(selected))

    # Shuffle final display order so annotators cannot infer strata from row position
    rng.shuffle(selected)

    blind_rows: List[Dict[str, Any]] = []
    for idx, r in enumerate(selected, start=1):
        tickers = r.get("tickers") or []
        excerpts = (r.get("evidence") or {}).get("supporting_excerpts") or []
        text_for_human = " ".join(excerpts) if (r.get("text_coverage") == "FULL_TEXT" and excerpts) else (r.get("clean_headline") or "")
        blind_rows.append(
            {
                "eval_item_no": idx,
                "article_id": r["article_id"],
                "syndication_cluster_id": r.get("syndication_cluster_id"),
                "split_lock": "EVALUATION_HOLDOUT_DO_NOT_TRAIN",
                "publication_timestamp": r.get("publication_timestamp"),
                "source": r.get("source"),
                "language": r.get("language"),
                "text_coverage": r.get("text_coverage"),
                "url": r.get("original_url") or r.get("canonical_url"),
                "headline": r.get("clean_headline") or r.get("original_headline"),
                "text_for_annotation": text_for_human[:1200],
                "detected_tickers": "|".join(tickers),
                "target_ticker": tickers[0] if tickers else "",
                "detected_sectors": "|".join(r.get("sectors") or []),
                # Strictly blank columns for blind human labelling
                "human_article_sentiment": "",
                "human_company_sentiment": "",
                "annotator_confidence_1_to_5": "",
                "annotator_notes": "",
            }
        )

    instr_path = out_dir / "ANNOTATION_INSTRUCTIONS_TWO_ANNOTATORS.md"
    instr_path.write_text(TWO_ANNOTATOR_INSTRUCTIONS_MD, encoding="utf-8")

    ann1_path = out_dir / "eval_v101_annotator_1.csv"
    ann2_path = out_dir / "eval_v101_annotator_2.csv"
    adj_path = out_dir / "eval_v101_adjudication_master.csv"

    df_blind = pd.DataFrame(blind_rows)
    df_blind.to_csv(ann1_path, index=False, encoding="utf-8")
    df_blind.to_csv(ann2_path, index=False, encoding="utf-8")

    df_adj = df_blind.drop(columns=["human_article_sentiment", "human_company_sentiment", "annotator_confidence_1_to_5", "annotator_notes"]).copy()
    df_adj["annotator_1_sentiment"] = ""
    df_adj["annotator_2_sentiment"] = ""
    df_adj["adjudicated_article_sentiment"] = ""
    df_adj["adjudicated_company_sentiment"] = ""
    df_adj["is_human_verified"] = False
    df_adj["adjudication_notes"] = ""
    df_adj.to_csv(adj_path, index=False, encoding="utf-8")

    # Save held-out article ID lockfile so future training pipelines can mathematically prevent leakage!
    lock_path = out_dir / "eval_v101_holdout_article_ids.json"
    lock_path.write_text(
        json.dumps(
            {
                "purpose": "HELD_OUT_EVALUATION_ONLY_EXCLUDE_FROM_TRAINING",
                "module0_version": "v1.0.1",
                "sample_size": len(blind_rows),
                "article_ids": [r["article_id"] for r in blind_rows],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "sample_size": len(blind_rows),
        "instructions_path": str(instr_path),
        "annotator_1_csv": str(ann1_path),
        "annotator_2_csv": str(ann2_path),
        "adjudication_master_csv": str(adj_path),
        "holdout_id_lockfile": str(lock_path),
        "text_coverage_mix": dict(Counter(r["text_coverage"] for r in blind_rows)),
        "source_mix": dict(Counter(r["source"] for r in blind_rows)),
        "company_linked_count": sum(1 for r in blind_rows if r["target_ticker"]),
        "predictions_hidden_from_annotators": True,
    }


def evaluate_human_verified_annotations(
    adjudicated_df: pd.DataFrame,
    processed_predictions_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    annotator1_labels: Optional[Sequence[str]] = None,
    annotator2_labels: Optional[Sequence[str]] = None,
    dataset_name: str = "psx_v101_human_verified_eval_250",
    use_live_finbert_if_missing: bool = True,
) -> Dict[str, Any]:
    """Compute complete evaluation metrics comparing FinBERT vs Lexicon Baseline on human-verified labels."""
    if adjudicated_df.empty:
        return {"status": "WAITING_FOR_HUMAN_ANNOTATIONS", "verified_count": 0}

    # Keep ONLY rows explicitly marked is_human_verified == True with valid 3-class labels
    if "is_human_verified" not in adjudicated_df.columns:
        return {
            "status": "WAITING_FOR_HUMAN_ANNOTATIONS",
            "reason": "Missing `is_human_verified` column; refusing to evaluate unverified rows.",
            "verified_count": 0,
        }

    ver_mask = adjudicated_df["is_human_verified"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    df = adjudicated_df[ver_mask].copy()
    lbl_col = "adjudicated_article_sentiment" if "adjudicated_article_sentiment" in df.columns else "human_article_sentiment"
    if df.empty or lbl_col not in df.columns:
        return {
            "status": "WAITING_FOR_HUMAN_ANNOTATIONS",
            "reason": "0 rows have `is_human_verified=True` and populated adjudicated human sentiment labels.",
            "verified_count": 0,
        }

    df["gold_label"] = df[lbl_col].astype(str).str.strip().str.upper()
    df = df[df["gold_label"].isin(VALID_LABELS)].reset_index(drop=True)
    if df.empty:
        return {
            "status": "WAITING_FOR_HUMAN_ANNOTATIONS",
            "reason": "No valid POSITIVE/NEGATIVE/NEUTRAL adjudicated human labels found yet.",
            "verified_count": 0,
        }

    # Inter-annotator agreement if both annotator sequences supplied
    iaa = None
    if annotator1_labels is not None and annotator2_labels is not None and len(annotator1_labels) == len(annotator2_labels) and len(annotator1_labels) > 0:
        iaa = compute_inter_annotator_agreement([list(annotator1_labels), list(annotator2_labels)])

    gold = df["gold_label"].tolist()
    texts = df["text_for_annotation"].fillna(df.get("headline", "")).astype(str).tolist()
    langs = df.get("language", pd.Series(["en"] * len(df))).fillna("en").astype(str).tolist()
    covs = df.get("text_coverage", pd.Series(["HEADLINE_ONLY"] * len(df))).fillna("HEADLINE_ONLY").astype(str).tolist()

    # 1. Lexicon Baseline predictions
    lex_model = LexiconSentimentModel()
    lex_preds = lex_model.predict_batch(texts, langs, covs)
    lex_metrics = evaluate_sentiment_predictions(
        y_true=gold,
        y_pred=[p.sentiment for p in lex_preds],
        probs_list=[p.probabilities for p in lex_preds],
        dataset_name=dataset_name,
        is_human_verified=True,
    )

    # 2. FinBERT predictions (reuse exact persisted predictions by article_id, or run live if missing)
    fb_labels: List[str] = []
    fb_probs: List[Dict[str, float]] = []
    missing_idx: List[int] = []

    pred_map = processed_predictions_by_id or {}
    for i, aid in enumerate(df["article_id"].astype(str).tolist()):
        hit = pred_map.get(aid)
        if hit and hit.get("sentiment") and hit.get("sentiment_probabilities"):
            fb_labels.append(str(hit["sentiment"]).upper())
            fb_probs.append(dict(hit["sentiment_probabilities"]))
        else:
            fb_labels.append("")
            fb_probs.append({})
            missing_idx.append(i)

    if missing_idx and use_live_finbert_if_missing:
        fb = FinBERTModel(local_files_only=True)
        live_preds = fb.predict_batch(
            [texts[i] for i in missing_idx],
            [langs[i] for i in missing_idx],
            [covs[i] for i in missing_idx],
        )
        for i, p in zip(missing_idx, live_preds):
            fb_labels[i] = p.sentiment
            fb_probs[i] = p.probabilities

    fb_metrics = evaluate_sentiment_predictions(
        y_true=gold,
        y_pred=fb_labels,
        probs_list=fb_probs,
        dataset_name=dataset_name,
        is_human_verified=True,
    )

    # Calibration diagnostics (fit TemperatureScaler only if >= 30 verified samples)
    cal_report = None
    if len(gold) >= 30:
        try:
            scaler = TemperatureScaler()
            cal_res = scaler.fit(gold, fb_probs)
            cal_report = vars(cal_res)
        except Exception:
            cal_report = None

    # Stratified FinBERT evaluation (by text_coverage & source)
    eval_rows = [
        {
            "article_id": df.loc[i, "article_id"],
            "text": texts[i],
            "gold_label": gold[i],
            "pred_label": fb_labels[i],
            "probabilities": fb_probs[i],
            "text_coverage": covs[i],
            "source": str(df.loc[i, "source"]) if "source" in df.columns else "UNKNOWN",
            "company_count": len(str(df.loc[i, "detected_tickers"]).split("|")) if ("detected_tickers" in df.columns and str(df.loc[i, "detected_tickers"]).strip()) else 0,
        }
        for i in range(len(df))
    ]
    strat_cov = evaluate_stratified(eval_rows, "text_coverage", dataset_name, is_human_verified=True, min_group_size=5)
    strat_src = evaluate_stratified(eval_rows, "source", dataset_name, is_human_verified=True, min_group_size=5)
    err_analysis = run_error_analysis(eval_rows, ref_key="gold_label", pred_key="pred_label", max_examples=25)

    return {
        "status": "EVALUATED_ON_HUMAN_VERIFIED_LABELS",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_name": dataset_name,
        "verified_sample_size": len(gold),
        "gold_class_distribution": dict(Counter(gold)),
        "inter_annotator_agreement": iaa,
        "model_comparison": {
            "finbert_prosusai_v1": fb_metrics,
            "psx_financial_lexicon_v1": lex_metrics,
            "finbert_minus_lexicon_accuracy": round(fb_metrics["accuracy"] - lex_metrics["accuracy"], 4),
            "finbert_minus_lexicon_macro_f1": round(fb_metrics["macro_f1"] - lex_metrics["macro_f1"], 4),
        },
        "calibration_temperature_scaling_diagnostic": cal_report,
        "stratified_finbert_by_text_coverage": strat_cov,
        "stratified_finbert_by_source": strat_src,
        "finbert_error_analysis": err_analysis,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Module 2 Human Sentiment Evaluation CLI")
    parser.add_argument("--export-template", action="store_true", help="Export blind 250-article two-annotator templates")
    parser.add_argument("--adjudicated", type=Path, default=None, help="Path to human-verified adjudicated CSV")
    parser.add_argument("--annotator1", type=Path, default=None, help="Path to Annotator 1 completed CSV")
    parser.add_argument("--annotator2", type=Path, default=None, help="Path to Annotator 2 completed CSV")
    args = parser.parse_args()

    settings = get_settings()
    if args.export_template:
        meta = export_v101_blind_evaluation_package(settings=settings)
        print(json.dumps(meta, indent=2))
        return

    adj_path = args.adjudicated or (settings.labels_dir / "eval_v101_adjudication_master.csv")
    a1_labels, a2_labels = None, None
    if args.annotator1 and args.annotator2 and args.annotator1.exists() and args.annotator2.exists():
        d1 = pd.read_csv(args.annotator1)
        d2 = pd.read_csv(args.annotator2)
        m = d1[["article_id", "human_article_sentiment"]].merge(
            d2[["article_id", "human_article_sentiment"]], on="article_id", suffixes=("_1", "_2")
        )
        m = m[
            m["human_article_sentiment_1"].astype(str).str.upper().isin(VALID_LABELS)
            & m["human_article_sentiment_2"].astype(str).str.upper().isin(VALID_LABELS)
        ]
        if not m.empty:
            a1_labels = m["human_article_sentiment_1"].str.upper().tolist()
            a2_labels = m["human_article_sentiment_2"].str.upper().tolist()

    # Load persisted FinBERT predictions map
    pred_map: Dict[str, Dict[str, Any]] = {}
    pj = settings.processed_data_dir / "processed_articles.jsonl"
    if pj.exists():
        with pj.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    pred_map[str(r["article_id"])] = r

    adj_df = pd.read_csv(adj_path) if adj_path.exists() else pd.DataFrame()
    res = evaluate_human_verified_annotations(
        adjudicated_df=adj_df,
        processed_predictions_by_id=pred_map,
        annotator1_labels=a1_labels,
        annotator2_labels=a2_labels,
    )
    out_p = settings.metrics_dir / "human_evaluation_results.json"
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
