"""Human-verified dataset annotation workflow, guidelines, templates, and agreement metrics.

Strictly enforces separation between:
- Unverified model/lexicon outputs (NEVER treated as ground truth)
- Human-verified evaluation labels (held out strictly for evaluation)
- Human-verified training labels (optional, separate file for conditional fine-tuning)
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from config.settings import Module2Settings, get_settings

ANNOTATION_GUIDELINES_MD = """# PSX Financial News Sentiment — Human Annotation Guidelines

## 1. Core Principle: Financial Tone vs. Future Stock Price
Label the **financial tone expressed in the news text**, NOT whether you think the stock price will go up or down tomorrow.

- **POSITIVE**: Reports favorable financial performance, growth, expansion, earnings increase, dividend/bonus payout, regulatory approval, new discovery/contract, debt relief, IMF tranche approval, or easing macroeconomic headwinds.
- **NEGATIVE**: Reports declining profits, net losses, default/insolvency risk, regulatory penalties, plant shutdowns, litigation/fraud probes, tax hikes/super tax burdens, circular debt escalation, rate hikes tightening liquidity, or sharp operational disruptions.
- **NEUTRAL**: Purely factual, routine, procedural, or balanced reporting with no clear directional financial polarity (e.g., AGM date notice, routine board meeting announcement, neutral statistical publication without directional framing, or equal opposing forces).

## 2. Company-Specific Annotation Instructions
When an article mentions **multiple PSX companies** (e.g., `OGDC` and `LUCK`):
- Annotate `article_sentiment` for the overall financial tone of the article.
- Annotate `company_specific_sentiment` ONLY for the listed `target_ticker` based strictly on what the text says about that company.
- If the article mentions `target_ticker` only incidentally or the impact on `target_ticker` is genuinely unclear, mark `company_specific_sentiment` as `UNCERTAIN`.

## 3. Examples of Ambiguous Financial News (How to Label)
| Example Text | Recommended Label | Reasoning |
|---|---|---|
| *"OGDC profit rises 22% YoY to Rs 48bn, declares Rs 2.50 interim dividend"* | `POSITIVE` | Clear earnings growth and cash payout. |
| *"Lucky Cement profit drops 18% amid elevated coal costs and super tax"* | `NEGATIVE` | Clear earnings decline and cost/tax pressure. |
| *"HBL board of directors to meet on Oct 24 to consider quarterly accounts"* | `NEUTRAL` | Routine corporate calendar notice; no financial outcome stated. |
| *"SBP keeps policy rate unchanged at 12% in line with market expectations"* | `NEUTRAL` | Status-quo announcement without directional surprise unless text explicitly frames relief/strain. |
| *"Crude oil surges 8%; upstream explorers gain while fuel retailers face margin squeeze"* | Article: `NEUTRAL` / `MIXED`; `OGDC`: `POSITIVE`; `PSO`: `NEGATIVE` | Classic opposing multi-company impact; never assign identical company polarity. |
| *"PPL posts Rs 12bn profit, down from Rs 19bn last year"* | `NEGATIVE` | Despite positive net profit figure, YoY trajectory is a steep decline ("down from"). |

## 4. Multi-Annotator Protocol & Disagreement Resolution
1. At least **two independent annotators** should label the held-out evaluation split (`annotator_1_label`, `annotator_2_label`).
2. Do NOT show FinBERT or lexicon predictions to annotators during labelling (blind annotation prevents anchoring bias).
3. Compute inter-annotator agreement using `compute_inter_annotator_agreement()` (target Cohen's Kappa >= 0.70).
4. Resolve disagreements via a third adjudicator to populate `adjudicated_gold_label` and set `is_human_verified = true`.
5. Keep `evaluation_gold_labels.csv` **strictly frozen and separate** from any fine-tuning training split.
"""


def export_annotation_guidelines(output_dir: Optional[Path] = None) -> Path:
    settings = get_settings()
    out_dir = output_dir or settings.labels_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "ANNOTATION_GUIDELINES.md"
    path.write_text(ANNOTATION_GUIDELINES_MD, encoding="utf-8")
    return path


def create_stratified_annotation_sample(
    processed_records: Sequence[Dict[str, Any]],
    sample_size: int = 250,
    seed: int = 42,
    output_dir: Optional[Path] = None,
    split_purpose: str = "evaluation_holdout",
) -> Dict[str, Any]:
    """Export a representative, BLIND annotation sample stratified by source, text_coverage, year, and company link.

    Deliberately omits FinBERT / lexicon predictions from the annotation template so human
    annotators are never anchored by model predictions.
    """
    settings = get_settings()
    out_dir = output_dir or settings.labels_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Only sample valid canonical-in-cluster articles (no duplicates)
    pool = [
        r for r in processed_records
        if r.get("is_valid", True) and r.get("is_canonical_in_cluster", True)
    ]
    rng = random.Random(seed)

    # Stratification buckets: prioritize FULL_TEXT articles + company-linked + diverse sources/years
    full_text_pool = [r for r in pool if r.get("text_coverage") == "FULL_TEXT"]
    company_linked_pool = [
        r for r in pool
        if r.get("text_coverage") != "FULL_TEXT" and len(r.get("companies") or []) > 0
    ]
    general_pool = [
        r for r in pool
        if r.get("text_coverage") != "FULL_TEXT" and len(r.get("companies") or []) == 0
    ]

    rng.shuffle(full_text_pool)
    rng.shuffle(company_linked_pool)
    rng.shuffle(general_pool)

    # Target mix: up to 30% FULL_TEXT, 45% company-linked headline/summary, 25% market/sector news
    n_full = min(len(full_text_pool), max(1, int(sample_size * 0.30)))
    n_comp = min(len(company_linked_pool), int(sample_size * 0.45))
    n_gen = max(0, sample_size - n_full - n_comp)

    selected: List[Dict[str, Any]] = []
    selected.extend(full_text_pool[:n_full])

    # Balance company-linked sample across sources & years
    by_year_comp: Dict[str, List[Dict[str, Any]]] = {}
    for r in company_linked_pool:
        yr = str(r.get("publication_date") or "0000")[:4]
        by_year_comp.setdefault(yr, []).append(r)

    years_sorted = sorted(by_year_comp.keys())
    while len(selected) < n_full + n_comp and years_sorted:
        next_years = []
        for yr in years_sorted:
            if len(selected) >= n_full + n_comp:
                break
            bucket = by_year_comp[yr]
            if bucket:
                selected.append(bucket.pop())
            if bucket:
                next_years.append(yr)
        years_sorted = next_years

    selected.extend(general_pool[:n_gen])
    selected = selected[:sample_size]

    # Build BLIND annotation rows (NO model predictions included!)
    rows: List[Dict[str, Any]] = []
    for r in selected:
        comps = r.get("companies") or []
        tickers = [c["ticker"] if isinstance(c, dict) else str(c) for c in comps]
        primary_ticker = tickers[0] if tickers else ""
        rows.append(
            {
                "article_id": r.get("article_id"),
                "syndication_cluster_id": r.get("syndication_cluster_id"),
                "split_purpose": split_purpose,
                "publication_timestamp": r.get("publication_timestamp"),
                "source": r.get("source"),
                "language": r.get("language"),
                "text_coverage": r.get("text_coverage"),
                "url": r.get("original_url") or r.get("canonical_url"),
                "headline": r.get("clean_headline") or r.get("original_headline"),
                "text_excerpt_for_annotation": (r.get("analysis_text") or "")[:1200],
                "detected_tickers": "|".join(tickers),
                "target_ticker": primary_ticker,
                "detected_sectors": "|".join(r.get("sectors") or []),
                # Blank columns for human annotators
                "annotator_1_article_sentiment": "",
                "annotator_2_article_sentiment": "",
                "adjudicated_article_sentiment": "",
                "adjudicated_company_sentiment": "",
                "verified_event_types": "",
                "is_human_verified": False,
                "annotator_notes": "",
            }
        )

    csv_path = out_dir / f"psx_{split_purpose}_annotation_template.csv"
    json_path = out_dir / f"psx_{split_purpose}_annotation_template.json"
    pd.DataFrame(rows).to_csv(csv_path, index=False, encoding="utf-8")
    json_path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "sample_size": len(rows),
        "split_purpose": split_purpose,
        "csv_path": str(csv_path),
        "json_path": str(json_path),
        "text_coverage_mix": pd.Series([x["text_coverage"] for x in rows]).value_counts().to_dict() if rows else {},
        "source_mix": pd.Series([x["source"] for x in rows]).value_counts().to_dict() if rows else {},
    }


def compute_inter_annotator_agreement(
    annotations_by_annotator: Sequence[Sequence[str]],
    categories: Sequence[str] = ("POSITIVE", "NEGATIVE", "NEUTRAL"),
) -> Dict[str, Any]:
    """Compute pairwise Cohen's Kappa and multi-rater Fleiss' Kappa."""
    n_raters = len(annotations_by_annotator)
    if n_raters < 2:
        raise ValueError("Need at least 2 annotators to compute agreement.")
    n_items = len(annotations_by_annotator[0])
    if n_items == 0 or any(len(a) != n_items for a in annotations_by_annotator):
        raise ValueError("All annotator sequences must be non-empty and of identical length.")

    # Pairwise Cohen's Kappa
    pairwise: Dict[str, float] = {}
    for i in range(n_raters):
        for j in range(i + 1, n_raters):
            k = float(cohen_kappa_score(annotations_by_annotator[i], annotations_by_annotator[j]))
            pairwise[f"annotator_{i+1}_vs_{j+1}"] = round(k, 4)

    # Fleiss' Kappa
    cat_to_idx = {c: idx for idx, c in enumerate(categories)}
    mat = np.zeros((n_items, len(categories)), dtype=float)
    for rater in annotations_by_annotator:
        for item_idx, lbl in enumerate(rater):
            lbl_u = str(lbl).strip().upper()
            if lbl_u in cat_to_idx:
                mat[item_idx, cat_to_idx[lbl_u]] += 1.0

    p_j = np.sum(mat, axis=0) / (n_items * n_raters)
    p_e = float(np.sum(p_j ** 2))
    p_i = (np.sum(mat ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = float(np.mean(p_i))
    fleiss = (p_bar - p_e) / (1.0 - p_e) if abs(1.0 - p_e) > 1e-9 else 1.0

    # Percent exact unanimity
    unanimous = sum(
        1 for idx in range(n_items) if len({annotations_by_annotator[r][idx] for r in range(n_raters)}) == 1
    )

    return {
        "n_annotators": n_raters,
        "n_items": n_items,
        "unanimous_agreement_rate": round(unanimous / n_items, 4),
        "pairwise_cohen_kappa": pairwise,
        "fleiss_kappa": round(float(fleiss), 4),
    }
