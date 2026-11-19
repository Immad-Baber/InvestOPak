"""Structured NLP error analysis for financial news sentiment classification.

Categorizes errors/disagreements into interpretable domain failure modes:
- negation
- financial_terminology
- mixed_sentiment
- multiple_company
- neutral_reporting
- ambiguous_impact
- figurative_or_sarcasm
- duplicate_news
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any, Dict, List, Sequence

NEGATION_RE = re.compile(r"\b(?:not|no|never|neither|nor|without|fails?\s+to|unable|despite|however|but)\b", re.I)
PK_FIN_JARGON_RE = re.compile(
    r"\b(?:circular\s+debt|super\s+tax|kibor|nepra|ogra|drap|ecc|fbr|sbp|imf|tariff|levy|psx|kse-?100|sukuk|remittances|rupee|pkr|dispatches|offtake)\b",
    re.I,
)
MIXED_RE = re.compile(r"\b(?:while|whereas|but|however|although|despite|offset|mixed|partially)\b", re.I)
FIGURATIVE_RE = re.compile(r"(?:\b(?:bloodbath|rollercoaster|whipsaw|tailwind|headwind|bleeds?|soars?|skyrockets?|tanks?|hammered|crushed|bulls?|bears?)\b|[?!]{2,}|['\"].{3,30}['\"])", re.I)
REPORTING_NEUTRAL_RE = re.compile(r"\b(?:announces?\s+date|board\s+meeting|agm\s+to\s+be\s+held|schedules?|clarifies?|notifies?|says\s+official|according\s+to\s+data)\b", re.I)


def categorize_error(
    text: str,
    gold_or_ref: str,
    pred: str,
    company_count: int = 0,
    is_duplicate: bool = False,
) -> List[str]:
    tags: List[str] = []
    if is_duplicate:
        tags.append("duplicate_news")
    if NEGATION_RE.search(text):
        tags.append("negation")
    if PK_FIN_JARGON_RE.search(text):
        tags.append("financial_terminology")
    if MIXED_RE.search(text):
        tags.append("mixed_sentiment")
    if company_count >= 2:
        tags.append("multiple_company")
    if REPORTING_NEUTRAL_RE.search(text) or (gold_or_ref == "NEUTRAL" and pred != "NEUTRAL"):
        tags.append("neutral_reporting")
    if FIGURATIVE_RE.search(text):
        tags.append("figurative_or_sarcasm")
    if not tags:
        tags.append("ambiguous_impact")
    return tags


def run_error_analysis(
    items: Sequence[Dict[str, Any]],
    ref_key: str = "gold_label",
    pred_key: str = "pred_label",
    max_examples: int = 25,
) -> Dict[str, Any]:
    """Summarize failure/disagreement modes across evaluated articles."""
    total = len(items)
    mismatches = [x for x in items if str(x.get(ref_key, "")).upper() != str(x.get(pred_key, "")).upper()]

    tag_counts: Counter = Counter()
    transition_counts: Counter = Counter()
    examples: List[Dict[str, Any]] = []

    for x in mismatches:
        ref_lbl = str(x.get(ref_key, "")).upper()
        pred_lbl = str(x.get(pred_key, "")).upper()
        text = str(x.get("text") or x.get("analysis_text") or x.get("headline") or "")
        comp_cnt = int(x.get("company_count", len(x.get("companies") or [])))
        is_dup = bool(x.get("is_exact_duplicate") or x.get("is_near_duplicate"))
        tags = categorize_error(text, ref_lbl, pred_lbl, company_count=comp_cnt, is_duplicate=is_dup)

        for t in tags:
            tag_counts[t] += 1
        transition_counts[f"{ref_lbl}->{pred_lbl}"] += 1

        if len(examples) < max_examples:
            examples.append(
                {
                    "article_id": x.get("article_id"),
                    "text": text[:200],
                    "reference": ref_lbl,
                    "predicted": pred_lbl,
                    "error_categories": tags,
                }
            )

    return {
        "total_inspected": total,
        "mismatch_count": len(mismatches),
        "mismatch_rate": round(len(mismatches) / max(total, 1), 4),
        "error_category_counts": dict(tag_counts.most_common()),
        "confusion_transitions": dict(transition_counts.most_common()),
        "sample_cases": examples,
    }
