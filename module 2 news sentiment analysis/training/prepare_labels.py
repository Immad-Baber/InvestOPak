"""Label verification, quality audit, and leak-free chronological cluster splitting.

Strictly refuses to treat unverified FinBERT/lexicon pseudo-labels as ground truth.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

VALID_SENTIMENTS = {"POSITIVE", "NEGATIVE", "NEUTRAL"}


@dataclass
class LabelAuditReport:
    source_path: str
    total_rows: int
    verified_rows: int
    rejected_unverified_rows: int
    rejected_invalid_label_rows: int
    class_distribution: Dict[str, int] = field(default_factory=dict)
    language_distribution: Dict[str, int] = field(default_factory=dict)
    is_sufficient_for_finetuning: bool = False
    blocker_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def load_and_validate_verified_labels(
    path: Path,
    min_total: int = 300,
    min_per_class: int = 50,
) -> Tuple[pd.DataFrame, LabelAuditReport]:
    """Load an annotation CSV/JSON and keep ONLY human-verified rows with valid 3-class labels."""
    if not path.exists():
        report = LabelAuditReport(
            source_path=str(path),
            total_rows=0,
            verified_rows=0,
            rejected_unverified_rows=0,
            rejected_invalid_label_rows=0,
            is_sufficient_for_finetuning=False,
            blocker_reason=f"Verified label file not found: {path}",
        )
        return pd.DataFrame(), report

    df = pd.read_csv(path) if path.suffix.lower() == ".csv" else pd.read_json(path)
    total = len(df)
    if total == 0:
        report = LabelAuditReport(
            source_path=str(path),
            total_rows=0,
            verified_rows=0,
            rejected_unverified_rows=0,
            rejected_invalid_label_rows=0,
            is_sufficient_for_finetuning=False,
            blocker_reason="Label file is empty.",
        )
        return pd.DataFrame(), report

    # Enforce explicit human verification flag
    if "is_human_verified" not in df.columns:
        report = LabelAuditReport(
            source_path=str(path),
            total_rows=total,
            verified_rows=0,
            rejected_unverified_rows=total,
            rejected_invalid_label_rows=0,
            is_sufficient_for_finetuning=False,
            blocker_reason="Missing `is_human_verified` column; refusing to treat unverified labels as ground truth.",
        )
        return pd.DataFrame(), report

    verified_mask = df["is_human_verified"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    verified_df = df[verified_mask].copy()
    rejected_unverified = int(total - len(verified_df))

    label_col = (
        "adjudicated_article_sentiment"
        if "adjudicated_article_sentiment" in verified_df.columns
        else "gold_label"
    )
    if label_col not in verified_df.columns:
        report = LabelAuditReport(
            source_path=str(path),
            total_rows=total,
            verified_rows=0,
            rejected_unverified_rows=rejected_unverified,
            rejected_invalid_label_rows=len(verified_df),
            is_sufficient_for_finetuning=False,
            blocker_reason=f"Label column `{label_col}` not found.",
        )
        return pd.DataFrame(), report

    verified_df["gold_label"] = verified_df[label_col].astype(str).str.strip().str.upper()
    valid_label_mask = verified_df["gold_label"].isin(VALID_SENTIMENTS)
    rejected_invalid = int((~valid_label_mask).sum())
    clean_df = verified_df[valid_label_mask].copy()

    cls_dist = dict(Counter(clean_df["gold_label"]))
    lang_dist = (
        dict(Counter(clean_df["language"].fillna("UNKNOWN")))
        if "language" in clean_df.columns
        else {}
    )

    sufficient = len(clean_df) >= min_total and all(cls_dist.get(c, 0) >= min_per_class for c in VALID_SENTIMENTS)
    blocker = None
    if not sufficient:
        blocker = (
            f"Insufficient human-verified labels for fine-tuning: found {len(clean_df)} verified rows "
            f"(class counts={cls_dist}); required >= {min_total} total and >= {min_per_class} per class."
        )

    report = LabelAuditReport(
        source_path=str(path),
        total_rows=total,
        verified_rows=len(clean_df),
        rejected_unverified_rows=rejected_unverified,
        rejected_invalid_label_rows=rejected_invalid,
        class_distribution=cls_dist,
        language_distribution=lang_dist,
        is_sufficient_for_finetuning=sufficient,
        blocker_reason=blocker,
    )
    return clean_df, report


def chronological_cluster_split(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split labelled data chronologically while keeping syndication clusters strictly intact."""
    if df.empty:
        return df.copy(), df.copy(), df.copy()

    work = df.copy()
    work["_sort_ts"] = pd.to_datetime(work.get("publication_timestamp"), errors="coerce", utc=True)
    fallback_ids = pd.Series(work.index.astype(str), index=work.index)
    if "syndication_cluster_id" in work.columns:
        work["_cluster"] = work["syndication_cluster_id"].fillna(fallback_ids).astype(str)
    elif "article_id" in work.columns:
        work["_cluster"] = work["article_id"].fillna(fallback_ids).astype(str)
    else:
        work["_cluster"] = fallback_ids

    # Order clusters by earliest publication timestamp so future articles never enter training
    cluster_dates = work.groupby("_cluster")["_sort_ts"].min().sort_values(na_position="first")
    ordered_clusters = list(cluster_dates.index)

    n_clusters = len(ordered_clusters)
    n_train = max(1, int(n_clusters * train_ratio))
    n_val = max(1, int(n_clusters * val_ratio)) if n_clusters >= 3 else 0

    train_c = set(ordered_clusters[:n_train])
    val_c = set(ordered_clusters[n_train : n_train + n_val])
    test_c = set(ordered_clusters[n_train + n_val :])

    train_df = work[work["_cluster"].isin(train_c)].drop(columns=["_sort_ts", "_cluster"])
    val_df = work[work["_cluster"].isin(val_c)].drop(columns=["_sort_ts", "_cluster"])
    test_df = work[work["_cluster"].isin(test_c)].drop(columns=["_sort_ts", "_cluster"])
    return train_df, val_df, test_df
