"""Conditional fine-tuning pipeline for FinBERT / XLM-RoBERTa.

STRICT SCIENTIFIC RULE (Section 11):
- Fine-tuning is executed ONLY when sufficient human-verified PSX labels exist.
- Automatically blocks and writes an honest blocker report if labels are absent or
  below minimum sample/class thresholds.
- Never fabricates fine-tuning metrics and never trains on unverified pseudo-labels.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from config.settings import Module2Settings, get_settings
from .prepare_labels import chronological_cluster_split, load_and_validate_verified_labels


@dataclass
class FineTuneConfig:
    base_model_id: str = "ProsusAI/finbert"
    epochs: int = 3
    batch_size: int = 16
    learning_rate: float = 2e-5
    max_length: int = 256
    weight_decay: float = 0.01
    seed: int = 42
    min_verified_total: int = 300
    min_verified_per_class: int = 50


@dataclass
class FineTuneStatus:
    executed: bool
    status: str                           # "BLOCKED_INSUFFICIENT_VERIFIED_LABELS" | "COMPLETED" | "FAILED"
    reason: str
    timestamp_utc: str
    label_audit: Dict[str, Any] = field(default_factory=dict)
    selected_model: str = "finbert_prosusai_v1 (pretrained baseline)"
    held_out_baseline_metrics: Optional[Dict[str, Any]] = None
    held_out_finetuned_metrics: Optional[Dict[str, Any]] = None
    saved_model_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def run_conditional_finetuning(
    verified_labels_path: Optional[Path] = None,
    config: Optional[FineTuneConfig] = None,
    settings: Optional[Module2Settings] = None,
) -> FineTuneStatus:
    """Check verified label sufficiency; block honestly if insufficient, else fine-tune & compare."""
    settings = settings or get_settings()
    settings.ensure_artifact_dirs()
    cfg = config or FineTuneConfig(
        base_model_id=settings.finbert_model_id,
        max_length=settings.max_seq_length,
        min_verified_total=settings.min_verified_labels_total,
        min_verified_per_class=settings.min_verified_labels_per_class,
    )
    label_path = verified_labels_path or (settings.labels_dir / "psx_training_verified_labels.csv")
    ts = datetime.now(timezone.utc).isoformat()

    clean_df, audit = load_and_validate_verified_labels(
        label_path,
        min_total=cfg.min_verified_total,
        min_per_class=cfg.min_verified_per_class,
    )

    if not audit.is_sufficient_for_finetuning:
        status = FineTuneStatus(
            executed=False,
            status="BLOCKED_INSUFFICIENT_VERIFIED_LABELS",
            reason=audit.blocker_reason or "Insufficient verified human labels.",
            timestamp_utc=ts,
            label_audit=audit.to_dict(),
            selected_model=f"{settings.finbert_model_version} (pretrained baseline retained)",
        )
        out_path = settings.metrics_dir / "finetuning_status.json"
        out_path.write_text(json.dumps(status.to_dict(), indent=2), encoding="utf-8")
        return status

    # Verified labels are sufficient -> run leak-free chronological cluster split & PyTorch fine-tuning
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from evaluation.metrics import evaluate_sentiment_predictions
    from sentiment.finbert_model import FinBERTModel

    train_df, val_df, test_df = chronological_cluster_split(clean_df)
    if test_df.empty or train_df.empty:
        status = FineTuneStatus(
            executed=False,
            status="BLOCKED_INSUFFICIENT_VERIFIED_LABELS",
            reason="Chronological cluster split resulted in empty train or held-out test set.",
            timestamp_utc=ts,
            label_audit=audit.to_dict(),
        )
        return status

    text_col = "text_excerpt_for_annotation" if "text_excerpt_for_annotation" in clean_df.columns else "headline"

    # Evaluate pretrained baseline on held-out test set first
    baseline_model = FinBERTModel(model_id=cfg.base_model_id, max_length=cfg.max_length)
    test_texts = test_df[text_col].astype(str).tolist()
    test_gold = test_df["gold_label"].astype(str).tolist()
    base_preds = baseline_model.predict_batch(test_texts)
    base_metrics = evaluate_sentiment_predictions(
        y_true=test_gold,
        y_pred=[p.sentiment for p in base_preds],
        probs_list=[p.probabilities for p in base_preds],
        dataset_name=f"{label_path.name}:held_out_test",
        is_human_verified=True,
    )

    # Fine-tune model on train_df
    torch.manual_seed(cfg.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model_id)
    model = AutoModelForSequenceClassification.from_pretrained(cfg.base_model_id).to(device)

    label_to_id = {}
    for idx, lbl in model.config.id2label.items():
        up = str(lbl).upper()
        if "POS" in up:
            label_to_id["POSITIVE"] = int(idx)
        elif "NEG" in up:
            label_to_id["NEGATIVE"] = int(idx)
        else:
            label_to_id["NEUTRAL"] = int(idx)

    class _NewsDS(Dataset):
        def __init__(self, texts, labels):
            self.texts = texts
            self.labels = [label_to_id[l] for l in labels]

        def __len__(self):
            return len(self.texts)

        def __getitem__(self, i):
            return self.texts[i], self.labels[i]

    def _collate(batch):
        txts, lbls = zip(*batch)
        enc = tokenizer(list(txts), padding=True, truncation=True, max_length=cfg.max_length, return_tensors="pt")
        enc["labels"] = torch.tensor(lbls, dtype=torch.long)
        return enc

    train_loader = DataLoader(
        _NewsDS(train_df[text_col].astype(str).tolist(), train_df["gold_label"].astype(str).tolist()),
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=_collate,
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)

    model.train()
    for _ in range(cfg.epochs):
        for batch in train_loader:
            optimizer.zero_grad()
            batch = {k: v.to(device) for k, v in batch.items()}
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    save_dir = settings.models_dir / "finbert_psx_finetuned"
    save_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    # Evaluate fine-tuned model on the EXACT same held-out test set
    ft_wrapper = FinBERTModel(
        model_id=str(save_dir),
        model_version="finbert_psx_finetuned_v1",
        max_length=cfg.max_length,
        local_files_only=True,
    )
    ft_preds = ft_wrapper.predict_batch(test_texts)
    ft_metrics = evaluate_sentiment_predictions(
        y_true=test_gold,
        y_pred=[p.sentiment for p in ft_preds],
        probs_list=[p.probabilities for p in ft_preds],
        dataset_name=f"{label_path.name}:held_out_test",
        is_human_verified=True,
    )

    selected = (
        "finbert_psx_finetuned_v1"
        if ft_metrics["macro_f1"] > base_metrics["macro_f1"]
        else f"{settings.finbert_model_version} (baseline outperformed fine-tuned on held-out Macro-F1)"
    )

    status = FineTuneStatus(
        executed=True,
        status="COMPLETED",
        reason="Fine-tuned on human-verified chronological split and compared on held-out test set.",
        timestamp_utc=ts,
        label_audit=audit.to_dict(),
        selected_model=selected,
        held_out_baseline_metrics=base_metrics,
        held_out_finetuned_metrics=ft_metrics,
        saved_model_path=str(save_dir),
    )
    out_path = settings.metrics_dir / "finetuning_status.json"
    out_path.write_text(json.dumps(status.to_dict(), indent=2), encoding="utf-8")
    return status
