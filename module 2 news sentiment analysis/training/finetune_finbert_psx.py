"""Fine-tune FinBERT on PSX news and compare it fairly with raw FinBERT and the stacked calibrator.

Run from inside the Module 2 folder, AFTER both annotators have finished and you ran
training.adjudicate_labels on the fresh 300 sheet:

    python -m training.finetune_finbert_psx --train-label-source ai_assisted
    python -m training.finetune_finbert_psx --train-label-source human --activate

PROTOCOL (say this in the viva)
-------------------------------
* TRAIN on the 250 articles in eval_v101_adjudication_master.csv.
  Say honestly how they were labelled with --train-label-source (human / ai_assisted); it is
  written into the results. Training on AI-assisted labels is acceptable if disclosed, because
  they are NOT copies of FinBERT's own output (they agree with FinBERT only ~60%).
* TEST once on the fresh, random, two-annotator human sheet (psx_fresh_test_300_labeling_sheet.csv).
  Nothing about the model is chosen by looking at it: the recipe below is fixed in advance.
* The same test articles score three systems:
    1. raw FinBERT (ProsusAI/finbert, no PSX training),
    2. the stacked calibrator (also learned from the same 250 articles),
    3. the fine-tuned FinBERT.
  A paired bootstrap gives a 95% confidence interval for each improvement. If the interval
  contains 0, the honest conclusion is "no clear difference".
* Refuses to run if a test article is also a training article, if fewer than 100 test rows are
  verified (or < 20 in any class), or if the test labels look copied from FinBERT (>= 98% agreement).

RECIPE (fixed, standard for BERT fine-tuning on small data)
-----------------------------------------------------------
lr 2e-5, 4 epochs, batch 16, max 128 tokens, AdamW (weight decay 0.01), 10% linear warm-up,
gradient clipping 1.0, seed 42. On a normal laptop CPU this takes a few minutes for 250 headlines.

OUTPUTS
-------
artifacts/models/finbert_psx_ft_v1/              fine-tuned weights + tokenizer + metadata.json
artifacts/metrics/finetune_psx_results.json      full comparison
--activate writes artifacts/models/finbert_psx_ft_v1/ACTIVE only if the fine-tuned model beats
BOTH raw FinBERT and the calibrator on macro-F1; the inference engine then uses it.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

import data_sources  # noqa: E402,F401  (import order: avoids the pre-existing preprocessing<->data_sources cycle)
from config.settings import get_settings  # noqa: E402

CLASSES = ["POSITIVE", "NEGATIVE", "NEUTRAL"]
FT_DIRNAME = "finbert_psx_ft_v1"
FT_VERSION = "finbert_psx_ft_v1"
RECIPE = {"learning_rate": 2e-5, "epochs": 4, "batch_size": 16, "max_length": 128,
          "weight_decay": 0.01, "warmup_ratio": 0.1, "grad_clip": 1.0, "seed": 42}


def _verified(df: pd.DataFrame, label_cols: List[str]) -> pd.DataFrame:
    flag = df["is_human_verified"].astype(str).str.strip().str.lower().isin({"true", "1", "yes"})
    col = next(c for c in label_cols if c in df.columns)
    out = df[flag].copy()
    out["gold"] = out[col].astype(str).str.strip().str.upper()
    return out[out["gold"].isin(CLASSES)].reset_index(drop=True)


def _text(df: pd.DataFrame) -> List[str]:
    """What the annotator saw: the annotation text if present, otherwise the headline."""
    if "text_for_annotation" in df.columns:
        return df["text_for_annotation"].fillna(df["headline"]).astype(str).tolist()
    return df["headline"].astype(str).tolist()


def load_data(train_path: Path, test_path: Path):
    train = _verified(pd.read_csv(train_path, dtype=str), ["adjudicated_article_sentiment", "human_verified_label", "gold_label"])
    test = _verified(pd.read_csv(test_path, dtype=str), ["human_verified_label", "adjudicated_article_sentiment", "gold_label"])
    overlap = set(train["article_id"]) & set(test["article_id"])
    if overlap:
        raise SystemExit(f"{len(overlap)} test articles are also training articles; refusing (the score would be inflated).")
    counts = test["gold"].value_counts()
    if len(test) < 100 or any(counts.get(c, 0) < 20 for c in CLASSES):
        raise SystemExit(f"Test set too small or unbalanced: {len(test)} verified rows {counts.to_dict()}. "
                         "Finish labelling and run training.adjudicate_labels first (need >= 100, >= 20 per class).")
    return train, test


def _seed_everything(seed: int) -> None:
    import torch

    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def finetune(base_model_id: str, texts: List[str], labels: List[str], out_dir: Path, local_files_only: bool = False) -> Dict:
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    _seed_everything(RECIPE["seed"])
    tok = AutoTokenizer.from_pretrained(base_model_id, local_files_only=local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(base_model_id, local_files_only=local_files_only)
    # Keep FinBERT's own output-head order; just map our label names onto it.
    to_id = {}
    for idx, name in model.config.id2label.items():
        up = str(name).upper()
        to_id["POSITIVE" if "POS" in up else "NEGATIVE" if "NEG" in up else "NEUTRAL"] = int(idx)
    y = [to_id[l] for l in labels]

    g = torch.Generator().manual_seed(RECIPE["seed"])
    loader = DataLoader(list(zip(texts, y)), batch_size=RECIPE["batch_size"], shuffle=True, generator=g,
                        collate_fn=lambda b: (list(t for t, _ in b), torch.tensor([l for _, l in b])))
    steps = RECIPE["epochs"] * len(loader)
    opt = torch.optim.AdamW(model.parameters(), lr=RECIPE["learning_rate"], weight_decay=RECIPE["weight_decay"])
    sched = get_linear_schedule_with_warmup(opt, int(RECIPE["warmup_ratio"] * steps), steps)
    model.train()
    losses = []
    for epoch in range(RECIPE["epochs"]):
        total = 0.0
        for batch_texts, batch_y in loader:
            enc = tok(batch_texts, padding=True, truncation=True, max_length=RECIPE["max_length"], return_tensors="pt")
            loss = model(**enc, labels=batch_y).loss
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), RECIPE["grad_clip"])
            opt.step(); sched.step()
            total += loss.item() * len(batch_y)
        losses.append(round(total / len(y), 4))
        print(f"  epoch {epoch + 1}/{RECIPE['epochs']}  training loss {losses[-1]}")
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    return {"training_loss_per_epoch": losses, "n_train": len(y)}


def _probs(model, texts: List[str]) -> List[Dict[str, float]]:
    return [p.probabilities for p in model.predict_batch(texts, batch_size=16)]


def _label(p: Dict[str, float]) -> str:
    return max(p, key=p.get)


def paired_bootstrap(y: List[str], a: List[str], b: List[str], n: int = 2000, seed: int = 42) -> Dict:
    """95% CI of accuracy(b) - accuracy(a) on the same articles."""
    rng = np.random.default_rng(seed)
    ya, yb, yt = np.array(a), np.array(b), np.array(y)
    diffs = []
    for _ in range(n):
        i = rng.integers(0, len(yt), len(yt))
        diffs.append((yb[i] == yt[i]).mean() - (ya[i] == yt[i]).mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    point = float((yb == yt).mean() - (ya == yt).mean())
    return {"accuracy_gain": round(point, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "clearly_better": bool(lo > 0), "clearly_worse": bool(hi < 0)}


def main(train_path: Path, test_path: Path, label_source: str, activate: bool,
         base_model_id: str = "", local_files_only: bool = False) -> Dict:
    from evaluation.metrics import evaluate_sentiment_predictions
    from sentiment.finbert_model import FinBERTModel
    from sentiment.inference import STACKED_CALIBRATOR_FILENAME
    from sentiment.lexicon_baseline import LexiconSentimentModel
    from sentiment.stacked_calibrator import StackedSentimentCalibrator, build_features

    settings = get_settings()
    base_model_id = base_model_id or settings.finbert_model_id
    train, test = load_data(train_path, test_path)
    print(f"Train: {len(train)} ({label_source}) {train['gold'].value_counts().to_dict()}")
    print(f"Test : {len(test)} human-verified {test['gold'].value_counts().to_dict()}")
    test_texts, y = _text(test), test["gold"].tolist()

    raw = FinBERTModel(model_id=base_model_id, model_version=settings.finbert_model_version,
                       max_length=RECIPE["max_length"], local_files_only=local_files_only)
    raw_p = _probs(raw, test_texts)
    raw_pred = [_label(p) for p in raw_p]
    copy_rate = float(np.mean([a == b for a, b in zip(raw_pred, y)]))
    if copy_rate >= 0.98:
        raise SystemExit(f"Test labels agree with raw FinBERT on {copy_rate:.0%} of rows: they look copied, not human.")

    systems = {"finbert_raw": (raw_pred, raw_p)}
    calib = StackedSentimentCalibrator.load(settings.models_dir / STACKED_CALIBRATOR_FILENAME)
    if calib is not None:
        lex = LexiconSentimentModel().predict_batch(test_texts, ["en"] * len(y), ["HEADLINE_ONLY"] * len(y))
        cal_p = calib.predict_proba(build_features(raw_p, [p.probabilities for p in lex]))
        systems["stacked_calibrator"] = ([_label(p) for p in cal_p], cal_p)

    out_dir = settings.models_dir / FT_DIRNAME
    train_info = finetune(base_model_id, _text(train), train["gold"].tolist(), out_dir, local_files_only)
    ft = FinBERTModel(model_id=str(out_dir), model_version=FT_VERSION, max_length=RECIPE["max_length"], local_files_only=True)
    ft_p = _probs(ft, test_texts)
    systems["finbert_finetuned"] = ([_label(p) for p in ft_p], ft_p)

    test_name = f"{test_path.name} (n={len(y)}, human, two annotators)"
    metrics = {k: evaluate_sentiment_predictions(y, pred, probs, dataset_name=test_name, is_human_verified=True)
               for k, (pred, probs) in systems.items()}
    comparisons = {"finetuned_vs_raw": paired_bootstrap(y, systems["finbert_raw"][0], systems["finbert_finetuned"][0])}
    if "stacked_calibrator" in systems:
        comparisons["finetuned_vs_calibrator"] = paired_bootstrap(y, systems["stacked_calibrator"][0], systems["finbert_finetuned"][0])
        comparisons["calibrator_vs_raw"] = paired_bootstrap(y, systems["finbert_raw"][0], systems["stacked_calibrator"][0])

    best_other = max(metrics[k]["macro_f1"] for k in metrics if k != "finbert_finetuned")
    wins = metrics["finbert_finetuned"]["macro_f1"] > best_other
    active = out_dir / "ACTIVE"
    if activate and wins:
        active.write_text(FT_VERSION, encoding="utf-8")
    elif active.exists() and not wins:
        active.unlink()  # never leave a losing model switched on

    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "train_file": train_path.name, "train_label_source": label_source, "test_file": test_path.name,
        "recipe": RECIPE, "base_model": base_model_id, "training": train_info,
        "test_metrics": {k: {m: v[m] for m in ("accuracy", "macro_f1", "weighted_f1", "expected_calibration_error", "per_class")
                             if m in v} for k, v in metrics.items()},
        "paired_bootstrap_95ci": comparisons,
        "finetuned_wins_on_macro_f1": wins,
        "activated": active.exists(),
        "note": "Test set used once; recipe fixed in advance. Report these numbers as they are.",
    }
    (out_dir / "metadata.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (settings.metrics_dir / "finetune_psx_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\nTEST RESULTS (same human-labelled articles for every system)")
    for k, v in metrics.items():
        print(f"  {k:20s} accuracy {v['accuracy']:.3f}  macro-F1 {v['macro_f1']:.3f}")
    for k, c in comparisons.items():
        print(f"  {k:26s} accuracy gain {c['accuracy_gain']:+.3f}  95% CI [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")
    print(f"\nFine-tuned model {'ACTIVATED' if results['activated'] else 'not activated'}; results in artifacts/metrics/finetune_psx_results.json")
    return results


if __name__ == "__main__":
    s = get_settings()
    ap = argparse.ArgumentParser(description="Fine-tune FinBERT on PSX news (train on 250, test on fresh human 300)")
    ap.add_argument("--train-labels", type=Path, default=s.labels_dir / "eval_v101_adjudication_master.csv")
    ap.add_argument("--test-labels", type=Path, default=s.labels_dir / "psx_fresh_test_300_labeling_sheet.csv")
    ap.add_argument("--train-label-source", choices=["human", "ai_assisted"], required=True,
                    help="How the TRAINING labels were produced; written into the results for honesty")
    ap.add_argument("--activate", action="store_true", help="Use the fine-tuned model in the pipeline if it wins")
    a = ap.parse_args()
    main(a.train_labels, a.test_labels, a.train_label_source, a.activate)
