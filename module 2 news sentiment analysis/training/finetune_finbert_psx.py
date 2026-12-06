"""Fine-tune FinBERT for TARGET-SPECIFIC PSX news sentiment, with a proper train/validation/test protocol.

Run from inside the Module 2 folder once the annotation set is labelled and adjudicated:

    python -m training.finetune_finbert_psx --labels artifacts/labels/target_sentiment_annotation_set.csv \
        --label-source human
    python -m training.finetune_finbert_psx ... --loss both --activate

WHAT CHANGED (review items 9-14) AND WHY
---------------------------------------
* Labels must be INDEPENDENT human labels (item 9). `--label-source` is recorded; anything other
  than `human` is refused unless --allow-non-human is given, and the test set must disagree with raw
  FinBERT on >2% of rows (otherwise the labels look copied from the model).
* Target-specific input (item 10): each row is a sentence pair (target, target-focused text), so the
  model answers "good or bad FOR THIS COMPANY?" (see sentiment/target_input.py).
* Three CHRONOLOGICAL splits grouped by event (items 11-13): oldest 70% of events -> train,
  next 15% -> validation, newest 15% -> test. All copies of one story share an event_id and stay in
  one split. Validation is used for every choice (epoch, loss type, activation). The test set is
  scored ONCE at the very end and never used to choose anything.
* After every epoch: validation loss and macro-F1 are logged (item 11); training stops when
  validation macro-F1 has not improved for `patience` epochs, and the BEST epoch's weights are
  restored and saved, not the last epoch's (item 12).
* Class-weighted vs standard cross-entropy (item 14): with --loss auto (default) both are trained
  when the largest class is >= 1.5x the smallest in training data; the one with higher VALIDATION
  macro-F1 is kept. --loss standard|weighted|both forces a choice.
* Metrics: accuracy, balanced accuracy, macro-F1, MCC, per-class precision/recall, and paired
  bootstrap 95% CIs against raw FinBERT on the same test rows.

OUTPUTS
    artifacts/models/finbert_psx_target_v2/       best fine-tuned weights + tokenizer + metadata.json
    artifacts/metrics/finetune_psx_results.json   full protocol, history and test metrics
    --activate writes ACTIVE only if the model beats raw FinBERT on VALIDATION macro-F1.
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

import data_sources  # noqa: E402,F401  (import order: avoids the pre-existing preprocessing<->data_sources cycle)
from config.settings import get_settings  # noqa: E402

CLASSES = ["POSITIVE", "NEGATIVE", "NEUTRAL"]
EXCLUDED_LABEL = "NOT_ABOUT_TARGET"
FT_DIRNAME = "finbert_psx_target_v2"
FT_VERSION = "finbert_psx_target_v2"
RECIPE = {"learning_rate": 2e-5, "max_epochs": 10, "patience": 2, "batch_size": 16, "micro_batch": 4, "max_length": 192,
          "weight_decay": 0.01, "warmup_ratio": 0.1, "grad_clip": 1.0, "seed": 42,
          "split": (0.70, 0.15, 0.15), "imbalance_ratio_for_weighting": 1.5}
MIN_TEST, MIN_TEST_PER_CLASS = 100, 20


# -----------------------------------------------------------------------------
# Data and splits
# -----------------------------------------------------------------------------

def load_labels(path: Path) -> Tuple[pd.DataFrame, Dict]:
    df = pd.read_csv(path, dtype=str).fillna("")
    verified = df["is_human_verified"].str.strip().str.lower().isin({"true", "1", "yes"})
    label_col = next(c for c in ("adjudicated_label", "human_verified_label", "gold_label") if c in df.columns)
    df = df[verified].copy()
    df["gold"] = df[label_col].str.strip().str.upper()
    n_not_about = int((df["gold"] == EXCLUDED_LABEL).sum())
    df = df[df["gold"].isin(CLASSES)].copy()
    for col in ("target", "text_for_annotation", "event_id"):
        if col not in df.columns:
            df[col] = ""
    # what the annotator saw; fall back to the headline
    df["text"] = df["text_for_annotation"].where(df["text_for_annotation"] != "", df["headline"])
    # rows without an event id form their own event (one article = one event)
    df["event_id"] = df["event_id"].where(df["event_id"] != "", df["article_id"])
    df["published_at"] = pd.to_datetime(df["published_at"].str[:10], errors="coerce")
    df = df.dropna(subset=["published_at"]).reset_index(drop=True)
    audit = {"verified_rows": int(verified.sum()), "not_about_target_rows": n_not_about,
             "entity_link_error_rate_from_annotation": round(n_not_about / max(int(verified.sum()), 1), 4),
             "usable_rows": int(len(df))}
    return df, audit


def chronological_event_split(df: pd.DataFrame, fractions=RECIPE["split"]) -> pd.Series:
    """Assign train/validation/test by the date each EVENT first appeared; events never split."""
    ev = df.groupby("event_id")["published_at"].min().sort_values(kind="mergesort")
    cum = np.arange(1, len(ev) + 1) / len(ev)
    tr, va = fractions[0], fractions[0] + fractions[1]
    split_of = pd.Series(np.where(cum <= tr, "train", np.where(cum <= va, "validation", "test")), index=ev.index)
    return df["event_id"].map(split_of)


# -----------------------------------------------------------------------------
# Model
# -----------------------------------------------------------------------------

def _seed_everything(seed: int) -> None:
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def _label_ids(model) -> Dict[str, int]:
    to_id = {}
    for idx, name in model.config.id2label.items():
        up = str(name).upper()
        to_id["POSITIVE" if "POS" in up else "NEGATIVE" if "NEG" in up else "NEUTRAL"] = int(idx)
    return to_id


def predict_proba(model, tok, targets: List[str], texts: List[str], batch_size: int = 32) -> np.ndarray:
    """Probabilities in CLASSES order. targets empty -> single-sentence input (raw FinBERT style)."""
    import torch
    to_id = _label_ids(model)
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            a = targets[i:i + batch_size]
            b = texts[i:i + batch_size]
            enc = tok(a, b, padding=True, truncation="only_second", max_length=RECIPE["max_length"],
                      return_tensors="pt") if a else \
                tok(b, padding=True, truncation=True, max_length=RECIPE["max_length"], return_tensors="pt")
            p = torch.softmax(model(**enc).logits, -1).numpy()
            out.append(p[:, [to_id[c] for c in CLASSES]])
    return np.vstack(out) if out else np.zeros((0, 3))


def _scores(y: List[str], p: np.ndarray) -> Dict:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, log_loss,
                                 matthews_corrcoef, precision_recall_fscore_support)
    pred = [CLASSES[i] for i in p.argmax(1)]
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=CLASSES, zero_division=0)
    return {"n": len(y), "accuracy": round(float(accuracy_score(y, pred)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
            "macro_f1": round(float(f1_score(y, pred, labels=CLASSES, average="macro", zero_division=0)), 4),
            "mcc": round(float(matthews_corrcoef(y, pred)), 4),
            "log_loss": round(float(log_loss([CLASSES.index(v) for v in y], np.clip(p, 1e-7, 1), labels=[0, 1, 2])), 4),
            "per_class": {c: {"precision": round(float(prec[i]), 4), "recall": round(float(rec[i]), 4),
                              "f1": round(float(f1[i]), 4), "support": int(sup[i])} for i, c in enumerate(CLASSES)}}


def train_one(base_model_id: str, train: pd.DataFrame, val: pd.DataFrame, weighted: bool,
              local_files_only: bool = False) -> Dict:
    """Train with per-epoch validation, early stopping on validation macro-F1, best-epoch restore."""
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    _seed_everything(RECIPE["seed"])
    tok = AutoTokenizer.from_pretrained(base_model_id, local_files_only=local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(base_model_id, local_files_only=local_files_only)
    to_id = _label_ids(model)
    y_tr = [to_id[l] for l in train["gold"]]
    counts = np.bincount(y_tr, minlength=3).astype(float)
    w = torch.tensor(counts.sum() / (3 * np.maximum(counts, 1)), dtype=torch.float) if weighted else None
    lossf = torch.nn.CrossEntropyLoss(weight=w)

    g = torch.Generator().manual_seed(RECIPE["seed"])
    rows = list(zip(train["target"], train["text"], y_tr))
    loader = DataLoader(rows, batch_size=RECIPE["batch_size"], shuffle=True, generator=g,
                        collate_fn=lambda b: ([t for t, _, _ in b], [x for _, x, _ in b], torch.tensor([l for *_, l in b])))
    steps = RECIPE["max_epochs"] * len(loader)
    opt = torch.optim.AdamW(model.parameters(), lr=RECIPE["learning_rate"], weight_decay=RECIPE["weight_decay"])
    sched = get_linear_schedule_with_warmup(opt, int(RECIPE["warmup_ratio"] * steps), steps)

    history, best, best_state, bad = [], (-1.0, np.inf), None, 0
    for epoch in range(1, RECIPE["max_epochs"] + 1):
        model.train()
        total = 0.0
        for ta, tb, yb in loader:
            # gradient accumulation: same effective batch (batch_size), less memory (micro_batch rows at a time)
            opt.zero_grad()
            mb = max(1, int(RECIPE["micro_batch"]))
            batch_loss = 0.0
            for i in range(0, len(yb), mb):
                enc = tok(ta[i:i + mb], tb[i:i + mb], padding=True, truncation="only_second",
                          max_length=RECIPE["max_length"], return_tensors="pt")
                part = lossf(model(**enc).logits, yb[i:i + mb]) * (len(yb[i:i + mb]) / len(yb))
                part.backward()
                batch_loss += part.item()
            loss = torch.tensor(batch_loss)
            torch.nn.utils.clip_grad_norm_(model.parameters(), RECIPE["grad_clip"])
            opt.step(); sched.step()
            total += loss.item() * len(yb)
        pv = predict_proba(model, tok, list(val["target"]), list(val["text"]))
        vs = _scores(list(val["gold"]), pv)
        history.append({"epoch": epoch, "train_loss": round(total / len(y_tr), 4),
                        "val_loss": vs["log_loss"], "val_macro_f1": vs["macro_f1"], "val_mcc": vs["mcc"]})
        print(f"    epoch {epoch:2d}  train loss {history[-1]['train_loss']:.4f}  "
              f"val loss {vs['log_loss']:.4f}  val macro-F1 {vs['macro_f1']:.4f}")
        key = (vs["macro_f1"], -vs["log_loss"])
        if key > (best[0], -best[1]):
            best, bad = (vs["macro_f1"], vs["log_loss"]), 0
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
        else:
            bad += 1
            if bad >= RECIPE["patience"]:
                print(f"    early stop: no validation improvement for {RECIPE['patience']} epochs")
                break
    model.load_state_dict(best_state)                         # best epoch, not last epoch
    return {"model": model, "tok": tok, "history": history, "best_epoch": best_epoch,
            "best_val_macro_f1": best[0], "best_val_loss": best[1], "weighted": weighted,
            "class_weights": None if w is None else [round(float(x), 4) for x in w]}


def paired_bootstrap(y: List[str], a: np.ndarray, b: np.ndarray, n: int = 2000, seed: int = 42) -> Dict:
    """95% CI of macro-F1(b) - macro-F1(a) on the same rows."""
    from sklearn.metrics import f1_score
    rng = np.random.default_rng(seed)
    yt = np.array(y)
    pa = np.array(CLASSES)[a.argmax(1)]
    pb = np.array(CLASSES)[b.argmax(1)]
    f = lambda t, p: f1_score(t, p, labels=CLASSES, average="macro", zero_division=0)
    diffs = [f(yt[i], pb[i]) - f(yt[i], pa[i]) for i in (rng.integers(0, len(yt), len(yt)) for _ in range(n))]
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"macro_f1_gain": round(float(f(yt, pb) - f(yt, pa)), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)],
            "clearly_better": bool(lo > 0), "clearly_worse": bool(hi < 0)}


# -----------------------------------------------------------------------------

def main(labels_path: Path, label_source: str, loss: str = "auto", activate: bool = False,
         base_model_id: str = "", local_files_only: bool = False, allow_non_human: bool = False) -> Dict:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if label_source != "human" and not allow_non_human:
        raise SystemExit("Training labels must be independent human labels (review item 9). "
                         "Use --allow-non-human only for a clearly labelled pilot run.")
    s = get_settings()
    base_model_id = base_model_id or s.finbert_model_id
    df, audit = load_labels(labels_path)
    df["split"] = chronological_event_split(df)
    parts = {k: df[df["split"] == k].reset_index(drop=True) for k in ("train", "validation", "test")}
    test = parts["test"]
    counts = test["gold"].value_counts()
    if len(test) < MIN_TEST or any(counts.get(c, 0) < MIN_TEST_PER_CLASS for c in CLASSES):
        raise SystemExit(f"Test split too small or unbalanced: {len(test)} rows {counts.to_dict()} "
                         f"(need >= {MIN_TEST}, >= {MIN_TEST_PER_CLASS} per class). Label more items.")
    split_info = {k: {"n": len(v), "events": int(v["event_id"].nunique()),
                      "from": str(v["published_at"].min().date()), "to": str(v["published_at"].max().date()),
                      "labels": v["gold"].value_counts().to_dict()} for k, v in parts.items()}
    for k, v in split_info.items():
        print(f"{k:10s} {v['n']:5d} rows  {v['from']} .. {v['to']}  {v['labels']}")

    # raw FinBERT (no target, no PSX training): reference on validation AND test
    raw_tok = AutoTokenizer.from_pretrained(base_model_id, local_files_only=local_files_only)
    raw = AutoModelForSequenceClassification.from_pretrained(base_model_id, local_files_only=local_files_only)
    raw_val = predict_proba(raw, raw_tok, [], list(parts["validation"]["text"]))
    raw_test = predict_proba(raw, raw_tok, [], list(test["text"]))
    del raw, raw_tok; gc.collect()                            # free memory before fine-tuning
    agree = float(np.mean(np.array(CLASSES)[raw_test.argmax(1)] == test["gold"].to_numpy()))
    if agree >= 0.98:
        raise SystemExit(f"Test labels agree with raw FinBERT on {agree:.0%} of rows: they look copied, not human.")

    tr_counts = parts["train"]["gold"].value_counts()
    ratio = float(tr_counts.max() / max(tr_counts.min(), 1))
    variants = {"auto": [False, True] if ratio >= RECIPE["imbalance_ratio_for_weighting"] else [False],
                "both": [False, True], "standard": [False], "weighted": [True]}[loss]
    runs, best = [], None
    for weighted in variants:
        print(f"\nTraining with {'class-weighted' if weighted else 'standard'} cross-entropy")
        run = train_one(base_model_id, parts["train"], parts["validation"], weighted, local_files_only)
        if best is None or (run["best_val_macro_f1"], -run["best_val_loss"]) > (best["best_val_macro_f1"], -best["best_val_loss"]):
            best = run                                        # chosen on VALIDATION
        runs.append({k: v for k, v in run.items() if k not in ("model", "tok")})   # keep only one model in memory
        del run; gc.collect()

    out_dir = s.models_dir / FT_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)
    best["model"].save_pretrained(out_dir); best["tok"].save_pretrained(out_dir)

    val_raw = _scores(list(parts["validation"]["gold"]), raw_val)
    beats_raw_on_val = best["best_val_macro_f1"] > val_raw["macro_f1"]
    # ---- the ONE look at the test set ----
    ft_test = predict_proba(best["model"], best["tok"], list(test["target"]), list(test["text"]))
    y = list(test["gold"])
    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "labels_file": labels_path.name, "train_label_source": label_source, "base_model": base_model_id,
        "task": "target-specific sentiment: (target, target-focused text) sentence pair",
        "recipe": {k: list(v) if isinstance(v, tuple) else v for k, v in RECIPE.items()},
        "label_audit": audit, "splits": split_info,
        "train_class_imbalance_ratio": round(ratio, 3),
        "loss_variants_trained": [{"weighted": r["weighted"], "class_weights": r["class_weights"],
                                   "best_epoch": r["best_epoch"], "best_val_macro_f1": r["best_val_macro_f1"],
                                   "best_val_loss": r["best_val_loss"], "history": r["history"]} for r in runs],
        "selected_variant": "class_weighted" if best["weighted"] else "standard",
        "selection_rule": "highest validation macro-F1 (tie: lower validation loss); test not used",
        "validation": {"finbert_raw": val_raw, "finbert_finetuned_best_epoch_macro_f1": best["best_val_macro_f1"]},
        "test_once": {"finbert_raw": _scores(y, raw_test), "finbert_finetuned": _scores(y, ft_test)},
        "test_paired_bootstrap_95ci": {"finetuned_vs_raw": paired_bootstrap(y, raw_test, ft_test)},
        "raw_finbert_agreement_with_test_labels": round(agree, 4),
    }
    active = out_dir / "ACTIVE"
    if activate and beats_raw_on_val:
        active.write_text(FT_VERSION, encoding="utf-8")
    elif active.exists() and not beats_raw_on_val:
        active.unlink()
    results["activated"] = active.exists()
    results["activation_rule"] = "beats raw FinBERT on VALIDATION macro-F1 (test never used for decisions)"
    (out_dir / "metadata.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    s.metrics_dir.mkdir(parents=True, exist_ok=True)
    (s.metrics_dir / "finetune_psx_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\nTEST (scored once)")
    for k, v in results["test_once"].items():
        print(f"  {k:18s} macro-F1 {v['macro_f1']:.3f}  bal.acc {v['balanced_accuracy']:.3f}  MCC {v['mcc']:.3f}")
    c = results["test_paired_bootstrap_95ci"]["finetuned_vs_raw"]
    print(f"  fine-tuned vs raw: macro-F1 {c['macro_f1_gain']:+.3f}  95% CI [{c['ci95'][0]:+.3f}, {c['ci95'][1]:+.3f}]")
    return results


if __name__ == "__main__":
    s = get_settings()
    ap = argparse.ArgumentParser(description="Fine-tune FinBERT for target-specific PSX sentiment (train/val/test)")
    ap.add_argument("--labels", type=Path, default=s.labels_dir / "target_sentiment_annotation_set.csv")
    ap.add_argument("--label-source", choices=["human", "ai_assisted"], required=True)
    ap.add_argument("--allow-non-human", action="store_true", help="pilot run on non-human labels (disclosed)")
    ap.add_argument("--loss", choices=["auto", "standard", "weighted", "both"], default="auto")
    ap.add_argument("--activate", action="store_true")
    ap.add_argument("--micro-batch", type=int, default=RECIPE["micro_batch"],
                    help="rows per forward pass (lower = less memory; effective batch stays batch_size)")
    ap.add_argument("--max-length", type=int, default=RECIPE["max_length"], help="token limit per item")
    a = ap.parse_args()
    RECIPE["micro_batch"], RECIPE["max_length"] = a.micro_batch, a.max_length
    main(a.labels, a.label_source, a.loss, a.activate, allow_non_human=a.allow_non_human)
