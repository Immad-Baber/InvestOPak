"""Target-specific fine-tuning protocol with a tiny stand-in BERT (FinBERT's label layout), fully offline.

Checks the PROTOCOL, not model quality: chronological event-grouped train/validation/test,
per-epoch validation loss + macro-F1, early stopping with best-epoch restore, weighted vs standard
loss chosen on validation, test scored once, refusals, and that the old article-level activation
path in the inference engine still works.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pandas as pd
import pytest

import data_sources  # noqa: F401  (import order: avoids the pre-existing preprocessing<->data_sources cycle)
from config.settings import get_settings

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

WORDS = {"POSITIVE": ["profit", "surges", "record", "gains", "dividend"],
         "NEGATIVE": ["loss", "plunges", "default", "falls", "shutdown"],
         "NEUTRAL": ["meeting", "scheduled", "board", "announces", "report"]}


@pytest.fixture(scope="module")
def tiny_bert(tmp_path_factory):
    d = tmp_path_factory.mktemp("tinybert")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "company", "ogdc", "pso"] + \
        [w for ws in WORDS.values() for w in ws]
    (d / "vocab.txt").write_text("\n".join(vocab))
    tok = transformers.BertTokenizer(str(d / "vocab.txt"))
    cfg = transformers.BertConfig(vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                  intermediate_size=64, num_labels=3,
                                  id2label={0: "positive", 1: "negative", 2: "neutral"},  # FinBERT's order
                                  label2id={"positive": 0, "negative": 1, "neutral": 2})
    torch.manual_seed(0)
    transformers.BertForSequenceClassification(cfg).save_pretrained(d)
    tok.save_pretrained(d)
    return str(d)


def _labelled(n=900, seed=1, imbalance=False):
    rng = np.random.default_rng(seed)
    base = ["POSITIVE", "NEGATIVE", "NEUTRAL"]
    labels = rng.choice(base, n, p=[0.6, 0.25, 0.15] if imbalance else None)
    dates = pd.date_range("2015-01-01", periods=n // 3, freq="7D").repeat(3)[:n]
    rows = []
    for i, (l, d) in enumerate(zip(labels, dates)):
        rows.append({"item_id": f"T{i}", "article_id": f"A{i // 3}", "event_id": f"E{i // 3}",
                     "published_at": d.date().isoformat(), "target": rng.choice(["ogdc", "pso"]),
                     "headline": f"company {rng.choice(WORDS[l])} {rng.choice(WORDS[l])}",
                     "text_for_annotation": "", "adjudicated_label": l, "is_human_verified": "TRUE"})
    # an article judged NOT about its target is excluded from training and counted
    rows.append({**rows[0], "item_id": "TX", "adjudicated_label": "NOT_ABOUT_TARGET"})
    return pd.DataFrame(rows)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    s = dataclasses.replace(get_settings(), artifacts_dir=tmp_path, models_dir=tmp_path / "models",
                            metrics_dir=tmp_path / "metrics", labels_dir=tmp_path / "labels")
    for d in (s.models_dir, s.metrics_dir, s.labels_dir):
        d.mkdir(parents=True)
    import training.finetune_finbert_psx as ft

    monkeypatch.setattr(ft, "get_settings", lambda: s)
    monkeypatch.setitem(ft.RECIPE, "max_epochs", 6)
    monkeypatch.setitem(ft.RECIPE, "learning_rate", 5e-3)  # tiny model learns fast; real recipe is 2e-5
    _labelled().to_csv(s.labels_dir / "labels.csv", index=False)
    return ft, s


def test_chronological_event_split_never_splits_an_event():
    import training.finetune_finbert_psx as ft
    df = _labelled(300)
    df = df[df["adjudicated_label"] != "NOT_ABOUT_TARGET"].copy()
    df["published_at"] = pd.to_datetime(df["published_at"])
    split = ft.chronological_event_split(df)
    assert split.groupby(df["event_id"]).nunique().max() == 1             # an event lives in one split
    last_train = df.loc[split == "train", "published_at"].max()
    first_val = df.loc[split == "validation", "published_at"].min()
    last_val = df.loc[split == "validation", "published_at"].max()
    first_test = df.loc[split == "test", "published_at"].min()
    assert last_train <= first_val and last_val <= first_test             # strictly chronological
    assert 0.6 < (split == "train").mean() < 0.8


def test_protocol_end_to_end(env, tiny_bert):
    ft, s = env
    res = ft.main(s.labels_dir / "labels.csv", "human", loss="both", activate=True,
                  base_model_id=tiny_bert, local_files_only=True)
    assert res["label_audit"]["not_about_target_rows"] == 1
    runs = res["loss_variants_trained"]
    assert [r["weighted"] for r in runs] == [False, True]                 # both losses compared
    for r in runs:                                                        # per-epoch validation logged
        assert all({"val_loss", "val_macro_f1", "train_loss"} <= set(h) for h in r["history"])
        best = max(r["history"], key=lambda h: (h["val_macro_f1"], -h["val_loss"]))
        assert r["best_epoch"] == best["epoch"]                           # best epoch kept, not last
    chosen = max(runs, key=lambda r: (r["best_val_macro_f1"], -r["best_val_loss"]))
    assert res["selected_variant"] == ("class_weighted" if chosen["weighted"] else "standard")
    assert {"accuracy", "balanced_accuracy", "macro_f1", "mcc", "per_class"} <= set(res["test_once"]["finbert_finetuned"])
    assert (s.models_dir / "finbert_psx_target_v2" / "config.json").exists()
    saved = json.loads((s.metrics_dir / "finetune_psx_results.json").read_text())
    assert saved["selection_rule"].endswith("test not used")
    # easy synthetic task: beats raw (random) model on validation -> activated
    assert res["activated"]

    from sentiment.target_model import TargetSentimentModel
    m = TargetSentimentModel.load_active(s.models_dir)
    assert m is not None
    sc = m.score(["ogdc", "pso"], ["company profit surges", "company loss plunges"])
    assert sc[0] > sc[1]


def test_early_stopping_stops_before_max_epochs(env, tiny_bert, monkeypatch):
    ft, s = env
    monkeypatch.setitem(ft.RECIPE, "max_epochs", 12)
    monkeypatch.setitem(ft.RECIPE, "patience", 1)
    res = ft.main(s.labels_dir / "labels.csv", "human", loss="standard", base_model_id=tiny_bert, local_files_only=True)
    assert len(res["loss_variants_trained"][0]["history"]) < 12


def test_refusals(env, tiny_bert):
    ft, s = env
    with pytest.raises(SystemExit, match="independent human labels"):
        ft.main(s.labels_dir / "labels.csv", "ai_assisted", base_model_id=tiny_bert, local_files_only=True)
    _labelled(200).to_csv(s.labels_dir / "small.csv", index=False)
    with pytest.raises(SystemExit, match="too small"):
        ft.main(s.labels_dir / "small.csv", "human", base_model_id=tiny_bert, local_files_only=True)

    # copy guard: raw FinBERT predicts exactly the test labels -> labels look copied from the model
    df = _labelled()
    gold = dict(zip(df["headline"], df["adjudicated_label"]))
    original = ft.predict_proba

    def fake(model, tok, targets, texts, batch_size=32):
        if targets:
            return original(model, tok, targets, texts, batch_size)
        return np.array([[float(c == gold[t]) for c in ft.CLASSES] for t in texts])

    ft.predict_proba = fake
    try:
        with pytest.raises(SystemExit, match="look copied"):
            ft.main(s.labels_dir / "labels.csv", "human", base_model_id=tiny_bert, local_files_only=True)
    finally:
        ft.predict_proba = original


def test_engine_still_uses_activated_article_model(tmp_path, tiny_bert):
    """The article-level path (finbert_psx_ft_v1 + ACTIVE) is unchanged by the new target model."""
    import shutil
    s = dataclasses.replace(get_settings(), artifacts_dir=tmp_path, models_dir=tmp_path / "models",
                            metrics_dir=tmp_path / "metrics", labels_dir=tmp_path / "labels")
    v1 = s.models_dir / "finbert_psx_ft_v1"
    shutil.copytree(tiny_bert, v1)
    (v1 / "ACTIVE").write_text("finbert_psx_ft_v1")
    from sentiment.inference import STACKED_CALIBRATOR_FILENAME, SentimentInferenceEngine
    from sentiment.stacked_calibrator import CLASSES, StackedSentimentCalibrator

    X = np.random.default_rng(0).normal(size=(30, 6))
    StackedSentimentCalibrator().fit(X, np.array(CLASSES * 10)).save(s.models_dir / STACKED_CALIBRATOR_FILENAME)
    eng = SentimentInferenceEngine(backend="finbert", settings=s)
    assert eng.using_finetuned and eng.stacker is None
    pred = eng.predict_batch(["company profit surges"])[0]
    assert abs(sum(pred.probabilities.values()) - 1) < 1e-4
    (v1 / "ACTIVE").unlink()
    assert SentimentInferenceEngine(backend="finbert", settings=s).stacker is not None
