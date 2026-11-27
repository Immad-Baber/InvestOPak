"""Fine-tuning flow with a tiny stand-in BERT (same label layout as ProsusAI/finbert), fully offline.

Checks the protocol, not model quality: train on one file, test on another, three-way comparison,
bootstrap CIs, refusals (overlap / too few labels / copied labels) and activation behaviour.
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
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "company"] + [w for ws in WORDS.values() for w in ws]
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


def _sheet(n, prefix, seed, label_col, extra=None):
    rng = np.random.default_rng(seed)
    labels = np.array(["POSITIVE", "NEGATIVE", "NEUTRAL"] * (n // 3))
    heads = [f"company {rng.choice(WORDS[l])} {rng.choice(WORDS[l])}" for l in labels]
    df = pd.DataFrame({"article_id": [f"{prefix}{i}" for i in range(len(labels))], "headline": heads,
                       label_col: labels, "is_human_verified": True})
    for k, v in (extra or {}).items():
        df[k] = v
    return df


@pytest.fixture()
def env(tmp_path, monkeypatch):
    s = dataclasses.replace(get_settings(), artifacts_dir=tmp_path, models_dir=tmp_path / "models",
                            metrics_dir=tmp_path / "metrics", labels_dir=tmp_path / "labels")
    for d in (s.models_dir, s.metrics_dir, s.labels_dir):
        d.mkdir(parents=True)
    import training.finetune_finbert_psx as ft

    monkeypatch.setattr(ft, "get_settings", lambda: s)
    monkeypatch.setitem(ft.RECIPE, "epochs", 3)
    monkeypatch.setitem(ft.RECIPE, "learning_rate", 5e-3)  # tiny model learns fast; real recipe is 2e-5
    train = _sheet(150, "tr", 1, "adjudicated_article_sentiment")
    test = _sheet(150, "te", 2, "human_verified_label")
    train.to_csv(s.labels_dir / "train.csv", index=False)
    test.to_csv(s.labels_dir / "test.csv", index=False)
    return ft, s


def test_finetune_protocol_end_to_end(env, tiny_bert):
    ft, s = env
    res = ft.main(s.labels_dir / "train.csv", s.labels_dir / "test.csv", "ai_assisted", activate=True,
                  base_model_id=tiny_bert, local_files_only=True)
    assert set(res["test_metrics"]) == {"finbert_raw", "finbert_finetuned"}  # no calibrator trained here
    assert res["train_label_source"] == "ai_assisted"
    ci = res["paired_bootstrap_95ci"]["finetuned_vs_raw"]["ci95"]
    assert ci[0] <= res["paired_bootstrap_95ci"]["finetuned_vs_raw"]["accuracy_gain"] <= ci[1]
    assert (s.models_dir / "finbert_psx_ft_v1" / "config.json").exists()
    assert json.loads((s.metrics_dir / "finetune_psx_results.json").read_text())["test_file"] == "test.csv"
    # The easy synthetic task must be learned, so the fine-tuned model wins and is activated.
    assert res["finetuned_wins_on_macro_f1"] and res["activated"]


def test_engine_uses_activated_model_and_disables_calibrator(env, tiny_bert):
    ft, s = env
    ft.main(s.labels_dir / "train.csv", s.labels_dir / "test.csv", "human", activate=True,
            base_model_id=tiny_bert, local_files_only=True)
    from sentiment.inference import STACKED_CALIBRATOR_FILENAME, SentimentInferenceEngine
    from sentiment.stacked_calibrator import CLASSES, StackedSentimentCalibrator

    X = np.random.default_rng(0).normal(size=(30, 6))
    StackedSentimentCalibrator().fit(X, np.array(CLASSES * 10)).save(s.models_dir / STACKED_CALIBRATOR_FILENAME)
    eng = SentimentInferenceEngine(backend="finbert", settings=s)
    assert eng.using_finetuned and eng.stacker is None
    assert eng.active_model_version == "finbert_psx_ft_v1"
    pred = eng.predict_batch(["company profit surges"])[0]
    assert abs(sum(pred.probabilities.values()) - 1) < 1e-4

    (s.models_dir / "finbert_psx_ft_v1" / "ACTIVE").unlink()  # switching back is just deleting the file
    eng2 = SentimentInferenceEngine(backend="finbert", settings=s)
    assert not eng2.using_finetuned and eng2.stacker is not None


def test_refuses_overlap_small_test_and_copied_labels(env, tiny_bert):
    ft, s = env
    test = pd.read_csv(s.labels_dir / "test.csv")
    test.iloc[:5].assign(article_id=lambda d: "tr" + d.index.astype(str)).pipe(
        lambda d: pd.concat([d, test.iloc[5:]])).to_csv(s.labels_dir / "overlap.csv", index=False)
    with pytest.raises(SystemExit, match="also training"):
        ft.main(s.labels_dir / "train.csv", s.labels_dir / "overlap.csv", "human", False, tiny_bert, True)
    test.iloc[:60].to_csv(s.labels_dir / "small.csv", index=False)
    with pytest.raises(SystemExit, match="too small"):
        ft.main(s.labels_dir / "train.csv", s.labels_dir / "small.csv", "human", False, tiny_bert, True)

    # Copy guard: make "raw FinBERT" predict exactly the test labels, as when labels are copied from it.
    gold = dict(zip(test["headline"], test["human_verified_label"]))
    import training.finetune_finbert_psx as ftmod

    def fake_probs(model, texts):
        return [{c: float(c == gold[t]) for c in ("POSITIVE", "NEGATIVE", "NEUTRAL")} for t in texts]

    original = ftmod._probs
    ftmod._probs = fake_probs
    try:
        with pytest.raises(SystemExit, match="look copied"):
            ft.main(s.labels_dir / "train.csv", s.labels_dir / "test.csv", "human", False, tiny_bert, True)
    finally:
        ftmod._probs = original
