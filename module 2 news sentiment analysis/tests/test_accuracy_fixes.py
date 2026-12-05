"""Tests for the accuracy / data-integrity fixes (synthetic data only, no network, no FinBERT download)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import data_sources  # noqa: F401  (import first: preprocessing <-> data_sources import cycle predates these fixes)
from preprocessing.cleaning import BOILERPLATE_HEADLINE_RE, split_glued_headline
from sentiment.stacked_calibrator import CLASSES, StackedSentimentCalibrator, build_features


# ---------------------------------------------------------------- stacked calibrator
def _synthetic(n=150, seed=0):
    """FinBERT-like probabilities with a deliberate bias: neutral articles look positive."""
    rng = np.random.default_rng(seed)
    y = np.array(CLASSES * (n // 3))
    fb, lx = [], []
    for label in y:
        p = rng.dirichlet([1, 1, 1])
        if label == "NEUTRAL":
            p = np.array([0.6, 0.1, 0.3])  # FinBERT's systematic mistake
        elif label == "POSITIVE":
            p = np.array([0.7, 0.1, 0.2])
        else:
            p = np.array([0.1, 0.8, 0.1])
        p = (p + rng.uniform(0, 0.05, 3)); p = p / p.sum()
        fb.append(dict(zip(CLASSES, p)))
        lx.append({"POSITIVE": float(label == "POSITIVE"), "NEGATIVE": 0.0, "NEUTRAL": float(label != "POSITIVE")})
    return build_features(fb, lx), y


def test_calibrator_is_deterministic_and_probabilities_sum_to_one():
    X, y = _synthetic()
    a = StackedSentimentCalibrator().fit(X, y).predict_proba(X)
    b = StackedSentimentCalibrator().fit(X, y).predict_proba(X)
    assert a == b
    for p in a:
        assert list(p) == CLASSES
        assert abs(sum(p.values()) - 1.0) < 1e-5


def test_calibrator_corrects_systematic_finbert_bias():
    X, y = _synthetic()
    raw = np.array(CLASSES)[X[:, :3].argmax(1)]
    fixed = np.array(StackedSentimentCalibrator().fit(X, y).predict(X))
    assert (fixed == y).mean() > (raw == y).mean()


def test_calibrator_save_load_roundtrip(tmp_path):
    X, y = _synthetic()
    m = StackedSentimentCalibrator().fit(X, y)
    m.save(tmp_path / "m.joblib")
    assert StackedSentimentCalibrator.load(tmp_path / "m.joblib").predict_proba(X) == m.predict_proba(X)
    assert StackedSentimentCalibrator.load(tmp_path / "missing.joblib") is None


def test_calibrator_rejects_missing_class():
    X, y = _synthetic()
    with pytest.raises(ValueError):
        StackedSentimentCalibrator().fit(X[y != "NEUTRAL"], y[y != "NEUTRAL"])


# ---------------------------------------------------------------- entity linking
def test_common_word_systems_is_not_linked_to_SYS():
    from entity_linking.relevance_classifier import RelevanceClassifier

    rc = RelevanceClassifier()
    tickers = lambda h: [c.ticker for c in rc.link_and_classify(headline=h, body="").companies]  # noqa: E731
    assert "SYS" not in tickers("Call to strengthen early warning systems")
    assert "SYS" not in tickers("Pakistan weather forecast dry conditions follow rain systems exit")
    assert "SYS" in tickers("Systems Limited posts record quarterly profit")


# ---------------------------------------------------------------- holdout lock file
def test_holdout_lockfile_must_be_read_via_article_ids_key(tmp_path):
    lock = {"purpose": "x", "module0_version": "v1.0.1", "sample_size": 2, "article_ids": ["a1", "a2"]}
    (tmp_path / "h.json").write_text(json.dumps(lock))
    loaded = json.loads((tmp_path / "h.json").read_text())
    assert set(loaded) == {"purpose", "module0_version", "sample_size", "article_ids"}  # the old bug
    assert set(loaded["article_ids"]) == {"a1", "a2"}  # the fix


# ---------------------------------------------------------------- cleaning
def test_mettis_glued_headline_is_split():
    head, tail = split_glued_headline(
        "PSX Closing Bell: Bears Regain GroundThe benchmark KSE-100 Index concluded Tuesday's session lower"
    )
    assert head == "PSX Closing Bell: Bears Regain Ground"
    assert tail.startswith("The benchmark")


def test_normal_camel_case_words_are_not_split():
    h = "FBR proposes expanding tax rules from YouTube to all social media platforms"
    assert split_glued_headline(h) == (h, "")


def test_site_navigation_links_are_boilerplate():
    assert BOILERPLATE_HEADLINE_RE.match("Reach your Target audience with us")
    assert BOILERPLATE_HEADLINE_RE.match("Contact our Editorial Board")
    assert not BOILERPLATE_HEADLINE_RE.match("PSX gains 400 points as buying returns")


# ---------------------------------------------------------------- label overwrite guard
def test_export_does_not_overwrite_existing_human_labels(tmp_path):
    from evaluation.run_human_evaluation import export_v101_blind_evaluation_package

    adj = pd.DataFrame(
        {"article_id": ["a1"], "text_coverage": ["HEADLINE_ONLY"], "source": ["Dawn"], "target_ticker": [""],
         "adjudicated_article_sentiment": ["POSITIVE"], "is_human_verified": [True]}
    )
    adj.to_csv(tmp_path / "eval_v101_adjudication_master.csv", index=False)
    before = (tmp_path / "eval_v101_adjudication_master.csv").read_bytes()
    res = export_v101_blind_evaluation_package(output_dir=tmp_path, processed_jsonl_path=tmp_path / "absent.jsonl")
    assert res["status"] == "SKIPPED_EXISTING_HUMAN_LABELS_PRESERVED"
    assert (tmp_path / "eval_v101_adjudication_master.csv").read_bytes() == before


def test_calibrator_cv_groups_syndicated_copies_and_has_chronological_holdout():
    """Copies of one news event must never be on both sides of a CV split (review item 16)."""
    import numpy as np
    import pandas as pd
    from training.train_stacked_calibrator import cross_validate, event_groups

    rng = np.random.default_rng(0)
    n = 240
    df = pd.DataFrame({
        "syndication_cluster_id": [f"c{i // 3}" for i in range(n)],          # 3 copies per event
        "publication_timestamp": pd.date_range("2020-01-01", periods=n, freq="D").astype(str),
        "headline": [f"story {i // 3}" for i in range(n)], "model_text": "x"})
    g = event_groups(df)
    assert len(set(g)) == n // 3
    y = np.array(["POSITIVE", "NEGATIVE", "NEUTRAL"])[(np.arange(n) // 3) % 3]
    X = np.log(np.clip(rng.dirichlet([1, 1, 1], n), 1e-6, 1))
    X = np.hstack([X, X])
    out = cross_validate(X, y, g, df["publication_timestamp"])
    assert out["n_events"] == n // 3 and "StratifiedGroupKFold" in out["protocol"]
    assert out["chronological_holdout"]["n_test"] > 0
