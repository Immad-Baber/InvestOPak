"""Tests for text cleaning, financial token preservation, language detection, and deduplication."""

from __future__ import annotations

from data_sources.schema_mapper import CanonicalArticle
from preprocessing.cleaning import ArticleCleaner, normalize_url, parse_timestamp_pkt
from preprocessing.deduplication import ArticleDeduplicator
from preprocessing.language_detection import detect_language, evaluate_language_detector
from preprocessing.text_normalization import normalize_financial_text


def test_financial_text_normalization_preserves_critical_tokens():
    raw = "<p>OGDC&nbsp;net profit <b>did not</b> decline; EPS rose 14.5% to Rs. 28.40 ($1.2bn) &amp; dividend announced!</p>"
    clean = normalize_financial_text(raw)
    assert "<p>" not in clean and "<b>" not in clean
    assert "did not" in clean
    assert "decline" in clean
    assert "14.5%" in clean
    assert "Rs. 28.40" in clean
    assert "$1.2bn" in clean
    assert "dividend" in clean


def test_timestamp_and_url_normalization():
    # Handles smashed Business Recorder timestamp format
    ts1 = parse_timestamp_pkt("12 Oct, 202604:28pm")
    assert ts1 is not None and ts1.endswith("+05:00") and "2026-10-12" in ts1

    # Date-only normalized with PKT offset
    ts2 = parse_timestamp_pkt("2025-03-14")
    assert ts2 == "2025-03-14T00:00:00+05:00"

    # Missing/garbage returns None (never fabricated)
    assert parse_timestamp_pkt(None) is None
    assert parse_timestamp_pkt("not-a-date") is None

    # URL canonicalization strips tracking params
    u1 = normalize_url("https://www.dawn.com/news/12345/?utm_source=twitter&fbclid=abc#top")
    u2 = normalize_url("https://dawn.com/news/12345")
    assert u1 == u2


def test_language_detection_english_urdu_roman_mixed_unknown():
    en = detect_language("Pakistan Stock Exchange KSE-100 index surges 950 points after SBP rate cut")
    assert en.language == "en" and en.confidence >= 0.7

    ur = detect_language("پاکستان اسٹاک ایکسچینج میں زبردست تیزی، کے ایس ای ہنڈریڈ انڈیکس میں اضافہ")
    assert ur.language == "ur" and ur.urdu_script_ratio > 0.8

    roman = detect_language("Aaj stock mandi mein bohat tezi rahi aur munafa mein izafa hua hai")
    assert roman.language == "roman_ur"

    mixed = detect_language("PSX KSE-100 index jumped 500 points پاکستان اسٹاک ایکسچینج میں تیزی")
    assert mixed.language == "MIXED"

    unk = detect_language("12345 ---")
    assert unk.language == "UNKNOWN"

    ev = evaluate_language_detector([
        ("OGDC posts record profit in Q3 FY26", "en"),
        ("اسٹیٹ بینک نے شرح سود میں کمی کر دی", "ur"),
        ("Aaj karobar mein nuqsan hua hai aur qeemtain kam hui hain", "roman_ur"),
    ])
    assert ev["accuracy"] == 1.0


def test_exact_and_near_duplicate_syndication_clustering():
    cleaner = ArticleCleaner()
    arts = [
        CanonicalArticle(
            article_id="a1",
            headline="SBP cuts key policy rate by 100 basis points to 11 percent amid easing inflation",
            summary="",
            body="The State Bank of Pakistan Monetary Policy Committee cut the policy rate by 100 bps to 11 percent citing lower inflation readings and improved external accounts.",
            raw_published_at="2026-09-15",
            source="DAWN",
            url="https://www.dawn.com/news/9001",
            dataset_origin="test",
        ),
        CanonicalArticle(
            article_id="a2_exact_url",
            headline="SBP cuts key policy rate by 100 basis points to 11 percent amid easing inflation",
            summary="",
            body="",
            raw_published_at="2026-09-15",
            source="DAWN",
            url="https://dawn.com/news/9001?utm_source=feed",
            dataset_origin="test",
        ),
        CanonicalArticle(
            article_id="a3_syndicated_near_dup",
            headline="SBP cuts key policy rate by 100 basis points to 11 percent amid easing inflation",
            summary="",
            body="The State Bank of Pakistan Monetary Policy Committee cut the policy rate by 100 bps to 11 percent citing lower inflation readings and improved external accounts across Pakistan.",
            raw_published_at="2026-09-15",
            source="Business Recorder",
            url="https://brecorder.com/news/5555",
            dataset_origin="test",
        ),
        CanonicalArticle(
            article_id="a4_distinct",
            headline="Lucky Cement commissions new solar power plant in Pezu",
            summary="",
            body="",
            raw_published_at="2026-09-16",
            source="Profit",
            url="https://profit.pakistantoday.com.pk/lucky-solar",
            dataset_origin="test",
        ),
    ]
    cleaned = cleaner.clean_batch(arts)
    res = ArticleDeduplicator(jaccard_threshold=0.70).deduplicate(cleaned)
    assert res.unique_clusters == 2
    assert res.exact_duplicates >= 1

    by_id = {a.article_id: a for a in res.articles}
    assert by_id["a1"].syndication_cluster_id == by_id["a2_exact_url"].syndication_cluster_id
    assert by_id["a1"].syndication_cluster_id == by_id["a3_syndicated_near_dup"].syndication_cluster_id
    assert by_id["a1"].syndication_cluster_id != by_id["a4_distinct"].syndication_cluster_id
    assert by_id["a1"].text_coverage == "FULL_TEXT"
    assert by_id["a4_distinct"].text_coverage == "HEADLINE_ONLY"
