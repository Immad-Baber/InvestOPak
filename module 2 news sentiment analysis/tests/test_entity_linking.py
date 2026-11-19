"""Tests for PSX ticker matching, ambiguous names, historical renames, multi-company & relevance."""

from __future__ import annotations

from entity_linking.relevance_classifier import RelevanceClassifier
from entity_linking.ticker_mapper import PSXTickerMapper


def test_ambiguous_words_do_not_trigger_false_tickers():
    clf = RelevanceClassifier()
    # Contains "oil", "gas", "power", "unity", "pace", "net", "image", "lucky", "service" in ordinary prose
    res = clf.link_and_classify(
        headline="Global oil and gas unity shows slow pace for net power image and lucky service",
        body="Analysts discussed international weather patterns without mentioning any listed Pakistani firm.",
    )
    assert res.companies == []


def test_historical_ticker_renames_and_aliases():
    mapper = PSXTickerMapper()
    assert mapper.resolve_ticker("SHEL") == "WAFI"
    assert mapper.resolve_ticker("FFBL") == "FFC"
    assert mapper.resolve_ticker("BYCO") == "CNERGY"
    assert mapper.resolve_ticker("KESC") == "KEL"

    clf = RelevanceClassifier()
    res = clf.link_and_classify(
        headline="Shell Pakistan rebrands operations while K-Electric tariff review continues",
        body="Byco Petroleum historical refinery upgrades were also cited alongside Mari Petroleum earnings.",
    )
    tickers = {c.ticker for c in res.companies}
    assert {"WAFI", "KEL", "CNERGY", "MARI"}.issubset(tickers)


def test_multi_company_article_and_relevance_tiers():
    clf = RelevanceClassifier()
    res = clf.link_and_classify(
        headline="OGDC and PPL post higher quarterly earnings on strong exploration output",
        body=(
            "Oil and Gas Development Company and Pakistan Petroleum Limited delivered robust quarterly results. "
            "In the broader market roundup, brief trading volume was also noted in Lucky Cement, "
            "Engro Fertilizers, Hub Power, and Systems Limited."
        ),
    )
    by_t = {c.ticker: c for c in res.companies}
    assert "OGDC" in by_t and by_t["OGDC"].relevance == "PRIMARY"
    assert "PPL" in by_t and by_t["PPL"].relevance == "PRIMARY"
    # Body-only single mentions in a 6-company roundup should be INCIDENTAL
    assert by_t["LUCK"].relevance == "INCIDENTAL"
    assert by_t["SYS"].relevance == "INCIDENTAL"
    assert res.scope == "COMPANY_SPECIFIC"


def test_sector_wide_and_market_wide_scopes():
    clf = RelevanceClassifier()
    sec_res = clf.link_and_classify("Cement dispatches drop 12% YoY in October across northern plants")
    assert sec_res.scope == "SECTOR_WIDE"
    assert "Cement" in sec_res.sectors

    mkt_res = clf.link_and_classify("PSX KSE-100 benchmark index closes 600 points higher amid IMF optimism")
    assert mkt_res.scope == "MARKET_WIDE"
