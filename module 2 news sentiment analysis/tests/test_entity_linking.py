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
    # FFBL traded separately until its Jan-2025 merger into FFC and has its own price history
    # (to 2024-12), so its historical news must stay on FFBL rather than be moved to FFC.
    assert mapper.resolve_ticker("FFBL") == "FFBL"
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


def _tickers(headline, body=""):
    return {c.ticker: c.relevance for c in RelevanceClassifier().link_and_classify(headline, body).companies}


def test_regression_from_300_pair_manual_review():
    """Error patterns found while reviewing mapping_verification_300.csv."""
    # SYS: the bare word "systems" must never link Systems Limited (126/131 wrong links before)
    assert _tickers("Weather systems bring heavy rain to Karachi") == {}
    assert _tickers("Systems limited approves Confiz Pakistan acquisition") == {"SYS": "PRIMARY"}
    # department sports teams are not company news
    assert _tickers("Pia defeat hbl in football league") == {}
    assert _tickers("Qg to face iu in hbl pslx qualifier") == {}
    assert "HBL" in _tickers("Hbl renews psl sponsorship for rs2 billion in three year deal")
    # slug headlines are sentence case: safe tickers must match in any case
    assert _tickers("Govt appoints Mustafa Ramday as Pso chairman") == {"PSO": "PRIMARY"}
    # IMC = Islamabad Metropolitan Corporation unless the story is about cars
    assert _tickers("Imc reduce supply simly dam") == {}
    assert _tickers("Imc flags misuse of used car import scheme") == {"INDU": "PRIMARY"}
    # descriptive use, market name in brackets, overlapping names, HBL PMI
    assert _tickers("Telecom operators urge pia style reforms") == {}
    assert "PSX" not in _tickers("Weekly buzz", "Moves at the Pakistan Stock Exchange (PSX) this week")
    assert _tickers("Bank al habib bank offers higher monthly returns") == {"BAHL": "PRIMARY"}
    assert _tickers("Hbl pmi weaker new orders weigh on manufacturing") == {}
    # a person's former employer is incidental, not the subject
    assert _tickers("K electric appoints former pso md as new ceo") == {"KEL": "PRIMARY", "PSO": "INCIDENTAL"}
    # FFBL history kept separate
    assert _tickers("Corporate results fauji fertilizer bin qasim profits jump") == {"FFBL": "PRIMARY"}
