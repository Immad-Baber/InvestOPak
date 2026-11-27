"""Sector-name matching used by the /news/{ticker} sector fallback."""

from api.router import _sector_matches, _sector_tokens


def test_sector_names_match_despite_case_and_wording():
    assert _sector_matches(_sector_tokens("Commercial Banks"), "COMMERCIAL BANKS")
    assert _sector_matches(_sector_tokens("Oil & Gas Exploration Companies"), "Oil & Gas Exploration & Marketing")


def test_different_sectors_do_not_match():
    assert not _sector_matches(_sector_tokens("Cement"), "Commercial Banks")
    assert not _sector_matches(_sector_tokens("Oil & Gas Marketing Companies"), "Gold & Forex / Macro")
