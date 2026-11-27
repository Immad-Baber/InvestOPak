"""Tests for read-only database access, dataset loading, schema mapping, and source preservation."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from config.settings import get_settings
from data_sources.database_reader import ReadOnlyDatabaseReader
from data_sources.dataset_loader import CompanyMetadataLoader, NewsDatasetLoader
from data_sources.schema_mapper import SchemaMapper

# These tests read the real, read-only datasets in `psx all data/`, which live outside the repo.
requires_psx_all_data = pytest.mark.skipif(
    not get_settings().psx_all_data_dir.exists(),
    reason="`psx all data/` folder not found next to the repository",
)



def test_sqlite_readonly_enforces_no_writes(tmp_path: Path):
    db = tmp_path / "ro_test.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE news_test (id INTEGER PRIMARY KEY, headline TEXT)")
    conn.execute("INSERT INTO news_test VALUES (1, 'OGDC profit rises 15%')")
    conn.commit()
    conn.close()

    reader = ReadOnlyDatabaseReader(sqlite_path=db)
    audit = reader.audit_sqlite()
    assert audit.connected is True
    assert audit.read_only_enforced is True
    assert "news_test" in audit.news_candidate_tables

    df = reader.query_sqlite("SELECT * FROM news_test")
    assert len(df) == 1

    # Write queries MUST be blocked
    with pytest.raises(PermissionError):
        reader.query_sqlite("DELETE FROM news_test")
    with pytest.raises(PermissionError):
        reader.query_sqlite("INSERT INTO news_test VALUES (2, 'bad')")
    with pytest.raises(PermissionError):
        reader.query_sqlite("DROP TABLE news_test")


def test_schema_mapper_heterogeneous_formats():
    row_corpus = {
        "news_id": "profit_001",
        "source": "Profit by Pakistan Today",
        "published_at": "2026-10-12",
        "headline": "Lucky Cement profit rises 18%",
        "summary": "Lucky Cement profit rises 18%",  # duplicate of headline
        "url": "https://profit.pakistantoday.com.pk/2026/10/12/lucky-cement",
        "tickers": "LUCK",
        "sentiment_label": "Bullish",
    }
    art = SchemaMapper.map_record(row_corpus, dataset_origin="synthetic_corpus")
    assert art.article_id == "profit_001"
    assert art.headline == "Lucky Cement profit rises 18%"
    assert art.summary == ""  # collapsed because identical to headline
    assert art.existing_sentiment_is_verified is False
    assert art.existing_tickers == ["LUCK"]

    row_clean = {
        "article_id": "42",
        "headline": "HBL announces cash dividend",
        "summary": "...",
        "article_text": "Habib Bank Limited announced a Rs 4.00 per share interim cash dividend after strong Q3 profit growth.",
        "publisher": "Business Recorder",
        "url": "https://www.brecorder.com/news/12345",
        "published_at": "2026-10-15 11:00:00+05:00",
    }
    art2 = SchemaMapper.map_record(row_clean, dataset_origin="synthetic_clean")
    assert art2.article_id == "synthetic_clean:42"
    assert art2.summary == ""
    assert "Habib Bank Limited" in art2.body


@requires_psx_all_data
def test_dataset_loader_chunks_and_company_metadata(tmp_path: Path):
    csv_file = tmp_path / "synthetic_news.csv"
    pd.DataFrame(
        [
            {"headline": f"PSX synthetic story {i}", "published_at": "2026-05-01", "source": "TestSource", "url": f"https://ex.com/{i}"}
            for i in range(15)
        ]
    ).to_csv(csv_file, index=False)

    loader = NewsDatasetLoader()
    chunks = list(loader.iter_file_chunks(csv_file, chunk_size=6))
    assert [len(c) for c in chunks] == [6, 6, 3]

    meta_loader = CompanyMetadataLoader()
    companies = meta_loader.load_companies()
    assert len(companies) >= 100
    assert "OGDC" in companies
    assert "HBL" in companies


@requires_psx_all_data
def test_original_readonly_datasets_preserved():
    """Verify read-only source files exist and are readable without modification."""
    settings = get_settings()
    files = settings.discover_readonly_news_files()
    assert "master_news_corpus_complete" in files
    p = files["master_news_corpus_complete"]
    h1 = hashlib.md5(p.read_bytes()[:4096]).hexdigest()
    loader = NewsDatasetLoader(settings)
    chunks = list(loader.iter_file_chunks(p, chunk_size=10))
    assert len(chunks[0]) == 10
    h2 = hashlib.md5(p.read_bytes()[:4096]).hexdigest()
    assert h1 == h2
