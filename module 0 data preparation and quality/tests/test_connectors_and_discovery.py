"""Tests for read-only DB access, SHA-256 source preservation, immutable versioning, and discovery."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from config.settings import get_settings
from connectors.database_reader import ReadOnlyDatabaseConnector
from discovery.provenance_tracker import (
    VersionedArtifactWriter,
    capture_source_manifest,
    verify_source_manifest_unchanged,
)
from discovery.repository_scanner import scan_repository_datasets


def test_readonly_database_blocks_writes(tmp_path: Path):
    db = tmp_path / "m0_ro.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE prices (sym TEXT, close REAL)")
    conn.execute("INSERT INTO prices VALUES ('OGDC', 180.5)")
    conn.commit()
    conn.close()

    ro = ReadOnlyDatabaseConnector(sqlite_path=db)
    info = ro.inspect_sqlite()
    assert info["connected"] is True and info["read_only"] is True
    assert len(ro.query_sqlite("SELECT * FROM prices")) == 1

    with pytest.raises(PermissionError):
        ro.query_sqlite("DELETE FROM prices")
    with pytest.raises(PermissionError):
        ro.query_sqlite("UPDATE prices SET close = 0")


def test_source_hash_preservation_and_immutable_versioning(tmp_path: Path):
    src_file = tmp_path / "original.csv"
    pd.DataFrame([{"a": 1, "b": 2}]).to_csv(src_file, index=False)

    manifest = capture_source_manifest([src_file], tmp_path / "manifest.json")
    check1 = verify_source_manifest_unchanged(manifest)
    assert check1["all_sources_preserved"] is True

    # Test immutable versioning refuses silent overwrite
    writer = VersionedArtifactWriter(tmp_path / "cleaned", dataset_version="v1.0.0")
    df = pd.DataFrame([{"x": 10}])
    meta = writer.write_dataframe(df, "test_ds", [src_file], {"rule": "strict"}, original_row_count=1)
    assert Path(meta.output_path).exists()
    assert meta.dataset_version == "v1.0.0"

    with pytest.raises(FileExistsError):
        writer.write_dataframe(df, "test_ds", [src_file], {"rule": "strict"}, original_row_count=1)

    # New version succeeds cleanly without touching v1.0.0
    writer_v2 = VersionedArtifactWriter(tmp_path / "cleaned", dataset_version="v1.0.1")
    meta2 = writer_v2.write_dataframe(df, "test_ds", [src_file], {"rule": "strict"}, original_row_count=1)
    assert Path(meta2.output_path).exists()

    # Original file remains bit-for-bit untouched
    assert verify_source_manifest_unchanged(manifest)["all_sources_preserved"] is True


def test_repository_scanner_discovers_real_readonly_sources():
    settings = get_settings()
    scan = scan_repository_datasets(settings)
    assert scan["individual_files_count"] > 10
    assert scan["collection_folders_count"] >= 3
