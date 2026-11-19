"""Provenance tracking, SHA-256 source manifests, and immutable dataset versioning."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import pandas as pd

from connectors.csv_reader import compute_file_sha256


@dataclass
class DatasetVersionMetadata:
    dataset_name: str
    dataset_version: str
    transformation_version: str
    processing_timestamp_utc: str
    source_file_paths: List[str]
    source_file_hashes: Dict[str, str]
    cleaning_config: Dict[str, Any]
    original_row_count: int
    cleaned_row_count: int
    quarantined_row_count: int
    duplicate_count: int
    output_path: str
    known_limitations: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def capture_source_manifest(
    paths: Sequence[Path],
    output_manifest_path: Path,
    hash_large_files_prefix_bytes: Optional[int] = 10 * 1024 * 1024,
) -> Dict[str, Any]:
    """Capture SHA-256 hashes & file sizes of read-only sources before/after pipeline runs."""
    entries: Dict[str, Dict[str, Any]] = {}
    for p in paths:
        if not p.exists() or not p.is_file():
            continue
        size = p.stat().st_size
        max_b = hash_large_files_prefix_bytes if size > 25 * 1024 * 1024 else None
        entries[str(p)] = {
            "size_bytes": size,
            "mtime_epoch": p.stat().st_mtime,
            "sha256": compute_file_sha256(p, max_bytes=max_b),
            "hash_scope": "first_10mb" if max_b else "full_file",
        }
    manifest = {
        "captured_at_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(entries),
        "files": entries,
    }
    output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
    output_manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def verify_source_manifest_unchanged(before_manifest: Dict[str, Any]) -> Dict[str, Any]:
    """Verify every tracked original source file has identical size & SHA-256 hash after run."""
    changed: List[str] = []
    missing: List[str] = []
    checked = 0
    for path_str, info in before_manifest.get("files", {}).items():
        p = Path(path_str)
        if not p.exists():
            missing.append(path_str)
            continue
        checked += 1
        max_b = 10 * 1024 * 1024 if info.get("hash_scope") == "first_10mb" else None
        cur_hash = compute_file_sha256(p, max_bytes=max_b)
        if cur_hash != info["sha256"] or p.stat().st_size != info["size_bytes"]:
            changed.append(path_str)
    return {
        "checked_files": checked,
        "changed_files": changed,
        "missing_files": missing,
        "all_sources_preserved": len(changed) == 0 and len(missing) == 0,
    }


class VersionedArtifactWriter:
    """Writes immutable versioned Parquet/CSV datasets with mandatory provenance metadata.

    Refuses to silently overwrite an existing dataset version unless `allow_overwrite=True`
    is explicitly passed by the caller.
    """

    def __init__(
        self,
        base_dir: Path,
        dataset_version: str = "v1.0.0",
        transformation_version: str = "module0_pipeline_v1",
    ) -> None:
        self.base_dir = Path(base_dir)
        self.dataset_version = dataset_version
        self.transformation_version = transformation_version

    def write_dataframe(
        self,
        df: pd.DataFrame,
        dataset_name: str,
        source_paths: Sequence[Path],
        cleaning_config: Dict[str, Any],
        original_row_count: int,
        quarantined_row_count: int = 0,
        duplicate_count: int = 0,
        known_limitations: Optional[List[str]] = None,
        file_format: str = "parquet",
        allow_overwrite: bool = False,
    ) -> DatasetVersionMetadata:
        ver_dir = self.base_dir / self.dataset_version
        ver_dir.mkdir(parents=True, exist_ok=True)

        ext = ".parquet" if file_format == "parquet" else ".csv"
        out_path = ver_dir / f"{dataset_name}{ext}"
        meta_path = ver_dir / f"{dataset_name}.metadata.json"

        if out_path.exists() and not allow_overwrite:
            raise FileExistsError(
                f"Immutable version already exists: {out_path}. "
                "Increment dataset_version or explicitly approve overwrite."
            )

        if file_format == "parquet":
            df.to_parquet(out_path, index=False)
        else:
            df.to_csv(out_path, index=False, encoding="utf-8")

        hashes: Dict[str, str] = {}
        for sp in source_paths:
            if sp.exists() and sp.is_file():
                max_b = 10 * 1024 * 1024 if sp.stat().st_size > 25 * 1024 * 1024 else None
                hashes[str(sp)] = compute_file_sha256(sp, max_bytes=max_b)

        meta = DatasetVersionMetadata(
            dataset_name=dataset_name,
            dataset_version=self.dataset_version,
            transformation_version=self.transformation_version,
            processing_timestamp_utc=datetime.now(timezone.utc).isoformat(),
            source_file_paths=[str(sp) for sp in source_paths],
            source_file_hashes=hashes,
            cleaning_config=cleaning_config,
            original_row_count=int(original_row_count),
            cleaned_row_count=int(len(df)),
            quarantined_row_count=int(quarantined_row_count),
            duplicate_count=int(duplicate_count),
            output_path=str(out_path),
            known_limitations=list(known_limitations or []),
        )
        meta_path.write_text(json.dumps(meta.to_dict(), indent=2), encoding="utf-8")
        return meta
