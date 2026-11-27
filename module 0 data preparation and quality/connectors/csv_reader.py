"""Read-only CSV / CSV.GZ reader with chunking and SHA-256 hashing."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Iterator, Optional

import pandas as pd


def compute_file_sha256(path: Path, max_bytes: Optional[int] = None) -> str:
    """Compute SHA-256 hash of a source file in streaming chunks without modifying it."""
    h = hashlib.sha256()
    read_so_far = 0
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            if max_bytes is not None and read_so_far + len(chunk) > max_bytes:
                h.update(chunk[: max_bytes - read_so_far])
                break
            h.update(chunk)
            read_so_far += len(chunk)
    return h.hexdigest()


def read_csv_readonly(path: Path, nrows: Optional[int] = None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"CSV source not found: {path}")
    return pd.read_csv(path, low_memory=False, nrows=nrows)


def iter_csv_chunks_readonly(path: Path, chunksize: int = 50_000) -> Iterator[pd.DataFrame]:
    if not path.exists():
        raise FileNotFoundError(f"CSV source not found: {path}")
    yield from pd.read_csv(path, chunksize=chunksize, low_memory=False)
