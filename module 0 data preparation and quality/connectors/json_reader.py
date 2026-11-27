"""Read-only JSON & JSONL connectors."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, List


def read_json_readonly(path: Path) -> Any:
    if not path.exists():
        raise FileNotFoundError(f"JSON source not found: {path}")
    return json.loads(path.read_text(encoding="utf-8", errors="ignore"))


def read_jsonl_readonly(path: Path) -> List[Any]:
    return list(iter_jsonl_readonly(path))


def iter_jsonl_readonly(path: Path) -> Iterator[Any]:
    if not path.exists():
        raise FileNotFoundError(f"JSONL source not found: {path}")
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                yield json.loads(s)
            except json.JSONDecodeError:
                continue
