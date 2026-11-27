"""Read-only Parquet and Excel connectors."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def read_parquet_readonly(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Parquet source not found: {path}")
    return pd.read_parquet(path)


def inspect_excel_readonly(path: Path) -> Dict[str, Any]:
    """Inspect sheet names and dimensions of an Excel workbook strictly read-only."""
    if not path.exists():
        raise FileNotFoundError(f"Excel source not found: {path}")
    try:
        xl = pd.ExcelFile(path)
        sheets: List[Dict[str, Any]] = []
        for name in xl.sheet_names[:10]:
            df_head = xl.parse(name, nrows=5)
            sheets.append({"sheet": name, "columns_sample": [str(c) for c in df_head.columns[:12]], "col_count": len(df_head.columns)})
        xl.close()
        return {"sheet_count": len(xl.sheet_names), "sheets_preview": sheets, "error": None}
    except Exception as exc:
        return {"sheet_count": 0, "sheets_preview": [], "error": f"{type(exc).__name__}: {exc}"}
