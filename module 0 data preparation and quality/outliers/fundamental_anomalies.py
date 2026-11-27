"""Category C — Fundamental Outlier & Anomaly Classification (Section 9).

Classifies extreme financial ratios, large asset/revenue jumps, and accounting identity
mismatches into VERIFIED_VALID / VERIFIED_ERROR / SUSPECTED_ERROR / NEEDS_REVIEW
with explicit sector awareness (Commercial Banks vs Non-Financials).
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


def detect_fundamental_anomalies(
    cleaned_statements: pd.DataFrame,
    cleaned_ratios: pd.DataFrame | None = None,
    balance_sheet_tol: float = 0.02,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    records: List[Dict[str, Any]] = []

    if not cleaned_statements.empty:
        # 1. Accounting identity discrepancies
        a = cleaned_statements["total_assets_pkr_millions"]
        l = cleaned_statements["total_liabilities_pkr_millions"]
        e = cleaned_statements["shareholders_equity_pkr_millions"]
        bs_mask = a.notna() & l.notna() & e.notna() & (a.abs() > 1e-6)
        rel_err = ((a - (l + e)).abs() / a.abs()).where(bs_mask)

        for idx in cleaned_statements.index[rel_err > balance_sheet_tol]:
            row = cleaned_statements.loc[idx]
            err_pct = float(rel_err.loc[idx] * 100.0)
            cls = "SUSPECTED_ERROR" if err_pct > 15.0 else "NEEDS_REVIEW"
            records.append(
                {
                    "ticker": row["original_ticker"],
                    "period_end_date": row["period_end_date"],
                    "source_dataset": row["source_dataset"],
                    "anomaly_type": "balance_sheet_identity_mismatch",
                    "metric_value": round(err_pct, 2),
                    "classification": cls,
                    "rationale": f"|Assets - (Liabilities + Equity)| / Assets = {err_pct:.2f}% (minority interest, deferred items, or extraction mismatch).",
                }
            )

        # 2. Extreme YoY revenue or asset jumps (>300% or <-75%) within same source & periodicity
        ann = cleaned_statements[cleaned_statements["periodicity"] == "ANN"].sort_values(
            ["original_ticker", "source_dataset", "fiscal_year"]
        )
        for (sym, src), g in ann.groupby(["original_ticker", "source_dataset"], sort=False):
            if len(g) < 2:
                continue
            rev_chg = g["revenue_pkr_millions"].pct_change(fill_method=None)
            ast_chg = g["total_assets_pkr_millions"].pct_change(fill_method=None)
            for idx in g.index:
                rc = rev_chg.loc[idx]
                ac = ast_chg.loc[idx]
                if pd.notna(rc) and (rc > 3.0 or rc < -0.75):
                    records.append(
                        {
                            "ticker": sym,
                            "period_end_date": g.loc[idx, "period_end_date"],
                            "source_dataset": src,
                            "anomaly_type": "extreme_yoy_revenue_change",
                            "metric_value": round(float(rc * 100.0), 2),
                            "classification": "SUSPECTED_ERROR" if rc > 50.0 else "NEEDS_REVIEW",
                            "rationale": f"YoY revenue change {rc*100:.1f}%; inspect for unit shift, merger, or commercial operations launch.",
                        }
                    )
                if pd.notna(ac) and (ac > 3.0 or ac < -0.75):
                    records.append(
                        {
                            "ticker": sym,
                            "period_end_date": g.loc[idx, "period_end_date"],
                            "source_dataset": src,
                            "anomaly_type": "extreme_yoy_assets_change",
                            "metric_value": round(float(ac * 100.0), 2),
                            "classification": "SUSPECTED_ERROR" if ac > 50.0 else "NEEDS_REVIEW",
                            "rationale": f"YoY total assets change {ac*100:.1f}%; inspect for unit shift, merger, or revaluation.",
                        }
                    )

    # 3. Sector-aware ratio checks (negative P/E or negative ROE are VALID loss cases, NOT errors!)
    if cleaned_ratios is not None and not cleaned_ratios.empty:
        for row in cleaned_ratios.itertuples(index=False):
            sym = getattr(row, "original_ticker", "")
            fy = getattr(row, "fiscal_year", None)
            is_fin = bool(getattr(row, "is_financial_sector", False))
            pe = pd.to_numeric(getattr(row, "pe_ratio", np.nan), errors="coerce")
            roe = pd.to_numeric(getattr(row, "return_on_equity_pct", np.nan), errors="coerce")
            de = pd.to_numeric(getattr(row, "debt_to_equity_pct", np.nan), errors="coerce")

            if pd.notna(pe) and pe < 0:
                records.append(
                    {
                        "ticker": sym, "period_end_date": str(fy), "source_dataset": "kse100_financial_ratios",
                        "anomaly_type": "negative_pe_ratio", "metric_value": round(float(pe), 2),
                        "classification": "VERIFIED_VALID",
                        "rationale": "Negative P/E reflects net loss in fiscal year; valid financial convention (do not treat as error).",
                    }
                )
            elif pd.notna(pe) and pe > 200:
                records.append(
                    {
                        "ticker": sym, "period_end_date": str(fy), "source_dataset": "kse100_financial_ratios",
                        "anomaly_type": "very_high_pe_ratio", "metric_value": round(float(pe), 2),
                        "classification": "NEEDS_REVIEW",
                        "rationale": "P/E > 200 (near-zero positive earnings denominator); mathematically valid but requires winsorization/review before linear models.",
                    }
                )
            if pd.notna(roe) and abs(roe) > 100:
                records.append(
                    {
                        "ticker": sym, "period_end_date": str(fy), "source_dataset": "kse100_financial_ratios",
                        "anomaly_type": "extreme_roe_pct", "metric_value": round(float(roe), 2),
                        "classification": "NEEDS_REVIEW",
                        "rationale": f"ROE = {roe:.1f}%; may reflect very thin/negative equity denominator or exceptional gain.",
                    }
                )
            if pd.notna(de) and de > 500 and not is_fin:
                records.append(
                    {
                        "ticker": sym, "period_end_date": str(fy), "source_dataset": "kse100_financial_ratios",
                        "anomaly_type": "high_nonfinancial_debt_to_equity", "metric_value": round(float(de), 2),
                        "classification": "NEEDS_REVIEW",
                        "rationale": f"Non-financial Debt/Equity = {de:.1f}%; high leverage or eroded equity base.",
                    }
                )

    anom_df = pd.DataFrame(records)
    summary = {
        "total_anomalies_flagged": len(anom_df),
        "by_classification": anom_df["classification"].value_counts().to_dict() if not anom_df.empty else {},
        "by_type": anom_df["anomaly_type"].value_counts().to_dict() if not anom_df.empty else {},
    }
    return anom_df, summary
