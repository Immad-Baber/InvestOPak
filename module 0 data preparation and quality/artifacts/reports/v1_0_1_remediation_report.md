# InvestOPak Module 0 — v1.0.1 Data Quality Remediation Report

**Generated (UTC)**: `2026-11-18T09:09:19.483706+00:00`  
**New Dataset Version**: `v1.0.1` (`v1.0.0` & all original sources verified bit-for-bit preserved: `True` across `52` files)

## 1. Executive Remediation Comparison (`v1.0.0` → `v1.0.1`)

| Quality Issue | v1.0.0 (Before) | v1.0.1 (After) | Traceable Evidence & Disposition |
|---|---:|---:|---|
| **Market Same-Ticker-Date Conflicts** | 13,918 | **0** | Pre-merger `FFBL` & `NIB` isolated as distinct pre-merger trading entities |
| **Market Cross-Source Close Diffs (>2%)** | 4,785 | **745** | Quarantined 19,353 proven-corrupt `backend_csv` rows |
| **Market `SUSPECTED_ERROR` Jumps (>200%)** | 473 | **11** | Eliminated `backend_csv` stitched-ticker corruption; preserved real `postgresql` bars |
| **Mis-mapped Bank Financials (ABL/BOP/UBL)** | 57 quarantined, 0 SBP bank replacements | **100 official SBP bank rows** (15 ABL/BOP/UBL) | Extracted from official `sbp_fsa_financial_sector_2021_2025.xlsx` Sheet '1' (2021–2025), accounting identity `99/99` verified |
| **Balance-Sheet Identity Mismatches (>2%)** | 90 (all 100% error) | **0** | Quarantined 90 corrupt `A == L == E` placeholder rows |
| **PIT Fundamental Duplicate Keys** | 96 | **0** | Disambiguated Q1/Q2/Q3 comparative reprints & canonicalized primary company-period keys |
| **PIT-Verified Fundamental Rows (All Sources)** | 318 | **1,426** | Recovered **1,108** real publication dates from official PSX DPS disclosures |
| **Canonical Unique PIT Fundamental Features** | 318 (96 dup keys) | **1,037** (`0` dup keys) | Covers **144** PSX companies with traceable announcement IDs & URLs |
| **Aligned Market-Day Rows w/ PIT Fundamentals** | 6,510 | **109,953** | Zero PIT lookahead leakage (`pit_leakage_audit.passed = True`) |

## 2. Publication Date Recovery Breakdown (Traceable PSX DPS Evidence Only)
- **Official Disclosures Indexed**: `9,188` entries across `99` PSX symbols
- **Newly Recovered from `UNKNOWN`**: **1,006**
- **Newly Recovered from `UNVERIFIED_ESTIMATE`**: **102**
- **By Disclosure Tier**: `{'REPORT_TRANSMISSION': 45, 'FINANCIAL_RESULTS_RELEASE': 1063}`
- **By Source Dataset**: `{'financial_statements_audited_timestamps': 102, 'kse100_fundamentals_annual': 452, 'kse100_fundamentals_quarterly': 321, 'kse100_fundamentals_historical_2005_2026': 166, 'sbp_fsa_financial_sector_2021_2025': 67}`
- **Remaining Uncertain (Strictly Excluded from PIT ML)**: `UNKNOWN=1,172`, `UNVERIFIED_ESTIMATE=351` (primarily pre-2015 SBP rows before PSX announcement archive start; zero dates fabricated).

## 3. Quality Gate Scorecards (`v1.0.1`)

| Dataset | Gate | Score (/100) | Critical Failures | Warnings |
|---|---|---:|---|---|
| `market_ohlcv_kse100_cleaned_v101` | **WARN** | 99.98 | None | Residual 745 postgresql-vs-sarmaaya close diffs >2% logged (down from 4,785). |
| `technical_features_cleaned_v101` | **PASS** | 99.77 | None | None |
| `fundamentals_statements_cleaned_v101` | **WARN** | 89.41 | None | PIT-verified rows expanded from 318 to 1,426 (1,037 canonical unique); 1,172 pre-2015/unmatched statements remain UNKNOWN (excluded from strict PIT ML). |
| `news_cleaned_v101` | **WARN** | 99.94 | None | 99.26% of articles remain HEADLINE_ONLY. |
| `aligned_pit_feature_view_v101` | **WARN** | 99.91 | None | Market-day rows with verified PIT fundamentals expanded from 6,510 to 109,953. |

## 4. ML Training Safety Assessment (`v1.0.1`)
- **SAFE NOW — Technical-Only & News-Metadata ML**: `market_ohlcv_kse100_cleaned.parquet` + `technical_features_cleaned.parquet` + `news_metadata_features_*.parquet` (zero warm-up bugs, zero duplicate keys, zero future leakage, corrupt `backend_csv` quarantined).
- **SAFE NOW — Strict PIT Technical + Fundamental ML (2015–2026 Verified Slice)**: `aligned_pit_feature_view.parquet` using rows where `has_verified_pit_fundamental == True` (`109,953` market-day rows backed by official PSX DPS release dates).
- **STILL UNSAFE / REQUIRES EXTERNAL EVIDENCE**: Pre-2015 SBP fundamental statements without archived PSX announcement dates (kept `is_pit_eligible=False`), and split/bonus-adjusted multi-decade return labels on tickers with residual unadjusted jumps (inspect `market_anomalies_classified.parquet` before training multi-decade price-return targets).
