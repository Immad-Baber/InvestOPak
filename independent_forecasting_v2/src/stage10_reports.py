"""Stage 10: Independent Research Report Generators (Reports A, B, C & Consolidated Summary)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import config as cfg


def write_all_reports(master: Dict[str, Any]) -> Dict[str, str]:
    """Generate the 3 independent track reports + consolidated research summary from actual metrics."""
    r_dir = cfg.REPORTS_DIR
    r_dir.mkdir(parents=True, exist_ok=True)

    p_a = r_dir / "REPORT_A_TECHNICAL.md"
    p_b = r_dir / "REPORT_B_FUNDAMENTAL.md"
    p_c = r_dir / "REPORT_C_NEWS.md"
    p_sum = r_dir / "CONSOLIDATED_RESEARCH_SUMMARY.md"

    _write_report_a(master, p_a)
    _write_report_b(master, p_b)
    _write_report_c(master, p_c)
    _write_consolidated(master, p_sum)

    return {
        "report_a_technical": str(p_a),
        "report_b_fundamental": str(p_b),
        "report_c_news": str(p_c),
        "consolidated_summary": str(p_sum),
    }


def _write_report_a(master: Dict[str, Any], path: Path) -> None:
    ta = master["track_a_technical"]
    tech_audit = master["stage3_technical_audit"]
    tech_stats = master["stage4_track_a_stats"]
    best = ta["best_classification_family"]
    ci_f1 = ta["best_model_20d_block_ci"]["macro_f1_ci95"]
    ci_ll = ta["best_model_20d_block_ci"]["log_loss_ci95"]

    lines = [
        "# Report A — Independent Technical-Only Multi-Year Forecasting (`independent_forecasting_v2`)",
        "",
        f"- **Data Version:** `{cfg.DATA_VERSION_V2}` (from read-only Module 0 `{cfg.DATA_VERSION_UPSTREAM}`)",
        f"- **Usable 20d Clean Coverage:** `{tech_stats['eligible_20d_clean_rows']:,}` observations across `{tech_stats['eligible_20d_tickers']}` effective tickers (`{tech_stats['eligible_20d_date_range'][0]}` to `{tech_stats['eligible_20d_date_range'][1]}`)",
        f"- **Forbidden Inputs Verified:** {ta['forbidden_inputs_verified']}",
        f"- **Multi-Year Expanding Evaluation:** `{len(ta['primary_eval_years'])}` annual folds (`{ta['primary_eval_years'][0]}`–`{ta['primary_eval_years'][-1]}`)",
        f"- **Best Classification Family:** `{best}` — Pooled Macro F1 **`{ta['classification_models_2007_2026'][best]['pooled']['macro_f1']:.4f}`** (95% 20d-block CI `[{ci_f1['ci_low']}, {ci_f1['ci_high']}]`), Log Loss **`{ta['classification_models_2007_2026'][best]['pooled']['log_loss']:.4f}`** (95% CI `[{ci_ll['ci_low']}, {ci_ll['ci_high']}]`)",
        "",
        "## 1. Data Cleaning & Corporate-Action Audit",
        f"- Total OHLCV bars: `{tech_audit['stock_ohlcv_rows']:,}` | Duplicates: `{tech_audit['integrity_checks']['duplicate_ticker_dates']}` | Nonpositive prices: `{tech_audit['integrity_checks']['nonpositive_prices']}` | High < Low: `{tech_audit['integrity_checks']['high_lt_low']}` | Zero-volume bars: `{tech_audit['integrity_checks']['zero_volume_sessions']:,}` (`{tech_audit['integrity_checks']['zero_volume_pct']}%`)",
        f"- Flagged discontinuity bars (`|daily_ret| > 25%` or Module 0 anomaly): `{tech_audit['discontinuity_audit']['total_flagged_discontinuity_bars']:,}` (`{tech_audit['discontinuity_audit']['matched_near_corporate_payout_announcement']}` matched near a corporate payout announcement).",
        f"- **Corporate-Action Verdict:** {tech_audit['corporate_action_adjustment_verdict']}",
        "",
        "## 2. Classification Models (20-Session `±3%` Raw Return, Expanding 2007–2026)",
        "",
        "| Model Family | Samples | Accuracy | Bal. Acc | Pooled Macro F1 | Mean Yr F1 | Median Yr F1 | Worst Yr F1 | Std Yr F1 | Pooled Log Loss | Brier |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fam, d in ta["classification_models_2007_2026"].items():
        p = d["pooled"]
        lines.append(
            f"| `{fam}` | {p['samples']:,} | {p['accuracy']:.4f} | {p['balanced_accuracy']:.4f} | "
            f"{p['macro_f1']:.4f} | {d['mean_year_macro_f1']:.4f} | {d['median_year_macro_f1']:.4f} | "
            f"{d['worst_year_macro_f1']:.4f} | {d['std_year_macro_f1']:.4f} | {p['log_loss']:.4f} | {p['multiclass_brier']:.4f} |"
        )

    lines += [
        "",
        "## 3. Continuous 20-Session Return Regression (Expanding 2007–2026)",
        "",
        "| Regressor | Samples | MAE (%) | RMSE (%) | R² | Directional Agreement (%) | Bias (%) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for rf, rd in ta["regression_models_2007_2026"].items():
        lines.append(
            f"| `{rf}` | {rd['samples']:,} | {rd['mae_pct']:.4f} | {rd['rmse_pct']:.4f} | {rd['r2']:.4f} | {rd['directional_agreement_pct']:.2f}% | {rd['bias_pct']:+.4f} |"
        )

    lines += [
        "",
        "## 4. Expanding vs Rolling Windows (2013–2026 Common Evaluation Years)",
        "",
        "| Window Strategy | Accuracy | Bal. Acc | Pooled Macro F1 | Mean Yr F1 | Worst Yr F1 | Std Yr F1 | Pooled Log Loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for wk, wd in ta["expanding_vs_rolling_2013_2026"].items():
        lines.append(
            f"| `{wk}` | {wd['pooled_accuracy']:.4f} | {wd['pooled_balanced_accuracy']:.4f} | {wd['pooled_macro_f1']:.4f} | "
            f"{wd['mean_year_macro_f1']:.4f} | {wd['worst_year_macro_f1']:.4f} | {wd['std_year_macro_f1']:.4f} | {wd['pooled_log_loss']:.4f} |"
        )

    lines += [
        "",
        "## 5. Ex-Post Multi-Regime Performance (Best Model — Retrospective Reporting Only)",
        "",
        "| Regime Axis | Regime Label | Years | Mean Macro F1 | Min Macro F1 | Max Macro F1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for axis, grp in ta["ex_post_regime_summary"].items():
        for lbl, vals in grp.items():
            lines.append(
                f"| {axis} | `{lbl}` | {vals['years']} | {vals['mean_macro_f1']:.4f} | {vals['min_macro_f1']:.4f} | {vals['max_macro_f1']:.4f} |"
            )

    lines += [
        "",
        "## 6. Per-Year Results (2007–2026, Best Model)",
        "",
        "| Year | KSE-100 Ret (%) | KSE-100 Vol (%) | Ex-Post Regime | Eval Samples | Accuracy | Macro F1 | Log Loss |",
        "|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in ta["per_year_with_ex_post_regimes"]:
        lines.append(
            f"| {r['year']} | {r.get('kse100_return_pct', 'N/A')} | {r.get('kse100_ann_vol_pct', 'N/A')} | "
            f"`{r.get('trend_regime_ex_post', 'N/A')}` / `{r.get('vol_regime_ex_post', 'N/A')}` | "
            f"{r['eval_samples']:,} | {r['accuracy']:.4f} | {r['macro_f1']:.4f} | {r['log_loss']:.4f} |"
        )

    lines += [
        "",
        "## 7. Feature-Group Ablations (2015–2026) & Alternative Horizons / Targets (2018–2026)",
        "",
        "| Feature Group | Features | Accuracy | Pooled Macro F1 | Mean Yr F1 | Pooled Log Loss |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for g, gd in ta["feature_group_ablations_2015_2026"].items():
        lines.append(
            f"| `{g}` | {gd['feature_count']} | {gd['pooled_accuracy']:.4f} | {gd['pooled_macro_f1']:.4f} | {gd['mean_year_macro_f1']:.4f} | {gd['pooled_log_loss']:.4f} |"
        )

    lines += [
        "",
        "### Alternative Horizons (Horizon-Specific Purging, 2018–2026)",
        "",
        "| Horizon | Thresholds (%) | Purge+Embargo | Samples | Model Macro F1 | HistFreq F1 | Model Log Loss | HistFreq Log Loss |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for hk, hd in ta["alternative_horizons_2018_2026"].items():
        lines.append(
            f"| `{hk}` | `{hd['thresholds_pct']}` | {hd['purge_plus_embargo_sessions']} | {hd['samples']:,} | "
            f"{hd['best_model_macro_f1']:.4f} | {hd['hist_freq_macro_f1']:.4f} | {hd['best_model_log_loss']:.4f} | {hd['hist_freq_log_loss']:.4f} |"
        )

    lines += [
        "",
        "### Alternative 20d Target Formulations (Separate Exploratory Comparisons, 2018–2026)",
        "",
        "| Target Formulation | Samples | Model Acc | Model Macro F1 | HistFreq F1 | Model Log Loss | HistFreq Log Loss |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for tk, td in ta["alternative_target_formulations_2018_2026"].items():
        lines.append(
            f"| `{tk}` | {td['samples']:,} | {td['model_accuracy']:.4f} | {td['model_macro_f1']:.4f} | "
            f"{td['hist_freq_macro_f1']:.4f} | {td['model_log_loss']:.4f} | {td['hist_freq_log_loss']:.4f} |"
        )

    c23 = ta["comparable_2023_2026_subset_best_model"]
    lines += [
        "",
        "## 8. Benchmark Reference (`2023–2026` Subset)",
        f"- Track A best (`{best}`) on `2023–2026` full 102-ticker universe (`n = {c23['samples']:,}`): Accuracy **`{c23['accuracy']*100:.2f}%`**, Pooled Macro F1 **`{c23['macro_f1']:.4f}`**, Log Loss **`{c23['log_loss']:.4f}`**.",
        "- Prior `combined_v3` `technical_only/hist_gbdt` reference (97-ticker common cohort, `n = 81,194`): Accuracy `41.17%`, Pooled Macro F1 `0.3864`, Log Loss `1.0942`. *(Different ticker cohort size & longer 2002–2022 training history; not strictly identical cohorts.)*",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_report_b(master: Dict[str, Any], path: Path) -> None:
    tb = master["track_b_fundamental"]
    fa = master["stage3_fundamental_audit"]
    fs = master["stage4_track_b_stats"]
    pdf_a = fa["pdf_recovery_audit"]

    lines = [
        "# Report B — Independent Fundamental-Only Forecasting (`independent_forecasting_v2`)",
        "",
        f"- **Verified PIT Filings:** `{fa['unique_verified_pit_filings']:,}` unique canonical statements across `{fa['unique_canonical_tickers']}` tickers (`{fs['distinct_filings_represented_in_365d_panel']}` distinct filings represented in the 365d eligible 20d panel of `{fs['eligible_365d_20d_rows']:,}` carried market-day rows).",
        f"- **Forbidden Inputs Verified:** {tb['forbidden_inputs_verified']}",
        f"- **Accounting-Identity Recovery (`Equity = Assets - Liabilities`):** Recovered `{fa['equity_recovered_via_accounting_identity_count']:,}` previously missing equity rows strictly from verified PIT balance-sheet components (zero fabricated values).",
        f"  - `shareholders_equity` missingness: **`{fa['missingness_before_v2_pct']['shareholders_equity_pkr_millions']}%` → `{fa['missingness_after_v2_pct']['shareholders_equity_v2_pkr_millions']}%`**",
        f"  - `ROE` missingness: **`{fa['missingness_before_v2_pct']['roe_calc']}%` → `{fa['missingness_after_v2_pct']['roe_v2']}%`**",
        f"- **PDF Recovery Audit (`368` PDFs):** `{pdf_a['text_extractable_count']}` text-extractable, `{pdf_a['scanned_ocr_required_count']}` scanned image-only (queued for manual review; OCR NOT silently accepted), `{pdf_a['financial_pages_detected_count']}` with detected financial pages, `{pdf_a['eps_candidates_extracted_from_text_pdfs']}` text-PDF EPS candidates logged with page provenance in `data_v2/pdf_recovery_audit_368.csv`.",
        "",
        "## 1. Accounting-Only vs Accounting + Valuation Models (2023–2026, 20-Session `±3%`)",
        "",
        "| Feature Scope | Model Family | Samples | Accuracy | Bal. Acc | Pooled Macro F1 | Mean Yr F1 | Worst Yr F1 | Pooled Log Loss |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fam, d in tb["models_accounting_only_2023_2026"].items():
        p = d["pooled"]
        lines.append(
            f"| `accounting_only` | `{fam}` | {p['samples']:,} | {p['accuracy']:.4f} | {p['balanced_accuracy']:.4f} | {p['macro_f1']:.4f} | {d['mean_year_macro_f1']:.4f} | {d['worst_year_macro_f1']:.4f} | {p['log_loss']:.4f} |"
        )
    for fam, d in tb["models_with_valuation_2023_2026"].items():
        p = d["pooled"]
        lines.append(
            f"| `accounting_plus_valuation` | `{fam}` | {p['samples']:,} | {p['accuracy']:.4f} | {p['balanced_accuracy']:.4f} | {p['macro_f1']:.4f} | {d['mean_year_macro_f1']:.4f} | {d['worst_year_macro_f1']:.4f} | {p['log_loss']:.4f} |"
        )

    lines += [
        "",
        "## 2. Continuous 20-Session Return Regression (Fundamental-Only, 2023–2026)",
        "",
        "| Regressor | MAE (%) | RMSE (%) | R² | Directional Agreement (%) | Bias (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for rf, rd in tb["regression_models_2023_2026"].items():
        lines.append(
            f"| `{rf}` | {rd['mae_pct']:.4f} | {rd['rmse_pct']:.4f} | {rd['r2']:.4f} | {rd['directional_agreement_pct']:.2f}% | {rd['bias_pct']:+.4f} |"
        )

    lines += [
        "",
        "## 3. Staleness Policy Experiments (Full Eligible Cohort vs Common `<=90d` Intersection)",
        "",
        "| Max Age | Eligible Rows | Distinct Eval Filings | Eligible Macro F1 | Eligible Log Loss | Common `<=90d` Rows | Common Macro F1 | Common Log Loss |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sk, sd in tb["staleness_experiments"].items():
        lines.append(
            f"| `{sk}` | {sd['eligible_cohort_samples']:,} | {sd['distinct_filings_in_eval']} | "
            f"{sd['eligible_cohort_macro_f1']:.4f} | {sd['eligible_cohort_log_loss']:.4f} | "
            f"{sd['common_intersection_samples']:,} | {sd['common_intersection_macro_f1']} | {sd['common_intersection_log_loss']} |"
        )

    lines += [
        "",
        "## 4. Fundamental Horizon Comparison (20d, 60d, 120d — Horizon-Specific Purging)",
        "",
        "| Horizon | Thresholds (%) | Purge+Embargo | Samples | Model Macro F1 | HistFreq F1 | Model Log Loss | HistFreq Log Loss |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for hk, hd in tb["horizon_comparisons"].items():
        lines.append(
            f"| `{hk}` | `{hd['thresholds_pct']}` | {hd['purge_plus_embargo_sessions']} | {hd['samples']:,} | "
            f"{hd['model_macro_f1']:.4f} | {hd['hist_freq_macro_f1']:.4f} | {hd['model_log_loss']:.4f} | {hd['hist_freq_log_loss']:.4f} |"
        )

    lines += [
        "",
        "## 5. Feature-Group Ablations (Track B, 2023–2026)",
        "",
        "| Feature Group | Features | Accuracy | Pooled Macro F1 | Mean Yr F1 | Pooled Log Loss |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for g, gd in tb["feature_group_ablations"].items():
        lines.append(
            f"| `{g}` | {gd['feature_count']} | {gd['pooled_accuracy']:.4f} | {gd['pooled_macro_f1']:.4f} | {gd['mean_year_macro_f1']:.4f} | {gd['pooled_log_loss']:.4f} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_report_c(master: Dict[str, Any], path: Path) -> None:
    tc = master["track_c_news"]
    aud = tc["module2_corpus_audit"]
    ns = master["stage4_track_c_stats"]

    lines = [
        "# Report C — Independent News-Only Sentiment Audit & Forecasting (`independent_forecasting_v2`)",
        "",
        f"- **Module 2 Corpus Audited:** `{aud['canonical_articles_scored']:,}` canonical FinBERT-scored articles (`0` duplicates), `{aud['date_range'][0]}` to `{aud['date_range'][1]}`, `{aud['distinct_tickers_linked']}` distinct PSX tickers linked.",
        f"- **Text Coverage Limitation:** **`{aud['headline_only_pct']}%` HEADLINE_ONLY** (`{aud['text_coverage_distribution']['HEADLINE_ONLY']:,}` / `{aud['canonical_articles_scored']:,}`); only `{aud['text_coverage_distribution']['FULL_TEXT']}` full-text articles.",
        f"- **Company-Linked Panel Coverage:** Only **`{ns['rows_with_company_news_30d_pct']}%`** (`{ns['rows_with_company_news_30d']:,}` / `{ns['panel_rows_in_news_era']:,}`) of stock-days in the news era have >=1 company-linked article in the trailing 30 days. Missing company news is kept explicitly distinct (`has_coverage=0`, `NaN` sentiment) from neutral sentiment (`0.0`).",
        f"- **Human Sentiment Evaluation Status:** **`{aud['human_evaluation']['status']}`** (`verified_human_labels_count = {aud['human_evaluation']['verified_human_labels_count']}`). No human labels were invented; FinBERT sentiment accuracy/Macro-F1/IAA remain honestly incomplete pending human annotator submission.",
        "",
        "## 1. News-Only 20-Session Forecasting vs Baselines",
        "",
        "| Model Family | Samples | Accuracy | Bal. Acc | Pooled Macro F1 | Mean Yr F1 | Pooled Log Loss |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for fam, d in tc["models_20d"].items():
        if "pooled" not in d:
            continue
        p = d["pooled"]
        lines.append(
            f"| `{fam}` | {p['samples']:,} | {p['accuracy']:.4f} | {p['balanced_accuracy']:.4f} | {p['macro_f1']:.4f} | {d['mean_year_macro_f1']:.4f} | {p['log_loss']:.4f} |"
        )

    lines += [
        "",
        "## 2. Multi-Horizon News Forecasting (`1d`, `5d`, `10d`, `20d` — Horizon-Specific Purging)",
        "",
        "| Horizon | Thresholds (%) | Purge+Embargo | Samples | Model Macro F1 | HistFreq F1 | Model Log Loss | HistFreq Log Loss |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for hk, hd in tc["multi_horizon_news_results"].items():
        lines.append(
            f"| `{hk}` | `{hd['thresholds_pct']}` | {hd['purge_plus_embargo_sessions']} | {hd['samples']:,} | "
            f"{hd['model_macro_f1']:.4f} | {hd['hist_freq_macro_f1']:.4f} | {hd['model_log_loss']:.4f} | {hd['hist_freq_log_loss']:.4f} |"
        )

    lines += [
        "",
        "## 3. News Feature-Group Ablations (20-Session Horizon)",
        "",
        "| Feature Group | Features | Accuracy | Bal. Acc | Pooled Macro F1 | Pooled Log Loss |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for g, gd in tc["feature_group_ablations_20d"].items():
        lines.append(
            f"| `{g}` | {gd['feature_count']} | {gd['pooled_accuracy']:.4f} | {gd['pooled_balanced_accuracy']:.4f} | {gd['pooled_macro_f1']:.4f} | {gd['pooled_log_loss']:.4f} |"
        )

    cc = tc.get("company_covered_subset_20d")
    nc = tc.get("market_news_only_subset_20d")
    lines += [
        "",
        "## 4. Company-Covered vs Market-News-Only Subsets (`best_family_20d`)",
        f"- **With company news in trailing 30d (`n = {cc['samples'] if cc else 0:,}`):** Acc `{cc['accuracy'] if cc else 'N/A'}`, Macro F1 `{cc['macro_f1'] if cc else 'N/A'}`, Log Loss `{cc['log_loss'] if cc else 'N/A'}`",
        f"- **Without company news (`market news only`, `n = {nc['samples'] if nc else 0:,}`):** Acc `{nc['accuracy'] if nc else 'N/A'}`, Macro F1 `{nc['macro_f1'] if nc else 'N/A'}`, Log Loss `{nc['log_loss'] if nc else 'N/A'}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_consolidated(master: Dict[str, Any], path: Path) -> None:
    ta = master["track_a_technical"]
    tb = master["track_b_fundamental"]
    tc = master["track_c_news"]

    best_a = ta["best_classification_family"]
    best_b = tb["best_with_valuation_family"]
    best_c = tc["best_family_20d"]

    pa = ta["classification_models_2007_2026"][best_a]["pooled"]
    pb = tb["models_with_valuation_2023_2026"][best_b]["pooled"]
    pc = tc["models_20d"][best_c]["pooled"]

    lines = [
        "# Consolidated Independent Research Summary (`independent_forecasting_v2`)",
        "",
        "> **Strict Research Policy:** No combined Technical + Fundamental + News + HMM forecasting engine was trained or deployed in this phase. Each track below was trained, tuned, and evaluated independently on its own genuinely available historical coverage — do **not** treat different evaluation date ranges or cohorts as directly identical.",
        "",
        "## Independent Track Summary (Primary 20-Session `±3%` Raw-Price Return Benchmark)",
        "",
        "| Independent Track | Eval Period | Eligible Cohort | Best Family | Accuracy | Bal. Acc | Pooled Macro F1 | Pooled Log Loss | HistFreq Log Loss | Beats HistFreq LL? |",
        "|---|---|---|---|---:|---:|---:|---:|---:|:---:|",
        f"| **Track A: Technical-Only** | `{ta['primary_eval_years'][0]}–{ta['primary_eval_years'][-1]}` | `{pa['samples']:,}` rows (`102` tickers) | `{best_a}` | {pa['accuracy']:.4f} | {pa['balanced_accuracy']:.4f} | {pa['macro_f1']:.4f} | {pa['log_loss']:.4f} | {ta['classification_models_2007_2026']['hist_freq']['pooled']['log_loss']:.4f} | {'YES' if pa['log_loss'] < ta['classification_models_2007_2026']['hist_freq']['pooled']['log_loss'] else 'NO'} |",
        f"| **Track B: Fundamental-Only** | `2023–2026` | `{pb['samples']:,}` rows (`97` tickers, `{master['stage4_track_b_stats']['distinct_filings_represented_in_365d_panel']}` distinct filings) | `{best_b}` | {pb['accuracy']:.4f} | {pb['balanced_accuracy']:.4f} | {pb['macro_f1']:.4f} | {pb['log_loss']:.4f} | {tb['models_accounting_only_2023_2026']['hist_freq']['pooled']['log_loss']:.4f} | {'YES' if pb['log_loss'] < tb['models_accounting_only_2023_2026']['hist_freq']['pooled']['log_loss'] else 'NO'} |",
        f"| **Track C: News-Only** | `{tc['eval_years'][0]}–{tc['eval_years'][-1]}` | `{pc['samples']:,}` rows (only `{master['stage4_track_c_stats']['rows_with_company_news_30d_pct']}%` company-covered) | `{best_c}` | {pc['accuracy']:.4f} | {pc['balanced_accuracy']:.4f} | {pc['macro_f1']:.4f} | {pc['log_loss']:.4f} | {tc['models_20d']['hist_freq']['pooled']['log_loss']:.4f} | {'YES' if pc['log_loss'] < tc['models_20d']['hist_freq']['pooled']['log_loss'] else 'NO'} |",
        "",
        "## Year-by-Year Historical Data Coverage Matrix (2000–2026)",
        "",
        "| Year | Tickers | Sessions | OHLCV Obs | >25% Jumps | Unique PIT Filings Pub | Carried PIT Obs | News Articles | Ticker-Linked News Days |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in master["stage2_inventory"]["year_by_year_coverage_2000_2026"]:
        lines.append(
            f"| {row['year']} | {row['available_tickers']} | {row['trading_sessions']} | {row['valid_ohlcv_obs']:,} | "
            f"{row['gt25pct_discontinuity_bars']} | {row['unique_verified_fund_filings_published']} | "
            f"{row['pit_eligible_market_day_obs_carried']:,} | {row['news_canonical_articles']:,} | {row['ticker_linked_news_days']:,} |"
        )

    lines += [
        "",
        "## Key Blockers & Governance Notes",
        "1. **Zero Macroeconomic Time Series:** No SBP policy rate, CPI, KIBOR, or PKR/USD series exist in the repository.",
        "2. **No Verified Corporate-Action Adjusted Prices:** `kse100_corporate_payouts_2001_2026.csv` lacks ex-dates and split ratios; all returns remain `RAW_PRICE_RETURN`.",
        "3. **Human News Evaluation Pending:** `0` human-verified sentiment labels have been submitted in Module 2; FinBERT sentiment quality remains unverified against human annotators.",
        "4. **Previously Examined Historical Data:** All 2023–2026 historical results are research evidence; an append-only forward paper-trading ledger has been initialized under `artifacts/paper_trading_ledger/` for genuinely unseen post-`2026-10-01` PSX sessions.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
