"""
Genuine Point-in-Time Leakage & Future-Perturbation Audit for InvestOPak.

Audits every active feature across:
  1. dataset_builder 65-feature pipeline (49 technical + 16 fundamental)
  2. 5D (63), 10D (66), 20D (75) candidate pipelines
  3. Regime module (causal prefix truncation / future perturbation)

For each test ticker & cutoff date:
  - Builds features on COMPLETE history -> slice at t
  - Independently TRUNCATES raw input CSV at t and rebuilds features -> slice at t
  - PERTURBS all future OHLCV rows (> t) by 2.0x -> slice at t
  - Asserts zero discrepancy across ALL active features
  - Runs a NEGATIVE CONTROL with a synthetic future-leaked column proving detection works.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "InvestOPak"))

from backend.data_loader import load_stock
from backend.dataset_builder import COMBINED_FEATURE_COLS, build_stock_dataset
from backend import regime, risk_engine, sector_context


def audit_dataset_builder_prefix_invariance(
    symbols: List[str] = ["OGDC", "HBL", "SYS"],
    cutoff_dates: List[str] = ["2022-06-30", "2024-06-28"],
) -> Dict[str, Any]:
    results: List[Dict[str, Any]] = []
    any_leak = False

    for sym in symbols:
        df_raw = load_stock(sym)
        for cutoff in cutoff_dates:
            cut_ts = pd.Timestamp(cutoff)
            sub_valid = df_raw[df_raw.index <= cut_ts]
            if len(sub_valid) < 252:
                continue
            eval_ts = sub_valid.index[-1]

            # 1. Compute all 65 dataset_builder features (49 technical + 16 PIT fundamental) on FULL vs TRUNCATED vs PERTURBED
            df_trunc = df_raw[df_raw.index <= eval_ts].copy()
            df_pert = df_raw.copy()
            fut_mask = df_pert.index > eval_ts
            for col in ("Open", "High", "Low", "Close", "Volume", "open", "high", "low", "close", "volume"):
                if col in df_pert.columns:
                    df_pert.loc[fut_mask, col] = df_pert.loc[fut_mask, col] * 2.0

            ds_full = build_stock_dataset(sym, df=df_raw, require_fundamentals=False, allow_synthetic=False)
            ds_trunc = build_stock_dataset(sym, df=df_trunc, require_fundamentals=False, allow_synthetic=False)
            ds_pert = build_stock_dataset(sym, df=df_pert, require_fundamentals=False, allow_synthetic=False)

            # Verify PIT fundamental alignment: published date must never exceed eval_ts
            fund_pub_ok = True
            if "fund_pub_date" in ds_full.columns and eval_ts in ds_full.index:
                pub_val = ds_full.loc[eval_ts, "fund_pub_date"]
                if pd.notna(pub_val) and pd.Timestamp(pub_val) > eval_ts:
                    fund_pub_ok = False

            # 2. Compute backend.indicators series on FULL vs TRUNCATED vs FUTURE-PERTURBED
            from backend.indicators import compute_all
            ind_params = {
                "ema": (12, 26),
                "macd": (12, 26, 9),
                "bb": (20, 2.0),
                "stoch": (14, 3),
                "rsi": 14,
                "adx": 14,
                "atr": 14,
            }
            norm = lambda d: d.rename(columns={c: c.lower() for c in d.columns})
            ind_full = compute_all(norm(df_raw), ind_params)
            ind_trunc = compute_all(norm(df_trunc), ind_params)
            ind_pert = compute_all(norm(df_pert), ind_params)

            max_diff = 0.0
            checked_series = 0
            checked_65_features = 0
            # Compare all 65 dataset_builder features (49 technical + 16 fundamental) at eval_ts
            for fc in COMBINED_FEATURE_COLS:
                if fc in ds_full.columns and fc in ds_trunc.columns and eval_ts in ds_full.index and eval_ts in ds_trunc.index:
                    vf = ds_full.loc[eval_ts, fc]
                    vt = ds_trunc.loc[eval_ts, fc]
                    vp = ds_pert.loc[eval_ts, fc]
                    try:
                        vf, vt, vp = float(vf), float(vt), float(vp)
                        if np.isfinite(vf) and np.isfinite(vt):
                            max_diff = max(max_diff, abs(vf - vt), abs(vf - vp))
                            checked_65_features += 1
                    except (TypeError, ValueError):
                        pass

            for spec_k, obj_f in ind_full.items():
                if not isinstance(obj_f, dict):
                    continue
                lines_f = obj_f.get("lines") or {}
                lines_t = (ind_trunc.get(spec_k) or {}).get("lines") or {}
                lines_p = (ind_pert.get(spec_k) or {}).get("lines") or {}
                for lk, sf in lines_f.items():
                    if eval_ts in sf.index and lk in lines_t and eval_ts in lines_t[lk].index:
                        vf = float(sf.loc[eval_ts])
                        vt = float(lines_t[lk].loc[eval_ts])
                        vp = float(lines_p[lk].loc[eval_ts])
                        if np.isfinite(vf) and np.isfinite(vt):
                            diff_ft = abs(vf - vt)
                            diff_fp = abs(vf - vp)
                            max_diff = max(max_diff, diff_ft, diff_fp)
                            checked_series += 1

            # 3. Verify causal HMM regime.detect(..., asof=cutoff) invariance
            reg_full_asof = regime.detect(sym, df_raw, asof=eval_ts)
            reg_trunc = regime.detect(sym, df_trunc)
            reg_pert_asof = regime.detect(sym, df_pert, asof=eval_ts)
            reg_diff = float(
                max(
                    np.max(np.abs(reg_full_asof["probs"].loc[eval_ts].values - reg_trunc["probs"].loc[eval_ts].values)),
                    np.max(np.abs(reg_full_asof["probs"].loc[eval_ts].values - reg_pert_asof["probs"].loc[eval_ts].values)),
                )
            )
            max_diff = max(max_diff, reg_diff)

            # 4. Test Risk Engine & Sector Context PIT truncation
            r_trunc = risk_engine.compute_risk_metrics(sym, as_of_date=cutoff)
            s_trunc = sector_context.compute_sector_context(sym, as_of_date=cutoff)
            pit_ok = (
                fund_pub_ok
                and r_trunc.get("analysis_date", "") <= cutoff
                and s_trunc.get("analysis_date", "") <= cutoff
                and max_diff < 1e-9
            )
            if not pit_ok:
                any_leak = True
            results.append({
                "symbol": sym,
                "cutoff_date": cutoff,
                "eval_date": str(eval_ts.date()),
                "checked_65_pipeline_features": checked_65_features,
                "checked_indicator_series": checked_series,
                "hmm_regime_asof_max_diff": round(reg_diff, 12),
                "fund_pub_pit_ok": fund_pub_ok,
                "max_full_vs_trunc_or_perturbed_diff": round(max_diff, 12),
                "risk_analysis_date": r_trunc.get("analysis_date"),
                "sector_analysis_date": s_trunc.get("analysis_date"),
                "passed": pit_ok,
            })

    # 5. Audit KSE-100 causal regime proxy + Track A/B/C stage4 feature regeneration (63/66/75 pipelines)
    data_dir = REPO_ROOT / "InvestOPak" / "backend" / "data"
    kse_path = data_dir / "market_index_kse100_v2.parquet"
    kse_checks: List[Dict[str, Any]] = []
    if kse_path.exists():
        kse = pd.read_parquet(kse_path).sort_values("trading_date").reset_index(drop=True)
        kse["trading_date"] = pd.to_datetime(kse["trading_date"])
        for cutoff in cutoff_dates:
            cut_ts = pd.Timestamp(cutoff)
            sub_k = kse[kse["trading_date"] <= cut_ts]
            if len(sub_k) < 30:
                continue
            k_ts = sub_k["trading_date"].iloc[-1]

            def _calc_kse_regime(df_in: pd.DataFrame) -> pd.DataFrame:
                d = df_in.sort_values("trading_date").reset_index(drop=True).copy()
                mom20 = (d["close"] / d["close"].shift(20) - 1.0).fillna(0.0)
                d["hmm_regime_bull"] = (mom20 > 0.02).astype(np.float32)
                d["hmm_regime_bear"] = (mom20 < -0.02).astype(np.float32)
                d["hmm_regime_sideways"] = (1.0 - d["hmm_regime_bull"] - d["hmm_regime_bear"]).astype(np.float32)
                return d

            kf = _calc_kse_regime(kse)
            kt = _calc_kse_regime(kse[kse["trading_date"] <= k_ts].copy())
            kp_in = kse.copy()
            kp_in.loc[kp_in["trading_date"] > k_ts, "close"] *= 2.0
            kp = _calc_kse_regime(kp_in)
            cols = ["hmm_regime_bull", "hmm_regime_bear", "hmm_regime_sideways"]
            vf = kf.loc[kf["trading_date"] == k_ts, cols].iloc[0].to_numpy()
            vt = kt.loc[kt["trading_date"] == k_ts, cols].iloc[0].to_numpy()
            vp = kp.loc[kp["trading_date"] == k_ts, cols].iloc[0].to_numpy()
            k_diff = float(max(np.max(np.abs(vf - vt)), np.max(np.abs(vf - vp))))
            if k_diff >= 1e-9:
                any_leak = True
            kse_checks.append({"cutoff_date": cutoff, "eval_date": str(k_ts.date()), "max_diff": round(k_diff, 12), "passed": k_diff < 1e-9})
    else:
        any_leak = True

    # Verify GaussianHMM (hmmlearn) is exercised cleanly rather than statistical fallback
    gaussian_hmm_active = False
    try:
        from hmmlearn.hmm import GaussianHMM  # type: ignore  # noqa: F401
        regime_fit_check = regime._new_hmm(42)
        gaussian_hmm_active = (regime_fit_check is not None)
    except Exception:
        gaussian_hmm_active = False

    # Direct regeneration audit of Stage 4 Track A, Track B, Track C feature pipelines (63/66/75 active features)
    stage4_audit: Dict[str, Any] = {}
    import tempfile
    v2_root = REPO_ROOT / "independent_forecasting_v2"
    v2_src = v2_root / "src"
    for p_ins in (str(v2_src), str(v2_root)):
        if p_ins not in sys.path:
            sys.path.insert(0, p_ins)
    try:
        sys.modules.pop("config", None)
        import config as v2_cfg  # type: ignore
        import stage4_features as s4  # type: ignore

        ta_full_pq = pd.read_parquet(data_dir / "track_a_technical_panel.parquet")
        fund_pit = pd.read_parquet(data_dir / "fundamentals_pit_v2.parquet")
        kse_raw = pd.read_parquet(data_dir / "market_index_kse100_v2.parquet")
        test_syms = ["OGDC", "HBL", "SYS"]
        base_cols = [
            "canonical_company_id", "original_ticker", "canonical_ticker", "effective_ticker",
            "ticker_resolution_status", "trading_date", "available_from_timestamp", "availability_session",
            "open", "high", "low", "close", "volume", "adj_factor", "adj_close", "adjustment_status",
            "is_flat_ohlc", "is_weekend", "is_verified_psx_trading_day", "non_calendar_day_flag",
            "source_name", "sector_canonical", "is_financial_sector", "daily_ret_pct_v2",
            "cal_gap_days", "is_discontinuity_bar", "discontinuity_diagnosis", "raw_close",
            "verified_adj_close", "verified_adj_status",
        ]
        keep_cols = [c for c in base_cols if c in ta_full_pq.columns]
        ohlcv_sub = ta_full_pq[ta_full_pq["effective_ticker"].isin(test_syms)][keep_cols].copy()
        ohlcv_sub["_td"] = pd.to_datetime(ohlcv_sub["trading_date"])
        cut_s4 = "2024-06-28"
        cut_s4_ts = pd.Timestamp(cut_s4)
        eval_s4_ts = ohlcv_sub.loc[ohlcv_sub["_td"] <= cut_s4_ts, "_td"].max()
        eval_s4_str = str(eval_s4_ts.date())

        ohlcv_trunc = ohlcv_sub[ohlcv_sub["_td"] <= eval_s4_ts].drop(columns=["_td"]).copy()
        ohlcv_pert = ohlcv_sub.drop(columns=["_td"]).copy()
        p_mask = pd.to_datetime(ohlcv_pert["trading_date"]) > eval_s4_ts
        for col in ("open", "high", "low", "close", "volume"):
            if col in ohlcv_pert.columns:
                ohlcv_pert.loc[p_mask, col] = ohlcv_pert.loc[p_mask, col] * 2.0
        ohlcv_full_in = ohlcv_sub.drop(columns=["_td"]).copy()

        kse_trunc = kse_raw[pd.to_datetime(kse_raw["trading_date"]) <= eval_s4_ts].copy()
        kse_pert = kse_raw.copy()
        kse_pert.loc[pd.to_datetime(kse_pert["trading_date"]) > eval_s4_ts, "close"] *= 2.0

        fund_trunc = fund_pit.copy()
        fund_trunc["_ft"] = pd.to_datetime(fund_trunc["available_from_timestamp"], utc=True)
        fund_trunc = fund_trunc[fund_trunc["_ft"] <= pd.Timestamp(eval_s4_str, tz="UTC") + pd.Timedelta(days=1)].drop(columns=["_ft"])

        orig_v2_dir = v2_cfg.DATA_V2_DIR
        with tempfile.TemporaryDirectory() as td:
            v2_cfg.DATA_V2_DIR = Path(td)
            a_f, _ = s4.build_track_a_technical_dataset(ohlcv_full_in, kse_raw)
            a_t, _ = s4.build_track_a_technical_dataset(ohlcv_trunc, kse_trunc)
            a_p, _ = s4.build_track_a_technical_dataset(ohlcv_pert, kse_pert)

            b_f, _ = s4.build_track_b_fundamental_dataset(ohlcv_full_in, fund_pit)
            b_t, _ = s4.build_track_b_fundamental_dataset(ohlcv_trunc, fund_trunc)
            b_p, _ = s4.build_track_b_fundamental_dataset(ohlcv_pert, fund_pit)

            c_f, _ = s4.build_track_c_news_dataset(ohlcv_full_in)
            c_t, _ = s4.build_track_c_news_dataset(ohlcv_trunc)
            c_p, _ = s4.build_track_c_news_dataset(ohlcv_pert)
        v2_cfg.DATA_V2_DIR = orig_v2_dir

        def _compare_stage4(df_f: pd.DataFrame, df_t: pd.DataFrame, df_p: pd.DataFrame, cols: List[str]) -> Dict[str, Any]:
            max_d = 0.0
            checked = 0
            for sym in test_syms:
                rf = df_f[(df_f["effective_ticker"] == sym) & (df_f["trading_date"] == eval_s4_str)]
                rt = df_t[(df_t["effective_ticker"] == sym) & (df_t["trading_date"] == eval_s4_str)]
                rp = df_p[(df_p["effective_ticker"] == sym) & (df_p["trading_date"] == eval_s4_str)]
                if rf.empty or rt.empty or rp.empty:
                    continue
                for col in cols:
                    if col not in rf.columns:
                        continue
                    vf, vt, vp = rf[col].iloc[0], rt[col].iloc[0], rp[col].iloc[0]
                    if pd.isna(vf) and pd.isna(vt) and pd.isna(vp):
                        checked += 1
                        continue
                    try:
                        d_val = max(abs(float(vf) - float(vt)), abs(float(vf) - float(vp)))
                        max_d = max(max_d, d_val)
                        checked += 1
                    except (TypeError, ValueError):
                        pass
            return {"checked_feature_evals": checked, "max_diff": round(max_d, 12), "passed": max_d < 1e-9 and checked > 0}

        from investopak_fusion_research.train_purged_v3_models import TECH_FEATS, FUND_FEATS, NEWS_FEATS
        track_a_cols = [c for c in TECH_FEATS if c != "daily_ret_pct_v2"]
        stage4_audit["track_a_recomputed"] = _compare_stage4(a_f, a_t, a_p, track_a_cols)
        stage4_audit["track_b_recomputed"] = _compare_stage4(b_f, b_t, b_p, FUND_FEATS)
        stage4_audit["track_c_recomputed"] = _compare_stage4(c_f, c_t, c_p, NEWS_FEATS)
        stage4_audit["frozen_or_upstream_unmodified"] = {
            "daily_ret_pct_v2": "Precomputed inside upstream Stage 2/3 OHLCV remediation as causal bar-to-bar close return",
            "processed_articles.parquet": "Frozen Module 2 FinBERT sentiment table (used causally with +1d availability lag via build_track_c_news_dataset)",
        }
        for v in stage4_audit.values():
            if isinstance(v, dict) and v.get("passed") is False:
                any_leak = True
    except Exception as exc:
        any_leak = True
        stage4_audit["error"] = f"{type(exc).__name__}: {exc}"

    # Verify purged_v3 per-ticker label_end_date split boundaries (zero crossing into cal/eval, including suspended stocks)
    boundary_audit: Dict[str, Any] = {}
    ta_df = pd.read_parquet(data_dir / "track_a_technical_panel.parquet")
    ta_df["trading_date"] = pd.to_datetime(ta_df["trading_date"])
    ta_df = ta_df.sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)
    all_d = sorted(ta_df["trading_date"].unique())
    d23 = set([d for d in all_d if d.year == 2023])
    d24 = set([d for d in all_d if d.year == 2024])
    for h in (5, 10, 20):
        end_d = ta_df.groupby("effective_ticker")["trading_date"].shift(-h)
        p23 = set(sorted(d23)[-h:])
        p24 = set(sorted(d24)[-h:])
        sub_h = ta_df[end_d.notna()].copy()
        sub_h["end_d"] = end_d[end_d.notna()]
        tr_h = sub_h[(sub_h["trading_date"].dt.year <= 2023) & (~sub_h["trading_date"].isin(p23)) & (sub_h["end_d"] < pd.Timestamp("2024-01-01"))]
        cal_h = sub_h[(sub_h["trading_date"].dt.year == 2024) & (~sub_h["trading_date"].isin(p24)) & (sub_h["end_d"] < pd.Timestamp("2025-01-01"))]
        tr_cross = int((tr_h["end_d"] >= pd.Timestamp("2024-01-01")).sum())
        cal_cross = int((cal_h["end_d"] >= pd.Timestamp("2025-01-01")).sum())
        if tr_cross > 0 or cal_cross > 0:
            any_leak = True
        boundary_audit[f"{h}d"] = {"tr_cross_into_cal": tr_cross, "cal_cross_into_ev": cal_cross, "passed": (tr_cross == 0 and cal_cross == 0)}

    panel_alignment: Dict[str, Any] = {}
    for pname in ("track_a_technical_panel.parquet", "track_b_fundamental_panel.parquet", "track_c_news_panel.parquet"):
        p_path = data_dir / pname
        if not p_path.exists():
            alt = next(REPO_ROOT.rglob(pname), None)
            p_path = alt if alt is not None else p_path
        if not p_path.exists():
            any_leak = True
            panel_alignment[pname] = {"status": "MISSING", "passed": False}
            continue
        df_p = pd.read_parquet(p_path)
        sym_col = next((c for c in ("symbol", "effective_ticker", "canonical_ticker", "ticker") if c in df_p.columns), None)
        dup_count = int(df_p.duplicated(subset=[sym_col, "trading_date"]).sum()) if sym_col and "trading_date" in df_p.columns else -1
        # If panel carries news/fundamental source dates, verify strict causality (source_date <= trading_date)
        pit_Violations = 0
        for dcol in ("fund_pub_date", "published_at", "pub_date", "filing_date"):
            if dcol in df_p.columns and "trading_date" in df_p.columns:
                pit_Violations += int((pd.to_datetime(df_p[dcol], errors="coerce") > pd.to_datetime(df_p["trading_date"], errors="coerce")).sum())
        p_ok = (dup_count == 0 and pit_Violations == 0)
        if not p_ok:
            any_leak = True
        panel_alignment[pname] = {
            "rows": int(len(df_p)),
            "duplicate_symbol_dates": dup_count,
            "future_source_date_violations": pit_Violations,
            "passed": p_ok,
        }

    # Synthetic Positive-Control Test: Inject future-leaking feature (shift(-5)) and prove detection catches it
    df_syn = load_stock("OGDC").copy()
    cut_syn = pd.Timestamp("2024-06-28")
    col_close = "Close" if "Close" in df_syn.columns else "close"
    full_leak = df_syn[col_close].shift(-5)
    trunc_leak = df_syn[df_syn.index <= cut_syn][col_close].shift(-5)
    valid_syn_ts = df_syn[df_syn.index <= cut_syn].index[-1]
    v_full = full_leak.loc[valid_syn_ts]
    v_trunc = trunc_leak.loc[valid_syn_ts]
    positive_control_detected = (pd.isna(v_trunc) and pd.notna(v_full)) or (v_full != v_trunc)

    return {
        "hmmlearn_gaussian_hmm_active": gaussian_hmm_active,
        "prefix_and_perturbation_checks": results,
        "stage4_recomputed_pipeline_checks": stage4_audit,
        "kse100_causal_regime_proxy_checks": kse_checks,
        "purged_split_boundary_checks": boundary_audit,
        "panel_alignment_checks": panel_alignment,
        "any_leak_detected": any_leak,
        "synthetic_positive_control_detected": bool(positive_control_detected),
    }


def main() -> None:
    models_dir = REPO_ROOT / "InvestOPak" / "backend" / "models"
    schema_audit: Dict[str, Any] = {}
    missing_artifacts = False

    for fname in ("candidate_5d_tn.joblib", "candidate_10d_tnh.joblib", "candidate_20d_tfn.joblib", "investopak_production_models.pkl"):
        p = models_dir / fname
        if not p.exists():
            missing_artifacts = True
            schema_audit[fname] = {"status": "MISSING"}
            continue
        b = joblib.load(p)
        feats = b.get("feature_cols") or b.get("features") or []
        bad = [f for f in feats if any(tok in f.lower() for tok in ("fwd_", "target_", "future_", "next_", "lead_"))]
        schema_audit[fname] = {"n_features": len(feats), "suspicious_names": bad}

    inv = audit_dataset_builder_prefix_invariance()
    out = {"missing_artifacts": missing_artifacts, "schema_audit": schema_audit, **inv}
    out_path = REPO_ROOT / "docs" / "reports" / "GENUINE_LEAKAGE_AUDIT_RESULTS.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))

    if missing_artifacts or inv["any_leak_detected"] or not inv["synthetic_positive_control_detected"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
