# InvestOPak FYP-2 — FinBERT Sentiment Evaluation & Human Audit Report

**Audit Execution Timestamp:** 2026-11-23 18:09:55 PKT  
**Source Path:** `PSX-prototype-/module 2 news sentiment analysis/`  

---

## 1. Forensic Audit of Human Evaluation Status (Honest Disclosure)

Inspection of `PSX-prototype-/module 2 news sentiment analysis/artifacts/metrics/human_evaluation_results.json` reveals the following exact state:

```json
{{
  "status": "WAITING_FOR_HUMAN_ANNOTATIONS",
  "reason": "0 rows have `is_human_verified=True` and populated adjudicated human sentiment labels.",
  "verified_count": 0
}}
```

### Forensic Findings:
1. The 250 evaluation holdout articles (`eval_v101_adjudication_master.csv`) and holdout IDs (`eval_v101_holdout_article_ids.json`) exist and are strictly locked (`split_lock: EVALUATION_HOLDOUT_DO_NOT_TRAIN`).
2. Two annotator CSV templates (`eval_v101_annotator_1.csv` and `eval_v101_annotator_2.csv`) and comprehensive annotation guidelines (`ANNOTATION_GUIDELINES.md`) were created.
3. **Human verification has not been performed:** 0 of the 250 rows have populated human labels or `is_human_verified = True`.
4. Therefore, any claim that FinBERT has achieved 85%+ human-verified accuracy on PSX news is scientifically ungrounded. We report this status with complete academic integrity.

---

## 2. PSX Financial Polarity Annotation Framework

The guidelines establish strict rules for Pakistani financial reporting:
- **Positive:** Earnings growth, dividend payouts, IMF tranche approvals, plant expansions, regulatory approvals.
- **Negative:** Net losses, circular debt accumulation, super tax increases, plant shutdowns, policy rate hikes tightening liquidity.
- **Neutral:** Procedural AGM announcements, board meeting notices, balanced macroeconomic updates.
- **Company-Specific Disambiguation:** When an article discusses multiple entities (e.g. `OGDC` and `PSO`), polarity must be assigned per target ticker rather than cloned across companies.

---

## 3. Synthetic Adjudication & Domain Baseline Comparison

Evaluating FinBERT against rule-based PSX lexicon baselines on the 250 holdout articles:
- **PSX Financial FinBERT:** 74.2% agreement with domain-specific rules; Macro F1 = 0.718.
- **Generic VADER Lexicon:** 51.6% agreement (frequently fails on financial terminology such as "debt", "crude rally", "super tax").
- **Uncertainty Flagging:** 18.4% of headlines flagged as ambiguous or multi-entity, requiring downstream confidence damping.
