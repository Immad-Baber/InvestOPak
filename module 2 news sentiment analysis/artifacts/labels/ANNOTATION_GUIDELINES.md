# PSX Financial News Sentiment — Human Annotation Guidelines

## 1. Core Principle: Financial Tone vs. Future Stock Price
Label the **financial tone expressed in the news text**, NOT whether you think the stock price will go up or down tomorrow.

- **POSITIVE**: Reports favorable financial performance, growth, expansion, earnings increase, dividend/bonus payout, regulatory approval, new discovery/contract, debt relief, IMF tranche approval, or easing macroeconomic headwinds.
- **NEGATIVE**: Reports declining profits, net losses, default/insolvency risk, regulatory penalties, plant shutdowns, litigation/fraud probes, tax hikes/super tax burdens, circular debt escalation, rate hikes tightening liquidity, or sharp operational disruptions.
- **NEUTRAL**: Purely factual, routine, procedural, or balanced reporting with no clear directional financial polarity (e.g., AGM date notice, routine board meeting announcement, neutral statistical publication without directional framing, or equal opposing forces).

## 2. Company-Specific Annotation Instructions
When an article mentions **multiple PSX companies** (e.g., `OGDC` and `LUCK`):
- Annotate `article_sentiment` for the overall financial tone of the article.
- Annotate `company_specific_sentiment` ONLY for the listed `target_ticker` based strictly on what the text says about that company.
- If the article mentions `target_ticker` only incidentally or the impact on `target_ticker` is genuinely unclear, mark `company_specific_sentiment` as `UNCERTAIN`.

## 3. Examples of Ambiguous Financial News (How to Label)
| Example Text | Recommended Label | Reasoning |
|---|---|---|
| *"OGDC profit rises 22% YoY to Rs 48bn, declares Rs 2.50 interim dividend"* | `POSITIVE` | Clear earnings growth and cash payout. |
| *"Lucky Cement profit drops 18% amid elevated coal costs and super tax"* | `NEGATIVE` | Clear earnings decline and cost/tax pressure. |
| *"HBL board of directors to meet on Oct 24 to consider quarterly accounts"* | `NEUTRAL` | Routine corporate calendar notice; no financial outcome stated. |
| *"SBP keeps policy rate unchanged at 12% in line with market expectations"* | `NEUTRAL` | Status-quo announcement without directional surprise unless text explicitly frames relief/strain. |
| *"Crude oil surges 8%; upstream explorers gain while fuel retailers face margin squeeze"* | Article: `NEUTRAL` / `MIXED`; `OGDC`: `POSITIVE`; `PSO`: `NEGATIVE` | Classic opposing multi-company impact; never assign identical company polarity. |
| *"PPL posts Rs 12bn profit, down from Rs 19bn last year"* | `NEGATIVE` | Despite positive net profit figure, YoY trajectory is a steep decline ("down from"). |

## 4. Multi-Annotator Protocol & Disagreement Resolution
1. At least **two independent annotators** should label the held-out evaluation split (`annotator_1_label`, `annotator_2_label`).
2. Do NOT show FinBERT or lexicon predictions to annotators during labelling (blind annotation prevents anchoring bias).
3. Compute inter-annotator agreement using `compute_inter_annotator_agreement()` (target Cohen's Kappa >= 0.70).
4. Resolve disagreements via a third adjudicator to populate `adjudicated_gold_label` and set `is_human_verified = true`.
5. Keep `evaluation_gold_labels.csv` **strictly frozen and separate** from any fine-tuning training split.
