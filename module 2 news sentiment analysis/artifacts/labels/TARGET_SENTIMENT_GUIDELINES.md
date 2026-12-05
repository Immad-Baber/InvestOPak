# Target-specific financial sentiment: annotation guidelines

File: `target_sentiment_annotation_set.csv`. Each row is one **(article, target)** pair. The target is
a company (`target_ticker`), a sector (`target_sector`), or the market (Pakistan Stock Exchange).

## The question

> Reading only this text, would a typical investor expect this news to be **good**, **bad** or
> **neither** for the **target's** share price or business prospects?

You are labelling the news **for the target**, not the tone of the headline.

| Label | Use when |
|---|---|
| `POSITIVE` | Good for the target: higher profit/dividend, new discovery, contract won, debt cleared, rating upgrade, favourable ruling or tariff, capacity expansion funded. |
| `NEGATIVE` | Bad for the target: loss or profit fall, unpaid receivables growing, fine or penalty, plant shutdown, downgrade, fraud inquiry, adverse ruling, supply cut. |
| `NEUTRAL` | About the target but no clear direction: routine appointments, AGM notices, scheduled maintenance, mixed news that roughly cancels out, purely factual updates. |
| `NOT_ABOUT_TARGET` | The target is not really what the text is about: wrong company (entity-linking error), a person's former employer, a sports team, an unrelated use of the same word. These rows are removed from sentiment training and counted as linking errors. |

## Rules

1. **Do not look at any model output.** The file contains none on purpose.
2. **Use only the text shown.** Do not look up what the price did afterwards: that would put the
   answer into the label.
3. **Same article, different targets, different labels are expected.**
   *"PSO receivables climb to Rs908bn as SNGPL dues exceed Rs535bn"*: PSO `NEGATIVE` (money owed
   to it keeps growing), SNGPL `NEGATIVE` (its unpaid dues).
   *"K-Electric appoints former PSO MD as new CEO"*: KEL `NEUTRAL`, PSO `NOT_ABOUT_TARGET`.
4. **Market target:** label for the KSE-100 / Pakistani equities as a whole. "SBP cuts policy rate
   by 100bps" is `POSITIVE`; "IMF delays tranche" is `NEGATIVE`; "Gold price today" is `NEUTRAL`.
5. **Sector target:** label for listed companies in that sector. "Cement despatches fall 12%" is
   `NEGATIVE` for Cement.
6. **Mixed news:** pick the side that dominates for the target; if it truly balances, `NEUTRAL`.
   Write why in `annotator_notes`.
7. **Headline-only rows** (most of the history): label what the headline says. If it is impossible
   to tell, use `NEUTRAL` and write "unclear from headline".

## Process

* Two annotators label every row independently (`annotator_1_label`, `annotator_2_label`).
* Agreement is measured with Cohen's kappa before adjudication; report it.
* A third person (or both together) resolves disagreements into `adjudicated_label` and sets
  `is_human_verified = TRUE`.
* Rows with `NOT_ABOUT_TARGET` are excluded from sentiment training but reported as the
  entity-linking error rate.

## Size

Aim for 1,500–3,000 items. With about 2,000 items and a chronological 70/15/15 split, the test
set has about 300 items, enough for a confidence interval of roughly ±5 points on accuracy.
