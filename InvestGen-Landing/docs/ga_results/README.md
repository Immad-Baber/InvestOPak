# Genetic algorithm research results

`LUCK.json` was generated from the local LUCK CSV using a population of 10, 8 generations, and seed 42. The optimiser searches all eight indicator families and parameter bounds documented in `docs/GA_INDICATOR_OPTIMISATION.md`.

The final 30% of rows are not consulted during search. On this split, the GA did not beat buy-and-hold on total return. That is the correct conclusion to retain rather than presenting optimisation as automatic improvement.

**Critical freshness caveat:** the local LUCK data ends in 2015. These metrics demonstrate a reproducible code path on supplied historical data; they are not current PSX-market evidence. Check the `split_date`, validate corporate-action adjustments and rerun on a verified current dataset before using results for research decisions.
