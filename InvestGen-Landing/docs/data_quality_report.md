# Data quality report

- Generated from local CSV files by `backend.data_loader` during implementation.
- CSV directory: `backend/data/stocks/`
- Tickers discovered: **1232**
- Non-empty tickers audited: **997**
- Tickers with at least 250 rows: **937**
- Empty symbol partitions: **235**
- Read/parse errors: **0**
- Files skipped as non-price/unreadable: **3**

## Coverage and data quality

| Metric | Result |
|---|---:|
| Earliest available date | 2000-08-15 |
| Latest available date | 2026-10-09 |
| Median rows per non-empty ticker | 2522 |
| Tickers with extreme daily log returns above 15% | 913 |
| Total extreme-move observations | 56368 |
| Total gaps longer than 10 calendar days | 43511 |
| Total zero-volume sessions | 41841 |

## Interpretation and caveats

- Calendar gaps can represent weekends, public holidays, suspensions or missing source rows; they are flags for review, not automatic proof of bad data.
- Extreme close-to-close moves may be real or may reflect corporate actions / unadjusted historical prices. Review these before interpreting returns.
- A zero volume value may be missing data encoded as zero or a genuine no-trade session; the CSV alone cannot distinguish them.
- The loader repairs missing or non-positive OHLC values by falling back to close and enforces high >= close >= low. This is a pragmatic normalization, not a substitute for source validation.
- Empty ticker partitions are now handled without crashing; they should be excluded from modeling.

## Largest observed issues

| Ticker | Rows | Extreme moves | Gaps >10d | Zero volume |
|---|---:|---:|---:|---:|
| PSX:UCAPM | 3700 | 543 | 92 | 0 |
| TSMF | 2438 | 518 | 42 | 114 |
| PSX:FTSM | 2344 | 458 | 125 | 7 |
| TRPOL | 2476 | 451 | 30 | 107 |
| FTSM | 1670 | 445 | 77 | 172 |
| MUKT | 2383 | 439 | 32 | 78 |
| MTIL | 2319 | 434 | 41 | 151 |
| PSX:GRYL | 2713 | 412 | 137 | 2 |
| PSX:TRSM | 3223 | 406 | 115 | 1 |
| UCAPM | 1823 | 402 | 85 | 80 |
| PSX:SIBL | 3696 | 381 | 84 | 4 |
| PSX:FIBLM | 2448 | 371 | 165 | 0 |
| PAKMI | 2380 | 359 | 30 | 74 |
| PSX:TSBL | 2695 | 355 | 135 | 9 |
| TSBL | 1607 | 338 | 86 | 134 |
| PSX:CJPL | 2877 | 328 | 59 | 4 |
| PSX:ICIBL | 5759 | 327 | 11 | 0 |
| CSM | 2522 | 320 | 45 | 72 |
| BILF | 1690 | 318 | 77 | 153 |
| BROT | 2303 | 317 | 45 | 141 |

## Empty ticker partitions

786, AAL, ACIETF, AEL, AGHA, AGP, AIRLINK, AKBLTFC6, AKBLTFC7, AKDHL, AKDSL, ALAC, ALIFE, ANTM, ASC, ASCR1, ASTL, AWWAL, BAFLTFC6, BAFLTFC8, BAHLTFC10, BAHLTFC9, BBFL, BECO, BFAGRO, BFBIO, BIPLS, BIPLSC, BIPLSC2, BNL, BOPTFC2, BRRG, CASH, CLVL, CPHL, DHPL, DMIL, EFGH, EPCLPS, EXTR, FCEL, FCL, FFL, FFLR1, FLYNGR1, FTMM, GCIL, GCILB, GCWL, GEMBCEM, GEMBLUEX, GEMMEL, GEMNETS, GEMPACRA, GEMPAPL, GEMSPNL, GEMUNSL, GGGLR1, GGLR1, GOC, GRR, GSKCH, GTECH, GTECHBR, HALEON, HASCOLR1, HBLTETF, HBLTFC2, HBLTFC3, HCL, HGFA, HMM, HRPL, HSM, HSMCPS, HSMPSR, HTL, HUBPHLSC, ICCI, ILP, IMAGE, IMAGER1, IML, IMS, IPAK, ITTEFAQ, JSBLR1, JSBLTFC2, JSBLTFC3, JSBLTFC4, JSCLPSA, JSCLR1, JSGBETF, JSMFETF, KELSC5, KELSC6, KFGB1, LOADS, LSECL, LSEFSL
