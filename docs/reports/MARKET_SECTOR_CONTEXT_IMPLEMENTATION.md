# InvestOPak — Market & Sector Context Module Implementation (FYP1 Final)

**Module:** `InvestOPak/backend/sector_context.py`  
**Endpoint:** `GET /api/stocks/{ticker}/sector-context?as_of_date=YYYY-MM-DD`

---

## 1. Distinction from HMM Market Regime Detection
- **HMM Market Regime (`backend/regime.py`)**: Models latent KSE-100 index regimes (*Bull Market Expansion*, *Sideways Consolidation*, *Bear Market Drawdown*) using a 5-seed, 3-state diagonal Gaussian HMM on volatility-normalized KSE-100 momentum.
- **Market & Sector Context (`backend/sector_context.py`)**: Quantifies **cross-sectional relative performance, market sensitivity, and sector breadth** for any PSX stock against both the KSE-100 benchmark and its custom equal-weighted sector peer group (`stock_sectors.json`).

---

## 2. Implemented Outputs
All calculations truncate stock and KSE-100 price series to `trading_date <= as_of_date`:
- **Horizon Returns (5D / 20D / 60D %)**: `stock_returns_pct`, `kse100_returns_pct`, `sector_returns_pct`
- **Relative Strength (Excess Returns %)**: `stock_vs_kse100_excess_pct`, `stock_vs_sector_excess_pct`, `sector_vs_kse100_rs_20d_pct`
- **Market Coupling (60D)**: `stock_kse100_corr_60d` (Pearson correlation of daily returns) and `stock_kse100_beta_60d`
- **Cross-Sectional Sector Ranking & Breadth**: `sector_rank_20d` out of `total_sectors_ranked`, `sector_breadth_positive_20d_pct` (% of sector constituents with positive 20D return), `sector_constituent_coverage`, and `peer_stocks`

---

## 3. Known Limitations (Documented)
- Sector indices are **equal-weighted averages** of available PSX constituent CSVs in `stock_sectors.json` rather than free-float market-cap weighted PSX sector indices.
- Point-in-time sector membership uses the current static `stock_sectors.json` mapping (historical sector reclassifications are not tracked).
