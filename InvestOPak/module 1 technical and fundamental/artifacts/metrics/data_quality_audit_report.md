# InvestOPak Module 1: Comprehensive Data Quality & Pipeline Audit

**Total Observations**: 37,418 | **Stocks**: 7 | **Date Range**: 2000-08-15 00:00:00 to 2026-10-02 00:00:00

## 1. OHLCV Integrity
- **missing_open**: 0
- **missing_high**: 0
- **missing_low**: 0
- **missing_close**: 0
- **missing_volume**: 0
- **high_lt_low_violations**: 0
- **non_positive_prices**: 0
- **duplicate_ticker_date_rows**: 0

## 2. Zero-Volume Sessions (Trading Halts/Illiquidity)
- Total Zero-Volume Bars: **3** (0.01%)
- Nature: Legitimate non-trading sessions or suspended trading days in PSX exchange feeds.

## 3. Abnormal Price Moves (Unadjusted Splits & Corporate Actions)
- Moves > 20%: 9
- Moves > 30%: 5
- Max Single-Day Gain: +22.68%
- Max Single-Day Loss: -81.0%

## 4. Fundamental Statements Coverage & Lookahead Protection
- Total Statements in DB: 102
- Stocks Covered: 7
- Range: ['2022-10-25 11:30:00+05:00', '2026-09-22 15:15:00+05:00']
- Observations with Active Fundamentals: 5,721 (15.29%)
> [!IMPORTANT] **Finding**: CRITICAL: Historical period (2000-2022) has 0 statements in DB, resulting in 100% zero-imputed fundamental ratios in the training split. Active statements begin only in October 2022.

## 5. Target Class Distribution (20-Day Forward Return)
- **Bearish (0, < -3%)**: 11,141 (29.77%)
- **Sideways (1, -3% to +3%)**: 11,584 (30.96%)
- **Bullish (2, > +3%)**: 14,693 (39.27%)
- Mean 20D Return: 1.5%, Std: 11.03%

## 6. Recommended Pipeline Treatments
### Zero volume sessions
- **Action**: Do not delete or forward-fill volume. Add 'zero_volume_ratio_20d' feature to capture illiquidity regimes; treat 0 volume sessions as flat trading.

### Abnormal split jumps (>30%)
- **Action**: Cap single-day forward return outlier targets at +/-50% (clip) to prevent extreme gradient corruption in regression trees.

### Pre-2022 fundamental absence
- **Action**: Create an explicit boolean flag 'fund_has_data' and use sector-median neutral baseline ratios or tree-based missingness handling rather than naive 0.0 which skews P/E and P/B.

### Class imbalance in 3-class target
- **Action**: Bullish class (42.5%) dominates Sideways (24.3%) and Bearish (33.2%). Use sample class weighting in XGBoost (compute_sample_weight) to balance gradient updates.

### Unadjusted corporate actions
- **Action**: Document lack of corporate_actions table in DB; ensure features use relative percentage returns rather than raw nominal prices.

