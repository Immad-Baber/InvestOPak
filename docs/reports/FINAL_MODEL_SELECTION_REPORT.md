# InvestOPak — Final Model Selection Report (Approval Gate)

## 1. Recommendation
With exact original feature schemas (`63 / 66 / 75`), strictly purged chronological training (`<= 2023`), and strictly purged OOS calibration (`2024`), **`purged_v3`** (`investopak_fusion_research/models/purged_v3/`) resolves both the temporal leakage and calibration issues without sacrificing accuracy:
- **`candidate_5d_tn_purged_v3.joblib`** (`63` feats): Acc `0.4224`, LogLoss `1.0693`, ECE `0.0029`, `T_oos = 1.5468` -> **Recommend Promotion**.
- **`candidate_10d_tnh_proxy_purged_v3.joblib`** (`66` feats): Acc `0.4129`, LogLoss `1.0745`, ECE `0.0076`, `T_oos = 1.8571` -> **Recommend Promotion** (for FYP1 Final; plan Causal HMM `Exp D` upgrade in FYP2).
- **`candidate_20d_tfn_purged_v3.joblib`** (`75` feats): Acc `0.5464`, LogLoss `0.6880`, ECE `0.0452`, `T_oos = 1.5427` -> **Recommend Promotion**.

**Production checkpoints in `InvestOPak/backend/models/` remain untouched pending your explicit approval.**
