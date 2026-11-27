"""Reusable preprocessor for serialized candidate models and backward-compatibility unpickling bridge."""
import sys
import types
import numpy as np
import pandas as pd


class StrictTrainPreprocessor:
    def __init__(self, feature_cols):
        self.feature_cols = feature_cols
        self.medians = {}

    def fit(self, df):
        for c in self.feature_cols:
            s = pd.to_numeric(df[c], errors="coerce")
            med = float(s.median())
            self.medians[c] = 0.0 if np.isnan(med) else med
        return self

    def transform(self, df):
        out = np.empty((len(df), len(self.feature_cols)), dtype=np.float32)
        for i, c in enumerate(self.feature_cols):
            if c in df.columns:
                s = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float32)
                s = np.where(np.isnan(s), self.medians[c], s)
            else:
                s = np.full(len(df), self.medians[c], dtype=np.float32)
            out[:, i] = s
        return out


# Backward-compatibility alias bridge so joblib can unpickle 'investopak_fusion_research.preprocessor'
if "investopak_fusion_research.preprocessor" not in sys.modules:
    _bridge_mod = types.ModuleType("investopak_fusion_research.preprocessor")
    _bridge_mod.StrictTrainPreprocessor = StrictTrainPreprocessor
    sys.modules["investopak_fusion_research.preprocessor"] = _bridge_mod

if "investopak_fusion_research" not in sys.modules:
    _parent_mod = types.ModuleType("investopak_fusion_research")
    _parent_mod.preprocessor = _bridge_mod
    sys.modules["investopak_fusion_research"] = _parent_mod
