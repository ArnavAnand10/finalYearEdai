"""Detectors: baselines, Isolation Forest, XGBoost. Every detector returns a score where higher = more anomalous."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

META = ["run_id", "scenario", "is_anomaly", "day", "fold"]


def feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in META]


# ------------------------------------------------------------------ baselines
class Baselines:
    """Simple, label-free rules whose scale comes from normal rows only."""
    SIGNALS = {                      # name -> (column, sign) ; sign -1 means a DROP is anomalous
        "zscore_pressure": ("d_net_mean_res_6h", -1),
        "iqr_inflow": ("d_inflow_res_6h", +1),
        "night_flow": ("mnf_dev_3n", +1),
    }

    def fit(self, normal: pd.DataFrame) -> "Baselines":
        self.stats = {}
        for name, (col, sign) in self.SIGNALS.items():
            x = sign * normal[col].dropna()
            q1, med, q3 = x.quantile([0.25, 0.5, 0.75])
            self.stats[name] = dict(mean=x.mean(), sd=x.std() + 1e-9, med=med, iqr=(q3 - q1) / 1.349 + 1e-9)
        return self

    def score(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        out = {}
        z = lambda name: (self.SIGNALS[name][1] * df[self.SIGNALS[name][0]] - self.stats[name]["mean"]) / self.stats[name]["sd"]
        r = lambda name: (self.SIGNALS[name][1] * df[self.SIGNALS[name][0]] - self.stats[name]["med"]) / self.stats[name]["iqr"]
        out["zscore_pressure"] = z("zscore_pressure").to_numpy()                       # z-score on pressure drop
        out["iqr_robust"] = np.nanmax(np.vstack([r(n).to_numpy() for n in self.SIGNALS]), axis=0)   # robust z, any signal
        out["night_flow"] = z("night_flow").to_numpy()                                 # classic minimum-night-flow rule
        return out


# ------------------------------------------------------------------ Isolation Forest
class IFDetector:
    def __init__(self, seed: int = 0, n_estimators: int = 300):
        self.model = IsolationForest(n_estimators=n_estimators, max_samples=512, contamination="auto",
                                     random_state=seed, n_jobs=-1)

    def fit(self, normal: pd.DataFrame) -> "IFDetector":
        self.cols = feature_cols(normal)
        x = normal[self.cols].dropna()
        self.model.fit(x.to_numpy())
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        x = df[self.cols].fillna(0.0).to_numpy()          # NaN = no information -> neutral
        return -self.model.score_samples(x)


# ------------------------------------------------------------------ XGBoost
class XGBDetector:
    def __init__(self, seed: int = 0):
        import xgboost as xgb
        self.model = xgb.XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
                                       colsample_bytree=0.8, min_child_weight=20, tree_method="hist",
                                       random_state=seed, n_jobs=-1, eval_metric="logloss")

    def fit(self, df: pd.DataFrame, y: np.ndarray, w: np.ndarray | None = None) -> "XGBDetector":
        self.cols = feature_cols(df)
        pos = max(float(y.sum()), 1.0)
        self.model.set_params(scale_pos_weight=(len(y) - pos) / pos)
        self.model.fit(df[self.cols].to_numpy(dtype=np.float32), y, sample_weight=w)
        return self

    def score(self, df: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(df[self.cols].to_numpy(dtype=np.float32))[:, 1]

    def importances(self) -> pd.Series:
        return pd.Series(self.model.feature_importances_, index=self.cols).sort_values(ascending=False)


# ------------------------------------------------------------------ real-data labels for XGBoost / IF
def real_labels(index: pd.DatetimeIndex, events: pd.DataFrame, pos_days: int = 3, neg_gap_days: int = 14,
                repair_buffer_days: int = 3) -> pd.Series:
    """1 = within pos_days after a leak onset; 0 = no onset in the previous neg_gap_days and not within
    repair_buffer_days after a repair; NaN = ambiguous (dropped)."""
    lab = pd.Series(0.0, index=index)
    amb = pd.Series(False, index=index)
    for _, r in events.iterrows():
        lab[(index >= r.start) & (index < r.start + pd.Timedelta(days=pos_days))] = 1.0
        amb |= (index >= r.start + pd.Timedelta(days=pos_days)) & (index < r.start + pd.Timedelta(days=neg_gap_days))
        if r.repaired:
            amb |= (index >= r.end) & (index < r.end + pd.Timedelta(days=repair_buffer_days))
    lab[amb & (lab == 0)] = np.nan
    return lab
