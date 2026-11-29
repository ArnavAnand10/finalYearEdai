"""Remove the part of each pressure residual that is explained by the tank-filling pump (PUMP_1).

The pump switches on and off by a control rule and moves pressure at several sensors (e.g. n54, n429 respond within 15 min of a
switch). That movement is normal operation, not a leak, and it is noise for leak detection. A small gradient-boosting model per
pressure sensor predicts the residual from causal pump features only; the conditioned residual = residual - prediction.
Inflow is deliberately NOT used as a conditioner: a leak raises inflow, so conditioning on it would cancel the leak's own signal.
"""
import numpy as np
import pandas as pd
from xgboost import XGBRegressor

CAP = 288


def pump_features(pump: pd.Series) -> pd.DataFrame:
    """Causal features of the pump flow series (PUMP_1, m3/h)."""
    p = pump.fillna(0.0).astype(float)
    on = (p > 0).astype(float)
    sw = on.diff().abs().fillna(0.0)                        # 1 at the step where the pump changes state
    pos = np.arange(len(p))
    last = pd.Series(np.where(sw.to_numpy() > 0, pos, np.nan), index=p.index).ffill()
    since = (pd.Series(pos, index=p.index) - last).fillna(CAP).clip(upper=CAP)
    f = pd.DataFrame({"flow": p, "on": on, "dflow": p.diff().fillna(0.0), "since_switch": since,
                      "switched_3": sw.rolling(3, min_periods=1).max(), "switched_12": sw.rolling(12, min_periods=1).max(),
                      "on_mean_12": on.rolling(12, min_periods=1).mean(), "on_mean_72": on.rolling(72, min_periods=1).mean(),
                      "on_mean_288": on.rolling(288, min_periods=1).mean()}, index=p.index)
    return f.astype("float32")


class PumpConditioner:
    def __init__(self, n_estimators: int = 150, max_depth: int = 4):
        self.kw = dict(n_estimators=n_estimators, max_depth=max_depth, learning_rate=0.1, subsample=0.8,
                       tree_method="hist", random_state=0, n_jobs=-1)
        self.models: dict[str, XGBRegressor] = {}
        self.sigma: pd.Series | None = None

    def fit(self, res: pd.DataFrame, pump: pd.Series, mask: np.ndarray, sensors: list[str]) -> "PumpConditioner":
        F = pump_features(pump).to_numpy()
        for s in sensors:
            ok = mask & res[s].notna().to_numpy()
            self.models[s] = XGBRegressor(**self.kw).fit(F[ok], res[s].to_numpy(np.float32)[ok])
        self.sigma = (self.transform(res, pump)[sensors][mask]).std().replace(0, np.nan).fillna(1e-6)
        return self

    def transform(self, res: pd.DataFrame, pump: pd.Series) -> pd.DataFrame:
        F = pump_features(pump.reindex(res.index)).to_numpy()
        out = res.copy()
        for s, m in self.models.items():
            if s in out.columns:
                out[s] = res[s] - m.predict(F)
        return out


class Adjust:
    """Callable for `build_features(adjust=...)`: conditions the pressure residuals and carries their noise scale."""
    def __init__(self, conditioner: PumpConditioner, pump: pd.Series, sigma_all: pd.Series):
        self.c, self.pump = conditioner, pump
        self.sigma = sigma_all.copy()
        self.sigma.update(conditioner.sigma)

    def __call__(self, res: pd.DataFrame) -> pd.DataFrame:
        return self.c.transform(res, self.pump)
