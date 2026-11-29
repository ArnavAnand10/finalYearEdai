"""Local pressure features: how each sensor moves RELATIVE to the rest of the network.

Demand swings move all pressure sensors together and hide small leaks. Subtracting the common movement (median
residual across sensors) leaves what is specific to one sensor, which is where a small leak shows. For each sensor the
recent mean of that relative residual is compared with a reference week (ending a day ago) and scaled by the sensor's own
noise, then summarised across sensors:
    loc_minz_{w}  strongest local pressure drop (in noise units)   loc_min_{w}  the same in metres
    loc_n3_{w}    number of sensors with a local drop beyond 3 noise units
    loc_top3_{w}  mean of the 3 strongest local drops (noise units)
All causal.
"""
import numpy as np
import pandas as pd

REF_STEPS, REF_LAG, REF_MIN = 7 * 288, 288, 2 * 288
WINDOWS = {"1h": 12, "6h": 72, "24h": 288}


def local_features(res: pd.DataFrame) -> pd.DataFrame:
    """`res` = pressure residuals (metres), one column per RELIABLE sensor, 5-minute index."""
    common = res.median(axis=1)
    rel = res.sub(common, axis=0)
    ref = rel.rolling(REF_STEPS, min_periods=REF_MIN).mean().shift(REF_LAG)
    sd = rel.rolling(REF_STEPS, min_periods=REF_MIN).std().shift(REF_LAG).clip(lower=1e-4)
    out = {}
    for name, w in WINDOWS.items():
        d = rel.rolling(w, min_periods=max(w // 2, 1)).mean() - ref
        z = d / sd
        out[f"loc_min_{name}"] = d.min(axis=1)
        out[f"loc_minz_{name}"] = z.min(axis=1)
        out[f"loc_n3_{name}"] = (z < -3).sum(axis=1).astype(float)
        out[f"loc_top3_{name}"] = pd.Series(np.sort(z.to_numpy(), axis=1)[:, :3].mean(axis=1), index=z.index)
    return pd.DataFrame(out, index=res.index).astype("float32")
