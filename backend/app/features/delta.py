"""Change-detection features: the recent past compared with a reference week.

On the real network a leak is almost always active, so absolute residuals say "something leaks".
Detectors need "something NEW happened". Each delta feature is
    mean(signal over the last w steps) - mean(signal over [t-8 d, t-1 d])
(causal; the reference ends a day ago so a fresh anomaly does not contaminate it).
"""
import numpy as np
import pandas as pd

from app.features.zones import ZONES, UNRELIABLE_SENSORS

REF_STEPS = 7 * 288
REF_LAG = 288
REF_MIN = 2 * 288
WINDOWS = {"1h": 12, "6h": 72, "24h": 288}

_ZK = [z.lower().replace("-", "") for z in ZONES]
SIGNALS = (
    ["net_mean_res", "net_frac_low", "net_min_z", "inflow_res"]
    + [f"zone_{z}_res" for z in _ZK]
    + [f"zone_{z}_frac_low" for z in _ZK]
)
NIGHT_FEATURES = ["mnf_dev_3n", "mnf_dev_7d", "mnf_ratio"]


def delta_features(feats: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for s in SIGNALS:
        x = feats[s]
        ref = x.rolling(REF_STEPS, min_periods=REF_MIN).mean().shift(REF_LAG)
        for name, w in WINDOWS.items():
            out[f"d_{s}_{name}"] = x.rolling(w, min_periods=max(w // 2, 1)).mean() - ref
    for c in NIGHT_FEATURES:
        out[c] = feats[c]
    return pd.DataFrame(out, index=feats.index)


def quality_features(flags: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Share of watched sensors that are not 'ok' (frozen, missing, outlier, imputed)."""
    cols = [flags["pressure"].drop(columns=[c for c in UNRELIABLE_SENSORS if c in flags["pressure"].columns]),
            flags["flow"][["p227", "p235"]]]
    f = pd.concat(cols, axis=1)
    bad = (f != "ok").mean(axis=1)
    frozen = (f == "frozen").sum(axis=1).astype(float)
    missing = (f == "missing").mean(axis=1)
    out = pd.DataFrame(index=f.index)
    out["q_bad_1h"] = bad.rolling(12, min_periods=1).mean()
    out["q_bad_24h"] = bad.rolling(288, min_periods=1).mean()
    out["q_frozen_max_6h"] = frozen.rolling(72, min_periods=1).max()
    out["q_missing_6h"] = missing.rolling(72, min_periods=1).mean()
    return out


def model_table(feats: pd.DataFrame, flags: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat([delta_features(feats), quality_features(flags)], axis=1).astype("float32")
