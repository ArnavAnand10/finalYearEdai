"""Second set of change features, aimed at what the step-1 diagnosis found missing (all causal).

* step features (abrupt leaks): the last 30 min / 1 h / 3 h against the 6 h that ended just before them, divided by the
  signal's own noise level (7-day std, lagged one day). A burst appears as a sharp step that the 1-24 h deltas of
  `delta.py` dilute.
* slow features (incipient leaks, ramp 14-100 days): the last 3 days against 2-4 weeks ago and 4-8 weeks ago. The 1-week
  reference of `delta.py` absorbs a drift that slow; a much older reference does not.
Slow features need >= 4 weeks of history (NaN before that, e.g. in the 21-day synthetic runs).
"""
import pandas as pd

from app.features.delta import _ZK, model_table

STEP_WINDOWS = {"30m": 6, "1h": 12, "3h": 36}
STEP_PRIOR = 72                       # 6 h
SD_STEPS, SD_LAG, SD_MIN = 7 * 288, 288, 2 * 288

STEP_SIGNALS = ["net_mean_res", "net_min_z", "inflow_res"] + [f"zone_{z}_res" for z in _ZK]
SLOW_SIGNALS = ["net_mean_res", "net_frac_low", "inflow_res"] + [f"zone_{z}_res" for z in _ZK]
SLOW_CUR = 3 * 288
SLOW_REFS = {"2w": (14 * 288, 14 * 288), "4w": (28 * 288, 28 * 288)}      # (window, lag) in steps


def step_features(feats: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for s in STEP_SIGNALS:
        x = feats[s]
        sd = x.rolling(SD_STEPS, min_periods=SD_MIN).std().shift(SD_LAG).clip(lower=1e-6)
        prior_mean = x.rolling(STEP_PRIOR, min_periods=STEP_PRIOR // 2).mean()
        for name, w in STEP_WINDOWS.items():
            cur = x.rolling(w, min_periods=max(w // 2, 1)).mean()
            out[f"st_{s}_{name}"] = (cur - prior_mean.shift(w)) / sd
    df = pd.DataFrame(out, index=feats.index)
    zone_step = [c for c in df.columns if c.startswith("st_zone_")]
    for name in STEP_WINDOWS:
        cols = [c for c in zone_step if c.endswith(f"_{name}")]
        df[f"st_zonemin_{name}"] = df[cols].min(axis=1)           # strongest zone pressure drop
    return df


def slow_features(feats: pd.DataFrame) -> pd.DataFrame:
    out = {}
    for s in SLOW_SIGNALS + ["mnf_3n"]:
        x = feats[s]
        cur = x.rolling(SLOW_CUR, min_periods=288).mean()
        for name, (win, lag) in SLOW_REFS.items():
            ref = x.rolling(win, min_periods=win // 3).mean().shift(lag)
            out[f"lg_{s}_vs{name}"] = cur - ref
    return pd.DataFrame(out, index=feats.index)


def model_table_v2(feats: pd.DataFrame, flags: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return pd.concat([model_table(feats, flags), step_features(feats).astype("float32"),
                      slow_features(feats).astype("float32")], axis=1)
