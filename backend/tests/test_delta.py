import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.features.delta import SIGNALS, delta_features  # noqa: E402


def make_feats(n_days=21, step_day=None, step=0.0):
    idx = pd.date_range("2019-01-07", periods=n_days * 288, freq="5min")
    rng = np.random.default_rng(0)
    f = pd.DataFrame({s: rng.normal(0, 0.01, len(idx)) for s in SIGNALS}, index=idx)
    for c in ("mnf_dev_3n", "mnf_dev_7d", "mnf_ratio"):
        f[c] = 0.0
    if step_day is not None:
        f.loc[idx >= idx[0] + pd.Timedelta(days=step_day), "net_mean_res"] += step
    return f


def test_no_change_gives_near_zero_deltas():
    d = delta_features(make_feats()).iloc[10 * 288:]
    assert d["d_net_mean_res_24h"].abs().max() < 0.02


def test_step_change_appears_then_is_absorbed_into_the_reference():
    d = delta_features(make_feats(n_days=30, step_day=12, step=-1.0))
    at = lambda day: d["d_net_mean_res_24h"].iloc[int(day * 288)]
    # 2 days after the step the reference (ends 1 day ago) holds 1 of its 7 days at the new level: -1 + 1/7
    assert abs(at(12 + 2) - (-1 + 1 / 7)) < 0.05
    assert abs(at(12 + 12)) < 0.2       # a week later it has become the new normal


def test_delta_is_causal():
    f = make_feats()
    d1 = delta_features(f)
    f2 = f.copy(); f2.iloc[-300:] = 5.0                  # change only the last rows
    d2 = delta_features(f2)
    assert np.allclose(d1.iloc[:-300].fillna(0), d2.iloc[:-300].fillna(0))
