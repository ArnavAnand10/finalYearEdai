import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.features.delta2 import SLOW_SIGNALS, STEP_SIGNALS, slow_features, step_features  # noqa: E402


def make_feats(n_days, seed=0):
    idx = pd.date_range("2019-01-01", periods=n_days * 288, freq="5min")
    rng = np.random.default_rng(seed)
    cols = set(STEP_SIGNALS) | set(SLOW_SIGNALS) | {"mnf_3n"}
    return pd.DataFrame({c: rng.normal(0, 0.05, len(idx)) for c in cols}, index=idx)


def test_abrupt_step_gives_large_score_and_noise_does_not():
    f = make_feats(14)
    t = 10 * 288
    f.iloc[t:, f.columns.get_loc("net_mean_res")] -= 0.5            # 10 sigma drop
    d = step_features(f)
    assert d["st_net_mean_res_1h"].iloc[t + 12] < -5
    assert d["st_net_mean_res_1h"].iloc[: t - 5].abs().max() < 5     # noise stays small


def test_slow_drift_seen_against_old_reference_but_not_by_short_window():
    n = 90
    f = make_feats(n)
    ramp = np.linspace(0, 1.0, 60 * 288)                              # drift over 60 days from day 20
    f.iloc[20 * 288: 80 * 288, f.columns.get_loc("inflow_res")] += ramp
    f.iloc[80 * 288:, f.columns.get_loc("inflow_res")] += 1.0
    d = slow_features(f)
    assert d["lg_inflow_res_vs4w"].iloc[70 * 288] > 0.3
    assert d["lg_inflow_res_vs2w"].iloc[: 20 * 288].abs().max() < 0.1


def test_features_are_causal():
    f = make_feats(60)
    a, b = step_features(f), slow_features(f)
    g = f.copy(); g.iloc[-400:] = 9.0
    a2, b2 = step_features(g), slow_features(g)
    assert np.allclose(a.iloc[:-400].fillna(0), a2.iloc[:-400].fillna(0))
    assert np.allclose(b.iloc[:-400].fillna(0), b2.iloc[:-400].fillna(0))
