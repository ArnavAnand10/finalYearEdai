import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.features.engine import fit_profile, min_night_flow, residuals, weekly_slot  # noqa: E402


def weekly_signal(weeks=6):
    idx = pd.date_range("2018-01-01", periods=weeks * 2016, freq="5min")
    slot = weekly_slot(idx)
    sig = 50 + 5 * np.sin(2 * np.pi * slot / 2016)
    return pd.DataFrame({"a": sig}, index=idx)


def test_residual_of_repeating_pattern_is_near_zero():
    df = weekly_signal()
    fp = fit_profile(df)
    r = residuals(df, fp)["a"]
    assert r.abs().max() < 0.2


def test_residual_shows_a_drop():
    df = weekly_signal()
    fp = fit_profile(df)
    test = df.copy()
    test.iloc[-100:, 0] -= 3.0
    r = residuals(test, fp)["a"]
    assert r.iloc[-50:].mean() < -2.5


def test_min_night_flow_is_causal_and_detects_higher_night_flow():
    idx = pd.date_range("2018-01-01", periods=288 * 10, freq="5min")
    flow = pd.Series(100.0, index=idx)
    night = (idx.hour >= 1) & (idx.hour < 5)
    flow[night] = 20.0
    flow[night & (idx.day >= 8)] = 40.0     # extra night flow from day 8
    out = min_night_flow(flow)
    assert out["mnf"].iloc[288 * 3 + 100] == 20.0
    assert out["mnf"].iloc[-1] == 40.0
    # baseline = mean of previous 7 nights = (5*20 + 2*40)/7 = 25.7, so deviation = 40 - 25.7
    assert abs(out["mnf_dev_7d"].iloc[-1] - (40 - 180 / 7)) < 1e-6


def test_mnf_does_not_jump_at_start_of_normal_night():
    """Regression: a running minimum made the value spike high early in every night."""
    rng = np.random.default_rng(3)
    idx = pd.date_range("2018-01-01", periods=288 * 12, freq="5min")
    flow = pd.Series(100.0, index=idx)
    night = (idx.hour >= 1) & (idx.hour < 5)
    flow[night] = 20.0
    flow = flow + rng.normal(0, 1, len(flow))
    out = min_night_flow(flow).iloc[288 * 9:]          # after the 7-night baseline exists
    assert out["mnf_dev_7d"].abs().max() < 3


def test_mnf_3n_is_smoother_than_single_night_under_noise():
    rng = np.random.default_rng(5)
    idx = pd.date_range("2018-01-01", periods=288 * 40, freq="5min")
    flow = pd.Series(100.0, index=idx)
    night = (idx.hour >= 1) & (idx.hour < 5)
    flow[night] = 20.0
    nightly = rng.normal(0, 8, 40)                       # night-to-night level noise
    flow = flow + np.where(night, nightly[idx.dayofyear - 1], 0)
    out = min_night_flow(flow).iloc[288 * 14:]
    assert out["mnf_dev_3n"].std() < out["mnf_dev_7d"].std()
