import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.cleaning.cleaner import FROZEN, IMPUTED, OK, OUTLIER, clean_series  # noqa: E402


def make(values, name="s1"):
    idx = pd.date_range("2018-01-01", periods=len(values), freq="5min")
    return pd.Series(values, index=idx, name=name, dtype=float)


def test_negative_pressure_is_not_kept():
    s = make([40, 40.1, -5, 40.2, 40.1] * 20)
    x, f = clean_series(s, "pressure")
    assert (x.dropna() >= 0).all()
    assert f.iloc[2] != OK


def test_frozen_run_flagged_from_min_run_onward():
    vals = list(np.linspace(40, 41, 50)) + [41.0] * 100 + list(np.linspace(41, 42, 50))
    x, f = clean_series(make(vals), "pressure")
    assert (f.iloc[50 + 71 : 150] == FROZEN).sum() + (f.iloc[50 + 71 : 150] == IMPUTED).sum() > 0
    assert f.iloc[10] == OK


def test_pump_zero_is_valid():
    vals = [0.0] * 200 + [40.0] * 200
    x, f = clean_series(make(vals, "PUMP_1"), "flow")
    assert (f.iloc[:200] == OK).all()
    assert (x.iloc[:200] == 0).all()


def test_single_spike_flagged_and_gradual_drift_kept():
    rng = np.random.default_rng(0)
    base = 45 + rng.normal(0, 0.05, 300)
    base[150] = 60  # spike
    x, f = clean_series(make(base), "pressure")
    assert f.iloc[150] in (OUTLIER, IMPUTED)
    drift = 45 - np.linspace(0, 3, 300) + rng.normal(0, 0.05, 300)  # slow pressure fall (a leak-like drift)
    x2, f2 = clean_series(make(drift), "pressure")
    assert (f2 == OK).mean() > 0.97


def test_short_gap_imputed_by_carry_forward():
    rng = np.random.default_rng(1)
    v = 45 + rng.normal(0, 0.05, 200)
    v[100:103] = np.nan
    x, f = clean_series(make(v), "pressure")
    assert (f.iloc[100:103] == IMPUTED).all()
    assert x.iloc[100:103].notna().all()
