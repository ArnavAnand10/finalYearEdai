import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.features.local import local_features  # noqa: E402


def make(n_days=20, n_sensors=10, seed=0):
    idx = pd.date_range("2019-01-01", periods=n_days * 288, freq="5min")
    rng = np.random.default_rng(seed)
    common = np.cumsum(rng.normal(0, 0.02, len(idx)))                  # shared demand swings
    res = pd.DataFrame({f"s{i}": common + rng.normal(0, 0.02, len(idx)) for i in range(n_sensors)}, index=idx)
    return res


def test_common_swing_is_removed_but_a_single_sensor_drop_is_seen():
    res = make()
    t = 15 * 288
    base = local_features(res)
    res2 = res.copy()
    res2.iloc[t:, 3] -= 0.3                                            # one sensor drops, others unchanged
    d = local_features(res2)
    assert d["loc_minz_6h"].iloc[t + 72] < -5
    assert d["loc_minz_6h"].iloc[t + 72] < base["loc_minz_6h"].iloc[t + 72] - 3
    res3 = res.copy()
    res3.iloc[t:] -= 0.3                                               # ALL sensors drop together (demand-like)
    assert local_features(res3)["loc_minz_6h"].iloc[t + 72] > -4


def test_local_features_are_causal():
    res = make()
    a = local_features(res)
    res2 = res.copy(); res2.iloc[-300:] = 5.0
    b = local_features(res2)
    assert np.allclose(a.iloc[:-300].fillna(0), b.iloc[:-300].fillna(0))
