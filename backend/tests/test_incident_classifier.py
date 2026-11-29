import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.classification import incident_classifier as ic  # noqa: E402

ZC = list(ic.ZONE_COL.values())


def thresholds():
    idx = pd.date_range("2019-01-07", periods=288 * 20, freq="5min")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({c: rng.normal(0, 1, len(idx)) for c in ic.NEEDED}, index=idx)
    df["q_frozen_max_6h"], df["q_missing_6h"] = 0.0, 0.0
    return ic.fit_thresholds(df)


def ev(**kw):
    base = dict(dP6=0.0, dP24=0.0, dQ6=0.0, dQ24=0.0, dQ_early=0.0, q_night=0.0, q_day=0.0, night=0.0, frozen=0.0,
                missing=0.0, zone_mean={z: 0.0 for z in ic.ZONE_NAMES.values()}, n_rows=100)
    base.update(kw)
    return base


def test_frozen_sensor_without_water_change_is_sensor_fault():
    assert ic.classify(ev(frozen=1.0), thresholds())[0] == "sensor_fault"


def test_missing_readings_take_priority():
    assert ic.classify(ev(missing=0.1, dQ6=50.0), thresholds())[0] == "missing_data"


def test_localised_drop_with_extra_inflow_is_leak_and_large_sudden_is_burst():
    T = thresholds()
    zones = {z: -0.2 for z in ic.ZONE_NAMES.values()}
    zones["East"] = -3.0
    leak = ev(dP6=-3.0, dQ6=10.0, dQ24=10.0, dQ_early=2.0, zone_mean=zones)
    burst = ev(dP6=-3.0, dQ6=60.0, dQ24=60.0, dQ_early=55.0, zone_mean=zones)
    assert ic.classify(leak, T)[0] == "leak"
    assert ic.classify(burst, T)[0] == "burst"
    assert ic.rank_zones(burst)[0][0] == "East"


def test_daytime_only_spread_inflow_is_high_consumption_and_night_only_is_night_consumption():
    T = thresholds()
    assert ic.classify(ev(dQ6=50.0, q_day=50.0, q_night=0.0), T)[0] == "high_consumption"
    assert ic.classify(ev(dQ6=50.0, q_day=0.0, q_night=50.0), T)[0] == "night_consumption"


def test_severity_bands_and_burst_bump():
    assert ic.severity("leak", 3.0) == "low" and ic.severity("leak", 25.0) == "high"
    assert ic.severity("burst", 25.0) == "critical" and ic.severity("sensor_fault", 99.0) == "low"
