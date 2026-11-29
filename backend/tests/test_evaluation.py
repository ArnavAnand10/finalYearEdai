import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from evaluation import calibrate, evaluate_real, false_alarms, find_incidents  # noqa: E402


def test_short_burst_does_not_open_alert():
    a = np.zeros(200, bool); a[50:60] = True            # 10 steps < k_open=12
    assert find_incidents(a) == []


def test_alert_opens_at_kth_step_and_closes_after_gap():
    a = np.zeros(300, bool); a[50:100] = True
    inc = find_incidents(a)
    assert inc == [[50 + 11, 100]]


def test_short_gap_keeps_one_incident_long_gap_makes_two():
    a = np.zeros(400, bool); a[10:60] = True; a[70:120] = True          # gap 10 < 24 -> one
    assert len(find_incidents(a)) == 1
    b = np.zeros(400, bool); b[10:60] = True; b[100:150] = True         # gap 40 >= 24 -> two
    assert len(find_incidents(b)) == 2


def test_calibration_respects_budget():
    rng = np.random.default_rng(0)
    scores = {f"r{i}": rng.normal(0, 1, 2000) for i in range(20)}
    normal = {k: (0, 2000) for k in scores}
    thr = calibrate(scores, normal, budget_per_month=2.0)
    days = 20 * 2000 / 288
    assert false_alarms(scores, normal, thr) / days * 30 <= 2.0 + 1e-9


def test_evaluate_real_detects_onset_inside_window_only():
    idx = pd.date_range("2019-01-01", periods=288 * 40, freq="5min")
    s = pd.Series(0.0, index=idx)
    onset = pd.Timestamp("2019-01-10 00:00")
    s[onset + pd.Timedelta(hours=6): onset + pd.Timedelta(days=2)] = 5.0        # alert ~6 h after onset
    ev = pd.DataFrame({"start": [onset, pd.Timestamp("2019-01-25")], "size_class": ["small(<10)", "large(>20)"],
                       "leak_type": ["abrupt", "incipient"]})
    r = evaluate_real(s, ev, thr=1.0, year=2019)
    assert r["recall_3d"] == 0.5 and r["recall_1d"] == 0.5
    assert 6 <= r["ttd_median_h_3d"] <= 8
