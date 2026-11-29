import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
from app.alerting.incidents import run_offline  # noqa: E402
from evaluation import find_incidents  # noqa: E402


def test_streaming_matches_offline_find_incidents():
    rng = np.random.default_rng(1)
    for _ in range(30):
        s = np.where(rng.random(3000) < rng.uniform(0.02, 0.4), 2.0, 0.0)
        # smooth into runs so incidents exist
        s = np.convolve(s, np.ones(rng.integers(1, 40)), mode="same")
        want = find_incidents(s > 1.0)
        got = run_offline(s, 1.0)
        assert [[i.open_idx, i.end_idx] for i in got] == [[o, e] for o, e in want]


def test_confirmation_requires_secondary_run_while_open():
    s = np.zeros(400); s[50:300] = 5.0
    sec = np.zeros(400); sec[100:130] = 5.0
    inc = run_offline(s, 1.0, sec, 1.0)
    assert len(inc) == 1 and inc[0].confirmed and 100 <= inc[0].confirmed_idx <= 130
    inc2 = run_offline(s, 1.0, np.zeros(400), 1.0)
    assert not inc2[0].confirmed


def test_nan_scores_never_open_alerts():
    s = np.full(200, np.nan)
    assert run_offline(s, 1.0) == []
