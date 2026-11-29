"""Precision / recall of the chosen model on real 2019 at several alert rates (event level, 3-day credit window).

Run from backend/:   .venv/Scripts/python.exe training/operating_points.py
Lower alert rate = stricter threshold = higher precision, lower recall.  Thresholds are label-free (alert counts only).
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib
import numpy as np
import pandas as pd

from app.config import MODELS_DIR, PROJECT_ROOT
from evaluation import find_incidents
from real_eval_fixed_rate import threshold_for_rate

warnings.filterwarnings("ignore")
PROC, OUT = PROJECT_ROOT / "data" / "processed", PROJECT_ROOT / "data" / "results"


def main():
    ev = pd.read_csv(PROC / "real_events.csv", parse_dates=["start", "end", "peak_time"])
    cols = list(pd.read_pickle(PROC / "model_real_2018.pkl").columns)
    base = pd.read_pickle(PROC / "model_real_v2_2019.pkl")[cols]
    full = pd.concat([base, pd.read_pickle(PROC / "local_real_2019.pkl")], axis=1)
    s = joblib.load(MODELS_DIR / "leakflow_regressor_local.joblib")["models"]["xgb_reg + LOCAL"].predict(full.to_numpy(np.float32))
    idx, months = base.index, (base.index[-1] - base.index[0]).days / 30
    on19 = ev[ev.start.dt.year == 2019].start
    rows = []
    for rate in (0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5):
        thr = threshold_for_rate(s, max(int(round(rate * months)), 1))
        inc = find_incidents(np.nan_to_num(s, nan=-np.inf) > thr)
        open_t = idx[[o for o, _ in inc]] if inc else pd.DatetimeIndex([])
        matched = sum(any(o <= t <= o + pd.Timedelta(days=3) for o in ev.start) for t in open_t)
        found = {w: int(sum(((open_t >= o) & (open_t <= o + pd.Timedelta(days=w))).any() for o in on19)) for w in (3, 7)}
        prec = matched / len(open_t) if len(open_t) else float("nan")
        rows.append(dict(alerts_per_month=rate, alerts=len(open_t), precision=prec, leaks_found_3d=found[3],
                         recall_3d=found[3] / len(on19), leaks_found_7d=found[7], recall_7d=found[7] / len(on19)))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "operating_points_real2019.csv", index=False)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
