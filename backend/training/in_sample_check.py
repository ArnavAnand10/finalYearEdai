"""IN-SAMPLE check (NOT an honest test): the model is trained on 2018 + 2019 and scored on 2019, data it has already seen.

Run from backend/:   .venv/Scripts/python.exe training/in_sample_check.py
Shown next to the honest result (trained on 2018 only, scored on 2019). The gap between the two is memorisation, not skill.
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

from app.config import PROJECT_ROOT
from app.ingestion.loader import load_leakages
from evaluation import find_incidents
from real_eval_fixed_rate import hits, threshold_for_rate
from train_eval import WARMUP
from train_real_leakflow import make_xgb

warnings.filterwarnings("ignore")
PROC, OUT = PROJECT_ROOT / "data" / "processed", PROJECT_ROOT / "data" / "results"


def main():
    ev = pd.read_csv(PROC / "real_events.csv", parse_dates=["start", "end", "peak_time"])
    cols = list(pd.read_pickle(PROC / "model_real_2018.pkl").columns)
    X = pd.concat([pd.concat([pd.read_pickle(PROC / f"model_real_v2_{y}.pkl")[cols],
                              pd.read_pickle(PROC / f"local_real_{y}.pkl")], axis=1) for y in (2018, 2019)])
    tot = pd.concat([load_leakages(2018).sum(axis=1), load_leakages(2019).sum(axis=1)])
    y = (tot.rolling(288).mean() - tot.rolling(7 * 288).mean().shift(288)).reindex(X.index)
    idx = X.index
    ok = (np.arange(len(idx)) >= WARMUP) & y.notna().to_numpy()
    is19 = idx.year == 2019
    Xa, ya = X.to_numpy(np.float32), y.to_numpy()
    on19 = pd.DatetimeIndex(ev[ev.start.dt.year == 2019].start)
    i19 = idx[is19]
    months = (i19[-1] - i19[0]).days / 30
    rows = []
    for label, train in (("HONEST: trained on 2018 only", ok & (idx.year == 2018)),
                         ("IN-SAMPLE: trained on 2018 + 2019 (test data seen)", ok)):
        s = make_xgb().fit(Xa[train], ya[train]).predict(Xa[is19])
        for rate in (1.0, 2.0, 3.0):
            thr = threshold_for_rate(s, int(round(rate * months)))
            op = i19[[o for o, _ in find_incidents(s > thr)]]
            matched = sum(any(o <= t <= o + pd.Timedelta(days=3) for o in ev.start) for t in op)
            f3, f7 = hits(op, on19, 3), hits(op, on19, 7)
            rows.append(dict(model=label, rate=rate, alerts=len(op), precision=matched / max(len(op), 1),
                             found_3d=int(f3.sum()), found_7d=int(f7.sum())))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "in_sample_check.csv", index=False)
    pd.set_option("display.width", 200)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
