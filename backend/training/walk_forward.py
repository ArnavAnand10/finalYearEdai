"""Does training on MORE real data help? Walk-forward test on 2019 (all 19 real leaks are test leaks).

Run from backend/:   .venv/Scripts/python.exe training/walk_forward.py

A) fixed model: trained on real 2018 only (the chosen model), scores all of 2019.
B) walk-forward: 2019 is cut into 2-month blocks; block k is scored by a model trained on 2018 + every 2019 step BEFORE
   block k (it never sees the block it scores, nor anything after it). The first block is therefore identical to A.
Same model (XGBoost regressor, 55 features), same target (change in total real leak flow), same label-free alert threshold per
block at the same alerts/month, same random-timing comparison. Real data only.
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
RATES, N_RANDOM = (1.0, 2.0, 3.0), 2000
EDGES = pd.to_datetime(["2019-01-01", "2019-03-01", "2019-05-01", "2019-07-01", "2019-09-01", "2019-11-01", "2020-01-01"])
rng = np.random.default_rng(0)


def main():
    ev = pd.read_csv(PROC / "real_events.csv", parse_dates=["start", "end", "peak_time"])
    cols = list(pd.read_pickle(PROC / "model_real_2018.pkl").columns)
    parts = []
    for y in (2018, 2019):
        parts.append(pd.concat([pd.read_pickle(PROC / f"model_real_v2_{y}.pkl")[cols],
                                pd.read_pickle(PROC / f"local_real_{y}.pkl")], axis=1))
    X = pd.concat(parts)
    tot = pd.concat([load_leakages(2018).sum(axis=1), load_leakages(2019).sum(axis=1)])
    y = (tot.rolling(288).mean() - tot.rolling(7 * 288).mean().shift(288)).reindex(X.index)
    ok = (np.arange(len(X)) >= WARMUP) & y.notna().to_numpy()
    idx = X.index
    Xa = X.to_numpy(np.float32)

    # A: 2018 only
    tr = ok & (idx.year == 2018)
    mA = make_xgb().fit(Xa[tr], y.to_numpy()[tr])
    # B: walk-forward
    scoreA, scoreB, n_train = {}, {}, []
    for b in range(len(EDGES) - 1):
        lo, hi = EDGES[b], EDGES[b + 1]
        te = (idx >= lo) & (idx < hi)
        trb = ok & (idx < lo)
        mB = make_xgb().fit(Xa[trb], y.to_numpy()[trb])
        scoreB[b], scoreA[b] = mB.predict(Xa[te]), mA.predict(Xa[te])
        n_train.append(int(trb.sum()))
    print("training rows per block (B):", n_train, "| A always", int(tr.sum()))

    on19 = pd.DatetimeIndex(ev[ev.start.dt.year == 2019].start)
    rows = []
    idx19 = idx[idx.year == 2019]
    for rate in RATES:
        res = {}
        for name, sc in (("A: trained on 2018 only", scoreA), ("B: 2018 + earlier 2019 (walk-forward)", scoreB)):
            opens = []
            for b, s in sc.items():
                bi = idx[(idx >= EDGES[b]) & (idx < EDGES[b + 1])]
                months = (bi[-1] - bi[0]).days / 30
                thr = threshold_for_rate(s, max(int(round(rate * months)), 1))
                inc = find_incidents(np.nan_to_num(s, nan=-np.inf) > thr)
                opens += [bi[o] for o, _ in inc]
            open_t = pd.DatetimeIndex(sorted(opens))
            matched = sum(any(o <= t <= o + pd.Timedelta(days=3) for o in ev.start) for t in open_t)
            f3, f7 = hits(open_t, on19, 3), hits(open_t, on19, 7)
            ttd = [(open_t[(open_t >= o) & (open_t <= o + pd.Timedelta(days=3))][0] - o).total_seconds() / 3600
                   for o, h in zip(on19, f3) if h]
            rnd = np.array([hits(pd.DatetimeIndex(rng.choice(idx19, size=max(len(open_t), 1), replace=False)), on19, 3).mean()
                            for _ in range(N_RANDOM)])
            rows.append(dict(rate=rate, model=name, alerts=len(open_t), precision=matched / max(len(open_t), 1),
                             found_3d=int(f3.sum()), found_7d=int(f7.sum()), recall_3d=f3.mean(),
                             random_recall_3d=rnd.mean(), p_vs_random=float((rnd >= f3.mean() - 1e-9).mean()),
                             ttd_median_h=float(np.median(ttd)) if ttd else np.nan))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "walk_forward_real2019.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"\n19 real 2019 leaks. found_3d / found_7d = leaks with an alert within 3 / 7 days of their start.\n")
    for rate in RATES:
        print(f"--- {rate} alerts/month ---")
        print(R[R.rate == rate].drop(columns="rate").round(2).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
