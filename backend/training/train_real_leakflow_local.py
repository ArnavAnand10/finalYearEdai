"""Retrain the real-leak-flow regressor WITH the local pressure features, compare with the one without.

Run from backend/:   .venv/Scripts/python.exe training/train_real_leakflow_local.py
Decision made in advance from the 2018 diagnosis (diagnose_local.py): local features help at 1-7 day horizons, so they are added.
2018 time-block CV first (tuning year); 2019 used once, label-free thresholds, same alert rates, random-timing comparison.
Output: data/results/real2019_local_comparison.csv, backend/models/leakflow_regressor_local.joblib
"""
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import r2_score

from app.config import MODELS_DIR, PROJECT_ROOT
from app.ingestion.loader import load_leakages
from train_eval import WARMUP, score_models
from train_real_leakflow import N_BLOCKS, PURGE, RATES, eval_scores, make_ridge, make_xgb

warnings.filterwarnings("ignore")
PROC, OUT = PROJECT_ROOT / "data" / "processed", PROJECT_ROOT / "data" / "results"


def main():
    ev = pd.read_csv(PROC / "real_events.csv", parse_dates=["start", "end", "peak_time"])
    cols = list(pd.read_pickle(PROC / "model_real_2018.pkl").columns)
    base = {y: pd.read_pickle(PROC / f"model_real_v2_{y}.pkl")[cols] for y in (2018, 2019)}
    loc = {y: pd.read_pickle(PROC / f"local_real_{y}.pkl") for y in (2018, 2019)}
    full = {y: pd.concat([base[y], loc[y]], axis=1) for y in (2018, 2019)}
    tot = pd.concat([load_leakages(2018).sum(axis=1), load_leakages(2019).sum(axis=1)])
    y_all = tot.rolling(288).mean() - tot.rolling(7 * 288).mean().shift(288)
    y18, y19 = y_all[y_all.index.year == 2018], y_all[y_all.index.year == 2019]
    keep = (np.arange(len(y18)) >= WARMUP) & y18.notna().to_numpy()
    specs = {"xgb_reg (old features)": (base, make_xgb), "xgb_reg + LOCAL": (full, make_xgb),
             "ridge + LOCAL": (full, make_ridge)}

    edges = np.linspace(0, len(y18), N_BLOCKS + 1).astype(int)
    oof = {n: np.full(len(y18), np.nan) for n in specs}
    for b in range(N_BLOCKS):
        lo, hi = edges[b], edges[b + 1]
        tr = keep.copy(); tr[max(lo - PURGE, 0): hi + PURGE] = False
        te = np.zeros(len(y18), bool); te[lo:hi] = True
        for n, (X, mk) in specs.items():
            m = mk().fit(X[2018][tr].to_numpy(np.float32), y18[tr].to_numpy())
            oof[n][te] = m.predict(X[2018][te].to_numpy(np.float32))
    ok = keep & ~np.isnan(oof["xgb_reg (old features)"])
    print("=== 2018 time-block CV ===")
    for n, p in oof.items():
        print(f"{n}: Spearman {spearmanr(p[ok], y18[ok]).correlation:.2f}, R2 {r2_score(y18[ok], p[ok]):.2f}")
    on18 = pd.DatetimeIndex(ev[(ev.start.dt.year == 2018) & (ev.start >= base[2018].index[WARMUP])].start)
    r18 = eval_scores({n: pd.Series(p, index=base[2018].index) for n, p in oof.items()}, base[2018].index, on18)
    print(f"\n2018 out-of-fold alerts vs {len(on18)} onsets:")
    print(r18.round(2).to_string(index=False))

    models = {n: mk().fit(X[2018][keep].to_numpy(np.float32), y18[keep].to_numpy()) for n, (X, mk) in specs.items()}
    joblib.dump({"models": models, "cols_base": cols, "cols_local": list(loc[2018].columns)},
                MODELS_DIR / "leakflow_regressor_local.joblib")
    pred19 = {n: models[n].predict(specs[n][0][2019].to_numpy(np.float32)) for n in specs}
    ok19 = y19.notna().to_numpy() & (np.arange(len(y19)) >= WARMUP)
    print("\n=== 2019 (never trained on): predicted vs true change in leak flow ===")
    for n, p in pred19.items():
        print(f"{n}: Spearman {spearmanr(p[ok19], y19[ok19]).correlation:.2f}, R2 {r2_score(y19[ok19], p[ok19]):.2f}")

    old = score_models(joblib.load(MODELS_DIR / "detectors.joblib")["models"], base[2019])
    scores = dict(pred19)
    scores.update({"xgboost classifier": old["xgboost"], "isolation_forest": old["isolation_forest"],
                   "night_flow": old["night_flow"]})
    on19 = pd.DatetimeIndex(ev[ev.start.dt.year == 2019].start)
    R = eval_scores(scores, base[2019].index, on19)
    R.to_csv(OUT / "real2019_local_comparison.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\n=== REAL 2019: {len(on19)} onsets, equal alert rate, p = share of random placements doing as well ===")
    for rate in RATES:
        print(f"--- {rate} alerts/month ---")
        print(R[R.rate == rate].drop(columns="rate").round(2).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
