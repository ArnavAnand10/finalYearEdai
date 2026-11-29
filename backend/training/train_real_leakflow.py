"""Train on the REAL leak records: predict how much the total leak flow changed recently, then alert on it.

Run from backend/:   .venv/Scripts/python.exe training/train_real_leakflow.py

Target (known for every real 5-minute step): change in total leak flow = mean of the last 24 h minus mean of
[t-8 d, t-1 d]  (same shape as the delta features, so it measures "a leak started or grew recently", not the leak level).
Models: XGBoost regressor (main) and Ridge regression (simple comparison), trained on real 2018 ONLY.
Tuning year = 2018 (time-block cross-validation). 2019 is used once at the end, with label-free thresholds.
Comparison at equal alert rates against random timing and against the existing detectors.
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
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from app.config import MODELS_DIR, PROJECT_ROOT
from app.ingestion.loader import load_leakages
from evaluation import find_incidents
from real_eval_fixed_rate import hits, threshold_for_rate
from train_eval import WARMUP, score_models

warnings.filterwarnings("ignore")
PROC, OUT = PROJECT_ROOT / "data" / "processed", PROJECT_ROOT / "data" / "results"
RATES, WINDOWS, N_RANDOM, N_BLOCKS, PURGE = (2.0, 5.0), (1, 3, 7), 2000, 6, 8 * 288
rng = np.random.default_rng(0)


def make_xgb():
    return XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                        min_child_weight=20, tree_method="hist", random_state=0, n_jobs=-1)


def make_ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))


def eval_scores(scores: dict, idx, onsets, rate_list=RATES) -> pd.DataFrame:
    months = (idx[-1] - idx[0]).days / 30
    valid = idx[WARMUP:]
    rows = []
    for rate in rate_list:
        n_max = int(round(rate * months))
        for name, s in scores.items():
            s = np.nan_to_num(np.asarray(s, float), nan=-np.inf)
            thr = threshold_for_rate(s, n_max)
            inc = find_incidents(s > thr)
            open_t = idx[[o for o, _ in inc]] if inc else pd.DatetimeIndex([])
            row = dict(rate=rate, model=name, alerts=len(inc))
            for w in WINDOWS:
                h = hits(open_t, onsets, w)
                rnd = np.array([hits(pd.DatetimeIndex(rng.choice(valid, size=max(len(inc), 1), replace=False)),
                                     onsets, w).mean() for _ in range(N_RANDOM)])
                row[f"recall_{w}d"], row[f"random_{w}d"] = h.mean(), rnd.mean()
                row[f"p_{w}d"] = float((rnd >= h.mean() - 1e-9).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ev = pd.read_csv(PROC / "real_events.csv", parse_dates=["start", "end", "peak_time"])
    cols = list(pd.read_pickle(PROC / "model_real_2018.pkl").columns)             # same 43 columns as the detectors
    X18, X19 = (pd.read_pickle(PROC / f"model_real_v2_{y}.pkl")[cols] for y in (2018, 2019))
    tot = pd.concat([load_leakages(2018).sum(axis=1), load_leakages(2019).sum(axis=1)])
    y_all = tot.rolling(288).mean() - tot.rolling(7 * 288).mean().shift(288)
    y18, y19 = y_all[y_all.index.year == 2018], y_all[y_all.index.year == 2019]
    keep = np.arange(len(X18)) >= WARMUP
    keep &= y18.notna().to_numpy()
    print(f"train rows (2018): {keep.sum()}; target std {y18[keep].std():.1f} m3/h, features {len(cols)}")

    # ---------------- tuning year: time-block cross-validation inside 2018 ----------------
    edges = np.linspace(0, len(X18), N_BLOCKS + 1).astype(int)
    oof = {"xgb_reg": np.full(len(X18), np.nan), "ridge": np.full(len(X18), np.nan)}
    for b in range(N_BLOCKS):
        lo, hi = edges[b], edges[b + 1]
        tr = keep.copy()
        tr[max(lo - PURGE, 0): hi + PURGE] = False                    # purge: target windows overlap 8 days
        te = np.zeros(len(X18), bool); te[lo:hi] = True
        for name, mk in (("xgb_reg", make_xgb), ("ridge", make_ridge)):
            m = mk().fit(X18[tr].to_numpy(np.float32), y18[tr].to_numpy())
            oof[name][te] = m.predict(X18[te].to_numpy(np.float32))
    ok = keep & ~np.isnan(oof["xgb_reg"])
    print("\n=== 2018 time-block CV (predicting the change in total leak flow) ===")
    for n, p in oof.items():
        print(f"{n}: Spearman {spearmanr(p[ok], y18[ok]).correlation:.2f}, R2 {r2_score(y18[ok], p[ok]):.2f}")
    on18 = pd.DatetimeIndex(ev[(ev.start.dt.year == 2018) & (ev.start >= X18.index[WARMUP])].start)
    r18 = eval_scores({k: pd.Series(v, index=X18.index) for k, v in oof.items()}, X18.index, on18)
    print(f"\n2018 out-of-fold alerts vs {len(on18)} onsets (tuning-year check):")
    print(r18.round(2).to_string(index=False))

    # ---------------- final fit on all of 2018, single test on 2019 ----------------
    models = {n: mk().fit(X18[keep].to_numpy(np.float32), y18[keep].to_numpy())
              for n, mk in (("xgb_reg", make_xgb), ("ridge", make_ridge))}
    joblib.dump({"models": models, "cols": cols}, MODELS_DIR / "leakflow_regressor.joblib")
    pred19 = {n: m.predict(X19.to_numpy(np.float32)) for n, m in models.items()}
    ok19 = y19.notna().to_numpy() & (np.arange(len(X19)) >= WARMUP)
    print("\n=== 2019 (never trained on): how well predicted change matches the true change ===")
    for n, p in pred19.items():
        print(f"{n}: Spearman {spearmanr(p[ok19], y19[ok19]).correlation:.2f}, R2 {r2_score(y19[ok19], p[ok19]):.2f}")

    old = {k: np.asarray(v, float) for k, v in score_models(joblib.load(MODELS_DIR / "detectors.joblib")["models"],
                                                            X19.assign()).items()}
    pct = lambda a: pd.Series(a).rank(pct=True).to_numpy()
    scores = {"NEW xgb_reg (real leak flow)": pred19["xgb_reg"], "NEW ridge (real leak flow)": pred19["ridge"],
              "xgboost (synthetic+2018 onsets)": old["xgboost"], "xgboost_synth": old["xgboost_synth"],
              "isolation_forest": old["isolation_forest"], "night_flow": old["night_flow"],
              "zscore_pressure": old["zscore_pressure"],
              "BLEND new+xgboost+night_flow": (pct(pred19["xgb_reg"]) + pct(old["xgboost"]) + pct(old["night_flow"])) / 3}
    on19 = pd.DatetimeIndex(ev[ev.start.dt.year == 2019].start)
    R = eval_scores(scores, X19.index, on19)
    R.to_csv(OUT / "real2019_leakflow_comparison.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"\n=== REAL 2019: {len(on19)} onsets, same alert rate for every model; p = share of random placements doing at least as well ===")
    for rate in RATES:
        print(f"--- {rate} alerts/month ---")
        print(R[R.rate == rate].drop(columns="rate").round(2).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
