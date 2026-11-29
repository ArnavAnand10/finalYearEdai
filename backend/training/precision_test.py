"""Two precision experiments on real 2019 for the chosen model (XGBoost regressor + local features, trained on 2018).

Run from backend/:   .venv/Scripts/python.exe training/precision_test.py

Test 2  Agreement: a regressor alert is "confirmed" if a second detector also has an alert open at some time during it.
        Second detectors: XGBoost classifier, Isolation Forest, night-flow rule (their own label-free thresholds, 2 or 5 alerts/month).
Test 4  A second definition of a correct alert: the REAL total leak flow actually rose around the alert, i.e. the model's own
        target y = (mean last 24 h) - (mean of the prior week) is >= delta m3/h at some point within +-1 day of the alert opening.
        Deltas 2, 5, 10 m3/h are fixed up front (5 = the smallest real leaks). Chance = how often this holds at random times.
Definition 1 (as before): the alert opens within 3 days after a real leak start.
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
from app.ingestion.loader import load_leakages
from evaluation import find_incidents
from real_eval_fixed_rate import hits, threshold_for_rate
from train_eval import score_models

warnings.filterwarnings("ignore")
PROC, OUT = PROJECT_ROOT / "data" / "processed", PROJECT_ROOT / "data" / "results"
DELTAS = (2.0, 5.0, 10.0)
rng = np.random.default_rng(0)


def incidents(score, thr):
    return find_incidents(np.nan_to_num(np.asarray(score, float), nan=-np.inf) > thr)


def main():
    ev = pd.read_csv(PROC / "real_events.csv", parse_dates=["start", "end", "peak_time"])
    cols = list(pd.read_pickle(PROC / "model_real_2018.pkl").columns)
    base = pd.read_pickle(PROC / "model_real_v2_2019.pkl")[cols]
    full = pd.concat([base, pd.read_pickle(PROC / "local_real_2019.pkl")], axis=1)
    idx = base.index
    months = (idx[-1] - idx[0]).days / 30
    reg = joblib.load(MODELS_DIR / "leakflow_regressor_local.joblib")["models"]["xgb_reg + LOCAL"].predict(full.to_numpy(np.float32))
    old = score_models(joblib.load(MODELS_DIR / "detectors.joblib")["models"], base)
    second = {"XGBoost classifier": old["xgboost"], "Isolation Forest": old["isolation_forest"], "night-flow rule": old["night_flow"]}
    tot = pd.concat([load_leakages(2018).sum(axis=1), load_leakages(2019).sum(axis=1)])
    y = (tot.rolling(288).mean() - tot.rolling(7 * 288).mean().shift(288)).reindex(pd.date_range("2018-01-01", idx[-1], freq="5min"))
    y19 = y.loc[idx[0]:].to_numpy()
    ymax = pd.Series(y19, index=idx).rolling(577, center=True, min_periods=1).max().to_numpy()      # max within +-1 day
    on19 = pd.DatetimeIndex(ev[ev.start.dt.year == 2019].start)
    valid = np.arange(8 * 288, len(idx) - 288)
    chance = {d: float((ymax[valid] >= d).mean()) for d in DELTAS}

    def row(label, rate, opens, base_n=None):
        t = idx[opens] if len(opens) else pd.DatetimeIndex([])
        n = len(opens)
        r = dict(set=label, regressor_rate=rate, alerts=n)
        r["prec_onset_3d"] = sum(any(o <= x <= o + pd.Timedelta(days=3) for o in ev.start) for x in t) / n if n else np.nan
        for d in DELTAS:
            r[f"prec_rise>={int(d)}"] = float((ymax[opens] >= d).mean()) if n else np.nan
        r["found_3d"], r["found_7d"] = int(hits(t, on19, 3).sum()), int(hits(t, on19, 7).sum())
        return r

    rows = []
    for rate in (2.0, 3.0):
        thr = threshold_for_rate(reg, int(round(rate * months)))
        inc = incidents(reg, thr)
        opens = np.array([o for o, _ in inc], int)
        rows.append(row("ALL regressor alerts", rate, opens))
        for sname, s in second.items():
            for srate in (2.0, 5.0):
                sinc = incidents(s, threshold_for_rate(np.nan_to_num(np.asarray(s, float), nan=-np.inf), int(round(srate * months))))
                conf = np.array([any(so < e and se > o for so, se in sinc) for o, e in inc], bool)
                rows.append(row(f"confirmed by {sname} ({srate:g}/mo)", rate, opens[conf]))
                rows.append(row(f"  not confirmed by {sname} ({srate:g}/mo)", rate, opens[~conf]))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "precision_test_real2019.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
    print("Chance level of 'real leak flow rose by >= delta within +-1 day' at a random time: "
          + ", ".join(f"delta {int(d)}: {chance[d]:.2f}" for d in DELTAS) + "\n")
    for rate in (2.0, 3.0):
        print(f"--- regressor at {rate:g} alerts/month ---")
        print(R[R.regressor_rate == rate].drop(columns="regressor_rate").round(2).to_string(index=False), "\n")


if __name__ == "__main__":
    main()
