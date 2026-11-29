"""SYNTHETIC test set #2: a fresh set of 70 scenarios generated from the 2018 training data with a NEW random seed.

Run from backend/:   .venv/Scripts/python.exe training/synthetic_test_new_seed.py [--seed 7]
Same generator and the same 2018 baseline as the original synthetic set (so it is easy for models trained on 2018/synthetic data).
Thresholds are NOT re-tuned here: they come from calibrating each detector on the ORIGINAL synthetic set at 2 false alarms/month.
Output is stamped SYNTHETIC. Saved to data/synthetic_test_seed<N>/ and data/results/SYNTHETIC_newseed_*.csv
"""
import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "synthetic"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import joblib
import numpy as np
import pandas as pd

from app.cleaning.cleaner import clean_group
from app.config import MODELS_DIR, PROJECT_ROOT
from app.features.delta import model_table
from app.features.engine import build_features
from app.features.zones import ZONES
from evaluation import calibrate, evaluate_synthetic, summarise_synthetic
from generator import generate_all
from train_eval import WARMUP, load_synthetic, score_models

warnings.filterwarnings("ignore")
OUT = PROJECT_ROOT / "data" / "results"
PRESS = [s for z in ZONES.values() for s in z]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    seed = ap.parse_args().seed
    d = PROJECT_ROOT / "data" / f"synthetic_test_seed{seed}"
    d.mkdir(parents=True, exist_ok=True)
    runs, events = generate_all(10, seed=seed)
    joblib.dump(runs, d / "synthetic_runs.joblib")
    events.assign(data_source="SYNTHETIC").to_csv(d / "synthetic_events.csv", index=False)

    fp = joblib.load(MODELS_DIR / "feature_profile.joblib")
    X, info = {}, {}
    for rid, df in runs.items():
        cl, fl = {}, {}
        cl["pressure"], fl["pressure"] = clean_group(df[PRESS], "pressure")
        cl["flow"], fl["flow"] = clean_group(df[["p227", "p235", "PUMP_1"]], "flow")
        cl["level"], fl["level"] = clean_group(df[["T1"]], "level")
        X[rid] = model_table(build_features(cl, fp), fl)
        nz = np.flatnonzero(df["is_anomaly"].to_numpy())
        info[rid] = dict(scenario=df["scenario"].iloc[0], lo=WARMUP, t0=int(nz[0]), t_end=int(nz[-1]) + 1)
    normal_new = {r: (i["lo"], i["t0"]) for r, i in info.items()}

    # thresholds from the ORIGINAL synthetic set (not re-tuned on this one)
    runs0, info0, normal0 = load_synthetic()
    blob = joblib.load(MODELS_DIR / "leakflow_regressor_local.joblib")
    reg, cols = blob["models"]["xgb_reg (old features)"], blob["cols_base"]
    det = joblib.load(MODELS_DIR / "detectors.joblib")["models"]
    thr = calibrate({r: reg.predict(g[cols].to_numpy(np.float32)).astype(float) for r, g in runs0.items()}, normal0, 2.0)
    prior = joblib.load(OUT / "oof_scores.joblib")["thr"]
    detectors = {"XGBoost regressor (chosen)": (lambda x: reg.predict(x[cols].to_numpy(np.float32)).astype(float), thr),
                 "XGBoost classifier": (lambda x: score_models(det, x)["xgboost"], prior["xgboost"]),
                 "Isolation Forest": (lambda x: score_models(det, x)["isolation_forest"], prior["isolation_forest"])}

    print(f"##### SYNTHETIC DATA, new seed {seed} (70 generated runs from 2018 baseline) - NOT a real-data result #####")
    allrows = []
    for name, (fn, t) in detectors.items():
        scores = {r: fn(x) for r, x in X.items()}
        res = evaluate_synthetic(scores, info, t)
        res.insert(0, "detector", name)
        res.insert(0, "data_source", "SYNTHETIC")
        allrows.append(res)
        s = summarise_synthetic(res, normal_new)
        print(f"\n{name}: recall {s.loc['ALL', 'recall']:.2f} | median delay {s.loc['ALL', 'ttd_median_h']:.1f} h | "
              f"false alarms/month {s.attrs['false_alarms_per_month']:.2f} | event precision {s.attrs['event_precision']:.2f}")
        print(s["recall"].drop("ALL").round(2).to_dict())
    pd.concat(allrows).to_csv(OUT / f"SYNTHETIC_newseed{seed}_per_run.csv", index=False)


if __name__ == "__main__":
    main()
